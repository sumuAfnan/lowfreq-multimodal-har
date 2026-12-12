"""Selectable low-frequency multimodal MM-Fit models with genuine subject-wise LOSO.

Modalities: right smartwatch ACC/GYR, left earbud ACC/GYR and regional 3D pose.
All streams are robustly aggregated to 4 Hz and classified from causal windows.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import SGDClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

FS = 4
CAMERA_HZ = 30.0
SEED = 123
SUBJECT_BY_WORKOUT = {
    "w00": 2, "w01": 0, "w02": 1, "w03": 0, "w04": 1, "w05": 2,
    "w06": 0, "w07": 1, "w08": 0, "w09": 1, "w10": 0, "w11": 1,
    "w12": 3, "w13": 4, "w14": 0, "w15": 1, "w16": 5, "w17": 6,
    "w18": 7, "w19": 8, "w20": 9,
}
ACTIONS = [
    "squats", "lunges", "bicep_curls", "situps", "pushups",
    "tricep_extensions", "dumbbell_rows", "jumping_jacks",
    "dumbbell_shoulder_press", "lateral_shoulder_raises", "non_activity",
]
ACTION_INDEX = {label: index for index, label in enumerate(ACTIONS)}

# Human3.6M topology used by MM-Fit's lifted 3D pose (17 joints).
POSE_REGIONS = {
    "head": [9, 10],
    "upper_torso": [7, 8],
    "pelvis": [0, 1, 4],
    "left_arm": [11, 12, 13],
    "right_arm": [14, 15, 16],
    "left_leg": [4, 5, 6],
    "right_leg": [1, 2, 3],
}
MODALITIES = ("sw_r_acc", "sw_r_gyr", "eb_l_acc", "eb_l_gyr")


class TemporalBranch(nn.Module):
    def __init__(self, input_channels: int, hidden: int = 32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, hidden, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, dropout=0.2)

    def forward(self, sequence):
        encoded = self.cnn(sequence.transpose(1, 2)).transpose(1, 2)
        encoded, _ = self.lstm(encoded)
        return encoded


class MultimodalCnnLstm(nn.Module):
    """Two modality branches followed by a temporal late-fusion LSTM."""
    def __init__(self, n_classes: int, branch_hidden: int = 32, fusion_hidden: int = 64):
        super().__init__()
        self.pose = TemporalBranch(21, branch_hidden)
        self.imu = TemporalBranch(12, branch_hidden)
        self.fusion = nn.LSTM(branch_hidden * 2, fusion_hidden, num_layers=2,
                              batch_first=True, dropout=0.2)
        self.classifier = nn.Linear(fusion_hidden, n_classes)

    def forward(self, sequence):
        pose_features = self.pose(sequence[:, :, :21])
        imu_features = self.imu(sequence[:, :, 21:])
        fused, _ = self.fusion(torch.cat([pose_features, imu_features], dim=-1))
        return self.classifier(fused[:, -1])


class TcnBranch(nn.Module):
    def __init__(self, input_channels: int, hidden: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4), nn.ReLU(),
        )

    def forward(self, sequence):
        return self.network(sequence.transpose(1, 2)).transpose(1, 2)


class MultimodalTcnAttention(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 32):
        super().__init__()
        self.pose = TcnBranch(21, hidden)
        self.imu = TcnBranch(12, hidden)
        self.attention = nn.MultiheadAttention(hidden * 2, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden * 2)
        self.classifier = nn.Linear(hidden * 2, n_classes)

    def forward(self, sequence):
        encoded = torch.cat([self.pose(sequence[:, :, :21]), self.imu(sequence[:, :, 21:])], dim=-1)
        attended, _ = self.attention(encoded, encoded, encoded, need_weights=False)
        return self.classifier(self.norm(encoded + attended).mean(dim=1))


def fit_predict_cnn_lstm(x_train, y_train, x_test, window_steps, epochs, batch_size, learning_rate, n_classes):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_sequence = torch.from_numpy(x_train.reshape(-1, window_steps, 33)).float()
    test_sequence = torch.from_numpy(x_test.reshape(-1, window_steps, 33)).float()
    train_labels = torch.from_numpy(y_train).long()
    loader = DataLoader(TensorDataset(train_sequence, train_labels), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = MultimodalCnnLstm(n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    class_weights = len(y_train) / (n_classes * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    for epoch in range(epochs):
        model.train(); running_loss = 0.0
        for sequence, target in loader:
            sequence, target = sequence.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * len(target)
        history.append(running_loss / len(train_labels))
    model.eval(); chunks = []
    with torch.no_grad():
        for start in range(0, len(test_sequence), batch_size):
            chunks.append(model(test_sequence[start:start + batch_size].to(device)).argmax(1).cpu())
    return model.cpu(), torch.cat(chunks).numpy(), history


def fit_predict_tcn_attention(x_train, y_train, x_test, window_steps, epochs, batch_size,
                              learning_rate, n_classes):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_sequence = torch.from_numpy(x_train.reshape(-1, window_steps, 33)).float()
    test_sequence = torch.from_numpy(x_test.reshape(-1, window_steps, 33)).float()
    train_labels = torch.from_numpy(y_train).long()
    loader = DataLoader(TensorDataset(train_sequence, train_labels), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = MultimodalTcnAttention(n_classes).to(device)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    balanced = len(y_train) / (n_classes * np.maximum(counts, 1))
    class_weights = np.sqrt(balanced)
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    for epoch in range(epochs):
        model.train(); running_loss = 0.0
        for sequence, target in loader:
            sequence, target = sequence.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * len(target)
        history.append(running_loss / len(train_labels))
    model.eval(); chunks = []
    with torch.no_grad():
        for start in range(0, len(test_sequence), batch_size):
            chunks.append(model(test_sequence[start:start + batch_size].to(device)).argmax(1).cpu())
    return model.cpu(), torch.cat(chunks).numpy(), history


def median_by_bin(frame_ids: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    bins = np.floor(frame_ids.astype(np.float64) * FS / CAMERA_HZ).astype(np.int64)
    frame = pd.DataFrame(values)
    frame.insert(0, "bin", bins)
    return frame.groupby("bin", sort=True).median()


def regional_pose(path: Path) -> pd.DataFrame:
    pose = np.load(path, mmap_mode="r")
    frame_ids = np.asarray(pose[0, :, 0])
    points = np.moveaxis(np.asarray(pose[:, :, 1:]), 0, -1)  # time, 17, XYZ
    points = points - points[:, [0], :]  # translation invariance: pelvis/root at origin
    regions = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for joint_ids in POSE_REGIONS.values():
            regions.append(np.nanmedian(points[:, joint_ids, :], axis=1))
    return median_by_bin(frame_ids, np.concatenate(regions, axis=1))


def inertial(path: Path) -> pd.DataFrame:
    values = np.load(path, mmap_mode="r")
    return median_by_bin(values[:, 0], values[:, 2:5])


def interpolate_inside(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    return frame.interpolate(method="linear", limit=limit, limit_area="inside")


def load_labels(path: Path) -> list[tuple[float, float, str]]:
    labels = pd.read_csv(path, header=None, names=["start", "end", "repetitions", "label"])
    return [(float(row.start), float(row.end), str(row.label)) for row in labels.itertuples(index=False)]


def preprocess_workout(directory: Path) -> tuple[pd.DataFrame, dict]:
    workout = directory.name
    pose = regional_pose(directory / f"{workout}_pose_3d.npy")
    streams = [pose]
    for modality in MODALITIES:
        streams.append(inertial(directory / f"{workout}_{modality}.npy"))

    first = max(stream.index.min() for stream in streams)
    last = min(stream.index.max() for stream in streams)
    index = pd.RangeIndex(int(first), int(last) + 1, name="bin")
    pose = interpolate_inside(streams[0].reindex(index), limit=2)  # <= 0.5 s
    imus = [interpolate_inside(stream.reindex(index), limit=5) for stream in streams[1:]]  # <= 1.25 s
    values = pd.concat([pose, *imus], axis=1, ignore_index=True)
    values.columns = [f"f{i:02d}" for i in range(values.shape[1])]

    labels = np.full(len(index), "non_activity", dtype=object)
    end_frames = (index.to_numpy(dtype=np.float64) + 1) * CAMERA_HZ / FS
    for start, end, label in load_labels(directory / f"{workout}_labels.csv"):
        labels[(end_frames >= start) & (end_frames <= end)] = label
    values.insert(0, "label", labels)
    values.insert(0, "bin", index.to_numpy())
    report = {
        "workout": workout, "subject": SUBJECT_BY_WORKOUT[workout], "bins": len(values),
        "duration_seconds": len(values) / FS, "missing_rows_after_interpolation": int(values.iloc[:, 2:].isna().any(axis=1).sum()),
    }
    return values, report


def load_or_build(data_root: Path, cache: Path) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    cache.mkdir(parents=True, exist_ok=True)
    workouts, reports = {}, []
    for directory in sorted(data_root.glob("w[0-9][0-9]")):
        cached = cache / f"{directory.name}_4hz.pkl"
        report_file = cache / f"{directory.name}_report.json"
        if cached.exists() and report_file.exists():
            frame = pd.read_pickle(cached)
            report = json.loads(report_file.read_text(encoding="utf-8"))
        else:
            frame, report = preprocess_workout(directory)
            frame.to_pickle(cached)
            report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        workouts[directory.name] = frame
        reports.append(report)
        print(json.dumps(report), flush=True)
    missing = sorted(set(SUBJECT_BY_WORKOUT) - set(workouts))
    if missing:
        raise FileNotFoundError(f"Missing workout directories: {missing}")
    return workouts, reports


def windows_for(workout_ids: list[str], workouts: dict[str, pd.DataFrame], window_steps: int, stride_steps: int):
    x, rows = [], []
    for workout_id in workout_ids:
        frame = workouts[workout_id]
        features = frame.iloc[:, 2:].to_numpy(np.float32)
        labels = frame.label.to_numpy()
        bins = frame.bin.to_numpy()
        for end in range(window_steps - 1, len(frame), stride_steps):
            block = features[end - window_steps + 1:end + 1]
            if not np.isfinite(block).all():
                continue
            x.append(block.reshape(-1))
            rows.append({"subject": SUBJECT_BY_WORKOUT[workout_id], "workout": workout_id,
                         "end_bin": int(bins[end]), "label": labels[end]})
    return pd.DataFrame(rows), np.asarray(x, dtype=np.float32)


def metrics(y_true, y_pred, n_classes=len(ACTIONS)):
    labels = np.arange(n_classes)
    # An absent class that is also never predicted is a correct absence (F1=1).
    # sklearn's zero_division parameter cannot distinguish this from other 0/0 cases
    # when an explicit, fixed class list is supplied, so compute it directly.
    per_class_f1 = []
    for label in labels:
        true_positive = np.sum((y_true == label) & (y_pred == label))
        false_positive = np.sum((y_true != label) & (y_pred == label))
        false_negative = np.sum((y_true == label) & (y_pred != label))
        denominator = 2 * true_positive + false_positive + false_negative
        per_class_f1.append(1.0 if denominator == 0 else 2 * true_positive / denominator)
    return {
        "n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(per_class_f1)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def refresh_existing_metrics(output: Path, eligible_subjects: list[int] | None = None):
    """Recalculate saved LOSO metrics without retraining models."""
    prediction_file = output / "out_of_fold_predictions.csv"
    summary_file = output / "summary.json"
    folds_file = output / "fold_metrics.csv"
    if not (prediction_file.exists() and summary_file.exists() and folds_file.exists()):
        return False
    oof = pd.read_csv(prediction_file)
    folds = pd.read_csv(folds_file)
    if eligible_subjects is not None:
        oof = oof[oof.subject.isin(eligible_subjects)].reset_index(drop=True)
        folds = folds[folds.held_out_subject.isin(eligible_subjects)].reset_index(drop=True)
    for subject, group in oof.groupby("subject"):
        y_true = group.label.map(ACTION_INDEX).to_numpy()
        y_pred = group.prediction.map(ACTION_INDEX).to_numpy()
        result = metrics(y_true, y_pred)
        for key, value in result.items():
            folds.loc[folds.held_out_subject == subject, key] = value
    y_true = oof.label.map(ACTION_INDEX).to_numpy()
    y_pred = oof.prediction.map(ACTION_INDEX).to_numpy()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    summary["protocol"] = f"LOSO over {len(folds)} eligible subjects; incomplete-class subjects excluded"
    summary["evaluated_subjects"] = folds.held_out_subject.astype(int).tolist()
    summary["absent_class_rule"] = "F1=1 when class is absent from truth and predictions; F1=0 if falsely predicted"
    summary["macro_average_across_subjects"] = {
        key: float(folds[key].mean()) for key in ("accuracy", "macro_f1", "balanced_accuracy")}
    summary["std_across_subjects"] = {
        key: float(folds[key].std(ddof=1)) for key in ("accuracy", "macro_f1", "balanced_accuracy")}
    summary["pooled_out_of_fold"] = metrics(y_true, y_pred)
    summary["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=np.arange(len(ACTIONS))).tolist()
    folds.to_csv(folds_file, index=False)
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Refreshed metrics in {output}", flush=True)
    return True


def evaluate(workouts, output_root: Path, window_seconds: float, stride_seconds: float,
             held_out_subjects: list[int], model_name: str, svm_c: float, class_balance: str,
             epochs: int, batch_size: int, learning_rate: float, include_idle: bool):
    window_steps, stride_steps = round(window_seconds * FS), round(stride_seconds * FS)
    output = output_root / f"{window_seconds:g}s_window_{stride_seconds:g}s_stride"
    output.mkdir(parents=True, exist_ok=True)
    active_actions = ACTIONS if include_idle else ACTIONS[:-1]
    action_index = {label: index for index, label in enumerate(active_actions)}
    fold_rows, predictions = [], []
    all_ids = sorted(workouts)
    for held_out in held_out_subjects:
        train_ids = [wid for wid in all_ids if SUBJECT_BY_WORKOUT[wid] != held_out]
        test_ids = [wid for wid in all_ids if SUBJECT_BY_WORKOUT[wid] == held_out]
        train_frame, x_train = windows_for(train_ids, workouts, window_steps, stride_steps)
        test_frame, x_test = windows_for(test_ids, workouts, window_steps, stride_steps)
        if not include_idle:
            train_keep = train_frame.label.ne("non_activity").to_numpy()
            test_keep = test_frame.label.ne("non_activity").to_numpy()
            train_frame, x_train = train_frame.loc[train_keep].reset_index(drop=True), x_train[train_keep]
            test_frame, x_test = test_frame.loc[test_keep].reset_index(drop=True), x_test[test_keep]

        # Channel normalization is fitted on training windows only, then broadcast through time.
        channels = x_train.shape[1] // window_steps
        train_sequence = x_train.reshape(-1, window_steps, channels)
        mean = train_sequence.reshape(-1, channels).mean(0)
        std = train_sequence.reshape(-1, channels).std(0)
        std[std < 1e-6] = 1.0
        x_train = ((train_sequence - mean) / std).reshape(len(x_train), -1)
        x_test = ((x_test.reshape(-1, window_steps, channels) - mean) / std).reshape(len(x_test), -1)
        y_train = train_frame.label.map(action_index).to_numpy()
        y_test = test_frame.label.map(action_index).to_numpy()

        if class_balance == "balanced":
            sample_weight = compute_sample_weight("balanced", y_train)
        elif class_balance == "sqrt_balanced":
            sample_weight = np.sqrt(compute_sample_weight("balanced", y_train))
            sample_weight /= sample_weight.mean()
        else:
            sample_weight = np.ones(len(y_train), dtype=np.float64)
        if model_name == "xgboost":
            model = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.6, min_child_weight=4, reg_alpha=0.1, reg_lambda=2,
                objective="multi:softprob", num_class=len(active_actions), tree_method="hist",
                random_state=SEED, n_jobs=-1, eval_metric="mlogloss",
            )
            model.fit(x_train, y_train, sample_weight=sample_weight, verbose=False)
            prediction = model.predict(x_test).astype(int)
            model.save_model(output / f"model_subject_{held_out}.json")
        elif model_name == "linear_svm":
            # Linear SVM trained with a scalable stochastic hinge-loss solver.
            # alpha = 1/(C*n) follows the usual C/regularisation correspondence.
            model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / (svm_c * len(y_train)),
                                  max_iter=2000, tol=1e-4, average=True, random_state=SEED)
            model.fit(x_train, y_train, sample_weight=sample_weight)
            prediction = model.predict(x_test).astype(int)
            joblib.dump({"model": model, "mean": mean, "std": std},
                        output / f"model_subject_{held_out}.joblib", compress=3)
        elif model_name == "cnn_lstm":
            model, prediction, history = fit_predict_cnn_lstm(
                x_train, y_train, x_test, window_steps, epochs, batch_size, learning_rate,
                len(active_actions))
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                        "history": history, "window_steps": window_steps},
                       output / f"model_subject_{held_out}.pt")
        else:
            model, prediction, history = fit_predict_tcn_attention(
                x_train, y_train, x_test, window_steps, epochs, batch_size, learning_rate,
                len(active_actions))
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                        "history": history, "window_steps": window_steps},
                       output / f"model_subject_{held_out}.pt")
        result = metrics(y_test, prediction, len(active_actions))
        fold_rows.append({"held_out_subject": held_out, "test_workouts": ",".join(test_ids),
                          "n_train_windows": len(train_frame), **result})
        test_frame["prediction"] = [active_actions[i] for i in prediction]
        predictions.append(test_frame)
        print(json.dumps(fold_rows[-1]), flush=True)

    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(predictions, ignore_index=True)
    y_true = oof.label.map(action_index).to_numpy()
    y_pred = oof.prediction.map(action_index).to_numpy()
    summary = {
        "protocol": f"LOSO over {len(held_out_subjects)} eligible subjects; every workout from held-out participant is test",
        "model": model_name,
        "include_idle": include_idle,
        "model_parameters": ({"solver": "SGD hinge-loss linear SVM", "C_equivalent": svm_c,
                              "class_weighting": class_balance} if model_name == "linear_svm" else
                             ({"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05}
                              if model_name == "xgboost" else
                              {"pose_branch": "2 CNN + 2 LSTM", "imu_branch": "2 CNN + 2 LSTM",
                               "fusion": "2 LSTM", "epochs": epochs, "batch_size": batch_size,
                               "learning_rate": learning_rate, "class_weighting": "balanced"}
                              if model_name == "cnn_lstm" else
                              {"pose_branch": "3-layer dilated TCN", "imu_branch": "3-layer dilated TCN",
                               "fusion": "4-head temporal self-attention + mean pooling",
                               "epochs": epochs, "batch_size": batch_size,
                               "learning_rate": learning_rate, "class_weighting": "sqrt_balanced"})),
        "evaluated_subjects": held_out_subjects,
        "window_seconds": window_seconds, "stride_seconds": stride_seconds, "sampling_hz": FS,
        "modalities": ["right Mobvoi smartwatch ACC+GYR", "left earbud ACC+GYR", "regional 3D pose"],
        "pose_regions": POSE_REGIONS, "label_at": "window endpoint", "n_classes": len(active_actions),
        "classes": active_actions, "macro_average_across_subjects": {
            key: float(folds[key].mean()) for key in ("accuracy", "macro_f1", "balanced_accuracy")},
        "std_across_subjects": {
            key: float(folds[key].std(ddof=1)) for key in ("accuracy", "macro_f1", "balanced_accuracy")},
        "pooled_out_of_fold": metrics(y_true, y_pred, len(active_actions)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(len(active_actions))).tolist(),
    }
    folds.to_csv(output / "fold_metrics.csv", index=False)
    oof.to_csv(output / "out_of_fold_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=root / "data2/mm-fit")
    parser.add_argument("--window-seconds", type=float, nargs="+", default=[5.0, 10.0])
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--refresh-existing", action="store_true")
    parser.add_argument("--held-out-subjects", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--model", choices=["xgboost", "linear_svm", "cnn_lstm", "tcn_attention"],
                        default="xgboost")
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--exclude-idle", action="store_true")
    args = parser.parse_args()
    cache = root / "outputs/mmfit/cache_4hz"
    if args.rebuild_cache and cache.exists():
        for path in cache.glob("*"):
            path.unlink()
    workouts, reports = load_or_build(args.data, cache)
    class_balance = "sqrt_balanced" if args.model == "linear_svm" else "balanced"
    idle_suffix = "_no_idle" if args.exclude_idle else ""
    output = root / f"outputs/mmfit/loso_{args.model}_lowfreq{idle_suffix}"
    output.mkdir(parents=True, exist_ok=True)
    if args.refresh_existing:
        for directory in output.glob("*s_window_*s_stride"):
            refresh_existing_metrics(directory, args.held_out_subjects)
        return
    pd.DataFrame(reports).to_csv(output / "preprocessing_report.csv", index=False)
    summaries = [evaluate(workouts, output, window, args.stride_seconds, args.held_out_subjects,
                          args.model, args.svm_c, class_balance, args.epochs, args.batch_size,
                          args.learning_rate, not args.exclude_idle)
                 for window in args.window_seconds]
    (output / "comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
