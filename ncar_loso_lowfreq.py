"""Symmetric LOSO for low-frequency multimodal NCAR/CARECOM recognition.

Inputs are median-aggregated at 4 Hz: seven 3-D anatomical centroids, acceleration,
and the reconstructed Meditag x/y stream. Windows never cross 60-second
scene boundaries. All normalization is fitted on training subjects per fold.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

FS, STEPS, SEED = 4, 240, 123
POSE_DIMS, ACC_DIMS, MEDI_DIMS = 21, 3, 2
TOTAL_DIMS = POSE_DIMS + ACC_DIMS + MEDI_DIMS
TIME_COLUMNS = {"segment_id", "time_elapsed"}
LABELS = [2, 3, 4, 6, 9, 12]
LABEL_INDEX = {label: index for index, label in enumerate(LABELS)}
REGIONS = {
    "head": [0, 1, 2], "upper_torso": [3, 10, 11, 12], "pelvis": [13, 19],
    "left_arm_hand": [4, 5, 6], "right_arm_hand": [7, 8, 9],
    "left_leg": [14, 15, 16, 17, 18, 25, 26],
    "right_leg": [20, 21, 22, 23, 24, 27, 28],
}
LABEL_NAMES = {
    2: "Vital signs measurements", 3: "Blood collection",
    4: "Blood glucose measurement", 6: "Indwelling drip retention and connection",
    9: "Oral care", 12: "Diaper exchange and cleaning",
}


def to_seconds(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= .95:
        return numeric.to_numpy(np.float64)
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds().to_numpy(np.float64)


def interpolate_short_internal(values: np.ndarray, max_gap_steps: int):
    result = values.copy().astype(np.float32)
    for feature in range(result.shape[1]):
        column = result[:, feature]; missing = ~np.isfinite(column)
        boundaries = np.flatnonzero(np.r_[True, missing[1:] != missing[:-1], True])
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            if (missing[start] and stop - start <= max_gap_steps and start > 0
                    and stop < len(column) and np.isfinite(column[start - 1])
                    and np.isfinite(column[stop])):
                column[start:stop] = np.interp(np.arange(start, stop), [start - 1, stop],
                                               [column[start - 1], column[stop]])
    valid = np.isfinite(result)
    return result, valid, int(np.sum(valid & ~np.isfinite(values)))


def reconstruct_location(group: pd.DataFrame, tag_id: str):
    tag = group[group.tag_id.astype(str) == tag_id]
    if tag.empty:
        return np.full((STEPS, 2), np.nan, np.float32), np.zeros((STEPS, 2), bool), 0
    xy = tag[["x", "y"]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    row_time = np.linspace(0, 60, len(xy), endpoint=False)
    grid = np.arange(STEPS, dtype=np.float64) / FS
    result = np.full((STEPS, 2), np.nan, np.float32)
    for feature in range(2):
        valid = np.isfinite(xy[:, feature])
        if valid.sum() >= 2:
            result[:, feature] = np.interp(grid, row_time[valid], xy[valid, feature],
                                           left=np.nan, right=np.nan)
    return result, np.isfinite(result), len(tag)


def bin_median(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """NaN-aware median in fixed 250-ms bins over [0, 60)."""
    result = np.full((STEPS, values.shape[1]), np.nan, np.float32)
    bins = np.floor(times * FS).astype(np.int64)
    valid_bins = bins[(bins >= 0) & (bins < STEPS)]
    for index in np.unique(valid_bins):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result[index] = np.nanmedian(values[bins == index], axis=0)
    return result


def regional(raw: np.ndarray) -> np.ndarray:
    points = raw.reshape(STEPS, 29, 3)
    outputs = []
    for markers in REGIONS.values():
        block = points[:, markers]
        present = np.isfinite(block).all(2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centroid = np.nanmean(block, axis=1)
        centroid[present.sum(1) < math.ceil(len(markers) / 2)] = np.nan
        outputs.append(centroid)
    return np.concatenate(outputs, axis=1).astype(np.float32)


class TcnBranch(nn.Module):
    def __init__(self, channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4), nn.ReLU())

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class NcarTcnAttention(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.pose = TcnBranch(POSE_DIMS)
        self.sensors = TcnBranch(ACC_DIMS + MEDI_DIMS)
        self.attention = nn.MultiheadAttention(64, 4, dropout=.1, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        encoded = torch.cat([self.pose(x[:, :, :POSE_DIMS]),
                             self.sensors(x[:, :, POSE_DIMS:])], dim=-1)
        attended, _ = self.attention(encoded, encoded, encoded, need_weights=False)
        return self.classifier(self.norm(encoded + attended).mean(1))


def fit_tcn(x_train, y_train, x_test, epochs, batch_size, learning_rate):
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x = torch.from_numpy(x_train).float()
    test_x = torch.from_numpy(x_test).float()
    train_y = torch.from_numpy(y_train).long()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    model = NcarTcnAttention(len(LABELS)).to(device)
    balanced = len(y_train) / (len(LABELS) * np.maximum(np.bincount(y_train, minlength=len(LABELS)), 1))
    weights = np.sqrt(balanced); weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    for _ in range(epochs):
        model.train(); total = 0.0
        for sequence, target in loader:
            sequence, target = sequence.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(sequence), target); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += loss.item() * len(target)
        history.append(total / len(train_y))
    model.eval(); predictions = []
    with torch.no_grad():
        for start in range(0, len(test_x), batch_size):
            predictions.append(model(test_x[start:start + batch_size].to(device)).argmax(1).cpu())
    return model.cpu(), torch.cat(predictions).numpy(), history


def score(y, prediction):
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, labels=range(len(LABELS)), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction))}


def build_features(root: Path):
    cache_path = root / "data/processed/ncar_median_4hz_regions_acc_meditag.npz"
    labels = pd.concat([pd.read_csv(root / "data/train/activities_train.csv").assign(source="train"),
                        pd.read_csv(root / "data/activities_test.csv").assign(source="test")], ignore_index=True)
    acceleration = pd.concat([pd.read_csv(root / "data/train/accelerometer_train.csv"),
                              pd.read_csv(root / "data/test/accelerometer_test.csv")], ignore_index=True)
    acceleration_groups = {int(k): g for k, g in acceleration.groupby("segment_id")}
    if cache_path.exists():
        cached = np.load(cache_path)
        ids = cached["segment_ids"].astype(int)
        stacked = cached["features"]
        features = {int(sid): stacked[i] for i, sid in enumerate(ids)}
        indexed = labels.set_index("segment_id")
        metadata = pd.DataFrame({"segment_id": ids,
            "subject_id": [int(indexed.loc[sid, "subject"]) for sid in ids],
            "label": [int(indexed.loc[sid, "activity_id"]) for sid in ids]})
        return metadata, features, str(cached["selected_tag"].item())
    retained = []
    for row in labels.itertuples(index=False):
        sid = int(row.segment_id)
        if sid not in acceleration_groups:
            continue
        mocap_path = root / "data" / row.source / "mocap" / f"segment{sid}.csv"
        mocap_times = to_seconds(pd.read_csv(mocap_path, usecols=["time_elapsed"]).time_elapsed)
        acc_times = to_seconds(acceleration_groups[sid].time_elapsed)
        if (np.nanmin(mocap_times) <= 2 and np.nanmax(mocap_times) >= 58
                and np.nanmin(acc_times) <= 2 and np.nanmax(acc_times) >= 58):
            retained.append({"segment_id": sid, "subject_id": int(row.subject),
                             "label": int(row.activity_id)})
    strict = pd.DataFrame(retained)
    lookup = labels.set_index("segment_id")
    meditag_train = pd.read_csv(root / "data/train/meditag_train.csv")
    selected_tag = str(meditag_train.groupby("tag_id").size().idxmax())
    meditag = pd.concat([meditag_train, pd.read_csv(root / "data/test/meditag_test.csv")], ignore_index=True)
    meditag_groups = {int(k): g for k, g in meditag.groupby("segment_id")}
    features = {}
    for number, sid in enumerate(strict.segment_id.astype(int), 1):
        row = lookup.loc[sid]
        mocap = pd.read_csv(root / "data" / row.source / "mocap" / f"segment{sid}.csv")
        columns = [column for column in mocap if column not in TIME_COLUMNS]
        skeleton = bin_median(to_seconds(mocap.time_elapsed), mocap[columns].to_numpy(np.float32))
        skeleton, _, _ = interpolate_short_internal(skeleton, 2)
        pose = regional(skeleton)
        acc_group = acceleration_groups[sid]
        acc = bin_median(to_seconds(acc_group.time_elapsed), acc_group[["x", "y", "z"]].to_numpy(np.float32))
        acc, _, _ = interpolate_short_internal(acc, 5)
        med, med_valid, _ = reconstruct_location(meditag_groups[sid], selected_tag)
        med[~med_valid] = np.nan
        features[sid] = np.concatenate([pose, acc, med], axis=1).astype(np.float32)
        if number % 50 == 0:
            print(json.dumps({"preprocessed_segments": number, "total": len(strict)}), flush=True)
    metadata = strict[["segment_id", "subject_id", "label"]].copy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_ids = metadata.segment_id.astype(int).to_numpy()
    np.savez_compressed(cache_path, segment_ids=ordered_ids,
                        features=np.stack([features[int(sid)] for sid in ordered_ids]),
                        selected_tag=np.asarray(selected_tag))
    return metadata, features, selected_tag


def make_windows(subjects, metadata, features, window, stride):
    arrays, rows = [], []
    for subject in subjects:
        for row in metadata[metadata.subject_id == subject].sort_values("segment_id").itertuples(index=False):
            stream = features[int(row.segment_id)]
            for end in range(window - 1, STEPS, stride):
                arrays.append(stream[end-window+1:end+1])
                rows.append({"subject_id": int(subject), "segment_id": int(row.segment_id),
                             "end_index": end, "label": int(row.label)})
    return pd.DataFrame(rows), np.asarray(arrays, np.float32)


def main():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["xgboost", "linear_svm", "tcn_attention"], required=True)
    parser.add_argument("--window-seconds", type=float, choices=[10.0, 15.0, 20.0], required=True)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    metadata, raw_features, selected_tag = build_features(root)
    subjects = sorted(metadata.subject_id.unique().astype(int).tolist())
    window, stride = round(args.window_seconds * FS), round(args.stride_seconds * FS)
    output = root / "outputs/metrics" / "ncar_loso_lowfreq" / args.model / f"{args.window_seconds:g}s_window_{args.stride_seconds:g}s_stride"
    output.mkdir(parents=True, exist_ok=True)
    fold_rows, oof = [], []
    for held_out in subjects:
        train_subjects = [s for s in subjects if s != held_out]
        train_ids = metadata.loc[metadata.subject_id.isin(train_subjects), "segment_id"].astype(int)
        fit = np.concatenate([raw_features[sid] for sid in train_ids])
        mean, std = np.nanmean(fit, axis=0), np.nanstd(fit, axis=0); std[std < 1e-6] = 1
        normalized = {sid: ((values - mean) / std).astype(np.float32) for sid, values in raw_features.items()}
        train_frame, x_train = make_windows(train_subjects, metadata, normalized, window, stride)
        test_frame, x_test = make_windows([held_out], metadata, normalized, window, stride)
        y_train = train_frame.label.map(LABEL_INDEX).to_numpy(); y_test = test_frame.label.map(LABEL_INDEX).to_numpy()
        if args.model == "xgboost":
            model = XGBClassifier(n_estimators=133, max_depth=4, learning_rate=.05, subsample=.8,
                colsample_bytree=.5, min_child_weight=4, reg_alpha=.1, reg_lambda=2,
                objective="multi:softprob", num_class=len(LABELS), tree_method="hist",
                random_state=SEED, n_jobs=-1, eval_metric="mlogloss")
            model.fit(x_train.reshape(len(x_train), -1), y_train,
                      sample_weight=compute_sample_weight("balanced", y_train), verbose=False)
            prediction = model.predict(x_test.reshape(len(x_test), -1))
            model.save_model(output / f"model_subject_{held_out}.json")
        elif args.model == "linear_svm":
            balanced = compute_sample_weight("balanced", y_train); weights = np.sqrt(balanced)
            model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0/(len(y_train)), max_iter=5000,
                                  tol=1e-4, random_state=SEED, average=True)
            model.fit(np.nan_to_num(x_train).reshape(len(x_train), -1), y_train, sample_weight=weights)
            prediction = model.predict(np.nan_to_num(x_test).reshape(len(x_test), -1))
            joblib.dump(model, output / f"model_subject_{held_out}.joblib")
        else:
            model, prediction, history = fit_tcn(np.nan_to_num(x_train), y_train, np.nan_to_num(x_test),
                                                  args.epochs, args.batch_size, args.learning_rate)
            torch.save({"state_dict": model.state_dict(), "history": history}, output / f"model_subject_{held_out}.pt")
        result = score(y_test, prediction)
        fold_rows.append({"held_out_subject": held_out, "n_train_windows": len(x_train), **result})
        test_frame["prediction"] = [LABELS[int(i)] for i in prediction]; oof.append(test_frame)
        print(json.dumps(fold_rows[-1]), flush=True)
    folds = pd.DataFrame(fold_rows); predictions = pd.concat(oof, ignore_index=True)
    folds.to_csv(output / "fold_metrics.csv", index=False); predictions.to_csv(output / "out_of_fold_predictions.csv", index=False)
    y = predictions.label.map(LABEL_INDEX).to_numpy(); pred = predictions.prediction.map(LABEL_INDEX).to_numpy()
    summary = {"protocol": "symmetric 8-fold LOSO; 7 train subjects / 1 test subject",
        "model": args.model, "window_seconds": args.window_seconds, "stride_seconds": args.stride_seconds,
        "sampling_hz": FS, "aggregation": "median", "include_idle_null": False,
        "modalities": ["7 regional 3D centroids (21 channels)", "acceleration (3 channels)",
                       "reconstructed Meditag x/y (2 channels)"],
        "meditag_selected_tag": selected_tag,
        "normalization": "per-channel mean/std fitted on seven training subjects per fold; missing values become zero after normalization for SVM/TCN",
        "scene_policy": "windows remain within each known 60-second activity segment",
        "classes": [LABEL_NAMES[x] for x in LABELS],
        "macro_average_across_subjects": {m: float(folds[m].mean()) for m in ["accuracy", "macro_f1", "balanced_accuracy"]},
        "std_across_subjects": {m: float(folds[m].std(ddof=1)) for m in ["accuracy", "macro_f1", "balanced_accuracy"]},
        "pooled_out_of_fold": score(y, pred),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
