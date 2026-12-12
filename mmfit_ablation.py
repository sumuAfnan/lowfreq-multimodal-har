"""MM-Fit ablations for the ABC 2027 revision (R2-1, R2-2, R2-3, R4-1, R4-2).

Each run changes ONE factor and keeps everything else identical to the frozen
protocol of mmfit_loso_lowfreq.py: same seven LOSO subjects, causal windows
labelled at the endpoint, 5 s stride, train-only standardisation, class
weighting, hyper-parameters and seed. With the defaults below the script
reproduces the published 4 Hz / seven-region numbers (Table III), which is the
first thing to check.

Factors
  --fs                   output rate in Hz; 30 = native camera rate (no temporal compression)
  --aggregation          median   : channel-wise median of every bin (paper)
                         decimate : first raw sample of every bin, i.e. what a sensor that
                                    really samples at --fs would deliver (no anti-aliasing)
  --pose-representation  full     : 16 root-relative joints (48 ch, no spatial compression)
                         regions7 : paper (21 ch)
                         regions5 : head+torso, L/R arm, L/R leg (15 ch)
                         regions3 : head+torso, arms, legs (9 ch)
  --joint-reducer        median   : as in mmfit_loso_lowfreq.py (median of the joints)
                         mean     : true centroid, as the paper text describes
  --modalities           any of: pose, sw (smartwatch ACC+GYR), eb (earbud ACC+GYR)
  --include-idle         keep the non_activity class (R2-3)

Example (Windows PowerShell)
  python NCAR\\mmfit_ablation.py --model xgboost --fs 8 --aggregation decimate
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ablation_common import fit_predict_tcn, summarise_folds, timed_predict
from mmfit_loso_lowfreq import (ACTIONS, CAMERA_HZ, MODALITIES, POSE_REGIONS, SEED,
                                SUBJECT_BY_WORKOUT, load_labels, metrics)

POSE_REPRESENTATIONS = {
    "full": {f"joint_{j:02d}": [j] for j in range(1, 17)},   # joint 0 is the origin after centring
    "regions7": POSE_REGIONS,
    "regions5": {"head_torso": [7, 8, 9, 10], "left_arm": [11, 12, 13], "right_arm": [14, 15, 16],
                 "left_leg": [4, 5, 6], "right_leg": [1, 2, 3]},
    "regions3": {"head_torso": [7, 8, 9, 10], "arms": [11, 12, 13, 14, 15, 16],
                 "legs": [1, 2, 3, 4, 5, 6]},
}
GROUP_PREFIXES = {"pose": ("pose_",), "sw": ("sw_r_acc_", "sw_r_gyr_"), "eb": ("eb_l_acc_", "eb_l_gyr_")}
GROUP_ORDER = ("pose", "sw", "eb")
DEFAULT_SUBJECTS = [0, 1, 2, 4, 5, 6, 7]
NATIVE_POSE_CHANNELS = 17 * 3
METRICS = ("accuracy", "macro_f1", "balanced_accuracy")


def bin_frames(frame_ids, values, fs: float, aggregation: str) -> pd.DataFrame:
    frame = pd.DataFrame(values)
    frame.insert(0, "bin", np.floor(np.asarray(frame_ids, np.float64) * fs / CAMERA_HZ).astype(np.int64))
    if aggregation == "median":
        return frame.groupby("bin", sort=True).median()
    # decimate: keep the first raw sample that falls inside each bin
    frame = frame.sort_values("bin", kind="stable")
    return frame.drop_duplicates("bin", keep="first").set_index("bin").sort_index()


def pose_stream(path: Path, fs, aggregation, representation, reducer) -> pd.DataFrame:
    pose = np.load(path, mmap_mode="r")
    frame_ids = np.asarray(pose[0, :, 0])
    points = np.moveaxis(np.asarray(pose[:, :, 1:]), 0, -1)          # time, 17, XYZ
    points = points - points[:, [0], :]                               # root-relative, as in the paper
    reduce = np.nanmedian if reducer == "median" else np.nanmean
    parts = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for joints in POSE_REPRESENTATIONS[representation].values():
            parts.append(reduce(points[:, joints, :], axis=1))
    return bin_frames(frame_ids, np.concatenate(parts, axis=1), fs, aggregation)


def preprocess_workout(directory: Path, cfg: dict):
    workout, fs = directory.name, cfg["fs"]
    streams = {"pose": pose_stream(directory / f"{workout}_pose_3d.npy", fs, cfg["aggregation"],
                                   cfg["pose_representation"], cfg["joint_reducer"])}
    native_hz = {}
    for modality in MODALITIES:
        raw = np.load(directory / f"{workout}_{modality}.npy", mmap_mode="r")
        frames = np.asarray(raw[:, 0], np.float64)
        span = max((frames.max() - frames.min()) / CAMERA_HZ, 1e-9)
        native_hz[modality] = float(len(raw) / span)
        streams[modality] = bin_frames(raw[:, 0], np.asarray(raw[:, 2:5]), fs, cfg["aggregation"])

    first = max(s.index.min() for s in streams.values())
    last = min(s.index.max() for s in streams.values())
    index = pd.RangeIndex(int(first), int(last) + 1, name="bin")
    pose_limit, imu_limit = max(1, round(0.5 * fs)), max(1, round(1.25 * fs))
    blocks = []
    for name, stream in streams.items():
        block = stream.reindex(index).interpolate(method="linear", limit=pose_limit if name == "pose" else imu_limit,
                                                  limit_area="inside")
        block.columns = [f"{name}_{i}" for i in range(block.shape[1])]
        blocks.append(block)
    values = pd.concat(blocks, axis=1).reset_index(drop=True)

    labels = np.full(len(index), "non_activity", dtype=object)
    end_frames = (index.to_numpy(dtype=np.float64) + 1) * CAMERA_HZ / fs
    for start, end, label in load_labels(directory / f"{workout}_labels.csv"):
        labels[(end_frames >= start) & (end_frames <= end)] = label
    values.insert(0, "label", labels)
    values.insert(0, "bin", index.to_numpy())
    report = {"workout": workout, "subject": SUBJECT_BY_WORKOUT[workout], "bins": len(values),
              "duration_seconds": len(values) / fs, "native_imu_hz": native_hz,
              "missing_rows_after_interpolation": int(values.iloc[:, 2:].isna().any(axis=1).sum())}
    return values, report


def cache_tag(cfg):
    return f"{cfg['fs']:g}hz_{cfg['aggregation']}_{cfg['pose_representation']}_{cfg['joint_reducer']}"


def load_or_build(data_root: Path, cache_root: Path, cfg: dict, rebuild: bool):
    cache = cache_root / cache_tag(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    workouts, reports = {}, []
    for directory in sorted(data_root.glob("w[0-9][0-9]")):
        frame_file, report_file = cache / f"{directory.name}.pkl", cache / f"{directory.name}.json"
        if frame_file.exists() and report_file.exists() and not rebuild:
            frame = pd.read_pickle(frame_file)
            report = json.loads(report_file.read_text(encoding="utf-8"))
        else:
            frame, report = preprocess_workout(directory, cfg)
            frame.to_pickle(frame_file)
            report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        workouts[directory.name] = frame
        reports.append(report)
    missing = sorted(set(SUBJECT_BY_WORKOUT) - set(workouts))
    if missing:
        raise FileNotFoundError(f"Missing workout directories: {missing}")
    return workouts, reports


def select_columns(columns, modalities):
    selected = []
    for group in GROUP_ORDER:
        if group in modalities:
            selected += [c for c in columns if str(c).startswith(GROUP_PREFIXES[group])]
    return selected


def windows_for(workout_ids, workouts, columns, window_steps, stride_steps):
    """Windows are kept only if ALL channels are finite, so every modality subset
    is evaluated on exactly the same windows (fair modality ablation)."""
    x, rows = [], []
    for workout_id in workout_ids:
        frame = workouts[workout_id]
        everything = frame.iloc[:, 2:].to_numpy(np.float32)
        values = frame[columns].to_numpy(np.float32)
        labels, bins = frame.label.to_numpy(), frame.bin.to_numpy()
        for end in range(window_steps - 1, len(frame), stride_steps):
            if not np.isfinite(everything[end - window_steps + 1:end + 1]).all():
                continue
            x.append(values[end - window_steps + 1:end + 1])
            rows.append({"subject": SUBJECT_BY_WORKOUT[workout_id], "workout": workout_id,
                         "end_bin": int(bins[end]), "label": labels[end]})
    shape = (0, window_steps, len(columns))
    return pd.DataFrame(rows), (np.asarray(x, np.float32) if x else np.zeros(shape, np.float32))


def run_tag(args):
    modalities = "+".join(g for g in GROUP_ORDER if g in args.modalities)
    idle = "with_idle" if args.include_idle else "no_idle"
    return (f"{args.model}_{args.fs:g}hz_{args.aggregation}_{args.pose_representation}-{args.joint_reducer}"
            f"_{modalities}_{idle}_{args.window_seconds:g}s")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=root / "data2/mm-fit")
    parser.add_argument("--model", choices=["xgboost", "linear_svm", "tcn_attention"], default="xgboost")
    parser.add_argument("--fs", type=float, default=4.0)
    parser.add_argument("--aggregation", choices=["median", "decimate"], default="median")
    parser.add_argument("--pose-representation", choices=list(POSE_REPRESENTATIONS), default="regions7")
    parser.add_argument("--joint-reducer", choices=["median", "mean"], default="median")
    parser.add_argument("--modalities", nargs="+", choices=list(GROUP_ORDER), default=list(GROUP_ORDER))
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--held-out-subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--include-idle", action="store_true")
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-root", type=Path, default=root / "outputs/mmfit/ablation")
    args = parser.parse_args()
    if not 0 < args.fs <= CAMERA_HZ:
        raise ValueError(f"--fs must be in (0, {CAMERA_HZ:g}]: pose is only available at the camera rate")

    output = args.output_root / run_tag(args)
    if args.skip_existing and (output / "summary.json").exists():
        print(f"skip existing {output}"); return
    output.mkdir(parents=True, exist_ok=True)
    cfg = {"fs": args.fs, "aggregation": args.aggregation, "pose_representation": args.pose_representation,
           "joint_reducer": args.joint_reducer}
    workouts, reports = load_or_build(args.data, root / "outputs/mmfit/ablation_cache", cfg, args.rebuild_cache)
    columns = select_columns(next(iter(workouts.values())).columns, args.modalities)
    n_pose = sum(str(c).startswith("pose_") for c in columns)
    splits = [n for n in (n_pose, len(columns) - n_pose) if n]       # pose branch, IMU branch
    active = ACTIONS if args.include_idle else ACTIONS[:-1]
    index = {label: i for i, label in enumerate(active)}
    window_steps, stride_steps = max(1, round(args.window_seconds * args.fs)), max(1, round(args.stride_seconds * args.fs))

    fold_rows, predictions, parameters = [], [], None
    all_ids = sorted(workouts)
    for held_out in args.held_out_subjects:
        train_ids = [w for w in all_ids if SUBJECT_BY_WORKOUT[w] != held_out]
        test_ids = [w for w in all_ids if SUBJECT_BY_WORKOUT[w] == held_out]
        train_frame, x_train = windows_for(train_ids, workouts, columns, window_steps, stride_steps)
        test_frame, x_test = windows_for(test_ids, workouts, columns, window_steps, stride_steps)
        if not args.include_idle:
            keep_train = train_frame.label.ne("non_activity").to_numpy()
            keep_test = test_frame.label.ne("non_activity").to_numpy()
            train_frame, x_train = train_frame.loc[keep_train].reset_index(drop=True), x_train[keep_train]
            test_frame, x_test = test_frame.loc[keep_test].reset_index(drop=True), x_test[keep_test]
        channels = x_train.shape[2]
        mean = x_train.reshape(-1, channels).mean(0)
        std = x_train.reshape(-1, channels).std(0); std[std < 1e-6] = 1.0
        x_train, x_test = (x_train - mean) / std, (x_test - mean) / std
        y_train = train_frame.label.map(index).to_numpy()
        y_test = test_frame.label.map(index).to_numpy()

        if args.model == "xgboost":
            model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.6, min_child_weight=4, reg_alpha=0.1, reg_lambda=2,
                                  objective="multi:softprob", num_class=len(active), tree_method="hist",
                                  random_state=SEED, n_jobs=-1, eval_metric="mlogloss")
            model.fit(x_train.reshape(len(x_train), -1), y_train,
                      sample_weight=compute_sample_weight("balanced", y_train), verbose=False)
            prediction, ms = timed_predict(model, x_test.reshape(len(x_test), -1))
        elif args.model == "linear_svm":
            weights = np.sqrt(compute_sample_weight("balanced", y_train)); weights /= weights.mean()
            model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / (args.svm_c * len(y_train)),
                                  max_iter=2000, tol=1e-4, average=True, random_state=SEED)
            model.fit(x_train.reshape(len(x_train), -1), y_train, sample_weight=weights)
            prediction, ms = timed_predict(model, x_test.reshape(len(x_test), -1))
            parameters = int(model.coef_.size + model.intercept_.size)
        else:
            prediction, ms, _, parameters = fit_predict_tcn(x_train, y_train, x_test, splits, len(active),
                                                            args.epochs, args.batch_size, args.learning_rate)
        result = metrics(y_test, prediction, len(active))
        fold_rows.append({"held_out_subject": held_out, "n_train_windows": len(train_frame),
                          "n_test_windows": len(test_frame), "inference_ms_per_window": ms, **result})
        test_frame["prediction"] = [active[int(i)] for i in prediction]
        predictions.append(test_frame)
        print(json.dumps(fold_rows[-1]), flush=True)

    folds, oof = pd.DataFrame(fold_rows), pd.concat(predictions, ignore_index=True)
    y_true, y_pred = oof.label.map(index).to_numpy(), oof.prediction.map(index).to_numpy()
    mean_scores, sd_scores = summarise_folds(folds, METRICS)
    imu_native = {m: float(np.mean([r["native_imu_hz"][m] for r in reports])) for m in MODALITIES}
    native = 0.0
    if "pose" in args.modalities:
        native += CAMERA_HZ * NATIVE_POSE_CHANNELS
    for group, modalities in (("sw", ("sw_r_acc", "sw_r_gyr")), ("eb", ("eb_l_acc", "eb_l_gyr"))):
        if group in args.modalities:
            native += sum(3 * imu_native[m] for m in modalities)
    values_per_second = args.fs * len(columns)
    summary = {
        "dataset": "mmfit", "run": run_tag(args),
        "config": {"model": args.model, "fs": args.fs, "aggregation": args.aggregation,
                   "pose_representation": args.pose_representation, "joint_reducer": args.joint_reducer,
                   "modalities": [g for g in GROUP_ORDER if g in args.modalities],
                   "window_seconds": args.window_seconds, "stride_seconds": args.stride_seconds,
                   "include_idle": args.include_idle, "held_out_subjects": args.held_out_subjects,
                   "epochs": args.epochs if args.model == "tcn_attention" else None},
        "n_channels": len(columns), "window_steps": window_steps,
        "values_per_second": values_per_second,
        "native_values_per_second": native,
        "data_volume_reduction": native / values_per_second if values_per_second else None,
        "native_imu_hz_estimated": imu_native,
        "trainable_parameters": parameters,
        "inference_ms_per_window": float(folds.inference_ms_per_window.mean()),
        "macro_average_across_subjects": mean_scores, "std_across_subjects": sd_scores,
        "pooled_out_of_fold": metrics(y_true, y_pred, len(active)),
        "classes": active,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(len(active))).tolist(),
    }
    folds.to_csv(output / "fold_metrics.csv", index=False)
    oof.to_csv(output / "out_of_fold_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("run", "macro_average_across_subjects", "std_across_subjects",
                                              "values_per_second", "data_volume_reduction")}, indent=2))


if __name__ == "__main__":
    main()
