"""Matched native-resolution baseline for MM-Fit (Reviewer 2, comment 1).

Compares, on exactly the same test windows:
  proposed : 4 Hz median bins, seven pose regions + IMU (33 channels)  [the paper]
  native   : full root-relative pose at the camera rate (30 Hz, 16 joints x 3 = 48 ch)
             + the four IMU streams at their own native rate (~100 Hz smartwatch,
             ~90 Hz earbud; 12 ch). Nothing is aggregated or decimated: each stream is
             only linearly interpolated onto a uniform grid at its OWN native rate.
  full4hz  : (optional) full pose + IMU at 4 Hz, to separate temporal from spatial compression

Everything else is the frozen protocol of mmfit_loso_lowfreq.py: same seven held-out
participants (each fold trains on the other nine), 5 s causal windows with a 5 s stride
labelled at the end point, train-only per-channel standardisation, same XGBoost / SVM
hyper-parameters, class weighting and seed. A window is kept only if it is valid in
every representation, so all representations are scored on identical windows.

Example (Windows):
  python mmfit_native_baseline.py --data C:\\NCAR\\data2\\mm-fit --model xgboost --include-idle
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

from ablation_common import summarise_folds, timed_predict
from mmfit_ablation import load_or_build, select_columns
from mmfit_loso_lowfreq import ACTIONS, CAMERA_HZ, MODALITIES, SEED, SUBJECT_BY_WORKOUT, metrics

FS_PROPOSED = 4
POSE_MAX_GAP_S, IMU_MAX_GAP_S = 0.5, 1.25          # same reliability limits as the paper
DEFAULT_SUBJECTS = [0, 1, 2, 4, 5, 6, 7]
METRICS = ("accuracy", "macro_f1", "balanced_accuracy")


def load_native(directory: Path):
    """Raw full pose (frame ids, T x 48) and raw IMU streams (frame, xyz) for one workout."""
    workout = directory.name
    pose = np.load(directory / f"{workout}_pose_3d.npy", mmap_mode="r")
    frames = np.asarray(pose[0, :, 0], np.float64)
    points = np.moveaxis(np.asarray(pose[:, :, 1:], np.float64), 0, -1)        # T, 17, 3
    points = (points - points[:, [0], :])[:, 1:, :].reshape(len(frames), -1)  # root-relative, 16 joints
    order = np.argsort(frames)
    streams = {"pose": (frames[order], points[order])}
    for modality in MODALITIES:
        raw = np.asarray(np.load(directory / f"{workout}_{modality}.npy", mmap_mode="r"), np.float64)
        order = np.argsort(raw[:, 0], kind="stable")
        streams[modality] = (raw[order, 0], raw[order, 2:5])
    return streams


def native_rates(native: dict) -> dict:
    """Median native rate (Hz) of every IMU stream over all workouts."""
    rates = {}
    for modality in MODALITIES:
        values = []
        for streams in native.values():
            frames = streams[modality][0]
            span = (frames.max() - frames.min()) / CAMERA_HZ
            if span > 0:
                values.append(len(frames) / span)
        rates[modality] = float(np.median(values))
    return rates


def resample_window(frames, values, start, end, n_points, max_gap_frames):
    """Interpolate one stream onto n_points uniform positions in [start, end) (camera frames).
    Returns None if the stream does not cover the window or has an internal gap that is too long."""
    lo, hi = np.searchsorted(frames, start - max_gap_frames), np.searchsorted(frames, end + max_gap_frames)
    f, v = frames[lo:hi], values[lo:hi]
    ok = np.isfinite(v).all(1)
    f, v = f[ok], v[ok]
    if len(f) < 2 or f[0] > start + max_gap_frames or f[-1] < end - max_gap_frames:
        return None
    inside = f[(f >= start) & (f < end)]
    edges = np.concatenate([[start], inside, [end]]) if len(inside) else np.array([start, end])
    if np.diff(edges).max() > max_gap_frames:
        return None
    grid = start + (np.arange(n_points) + 0.5) * (end - start) / n_points
    return np.stack([np.interp(grid, f, v[:, c]) for c in range(v.shape[1])], axis=1)


def build_windows(workouts4, native, rates, window_s, stride_s, representations):
    """Windows valid in ALL representations. Returns metadata and one array per representation."""
    w4, s4 = round(window_s * FS_PROPOSED), round(stride_s * FS_PROPOSED)
    window_frames = window_s * CAMERA_HZ
    n_pose = round(window_s * CAMERA_HZ)
    n_imu = {m: round(window_s * rates[m]) for m in MODALITIES}
    pose_gap, imu_gap = POSE_MAX_GAP_S * CAMERA_HZ, IMU_MAX_GAP_S * CAMERA_HZ
    rows, arrays = [], {r: [] for r in representations}
    for workout_id in sorted(workouts4):
        frame4 = workouts4[workout_id]["regions7"]
        cols = select_columns(frame4.columns, ("pose", "sw", "eb"))
        values4 = frame4[cols].to_numpy(np.float32)
        labels, bins = frame4.label.to_numpy(), frame4.bin.to_numpy()
        full4 = None
        if "full4hz" in representations:
            f4 = workouts4[workout_id]["full"]
            full4 = f4.set_index("bin").reindex(bins)[select_columns(f4.columns, ("pose", "sw", "eb"))].to_numpy(np.float32)
        streams = native[workout_id]
        for end in range(w4 - 1, len(frame4), s4):
            block = values4[end - w4 + 1:end + 1]
            if not np.isfinite(block).all():
                continue
            if full4 is not None and not np.isfinite(full4[end - w4 + 1:end + 1]).all():
                continue
            end_frame = (bins[end] + 1) * CAMERA_HZ / FS_PROPOSED
            start_frame = end_frame - window_frames
            pose = resample_window(*streams["pose"], start_frame, end_frame, n_pose, pose_gap)
            if pose is None:
                continue
            imu = [resample_window(*streams[m], start_frame, end_frame, n_imu[m], imu_gap) for m in MODALITIES]
            if any(part is None for part in imu):
                continue
            if "proposed" in arrays:
                arrays["proposed"].append(block)
            if "full4hz" in arrays:
                arrays["full4hz"].append(full4[end - w4 + 1:end + 1])
            if "native" in arrays:
                arrays["native"].append((pose.astype(np.float32), [x.astype(np.float32) for x in imu]))
            rows.append({"subject": SUBJECT_BY_WORKOUT[workout_id], "workout": workout_id,
                         "end_bin": int(bins[end]), "label": labels[end]})
    return pd.DataFrame(rows), arrays


def standardise_native(train_items, test_items):
    """Per-channel train-only standardisation broadcast through time, then flatten."""
    pose_train = np.concatenate([p for p, _ in train_items])
    p_mean, p_std = pose_train.mean(0), pose_train.std(0); p_std[p_std < 1e-6] = 1
    imu_stats = []
    for k in range(len(MODALITIES)):
        data = np.concatenate([imu[k] for _, imu in train_items])
        m, s = data.mean(0), data.std(0); s[s < 1e-6] = 1
        imu_stats.append((m, s))

    def flatten(items):
        out = []
        for pose, imu in items:
            parts = [((pose - p_mean) / p_std).reshape(-1)]
            parts += [((x - m) / s).reshape(-1) for x, (m, s) in zip(imu, imu_stats)]
            out.append(np.concatenate(parts))
        return np.asarray(out, np.float32)
    return flatten(train_items), flatten(test_items)


def standardise_binned(x_train, x_test):
    channels = x_train.shape[2]
    mean = x_train.reshape(-1, channels).mean(0)
    std = x_train.reshape(-1, channels).std(0); std[std < 1e-6] = 1
    return (((x_train - mean) / std).reshape(len(x_train), -1),
            ((x_test - mean) / std).reshape(len(x_test), -1))


def fit_predict(model_name, x_train, y_train, x_test, n_classes, svm_c):
    if model_name == "xgboost":
        model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.6, min_child_weight=4, reg_alpha=0.1, reg_lambda=2,
                              objective="multi:softprob", num_class=n_classes, tree_method="hist",
                              random_state=SEED, n_jobs=-1, eval_metric="mlogloss")
        model.fit(x_train, y_train, sample_weight=compute_sample_weight("balanced", y_train), verbose=False)
    else:
        weights = np.sqrt(compute_sample_weight("balanced", y_train)); weights /= weights.mean()
        model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / (svm_c * len(y_train)),
                              max_iter=2000, tol=1e-4, average=True, random_state=SEED)
        model.fit(x_train, y_train, sample_weight=weights)
    return timed_predict(model, x_test)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=root / "data2/mm-fit")
    parser.add_argument("--model", choices=["xgboost", "linear_svm"], default="xgboost")
    parser.add_argument("--include-idle", action="store_true")
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--representations", nargs="+", choices=["proposed", "full4hz", "native"],
                        default=["proposed", "full4hz", "native"])
    parser.add_argument("--held-out-subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path, default=root / "outputs/mmfit/native_baseline")
    args = parser.parse_args()

    idle = "with_idle" if args.include_idle else "no_idle"
    output = args.output_root / f"{args.model}_{idle}_{args.window_seconds:g}s"
    output.mkdir(parents=True, exist_ok=True)
    cache_root = root / "outputs/mmfit/ablation_cache"
    workouts4 = {}
    regions7, _ = load_or_build(args.data, cache_root, {"fs": 4.0, "aggregation": "median",
                                "pose_representation": "regions7", "joint_reducer": "median"}, False)
    full = None
    if "full4hz" in args.representations:
        full, _ = load_or_build(args.data, cache_root, {"fs": 4.0, "aggregation": "median",
                                "pose_representation": "full", "joint_reducer": "median"}, False)
    for workout_id, frame in regions7.items():
        workouts4[workout_id] = {"regions7": frame, "full": full[workout_id] if full else None}
    print("loading native streams ...", flush=True)
    native = {d.name: load_native(d) for d in sorted(args.data.glob("w[0-9][0-9]"))}
    rates = native_rates(native)
    print(json.dumps({"native_imu_hz": rates}), flush=True)

    meta, arrays = build_windows(workouts4, native, rates, args.window_seconds, args.stride_seconds,
                                 args.representations)
    active = ACTIONS if args.include_idle else ACTIONS[:-1]
    index = {label: i for i, label in enumerate(active)}
    keep = meta.label.isin(active).to_numpy() if not args.include_idle else np.ones(len(meta), bool)
    meta = meta.loc[keep].reset_index(drop=True)
    arrays = {r: [a for a, k in zip(v, keep) if k] for r, v in arrays.items()}
    print(json.dumps({"shared_windows": int(len(meta))}), flush=True)

    native_vps = CAMERA_HZ * 48 + sum(3 * rates[m] for m in MODALITIES)
    volume = {"proposed": FS_PROPOSED * 33, "full4hz": FS_PROPOSED * 60, "native": native_vps}
    channels = {"proposed": 33, "full4hz": 60, "native": 60}
    results, fold_tables, oof = {}, {}, {}
    for rep in args.representations:
        fold_rows, predictions = [], []
        for held_out in args.held_out_subjects:
            train = np.flatnonzero(meta.subject.to_numpy() != held_out)
            test = np.flatnonzero(meta.subject.to_numpy() == held_out)
            if rep == "native":
                x_train, x_test = standardise_native([arrays[rep][i] for i in train], [arrays[rep][i] for i in test])
            else:
                stack = np.asarray(arrays[rep], np.float32)
                x_train, x_test = standardise_binned(stack[train], stack[test])
            y_train = meta.label.iloc[train].map(index).to_numpy()
            y_test = meta.label.iloc[test].map(index).to_numpy()
            prediction, ms = fit_predict(args.model, x_train, y_train, x_test, len(active), args.svm_c)
            result = metrics(y_test, prediction, len(active))
            fold_rows.append({"held_out_subject": held_out, "n_train_windows": len(train),
                              "n_test_windows": len(test), "n_features": int(x_train.shape[1]),
                              "inference_ms_per_window": ms, **result})
            part = meta.iloc[test].copy(); part["prediction"] = [active[int(i)] for i in prediction]
            predictions.append(part)
            print(json.dumps({"representation": rep, **fold_rows[-1]}), flush=True)
        folds = pd.DataFrame(fold_rows); preds = pd.concat(predictions, ignore_index=True)
        mean_scores, sd_scores = summarise_folds(folds, METRICS)
        y_true, y_pred = preds.label.map(index).to_numpy(), preds.prediction.map(index).to_numpy()
        results[rep] = {"channels": channels[rep], "values_per_second": volume[rep],
                        "n_features": int(folds.n_features.iloc[0]),
                        "macro_average_across_subjects": mean_scores, "std_across_subjects": sd_scores,
                        "pooled_out_of_fold": metrics(y_true, y_pred, len(active)),
                        "inference_ms_per_window": float(folds.inference_ms_per_window.mean()),
                        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(len(active))).tolist()}
        folds.to_csv(output / f"fold_metrics_{rep}.csv", index=False)
        preds.to_csv(output / f"out_of_fold_predictions_{rep}.csv", index=False)

    summary = {"dataset": "mmfit", "experiment": "matched native-resolution baseline",
               "model": args.model, "include_idle": args.include_idle,
               "window_seconds": args.window_seconds, "stride_seconds": args.stride_seconds,
               "held_out_subjects": args.held_out_subjects, "shared_windows": int(len(meta)),
               "native_imu_hz": rates, "native_pose_hz": CAMERA_HZ, "classes": active,
               "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n######## COPY FROM HERE ########")
    print(f"{args.model} {idle} {args.window_seconds:g}s  shared windows: {len(meta)}  native IMU Hz: "
          + ", ".join(f"{m} {r:.1f}" for m, r in rates.items()))
    for rep, r in results.items():
        m, s, p = r["macro_average_across_subjects"], r["std_across_subjects"], r["pooled_out_of_fold"]
        print(f"{rep:9s} values/s {r['values_per_second']:7.0f} | mean acc {m['accuracy']:.3f}±{s['accuracy']:.3f} "
              f"F1 {m['macro_f1']:.3f}±{s['macro_f1']:.3f} | pooled acc {p['accuracy']:.3f} F1 {p['macro_f1']:.3f}")
    print("######## COPY UNTIL HERE ########")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
