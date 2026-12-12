"""NCAR/CARECOM ablations for the ABC 2027 revision (R2-1, R2-2, R4-1, R4-2).

Changes ONE factor per run and keeps the frozen protocol of ncar_loso_lowfreq.py:
the same 291 strict-coverage segments, symmetric 8-fold LOSO, windows that never
cross a 60 s scene, train-only standardisation, hyper-parameters and seed. With
the defaults the script reproduces Table IV (XGBoost 20 s: 0.594 / 0.528).

Factors
  --fs                   1, 2, 4, 8, 16 Hz ... (integer). Mocap is natively 100 Hz, but the
                         accelerometer is natively ~4 Hz, so above 4 Hz its extra samples are
                         interpolated, not measured (state this in the paper).
  --aggregation          median | decimate (first raw sample per bin = a sensor sampling at --fs)
  --pose-representation  full (29 markers, 87 ch) | regions7 (paper, 21 ch) | regions5 | regions3
  --modalities           any of: pose, acc, loc

Every fold also reports macro_f1_present: macro-F1 over the classes that actually
occur in the held-out subject. The paper metric (macro_f1) averages over all six
classes, and a class the subject never performed scores F1 = 0 there.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ablation_common import fit_predict_tcn, summarise_folds, timed_predict
from ncar_loso_lowfreq import (LABELS, LABEL_INDEX, REGIONS, SEED, TIME_COLUMNS, build_features,
                               interpolate_short_internal, score, to_seconds)

SEGMENT_SECONDS = 60
NCAR_POSE = {
    "full": {f"marker_{m:02d}": [m] for m in range(29)},
    "regions7": REGIONS,
    "regions5": {"head_torso": REGIONS["head"] + REGIONS["upper_torso"],
                 "left_arm": REGIONS["left_arm_hand"], "right_arm": REGIONS["right_arm_hand"],
                 "left_leg": REGIONS["left_leg"], "right_leg": REGIONS["right_leg"]},
    "regions3": {"head_torso": REGIONS["head"] + REGIONS["upper_torso"],
                 "arms": REGIONS["left_arm_hand"] + REGIONS["right_arm_hand"],
                 "legs": REGIONS["left_leg"] + REGIONS["right_leg"]},
}
# Nominal native rates from the dataset documentation (mocap 100 Hz, acc 4 Hz, Meditag 20 Hz).
NATIVE_VALUES_PER_SECOND = {"pose": 100 * 87, "acc": 4 * 3, "loc": 20 * 2}
GROUP_ORDER = ("pose", "acc", "loc")
METRICS = ("accuracy", "macro_f1", "macro_f1_present", "balanced_accuracy")


def bin_values(times, values, fs: int, aggregation: str) -> np.ndarray:
    steps = SEGMENT_SECONDS * fs
    result = np.full((steps, values.shape[1]), np.nan, np.float32)
    with np.errstate(invalid="ignore"):
        bins = np.floor(times * fs)
    bins = np.where(np.isfinite(bins), bins, -1).astype(np.int64)
    for index in np.unique(bins[(bins >= 0) & (bins < steps)]):
        rows = np.flatnonzero(bins == index)
        if aggregation == "median":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result[index] = np.nanmedian(values[rows], axis=0)
        else:
            result[index] = values[rows[np.argmin(times[rows])]]
    return result


def regional(raw: np.ndarray, regions: dict) -> np.ndarray:
    points = raw.reshape(raw.shape[0], 29, 3)
    outputs = []
    for markers in regions.values():
        block = points[:, markers]
        present = np.isfinite(block).all(2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centroid = np.nanmean(block, axis=1)
        centroid[present.sum(1) < math.ceil(len(markers) / 2)] = np.nan
        outputs.append(centroid)
    return np.concatenate(outputs, axis=1).astype(np.float32)


def location_stream(group: pd.DataFrame, tag_id: str, fs: int) -> np.ndarray:
    steps = SEGMENT_SECONDS * fs
    result = np.full((steps, 2), np.nan, np.float32)
    tag = group[group.tag_id.astype(str) == tag_id]
    if tag.empty:
        return result
    xy = tag[["x", "y"]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    row_time = np.linspace(0, SEGMENT_SECONDS, len(xy), endpoint=False)
    grid = np.arange(steps, dtype=np.float64) / fs
    for feature in range(2):
        valid = np.isfinite(xy[:, feature])
        if valid.sum() >= 2:
            result[:, feature] = np.interp(grid, row_time[valid], xy[valid, feature], left=np.nan, right=np.nan)
    return result


def build_config_features(root: Path, metadata: pd.DataFrame, selected_tag: str, fs: int,
                          aggregation: str, representation: str, rebuild: bool):
    cache = root / "data/processed/ncar_ablation" / f"{fs}hz_{aggregation}_{representation}.npz"
    if cache.exists() and not rebuild:
        stored = np.load(cache)
        return {int(s): stored["features"][i] for i, s in enumerate(stored["segment_ids"])}
    labels = pd.concat([pd.read_csv(root / "data/train/activities_train.csv").assign(source="train"),
                        pd.read_csv(root / "data/activities_test.csv").assign(source="test")], ignore_index=True)
    lookup = labels.set_index("segment_id")
    acceleration = pd.concat([pd.read_csv(root / "data/train/accelerometer_train.csv"),
                              pd.read_csv(root / "data/test/accelerometer_test.csv")], ignore_index=True)
    acc_groups = {int(k): g for k, g in acceleration.groupby("segment_id")}
    meditag = pd.concat([pd.read_csv(root / "data/train/meditag_train.csv"),
                         pd.read_csv(root / "data/test/meditag_test.csv")], ignore_index=True)
    med_groups = {int(k): g for k, g in meditag.groupby("segment_id")}
    pose_gap, acc_gap = max(1, round(0.5 * fs)), max(1, round(1.25 * fs))
    features = {}
    ids = metadata.segment_id.astype(int).tolist()
    for number, sid in enumerate(ids, 1):
        source = lookup.loc[sid, "source"]
        mocap = pd.read_csv(root / "data" / source / "mocap" / f"segment{sid}.csv")
        columns = [c for c in mocap if c not in TIME_COLUMNS]
        skeleton = bin_values(to_seconds(mocap.time_elapsed), mocap[columns].to_numpy(np.float32), fs, aggregation)
        skeleton, _, _ = interpolate_short_internal(skeleton, pose_gap)
        pose = regional(skeleton, NCAR_POSE[representation])
        group = acc_groups[sid]
        acc = bin_values(to_seconds(group.time_elapsed), group[["x", "y", "z"]].to_numpy(np.float32), fs, aggregation)
        acc, _, _ = interpolate_short_internal(acc, acc_gap)
        loc = location_stream(med_groups[sid], selected_tag, fs)
        features[sid] = np.concatenate([pose, acc, loc], axis=1).astype(np.float32)
        if number % 50 == 0:
            print(json.dumps({"preprocessed_segments": number, "total": len(ids)}), flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, segment_ids=np.asarray(ids), features=np.stack([features[s] for s in ids]))
    return features


def make_windows(subjects, metadata, features, window, stride, steps):
    arrays, rows = [], []
    for subject in subjects:
        for row in metadata[metadata.subject_id == subject].sort_values("segment_id").itertuples(index=False):
            stream = features[int(row.segment_id)]
            for end in range(window - 1, steps, stride):
                arrays.append(stream[end - window + 1:end + 1])
                rows.append({"subject_id": int(subject), "segment_id": int(row.segment_id),
                             "end_index": end, "label": int(row.label)})
    return pd.DataFrame(rows), np.asarray(arrays, np.float32)


def fold_score(y, prediction):
    result = score(y, prediction)
    present = sorted(set(np.asarray(y).tolist()))
    result["macro_f1_present"] = float(f1_score(y, prediction, labels=present, average="macro", zero_division=0))
    result["n_classes_present"] = len(present)
    return result


def run_tag(args):
    modalities = "+".join(g for g in GROUP_ORDER if g in args.modalities)
    return f"{args.model}_{args.fs}hz_{args.aggregation}_{args.pose_representation}_{modalities}_{args.window_seconds:g}s"


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["xgboost", "linear_svm", "tcn_attention"], default="xgboost")
    parser.add_argument("--fs", type=int, default=4)
    parser.add_argument("--aggregation", choices=["median", "decimate"], default="median")
    parser.add_argument("--pose-representation", choices=list(NCAR_POSE), default="regions7")
    parser.add_argument("--modalities", nargs="+", choices=list(GROUP_ORDER), default=list(GROUP_ORDER))
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-root", type=Path, default=root / "outputs/metrics/ncar_ablation")
    args = parser.parse_args()
    if args.fs <= 0:
        raise ValueError("--fs must be a positive integer")

    output = args.output_root / run_tag(args)
    if args.skip_existing and (output / "summary.json").exists():
        print(f"skip existing {output}"); return
    output.mkdir(parents=True, exist_ok=True)
    metadata, _, selected_tag = build_features(root)          # the frozen 291-segment strict set
    features = build_config_features(root, metadata, selected_tag, args.fs, args.aggregation,
                                     args.pose_representation, args.rebuild_cache)
    n_pose = 3 * len(NCAR_POSE[args.pose_representation])
    slices = {"pose": list(range(n_pose)), "acc": [n_pose, n_pose + 1, n_pose + 2],
              "loc": [n_pose + 3, n_pose + 4]}
    columns = [c for g in GROUP_ORDER if g in args.modalities for c in slices[g]]
    pose_count = len(slices["pose"]) if "pose" in args.modalities else 0
    splits = [n for n in (pose_count, len(columns) - pose_count) if n]   # pose branch, sensor branch
    features = {sid: values[:, columns] for sid, values in features.items()}

    steps = SEGMENT_SECONDS * args.fs
    window, stride = round(args.window_seconds * args.fs), round(args.stride_seconds * args.fs)
    subjects = sorted(metadata.subject_id.unique().astype(int).tolist())
    fold_rows, oof, parameters = [], [], None
    for held_out in subjects:
        train_subjects = [s for s in subjects if s != held_out]
        train_ids = metadata.loc[metadata.subject_id.isin(train_subjects), "segment_id"].astype(int)
        fit = np.concatenate([features[sid] for sid in train_ids])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, std = np.nanmean(fit, axis=0), np.nanstd(fit, axis=0)
        mean, std = np.nan_to_num(mean), np.nan_to_num(std, nan=1.0); std[std < 1e-6] = 1
        normalized = {sid: ((values - mean) / std).astype(np.float32) for sid, values in features.items()}
        train_frame, x_train = make_windows(train_subjects, metadata, normalized, window, stride, steps)
        test_frame, x_test = make_windows([held_out], metadata, normalized, window, stride, steps)
        y_train = train_frame.label.map(LABEL_INDEX).to_numpy()
        y_test = test_frame.label.map(LABEL_INDEX).to_numpy()
        if args.model == "xgboost":
            model = XGBClassifier(n_estimators=133, max_depth=4, learning_rate=.05, subsample=.8,
                                  colsample_bytree=.5, min_child_weight=4, reg_alpha=.1, reg_lambda=2,
                                  objective="multi:softprob", num_class=len(LABELS), tree_method="hist",
                                  random_state=SEED, n_jobs=-1, eval_metric="mlogloss")
            model.fit(x_train.reshape(len(x_train), -1), y_train,
                      sample_weight=compute_sample_weight("balanced", y_train), verbose=False)
            prediction, ms = timed_predict(model, x_test.reshape(len(x_test), -1))
        elif args.model == "linear_svm":
            weights = np.sqrt(compute_sample_weight("balanced", y_train))
            model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / len(y_train), max_iter=5000,
                                  tol=1e-4, random_state=SEED, average=True)
            model.fit(np.nan_to_num(x_train).reshape(len(x_train), -1), y_train, sample_weight=weights)
            prediction, ms = timed_predict(model, np.nan_to_num(x_test).reshape(len(x_test), -1))
            parameters = int(model.coef_.size + model.intercept_.size)
        else:
            prediction, ms, _, parameters = fit_predict_tcn(np.nan_to_num(x_train), y_train, np.nan_to_num(x_test),
                                                            splits, len(LABELS), args.epochs, args.batch_size,
                                                            args.learning_rate)
        result = fold_score(y_test, prediction)
        fold_rows.append({"held_out_subject": held_out, "n_train_windows": len(x_train),
                          "n_test_windows": len(x_test), "inference_ms_per_window": ms, **result})
        test_frame["prediction"] = [LABELS[int(i)] for i in prediction]
        oof.append(test_frame)
        print(json.dumps(fold_rows[-1]), flush=True)

    folds, predictions = pd.DataFrame(fold_rows), pd.concat(oof, ignore_index=True)
    y = predictions.label.map(LABEL_INDEX).to_numpy(); pred = predictions.prediction.map(LABEL_INDEX).to_numpy()
    mean_scores, sd_scores = summarise_folds(folds, METRICS)
    values_per_second = args.fs * len(columns)
    native = sum(NATIVE_VALUES_PER_SECOND[g] for g in args.modalities)
    summary = {
        "dataset": "ncar", "run": run_tag(args),
        "config": {"model": args.model, "fs": args.fs, "aggregation": args.aggregation,
                   "pose_representation": args.pose_representation,
                   "modalities": [g for g in GROUP_ORDER if g in args.modalities],
                   "window_seconds": args.window_seconds, "stride_seconds": args.stride_seconds,
                   "include_idle": False, "epochs": args.epochs if args.model == "tcn_attention" else None},
        "n_segments": int(len(metadata)), "n_channels": len(columns), "window_steps": window,
        "values_per_second": values_per_second, "native_values_per_second": native,
        "data_volume_reduction": native / values_per_second,
        "accelerometer_note": "accelerometer is natively ~4 Hz; above 4 Hz its samples are interpolated",
        "trainable_parameters": parameters,
        "inference_ms_per_window": float(folds.inference_ms_per_window.mean()),
        "macro_average_across_subjects": mean_scores, "std_across_subjects": sd_scores,
        "pooled_out_of_fold": score(y, pred),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
    }
    folds.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "out_of_fold_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("run", "macro_average_across_subjects", "std_across_subjects",
                                              "values_per_second", "data_volume_reduction")}, indent=2))


if __name__ == "__main__":
    main()
