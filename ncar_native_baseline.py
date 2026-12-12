"""Matched native-resolution baseline for NCAR/CARECOM (Reviewer 2, comment 1).

Compares, on exactly the same 2,619 test windows (20 s, 5 s stride, frozen 291-segment set):
  proposed : 4 Hz median bins, seven pose regions + acceleration + location (26 ch)  [the paper]
  full4hz  : all 29 markers (87 ch) + acceleration + location at 4 Hz            (92 ch)
             -> separates spatial compression from temporal compression
  native   : all 29 markers at the native motion-capture rate (100 Hz, 87 ch), nothing
             aggregated, only short gaps interpolated (<= 0.5 s, the paper's limit),
             + acceleration and location exactly as in the proposed representation.
             The accelerometer is natively ~4 Hz, so there is no higher-rate inertial data;
             Meditag positions carry no own timestamps and are reconstructed as in the paper.

Everything else is the frozen protocol of ncar_ablation.py / ncar_loso_lowfreq.py:
symmetric 8-fold LOSO, windows inside a 60 s scene, labels per segment, train-only
per-channel standardisation, same XGBoost / linear-SVM hyper-parameters, class weights, seed.
The 'proposed' row must reproduce the 4 Hz reference (XGBoost macro-F1 ~0.53).

Run:  python ncar_native_baseline.py --model linear_svm
      python ncar_native_baseline.py --model xgboost --resume
The native representation has ~174,000 features per window. Memory is kept low (native pose
memory-mapped, windows written in place, XGBoost trained from a quantised matrix after the
float matrix is freed). --resume reuses finished representations and finished folds, so an
interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from ablation_common import summarise_folds, timed_predict
from ncar_ablation import SEGMENT_SECONDS, build_config_features, fold_score
from ncar_loso_lowfreq import LABELS, LABEL_INDEX, SEED, TIME_COLUMNS, build_features, interpolate_short_internal, score, to_seconds

FS = 4
NATIVE_HZ = 100                  # nominal motion-capture rate (dataset documentation)
POSE_MAX_GAP_S = 0.5             # same reliability limit as the paper
METRICS = ("accuracy", "macro_f1", "macro_f1_present", "balanced_accuracy")
REPRESENTATIONS = ("proposed", "full4hz", "native")


def native_grid(times: np.ndarray, values: np.ndarray, hz: int) -> np.ndarray:
    """Place raw samples on a uniform hz grid over [0, 60 s): one raw sample per slot, no aggregation."""
    steps = SEGMENT_SECONDS * hz
    result = np.full((steps, values.shape[1]), np.nan, np.float32)
    with np.errstate(invalid="ignore"):
        slots = np.floor(times * hz)
    ok = np.isfinite(slots) & (slots >= 0) & (slots < steps)
    slots, vals, t = slots[ok].astype(np.int64), values[ok], times[ok]
    order = np.lexsort((t, slots))
    unique, first = np.unique(slots[order], return_index=True)
    result[unique] = vals[order][first]
    return result


def build_native_pose(root: Path, metadata: pd.DataFrame, hz: int):
    """(n_segments, 60*hz, 87) raw marker coordinates, cached as .npy next to the other caches."""
    cache = root / "data/processed/ncar_native" / f"native_pose_{hz}hz.npy"
    ids = metadata.segment_id.astype(int).tolist()
    if cache.exists():
        stored = np.load(cache, mmap_mode="r")
        if stored.shape[0] == len(ids):
            print(f"using cached native pose {cache}", flush=True)
            return stored, json.loads(cache.with_suffix(".json").read_text())
    labels = pd.concat([pd.read_csv(root / "data/train/activities_train.csv").assign(source="train"),
                        pd.read_csv(root / "data/activities_test.csv").assign(source="test")], ignore_index=True)
    lookup = labels.set_index("segment_id")
    stack = np.empty((len(ids), SEGMENT_SECONDS * hz, 87), np.float32)
    rates = []
    for number, sid in enumerate(ids):
        mocap = pd.read_csv(root / "data" / lookup.loc[sid, "source"] / "mocap" / f"segment{sid}.csv")
        columns = [c for c in mocap if c not in TIME_COLUMNS]
        if len(columns) != 87:
            raise ValueError(f"segment {sid}: expected 87 marker columns, found {len(columns)}")
        times = to_seconds(mocap.time_elapsed)
        span = np.nanmax(times) - np.nanmin(times)
        if span > 0:
            rates.append(np.isfinite(times).sum() / span)
        grid = native_grid(times, mocap[columns].to_numpy(np.float32), hz)
        stack[number], _, _ = interpolate_short_internal(grid, max(1, round(POSE_MAX_GAP_S * hz)))
        if (number + 1) % 50 == 0:
            print(json.dumps({"native_segments": number + 1, "total": len(ids)}), flush=True)
    info = {"measured_mocap_hz_median": float(np.median(rates)),
            "missing_fraction_after_interpolation": float(np.isnan(stack).mean())}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, stack)
    cache.with_suffix(".json").write_text(json.dumps(info))
    del stack
    return np.load(cache, mmap_mode="r"), info


def windows_4hz(metadata, features, subjects, window, stride):
    rows, arrays = [], []
    steps = SEGMENT_SECONDS * FS
    for subject in subjects:
        for row in metadata[metadata.subject_id == subject].sort_values("segment_id").itertuples(index=False):
            stream = features[int(row.segment_id)]
            for end in range(window - 1, steps, stride):
                arrays.append(stream[end - window + 1:end + 1])
                rows.append({"subject_id": int(subject), "segment_id": int(row.segment_id),
                             "end_index": end, "label": int(row.label)})
    return pd.DataFrame(rows), np.asarray(arrays, np.float32)


def native_stats(native_pose, rows):
    """Per-channel mean / std over the training subjects' segments, without copying them."""
    channels = native_pose.shape[2]
    total, square, count = np.zeros(channels), np.zeros(channels), np.zeros(channels)
    for r in rows:
        block = np.asarray(native_pose[r], np.float64)
        ok = np.isfinite(block)
        block = np.where(ok, block, 0.0)
        total += block.sum(0); square += (block * block).sum(0); count += ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        std = np.sqrt(np.maximum(square / count - mean * mean, 0))
    mean, std = np.nan_to_num(mean).astype(np.float32), np.nan_to_num(std, nan=1.0).astype(np.float32)
    std[std < 1e-6] = 1
    return mean, std


def native_matrix(frame, side, native_pose, position, ratio, native_len, mean, std):
    """[standardised native pose window | acceleration + location], built in place (n x 174,400)."""
    n_pose = native_len * native_pose.shape[2]
    out = np.empty((len(frame), n_pose + side.shape[1]), np.float32)
    for i, (sid, end) in enumerate(zip(frame.segment_id.to_numpy(), frame.end_index.to_numpy())):
        stop = (int(end) + 1) * ratio
        block = out[i, :n_pose].reshape(native_len, -1)
        block[:] = native_pose[position[int(sid)], stop - native_len:stop]
        block -= mean
        block /= std
    out[:, n_pose:] = side
    return out


def standardise(train, test, fit):
    """Per-channel z-score with statistics from the training subjects' segments (as in the paper)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(fit, axis=0), np.nanstd(fit, axis=0)
    mean, std = np.nan_to_num(mean), np.nan_to_num(std, nan=1.0)
    std[std < 1e-6] = 1
    for block in (train, test):
        block -= mean
        block /= std
    return train, test


def ram_text():
    """Used / total RAM of the computer, if psutil is installed (pip install psutil)."""
    try:
        import psutil
        m = psutil.virtual_memory()
        return f"RAM {m.used / 1e9:.1f}/{m.total / 1e9:.0f} GB ({m.percent:.0f}%)"
    except Exception:
        return "RAM n/a (pip install psutil to see it)"


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message} | {ram_text()}", flush=True)


class Progress(xgb.callback.TrainingCallback):
    """Prints every few boosting rounds: rounds done, time used, estimated time left for this fold."""
    def __init__(self, total, every=5):
        self.total, self.every, self.start = total, every, time.perf_counter()

    def after_iteration(self, model, epoch, evals_log):
        done = epoch + 1
        if done == 1 or done % self.every == 0 or done == self.total:
            used = time.perf_counter() - self.start
            left = used / done * (self.total - done)
            log(f"    round {done}/{self.total}, {used / 60:.1f} min used, about {left / 60:.1f} min left for this fold")
        return False


def fit_predict(model_name, x_train, y_train, x_test):
    if model_name == "xgboost":
        # Same settings as XGBClassifier in the paper (133 rounds, depth 4, eta 0.05, ...). The sklearn
        # wrapper also trains from a QuantileDMatrix for tree_method="hist"; here the float matrix is
        # freed before training to keep memory low.
        params = {"objective": "multi:softprob", "num_class": len(LABELS), "max_depth": 4, "eta": .05,
                  "subsample": .8, "colsample_bytree": .5, "min_child_weight": 4, "alpha": .1, "lambda": 2,
                  "tree_method": "hist", "seed": SEED, "nthread": -1, "eval_metric": "mlogloss"}
        log("    building the XGBoost training matrix ...")
        train = xgb.QuantileDMatrix(x_train, label=y_train, weight=compute_sample_weight("balanced", y_train))
        x_train.resize(0, refcheck=False) if x_train.flags.owndata else None
        gc.collect()
        log("    training 133 rounds ...")
        booster = xgb.train(params, train, num_boost_round=133, callbacks=[Progress(133)])
        del train; gc.collect()
        test = xgb.DMatrix(x_test)
        start = time.perf_counter()
        prediction = booster.predict(test).argmax(1)
        return prediction, 1000 * (time.perf_counter() - start) / max(len(x_test), 1)
    weights = np.sqrt(compute_sample_weight("balanced", y_train))
    model = SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / len(y_train), max_iter=5000,
                          tol=1e-4, random_state=SEED, average=True)
    np.nan_to_num(x_train, copy=False); np.nan_to_num(x_test, copy=False)
    model.fit(x_train, y_train, sample_weight=weights)
    return timed_predict(model, x_test)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["xgboost", "linear_svm"], default="linear_svm")
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=list(REPRESENTATIONS))
    parser.add_argument("--resume", action="store_true",
                        help="reuse finished representations and finished folds in the output folder")
    parser.add_argument("--output-root", type=Path, default=root / "outputs/metrics/ncar_native_baseline")
    args = parser.parse_args()

    output = args.output_root / f"{args.model}_{args.window_seconds:g}s"
    output.mkdir(parents=True, exist_ok=True)
    metadata, _, selected_tag = build_features(root)                       # frozen 291-segment set
    proposed = build_config_features(root, metadata, selected_tag, FS, "median", "regions7", False)
    full = (build_config_features(root, metadata, selected_tag, FS, "median", "full", False)
            if "full4hz" in args.representations else None)
    native_pose, native_info = (build_native_pose(root, metadata, NATIVE_HZ)
                                if "native" in args.representations else (None, {}))
    position = {int(s): i for i, s in enumerate(metadata.segment_id.astype(int))}
    print(json.dumps({"segments": len(metadata), **native_info}), flush=True)

    window, stride = round(args.window_seconds * FS), round(args.stride_seconds * FS)
    ratio, native_len = NATIVE_HZ // FS, round(args.window_seconds * NATIVE_HZ)
    subjects = sorted(metadata.subject_id.unique().astype(int).tolist())
    channels = {"proposed": 26, "full4hz": 92, "native": 87 + 5}
    volume = {"proposed": FS * 26, "full4hz": FS * 92, "native": NATIVE_HZ * 87 + FS * 5}
    results = {}
    for rep in args.representations:
        fold_rows, oof = [], []
        done_file = output / f"fold_metrics_{rep}.csv"
        if args.resume and done_file.exists():
            print(f"{rep}: already finished, reusing {done_file.name}", flush=True)
            fold_rows = pd.read_csv(done_file).to_dict("records")
            oof = [pd.read_csv(output / f"out_of_fold_predictions_{rep}.csv")]
            subjects_to_run = []
        else:
            subjects_to_run = subjects
        partial_dir = output / f"partial_{rep}"
        partial_dir.mkdir(exist_ok=True)
        for held_out in subjects_to_run:
            part_row, part_pred = partial_dir / f"fold_{held_out}.json", partial_dir / f"fold_{held_out}.csv"
            if args.resume and part_row.exists() and part_pred.exists():
                fold_rows.append(json.loads(part_row.read_text()))
                oof.append(pd.read_csv(part_pred))
                print(f"{rep}: fold {held_out} already finished, reusing", flush=True)
                continue
            train_subjects = [s for s in subjects if s != held_out]
            log(f"{rep}: fold {subjects.index(held_out) + 1}/{len(subjects)} (held-out subject {held_out}) started, preparing windows ...")
            source = full if rep == "full4hz" else proposed
            train_frame, x_train = windows_4hz(metadata, source, train_subjects, window, stride)
            test_frame, x_test = windows_4hz(metadata, source, [held_out], window, stride)
            train_ids = metadata.loc[metadata.subject_id.isin(train_subjects), "segment_id"].astype(int)
            x_train, x_test = standardise(x_train, x_test, np.concatenate([source[s] for s in train_ids]))
            if rep == "native":
                # acceleration + location from the proposed representation (last 5 channels)
                side_train = np.ascontiguousarray(x_train[:, :, 21:]).reshape(len(x_train), -1)
                side_test = np.ascontiguousarray(x_test[:, :, 21:]).reshape(len(x_test), -1)
                del x_train, x_test
                mean, std = native_stats(native_pose, [position[s] for s in train_ids])
                x_train = native_matrix(train_frame, side_train, native_pose, position, ratio, native_len, mean, std)
                x_test = native_matrix(test_frame, side_test, native_pose, position, ratio, native_len, mean, std)
                del side_train, side_test
            else:
                x_train, x_test = x_train.reshape(len(x_train), -1), x_test.reshape(len(x_test), -1)
            n_train_windows, n_features = x_train.shape
            log(f"    {n_train_windows} training windows x {n_features} features ready")
            y_train = train_frame.label.map(LABEL_INDEX).to_numpy()
            y_test = test_frame.label.map(LABEL_INDEX).to_numpy()
            prediction, ms = fit_predict(args.model, x_train, y_train, x_test)
            result = fold_score(y_test, prediction)
            fold_rows.append({"held_out_subject": held_out, "n_train_windows": int(n_train_windows),
                              "n_test_windows": len(x_test), "n_features": int(n_features),
                              "inference_ms_per_window": ms, **result})
            test_frame["prediction"] = [LABELS[int(i)] for i in prediction]
            oof.append(test_frame)
            part_row.write_text(json.dumps(fold_rows[-1], default=float))
            test_frame.to_csv(part_pred, index=False)
            print(json.dumps({"representation": rep, **fold_rows[-1]}, default=float), flush=True)
            del x_train, x_test
            gc.collect()
        folds, preds = pd.DataFrame(fold_rows), pd.concat(oof, ignore_index=True)
        mean_scores, sd_scores = summarise_folds(folds, METRICS)
        y, pred = preds.label.map(LABEL_INDEX).to_numpy(), preds.prediction.map(LABEL_INDEX).to_numpy()
        results[rep] = {"channels": channels[rep], "values_per_second": volume[rep],
                        "n_features": int(folds.n_features.iloc[0]),
                        "macro_average_across_subjects": mean_scores, "std_across_subjects": sd_scores,
                        "pooled_out_of_fold": score(y, pred),
                        "inference_ms_per_window": float(folds.inference_ms_per_window.mean()),
                        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist()}
        folds.to_csv(output / f"fold_metrics_{rep}.csv", index=False)
        preds.to_csv(output / f"out_of_fold_predictions_{rep}.csv", index=False)

    summary = {"dataset": "ncar", "experiment": "matched native-resolution baseline",
               "model": args.model, "window_seconds": args.window_seconds, "stride_seconds": args.stride_seconds,
               "n_segments": int(len(metadata)), "shared_windows": int(sum(r["n_test_windows"] for r in fold_rows)),
               "native_pose_hz": NATIVE_HZ, **native_info, "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n######## COPY FROM HERE ########")
    print(f"NCAR {args.model} {args.window_seconds:g}s | shared windows {summary['shared_windows']} | "
          f"measured mocap Hz {native_info.get('measured_mocap_hz_median', float('nan')):.1f}")
    for rep, r in results.items():
        m, s, p = r["macro_average_across_subjects"], r["std_across_subjects"], r["pooled_out_of_fold"]
        print(f"{rep:9s} values/s {r['values_per_second']:6d} features {r['n_features']:6d} | "
              f"mean acc {m['accuracy']:.3f}±{s['accuracy']:.3f} F1 {m['macro_f1']:.3f}±{s['macro_f1']:.3f} | "
              f"pooled acc {p['accuracy']:.3f} F1 {p['macro_f1']:.3f}")
    print("######## COPY UNTIL HERE ########")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
