"""Why do NCAR/CARECOM subjects differ so much? (R4-3)

Reads the out-of-fold predictions of the published configuration (XGBoost,
4 Hz, 20 s) and the frozen 4 Hz features, then reports per held-out subject:

  * which classes the subject performed and how many segments of each;
  * macro-F1 over all six classes (paper metric) AND over the classes the
    subject actually performed: a class a subject never performed counts as
    F1 = 0 in the paper metric, which deflates that subject's score;
  * per-class recall;
  * missing-data fractions for pose (per region), acceleration and location;
  * distribution shift: mean |z| of the subject's data under the other seven
    subjects' mean/std (how "unusual" the subject looks to its training fold);
  * Spearman rank correlation of these factors with subject macro-F1
    (only 8 subjects, so treat it as descriptive).

It also redraws Fig. 2 (pooled confusion matrix) and a subject x class recall
heatmap as vector PDFs, as the chairs require vectorised figures.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from ncar_loso_lowfreq import LABEL_INDEX, LABEL_NAMES, LABELS, REGIONS, build_features

SHORT = {2: "Vital signs", 3: "Blood collection", 4: "Blood glucose", 6: "Drip connection",
         9: "Oral care", 12: "Diaper exchange"}
POSE, ACC, LOC = slice(0, 21), slice(21, 24), slice(24, 26)


def spearman(a: pd.Series, b: pd.Series) -> float:
    ok = a.notna() & b.notna()
    if ok.sum() < 3:
        return float("nan")
    return float(a[ok].rank().corr(b[ok].rank()))


def mean_abs_z(values: np.ndarray, reference: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(reference, 0), np.nanstd(reference, 0)
        std[~np.isfinite(std) | (std < 1e-6)] = 1
        return float(np.nanmean(np.abs((values - mean) / std)))


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=None,
                        help="out_of_fold_predictions.csv of XGBoost 4 Hz / 20 s (found automatically if omitted)")
    parser.add_argument("--output", type=Path, default=root / "outputs/analysis/ncar_subjects")
    args = parser.parse_args()
    if args.predictions is None:
        candidates = [root / "outputs/metrics/ncar_loso_lowfreq/xgboost/20s_window_5s_stride/out_of_fold_predictions.csv",
                      root / "outputs/metrics/ncar_ablation/xgboost_4hz_median_regions7_pose+acc+loc_20s/out_of_fold_predictions.csv"]
        args.predictions = next((p for p in candidates if p.exists()), None)
        if args.predictions is None:
            raise SystemExit("No predictions found. First run: python ncar_ablation.py --model xgboost")
    print(f"Using predictions: {args.predictions}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata, features, _ = build_features(root)
    oof = pd.read_csv(args.predictions)
    subjects = sorted(metadata.subject_id.unique().astype(int).tolist())

    # Segments per subject and class
    counts = (metadata.assign(activity=metadata.label.map(SHORT))
              .pivot_table(index="subject_id", columns="activity", values="segment_id", aggfunc="count", fill_value=0)
              .reindex(columns=[SHORT[l] for l in LABELS], fill_value=0))
    counts.to_csv(args.output / "segments_per_subject_and_class.csv")

    rows, recall_rows = [], []
    for subject in subjects:
        part = oof[oof.subject_id == subject]
        y, p = part.label.map(LABEL_INDEX).to_numpy(), part.prediction.map(LABEL_INDEX).to_numpy()
        present = sorted(set(y.tolist()))
        ids = metadata.loc[metadata.subject_id == subject, "segment_id"].astype(int)
        other = metadata.loc[metadata.subject_id != subject, "segment_id"].astype(int)
        own = np.concatenate([features[s] for s in ids]); ref = np.concatenate([features[s] for s in other])
        row = {"subject": subject, "segments": int(len(ids)), "test_windows": int(len(part)),
               "classes_present": len(present),
               "classes_missing": ", ".join(SHORT[LABELS[i]] for i in range(len(LABELS)) if i not in present) or "-",
               "accuracy": accuracy_score(y, p),
               "macro_f1_all6": f1_score(y, p, labels=range(len(LABELS)), average="macro", zero_division=0),
               "macro_f1_present": f1_score(y, p, labels=present, average="macro", zero_division=0),
               "balanced_accuracy": balanced_accuracy_score(y, p),
               "pose_missing": float(np.isnan(own[:, POSE]).mean()),
               "acc_missing": float(np.isnan(own[:, ACC]).mean()),
               "loc_missing": float(np.isnan(own[:, LOC]).mean()),
               "shift_pose": mean_abs_z(own[:, POSE], ref[:, POSE]),
               "shift_acc": mean_abs_z(own[:, ACC], ref[:, ACC]),
               "shift_loc": mean_abs_z(own[:, LOC], ref[:, LOC])}
        for r, name in enumerate(REGIONS):
            row[f"missing_{name}"] = float(np.isnan(own[:, 3 * r]).mean())
        rows.append(row)
        recall = {"subject": subject}
        for i, label in enumerate(LABELS):
            mask = y == i
            recall[SHORT[label]] = float((p[mask] == i).mean()) if mask.any() else np.nan
        recall_rows.append(recall)

    table = pd.DataFrame(rows)
    recall = pd.DataFrame(recall_rows).set_index("subject")
    table.to_csv(args.output / "subject_factors.csv", index=False)
    recall.to_csv(args.output / "subject_class_recall.csv")
    factors = ["segments", "classes_present", "pose_missing", "acc_missing", "loc_missing",
               "shift_pose", "shift_acc", "shift_loc"] + [f"missing_{n}" for n in REGIONS]
    correlations = {f: spearman(table[f], table.macro_f1_all6) for f in factors}
    summary = {
        "mean_macro_f1_all6": float(table.macro_f1_all6.mean()), "sd_macro_f1_all6": float(table.macro_f1_all6.std(ddof=1)),
        "mean_macro_f1_present": float(table.macro_f1_present.mean()),
        "sd_macro_f1_present": float(table.macro_f1_present.std(ddof=1)),
        "spearman_with_subject_macro_f1": correlations,
        "note": "n = 8 subjects; correlations are descriptive, not significance tests.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    # Fig. 2 redrawn as a vector figure
    y_all = oof.label.map(LABEL_INDEX).to_numpy(); p_all = oof.prediction.map(LABEL_INDEX).to_numpy()
    matrix = confusion_matrix(y_all, p_all, labels=range(len(LABELS))).astype(float)
    matrix = 100 * matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    names = [SHORT[l] for l in LABELS]
    for name, data, xlabels, ylabels, cbar, fmt in (
            ("fig_confusion_pooled", matrix, names, names, "% of true class", "{:.1f}"),
            ("fig_subject_class_recall", 100 * recall.to_numpy(), names, [f"S{s}" for s in recall.index],
             "Recall (%)", "{:.0f}")):
        fig, ax = plt.subplots(figsize=(3.5, 3.0 if name == "fig_confusion_pooled" else 2.8))
        image = ax.imshow(np.ma.masked_invalid(data), cmap="Blues", vmin=0, vmax=100)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                text = "-" if not np.isfinite(value) else fmt.format(value)
                ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                        color="white" if np.isfinite(value) and value > 60 else "black")
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=40, ha="right")
        ax.set_yticks(range(len(ylabels)), ylabels)
        ax.set_xlabel("Predicted label" if name == "fig_confusion_pooled" else "Activity")
        ax.set_ylabel("True label" if name == "fig_confusion_pooled" else "Held-out subject")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label(cbar)
        fig.tight_layout()
        fig.savefig(args.output / f"{name}.pdf"); fig.savefig(args.output / f"{name}.svg"); plt.close(fig)

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        print(table[["subject", "segments", "classes_present", "classes_missing", "accuracy",
                     "macro_f1_all6", "macro_f1_present", "pose_missing", "shift_pose"]].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
