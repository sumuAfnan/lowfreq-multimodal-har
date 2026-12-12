"""Effect of including non-activity on MM-Fit (Reviewer 2, comment 3).

Reads the out-of-fold predictions of the non-activity-inclusive runs and splits the
test windows into
  pure     : every 4 Hz step in the window has the same label
  boundary : the window contains a change between two labels (e.g. exercise -> rest)
and reports accuracy / macro-F1 for each group, and how many errors are confusions
between non_activity and an exercise. Uses the 4 Hz cache built by mmfit_ablation.py.

  python mmfit_idle_boundary_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
CACHE = HERE / "outputs/mmfit/ablation_cache/4hz_median_regions7_median"
RUNS = ["xgboost", "linear_svm", "tcn_attention"]
WINDOW_STEPS = 20  # 5 s at 4 Hz


def score(frame):
    if frame.empty:
        return {"n": 0, "accuracy": None, "macro_f1": None}
    labels = sorted(set(frame.label) | set(frame.prediction))
    return {"n": int(len(frame)), "accuracy": float(accuracy_score(frame.label, frame.prediction)),
            "macro_f1": float(f1_score(frame.label, frame.prediction, labels=labels, average="macro", zero_division=0))}


def main():
    label_streams = {}
    for path in sorted(CACHE.glob("w*.pkl")):
        frame = pd.read_pickle(path)
        label_streams[path.stem] = dict(zip(frame.bin.to_numpy(), frame.label.to_numpy()))
    results = {}
    for model in RUNS:
        path = HERE / f"outputs/mmfit/ablation/{model}_4hz_median_regions7-median_pose+sw+eb_with_idle_5s/out_of_fold_predictions.csv"
        if not path.exists():
            print(f"missing {path}"); continue
        oof = pd.read_csv(path)
        mixed = []
        for row in oof.itertuples(index=False):
            stream = label_streams[row.workout]
            labels = {stream.get(b) for b in range(int(row.end_bin) - WINDOW_STEPS + 1, int(row.end_bin) + 1)}
            mixed.append(len(labels) > 1)
        oof["boundary"] = mixed
        errors = oof[oof.label != oof.prediction]
        idle_conf = errors[(errors.label == "non_activity") ^ (errors.prediction == "non_activity")]
        results[model] = {"all": score(oof), "pure": score(oof[~oof.boundary]), "boundary": score(oof[oof.boundary]),
                          "boundary_share_of_windows": float(oof.boundary.mean()),
                          "boundary_share_of_errors": float(errors.boundary.mean()) if len(errors) else None,
                          "errors_between_non_activity_and_exercise": float(len(idle_conf) / max(len(errors), 1))}
    out = HERE / "outputs/analysis/mmfit_idle_boundary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n######## IDLE BOUNDARY ANALYSIS ########")
    for model, r in results.items():
        print(f"{model:14s} pooled acc all {r['all']['accuracy']:.3f} | pure {r['pure']['accuracy']:.3f} "
              f"(n={r['pure']['n']}) | boundary {r['boundary']['accuracy']:.3f} (n={r['boundary']['n']}) | "
              f"boundary = {100 * r['boundary_share_of_windows']:.1f}% of windows but "
              f"{100 * r['boundary_share_of_errors']:.1f}% of errors | "
              f"idle<->exercise = {100 * r['errors_between_non_activity_and_exercise']:.1f}% of errors")


if __name__ == "__main__":
    main()
