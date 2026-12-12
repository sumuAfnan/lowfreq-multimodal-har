"""Which load does the representation reduce? (Reviewer 2, comment 2; Reviewer 3)

Builds a table of transmission rate, storage, model input size and inference time
for the proposed and the native MM-Fit representations (from the matched native
baseline), plus the CARECOM data volume (from the ablation summary).
Values are float32 (4 bytes), before any compression or protocol overhead.

  python load_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BYTES = 4


def row(name, values_per_s, features=None, xgb_ms=None, svm_ms=None):
    return {"representation": name, "values_per_s": values_per_s,
            "kb_per_s": values_per_s * BYTES / 1000, "mb_per_hour": values_per_s * BYTES * 3600 / 1e6,
            "features_per_window": features, "xgboost_ms_per_window": xgb_ms, "svm_ms_per_window": svm_ms}


def main():
    rows = []
    summaries = {}
    for model in ("xgboost", "linear_svm"):
        path = HERE / f"outputs/mmfit/native_baseline/{model}_with_idle_5s/summary.json"
        if path.exists():
            summaries[model] = json.loads(path.read_text(encoding="utf-8"))
    if summaries:
        any_summary = next(iter(summaries.values()))
        for rep, label in (("proposed", "MM-Fit proposed (4 Hz, 7 regions)"), ("full4hz", "MM-Fit full pose, 4 Hz"),
                           ("native", "MM-Fit native resolution")):
            if rep not in any_summary["results"]:
                continue
            r = any_summary["results"][rep]
            rows.append(row(label, r["values_per_second"], r["n_features"],
                            summaries.get("xgboost", {}).get("results", {}).get(rep, {}).get("inference_ms_per_window"),
                            summaries.get("linear_svm", {}).get("results", {}).get(rep, {}).get("inference_ms_per_window")))
    ncar = HERE / "outputs/metrics/ncar_ablation/xgboost_4hz_median_regions7_pose+acc+loc_20s/summary.json"
    if ncar.exists():
        s = json.loads(ncar.read_text(encoding="utf-8"))
        rows.append(row("CARECOM proposed (4 Hz, 7 regions)", s["values_per_second"], s["n_channels"] * s["window_steps"],
                        s.get("inference_ms_per_window")))
        rows.append(row("CARECOM native (nominal: mocap 100 Hz, acc 4 Hz, Meditag 20 Hz)", s["native_values_per_second"]))
    out = HERE / "outputs/analysis/load_table.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n######## LOAD TABLE ########")
    for r in rows:
        extra = ""
        if r["features_per_window"]:
            extra += f" | features/window {r['features_per_window']}"
        if r["xgboost_ms_per_window"] is not None:
            extra += f" | XGBoost {r['xgboost_ms_per_window']:.4f} ms/window"
        if r["svm_ms_per_window"] is not None:
            extra += f" | SVM {r['svm_ms_per_window']:.4f} ms/window"
        print(f"{r['representation']:66s} {r['values_per_s']:8.0f} values/s | {r['kb_per_s']:7.2f} kB/s | "
              f"{r['mb_per_hour']:7.1f} MB/h{extra}")


if __name__ == "__main__":
    main()
