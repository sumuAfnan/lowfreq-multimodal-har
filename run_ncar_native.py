"""Run the NCAR/CARECOM matched native-resolution baseline (Reviewer 2, comment 1).
Put next to ncar_native_baseline.py (in C:\\ncar_data) and run:  python run_ncar_native.py
Linear SVM first, then XGBoost. If it stops, run it again: finished parts and folds are reused.
At the end, copy everything between COPY FROM HERE / COPY UNTIL HERE and send it.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs/metrics/ncar_native_baseline"

for number, model in enumerate(["linear_svm", "xgboost"], 1):
    if (OUT / f"{model}_20s/summary.json").exists():
        print(f"[{number}/2] {model}: already finished, skipping"); continue
    print(f"\n===== [{number}/2] {model} =====", flush=True)
    subprocess.run([sys.executable, str(HERE / "ncar_native_baseline.py"), "--model", model, "--resume"], check=True, cwd=HERE)

print("\n\n######## COPY FROM HERE ########")
for path in sorted(OUT.glob("*/summary.json")):
    s = json.loads(path.read_text(encoding="utf-8"))
    print(f"NCAR {s['model']} {s['window_seconds']:g}s | shared windows {s['shared_windows']} | "
          f"measured mocap Hz {s.get('measured_mocap_hz_median', float('nan')):.1f}")
    for rep, r in s["results"].items():
        m, sd, p = r["macro_average_across_subjects"], r["std_across_subjects"], r["pooled_out_of_fold"]
        print(f"   {rep:9s} values/s {r['values_per_second']:6d} features {r['n_features']:6d} | "
              f"mean acc {m['accuracy']:.3f}±{sd['accuracy']:.3f} F1 {m['macro_f1']:.3f}±{sd['macro_f1']:.3f} | "
              f"pooled acc {p['accuracy']:.3f} F1 {p['macro_f1']:.3f}")
print("######## COPY UNTIL HERE ########")
