"""Run the matched native-resolution baseline (Reviewer 2, comment 1).
Put next to mmfit_native_baseline.py and run:  python run_native.py
At the end, copy everything between COPY FROM HERE / COPY UNTIL HERE and send it.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MMFIT_DATA = r"C:\NCAR\data2\mm-fit"

RUNS = [  # fast SVM runs first, slower XGBoost runs after
    ["--model", "linear_svm", "--include-idle"],
    ["--model", "linear_svm"],
    ["--model", "xgboost", "--include-idle"],
    ["--model", "xgboost"],
]

for number, extra in enumerate(RUNS, 1):
    model = extra[1]
    idle = "with_idle" if "--include-idle" in extra else "no_idle"
    if (HERE / f"outputs/mmfit/native_baseline/{model}_{idle}_5s/summary.json").exists():
        print(f"[{number}/{len(RUNS)}] {model} {idle}: already finished, skipping"); continue
    print(f"\n===== [{number}/{len(RUNS)}] {model} {idle} =====", flush=True)
    subprocess.run([sys.executable, str(HERE / "mmfit_native_baseline.py"), "--data", MMFIT_DATA, *extra],
                   check=True, cwd=HERE)

print("\n\n######## COPY FROM HERE ########")
for path in sorted((HERE / "outputs/mmfit/native_baseline").glob("*/summary.json")):
    s = json.loads(path.read_text(encoding="utf-8"))
    print(f"{s['model']} {'with_idle' if s['include_idle'] else 'no_idle'} {s['window_seconds']:g}s "
          f"| shared windows {s['shared_windows']}")
    for rep, r in s["results"].items():
        m, sd, p = r["macro_average_across_subjects"], r["std_across_subjects"], r["pooled_out_of_fold"]
        print(f"   {rep:9s} values/s {r['values_per_second']:7.0f} | mean acc {m['accuracy']:.3f}±{sd['accuracy']:.3f} "
              f"F1 {m['macro_f1']:.3f}±{sd['macro_f1']:.3f} | pooled acc {p['accuracy']:.3f} F1 {p['macro_f1']:.3f}")
print("######## COPY UNTIL HERE ########")
