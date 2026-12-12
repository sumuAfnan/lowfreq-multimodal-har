"""Last runs before writing (ABC 2027, paper 50).
Put next to mmfit_ablation.py and run:  python run_final.py
Finished runs are skipped. At the end, copy everything from FINAL RESULTS to the end.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MMFIT_DATA = r"C:\NCAR\data2\mm-fit"
MM = HERE / "mmfit_ablation.py"

RUNS = []
# 1. Rate curve in the principal condition (non-activity included), Reviewer 2.1 "under the same conditions"
for fs in (1, 2, 4, 8, 15, 30):
    for agg in ("median", "decimate"):
        RUNS.append(f"--model xgboost --include-idle --fs {fs} --aggregation {agg}")
# 2. Modality contributions in the principal condition, Reviewer 4.2
for mods in ("pose", "sw eb", "sw", "eb", "pose sw", "pose eb"):
    RUNS.append(f"--model xgboost --include-idle --modalities {mods}")

for number, extra in enumerate(RUNS, 1):
    print(f"\n===== [{number}/{len(RUNS)}] {extra} =====", flush=True)
    subprocess.run([sys.executable, str(MM), "--data", MMFIT_DATA, "--skip-existing", *extra.split()],
                   check=True, cwd=HERE)

subprocess.run([sys.executable, str(HERE / "mmfit_idle_boundary_analysis.py")], check=True, cwd=HERE)
subprocess.run([sys.executable, str(HERE / "load_table.py")], check=True, cwd=HERE)

print("\n\n######## FINAL RESULTS ########")
for path in sorted((HERE / "outputs/mmfit/ablation").glob("xgboost_*_with_idle_5s/summary.json")):
    s = json.loads(path.read_text(encoding="utf-8"))
    m, sd, p = s["macro_average_across_subjects"], s["std_across_subjects"], s["pooled_out_of_fold"]
    print(f"{s['run']:66s} acc {m['accuracy']:.3f}±{sd['accuracy']:.3f} F1 {m['macro_f1']:.3f}±{sd['macro_f1']:.3f} "
          f"| pooled acc {p['accuracy']:.3f} F1 {p['macro_f1']:.3f} | values/s {s['values_per_second']:.0f}")
for name in ("mmfit_idle_boundary.json", "load_table.json"):
    print(f"\n--- {name} ---")
    print((HERE / "outputs/analysis" / name).read_text(encoding="utf-8"))
print("######## END ########")
