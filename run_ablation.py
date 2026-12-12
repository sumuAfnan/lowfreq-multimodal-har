"""Run every revision ablation in priority order (ABC 2027, paper 50).

Put this file next to ncar_ablation.py / mmfit_ablation.py (e.g. C:\\ncar_data\\) and run:
    python run_ablation.py
Finished runs are skipped, so you can stop (Ctrl+C) and start again at any time.
"""
import subprocess
import sys
from pathlib import Path

# ---- settings -------------------------------------------------------------
RUN_NCAR = True
RUN_MMFIT = True                                   # False if MM-Fit data is not on this machine
MMFIT_DATA = r"C:\NCAR\data2\mm-fit"               # folder that contains w00 ... w20
RUN_TCN = False                                     # block 5 (slowest); set False if short of time
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
MM, NC = HERE / "mmfit_ablation.py", HERE / "ncar_ablation.py"
TCN = "--epochs 20 --batch-size 128 --learning-rate 1e-4"


def run(script, arguments=""):
    if (script == MM and not RUN_MMFIT) or (script == NC and not RUN_NCAR):
        return
    command = [sys.executable, str(script), "--skip-existing", *arguments.split()]
    if script == MM:
        command += ["--data", MMFIT_DATA]
    print(f"\n=== {script.name} {arguments} ===", flush=True)
    subprocess.run(command, check=True)


def main():
    # 0. Sanity check: reproduces Table III / Table IV
    run(MM, "--model xgboost")
    run(NC, "--model xgboost")

    # 1. Sampling rate x aggregation (R2-1, R2-2, R4-1)
    for fs in (1, 2, 4, 8, 15, 30):
        for agg in ("median", "decimate"):
            run(MM, f"--model xgboost --fs {fs} --aggregation {agg}")
    for fs in (1, 2, 4, 8, 16):
        for agg in ("median", "decimate"):
            run(NC, f"--model xgboost --fs {fs} --aggregation {agg}")

    # 2. Skeletal representation + uncompressed reference (R2-1, R4-1)
    for pose in ("full", "regions5", "regions3"):
        run(MM, f"--model xgboost --pose-representation {pose}")
        run(NC, f"--model xgboost --pose-representation {pose}")
    run(MM, "--model xgboost --fs 30 --pose-representation full")   # native MM-Fit resolution
    run(NC, "--model xgboost --fs 16 --pose-representation full")   # highest practical NCAR resolution
    run(MM, "--model xgboost --joint-reducer mean")                  # true centroids, as in the paper text

    # 3. Modality contributions (R4-2)
    for mods in ("pose", "sw eb", "sw", "eb", "pose sw", "pose eb"):
        run(MM, f"--model xgboost --modalities {mods}")
    for mods in ("pose", "acc", "loc", "pose acc", "pose loc", "acc loc"):
        run(NC, f"--model xgboost --modalities {mods}")

    # 4. Non-activity as an operating condition (R2-3)
    run(MM, "--model xgboost --include-idle")
    run(MM, "--model xgboost --include-idle --fs 30 --pose-representation full")
    run(MM, f"--model tcn_attention --include-idle {TCN}")

    # 5. TCN rate curve (optional, slowest)
    if RUN_TCN:
        for fs in (1, 2, 4, 8, 15, 30):
            run(MM, f"--model tcn_attention --fs {fs} {TCN}")
        for fs in (1, 2, 4, 8, 16):
            run(NC, f"--model tcn_attention --fs {fs} {TCN}")

    # 6. Subject analysis (R4-3) and tables / figures
    if RUN_NCAR:
        subprocess.run([sys.executable, str(HERE / "ncar_subject_analysis.py")], check=True)
    subprocess.run([sys.executable, str(HERE / "collect_ablation.py"), "--model", "xgboost"], check=True)
    print("\nAll done. Results: outputs\\ablation_report\\ and outputs\\analysis\\ncar_subjects\\")


if __name__ == "__main__":
    main()
