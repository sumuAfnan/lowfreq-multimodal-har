"""Remaining runs for the revised Table III / Table IV (ABC 2027, paper 50).
Put next to ncar_loso_lowfreq.py and run:  python run_rest.py
At the end it prints one summary block: copy that block and send it.
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MMFIT_DATA = r"C:\NCAR\data2\mm-fit"
TCN = ["--epochs", "20", "--batch-size", "128", "--learning-rate", "1e-4"]

RUNS = [
    ["ncar_loso_lowfreq.py", "--model", "linear_svm", "--window-seconds", "20"],
    ["ncar_loso_lowfreq.py", "--model", "tcn_attention", "--window-seconds", "20", *TCN],
    ["mmfit_ablation.py", "--data", MMFIT_DATA, "--model", "xgboost", "--window-seconds", "10", "--skip-existing"],
    ["mmfit_ablation.py", "--data", MMFIT_DATA, "--model", "linear_svm", "--window-seconds", "10", "--skip-existing"],
    ["mmfit_ablation.py", "--data", MMFIT_DATA, "--model", "linear_svm", "--window-seconds", "5", "--skip-existing"],
    ["mmfit_ablation.py", "--data", MMFIT_DATA, "--model", "tcn_attention", "--window-seconds", "10", *TCN, "--skip-existing"],
    ["mmfit_ablation.py", "--data", MMFIT_DATA, "--model", "tcn_attention", "--window-seconds", "5", *TCN, "--skip-existing"],
    ["ncar_loso_lowfreq.py", "--model", "xgboost", "--window-seconds", "10"],
    ["ncar_loso_lowfreq.py", "--model", "xgboost", "--window-seconds", "15"],
    ["ncar_loso_lowfreq.py", "--model", "linear_svm", "--window-seconds", "10"],
    ["ncar_loso_lowfreq.py", "--model", "linear_svm", "--window-seconds", "15"],
    ["ncar_loso_lowfreq.py", "--model", "tcn_attention", "--window-seconds", "10", *TCN],
    ["ncar_loso_lowfreq.py", "--model", "tcn_attention", "--window-seconds", "15", *TCN],
]


def done(run):
    if run[0] != "ncar_loso_lowfreq.py":
        return False                      # mmfit_ablation.py skips finished runs itself
    model, window = run[run.index("--model") + 1], float(run[run.index("--window-seconds") + 1])
    return (HERE / "outputs/metrics/ncar_loso_lowfreq" / model / f"{window:g}s_window_5s_stride" / "summary.json").exists()


def main():
    for number, run in enumerate(RUNS, 1):
        print(f"\n===== [{number}/{len(RUNS)}] {' '.join(run)} =====", flush=True)
        if done(run):
            print("already finished, skipping"); continue
        subprocess.run([sys.executable, str(HERE / run[0]), *run[1:]], check=True, cwd=HERE)

    print("\n\n######## COPY FROM HERE ########")
    paths = sorted(glob.glob(str(HERE / "outputs/metrics/ncar_loso_lowfreq/*/*/summary.json")))
    paths += sorted(glob.glob(str(HERE / "outputs/mmfit/ablation/*_4hz_median_regions7-median_pose+sw+eb_no_idle_*s/summary.json")))
    for path in paths:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        name = s.get("run") or f"ncar_{s['model']}_{s['window_seconds']:g}s"
        mean, sd = s["macro_average_across_subjects"], s["std_across_subjects"]
        print(name, " | ".join(f"{k} {mean[k]:.3f}±{sd[k]:.3f}" for k in ("accuracy", "macro_f1", "balanced_accuracy")))
    print("######## COPY UNTIL HERE ########")


if __name__ == "__main__":
    main()
