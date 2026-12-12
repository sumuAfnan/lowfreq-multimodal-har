"""Print mean-LOSO and pooled out-of-fold scores of the main runs.
Put next to ncar_loso_lowfreq.py and run:  python print_pooled.py
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
paths = sorted(glob.glob(str(HERE / "outputs/metrics/ncar_loso_lowfreq/*/*/summary.json")))
paths += sorted(glob.glob(str(HERE / "outputs/mmfit/ablation/*_4hz_median_regions7-median_pose+sw+eb_*/summary.json")))
print(f"{'run':62s} {'mean acc':>9s} {'mean F1':>8s} | {'pooled acc':>10s} {'pooled F1':>9s}")
for path in paths:
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    name = s.get("run") or f"ncar_{s['model']}_{s['window_seconds']:g}s"
    m, p = s["macro_average_across_subjects"], s["pooled_out_of_fold"]
    print(f"{name:62s} {m['accuracy']:9.3f} {m['macro_f1']:8.3f} | {p['accuracy']:10.3f} {p['macro_f1']:9.3f}")
