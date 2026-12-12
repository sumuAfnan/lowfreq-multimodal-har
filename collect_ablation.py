"""Collect every ablation summary into tables and vector figures for the revised paper.

Outputs (outputs/ablation_report/):
  ablation_all.csv            one row per run, all numbers
  ablation_tables.md          paper-ready tables (mean +/- between-subject SD)
  fig_rate_ablation.pdf/.svg  macro-F1 vs sampling rate, median vs decimation, both datasets
  fig_volume_tradeoff.pdf/.svg macro-F1 vs data volume (values/s), all runs of the default model
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FULL = {"mmfit": "pose+sw+eb", "ncar": "pose+acc+loc"}
WINDOW = {"mmfit": 5.0, "ncar": 20.0}
TITLE = {"mmfit": "MM-Fit (exercise only)", "ncar": "NCAR/CARECOM"}


def load(roots):
    rows = []
    for root in roots:
        for path in sorted(root.glob("*/summary.json")):
            s = json.loads(path.read_text(encoding="utf-8"))
            if "config" not in s:
                continue
            c = s["config"]
            row = {"dataset": s["dataset"], "run": s["run"], "model": c["model"], "fs": c["fs"],
                   "aggregation": c["aggregation"], "pose": c["pose_representation"],
                   "reducer": c.get("joint_reducer", "mean"), "modalities": "+".join(c["modalities"]),
                   "window_s": c["window_seconds"], "include_idle": c["include_idle"],
                   "channels": s["n_channels"], "values_per_s": s["values_per_second"],
                   "native_values_per_s": s["native_values_per_second"],
                   "reduction_x": s["data_volume_reduction"],
                   "inference_ms": s["inference_ms_per_window"], "parameters": s.get("trainable_parameters")}
            for metric, value in s["macro_average_across_subjects"].items():
                row[f"{metric}_mean"] = value
                row[f"{metric}_sd"] = s["std_across_subjects"][metric]
            for metric, value in s["pooled_out_of_fold"].items():
                if metric != "n":
                    row[f"{metric}_pooled"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def pm(frame, metric):
    return frame[f"{metric}_mean"].map("{:.3f}".format) + " ± " + frame[f"{metric}_sd"].map("{:.3f}".format)


def default_mask(frame, dataset, model, **override):
    base = {"aggregation": "median", "pose": "regions7", "modalities": FULL[dataset],
            "window_s": WINDOW[dataset], "include_idle": False, "fs": 4}
    if dataset == "mmfit":
        base["reducer"] = "median"
    base.update(override)
    mask = (frame.dataset == dataset) & (frame.model == model)
    for key, value in base.items():
        if value is None:
            continue
        mask &= np.isclose(frame[key], value) if key == "fs" else (frame[key] == value)
    return mask


def markdown(frame, columns, header):
    lines = [f"### {header}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines + [""])


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xgboost", help="model used for the tables/figures")
    parser.add_argument("--output", type=Path, default=here / "outputs/ablation_report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load([here / "outputs/mmfit/ablation", here / "outputs/metrics/ncar_ablation"])
    if frame.empty:
        raise SystemExit("No ablation summaries found; run the ablation scripts first.")
    frame = frame.sort_values(["dataset", "model", "aggregation", "pose", "modalities", "fs"]).reset_index(drop=True)
    frame.to_csv(args.output / "ablation_all.csv", index=False)
    frame["Accuracy"], frame["Macro-F1"], frame["Bal. acc."] = (pm(frame, "accuracy"), pm(frame, "macro_f1"),
                                                                 pm(frame, "balanced_accuracy"))
    frame["Reduction"] = frame.reduction_x.map("{:.1f}×".format)
    frame["Values/s"] = frame.values_per_s.map("{:,.0f}".format)
    sections = [f"# Ablation results ({args.model}; mean ± between-subject SD over LOSO folds)", ""]
    shown = ["fs", "aggregation", "channels", "Values/s", "Reduction", "Accuracy", "Macro-F1", "Bal. acc."]
    for dataset in ("mmfit", "ncar"):
        name = TITLE[dataset]
        part = frame[default_mask(frame, dataset, args.model, fs=None, aggregation=None)].sort_values(["aggregation", "fs"])
        if len(part):
            sections.append(markdown(part, shown, f"{name}: sampling rate × aggregation (7 regions, all modalities)"))
        part = frame[default_mask(frame, dataset, args.model, pose=None, fs=None)]
        part = part[np.isclose(part.fs, 4) | (part.pose == "full")]     # 4 Hz variants + high-rate full skeleton
        if len(part):
            sections.append(markdown(part.sort_values(["channels", "fs"]), ["pose", "fs", "channels", "Values/s", "Reduction",
                                                                       "Accuracy", "Macro-F1", "Bal. acc."],
                                     f"{name}: skeletal representation"))
        part = frame[default_mask(frame, dataset, args.model, modalities=None)]
        if len(part):
            sections.append(markdown(part.sort_values("channels"), ["modalities", "channels", "Accuracy", "Macro-F1",
                                                                    "Bal. acc."], f"{name}: modality ablation (4 Hz)"))
        if dataset == "mmfit":
            part = frame[default_mask(frame, dataset, args.model, include_idle=None, fs=None, pose=None)]
            part = part[part.include_idle]
            if len(part):
                sections.append(markdown(part.sort_values(["pose", "fs"]), ["pose", "fs", "Accuracy", "Macro-F1", "Bal. acc."],
                                         f"{name}: including non-activity"))
    (args.output / "ablation_tables.md").write_text("\n".join(sections), encoding="utf-8")

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, dataset in zip(axes, ("mmfit", "ncar")):
        for aggregation, marker in (("median", "o"), ("decimate", "s")):
            part = frame[default_mask(frame, dataset, args.model, fs=None, aggregation=aggregation)].sort_values("fs")
            if len(part):
                ax.errorbar(part.fs, part.macro_f1_mean, yerr=part.macro_f1_sd, marker=marker, capsize=2,
                            linewidth=1, markersize=3.5, label=f"{aggregation} binning" if aggregation == "median"
                            else "decimation (true low-rate sampling)")
        ax.axvline(4, color="0.6", linestyle="--", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Sampling rate (Hz)"); ax.set_ylabel("Macro-F1"); ax.set_title(TITLE[dataset])
        ax.grid(alpha=0.3, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "fig_rate_ablation.pdf"); fig.savefig(args.output / "fig_rate_ablation.svg"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, dataset in zip(axes, ("mmfit", "ncar")):
        part = frame[(frame.dataset == dataset) & (frame.model == args.model) & (frame.modalities == FULL[dataset])
                     & (~frame.include_idle) & (frame.window_s == WINDOW[dataset])]
        for pose, group in part.groupby("pose"):
            ax.scatter(group.values_per_s, group.macro_f1_mean, s=12, label=pose)
        ax.set_xscale("log"); ax.set_xlabel("Data volume (values per second)"); ax.set_ylabel("Macro-F1")
        ax.set_title(TITLE[dataset]); ax.grid(alpha=0.3, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "fig_volume_tradeoff.pdf"); fig.savefig(args.output / "fig_volume_tradeoff.svg"); plt.close(fig)
    print(f"{len(frame)} runs collected -> {args.output}")


if __name__ == "__main__":
    main()
