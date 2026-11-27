from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_style  # noqa: E402

thesis_style.apply()
LAYER_NAMES = {str(k): v for k, v in thesis_style.LAYERS.items()}
COLORS = {"0": "#1f77b4", "1": "#d62728", "2": "#2ca02c",
          "hidden1": "#1f77b4", "hidden2": "#d62728"}


def set_accuracy(results_dir: str = "results_repro/fashion_set_fresh") -> pd.Series:
    runs = json.load(open(Path(results_dir) / "all_results.json"))
    acc = np.array([[h["val_acc"] for h in r["history"]] for r in runs]) * 100
    return pd.Series(acc.mean(axis=0), index=np.arange(1, acc.shape[1] + 1))


def figure_evolution(series: pd.DataFrame, out: Path) -> None:
    mean = series.groupby(["stat", "layer", "epoch"]).value.mean()
    acc = set_accuracy()
    fig, axes = plt.subplots(1, 3, figsize=(thesis_style.TEXT_WIDTH, 2.3))

    ax = axes[0]
    ax.plot(acc.index, acc.values, color="black")
    ax.set_title("Test accuracy (%)")
    ax.set_ylim(85, 90.5)

    ax = axes[1]
    for layer, name in LAYER_NAMES.items():
        s = mean.loc[("degree_cv_in", layer)]
        ax.plot(s.index, s.values, color=COLORS[layer], label=name)
    ax.set_title("Fan-in CV")
    ax.legend(frameon=False)

    ax = axes[2]
    for layer in ("hidden1", "hidden2"):
        s = mean.loc[("fanin_fanout_spearman", layer)]
        ax.plot(s.index, s.values, color=COLORS[layer], label=layer.replace("hidden", "h"))
    ax.set_title("Fan-in–fan-out ρ")
    ax.legend(frameon=False)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.axvline(200, color="grey", lw=0.8, ls=":")
    fig.tight_layout()
    fig.savefig(out / "structure_over_training.pdf")
    fig.savefig(out / "structure_over_training.png", dpi=150)


def figure_turnover(turnover: pd.DataFrame, out: Path) -> None:
    t = turnover[turnover.epoch < 500]
    mean = t.groupby(["layer", "epoch"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(thesis_style.TEXT_WIDTH, 2.4))
    for layer, name in LAYER_NAMES.items():
        s = mean.loc[int(layer)]
        axes[0].plot(s.index, 100 * s.survive_to_final, color=COLORS[layer], label=name)
        axes[1].plot(s.index, s.distinct_over_current, color=COLORS[layer], label=name)
    axes[0].set_title("Edges present at epoch e that\nsurvive to epoch 500 (%)")
    axes[1].set_title("Distinct edges used up to epoch e,\nper edge held (lower bound)")
    for ax in axes:
        ax.set_xlabel("Epoch e")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "edge_turnover.pdf")
    fig.savefig(out / "edge_turnover.png", dpi=150)


def figure_null_ratios(final: pd.DataFrame, out: Path) -> None:
    conditions = ["fixed random eps20", "SET", "SET post-prune", "magnitude 125k",
                  "magnitude 125k per-layer", "preferential eps20", "inverse eps20"]
    stats = {"clustering": "Clustering", "nodf": "Nestedness (NODF)",
             "spectral_ratio": "Spectral ratio"}
    df = final[final.stat.isin(stats) & final.layer.isin(list(LAYER_NAMES))].copy()
    df["ratio"] = df.value / df.null_mean
    ratio = df.groupby(["stat", "condition", "layer"]).ratio.mean()

    fig, axes = plt.subplots(1, 3, figsize=(0.88 * thesis_style.TEXT_WIDTH, 3.0), sharey=True,
                             layout="constrained")
    y = np.arange(len(conditions))
    for ax, (stat, title) in zip(axes, stats.items()):
        for k, (layer, name) in enumerate(LAYER_NAMES.items()):
            vals = [ratio.get((stat, c, layer), np.nan) for c in conditions]
            ax.barh(y + (k - 1) * 0.27, vals, height=0.27, color=COLORS[layer], label=name)
        ax.axvline(1.0, color="black", lw=0.8)
        ax.set_title(title)
    fig.supxlabel("observed / degree-preserving null", fontsize=8.5)
    names = [thesis_style.DISPLAY[c].replace(", 125k per-layer", ",\n125k per-layer")
             for c in conditions]
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(out / "null_model_ratios.pdf")
    fig.savefig(out / "null_model_ratios.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    src, out = Path(args.in_dir), Path(args.out_dir)
    if out.exists():
        sys.exit(f"{out} already exists; choose a new --out-dir rather than overwrite it")
    out.mkdir(parents=True)

    figure_evolution(pd.read_csv(src / "series_metrics.csv", dtype={"layer": str}), out)
    figure_turnover(pd.read_csv(src / "turnover.csv"), out)
    figure_null_ratios(pd.read_csv(src / "final_metrics.csv", dtype={"layer": str}), out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
