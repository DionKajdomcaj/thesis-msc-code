#!/usr/bin/env python3
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from collections import Counter

RESULTS_PATH = "results/all_results.json"
FIGURES_DIR  = "figures"

METRIC_LABELS = {
    "power_law_alpha": "Power-law α",
    "val_acc":         "Val Accuracy",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

def load_runs():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def safe_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, p = stats.spearmanr(x, y)
    return rho, p


def pick_snapshot_indices(n_epochs):
    if n_epochs == 1:
        return [0], ["Epoch 1"]
    if n_epochs == 2:
        return [0, n_epochs - 1], ["Early", "Final"]
    mid = n_epochs // 2
    return [0, mid, n_epochs - 1], ["Early", "Middle", "Final"]


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    runs = load_runs()
    n_runs = len(runs)
    n_epochs = max(len(r["metrics_over_time"]) for r in runs)
    print(f"Loaded {n_runs} runs, {n_epochs} epoch(s).\n")

    runs_sorted = sorted(runs, key=lambda r: r["val_acc"])
    accs = np.array([r["val_acc"] for r in runs_sorted])
    cmap = plt.cm.RdYlGn
    norm = plt.Normalize(accs.min() - 0.01, accs.max() + 0.01)

    if n_runs <= 6:
        show_runs = runs_sorted
    else:
        idx = np.linspace(0, n_runs - 1, 6, dtype=int)
        show_runs = [runs_sorted[i] for i in idx]

    snap_indices, snap_labels = pick_snapshot_indices(n_epochs)

    n_panels = len(snap_indices)
    fig, axes = plt.subplots(1, max(n_panels, 3), figsize=(5 * max(n_panels, 3), 4.5))
    if not hasattr(axes, "__len__"):
        axes = [axes]
    for i in range(n_panels, len(axes)):
        axes[i].set_visible(False)

    for panel, (si, sl) in enumerate(zip(snap_indices, snap_labels)):
        ax = axes[panel]
        for run in show_runs:
            if si >= len(run["metrics_over_time"]):
                continue
            snap = run["metrics_over_time"][si]
            deg_seq = snap.get("degree_sequence", [])
            if not deg_seq:
                continue
            counts = Counter(deg_seq)
            degs = sorted(counts.keys())
            freqs = np.array([counts[d] for d in degs], dtype=float)
            freqs /= freqs.sum()
            mask = np.array(degs) > 0
            degs_f = np.array(degs)[mask]
            freqs_f = freqs[mask]
            if len(degs_f) == 0:
                continue
            color = cmap(norm(run["val_acc"]))
            ax.scatter(degs_f, freqs_f, s=15, alpha=0.7, color=color,
                       label=f"acc={run['val_acc']:.3f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Degree k")
        ax.set_ylabel("P(k)")
        ax.set_title(f"{sl} (epoch {snap_indices[panel] + 1})")
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Degree Distributions (log-log)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "degree_distributions.pdf"))
    plt.close(fig)
    print("Saved degree_distributions.pdf")

    alphas = np.array([
        r["metrics_over_time"][-1].get("power_law_alpha", np.nan)
        for r in runs if r["metrics_over_time"]
    ], dtype=float)
    val_accs = np.array([
        r["val_acc"] for r in runs if r["metrics_over_time"]
    ], dtype=float)

    rho, p = safe_spearman(alphas, val_accs)
    mask = np.isfinite(alphas) & np.isfinite(val_accs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(alphas[mask], val_accs[mask], s=50, alpha=0.8,
               edgecolors="k", linewidths=0.5)

    if mask.sum() >= 2 and np.std(alphas[mask]) > 0:
        z = np.polyfit(alphas[mask], val_accs[mask], 1)
        xs = np.linspace(alphas[mask].min(), alphas[mask].max(), 50)
        ax.plot(xs, np.polyval(z, xs), "r--", lw=1.5)

    ax.axvspan(2, 3, alpha=0.1, color="green", label="Scale-free range (2–3)")

    star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    ax.set_xlabel("Power-law α (final epoch)")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(f"α vs Accuracy  (ρ={rho:.3f}{star}, p={p:.4f})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "alpha_vs_accuracy.pdf"))
    plt.close(fig)
    print("Saved alpha_vs_accuracy.pdf")

    valid_alphas = alphas[np.isfinite(alphas)]
    print("\n" + "=" * 60)
    print(f"Power-law α statistics (final epoch, n={len(valid_alphas)}):")
    if len(valid_alphas) > 0:
        print(f"  Mean α:   {np.mean(valid_alphas):.4f}")
        print(f"  Std α:    {np.std(valid_alphas):.4f}")
        print(f"  Min α:    {np.min(valid_alphas):.4f}")
        print(f"  Max α:    {np.max(valid_alphas):.4f}")
        in_sf = np.sum((valid_alphas >= 2) & (valid_alphas <= 3))
        print(f"  In scale-free range [2,3]: {in_sf}/{len(valid_alphas)}")
    else:
        print("  No valid α values.")

    print(f"\nSpearman ρ(α, val_acc) = {rho:.4f}  (p = {p:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
