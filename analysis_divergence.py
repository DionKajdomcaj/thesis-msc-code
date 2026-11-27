#!/usr/bin/env python3
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_PATH = "results/all_results.json"
FIGURES_DIR  = "figures"

METRIC_KEYS = [
    "degree_mean", "degree_std", "degree_skew", "clustering",
    "assortativity", "density", "avg_path_length", "global_efficiency",
    "betweenness_mean", "betweenness_max",
    "power_law_alpha", "small_world_sigma", "modularity",
]
METRIC_LABELS = {
    "degree_mean":      "Degree μ",
    "degree_std":       "Degree σ",
    "degree_skew":      "Degree Skew",
    "clustering":       "Clustering C",
    "assortativity":    "Assortativity r",
    "density":          "Density",
    "avg_path_length":  "Avg Path Length",
    "global_efficiency":"Global Efficiency",
    "betweenness_mean": "Betweenness μ",
    "betweenness_max":  "Betweenness max",
    "power_law_alpha":  "Power-law α",
    "small_world_sigma":"Small-world σ",
    "modularity":       "Modularity Q",
    "val_acc":          "Val Accuracy",
    "train_loss":       "Training Loss",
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


def build_time_series(runs):
    n_runs = len(runs)
    n_epochs = max(len(r["metrics_over_time"]) for r in runs)
    epochs = list(range(1, n_epochs + 1))

    series = {}
    for mk in METRIC_KEYS + ["val_acc", "train_loss"]:
        arr = np.full((n_runs, n_epochs), np.nan)
        for i, run in enumerate(runs):
            for j, snap in enumerate(run["metrics_over_time"]):
                arr[i, j] = snap.get(mk, np.nan)
        series[mk] = arr

    return series, epochs


def split_top_bottom(runs, frac=0.25):
    accs = np.array([r["val_acc"] for r in runs])
    n = max(1, int(len(runs) * frac))
    top_idx = np.argsort(accs)[-n:]
    bot_idx = np.argsort(accs)[:n]
    return top_idx, bot_idx


def band_plot(ax, epochs, arr, color, label):
    valid = np.isfinite(arr)
    mean = np.where(valid.any(axis=0), np.nanmean(arr, axis=0), np.nan)
    std  = np.where(valid.any(axis=0), np.nanstd(arr, axis=0), 0)
    ax.plot(epochs, mean, color=color, lw=2, label=label)
    ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2)


def first_divergence_epoch(series_top, series_bot, epochs, alpha=0.05):
    for j, ep in enumerate(epochs):
        top_vals = series_top[:, j]
        bot_vals = series_bot[:, j]
        top_vals = top_vals[np.isfinite(top_vals)]
        bot_vals = bot_vals[np.isfinite(bot_vals)]
        if len(top_vals) < 1 or len(bot_vals) < 1:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _, p = stats.mannwhitneyu(top_vals, bot_vals, alternative="two-sided")
            except ValueError:
                continue
        if p < alpha:
            return ep
    return None


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    runs = load_runs()
    n_runs = len(runs)
    print(f"Loaded {n_runs} runs.\n")

    series, epochs = build_time_series(runs)
    top_idx, bot_idx = split_top_bottom(runs)
    print(f"Top-25% runs: {sorted(top_idx)} | Bottom-25% runs: {sorted(bot_idx)}")

    if n_runs < 4:
        print("WARNING: fewer than 4 runs — top/bottom split may be trivial.")

    plot_keys = METRIC_KEYS + ["val_acc"]
    n_plots = len(plot_keys)
    n_cols = 4
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.5 * n_rows))
    axes_flat = axes.flatten()

    for idx, mk in enumerate(plot_keys):
        ax = axes_flat[idx]
        band_plot(ax, epochs, series[mk][top_idx], "tab:blue", "Top 25%")
        band_plot(ax, epochs, series[mk][bot_idx], "tab:red",  "Bottom 25%")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(METRIC_LABELS.get(mk, mk))
        ax.set_title(METRIC_LABELS.get(mk, mk))
        ax.legend(fontsize=8)

    for idx in range(len(plot_keys), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("Metric Trajectories: Top vs Bottom Performers", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "divergence_metrics.pdf"))
    plt.close(fig)
    print("Saved divergence_metrics.pdf")

    div_epochs = {}
    for mk in METRIC_KEYS:
        ep = first_divergence_epoch(series[mk][top_idx], series[mk][bot_idx], epochs)
        div_epochs[mk] = ep

    fig, ax = plt.subplots(figsize=(8, 5))
    band_plot(ax, epochs, series["val_acc"][top_idx], "tab:blue", "Top 25%")
    band_plot(ax, epochs, series["val_acc"][bot_idx], "tab:red",  "Bottom 25%")

    colors = plt.cm.Set2(np.linspace(0, 1, len(METRIC_KEYS)))
    for i, mk in enumerate(METRIC_KEYS):
        ep = div_epochs[mk]
        if ep is not None:
            ax.axvline(ep, color=colors[i], ls="--", lw=1.2, alpha=0.8,
                       label=f"{METRIC_LABELS[mk]} div @{ep}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Accuracy Divergence with Metric Divergence Points")
    ax.legend(fontsize=7, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "divergence_accuracy.pdf"))
    plt.close(fig)
    print("Saved divergence_accuracy.pdf")

    acc_div = first_divergence_epoch(
        series["val_acc"][top_idx], series["val_acc"][bot_idx], epochs)

    print("\n" + "=" * 60)
    print(f"{'Metric':<22} {'First sig. divergence epoch':>28}")
    print("-" * 60)
    for mk in METRIC_KEYS:
        lbl = METRIC_LABELS[mk]
        ep = div_epochs[mk]
        ep_str = str(ep) if ep is not None else "—"
        print(f"{lbl:<22} {ep_str:>28}")
    print(f"{'Val Accuracy':<22} {str(acc_div) if acc_div else '—':>28}")
    print("=" * 60)

    metric_divs = [v for v in div_epochs.values() if v is not None]
    if metric_divs and acc_div is not None:
        earliest = min(metric_divs)
        if earliest < acc_div:
            print(f"\n→ Structure diverges BEFORE accuracy (epoch {earliest} vs {acc_div})")
        elif earliest == acc_div:
            print(f"\n→ Structure and accuracy diverge at the SAME epoch ({earliest})")
        else:
            print(f"\n→ Accuracy diverges BEFORE structure (epoch {acc_div} vs {earliest})")
    elif not metric_divs:
        print("\n→ No significant metric divergence detected (need more runs/epochs).")
    else:
        print("\n→ Accuracy never significantly diverges (need more runs/epochs).")


if __name__ == "__main__":
    main()
