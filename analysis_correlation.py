#!/usr/bin/env python3
import json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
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

def load_final_snapshot_data():
    with open(RESULTS_PATH) as f:
        runs = json.load(f)

    data = {k: [] for k in METRIC_KEYS + ["val_acc"]}
    for run in runs:
        if not run["metrics_over_time"]:
            continue
        snap = run["metrics_over_time"][-1]
        for k in METRIC_KEYS:
            data[k].append(snap.get(k, np.nan))
        data["val_acc"].append(run["val_acc"])

    return {k: np.array(v, dtype=float) for k, v in data.items()}


def load_all_runs():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def build_epoch_correlation(runs):
    n_epochs = max(len(r["metrics_over_time"]) for r in runs)
    epochs = []
    rhos = {mk: [] for mk in METRIC_KEYS}
    pvals = {mk: [] for mk in METRIC_KEYS}

    for j in range(n_epochs):
        epoch_label = None
        for mk in METRIC_KEYS:
            vals = []
            accs = []
            for run in runs:
                if j >= len(run["metrics_over_time"]):
                    continue
                snap = run["metrics_over_time"][j]
                v = snap.get(mk, np.nan)
                a = snap.get("val_acc", np.nan)
                if np.isfinite(v) and np.isfinite(a):
                    vals.append(v)
                    accs.append(a)
                if epoch_label is None:
                    epoch_label = snap.get("epoch", j + 1)

            x, y = np.array(vals), np.array(accs)
            rho, p = safe_spearman(x, y)
            rhos[mk].append(rho)
            pvals[mk].append(p)

        epochs.append(epoch_label if epoch_label is not None else j + 1)

    return epochs, rhos, pvals


def significance_star(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def safe_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, p = stats.spearmanr(x, y)
    return rho, p


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    data = load_final_snapshot_data()
    n_runs = len(data["val_acc"])
    print(f"Loaded {n_runs} runs.\n")

    if n_runs < 3:
        print("WARNING: fewer than 3 runs — correlations unreliable.")

    all_keys = METRIC_KEYS + ["val_acc"]

    n = len(all_keys)
    rho_mat = np.full((n, n), np.nan)
    p_mat   = np.ones((n, n))
    for i, ki in enumerate(all_keys):
        for j, kj in enumerate(all_keys):
            rho_mat[i, j], p_mat[i, j] = safe_spearman(data[ki], data[kj])

    labels = [METRIC_LABELS.get(k, k) for k in all_keys]
    annot = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            r = rho_mat[i, j]
            s = significance_star(p_mat[i, j])
            annot[i, j] = f"{r:.2f}{s}" if np.isfinite(r) else "—"

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(rho_mat, xticklabels=labels, yticklabels=labels,
                annot=annot, fmt="", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Spearman Correlation Matrix (final epoch)")
    fig.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.pdf"))
    plt.close(fig)
    print("Saved correlation_heatmap.pdf")

    n_metrics = len(METRIC_KEYS)
    n_cols = 4
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
    axes = axes.flatten()
    for idx, mk in enumerate(METRIC_KEYS):
        ax = axes[idx]
        x, y = data[mk], data["val_acc"]
        mask = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[mask], y[mask], s=40, alpha=0.8, edgecolors="k", linewidths=0.5)
        rho, p = safe_spearman(x, y)
        if mask.sum() >= 2 and np.std(x[mask]) > 0:
            z = np.polyfit(x[mask], y[mask], 1)
            xs = np.linspace(x[mask].min(), x[mask].max(), 50)
            ax.plot(xs, np.polyval(z, xs), "r--", lw=1)
        ax.set_xlabel(METRIC_LABELS[mk])
        ax.set_ylabel("Val Accuracy")
        star = significance_star(p)
        ax.set_title(f"ρ={rho:.2f}{star}  p={p:.3f}", fontsize=9)

    for idx in range(len(METRIC_KEYS), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Network Metrics vs Validation Accuracy", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "correlation_scatters.pdf"))
    plt.close(fig)
    print("Saved correlation_scatters.pdf")

    print("\n" + "=" * 60)
    print(f"{'Metric':<22} {'ρ':>6} {'p':>8} {'sig':>4}")
    print("-" * 60)
    rows = []
    for mk in METRIC_KEYS:
        rho, p = safe_spearman(data[mk], data["val_acc"])
        rows.append((mk, rho, p))
    rows.sort(key=lambda r: abs(r[1]) if np.isfinite(r[1]) else 0, reverse=True)
    for mk, rho, p in rows:
        star = significance_star(p)
        lbl = METRIC_LABELS[mk]
        print(f"{lbl:<22} {rho:>6.3f} {p:>8.4f} {star:>4}")
    print("=" * 60)

    valid = [(mk, rho, p) for mk, rho, p in rows if np.isfinite(rho)]
    if valid:
        pos = max(valid, key=lambda r: r[1])
        neg = min(valid, key=lambda r: r[1])
        print(f"\nStrongest positive: {METRIC_LABELS[pos[0]]} (ρ={pos[1]:.3f})")
        print(f"Strongest negative: {METRIC_LABELS[neg[0]]} (ρ={neg[1]:.3f})")

    runs = load_all_runs()
    epochs, rhos, pvals = build_epoch_correlation(runs)

    if len(epochs) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        cmap_ts = plt.cm.tab20(np.linspace(0, 1, len(METRIC_KEYS)))
        for i, mk in enumerate(METRIC_KEYS):
            rho_arr = np.array(rhos[mk], dtype=float)
            p_arr = np.array(pvals[mk], dtype=float)
            label = METRIC_LABELS.get(mk, mk)
            ax.plot(epochs, rho_arr, lw=1.8, color=cmap_ts[i], label=label)
            sig_mask = p_arr < 0.05
            if sig_mask.any():
                sig_epochs = np.array(epochs)[sig_mask]
                sig_rhos = rho_arr[sig_mask]
                ax.scatter(sig_epochs, sig_rhos, s=30, color=cmap_ts[i],
                           edgecolors="k", linewidths=0.5, zorder=5)

        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Spearman ρ (metric vs val_acc)")
        ax.set_title("Correlation Strength Over Training")
        ax.legend(fontsize=7, loc="best", ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "correlation_over_time.pdf"))
        plt.close(fig)
        print("Saved correlation_over_time.pdf")

        print("\n" + "=" * 70)
        print(f"{'Metric':<22} {'Epoch of max |ρ|':>18} {'ρ':>7} {'p':>8}")
        print("-" * 70)
        for mk in METRIC_KEYS:
            rho_arr = np.array(rhos[mk], dtype=float)
            p_arr = np.array(pvals[mk], dtype=float)
            finite = np.isfinite(rho_arr)
            if finite.any():
                best_idx = np.argmax(np.abs(np.where(finite, rho_arr, 0)))
                lbl = METRIC_LABELS.get(mk, mk)
                print(f"{lbl:<22} {epochs[best_idx]:>18} {rho_arr[best_idx]:>7.3f} {p_arr[best_idx]:>8.4f}")
        print("=" * 70)


if __name__ == "__main__":
    main()
