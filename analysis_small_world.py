#!/usr/bin/env python3
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RESULTS_PATH = "results/all_results.json"
FIGURES_DIR  = "figures"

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


def first_epoch_above(trajectory, threshold=1.0):
    for i, v in enumerate(trajectory):
        if np.isfinite(v) and v > threshold:
            return i + 1
    return None


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    runs = load_runs()
    n_runs = len(runs)
    n_epochs = max(len(r["metrics_over_time"]) for r in runs)
    print(f"Loaded {n_runs} runs, {n_epochs} epoch(s).\n")

    sigmas = np.array([
        r["metrics_over_time"][-1].get("small_world_sigma", np.nan)
        for r in runs if r["metrics_over_time"]
    ], dtype=float)
    val_accs = np.array([
        r["val_acc"] for r in runs if r["metrics_over_time"]
    ], dtype=float)

    rho, p = safe_spearman(sigmas, val_accs)
    mask = np.isfinite(sigmas) & np.isfinite(val_accs)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(sigmas[mask], val_accs[mask], s=50, alpha=0.8,
               edgecolors="k", linewidths=0.5, zorder=3)

    if mask.sum() >= 2 and np.std(sigmas[mask]) > 0:
        z = np.polyfit(sigmas[mask], val_accs[mask], 1)
        xs = np.linspace(sigmas[mask].min(), sigmas[mask].max(), 50)
        ax.plot(xs, np.polyval(z, xs), "r--", lw=1.5)

    ax.axvline(1.0, color="gray", ls=":", lw=1.5, label="σ = 1 (random)")

    star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    ax.set_xlabel("Small-world σ (final epoch)")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(f"σ vs Accuracy  (ρ={rho:.3f}{star}, p={p:.4f})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "small_world_scatter.pdf"))
    plt.close(fig)
    print("Saved small_world_scatter.pdf")

    n_show = min(4, n_runs // 2) if n_runs >= 2 else n_runs
    sorted_runs = sorted(runs, key=lambda r: r["val_acc"])
    bottom_runs = sorted_runs[:n_show]
    top_runs    = sorted_runs[-n_show:] if n_show > 0 else []

    epochs = list(range(1, n_epochs + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    for run in top_runs:
        traj = [snap.get("small_world_sigma", np.nan) for snap in run["metrics_over_time"]]
        traj += [np.nan] * (n_epochs - len(traj))
        ax.plot(epochs, traj, color="tab:blue", lw=1.5, alpha=0.7,
                label=f"Run {run['run_id']} (acc={run['val_acc']:.3f})")

    for run in bottom_runs:
        traj = [snap.get("small_world_sigma", np.nan) for snap in run["metrics_over_time"]]
        traj += [np.nan] * (n_epochs - len(traj))
        ax.plot(epochs, traj, color="tab:red", lw=1.5, alpha=0.7,
                label=f"Run {run['run_id']} (acc={run['val_acc']:.3f})")

    ax.axhline(1.0, color="gray", ls=":", lw=1.5, label="σ = 1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Small-world σ")
    ax.set_title("Small-world σ Trajectories: Top vs Bottom Runs")
    ax.legend(fontsize=7, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "small_world_trajectories.pdf"))
    plt.close(fig)
    print("Saved small_world_trajectories.pdf")

    valid_sigmas = sigmas[np.isfinite(sigmas)]
    print("\n" + "=" * 60)
    print(f"Small-world σ statistics (final epoch, n={len(valid_sigmas)}):")
    if len(valid_sigmas) > 0:
        print(f"  Mean σ:   {np.mean(valid_sigmas):.4f}")
        print(f"  Std σ:    {np.std(valid_sigmas):.4f}")
        print(f"  Min σ:    {np.min(valid_sigmas):.4f}")
        print(f"  Max σ:    {np.max(valid_sigmas):.4f}")
        above_1 = np.sum(valid_sigmas > 1.0)
        print(f"  Runs with σ > 1: {above_1}/{len(valid_sigmas)}")
    else:
        print("  No valid σ values.")

    print(f"\nSpearman ρ(σ, val_acc) = {rho:.4f}  (p = {p:.4f})")

    print(f"\nFirst epoch σ > 1 per run:")
    for run in runs:
        traj = [snap.get("small_world_sigma", np.nan) for snap in run["metrics_over_time"]]
        ep = first_epoch_above(traj, 1.0)
        ep_str = str(ep) if ep is not None else "never"
        print(f"  Run {run['run_id']:2d} (acc={run['val_acc']:.3f}): epoch {ep_str}")

    if n_show > 0:
        top_first = []
        bot_first = []
        for run in top_runs:
            traj = [snap.get("small_world_sigma", np.nan) for snap in run["metrics_over_time"]]
            ep = first_epoch_above(traj, 1.0)
            if ep is not None:
                top_first.append(ep)
        for run in bottom_runs:
            traj = [snap.get("small_world_sigma", np.nan) for snap in run["metrics_over_time"]]
            ep = first_epoch_above(traj, 1.0)
            if ep is not None:
                bot_first.append(ep)

        print(f"\nTop group:    {len(top_first)}/{n_show} achieve σ>1", end="")
        if top_first:
            print(f"  (mean epoch: {np.mean(top_first):.1f})")
        else:
            print()
        print(f"Bottom group: {len(bot_first)}/{n_show} achieve σ>1", end="")
        if bot_first:
            print(f"  (mean epoch: {np.mean(bot_first):.1f})")
        else:
            print()

    print("=" * 60)


if __name__ == "__main__":
    main()
