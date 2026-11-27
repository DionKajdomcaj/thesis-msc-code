#!/usr/bin/env python3
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-thesis-professor")

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.sparse import load_npz

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FIGURES_OUT", ROOT / "figures" / "professor"))
CACHE = ROOT / "figures" / "professor" / "clauset_fits.csv"

DENSE_WEIGHTS = 784 * 1000 + 1000 * 1000 + 1000 * 1000 + 1000 * 10

CONDITIONS = {
    ("uniform", 1): ROOT / "results_density" / "set_eps1",
    ("uniform", 10): ROOT / "results_density" / "set_eps10_n5",
    ("uniform", 20): ROOT / "results_paper_sparse_uniform_test_1",
    ("uniform", 50): ROOT / "results_density" / "set_eps50_n5",
    ("preferential", 1): ROOT / "results_growth" / "pref_eps1",
    ("preferential", 20): ROOT / "results_growth" / "pref_n8",
    ("inverse", 1): ROOT / "results_growth" / "inv_eps1",
    ("inverse", 20): ROOT / "results_growth" / "inv_n8",
}
SNAPSHOT_FALLBACK = {
    ROOT / "results_density" / "set_eps10_n5": ROOT / "results_density" / "set_eps10",
    ROOT / "results_density" / "set_eps50_n5": ROOT / "results_density" / "set_eps50",
    ROOT / "results_growth" / "pref_n8": ROOT / "results_growth" / "pref",
    ROOT / "results_growth" / "inv_n8": ROOT / "results_growth" / "inv",
}

GROWTH_ORDER = ("uniform", "preferential", "inverse")
GROWTH_LABEL = {
    "uniform": "Uniform (paper)",
    "preferential": "Preferential",
    "inverse": "Inverse",
}
GROWTH_COLOR = {
    "uniform": "#3D5A80",
    "preferential": "#C44536",
    "inverse": "#2A9D8F",
}
LAYER_COLOR = {0: "#1B4F72", 1: "#B9770E", 2: "#1E8449"}
MATRIX_LABEL = thesis_style.LAYERS

thesis_style.apply()


def snapshot_dir(path: Path, run_id: int) -> Path:
    if (path / f"run{run_id:03d}_epoch0500").exists():
        return path
    return SNAPSHOT_FALLBACK[path]


def load_runs() -> pd.DataFrame:
    rows = []
    for (growth, epsilon), path in CONDITIONS.items():
        payload = json.loads((path / "all_results.json").read_text())
        for run in payload:
            rows.append({
                "growth": growth,
                "epsilon": epsilon,
                "run_id": int(run["run_id"]),
                "test_acc": float(run["test_acc"]),
                "val_acc": float(run["val_acc"]),
                "n_weights": int(run["n_weights"]),
                "results_dir": str(snapshot_dir(path, int(run["run_id"]))),
            })
    return pd.DataFrame(rows)


def load_histories() -> dict[int, list[np.ndarray]]:
    by_eps: dict[int, list[np.ndarray]] = {}
    for epsilon in (1, 10, 20, 50):
        path = CONDITIONS[("uniform", epsilon)] / "all_results.json"
        payload = json.loads(path.read_text())
        traces = []
        for run in payload:
            hist = run["history"]
            traces.append(np.array([h["val_acc"] for h in hist], dtype=float))
        by_eps[epsilon] = traces
    return by_eps


def layer_degrees(results_dir: str, run_id: int, layer: int) -> tuple[np.ndarray, np.ndarray]:
    path = Path(results_dir) / f"run{run_id:03d}_epoch0500" / f"layer{layer}.npz"
    matrix = load_npz(path)
    fan_in = np.asarray(matrix.sum(axis=0)).ravel().astype(np.int64)
    fan_out = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
    return fan_in, fan_out


def degree_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rec in runs.itertuples(index=False):
        fan_in, fan_out = layer_degrees(rec.results_dir, rec.run_id, layer=1)
        degrees = np.concatenate([fan_in, fan_out])
        rows.append({
            "growth": rec.growth,
            "epsilon": rec.epsilon,
            "run_id": rec.run_id,
            "degree_mean": float(degrees.mean()),
            "degree_cv": float(degrees.std() / degrees.mean()),
            "degree_max": int(degrees.max()),
        })
    return pd.DataFrame(rows)


def _fit_one(task: tuple) -> dict:
    import powerlaw

    results_dir, run_id, layer, side, growth, epsilon = task
    path = Path(results_dir) / f"run{run_id:03d}_epoch0500" / f"layer{layer}.npz"
    matrix = load_npz(path)
    axis = 0 if side == "fan-in" else 1
    degrees = np.asarray(matrix.sum(axis=axis)).ravel()
    degrees = degrees[degrees > 0]
    out = {
        "growth": growth,
        "epsilon": int(epsilon),
        "run_id": int(run_id),
        "layer": int(layer),
        "side": side,
        "n": int(degrees.size),
        "alpha": np.nan,
        "xmin": np.nan,
        "ks": np.nan,
        "n_tail": np.nan,
        "R": np.nan,
        "p": np.nan,
    }
    if degrees.size < 20 or np.unique(degrees).size < 4:
        return out
    try:
        fit = powerlaw.Fit(degrees, discrete=True, verbose=False)
        R, p = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
        xmin = float(fit.power_law.xmin)
        out.update({
            "alpha": float(fit.power_law.alpha),
            "xmin": xmin,
            "ks": float(fit.power_law.D),
            "n_tail": int(np.count_nonzero(degrees >= xmin)),
            "R": float(R),
            "p": float(p),
        })
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def clauset_tasks(runs: pd.DataFrame) -> list[tuple]:
    tasks = []
    grouped = runs.groupby(["growth", "epsilon"], sort=False)
    for (growth, epsilon), frame in grouped:
        chosen = frame.sort_values("run_id").head(3)
        for rec in chosen.itertuples(index=False):
            for layer in (0, 1, 2):
                for side in ("fan-in", "fan-out"):
                    tasks.append((
                        rec.results_dir, int(rec.run_id), layer, side, growth, int(epsilon),
                    ))
    return tasks


def load_or_fit_clauset(runs: pd.DataFrame, refit: bool) -> pd.DataFrame:
    if CACHE.exists() and not refit:
        return pd.read_csv(CACHE)
    tasks = clauset_tasks(runs)
    rows = []
    workers = min(4, os.cpu_count() or 1)
    print(f"fitting {len(tasks)} degree sequences with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fit_one, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if done % 12 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(CACHE, index=False)
    return frame


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def _mean_pm(series: pd.Series) -> str:
    return f"{100 * series.mean():.1f} ± {100 * series.std(ddof=1):.1f}"


def plot_density(runs: pd.DataFrame, histories: dict[int, list[np.ndarray]]) -> None:
    uniform = runs[runs.growth == "uniform"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(thesis_style.TEXT_WIDTH, 2.6), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    rng = np.random.default_rng(0)
    epsilons = [1, 10, 20, 50]
    for epsilon in epsilons:
        cell = uniform[uniform.epsilon == epsilon]
        x = epsilon * np.exp(rng.normal(0, 0.045, size=len(cell)))
        ax.scatter(
            x, 100 * cell.test_acc, s=14, color="#3D5A80", alpha=0.85,
            zorder=3, linewidths=0,
        )
        ax.plot(
            [epsilon], [100 * cell.test_acc.mean()], marker="D", color="#1B263B",
            markersize=5, zorder=4,
        )
    ax.set_xscale("log")
    ax.set_xticks(epsilons)
    ax.set_xticklabels(["1", "10", "20", "50"])
    ax.set_xlabel("Density parameter ε")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Final test accuracy")
    ax.set_ylim(84.5, 91.0)

    ax = axes[1]
    colors = {1: "#A8BBD1", 10: "#6C8EB0", 20: "#C44536", 50: "#1B263B"}
    for epsilon in epsilons:
        traces = histories[epsilon]
        length = min(len(t) for t in traces)
        stack = np.vstack([t[:length] for t in traces])
        epochs = np.arange(1, length + 1)
        mean = stack.mean(axis=0)
        std = stack.std(axis=0, ddof=1)
        ax.plot(epochs, 100 * mean, color=colors[epsilon], lw=1.2, label=f"ε = {epsilon} (n = {len(traces)})")
        ax.fill_between(epochs, 100 * (mean - std), 100 * (mean + std), color=colors[epsilon], alpha=0.15, lw=0)
    ax.set_xlim(1, 500)
    ax.set_ylim(40, 94)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Learning curves, uniform growth")
    ax.legend(frameon=False, loc="lower right")

    _save(fig, "01_density")


def _dodged(ax, frame: pd.DataFrame, value_col: str, ylabel: str, title: str, scale: float = 1.0) -> None:
    offsets = {"uniform": -0.22, "preferential": 0.0, "inverse": 0.22}
    rng = np.random.default_rng(1)
    for epsilon, x0 in ((1, 0), (20, 1)):
        for growth in GROWTH_ORDER:
            cell = frame[(frame.epsilon == epsilon) & (frame.growth == growth)]
            jitter = rng.uniform(-0.04, 0.04, size=len(cell))
            x = x0 + offsets[growth] + jitter
            y = scale * cell[value_col]
            ax.scatter(x, y, s=14, color=GROWTH_COLOR[growth], zorder=3, linewidths=0, alpha=0.9)
            ax.plot(
                [x0 + offsets[growth] - 0.07, x0 + offsets[growth] + 0.07],
                [y.mean(), y.mean()],
                color=GROWTH_COLOR[growth], lw=1.6, zorder=4, solid_capstyle="round",
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ε = 1\nvery sparse", "ε = 20\npaper density"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(-0.55, 1.55)


def _ccdf(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = degrees.size
    ordered = np.sort(degrees.astype(float))
    xs = np.unique(ordered[ordered >= 1])
    survival = (ordered.size - np.searchsorted(ordered, xs, side="left")) / total
    return xs, survival


def plot_growth(runs: pd.DataFrame, degrees: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(thesis_style.TEXT_WIDTH, 4.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.25], hspace=0.42, wspace=0.32)

    focus = runs[runs.epsilon.isin([1, 20])]
    ax_acc = fig.add_subplot(grid[0, 0])
    _dodged(ax_acc, focus, "test_acc", "Test accuracy (%)", "Final test accuracy", scale=100)
    ax_acc.set_ylim(83.5, 91.0)

    ax_cv = fig.add_subplot(grid[0, 1])
    _dodged(ax_cv, degrees[degrees.epsilon.isin([1, 20])], "degree_cv",
            "Degree CV",
            "Degree CV, middle hidden layer")
    ax_cv.set_ylim(0, 4.4)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GROWTH_COLOR[g],
               markersize=5, label=GROWTH_LABEL[g])
        for g in GROWTH_ORDER
    ]
    ax_cv.legend(handles=handles, frameon=False, loc="upper right")

    ax = fig.add_subplot(grid[1, :])
    for growth in GROWTH_ORDER:
        cell = (focus[(focus.growth == growth) & (focus.epsilon == 20)]
                .sort_values("run_id").head(3))
        pooled = []
        for rec in cell.itertuples(index=False):
            fan_in, _fan_out = layer_degrees(rec.results_dir, rec.run_id, layer=1)
            pooled.append(fan_in)
        xs, survival = _ccdf(np.concatenate(pooled))
        ax.loglog(xs, survival, color=GROWTH_COLOR[growth], lw=1.3, label=GROWTH_LABEL[growth])
    ax.set_xlabel("Fan-in x, middle hidden layer (ε = 20, 3 seeds pooled)")
    ax.set_ylabel("Share of neurons\nwith fan-in ≥ x")
    ax.set_title("Fan-in distribution, middle hidden layer")
    ax.legend(frameon=False, loc="lower left")
    ax.set_xlim(1, None)

    _save(fig, "02_growth_matched_density")


def plot_clauset(fits: pd.DataFrame) -> None:
    fits = fits.dropna(subset=["R", "p"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(thesis_style.TEXT_WIDTH, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})

    def panel(ax, frame: pd.DataFrame, groups: list[tuple[str, int]], title: str) -> tuple[int, int, int]:
        rng = np.random.default_rng(2)
        sig_lognormal = 0
        sig_power = 0
        total = 0
        for index, (growth, epsilon) in enumerate(groups):
            cell = frame[(frame.growth == growth) & (frame.epsilon == epsilon)]
            total += len(cell)
            for rec in cell.itertuples(index=False):
                significant = rec.p < 0.05
                if significant and rec.R < 0:
                    sig_lognormal += 1
                elif significant and rec.R > 0:
                    sig_power += 1
                ax.scatter(
                    index + rng.uniform(-0.12, 0.12),
                    rec.R,
                    s=13,
                    facecolor=LAYER_COLOR[int(rec.layer)] if significant else "none",
                    edgecolor=LAYER_COLOR[int(rec.layer)],
                    linewidths=0.7,
                    zorder=3,
                )
        ax.axhline(0, color="#888888", lw=0.8)
        ax.axhspan(-30, 0, color="#2A9D8F", alpha=0.05, zorder=0)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([
            f"{GROWTH_LABEL[g].split()[0]}\nε = {eps}" for g, eps in groups
        ])
        ax.set_title(title)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        return total, sig_lognormal, sig_power

    density_groups = [("uniform", 1), ("uniform", 10), ("uniform", 20), ("uniform", 50)]
    growth_groups = [("uniform", 20), ("preferential", 20), ("inverse", 20)]
    n1, a1, b1 = panel(axes[0], fits, density_groups, "Uniform growth, four densities")
    n2, a2, b2 = panel(axes[1], fits, growth_groups, "Three wiring rules at ε = 20")
    axes[0].set_ylabel("Likelihood ratio R\n(negative favours log-normal)")

    layer_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LAYER_COLOR[i],
               markeredgecolor=LAYER_COLOR[i], markersize=4.5, label=MATRIX_LABEL[i])
        for i in (0, 1, 2)
    ]
    open_handle = Line2D(
        [0], [0], marker="o", color="none", markerfacecolor="none",
        markeredgecolor="#555555", markersize=4.5, label="not significant (p ≥ 0.05)",
    )
    fig.legend(handles=layer_handles + [open_handle], frameon=False, loc="upper center",
               ncol=4, bbox_to_anchor=(0.5, 1.07))

    shown = fits[fits.apply(
        lambda row: (row.growth, int(row.epsilon)) in set(density_groups + growth_groups),
        axis=1,
    )].dropna(subset=["R"])
    span = float(shown.R.max() - shown.R.min())
    pad = max(1.0, 0.08 * span)
    axes[0].set_ylim(float(shown.R.min()) - pad, float(shown.R.max()) + pad)

    del n1, a1, b1, n2, a2, b2
    _save(fig, "03_clauset_lognormal")


def write_summary(runs: pd.DataFrame, degrees: pd.DataFrame, fits: pd.DataFrame) -> None:
    lines = ["growth,epsilon,n,test_mean,test_std,test_min,test_max,val_mean,weights_mean,degree_cv_mean"]
    for (growth, epsilon), cell in runs.groupby(["growth", "epsilon"]):
        deg = degrees[(degrees.growth == growth) & (degrees.epsilon == epsilon)]
        lines.append(
            f"{growth},{epsilon},{len(cell)},"
            f"{cell.test_acc.mean():.4f},{cell.test_acc.std(ddof=1):.4f},"
            f"{cell.test_acc.min():.4f},{cell.test_acc.max():.4f},"
            f"{cell.val_acc.mean():.4f},{cell.n_weights.mean():.1f},"
            f"{deg.degree_cv.mean():.4f}"
        )
    (OUT / "accuracy_summary.csv").write_text("\n".join(lines) + "\n")

    usable = fits.dropna(subset=["R", "p"])
    sig_ln = int(((usable.R < 0) & (usable.p < 0.05)).sum())
    sig_pl = int(((usable.R > 0) & (usable.p < 0.05)).sum())
    neg = int((usable.R < 0).sum())
    print("\nAccuracy (test mean ± sd)")
    for (growth, epsilon), cell in runs.groupby(["growth", "epsilon"]):
        print(f"  {growth:13} ε={epsilon:<3} n={len(cell):<2} {_mean_pm(cell.test_acc)}%"
              f"   range {100 * cell.test_acc.min():.1f}–{100 * cell.test_acc.max():.1f}")
    print(f"\nClauset comparisons: {len(usable)}")
    print(f"  R<0 (log-normal direction): {neg}")
    print(f"  significant log-normal p<0.05: {sig_ln}")
    print(f"  significant power law p<0.05: {sig_pl}")
    print(f"dense reference weights: {DENSE_WEIGHTS}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true", help="Ignore the cached Clauset CSV")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    histories = load_histories()
    degrees = degree_table(runs)
    fits = load_or_fit_clauset(runs, refit=args.refit)
    plot_density(runs, histories)
    plot_growth(runs, degrees)
    plot_clauset(fits)
    write_summary(runs, degrees, fits)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
