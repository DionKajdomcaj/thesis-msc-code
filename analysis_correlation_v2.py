#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s",
                    stream=sys.stdout, force=True)
LOGGER = logging.getLogger("analysis_correlation_v2")

FIGURES_DIR = "figures"

CONFIRMATORY_METRICS = (
    "alpha",
    "clustering_bipartite",
    "assortativity",
    "algebraic_connectivity",
)

DESCRIPTIVE_METRICS = (
    "degree_mean", "degree_max", "density", "n_edges", "n_isolated",
    "projection_density", "alpha_ks", "alpha_xmin",
    "alpha_lr_lognormal_R", "avg_path_length_full",
)

PRETTY = {
    "alpha": "Power-law α",
    "clustering_bipartite": "Bipartite clustering",
    "assortativity": "Assortativity r",
    "algebraic_connectivity": "Algebraic connectivity",
    "degree_mean": "Degree μ",
    "degree_max": "Degree max",
    "density": "Density",
    "n_edges": "Edge count",
    "n_isolated": "Isolated nodes",
    "projection_density": "Projection density",
    "alpha_ks": "Power-law KS D",
    "alpha_xmin": "Power-law x_min",
    "alpha_lr_lognormal_R": "Log-normal LR R",
    "avg_path_length_full": "Avg path length",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def find_metrics_csv(results_dir: str) -> str | None:
    default = os.path.join(results_dir, "metrics_long.csv")
    if os.path.exists(default):
        return default
    candidates = sorted(glob.glob(os.path.join(results_dir, "metrics*.csv")))
    if not candidates:
        return None
    if len(candidates) > 1:
        LOGGER.warning("%s: several metric CSVs, using %s",
                       results_dir, os.path.basename(candidates[-1]))
    return candidates[-1]


def read_protocol(results_dir: str) -> dict:
    path = os.path.join(results_dir, "all_results.json")
    info: dict = {"epsilon": np.nan, "zeta": np.nan, "test_acc": {}, "n_complete": 0}
    if not os.path.exists(path):
        return info
    try:
        with open(path) as handle:
            runs = json.load(handle)
    except Exception as exc:
        LOGGER.warning("%s: unreadable all_results.json (%s)", results_dir, exc)
        return info
    info["n_complete"] = len(runs)
    for run in runs:
        protocol = run.get("protocol") or {}
        if not np.isfinite(info["epsilon"]) and "epsilon" in protocol:
            info["epsilon"] = protocol["epsilon"]
            info["zeta"] = protocol.get("zeta", np.nan)
        test_acc = run.get("test_acc")
        if test_acc is not None and np.isfinite(test_acc):
            info["test_acc"][run["run_id"]] = float(test_acc)
    return info


def metric_key(row: pd.Series) -> str:
    side = row["side"]
    if isinstance(side, str) and side:
        return f"{row['metric']}|{row['scope']}|{side}"
    return f"{row['metric']}|{row['scope']}"


def load_condition(results_dir: str, tail: int) -> tuple[pd.DataFrame, dict] | None:
    csv_path = find_metrics_csv(results_dir)
    if csv_path is None:
        LOGGER.warning("%s: no metrics CSV — run compute_metrics.py on it first; skipping",
                       results_dir)
        return None
    df = pd.read_csv(csv_path)
    missing = {"run_id", "epoch", "metric", "value", "scope", "family"} - set(df.columns)
    if missing:
        LOGGER.warning("%s: CSV lacks columns %s (stale format?); skipping",
                       csv_path, sorted(missing))
        return None

    protocol = read_protocol(results_dir)
    label = os.path.basename(results_dir.rstrip("/"))
    df["key"] = df.apply(metric_key, axis=1)

    acc_rows = []
    for run_id, group in df.groupby("run_id"):
        per_epoch = (group.groupby("epoch")["val_acc"].first().dropna().sort_index())
        if per_epoch.empty:
            LOGGER.warning("%s run%03d: no val_acc in CSV; skipping run", label, run_id)
            continue
        last_epoch = int(per_epoch.index[-1])
        acc_rows.append({
            "run_id": run_id,
            "final_epoch": last_epoch,
            "val_acc_final": float(per_epoch.iloc[-1]),
            "val_acc_tail": float(per_epoch.iloc[-tail:].mean()),
            "n_tail_epochs": int(min(tail, len(per_epoch))),
            "test_acc": protocol["test_acc"].get(run_id, np.nan),
        })
    if not acc_rows:
        LOGGER.warning("%s: no usable runs; skipping", label)
        return None
    acc = pd.DataFrame(acc_rows)

    final = df.merge(acc[["run_id", "final_epoch"]],
                     left_on=["run_id", "epoch"], right_on=["run_id", "final_epoch"])
    wide = final.pivot_table(index="run_id", columns="key", values="value",
                             aggfunc="mean")
    families = (final.drop_duplicates("key").set_index("key")["family"].to_dict())
    metrics = (final.drop_duplicates("key").set_index("key")["metric"].to_dict())

    table = acc.set_index("run_id").join(wide)
    table["condition"] = label
    table["epsilon"] = protocol["epsilon"]
    table["zeta"] = protocol["zeta"]
    table = table.reset_index()

    LOGGER.info("%-38s runs=%2d  final_epochs=%s  metrics=%d",
                label, len(table), sorted(set(acc["final_epoch"])), wide.shape[1])
    return table, {"families": families, "metrics": metrics}


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 4 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
        return np.nan, np.nan, n
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p), n


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, n
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    if np.unique(rz).size < 2 or np.unique(rx).size < 2 or np.unique(ry).size < 2:
        return np.nan, np.nan, n
    design = np.column_stack([np.ones(n), rz])
    res_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    res_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.allclose(res_x, 0) or np.allclose(res_y, 0):
        return np.nan, np.nan, n
    rho = float(np.corrcoef(res_x, res_y)[0, 1])
    dof = n - 3
    if dof <= 0 or not np.isfinite(rho) or abs(rho) >= 1.0:
        return rho, np.nan, n
    t = rho * np.sqrt(dof / (1.0 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), dof)), n


def fisher_mean(rhos: list[float], weights: list[int]) -> float:
    pairs = [(r, w) for r, w in zip(rhos, weights)
             if np.isfinite(r) and abs(r) < 1.0 and w > 3]
    if not pairs:
        return np.nan
    z = np.array([np.arctanh(r) for r, _ in pairs])
    w = np.array([w - 3 for _, w in pairs], dtype=float)
    return float(np.tanh(np.sum(w * z) / np.sum(w)))


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    out = np.full(len(pvals), np.nan)
    ok = np.isfinite(pvals)
    if not ok.any():
        return out
    p = pvals[ok]
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        running = min(running, p[order[rank]] * m / (rank + 1))
        adj[order[rank]] = running
    out[ok] = np.clip(adj, 0, 1)
    return out


def reliability(table: pd.DataFrame, acc_col: str) -> dict:
    out = {"n": 0, "pearson": np.nan, "spearman": np.nan, "ceiling": np.nan,
           "sd_between": np.nan, "sd_noise_floor": np.nan}
    sub = table[[acc_col, "test_acc"]].dropna()
    out["sd_between"] = float(table[acc_col].std(ddof=1)) if len(table) > 1 else np.nan
    mean_acc = float(table[acc_col].mean()) if len(table) else np.nan
    if np.isfinite(mean_acc):
        out["sd_noise_floor"] = float(np.sqrt(mean_acc * (1 - mean_acc) / 10000))
    if len(sub) >= 4:
        out["n"] = len(sub)
        out["pearson"] = float(stats.pearsonr(sub[acc_col], sub["test_acc"])[0])
        out["spearman"] = float(stats.spearmanr(sub[acc_col], sub["test_acc"])[0])
        if out["pearson"] > 0:
            out["ceiling"] = float(np.sqrt(out["pearson"]))
    return out


def plot_accuracy_vs_condition(table: pd.DataFrame, acc_col: str, path: str) -> None:
    conditions = (table.groupby("condition")["epsilon"].first()
                  .sort_values(na_position="last").index.tolist())
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(conditions), 3.4))
    for i, cond in enumerate(conditions):
        vals = table.loc[table.condition == cond, acc_col].dropna().values
        if not len(vals):
            continue
        ax.scatter(np.full(len(vals), i) + np.random.default_rng(0).uniform(-.08, .08, len(vals)),
                   vals, s=26, alpha=.8, zorder=3, edgecolor="white", linewidth=.5)
        ax.hlines(vals.mean(), i - .25, i + .25, color="black", linewidth=1.4, zorder=4)
    eps = table.groupby("condition")["epsilon"].first()
    labels = [f"{c}\nε={eps[c]:.0f}" if np.isfinite(eps[c]) else c for c in conditions]
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel(acc_col.replace("_", " "))
    ax.set_title("Accuracy by condition (black bar = mean)")
    ax.grid(axis="y", alpha=.3)
    fig.savefig(path)
    plt.close(fig)
    LOGGER.info("wrote %s", path)


def plot_heatmap(res: pd.DataFrame, path: str, acc_col: str) -> None:
    cols = ["rho_pooled", "rho_partial_edges", "rho_within"]
    present = [c for c in cols if res[c].notna().any()]
    if res.empty or not present:
        LOGGER.warning("nothing to plot in heatmap")
        return
    res = res.sort_values("rho_pooled", key=lambda s: s.abs(), ascending=False)
    data = res[present].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(present), 1.0 + .26 * len(res)))
    vmax = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 1.0
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(len(res)):
        for j, col in enumerate(present):
            v = data[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "·", ha="center", va="center", color="grey")
                continue
            q = res.iloc[i].get(col.replace("rho", "q"), np.nan)
            star = ""
            if np.isfinite(q):
                star = "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else ""
            ax.text(j, i, f"{v:+.2f}{star}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > .6 * vmax else "black")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([{"rho_pooled": "pooled",
                         "rho_partial_edges": "partial\n(edges held fixed)",
                         "rho_within": "within\ncondition"}[c] for c in present], fontsize=8)
    ax.set_yticks(range(len(res)))
    ax.set_yticklabels(res["label"], fontsize=7)
    ax.set_title(f"Spearman ρ vs {acc_col.replace('_', ' ')}\n"
                 "stars = BH-FDR q over confirmatory family", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02, label="ρ")
    fig.savefig(path)
    plt.close(fig)
    LOGGER.info("wrote %s", path)


def plot_scatters(table: pd.DataFrame, res: pd.DataFrame, acc_col: str,
                  path: str, top: int = 8) -> None:
    ranked = res.dropna(subset=["rho_pooled"]).reindex(
        res["rho_pooled"].abs().sort_values(ascending=False).index)
    keys = ranked["key"].head(top).tolist()
    if not keys:
        LOGGER.warning("nothing to plot in scatter grid")
        return
    ncol = min(4, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.7 * nrow), squeeze=False)
    conditions = sorted(table["condition"].unique())
    cmap = plt.get_cmap("viridis", max(len(conditions), 2))
    for ax, key in zip(axes.ravel(), keys):
        row = ranked[ranked["key"] == key].iloc[0]
        for ci, cond in enumerate(conditions):
            sub = table[table.condition == cond]
            ax.scatter(sub[key], sub[acc_col], s=22, alpha=.85, color=cmap(ci),
                       label=cond if ax is axes[0, 0] else None,
                       edgecolor="white", linewidth=.4)
        x, y = table[key].to_numpy(float), table[acc_col].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 3 and np.unique(x[ok]).size > 1:
            slope, intercept = np.polyfit(x[ok], y[ok], 1)
            xs = np.linspace(x[ok].min(), x[ok].max(), 50)
            ax.plot(xs, slope * xs + intercept, color="crimson", linewidth=1, alpha=.8)
        ax.set_xlabel(row["label"], fontsize=7)
        ax.set_ylabel(acc_col.replace("_", " "), fontsize=7)
        ax.set_title(f"ρ={row['rho_pooled']:+.2f}  p={row['p_pooled']:.3f}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=.25)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)),
                   fontsize=7, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    LOGGER.info("wrote %s", path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Correlate network-science metrics with accuracy across conditions")
    ap.add_argument("results_dirs", nargs="+",
                    help="one or more directories containing a compute_metrics.py CSV")
    ap.add_argument("--accuracy", default="val_acc_tail",
                    choices=["val_acc_tail", "val_acc_final", "test_acc"],
                    help="outcome variable (default: tail-averaged validation accuracy)")
    ap.add_argument("--tail", type=int, default=5,
                    help="snapshot epochs to average for val_acc_tail (default: 5)")
    ap.add_argument("--family", default="confirmatory",
                    choices=["confirmatory", "both"],
                    help="confirmatory metrics only (default) or also descriptive ones")
    ap.add_argument("--scope", default="per_layer+full",
                    choices=["per_layer+full", "all"],
                    help="exclude cross-layer aggregations (default) or keep them")
    ap.add_argument("--figures-dir", default=FIGURES_DIR)
    args = ap.parse_args()

    os.makedirs(args.figures_dir, exist_ok=True)

    loaded = [load_condition(d, args.tail) for d in args.results_dirs]
    loaded = [item for item in loaded if item is not None]
    if not loaded:
        LOGGER.error("No usable results directories. Run compute_metrics.py first:")
        LOGGER.error("  env/bin/python compute_metrics.py --results-dir <dir> --model paper")
        sys.exit(1)

    table = pd.concat([t for t, _ in loaded], ignore_index=True)
    families: dict[str, str] = {}
    metrics: dict[str, str] = {}
    for _, meta in loaded:
        families.update(meta["families"])
        metrics.update(meta["metrics"])

    acc_col = args.accuracy
    if table[acc_col].notna().sum() < 4:
        LOGGER.error("Only %d runs have %s — need at least 4. "
                     "Try --accuracy val_acc_tail.", table[acc_col].notna().sum(), acc_col)
        sys.exit(1)

    wanted = set(CONFIRMATORY_METRICS)
    if args.family == "both":
        wanted |= set(DESCRIPTIVE_METRICS)
    keys = []
    for key, metric in metrics.items():
        if metric not in wanted or key not in table.columns:
            continue
        if args.scope == "per_layer+full" and key.split("|")[1].startswith("agg_"):
            continue
        if table[key].notna().sum() < 4 or table[key].nunique(dropna=True) < 2:
            continue
        keys.append(key)
    keys.sort()
    if not keys:
        LOGGER.error("No usable metric columns. Available metrics in CSV: %s",
                     sorted(set(metrics.values())))
        sys.exit(1)

    edge_cols = [k for k in table.columns
                 if k.startswith("n_edges|") and not k.split("|")[1].startswith("agg_")]
    if edge_cols:
        control = table[edge_cols].sum(axis=1, min_count=1).to_numpy(float)
        control_name = f"total edges ({len(edge_cols)} layers)"
    else:
        control = np.full(len(table), np.nan)
        control_name = "unavailable (no n_edges in CSV)"

    n_conditions = table["condition"].nunique()
    LOGGER.info("")
    LOGGER.info("runs=%d  conditions=%d  metrics tested=%d  outcome=%s",
                len(table), n_conditions, len(keys), acc_col)
    LOGGER.info("partial-correlation control: %s", control_name)

    y = table[acc_col].to_numpy(float)
    rows = []
    for key in keys:
        x = table[key].to_numpy(float)
        rho, p, n = spearman(x, y)
        prho, pp, _ = partial_spearman(x, y, control)
        within_rhos, within_ns = [], []
        for _, grp in table.groupby("condition"):
            r, _, nn = spearman(grp[key].to_numpy(float), grp[acc_col].to_numpy(float))
            within_rhos.append(r)
            within_ns.append(nn)
        metric = metrics[key]
        parts = key.split("|")
        pretty = PRETTY.get(metric, metric)
        label = f"{pretty} [{parts[1]}" + (f", {parts[2]}]" if len(parts) > 2 else "]")
        rows.append({
            "key": key, "label": label, "metric": metric, "scope": parts[1],
            "side": parts[2] if len(parts) > 2 else "",
            "family": families.get(key, "?"),
            "n": n, "rho_pooled": rho, "p_pooled": p,
            "rho_partial_edges": prho, "p_partial_edges": pp,
            "rho_within": fisher_mean(within_rhos, within_ns),
        })

    res = pd.DataFrame(rows)

    for stem in ("pooled", "partial_edges"):
        res[f"q_{stem}"] = np.nan
        mask = res["family"] == "confirmatory"
        if mask.any():
            res.loc[mask, f"q_{stem}"] = benjamini_hochberg(
                res.loc[mask, f"p_{stem}"].to_numpy(float))

    rel = reliability(table, acc_col)

    print("\n" + "=" * 78)
    print(f"OUTCOME RELIABILITY  (how much of the accuracy spread is real signal?)")
    print("=" * 78)
    print(f"  runs                                 {len(table)}")
    print(f"  sd of {acc_col:<28s} {rel['sd_between']:.5f}"
          if np.isfinite(rel["sd_between"]) else "  sd: n/a")
    if np.isfinite(rel["sd_noise_floor"]):
        print(f"  binomial noise floor (10k eval)      {rel['sd_noise_floor']:.5f}")
        if np.isfinite(rel["sd_between"]) and rel["sd_between"] < rel["sd_noise_floor"]:
            print("  ⚠  spread is BELOW the noise floor: between-run accuracy differences")
            print("     are not distinguishable from evaluation sampling error.")
    if rel["n"] >= 4:
        print(f"  val-vs-test agreement (n={rel['n']})        "
              f"pearson={rel['pearson']:+.2f}  spearman={rel['spearman']:+.2f}")
        if np.isfinite(rel["ceiling"]):
            print(f"  → max |ρ| any metric can show        {rel['ceiling']:.2f}  "
                  "(= sqrt(reliability))")
    else:
        print("  val-vs-test agreement                n/a (need test_acc for >=4 runs)")
    crit = np.tanh(stats.norm.ppf(.975) / np.sqrt(max(len(table) - 3, 1)))
    print(f"  smallest |ρ| significant at p<.05     {crit:.2f}  (n={len(table)})")
    n_runs = len(table)
    if n_runs < 10:
        from math import factorial
        p_perfect = 2.0 / factorial(n_runs)
        print(f"  ⚠  n={n_runs} is too small to interpret ANY rho below. P(|rho|=1) by")
        print(f"     chance = {p_perfect:.1%} per metric; across {len(keys)} metrics you expect")
        print(f"     {p_perfect * len(keys):.1f} spurious perfect correlations. Treat rho=±1.00 rows")
        print("     as noise, not results. Aim for 30+ runs per condition.")

    print("\n" + "=" * 78)
    print(f"CORRELATIONS WITH {acc_col.upper()}")
    print("=" * 78)
    show = res.reindex(res["rho_pooled"].abs().sort_values(ascending=False).index)
    header = f"{'metric':<42} {'n':>3} {'rho':>7} {'p':>7} {'q':>7} {'partial':>8} {'within':>7}"
    print(header)
    print("-" * len(header))
    for _, r in show.iterrows():
        def fmt(v, nd=3):
            return f"{v:.{nd}f}" if np.isfinite(v) else "   .   "
        print(f"{r['label'][:42]:<42} {r['n']:>3} {fmt(r['rho_pooled'],3):>7} "
              f"{fmt(r['p_pooled']):>7} {fmt(r['q_pooled']):>7} "
              f"{fmt(r['rho_partial_edges'],3):>8} {fmt(r['rho_within'],3):>7}")

    if n_conditions == 1:
        print("\nNOTE: one condition only, so 'partial' and 'within' are uninformative")
        print("      (density is constant). Add the epsilon/zeta sweep directories to")
        print("      this command to separate 'more edges' from 'better-shaped edges'.")

    print("\nAccuracy by condition:")
    summary = (table.groupby("condition")
               .agg(n=("run_id", "size"), epsilon=("epsilon", "first"),
                    zeta=("zeta", "first"),
                    acc_mean=(acc_col, "mean"), acc_sd=(acc_col, "std"),
                    acc_min=(acc_col, "min"), acc_max=(acc_col, "max"))
               .sort_values("epsilon"))
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    spread = table[acc_col].max() - table[acc_col].min()
    print(f"\nTotal accuracy range across all runs: {spread:.4f}")
    if spread < 0.01:
        print("⚠  Under 1 percentage point. There is too little variance in the outcome")
        print("   for a correlational result. Widen the sweep (more extreme epsilon,")
        print("   or vary the growth rule) before interpreting any rho above.")

    res_path = os.path.join(args.figures_dir, "v2_correlations.csv")
    res.to_csv(res_path, index=False)
    tbl_path = os.path.join(args.figures_dir, "v2_run_table.csv")
    table.to_csv(tbl_path, index=False)
    LOGGER.info("wrote %s", res_path)
    LOGGER.info("wrote %s", tbl_path)

    plot_accuracy_vs_condition(table, acc_col,
                               os.path.join(args.figures_dir, "v2_accuracy_vs_condition.pdf"))
    plot_heatmap(res, os.path.join(args.figures_dir, "v2_correlation_heatmap.pdf"), acc_col)
    plot_scatters(table, res, acc_col,
                  os.path.join(args.figures_dir, "v2_correlation_scatters.pdf"))


if __name__ == "__main__":
    main()
