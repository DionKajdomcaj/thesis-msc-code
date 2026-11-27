from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

LOGGER = logging.getLogger("analysis_clauset")

ROOT = Path(__file__).resolve().parent

PRESETS = {
    "mnist": [
        ("MNIST SET", "results_repro/mnist_set", 1000),
        ("MNIST SET post-prune", "results_repro/mnist_set", 1001),
        ("MNIST fixprob (ER)", "results_repro/mnist_fixprob", 1000),
    ],
    "fashion-controls": [
        ("Fashion SET", "results_repro/fashion_set_fresh", 500),
        ("Fashion fixprob (ER)", "results_repro/fashion_fixprob", 500),
    ],
}

MIN_NODES = 20
MIN_DISTINCT = 4


def _fit_one(task: tuple) -> dict:
    import powerlaw

    label, results_dir, epoch, run_id, layer, side = task
    path = Path(results_dir) / f"run{run_id:03d}_epoch{epoch:04d}" / f"layer{layer}.npz"
    matrix = load_npz(path)
    axis = 0 if side == "fan-in" else 1
    degrees = np.asarray(matrix.sum(axis=axis)).ravel()
    degrees = degrees[degrees > 0]
    out = {
        "condition": label,
        "results_dir": str(results_dir),
        "epoch": int(epoch),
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
    if degrees.size < MIN_NODES or np.unique(degrees).size < MIN_DISTINCT:
        out["error"] = "too few nodes or distinct degrees"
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


def discover_runs(results_dir: Path, epoch: int) -> list[int]:
    runs = []
    for path in sorted(results_dir.glob(f"run*_epoch{epoch:04d}")):
        if not path.is_dir():
            continue
        if not (path / "layer0.npz").exists():
            continue
        runs.append(int(path.name[3:6]))
    return runs


def build_tasks(conditions, layers, max_runs) -> list[tuple]:
    tasks = []
    for label, rel_dir, epoch in conditions:
        results_dir = ROOT / rel_dir
        if not results_dir.exists():
            LOGGER.warning("skipping %s: %s does not exist", label, results_dir)
            continue
        runs = discover_runs(results_dir, epoch)
        if not runs:
            LOGGER.warning("skipping %s: no runXXX_epoch%04d snapshots", label, epoch)
            continue
        if max_runs:
            runs = runs[:max_runs]
        LOGGER.info("%-24s epoch %-5d runs %s", label, epoch, runs)
        for run_id in runs:
            for layer in layers:
                for side in ("fan-in", "fan-out"):
                    tasks.append((label, str(results_dir), epoch, run_id, layer, side))
    return tasks


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["R"].notna()]
    rows = []
    for label, frame in ok.groupby("condition", sort=False):
        total = len(frame)
        neg = int((frame["R"] < 0).sum())
        negsig = int(((frame["R"] < 0) & (frame["p"] < 0.05)).sum())
        possig = int(((frame["R"] > 0) & (frame["p"] < 0.05)).sum())
        rows.append({
            "condition": label,
            "fits": total,
            "R<0": neg,
            "R<0 & p<.05": negsig,
            "pct_lognormal_sig": round(100.0 * negsig / total, 1) if total else np.nan,
            "R>0 & p<.05": possig,
            "ks_median": round(float(frame["ks"].median()), 3),
            "alpha_median": round(float(frame["alpha"].median()), 2),
        })
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = df[df["R"].notna()].copy()
    if ok.empty:
        LOGGER.warning("no successful fits; skipping figure")
        return
    conditions = list(dict.fromkeys(ok["condition"]))
    colours = {0: "#1f4e79", 1: "#c07a00", 2: "#2e8b57"}

    fig, ax = plt.subplots(figsize=(1.9 * len(conditions) + 3.0, 5.0))
    rng = np.random.default_rng(0)
    for xpos, label in enumerate(conditions):
        frame = ok[ok["condition"] == label]
        for layer, sub in frame.groupby("layer"):
            jitter = (layer - 1) * 0.16 + rng.normal(0, 0.02, len(sub))
            sig = sub["p"] < 0.05
            ax.scatter(xpos + jitter[sig.values], sub["R"][sig],
                       color=colours.get(int(layer), "#444"), s=42, zorder=3)
            ax.scatter(xpos + jitter[~sig.values], sub["R"][~sig],
                       facecolors="none", edgecolors=colours.get(int(layer), "#444"),
                       s=42, zorder=3)

    ax.axhline(0.0, color="#555", lw=1.0)
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=10)
    ax.set_ylabel("Likelihood ratio R\n(negative favours log-normal)")
    ax.set_title("Clauset power-law vs log-normal, by condition")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=colours[i],
                   label=f"layer {i} ({'784->h1' if i == 0 else f'h{i}->h{i+1}'})")
        for i in sorted(colours)
    ]
    handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="none",
                              markeredgecolor="#444", color="none",
                              label="Not significant (p >= 0.05)"))
    ax.legend(handles=handles, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    LOGGER.info("wrote %s", path)


def parse_condition(text: str) -> tuple[str, str, int]:
    if "=" not in text or "@" not in text:
        raise argparse.ArgumentTypeError(
            f"--condition must look like LABEL=DIR@EPOCH, got {text!r}"
        )
    label, rest = text.split("=", 1)
    rel_dir, epoch = rest.rsplit("@", 1)
    return (label, rel_dir, int(epoch))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Clauset power-law vs log-normal fits")
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--condition", type=parse_condition, action="append", default=[],
                    help="LABEL=DIR@EPOCH, repeatable")
    ap.add_argument("--layers", default="0,1,2",
                    help="hidden layer indices to fit (default 0,1,2; layer 3 is "
                         "the 10-node dense output and is always degenerate)")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--out", default="figures/clauset_extra.csv")
    ap.add_argument("--figure", default=None,
                    help="default: alongside --out, with a .png suffix")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    conditions = list(PRESETS.get(args.preset, [])) + list(args.condition)
    if not conditions:
        ap.error("give --preset and/or at least one --condition")

    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    tasks = build_tasks(conditions, layers, args.max_runs)
    if not tasks:
        ap.error("no snapshots matched; nothing to fit")

    LOGGER.info("fitting %d degree sequences on %d workers", len(tasks), args.workers)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_fit_one, tasks))
    else:
        rows = [_fit_one(t) for t in tasks]

    df = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    LOGGER.info("wrote %s (%d rows)", out, len(df))

    failed = df["R"].isna().sum()
    if failed:
        LOGGER.warning("%d/%d fits failed or were skipped", failed, len(df))

    summary = summarise(df)
    print()
    print(summary.to_string(index=False))
    print()
    ok = df[df["R"].notna()]
    if len(ok):
        negsig = int(((ok["R"] < 0) & (ok["p"] < 0.05)).sum())
        print(f"OVERALL: {int((ok['R'] < 0).sum())}/{len(ok)} fits favour log-normal; "
              f"{negsig}/{len(ok)} significantly (p<0.05).")

    fig_path = Path(args.figure) if args.figure else out.with_suffix(".png")
    make_figure(df, ROOT / fig_path if not Path(fig_path).is_absolute() else Path(fig_path))


if __name__ == "__main__":
    main()
