from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr

HIDDEN_LAYERS = (0, 1, 2)

CONDITIONS = {
    "fixed random eps20":      ("results_repro/fashion_fixprob", 500, range(5), "B"),
    "fixed random eps15":      ("results_repro/fashion_fixprob_eps15", 500, range(5), "B"),
    "SET":                     ("results_repro/fashion_set_fresh", 500, range(5), "B"),
    "SET post-prune":          ("results_repro/fashion_set_fresh", 501, range(5), "B"),
    "magnitude 125k":          ("results_repro/fashion_prune_125k", 500, range(5), "B"),
    "magnitude 91k":           ("results_repro/fashion_prune_91k", 500, range(5), "B"),
    "magnitude 125k per-layer": ("results_repro/fashion_prune_125k_perlayer_n5", 500, range(5), "B"),
    "random mask 125k":        ("results_repro/fashion_prune_125k_random", 500, range(5), "B"),
    "uniform eps1":            ("results_density/set_eps1", 500, range(8), "A"),
    "uniform eps10":           ("results_density/set_eps10_n5", 500, range(5), "A"),
    "uniform eps20":           ("results_paper_sparse_uniform_test_1", 500, range(8), "A"),
    "uniform eps50":           ("results_density/set_eps50_n5", 500, range(5), "A"),
    "preferential eps1":       ("results_growth/pref_eps1", 500, range(8), "A"),
    "preferential eps20":      ("results_growth/pref_n8", 500, range(8), "A"),
    "inverse eps1":            ("results_growth/inv_eps1", 500, range(8), "A"),
    "inverse eps20":           ("results_growth/inv_n8", 500, range(8), "A"),
}
SNAPSHOT_FALLBACK = {
    "results_repro/fashion_prune_125k_perlayer_n5": "results_repro/fashion_prune_125k_perlayer",
    "results_density/set_eps10_n5": "results_density/set_eps10",
    "results_density/set_eps50_n5": "results_density/set_eps50",
    "results_growth/pref_n8": "results_growth/pref",
    "results_growth/inv_n8": "results_growth/inv",
}
SERIES_DIR = "results_repro/fashion_set_fresh"
SERIES_RUNS = range(5)


def snapshot_dir(directory: str, run_id: int, epoch: int) -> Path:
    path = Path(directory) / f"run{run_id:03d}_epoch{epoch:04d}"
    if not path.exists() and directory in SNAPSHOT_FALLBACK:
        return Path(SNAPSHOT_FALLBACK[directory]) / path.name
    return path


def load_layer(directory: str, run_id: int, epoch: int, layer: int) -> np.ndarray:
    m = load_npz(snapshot_dir(directory, run_id, epoch) / f"layer{layer}.npz")
    return (m.toarray() != 0).astype(np.float32)


def degree_cv(deg: np.ndarray) -> float:
    return float(deg.std() / deg.mean()) if deg.mean() > 0 else np.nan


def latapy_clustering(M: np.ndarray) -> float:
    values = []
    for A in (M, M.T):
        deg = A.sum(axis=1)
        A = A[deg > 0]
        deg = deg[deg > 0]
        shared = A @ A.T
        np.fill_diagonal(shared, 0.0)
        union = deg[:, None] + deg[None, :] - shared
        second = shared > 0
        jac = np.where(second, shared / np.maximum(union, 1.0), 0.0)
        n_second = second.sum(axis=1)
        values.append(np.where(n_second > 0, jac.sum(axis=1) / np.maximum(n_second, 1), 0.0))
    return float(np.concatenate(values).mean())


def _nodf_side(A: np.ndarray) -> tuple[float, int]:
    deg = A.sum(axis=1)
    shared = A @ A.T
    smaller = np.minimum(deg[:, None], deg[None, :])
    paired = np.where((deg[:, None] != deg[None, :]) & (smaller > 0),
                      shared / np.maximum(smaller, 1.0), 0.0)
    iu = np.triu_indices(A.shape[0], k=1)
    return float(paired[iu].sum()), iu[0].size


def nodf(M: np.ndarray) -> float:
    rows, n_rows = _nodf_side(M)
    cols, n_cols = _nodf_side(M.T)
    return 100.0 * (rows + cols) / (n_rows + n_cols)


def spectral_ratio(M: np.ndarray) -> float:
    s = svds(csr_matrix(M), k=2, return_singular_vectors=False, random_state=0)
    s = np.sort(s)[::-1]
    return float(s[1] / s[0])


def layer_stats(M: np.ndarray) -> dict:
    return {
        "n_edges": float(M.sum()),
        "degree_cv_out": degree_cv(M.sum(axis=1)),
        "degree_cv_in": degree_cv(M.sum(axis=0)),
        "isolated_out": float((M.sum(axis=1) == 0).sum()),
        "isolated_in": float((M.sum(axis=0) == 0).sum()),
        "clustering": latapy_clustering(M),
        "nodf": nodf(M),
        "spectral_ratio": spectral_ratio(M),
    }


NULL_STATS = ("clustering", "nodf", "spectral_ratio")


def curveball(M: np.ndarray, rng: np.random.Generator, n_trades: int | None = None) -> np.ndarray:
    rows = [set(np.flatnonzero(r)) for r in M]
    n = len(rows)
    if n_trades is None:
        n_trades = int(5 * n * np.log(n))
    pairs = rng.integers(0, n, size=(n_trades, 2))
    for a, b in pairs:
        if a == b:
            continue
        ra, rb = rows[a], rows[b]
        only_a, only_b = ra - rb, rb - ra
        if not only_a and not only_b:
            continue
        pool = list(only_a | only_b)
        rng.shuffle(pool)
        k = len(only_a)
        rows[a] = (ra & rb) | set(pool[:k])
        rows[b] = (ra & rb) | set(pool[k:])
    out = np.zeros_like(M)
    for i, cols in enumerate(rows):
        out[i, list(cols)] = 1.0
    return out


def fanin_fanout(masks: list[np.ndarray]) -> dict:
    out = {}
    for h in (1, 2):
        fan_in = masks[h - 1].sum(axis=0)
        fan_out = masks[h].sum(axis=1)
        out[f"hidden{h}"] = float(spearmanr(fan_in, fan_out)[0])
    return out


def final_task(task: tuple) -> list[dict]:
    label, directory, epoch, run_id, family, n_null = task
    masks = [load_layer(directory, run_id, epoch, l) for l in HIDDEN_LAYERS]
    rng = np.random.default_rng(1000 * run_id + epoch)
    base = {"condition": label, "family": family, "run_id": run_id, "epoch": epoch}
    rows = []
    for layer, M in zip(HIDDEN_LAYERS, masks):
        observed = layer_stats(M)
        nulls = [layer_stats(curveball(M, rng)) for _ in range(n_null)]
        for stat, value in observed.items():
            row = {**base, "layer": layer, "stat": stat, "value": value}
            if stat in NULL_STATS and nulls:
                vals = np.array([n[stat] for n in nulls])
                sd = vals.std(ddof=1) if vals.size > 1 else np.nan
                row.update(null_mean=vals.mean(), null_sd=sd,
                           z=(value - vals.mean()) / sd if sd and sd > 0 else np.nan)
            rows.append(row)
    for scope, rho in fanin_fanout(masks).items():
        rows.append({**base, "layer": scope, "stat": "fanin_fanout_spearman", "value": rho})
    return rows


def series_task(task: tuple) -> list[dict]:
    directory, run_id, epoch = task
    masks = [load_layer(directory, run_id, epoch, l) for l in HIDDEN_LAYERS]
    rows = []
    for layer, M in zip(HIDDEN_LAYERS, masks):
        for stat, value in layer_stats(M).items():
            rows.append({"run_id": run_id, "epoch": epoch, "layer": layer,
                         "stat": stat, "value": value})
    for scope, rho in fanin_fanout(masks).items():
        rows.append({"run_id": run_id, "epoch": epoch, "layer": scope,
                     "stat": "fanin_fanout_spearman", "value": rho})
    return rows


def turnover_task(task: tuple) -> list[dict]:
    directory, run_id, epochs = task
    rows = []
    for layer in HIDDEN_LAYERS:
        edges = {}
        for e in epochs:
            M = load_layer(directory, run_id, e, layer)
            edges[e] = set(np.flatnonzero(M.ravel()))
        final = edges[500]
        seen: set = set()
        for e in epochs:
            seen |= edges[e]
            now = edges[e]
            rows.append({
                "run_id": run_id, "layer": layer, "epoch": e,
                "n_edges": len(now),
                "jaccard_to_final": len(now & final) / len(now | final),
                "survive_to_final": len(now & final) / len(now),
                "distinct_edges_seen": len(seen),
                "distinct_over_current": len(seen) / len(now),
            })
    return rows


def saved_epochs(directory: str, run_id: int) -> list[int]:
    found = sorted(int(p.name.split("epoch")[1]) for p in Path(directory).glob(f"run{run_id:03d}_epoch*"))
    return [e for e in found if e <= 500]


def run_pool(fn, tasks, workers, label):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), start=1):
            rows.extend(f.result())
            print(f"[{label} {i}/{len(tasks)}]", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-null", type=int, default=20, help="randomisations per layer")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 conditions, 2 nulls")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if out.exists():
        sys.exit(f"{out} already exists; choose a new --out-dir rather than overwrite it")
    out.mkdir(parents=True)

    conditions = CONDITIONS
    series_runs, n_null = SERIES_RUNS, args.n_null
    if args.quick:
        conditions = {k: CONDITIONS[k] for k in ("fixed random eps20", "SET")}
        series_runs, n_null = range(1), 2

    final_tasks = []
    for label, (directory, epoch, runs, family) in conditions.items():
        for r in runs:
            if snapshot_dir(directory, r, epoch).exists():
                final_tasks.append((label, directory, epoch, r, family, n_null))
            else:
                print(f"skip {label} run{r}: no snapshot", file=sys.stderr)

    final = run_pool(final_task, final_tasks, args.workers, "final")
    final.to_csv(out / "final_metrics.csv", index=False)

    epochs = {r: saved_epochs(SERIES_DIR, r) for r in series_runs}
    if args.quick:
        epochs = {r: e[:3] + [500] for r, e in epochs.items()}
    series = run_pool(series_task, [(SERIES_DIR, r, e) for r in series_runs for e in epochs[r]],
                      args.workers, "series")
    series.to_csv(out / "series_metrics.csv", index=False)

    turnover = run_pool(turnover_task, [(SERIES_DIR, r, epochs[r]) for r in series_runs],
                        args.workers, "turnover")
    turnover.to_csv(out / "turnover.csv", index=False)

    summary = (final.groupby(["condition", "family", "layer", "stat"], sort=False)
               [["value", "null_mean", "z"]].mean().reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    print(f"\nwrote {out}/final_metrics.csv, series_metrics.csv, turnover.csv, summary.csv")


if __name__ == "__main__":
    main()
