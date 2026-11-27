#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import sys
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse import load_npz, csr_matrix

LOGGER = logging.getLogger("compute_metrics")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", stream=sys.stderr)

CACHE_VERSION = 3

CONFIRMATORY = {
    "alpha", "clustering_bipartite", "assortativity", "algebraic_connectivity",
}

DENSE_LAYER_THRESHOLD = 0.9
MIN_SIDE = 20
APL_SAMPLE = 200


@contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = sys.stdout
        try:
            sys.stdout = open(os.devnull, "w")
            yield
        finally:
            sys.stdout.close()
            sys.stdout = old


def load_snapshot(snap_dir: str) -> list[np.ndarray]:
    files = sorted(glob.glob(os.path.join(snap_dir, "layer*.npz")),
                   key=lambda p: int(re.search(r"layer(\d+)", p).group(1)))
    return [(load_npz(f).toarray() != 0).astype(np.int8) for f in files]


def parse_snap_dir(snap_dir: str) -> tuple[int, int]:
    m = re.search(r"run(\d+)_epoch(\d+)", os.path.basename(snap_dir))
    return int(m.group(1)), int(m.group(2))


def layer_position(pos: int, n_layers: int) -> str:
    if pos == 0:
        return "input_adjacent"
    if pos == n_layers - 1:
        return "output_adjacent"
    return "middle"


def build_bipartite(mask: np.ndarray, drop_isolated: bool = True) -> tuple[nx.Graph, int]:
    n_rows, n_cols = mask.shape
    row_deg = mask.sum(axis=1)
    col_deg = mask.sum(axis=0)
    n_isolated = int(np.sum(row_deg == 0) + np.sum(col_deg == 0))

    B = nx.Graph()
    keep_r = range(n_rows) if not drop_isolated else np.nonzero(row_deg)[0]
    keep_c = range(n_cols) if not drop_isolated else np.nonzero(col_deg)[0]
    B.add_nodes_from((f"r{i}" for i in keep_r), bipartite=0)
    B.add_nodes_from((f"c{j}" for j in keep_c), bipartite=1)
    rows, cols = np.nonzero(mask)
    B.add_edges_from((f"r{i}", f"c{j}") for i, j in zip(rows.tolist(), cols.tolist()))
    return B, n_isolated


def build_multipartite(masks: list[np.ndarray]) -> nx.Graph:
    sizes = [masks[0].shape[0]] + [m.shape[1] for m in masks]
    offsets = np.cumsum([0] + sizes)
    G = nx.Graph()
    G.add_nodes_from(range(int(offsets[-1])))
    for ell, mask in enumerate(masks):
        rows, cols = np.nonzero(mask)
        u = rows + offsets[ell]
        v = cols + offsets[ell + 1]
        G.add_edges_from(zip(u.tolist(), v.tolist()))
    G.remove_nodes_from(list(nx.isolates(G)))
    return G


def projection_density(mask: np.ndarray) -> float:
    M = csr_matrix(mask.astype(np.int32))
    n_rows, n_cols = M.shape
    Co = (M.T @ M) if n_cols <= n_rows else (M @ M.T)
    n = min(n_rows, n_cols)
    Co = Co.tocoo()
    off = Co.row != Co.col
    e = int(np.count_nonzero(Co.data[off])) // 2
    max_poss = n * (n - 1) // 2
    return e / max_poss if max_poss else np.nan


def _powerlaw_gof_p(fit, d: np.ndarray, n_boot: int, seed: int) -> float:
    import powerlaw
    xmin = fit.power_law.xmin
    D_emp = fit.power_law.D
    n = d.size
    below = d[d < xmin]
    p_tail = np.mean(d >= xmin)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_boot):
        n_tail = int(rng.binomial(n, p_tail))
        with _quiet():
            synth_tail = np.asarray(fit.power_law.generate_random(n_tail)) if n_tail > 0 else np.array([])
        synth_body = (rng.choice(below, size=n - n_tail, replace=True)
                      if below.size > 0 else np.array([]))
        synth = np.concatenate([synth_tail, synth_body])
        if synth.size < 20 or np.unique(synth).size < 4:
            continue
        with _quiet():
            f2 = powerlaw.Fit(synth, discrete=True, verbose=False)
        if f2.power_law.D >= D_emp:
            ge += 1
    return ge / n_boot if n_boot else np.nan


def fit_power_law(degrees: np.ndarray, ctx: str = "", gof_nboot: int = 0,
                  gof_seed: int = 0) -> dict:
    import powerlaw
    d = degrees[degrees > 0]
    out = {"alpha": np.nan, "alpha_xmin": np.nan, "alpha_ks": np.nan,
           "alpha_lr_lognormal_R": np.nan, "alpha_lr_lognormal_p": np.nan,
           "alpha_gof_p": np.nan}
    if d.size < 20 or np.unique(d).size < 4:
        return out
    try:
        with _quiet():
            fit = powerlaw.Fit(d, discrete=True, verbose=False)
            out["alpha"] = float(fit.power_law.alpha)
            out["alpha_xmin"] = float(fit.power_law.xmin)
            out["alpha_ks"] = float(fit.power_law.D)
            R, p = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
            out["alpha_lr_lognormal_R"] = float(R)
            out["alpha_lr_lognormal_p"] = float(p)
        if gof_nboot > 0:
            out["alpha_gof_p"] = _powerlaw_gof_p(fit, d, gof_nboot, gof_seed)
    except Exception as exc:
        LOGGER.warning("power-law fit failed (%s): %s: %s", ctx, type(exc).__name__, exc)
    return out


def _apl_sampled(G: nx.Graph, sample: int, seed: int) -> float:
    n = G.number_of_nodes()
    if n < 2:
        return np.nan
    if n <= sample:
        return float(nx.average_shortest_path_length(G))
    rng = np.random.default_rng(seed)
    srcs = rng.choice(list(G.nodes()), size=sample, replace=False)
    total, count = 0.0, 0
    for s in srcs:
        lengths = nx.single_source_shortest_path_length(G, s)
        total += sum(lengths.values())
        count += len(lengths) - 1
    return total / count if count else np.nan


def bipartite_clustering_mean(B: nx.Graph, seed: int, sample: int = 800) -> float:
    nodes = list(B.nodes())
    if not nodes:
        return np.nan
    if len(nodes) > sample:
        rng = np.random.default_rng(seed)
        nodes = list(rng.choice(nodes, size=sample, replace=False))
    with _quiet():
        cc = nx.bipartite.clustering(B, nodes=nodes, mode="dot")
    vals = [v for v in cc.values() if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def compute_snapshot_records(masks, run_id, epoch, model, seed,
                             do_modularity=False, gof_nboot=0) -> list[dict]:
    recs: list[dict] = []

    densities = [float(m.sum()) / m.size for m in masks]
    evolved = [i for i, (d, m) in enumerate(zip(densities, masks))
               if d < DENSE_LAYER_THRESHOLD and min(m.shape) >= MIN_SIDE]
    n_evolved = len(evolved)

    def add(metric, value, scope, scope_kind, layer_index=None, layer_pos=None, side=None):
        family = ("confirmatory"
                  if (metric in CONFIRMATORY and scope_kind in ("per_layer", "full_graph"))
                  else "descriptive")
        recs.append(dict(
            model=model, run_id=run_id, epoch=epoch, metric=metric,
            value=(float(value) if value is not None and np.isfinite(value) else np.nan),
            scope=scope, scope_kind=scope_kind, layer_index=layer_index,
            layer_position=layer_pos, side=side, family=family))

    per_layer_vals: dict[str, list[tuple[float, int]]] = {}

    for pos, ell in enumerate(evolved):
        mask = masks[ell]
        lpos = layer_position(pos, n_evolved)
        scope = f"layer{ell}"
        n_edges = int(mask.sum())

        row_deg = mask.sum(axis=1).astype(int)
        col_deg = mask.sum(axis=0).astype(int)

        for side, deg in (("rows", row_deg), ("cols", col_deg)):
            add("degree_mean", float(np.mean(deg)), scope, "per_layer", ell, lpos, side)
            add("degree_max", float(np.max(deg)), scope, "per_layer", ell, lpos, side)
            pl = fit_power_law(deg, ctx=f"run{run_id} ep{epoch} layer{ell} {side}",
                               gof_nboot=gof_nboot, gof_seed=seed + ell)
            add("alpha", pl["alpha"], scope, "per_layer", ell, lpos, side)
            for k in ("alpha_xmin", "alpha_ks", "alpha_lr_lognormal_R",
                      "alpha_lr_lognormal_p", "alpha_gof_p"):
                add(k, pl[k], scope, "per_layer", ell, lpos, side)
            if side == "cols":
                per_layer_vals.setdefault("alpha", []).append((pl["alpha"], n_edges))

        B, n_isolated = build_bipartite(mask, drop_isolated=True)
        add("n_isolated", n_isolated, scope, "per_layer", ell, lpos)
        cb = bipartite_clustering_mean(B, seed + ell)
        add("clustering_bipartite", cb, scope, "per_layer", ell, lpos)
        per_layer_vals.setdefault("clustering_bipartite", []).append((cb, n_edges))

        add("projection_density", projection_density(mask), scope, "per_layer", ell, lpos)
        add("n_edges", n_edges, scope, "per_layer", ell, lpos)
        add("density", densities[ell], scope, "per_layer", ell, lpos)

    for metric, pairs in per_layer_vals.items():
        vals = np.array([v for v, _ in pairs], dtype=float)
        wts = np.array([w for _, w in pairs], dtype=float)
        finite = np.isfinite(vals)
        if finite.sum() == 0:
            continue
        v, w = vals[finite], wts[finite]
        add(metric, float(np.mean(v)), "agg_mean", "aggregation")
        add(metric, float(np.min(v)), "agg_min", "aggregation")
        add(metric, float(np.max(v)), "agg_max", "aggregation")
        if w.sum() > 0:
            add(metric, float(np.average(v, weights=w)), "agg_edge_weighted_mean", "aggregation")

    G = build_multipartite(masks)
    if G.number_of_edges() > 0:
        add("assortativity", float(nx.degree_assortativity_coefficient(G)), "full", "full_graph")
        lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        add("avg_path_length_full", _apl_sampled(lcc, APL_SAMPLE, seed), "full", "full_graph")
        if lcc.number_of_nodes() > 2:
            try:
                with _quiet():
                    ac = nx.algebraic_connectivity(lcc, method="lanczos", seed=seed)
                add("algebraic_connectivity", float(ac), "full", "full_graph")
            except Exception as exc:
                LOGGER.warning("algebraic_connectivity failed (run%d ep%d): %s: %s",
                               run_id, epoch, type(exc).__name__, exc)
                add("algebraic_connectivity", np.nan, "full", "full_graph")
        if do_modularity:
            try:
                import networkx.algorithms.community as nx_comm
                with _quiet():
                    comms = nx_comm.greedy_modularity_communities(G)
                    q = nx_comm.modularity(G, comms)
                add("modularity_full", float(q), "full", "full_graph")
            except Exception as exc:
                LOGGER.warning("modularity failed (run%d ep%d): %s: %s",
                               run_id, epoch, type(exc).__name__, exc)
                add("modularity_full", np.nan, "full", "full_graph")
    return recs


def build_valacc_lookup(results_dir: str) -> dict[tuple[int, int], float]:
    path = os.path.join(results_dir, "all_results.json")
    lut: dict[tuple[int, int], float] = {}
    if not os.path.exists(path):
        return lut
    with open(path) as f:
        runs = json.load(f)
    for r in runs:
        rid = r.get("run_id")
        if "history" in r:
            for h in r["history"]:
                lut[(rid, h["epoch"])] = h.get("val_acc", np.nan)
        elif "metrics_over_time" in r:
            for s in r["metrics_over_time"]:
                lut[(rid, s["epoch"])] = s.get("val_acc", np.nan)
    return lut


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline SET-MLP metric engine")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--model", required=True, choices=["paper", "scipy"])
    ap.add_argument("--out", default=None, help="output CSV (default: <results-dir>/metrics_long.csv)")
    ap.add_argument("--modularity", action="store_true", help="add greedy modularity (slow, layer-confounded)")
    ap.add_argument("--powerlaw-gof", action="store_true",
                    help="compute CSN bootstrap power-law plausibility p-value (slow)")
    ap.add_argument("--gof-nboot", type=int, default=200, help="bootstrap reps for --powerlaw-gof")
    ap.add_argument("--max-snapshots", type=int, default=None, help="cap for quick validation")
    ap.add_argument(
        "--run-ids",
        type=int,
        nargs="+",
        default=None,
        help="only process these run IDs (for example: --run-ids 0 1 2 3)",
    )
    ap.add_argument("--force", action="store_true", help="recompute, ignoring per-snapshot cache")
    args = ap.parse_args()

    gof_nboot = args.gof_nboot if args.powerlaw_gof else 0
    cache_key = {"v": CACHE_VERSION, "model": args.model,
                 "modularity": bool(args.modularity), "gof_nboot": gof_nboot}

    out_csv = args.out or os.path.join(args.results_dir, "metrics_long.csv")
    snap_dirs = sorted(glob.glob(os.path.join(args.results_dir, "run*_epoch*")))
    if args.run_ids is not None:
        selected_run_ids = set(args.run_ids)
        snap_dirs = [
            snap_dir for snap_dir in snap_dirs
            if parse_snap_dir(snap_dir)[0] in selected_run_ids
        ]
    if args.max_snapshots:
        snap_dirs = snap_dirs[:args.max_snapshots]
    if not snap_dirs:
        LOGGER.error("No snapshot dirs found in %s — has training been run with the "
                     "snapshot pipeline?", args.results_dir)
        sys.exit(1)

    valacc = build_valacc_lookup(args.results_dir)
    all_recs: list[dict] = []
    n_recomputed = 0

    for k, sd in enumerate(snap_dirs, 1):
        run_id, epoch = parse_snap_dir(sd)
        cache = os.path.join(sd, "_metrics.json")
        recs = None
        if os.path.exists(cache) and not args.force:
            try:
                with open(cache) as f:
                    blob = json.load(f)
                if isinstance(blob, dict) and blob.get("key") == cache_key:
                    recs = blob["records"]
            except Exception as exc:
                LOGGER.warning("unreadable cache %s (%s) — recomputing", cache, exc)
        if recs is None:
            masks = load_snapshot(sd)
            recs = compute_snapshot_records(
                masks, run_id, epoch, args.model, seed=run_id * 10000 + epoch,
                do_modularity=args.modularity, gof_nboot=gof_nboot)
            with open(cache, "w") as f:
                json.dump({"key": cache_key, "records": recs}, f)
            n_recomputed += 1
        for r in recs:
            r["val_acc"] = valacc.get((run_id, epoch), np.nan)
        all_recs.extend(recs)
        print(f"[{k}/{len(snap_dirs)}] run{run_id:03d} epoch{epoch:04d}  ({len(recs)} records)")

    LOGGER.info("recomputed %d/%d snapshots (rest served from matching cache)",
                n_recomputed, len(snap_dirs))

    df = pd.DataFrame(all_recs)
    df.to_csv(out_csv, index=False)
    print(f"\nWrote {len(df)} rows → {out_csv}")
    print("\nConfirmatory metrics present:")
    conf = df[df.family == "confirmatory"]
    print(conf.groupby(["metric", "scope"]).size().to_string())


if __name__ == "__main__":
    main()
