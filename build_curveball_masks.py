from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

from analysis_netstats import curveball

HIDDEN_LAYERS = (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--epoch", type=int, default=500)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261122)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new --out rather than overwrite it")

    for run_id in range(args.runs):
        src = os.path.join(args.source, f"run{run_id:03d}_epoch{args.epoch:04d}")
        dst = out / f"run{run_id:03d}_epoch{args.epoch:04d}"
        dst.mkdir(parents=True)
        rng = np.random.default_rng([args.seed, run_id])
        for layer in HIDDEN_LAYERS:
            M = (load_npz(os.path.join(src, f"layer{layer}.npz")).toarray() != 0).astype(np.float32)
            R = curveball(M, rng)
            if not (np.array_equal(M.sum(0), R.sum(0)) and np.array_equal(M.sum(1), R.sum(1))):
                raise RuntimeError(f"run {run_id} layer {layer}: degrees changed")
            save_npz(dst / f"layer{layer}.npz", csr_matrix(R))
            shared = float((M * R).sum() / M.sum())
            print(f"run {run_id} layer {layer}: {int(M.sum())} edges, degrees preserved, "
                  f"{100 * shared:.1f}% of edges kept in place")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
