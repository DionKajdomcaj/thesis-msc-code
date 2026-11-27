import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from compute_metrics import _powerlaw_gof_p, _quiet, load_snapshot, projection_density

ROOT = Path(__file__).resolve().parent
ARMS = {
    "SET, epoch 500": ("results_repro/fashion_set_fresh", "epoch0500"),
    "SET, after final prune": ("results_repro/fashion_set_fresh", "epoch0501"),
    "fixed random": ("results_repro/fashion_fixprob", "epoch0500"),
}


def projection_clustering(mask: np.ndarray) -> float:
    M = csr_matrix(mask.astype(np.float32))
    co = (M.T @ M) if M.shape[1] <= M.shape[0] else (M @ M.T)
    adj = (co.toarray() > 0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    degree = adj.sum(axis=1)
    triangles = np.einsum("ij,jk,ki->i", adj, adj, adj) / 2.0
    possible = degree * (degree - 1) / 2.0
    local = np.divide(triangles, possible, out=np.zeros_like(triangles), where=possible > 0)
    return float(local.mean())


def projection_table() -> pd.DataFrame:
    rows = []
    for arm, (rel, epoch) in ARMS.items():
        for snap in sorted((ROOT / rel).glob(f"run*_{epoch}")):
            masks = load_snapshot(str(snap))
            for layer, mask in enumerate(masks[:3]):
                rows.append({
                    "arm": arm, "snapshot": snap.name, "layer": layer,
                    "projection_density": projection_density(mask),
                    "projection_clustering": projection_clustering(mask),
                })
    return pd.DataFrame(rows)


def gof_table(n: int, n_boot: int, seed: int) -> pd.DataFrame:
    import powerlaw

    rng = np.random.default_rng(seed)
    with _quiet():
        pl = powerlaw.Power_Law(xmin=1, parameters=[2.5], discrete=True)
        samples = {
            "power law, alpha = 2.5": np.asarray(pl.generate_random(n)),
            "log-normal, mu = ln 30, sigma = 0.6": np.maximum(
                1, np.round(rng.lognormal(np.log(30), 0.6, n))),
        }
    rows = []
    for name, data in samples.items():
        with _quiet():
            fit = powerlaw.Fit(data, discrete=True, verbose=False)
        rows.append({
            "sample": name, "n": n, "n_boot": n_boot,
            "alpha": float(fit.power_law.alpha), "xmin": float(fit.power_law.xmin),
            "p_gof": _powerlaw_gof_p(fit, data, n_boot, seed),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = ROOT / args.out_dir
    if out.exists():
        sys.exit(f"{out} already exists; refusing to overwrite")
    out.mkdir(parents=True)

    proj = projection_table()
    proj.to_csv(out / "projection.csv", index=False)
    gof = gof_table(args.n, args.n_boot, args.seed)
    gof.to_csv(out / "gof_synthetic.csv", index=False)

    summary = proj.groupby("arm")[["projection_density", "projection_clustering"]].agg(["min", "max", "mean"])
    text = (f"projection of each hidden layer onto its smaller side\n{summary.round(3).to_string()}\n\n"
            f"synthetic goodness of fit\n{gof.round(3).to_string(index=False)}\n")
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
