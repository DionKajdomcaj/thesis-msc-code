from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from compute_metrics import fit_power_law

MIN_NODES = 20


def _parse_condition(text: str) -> tuple[str, Path, int]:
    label, _, spec = text.partition("=")
    directory, _, epoch = spec.rpartition("@")
    if not label or not directory or not epoch:
        raise argparse.ArgumentTypeError(f"expected LABEL=DIR@EPOCH, got {text!r}")
    return label, Path(directory), int(epoch)


def _fit_cell(task: tuple) -> dict:
    label, directory, epoch, run_id, layer, side, nboot = task
    path = directory / f"run{run_id:03d}_epoch{epoch:04d}" / f"layer{layer}.npz"
    degrees = np.asarray(load_npz(path).sum(axis=0 if side == "fan-in" else 1)).ravel()
    degrees = degrees[degrees > 0].astype(int)
    row = {"condition": label, "epoch": epoch, "run_id": run_id, "layer": layer,
           "side": side, "n": degrees.size}
    if degrees.size < MIN_NODES:
        return row
    fit = fit_power_law(degrees, ctx=f"{label} run{run_id} L{layer} {side}",
                        gof_nboot=nboot, gof_seed=run_id)
    row.update({"alpha": fit["alpha"], "xmin": fit["alpha_xmin"], "ks": fit["alpha_ks"],
                "R": fit["alpha_lr_lognormal_R"], "p_lr": fit["alpha_lr_lognormal_p"],
                "p_gof": fit["alpha_gof_p"]})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", type=_parse_condition, action="append", required=True,
                    help="LABEL=DIR@EPOCH; repeatable")
    ap.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sides", nargs="+", default=["fan-in", "fan-out"],
                    choices=["fan-in", "fan-out"])
    ap.add_argument("--nboot", type=int, default=1000,
                    help="bootstrap replicates; CSN recommend ~2500 for p to ±0.01")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f"{args.out} already exists; choose a new --out rather than overwrite it")

    tasks = [(label, directory, epoch, run, layer, side, args.nboot)
             for label, directory, epoch in args.condition
             for run in args.runs for layer in args.layers for side in args.sides]
    print(f"{len(tasks)} cells x {args.nboot} bootstrap replicates; each cell takes "
          "minutes, lines appear as cells finish", file=sys.stderr, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_fit_cell, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(f"[{done}/{len(tasks)}] ", end="", file=sys.stderr)
            print(f"{row['condition']:<24} run{row['run_id']} L{row['layer']} "
                  f"{row['side']:<7} R={row.get('R', np.nan):+7.2f} "
                  f"p_gof={row.get('p_gof', np.nan):.3f}", file=sys.stderr, flush=True)

    fields = ["condition", "epoch", "run_id", "layer", "side", "n",
              "alpha", "xmin", "ks", "R", "p_lr", "p_gof"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["condition"], r["run_id"], r["layer"], r["side"])))

    fitted = [r for r in rows if "p_gof" in r and not np.isnan(r["p_gof"])]
    rejected = sum(r["p_gof"] < 0.1 for r in fitted)
    print(f"\n{rejected}/{len(fitted)} cells reject the power law (p_gof < 0.1)")


if __name__ == "__main__":
    main()
