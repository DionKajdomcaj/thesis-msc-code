from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_netstats import CONDITIONS, HIDDEN_LAYERS, load_layer, snapshot_dir


def active_counts(masks: list[np.ndarray]) -> dict:
    fan_in = [m.sum(axis=0) for m in masks]
    fan_out = [m.sum(axis=1) for m in masks[1:]]
    return {
        "hidden1": int(((fan_in[0] > 0) & (fan_out[0] > 0)).sum()),
        "hidden2": int(((fan_in[1] > 0) & (fan_out[1] > 0)).sum()),
        "hidden3": int((fan_in[2] > 0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        sys.exit(f"{args.out} already exists; choose a new --out rather than overwrite it")

    rows = []
    for label, (directory, epoch, runs, family) in CONDITIONS.items():
        for r in runs:
            if not snapshot_dir(directory, r, epoch).exists():
                continue
            masks = [load_layer(directory, r, epoch, l) for l in HIDDEN_LAYERS]
            for layer, n in active_counts(masks).items():
                rows.append({"condition": label, "family": family, "run_id": r,
                             "layer": layer, "active": n})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.pivot_table(index="condition", columns="layer", values="active",
                         aggfunc="mean", sort=False).round(0).to_string())


if __name__ == "__main__":
    main()
