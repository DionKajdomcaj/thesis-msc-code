import json
import sys
from pathlib import Path

import numpy as np

from analysis_equivalence import tost_paired

ROOT = Path(__file__).resolve().parent / "results_repro"
METRICS = {
    "final": lambda c: c[-1],
    "best": lambda c: c.max(),
    "last50": lambda c: c[-50:].mean(),
}
ARMS = ["mnist_set", "mnist_fixprob", "fashion_set_fresh", "fashion_fixprob",
        "fashion_fixprob_eps15", "fashion_prune_125k", "fashion_prune_91k",
        "fashion_prune_125k_perlayer", "fashion_prune_125k_random"]
PAIRS = [
    ("MNIST: fixed -> SET", "mnist_fixprob", "mnist_set"),
    ("fixed eps20 -> SET", "fashion_fixprob", "fashion_set_fresh"),
    ("fixed eps15 -> fixed eps20", "fashion_fixprob_eps15", "fashion_fixprob"),
    ("fixed eps15 -> SET", "fashion_fixprob_eps15", "fashion_set_fresh"),
    ("SET -> prune 125k", "fashion_set_fresh", "fashion_prune_125k"),
    ("SET -> prune 91k", "fashion_set_fresh", "fashion_prune_91k"),
    ("SET -> prune 125k per-layer", "fashion_set_fresh", "fashion_prune_125k_perlayer"),
    ("per-layer -> global 125k", "fashion_prune_125k_perlayer", "fashion_prune_125k"),
    ("random mask -> magnitude", "fashion_prune_125k_random", "fashion_prune_125k"),
    ("random mask -> SET", "fashion_prune_125k_random", "fashion_set_fresh"),
    ("random mask -> fixed eps20", "fashion_prune_125k_random", "fashion_fixprob"),
]


def curves(arm: str) -> dict[int, np.ndarray]:
    with open(ROOT / arm / "all_results.json", encoding="utf-8") as handle:
        runs = json.load(handle)
    return {
        int(r["run_id"]): 100.0 * np.array(
            [h["val_acc"] for h in r["history"]
             if h.get("phase", "sparse") not in ("dense", "pruning")])
        for r in runs
    }


def main() -> None:
    data = {arm: curves(arm) for arm in ARMS}
    print("arm means (sd over seeds)")
    for arm, runs in data.items():
        cells = []
        for name, fn in METRICS.items():
            v = np.array([fn(c) for c in runs.values()])
            cells.append(f"{name} {v.mean():.2f} +/- {v.std(ddof=1):.2f}")
        print(f"  {arm:30s} n={len(runs)}  " + "  ".join(cells))

    print("\npaired differences (B - A), 90% CI, p, achieved bound")
    for label, a, b in PAIRS:
        shared = sorted(set(data[a]) & set(data[b]))
        for name, fn in METRICS.items():
            d = np.array([fn(data[b][k]) - fn(data[a][k]) for k in shared])
            r = tost_paired(d, 0.5)
            print(f"  {label:30s} {name:6s} n={len(shared)} {r['diff']:+.2f} "
                  f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] p={r['p_diff']:.4f} "
                  f"bound={r['bound']:.2f} per-seed {d.min():+.2f}..{d.max():+.2f}")

    fixed, rand = data["fashion_fixprob"], data["fashion_prune_125k_random"]
    print("\nrandom mask vs fixed eps20 at 250 sparse epochs")
    for name, f_fixed in [("best", lambda c: c[:250].max()),
                          ("last50", lambda c: c[200:250].mean())]:
        shared = sorted(set(fixed) & set(rand))
        d = np.array([METRICS[name](rand[k]) - f_fixed(fixed[k]) for k in shared])
        r = tost_paired(d, 0.5)
        print(f"  {name:6s} fixed@250 {np.mean([f_fixed(fixed[k]) for k in shared]):.2f} "
              f"diff {r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
              f"p={r['p_diff']:.3f} bound={r['bound']:.2f}")


FAMILY_A = {
    "uniform eps1": "results_density/set_eps1",
    "uniform eps10": "results_density/set_eps10",
    "uniform eps20": "results_paper_sparse_uniform_test_1",
    "uniform eps50": "results_density/set_eps50",
    "preferential eps20": "results_growth/pref",
    "inverse eps20": "results_growth/inv",
    "preferential eps1": "results_growth/pref_eps1",
    "inverse eps1": "results_growth/inv_eps1",
}
FAMILY_A_PAIRS = [
    ("eps1 -> eps10", "uniform eps1", "uniform eps10"),
    ("eps10 -> eps50", "uniform eps10", "uniform eps50"),
    ("eps20: uniform -> preferential", "uniform eps20", "preferential eps20"),
    ("eps20: uniform -> inverse", "uniform eps20", "inverse eps20"),
    ("eps1: uniform -> preferential", "uniform eps1", "preferential eps1"),
    ("eps1: uniform -> inverse", "uniform eps1", "inverse eps1"),
]


def family_a() -> None:
    from analysis_equivalence import tost_welch

    root = Path(__file__).resolve().parent
    data, final_test = {}, {}
    for name, rel in FAMILY_A.items():
        with open(root / rel / "all_results.json", encoding="utf-8") as handle:
            runs = json.load(handle)
        data[name] = {int(r["run_id"]): 100.0 * np.array([h["val_acc"] for h in r["history"]])
                      for r in runs}
        final_test[name] = {int(r["run_id"]): 100.0 * float(r["test_acc"]) for r in runs}

    metrics = {"best val": METRICS["best"], "last50 val": METRICS["last50"]}
    print("family A arm means (sd over seeds)")
    for name, runs in data.items():
        cells = [f"final test {np.mean(list(final_test[name].values())):.2f} "
                 f"+/- {np.std(list(final_test[name].values()), ddof=1):.2f}"]
        for label, fn in metrics.items():
            v = np.array([fn(c) for c in runs.values()])
            cells.append(f"{label} {v.mean():.2f} +/- {v.std(ddof=1):.2f}")
        print(f"  {name:20s} n={len(runs):2d}  " + "  ".join(cells))

    print("\nfamily A differences (B - A): paired when seed sets match, else Welch")
    for label, a, b in FAMILY_A_PAIRS:
        shared = sorted(set(data[a]) & set(data[b]))
        paired = len(shared) >= 3 and len(shared) == len(data[a]) == len(data[b])
        measures = {"final test": None, **metrics}
        for name, fn in measures.items():
            va = {k: (final_test[a][k] if fn is None else fn(c)) for k, c in data[a].items()}
            vb = {k: (final_test[b][k] if fn is None else fn(c)) for k, c in data[b].items()}
            if paired:
                r = tost_paired(np.array([vb[k] - va[k] for k in shared]), 0.5)
            else:
                r = tost_welch(np.array(list(va.values())), np.array(list(vb.values())), 0.5)
            print(f"  {label:32s} {name:10s} {'paired' if paired else 'Welch':6s} "
                  f"{r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
                  f"p={r['p_diff']:.4f} pTOST={r['p_tost']:.3f} bound={r['bound']:.2f}")


if __name__ == "__main__":
    sys.exit(family_a() if "--family-a" in sys.argv else main())
