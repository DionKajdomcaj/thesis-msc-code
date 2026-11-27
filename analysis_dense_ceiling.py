import json
from pathlib import Path

import numpy as np

from analysis_bestepoch import METRICS, curves
from analysis_equivalence import tost_paired

ROOT = Path(__file__).resolve().parent / "results_repro"
PRUNE_ARMS = ["fashion_prune_125k", "fashion_prune_91k",
              "fashion_prune_125k_perlayer", "fashion_prune_125k_random"]


def dense_curves(arm: str) -> dict[int, np.ndarray]:
    with open(ROOT / arm / "all_results.json", encoding="utf-8") as handle:
        runs = json.load(handle)
    return {int(r["run_id"]): 100.0 * np.array(
        [h["val_acc"] for h in r["history"] if h.get("phase") == "dense"]) for r in runs}


def main() -> None:
    dense = dense_curves(PRUNE_ARMS[0])
    for arm in PRUNE_ARMS[1:]:
        other = dense_curves(arm)
        same = all(np.array_equal(dense[s], other[s]) for s in other)
        print(f"dense phase of {arm} identical to {PRUNE_ARMS[0]}: {same}")
    seeds = sorted(dense)
    print(f"\ndense phase, {len(dense[seeds[0]])} epochs, seeds {seeds}")
    for s in seeds:
        c = dense[s]
        print(f"  seed {s}: best {c.max():.2f} (epoch {c.argmax() + 1}), "
              f"last-50 {c[-50:].mean():.2f}, final {c[-1]:.2f}")
    for name, fn in METRICS.items():
        v = np.array([fn(dense[s]) for s in seeds])
        print(f"  {name:6} {v.mean():.2f} +/- {v.std(ddof=1):.2f}")
    windows = [dense[s].reshape(-1, 50).mean(axis=1) for s in seeds]
    print("  mean accuracy by 50-epoch window:", np.round(np.mean(windows, axis=0), 2))

    print("\npaired differences, dense minus arm (90% CI)")
    for arm in ["fashion_set_fresh", "fashion_fixprob", "fashion_prune_125k"]:
        other = curves(arm)
        shared = sorted(set(other) & set(dense))
        for name in ("best", "last50"):
            fn = METRICS[name]
            d = np.array([fn(dense[s]) - fn(other[s]) for s in shared])
            r = tost_paired(d, margin=0.25, alpha=0.05)
            print(f"  {arm:20} {name:6} n={len(shared)} per seed {np.round(d, 2)} "
                  f"mean {r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] p = {r['p_diff']:.4f}")


if __name__ == "__main__":
    main()
