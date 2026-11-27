import numpy as np

from analysis_bestepoch import METRICS, curves
from analysis_equivalence import tost_paired


def main() -> None:
    rand = curves("fashion_prune_125k_random")
    perlayer = curves("fashion_prune_125k_perlayer")
    seeds = sorted(set(rand) & set(perlayer))
    print(f"per-layer magnitude minus random mask, 125k, seeds {seeds}")
    for name, fn in METRICS.items():
        d = np.array([fn(perlayer[s]) - fn(rand[s]) for s in seeds])
        r = tost_paired(d, margin=0.3, alpha=0.05)
        print(f"{name:6} per seed {np.round(d, 2)}  mean {r['diff']:+.2f} pp  "
              f"90% CI [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]  p = {r['p_diff']:.4f}")


if __name__ == "__main__":
    main()
