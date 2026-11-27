from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent

DEFAULT_MARGIN = 0.5
SENSITIVITY = (0.25, 0.5, 1.0)

PRESETS = {
    "fashion-rewire": (
        "Fashion: SET vs fixprob (does rewiring help?)",
        "results_repro/fashion_fixprob", "results_repro/fashion_set_fresh",
    ),
    "mnist-rewire": (
        "MNIST: SET vs fixprob (does rewiring help?)",
        "results_repro/mnist_fixprob", "results_repro/mnist_set",
    ),
    "growth20-pref": (
        "eps=20: uniform vs preferential growth",
        "results_paper_sparse_uniform_test_1", "results_growth/pref",
    ),
    "growth20-inv": (
        "eps=20: uniform vs inverse growth",
        "results_paper_sparse_uniform_test_1", "results_growth/inv",
    ),
    "growth1-pref": (
        "eps=1: uniform vs preferential growth",
        "results_density/set_eps1", "results_growth/pref_eps1",
    ),
    "growth1-inv": (
        "eps=1: uniform vs inverse growth",
        "results_density/set_eps1", "results_growth/inv_eps1",
    ),
    "density-tail": (
        "Density tail: eps=10 vs eps=50",
        "results_density/set_eps10", "results_density/set_eps50",
    ),
    "fashion-prune": (
        "Fashion: SET vs magnitude pruning at 125.6k",
        "results_repro/fashion_prune_125k", "results_repro/fashion_set_fresh",
    ),
}


def best_epoch_acc(run: dict) -> float:
    history = [h for h in run["history"] if h.get("phase", "sparse") != "dense"]
    return max(float(h["val_acc"]) for h in history)


def load_arm(rel_dir: str, metric: str = "final") -> tuple[dict[int, float], int | None]:
    path = ROOT / rel_dir / "all_results.json"
    if not path.exists():
        return {}, None
    with open(path, encoding="utf-8") as handle:
        results = json.load(handle)
    val_size = (results[0].get("signature") or {}).get("val_size") if results else None
    if metric == "best" and val_size != 0:
        raise SystemExit(f"{rel_dir}: best-epoch accuracy needs a per-epoch test curve "
                         f"(protocol family B, val_size 0); this arm has val_size {val_size}")
    accs = {
        int(r["run_id"]): (best_epoch_acc(r) if metric == "best" else float(r["test_acc"])) * 100.0
        for r in results
        if r.get("test_acc") is not None
    }
    return accs, val_size


def tost_paired(diffs: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    n = diffs.size
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    return _tost_from(mean, se, df, n, margin, alpha, sd)


def tost_welch(a: np.ndarray, b: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    na, nb = a.size, b.size
    mean = float(b.mean() - a.mean())
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / (
        (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    )
    sd = math.sqrt((va + vb) / 2)
    return _tost_from(mean, se, df, min(na, nb), margin, alpha, sd)


def _tost_from(mean, se, df, n, margin, alpha, sd) -> dict:
    if se == 0:
        se = 1e-12
    t_lower = (mean + margin) / se
    t_upper = (mean - margin) / se
    p_lower = 1.0 - stats.t.cdf(t_lower, df)
    p_upper = stats.t.cdf(t_upper, df)
    p_tost = max(p_lower, p_upper)

    tcrit = stats.t.ppf(1.0 - alpha, df)
    ci_low, ci_high = mean - tcrit * se, mean + tcrit * se
    bound = max(abs(ci_low), abs(ci_high))

    t_diff = mean / se
    p_diff = 2.0 * (1.0 - stats.t.cdf(abs(t_diff), df))

    return {
        "n": int(n), "diff": mean, "sd": sd, "se": se, "df": float(df),
        "ci_low": ci_low, "ci_high": ci_high, "bound": bound,
        "p_tost": p_tost, "p_diff": p_diff,
        "equivalent": bool(p_tost < alpha),
        "different": bool(p_diff < 0.05),
    }


def verdict(res: dict, margin: float) -> str:
    if res["different"] and res["equivalent"]:
        return "TRIVIAL DIFFERENCE (real but smaller than margin)"
    if res["different"]:
        return "DIFFERENT"
    if res["equivalent"]:
        return f"EQUIVALENT within {margin} pp"
    return "INCONCLUSIVE (underpowered)"


def run_comparison(label, dir_a, dir_b, margin, allow_cross, metric="final") -> None:
    a_acc, a_vs = load_arm(dir_a, metric)
    b_acc, b_vs = load_arm(dir_b, metric)

    print(f"\n{'=' * 78}\n{label}\n  A = {dir_a}\n  B = {dir_b}")
    if not a_acc or not b_acc:
        missing = dir_a if not a_acc else dir_b
        print(f"  SKIPPED: no results yet in {missing}")
        return
    if a_vs != b_vs and not allow_cross:
        print(f"  SKIPPED: protocol mismatch (val_size {a_vs} vs {b_vs}). "
              "Training-set sizes differ; pass --allow-cross-protocol to override.")
        return

    shared = sorted(set(a_acc) & set(b_acc))
    paired = len(shared) >= 3 and len(shared) == len(a_acc) == len(b_acc)

    if paired:
        diffs = np.array([b_acc[k] - a_acc[k] for k in shared])
        res = tost_paired(diffs, margin)
        mode = f"paired, n={len(shared)}"
        detail = "  per-seed diffs: " + ", ".join(f"{d:+.2f}" for d in diffs)
    else:
        a = np.array([a_acc[k] for k in sorted(a_acc)])
        b = np.array([b_acc[k] for k in sorted(b_acc)])
        res = tost_welch(a, b, margin)
        mode = f"Welch, n={a.size} vs {b.size}"
        detail = f"  A mean {a.mean():.2f} (sd {a.std(ddof=1):.2f}) | B mean {b.mean():.2f} (sd {b.std(ddof=1):.2f})"

    print(f"  {mode}")
    print(detail)
    print(f"  diff (B-A) = {res['diff']:+.3f} pp   90% CI [{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]")
    print(f"  p_difference = {res['p_diff']:.4f}   p_TOST(margin={margin}) = {res['p_tost']:.4f}")
    print(f"  --> {verdict(res, margin)}")
    print(f"  ACHIEVED BOUND: can exclude effects larger than {res['bound']:.2f} pp")

    sens = []
    for m in SENSITIVITY:
        r = (tost_paired(diffs, m) if paired
             else tost_welch(a, b, m))
        sens.append(f"{m}pp:{'EQ' if r['equivalent'] else 'no'}")
    print("  sensitivity -> " + "  ".join(sens))


def parse_compare(text: str):
    if "=" not in text or ":" not in text:
        raise argparse.ArgumentTypeError("use LABEL=DIR_A:DIR_B")
    label, rest = text.split("=", 1)
    dir_a, dir_b = rest.split(":", 1)
    return (label, dir_a, dir_b)


def main() -> None:
    ap = argparse.ArgumentParser(description="TOST equivalence tests for null claims")
    ap.add_argument("--preset", default="all",
                    help="'all', or a comma-separated subset of: " + ", ".join(PRESETS))
    ap.add_argument("--compare", type=parse_compare, action="append", default=[],
                    help="LABEL=DIR_A:DIR_B, repeatable")
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                    help=f"equivalence margin in percentage points (default {DEFAULT_MARGIN})")
    ap.add_argument("--metric", choices=("final", "best"), default="final",
                    help="final-epoch test accuracy, or the best per-epoch test accuracy "
                         "(family B only; pruning runs use the fine-tune phase)")
    ap.add_argument("--allow-cross-protocol", action="store_true",
                    help="compare arms with different val_size (NOT recommended)")
    args = ap.parse_args()

    chosen = []
    if args.preset == "all":
        chosen = [(lab, a, b) for lab, a, b in PRESETS.values()]
    elif args.preset:
        for key in args.preset.split(","):
            key = key.strip()
            if key not in PRESETS:
                ap.error(f"unknown preset {key!r}; choose from {', '.join(PRESETS)}")
            chosen.append(PRESETS[key])
    chosen += args.compare

    print(f"TOST equivalence tests | metric = {args.metric} | margin = {args.margin} pp | alpha = 0.05")
    print("Equivalence means the 90% CI lies entirely within +/- margin.")
    for label, dir_a, dir_b in chosen:
        run_comparison(label, dir_a, dir_b, args.margin, args.allow_cross_protocol, args.metric)

    print(f"\n{'=' * 78}")
    print("Quote the ACHIEVED BOUND in the thesis. It is margin-free and answers")
    print("'what effect could you have detected?' directly.")


if __name__ == "__main__":
    main()
