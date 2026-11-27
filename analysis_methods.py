import json
from pathlib import Path

import numpy as np

from analysis_bestepoch import curves
from analysis_equivalence import tost_paired

ROOT = Path(__file__).resolve().parent
DELTA = 0.25
METRICS = {
    "best": lambda c: c.max(),
    "last50": lambda c: c[-50:].mean(),
}

FAMILY_A = {
    "A uniform eps1": "results_density/set_eps1",
    "A uniform eps10": "results_density/set_eps10_n5",
    "A uniform eps20": "results_paper_sparse_uniform_test_1",
    "A uniform eps50": "results_density/set_eps50_n5",
    "A preferential eps20": "results_growth/pref_n8",
    "A inverse eps20": "results_growth/inv_n8",
    "A preferential eps1": "results_growth/pref_eps1",
    "A inverse eps1": "results_growth/inv_eps1",
}
FAMILY_B = ["mnist_set_n5", "mnist_fixprob_n5", "fashion_set_fresh", "fashion_fixprob",
            "fashion_set_eps15", "fashion_fixprob_eps15", "fashion_setmask_fixed",
            "fashion_setmask_curveball", "fashion_prune_125k", "fashion_prune_91k",
            "fashion_prune_125k_perlayer_n5", "fashion_prune_125k_random",
            "fashion_prune_125k_gradual"]
DENSE = "fashion_dense_500"

COMPARISONS = [
    ("Ch.4 reproduction (B)", "MNIST: SET - fixed",
     {"mnist_set_n5": 1, "mnist_fixprob_n5": -1}, "sup"),
    ("Ch.4 reproduction (B)", "Fashion: SET - fixed eps20",
     {"fashion_set_fresh": 1, "fashion_fixprob": -1}, None),
    ("Ch.4 reproduction (B)", "Fashion: SET - dense",
     {"fashion_set_fresh": 1, DENSE: -1}, "sup"),

    ("Ch.7 rewiring and capacity (B)", "SET - fixed eps20",
     {"fashion_set_fresh": 1, "fashion_fixprob": -1}, "sup"),
    ("Ch.7 rewiring and capacity (B)", "P1 SET - SET mask trained fixed",
     {"fashion_set_fresh": 1, "fashion_setmask_fixed": -1}, "eq"),
    ("Ch.7 rewiring and capacity (B)", "P1 SET mask - its Curveball shuffle",
     {"fashion_setmask_fixed": 1, "fashion_setmask_curveball": -1}, None),
    ("Ch.7 rewiring and capacity (B)", "P1 Curveball shuffle - fixed eps20",
     {"fashion_setmask_curveball": 1, "fashion_fixprob": -1}, None),
    ("Ch.7 rewiring and capacity (B)", "P1 SET mask trained fixed - fixed eps20",
     {"fashion_setmask_fixed": 1, "fashion_fixprob": -1}, "sup"),

    ("Ch.7 rewiring and capacity (B)", "fixed eps20 - fixed eps15",
     {"fashion_fixprob": 1, "fashion_fixprob_eps15": -1}, "sup"),
    ("Ch.7 rewiring and capacity (B)", "P2 SET eps20 - SET eps15",
     {"fashion_set_fresh": 1, "fashion_set_eps15": -1}, "eq"),
    ("Ch.7 rewiring and capacity (B)", "P2 SET eps15 - fixed eps15",
     {"fashion_set_eps15": 1, "fashion_fixprob_eps15": -1}, "sup"),
    ("Ch.7 rewiring and capacity (B)", "P2 SET eps20 - fixed eps15",
     {"fashion_set_fresh": 1, "fashion_fixprob_eps15": -1}, None),
    ("Ch.7 rewiring and capacity (B)", "P2 interaction: rewiring gain eps15 - eps20",
     {"fashion_set_eps15": 1, "fashion_fixprob_eps15": -1,
      "fashion_set_fresh": -1, "fashion_fixprob": 1}, "sup"),

    ("Ch.7 density and growth (A, validation)", "eps10 - eps1",
     {"A uniform eps10": 1, "A uniform eps1": -1}, None),
    ("Ch.7 density and growth (A, validation)", "eps50 - eps10",
     {"A uniform eps50": 1, "A uniform eps10": -1}, "sup"),
    ("Ch.7 density and growth (A, validation)", "eps20: preferential - uniform",
     {"A preferential eps20": 1, "A uniform eps20": -1}, "sup"),
    ("Ch.7 density and growth (A, validation)", "eps20: inverse - uniform",
     {"A inverse eps20": 1, "A uniform eps20": -1}, "eq"),
    ("Ch.7 density and growth (A, validation)", "eps1: preferential - uniform",
     {"A preferential eps1": 1, "A uniform eps1": -1}, "sup"),
    ("Ch.7 density and growth (A, validation)", "eps1: inverse - uniform",
     {"A inverse eps1": 1, "A uniform eps1": -1}, "sup"),

    ("Ch.8 pruning (B)", "magnitude 125k - SET",
     {"fashion_prune_125k": 1, "fashion_set_fresh": -1}, "sup"),
    ("Ch.8 pruning (B)", "magnitude 91k - SET",
     {"fashion_prune_91k": 1, "fashion_set_fresh": -1}, "sup"),
    ("Ch.8 pruning (B)", "per-layer 125k - SET",
     {"fashion_prune_125k_perlayer_n5": 1, "fashion_set_fresh": -1}, None),
    ("Ch.8 pruning (B)", "global - per-layer 125k",
     {"fashion_prune_125k": 1, "fashion_prune_125k_perlayer_n5": -1}, "eq"),
    ("Ch.8 pruning (B)", "magnitude 125k - random mask",
     {"fashion_prune_125k": 1, "fashion_prune_125k_random": -1}, "sup"),
    ("Ch.8 pruning (B)", "per-layer 125k - random mask",
     {"fashion_prune_125k_perlayer_n5": 1, "fashion_prune_125k_random": -1}, "sup"),
    ("Ch.8 pruning (B)", "SET - random mask",
     {"fashion_set_fresh": 1, "fashion_prune_125k_random": -1}, None),
    ("Ch.8 pruning (B)", "fixed eps20 - random mask",
     {"fashion_fixprob": 1, "fashion_prune_125k_random": -1}, None),
    ("Ch.8 pruning (B)", "random mask - fixed eps20 at 250 epochs",
     {"fashion_prune_125k_random": 1, "fashion_fixprob@250": -1}, "eq"),
    ("Ch.8 pruning (B)", "P9 gradual - one-shot 125k",
     {"fashion_prune_125k_gradual": 1, "fashion_prune_125k": -1}, "sup"),
    ("Ch.8 pruning (B)", "P9 gradual 125k - SET",
     {"fashion_prune_125k_gradual": 1, "fashion_set_fresh": -1}, "sup"),
    ("Ch.8 pruning (B)", "magnitude 125k - dense",
     {"fashion_prune_125k": 1, DENSE: -1}, None),
    ("Ch.8 pruning (B)", "P9 gradual 125k - dense",
     {"fashion_prune_125k_gradual": 1, DENSE: -1}, "eq"),
]


def full_curves(rel: str) -> dict[int, np.ndarray]:
    with open(ROOT / rel / "all_results.json", encoding="utf-8") as handle:
        runs = json.load(handle)
    return {int(r["run_id"]): 100.0 * np.array([h["val_acc"] for h in r["history"]])
            for r in runs}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return list(adjusted)


def verdict(r: dict, p_adj: float) -> str:
    different, equivalent = p_adj < 0.05, r["bound"] < DELTA
    if different and equivalent:
        return "different, below Delta"
    return "DIFFERENT" if different else "EQUIVALENT" if equivalent else "inconclusive"


def load_data() -> dict[str, dict[int, np.ndarray]]:
    data = {arm: curves(arm) for arm in FAMILY_B}
    data["fashion_fixprob@250"] = {s: c[:250] for s, c in data["fashion_fixprob"].items()}
    data[DENSE] = full_curves("results_repro/" + DENSE)
    data.update({name: full_curves(rel) for name, rel in FAMILY_A.items()})
    return data


def compute(data: dict[str, dict[int, np.ndarray]]) -> list[dict]:
    results = []
    for group, label, contrast, role in COMPARISONS:
        shared = sorted(set.intersection(*(set(data[arm]) for arm in contrast)))
        row = {"group": group, "label": label, "role": role, "n": len(shared)}
        for m, fn in METRICS.items():
            d = np.array([sum(k * fn(data[arm][s]) for arm, k in contrast.items())
                          for s in shared])
            row[m] = tost_paired(d, DELTA)
            row[m]["per_seed"] = d
        results.append(row)

    for m in METRICS:
        for g in dict.fromkeys(r["group"] for r in results):
            rows = [r for r in results if r["group"] == g]
            for r, p in zip(rows, holm([r[m]["p_diff"] for r in rows])):
                r[m]["holm_group"] = p
        for role in ("sup", "eq"):
            rows = [r for r in results if r["role"] == role]
            key = "p_diff" if role == "sup" else "p_tost"
            for r, p in zip(rows, holm([r[m][key] for r in rows])):
                r[m]["holm_primary"] = p
    return results


def main() -> None:
    data = load_data()
    print("arm means (sd over seeds); family A arms are validation accuracy")
    for arm, runs in data.items():
        cells = [f"{m} {np.mean([fn(c) for c in runs.values()]):.2f} "
                 f"+/- {np.std([fn(c) for c in runs.values()], ddof=1):.2f}"
                 for m, fn in METRICS.items()]
        print(f"  {arm:32s} n={len(runs):2d} seeds {min(runs)}-{max(runs)}  " + "  ".join(cells))

    results = compute(data)
    print(f"\npaired contrasts, 90% CI, achieved bound; verdict at Delta = {DELTA} "
          "uses the Holm p within the group")
    for m in METRICS:
        print(f"\n=== {m}{' (primary measure)' if m == 'best' else ' (robustness check)'}")
        for g in dict.fromkeys(r["group"] for r in results):
            print(f"\n  {g}  (Holm over {sum(r['group'] == g for r in results)} tests)")
            for r in (r for r in results if r["group"] == g):
                s = r[m]
                print(f"    {r['label']:44s} n={r['n']} {s['diff']:+.2f} "
                      f"[{s['ci_low']:+.2f}, {s['ci_high']:+.2f}] bound {s['bound']:.2f}  "
                      f"p {s['p_diff']:.4f} Holm {s['holm_group']:.4f}  "
                      f"{verdict(s, s['holm_group']):22s} "
                      f"(Delta 0.5: {'EQ' if s['bound'] < 0.5 else '--'})  "
                      f"per seed {np.round(s['per_seed'], 2)}")

    print("\n=== primary family, best epoch (Holm over the family)")
    for role, key, what in (("sup", "p_diff", "superiority: p"),
                            ("eq", "p_tost", f"equivalence at Delta {DELTA}: TOST p")):
        rows = [r for r in results if r["role"] == role]
        print(f"\n  {what} ({len(rows)} claims)")
        for r in sorted(rows, key=lambda r: r["best"][key]):
            s = r["best"]
            print(f"    {r['label']:44s} {s['diff']:+.2f} bound {s['bound']:.2f}  "
                  f"{key} {s[key]:.2g}  Holm {s['holm_primary']:.2g}  "
                  f"{'survives' if s['holm_primary'] < 0.05 else 'does NOT survive'}")


if __name__ == "__main__":
    main()
