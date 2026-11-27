# Does Structure Explain Sparse Evolutionary Training?

Code and summary results for the MSc thesis *Does Structure Explain Sparse
Evolutionary Training? An Interventional Study* (Dion Kajdomcaj, ELTE Faculty
of Informatics, 2026).

The thesis reimplements SET-MLP (Mocanu et al., 2018), records its topology
during training, and tests whether the evolved topology explains its accuracy:
power-law fits, degree-preserving null models, growth-rule and density
interventions, fixed-mask controls, and dense-train-then-prune baselines on
Fashion-MNIST and MNIST.

## Setup

Python 3.13 was used.

```bash
python -m venv env
env/bin/pip install -r requirements.txt
```

MNIST and Fashion-MNIST are downloaded automatically into `data/` on first use.

## Layout

| path | contents |
|---|---|
| `sparse/` | sparse SET-MLP (`model.py`), training driver (`experiments.py`), dense-train-and-prune baseline (`prune_baseline.py`), unit tests |
| `dense/` | data loading and the dense reference implementation |
| `compute_metrics.py` | offline metric engine over saved topology snapshots |
| `build_curveball_masks.py` | degree-preserving (Curveball) randomisations of saved masks |
| `analysis_*.py` | the analyses behind the thesis tables and figures |
| `make_appendix_tables.py` | Appendix C tables (all paired comparisons with Holm corrections) |
| `figures/` | figure scripts and generated figures |
| `scripts/` | batch rerun script for the protocol-family-A arms |
| `results_*/` | per-run accuracies, training histories (`all_results.json`) and analysis outputs |
| `SET-MLP-Sparse-Python-Data-Structures/` | the original SET-MLP implementation by Mocanu et al., used as a reference |

## Running

Run commands from the repository root, as modules.

Train SET-MLP under the paper protocol (train on all 60k, monitor on the test
set; the arms in `results_repro/`):

```bash
env/bin/python -m sparse.experiments --dataset fashion --runs 5 --epochs 500 \
  --hidden 1000 --epsilon 20 --zeta 0.3 --growth uniform \
  --dropout 0.3 --learning-rate 0.01 --momentum 0.9 --weight-decay 0.0002 \
  --batch-size 100 --val-size 0 --snapshot-freq 10 --dense-early 20 \
  --final-prune --results-dir results_repro/my_run
```

`--val-size 10000` instead holds out a validation split (the arms in
`results_density/` and `results_growth/`; see `scripts/rerun_family_a.sh`).

Dense training followed by magnitude pruning at SET's weight budget:

```bash
env/bin/python -m sparse.prune_baseline --runs 5 --target-weights 125592 \
  --prune-scope global --val-size 0 --results-dir results_repro/my_prune
```

Use `--help` on either for all options, and `--quick` for a short smoke test.

Unit tests:

```bash
env/bin/python -m unittest sparse.test_model sparse.test_prune_baseline
```

The statistical analyses read the histories in `results_repro/`, e.g.

```bash
env/bin/python analysis_methods.py
env/bin/python analysis_equivalence.py --preset all
```

## Topology snapshots

The per-epoch topology snapshots (`results*/run*_epoch*/layer*.npz`, about
1 GB) are not in this repository. The network-structure analyses
(`compute_metrics.py`, `analysis_netstats.py`, `analysis_clauset.py`,
`analysis_gof.py`, `analysis_input_pixels.py`, `build_curveball_masks.py`)
need them; rerunning the training commands regenerates them. Their outputs are
included under `results_netstats*/`, `results_clauset_pruning/`, `results_gof/`
and `figures/`.

## Reference

Mocanu, D. C., Mocanu, E., Stone, P., Nguyen, P. H., Gibescu, M., & Liotta, A.
(2018). Scalable training of artificial neural networks with adaptive sparse
connectivity inspired by network science. *Nature Communications*, 9, 2383.
https://doi.org/10.1038/s41467-018-04316-3

## License

MIT, see `LICENSE`. This covers the thesis code; `SET-MLP-Sparse-Python-Data-Structures/`
is the original work of Mocanu et al. and keeps its authors' terms.
