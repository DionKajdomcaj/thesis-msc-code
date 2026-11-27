# Sparse paper experiment

SciPy-CSR implementation of the Fashion-MNIST paper protocol.

```bash
# Tests
env/bin/python -m unittest -v sparse.test_model

# Smoke run → results_sparse_smoke/
env/bin/python -m sparse.experiments --quick --hidden 100

# Full paper-width run → results_sparse/
env/bin/python -m sparse.experiments --runs 1 --epochs 500
```

This runner checkpoints after every non-final epoch and resumes compatible runs
automatically. Hidden kernels are sparse; the small output layer remains dense,
as specified by the paper protocol.

## Growth rule (`--growth`)

Where SET places the replacement edges after pruning. All three rules preserve
the edge count exactly, so they vary topology **at matched density** — which is
what separates "more connections" from "better-shaped connections".

| Value | Rule | Effect on the degree distribution |
|---|---|---|
| `uniform` (default) | paper rule, Mocanu et al. 2018 | unchanged; ER-like |
| `preferential` | P(node) ∝ degree + 1 (Barabási–Albert style) | heavier-tailed (CV 0.147 → 0.236) |
| `inverse` | P(node) ∝ 1 / (degree + 1) | flatter (CV 0.147 → 0.107) |

`uniform` is bit-identical to the pre-flag implementation, so earlier results
remain comparable; a regression test asserts this. Checkpoints written before the
flag existed still resume (the signature check fills in `growth="uniform"`).

```bash
# matched-density comparison at the paper's epsilon
env/bin/python -m sparse.experiments --runs 3 --epochs 500 \
    --growth preferential --results-dir results_growth/pref
```

## Final weight removal (`--final-prune`, default on)

Algorithm 1 line 15 of Mocanu et al. (2018): on the **last** epoch the smallest
weights are removed but **no** new connections are added, and the paper keeps
that reduced topology — *"we keep the topology of SC^k as the one obtained after
the last weight removal step, without adding new random connections"* (p.4).

This is why the paper's reported weight counts are ~72% of the count carried
during training. Verified against Table 3:

| architecture | during training | after final prune | paper Table 3 |
|---|---|---|---|
| 784-1000-1000-1000-10, ε=20 | 125,592 | **90,911** | **89,797** (+1.2%) |

Compression vs the 2,794,000-weight dense MLP: 30.7× here, 31.1× in the paper.

The pruned topology is saved as a **separate snapshot at epoch+1** (e.g.
`run000_epoch0501/`), so the full-topology snapshot at the final epoch is left
untouched and both can be analysed. `all_results.json` gains `n_weights_final`
and `test_acc_after_final_prune`.

Pass `--no-final-prune` to reproduce the pre-paper-audit behaviour. The flag is
deliberately **not** part of the checkpoint signature, since it runs after all
training — in-flight runs resume normally.

## Dataset and split (`--dataset`, `--val-size 0`)

| flag | meaning |
|---|---|
| `--dataset fashion` | Fashion-MNIST (default), paper Fig. 6, **500 epochs** |
| `--dataset mnist` | MNIST, paper Table 3 / Fig. 5, **1000 epochs** |
| `--val-size 10000` | thesis protocol: 50k train, clean held-out test (default) |
| `--val-size 0` | **paper protocol**: train on all 60k, monitor on the test set |

MNIST and Fashion-MNIST ship identical filenames, so each downloads to its own
directory (`data/mnist`, `data/fashion-mnist`) — sharing one would silently
train on the wrong dataset from a cached file.

`--val-size 0` reproduces what Mocanu et al. do in Keras
(`validation_data=(x_test, y_test)`): per-epoch accuracy is test accuracy and the
reported figure is the best over epochs. It is a reproduction mode only; the
thesis protocol keeps the test set clean. The runner logs a warning when it is on.

`dataset` is part of the checkpoint signature, so a run cannot silently resume
against different data. Checkpoints written before the flag existed still resume.
