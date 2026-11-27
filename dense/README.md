# Dense paper experiment

Masked dense NumPy reference for the Fashion-MNIST paper protocol.

```bash
# Smoke run → results_dense_smoke/
env/bin/python -m dense.experiments --quick --hidden 100

# Full paper-width run → results_dense/
env/bin/python -m dense.experiments --runs 1 --epochs 500
```

The hidden kernels are stored and multiplied as dense matrices. Use this runner
as the numerical reference when validating the sparse implementation.
