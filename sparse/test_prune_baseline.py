from __future__ import annotations

import argparse
import tempfile
import unittest

import numpy as np

from sparse.prune_baseline import cubic_target, experiment_signature, run_experiment


def _args(results_dir, schedule="oneshot", **overrides):
    values = dict(
        hidden=20, dropout=0.0, learning_rate=0.01, momentum=0.9,
        weight_decay=0.0002, batch_size=10, dense_epochs=6, finetune_epochs=2,
        target_weights=500, prune_scope="global", prune_steps=1, val_size=10,
        dataset="fashion", resume=False, results_dir=results_dir,
        schedule=schedule, prune_start=2,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _data(seed=0, n=40):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 784), dtype=np.float32)
    y = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=n)]
    return x, y


class CubicScheduleTests(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(cubic_target(50, 50, 250, 2_784_000, 115_592), 2_784_000)
        self.assertEqual(cubic_target(10, 50, 250, 2_784_000, 115_592), 2_784_000)
        self.assertEqual(cubic_target(250, 50, 250, 2_784_000, 115_592), 115_592)
        self.assertEqual(cubic_target(400, 50, 250, 2_784_000, 115_592), 115_592)

    def test_monotone_and_front_loaded(self):
        budgets = [cubic_target(t, 50, 250, 2_784_000, 115_592) for t in range(50, 251)]
        self.assertTrue(all(a >= b for a, b in zip(budgets, budgets[1:])))
        removed_by_100 = 2_784_000 - cubic_target(100, 50, 250, 2_784_000, 115_592)
        self.assertGreater(removed_by_100, 0.5 * (2_784_000 - 115_592))


class SignatureTests(unittest.TestCase):
    def test_oneshot_signature_has_no_new_fields(self):
        signature = experiment_signature(_args("unused"))
        self.assertNotIn("schedule", signature)
        self.assertNotIn("prune_start", signature)

    def test_gradual_signature_records_the_schedule(self):
        signature = experiment_signature(_args("unused", schedule="gradual", prune_start=3))
        self.assertEqual(signature["schedule"], "gradual")
        self.assertEqual(signature["prune_start"], 3)


class GradualRunTests(unittest.TestCase):
    def _run(self, schedule):
        x, y = _data()
        with tempfile.TemporaryDirectory() as directory:
            return run_experiment(0, x, y, x[:10], y[:10], x[:10], y[:10],
                                  _args(directory, schedule=schedule))

    def test_gradual_ramp_reaches_the_budget_before_fine_tuning(self):
        result = self._run("gradual")
        history = result["history"]
        self.assertEqual([h["phase"] for h in history],
                         ["dense"] * 2 + ["pruning"] * 4 + ["finetune"] * 2)
        weights = [h["n_weights"] for h in history]
        dense_total = 784 * 20 + 20 * 20 + 20 * 20 + 20 * 10
        self.assertEqual(weights[:3], [dense_total] * 3)
        self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])))
        self.assertTrue(all(w == 500 for w in weights[6:]))
        self.assertEqual(result["n_weights"], 500)

    def test_oneshot_unchanged(self):
        history = self._run("oneshot")["history"]
        self.assertEqual([h["phase"] for h in history], ["dense"] * 6 + ["finetune"] * 2)
        self.assertTrue(all(h["n_weights"] == 500 for h in history[6:]))


if __name__ == "__main__":
    unittest.main()
