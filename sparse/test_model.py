from __future__ import annotations

import argparse
import os
import pickle
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from compute_metrics import load_snapshot
from dense.experiments import PaperSETMLP
from sparse.experiments import (
    _load_checkpoint,
    experiment_signature,
    load_init_masks,
    save_topology_snapshot,
)
from sparse.model import GROWTH_RULES, SReLU, SparseHidden, SparsePaperSETMLP


class SparseLayerTests(unittest.TestCase):
    def test_sparse_edge_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(4)
        layer = SparseHidden(4, 3, epsilon=20, rng=rng)
        x = rng.normal(size=(5, 4)).astype(np.float32)
        upstream = rng.normal(size=(5, 3)).astype(np.float32)
        gradients, _ = layer.backward(x, upstream)

        epsilon = 1e-3
        for index in range(min(6, layer.W.nnz)):
            original = float(layer.W.data[index])
            layer.W.data[index] = original + epsilon
            positive = float(np.sum(layer.forward(x) * upstream))
            layer.W.data[index] = original - epsilon
            negative = float(np.sum(layer.forward(x) * upstream))
            layer.W.data[index] = original
            numerical = (positive - negative) / (2 * epsilon)
            self.assertAlmostEqual(
                float(gradients.weights[index]), numerical, delta=2e-3
            )

    def test_srelu_parameter_gradients_match_finite_difference(self):
        rng = np.random.default_rng(5)
        layer = SReLU(3, rng)
        x = np.array(
            [[-1.2, 0.2, 6.0], [-0.7, 0.5, 7.0]], dtype=np.float32
        )
        upstream = rng.normal(size=x.shape).astype(np.float32)
        layer.forward(x)
        _, gradients = layer.backward(upstream)

        epsilon = 1e-3
        for name in ("t_left", "a_left", "t_right", "a_right"):
            parameter = getattr(layer, name)
            original = float(parameter[0])
            parameter[0] = original + epsilon
            positive = float(np.sum(layer.forward(x) * upstream))
            parameter[0] = original - epsilon
            negative = float(np.sum(layer.forward(x) * upstream))
            parameter[0] = original
            numerical = (positive - negative) / (2 * epsilon)
            self.assertAlmostEqual(
                float(gradients[name][0]), numerical, delta=3e-3
            )

    def test_rewire_preserves_unique_topology_and_edge_count(self):
        rng = np.random.default_rng(7)
        layer = SparseHidden(20, 15, epsilon=3, rng=rng)
        count = layer.W.nnz
        removed, added = layer.rewire(0.3, rng)
        rows, cols = layer.edge_coordinates()
        linear = rows * layer.n_out + cols

        self.assertEqual(count, layer.W.nnz)
        self.assertEqual(removed, added)
        self.assertEqual(np.unique(linear).size, count)
        self.assertEqual(layer.velocity.shape, layer.W.data.shape)
        self.assertEqual(layer.topology_mask().nnz, count)
        self.assertEqual(int(np.count_nonzero(layer.W.data == 0.0)), added)

    def test_zero_zeta_leaves_topology_unchanged(self):
        rng = np.random.default_rng(19)
        layer = SparseHidden(30, 20, epsilon=4, rng=rng)
        before = layer.topology_mask().toarray().copy()
        weights = layer.W.data.copy()

        removed, added = layer.rewire(0.0, rng)

        np.testing.assert_array_equal(layer.topology_mask().toarray(), before)
        np.testing.assert_array_equal(layer.W.data, weights)
        self.assertEqual((removed, added), (0, 0))

    def test_rewire_growth_is_uniform_across_source_rows(self):
        rng = np.random.default_rng(17)
        layer = SparseHidden(400, 400, epsilon=20, rng=rng)

        removed, added = layer.rewire(1.0, rng)
        row_degrees = np.diff(layer.W.indptr)
        quarter_totals = np.add.reduceat(row_degrees, np.arange(0, 400, 100))

        self.assertEqual(removed, layer.no_params)
        self.assertEqual(added, layer.no_params)
        self.assertLess(
            abs(float(np.corrcoef(np.arange(400), row_degrees)[0, 1])),
            0.1,
        )
        self.assertLess(
            abs(float(quarter_totals[0] - quarter_totals[-1]))
            / float(quarter_totals.mean()),
            0.15,
        )


class GrowthRuleTests(unittest.TestCase):

    @staticmethod
    def _layer(seed=23, n_in=300, n_out=300, epsilon=20):
        return SparseHidden(n_in, n_out, epsilon, np.random.default_rng(seed))

    def test_uniform_is_unchanged_by_the_new_flag(self):
        implicit = self._layer()
        implicit.rewire(0.3, np.random.default_rng(5))
        explicit = self._layer()
        explicit.rewire(0.3, np.random.default_rng(5), "uniform")
        np.testing.assert_array_equal(explicit.W.indices, implicit.W.indices)
        np.testing.assert_array_equal(explicit.W.indptr, implicit.W.indptr)

    def test_every_rule_preserves_edge_count_and_uniqueness(self):
        for rule in GROWTH_RULES:
            with self.subTest(rule=rule):
                layer = self._layer()
                expected = layer.W.nnz
                removed, added = layer.rewire(0.3, np.random.default_rng(31), rule)
                rows, cols = layer.edge_coordinates()
                linear = rows * layer.n_out + cols
                self.assertEqual(layer.W.nnz, expected)
                self.assertEqual(removed, added)
                self.assertEqual(np.unique(linear).size, expected)
                self.assertEqual(layer.velocity.shape, layer.W.data.shape)

    def test_growth_biases_new_edges_toward_or_away_from_hubs(self):
        directions = {}
        for rule in GROWTH_RULES:
            layer = self._layer()
            rng = np.random.default_rng(77)
            layer.W.data = rng.normal(size=layer.W.nnz).astype(np.float32)
            layer.rewire(0.3, rng, rule)
            rows, _ = layer.edge_coordinates()
            total = np.diff(layer.W.indptr).astype(float)
            added = np.bincount(rows[layer.W.data == 0.0],
                                minlength=layer.n_in).astype(float)
            directions[rule] = float(np.corrcoef(total - added, added)[0, 1])

        self.assertGreater(directions["preferential"], 0.25)
        self.assertLess(directions["inverse"], -0.25)
        self.assertLess(abs(directions["uniform"]), 0.2)

    def test_preferential_concentrates_degree_and_inverse_flattens_it(self):
        spreads = {}
        for rule in GROWTH_RULES:
            layer = self._layer()
            rng = np.random.default_rng(77)
            for _ in range(15):
                layer.W.data += rng.normal(0.0, 0.01,
                                           size=layer.W.nnz).astype(np.float32)
                layer.rewire(0.3, rng, rule)
            degrees = np.diff(layer.W.indptr).astype(float)
            spreads[rule] = float(degrees.std() / degrees.mean())

        self.assertGreater(spreads["preferential"], spreads["uniform"] * 1.4)
        self.assertLess(spreads["inverse"], spreads["uniform"] * 0.9)

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            self._layer().rewire(0.3, np.random.default_rng(1), "barabasi")
        with self.assertRaises(ValueError):
            SparsePaperSETMLP(
                hidden=8, epsilon=2, zeta=0.3, dropout=0.0, learning_rate=0.01,
                momentum=0.9, weight_decay=0.0002, seed=1, growth="nope",
            )

    def test_model_threads_growth_through_to_layers(self):
        model = SparsePaperSETMLP(
            hidden=64, epsilon=10, zeta=0.3, dropout=0.0, learning_rate=0.01,
            momentum=0.9, weight_decay=0.0002, seed=2, growth="preferential",
        )
        before = [layer.W.nnz for layer in model.hidden]
        model.hidden[0].W.data[:] = np.random.default_rng(0).normal(
            size=model.hidden[0].W.nnz)
        model.rewire()
        self.assertEqual([layer.W.nnz for layer in model.hidden], before)

    def test_checkpoint_predating_the_flag_still_resumes(self):
        args = argparse.Namespace(
            hidden=8, epsilon=2, zeta=0.3, dropout=0.0, learning_rate=0.01,
            momentum=0.9, weight_decay=0.0002, batch_size=5, epochs=2,
            val_size=10, growth="uniform", dataset="fashion",
        )
        signature = experiment_signature(args)
        legacy = {k: v for k, v in signature.items()
                  if k not in ("growth", "dataset")}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pkl")
            with open(path, "wb") as handle:
                pickle.dump({"signature": legacy, "completed_epoch": 7,
                             "model": None, "history": [], "snapshot_epochs": []}, handle)
            self.assertEqual(_load_checkpoint(path, signature)["completed_epoch"], 7)
            with self.assertRaises(ValueError):
                _load_checkpoint(path, dict(signature, growth="preferential"))
            with self.assertRaises(ValueError):
                _load_checkpoint(path, dict(signature, dataset="mnist"))


class FinalPruneTests(unittest.TestCase):

    def test_prune_removes_without_regrowing(self):
        rng = np.random.default_rng(3)
        layer = SparseHidden(200, 150, epsilon=20, rng=rng)
        layer.W.data = rng.normal(size=layer.W.nnz).astype(np.float32)
        before = layer.W.nnz

        removed = layer.prune(0.3)

        self.assertEqual(layer.W.nnz, before - removed)
        self.assertLess(layer.W.nnz, before)
        self.assertEqual(layer.velocity.shape, layer.W.data.shape)
        self.assertAlmostEqual(removed / before, 0.3, delta=0.05)

    def test_prune_keeps_exactly_the_largest_magnitude_edges(self):
        rng = np.random.default_rng(8)
        layer = SparseHidden(120, 120, epsilon=20, rng=rng)
        layer.W.data = rng.normal(size=layer.W.nnz).astype(np.float32)
        survivors = set(np.abs(layer.W.data[layer._keep_mask(0.3)]).tolist())

        layer.prune(0.3)

        self.assertEqual(set(np.abs(layer.W.data).tolist()), survivors)
        positive = layer.W.data[layer.W.data > 0]
        self.assertGreater(positive.min(), 0.0)

    def test_prune_is_a_no_op_at_zeta_zero(self):
        rng = np.random.default_rng(12)
        layer = SparseHidden(80, 60, epsilon=10, rng=rng)
        before = layer.W.nnz
        self.assertEqual(layer.prune(0.0), 0)
        self.assertEqual(layer.W.nnz, before)

    def test_model_final_prune_shrinks_every_hidden_layer_only(self):
        model = SparsePaperSETMLP(
            hidden=64, epsilon=10, zeta=0.3, dropout=0.0, learning_rate=0.01,
            momentum=0.9, weight_decay=0.0002, seed=4,
        )
        rng = np.random.default_rng(0)
        for layer in model.hidden:
            layer.W.data = rng.normal(size=layer.W.nnz).astype(np.float32)
        hidden_before = [layer.W.nnz for layer in model.hidden]
        output_before = model.output.W.size

        removed = model.final_prune()

        self.assertEqual(len(removed), 3)
        for layer, before, gone in zip(model.hidden, hidden_before, removed):
            self.assertEqual(layer.W.nnz, before - gone)
        self.assertEqual(model.output.W.size, output_before)

    def test_rewire_still_preserves_count_after_the_refactor(self):
        rng = np.random.default_rng(23)
        layer = SparseHidden(200, 200, epsilon=20, rng=rng)
        layer.W.data = rng.normal(size=layer.W.nnz).astype(np.float32)
        before = layer.W.nnz
        removed, added = layer.rewire(0.3, np.random.default_rng(5))
        self.assertEqual(layer.W.nnz, before)
        self.assertEqual(removed, added)


class SparseModelTests(unittest.TestCase):
    @staticmethod
    def _model(seed=11):
        return SparsePaperSETMLP(
            hidden=8,
            epsilon=2,
            zeta=0.3,
            dropout=0.0,
            learning_rate=0.01,
            momentum=0.9,
            weight_decay=0.0002,
            seed=seed,
        )

    def test_initialization_and_inference_match_dense_reference(self):
        sparse = self._model(seed=13)
        dense = PaperSETMLP(
            hidden=8,
            epsilon=2,
            zeta=0.3,
            dropout=0.0,
            learning_rate=0.01,
            momentum=0.9,
            weight_decay=0.0002,
            seed=13,
        )
        for sparse_layer, dense_layer in zip(sparse.hidden, dense.hidden):
            np.testing.assert_array_equal(
                sparse_layer.topology_mask().toarray(), dense_layer.mask
            )
            np.testing.assert_allclose(
                sparse_layer.W.toarray(), dense_layer.W, rtol=0, atol=0
            )

        x = np.random.default_rng(2).random((4, 784), dtype=np.float32)
        sparse_logits, _, _ = sparse._forward(x, train=False)
        dense_logits, _, _ = dense._forward(x, train=False)
        np.testing.assert_allclose(sparse_logits, dense_logits, rtol=2e-5, atol=2e-5)

    def test_deterministic_training_for_fixed_seed(self):
        first = self._model()
        second = self._model()
        rng = np.random.default_rng(9)
        x = rng.random((20, 784), dtype=np.float32)
        y = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=20)]
        self.assertEqual(first.fit_one_epoch(x, y, 5), second.fit_one_epoch(x, y, 5))
        for left, right in zip(first.hidden, second.hidden):
            np.testing.assert_array_equal(left.W.data, right.W.data)

    def test_snapshot_round_trip_uses_binary_structure(self):
        model = self._model()
        model.hidden[0].W.data[0] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            path = save_topology_snapshot(model, directory, run_id=2, epoch=3)
            masks = load_snapshot(path)
        self.assertEqual(len(masks), 4)
        self.assertEqual(masks[0].shape, (784, 8))
        self.assertEqual(int(masks[0].sum()), model.hidden[0].W.nnz)
        self.assertTrue(set(np.unique(masks[0])).issubset({0, 1}))

    def test_checkpoint_pickle_round_trip_and_signature_validation(self):
        args = argparse.Namespace(
            hidden=8, epsilon=2, zeta=0.3, dropout=0.0,
            learning_rate=0.01, momentum=0.9, weight_decay=0.0002,
            batch_size=5, epochs=2, val_size=10, growth="uniform",
            dataset="fashion",
        )
        signature = experiment_signature(args)
        payload = {
            "signature": signature,
            "completed_epoch": 1,
            "model": self._model(),
            "history": [],
            "snapshot_epochs": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.pkl")
            with open(path, "wb") as handle:
                pickle.dump(payload, handle)
            restored = _load_checkpoint(path, signature)
            self.assertEqual(restored["completed_epoch"], 1)
            wrong = dict(signature, epochs=3)
            with self.assertRaises(ValueError):
                _load_checkpoint(path, wrong)


class InitMaskTests(unittest.TestCase):

    @staticmethod
    def _model(seed=11, zeta=0.0, init_masks=None):
        return SparsePaperSETMLP(
            hidden=8, epsilon=2, zeta=zeta, dropout=0.0, learning_rate=0.01,
            momentum=0.9, weight_decay=0.0002, seed=seed, init_masks=init_masks,
        )

    @staticmethod
    def _other_masks(model, seed=5):
        rng = np.random.default_rng(seed)
        masks = []
        for layer in model.hidden:
            flat = rng.choice(layer.shape[0] * layer.shape[1], size=layer.W.nnz, replace=False)
            dense = np.zeros(layer.shape, dtype=np.float32)
            dense.ravel()[flat] = 1.0
            masks.append(csr_matrix(dense))
        return masks

    def test_own_masks_reproduce_the_model_exactly(self):
        reference = self._model()
        rebuilt = self._model(init_masks=[l.topology_mask() for l in reference.hidden])
        for left, right in zip(reference.hidden, rebuilt.hidden):
            np.testing.assert_array_equal(left.W.indptr, right.W.indptr)
            np.testing.assert_array_equal(left.W.indices, right.W.indices)
            np.testing.assert_array_equal(left.W.data, right.W.data)
        np.testing.assert_array_equal(reference.output.W, rebuilt.output.W)

    def test_given_mask_is_used_and_shared_positions_keep_their_weights(self):
        reference = self._model()
        masks = self._other_masks(reference)
        model = self._model(init_masks=masks)
        for layer, ref, mask in zip(model.hidden, reference.hidden, masks):
            np.testing.assert_array_equal(layer.topology_mask().toarray(), mask.toarray())
            both = (layer.W.toarray() != 0) & (ref.W.toarray() != 0)
            np.testing.assert_array_equal(layer.W.toarray()[both], ref.W.toarray()[both])
        np.testing.assert_array_equal(model.output.W, reference.output.W)

    def test_given_mask_never_changes_at_zero_zeta(self):
        masks = self._other_masks(self._model())
        model = self._model(init_masks=masks)
        rng = np.random.default_rng(9)
        x = rng.random((20, 784), dtype=np.float32)
        y = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=20)]
        for _ in range(3):
            model.fit_one_epoch(x, y, 5)
            model.rewire()
        for layer, mask in zip(model.hidden, masks):
            np.testing.assert_array_equal(layer.topology_mask().toarray(), mask.toarray())

    def test_wrong_shape_or_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self._model(init_masks=[csr_matrix((3, 3))] * 3)
        with self.assertRaises(ValueError):
            self._model(init_masks=self._other_masks(self._model())[:2])

    def test_signature_unchanged_unless_a_mask_is_given(self):
        args = argparse.Namespace(
            hidden=8, epsilon=2, zeta=0.0, dropout=0.0, learning_rate=0.01,
            momentum=0.9, weight_decay=0.0002, batch_size=5, epochs=2,
            val_size=10, growth="uniform", dataset="fashion",
        )
        default = experiment_signature(args)
        self.assertNotIn("init_mask", default)
        self.assertEqual(experiment_signature(argparse.Namespace(**vars(args), init_mask=None, init_mask_epoch=500)), default)
        with_mask = experiment_signature(argparse.Namespace(**vars(args), init_mask="masks", init_mask_epoch=500))
        self.assertEqual(with_mask["init_mask"], "masks@500")

    def test_masks_load_from_a_saved_snapshot(self):
        model = self._model(zeta=0.3)
        with tempfile.TemporaryDirectory() as directory:
            save_topology_snapshot(model, directory, run_id=4, epoch=500)
            masks = load_init_masks(directory, run_id=4, epoch=500)
        rebuilt = self._model(seed=4, init_masks=masks)
        for layer, original in zip(rebuilt.hidden, model.hidden):
            np.testing.assert_array_equal(layer.topology_mask().toarray(), original.topology_mask().toarray())


if __name__ == "__main__":
    unittest.main()
