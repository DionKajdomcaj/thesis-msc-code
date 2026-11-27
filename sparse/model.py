from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from dense.experiments import DenseOutput, SReLU, dropout_forward, softmax_cross_entropy


GROWTH_RULES = ("uniform", "preferential", "inverse")


@dataclass
class SparseGradients:

    weights: np.ndarray
    bias: np.ndarray


class SparseHidden:

    def __init__(
        self,
        n_in: int,
        n_out: int,
        epsilon: int,
        rng: np.random.Generator,
        mask: csr_matrix | None = None,
    ) -> None:
        self.n_in = n_in
        self.n_out = n_out
        self.shape = (n_in, n_out)

        probability = epsilon * (n_in + n_out) / (n_in * n_out)
        drawn = rng.random(self.shape, dtype=np.float32) >= max(0.0, 1.0 - probability)
        if mask is None:
            rows, cols = np.nonzero(drawn)
        else:
            if mask.shape != self.shape:
                raise ValueError(f"mask shape {mask.shape} != layer shape {self.shape}")
            rows, cols = csr_matrix(mask).nonzero()
        del drawn
        limit = np.sqrt(6.0 / (n_in + n_out))
        initial = rng.uniform(-limit, limit, size=self.shape).astype(np.float32)
        values = initial[rows, cols]
        self.W = csr_matrix((values, (rows, cols)), shape=self.shape, dtype=np.float32)
        self.W.sort_indices()
        self.no_params = int(self.W.nnz)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.velocity = np.zeros(self.no_params, dtype=np.float32)
        self.bias_velocity = np.zeros(n_out, dtype=np.float32)

    def reset_optimizer(self) -> None:
        self.velocity = np.zeros(self.W.nnz, dtype=np.float32)
        self.bias_velocity.fill(0.0)

    def edge_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        rows = np.repeat(np.arange(self.n_in, dtype=np.int64), np.diff(self.W.indptr))
        return rows, self.W.indices.astype(np.int64, copy=False)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x @ self.W, dtype=np.float32) + self.b

    def backward(self, a_prev: np.ndarray, delta: np.ndarray) -> tuple[SparseGradients, np.ndarray]:
        rows, cols = self.edge_coordinates()
        d_data = np.einsum(
            "bi,bi->i",
            a_prev[:, rows],
            delta[:, cols],
            optimize=True,
        ).astype(np.float32, copy=False)
        db = np.sum(delta, axis=0, dtype=np.float32)
        da_prev = np.asarray(delta @ self.W.T, dtype=np.float32)
        return SparseGradients(d_data, db), da_prev

    def apply_sgd(
        self,
        grads: SparseGradients,
        learning_rate: float,
        momentum: float,
        weight_decay: float,
    ) -> None:
        if grads.weights.shape != self.W.data.shape:
            raise ValueError("Sparse gradient does not match current topology")
        weight_grad = grads.weights + weight_decay * self.W.data
        self.velocity = momentum * self.velocity - learning_rate * weight_grad
        self.bias_velocity = momentum * self.bias_velocity - learning_rate * grads.bias
        self.W.data += self.velocity
        self.b += self.bias_velocity

    def topology_mask(self) -> csr_matrix:
        return csr_matrix(
            (np.ones(self.W.nnz, dtype=np.float32), self.W.indices.copy(), self.W.indptr.copy()),
            shape=self.shape,
        )

    def _keep_mask(self, zeta: float) -> np.ndarray:
        data = self.W.data
        negative = np.sort(data[data < 0.0])
        positive = np.sort(data[data > 0.0])

        keep = np.zeros(data.size, dtype=bool)
        if negative.size:
            negative_threshold = negative[int((1.0 - zeta) * negative.size)]
            keep |= data < negative_threshold
        if positive.size:
            positive_index = min(positive.size - 1, int(zeta * positive.size))
            positive_threshold = positive[positive_index]
            keep |= data > positive_threshold
        return keep

    def prune(self, zeta: float) -> int:
        if zeta == 0.0:
            return 0
        keep = self._keep_mask(zeta)
        rows, cols = self.edge_coordinates()
        removed = int((~keep).size - keep.sum())
        self.W = csr_matrix(
            (self.W.data[keep], (rows[keep], cols[keep])),
            shape=self.shape,
            dtype=np.float32,
        )
        self.W.sort_indices()
        self.velocity = self.velocity[keep].astype(np.float32, copy=False)
        return removed

    def _accept_candidates(
        self,
        draw: "callable",
        n_add: int,
        occupied: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        additions: list[np.ndarray] = []
        selected = occupied
        remaining = n_add
        while remaining:
            candidates = np.unique(draw(max(remaining * 2, 64)))
            candidates = candidates[~np.isin(candidates, selected, assume_unique=False)]
            rng.shuffle(candidates)
            accepted = candidates[:remaining]
            if accepted.size:
                additions.append(accepted)
                selected = np.concatenate((selected, accepted))
                remaining -= accepted.size
        return np.concatenate(additions) if additions else np.empty(0, dtype=np.int64)

    def _degree_biased_draw(
        self,
        kept_rows: np.ndarray,
        kept_cols: np.ndarray,
        growth: str,
        rng: np.random.Generator,
    ) -> "callable":
        row_degree = np.bincount(kept_rows, minlength=self.n_in).astype(np.float64)
        col_degree = np.bincount(kept_cols, minlength=self.n_out).astype(np.float64)
        if growth == "preferential":
            p_row, p_col = row_degree + 1.0, col_degree + 1.0
        else:
            p_row, p_col = 1.0 / (row_degree + 1.0), 1.0 / (col_degree + 1.0)
        p_row /= p_row.sum()
        p_col /= p_col.sum()

        def draw(size: int) -> np.ndarray:
            rows = rng.choice(self.n_in, size=size, p=p_row).astype(np.int64)
            cols = rng.choice(self.n_out, size=size, p=p_col).astype(np.int64)
            return rows * self.n_out + cols

        return draw

    def rewire(
        self,
        zeta: float,
        rng: np.random.Generator,
        growth: str = "uniform",
    ) -> tuple[int, int]:
        if growth not in GROWTH_RULES:
            raise ValueError(f"growth must be one of {GROWTH_RULES}, got {growth!r}")
        if zeta == 0.0:
            return 0, 0
        data = self.W.data
        keep = self._keep_mask(zeta)

        rows, cols = self.edge_coordinates()
        kept_rows = rows[keep]
        kept_cols = cols[keep]
        kept_data = data[keep]
        kept_velocity = self.velocity[keep]
        n_add = self.no_params - int(keep.sum())

        occupied = kept_rows * self.n_out + kept_cols
        if growth == "uniform":
            total_positions = self.n_in * self.n_out
            draw = lambda size: rng.integers(  # noqa: E731
                0, total_positions, size=size, dtype=np.int64
            )
        else:
            draw = self._degree_biased_draw(kept_rows, kept_cols, growth, rng)
        new_linear = self._accept_candidates(draw, n_add, occupied, rng)
        all_rows = np.concatenate((kept_rows, new_linear // self.n_out))
        all_cols = np.concatenate((kept_cols, new_linear % self.n_out))
        all_data = np.concatenate((kept_data, np.zeros(n_add, dtype=np.float32)))
        all_velocity = np.concatenate((kept_velocity, np.zeros(n_add, dtype=np.float32)))

        order = np.argsort(all_rows * self.n_out + all_cols)
        self.W = csr_matrix(
            (all_data[order], (all_rows[order], all_cols[order])),
            shape=self.shape,
            dtype=np.float32,
        )
        self.W.sort_indices()
        self.velocity = all_velocity[order].astype(np.float32, copy=False)
        if self.W.nnz != self.no_params:
            raise RuntimeError(
                f"SET rewiring changed edge count: expected {self.no_params}, got {self.W.nnz}"
            )
        return n_add, n_add


class SparsePaperSETMLP:

    def __init__(
        self,
        hidden: int,
        epsilon: int,
        zeta: float,
        dropout: float,
        learning_rate: float,
        momentum: float,
        weight_decay: float,
        seed: int,
        input_size: int = 784,
        output_size: int = 10,
        growth: str = "uniform",
        init_masks: list[csr_matrix] | None = None,
    ) -> None:
        if growth not in GROWTH_RULES:
            raise ValueError(f"growth must be one of {GROWTH_RULES}, got {growth!r}")
        self.rng = np.random.default_rng(seed)
        self.zeta = zeta
        self.growth = growth
        self.dropout = dropout
        self.lr = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        dims = [input_size, hidden, hidden, hidden, output_size]
        if init_masks is not None and len(init_masks) != 3:
            raise ValueError(f"init_masks needs one mask per hidden layer, got {len(init_masks)}")
        self.hidden = [
            SparseHidden(
                dims[i], dims[i + 1], epsilon, self.rng,
                mask=None if init_masks is None else init_masks[i],
            )
            for i in range(3)
        ]
        self.srelu = [SReLU(dims[i + 1], self.rng) for i in range(3)]
        self.output = DenseOutput(hidden, output_size, self.rng)

    def n_weights(self) -> int:
        return sum(layer.W.nnz for layer in self.hidden) + int(self.output.W.size)

    def topology_masks(self) -> list[csr_matrix]:
        masks = [layer.topology_mask() for layer in self.hidden]
        masks.append(csr_matrix(np.ones_like(self.output.W, dtype=np.float32)))
        return masks

    def _forward(self, x: np.ndarray, train: bool):
        acts = [x]
        drop_masks = []
        h = x
        for layer, srelu in zip(self.hidden, self.srelu):
            z = layer.forward(h)
            a = srelu.forward(z)
            a, drop_mask = dropout_forward(a, self.dropout, self.rng, train)
            acts.append(a)
            drop_masks.append(drop_mask)
            h = a
        return self.output.forward(h), acts, drop_masks

    def fit_one_epoch(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> float:
        for layer in self.hidden:
            layer.reset_optimizer()
        srelu_velocity = [
            {name: np.zeros_like(getattr(sr, name))
             for name in ("t_left", "a_left", "t_right", "a_right")}
            for sr in self.srelu
        ]
        output_velocity = np.zeros_like(self.output.W)
        output_bias_velocity = np.zeros_like(self.output.b)

        indices = self.rng.permutation(x.shape[0])
        losses: list[float] = []
        stop = x.shape[0] // batch_size * batch_size
        for start in range(0, stop, batch_size):
            batch = indices[start:start + batch_size]
            xb, yb = x[batch], y[batch]
            logits, acts, drop_masks = self._forward(xb, train=True)
            loss, delta = softmax_cross_entropy(logits, yb)
            losses.append(loss)

            dW, db, delta = self.output.backward(acts[-1], delta)
            self.output.apply_sgd(
                dW, db, self.lr, self.momentum, self.weight_decay,
                output_velocity, output_bias_velocity,
            )

            for i in reversed(range(3)):
                if drop_masks[i] is not None:
                    delta *= drop_masks[i]
                delta, srelu_grads = self.srelu[i].backward(delta)
                self.srelu[i].apply_sgd(
                    srelu_grads, self.lr, self.momentum, srelu_velocity[i]
                )
                sparse_grads, delta = self.hidden[i].backward(acts[i], delta)
                self.hidden[i].apply_sgd(
                    sparse_grads, self.lr, self.momentum, self.weight_decay
                )

        return float(np.mean(losses)) if losses else float("nan")

    def evaluate(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> tuple[float, float]:
        losses = []
        correct = 0
        for start in range(0, x.shape[0], batch_size):
            xb = x[start:start + batch_size]
            yb = y[start:start + batch_size]
            logits, _, _ = self._forward(xb, train=False)
            loss, _ = softmax_cross_entropy(logits, yb)
            losses.append(loss * xb.shape[0])
            correct += int(
                np.sum(np.argmax(logits, axis=1) == np.argmax(yb, axis=1))
            )
        return correct / x.shape[0], float(np.sum(losses) / x.shape[0])

    def rewire(self) -> list[tuple[int, int]]:
        growth = getattr(self, "growth", "uniform")
        return [layer.rewire(self.zeta, self.rng, growth) for layer in self.hidden]

    def final_prune(self) -> list[int]:
        return [layer.prune(self.zeta) for layer in self.hidden]
