from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import struct
import sys
import urllib.request
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix, save_npz


PAPER_HIDDEN = 1000
PAPER_EPOCHS = 500
PAPER_BATCH = 100
PAPER_EPSILON = 20
PAPER_ZETA = 0.3
PAPER_DROPOUT = 0.3
PAPER_LR = 0.01
PAPER_MOMENTUM = 0.9
PAPER_WEIGHT_DECAY = 0.0002
PAPER_SNAPSHOT_FREQ = 10
PAPER_DENSE_EARLY = 20

FASHION_BASE = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FASHION_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

DATASETS = {
    "fashion": (FASHION_BASE, "data/fashion-mnist", "Fashion-MNIST"),
    "mnist": (MNIST_BASE, "data/mnist", "MNIST"),
}


def configure_logging() -> logging.Logger:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        stream=sys.stdout,
        force=True,
    )
    return logging.getLogger("dense.experiments")


LOGGER = configure_logging()


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return
    LOGGER.info("Downloading %s", url)
    urllib.request.urlretrieve(url, dest)


def _read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad image magic in {path}: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols)


def _read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad label magic in {path}: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def dataset_dir(dataset: str, data_dir: Optional[str] = None) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {sorted(DATASETS)}, got {dataset!r}")
    return data_dir or DATASETS[dataset][1]


def load_dataset(dataset: str = "fashion", data_dir: Optional[str] = None,
                 val_size: int = 10000):
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {sorted(DATASETS)}, got {dataset!r}")
    base, default_dir, _ = DATASETS[dataset]
    data_dir = data_dir or default_dir

    paths = {}
    for key, name in FASHION_FILES.items():
        dest = os.path.join(data_dir, name)
        _download(base + name, dest)
        paths[key] = dest

    x_all = _read_idx_images(paths["train_images"]).astype(np.float32) / 255.0
    y_all = _read_idx_labels(paths["train_labels"])
    x_test = _read_idx_images(paths["test_images"]).astype(np.float32) / 255.0
    y_test = _read_idx_labels(paths["test_labels"])

    oh = np.eye(10, dtype=np.float32)
    label = DATASETS[dataset][2]

    if val_size == 0:
        LOGGER.warning(
            "%s | PAPER PROTOCOL: training on all %d samples and monitoring on "
            "the TEST set. Per-epoch accuracy is therefore test accuracy and is "
            "not a clean held-out estimate. Use only for reproduction runs.",
            label, len(x_all),
        )
        return (x_all, oh[y_all], x_test, oh[y_test], x_test, oh[y_test])

    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(x_all))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    LOGGER.info("Loaded %s | train=%s val=%s test=%s",
                label, x_train.shape, x_val.shape, x_test.shape)
    return (x_train, oh[y_train], x_val, oh[y_val], x_test, oh[y_test])


def load_fashion_mnist(data_dir: str, val_size: int = 10000):
    return load_dataset("fashion", data_dir, val_size)


def find_first_pos(array: np.ndarray, value: float) -> int:
    return int(np.abs(array - value).argmin())


def find_last_pos(array: np.ndarray, value: float) -> int:
    return int(array.shape[0] - np.abs(array - value)[::-1].argmin())


def create_weights_mask(epsilon: int, n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    mask = rng.random((n_rows, n_cols), dtype=np.float32)
    prob = 1.0 - (epsilon * (n_rows + n_cols)) / (n_rows * n_cols)
    return (mask >= prob).astype(np.float32)


def glorot_uniform(n_in: int, n_out: int, rng: np.random.Generator) -> np.ndarray:
    limit = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=(n_in, n_out)).astype(np.float32)


def rewire_mask(weights: np.ndarray, no_weights: int, zeta: float, rng: np.random.Generator):
    values = np.sort(weights.ravel())
    first_zero = find_first_pos(values, 0.0)
    last_zero = find_last_pos(values, 0.0)
    first_zero = max(first_zero, 1)
    last_zero = min(last_zero, values.shape[0] - 1)

    largest_negative = values[int((1.0 - zeta) * first_zero)]
    smallest_positive = values[int(min(values.shape[0] - 1, last_zero + zeta * (values.shape[0] - last_zero)))]

    rewired = weights.copy()
    rewired[rewired > smallest_positive] = 1.0
    rewired[rewired < largest_negative] = 1.0
    rewired[rewired != 1.0] = 0.0
    core = rewired.copy()

    no_rewires = int(no_weights - np.sum(rewired))
    n_rows, n_cols = rewired.shape
    added = 0
    while added < no_rewires:
        i = int(rng.integers(0, n_rows))
        j = int(rng.integers(0, n_cols))
        if rewired[i, j] == 0.0:
            rewired[i, j] = 1.0
            added += 1
    return rewired.astype(np.float32), core.astype(np.float32)


class SReLU:

    def __init__(self, n: int, rng: np.random.Generator):
        self.t_left = np.zeros(n, dtype=np.float32)
        self.a_left = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        self.t_right = rng.uniform(0.0, 5.0, size=n).astype(np.float32)
        self.a_right = np.ones(n, dtype=np.float32)
        self._cache: Optional[dict] = None

    def t_right_actual(self) -> np.ndarray:
        return self.t_left + np.abs(self.t_right)

    def forward(self, x: np.ndarray) -> np.ndarray:
        tl = self.t_left
        tr = self.t_right_actual()
        al = self.a_left
        ar = self.a_right
        left = x <= tl
        right = x >= tr
        y = np.where(left, tl + al * (x - tl), np.where(right, tr + ar * (x - tr), x))
        self._cache = {"x": x, "left": left, "right": right, "tr": tr}
        return y.astype(np.float32, copy=False)

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, dict]:
        c = self._cache
        x, left, right, tr = c["x"], c["left"], c["right"], c["tr"]
        al, ar, tl = self.a_left, self.a_right, self.t_left

        dx = np.where(left, al, np.where(right, ar, 1.0)) * dout
        da_left = np.sum(dout * (x - tl) * left, axis=0)
        da_right = np.sum(dout * (x - tr) * right, axis=0)
        dt_r = np.sum(dout * (1.0 - ar) * right, axis=0)
        dt_left = np.sum(dout * (1.0 - al) * left, axis=0) + dt_r
        sign_tr = np.sign(self.t_right)
        sign_tr[sign_tr == 0] = 0.0
        dt_right = dt_r * sign_tr
        return dx.astype(np.float32, copy=False), {
            "t_left": dt_left.astype(np.float32),
            "a_left": da_left.astype(np.float32),
            "t_right": dt_right.astype(np.float32),
            "a_right": da_right.astype(np.float32),
        }

    def params(self) -> list[np.ndarray]:
        return [self.t_left, self.a_left, self.t_right, self.a_right]

    def apply_sgd(self, grads: dict, lr: float, momentum: float, vel: dict) -> None:
        for name in ("t_left", "a_left", "t_right", "a_right"):
            vel[name] = momentum * vel[name] - lr * grads[name]
            getattr(self, name)[:] = getattr(self, name) + vel[name]


class MaskedHidden:

    def __init__(self, n_in: int, n_out: int, epsilon: int, rng: np.random.Generator):
        self.mask = create_weights_mask(epsilon, n_in, n_out, rng)
        self.W = glorot_uniform(n_in, n_out, rng) * self.mask
        self.b = np.zeros(n_out, dtype=np.float32)
        self.no_params = int(self.mask.sum())

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ (self.W * self.mask) + self.b

    def backward(self, a_prev: np.ndarray, delta: np.ndarray):
        dW = a_prev.T @ delta
        dW *= self.mask
        db = np.sum(delta, axis=0)
        da_prev = delta @ (self.W * self.mask).T
        return dW.astype(np.float32), db.astype(np.float32), da_prev.astype(np.float32)

    def apply_sgd(self, dW, db, lr, momentum, weight_decay, v_w, v_b):
        g_w = dW + weight_decay * (self.W * self.mask)
        v_w[:] = momentum * v_w - lr * g_w
        v_b[:] = momentum * v_b - lr * db
        self.W += v_w
        self.W *= self.mask
        self.b += v_b

    def rewire(self, zeta: float, rng: np.random.Generator) -> None:
        new_mask, core = rewire_mask(self.W * self.mask, self.no_params, zeta, rng)
        self.W *= core
        self.mask = new_mask

    def nnz(self) -> int:
        return int(self.mask.sum())


class DenseOutput:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        self.W = glorot_uniform(n_in, n_out, rng)
        self.b = np.zeros(n_out, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W + self.b

    def backward(self, a_prev: np.ndarray, delta: np.ndarray):
        dW = a_prev.T @ delta
        db = np.sum(delta, axis=0)
        da_prev = delta @ self.W.T
        return dW.astype(np.float32), db.astype(np.float32), da_prev.astype(np.float32)

    def apply_sgd(self, dW, db, lr, momentum, weight_decay, v_w, v_b):
        g_w = dW + weight_decay * self.W
        v_w[:] = momentum * v_w - lr * g_w
        v_b[:] = momentum * v_b - lr * db
        self.W += v_w
        self.b += v_b


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z, dtype=np.float32)
    p = exp / exp.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.sum(y * np.log(p + 1e-8), axis=1)))
    delta = ((p - y) / y.shape[0]).astype(np.float32)
    return loss, delta


def dropout_forward(x: np.ndarray, rate: float, rng: np.random.Generator, train: bool):
    if (not train) or rate <= 0.0:
        return x, None
    keep = (rng.random(x.shape, dtype=np.float32) >= rate).astype(np.float32)
    keep /= (1.0 - rate)
    return x * keep, keep


class PaperSETMLP:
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
    ):
        self.rng = np.random.default_rng(seed)
        self.zeta = zeta
        self.dropout = dropout
        self.lr = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay

        dims = [784, hidden, hidden, hidden, 10]
        self.hidden = [
            MaskedHidden(dims[i], dims[i + 1], epsilon, self.rng)
            for i in range(3)
        ]
        self.srelu = [SReLU(dims[i + 1], self.rng) for i in range(3)]
        self.output = DenseOutput(hidden, 10, self.rng)

    def n_weights(self) -> int:
        return sum(layer.nnz() for layer in self.hidden) + int(self.output.W.size)

    def topology_masks(self) -> list[np.ndarray]:
        masks = [layer.mask.astype(np.float32) for layer in self.hidden]
        masks.append(np.ones_like(self.output.W, dtype=np.float32))
        return masks

    def _forward(self, x: np.ndarray, train: bool):
        acts = [x]
        drop_masks = []
        h = x
        for i in range(3):
            z = self.hidden[i].forward(h)
            a = self.srelu[i].forward(z)
            a, dm = dropout_forward(a, self.dropout, self.rng, train)
            drop_masks.append(dm)
            acts.append(a)
            h = a
        logits = self.output.forward(h)
        return logits, acts, drop_masks

    def fit_one_epoch(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> float:
        n = x.shape[0]
        idx = self.rng.permutation(n)
        v_w = [np.zeros_like(layer.W) for layer in self.hidden]
        v_b = [np.zeros_like(layer.b) for layer in self.hidden]
        v_s = [
            {k: np.zeros_like(getattr(sr, k)) for k in ("t_left", "a_left", "t_right", "a_right")}
            for sr in self.srelu
        ]
        v_ow = np.zeros_like(self.output.W)
        v_ob = np.zeros_like(self.output.b)

        losses = []
        for start in range(0, n // batch_size * batch_size, batch_size):
            batch = idx[start:start + batch_size]
            xb, yb = x[batch], y[batch]

            logits, acts, drop_masks = self._forward(xb, train=True)
            loss, delta = softmax_cross_entropy(logits, yb)
            losses.append(loss)

            dW, db, delta = self.output.backward(acts[-1], delta)
            self.output.apply_sgd(dW, db, self.lr, self.momentum, self.weight_decay, v_ow, v_ob)

            for i in reversed(range(3)):
                if drop_masks[i] is not None:
                    delta = delta * drop_masks[i]
                delta, s_grads = self.srelu[i].backward(delta)
                self.srelu[i].apply_sgd(s_grads, self.lr, self.momentum, v_s[i])
                dW_h, db_h, delta = self.hidden[i].backward(acts[i], delta)
                self.hidden[i].apply_sgd(
                    dW_h, db_h, self.lr, self.momentum, self.weight_decay, v_w[i], v_b[i]
                )

        return float(np.mean(losses)) if losses else float("nan")

    def evaluate(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> tuple[float, float]:
        losses = []
        correct = 0
        n = x.shape[0]
        for start in range(0, n, batch_size):
            xb = x[start:start + batch_size]
            yb = y[start:start + batch_size]
            logits, _, _ = self._forward(xb, train=False)
            loss, _ = softmax_cross_entropy(logits, yb)
            losses.append(loss * xb.shape[0])
            correct += int(np.sum(np.argmax(logits, axis=1) == np.argmax(yb, axis=1)))
        return correct / n, float(np.sum(losses) / n)

    def rewire(self) -> None:
        for layer in self.hidden:
            layer.rewire(self.zeta, self.rng)


def set_seeds(seed: int) -> None:
    np.random.seed(seed)


def should_snapshot(epoch: int, total_epochs: int, freq: int, dense_early: int) -> bool:
    if epoch == total_epochs:
        return True
    if dense_early > 0 and epoch <= dense_early:
        return True
    return freq > 0 and epoch % freq == 0


def save_topology_snapshot(model: "PaperSETMLP", results_dir: str, run_id: int, epoch: int) -> str:
    path = os.path.join(results_dir, f"run{run_id:03d}_epoch{epoch:04d}")
    os.makedirs(path, exist_ok=True)
    for i, mask in enumerate(model.topology_masks()):
        save_npz(os.path.join(path, f"layer{i}.npz"), csr_matrix(mask))
    return path


def run_experiment(run_id: int, x_train, y_train, x_val, y_val, x_test, y_test, args) -> dict:
    LOGGER.info("Starting paper-reproduction run %02d", run_id)
    set_seeds(run_id)
    model = PaperSETMLP(
        hidden=args.hidden,
        epsilon=args.epsilon,
        zeta=args.zeta,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        seed=run_id,
    )
    LOGGER.info(
        "Model | hidden=%d n_W=%d epsilon=%d zeta=%.2f dropout=%.2f",
        args.hidden, model.n_weights(), args.epsilon, args.zeta, args.dropout,
    )

    history = []
    snapshot_epochs = []
    test_acc = float("nan")
    for epoch in range(1, args.epochs + 1):
        train_loss = model.fit_one_epoch(x_train, y_train, args.batch_size)
        val_acc, val_loss = model.evaluate(x_val, y_val, args.batch_size)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "n_weights": model.n_weights(),
        }
        history.append(row)
        LOGGER.info(
            "run=%02d epoch=%03d/%d | train_loss=%.4f val_loss=%.4f val_acc=%.4f n_W=%d",
            run_id, epoch, args.epochs, train_loss, val_loss, val_acc, model.n_weights(),
        )

        if should_snapshot(epoch, args.epochs, args.snapshot_freq, args.dense_early):
            snap_path = save_topology_snapshot(model, args.results_dir, run_id, epoch)
            snapshot_epochs.append(epoch)
            LOGGER.info("run=%02d epoch=%03d | saved topology snapshot to %s",
                        run_id, epoch, snap_path)

        if epoch == args.epochs:
            test_acc, _ = model.evaluate(x_test, y_test, args.batch_size)
            LOGGER.info("run=%02d final | val_acc=%.4f test_acc=%.4f", run_id, val_acc, test_acc)

        if epoch < args.epochs:
            model.rewire()

    return {
        "run_id": run_id,
        "val_acc": history[-1]["val_acc"] if history else 0.0,
        "test_acc": test_acc,
        "n_weights": history[-1]["n_weights"] if history else 0,
        "history": history,
        "snapshot_epochs": snapshot_epochs,
        "protocol": {
            "dataset": "Fashion-MNIST",
            "architecture": [784, args.hidden, args.hidden, args.hidden, 10],
            "activation": "SReLU",
            "dropout": args.dropout,
            "loss": "categorical_crossentropy",
            "optimizer": "SGD",
            "learning_rate": args.learning_rate,
            "momentum": args.momentum,
            "nesterov": False,
            "weight_decay": args.weight_decay,
            "epsilon": args.epsilon,
            "zeta": args.zeta,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "output_layer": "dense",
            "device": "cpu",
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU SET-MLP Fashion-MNIST paper reproduction")
    p.add_argument("--runs", type=int, default=1, help="Paper reports a single curve; default 1")
    p.add_argument("--epochs", type=int, default=PAPER_EPOCHS, help="Fig. 6 uses 500")
    p.add_argument("--hidden", type=int, default=PAPER_HIDDEN)
    p.add_argument("--batch-size", type=int, default=PAPER_BATCH)
    p.add_argument("--epsilon", type=int, default=PAPER_EPSILON)
    p.add_argument("--zeta", type=float, default=PAPER_ZETA)
    p.add_argument("--dropout", type=float, default=PAPER_DROPOUT)
    p.add_argument("--learning-rate", type=float, default=PAPER_LR)
    p.add_argument("--momentum", type=float, default=PAPER_MOMENTUM)
    p.add_argument("--weight-decay", type=float, default=PAPER_WEIGHT_DECAY)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="fashion",
                   help="fashion = Fashion-MNIST (default); mnist = MNIST (paper Table 3)")
    p.add_argument("--data-dir", type=str, default=None,
                   help="download dir (default: per-dataset, see DATASETS)")
    p.add_argument("--val-size", type=int, default=10000,
                   help="held-out validation size; 0 = paper protocol (train on 60k, monitor on test)")
    p.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help=(
            "Output directory (default: results_dense_smoke with --quick, "
            "otherwise results_dense)"
        ),
    )
    p.add_argument(
        "--snapshot-freq",
        type=int,
        default=PAPER_SNAPSHOT_FREQ,
        help="Save topology masks every N epochs (0 disables the regular cadence)",
    )
    p.add_argument(
        "--dense-early",
        type=int,
        default=PAPER_DENSE_EARLY,
        help="Additionally snapshot every epoch for the first N epochs (0 disables); "
        "supports the early-divergence analysis",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: 2 epochs (still paper width unless --hidden is set)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 2)
        LOGGER.info("Quick mode: epochs=%d hidden=%d", args.epochs, args.hidden)
    if args.results_dir is None:
        args.results_dir = "results_dense_smoke" if args.quick else "results_dense"

    os.makedirs(args.results_dir, exist_ok=True)
    x_train, y_train, x_val, y_val, x_test, y_test = load_dataset(
        args.dataset, args.data_dir, val_size=args.val_size)

    all_results = []
    for run_id in range(args.runs):
        result = run_experiment(run_id, x_train, y_train, x_val, y_val, x_test, y_test, args)
        all_results.append(result)

        acc_path = os.path.join(args.results_dir, f"accuracies_run{run_id:03d}.txt")
        np.savetxt(acc_path, np.array([h["val_acc"] for h in result["history"]]))
        out_path = os.path.join(args.results_dir, "all_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        LOGGER.info("Wrote %s and %s", acc_path, out_path)

    best = max(all_results, key=lambda r: r["val_acc"])
    LOGGER.info(
        "Done | runs=%d best_run=%s best_val_acc=%.4f best_test_acc=%.4f n_W=%s",
        len(all_results), best["run_id"], best["val_acc"], best.get("test_acc", float("nan")),
        best["n_weights"],
    )
    LOGGER.info(
        "Paper target: Fashion-MNIST SET-MLP with SReLU, dropout 0.3, ~500 epochs; "
        "expect ~90%% (Fig. 6), not the ~82%% of experiments_legacy_sparse.py"
    )


if __name__ == "__main__":
    main()
