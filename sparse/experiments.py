#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

from dense.experiments import (
    PAPER_BATCH,
    PAPER_DENSE_EARLY,
    PAPER_DROPOUT,
    PAPER_EPOCHS,
    PAPER_EPSILON,
    PAPER_HIDDEN,
    PAPER_LR,
    PAPER_MOMENTUM,
    PAPER_SNAPSHOT_FREQ,
    PAPER_WEIGHT_DECAY,
    PAPER_ZETA,
    DATASETS,
    load_dataset,
    should_snapshot,
)
from sparse.model import GROWTH_RULES, SparsePaperSETMLP


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
    force=True,
)
LOGGER = logging.getLogger("sparse.experiments")
CHECKPOINT_VERSION = 2

SIGNATURE_DEFAULTS = {
    "growth": "uniform",
    "dataset": "fashion",
    "eval_test_every_epoch": False,
}


def experiment_signature(args: argparse.Namespace) -> dict:
    signature = {
        "version": CHECKPOINT_VERSION,
        "hidden": args.hidden,
        "epsilon": args.epsilon,
        "zeta": args.zeta,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "val_size": args.val_size,
        "growth": args.growth,
        "dataset": args.dataset,
    }
    if getattr(args, "eval_test_every_epoch", False):
        signature["eval_test_every_epoch"] = True
    if getattr(args, "init_mask", None):
        signature["init_mask"] = f"{args.init_mask}@{args.init_mask_epoch}"
    return signature


def load_init_masks(directory: str, run_id: int, epoch: int) -> list[csr_matrix]:
    path = os.path.join(directory, f"run{run_id:03d}_epoch{epoch:04d}")
    return [load_npz(os.path.join(path, f"layer{index}.npz")).tocsr() for index in range(3)]


def save_topology_snapshot(
    model: SparsePaperSETMLP,
    results_dir: str,
    run_id: int,
    epoch: int,
) -> str:
    path = os.path.join(results_dir, f"run{run_id:03d}_epoch{epoch:04d}")
    os.makedirs(path, exist_ok=True)
    for index, mask in enumerate(model.topology_masks()):
        save_npz(os.path.join(path, f"layer{index}.npz"), mask)
    return path


def _atomic_pickle(path: str, payload: dict) -> None:
    temporary = f"{path}.tmp"
    with open(temporary, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_json(path: str, payload: list[dict]) -> None:
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _checkpoint_path(results_dir: str, run_id: int) -> str:
    return os.path.join(results_dir, f"checkpoint_run{run_id:03d}.pkl")


def _normalize_signature(signature: dict | None) -> dict:
    merged = dict(SIGNATURE_DEFAULTS)
    merged.update(signature or {})
    return merged


def _load_checkpoint(path: str, signature: dict) -> dict:
    with open(path, "rb") as handle:
        state = pickle.load(handle)
    if _normalize_signature(state.get("signature")) != _normalize_signature(signature):
        raise ValueError(
            f"Checkpoint {path} was created with a different protocol. "
            "Use a new --results-dir or remove the incompatible checkpoint."
        )
    return state


def run_experiment(
    run_id: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    signature = experiment_signature(args)
    checkpoint = _checkpoint_path(args.results_dir, run_id)
    eval_test_every_epoch = getattr(args, "eval_test_every_epoch", False)

    if args.resume and os.path.exists(checkpoint):
        state = _load_checkpoint(checkpoint, signature)
        model = state["model"]
        history = state["history"]
        snapshot_epochs = state["snapshot_epochs"]
        start_epoch = state["completed_epoch"] + 1
        LOGGER.info("Resuming run=%02d at epoch=%d", run_id, start_epoch)
    else:
        init_masks = None
        if getattr(args, "init_mask", None):
            init_masks = load_init_masks(args.init_mask, run_id, args.init_mask_epoch)
        model = SparsePaperSETMLP(
            hidden=args.hidden,
            epsilon=args.epsilon,
            zeta=args.zeta,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            seed=run_id,
            growth=args.growth,
            init_masks=init_masks,
        )
        history: list[dict] = []
        snapshot_epochs: list[int] = []
        start_epoch = 1
        LOGGER.info(
            "Starting sparse run=%02d | hidden=%d active_weights=%d growth=%s",
            run_id, args.hidden, model.n_weights(), args.growth,
        )

    test_acc = float("nan")
    test_acc_final = float("nan")
    n_weights_final = None
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        train_loss = model.fit_one_epoch(x_train, y_train, args.batch_size)
        val_acc, val_loss = model.evaluate(x_val, y_val, args.batch_size)
        elapsed = time.perf_counter() - started
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "n_weights": model.n_weights(),
            "epoch_seconds": elapsed,
        }
        if eval_test_every_epoch:
            epoch_test_acc, epoch_test_loss = model.evaluate(
                x_test, y_test, args.batch_size
            )
            entry["test_acc"] = epoch_test_acc
            entry["test_loss"] = epoch_test_loss
        history.append(entry)
        LOGGER.info(
            "run=%02d epoch=%03d/%d | %.1fs loss=%.4f val_acc=%.4f%s n_W=%d",
            run_id, epoch, args.epochs, elapsed, train_loss, val_acc,
            f" test_acc={entry['test_acc']:.4f}" if "test_acc" in entry else "",
            model.n_weights(),
        )

        if should_snapshot(epoch, args.epochs, args.snapshot_freq, args.dense_early):
            snapshot_path = save_topology_snapshot(
                model, args.results_dir, run_id, epoch
            )
            if epoch not in snapshot_epochs:
                snapshot_epochs.append(epoch)
            LOGGER.info("Saved topology snapshot to %s", snapshot_path)

        if epoch == args.epochs:
            test_acc, _ = model.evaluate(x_test, y_test, args.batch_size)
            LOGGER.info(
                "run=%02d final | val_acc=%.4f test_acc=%.4f",
                run_id, val_acc, test_acc,
            )
            if args.final_prune and args.zeta > 0.0:
                removed = model.final_prune()
                n_weights_final = model.n_weights()
                test_acc_final, _ = model.evaluate(x_test, y_test, args.batch_size)
                final_epoch_label = args.epochs + 1
                snapshot_path = save_topology_snapshot(
                    model, args.results_dir, run_id, final_epoch_label
                )
                if final_epoch_label not in snapshot_epochs:
                    snapshot_epochs.append(final_epoch_label)
                LOGGER.info(
                    "run=%02d final prune | removed=%s n_W %d -> %d (%.1f%%) "
                    "test_acc %.4f -> %.4f | kept topology at %s",
                    run_id, removed, history[-1]["n_weights"], n_weights_final,
                    100.0 * n_weights_final / history[-1]["n_weights"],
                    test_acc, test_acc_final, snapshot_path,
                )
        else:
            model.rewire()
            _atomic_pickle(checkpoint, {
                "signature": signature,
                "completed_epoch": epoch,
                "model": model,
                "history": history,
                "snapshot_epochs": snapshot_epochs,
            })

    if os.path.exists(checkpoint):
        os.remove(checkpoint)
    return {
        "run_id": run_id,
        "val_acc": history[-1]["val_acc"],
        "test_acc": test_acc,
        "n_weights": history[-1]["n_weights"],
        "n_weights_final": n_weights_final,
        "test_acc_after_final_prune": test_acc_final,
        "history": history,
        "snapshot_epochs": snapshot_epochs,
        "signature": signature,
        "protocol": {
            "dataset": DATASETS[args.dataset][2],
            "split": {
                "train": 60000 - args.val_size,
                "validation": args.val_size or "test set (paper protocol)",
                "test": 10000,
                "seed": 12345,
            },
            "architecture": [784, args.hidden, args.hidden, args.hidden, 10],
            "hidden_storage": "scipy-csr",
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
            "rewiring_growth": args.growth,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "output_layer": "dense",
            "final_prune": bool(args.final_prune and args.zeta > 0.0),
            "final_topology_epoch": args.epochs + 1 if (args.final_prune and args.zeta > 0.0) else args.epochs,
            "test_evaluation": "every epoch" if eval_test_every_epoch else "final epoch only",
            "device": "cpu",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sparse CPU SET-MLP Fashion-MNIST paper reproduction"
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=PAPER_EPOCHS)
    parser.add_argument("--hidden", type=int, default=PAPER_HIDDEN)
    parser.add_argument("--batch-size", type=int, default=PAPER_BATCH)
    parser.add_argument("--epsilon", type=int, default=PAPER_EPSILON)
    parser.add_argument("--zeta", type=float, default=PAPER_ZETA)
    parser.add_argument("--dropout", type=float, default=PAPER_DROPOUT)
    parser.add_argument("--learning-rate", type=float, default=PAPER_LR)
    parser.add_argument("--momentum", type=float, default=PAPER_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=PAPER_WEIGHT_DECAY)
    parser.add_argument(
        "--growth",
        choices=GROWTH_RULES,
        default="uniform",
        help=(
            "where SET places replacement edges. 'uniform' is the paper rule "
            "(default); 'preferential' biases growth toward high-degree nodes "
            "and 'inverse' away from them. All three preserve the edge count, "
            "so they vary topology at matched density."
        ),
    )
    parser.add_argument(
        "--final-prune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "apply Algorithm 1's last removal step after the final epoch "
            "(prune, do not regrow). The paper keeps and counts this reduced "
            "topology; it is saved as a separate epoch+1 snapshot so the "
            "full-topology final snapshot is preserved. Default: enabled"
        ),
    )
    parser.add_argument(
        "--val-size", type=int, default=10000,
        help=(
            "held-out validation size. 0 selects the PAPER protocol: train on "
            "all 60k and monitor on the test set, as Mocanu et al. do. Use 0 "
            "only for reproduction runs."
        ),
    )
    parser.add_argument(
        "--eval-test-every-epoch",
        action="store_true",
        help=(
            "also evaluate the test set after every epoch and store test_acc / "
            "test_loss in each history entry. Logging only: evaluation uses no "
            "RNG, so the training trajectory is unchanged. Default: test set is "
            "evaluated at the final epoch only"
        ),
    )
    parser.add_argument(
        "--dataset", choices=sorted(DATASETS), default="fashion",
        help="fashion = Fashion-MNIST (default); mnist = MNIST (paper Table 3)",
    )
    parser.add_argument("--data-dir", default=None,
                        help="download dir (default: per-dataset)")
    parser.add_argument(
        "--results-dir",
        default=None,
        help=(
            "Output directory (default: results_sparse_smoke with --quick, "
            "otherwise results_sparse)"
        ),
    )
    parser.add_argument(
        "--init-mask",
        default=None,
        help=(
            "start from saved hidden-layer masks instead of the Erdős-Rényi "
            "draw: DIR/runNNN_epochEEEE/layer{0,1,2}.npz, one per run_id. The "
            "random draws are unchanged, so with --zeta 0 the run differs from "
            "the fixed-topology control with the same seed only in its mask"
        ),
    )
    parser.add_argument(
        "--init-mask-epoch", type=int, default=500,
        help="snapshot epoch to load with --init-mask (default 500)",
    )
    parser.add_argument("--snapshot-freq", type=int, default=PAPER_SNAPSHOT_FREQ)
    parser.add_argument("--dense-early", type=int, default=PAPER_DENSE_EARLY)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume compatible epoch checkpoints (default: enabled)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run two epochs; combine with --hidden for a faster smoke test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 2)
    if args.results_dir is None:
        args.results_dir = (
            "results_sparse_smoke" if args.quick
            else "results_sparse"
        )
    if not 0 <= args.val_size < 60000:
        raise ValueError("--val-size must be 0 (paper protocol) or 1..59999")

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    arrays = load_dataset(args.dataset, args.data_dir, val_size=args.val_size)
    results_path = os.path.join(args.results_dir, "all_results.json")
    all_results: list[dict] = []
    if args.resume and os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as handle:
            all_results = json.load(handle)

    completed = {result["run_id"]: result for result in all_results}
    signature = experiment_signature(args)
    for run_id in range(args.runs):
        if run_id in completed:
            if (_normalize_signature(completed[run_id].get("signature"))
                    != _normalize_signature(signature)):
                raise ValueError(
                    f"Completed run {run_id} in {results_path} uses a different protocol. "
                    "Choose a new --results-dir."
                )
            LOGGER.info("Skipping already completed run=%02d", run_id)
            continue

        result = run_experiment(run_id, *arrays, args)
        all_results.append(result)
        all_results.sort(key=lambda item: item["run_id"])
        np.savetxt(
            os.path.join(args.results_dir, f"accuracies_run{run_id:03d}.txt"),
            np.array([row["val_acc"] for row in result["history"]]),
        )
        _atomic_json(results_path, all_results)

    selected = max(all_results, key=lambda item: item["val_acc"])
    LOGGER.info(
        "Done | runs=%d best_run=%d best_val_acc=%.4f best_test_acc=%.4f",
        len(all_results), selected["run_id"], selected["val_acc"], selected["test_acc"],
    )


if __name__ == "__main__":
    main()
