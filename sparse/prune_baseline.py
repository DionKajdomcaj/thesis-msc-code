from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np

from dense.experiments import (
    DATASETS,
    PaperSETMLP,
    glorot_uniform,
    load_dataset,
    save_topology_snapshot,
    set_seeds,
)

LOGGER = logging.getLogger("sparse.prune_baseline")

CHECKPOINT_VERSION = 1

PAPER_HIDDEN = 1000
PAPER_BATCH = 100
PAPER_DROPOUT = 0.3
PAPER_LR = 0.01
PAPER_MOMENTUM = 0.9
PAPER_WEIGHT_DECAY = 0.0002

DEFAULT_TARGET_WEIGHTS = 125592

SIGNATURE_DEFAULTS = {"dataset": "fashion", "prune_scope": "global", "prune_steps": 1}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def make_dense_mlp(args, seed: int) -> PaperSETMLP:
    model = PaperSETMLP(
        hidden=args.hidden,
        epsilon=1,
        zeta=0.0,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        seed=seed,
    )
    for layer in model.hidden:
        n_in, n_out = layer.W.shape
        layer.mask = np.ones((n_in, n_out), dtype=np.float32)
        layer.W = glorot_uniform(n_in, n_out, model.rng)
        layer.no_params = int(layer.mask.sum())
    return model


def hidden_nnz(model: PaperSETMLP) -> int:
    return sum(int(layer.mask.sum()) for layer in model.hidden)


def output_size(model: PaperSETMLP) -> int:
    return int(model.output.W.size)


def _prune_global(model: PaperSETMLP, target: int) -> None:
    active = [np.abs(layer.W) * layer.mask for layer in model.hidden]
    vals = np.concatenate([
        a[m > 0].ravel() for a, m in zip(active, (l.mask for l in model.hidden))
    ])
    if target >= vals.size:
        LOGGER.warning("target %d >= active %d: nothing to prune", target, vals.size)
        return

    thresh = float(np.partition(vals, vals.size - target)[vals.size - target])

    masks = [
        ((a > thresh) & (layer.mask > 0))
        for a, layer in zip(active, model.hidden)
    ]
    kept = int(sum(m.sum() for m in masks))

    need = target - kept
    if need > 0:
        for a, layer, m in zip(active, model.hidden, masks):
            if need == 0:
                break
            tied = np.flatnonzero(((a == thresh) & (layer.mask > 0) & ~m).ravel())
            take = min(need, tied.size)
            if take:
                m.ravel()[tied[:take]] = True
                need -= take

    _apply_masks(model, masks)


def _prune_per_layer(model: PaperSETMLP, target: int) -> None:
    total = hidden_nnz(model)
    keep_frac = target / total
    masks = []
    for layer in model.hidden:
        a = np.abs(layer.W) * layer.mask
        n_active = int(layer.mask.sum())
        k = int(round(keep_frac * n_active))
        k = max(1, min(k, n_active))
        flat = a[layer.mask > 0].ravel()
        thresh = float(np.partition(flat, flat.size - k)[flat.size - k])
        masks.append((a >= thresh) & (layer.mask > 0))
    _apply_masks(model, masks)


def _apply_masks(model: PaperSETMLP, masks) -> None:
    for layer, m in zip(model.hidden, masks):
        layer.mask = m.astype(np.float32)
        layer.W *= layer.mask
        layer.no_params = int(layer.mask.sum())
        if layer.no_params == 0:
            LOGGER.warning("a hidden layer was pruned to zero connections")


def _prune_random(model: PaperSETMLP, target: int, seed: int) -> None:
    masks = [layer.mask > 0 for layer in model.hidden]
    sizes = [int(m.sum()) for m in masks]
    if target >= sum(sizes):
        LOGGER.warning("target %d >= active %d: nothing to prune", target, sum(sizes))
        return
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(sum(sizes), size=target, replace=False))
    offset = 0
    new_masks = []
    for m, size in zip(masks, sizes):
        local = chosen[(chosen >= offset) & (chosen < offset + size)] - offset
        active = np.flatnonzero(m.ravel())
        keep = np.zeros(m.size, dtype=bool)
        keep[active[local]] = True
        new_masks.append(keep.reshape(m.shape))
        offset += size
    _apply_masks(model, new_masks)


def prune_to(model: PaperSETMLP, target_hidden: int, scope: str, seed: int = 0) -> None:
    if scope == "global":
        _prune_global(model, target_hidden)
    elif scope == "random":
        _prune_random(model, target_hidden, seed)
    else:
        _prune_per_layer(model, target_hidden)


def prune_schedule(start: int, target: int, steps: int) -> list[int]:
    if steps <= 1:
        return [target]
    ratio = (target / start) ** (1.0 / steps)
    return [max(target, int(round(start * ratio ** (i + 1)))) for i in range(steps)]


def cubic_target(epoch: int, start_epoch: int, end_epoch: int, start: int, target: int) -> int:
    if epoch <= start_epoch:
        return start
    if epoch >= end_epoch:
        return target
    progress = (epoch - start_epoch) / (end_epoch - start_epoch)
    return int(round(start - (start - target) * (1.0 - (1.0 - progress) ** 3)))


def experiment_signature(args) -> dict:
    signature = {
        "version": CHECKPOINT_VERSION,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "dense_epochs": args.dense_epochs,
        "finetune_epochs": args.finetune_epochs,
        "target_weights": args.target_weights,
        "prune_scope": args.prune_scope,
        "prune_steps": args.prune_steps,
        "val_size": args.val_size,
        "dataset": args.dataset,
    }
    if getattr(args, "schedule", "oneshot") == "gradual":
        signature["schedule"] = "gradual"
        signature["prune_start"] = args.prune_start
    return signature


def _normalize_signature(signature: dict | None) -> dict:
    merged = dict(SIGNATURE_DEFAULTS)
    merged.update(signature or {})
    return merged


def _atomic_json(path: str, payload) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, path)


def _atomic_pickle(path: str, payload) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(payload, handle)
    os.replace(tmp, path)


def _evaluate(model, x, y, batch_size):
    return model.evaluate(x, y, batch_size)


def run_experiment(run_id, x_train, y_train, x_val, y_val, x_test, y_test, args) -> dict:
    signature = experiment_signature(args)
    checkpoint = os.path.join(args.results_dir, f"checkpoint_run{run_id:03d}.pkl")

    total_epochs = args.dense_epochs + args.finetune_epochs
    target_hidden = None

    start_epoch = 1
    history: list[dict] = []
    model = None
    test_acc_at_prune = float("nan")
    n_weights_at_prune = None

    if args.resume and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as handle:
            state = pickle.load(handle)
        if _normalize_signature(state.get("signature")) != _normalize_signature(signature):
            raise ValueError(
                f"Checkpoint {checkpoint} uses a different protocol. "
                "Choose a new --results-dir or delete the checkpoint."
            )
        model = state["model"]
        history = state["history"]
        start_epoch = state["completed_epoch"] + 1
        test_acc_at_prune = state.get("test_acc_at_prune", float("nan"))
        n_weights_at_prune = state.get("n_weights_at_prune")
        LOGGER.info("run=%02d resuming at epoch %d", run_id, start_epoch)

    if model is None:
        set_seeds(run_id)
        model = make_dense_mlp(args, seed=run_id)
        LOGGER.info(
            "run=%02d dense model | hidden_nnz=%d + dense_output=%d = %d weights",
            run_id, hidden_nnz(model), output_size(model),
            hidden_nnz(model) + output_size(model),
        )

    target_hidden = args.target_weights - output_size(model)
    if target_hidden < 1:
        raise ValueError(
            f"--target-weights {args.target_weights} leaves nothing for the hidden "
            f"layers after the {output_size(model)}-weight dense output layer"
        )

    gradual = getattr(args, "schedule", "oneshot") == "gradual"
    dense_hidden = sum(int(layer.W.size) for layer in model.hidden)

    for epoch in range(start_epoch, total_epochs + 1):
        if epoch == args.dense_epochs + 1:
            before = dense_hidden if gradual else hidden_nnz(model)
            if not gradual:
                steps = prune_schedule(before, target_hidden, args.prune_steps)
                for step_target in steps:
                    prune_to(model, step_target, args.prune_scope, seed=run_id)
            after = hidden_nnz(model)
            test_acc_at_prune, _ = _evaluate(model, x_test, y_test, args.batch_size)
            n_weights_at_prune = after + output_size(model)
            per_layer = [int(l.mask.sum()) for l in model.hidden]
            LOGGER.info(
                "run=%02d PRUNE %s | hidden %d -> %d (%.2f%% kept) | per-layer %s "
                "| total_w=%d | test_acc_before_finetune=%.4f",
                run_id, args.prune_scope, before, after, 100.0 * after / before,
                per_layer, n_weights_at_prune, test_acc_at_prune,
            )
            snapshot_path = save_topology_snapshot(
                model, args.results_dir, run_id, epoch - 1
            )
            LOGGER.info("run=%02d saved pruned topology to %s", run_id, snapshot_path)

        t0 = time.perf_counter()
        train_loss = model.fit_one_epoch(x_train, y_train, args.batch_size)
        val_acc, val_loss = _evaluate(model, x_val, y_val, args.batch_size)
        elapsed = time.perf_counter() - t0

        if epoch > args.dense_epochs:
            phase = "finetune"
        elif gradual and epoch > args.prune_start:
            phase = "pruning"
        else:
            phase = "dense"
        n_w = hidden_nnz(model) + output_size(model)
        history.append({
            "epoch": epoch,
            "phase": phase,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "n_weights": n_w,
            "epoch_seconds": elapsed,
        })
        LOGGER.info(
            "run=%02d epoch=%03d/%d [%s] | %.1fs loss=%.4f val_acc=%.4f n_W=%d",
            run_id, epoch, total_epochs, phase, elapsed, train_loss, val_acc, n_w,
        )

        if phase == "pruning":
            budget = cubic_target(epoch, args.prune_start, args.dense_epochs,
                                  dense_hidden, target_hidden)
            if budget < hidden_nnz(model):
                prune_to(model, budget, args.prune_scope, seed=run_id)

        if epoch == total_epochs:
            test_acc, _ = _evaluate(model, x_test, y_test, args.batch_size)
            save_topology_snapshot(model, args.results_dir, run_id, epoch)
            LOGGER.info(
                "run=%02d final | val_acc=%.4f test_acc=%.4f n_W=%d",
                run_id, val_acc, test_acc, n_w,
            )
        else:
            _atomic_pickle(checkpoint, {
                "signature": signature,
                "completed_epoch": epoch,
                "model": model,
                "history": history,
                "test_acc_at_prune": test_acc_at_prune,
                "n_weights_at_prune": n_weights_at_prune,
            })

    if os.path.exists(checkpoint):
        os.remove(checkpoint)

    return {
        "run_id": run_id,
        "val_acc": history[-1]["val_acc"],
        "test_acc": test_acc,
        "test_acc_at_prune": test_acc_at_prune,
        "n_weights": (n_weights_at_prune if args.finetune_epochs
                      else hidden_nnz(model) + output_size(model)),
        "n_weights_dense": None,
        "history": history,
        "signature": signature,
        "protocol": {
            "method": ("dense training + magnitude pruning + fine-tune"
                       if args.finetune_epochs else "dense training only"),
            "dataset": DATASETS[args.dataset][2],
            "split": {
                "train": 60000 - args.val_size,
                "validation": args.val_size or "test set (paper protocol)",
                "test": 10000,
            },
            "architecture": [784, args.hidden, args.hidden, args.hidden, 10],
            "activation": "SReLU",
            "dropout": args.dropout,
            "loss": "categorical_crossentropy",
            "optimizer": "SGD",
            "learning_rate": args.learning_rate,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "dense_epochs": args.dense_epochs,
            "finetune_epochs": args.finetune_epochs,
            "target_weights": args.target_weights,
            "prune_scope": args.prune_scope,
            "prune_steps": args.prune_steps,
            "schedule": getattr(args, "schedule", "oneshot"),
            "prune_start": args.prune_start if gradual else None,
            "output_layer": "dense (never pruned)",
            "device": "cpu",
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dense-train + magnitude-prune + fine-tune baseline at SET sparsity"
    )
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--dense-epochs", type=int, default=250,
                   help="epochs of fully dense training before pruning")
    p.add_argument("--finetune-epochs", type=int, default=250,
                   help="epochs after pruning, mask fixed. Default keeps the total "
                        "at 500 so the budget matches a paper-protocol SET run. "
                        "0 = never prune: a fully dense MLP for --dense-epochs")
    p.add_argument("--target-weights", type=int, default=DEFAULT_TARGET_WEIGHTS,
                   help="TOTAL active weights after pruning, including the dense "
                        f"output layer (default {DEFAULT_TARGET_WEIGHTS}, the budget a "
                        "paper-protocol SET-MLP carries; use 90911 to match SET's "
                        "post-final-prune topology)")
    p.add_argument("--prune-scope", choices=("global", "per-layer", "random"),
                   default="global",
                   help="global = one magnitude threshold across all hidden layers "
                        "(standard); per-layer = same keep-rate in every layer; "
                        "random = keep a uniformly random subset (control)")
    p.add_argument("--prune-steps", type=int, default=1,
                   help="1 = one-shot pruning (default); >1 = several pruning steps on "
                        "an exponential ramp, all at the fine-tune boundary with no "
                        "training in between. With magnitude ranking this gives the "
                        "same mask as one-shot; use --schedule gradual for pruning "
                        "interleaved with training")
    p.add_argument("--schedule", choices=("oneshot", "gradual"), default="oneshot",
                   help="oneshot (default): prune once after --dense-epochs. gradual: "
                        "Zhu & Gupta (2017) cubic schedule, pruning at the end of every "
                        "epoch from --prune-start to --dense-epochs, reaching the budget "
                        "before fine-tuning")
    p.add_argument("--prune-start", type=int, default=50,
                   help="gradual only: last fully dense epoch before pruning starts "
                        "(default 50)")
    p.add_argument("--hidden", type=int, default=PAPER_HIDDEN)
    p.add_argument("--batch-size", type=int, default=PAPER_BATCH)
    p.add_argument("--dropout", type=float, default=PAPER_DROPOUT)
    p.add_argument("--learning-rate", type=float, default=PAPER_LR)
    p.add_argument("--momentum", type=float, default=PAPER_MOMENTUM)
    p.add_argument("--weight-decay", type=float, default=PAPER_WEIGHT_DECAY)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="fashion")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--val-size", type=int, default=10000,
                   help="held-out validation size; 0 = paper protocol (train on 60k, "
                        "monitor on test). Match whichever SET arm you compare against")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--quick", action="store_true",
                   help="2 dense + 2 fine-tune epochs; combine with --hidden")
    return p.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    if args.quick:
        args.dense_epochs = min(args.dense_epochs, 2)
        args.finetune_epochs = min(args.finetune_epochs, 2)
        if args.target_weights == DEFAULT_TARGET_WEIGHTS and args.hidden < PAPER_HIDDEN:
            args.target_weights = max(2000, args.hidden * 30)
    if args.results_dir is None:
        args.results_dir = (
            "results_prune_smoke" if args.quick else "results_prune_baseline"
        )
    if not 0 <= args.val_size < 60000:
        raise ValueError("--val-size must be 0 (paper protocol) or 1..59999")
    if args.dense_epochs < 1 or args.finetune_epochs < 0:
        raise ValueError("--dense-epochs must be >= 1 and --finetune-epochs >= 0")
    if args.finetune_epochs == 0 and args.schedule == "gradual":
        raise ValueError("--finetune-epochs 0 (dense only) has no pruning to schedule")
    if args.schedule == "gradual":
        if not 0 <= args.prune_start < args.dense_epochs:
            raise ValueError("--prune-start must be in [0, --dense-epochs)")
        if args.prune_steps != 1:
            raise ValueError("--prune-steps applies to the one-shot schedule only")

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    arrays = load_dataset(args.dataset, args.data_dir, val_size=args.val_size)

    results_path = os.path.join(args.results_dir, "all_results.json")
    all_results: list[dict] = []
    if args.resume and os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as handle:
            all_results = json.load(handle)

    completed = {r["run_id"]: r for r in all_results}
    signature = experiment_signature(args)
    for run_id in range(args.runs):
        if run_id in completed:
            if (_normalize_signature(completed[run_id].get("signature"))
                    != _normalize_signature(signature)):
                raise ValueError(
                    f"Completed run {run_id} in {results_path} uses a different "
                    "protocol. Choose a new --results-dir."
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

    if all_results:
        accs = [r["test_acc"] for r in all_results]
        LOGGER.info(
            "Done | runs=%d mean_test_acc=%.4f target_weights=%d",
            len(all_results), float(np.mean(accs)), args.target_weights,
        )


if __name__ == "__main__":
    main()
