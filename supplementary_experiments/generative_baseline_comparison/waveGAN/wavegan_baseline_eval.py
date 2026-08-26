"""Evaluate cached WaveGAN beats with the existing PTB-XL Fake-Test/Fake-Train pipeline.

Run this script in the main tcVAE environment (sklearn 1.3.2).  Reference
project code is imported read-only; generated beats are injected into
``Exp_real.fake_cache``.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import random
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch


SVM_SKLEARN_VERSION = "1.3.2"
SEEDS = (42, 123, 456, 789, 1024)
CLASS_NAMES = ("NORM", "STTC", "MI", "HYP", "CD")
NUM_CLASSES = len(CLASS_NAMES)
EXP_LABEL_CLASS = 6
LATENT_DIM = 8
LABEL_DIM = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. By default, use GAN_eval_results beside the "
            "GAN_eval_cache directory inside the same epoch directory."
        ),
    )
    parser.add_argument("--num-per-class", type=int, default=500)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--tcvae-run-dir", type=Path, required=True)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--real-svm", type=Path, required=True)
    parser.add_argument("--dataset-eval-in", type=Path, required=True)
    return parser.parse_args()


def infer_epoch_dir(pool_path: Path) -> Path:
    parent = pool_path.resolve().parent
    if parent.name.lower() == "gan_eval_cache":
        parent = parent.parent
    if not parent.name.lower().startswith("epoch"):
        raise ValueError(
            "Cannot infer epoch directory from pool path. Expected "
            "epochXXXX/GAN_eval_cache/wavegan_beat_pool.npz; otherwise pass "
            "--out-dir explicitly."
        )
    return parent


def round_robin_indices(
    y: np.ndarray,
    record_id: np.ndarray,
    class_id: int,
    n_target: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    class_indices = np.flatnonzero(y == class_id)
    if len(class_indices) < n_target:
        raise ValueError(
            f"{CLASS_NAMES[class_id]} has only {len(class_indices)} beats; "
            f"{n_target} are required"
        )
    records = np.unique(record_id[class_indices])
    rng.shuffle(records)
    per_record = {}
    for rid in records:
        indices = class_indices[record_id[class_indices] == rid].copy()
        rng.shuffle(indices)
        per_record[int(rid)] = indices
    chosen: list[int] = []
    round_index = 0
    while len(chosen) < n_target:
        added = 0
        for rid in records:
            indices = per_record[int(rid)]
            if round_index < len(indices):
                chosen.append(int(indices[round_index]))
                added += 1
                if len(chosen) == n_target:
                    break
        if added == 0:
            raise RuntimeError(f"Round-robin sampling exhausted for class {class_id}")
        round_index += 1
    selected = np.asarray(chosen, dtype=np.int64)
    usage = Counter(record_id[selected].tolist())
    counts = np.asarray(list(usage.values()), dtype=np.int64)
    stats = {
        "contrib_records": len(usage),
        "beats_per_record_min": int(counts.min()),
        "beats_per_record_max": int(counts.max()),
        "beats_per_record_mean": float(counts.mean()),
    }
    return selected, stats


def sample_pool(X, y, record_id, seed: int, n_per_class: int):
    rng = np.random.default_rng(seed)
    selected_by_class = {}
    stats = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        selected, class_stats = round_robin_indices(
            y, record_id, class_id, n_per_class, rng
        )
        selected_by_class[class_id] = selected
        stats[class_name] = class_stats
    chosen = np.concatenate([selected_by_class[k] for k in range(NUM_CLASSES)])
    pack = {
        "X_fake": X[chosen].astype(np.float32, copy=False),
        "Y_fake": y[chosen].astype(np.int64, copy=False),
        "by_class": {
            k: X[selected_by_class[k]].astype(np.float32, copy=False)
            for k in range(NUM_CLASSES)
        },
    }
    expected = (NUM_CLASSES * n_per_class, X.shape[1])
    if pack["X_fake"].shape != expected:
        raise AssertionError((pack["X_fake"].shape, expected))
    counts = np.bincount(pack["Y_fake"], minlength=NUM_CLASSES)
    if counts.tolist() != [n_per_class] * NUM_CLASSES:
        raise AssertionError(counts)
    return pack, stats


def append_row(path: Path, fields: list[str], row: dict) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def set_all_seeds(set_seed, seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else infer_epoch_dir(args.pool) / "GAN_eval_results"
    )
    if sklearn.__version__ != SVM_SKLEARN_VERSION:
        raise RuntimeError(
            f"sklearn={sklearn.__version__}; real_svm.joblib requires "
            f"{SVM_SKLEARN_VERSION}"
        )
    project_root = args.project_root.resolve()
    sys.path.insert(0, str(project_root))
    from utils.tools import set_seed,load_model_from_run
    from data.dataset import load_datasets
    from eval.exp_gen import Exp_real
    from model.flow_module import ConditionalFlow

    run_dir = args.tcvae_run_dir.resolve()
    flow_ckpt = args.flow_checkpoint.resolve()
    real_svm = args.real_svm.resolve()
    for required in (
        project_root,
        run_dir,
        flow_ckpt,
        real_svm,
        args.dataset_eval_in,
        args.pool,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.pool, allow_pickle=False) as pool:
        X = np.asarray(pool["X"], dtype=np.float32)
        y = np.asarray(pool["y"], dtype=np.int64)
        record_id = np.asarray(pool["record_id"], dtype=np.int64)
    svm_bundle = joblib.load(real_svm)
    feature_dim = int(svm_bundle["meta"]["feature_dim"])
    del svm_bundle
    if X.ndim != 2 or X.shape[1] != feature_dim:
        raise ValueError(f"Pool shape {X.shape}; expected [N,{feature_dim}]")
    if y.shape != record_id.shape or y.shape != (len(X),):
        raise ValueError("Pool y/record_id shapes are inconsistent")
    if not np.isfinite(X).all() or set(np.unique(y)) != set(range(NUM_CLASSES)):
        raise ValueError("Pool values or class IDs are invalid")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEEDS[0])
    model, global_norm, _cfg = load_model_from_run(str(run_dir))
    model = model.to(device).eval()
    ds_labeled, _ = load_datasets(
        [str(args.dataset_eval_in)],
        use="eval",
        label_use="yes",
        transform=global_norm,
    )
    flow = ConditionalFlow(
        latent_dim=LATENT_DIM,
        label_dim=LABEL_DIM,
        n_coupling=5,
        hidden=128,
    ).to(device)
    flow.load_state_dict(torch.load(flow_ckpt, map_location=device))
    flow.eval()
    if not real_svm.is_file():
        raise FileNotFoundError(f"Refusing silent real-SVM retraining: {real_svm}")
    exp = Exp_real(
        tcvae=model,
        flow=flow,
        dataset=ds_labeled,
        label_class=EXP_LABEL_CLASS,
        num_perclass=args.num_per_class,
        root_dir=str(real_svm_dir),
        save_dir=str(out_dir),
        device=device,
    )
    if Path(exp.svm_fake_test_path).resolve() != real_svm.resolve():
        raise AssertionError("Exp_real did not use the expected real_svm.joblib")

    raw_csv = out_dir / "wavegan_baseline_raw.csv"
    summary_csv = out_dir / "wavegan_baseline_summary.csv"
    stat_fields = (
        [f"contrib_records_{name}" for name in CLASS_NAMES]
        + [f"beats_per_record_min_{name}" for name in CLASS_NAMES]
        + [f"beats_per_record_max_{name}" for name in CLASS_NAMES]
        + [f"beats_per_record_mean_{name}" for name in CLASS_NAMES]
    )
    fields = ["model", "seed", "num_perclass", "fidelity", "diversity", *stat_fields]
    done = set()
    if raw_csv.exists() and raw_csv.stat().st_size:
        old = pd.read_csv(raw_csv)
        done = set(zip(old["model"].astype(str), old["seed"].astype(int)))

    for seed in SEEDS:
        if ("wavegan", seed) in done:
            continue
        set_all_seeds(set_seed, seed)
        pack, stats = sample_pool(X, y, record_id, seed, args.num_per_class)
        cache_key = f"fake_wavegan_perclass{args.num_per_class}_seed{seed}"
        exp.fake_cache[cache_key] = pack
        if exp.get_fake_cached("wavegan", args.num_per_class, seed) is not pack:
            raise AssertionError("WaveGAN fake_cache injection missed")
        original_decode = exp.tcvae.decode

        def generation_forbidden(*_args, **_kwargs):
            raise AssertionError("Cache miss: generation is forbidden for WaveGAN eval")

        exp.tcvae.decode = generation_forbidden
        try:
            fidelity, diversity = exp.fake_train(
                mode="wavegan", num_perclass=args.num_per_class, seed=seed
            )
        finally:
            exp.tcvae.decode = original_decode
        row = {
            "model": "wavegan",
            "seed": seed,
            "num_perclass": args.num_per_class,
            "fidelity": fidelity,
            "diversity": diversity,
        }
        for name in CLASS_NAMES:
            for metric, value in stats[name].items():
                row[f"{metric}_{name}"] = value
        append_row(raw_csv, fields, row)

    raw = pd.read_csv(raw_csv)
    raw = raw[(raw["model"] == "wavegan") & raw["seed"].isin(SEEDS)]
    raw = raw.drop_duplicates(["model", "seed"], keep="last")
    if set(raw["seed"].astype(int)) != set(SEEDS):
        raise AssertionError("Not all five evaluation seeds completed")
    summary = (
        raw.groupby("model", as_index=False)
        .agg(
            fidelity_mean=("fidelity", "mean"),
            fidelity_std=("fidelity", "std"),
            diversity_mean=("diversity", "mean"),
            diversity_std=("diversity", "std"),
            n_seeds=("seed", "nunique"),
        )
    )
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print("Raw results:", raw_csv)
    print("Summary:", summary_csv)


if __name__ == "__main__":
    main()
