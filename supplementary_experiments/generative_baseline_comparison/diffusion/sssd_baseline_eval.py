"""Evaluate an externally generated SSSD-ECG beat pool across fixed seeds.

The script does not load, train, or sample tcVAE or flow models.  It evaluates
only cached SSSD beats using the study's Fake-Test/Fake-Train classifier
protocol: a fixed real-data SVM is evaluated on fake beats, and a fresh SVM
trained on fake beats is evaluated on a supplied real reference beat pool.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC


SVM_SKLEARN_VERSION = "1.3.2"
SEEDS = (42, 123, 456, 789, 1024)
CLASS_NAMES = ("NORM", "STTC", "MI", "HYP", "CD")
NUM_CLASSES = len(CLASS_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument(
        "--real-reference", type=Path, required=True,
        help="NPZ containing standardized real evaluation beats under X and y.",
    )
    parser.add_argument(
        "--real-svm", type=Path, required=True,
        help="Pre-trained real-data SVM bundle used for Fake-Test.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-per-class", type=int, default=500)
    return parser.parse_args()


def load_xy(path: Path, *, require_record_id: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as source:
        required = {"X", "y"}
        if require_record_id:
            required.add("record_id")
        missing = required.difference(source.files)
        if missing:
            raise KeyError(f"{path} is missing keys: {sorted(missing)}")
        X = np.asarray(source["X"], dtype=np.float32)
        y = np.asarray(source["y"], dtype=np.int64)
        record_id = np.asarray(source["record_id"], dtype=np.int64) if require_record_id else None
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError(f"{path} must contain X=[N,D] and y=[N]")
    if record_id is not None and record_id.shape != y.shape:
        raise ValueError(f"{path} has inconsistent record_id shape")
    if not np.isfinite(X).all() or set(np.unique(y)) != set(range(NUM_CLASSES)):
        raise ValueError(f"{path} has non-finite values or invalid class IDs")
    return X, y, record_id


def sample_balanced(
    X: np.ndarray, y: np.ndarray, n_per_class: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    indices: list[np.ndarray] = []
    for class_id in range(NUM_CLASSES):
        candidates = np.flatnonzero(y == class_id)
        if len(candidates) < n_per_class:
            raise ValueError(f"{CLASS_NAMES[class_id]} has only {len(candidates)} real beats")
        indices.append(rng.choice(candidates, size=n_per_class, replace=False))
    selected = np.concatenate(indices)
    return X[selected], y[selected]


def sample_round_robin(
    X: np.ndarray, y: np.ndarray, record_id: np.ndarray, n_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    audit: dict[str, dict[str, float]] = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_indices = np.flatnonzero(y == class_id)
        if len(class_indices) < n_per_class:
            raise ValueError(f"{class_name} has only {len(class_indices)} SSSD beats")
        record_ids = np.unique(record_id[class_indices])
        rng.shuffle(record_ids)
        by_record: dict[int, np.ndarray] = {}
        for rid in record_ids:
            idx = class_indices[record_id[class_indices] == rid].copy()
            rng.shuffle(idx)
            by_record[int(rid)] = idx
        class_selected: list[int] = []
        round_idx = 0
        while len(class_selected) < n_per_class:
            added = 0
            for rid in record_ids:
                candidates = by_record[int(rid)]
                if round_idx < len(candidates):
                    class_selected.append(int(candidates[round_idx]))
                    added += 1
                    if len(class_selected) == n_per_class:
                        break
            if added == 0:
                raise RuntimeError(f"Round-robin sampling exhausted for {class_name}")
            round_idx += 1
        selected.extend(class_selected)
        usage = Counter(record_id[np.asarray(class_selected, dtype=np.int64)].tolist())
        counts = np.asarray(list(usage.values()), dtype=np.int64)
        audit[class_name] = {
            "contrib_records": len(usage),
            "beats_per_record_min": int(counts.min()),
            "beats_per_record_max": int(counts.max()),
            "beats_per_record_mean": float(counts.mean()),
        }
    chosen = np.asarray(selected, dtype=np.int64)
    return X[chosen], y[chosen], audit


def append_row(path: Path, fields: list[str], row: dict[str, object]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    args = parse_args()
    if args.num_per_class <= 0:
        raise ValueError("--num-per-class must be positive")
    if sklearn.__version__ != SVM_SKLEARN_VERSION:
        raise RuntimeError(f"sklearn={sklearn.__version__}; expected {SVM_SKLEARN_VERSION}")
    for path in (args.pool, args.real_reference, args.real_svm):
        if not path.is_file():
            raise FileNotFoundError(path)

    X_fake_pool, y_fake_pool, record_id = load_xy(args.pool, require_record_id=True)
    X_real, y_real, _ = load_xy(args.real_reference, require_record_id=False)
    bundle = joblib.load(args.real_svm)
    real_svm = bundle["svm"]
    feature_dim = int(bundle["meta"]["feature_dim"])
    if X_fake_pool.shape[1] != feature_dim or X_real.shape[1] != feature_dim:
        raise ValueError(f"All beat pools must have feature dimension {feature_dim}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = args.out_dir / "sssd_baseline_raw.csv"
    summary_csv = args.out_dir / "sssd_baseline_summary.csv"
    stat_fields = [
        f"{metric}_{name}"
        for metric in ("contrib_records", "beats_per_record_min", "beats_per_record_max", "beats_per_record_mean")
        for name in CLASS_NAMES
    ]
    fields = ["model", "seed", "num_perclass", "fidelity", "diversity", *stat_fields]
    completed: set[int] = set()
    if raw_csv.is_file() and raw_csv.stat().st_size:
        prior = pd.read_csv(raw_csv)
        completed = set(prior.loc[prior["model"] == "sssd", "seed"].astype(int))

    for seed in SEEDS:
        if seed in completed:
            continue
        X_fake, y_fake, audit = sample_round_robin(
            X_fake_pool, y_fake_pool, record_id, args.num_per_class, seed
        )
        X_real_seed, y_real_seed = sample_balanced(
            X_real, y_real, args.num_per_class, np.random.default_rng(seed)
        )
        fidelity = accuracy_score(y_fake, real_svm.predict(X_fake))
        fake_svm = SVC(kernel="rbf")
        fake_svm.fit(X_fake, y_fake)
        diversity = accuracy_score(y_real_seed, fake_svm.predict(X_real_seed))
        row: dict[str, object] = {
            "model": "sssd", "seed": seed, "num_perclass": args.num_per_class,
            "fidelity": fidelity, "diversity": diversity,
        }
        for class_name, metrics in audit.items():
            for metric, value in metrics.items():
                row[f"{metric}_{class_name}"] = value
        append_row(raw_csv, fields, row)

    raw = pd.read_csv(raw_csv)
    raw = raw[(raw["model"] == "sssd") & raw["seed"].isin(SEEDS)]
    raw = raw.drop_duplicates(["model", "seed"], keep="last")
    if set(raw["seed"].astype(int)) != set(SEEDS):
        raise AssertionError("Not all five evaluation seeds completed")
    summary = raw.groupby("model", as_index=False).agg(
        fidelity_mean=("fidelity", "mean"), fidelity_std=("fidelity", "std"),
        diversity_mean=("diversity", "mean"), diversity_std=("diversity", "std"),
        n_seeds=("seed", "nunique"),
    )
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
