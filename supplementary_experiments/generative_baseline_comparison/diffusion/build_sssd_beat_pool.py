"""Build an SSSD-ECG single-lead beat pool with the existing PTB-XL pipeline.

This is an adapter only: filtering, peak detection, beat extraction, and the
500 -> 250 Hz conversion remain implemented by data/preprocess.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly

from data.preprocess import preprocess


SCRIPT_VERSION = "1.0.0"
SPLITS = ("validation", "test")
LEAD_CH = 0
FS_SRC = 100
FS_PIPE = 500
FS_TARGET = 250
SEED = 42
ONSET_MS = 400
OFFSET_MS = 600
FINAL_LENGTH = 250

# Constants computed on the real training set and used by the project.
TRAIN_GLOBAL_MEAN = -0.0027079114224761724
TRAIN_GLOBAL_STD = 0.13265027105808258

SUPERCLASS_COLS = {
    0: [46],
    1: [8, 13, 14, 28, 29, 30, 31, 32, 33, 34, 39, 45, 47],
    2: [6, 7, 9, 17, 18, 19, 20, 21, 22, 23, 25, 26, 38, 51],
    3: [37, 43, 56, 57, 60],
    4: [0, 1, 2, 11, 12, 16, 27, 35, 36, 41, 70],
}
CLASS_NAMES = ("NORM", "STTC", "MI", "HYP", "CD")
EXPECTED_COUNTS = {
    "validation": (916, 256, 234, 64, 172),
    "test": (913, 243, 256, 56, 184),
}


@dataclass(frozen=True)
class Record:
    record_id: int
    split: str
    row_idx: int
    class_id: int
    signal_100hz: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, required=True,
        help="Directory for the locally generated beat pool and audit files.",
    )
    parser.add_argument(
        "--sssd-root", type=Path, required=True,
        help="Root of the externally obtained pre-generated SSSD-ECG PTB-XL bundle.",
    )
    parser.add_argument(
        "--ptbxl-root", type=Path, required=True,
        help="PTB-XL root used to verify the published 71-statement label mapping.",
    )
    parser.add_argument(
        "--real-svm", type=Path, required=True,
        help="Existing real-data SVM bundle; used only to validate feature dimensionality.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def resolved_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "script_version": SCRIPT_VERSION,
        "sssd_root": str(args.sssd_root.resolve()),
        "ptbxl_root": str(args.ptbxl_root.resolve()),
        "real_svm": str(args.real_svm.resolve()),
        "splits": list(SPLITS),
        "lead_ch": LEAD_CH,
        "fs_src": FS_SRC,
        "fs_pipe": FS_PIPE,
        "fs_target": FS_TARGET,
        "resample_up": 5,
        "resample_down": 1,
        "seed": SEED,
        "preprocessor": {
            "class": "preprocess.preprocess",
            "onset_ms": ONSET_MS,
            "offset_ms": OFFSET_MS,
            "orig_fs": FS_PIPE,
            "target_fs": FS_TARGET,
            "final_length": FINAL_LENGTH,
            "peak": "R",
            "device": "cpu",
        },
        "global_zscore": {
            "source": "real training set constants",
            "mean": TRAIN_GLOBAL_MEAN,
            "std": TRAIN_GLOBAL_STD,
        },
    }


def can_use_cache(npz_path: Path, meta_path: Path, config: dict[str, Any]) -> bool:
    if not npz_path.is_file() or not meta_path.is_file():
        return False
    try:
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return old_meta.get("config") == config


def validate_paths(args: argparse.Namespace) -> None:
    required = [
        args.sssd_root / "data",
        args.sssd_root / "labels",
        args.ptbxl_root / "scp_statements.csv",
        args.real_svm,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n  " + "\n  ".join(missing))


def derive_superclass_cols(ptbxl_root: Path) -> None:
    """Independently verify the fixed 71-column mapping against PTB-XL."""
    import pandas as pd

    statements = pd.read_csv(ptbxl_root / "scp_statements.csv", index_col=0)
    alphabetical_codes = sorted(statements.index.astype(str))
    derived: dict[int, list[int]] = {i: [] for i in range(len(CLASS_NAMES))}
    name_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}
    for col_idx, code in enumerate(alphabetical_codes):
        row = statements.loc[code]
        diagnostic = row["diagnostic"]
        diagnostic_class = row["diagnostic_class"]

        if (
            pd.notna(diagnostic)
            and int(diagnostic) == 1
            and pd.notna(diagnostic_class)
            and str(diagnostic_class) in name_to_id
        ):
            derived[name_to_id[str(diagnostic_class)]].append(col_idx)
    if derived != SUPERCLASS_COLS:
        raise AssertionError(
            "Fixed SUPERCLASS_COLS disagrees with scp_statements.csv: "
            f"derived={derived}"
        )


def load_records(sssd_root: Path) -> tuple[list[Record], dict[str, Counter]]:
    records: list[Record] = []
    selection: dict[str, Counter] = {}
    next_record_id = 0

    for split in SPLITS:
        data_path = sssd_root / "data" / f"ptbxl_{split}_data.npy"
        label_path = sssd_root / "labels" / f"ptbxl_{split}_labels.npy"
        data = np.load(data_path, mmap_mode="r")
        labels = np.load(label_path, mmap_mode="r")
        if data.ndim != 3 or data.shape[1:] != (12, 1000):
            raise ValueError(f"Unexpected data shape at {data_path}: {data.shape}")
        if labels.ndim != 2 or labels.shape != (data.shape[0], 71):
            raise ValueError(f"Unexpected label shape at {label_path}: {labels.shape}")

        membership = np.column_stack(
            [(labels[:, cols] > 0).any(axis=1) for cols in SUPERCLASS_COLS.values()]
        )
        n_memberships = membership.sum(axis=1)
        selection[split] = Counter(
            single=int((n_memberships == 1).sum()),
            multi=int((n_memberships > 1).sum()),
            none=int((n_memberships == 0).sum()),
        )

        actual = []
        for class_id in range(len(CLASS_NAMES)):
            idxs = np.flatnonzero((n_memberships == 1) & membership[:, class_id])
            actual.append(int(len(idxs)))
            for row_idx in idxs:
                records.append(
                    Record(
                        record_id=next_record_id,
                        split=split,
                        row_idx=int(row_idx),
                        class_id=class_id,
                        signal_100hz=np.asarray(
                            data[row_idx, LEAD_CH, :], dtype=np.float32
                        ),
                    )
                )
                next_record_id += 1
        expected = EXPECTED_COUNTS[split]
        if tuple(actual) != expected:
            raise AssertionError(
                f"{split} class counts {tuple(actual)} != expected {expected}"
            )
    return records, selection


def read_feature_dim(real_svm: Path) -> int:
    bundle = joblib.load(real_svm)
    try:
        feature_dim = int(bundle["meta"]["feature_dim"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{real_svm} has no valid meta.feature_dim") from exc
    if feature_dim != FINAL_LENGTH:
        raise ValueError(
            f"real_svm feature_dim={feature_dim}, expected beat length={FINAL_LENGTH}"
        )
    return feature_dim


def normalize_segments(segments: torch.Tensor) -> np.ndarray:
    if segments.ndim != 3 or tuple(segments.shape[1:]) != (FINAL_LENGTH, 1):
        raise ValueError(f"Unexpected segments shape: {tuple(segments.shape)}")
    beats = segments.detach().cpu().numpy()[..., 0].astype(np.float32, copy=False)
    return ((beats - TRAIN_GLOBAL_MEAN) / (TRAIN_GLOBAL_STD + 1e-8)).astype(
        np.float32, copy=False
    )


def failure_reason(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {message}"[:500]


def process_records(
    records: Iterable[Record], preprocessor: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    beat_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    record_id_blocks: list[np.ndarray] = []
    details: list[dict[str, Any]] = []

    for record in records:
        status, reason, n_beats = "error", "", 0
        try:
            x500 = resample_poly(record.signal_100hz, up=5, down=1)
            if x500.shape != (5000,):
                raise ValueError(f"Unexpected upsampled shape: {x500.shape}")
            ecg_tensor = torch.as_tensor(
                np.asarray(x500, dtype=np.float32)[:, None], dtype=torch.float32
            )
            segments, _ind, _features, _valid_mask = preprocessor.preprocess(
                ecg_tensor, random_shift=False
            )
            n_beats = int(segments.shape[0])
            if n_beats == 0:
                status = "no_segment"
                reason = "preprocess returned zero segments"
            else:
                beats = normalize_segments(segments)
                beat_blocks.append(beats)
                label_blocks.append(np.full(n_beats, record.class_id, dtype=np.int64))
                record_id_blocks.append(
                    np.full(n_beats, record.record_id, dtype=np.int64)
                )
                status = "ok"
        except Exception as exc:  # one malformed record must not abort the batch
            reason = failure_reason(exc)
        details.append(
            {
                "row_type": "record",
                "split": record.split,
                "row_idx": record.row_idx,
                "record_id": record.record_id,
                "class_id": record.class_id,
                "class_name": CLASS_NAMES[record.class_id],
                "status": status,
                "n_beats": n_beats,
                "fail_reason": reason,
            }
        )

    if not beat_blocks:
        raise RuntimeError("No beats were extracted from any record")
    return (
        np.concatenate(beat_blocks, axis=0),
        np.concatenate(label_blocks),
        np.concatenate(record_id_blocks),
        details,
    )


def summary_rows(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        group = [r for r in details if r["class_id"] == class_id]
        ok_counts = [int(r["n_beats"]) for r in group if r["status"] == "ok"]
        n_ok = len(ok_counts)
        row = {
            "row_type": "class_summary",
            "class_id": class_id,
            "class_name": class_name,
            "n_records_input": len(group),
            "n_records_ok": n_ok,
            "extraction_rate": n_ok / len(group) if group else 0.0,
            "n_beats_total": sum(ok_counts),
            "beats_per_record_mean": float(np.mean(ok_counts)) if ok_counts else 0.0,
            "beats_per_record_median": float(np.median(ok_counts)) if ok_counts else 0.0,
            "beats_per_record_min": min(ok_counts, default=0),
            "beats_per_record_max": max(ok_counts, default=0),
        }
        rows.append(row)
    failures = Counter(
        r["fail_reason"] for r in details if r["status"] != "ok"
    )
    rows.extend(
        {
            "row_type": "failure_summary",
            "fail_reason": reason,
            "failure_count": count,
        }
        for reason, count in sorted(failures.items())
    )
    return rows


def write_report(path: Path, details: list[dict[str, Any]]) -> None:
    rows = details + summary_rows(details)
    fieldnames = [
        "row_type", "split", "row_idx", "record_id", "class_id", "class_name",
        "status", "n_beats", "fail_reason", "n_records_input", "n_records_ok",
        "extraction_rate", "n_beats_total", "beats_per_record_mean",
        "beats_per_record_median", "beats_per_record_min",
        "beats_per_record_max", "failure_count",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = args.out_dir / "sssd_beat_pool.npz"
    meta_path = args.out_dir / "sssd_pool_meta.json"
    report_path = args.out_dir / "sssd_extraction_report.csv"
    config = resolved_config(args)
    if not args.force and can_use_cache(npz_path, meta_path, config):
        print(f"Cache matches current configuration; reusing {npz_path}")
        return

    validate_paths(args)
    derive_superclass_cols(args.ptbxl_root)
    feature_dim = read_feature_dim(args.real_svm)
    records, selection = load_records(args.sssd_root)
    preprocessor = preprocess(
        onset=ONSET_MS,
        offset=OFFSET_MS,
        orig_fs=FS_PIPE,
        target_fs=FS_TARGET,
        final_length=FINAL_LENGTH,
        peak="R",
        device="cpu",
        feature_names=(),
    )
    X, y, record_ids, details = process_records(records, preprocessor)

    if X.shape[1] != feature_dim:
        raise AssertionError(f"X feature dimension {X.shape[1]} != {feature_dim}")
    if not np.isfinite(X).all():
        raise AssertionError("X contains NaN or Inf")
    n_records_ok = sum(row["status"] == "ok" for row in details)
    if len(np.unique(record_ids)) != n_records_ok:
        raise AssertionError("record_id traceability self-check failed")

    split = np.asarray([r.split for r in records], dtype="<U10")
    row_idx = np.asarray([r.row_idx for r in records], dtype=np.int64)
    record_class = np.asarray([r.class_id for r in records], dtype=np.int64)
    np.savez(
        npz_path,
        X=X.astype(np.float32, copy=False),
        y=y.astype(np.int64, copy=False),
        record_id=record_ids.astype(np.int64, copy=False),
        split=split,
        row_idx=row_idx,
        record_class=record_class,
    )
    write_report(report_path, details)

    class_beats = {
        CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(CLASS_NAMES))
    }
    low_classes = [name for name, count in class_beats.items() if count < 500]
    if low_classes:
        warnings.warn(
            "Classes below 500 beats: "
            + ", ".join(f"{name}={class_beats[name]}" for name in low_classes),
            RuntimeWarning,
        )
    summaries = [r for r in summary_rows(details) if r["row_type"] == "class_summary"]
    for row in summaries:
        print(
            f"{row['class_name']}: contributing_records={row['n_records_ok']}, "
            f"mean_beats_per_record={row['beats_per_record_mean']:.2f}, "
            f"total_beats={row['n_beats_total']}"
        )

    meta = {
        "config": config,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.time() - start,
        "feature_dim": feature_dim,
        "n_records": len(records),
        "n_records_ok": n_records_ok,
        "n_beats": int(len(X)),
        "class_beats": class_beats,
        "selection": {split_name: dict(counts) for split_name, counts in selection.items()},
        "outputs": {
            "beat_pool": str(npz_path.resolve()),
            "report": str(report_path.resolve()),
        },
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {npz_path}, {meta_path}, and {report_path}")


if __name__ == "__main__":
    run(parse_args())
