"""Build a PTB-XL-compatible single-beat cache from generated WaveGAN records.

Run this script in the ``nk2`` environment.  It never modifies the input NPZ
or any reference project code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from scipy.signal import resample_poly


GAN_CLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
EVAL_CLASS_NAMES = ("NORM", "STTC", "MI", "HYP", "CD")
EVAL_CLASS_TO_ID = {name: index for index, name in enumerate(EVAL_CLASS_NAMES)}
EXPECTED_LEADS = ("I", "III", "aVL", "aVR", "aVF", "V1", "V2", "V6")
LEAD_NAME = "I"
SOURCE_FS = 100
PIPELINE_FS = 500
TARGET_FS = 250
RECORD_LENGTH = 1000
FINAL_LENGTH = 250
ONSET_MS = 400
OFFSET_MS = 600
TRAIN_GLOBAL_MEAN = -0.0027079114224761724
TRAIN_GLOBAL_STD = 0.13265027105808258


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="WaveGAN reference NPZ")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. By default, use GAN_eval_cache under the input "
            "epoch directory (also supports epochXXXX/supporting/reference_*.npz)."
        ),
    )
    parser.add_argument("--preprocess-root", type=Path, required=True)
    parser.add_argument("--real-svm", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def infer_epoch_dir(input_path: Path) -> Path:
    parent = input_path.resolve().parent
    if parent.name.lower() == "supporting":
        parent = parent.parent
    if not parent.name.lower().startswith("epoch"):
        raise ValueError(
            "Cannot infer epoch directory from input path. Expected the NPZ under "
            "epochXXXX or epochXXXX/supporting; otherwise pass --out-dir explicitly."
        )
    return parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar(array: np.ndarray, name: str) -> Any:
    value = np.asarray(array)
    if value.size != 1:
        raise ValueError(f"{name} must be scalar, got shape {value.shape}")
    return value.reshape(()).item()


def load_and_validate_source(path: Path) -> dict[str, Any]:
    required = {
        "signals",
        "labels",
        "class_ids",
        "class_names",
        "lead_names",
        "sampling_rate_hz",
        "seed",
        "checkpoint",
    }
    with np.load(path, allow_pickle=False) as source:
        missing = required.difference(source.files)
        if missing:
            raise KeyError(f"Input NPZ is missing keys: {sorted(missing)}")
        signals = np.asarray(source["signals"], dtype=np.float32)
        labels = np.asarray(source["labels"], dtype=np.float32)
        class_ids = np.asarray(source["class_ids"], dtype=np.int64)
        class_names = tuple(str(x) for x in np.asarray(source["class_names"]).tolist())
        lead_names = tuple(str(x) for x in np.asarray(source["lead_names"]).tolist())
        sampling_rate = int(scalar(source["sampling_rate_hz"], "sampling_rate_hz"))
        seed = int(scalar(source["seed"], "seed"))
        checkpoint = str(scalar(source["checkpoint"], "checkpoint"))

    if signals.ndim != 3 or signals.shape[1:] != (len(EXPECTED_LEADS), RECORD_LENGTH):
        raise ValueError(f"Expected signals [N,8,1000], got {signals.shape}")
    n_records = signals.shape[0]
    if labels.shape != (n_records, len(GAN_CLASS_NAMES)):
        raise ValueError(f"Expected labels [{n_records},5], got {labels.shape}")
    if class_ids.shape != (n_records,):
        raise ValueError(f"Expected class_ids [{n_records}], got {class_ids.shape}")
    if class_names != GAN_CLASS_NAMES:
        raise ValueError(f"Unexpected GAN class order: {class_names}")
    if lead_names != EXPECTED_LEADS:
        raise ValueError(f"Unexpected lead order: {lead_names}")
    if sampling_rate != SOURCE_FS:
        raise ValueError(f"Expected {SOURCE_FS} Hz, got {sampling_rate} Hz")
    if not np.isfinite(signals).all():
        raise ValueError("signals contain NaN or Inf")
    if not np.allclose(labels.sum(axis=1), 1.0) or not np.array_equal(
        labels.argmax(axis=1), class_ids
    ):
        raise ValueError("labels and class_ids are inconsistent")
    counts = np.bincount(class_ids, minlength=len(GAN_CLASS_NAMES))
    if np.any(counts == 0) or not np.all(counts == counts[0]):
        raise ValueError(f"Source records are not class-balanced: {counts.tolist()}")

    return {
        "signals": signals,
        "class_ids": class_ids,
        "class_names": class_names,
        "lead_names": lead_names,
        "sampling_rate_hz": sampling_rate,
        "seed": seed,
        "checkpoint": checkpoint,
        "record_counts_gan_order": counts.tolist(),
    }


def load_preprocessor(root: Path) -> Any:
    if not (root / "preprocess.py").is_file():
        raise FileNotFoundError(f"Missing reference preprocessor: {root / 'preprocess.py'}")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("preprocess")
    finally:
        sys.path.pop(0)
    return module.preprocess(
        onset=ONSET_MS,
        offset=OFFSET_MS,
        orig_fs=PIPELINE_FS,
        target_fs=TARGET_FS,
        final_length=FINAL_LENGTH,
        peak="R",
        device="cpu",
    )


def validate_real_svm(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    bundle = joblib.load(path)
    try:
        feature_dim = int(bundle["meta"]["feature_dim"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} has no valid meta.feature_dim") from exc
    if feature_dim != FINAL_LENGTH:
        raise ValueError(f"real_svm feature_dim={feature_dim}, expected {FINAL_LENGTH}")
    return feature_dim


def normalize_segments(segments: torch.Tensor) -> np.ndarray:
    if segments.ndim != 3 or tuple(segments.shape[1:]) != (FINAL_LENGTH, 1):
        raise ValueError(f"Unexpected segment shape: {tuple(segments.shape)}")
    beats = segments.detach().cpu().numpy()[..., 0].astype(np.float32, copy=False)
    return ((beats - TRAIN_GLOBAL_MEAN) / (TRAIN_GLOBAL_STD + 1e-8)).astype(
        np.float32, copy=False
    )


def process_records(source: dict[str, Any], preprocessor: Any):
    signals = source["signals"]
    gan_class_ids = source["class_ids"]
    lead_index = source["lead_names"].index(LEAD_NAME)
    beat_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    record_blocks: list[np.ndarray] = []
    report: list[dict[str, Any]] = []

    for record_id in range(len(signals)):
        gan_id = int(gan_class_ids[record_id])
        class_name = source["class_names"][gan_id]
        eval_id = EVAL_CLASS_TO_ID[class_name]
        status, reason, n_beats = "error", "", 0
        try:
            lead = signals[record_id, lead_index]
            x500 = resample_poly(lead, up=PIPELINE_FS // SOURCE_FS, down=1)
            if x500.shape != (RECORD_LENGTH * 5,):
                raise ValueError(f"Unexpected upsampled shape: {x500.shape}")
            tensor = torch.as_tensor(x500[:, None], dtype=torch.float32)
            segments, _indices, _features, _valid = preprocessor.preprocess(
                tensor, random_shift=False
            )
            n_beats = int(segments.shape[0])
            if n_beats == 0:
                status, reason = "no_segment", "preprocess returned zero segments"
            else:
                beats = normalize_segments(segments)
                beat_blocks.append(beats)
                label_blocks.append(np.full(n_beats, eval_id, dtype=np.int64))
                record_blocks.append(np.full(n_beats, record_id, dtype=np.int64))
                status = "ok"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:500]
        report.append(
            {
                "record_id": record_id,
                "gan_class_id": gan_id,
                "eval_class_id": eval_id,
                "class_name": class_name,
                "lead_name": LEAD_NAME,
                "status": status,
                "n_beats": n_beats,
                "fail_reason": reason,
            }
        )

    if not beat_blocks:
        raise RuntimeError("No beats were extracted")
    return (
        np.concatenate(beat_blocks),
        np.concatenate(label_blocks),
        np.concatenate(record_blocks),
        report,
    )


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    started = time.time()
    input_path = args.input.resolve()
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else infer_epoch_dir(input_path) / "GAN_eval_cache"
    )
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "wavegan_beat_pool.npz"
    meta_path = out_dir / "wavegan_pool_meta.json"
    report_path = out_dir / "wavegan_extraction_report.csv"
    existing = [p for p in (pool_path, meta_path, report_path) if p.exists()]
    if existing and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    source = load_and_validate_source(input_path)
    feature_dim = validate_real_svm(args.real_svm)
    preprocessor = load_preprocessor(args.preprocess_root)
    X, y, record_id, report = process_records(source, preprocessor)
    if X.shape[1] != feature_dim or not np.isfinite(X).all():
        raise AssertionError("Extracted beat matrix failed validation")

    np.savez(
        pool_path,
        X=X.astype(np.float32, copy=False),
        y=y.astype(np.int64, copy=False),
        record_id=record_id.astype(np.int64, copy=False),
    )
    write_report(report_path, report)
    beat_counts = {
        name: int((y == class_id).sum())
        for class_id, name in enumerate(EVAL_CLASS_NAMES)
    }
    record_counts_ok = Counter(
        row["class_name"] for row in report if row["status"] == "ok"
    )
    meta = {
        "source_npz": str(input_path),
        "source_sha256": sha256(input_path),
        "source_checkpoint": source["checkpoint"],
        "source_generation_seed": source["seed"],
        "source_shape": list(source["signals"].shape),
        "source_class_order": list(GAN_CLASS_NAMES),
        "eval_class_order": list(EVAL_CLASS_NAMES),
        "class_mapping": {
            name: {
                "gan_id": GAN_CLASS_NAMES.index(name),
                "eval_id": EVAL_CLASS_NAMES.index(name),
            }
            for name in EVAL_CLASS_NAMES
        },
        "lead_name": LEAD_NAME,
        "lead_index": source["lead_names"].index(LEAD_NAME),
        "source_sampling_rate_hz": SOURCE_FS,
        "pipeline_sampling_rate_hz": PIPELINE_FS,
        "target_sampling_rate_hz": TARGET_FS,
        "beat_window_ms": {"before_r": ONSET_MS, "after_r": OFFSET_MS},
        "feature_dim": feature_dim,
        "normalization": {
            "mean": TRAIN_GLOBAL_MEAN,
            "std": TRAIN_GLOBAL_STD,
            "source": "PTB-XL training-set fixed statistics",
        },
        "records_total": len(report),
        "records_ok_by_class": dict(record_counts_ok),
        "beats_by_eval_class": beat_counts,
        "elapsed_seconds": time.time() - started,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Beat counts:", beat_counts)
    print(f"Wrote {pool_path}, {meta_path}, and {report_path}")


if __name__ == "__main__":
    run(parse_args())
