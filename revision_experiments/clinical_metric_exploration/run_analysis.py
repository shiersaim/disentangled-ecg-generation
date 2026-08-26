"""R3-C1: associate record-level tcVAE latents with an external ST metric.

This is a post-hoc, held-out-fold analysis. It never trains or modifies the model.
Beat-level posterior means are aggregated within each PTB-XL record, then joined
to a separately measured PTB-XL+ feature by ecg_id.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from scipy import stats


RECORD_RE = re.compile(r"^ecg_(\d+)_segments\.pt$")


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    mean: float
    std: float
    latent_dim: int
    checkpoint: Path
    model_config: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--stage",
        choices=("all", "validate", "infer", "stats"),
        default="all",
        help="Run the full pipeline or one stage only.",
    )
    parser.add_argument("--max-records", type=int, default=None, help="Smoke-test limit; never use for final results.")
    parser.add_argument("--force", action="store_true", help="Recompute cached record-level latents.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def configured_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """Resolve relative paths against the directory containing this analysis."""
    analysis_dir = Path(__file__).resolve().parent
    paths: dict[str, Path] = {}
    for key, value in cfg["paths"].items():
        path = Path(value)
        paths[key] = path if path.is_absolute() else (analysis_dir / path).resolve()
    return paths


def choose_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def set_seed(seed: int, include_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)

    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def import_class(dotted_name: str) -> type:
    module_name, class_name = dotted_name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def load_model(cfg: dict[str, Any], device: Any) -> ModelBundle:
    import torch

    paths = configured_paths(cfg)
    source_root = paths["source_root"].resolve()
    model_dir = paths["model_dir"].resolve()
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    config_path = model_dir / "config.yaml"
    checkpoint = model_dir / "model_best.pt"
    if not config_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Missing config.yaml or model_best.pt in {model_dir}")

    model_cfg = load_yaml(config_path)
    from model.tcVAE import TCVAE  # imported only after source_root is on sys.path

    encoder_name = model_cfg.get("encoder_class", model_cfg.get("encoder"))
    decoder_name = model_cfg.get("decoder_class", model_cfg.get("decoder"))
    mlp_name = model_cfg.get("mlp_class", model_cfg.get("mlp"))

    if not encoder_name or not decoder_name or not mlp_name:
        raise KeyError(
            "Model config must contain encoder/decoder/mlp class names. "
            f"Available keys: {sorted(model_cfg.keys())}"
        )

    encoder_cls = import_class(encoder_name)
    decoder_cls = import_class(decoder_name)
    mlp_cls = import_class(mlp_name)
    latent_dim = int(model_cfg["latent_dim"])
    if latent_dim != int(cfg["inference"]["expected_latent_dim"]):
        raise ValueError(f"Expected latent_dim={cfg['inference']['expected_latent_dim']}, got {latent_dim}")

    model = TCVAE(
        encoder=encoder_cls(latent_dim=latent_dim, label_dim=0, seq_len=250),
        decoder=decoder_cls(latent_dim=latent_dim, label_dim=int(model_cfg["label_dim"]), seq_len=250),
        mlp=mlp_cls(label_dim=int(model_cfg["label_dim"]), cond_dim=int(model_cfg["cond_dim"])),
        coefficients=model_cfg["coefficients"],
        loss_mode=model_cfg["loss_mode"],
    ).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    norm = model_cfg.get("global_zscore_", model_cfg.get("global_zscore"))
    if not norm or "mean" not in norm or "std" not in norm:
        raise KeyError("Model config does not contain global_zscore_ or global_zscore.")
    mean, std = float(norm["mean"]), float(norm["std"])
    if not math.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid global z-score std: {std}")
    return ModelBundle(model, mean, std, latent_dim, checkpoint, model_cfg)


def enumerate_record_files(segments_dir: Path) -> list[tuple[int, Path]]:
    records: list[tuple[int, Path]] = []
    for path in segments_dir.glob("ecg_*_segments.pt"):
        match = RECORD_RE.match(path.name)
        if match:
            records.append((int(match.group(1)), path))
    records.sort(key=lambda item: item[0])
    ids = [item[0] for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ecg_id values found among segment filenames.")
    return records


def load_tensor(path: Path) -> Any:
    import torch

    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0 compatibility
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected a tensor in {path}, got {type(value).__name__}")
    if value.ndim == 2:
        value = value.unsqueeze(-1)
    if value.ndim != 3 or value.shape[-1] != 1:
        raise ValueError(f"Expected [beats, length, 1] in {path}, got {tuple(value.shape)}")
    return value.float()


def infer_one_record(
    bundle: ModelBundle,
    segment_path: Path,
    device: Any,
    batch_size: int,
) -> tuple[np.ndarray, int]:
    import torch

    beats = load_tensor(segment_path)
    if len(beats) == 0:
        raise ValueError(f"No beats in {segment_path}")

    mu_parts = []

    with torch.inference_mode():
        for start in range(0, len(beats), batch_size):
            x = beats[start : start + batch_size].to(device)
            x = (x - bundle.mean) / bundle.std
            mu, _, _ = bundle.model.get_latent(x)
            mu_parts.append(mu.detach().cpu())

    mu_all = torch.cat(mu_parts, dim=0).numpy()
    return np.median(mu_all, axis=0), int(len(beats))


def infer_record_latents(
    cfg: dict[str, Any],
    output_csv: Path,
    max_records: int | None,
) -> dict[str, Any]:
    paths = configured_paths(cfg)
    device = choose_device(str(cfg["inference"]["device"]))
    bundle = load_model(cfg, device)
    records = enumerate_record_files(paths["segments_dir"])
    if max_records is not None:
        records = records[:max_records]
    if not records:
        raise FileNotFoundError(f"No ecg_*_segments.pt files in {paths['segments_dir']}")

    rows: list[dict[str, Any]] = []
    batch_size = int(cfg["inference"]["batch_size"])
    for position, (ecg_id, segment_path) in enumerate(records, start=1):
        latent, n_beats = infer_one_record(bundle, segment_path, device, batch_size)
        row = {"ecg_id": ecg_id, "n_beats": n_beats}
        row.update({f"z{idx}": float(value) for idx, value in enumerate(latent)})
        rows.append(row)
        if position == 1 or position % 200 == 0 or position == len(records):
            print(f"[infer] {position}/{len(records)} records")

    frame = pd.DataFrame(rows).sort_values("ecg_id")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    return {
        "device": str(device),
        "records_inferred": int(len(frame)),
        "beats_inferred": int(frame["n_beats"].sum()),
        "latent_dim": bundle.latent_dim,
        "checkpoint": str(bundle.checkpoint),
        "checkpoint_sha256": file_sha256(bundle.checkpoint),
        "normalization_mean": bundle.mean,
        "normalization_std": bundle.std,
    }


def read_feature_table(cfg: dict[str, Any]) -> pd.DataFrame:
    paths = configured_paths(cfg)
    feature_cfg = cfg["feature"]
    feature_csv = paths["feature_csv"]
    if not feature_csv.is_file():
        partial = feature_csv.with_suffix(feature_csv.suffix + ".crdownload")
        hint = f" Download still appears active: {partial}" if partial.exists() else ""
        raise FileNotFoundError(f"Feature CSV not found: {feature_csv}.{hint}")

    header = pd.read_csv(feature_csv, nrows=0).columns.tolist()
    required = ["ecg_id", str(feature_cfg["column"])]
    optional = [str(feature_cfg.get(key, "")) for key in ("iqr_column", "count_column")]
    missing = [column for column in required if column not in header]
    if missing:
        st_candidates = [column for column in header if "ST_" in column and column.endswith("_I")]
        raise KeyError(f"Missing required feature columns {missing}; lead-I ST candidates: {st_candidates}")
    usecols = required + [column for column in optional if column and column in header]
    frame = pd.read_csv(feature_csv, usecols=usecols)
    if frame["ecg_id"].duplicated().any():
        raise ValueError("Feature table contains duplicate ecg_id values.")
    return frame


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    if not metadata_csv.is_file():
        raise FileNotFoundError(metadata_csv)
    frame = pd.read_csv(metadata_csv, usecols=lambda column: column in {"ecg_id", "patient_id", "label", "segment_counter"})
    if frame["ecg_id"].duplicated().any():
        raise ValueError("segments_metadata.csv contains duplicate ecg_id values.")
    return frame


def spearman_ci(x: np.ndarray, y: np.ndarray, iterations: int, confidence: float, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        sample = rng.integers(0, n, size=n)
        estimates[index] = stats.spearmanr(x[sample], y[sample]).statistic
    alpha = 1.0 - confidence
    return tuple(np.nanquantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0]))


def benjamini_hochberg(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def compute_correlations(cfg: dict[str, Any], matched: pd.DataFrame) -> pd.DataFrame:
    feature_column = str(cfg["feature"]["column"])
    latent_columns = sorted(
        (column for column in matched.columns if re.fullmatch(r"z\d+", column)),
        key=lambda value: int(value[1:]),
    )
    stat_cfg = cfg["statistics"]
    rows: list[dict[str, Any]] = []
    for index, latent in enumerate(latent_columns):
        pair = matched[[latent, feature_column]].dropna()
        result = stats.spearmanr(pair[latent], pair[feature_column])
        ci_low, ci_high = spearman_ci(
            pair[latent].to_numpy(),
            pair[feature_column].to_numpy(),
            int(stat_cfg["bootstrap_iterations"]),
            float(stat_cfg["confidence_level"]),
            int(cfg["project"]["seed"]) + index,
        )
        rows.append(
            {
                "latent": latent,
                "n": int(len(pair)),
                "spearman_rho": float(result.statistic),
                "p_value": float(result.pvalue),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
            }
        )
    output = pd.DataFrame(rows)
    output["p_fdr_bh"] = benjamini_hochberg(output["p_value"])
    output["significant_fdr"] = output["p_fdr_bh"] < float(stat_cfg["fdr_alpha"])
    output["abs_rho"] = output["spearman_rho"].abs()
    return output.sort_values("abs_rho", ascending=False).reset_index(drop=True)


def plot_correlations(correlations: pd.DataFrame, feature_label: str, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    ordered = correlations.sort_values("latent")
    colors = ["#2563eb" if value >= 0 else "#dc2626" for value in ordered["spearman_rho"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.bar(ordered["latent"], ordered["spearman_rho"], color=colors, alpha=0.88)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel(f"Spearman rho with {feature_label}")
    ax.set_xlabel("Latent dimension")
    ax.set_title("Record-level latent association with the external ST metric")
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_top_association(cfg: dict[str, Any], matched: pd.DataFrame, correlations: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    feature_column = str(cfg["feature"]["column"])
    latent = str(correlations.iloc[0]["latent"])
    pair = matched[[latent, feature_column]].dropna().copy()
    bins = min(int(cfg["statistics"]["plot_bins"]), max(2, pair[latent].nunique()))
    pair["bin"] = pd.qcut(pair[latent], q=bins, duplicates="drop")
    summary = pair.groupby("bin", observed=True).agg(
        latent_median=(latent, "median"),
        st_median=(feature_column, "median"),
        st_q1=(feature_column, lambda x: x.quantile(0.25)),
        st_q3=(feature_column, lambda x: x.quantile(0.75)),
        n=(feature_column, "size"),
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    ax.scatter(pair[latent], pair[feature_column], s=8, alpha=0.12, color="#64748b", rasterized=True)
    yerr = np.vstack((summary["st_median"] - summary["st_q1"], summary["st_q3"] - summary["st_median"]))
    ax.errorbar(
        summary["latent_median"], summary["st_median"], yerr=yerr,
        fmt="o-", color="#0f766e", linewidth=1.8, capsize=3,
        label="Quantile-bin median and IQR",
    )
    row = correlations.iloc[0]
    ax.set_title(f"Strongest association: {latent} (rho={row['spearman_rho']:.3f})")
    ax.set_xlabel(f"Record-level median posterior mean ({latent})")
    ax.set_ylabel(f"{feature_column} ({cfg['feature']['unit']})")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run_statistics(cfg: dict[str, Any], latents_csv: Path, output_dir: Path) -> dict[str, Any]:
    paths = configured_paths(cfg)
    feature_cfg = cfg["feature"]
    feature_column = str(feature_cfg["column"])
    latents = pd.read_csv(latents_csv)
    if latents["ecg_id"].duplicated().any():
        raise ValueError("Record-level latent table contains duplicate ecg_id values.")
    features = read_feature_table(cfg)
    metadata = load_metadata(paths["metadata_csv"])

    matched = latents.merge(features, on="ecg_id", how="left", validate="one_to_one")
    matched = matched.merge(metadata, on="ecg_id", how="left", validate="one_to_one")
    count_column = str(feature_cfg.get("count_column", ""))
    if count_column and count_column in matched.columns:
        minimum = int(feature_cfg.get("minimum_feature_count", 1))
        matched.loc[matched[count_column] < minimum, feature_column] = np.nan

    output_dir.mkdir(parents=True, exist_ok=True)
    matched.to_csv(output_dir / "matched_record_level_data.csv", index=False)
    correlations = compute_correlations(cfg, matched)
    correlations.to_csv(output_dir / "spearman_correlations.csv", index=False)
    plot_correlations(correlations, feature_column, output_dir / "latent_st_correlations.png")
    plot_top_association(cfg, matched, correlations, output_dir / "top_latent_st_association.png")

    matched_count = int(matched[feature_column].notna().sum())
    return {
        "latent_records": int(len(latents)),
        "feature_records_total": int(len(features)),
        "records_with_valid_primary_feature": matched_count,
        "records_missing_primary_feature": int(len(latents) - matched_count),
        "primary_feature": feature_column,
        "primary_feature_source": str(feature_cfg["source"]),
        "primary_feature_definition": str(feature_cfg["definition"]),
        "primary_feature_unit": str(feature_cfg["unit"]),
        "top_latent": str(correlations.iloc[0]["latent"]),
        "top_abs_spearman_rho": float(correlations.iloc[0]["abs_rho"]),
    }


def validate_inputs(cfg: dict[str, Any], require_complete_feature: bool) -> dict[str, Any]:
    paths = configured_paths(cfg)
    required_dirs = ("source_root", "model_dir", "segments_dir")
    for key in required_dirs:
        if not paths[key].is_dir():
            raise FileNotFoundError(f"Missing directory {key}: {paths[key]}")
    if not paths["metadata_csv"].is_file():
        raise FileNotFoundError(paths["metadata_csv"])
    if require_complete_feature:
        read_feature_table(cfg)

    records = enumerate_record_files(paths["segments_dir"])
    metadata = load_metadata(paths["metadata_csv"])
    file_ids = {record_id for record_id, _ in records}
    metadata_ids = set(metadata["ecg_id"].astype(int))
    return {
        "segment_files": len(records),
        "metadata_rows": int(len(metadata)),
        "unique_metadata_ids": int(metadata["ecg_id"].nunique()),
        "segment_ids_without_metadata": len(file_ids - metadata_ids),
        "metadata_ids_without_segments": len(metadata_ids - file_ids),
        "feature_csv_complete": paths["feature_csv"].is_file(),
    }


def write_manifest(output_dir: Path, cfg: dict[str, Any], payload: dict[str, Any]) -> None:
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": "Post-hoc exploratory association; not a validated diagnostic mapping.",
        "configuration": cfg,
        **payload,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(
        int(cfg["project"]["seed"]),
        include_torch=args.stage in {"all", "infer"},
    )
    paths = configured_paths(cfg)
    output_dir = paths["output_dir"]
    if args.max_records is not None:
        output_dir = output_dir / f"_smoke_max{args.max_records}"
    latents_csv = output_dir / "record_latents.csv"

    validation = validate_inputs(cfg, require_complete_feature=args.stage in {"all", "stats"})
    print("[validate]", json.dumps(validation, ensure_ascii=False))
    if args.stage == "validate":
        write_manifest(output_dir, cfg, {"validation": validation})
        return

    inference: dict[str, Any] = {}
    if args.stage in {"all", "infer"}:
        if latents_csv.exists() and not args.force and args.max_records is None:
            print(f"[infer] Reusing {latents_csv}; pass --force to recompute.")
        else:
            inference = infer_record_latents(cfg, latents_csv, args.max_records)
        if args.stage == "infer":
            write_manifest(output_dir, cfg, {"validation": validation, "inference": inference})
            return

    if not latents_csv.is_file():
        raise FileNotFoundError(f"Missing {latents_csv}; run --stage infer first.")
    analysis = run_statistics(cfg, latents_csv, output_dir)
    write_manifest(output_dir, cfg, {"validation": validation, "inference": inference, "analysis": analysis})
    print("[done]", json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
