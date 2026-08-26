"""
Direct evidence that conditional-flow samples preserve the tcVAE axis-to-morphology semantics.

Evidence layers
---------------
L1: class-conditional MIG / SAP / R2 on real posterior pairs and generated pairs.
L2: mean within-class absolute latent correlation.

The script reuses the model, dataset, MIG, and R2 implementations in this repository.
It never trains or modifies a checkpoint.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader


EPS = 1e-8


@dataclass
class ProjectAPI:
    load_model_from_run: Callable
    load_datasets: Callable
    ConditionalFlow: type
    MIGAnalyzer: type
    R2Analyzer: type


@dataclass
class PairBatch:
    z: np.ndarray
    morph: np.ndarray
    attempted: int
    valid: int

    @property
    def success_rate(self) -> float:
        return float(self.valid / self.attempted) if self.attempted else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.yaml"),
        help="YAML configuration path.",
    )
    return parser.parse_args()


def load_config(path: Path) -> Dict[str, Any]:
    path = path.resolve()
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    config_dir = path.parent
    for key in ("project_root", "tcvae_run_dir", "flow_checkpoint", "output_dir"):
        value = cfg.get(key)
        if value is not None and not _is_placeholder(value):
            candidate = Path(value)
            cfg[key] = str(candidate if candidate.is_absolute() else (config_dir / candidate).resolve())
    cfg["dataset_paths"] = [
        str(Path(value) if Path(value).is_absolute() else (config_dir / value).resolve())
        if not _is_placeholder(value)
        else value
        for value in cfg.get("dataset_paths", [])
    ]
    cfg["_config_path"] = str(path)
    return cfg


def _is_placeholder(value: Any) -> bool:
    return value is None or str(value).startswith("PLEASE_SET_")


def validate_config(cfg: Mapping[str, Any]) -> None:
    required_paths = {
        "project_root": cfg.get("project_root"),
        "tcvae_run_dir": cfg.get("tcvae_run_dir"),
        "flow_checkpoint": cfg.get("flow_checkpoint"),
    }
    for name, value in required_paths.items():
        if _is_placeholder(value):
            raise ValueError(f"Set {name} in {cfg['_config_path']} before running.")
        if not Path(value).exists():
            raise FileNotFoundError(f"{name} does not exist: {value}")

    dataset_paths = cfg.get("dataset_paths") or []
    if not dataset_paths or any(_is_placeholder(path) for path in dataset_paths):
        raise ValueError(f"Set dataset_paths in {cfg['_config_path']} before running.")
    missing = [str(path) for path in dataset_paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Dataset path(s) do not exist: {missing}")

    classes = [int(value) for value in cfg.get("classes", [])]
    label_dim = int(cfg["label_dim"])
    if not classes:
        raise ValueError("classes must contain at least one label index.")
    if min(classes) < 0 or max(classes) >= label_dim:
        raise ValueError(f"classes={classes} are incompatible with label_dim={label_dim}.")

    names = cfg["morphology"]["names"]
    if names != ["R_height", "T_height"] and not cfg["morphology"].get("callable"):
        raise ValueError(
            "The built-in extractor returns exactly [R_height, T_height]. "
            "Provide morphology.callable for another feature set."
        )


def load_project_api(project_root: Path) -> ProjectAPI:
    root = str(project_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)

    from model.flow_module import ConditionalFlow
    from data.dataset import load_datasets
    from eval.R2 import R2Analyzer
    from eval.mig import MIGAnalyzer
    from utils.tools import load_model_from_run

    return ProjectAPI(
        load_model_from_run=load_model_from_run,
        load_datasets=load_datasets,
        ConditionalFlow=ConditionalFlow,
        MIGAnalyzer=MIGAnalyzer,
        R2Analyzer=R2Analyzer,
    )


def set_seed(seed: int) -> None:
    """G3: call immediately before each stochastic sampling operation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def choose_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA was requested but is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _unwrap_state_dict(state: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(state, Mapping):
        raise TypeError("Flow checkpoint must contain a state-dict mapping.")
    for key in ("flow_state_dict", "state_dict", "model_state_dict"):
        if key in state and isinstance(state[key], Mapping):
            state = state[key]
            break
    cleaned = {}
    for key, value in state.items():
        new_key = key[7:] if key.startswith("module.") else key
        if new_key.startswith("flow."):
            new_key = new_key[5:]
        cleaned[new_key] = value
    return cleaned


def load_flow(
    api: ProjectAPI,
    cfg: Mapping[str, Any],
    device: torch.device,
    model_latent_dim: int,
) -> torch.nn.Module:
    configured_latent = int(cfg["latent_dim"])
    if configured_latent != int(model_latent_dim):
        raise ValueError(
            f"latent_dim mismatch: config={configured_latent}, tcVAE={model_latent_dim}."
        )
    flow_cfg = cfg["flow"]
    flow = api.ConditionalFlow(
        latent_dim=configured_latent,
        label_dim=int(cfg["label_dim"]),
        n_coupling=int(flow_cfg["n_coupling"]),
        hidden=int(flow_cfg["hidden"]),
    ).to(device)
    raw = torch.load(cfg["flow_checkpoint"], map_location=device)
    state = _unwrap_state_dict(raw)

    checkpoint_layers = sorted(
        {
            int(key.split(".")[1])
            for key in state
            if key.startswith("couplings.") and key.split(".")[1].isdigit()
        }
    )
    expected_layers = int(flow_cfg["n_coupling"])
    if checkpoint_layers and len(checkpoint_layers) != expected_layers:
        raise ValueError(
            f"Flow checkpoint has {len(checkpoint_layers)} coupling blocks, "
            f"but config requests {expected_layers}."
        )

    incompatible = flow.load_state_dict(state, strict=bool(flow_cfg.get("strict_load", True)))
    if incompatible.missing_keys or incompatible.unexpected_keys:
        warnings.warn(
            f"Non-strict flow load: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    flow.eval()
    return flow


def as_signal_matrix(signals: Any) -> np.ndarray:
    if torch.is_tensor(signals):
        array = signals.detach().cpu().numpy()
    else:
        array = np.asarray(signals)
    if array.ndim == 1:
        array = array[None, :]
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim == 3 and array.shape[1] == 1:
        array = array[:, 0, :]
    if array.ndim != 2:
        raise ValueError(f"Expected signals shaped [N,L], [N,L,1], or [N,1,L], got {array.shape}.")
    return np.asarray(array, dtype=np.float64)


def _moving_average(signal: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    if width == 1:
        return signal.copy()
    if width % 2 == 0:
        width += 1
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(signal, kernel, mode="same")


class WindowMorphologyExtractor:
    """Deterministic morphology for R-aligned single-beat signals."""

    def __init__(self, cfg: Mapping[str, Any]):
        self.cfg = dict(cfg)
        self.fs = float(cfg["sampling_rate_hz"])

    def _extract_one(self, signal: np.ndarray) -> Optional[np.ndarray]:
        # A 鐗?R 瀵归綈鍗曟媿鐨勪笁涓箙鍊肩壒寰?[R_height, T_height, P_height]
        # 鍧愭爣閿氬畾:閲嶉噰鏍峰悗鍗曟媿闀垮害 250 鐐?R 宄板浐瀹氬湪绱㈠紩 R_idx=100(R 鍓?400ms + R 鍚?600ms,鍏?1s)銆?
        # 鍏ㄩ儴鍙湪鍥哄畾绐楀唴鍙栨瀬鍊煎箙鍊?涓嶄緷璧?onset/offset,鍗曟媿鍙潬銆?
        if signal.size < 20 or not np.isfinite(signal).all():
            return None

        n = signal.size
        # 鍩虹嚎:鐢ㄤ俊鍙烽灏惧悇 10% 鐨勪腑浣嶆暟(鍗曟媿涓ょ鐩稿骞抽潤)
        edge = max(3, int(round(0.10 * n)))
        quiet = np.concatenate([signal[:edge], signal[-edge:]])
        baseline = float(np.median(quiet))
        centered = signal - baseline

        # 杞诲害骞虫粦(smooth_ms 鎹㈢畻鍒伴噰鏍风偣)
        smooth_width = max(1, int(round(float(self.cfg["smooth_ms"]) * self.fs / 1000.0)))
        smooth = _moving_average(centered, smooth_width)

        # 鑻ヤ俊鍙烽暱搴︿笉鏄?250,鍒欐寜姣斾緥缂╂斁鍚勭獥鍙?淇濊瘉涓嶅悓 final_length 涔熻兘鐢?
        scale = n / 250.0

        def _window(lo, hi):
            lo = max(0, int(round(lo * scale)))
            hi = min(n, int(round(hi * scale)))
            return lo, hi

        # ---- R_height: R 宄板浐瀹?绐?[95,105] 鍐呭彇缁濆鍊兼渶澶х偣鐨勫箙鍊?----
        r_lo, r_hi = _window(95, 105)
        if r_hi - r_lo < 2:
            return None
        r_index = r_lo + int(np.argmax(np.abs(smooth[r_lo:r_hi])))
        r_height = float(smooth[r_index])

        # 淇″櫔姣旈椄闂?R 宄板お寮卞垽涓烘彁鍙栧け璐?娌跨敤鍘?min_r_snr)
        noise_mad = float(np.median(np.abs(quiet - np.median(quiet))))
        noise_sigma = max(1.4826 * noise_mad, EPS)
        if abs(r_height) / noise_sigma < float(self.cfg["min_r_snr"]):
            return None

        # ---- T_height: R 鍚庣獥 [150,200](R 鍚?200~400ms)鍙栫粷瀵瑰€兼渶澶х偣骞呭€?----
        t_lo, t_hi = _window(150, 200)
        if t_hi - t_lo < 3:
            return None
        t_index = t_lo + int(np.argmax(np.abs(smooth[t_lo:t_hi])))
        t_height = float(smooth[t_index])

        # # ---- P_height: R 鍓嶇獥 [50,90](R 鍓?200~40ms)鍙栫粷瀵瑰€兼渶澶х偣骞呭€?----
        # p_lo, p_hi = _window(50, 90)
        # if p_hi - p_lo < 3:
        #     return None
        # p_index = p_lo + int(np.argmax(np.abs(smooth[p_lo:p_hi])))
        # p_height = float(smooth[p_index])

        # values = np.array([r_height, t_height, p_height], dtype=np.float64)

        values = np.array([r_height, t_height], dtype=np.float64)
        return values if np.isfinite(values).all() else None

    def __call__(self, signals: Any) -> Tuple[np.ndarray, np.ndarray]:
        matrix = as_signal_matrix(signals)
        rows: List[np.ndarray] = []
        ok = np.zeros(matrix.shape[0], dtype=bool)
        for index, signal in enumerate(matrix):
            values = self._extract_one(signal)
            if values is not None:
                rows.append(values)
                ok[index] = True
        if rows:
            return np.stack(rows, axis=0), ok
        return np.empty((0, 2), dtype=np.float64), ok


def load_external_callable(spec: str) -> Callable:
    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    if not callable(function):
        raise TypeError(f"Configured morphology callable is not callable: {spec}")
    return function


def build_morphology_extractor(cfg: Mapping[str, Any]) -> Callable:
    spec = cfg.get("callable")
    if not spec:
        return WindowMorphologyExtractor(cfg)
    function = load_external_callable(str(spec))
    expected_k = len(cfg["names"])

    def extract(signals: Any) -> Tuple[np.ndarray, np.ndarray]:
        matrix = as_signal_matrix(signals)
        values, ok = function(matrix, dict(cfg))
        values = np.asarray(values, dtype=np.float64)
        ok = np.asarray(ok, dtype=bool)
        if ok.shape != (matrix.shape[0],):
            raise ValueError(f"External morphology mask must have shape {(matrix.shape[0],)}, got {ok.shape}.")
        if values.ndim != 2 or values.shape[1] != expected_k:
            raise ValueError(f"External morphology values must have K={expected_k}, got {values.shape}.")
        if values.shape[0] == matrix.shape[0]:
            values = values[ok]
        elif values.shape[0] != int(ok.sum()):
            raise ValueError("External morphology values must contain N rows or ok_mask.sum() rows.")
        finite = np.isfinite(values).all(axis=1)
        if not finite.all():
            valid_indices = np.flatnonzero(ok)
            ok[valid_indices[~finite]] = False
            values = values[finite]
        return values, ok

    return extract


def _append_valid(
    z_chunks: List[np.ndarray],
    morph_chunks: List[np.ndarray],
    z: torch.Tensor,
    morph: np.ndarray,
    ok: np.ndarray,
) -> int:
    if morph.shape[0] != int(ok.sum()):
        raise ValueError("Morphology rows and ok mask disagree.")
    if ok.any():
        z_chunks.append(z.detach().cpu().numpy()[ok])
        morph_chunks.append(morph)
    return int(ok.sum())


@torch.no_grad()
def collect_real_pairs(
    model: torch.nn.Module,
    dataset: Any,
    classes: Sequence[int],
    extractor: Callable,
    cfg: Mapping[str, Any],
    device: torch.device,
) -> Dict[int, PairBatch]:
    sampling_cfg = cfg["sampling"]
    target = int(sampling_cfg["n_per_class"])
    min_valid = int(cfg["metrics"]["min_valid_per_class"])
    base_seed = int(sampling_cfg["seed"])
    pure_only = sampling_cfg.get("pure_one_hot_only", True)
    loader = DataLoader(dataset, batch_size=int(sampling_cfg["batch_size"]), shuffle=False)

    # ---- Pass 1: 鏀堕泦姣忕被鐨勫叏閮ㄦ牱鏈?淇濇寔椤哄簭,鍥哄畾),鐢ㄤ簬闅忓悗鐨?seed 闅忔満鎶芥牱 ----
    x_pool: Dict[int, List[torch.Tensor]] = {c: [] for c in classes}
    model.eval()
    for batch in loader:
        x = batch[0]
        labels = batch[1]
        if labels is None or labels.numel() == 0:
            raise ValueError("Real dataset must be loaded with label_use='yes'.")
        pure = labels.sum(dim=1).eq(1) if pure_only else labels.sum(dim=1).gt(0)
        for class_id in classes:
            mask = pure & labels[:, class_id].eq(1)
            idx = mask.nonzero(as_tuple=False).reshape(-1)
            if idx.numel() > 0:
                x_pool[class_id].append(x[idx])

    # ---- Pass 2: 姣忕被鐢?seed 闅忔満鎶?target 涓?涓嶈冻鍒欏叏鐢?,鍐?encode + 鎻愬舰鎬?----
    result: Dict[int, PairBatch] = {}
    for class_id in classes:
        if not x_pool[class_id]:
            raise RuntimeError(f"Class {class_id}: no pure one-hot real samples found.")
        x_all = torch.cat(x_pool[class_id], dim=0)          # 璇ョ被鍏ㄩ儴鏍锋湰
        pool_n = int(x_all.shape[0])

        # G3: 鎶芥牱鍓嶇敤 (base_seed, class_id) 绔嬪嵆璁剧瀛?淇濊瘉闅?seed 鍙樹笖涓?gen 鍏辩敤 base_seed
        set_seed(base_seed + class_id * 100_003)
        if pool_n > target:
            # 闅忔満涓嶆斁鍥炴娊 target 涓?鏍锋湰瓒崇殑绫?鈫?涓嶅悓 seed 寰楀埌涓嶅悓瀛愰泦 鈫?鏈夋柟宸?
            perm = torch.randperm(pool_n)[:target]
            x_sel = x_all[perm]
        else:
            # 鏍锋湰涓嶈冻 target:鍏ㄧ敤(姝ょ被鏂瑰樊鍋忓皬鎴栦负 0,灞炴暟鎹噺绾︽潫,闈?bug)
            x_sel = x_all

        # 鍒嗘壒 encode + 鎻愬舰鎬?閬垮厤涓€娆℃€т笂鏄惧瓨
        z_chunks: List[np.ndarray] = []
        morph_chunks: List[np.ndarray] = []
        attempted = 0
        valid = 0
        bs = int(sampling_cfg["batch_size"])
        for s in range(0, int(x_sel.shape[0]), bs):
            x_class = x_sel[s:s + bs].to(device)
            attempted += int(x_class.shape[0])
            z_mu, _, _ = model.encode(x_class)
            morph, ok = extractor(x_class)
            valid += _append_valid(z_chunks, morph_chunks, z_mu, morph, ok)

        if valid < min_valid:
            raise RuntimeError(
                f"Class {class_id}: only {valid} valid real samples "
                f"(minimum={min_valid}, pool={pool_n})."
            )
        if valid < target:
            warnings.warn(
                f"Class {class_id}: requested {target} real samples, obtained {valid} "
                f"(pool={pool_n})."
            )
        z = np.concatenate(z_chunks, axis=0)[:target]
        morph = np.concatenate(morph_chunks, axis=0)[:target]
        result[class_id] = PairBatch(
            z=z, morph=morph, attempted=attempted, valid=int(z.shape[0]),
        )
    return result


@torch.no_grad()
def collect_generated_pairs(
    model: torch.nn.Module,
    flow: torch.nn.Module,
    classes: Sequence[int],
    extractor: Callable,
    cfg: Mapping[str, Any],
    device: torch.device,
) -> Dict[int, PairBatch]:
    sampling_cfg = cfg["sampling"]
    target = int(sampling_cfg["n_per_class"])
    batch_size = int(sampling_cfg["batch_size"])
    max_attempts = target * int(sampling_cfg["max_attempt_factor"])
    latent_dim = int(cfg["latent_dim"])
    label_dim = int(cfg["label_dim"])
    base_seed = int(sampling_cfg["seed"])
    min_valid = int(cfg["metrics"]["min_valid_per_class"])
    result: Dict[int, PairBatch] = {}

    model.eval()
    flow.eval()
    for class_id in classes:
        z_chunks: List[np.ndarray] = []
        morph_chunks: List[np.ndarray] = []
        attempted = 0
        valid = 0
        call_index = 0
        while valid < target and attempted < max_attempts:
            current = min(max(target - valid, batch_size), max_attempts - attempted)
            # G3: seed immediately before eps sampling; no other random call intervenes.
            set_seed(base_seed + class_id * 100_003 + call_index)
            eps = torch.randn(current, latent_dim, device=device)
            labels = torch.zeros(current, label_dim, device=device)
            labels[:, class_id] = 1.0
            z_flow = flow(eps, labels)
            attempted += current
            for start in range(0, current, batch_size):
                stop = min(start + batch_size, current)
                z_chunk = z_flow[start:stop]
                # The trained backbone is unconditional; labels enter only the flow.
                generated = model.decode(z_chunk)
                morph, ok = extractor(generated)
                valid += _append_valid(z_chunks, morph_chunks, z_chunk, morph, ok)
            call_index += 1

        if valid < min_valid:
            raise RuntimeError(
                f"Class {class_id}: only {valid} valid generated samples "
                f"(minimum={min_valid}, attempted={attempted})."
            )
        if valid < target:
            warnings.warn(
                f"Class {class_id}: requested {target} generated samples, obtained {valid}."
            )
        z = np.concatenate(z_chunks, axis=0)[:target]
        morph = np.concatenate(morph_chunks, axis=0)[:target]
        result[class_id] = PairBatch(z=z, morph=morph, attempted=attempted, valid=int(valid))
    return result


def fit_shared_bin_edges(morph_real: np.ndarray, n_bins: int) -> List[np.ndarray]:
    quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges: List[np.ndarray] = []
    for column in range(morph_real.shape[1]):
        unique_edges = np.unique(np.quantile(morph_real[:, column], quantiles))
        if unique_edges.size < 3:
            raise ValueError(f"Morphology column {column} has fewer than two effective bins.")
        edges.append(unique_edges)
    return edges


def discretize_with_edges(morph: np.ndarray, edges: Sequence[np.ndarray]) -> np.ndarray:
    columns = []
    for index, feature_edges in enumerate(edges):
        columns.append(np.digitize(morph[:, index], feature_edges[1:-1], right=False))
    return np.stack(columns, axis=1).astype(np.int64)


def sap_from_r2(r2_matrix: np.ndarray) -> Tuple[np.ndarray, float]:
    per_factor = []
    for column in range(r2_matrix.shape[1]):
        values = r2_matrix[:, column]
        values = values[np.isfinite(values)]
        per_factor.append(float(np.sort(values)[-1] - np.sort(values)[-2]) if values.size >= 2 else np.nan)
    array = np.asarray(per_factor, dtype=np.float64)
    return array, float(np.nanmean(array))


def compute_one_metric_set(
    api: ProjectAPI,
    z: np.ndarray,
    morph: np.ndarray,
    shared_edges: Sequence[np.ndarray],
    morph_names: Sequence[str],
    metrics_cfg: Mapping[str, Any],
    save_dir: Path,
) -> Dict[str, Any]:
    min_valid = min(int(metrics_cfg["min_valid_per_class"]), int(z.shape[0]))
    morph_disc = discretize_with_edges(morph, shared_edges)
    mig_analyzer = api.MIGAnalyzer(feature_names=list(morph_names), min_samples=min_valid)
    mig_per_factor, mig_score = mig_analyzer.compute_mig(
        z,
        morph_disc,
        n_bins=int(metrics_cfg["n_bins"]),
        feature_names=list(morph_names),
        y_mode_map={name: "discrete" for name in morph_names},
        discrete_max_classes=max(50, int(metrics_cfg["n_bins"]) + 2),
        fit_z_per_factor=True,
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    r2_analyzer = api.R2Analyzer(
        feature_names=list(morph_names),
        min_samples=min_valid,
        save_dir=str(save_dir),
    )
    r2_df = r2_analyzer.compute_R2(z, morph)
    r2_matrix = r2_df.to_numpy(dtype=np.float64)
    sap_per_factor, sap_score = sap_from_r2(r2_matrix)
    max_r2_per_factor = np.nanmax(r2_matrix, axis=0)
    return {
        "n": int(z.shape[0]),
        "MIG": float(mig_score),
        "MIG_per_factor": np.asarray(mig_per_factor, dtype=np.float64),
        "SAP": sap_score,
        "SAP_per_factor": sap_per_factor,
        "mean_factor_max_R2": float(np.nanmean(max_r2_per_factor)),
        "max_R2_per_factor": max_r2_per_factor,
        "R2_matrix": r2_matrix,
    }


def class_conditional_report(
    api: ProjectAPI,
    pairs: Mapping[int, PairBatch],
    shared_edges: Sequence[np.ndarray],
    morph_names: Sequence[str],
    metrics_cfg: Mapping[str, Any],
    save_dir: Path,
) -> Dict[str, Any]:
    per_class = {}
    for class_id, pair in pairs.items():
        per_class[class_id] = compute_one_metric_set(
            api,
            pair.z,
            pair.morph,
            shared_edges,
            morph_names,
            metrics_cfg,
            save_dir / f"class_{class_id}",
        )
    matrices = np.stack([per_class[c]["R2_matrix"] for c in per_class], axis=0)
    avg = {
        key: float(np.nanmean([per_class[c][key] for c in per_class]))
        for key in ("MIG", "SAP", "mean_factor_max_R2")
    }
    pooled = compute_one_metric_set(
        api,
        np.concatenate([pairs[c].z for c in pairs], axis=0),
        np.concatenate([pairs[c].morph for c in pairs], axis=0),
        shared_edges,
        morph_names,
        metrics_cfg,
        save_dir / "pooled",
    )
    return {
        "per_class": per_class,
        "average": avg,
        "mean_R2_matrix": np.nanmean(matrices, axis=0),
        "pooled": pooled,
    }


def plot_matrix_panels(
    matrices: Sequence[np.ndarray],
    titles: Sequence[str],
    xlabels: Sequence[str],
    ylabels: Sequence[str],
    path: Path,
    cmap: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.0 * len(matrices), 4.2), squeeze=False)
    for axis, matrix, title in zip(axes[0], matrices, titles):
        image = axis.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xticks(np.arange(len(xlabels)), labels=xlabels, rotation=35, ha="right")
        axis.set_yticks(np.arange(len(ylabels)), labels=ylabels)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_L1(
    api: ProjectAPI,
    real_pairs: Mapping[int, PairBatch],
    generated_pairs: Mapping[int, PairBatch],
    shared_edges: Sequence[np.ndarray],
    cfg: Mapping[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    morph_names = list(cfg["morphology"]["names"])
    metrics_cfg = cfg["metrics"]
    l1_dir = output_dir / "L1"
    real = class_conditional_report(
        api, real_pairs, shared_edges, morph_names, metrics_cfg, l1_dir / "real"
    )
    generated = class_conditional_report(
        api, generated_pairs, shared_edges, morph_names, metrics_cfg, l1_dir / "generated"
    )

    per_class_rows = []
    for source, report in (("real", real), ("generated", generated)):
        for class_id, metrics in report["per_class"].items():
            per_class_rows.append(
                {
                    "source": source,
                    "class": class_id,
                    "n": metrics["n"],
                    "MIG": metrics["MIG"],
                    "SAP": metrics["SAP"],
                    "mean_factor_max_R2": metrics["mean_factor_max_R2"],
                }
            )
    pd.DataFrame(per_class_rows).to_csv(l1_dir / "metrics_by_class.csv", index=False)

    summary_rows = []
    for metric in ("MIG", "SAP", "mean_factor_max_R2"):
        real_value = real["average"][metric]
        generated_value = generated["average"][metric]
        summary_rows.append(
            {
                "metric": metric,
                "real_class_conditional": real_value,
                "generated_class_conditional": generated_value,
                "generated_minus_real": generated_value - real_value,
                "retention_ratio": generated_value / (real_value + EPS),
                "real_pooled": real["pooled"][metric],
                "generated_pooled": generated["pooled"][metric],
                "real_pooled_minus_class_conditional": real["pooled"][metric] - real_value,
                "generated_pooled_minus_class_conditional": generated["pooled"][metric] - generated_value,
            }
        )
    pd.DataFrame(summary_rows).to_csv(l1_dir / "summary.csv", index=False)

    latent_labels = [f"z{i}" for i in range(real["mean_R2_matrix"].shape[0])]
    pd.DataFrame(real["mean_R2_matrix"], index=latent_labels, columns=morph_names).to_csv(
        l1_dir / "R2_real_class_mean.csv"
    )
    pd.DataFrame(generated["mean_R2_matrix"], index=latent_labels, columns=morph_names).to_csv(
        l1_dir / "R2_generated_class_mean.csv"
    )
    difference = generated["mean_R2_matrix"] - real["mean_R2_matrix"]
    max_abs = max(float(np.nanmax(np.abs(difference))), EPS)
    plot_matrix_panels(
        [real["mean_R2_matrix"], generated["mean_R2_matrix"]],
        ["Real posterior: class-mean R2", "Flow generated: class-mean R2"],
        morph_names,
        latent_labels,
        l1_dir / "R2_real_vs_generated.png",
        cmap="viridis",
        vmin=0.0,
        vmax=max(
            float(np.nanmax(real["mean_R2_matrix"])),
            float(np.nanmax(generated["mean_R2_matrix"])),
            EPS,
        ),
    )
    plot_matrix_panels(
        [difference],
        ["Generated - real R2"],
        morph_names,
        latent_labels,
        l1_dir / "R2_difference.png",
        cmap="coolwarm",
        vmin=-max_abs,
        vmax=max_abs,
    )
    return {"real": real, "generated": generated}


def _safe_abs_corr(z: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(np.corrcoef(z, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def within_class_corr(pairs: Mapping[int, PairBatch]) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    per_class = {class_id: _safe_abs_corr(pair.z) for class_id, pair in pairs.items()}
    return np.mean(np.stack(list(per_class.values()), axis=0), axis=0), per_class


def off_diagonal_mean(matrix: np.ndarray) -> float:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return float(np.mean(matrix[mask]))


def run_L2(
    real_pairs: Mapping[int, PairBatch],
    generated_pairs: Mapping[int, PairBatch],
    output_dir: Path,
) -> Dict[str, Any]:
    l2_dir = output_dir / "L2"
    l2_dir.mkdir(parents=True, exist_ok=True)
    real, real_per_class = within_class_corr(real_pairs)
    generated, generated_per_class = within_class_corr(generated_pairs)
    delta = generated - real
    latent_labels = [f"z{i}" for i in range(real.shape[0])]
    for name, matrix in (("real", real), ("generated", generated), ("delta", delta)):
        pd.DataFrame(matrix, index=latent_labels, columns=latent_labels).to_csv(
            l2_dir / f"within_class_abs_corr_{name}.csv"
        )
        np.save(l2_dir / f"within_class_abs_corr_{name}.npy", matrix)

    plot_matrix_panels(
        [real, generated],
        ["Real posterior |corr|", "Flow generated |corr|"],
        latent_labels,
        latent_labels,
        l2_dir / "within_class_corr_real_vs_generated.png",
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    max_abs = max(float(np.max(np.abs(delta))), EPS)
    plot_matrix_panels(
        [delta],
        ["Generated - real |corr|"],
        latent_labels,
        latent_labels,
        l2_dir / "within_class_corr_delta.png",
        cmap="coolwarm",
        vmin=-max_abs,
        vmax=max_abs,
    )
    summary = {
        "real_off_diagonal_mean": off_diagonal_mean(real),
        "generated_off_diagonal_mean": off_diagonal_mean(generated),
        "generated_minus_real_off_diagonal_mean": off_diagonal_mean(generated)
        - off_diagonal_mean(real),
        "frobenius_delta": float(np.linalg.norm(delta, ord="fro")),
    }
    pd.DataFrame([summary]).to_csv(l2_dir / "summary.csv", index=False)
    return {
        "real": real,
        "generated": generated,
        "delta": delta,
        "real_per_class": real_per_class,
        "generated_per_class": generated_per_class,
        "summary": summary,
    }


def morphology_sanity_report(
    real_pairs: Mapping[int, PairBatch],
    generated_pairs: Mapping[int, PairBatch],
    morph_names: Sequence[str],
    output_dir: Path,
) -> List[Dict[str, Any]]:
    rows = []
    class_ids: Iterable[Any] = list(real_pairs.keys()) + ["pooled"]
    for class_id in class_ids:
        if class_id == "pooled":
            real_morph = np.concatenate([pair.morph for pair in real_pairs.values()], axis=0)
            gen_morph = np.concatenate([pair.morph for pair in generated_pairs.values()], axis=0)
            real_attempted = sum(pair.attempted for pair in real_pairs.values())
            gen_attempted = sum(pair.attempted for pair in generated_pairs.values())
            real_n = sum(pair.z.shape[0] for pair in real_pairs.values())
            gen_n = sum(pair.z.shape[0] for pair in generated_pairs.values())
            real_valid = sum(pair.valid for pair in real_pairs.values())
            gen_valid = sum(pair.valid for pair in generated_pairs.values())
        else:
            real_pair = real_pairs[int(class_id)]
            gen_pair = generated_pairs[int(class_id)]
            real_morph, gen_morph = real_pair.morph, gen_pair.morph
            real_attempted, gen_attempted = real_pair.attempted, gen_pair.attempted
            real_n, gen_n = real_pair.z.shape[0], gen_pair.z.shape[0]
            real_valid, gen_valid = real_pair.valid, gen_pair.valid

        for index, name in enumerate(morph_names):
            real_std = float(np.std(real_morph[:, index]))
            gen_std = float(np.std(gen_morph[:, index]))
            rows.append(
                {
                    "class": class_id,
                    "morphology": name,
                    "real_n": real_n,
                    "generated_n": gen_n,
                    "real_attempted": real_attempted,
                    "generated_attempted": gen_attempted,
                    "real_success_rate": real_valid / max(real_attempted, 1),
                    "generated_success_rate": gen_valid / max(gen_attempted, 1),
                    "real_std": real_std,
                    "generated_std": gen_std,
                    "std_ratio_generated_over_real": gen_std / (real_std + EPS),
                    "real_range": float(np.ptp(real_morph[:, index])),
                    "generated_range": float(np.ptp(gen_morph[:, index])),
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "morphology_sanity.csv", index=False)
    return rows


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, PairBatch):
        return {
            "n": int(value.z.shape[0]),
            "attempted": value.attempted,
            "valid": value.valid,
            "success_rate": value.success_rate,
        }
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def main() -> Dict[str, Any]:
    args = parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    set_seed(int(cfg["sampling"]["seed"]))
    device = choose_device(str(cfg["sampling"]["device"]))
    api = load_project_api(Path(cfg["project_root"]))

    print(f"Device: {device}")
    print("Loading frozen tcVAE backbone ...")
    model, global_norm, model_cfg = api.load_model_from_run(cfg["tcvae_run_dir"], device=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    print("Loading conditional flow ...")
    flow = load_flow(api, cfg, device, int(model.latent_dim))
    for parameter in flow.parameters():
        parameter.requires_grad_(False)

    print("Loading evaluation dataset ...")
    dataset, _ = api.load_datasets(
        cfg["dataset_paths"],
        use=str(cfg.get("dataset_use", "eval")),
        split_frac=float(cfg.get("split_frac", 0.8)),
        label_use="yes",
        transform=global_norm,
    )
    classes = [int(value) for value in cfg["classes"]]
    extractor = build_morphology_extractor(cfg["morphology"])

    print("Collecting real posterior pairs ...")
    real_pairs = collect_real_pairs(model, dataset, classes, extractor, cfg, device)
    print("Collecting flow-generated pairs ...")
    generated_pairs = collect_generated_pairs(model, flow, classes, extractor, cfg, device)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, handle, allow_unicode=True, sort_keys=False)

    morph_names = list(cfg["morphology"]["names"])
    sanity = morphology_sanity_report(real_pairs, generated_pairs, morph_names, output_dir)
    pooled_real_morph = np.concatenate([pair.morph for pair in real_pairs.values()], axis=0)
    shared_edges = fit_shared_bin_edges(pooled_real_morph, int(cfg["metrics"]["n_bins"]))
    pd.DataFrame(
        [
            {"morphology": name, "effective_bins": len(edges) - 1, "edges": json.dumps(edges.tolist())}
            for name, edges in zip(morph_names, shared_edges)
        ]
    ).to_csv(output_dir / "shared_real_fitted_bin_edges.csv", index=False)

    results: Dict[str, Any] = {
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "model_config": model_cfg,
        "real_pairs": real_pairs,
        "generated_pairs": generated_pairs,
        "sanity": sanity,
        "shared_bin_edges": shared_edges,
    }
    l1 = None
    if cfg["metrics"].get("run_L1", True):
        print("Running L1: class-conditional MIG / SAP / R2 ...")
        l1 = run_L1(api, real_pairs, generated_pairs, shared_edges, cfg, output_dir)
        results["L1"] = l1
    if cfg["metrics"].get("run_L2", True):
        print("Running L2: within-class latent correlation ...")
        results["L2"] = run_L2(real_pairs, generated_pairs, output_dir)
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(results), handle, ensure_ascii=False, indent=2)
    print(f"Done. Results saved to: {output_dir}")
    return results


if __name__ == "__main__":
    main()
