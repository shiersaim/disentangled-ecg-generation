import numpy as np
import random
import torch
import os
import importlib
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from utils.globalZS import GlobalZScore
from model.tcVAE import TCVAE
from model.blocks import ConditionMLP

def set_seed(seed=42):
    """Set deterministic seeds for reproducibility across libraries."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _resolve_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def _get(cfg: dict, *keys, default=None):
    """Try multiple key paths in `cfg` and return the first found value.

    Supports nested dict access using dot-separated paths. Example:
    `_get(cfg, 'latent_dim', 'model_config.latent_dim')`.
    """
    for key_path in keys:
        parts = key_path.split('.')
        val = cfg
        try:
            for p in parts:
                val = val[p]
            return val
        except (KeyError, TypeError):
            continue
    return default

def load_model_from_run(run_dir: str, device=None):
    """Load a trained model and global z-score from a run directory.

    Args:
        run_dir: directory containing `config.yaml` and `model_best.pt`.
        device: torch device; if None, automatically select CUDA if available.

    Returns:
        model: TCVAE instance with loaded weights in eval mode
        global_norm: GlobalZScore instance
        cfg: dict parsed from the YAML config
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg_path  = os.path.join(run_dir, 'config.yaml')
    ckpt_path = os.path.join(run_dir, 'model_best.pt')

    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f'config.yaml not found in {run_dir}')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'model_best.pt not found in {run_dir}')

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    latent_dim  = _get(cfg, 'latent_dim',   'model_config.latent_dim')
    coef        = _get(cfg, 'coefficients', 'model_config.coefficients')
    loss_mode   = _get(cfg, 'loss_mode',    'model_config.loss_mode',  default='MSE')
    encoder_str = _get(cfg, 'encoder',      'encoder_class')
    decoder_str = _get(cfg, 'decoder',      'decoder_class')
    zs          = _get(cfg, 'global_zscore','global_zscore_')

    missing = [k for k, v in zip(
        ['latent_dim', 'coefficients', 'encoder', 'decoder', 'global_zscore'],
        [latent_dim,   coef,           encoder_str, decoder_str, zs]
    ) if v is None]
    if missing:
        raise KeyError(f'Missing keys in config.yaml: {missing}')

    global_norm = GlobalZScore(mean=zs['mean'], std=zs['std'])
    EncoderCls  = _resolve_class(encoder_str)
    DecoderCls  = _resolve_class(decoder_str)
    print(f'  Encoder : {encoder_str}')
    print(f'  Decoder : {decoder_str}')

    model = TCVAE(
        encoder      = EncoderCls(latent_dim=latent_dim, label_dim=0, seq_len=250),
        decoder      = DecoderCls(latent_dim=latent_dim, label_dim=0, seq_len=250),
        mlp          = ConditionMLP(label_dim=0, cond_dim=0),
        coefficients = coef,
        loss_mode    = loss_mode,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f'  Loaded  {os.path.basename(run_dir)}'
          f'  |  latent={latent_dim}  coef={coef}')

    return model, global_norm, cfg

def ema_smooth(x, alpha=0.9):
    y = []
    last = x[0]
    for val in x:
        last = alpha * last + (1 - alpha) * val
        y.append(last)
    return y

def signal_smooth(signal, window_size=5):
    if window_size < 1:
        return signal
    cumsum = np.cumsum(np.insert(signal, 0, 0))
    smoothed = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
    pad = np.full(window_size - 1, smoothed[0])
    return np.concatenate([pad, smoothed])

def plot_training_log(csv_path, smooth=True, alpha=0.9):
    """Visualize training log metrics from a CSV file.
    """
    df = pd.read_csv(csv_path)
    epochs = df.index + 1

    smooth_metrics = [c for c in df.columns[:13] if c not in ["epoch", "lr"]]
    df_smooth = df.copy()
    if smooth:
        for col in smooth_metrics:
            df_smooth[col] = ema_smooth(df[col].values, alpha=alpha)

    sns.set(style="whitegrid")
    fig, axes = plt.subplots(4, 2, figsize=(12, 16))
    axes = axes.flatten()

    axes[0].plot(epochs, df["lr"], label="lr", color="tab:blue")
    axes[0].set_title("Learning Rate")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    metrics = ["loss", "recon","kl", "mi", "tc", "dw_kl"]
    for i, m in enumerate(metrics, start=1):
        axes[i].plot(epochs, df[m], alpha=0.4, label=f"train_{m}")
        axes[i].plot(epochs, df[f"val_{m}"], alpha=0.4, label=f"val_{m}")

        axes[i].plot(epochs, df_smooth[m], linewidth=2, label=f"train_{m}_smooth")
        axes[i].plot(epochs, df_smooth[f"val_{m}"], linewidth=2, label=f"val_{m}_smooth")

        axes[i].set_title(m.upper())
        axes[i].set_xlabel("Epoch")
        axes[i].legend()

    plt.tight_layout()
    save_path = os.path.splitext(csv_path)[0] + ".png"
    plt.savefig(save_path, dpi=300)
    print(f"Training log saved to: {save_path}")


def check_and_fix_waves(waves, dtype=float):
    fixed_waves = {}
    lengths = {}
    nan_info = {}

    for key, values in waves.items():
        arr = np.atleast_1d(np.array(values, dtype=dtype))
        fixed_waves[key] = arr
        lengths[key] = len(arr)
        if np.any(np.isnan(arr)):
            nan_info[key] = np.where(np.isnan(arr))[0].tolist()

    return fixed_waves, lengths, nan_info
