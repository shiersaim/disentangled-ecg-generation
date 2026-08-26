"""Train tcVAE models with shared data preparation and multi-run support."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from datetime import datetime

from utils.tools import set_seed
from utils.callbacks import (CSVLogger, EarlyStopping, ReduceLROnPlateau,
                              ModelCheckpoint, ReconstructionPlot)
from utils.globalZS import GlobalZScore, compute_global_mean_std
from data.dataset import load_datasets
from model.tcVAE import TCVAE
from model.coders import Encoder as Encoder
from model.coders import Decoder as Decoder
from model.blocks import ConditionMLP

BASIC_CONFIG = {
    "seed":            42,
    "device":          torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "cudnn_benchmark": True,
}
TRAIN_CONFIG = {
    "num_epochs":    100,
    "learning_rate": 0.001,
    "batch_size":    512,
}
MODEL_CONFIG = {
    "label_use":   'no',
    "label_class": 6,
    "cond_dim":    16,
    "transform": "zscore_global",
    "loss_mode":   'MSE',
    "split_frac":  0.8,
    "seq_len":     250,
}
PATH_CONFIG = {
    "output_dir":     "./outputs_model",
    "dataset_train":  ["./data/ptbxl", "./data/ecgsyn"],
}

RUN_GRID = [
    dict(latent_dim=8,
         coefficients={"mi": 1.0, "tc": 4.0, "dw_kl": 0.6},
         Encoder=Encoder, Decoder=Decoder,
         tag="test"),
    dict(latent_dim=8,
         coefficients={"mi": 1.0, "tc": 2.0, "dw_kl": 0.6},
         Encoder=Encoder, Decoder=Decoder,
         tag="main"),
]
MI_CONFIG = {
    "subset_size":   3000,
    "eval_period":   20,
    "indices_file":  os.path.join(PATH_CONFIG["output_dir"], "mi_indices.npy"),
}


def to_float(v):
    return v.item() if hasattr(v, "item") else float(v)

def make_run_dir(cfg: dict, num_epochs: int, output_dir: str) -> str:
    """Build a unique run directory name from the run config."""
    c = cfg["coefficients"]
    date = datetime.now().strftime("%m%d")
    name = (f"latent{cfg['latent_dim']}"
            f"_mi{c['mi']}_tc{c['tc']}_dw{c['dw_kl']}"
            f"_{cfg['tag']}"
            f"_ep{num_epochs}_{date}")
    run_dir = os.path.join(output_dir, name)
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(output_dir, f"{name}_{suffix}")
        suffix += 1
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def get_or_create_mi_indices(test_size: int, subset_size: int,
                              indices_file: str) -> np.ndarray:
    """Load MI subset indices from disk or create and save them."""
    if os.path.exists(indices_file):
        indices = np.load(indices_file)
        if len(indices) == subset_size:
            print(f"[MI] Loaded fixed subset indices from {indices_file}")
            return indices
        print(f"[MI] Cached indices size mismatch ({len(indices)} vs {subset_size}), regenerating.")
    indices = np.random.choice(test_size, size=subset_size, replace=False)
    np.save(indices_file, indices)
    print(f"[MI] Saved new subset indices → {indices_file}")
    return indices

def run_epoch(model, loader, device, optimizer=None):
    """Run one train or eval epoch. Pass optimizer=None for evaluation."""
    training = optimizer is not None
    model.train() if training else model.eval()
    totals = dict(loss=0., recon=0., kl=0., mi=0., tc=0., dw_kl=0.)
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            x_sig = batch[0].to(device)
            x_lab = batch[1].to(device)
            recon, z_mean, z_lv, z = model(x_sig, x_lab)  # label_use='no': encoder is unconditional; x_lab is passed but ignored by the encoder
            loss_dict = model.compute_loss(x_sig, recon, z_mean, z_lv, z)
            if training:
                optimizer.zero_grad()
                loss_dict['loss'].backward()
                optimizer.step()
            for k in totals:
                totals[k] += to_float(loss_dict.get(k, 0.0))
    n = len(loader)
    return {k: v / n for k, v in totals.items()}


def main():
    set_seed(BASIC_CONFIG["seed"])
    torch.backends.cudnn.benchmark = BASIC_CONFIG["cudnn_benchmark"]
    os.makedirs(PATH_CONFIG["output_dir"], exist_ok=True)
    print(f"Device: {BASIC_CONFIG['device']} | CUDA available: {torch.cuda.is_available()}")

    _train_raw, _ = load_datasets(
        PATH_CONFIG["dataset_train"],
        use='train', split_frac=MODEL_CONFIG["split_frac"],
        label_use='no', transform=None,
    )
    μ, σ = compute_global_mean_std(_train_raw)
    global_norm = GlobalZScore(mean=μ, std=σ)
    print(f"Global z-score  μ = {μ:.6f}  σ = {σ:.6f}")

    train_dataset, _ = load_datasets(
        PATH_CONFIG["dataset_train"],
        use='train', split_frac=MODEL_CONFIG["split_frac"],
        label_use=MODEL_CONFIG["label_use"], transform=global_norm,
    )
    test_dataset, _ = load_datasets(
        PATH_CONFIG["dataset_train"],
        use='test', split_frac=MODEL_CONFIG["split_frac"],
        label_use=MODEL_CONFIG["label_use"], transform=global_norm,
    )
    print(f"Train samples : {len(train_dataset)}")
    print(f"Test  samples : {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=TRAIN_CONFIG["batch_size"], shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=TRAIN_CONFIG["batch_size"], shuffle=False)

    mi_indices = get_or_create_mi_indices(
        test_size=len(test_dataset),
        subset_size=MI_CONFIG["subset_size"],
        indices_file=MI_CONFIG["indices_file"],
    )
    mi_dataset = Subset(test_dataset, mi_indices)
    mi_loader  = DataLoader(mi_dataset, batch_size=512, shuffle=False)


    label_dim = MODEL_CONFIG["label_class"] if MODEL_CONFIG["label_use"] == 'yes' else 0
    cond_dim  = MODEL_CONFIG["cond_dim"]    if MODEL_CONFIG["label_use"] == 'yes' else 0
    device    = BASIC_CONFIG["device"]

    for run_idx, run_cfg in enumerate(RUN_GRID):
        print(f"\n{'='*60}")
        print(f"Run {run_idx+1}/{len(RUN_GRID)} | tag={run_cfg['tag']}"
              f"  latent={run_cfg['latent_dim']}"
              f"  coef={run_cfg['coefficients']}")
        print(f"  Encoder: {run_cfg['Encoder'].__name__}"
              f"  Decoder: {run_cfg['Decoder'].__name__}")
        print(f"{'='*60}")

        set_seed(BASIC_CONFIG["seed"])

        Encoder = run_cfg["Encoder"]
        Decoder = run_cfg["Decoder"]
        latent_dim = run_cfg["latent_dim"]

        vae = TCVAE(
            encoder=Encoder(latent_dim=latent_dim, label_dim=0,
                            seq_len=MODEL_CONFIG["seq_len"]),
            decoder=Decoder(latent_dim=latent_dim, label_dim=label_dim,
                            seq_len=MODEL_CONFIG["seq_len"]),
            mlp=ConditionMLP(label_dim=label_dim, cond_dim=cond_dim),
            coefficients=run_cfg["coefficients"],
            loss_mode=MODEL_CONFIG["loss_mode"],
            dataset_size=len(train_dataset),
        ).to(device)

        total_params = sum(p.numel() for p in vae.parameters())
        print(f"Parameters : {total_params:,}")

        _x, _y, _, _ = train_dataset[0]
        _x = _x.unsqueeze(0).to(device)
        _y = _y.unsqueeze(0).to(device)
        with torch.no_grad():
            _recon, _zm, _zlv, _z = vae(_x, _y)
        print(f"Sanity  {tuple(_x.shape)} → recon {tuple(_recon.shape)}  z {tuple(_z.shape)}")

        run_dir   = make_run_dir(run_cfg, TRAIN_CONFIG["num_epochs"],
                                 PATH_CONFIG["output_dir"])
        ckpt_path = os.path.join(run_dir, "model_best.pt")
        print(f"Run dir : {run_dir}")

        optimizer = torch.optim.Adam(vae.parameters(), lr=TRAIN_CONFIG["learning_rate"])
        callbacks = [
            ModelCheckpoint(ckpt_path, monitor='val_recon'),
            ReduceLROnPlateau(optimizer, factor=0.5, patience=20, monitor='val_recon'),
            ReconstructionPlot(train_dataset, label_use=MODEL_CONFIG["label_use"],
                               path=run_dir, period=10, num_samples=5),
            CSVLogger(os.path.join(run_dir, "training_log.csv"), optimizer=optimizer),
        ]

        LOG = []
        for epoch in range(TRAIN_CONFIG["num_epochs"]):
            for cb in callbacks:
                cb.on_epoch_begin(epoch, vae)

            train_metrics = run_epoch(vae, train_loader, device, optimizer=optimizer)
            val_metrics   = run_epoch(vae, test_loader,  device, optimizer=None)

            metrics = {**train_metrics,
                       **{f"val_{k}": v for k, v in val_metrics.items()}}

            metrics["mi_estimate"] = None
            if (epoch + 1) % MI_CONFIG["eval_period"] == 0:
                mi_est = vae.estimate_dataset_mi(mi_loader, device,
                                                 max_samples=MI_CONFIG["subset_size"])
                metrics["mi_estimate"] = mi_est
                print(f"  [MI] epoch {epoch+1:>3}  estimate = {mi_est:.4f}")

            LOG.append({"epoch": epoch + 1, **metrics})

            for cb in callbacks:
                cb.on_epoch_end(epoch, vae, metrics)
            if any(isinstance(cb, EarlyStopping) and cb.stop_training for cb in callbacks):
                print(f"Early stopping at epoch {epoch + 1}")
                break
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:>3}/{TRAIN_CONFIG['num_epochs']}"
                      f" | recon {train_metrics['recon']:.4f}"
                      f" | val_recon {val_metrics['recon']:.4f}"
                      f" | tc {train_metrics['tc']:.4f}")

        snapshot = {
            "run_name":      os.path.basename(run_dir),
            "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ckpt_path":     ckpt_path,
            "tag":           run_cfg["tag"],
            "latent_dim":    latent_dim,
            "coefficients":  run_cfg["coefficients"],
            "label_use":     MODEL_CONFIG["label_use"],
            "label_dim":     label_dim,
            "cond_dim":      cond_dim,
            "loss_mode":     MODEL_CONFIG["loss_mode"],
            "num_epochs":    TRAIN_CONFIG["num_epochs"],
            "learning_rate": TRAIN_CONFIG["learning_rate"],
            "batch_size":    TRAIN_CONFIG["batch_size"],
            "global_zscore": {"mean": float(μ), "std": float(σ)},
            "encoder":       Encoder.__module__ + "." + Encoder.__name__,
            "decoder":       Decoder.__module__ + "." + Decoder.__name__,
            "train_samples": len(train_dataset),
            "test_samples":  len(test_dataset),
            "mi_indices_file": MI_CONFIG["indices_file"],
            "mi_subset_size":  MI_CONFIG["subset_size"],
            "mi_eval_period":  MI_CONFIG["eval_period"],
            "basic_config":  {k: str(v) for k, v in BASIC_CONFIG.items()},
        }
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.dump(snapshot, f, allow_unicode=True)
        print(f"Config saved → {os.path.join(run_dir, 'config.yaml')}")

        print("\nAll runs complete.")


if __name__ == "__main__":
    main()
