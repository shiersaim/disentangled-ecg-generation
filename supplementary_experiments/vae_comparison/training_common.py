"""Shared training utilities for the R3-C3 Stage-1 comparisons."""

import csv
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data.dataset import load_datasets
from utils.globalZS import GlobalZScore, compute_global_mean_std
from utils.tools import set_seed
from model.blocks import ConditionMLP
from model.coders import Decoder
from model.coders import Encoder


def make_settings(args):
    return {
        "seed": args.seed,
        "device": torch.device(args.device),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "latent_dim": 8,
        "label_use": "no",
        "label_class": 6,
        "cond_dim": 16,
        "loss_mode": "MSE",
        "split_frac": 0.8,
        "seq_len": 250,
        "output_dir": args.output_dir,
        "train_data": args.train_data,
    }


def prepare_data(settings, paths=None):
    paths = dict(paths or {
        "output_dir": settings["output_dir"],
        "dataset_train": settings["train_data"],
    })
    set_seed(settings["seed"])
    torch.backends.cudnn.benchmark = True
    os.makedirs(paths["output_dir"], exist_ok=True)

    raw_train, _ = load_datasets(
        paths["dataset_train"], use="train", split_frac=settings["split_frac"],
        label_use="no", transform=None,
    )
    mean, std = compute_global_mean_std(raw_train)
    norm = GlobalZScore(mean=mean, std=std)
    train_set, _ = load_datasets(
        paths["dataset_train"], use="train", split_frac=settings["split_frac"],
        label_use="no", transform=norm,
    )
    test_set, _ = load_datasets(
        paths["dataset_train"], use="test", split_frac=settings["split_frac"],
        label_use="no", transform=norm,
    )
    train_loader = DataLoader(
        train_set, batch_size=settings["batch_size"], shuffle=True
    )
    test_loader = DataLoader(
        test_set, batch_size=settings["batch_size"], shuffle=False
    )

    subset_size = min(3000, len(test_set))
    index_file = os.path.join(paths["output_dir"], "mi_indices.npy")
    if os.path.exists(index_file):
        indices = np.load(index_file)
        if len(indices) != subset_size or (len(indices) and indices.max() >= len(test_set)):
            indices = None
    else:
        indices = None
    if indices is None:
        rng = np.random.default_rng(settings["seed"])
        indices = rng.choice(len(test_set), size=subset_size, replace=False)
        np.save(index_file, indices)
    mi_loader = DataLoader(
        Subset(test_set, indices), batch_size=settings["batch_size"], shuffle=False
    )
    return {
        "paths": paths, "mean": float(mean), "std": float(std),
        "train_set": train_set, "test_set": test_set,
        "train_loader": train_loader, "test_loader": test_loader,
        "mi_loader": mi_loader, "mi_indices_file": index_file,
    }


def build_vae(model_cls, coefficients, settings, dataset_size):
    return model_cls(
        encoder=Encoder(
            latent_dim=settings["latent_dim"], label_dim=0, seq_len=settings["seq_len"]
        ),
        decoder=Decoder(
            latent_dim=settings["latent_dim"], label_dim=0, seq_len=settings["seq_len"]
        ),
        mlp=ConditionMLP(label_dim=0, cond_dim=0),
        coefficients=coefficients,
        loss_mode=settings["loss_mode"],
        dataset_size=dataset_size,
    ).to(settings["device"])


def make_run_dir(method, coefficients, tag, settings):
    coef_text = "_".join(f"{k}{v}" for k, v in coefficients.items())
    safe = coef_text.replace("/", "-").replace(" ", "")
    name = (
        f"{method}_latent{settings['latent_dim']}_{safe}_{tag}"
        f"_ep{settings['epochs']}_{datetime.now():%m%d}"
    )
    run_dir = Path(settings["output_dir"]) / name
    suffix = 1
    while run_dir.exists():
        run_dir = Path(settings["output_dir"]) / f"{name}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def scalar(value):
    return value.item() if hasattr(value, "item") else float(value)


def average_metrics(rows):
    keys = set().union(*(row.keys() for row in rows))
    return {key: sum(scalar(row.get(key, 0.0)) for row in rows) / len(rows) for key in keys}


def standard_epoch(model, loader, device, optimizer=None, global_step=0):
    training = optimizer is not None
    model.train(training)
    rows = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            x, labels = batch[0].to(device), batch[1].to(device)
            if hasattr(model, "set_global_step"):
                model.set_global_step(global_step)
            reconstruction, mean, log_var, z = model(x, labels)
            metrics = model.compute_loss(x, reconstruction, mean, log_var, z)
            if training:
                optimizer.zero_grad(set_to_none=True)
                metrics["loss"].backward()
                optimizer.step()
                global_step += 1
            rows.append(metrics)
    return average_metrics(rows), global_step


def write_log(path, rows):
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_config(run_dir, method, tag, coefficients, settings, data, extra=None):
    snapshot = {
        "run_name": run_dir.name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": method,
        "tag": tag,
        "ckpt_path": str(run_dir / "model_best.pt"),
        "latent_dim": settings["latent_dim"],
        "coefficients": coefficients,
        "label_use": settings["label_use"],
        "label_dim": 0,
        "cond_dim": 0,
        "loss_mode": settings["loss_mode"],
        "num_epochs": settings["epochs"],
        "learning_rate": settings["learning_rate"],
        "batch_size": settings["batch_size"],
        "global_zscore": {"mean": data["mean"], "std": data["std"]},
        "encoder": "model.coders.Encoder",
        "decoder": "model.coders.Decoder",
        "train_samples": len(data["train_set"]),
        "test_samples": len(data["test_set"]),
        "mi_indices_file": data["mi_indices_file"],
        "mi_subset_size": len(data["mi_loader"].dataset),
        "mi_eval_period": 20,
        "basic_config": {"seed": settings["seed"], "device": str(settings["device"])},
    }
    if extra:
        snapshot.update(extra)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(snapshot, handle, allow_unicode=True, sort_keys=False)


def train_standard_grid(method, model_cls, run_grid, settings, data, resume_dir=None):
    if resume_dir and len(run_grid) != 1:
        raise ValueError("Resume is supported only when the run grid has one configuration")
    device = settings["device"]
    for run in run_grid:
        set_seed(settings["seed"])
        coefficients = dict(run["coefficients"])
        if resume_dir:
            run_dir = Path(resume_dir).expanduser().resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Resume directory not found: {run_dir}")
        else:
            run_dir = make_run_dir(method, coefficients, run["tag"], settings)
        log_path = run_dir / "run.log"

        def log(message):
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{timestamp}] {message}"
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

        model = build_vae(model_cls, coefficients, settings, len(data["train_set"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=20
        )
        best_recon = float("inf")
        global_step = 0
        history = []
        start_epoch = 1
        if resume_dir:
            state_path = run_dir / "training_state_last.pt"
            if not state_path.exists():
                raise FileNotFoundError(f"Resume state not found: {state_path}")
            state = torch.load(state_path, map_location=device)
            model.load_state_dict(torch.load(run_dir / "model_last.pt", map_location=device))
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_recon = float(state["best_recon"])
            global_step = int(state.get("global_step", 0))
            history = list(state.get("history", []))
            start_epoch = int(state["epoch"]) + 1
            log(
                f"Resuming from epoch {state['epoch']}; "
                f"target epoch={settings['epochs']}"
            )
        else:
            save_config(run_dir, method, run["tag"], coefficients, settings, data)

        if start_epoch > settings["epochs"]:
            log(
                f"Nothing to do: checkpoint epoch {start_epoch - 1} "
                f">= target epoch {settings['epochs']}."
            )
            continue

        log(
            f"Starting {method} | coefficients={coefficients} | "
            f"epochs={settings['epochs']} | start_epoch={start_epoch} | "
            f"batch_size={settings['batch_size']} | "
            f"learning_rate={settings['learning_rate']} | device={device} | "
            f"train_samples={len(data['train_set'])} | "
            f"val_samples={len(data['test_set'])}"
        )
        training_started = time.perf_counter()
        completed_this_session = 0
        for epoch in range(start_epoch, settings["epochs"] + 1):
            epoch_started = time.perf_counter()
            train_metrics, global_step = standard_epoch(
                model, data["train_loader"], device, optimizer, global_step
            )
            val_metrics, _ = standard_epoch(
                model, data["test_loader"], device, None, global_step
            )
            scheduler.step(val_metrics["recon"])
            row = {"epoch": epoch, **train_metrics}
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row["learning_rate"] = optimizer.param_groups[0]["lr"]
            row["mi_estimate"] = ""
            if epoch % 20 == 0:
                row["mi_estimate"] = model.estimate_dataset_mi(
                    data["mi_loader"], device, max_samples=len(data["mi_loader"].dataset)
                )
            history.append(row)
            if val_metrics["recon"] < best_recon:
                best_recon = val_metrics["recon"]
                atomic_torch_save(model.state_dict(), run_dir / "model_best.pt")

            # Persist every epoch for SSH-safe monitoring and recovery.
            write_log(run_dir / "training_log.csv", history)
            atomic_torch_save(model.state_dict(), run_dir / "model_last.pt")
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_recon": best_recon,
                    "global_step": global_step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "history": history,
                },
                run_dir / "training_state_last.pt",
            )

            completed_this_session += 1
            epoch_seconds = time.perf_counter() - epoch_started
            elapsed = time.perf_counter() - training_started
            average_epoch = elapsed / completed_this_session
            eta = average_epoch * (settings["epochs"] - epoch)
            extra = ""
            if method == "DIPVAE":
                extra = (
                    f" dip_penalty={train_metrics.get('dip_penalty', 0.0):.6f}"
                    f" dip_offdiag={train_metrics.get('dip_offdiag', 0.0):.6f}"
                    f" dip_diag={train_metrics.get('dip_diag', 0.0):.6f}"
                )
            elif method == "AnnealedVAE":
                extra = f" capacity={train_metrics.get('capacity', 0.0):.6f}"
            log(
                f"epoch={epoch:03d}/{settings['epochs']} "
                f"loss={train_metrics['loss']:.6f} "
                f"recon={train_metrics['recon']:.6f} "
                f"val_loss={val_metrics['loss']:.6f} "
                f"val_recon={val_metrics['recon']:.6f} "
                f"kl={train_metrics['kl']:.6f} mi={train_metrics['mi']:.6f}"
                f"{extra} epoch_time={format_duration(epoch_seconds)} "
                f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}"
            )
        log(
            f"Training complete. best_val_recon={best_recon:.6f}; "
            f"total_session_time={format_duration(time.perf_counter() - training_started)}"
        )
