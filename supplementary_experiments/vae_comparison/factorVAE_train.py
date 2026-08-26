"""Train FactorVAE Stage-1 comparison models with an external discriminator."""

import os
import time
from pathlib import Path

from train_cli import parse_args


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def atomic_torch_save(torch_module, value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch_module.save(value, temporary)
    os.replace(temporary, path)


def main():
    args = parse_args("R3-C3 FactorVAE training", add_resume=True)
    if args.gamma is None:
        raise ValueError("--gamma is required; use run_vae_comparison.py for the full grid")
    import torch

    from factorVAE import FactorDiscriminator, FactorVAE, permute_dims
    from training_common import (
        average_metrics, build_vae, make_run_dir, make_settings, prepare_data,
        save_config, scalar, set_seed, write_log,
    )

    settings = make_settings(args)
    data = prepare_data(settings)
    device = settings["device"]
    grid = [{"coefficients": {"gamma": args.gamma}, "tag": f"gamma{args.gamma:g}"}]

    def epoch(model, discriminator, loader, vae_optimizer=None, d_optimizer=None):
        training = vae_optimizer is not None
        model.train(training)
        discriminator.train(training)
        rows = []
        for batch in loader:
            x, labels = batch[0].to(device), batch[1].to(device)
            context = torch.enable_grad() if training else torch.no_grad()
            with context:
                reconstruction, mean, log_var, z = model(x, labels)
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(False)
                tc_logits = discriminator(z)
                metrics = model.compute_loss(
                    x, reconstruction, mean, log_var, z, tc_logits=tc_logits
                )
                if training:
                    vae_optimizer.zero_grad(set_to_none=True)
                    metrics["loss"].backward()
                    vae_optimizer.step()
                for parameter in discriminator.parameters():
                    parameter.requires_grad_(True)

                real_logits = discriminator(z.detach())
                permuted_logits = discriminator(permute_dims(z.detach()))
                d_loss = model.discriminator_loss(real_logits, permuted_logits)
                if training:
                    d_optimizer.zero_grad(set_to_none=True)
                    d_loss.backward()
                    d_optimizer.step()
                metrics["discriminator_loss"] = d_loss
                real_acc = (real_logits.argmax(dim=1) == 0).float().mean()
                perm_acc = (permuted_logits.argmax(dim=1) == 1).float().mean()
                metrics["discriminator_accuracy"] = 0.5 * (real_acc + perm_acc)
                rows.append(metrics)
        return average_metrics(rows)

    for run in grid:
        set_seed(settings["seed"])
        coefficients = dict(run["coefficients"])
        if args.resume:
            run_dir = Path(args.resume).expanduser().resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Resume directory not found: {run_dir}")
        else:
            run_dir = make_run_dir("FactorVAE", coefficients, run["tag"], settings)
        log_path = run_dir / "run.log"

        def log(message):
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{timestamp}] {message}"
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

        model = build_vae(FactorVAE, coefficients, settings, len(data["train_set"]))
        discriminator = FactorDiscriminator(settings["latent_dim"]).to(device)
        vae_optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        d_optimizer = torch.optim.Adam(
            discriminator.parameters(), lr=1e-4, betas=(0.5, 0.9)
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            vae_optimizer, mode="min", factor=0.5, patience=20
        )
        best_recon = float("inf")
        history = []
        start_epoch = 1
        if args.resume:
            state_path = run_dir / "training_state_last.pt"
            if not state_path.exists():
                raise FileNotFoundError(f"Resume state not found: {state_path}")
            state = torch.load(state_path, map_location=device)
            model.load_state_dict(torch.load(run_dir / "model_last.pt", map_location=device))
            discriminator.load_state_dict(
                torch.load(run_dir / "discriminator_last.pt", map_location=device)
            )
            vae_optimizer.load_state_dict(state["vae_optimizer"])
            d_optimizer.load_state_dict(state["discriminator_optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_recon = float(state["best_recon"])
            history = list(state.get("history", []))
            start_epoch = int(state["epoch"]) + 1
            log(
                f"Resuming from epoch {state['epoch']}; "
                f"target epoch={settings['epochs']}"
            )
        else:
            save_config(
                run_dir, "FactorVAE", run["tag"], coefficients, settings, data,
                extra={
                    "discriminator_ckpt_path": str(run_dir / "discriminator_best.pt"),
                    "discriminator_learning_rate": 1e-4,
                    "discriminator_hidden_dim": 1000,
                    "discriminator_hidden_layers": 5,
                },
            )

        if start_epoch > settings["epochs"]:
            log(
                f"Nothing to do: checkpoint epoch {start_epoch - 1} "
                f">= target epoch {settings['epochs']}."
            )
            continue

        log(
            f"Starting FactorVAE gamma={coefficients['gamma']:g} | "
            f"epochs={settings['epochs']} | "
            f"start_epoch={start_epoch} | batch_size={settings['batch_size']} | "
            f"vae_lr={settings['learning_rate']} | discriminator_lr=0.0001 | "
            f"device={device} | train_samples={len(data['train_set'])} | "
            f"val_samples={len(data['test_set'])}"
        )
        training_started = time.perf_counter()
        completed_this_session = 0
        for epoch_number in range(start_epoch, settings["epochs"] + 1):
            epoch_started = time.perf_counter()
            train_metrics = epoch(
                model, discriminator, data["train_loader"], vae_optimizer, d_optimizer
            )
            val_metrics = epoch(model, discriminator, data["test_loader"])
            scheduler.step(val_metrics["recon"])
            row = {"epoch": epoch_number, **train_metrics}
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row["learning_rate"] = vae_optimizer.param_groups[0]["lr"]
            row["discriminator_learning_rate"] = d_optimizer.param_groups[0]["lr"]
            row["mi_estimate"] = ""
            if epoch_number % 20 == 0:
                row["mi_estimate"] = model.estimate_dataset_mi(
                    data["mi_loader"], device, max_samples=len(data["mi_loader"].dataset)
                )
            history.append(row)
            if val_metrics["recon"] < best_recon:
                best_recon = val_metrics["recon"]
                atomic_torch_save(torch, model.state_dict(), run_dir / "model_best.pt")
                atomic_torch_save(
                    torch, discriminator.state_dict(), run_dir / "discriminator_best.pt"
                )

            # Persist every epoch so an SSH/session failure loses at most one epoch.
            write_log(run_dir / "training_log.csv", history)
            atomic_torch_save(torch, model.state_dict(), run_dir / "model_last.pt")
            atomic_torch_save(
                torch, discriminator.state_dict(), run_dir / "discriminator_last.pt"
            )
            atomic_torch_save(
                torch,
                {
                    "epoch": epoch_number,
                    "best_recon": best_recon,
                    "vae_optimizer": vae_optimizer.state_dict(),
                    "discriminator_optimizer": d_optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "history": history,
                },
                run_dir / "training_state_last.pt",
            )

            completed_this_session += 1
            epoch_seconds = time.perf_counter() - epoch_started
            elapsed = time.perf_counter() - training_started
            average_epoch = elapsed / completed_this_session
            remaining = settings["epochs"] - epoch_number
            eta = average_epoch * remaining
            log(
                f"epoch={epoch_number:03d}/{settings['epochs']} "
                f"loss={train_metrics['loss']:.6f} "
                f"recon={train_metrics['recon']:.6f} "
                f"val_loss={val_metrics['loss']:.6f} "
                f"val_recon={val_metrics['recon']:.6f} "
                f"tc={train_metrics['tc']:.6f} "
                f"D_loss={train_metrics['discriminator_loss']:.6f} "
                f"D_acc={scalar(train_metrics['discriminator_accuracy']):.4f} "
                f"epoch_time={format_duration(epoch_seconds)} "
                f"elapsed={format_duration(elapsed)} "
                f"eta={format_duration(eta)}"
            )
        log(
            f"Training complete. best_val_recon={best_recon:.6f}; "
            f"total_session_time={format_duration(time.perf_counter() - training_started)}"
        )


if __name__ == "__main__":
    main()
