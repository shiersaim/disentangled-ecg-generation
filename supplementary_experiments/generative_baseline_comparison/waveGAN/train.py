"""Train the five-class conditional WaveGAN* baseline with WGAN-GP."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from .data import CLASS_NAMES, OFFICIAL_EIGHT_LEAD_NAMES, PTBXLCachedDataset
from .models import CondWaveGANDiscriminator, CondWaveGANGenerator
from .utils import append_jsonl, gradient_penalty, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--gradient-penalty", type=float, default=10.0)
    parser.add_argument("--n-critic", type=int, default=5)
    parser.add_argument("--model-size", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def _configuration(args: argparse.Namespace) -> dict:
    return {
        "method": "five-class adaptation of SSSD-ECG conditional WaveGAN*",
        "class_names": list(CLASS_NAMES),
        "condition_dim": len(CLASS_NAMES),
        "lead_names": list(OFFICIAL_EIGHT_LEAD_NAMES),
        "num_channels": len(OFFICIAL_EIGHT_LEAD_NAMES),
        "latent_dim": 1000,
        "record_length": 1000,
        "sampling_rate_hz": 100,
        "model_size": args.model_size,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "betas": [args.beta1, args.beta2],
        "gradient_penalty": args.gradient_penalty,
        "n_critic": args.n_critic,
        "seed": args.seed,
        "cache_dir": str(args.cache_dir.resolve()),
        "amplitude_normalization": "none (official baseline behavior; PTB-XL mV)",
    }


def _save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    generator: CondWaveGANGenerator,
    critic: CondWaveGANDiscriminator,
    optimizer_g: Adam,
    optimizer_d: Adam,
    config: dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "generator_state_dict": generator.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "config": config,
        },
        path,
    )


@torch.no_grad()
def _save_probe_samples(
    path: Path,
    generator: CondWaveGANGenerator,
    fixed_noise: torch.Tensor,
    fixed_labels: torch.Tensor,
) -> None:
    was_training = generator.training
    generator.eval()
    signals = generator(fixed_noise, fixed_labels).cpu().numpy()
    np.savez_compressed(
        path,
        signals=signals,
        labels=fixed_labels.cpu().numpy(),
        class_names=np.asarray(CLASS_NAMES),
        lead_names=np.asarray(OFFICIAL_EIGHT_LEAD_NAMES),
    )
    generator.train(was_training)


def train(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.batch_size <= 0 or args.n_critic <= 0:
        raise ValueError("epochs, batch-size and n-critic must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    device = torch.device(args.device)
    set_seed(args.seed, deterministic=args.deterministic)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    sample_dir = args.output_dir / "samples"
    checkpoint_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)

    config = _configuration(args)
    config_path = args.output_dir / "config.json"
    if config_path.exists() and args.resume is None:
        raise FileExistsError(
            f"{config_path} already exists. Use a new output directory or --resume."
        )
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    dataset = PTBXLCachedDataset(args.cache_dir, split="train")
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=loader_generator,
    )
    if not len(loader):
        raise ValueError("Training cache is smaller than one batch")

    generator = CondWaveGANGenerator(
        model_size=args.model_size, condition_dim=len(CLASS_NAMES)
    ).to(device)
    critic = CondWaveGANDiscriminator(model_size=args.model_size).to(device)
    # Materialize LazyLinear before optimizer/checkpoint construction.
    with torch.no_grad():
        critic(torch.zeros(1, 8, 1000, device=device))

    optimizer_g = Adam(
        generator.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
    )
    optimizer_d = Adam(
        critic.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
    )

    start_epoch = 0
    global_step = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        if checkpoint["config"]["class_names"] != list(CLASS_NAMES):
            raise ValueError("Resume checkpoint class order does not match")
        generator.load_state_dict(checkpoint["generator_state_dict"])
        critic.load_state_dict(checkpoint["critic_state_dict"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint.get("global_step", 0))

    fixed_labels = torch.eye(len(CLASS_NAMES), device=device).repeat_interleave(4, 0)
    fixed_generator = torch.Generator(device=device).manual_seed(args.seed + 100_003)
    fixed_noise = torch.empty(
        len(fixed_labels), 8, 1000, device=device
    ).uniform_(-1.0, 1.0, generator=fixed_generator)
    metrics_path = args.output_dir / "metrics.jsonl"

    for epoch in range(start_epoch + 1, args.epochs + 1):
        generator.train()
        critic.train()
        started = time.time()
        d_values: list[float] = []
        wasserstein_values: list[float] = []
        gp_values: list[float] = []
        g_values: list[float] = []

        for real, labels in loader:
            global_step += 1
            real = real.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer_d.zero_grad(set_to_none=True)
            noise = generator.sample_noise(real.shape[0], device)
            with torch.no_grad():
                fake = generator(noise, labels)
            real_score = critic(real).mean()
            fake_score = critic(fake).mean()
            gp = gradient_penalty(critic, real, fake, args.gradient_penalty)
            d_loss = fake_score - real_score + gp
            d_loss.backward()
            optimizer_d.step()

            d_values.append(float(d_loss.detach().cpu()))
            wasserstein_values.append(float((real_score - fake_score).detach().cpu()))
            gp_values.append(float(gp.detach().cpu()))

            if global_step % args.n_critic == 0:
                optimizer_g.zero_grad(set_to_none=True)
                generated = generator(
                    generator.sample_noise(real.shape[0], device), labels
                )
                g_loss = -critic(generated).mean()
                g_loss.backward()
                optimizer_g.step()
                g_values.append(float(g_loss.detach().cpu()))

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "d_loss": float(np.mean(d_values)),
            "wasserstein": float(np.mean(wasserstein_values)),
            "gradient_penalty": float(np.mean(gp_values)),
            "g_loss": float(np.mean(g_values)) if g_values else None,
            "seconds": time.time() - started,
        }
        append_jsonl(metrics_path, record)
        print(json.dumps(record))

        if epoch % args.checkpoint_interval == 0 or epoch == args.epochs:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            _save_checkpoint(
                checkpoint_path,
                epoch,
                global_step,
                generator,
                critic,
                optimizer_g,
                optimizer_d,
                config,
            )
            _save_probe_samples(
                sample_dir / f"samples_epoch_{epoch:04d}.npz",
                generator,
                fixed_noise,
                fixed_labels,
            )


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
