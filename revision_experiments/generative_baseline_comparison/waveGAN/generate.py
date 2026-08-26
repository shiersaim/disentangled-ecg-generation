"""Generate class-balanced continuous ECG records from a WaveGAN* checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import CLASS_NAMES, OFFICIAL_EIGHT_LEAD_NAMES
from .models import CondWaveGANGenerator
from .utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-per-class", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


@torch.inference_mode()
def generate(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.num_per_class <= 0 or args.batch_size <= 0:
        raise ValueError("num-per-class and batch-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    set_seed(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    if config["class_names"] != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order does not match this implementation")
    model = CondWaveGANGenerator(
        model_size=int(config["model_size"]),
        num_channels=int(config["num_channels"]),
        latent_dim=int(config["latent_dim"]),
        condition_dim=int(config["condition_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["generator_state_dict"])
    model.eval()

    signals: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    class_ids: list[np.ndarray] = []
    for class_id in range(len(CLASS_NAMES)):
        remaining = args.num_per_class
        while remaining:
            size = min(args.batch_size, remaining)
            condition = torch.zeros(size, len(CLASS_NAMES), device=device)
            condition[:, class_id] = 1.0
            batch = model(model.sample_noise(size, device), condition)
            signals.append(batch.cpu().numpy())
            labels.append(condition.cpu().numpy())
            class_ids.append(np.full(size, class_id, dtype=np.int64))
            remaining -= size

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        signals=np.concatenate(signals),
        labels=np.concatenate(labels),
        class_ids=np.concatenate(class_ids),
        class_names=np.asarray(CLASS_NAMES),
        lead_names=np.asarray(OFFICIAL_EIGHT_LEAD_NAMES),
        sampling_rate_hz=np.asarray(100),
        seed=np.asarray(args.seed),
        checkpoint=np.asarray(args.checkpoint.name),
    )
    print(f"Saved {len(CLASS_NAMES) * args.num_per_class} records to {args.output}")


def main() -> None:
    generate(parse_args())


if __name__ == "__main__":
    main()
