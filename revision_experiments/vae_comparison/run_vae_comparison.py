"""Run all formal R3-C3 VAE-comparison configurations sequentially."""

import argparse
import subprocess
import sys
import time
from pathlib import Path


EXPERIMENTS = (
    ("FactorVAE gamma=2", "factorVAE_train.py", ("--gamma", "2")),
    ("FactorVAE gamma=5", "factorVAE_train.py", ("--gamma", "5")),
    ("FactorVAE gamma=10", "factorVAE_train.py", ("--gamma", "10")),
    ("FactorVAE gamma=20", "factorVAE_train.py", ("--gamma", "20")),
    ("FactorVAE gamma=40", "factorVAE_train.py", ("--gamma", "40")),
    ("DIP-VAE-II lambda=2", "dipVAE_train.py", ("--lambda-value", "2")),
    ("DIP-VAE-II lambda=5", "dipVAE_train.py", ("--lambda-value", "5")),
    ("DIP-VAE-II lambda=10", "dipVAE_train.py", ("--lambda-value", "10")),
    ("AnnealedVAE Cmax=10", "annealedVAE_train.py", ("--capacity-max", "10")),
    ("AnnealedVAE Cmax=25", "annealedVAE_train.py", ("--capacity-max", "25")),
    ("AnnealedVAE Cmax=50", "annealedVAE_train.py", ("--capacity-max", "50")),
    ("AnnealedVAE Cmax=75", "annealedVAE_train.py", ("--capacity-max", "75")),
    ("AnnealedVAE Cmax=100", "annealedVAE_train.py", ("--capacity-max", "100")),
)


def main():
    parser = argparse.ArgumentParser(description="Run all R3-C3 VAE comparisons serially")
    default_source = Path(__file__).resolve().parents[2]
    parser.add_argument("--source-root", default=str(default_source))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-data", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    source_root = Path(args.source_root).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else source_root / "outputs" / "vae_comparison"

    script_dir = Path(__file__).resolve().parent
    common_args = (
        "--source-root", str(source_root), "--output-dir", str(output_dir),
        "--train-data", *args.train_data,
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate), "--seed", str(args.seed),
        "--device", args.device,
    )
    started = time.perf_counter()
    for index, (label, script, parameters) in enumerate(EXPERIMENTS, start=1):
        command = [sys.executable, "-u", str(script_dir / script), *common_args, *parameters]
        print(f"[{index}/{len(EXPERIMENTS)}] {label}", flush=True)
        subprocess.run(command, cwd=script_dir, check=True)
    print(f"Completed {len(EXPERIMENTS)} runs in {(time.perf_counter() - started) / 3600:.2f} hours.")


if __name__ == "__main__":
    main()
