"""CLI helpers shared by the three training entry points."""

import argparse
import sys
from pathlib import Path


def parse_args(description, add_resume=False):
    default_source = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source-root", default=str(default_source))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--train-data", nargs="+", required=True,
        help="One or more directories containing the training segments.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--lambda-value", type=float, default=None)
    parser.add_argument("--capacity-max", type=float, default=None)
    if add_resume:
        parser.add_argument(
            "--resume",
            default=None,
            help="Existing FactorVAE run directory containing training_state_last.pt",
        )
    args = parser.parse_args()
    source_root = Path(args.source_root).resolve()
    if not (source_root / "model" / "bVAE.py").exists():
        parser.error(f"--source-root does not contain model/bVAE.py: {source_root}")
    if args.output_dir is None:
        args.output_dir = str(source_root / "outputs" / "vae_comparison")
    sys.path.insert(0, str(source_root))
    return args
