"""Run the L1 analysis with five random seeds and aggregate the summaries.

Example:
    python run_5seed_L1.py --base-config config.yaml \
        --script verify_flow_disentanglement.py
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


SEEDS = (42, 123, 456, 789, 1024)


def parse_args() -> argparse.Namespace:
    analysis_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=analysis_dir / "config.yaml")
    parser.add_argument("--script", type=Path, default=analysis_dir / "verify_flow_disentanglement.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.base_config.resolve()
    script_path = args.script.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        base_cfg = yaml.safe_load(handle)
    if not isinstance(base_cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")

    base_output = Path(base_cfg["output_dir"])
    if not base_output.is_absolute():
        base_output = (config_path.parent / base_output).resolve()
    aggregate_root = base_output.parent / f"{base_output.name}_5seed"
    aggregate_root.mkdir(parents=True, exist_ok=True)

    project_root = Path(base_cfg["project_root"])
    if not project_root.is_absolute():
        base_cfg["project_root"] = str((config_path.parent / project_root).resolve())

    summaries: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        cfg = copy.deepcopy(base_cfg)
        cfg["sampling"]["seed"] = seed
        cfg["metrics"]["run_L1"] = True
        cfg["metrics"]["run_L2"] = False
        seed_output = aggregate_root / f"seed_{seed}"
        cfg["output_dir"] = str(seed_output)

        seed_config = aggregate_root / f"config_seed_{seed}.yaml"
        with seed_config.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)

        print(f"\n===== seed {seed} =====")
        subprocess.run(
            [sys.executable, str(script_path), "--config", str(seed_config)],
            check=True,
        )
        summaries[seed] = pd.read_csv(seed_output / "L1" / "summary.csv").set_index("metric")

    metrics = summaries[SEEDS[0]].index.tolist()
    rows = []
    for metric in metrics:
        real_values = np.array([summaries[seed].loc[metric, "real_class_conditional"] for seed in SEEDS])
        generated_values = np.array([summaries[seed].loc[metric, "generated_class_conditional"] for seed in SEEDS])
        retention_values = np.array([summaries[seed].loc[metric, "retention_ratio"] for seed in SEEDS])
        rows.append(
            {
                "metric": metric,
                "real_mean": real_values.mean(),
                "real_std": real_values.std(ddof=1),
                "generated_mean": generated_values.mean(),
                "generated_std": generated_values.std(ddof=1),
                "retention_mean": retention_values.mean(),
                "retention_std": retention_values.std(ddof=1),
            }
        )

    aggregate = pd.DataFrame(rows)
    output_path = aggregate_root / "aggregate_L1.csv"
    aggregate.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
