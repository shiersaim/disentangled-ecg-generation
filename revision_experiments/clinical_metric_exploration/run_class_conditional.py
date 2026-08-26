"""Class-conditional sensitivity analysis for R3-C1.

This script does not load the tcVAE model. It reuses the record-level table
created by ``run_analysis.py --stage stats`` and asks whether the association
between the leading latent and ECGdeli ST_Elev_I persists within pure 
diagnostic-superclass groups.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml
from scipy import stats


DEFAULT_GROUPS = ("NORM", "STTC", "MI")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--latent", default="z3", help="Prespecified latent from the primary analysis.")
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument("--bootstrap-iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return cfg


def parse_labels(value: object) -> tuple[str, ...]:
    """Parse common CSV encodings of a diagnostic-superclass label list."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    if isinstance(value, (list, tuple, set, np.ndarray)):
        items: Iterable[object] = value
    else:
        text = str(value).strip()
        if not text:
            return ()
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple, set, np.ndarray)):
            items = parsed
        elif isinstance(parsed, str):
            items = [parsed]
        else:
            cleaned = text.strip("[](){}")
            items = cleaned.replace("|", ",").replace(";", ",").split(",")
    return tuple(sorted({str(item).strip().strip("'\"").upper() for item in items if str(item).strip()}))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    result = stats.spearmanr(x, y)
    return float(getattr(result, "statistic", result.correlation))


def percentile_ci(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - confidence
    return tuple(float(v) for v in np.nanquantile(values, [alpha / 2.0, 1.0 - alpha / 2.0]))


def bootstrap_spearman(
    x: np.ndarray, y: np.ndarray, iterations: int, rng: np.random.Generator
) -> tuple[float, float]:
    estimates: list[float] = []
    for _ in range(iterations):
        index = rng.integers(0, len(x), size=len(x))
        estimates.append(spearman(x[index], y[index]))
    return percentile_ci(estimates)


def residualize_on_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Residualize global ranks on categorical group indicators (with intercept)."""
    ranked = stats.rankdata(values, method="average")
    levels = sorted(pd.unique(groups))
    design = np.column_stack(
        [np.ones(len(groups))]
        + [(groups == level).astype(float) for level in levels[1:]]
    )
    fitted = design @ np.linalg.lstsq(design, ranked, rcond=None)[0]
    return ranked - fitted


def adjusted_rho(frame: pd.DataFrame, latent: str, feature: str) -> float:
    x_resid = residualize_on_group(frame[latent].to_numpy(), frame["pure_group"].to_numpy())
    y_resid = residualize_on_group(frame[feature].to_numpy(), frame["pure_group"].to_numpy())
    result = stats.pearsonr(x_resid, y_resid)
    return float(getattr(result, "statistic", result[0]))


def stratified_bootstrap_adjusted(
    frame: pd.DataFrame,
    latent: str,
    feature: str,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    strata = [group.reset_index(drop=True) for _, group in frame.groupby("pure_group", sort=True)]
    estimates: list[float] = []
    for _ in range(iterations):
        sampled = []
        for stratum in strata:
            index = rng.integers(0, len(stratum), size=len(stratum))
            sampled.append(stratum.iloc[index])
        estimates.append(adjusted_rho(pd.concat(sampled, ignore_index=True), latent, feature))
    return percentile_ci(estimates)


def plot_results(results: pd.DataFrame, output_path: Path, latent: str, feature: str) -> None:
    import matplotlib.pyplot as plt

    plot = results.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot))
    colors = ["#0f766e" if kind == "within_group" else "#7c3aed" for kind in plot["analysis"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    for position, row in enumerate(plot.itertuples()):
        error = np.array([[row.rho - row.ci_low], [row.ci_high - row.rho]])
        ax.errorbar(
            row.rho, position, xerr=error, fmt="o", color=colors[position],
            ecolor=colors[position], capsize=3, linewidth=1.6, markersize=6,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{row.group} (n={row.n})" for row in plot.itertuples()])
    ax.set_xlabel("Spearman rho (95% bootstrap CI)")
    ax.set_title(f"Class-conditional sensitivity: {latent} vs {feature}")
    ax.grid(axis="x", alpha=0.22)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    configured_output = Path(cfg["paths"]["output_dir"])
    output_dir = (
        configured_output
        if configured_output.is_absolute()
        else (Path(__file__).resolve().parent / configured_output).resolve()
    )
    input_csv = output_dir / "matched_record_level_data.csv"
    if not input_csv.is_file():
        raise FileNotFoundError(
            f"Missing {input_csv}. Run: python run_analysis.py --stage stats"
        )

    feature = str(cfg["feature"]["column"])
    seed = int(args.seed if args.seed is not None else cfg["project"]["seed"])
    iterations = int(
        args.bootstrap_iterations
        if args.bootstrap_iterations is not None
        else cfg["statistics"]["bootstrap_iterations"]
    )
    groups = tuple(str(group).upper() for group in args.groups)

    frame = pd.read_csv(input_csv)
    required = {"ecg_id", "label", args.latent, feature}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing required columns in {input_csv}: {sorted(missing)}")

    frame = frame[["ecg_id", "label", args.latent, feature]].dropna(subset=[args.latent, feature]).copy()
    frame["parsed_labels"] = frame["label"].map(parse_labels)
    frame["pure_group"] = frame["parsed_labels"].map(
        lambda labels: labels[0] if len(labels) == 1 and labels[0] in groups else np.nan
    )
    pure = frame.dropna(subset=["pure_group"]).copy()
    if pure.empty:
        examples = frame["label"].dropna().astype(str).head(10).tolist()
        raise ValueError(f"No pure groups were recognized. Example label values: {examples}")

    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for group in groups:
        subset = pure[pure["pure_group"] == group]
        n = len(subset)
        if n < 3:
            print(f"[warning] {group}: only {n} valid pure-label records; result set to NaN")
            rho = ci_low = ci_high = p_value = float("nan")
        else:
            x = subset[args.latent].to_numpy()
            y = subset[feature].to_numpy()
            result = stats.spearmanr(x, y)
            rho = float(getattr(result, "statistic", result.correlation))
            p_value = float(result.pvalue)
            ci_low, ci_high = bootstrap_spearman(x, y, iterations, rng)
        rows.append(
            dict(analysis="within_group", group=group, n=n, rho=rho,
                 ci_low=ci_low, ci_high=ci_high, p_value=p_value)
        )

    if pure["pure_group"].nunique() < 2:
        raise ValueError("At least two pure groups are required for the adjusted analysis.")
    rho_adjusted = adjusted_rho(pure, args.latent, feature)
    ci_low, ci_high = stratified_bootstrap_adjusted(
        pure, args.latent, feature, iterations, rng
    )
    # This p-value is for the correlation of rank residuals. The stratified
    # bootstrap CI is the primary uncertainty estimate for this sensitivity test.
    x_resid = residualize_on_group(pure[args.latent].to_numpy(), pure["pure_group"].to_numpy())
    y_resid = residualize_on_group(pure[feature].to_numpy(), pure["pure_group"].to_numpy())
    p_adjusted = float(stats.pearsonr(x_resid, y_resid).pvalue)
    rows.append(
        dict(analysis="class_adjusted", group="Pooled, adjusted for class", n=len(pure),
             rho=rho_adjusted, ci_low=ci_low, ci_high=ci_high, p_value=p_adjusted)
    )

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "class_conditional_z3_st.csv", index=False)
    pure.drop(columns="parsed_labels").to_csv(
        output_dir / "class_conditional_pure_records.csv", index=False
    )
    plot_results(
        results.dropna(subset=["rho", "ci_low", "ci_high"]),
        output_dir / "class_conditional_z3_st.png",
        args.latent,
        feature,
    )
    summary = {
        "input_records_with_valid_latent_and_feature": int(len(frame)),
        "pure_group_records": int(len(pure)),
        "pure_group_counts": {key: int(value) for key, value in pure["pure_group"].value_counts().items()},
        "latent": args.latent,
        "feature": feature,
        "bootstrap_iterations": iterations,
        "outputs": [
            "class_conditional_z3_st.csv",
            "class_conditional_pure_records.csv",
            "class_conditional_z3_st.png",
        ],
    }
    (output_dir / "class_conditional_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(results.to_string(index=False))
    print("[done] " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
