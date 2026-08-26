"""R3-C1 sensitivity analysis controlling ECGdeli lead-I T-wave amplitude.

This is a post-hoc analysis. It does not load or retrain the tcVAE model.
It reuses the matched record-level output from the primary analysis and joins
ECGdeli T_Amp_I by ecg_id.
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
    parser.add_argument("--latent", default="z3")
    parser.add_argument("--t-feature", default="T_Amp_I")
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
            items = text.strip("[](){}").replace("|", ",").replace(";", ",").split(",")
    return tuple(sorted({str(item).strip().strip("'\"").upper() for item in items if str(item).strip()}))


def result_statistic(result: object) -> float:
    return float(result.statistic if hasattr(result, "statistic") else result[0])


def percentile_ci(values: list[float], confidence: float) -> tuple[float, float]:
    alpha = 1.0 - confidence
    low, high = np.nanquantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def residualize(target: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(target)), covariates])
    fitted = design @ np.linalg.lstsq(design, target, rcond=None)[0]
    return target - fitted


def partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    continuous_covariates: list[np.ndarray],
    categorical_covariate: np.ndarray | None = None,
) -> tuple[float, float]:
    """Partial Spearman via residual correlation of rank-transformed variables."""
    if categorical_covariate is None:
        covariates = np.column_stack(
            [stats.rankdata(values, method="average") for values in continuous_covariates]
        )
        x_resid = residualize(stats.rankdata(x, method="average"), covariates)
        y_resid = residualize(stats.rankdata(y, method="average"), covariates)
        nuisance_parameters = covariates.shape[1]
    else:
        # Rank and residualize separately within each class, then pool the
        # residuals. This permits class-specific T-amplitude effects instead
        # of imposing one common slope across diagnostic groups.
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        levels = sorted(pd.unique(categorical_covariate))
        for level in levels:
            mask = categorical_covariate == level
            covariates = np.column_stack(
                [stats.rankdata(values[mask], method="average") for values in continuous_covariates]
            )
            x_parts.append(residualize(stats.rankdata(x[mask], method="average"), covariates))
            y_parts.append(residualize(stats.rankdata(y[mask], method="average"), covariates))
        x_resid = np.concatenate(x_parts)
        y_resid = np.concatenate(y_parts)
        nuisance_parameters = len(levels) * (len(continuous_covariates) + 1) - 1
    rho = result_statistic(stats.pearsonr(x_resid, y_resid))
    degrees_freedom = len(x) - nuisance_parameters - 2
    if degrees_freedom <= 0 or not np.isfinite(rho) or abs(rho) >= 1:
        p_value = 0.0 if abs(rho) == 1 else float("nan")
    else:
        t_value = rho * np.sqrt(degrees_freedom / (1.0 - rho * rho))
        p_value = float(2.0 * stats.t.sf(abs(t_value), degrees_freedom))
    return rho, p_value


def bootstrap_statistic(
    frame: pd.DataFrame,
    statistic_fn,
    iterations: int,
    confidence: float,
    rng: np.random.Generator,
    stratify: str | None = None,
) -> tuple[float, float]:
    estimates: list[float] = []
    if stratify is None:
        for _ in range(iterations):
            index = rng.integers(0, len(frame), size=len(frame))
            estimates.append(float(statistic_fn(frame.iloc[index])))
    else:
        strata = [part.reset_index(drop=True) for _, part in frame.groupby(stratify, sort=True)]
        for _ in range(iterations):
            sampled = []
            for part in strata:
                index = rng.integers(0, len(part), size=len(part))
                sampled.append(part.iloc[index])
            estimates.append(float(statistic_fn(pd.concat(sampled, ignore_index=True))))
    return percentile_ci(estimates, confidence)


def read_t_feature(feature_csv: Path, t_feature: str, minimum_count: int) -> pd.DataFrame:
    count_column = f"{t_feature}_count"
    header = pd.read_csv(feature_csv, nrows=0).columns.tolist()
    required = ["ecg_id", t_feature]
    missing = [column for column in required if column not in header]
    if missing:
        candidates = [column for column in header if column.startswith("T_Amp_")]
        raise KeyError(f"Missing {missing} in {feature_csv}; T amplitude candidates: {candidates}")
    usecols = required + ([count_column] if count_column in header else [])
    frame = pd.read_csv(feature_csv, usecols=usecols)
    if frame["ecg_id"].duplicated().any():
        raise ValueError("ECGdeli feature table contains duplicate ecg_id values.")
    if count_column in frame.columns:
        frame.loc[frame[count_column] < minimum_count, t_feature] = np.nan
    return frame


def plot_results(results: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = {
        "T_Amp_I vs ST_Elev_I": "T amplitude vs ST metric",
        "z3 vs T_Amp_I": "z3 vs T amplitude",
        "z3 vs ST_Elev_I (common sample)": "z3 vs ST metric",
        "z3 vs ST_Elev_I | T_Amp_I": "z3 vs ST metric | T amplitude",
        "z3 vs ST_Elev_I | T_Amp_I + class": "z3 vs ST metric | T amplitude + class",
    }
    plot = results.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot))
    colors = ["#7c3aed" if row.analysis == "partial_spearman" else "#0f766e" for row in plot.itertuples()]
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    for position, row in enumerate(plot.itertuples()):
        error = np.array([[row.rho - row.ci_low], [row.ci_high - row.rho]])
        ax.errorbar(
            row.rho, position, xerr=error, fmt="o", color=colors[position],
            ecolor=colors[position], capsize=3, linewidth=1.6, markersize=6,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{labels.get(row.comparison, row.comparison)} (n={row.n})" for row in plot.itertuples()])
    ax.set_xlabel("Correlation coefficient (95% bootstrap CI)")
    ax.set_title("Sensitivity analysis controlling lead-I T-wave amplitude")
    ax.grid(axis="x", alpha=0.22)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    analysis_dir = Path(__file__).resolve().parent
    paths = {
        key: Path(value) if Path(value).is_absolute() else (analysis_dir / value).resolve()
        for key, value in cfg["paths"].items()
    }
    output_dir = paths["output_dir"]
    matched_csv = output_dir / "matched_record_level_data.csv"
    feature_csv = paths["feature_csv"]
    if not matched_csv.is_file():
        raise FileNotFoundError(f"Missing primary output: {matched_csv}")
    if not feature_csv.is_file():
        raise FileNotFoundError(f"Missing ECGdeli feature table: {feature_csv}")

    st_feature = str(cfg["feature"]["column"])
    iterations = int(args.bootstrap_iterations or cfg["statistics"]["bootstrap_iterations"])
    confidence = float(cfg["statistics"]["confidence_level"])
    seed = int(args.seed if args.seed is not None else cfg["project"]["seed"])
    minimum_count = int(cfg["feature"].get("minimum_feature_count", 1))
    groups = tuple(str(group).upper() for group in args.groups)
    rng = np.random.default_rng(seed)

    matched = pd.read_csv(matched_csv)
    required = {"ecg_id", "label", args.latent, st_feature}
    missing = required - set(matched.columns)
    if missing:
        raise KeyError(f"Missing columns in {matched_csv}: {sorted(missing)}")
    t_features = read_t_feature(feature_csv, args.t_feature, minimum_count)
    frame = matched[["ecg_id", "label", args.latent, st_feature]].merge(
        t_features, on="ecg_id", how="left", validate="one_to_one"
    )
    complete = frame.dropna(subset=[args.latent, st_feature, args.t_feature]).copy()
    if len(complete) < 10:
        raise ValueError(f"Only {len(complete)} complete records; check {args.t_feature} and IDs.")

    z, st, t_amp = args.latent, st_feature, args.t_feature
    rows: list[dict] = []

    simple_specs = [
        (f"{t_amp} vs {st}", t_amp, st),
        (f"{z} vs {t_amp}", z, t_amp),
        (f"{z} vs {st} (common sample)", z, st),
    ]
    for comparison, x_column, y_column in simple_specs:
        result = stats.spearmanr(complete[x_column], complete[y_column])
        rho, p_value = result_statistic(result), float(result.pvalue)
        fn = lambda sample, xc=x_column, yc=y_column: result_statistic(stats.spearmanr(sample[xc], sample[yc]))
        ci_low, ci_high = bootstrap_statistic(complete, fn, iterations, confidence, rng)
        rows.append(dict(analysis="spearman", comparison=comparison, n=len(complete), rho=rho,
                         ci_low=ci_low, ci_high=ci_high, p_value=p_value))

    rho, p_value = partial_spearman(
        complete[z].to_numpy(), complete[st].to_numpy(), [complete[t_amp].to_numpy()]
    )
    fn_t = lambda sample: partial_spearman(
        sample[z].to_numpy(), sample[st].to_numpy(), [sample[t_amp].to_numpy()]
    )[0]
    ci_low, ci_high = bootstrap_statistic(complete, fn_t, iterations, confidence, rng)
    rows.append(dict(analysis="partial_spearman", comparison=f"{z} vs {st} | {t_amp}",
                     n=len(complete), rho=rho, ci_low=ci_low, ci_high=ci_high, p_value=p_value))

    complete["parsed_labels"] = complete["label"].map(parse_labels)
    complete["pure_group"] = complete["parsed_labels"].map(
        lambda labels: labels[0] if len(labels) == 1 and labels[0] in groups else np.nan
    )
    pure = complete.dropna(subset=["pure_group"]).copy()
    if pure["pure_group"].nunique() < 2:
        raise ValueError("Fewer than two pure diagnostic groups are available.")
    rho, p_value = partial_spearman(
        pure[z].to_numpy(), pure[st].to_numpy(), [pure[t_amp].to_numpy()], pure["pure_group"].to_numpy()
    )
    fn_joint = lambda sample: partial_spearman(
        sample[z].to_numpy(), sample[st].to_numpy(), [sample[t_amp].to_numpy()], sample["pure_group"].to_numpy()
    )[0]
    ci_low, ci_high = bootstrap_statistic(
        pure, fn_joint, iterations, confidence, rng, stratify="pure_group"
    )
    rows.append(dict(analysis="partial_spearman", comparison=f"{z} vs {st} | {t_amp} + class",
                     n=len(pure), rho=rho, ci_low=ci_low, ci_high=ci_high, p_value=p_value))

    results = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "t_wave_adjusted_correlations.csv", index=False)
    complete.drop(columns="parsed_labels", errors="ignore").to_csv(
        output_dir / "t_wave_adjusted_complete_cases.csv", index=False
    )
    plot_results(results, output_dir / "t_wave_adjusted_correlations.png")
    summary = {
        "records_in_primary_matched_table": int(len(matched)),
        "records_with_valid_primary_st": int(matched[st].notna().sum()),
        "complete_cases_z3_st_t_amp": int(len(complete)),
        "pure_group_complete_cases": int(len(pure)),
        "pure_group_counts": {key: int(value) for key, value in pure["pure_group"].value_counts().items()},
        "latent": z,
        "st_feature": st,
        "t_wave_covariate": t_amp,
        "bootstrap_iterations": iterations,
        "note": "Partial Spearman correlations are residual correlations of rank-transformed variables; the joint model ranks and adjusts for T amplitude separately within each diagnostic class before pooling residuals.",
    }
    (output_dir / "t_wave_adjusted_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(results.to_string(index=False))
    print("[done] " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
