# Clinical Metric Exploration

This directory contains exploratory analyses added during revision to examine
the relationship between tcVAE latent variables and external ECG morphology
measurements.

## Analyses

The primary analysis aggregates latent representations at the ECG-record level
in the PTB-XL held-out set and matches them to the continuous lead-I ST metric
`ST_Elev_I` provided by PTB-XL+ ECGdeli. For each latent dimension, the script
calculates a Spearman correlation and a bootstrap 95% confidence interval.

Two sensitivity analyses are also provided:

- class-conditional analyses within diagnostic superclasses; and
- an analysis adjusting for lead-I T-wave amplitude.

These analyses are intended to clarify the morphology-level interpretability
boundary of the latent representation.

> `ST_Elev_I` is a continuous lead-I ST morphology measurement, not a clinical
> diagnostic threshold. These analyses are exploratory associations and do not
> establish diagnostic rules or clinical decision support.

## Files

- `run_analysis.py`: primary analysis pipeline;
- `run_class_conditional.py`: class-conditional sensitivity analysis;
- `run_t_wave_adjusted.py`: sensitivity analysis adjusting for T-wave amplitude;
- `config.yaml`: analysis configuration.

## Usage

Before running the analysis, update `config.yaml` with local paths to the
trained model, data, and ECGdeli feature table.

```bash
python run_analysis.py --stage all
```

After the primary analysis has completed, the sensitivity analyses can be run
with:

```bash
python run_class_conditional.py
python run_t_wave_adjusted.py
```

This repository does not include PTB-XL data, ECGdeli feature tables, or
trained model weights.
