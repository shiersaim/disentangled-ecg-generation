# SSSD-ECG Diffusion Baseline

This directory contains the evaluation adapter used for the SSSD-ECG
conditional-diffusion baseline in the revision experiments. It does not train
or reimplement the diffusion model.

## Baseline source and rationale

We evaluated the pre-generated PTB-XL-style ECG records supplied with the
SSSD-ECG project rather than retraining the diffusion model locally. This
choice evaluates the baseline artifacts released by its original authors and
avoids introducing implementation, compute-budget, or stochastic-training
differences from a separate re-training run. The external data bundle and its
original implementation are referenced in `NOTICE.md`.

The released SSSD-ECG records are conditioned on the 71 SCP-ECG statements
used by PTB-XL. For this study's five-class comparison, those 71 statement
columns are mapped to the PTB-XL diagnostic superclasses (`NORM`, `STTC`,
`MI`, `HYP`, and `CD`) using the official `scp_statements.csv` fields
`diagnostic` and `diagnostic_class`. Only records assigned to exactly one of
these five superclasses are retained. Thus, the five-class mapping follows the
PTB-XL label definition rather than a post-hoc reassignment of SSSD samples.

The supplied records are converted to the same beat-level representation used
in this study: lead I is resampled from 100 Hz to 500 Hz, processed by the
shared R-peak/beat-extraction pipeline, converted to 250-sample beats, and
normalized with the fixed real-training-set statistics. No SSSD-ECG record,
checkpoint, or generated beat pool is redistributed here.

## Files

- `build_sssd_beat_pool.py`: converts the externally supplied continuous
  SSSD-ECG records into a traceable, locally generated beat pool;
- `sssd_baseline_eval.py`: evaluates that pool over five fixed seeds using the
  Fake-Test/Fake-Train classifier protocol;
- `sssd_baseline_results.ipynb`: read-only report of the five-seed SSSD result
  files;
- `NOTICE.md`: upstream implementation and external-data attribution.

## Usage

The beat-pool construction step requires `neurokit2` in addition to the
repository's standard Python environment.

Build a local beat pool. The external SSSD bundle must contain `data/` and
`labels/` arrays for the provided PTB-XL-style splits. PTB-XL is used only to
verify the fixed 71-statement-to-five-superclass mapping.

```bash
python build_sssd_beat_pool.py \
  --sssd-root /path/to/external_sssd_bundle \
  --ptbxl-root /path/to/ptb-xl \
  --real-svm /path/to/real_svm.joblib \
  --out-dir /path/to/local_sssd_cache
```

Evaluate the generated beat pool. `--real-reference` is an external NPZ with
standardized real evaluation beats stored as `X` and `y`; it is used only for
the Fake-Train-to-real portion of the shared evaluation protocol.

```bash
python sssd_baseline_eval.py \
  --pool /path/to/local_sssd_cache/sssd_beat_pool.npz \
  --real-reference /path/to/real_evaluation_beats.npz \
  --real-svm /path/to/real_svm.joblib \
  --out-dir /path/to/local_sssd_results
```
