# Conditional WaveGAN Baseline

This directory contains the five-class conditional WaveGAN* baseline used for
the generative-quality comparison added during revision.

The implementation adapts the conditional WaveGAN* baseline released with
SSSD-ECG to the five PTB-XL diagnostic superclasses used in this study:

```text
NORM, MI, STTC, CD, HYP
```

The model generates continuous eight-lead ECG records. Generated records are
then converted into lead-I beat pools and evaluated with the same Fake-Test and
Fake-Train pipeline used for the proposed tcVAE-flow model.

## Files

- `models.py`: conditional WaveGAN* generator and critic;
- `data.py`: five-class PTB-XL cache loader;
- `train.py`: WGAN-GP training script;
- `generate.py`: class-balanced continuous ECG generation;
- `build_wavegan_beat_pool.py`: conversion of generated records into an
  evaluation beat pool;
- `wavegan_baseline_eval.py`: evaluation with the shared Fake-Test/Fake-Train
  pipeline;
- `utils.py`: training and generation utilities;
- `wavegan_training_diagnostics.ipynb`: an inspectable report of the exported
  training trajectory, evaluation-pool provenance, and five-seed endpoint
  evaluation. Its saved outputs document the reported run; local artifacts are
  required only when re-executing its cells.

## Usage

First train the model using a local, training-split-only PTB-XL cache. The
cache is prepared outside this directory from the PTB-XL training partition
using the same five diagnostic superclasses as this study; it is not produced
by the WaveGAN training script. `--cache-dir` must contain the following
memory-mapped NumPy arrays:

```text
ptbxl_train_data.npy     # [N, 12, 1000] ECG records
ptbxl_train_labels.npy   # [N, 5] multi-hot labels in NORM, MI, STTC, CD, HYP order
```

The loader selects the eight leads used by the WaveGAN baseline (`I`, `III`,
`aVL`, `aVR`, `aVF`, `V1`, `V2`, `V6`) from each cached 12-lead record.

```bash
python -m waveGAN.train \
  --cache-dir /path/to/cache \
  --output-dir /path/to/wavegan_output
```

Generate class-balanced continuous ECG records from a trained checkpoint. In
the reported comparison, `--num-per-class 500` means **500 independently
generated continuous records for each class** (2,500 records in total), with
a fresh latent-noise draw for every record. It does not mean generating a
small number of long records and treating many overlapping or repeatedly
extracted beat windows from them as 500 samples.

```bash
python -m waveGAN.generate \
  --checkpoint /path/to/checkpoint.pt \
  --output /path/to/generated_records.npz \
  --num-per-class 500
```

Convert those independently generated records into a common beat-level
evaluation pool. Beat segmentation is performed only after record-level
generation, so the multiple detected beats from each record are retained as
the downstream evaluation pool rather than being mistaken for independently
generated long ECG records:

```bash
python build_wavegan_beat_pool.py \
  --input /path/to/generated_records.npz \
  --preprocess-root /path/to/preprocessing_code \
  --real-svm /path/to/real_svm.joblib
```

Evaluate the beat pool using the common Fake-Test/Fake-Train pipeline:

```bash
python wavegan_baseline_eval.py \
  --pool /path/to/wavegan_beat_pool.npz \
  --tcvae-run-dir /path/to/tcvae_run \
  --flow-checkpoint /path/to/flow_checkpoint.pt \
  --real-svm /path/to/real_svm.joblib \
  --dataset-eval-in /path/to/evaluation_data
```

To re-execute the diagnostics notebook, point it to a local export of the
training artifacts:

```bash
export WAVEGAN_DIAGNOSTICS_DIR=/path/to/training_results2000
```

## Notes

This repository does not include PTB-XL data, preprocessing caches, trained
model checkpoints, generated ECG records, or evaluation outputs. Attribution
for the upstream conditional WaveGAN* baseline is provided in `NOTICE.md`.
