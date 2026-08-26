# VAE Comparison Experiments

This directory contains Stage-1 representation-learning comparisons between
FactorVAE, DIP-VAE-II, and AnnealedVAE. The three methods share the project's
existing data pipeline, encoder, decoder, and training protocol; only the VAE
objective or training procedure differs.

## Contents

- `factorVAE.py`, `dipVAE.py`, `annealedVAE.py`: model objectives
- `*_train.py`: training entry point for one supplied configuration
- `training_common.py`, `train_cli.py`: shared training utilities
- `run_vae_comparison.py`: serial launcher for all formal configurations

## Run

Supply one or more training-data directories, then run:

```bash
python supplementary_experiments/vae_comparison/run_vae_comparison.py \
  --train-data /path/to/training_segments_1 /path/to/training_segments_2
```

Evaluation uses the project's common evaluation workflow. 

## References

- Kim and Mnih. *Disentangling by Factorising*. ICML, 2018.
- Kumar, Sattigeri, and Balakrishnan. *Variational Inference of Disentangled
  Latent Concepts from Unlabeled Observations*. ICLR, 2018.
- Burgess et al. *Understanding disentangling in beta-VAE*. 2018.
