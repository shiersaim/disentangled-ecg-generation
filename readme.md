# Disentangled Conditional Generation of ECG Signals with Interpretable Latent Factors

This repository contains the implementation and supplementary analyses for “Disentangled Conditional Generation of ECG Signals with Interpretable Latent Factors,” accepted by Computer Methods and Programs in Biomedicine.

**Revision update (July 2026).** In addition to the main framework and its original evaluation pipeline, this repository includes supplementary analyses and benchmarks added during revision. These are organized under `revision_experiments/`, including VAE comparison experiments, clinical-metric association analyses, flow-semantic validation, and generative baseline comparisons.

---

## Overview

We propose a two-stage ECG modeling framework that combines disentangled representation learning with conditional generation:

1. **Stage 1 — Disentangled representation learning**: A β-TCVAE with a Transformer framework learns an axis-aligned latent space in an unsupervised manner.
2. **Stage 2 — Conditional generation**: A latent-space conditional normalizing flow is trained on top of the frozen encoder/decoder to reshape prior samples in a class-conditioned manner, mitigating the generative collapse induced by strong disentanglement constraints.

---

## Repository Structure

```
├── model/
│   ├── bVAE.py            # Base VAE with FiLM-conditioned decoder
│   ├── tcVAE.py           # β-TCVAE loss (MI / TC / DW-KL decomposition)
│   ├── coders.py          # Transformer encoder and decoder 
│   ├── blocks.py          # Shared building blocks 
│   └── flow_module.py     # Conditional normalizing flow (DimWiseAffine + AffineCoupling)
├── data/
│   └── dataset.py         # Multi-source ECG dataset loader (PTB-XL, MIT-BIH, ECGSYN)
├── eval/
│   ├── exp_disen.py       # Disentanglement evaluation pipeline (MIG / R² / DCI)
│   ├── exp_gen.py         # Generative evaluation pipeline(Fake-Train / Fake-Test)
│   ├── mig.py             # MIG computation with adaptive binning
│   ├── R2.py              # R² and SAP analysis
│   ├── J.py               # Jacobian-based temporal sensitivity analysis
│   ├── tools.py           # Shared evaluation utilities
│   ├── visual.py          # Latent traversal and scatter visualizations
│   └── eval_pca.py        # PCA visualization for latent and signal spaces
├── results/
│   ├── eval_disen_visual.ipynb   # Disentanglement visualization
│   ├── eval_gen_IN.ipynb         # Generative evaluation — PTB-XL (in-domain)
│   └── eval_gen_OUT.ipynb        # Generative evaluation — MIT-BIH (out-of-domain, flow fine-tune)
├── train/
│   ├── tcVAE_train.py     # Stage 1: β-TCVAE training
│   └── flow_train.py      # Stage 2: conditional flow training
├── revision_experiments/
│   ├── vae_comparison/                 # Stage-1 VAE baseline comparisons
│   ├── clinical_metric_exploration/    # Latent–clinical metric association analyses
│   ├── flow_semantic_preservation/     # Flow semantic-preservation analyses
│   └── generative_baseline_comparison/ # Supplementary generative baselines
└── utils/
    ├── globalZS.py        # Global z-score normalization
    ├── callbacks.py       # Training callbacks
    └── tools.py           # Seeding, model loading, and configuration utilities
```

---

## Requirements

### Validated environment

The reported experiments were run on Windows with the following environment:

- Python 3.8.16
- PyTorch 1.9.1 with CUDA 11.1 (`torch==1.9.1+cu111`)
- cuDNN 8.0.5
- NVIDIA GeForce RTX 3090 (24 GB)
- NVIDIA driver 576.28

Create the environment and install the pinned dependencies:

```bash
conda create -n tcvae python=3.8.16
conda activate tcvae
pip install -r requirements.txt
```

An NVIDIA GPU is recommended for model training. The CUDA-enabled PyTorch
wheel is resolved through the PyTorch package index specified in
`requirements.txt`.

---

## Datasets

Three datasets are used. They must be preprocessed into per-beat `.pt` segment files before training.

| Dataset | Role | Access |
|---|---|---|
| PTB-XL | Primary training + in-domain evaluation | [physionet.org/content/ptb-xl](https://physionet.org/content/ptb-xl/1.0.3/) |
| ECGSYN | Auxiliary training + cross-domain evaluation | [physionet.org/content/ecgsyn](https://physionet.org/content/ecgsyn/) |
| MIT-BIH | Out-of-domain evaluation only | [physionet.org/content/mitdb](https://physionet.org/content/mitdb/1.0.0/) |

**Preprocessing.** All signals are bandpass filtered (5–40 Hz), segmented at ±200/400 ms around R-peaks, resampled to 250 Hz, and z-score normalized using training set statistics. Place preprocessed data under `./data/`:

```
data/
├── ptbxl/          # strat_fold-based splits; folds 1–8 train, 9 test, 10 eval
├── ecgsyn/         # synthetic dataset with ground-truth morphology parameters
└── mitbih/         # used for out-of-domain evaluation only
```

Dataset path entries in `train/tcVAE_train.py` and `train/flow_train.py` should be updated to match your local layout.

---

## Training

### Stage 1 — β-TCVAE

```bash
python train/tcVAE_train.py
```
### Stage 2 — Conditional Flow

```bash
python train/flow_train.py
```
---

## Evaluation

### Disentanglement (MIG, R²)

```python
from eval.exp_disen import Experiment

eval_dataset, _ = load_datasets(["./data/..."], use="eval",
                                 label_use="no", transform=global_norm)

runner = Experiment(model=model, device=device)
scores = runner.run(
    datasets=eval_dataset,
    dataset_name="cross",
    save_dir="./results/disen_cross",
)
```

Evaluation can cover three dataset settings:
- **In-domain**: PTB-XL eval fold (fold 10), `dataset_name="in"`
- **Cross-domain**: ECGSYN with ground-truth morphology factors, `dataset_name="cross"`
- **Out-of-domain**: MIT-BIH (zero-shot; encoder/decoder not fine-tuned), `dataset_name="out"`

### Generative Quality (Fake-Train / Fake-Test)
```python
from eval.exp_gen import Exp_real
from model.flow_module import ConditionalFlow

flow = ConditionalFlow(latent_dim=8, label_dim=6, n_coupling=5)
flow.load_state_dict(torch.load("./outputs_flow/YOUR_FLOW_DIR/flow_best.pt"))

runner = Exp_real(tcvae=model, flow=flow, dataset=eval_dataset,
                  save_dir="./results/gen")

fidelity, diversity = runner.fake_train(mode="flow")
```
The full pipeline including prior sampling, flow-based generation, and classifier-based fidelity/diversity metrics.

Fidelity and diversity are evaluated via an SVM-based Fake-Train/Fake-Test protocol:
- **Fidelity**: Real-SVM trained on real data predicts fake samples
- **Diversity**: Fake-SVM trained on fake data predicts real samples

---

## Notes

- The encoder is **unconditional**: class labels are never passed to the encoder during training, preserving the unsupervised disentanglement objective.
- The flow module is trained with the encoder and decoder **frozen**; it operates exclusively at generation time.
- For out-of-domain (MIT-BIH) generation, only the flow module is fine-tuned; encoder and decoder weights are transferred directly from PTB-XL training.
- Random seeds should be set immediately before stochastic evaluation steps (not only at script top) to ensure reproducible metrics.

---

## Citation

If you use this code, please cite this software repository using the metadata
in [`CITATION.cff`](CITATION.cff). Citation details for the associated paper
will be added once its final bibliographic information is available.

---

## License

The original code in this repository is released under the [MIT License](LICENSE).
Third-party components, including the adapted SSSD-ECG and conditional WaveGAN*
baseline code, remain subject to their respective license terms and attribution
notices. The ECG datasets are not redistributed; users must comply with the
applicable terms of their original providers.
