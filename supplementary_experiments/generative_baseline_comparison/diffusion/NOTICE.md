# Third-Party Attribution and Data Access

This directory evaluates externally supplied, pre-generated ECG records from
the conditional SSSD-ECG baseline. It does not redistribute the external data
bundle or reproduce the upstream diffusion-model training implementation.

- Upstream SSSD-ECG code, documentation, and citation guidance:
  [AI4HealthUOL/SSSD-ECG](https://github.com/AI4HealthUOL/SSSD-ECG)
- Official SSSD-ECG Release 1.1 archive containing the pre-generated bundle:
  [Zenodo record 7551714](https://zenodo.org/record/7551714) or
  [direct archive download](https://zenodo.org/records/7551714/files/AI4HealthUOL/SSSD-ECG-V1.1.zip?download=1)
- Original PTB-XL data used by the upstream project for its ECG experiments:
  [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)

Release 1.1 generates synthetic 12-lead ECGs conditioned on the 71 ECG
statements in PTB-XL. This repository maps those released statement labels to
the five official PTB-XL diagnostic superclasses only for the study's
five-class evaluation. Users must obtain the external bundle through the
official archive and comply with the applicable upstream terms.
