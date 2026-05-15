# When to Abstain?

This repository contains the core code used for the thesis **When to Abstain? Likelihood-Based Selective Prediction for Real-Time Myoelectric Control**.

The code covers the three datasets used in the thesis:

- **Hyser 1DOF** — regression
- **SGT multi-DOF** — regression
- **ContinuousTransitions** — classification

It includes the training scripts for the baseline models and Glow models, plus the analysis scripts used to generate the main figures and appendix statistics. A few exploratory scripts used during development are not included.

## Setup

Create an environment and install the dependencies:

```bash
pip install -r requirements.txt
```

The experiments were run on an NVIDIA RTX 3080. The scripts can run on CPU, but the Glow models are much slower without a GPU.

## Datasets

The datasets are not included in this repository. They must be downloaded or requested separately.

### Hyser 1DOF

Hyser 1DOF is from Jiang et al. (2021), IEEE TNSRE, doi: `10.1109/TNSRE.2021.3082551`.

Expected layout:

```text
hyser_1dof/
├── subject01_session1/
├── subject01_session2/
├── subject02_session1/
└── ... through subject20_session2/
```

### SGT multi-DOF

The SGT dataset is from Morrell et al. (2025), IEEE TNSRE, doi: `10.1109/TNSRE.2025.3567245`.

The dataset is not publicly distributed with this repository. If you have access, the expected layout is:

```text
sgt/
├── subject-001/
│   ├── within-sgt/
│   └── combined-sgt/
└── ... through subject-016/
```

Some copies of the dataset place the subject folders inside a `current/` subfolder. The scripts accept either layout.

### ContinuousTransitions

ContinuousTransitions is from Raghu et al. (2023), IEEE JBHI, doi: `10.1109/JBHI.2023.3316663`.

Expected layout:

```text
ContinuousTransitions/
├── P02.hdf5
├── P03.hdf5
└── ... through P47.hdf5
```

P16 and P24 are absent in the dataset, giving 43 subjects in total.

## Checking the data folders

After downloading the datasets, run:

```bash
HYSER_DATASET_DIR=/path/to/hyser_1dof \
CT_DATASET_DIR=/path/to/ContinuousTransitions \
SGT_DATASET_DIR=/path/to/sgt \
python prepare_data.py
```

This only checks the folder structure. It does not download or modify the data.

## Running the experiments

Set `RESULTS_ROOT` to the folder where outputs should be saved. Each script also reads a dataset-specific environment variable.

The feature mode is controlled with `FEATURE_MODE=HTD` or `FEATURE_MODE=WENG`. Run each training script once for each feature mode.

### 1. Baselines

```bash
FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results HYSER_DATASET_DIR=/path/to/hyser_1dof python hyser_baseline.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results HYSER_DATASET_DIR=/path/to/hyser_1dof python hyser_baseline.py

FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results SGT_DATASET_DIR=/path/to/sgt python sgt_baseline.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results SGT_DATASET_DIR=/path/to/sgt python sgt_baseline.py

FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results CT_DATASET_DIR=/path/to/ContinuousTransitions python ct_baseline.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results CT_DATASET_DIR=/path/to/ContinuousTransitions python ct_baseline.py
```

The baseline scripts save per-subject predictions, targets, and summary JSON files.

### 2. Glow models

```bash
FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results HYSER_DATASET_DIR=/path/to/hyser_1dof python hyser_glow.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results HYSER_DATASET_DIR=/path/to/hyser_1dof python hyser_glow.py

FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results SGT_DATASET_DIR=/path/to/sgt python sgt_glow.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results SGT_DATASET_DIR=/path/to/sgt python sgt_glow.py

FEATURE_MODE=HTD RESULTS_ROOT=/path/to/results CT_DATASET_DIR=/path/to/ContinuousTransitions python ct_glow.py
FEATURE_MODE=WENG RESULTS_ROOT=/path/to/results CT_DATASET_DIR=/path/to/ContinuousTransitions python ct_glow.py
```

For Hyser and SGT, the Glow scripts save both:

- `nll_test.npy` — true-target NLL, used only as an offline diagnostic
- `nll_pred_test.npy` — prediction-NLL, used for the corrected deployable rejection analysis

For ContinuousTransitions, the Glow scripts save class predictions, targets, all class NLLs, and the NLL-margin values used for rejection.

### 3. Analysis

After running both feature modes for baselines and Glow:

```bash
RESULTS_ROOT=/path/to/results ANALYSIS_ROOT=/path/to/analysis_outputs python hyser_analysis.py
RESULTS_ROOT=/path/to/results ANALYSIS_ROOT=/path/to/analysis_outputs python sgt_analysis.py
RESULTS_ROOT=/path/to/results ANALYSIS_ROOT=/path/to/analysis_outputs python ct_analysis.py
```

The analysis scripts save figures and CSV files under:

```text
analysis_outputs/
├── figures/
│   ├── hyser/
│   ├── sgt/
│   └── ct/
```

The CSV files in the `statistics/` folders are the ones used for the appendix tables and fixed operating-point comparisons.

## Approximate runtime

Approximate runtime on the RTX 3080 used for the thesis:

| Dataset | Baselines, one feature set | Glow, one feature set |
|---|---:|---:|
| Hyser 1DOF | about 10 min | 4--6 h |
| SGT multi-DOF | about 2 min | about 30 min |
| ContinuousTransitions | about 20 min | 3--4 h |

Full reproduction across all datasets and both feature sets takes roughly one to two days, depending on hardware.

## Notes

The code is organized around the final thesis analyses. Some paths, dataset access, and runtimes will vary by local setup. The datasets are not redistributed here.

A few exploratory scripts used during development are not included.
