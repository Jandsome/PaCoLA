# PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities

## Overview

This repository provides the official implementation of **PaCoLA**, a parameter-efficient framework for visual recognition with missing modalities. PaCoLA introduces paired-prototype completion to recover missing-modality features, counterfactual modality calibration to preserve recognition behavior, and shared-specific branch decoupling to guide low-rank adaptation. Experiments cover MM-IMDb, Food-101, and Hateful Memes under text-missing, image-missing, and mixed-missing settings.

<img width="1516" height="655" alt="image" src="https://github.com/user-attachments/assets/30fac2a6-c270-43dd-9800-343e126336e1" />


## Installation

We recommend using [uv](https://docs.astral.sh/uv/) to set up the environment. Install it first if needed:

```bash
pip install uv
```

Then clone the repository and install the dependencies:

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/PaCoLA.git
cd PaCoLA

uv python install 3.12.13
uv venv --python 3.12.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Data Preparation

Download and organize the datasets as described in [`DATA.md`](DATA.md). Set `DATA_ROOT` to the parent directory containing `Food101/`, `hateful_memes/`, and `mmimdb/`, then preprocess each dataset:

```bash
export DATA_ROOT=/path/to/datasets

bash scripts/preprocess.sh food101 "$DATA_ROOT"
bash scripts/preprocess.sh hatememes "$DATA_ROOT"
bash scripts/preprocess.sh mmimdb "$DATA_ROOT"
```

## Training and Evaluation

Each command trains the specified configuration and runs its post-training evaluation. The repository provides 27 configurations covering three datasets, three missing-modality patterns, and missing ratios of 50%, 70%, and 90%.

```bash
export DATA_ROOT=/path/to/datasets

# Train on Hateful Memes
bash scripts/train_and_evaluate.sh hatememes_both_r07 "$DATA_ROOT" 0

# Train on MM-IMDb
bash scripts/train_and_evaluate.sh mmimdb_both_r07 "$DATA_ROOT" 0

# Train on Food-101
bash scripts/train_and_evaluate.sh food101_both_r07 "$DATA_ROOT" 0

# Run all 27 configurations sequentially
for config in configs/reproduction/*.yaml; do
    name="$(basename "${config}" .yaml)"
    bash scripts/train_and_evaluate.sh \
        "${name}" \
        "$DATA_ROOT" \
        0 \
        "outputs/reproduction_27/${name}"
done
```

This release does not include trained PaCoLA checkpoints. The commands above train and evaluate each configuration.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{ji2027pacola,
  title     = {PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities},
  author    = {Ji, Yuqi and Ke, Junjie and Zhang, Kaifan and Liu, Jun and Han, Bo and He, Lihuo and Zheng, Yu and Li, Jie and Zhao, Sicheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [MoRA](https://github.com/Tree-Shu-Zhao/MoRA) for publicly releasing their paper and implementation, which served as an important baseline and reference for our work.
