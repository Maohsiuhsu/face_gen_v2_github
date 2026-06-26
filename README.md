# Face Generation V2 GitHub Release

This repository provides an inference-ready face generation pipeline for identity-aware face synthesis and de-identification experiments.  
It includes generation scripts, training scripts, model weights, generated sample results, LPIPS evaluation tools, and an additional MicroViT model package.

The repository is organized for academic research use and is intended to allow users to reproduce the generation results using the provided weights.

---

## Overview

This project focuses on controllable face generation under two experimental settings:

1. **Identity-preserving generation**  
   Generates face images while preserving identity-related features from the source image.

2. **De-identification generation**  
   Generates anonymized face images while reducing identity similarity and maintaining visual quality.

The provided repository contains the required inference scripts and model files for generating results without retraining the full model.

---

## Repository Structure

```text
face_gen_v2_github/
├── 2C.py
├── 2C.sh
├── prompt_learner.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── gen_dataset/
│   ├── H200_2_deid042/
│   │   ├── controls/
│   │   └── generated/
│   │
│   └── H200_best/
│       ├── controls/
│       └── generated/
│
├── LPIPS/
│   ├── face.py
│   └── face.sh
│
├── model_weights/
│   └── H200_syncflip/
│       ├── checkpoint-30000/
│       ├── face_lora_prompt_multicontrol/
│       └── training_args.json
│
├── microvit_v1/
│   ├── args.yaml
│   ├── microvit_arch.yaml
│   ├── model_best.pth.tar
│   ├── model_structure.yaml
│   └── summary.csv
│
└── train/
    ├── face_landmarker.task
    ├── train_face_h200.py
    └── train_face_h200.sh
```

---

## Main Files

| File / Folder | Description |
|---|---|
| `2C.py` | Main generation script for identity-aware and de-identification face generation. |
| `2C.sh` | Shell script for running the generation pipeline. |
| `prompt_learner.py` | Prompt learning and prompt-control module. |
| `requirements.txt` | Python package dependencies. |
| `gen_dataset/` | Example generated results and corresponding control images. |
| `LPIPS/` | LPIPS-based perceptual similarity evaluation scripts. |
| `model_weights/H200_syncflip/` | Main generation model weights and training configuration. |
| `microvit_v1/` | MicroViT model files and configuration. |
| `train/` | Training-related scripts and face landmarker model. |

---

## Environment Setup

A conda environment is recommended.

```bash
conda create -n face python=3.10 -y
conda activate face
```

Install the required packages:

```bash
pip install -r requirements.txt
```

If CUDA-related packages need to match your server environment, please install the proper PyTorch version according to your CUDA version before installing the remaining dependencies.

---

## Required Model Files

The following files and folders are required for inference:

```text
model_weights/H200_syncflip/checkpoint-30000/
model_weights/H200_syncflip/face_lora_prompt_multicontrol/
model_weights/H200_syncflip/training_args.json
train/face_landmarker.task
microvit_v1/model_best.pth.tar
```

Please make sure these files exist before running the generation script.

---

## Quick Start: Run Face Generation

Activate the environment:

```bash
conda activate face
```

Move to the repository root:

```bash
cd face_gen_v2_github
```

Run the generation script:

```bash
bash 2C.sh
```

or run the Python script directly:

```bash
python 2C.py
```

Before running, please check and modify the paths in `2C.sh` if necessary, especially:

```text
input image directory
output image directory
model checkpoint path
LoRA / prompt-control path
face landmarker path
CUDA_VISIBLE_DEVICES
```

---

## Example Output Folders

Generated examples are stored in:

```text
gen_dataset/H200_best/generated/
gen_dataset/H200_2_deid042/generated/
```

Control images are stored in:

```text
gen_dataset/H200_best/controls/
gen_dataset/H200_2_deid042/controls/
```

Recommended interpretation:

| Folder | Meaning |
|---|---|
| `H200_best` | Identity-preserving or best-quality generation results. |
| `H200_2_deid042` | De-identification generation results. |
| `controls` | Control images used during generation. |
| `generated` | Final generated outputs. |

---

## LPIPS Evaluation

The LPIPS evaluation scripts are located in:

```text
LPIPS/
```

Run:

```bash
cd LPIPS
bash face.sh
```

or:

```bash
python face.py
```

Please check the input and output paths in `LPIPS/face.sh` or `LPIPS/face.py` before running the evaluation.

---

## MicroViT Model

The `microvit_v1/` folder contains the MicroViT model package:

```text
microvit_v1/
├── args.yaml
├── microvit_arch.yaml
├── model_best.pth.tar
├── model_structure.yaml
└── summary.csv
```

These files are included to support the related model component used in the experimental pipeline.

---

## Optional: Training

Training-related files are placed in:

```text
train/
```

To run the training script:

```bash
bash train/train_face_h200.sh
```

The main training file is:

```text
train/train_face_h200.py
```

Before training, please check the dataset paths, output paths, pretrained model paths, and GPU settings in the shell script.

---

## Notes

- This repository is prepared as an inference-ready release.
- The provided weights are intended for generating results without full retraining.
- Please check all absolute paths before running the scripts.
- If the code is moved to a different server, update the paths in `.sh` files accordingly.
- Python cache folders such as `__pycache__/` are not required and should not be uploaded.
- Large intermediate training cache files are not necessary for inference.
- Generated sample images are included only for demonstration and verification.

---

## Suggested Workflow

```bash
# 1. Clone the repository
git clone <repository_url>
cd face_gen_v2_github

# 2. Create and activate environment
conda create -n face python=3.10 -y
conda activate face

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run generation
bash 2C.sh

# 5. Optional: Run LPIPS evaluation
cd LPIPS
bash face.sh
```

---

## Academic Use

This project is intended for academic research and experimental evaluation of privacy-preserving face generation.  
If this repository or its related results are used in publications, please cite or acknowledge the related works and original model sources.
