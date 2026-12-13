# Installation & Deployment Guide

This guide explains how to configure the three isolated Python environments and third-party upstream tools required for full end-to-end WSI inference (`src/inference/run_pipeline.py`).

## 1. Isolated Conda Environments

| Environment | Purpose | Python | Key Packages | Requirements File |
|---|---|---|---|---|
| `TLS` | Tiling, Virchow2 packing, Stage-1 & Stage-2 training/inference, GeoJSON export | 3.11 | `torch==2.10.0`, `timm==1.0.26`, `openslide-python`, `shapely` | `envs/requirements-tls.txt` |
| `grandqc` | Step 1 tissue & artifact segmentation (GrandQC) | 3.10 | `torch==2.0.1+cu118`, `timm==0.4.12`, `segmentation-models-pytorch==0.3.1`, `pillow==10.4.0` | `envs/requirements-grandqc.txt` |
| `tumour` | Step 6 external tumour segmentation (`5 µm/px`) | 3.9 | `torch==1.11.0+cu113`, `timm==0.4.12`, `segmentation-models-pytorch==0.2.1` | `envs/requirements-tumour.txt` |

> **System dependency**: Install `openslide` (`libopenslide0` / `openslide-tools`) via your OS package manager before installing `openslide-python`.

### Environment Creation Example

```bash
# 1. Core TLS environment
conda create -n TLS python=3.11 -y
conda run -n TLS pip install -r envs/requirements-tls.txt

# 2. GrandQC environment (PyTorch cu118 index required for torch==2.0.1+cu118)
conda create -n grandqc python=3.10 -y
conda run -n grandqc pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
    -r envs/requirements-grandqc.txt

# 3. Tumour segmentation environment (PyTorch cu113 index required for torch==1.11.0+cu113)
conda create -n tumour python=3.9 -y
conda run -n tumour pip install --extra-index-url https://download.pytorch.org/whl/cu113 \
    -r envs/requirements-tumour.txt
```

## 2. Third-Party Upstream Tools & Known Compatibility Notes

### 2.1 Virchow2 (`paige-ai/Virchow2`)
- Request access on Hugging Face and download `pytorch_model.bin` (`~2.4 GB`).
- Point `virchow_ckpt` in `configs/pipeline.yaml` (or env var `VIRCHOW2_CKPT`) to this file.

### 2.2 GrandQC (`cpath-ukk/grandqc`)
- Clone the official repository and download its pretrained tissue and artifact models into `01_WSI_inference_OPENSLIDE_QC/`.
- Point `grandqc_dir` in `configs/pipeline.yaml` to `.../01_WSI_inference_OPENSLIDE_QC`.
- **Offline encoder cache**: If running without internet access, place `tf_efficientnet_b0_aa-827b6e33.pth` into a directory referenced by `grandqc_encoder_cache`; the driver copies it automatically into `~/.cache/torch/hub/checkpoints/`.
- **Pillow compatibility**: GrandQC's tissue mask (`*_MASK.png`) is saved as `I;16`, which newer Pillow versions cannot directly resize. `src/inference/run_pipeline.py` automatically converts it losslessly to `L` mode before invoking `main.py`, requiring zero edits to GrandQC source code.
- **GPU binding**: GrandQC scripts default to `cuda:0`; the driver isolates the selected `--gpu` automatically via `CUDA_VISIBLE_DEVICES`.

### 2.3 External Tumour Segmentation (`icgi/automatic-tumour-segmentation-in-WSIs`)
- Clone `icgi/automatic-tumour-segmentation-in-WSIs` and compile its Rust helper binary `preprocess/tile_with_overlap` per the upstream README.
- Download `automatic-tumour-segmentation-in-wsis_primary-model.tar` from Zenodo Record `18465589` (MD5 `27515bd066af0c1aa5bc984635555fc3`).
- **Required filename convention**: The upstream script parses the checkpoint step suffix (`-<step>`) from the filename. Keep the original file intact and create a symlink:
  ```bash
  ln -s automatic-tumour-segmentation-in-wsis_primary-model.tar primary-model-500000.tar
  ```
- Point `tumour_repo` and `tumour_weights` (pointing to `primary-model-500000.tar`) in `configs/pipeline.yaml`.
- **GPU memory note**: Step 6 requires ~23 GiB GPU memory at peak (tested on 24 GB RTX 3090 / 4090). If your GPU has less memory or you only need TLS detection/grading without intra-/extra-tumoral stratification, pass `--skip-tumour`.

## 3. Configuration (`configs/pipeline.yaml`)

Copy `configs/pipeline.example.yaml` to `configs/pipeline.yaml` (ignored by Git) and populate all paths. Every setting can also be overridden via CLI flags or environment variables (`TLS_PYTHON`, `GRANDQC_PYTHON`, `GRANDQC_DIR`, `VIRCHOW2_CKPT`, `TUMOUR_PYTHON`, `TUMOUR_REPO`, `TUMOUR_WEIGHTS`, `STAGE1_CKPT`, `STAGE2_DIR`).
