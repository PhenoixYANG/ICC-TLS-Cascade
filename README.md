# ICC-TLS-Cascade

**Two-Stage Cascaded Automatic Detection and Maturity Grading of Tertiary Lymphoid Structures (TLS) in Whole-Slide Images (WSIs)**

English | [简体中文](README_zh.md)

---

## Overview

`ICC-TLS-Cascade` provides training and end-to-end inference code for two-stage Tertiary Lymphoid Structure (TLS) detection, maturity grading (TLS-1/2 vs. TLS-3), intra-/extra-tumoral spatial attribution, and QuPath-compatible GeoJSON export on H&E-stained whole-slide images (`.svs`, `.mrxs`, `.ndpi`).

---

## Repository Structure

```text
ICC-TLS-Cascade/
├── configs/
│   ├── pipeline.example.yaml              # Configuration template for local paths
│   └── stage2_deployment_manifest.json    # Frozen 4-fold Stage-2 thresholds & voting rule
├── envs/
│   ├── requirements-tls.txt               # Core training & inference environment
│   ├── requirements-grandqc.txt           # Isolated GrandQC environment
│   └── requirements-tumour.txt            # Isolated tumour segmentation environment
├── src/
│   ├── models/
│   │   └── blocks.py                      # Transformer (Pre-LN) & GraphSAGE building blocks
│   ├── preprocessing/
│   │   ├── tile_wsi.py                    # Dual-resolution tiling + GrandQC/foreground filtering
│   │   ├── pack_virchow2.py               # Virchow2 2560-D feature extraction + 8-neighbor graph
│   │   ├── graph_utils.py                 # Spatial adjacency matrix construction (calcADJ)
│   │   └── make_split.py                  # Patient-grouped, TLS-grade-stratified split generator
│   ├── training/
│   │   ├── train_stage1.py                # Stage-1 binary + tls_ratio joint training
│   │   ├── stage2_core.py                 # Stage-2 lightweight region model & fold training
│   │   ├── train_stage2_nested.py         # 5×4 nested WSI-grouped cross-validation
│   │   └── train_stage2_deploy.py         # Final 4-fold deployment training & threshold freezing
│   └── inference/
│       ├── cascade.py                     # Stage-1/2 cascade core & precomputed-pack batch CLI
│       ├── run_pipeline.py                # Full 8-step single-WSI end-to-end driver
│       ├── export_geojson.py              # Level-0 QuPath GeoJSON & outline overlay exporter
│       └── apply_wsi_threshold.py         # WSI-level TLS classification post-processing
└── docs/
    └── installation_and_deployment.md     # Environment & external tool setup guide
```

---

## Installation & External Assets

This pipeline uses three Conda environments (`TLS`, `grandqc`, `tumour`). See [docs/installation_and_deployment.md](docs/installation_and_deployment.md) for setup instructions.

### 1. Install Core `TLS` Environment

```bash
conda create -n TLS python=3.11 -y
conda activate TLS
pip install -r envs/requirements-tls.txt
```

### 2. Model Weights

Pretrained weights will be released on Zenodo (DOI and download link to be added). After downloading, place them under `weights/`:

- `weights/stage1_mpp1_best_model.pth`
- `weights/stage2_deploy/{deployment_manifest.json, fold_0..3/best_model.pth}`

### 3. Third-Party Weights

- **Virchow2**: Request access at [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) and download `pytorch_model.bin`.
- **GrandQC**: Clone [cpath-ukk/grandqc](https://github.com/cpath-ukk/grandqc) and install into the `grandqc` environment.
- **Tumour Segmentation**: Clone [icgi/automatic-tumour-segmentation-in-WSIs](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs), download `automatic-tumour-segmentation-in-wsis_primary-model.tar` (Zenodo `18465589`), and create symlink `primary-model-500000.tar` pointing to it.

---

## Quick Start: End-to-End WSI Inference

1. Copy the example configuration and fill in your local paths:

```bash
cp configs/pipeline.example.yaml configs/pipeline.yaml
```

2. Run full 8-step inference on a single WSI:

```bash
python -m src.inference.run_pipeline \
    --config configs/pipeline.yaml \
    --slide /path/to/slide.svs \
    --out-dir outputs/slide_demo \
    --gpu 0
```

3. Run Stage-1/2 TLS detection and grading from precomputed features:

```bash
python -m src.inference.run_pipeline \
    --config configs/pipeline.yaml \
    --pack1 /path/to/packs_mpp1/slide_demo.pt \
    --pack05 /path/to/packs_mpp05/slide_demo.pt \
    --tumour-mask /path/to/result_segmentation.png \
    --out-dir outputs/slide_demo_packmode \
    --gpu 0
```

4. Apply WSI-level TLS classification:

```bash
python -m src.inference.apply_wsi_threshold \
    --input-csv outputs/slide_demo/slides.csv \
    --output-csv outputs/slide_demo/wsi_tls_calls.csv
```

### Main Outputs (`--out-dir`)

| File                                     | Description                                                                                                                                                                                                      |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `regions.csv`                          | Per-region metrics: `n_patches`, physical coordinates (`µm`), `stage1_prob_max`, 4-fold `stage2_score_m1..m4`, `stage2_score_mean`, `stage2_votes`, `is_tls3`, `tumour_fraction`, `in_tumour` |
| `slides.csv`                           | Slide-level summary: patch counts, candidate region count, TLS-3 count (total / intra-tumoral / extra-tumoral), `slide_score`                                                                                  |
| `patch_scores.csv`                     | Full Stage-1 per-patch probability, predicted ratio, isolated-filter flag, core flag, and region assignment                                                                                                      |
| `overlay.png`                          | `5 µm/px` slide overview with semi-transparent candidate footprints (red = TLS-3, blue = TLS-1/2; solid = intra-tumoral, dashed = extra-tumoral)                                                              |
| `regions.geojson` / `tumour.geojson` | Level-0 pixel polygons compatible with QuPath                                                                                                                                                                    |
| `overlay_outline.png`                  | Contour-only `5 µm/px` overview aligned with GeoJSON footprints                                                                                                                                               |
| `pipeline_config.json`                 | Exact frozen thresholds, model paths, and runtime configuration                                                                                                                                                  |

---

## Training Reproduction

```bash
# 1. Generate patient-grouped, TLS-grade-stratified splits
python -m src.preprocessing.make_split \
    --mpp1-csv-dir /data/tiles_mpp1/csv --mpp1-patch-dir /data/tiles_mpp1/patches \
    --mpp05-csv-dir /data/tiles_mpp05/csv --mpp05-patch-dir /data/tiles_mpp05/patches \
    --out-dir ./splits

# 2. Extract frozen Virchow2 2560-D features & 8-neighbor graphs
python -m src.preprocessing.pack_virchow2 \
    --split ./splits/split_mpp1.json --out-dir ./packs_mpp1 \
    --ckpt /path/to/Virchow2/pytorch_model.bin --gpu 0

python -m src.preprocessing.pack_virchow2 \
    --split ./splits/split_mpp05.json --out-dir ./packs_mpp05 \
    --ckpt /path/to/Virchow2/pytorch_model.bin --gpu 0

# 3. Train Stage-1 (mpp 1.0, binary + tls_ratio regression)
python -m src.training.train_stage1 \
    --split ./packs_mpp1/packed_split.json --device cuda:0 \
    --proj-dim 512 --depth2 4 --depth3 2 --heads 8 --jk-mode mean \
    --gnn-mode orig --select-metric auroc --out-dir ./runs

# 4. Stage-2 5×4 nested cross-validation (evaluation)
python -m src.training.train_stage2_nested \
    --split_path ./packs_mpp05/packed_split.json --device cuda:0 --out_dir ./runs

# 5. Stage-2 final 4-fold deployment training & spec>=0.92 threshold freezing
python -m src.training.train_stage2_deploy \
    --split_path ./packs_mpp05/packed_split.json --device cuda:0 --out_dir ./runs
```

---

## License & Acknowledgments

This repository is released under the [MIT License](LICENSE). Please review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions and license terms of Virchow2, GrandQC, and `automatic-tumour-segmentation-in-WSIs`.
