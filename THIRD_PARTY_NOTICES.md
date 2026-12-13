# Third-Party Notices & External Dependencies

This repository interoperates with the following open-source projects and pretrained foundation models. Users must comply with each external project's respective license when downloading and using their code or weights.

## 1. Virchow2 (External Foundation Model — Not Redistributed)

- **Source**: [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) on Hugging Face
- **License**: CC-BY-NC-ND 4.0 (Paige / Microsoft; requires user access approval on Hugging Face)
- **Notice**: Virchow2 weights are **not** redistributed in this repository or its Releases. Users must request access and download `pytorch_model.bin` directly from Hugging Face.

## 2. GrandQC (External Tissue & Artifact QC Tool — Not Redistributed)

- **Source**: [cpath-ukk/grandqc](https://github.com/cpath-ukk/grandqc)
- **Usage**: Invoked externally as Step 1 (`wsi_tis_detect.py` and `main.py`) in an isolated Python environment (`envs/requirements-grandqc.txt`). No GrandQC source files or weights are modified or redistributed here.

## 3. automatic-tumour-segmentation-in-WSIs (External Tumour Segmentation — Not Redistributed)

- **Source**: [icgi/automatic-tumour-segmentation-in-WSIs](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs)
- **Weights**: Zenodo Record `18465589` (`automatic-tumour-segmentation-in-wsis_primary-model.tar`)
- **Usage**: Invoked externally as Step 6 (`full_scan_segmentation.py`) in an isolated Python environment (`envs/requirements-tumour.txt`) to produce 5 µm/px tumour masks for intra-/extra-tumoral region assignment.
