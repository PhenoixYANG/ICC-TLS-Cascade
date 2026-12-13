# ICC-TLS-Cascade

**肝内胆管癌（ICC）全切片图像（WSI）三级淋巴结构（TLS）两阶段级联自动识别与成熟度分级**

[English](README.md) | 简体中文

---

## 项目简介

`ICC-TLS-Cascade` 提供 H&E 全切片图像（`.svs`、`.mrxs`、`.ndpi`）上两阶段三级淋巴结构（TLS）自动检测、成熟度分级（TLS-1/2 vs TLS-3）、瘤内/瘤外空间归属及 QuPath 兼容 GeoJSON 导出的训练与端到端推理代码。

---

## 安装与权重准备

本项目使用三个独立 Conda 环境（`TLS`、`grandqc`、`tumour`），完整配置步骤见 [docs/installation_and_deployment.md](docs/installation_and_deployment.md)。

### 1. 创建主环境（`TLS`）

```bash
conda create -n TLS python=3.11 -y
conda activate TLS
pip install -r envs/requirements-tls.txt
```

### 2. 模型权重

模型权重将通过 Zenodo 发布（DOI 与下载方式待补充）。下载后按如下结构放置于 `weights/` 目录：
- `weights/stage1_mpp1_best_model.pth`
- `weights/stage2_deploy/{deployment_manifest.json, fold_0..3/best_model.pth}`

### 3. 第三方权重获取

- **Virchow2**：前往 Hugging Face [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) 申请授权并下载 `pytorch_model.bin`。
- **GrandQC**：克隆 [cpath-ukk/grandqc](https://github.com/cpath-ukk/grandqc) 并按 `envs/requirements-grandqc.txt` 安装独立环境。
- **肿瘤分割模型**：克隆 [icgi/automatic-tumour-segmentation-in-WSIs](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs)，从 Zenodo `18465589` 下载官方权重并建立名为 `primary-model-500000.tar` 的软链接。

---

## 快速开始

### 1. 配置本地路径

```bash
cp configs/pipeline.example.yaml configs/pipeline.yaml
# 按实际环境编辑 configs/pipeline.yaml
```

### 2. 单张原始 WSI 端到端推理（全部 8 步）

```bash
python -m src.inference.run_pipeline \
    --config configs/pipeline.yaml \
    --slide /path/to/slide.svs \
    --out-dir outputs/slide_demo \
    --gpu 0
```

### 3. 基于预提取特征的 TLS 识别与分级推理

```bash
python -m src.inference.run_pipeline \
    --config configs/pipeline.yaml \
    --pack1 /path/to/packs_mpp1/slide_demo.pt \
    --pack05 /path/to/packs_mpp05/slide_demo.pt \
    --tumour-mask /path/to/result_segmentation.png \
    --out-dir outputs/slide_demo_packmode \
    --gpu 0
```

### 4. 切片级判定应用

```bash
python -m src.inference.apply_wsi_threshold \
    --input-csv outputs/slide_demo/slides.csv \
    --output-csv outputs/slide_demo/wsi_tls_calls.csv
```

---

## 许可与致谢

本项目基于 [MIT License](LICENSE) 开源。第三方依赖及上游许可详情请见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
