# ICC-TLS-Cascade

**肝内胆管癌（ICC）全切片图像（WSI）三级淋巴结构（TLS）两阶段级联自动识别与成熟度分级**

[English](README.md) | 简体中文

---

## 项目简介

`ICC-TLS-Cascade` 是一套由粗到细的双分辨率数字病理计算管线，面向 H&E 染色全切片扫描图（支持 `.svs`、`.mrxs`、`.ndpi`），端到端完成：
1. **GrandQC 组织与伪影质控**；
2. **双分辨率网格切块**（`1.0 µm/px` 与 `0.5 µm/px`，`224 × 224 px`）与 **Virchow2 冻结特征提取**（`2560` 维）；
3. **第一阶段全片 TLS 定位与成区**（`1.0 µm/px`，Transformer + GraphSAGE 双头预测概率与面积占比，经 `5×5` 孤立过滤与核-扩展形成候选区域）；
4. **第二阶段高倍成熟度分级**（`0.5 µm/px`，4 折轻量图模型各自按验证集 `特异性 ≥ 0.92` 冻结阈值投票，`≥ 2/4` 票判为成熟 **TLS-3**）；
5. **肿瘤掩膜融合与瘤内/瘤外归属**（`tumour_fraction ≥ 0.5` 为瘤内）及 **QuPath 兼容的 level-0 GeoJSON 轮廓导出**。

完整算法细节、数值样例与第二阶段策略 B 阈值选取依据请见：[方法架构与流程说明](docs/methodology_zh.md)。

---

## 安装与权重准备

由于 GrandQC、外部肿瘤分割模型与本管线主环境依赖不同的 PyTorch / timm 版本，建议使用三个独立 Conda 环境（`TLS`、`grandqc`、`tumour`），详细步骤见 [docs/installation_and_deployment.md](docs/installation_and_deployment.md)。

### 1. 创建主环境（`TLS`）

```bash
conda create -n TLS python=3.11 -y
conda activate TLS
pip install -r envs/requirements-tls.txt
```

### 2. 下载本仓库发布的冻结权重（GitHub Releases）

```bash
REPO="PhenoixYANG/ICC-TLS-Cascade" TAG="v1.0.0" bash scripts/download_weights.sh weights
```

包含并自动核验 SHA-256：
- `weights/stage1_mpp1_best_model.pth`（约 34 MB，仅含推理权重）
- `weights/stage2_deploy/{deployment_manifest.json, fold_0..3/best_model.pth}`（约 24 MB）

### 3. 自行获取第三方上游权重（本仓库不二次分发）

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

### 3. 使用已打包特征跳过前端（仅跑级联与合并）

```bash
python -m src.inference.run_pipeline \
    --config configs/pipeline.yaml \
    --pack1 /path/to/packs_mpp1/slide_demo.pt \
    --pack05 /path/to/packs_mpp05/slide_demo.pt \
    --tumour-mask /path/to/result_segmentation.png \
    --out-dir outputs/slide_demo_packmode \
    --gpu 0
```

### 4. 应用切片级有无 TLS 门槛判定（候选区 `> 1` 或含任一 TLS-3）

```bash
python -m src.inference.apply_wsi_threshold \
    --input-csv outputs/slide_demo/slides.csv \
    --output-csv outputs/slide_demo/wsi_tls_calls.csv
```

---

## 许可与致谢

本项目基于 [MIT License](LICENSE) 开源。第三方依赖及上游许可详情请见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
