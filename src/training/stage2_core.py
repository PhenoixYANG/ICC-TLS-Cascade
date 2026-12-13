#!/usr/bin/env python
# coding: utf-8

"""
Virchow2 预计算特征 Stage-2 训练脚本（v4）
============================================================

目标：在小样本场景下获得更可信、更稳定的 WSI 泛化结果。

相对 v2/v3 的主要改动：
1. 只合并原始 train/val 做开发集；原始 test 全程隔离，最后仅做一次集成评估。
2. 使用 StratifiedGroupKFold，group=sample_id，禁止同一 WSI 跨 train/val。
3. 默认保留不含 TLS-3 的 WSI，补充真实 TLS-1/2 阴性域。
4. 先把 Virchow2 2560 维特征投影到 256 维，再做轻量 Transformer + GNN。
5. 去掉 2560 维双层 LSTM，显著降低参数量和过拟合风险。
6. region 使用 top-k mean logit 聚合，并加入 patch 级 Focal Loss 辅助监督。
7. 早停监控 PR-AUC；每折在验证集选择 F2 最优阈值，再应用到独立 test。
8. 输出 OOF 预测、每折 test 预测和 test 集成结果，便于后续误差分析。

标签映射：
    原始 1/2 -> 0（TLS grade 1/2）
    原始 3   -> 1（TLS grade 3）
"""

import argparse
import contextlib
import copy
import io
import json
import logging
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm


# 兼容从 train/virchow 子目录直接运行。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.blocks import attn_block, gs_block  # noqa: E402


# ========================= Region Extraction & Dataset =========================

def filter_tls_only(data):
    """Filter TLS patches (raw labels 1/2/3), map 1/2 -> 0 and 3 -> 1, rebuild induced subgraph."""
    labels = data["labels"].clone()
    labels[labels == -1] = 0
    tls_mask = labels > 0
    if tls_mask.sum() == 0:
        return None
    tls_idx = torch.nonzero(tls_mask, as_tuple=False).squeeze(1)
    new_labels = labels[tls_idx]
    mapped = torch.zeros_like(new_labels)
    mapped[new_labels == 3] = 1

    data["features"] = data["features"].index_select(0, tls_idx)
    data["positions"] = data["positions"].index_select(0, tls_idx)
    data["centers"] = data["centers"].index_select(0, tls_idx)
    data["labels"] = mapped
    if "tls_ratio" in data:
        data["tls_ratio"] = data["tls_ratio"].index_select(0, tls_idx)

    adj = data["adj"].index_select(0, tls_idx).index_select(1, tls_idx)
    keep = adj.sum(1) > 0
    if keep.sum() == 0:
        return None
    keep_idx = keep.nonzero(as_tuple=False).squeeze(1)

    data["features"] = data["features"].index_select(0, keep_idx)
    data["positions"] = data["positions"].index_select(0, keep_idx)
    data["centers"] = data["centers"].index_select(0, keep_idx)
    data["labels"] = data["labels"].index_select(0, keep_idx)
    data["adj"] = adj.index_select(0, keep_idx).index_select(1, keep_idx)
    if "tls_ratio" in data:
        data["tls_ratio"] = data["tls_ratio"].index_select(0, keep_idx)
    return data


def build_regions(adj, candidate_mask=None):
    """Connected-component region construction from spatial adjacency matrix."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    adj_np = adj.cpu().numpy() if isinstance(adj, torch.Tensor) else adj
    n_nodes = adj_np.shape[0]
    if candidate_mask is None:
        candidate_mask = np.ones(n_nodes, dtype=bool)
    else:
        if isinstance(candidate_mask, torch.Tensor):
            candidate_mask = candidate_mask.cpu().numpy()
        candidate_mask = candidate_mask.astype(bool)

    if candidate_mask.sum() == 0:
        return 0, np.full(n_nodes, -1, dtype=int)

    candidate_idx = np.nonzero(candidate_mask)[0]
    sub_adj = csr_matrix(adj_np[np.ix_(candidate_idx, candidate_idx)])
    n_regions, labels = connected_components(sub_adj, directed=False)
    region_ids = np.full(n_nodes, -1, dtype=int)
    region_ids[candidate_idx] = labels
    return n_regions, region_ids


def extract_regions_from_wsi(data, sample_id):
    """Extract connected TLS regions from a single WSI (region_label = max patch label)."""
    labels = data["labels"]
    adj = data["adj"]
    n_regions, region_ids_np = build_regions(adj.cpu().numpy())
    regions = []
    for rid in range(n_regions):
        idx = torch.from_numpy(np.nonzero(region_ids_np == rid)[0]).long()
        region_labels = labels.index_select(0, idx)
        regions.append({
            "sample_id": sample_id,
            "region_id": int(rid),
            "features": data["features"].index_select(0, idx),
            "positions": data["positions"].index_select(0, idx),
            "centers": data["centers"].index_select(0, idx),
            "labels": region_labels,
            "adj": adj.index_select(0, idx).index_select(1, idx),
            "tls_ratio": (data["tls_ratio"].index_select(0, idx) if "tls_ratio" in data else None),
            "region_label": int(region_labels.max().item()),
        })
    return regions


def has_tls3_from_csv(csv_path):
    try:
        labels = pd.read_csv(csv_path, usecols=["label"])["label"]
        return bool((labels == 3).any())
    except Exception:
        return None


def load_all_regions(samples, keep_no_tls3_wsi_prob=1.0):
    """Load packed WSI .pt files, filter TLS-only patches, and extract connected regions."""
    all_regions = []
    n_wsi_kept = 0
    n_wsi_no_tls3 = 0
    n_wsi_skipped = 0
    for sample in tqdm(samples, desc="Loading WSIs and extracting regions"):
        pt_path = sample["pt_path"]
        sample_id = sample.get("id") or sample.get("sample_id") or os.path.basename(pt_path)
        has_tls3 = has_tls3_from_csv(sample["csv_path"]) if sample.get("csv_path") is not None else None
        if has_tls3 is False:
            n_wsi_no_tls3 += 1
            if random.random() >= keep_no_tls3_wsi_prob:
                n_wsi_skipped += 1
                continue

        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        data = filter_tls_only(data)
        if data is None:
            continue

        if data["labels"].sum().item() == 0:
            n_wsi_no_tls3 += 1
            if random.random() >= keep_no_tls3_wsi_prob:
                n_wsi_skipped += 1
                continue

        n_wsi_kept += 1
        all_regions.extend(extract_regions_from_wsi(data, sample_id))

    print(f"WSIs kept: {n_wsi_kept} / {len(samples)}")
    print(f"WSIs without TLS-3: {n_wsi_no_tls3}, skipped (prob=1-{keep_no_tls3_wsi_prob}): {n_wsi_skipped}")
    print(f"Total regions extracted: {len(all_regions)}")
    return all_regions


class TLSRegionDataset(torch.utils.data.Dataset):
    """Region-level Stage-2 dataset: each item is one connected TLS region."""

    def __init__(self, regions, ratio_threshold=0.0):
        super().__init__()
        self.regions = regions
        self.ratio_threshold = ratio_threshold
        print(f"Number of regions: {len(self.regions)}")

    def __getitem__(self, index):
        r = self.regions[index]
        labels = r["labels"].clone()
        tls_ratio = r.get("tls_ratio", None)
        if tls_ratio is not None and self.ratio_threshold > 0:
            labels[tls_ratio < self.ratio_threshold] = 0
        if tls_ratio is None:
            tls_ratio = torch.zeros_like(labels, dtype=torch.float32)
        return [
            r["features"],
            r["positions"].long(),
            r["centers"].long(),
            labels,
            r["adj"],
            tls_ratio,
        ]

    def __len__(self):
        return len(self.regions)


SEED = 42
RUNS_DIR = _PROJECT_ROOT / "runs"

CONFIG = {
    "name": "virchow2_2560_stage2_region_split_merged12_vs_3_v4",
    "virchow_dim": 2560,
    "model_dim": 256,
    "position_bins": 64,
    "transformer_depth": 2,
    "gnn_depth": 2,
    "heads": 8,
    "dropout": 0.5,
    "topk_fraction": 0.10,
    "topk_min": 1,
    "topk_max": 8,
    "patch_loss_weight": 0.30,
    "focal_alpha": 0.75,
    "focal_gamma": 2.0,
    "positive_sampling_fraction": 0.40,
    "keep_no_tls3_wsi_prob": 1.0,
    "k_folds": 5,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "num_epochs": 200,
    "patience": 20,
    "grad_clip_norm": 1.0,
    "monitor_metric": "pr_auc",
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_logger(log_path):
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def region_records(regions):
    return [
        {
            "sample_id": r["sample_id"],
            "region_id": int(r["region_id"]),
            "region_label": int(r["region_label"]),
            "n_patches": int(r["labels"].numel()),
        }
        for r in regions
    ]


def describe_regions(name, regions, logger):
    labels = np.asarray([r["region_label"] for r in regions], dtype=int)
    wsi_ids = {r["sample_id"] for r in regions}
    counts = np.bincount(labels, minlength=2)
    positive_wsi = len({r["sample_id"] for r in regions if r["region_label"] == 1})
    logger.info(
        "%s: regions=%d [TLS-1/2=%d, TLS-3=%d], WSI=%d, positive_WSI=%d",
        name,
        len(regions),
        counts[0],
        counts[1],
        len(wsi_ids),
        positive_wsi,
    )


def make_group_folds(regions, n_splits=5, seed=SEED):
    """按 sample_id 分组的分层 K 折，保证 WSI 零重叠。"""
    labels = np.asarray([r["region_label"] for r in regions], dtype=int)
    groups = np.asarray([r["sample_id"] for r in regions])
    indices = np.arange(len(regions))

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(
        splitter.split(indices, labels, groups)
    ):
        train_regions = [regions[i] for i in train_idx]
        val_regions = [regions[i] for i in val_idx]

        train_wsi = {r["sample_id"] for r in train_regions}
        val_wsi = {r["sample_id"] for r in val_regions}
        overlap = train_wsi & val_wsi
        if overlap:
            raise RuntimeError(
                f"Fold {fold_idx} 出现 WSI 泄漏：{sorted(overlap)[:10]}"
            )
        folds.append((train_regions, val_regions))
    return folds


def make_balanced_sampler(regions, positive_fraction=0.40):
    """
    region 类别平衡 + WSI 贡献抑制。

    先让正/负 region 的总采样概率接近 positive_fraction/(1-positive_fraction)，
    再按每张 WSI 的 region 数量平方根做衰减，避免超大 WSI 主导训练。
    """
    labels = np.asarray([r["region_label"] for r in regions], dtype=int)
    wsi_counts = Counter(r["sample_id"] for r in regions)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise RuntimeError(f"训练折缺少某一类别：negative={n_neg}, positive={n_pos}")

    weights = np.asarray(
        [
            1.0 / math.sqrt(wsi_counts[r["sample_id"]])
            for r in regions
        ],
        dtype=np.float64,
    )

    # 重新缩放，使每个类别的总概率质量达到目标占比。
    pos_mask = labels == 1
    neg_mask = ~pos_mask
    weights[pos_mask] *= positive_fraction / weights[pos_mask].sum()
    weights[neg_mask] *= (1.0 - positive_fraction) / weights[neg_mask].sum()

    generator = torch.Generator()
    generator.manual_seed(SEED)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(regions),
        replacement=True,
        generator=generator,
    )


class LightweightPatchClassifierStage2(nn.Module):
    """Virchow2 特征投影后的轻量 Transformer + GNN patch 分类器。"""

    def __init__(
        self,
        input_dim=2560,
        model_dim=256,
        position_bins=64,
        transformer_depth=2,
        gnn_depth=2,
        heads=8,
        dropout=0.5,
    ):
        super().__init__()
        if model_dim % heads != 0:
            raise ValueError("model_dim 必须能被 heads 整除")

        self.position_bins = position_bins
        self.input_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.x_embed = nn.Embedding(position_bins, model_dim)
        self.y_embed = nn.Embedding(position_bins, model_dim)
        self.transformer = nn.Sequential(
            *[
                attn_block(
                    model_dim,
                    heads,
                    model_dim // heads,
                    model_dim,
                    dropout,
                )
                for _ in range(transformer_depth)
            ]
        )
        self.gnn_layers = nn.ModuleList(
            [
                gs_block(model_dim, model_dim, policy="mean", gcn=True)
                for _ in range(gnn_depth)
            ]
        )
        self.class_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Dropout(dropout),
            nn.Linear(model_dim, 2),
        )

    def _relative_position_bins(self, positions):
        """将每个 region 的绝对坐标归一化，减少 WSI/扫描尺寸信息泄漏。"""
        pos = positions.float()
        min_pos = pos.amin(dim=1, keepdim=True)
        max_pos = pos.amax(dim=1, keepdim=True)
        denom = (max_pos - min_pos).clamp_min(1.0)
        relative = (pos - min_pos) / denom
        return torch.round(relative * (self.position_bins - 1)).long()

    def forward(self, features, positions, adj):
        # DataLoader batch_size 固定为 1；每个 batch 是一个完整 region。
        x = self.input_projection(features)
        pos_idx = self._relative_position_bins(positions)
        pos_embedding = (
            self.x_embed(pos_idx[:, :, 0])
            + self.y_embed(pos_idx[:, :, 1])
        )

        x = self.transformer(x + pos_embedding).squeeze(0)
        graph_states = [x]
        for layer in self.gnn_layers:
            x = layer(x, adj)
            graph_states.append(x)

        # 轻量 JK：直接平均各层，不使用高参数量 LSTM。
        x = torch.stack(graph_states, dim=0).mean(dim=0)
        return self.class_head(x)


def topk_region_logit(
    logits,
    topk_fraction=0.10,
    topk_min=1,
    topk_max=8,
):
    """
    用 TLS-3 patch logit difference 的 top-k 均值作为 region logit。

    相比 max，多个高分 patch 都能获得梯度，同时限制大 region 的尺寸偏差。
    """
    patch_logits = logits[:, 1] - logits[:, 0]
    n_patches = patch_logits.numel()
    k = int(math.ceil(n_patches * topk_fraction))
    k = max(topk_min, min(k, topk_max, n_patches))
    return torch.topk(patch_logits, k=k, largest=True).values.mean()


class CombinedRegionPatchLoss(nn.Module):
    """region BCEWithLogits + patch Focal Loss。"""

    def __init__(
        self,
        topk_fraction=0.10,
        topk_min=1,
        topk_max=8,
        patch_loss_weight=0.30,
        focal_alpha=0.75,
        focal_gamma=2.0,
    ):
        super().__init__()
        self.topk_fraction = topk_fraction
        self.topk_min = topk_min
        self.topk_max = topk_max
        self.patch_loss_weight = patch_loss_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def forward(self, logits, patch_targets):
        region_logit = topk_region_logit(
            logits,
            self.topk_fraction,
            self.topk_min,
            self.topk_max,
        )
        region_target = patch_targets.max().float()
        region_loss = F.binary_cross_entropy_with_logits(
            region_logit.view(1),
            region_target.view(1),
        )

        ce = F.cross_entropy(logits, patch_targets, reduction="none")
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, patch_targets.unsqueeze(1)).squeeze(1)
        alpha_t = torch.where(
            patch_targets == 1,
            torch.full_like(pt, self.focal_alpha),
            torch.full_like(pt, 1.0 - self.focal_alpha),
        )
        patch_loss = (alpha_t * (1.0 - pt).pow(self.focal_gamma) * ce).mean()
        total_loss = region_loss + self.patch_loss_weight * patch_loss
        return total_loss, region_loss, patch_loss, region_logit


def safe_auc(metric_fn, targets, scores):
    if len(np.unique(targets)) < 2:
        return float("nan")
    return float(metric_fn(targets, scores))


def metrics_at_threshold(targets, scores, threshold):
    targets = np.asarray(targets, dtype=int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(targets, preds)),
        "f2": float(fbeta_score(targets, preds, beta=2, zero_division=0)),
        "precision": float(precision_score(targets, preds, zero_division=0)),
        "recall_1": float(recall_score(targets, preds, zero_division=0)),
        "recall_0": float(tn / max(tn + fp, 1)),
        "auroc": safe_auc(roc_auc_score, targets, scores),
        "pr_auc": safe_auc(average_precision_score, targets, scores),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_f2_threshold(targets, scores):
    """在验证集选择 F2 最大阈值；并列时优先 precision 更高、再优先接近 0.5。"""
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.02, 0.98, 193),
                np.asarray(scores, dtype=float),
            ]
        )
    )
    best_metrics = None
    best_key = None
    for threshold in candidates:
        metrics = metrics_at_threshold(targets, scores, threshold)
        key = (
            metrics["f2"],
            metrics["precision"],
            -abs(float(threshold) - 0.5),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_metrics = metrics
    return best_metrics


def unpack_batch(batch, device):
    features = batch[0].to(device, non_blocking=True)
    positions = batch[1].to(device, non_blocking=True)
    targets = batch[3].to(device, non_blocking=True).squeeze(0).long()
    adj = batch[4].to(device, non_blocking=True).squeeze(0)
    return features, positions, targets, adj


def run_train_epoch(model, loader, loss_fn, optimizer, device, grad_clip_norm):
    model.train()
    totals = np.zeros(3, dtype=np.float64)

    for batch in tqdm(loader, desc="train", leave=False):
        features, positions, targets, adj = unpack_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, positions, adj)
        loss, region_loss, patch_loss, _ = loss_fn(logits, targets)
        loss.backward()
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        totals += [loss.item(), region_loss.item(), patch_loss.item()]

    totals /= max(len(loader), 1)
    return {
        "loss": float(totals[0]),
        "region_loss": float(totals[1]),
        "patch_loss": float(totals[2]),
    }


@torch.no_grad()
def predict_regions(model, loader, loss_fn, regions, device):
    model.eval()
    rows = []
    total_loss = 0.0

    for index, batch in enumerate(tqdm(loader, desc="eval", leave=False)):
        features, positions, targets, adj = unpack_batch(batch, device)
        logits = model(features, positions, adj)
        loss, region_loss, patch_loss, region_logit = loss_fn(logits, targets)
        score = torch.sigmoid(region_logit).item()
        region = regions[index]
        rows.append(
            {
                "sample_id": region["sample_id"],
                "region_id": int(region["region_id"]),
                "n_patches": int(targets.numel()),
                "region_label": int(targets.max().item()),
                "region_score": float(score),
                "loss": float(loss.item()),
                "region_loss": float(region_loss.item()),
                "patch_loss": float(patch_loss.item()),
            }
        )
        total_loss += loss.item()

    frame = pd.DataFrame(rows)
    return frame, total_loss / max(len(rows), 1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_fold(
    fold_idx,
    train_regions,
    val_regions,
    test_regions,
    cfg,
    device,
    run_dir,
    num_workers=0,
):
    fold_dir = run_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(fold_dir / "train.log")

    split_record = {
        "fold": fold_idx,
        "train": region_records(train_regions),
        "val": region_records(val_regions),
        "test": region_records(test_regions),
    }
    with open(fold_dir / "fold_split.json", "w") as f:
        json.dump(split_record, f, indent=2, ensure_ascii=False)

    describe_regions("train", train_regions, logger)
    describe_regions("val", val_regions, logger)
    describe_regions("test (original holdout)", test_regions, logger)

    sampler = make_balanced_sampler(
        train_regions,
        positive_fraction=cfg["positive_sampling_fraction"],
    )
    train_loader = DataLoader(
        TLSRegionDataset(train_regions, ratio_threshold=0.0),
        batch_size=1,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TLSRegionDataset(val_regions, ratio_threshold=0.0),
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        TLSRegionDataset(test_regions, ratio_threshold=0.0),
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = LightweightPatchClassifierStage2(
        input_dim=cfg["virchow_dim"],
        model_dim=cfg["model_dim"],
        position_bins=cfg["position_bins"],
        transformer_depth=cfg["transformer_depth"],
        gnn_depth=cfg["gnn_depth"],
        heads=cfg["heads"],
        dropout=cfg["dropout"],
    ).to(device)
    logger.info("Trainable parameters: %d", count_parameters(model))

    loss_fn = CombinedRegionPatchLoss(
        topk_fraction=cfg["topk_fraction"],
        topk_min=cfg["topk_min"],
        topk_max=cfg["topk_max"],
        patch_loss_weight=cfg["patch_loss_weight"],
        focal_alpha=cfg["focal_alpha"],
        focal_gamma=cfg["focal_gamma"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    history = []
    best_state = None
    best_metrics = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, cfg["num_epochs"] + 1):
        train_metrics = run_train_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer,
            device,
            cfg["grad_clip_norm"],
        )
        val_frame, val_loss = predict_regions(
            model,
            val_loader,
            loss_fn,
            val_regions,
            device,
        )
        val_metrics = select_f2_threshold(
            val_frame["region_label"].to_numpy(),
            val_frame["region_score"].to_numpy(),
        )
        scheduler.step(val_metrics["pr_auc"])

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_region_loss": train_metrics["region_loss"],
            "train_patch_loss": train_metrics["patch_loss"],
            "val_loss": val_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(fold_dir / "metrics.csv", index=False)

        logger.info(
            "Epoch %d: train_loss=%.4f val_loss=%.4f "
            "PR-AUC=%.4f AUROC=%.4f F2=%.4f recall1=%.4f "
            "precision=%.4f threshold=%.3f",
            epoch,
            train_metrics["loss"],
            val_loss,
            val_metrics["pr_auc"],
            val_metrics["auroc"],
            val_metrics["f2"],
            val_metrics["recall_1"],
            val_metrics["precision"],
            val_metrics["threshold"],
        )

        # 主指标 PR-AUC；并列时优先 F2。
        current_key = (val_metrics["pr_auc"], val_metrics["f2"])
        best_key = (
            (best_metrics["pr_auc"], best_metrics["f2"])
            if best_metrics is not None
            else (-np.inf, -np.inf)
        )
        if current_key > best_key:
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = copy.deepcopy(val_metrics)
            best_metrics["val_loss"] = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "val_metrics": best_metrics,
                    "config": cfg,
                },
                fold_dir / "best_model.pth",
            )
        else:
            patience_counter += 1

        if patience_counter >= cfg["patience"]:
            logger.info(
                "Early stopping at epoch %d; best epoch=%d",
                epoch,
                best_epoch,
            )
            break

    if best_state is None:
        raise RuntimeError(f"Fold {fold_idx} 未生成有效 checkpoint")
    model.load_state_dict(best_state)

    val_frame, _ = predict_regions(
        model,
        val_loader,
        loss_fn,
        val_regions,
        device,
    )
    val_frame["threshold"] = best_metrics["threshold"]
    val_frame["region_pred"] = (
        val_frame["region_score"] >= best_metrics["threshold"]
    ).astype(int)
    val_frame.to_csv(fold_dir / "val_predictions.csv", index=False)

    test_frame, _ = predict_regions(
        model,
        test_loader,
        loss_fn,
        test_regions,
        device,
    )
    test_frame["threshold"] = best_metrics["threshold"]
    test_frame["region_pred"] = (
        test_frame["region_score"] >= best_metrics["threshold"]
    ).astype(int)
    test_frame.to_csv(fold_dir / "test_predictions.csv", index=False)

    result = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        **best_metrics,
    }
    with open(fold_dir / "best_metrics.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result, val_frame, test_frame


def aggregate_oof(oof_frames):
    oof = pd.concat(oof_frames, ignore_index=True)
    metrics = metrics_at_threshold(
        oof["region_label"].to_numpy(),
        oof["region_score"].to_numpy(),
        threshold=0.5,
    )
    # 每折阈值不同，分类指标按已保存的 region_pred 重新计算。
    targets = oof["region_label"].to_numpy(dtype=int)
    preds = oof["region_pred"].to_numpy(dtype=int)
    scores = oof["region_score"].to_numpy(dtype=float)
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics.update(
        {
            "threshold": "per-fold calibrated",
            "accuracy": float(accuracy_score(targets, preds)),
            "f2": float(fbeta_score(targets, preds, beta=2, zero_division=0)),
            "precision": float(precision_score(targets, preds, zero_division=0)),
            "recall_1": float(recall_score(targets, preds, zero_division=0)),
            "recall_0": float(tn / max(tn + fp, 1)),
            "auroc": safe_auc(roc_auc_score, targets, scores),
            "pr_auc": safe_auc(average_precision_score, targets, scores),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
    )
    return oof, metrics


def ensemble_test(test_frames):
    """平均各折 score；分类使用各折校准阈值后的多数投票。"""
    base = test_frames[0][
        ["sample_id", "region_id", "n_patches", "region_label"]
    ].copy()
    scores = []
    votes = []

    for fold_idx, frame in enumerate(test_frames):
        keys = frame[["sample_id", "region_id"]].reset_index(drop=True)
        base_keys = base[["sample_id", "region_id"]].reset_index(drop=True)
        if not keys.equals(base_keys):
            raise RuntimeError(f"Fold {fold_idx} 的 test region 顺序不一致")
        scores.append(frame["region_score"].to_numpy(dtype=float))
        votes.append(frame["region_pred"].to_numpy(dtype=int))

    score_matrix = np.stack(scores, axis=1)
    vote_matrix = np.stack(votes, axis=1)
    ensemble_score = score_matrix.mean(axis=1)
    ensemble_pred = (vote_matrix.sum(axis=1) >= math.ceil(len(votes) / 2)).astype(int)

    base["ensemble_score"] = ensemble_score
    base["ensemble_pred"] = ensemble_pred
    for fold_idx in range(len(test_frames)):
        base[f"fold_{fold_idx}_score"] = score_matrix[:, fold_idx]
        base[f"fold_{fold_idx}_pred"] = vote_matrix[:, fold_idx]

    targets = base["region_label"].to_numpy(dtype=int)
    cm = confusion_matrix(targets, ensemble_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "decision": "majority vote of per-fold calibrated thresholds",
        "accuracy": float(accuracy_score(targets, ensemble_pred)),
        "f2": float(fbeta_score(targets, ensemble_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(targets, ensemble_pred, zero_division=0)),
        "recall_1": float(recall_score(targets, ensemble_pred, zero_division=0)),
        "recall_0": float(tn / max(tn + fp, 1)),
        "auroc": safe_auc(roc_auc_score, targets, ensemble_score),
        "pr_auc": safe_auc(average_precision_score, targets, ensemble_score),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return base, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Virchow2 Stage-2 v4: WSI-grouped K-fold + lightweight model"
    )
    parser.add_argument(
        "--split_path",
        type=str,
        required=True,
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-dir", type=str, default=str(RUNS_DIR))
    parser.add_argument("--k_folds", type=int, default=None)
    parser.add_argument("--model_dim", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--keep_no_tls3_wsi_prob",
        type=float,
        default=None,
        help="默认 1.0，保留全部不含 TLS-3 的 WSI",
    )
    parser.add_argument("--train_id", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    cfg = CONFIG.copy()
    for key in [
        "k_folds",
        "model_dim",
        "num_epochs",
        "patience",
        "keep_no_tls3_wsi_prob",
    ]:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_id = f"{cfg['name']}_{timestamp}"
    if args.train_id:
        train_id += f"_{args.train_id}"
    run_dir = Path(args.out_dir) / train_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / "run.log")

    logger.info("Using device: %s", device)
    logger.info("Config: %s", json.dumps(cfg, ensure_ascii=False))
    with open(run_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    with open(args.split_path, "r") as f:
        split = json.load(f)

    # 原始 test 不参与区域提取后的重新划分，也不参与阈值和 checkpoint 选择。
    dev_samples = split["train"] + split["val"]
    test_samples = split.get("test", [])
    dev_ids = {
        s.get("id") or s.get("sample_id") or os.path.basename(s["pt_path"])
        for s in dev_samples
    }
    test_ids = {
        s.get("id") or s.get("sample_id") or os.path.basename(s["pt_path"])
        for s in test_samples
    }
    overlap = dev_ids & test_ids
    if overlap:
        raise RuntimeError(
            f"原始 dev/test 已存在 WSI 重叠：{sorted(overlap)[:10]}"
        )

    logger.info(
        "Original split: dev_WSI=%d (train+val), holdout_test_WSI=%d",
        len(dev_samples),
        len(test_samples),
    )
    keep_prob = cfg["keep_no_tls3_wsi_prob"]
    dev_regions = load_all_regions(
        dev_samples,
        keep_no_tls3_wsi_prob=keep_prob,
    )
    test_regions = load_all_regions(
        test_samples,
        keep_no_tls3_wsi_prob=keep_prob,
    )
    describe_regions("development", dev_regions, logger)
    describe_regions("original holdout test", test_regions, logger)
    if not dev_regions or not test_regions:
        raise RuntimeError("开发集或原始 test 未提取到 region")

    folds = make_group_folds(
        dev_regions,
        n_splits=cfg["k_folds"],
        seed=SEED,
    )
    fold_results = []
    oof_frames = []
    test_frames = []

    for fold_idx, (train_regions, val_regions) in enumerate(folds):
        logger.info("========== Fold %d/%d ==========", fold_idx, len(folds))
        result, val_frame, test_frame = train_fold(
            fold_idx,
            train_regions,
            val_regions,
            test_regions,
            cfg,
            device,
            run_dir,
            num_workers=args.num_workers,
        )
        val_frame["fold"] = fold_idx
        test_frame["fold"] = fold_idx
        fold_results.append(result)
        oof_frames.append(val_frame)
        test_frames.append(test_frame)

    fold_summary = pd.DataFrame(fold_results)
    fold_summary.to_csv(run_dir / "kfold_summary.csv", index=False)

    oof_frame, oof_metrics = aggregate_oof(oof_frames)
    oof_frame.to_csv(run_dir / "oof_predictions.csv", index=False)
    with open(run_dir / "oof_metrics.json", "w") as f:
        json.dump(oof_metrics, f, indent=2, ensure_ascii=False)

    test_frame, test_metrics = ensemble_test(test_frames)
    test_frame.to_csv(run_dir / "test_ensemble_predictions.csv", index=False)
    with open(run_dir / "test_ensemble_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    logger.info("OOF metrics: %s", json.dumps(oof_metrics, ensure_ascii=False))
    logger.info(
        "Independent test ensemble metrics: %s",
        json.dumps(test_metrics, ensure_ascii=False),
    )
    logger.info("Finished. Results: %s", run_dir)


if __name__ == "__main__":
    main()
