# 兼容子目录运行的 path 修正
import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


#!/usr/bin/env python
# coding: utf-8

"""
Virchow2 预计算特征二分类训练脚本（TLS vs non-TLS）
====================================================
基于 train_model_virchow_precomputed_with_ratio.py 修改，仅保留二分类。

标签映射：
    原始 0 → 0 (non-TLS)
    原始 1,2,3 → 1 (TLS)
"""

import os
import argparse
import pandas as pd
import numpy as np
import math 
import time
import json
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchmetrics.classification import Accuracy, FBetaScore, BinaryAUROC

from tqdm import tqdm
import random

import pytorch_lightning as pl
import copy
import logging

from src.models.blocks import *
from src.preprocessing.graph_utils import *


seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# ========================= 超参数配置区 =========================
CONFIGS = [
    {
        'name': 'virchow2_2560_binary',
        'max_patches': 512,
        'dropout': 0.2,
        'n_pos': 135,
        'num_class': 2,
        'depth2': 8,
        'depth3': 4,
        'heads': 16,
        'policy': 'mean',
        'virchow_dim': 2560,
        'loss_alpha': 1.0,
        'loss_delta': 5,
        'label_mode': 'hard',  # 'hard'=硬标签 CE；'soft'=按 tls_ratio 生成软标签的 CE
        'soft_ratio_ref': 0.05,  # 软标签参考值：p_pos = clip(tls_ratio / ref, 0, 1)
        'proj_dim': 0,  # >0 时入口把 2560 维投影到该维度（E3）；0=不投影
        'gnn_mode': 'orig',  # 'orig'=原始 GNN；'selfloop_residual'=自环+残差（E2）
        'jk_mode': 'lstm',  # 'lstm'=JK-LSTM；'mean'/'last'=无 LSTM 聚合（E3）
        'select_metric': 'f4',  # 选模/早停指标：'f4'=硬预测 F4；'auroc'；'r1_at_r0'=R0>=0.95 下的 R1
        'scheduler_type': 'step',  # 'step'=StepLR；'cosine'=余弦退火；'none'=恒定 lr
        'cosine_tmax': 100,  # cosine 调度的 T_max（epoch）
        'ratio_threshold': 0.05,  # ratio 阈值：ratio < threshold 的 patch label 强制设为 0（soft 模式下强制为 0）
        'predict_ratio': True,
        'lr': 1e-4, 'weight_decay': 1e-4,
        'scheduler_step_size': 50, 'scheduler_gamma': 0.9,
        'num_epochs': 500, 'patience': 50,
    },
]
# ================================================================

BASE_TRAIN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
runs_dir = str(_PROJECT_ROOT / 'runs')


# ========================= Dataset =========================

class WSIVirchowPacked(torch.utils.data.Dataset):
    def __init__(self, sample_list, max_patches=4096, deterministic=False, preload_data=None, ratio_threshold=0.0):
        super(WSIVirchowPacked, self).__init__()

        self.samples = sample_list
        self.max_patches = max_patches
        self.deterministic = deterministic
        self.ratio_threshold = ratio_threshold
        self.cache = {}
        self.lbl_dict = {}

        print(f'Number of packed samples: {len(self.samples)}')

        if preload_data is not None:
            self.cache = preload_data.get('cache', {})
            self.lbl_dict = preload_data.get('lbl_dict', {})
            print(f'Reused preloaded data: cache={len(self.cache)}, lbl_dict={len(self.lbl_dict)}')
        else:
            print('Load packed labels and optional cache...')
            for idx, sample in tqdm(enumerate(self.samples)):
                pt_path = sample["pt_path"]
                data = torch.load(pt_path, map_location="cpu", weights_only=False)
                labels = data["labels"].clone()
                labels[labels == -1] = 0
                # 二值化：>0 的统统变成 1 (TLS)
                labels[labels > 0] = 1
                # 根据 ratio 阈值在初始化时过滤标签，确保 lbl_dict 与训练分布一致
                tls_ratio = data.get("tls_ratio", None)
                if tls_ratio is not None and self.ratio_threshold > 0:
                    labels[tls_ratio < self.ratio_threshold] = 0
                data["labels"] = labels
                self.lbl_dict[idx] = labels
                self.cache[idx] = data

    def _sample_subgraph(self, features, positions, centers, labels, adj, tls_ratio=None):
        if self.max_patches is None:
            if tls_ratio is not None:
                return features, positions, centers, labels, adj, tls_ratio
            return features, positions, centers, labels, adj

        N = features.shape[0]
        if N <= self.max_patches:
            if tls_ratio is not None:
                return features, positions, centers, labels, adj, tls_ratio
            return features, positions, centers, labels, adj

        adj_np = adj.cpu().numpy()

        if self.deterministic:
            centers_np = positions.cpu().numpy()
            center_point = centers_np.mean(axis=0)
            distances = np.linalg.norm(centers_np - center_point, axis=1)

            n_seeds = min(5, N)
            seed_idx = np.argsort(distances)[:n_seeds]
            selected_set = set(seed_idx.tolist())
            frontier = set(seed_idx.tolist())

            while len(selected_set) < self.max_patches and len(frontier) > 0:
                next_frontier = set()
                for node in frontier:
                    neigh = np.where(adj_np[node] > 0)[0]
                    for n in neigh:
                        if n not in selected_set:
                            next_frontier.add(int(n))
                if len(next_frontier) == 0:
                    break
                remain = self.max_patches - len(selected_set)
                next_list = sorted(list(next_frontier))
                sampled = next_list[:remain] if len(next_list) > remain else next_list
                selected_set.update(sampled)
                frontier = set(sampled)

            if len(selected_set) < self.max_patches:
                remain = self.max_patches - len(selected_set)
                remaining = [i for i in range(N) if i not in selected_set]
                remaining_sorted = sorted(remaining, key=lambda i: distances[i])
                selected_set.update(remaining_sorted[:remain])

            selected_idx = np.array(sorted(list(selected_set)))
            if len(selected_idx) > self.max_patches:
                selected_idx = selected_idx[:self.max_patches]
        else:
            labels_np = labels.cpu().numpy()
            tls_idx = np.where(labels_np == 1)[0]
            non_tls_idx = np.where(labels_np == 0)[0]

            if len(tls_idx) == 0:
                selected_idx = np.random.choice(N, self.max_patches, replace=False)
                selected_idx = np.sort(selected_idx)
            elif len(tls_idx) >= self.max_patches:
                selected_idx = np.random.choice(tls_idx, self.max_patches, replace=False)
                selected_idx = np.sort(selected_idx)
            else:
                selected_set = set(tls_idx.tolist())
                frontier = set(tls_idx.tolist())

                while len(selected_set) < self.max_patches and len(frontier) > 0:
                    next_frontier = set()
                    for node in frontier:
                        neigh = np.where(adj_np[node] > 0)[0]
                        for n in neigh:
                            if n not in selected_set:
                                next_frontier.add(int(n))
                    if len(next_frontier) == 0:
                        break
                    remain_num = self.max_patches - len(selected_set)
                    next_frontier_list = sorted(list(next_frontier))
                    if len(next_frontier_list) > remain_num:
                        sampled_next = np.random.choice(next_frontier_list, remain_num, replace=False)
                        sampled_next = sampled_next.tolist()
                    else:
                        sampled_next = next_frontier_list
                    selected_set.update(sampled_next)
                    frontier = set(sampled_next)

                if len(selected_set) < self.max_patches:
                    remain_num = self.max_patches - len(selected_set)
                    remaining_non_tls = [i for i in non_tls_idx.tolist() if i not in selected_set]
                    if len(remaining_non_tls) > remain_num:
                        sampled_non_tls = np.random.choice(remaining_non_tls, remain_num, replace=False)
                        sampled_non_tls = sampled_non_tls.tolist()
                    else:
                        sampled_non_tls = remaining_non_tls
                    selected_set.update(sampled_non_tls)

                selected_idx = np.array(sorted(list(selected_set)))
                if len(selected_idx) > self.max_patches:
                    selected_idx = np.random.choice(selected_idx, self.max_patches, replace=False)
                    selected_idx = np.sort(selected_idx)

        idx_tensor = torch.as_tensor(selected_idx, dtype=torch.long)
        features = features.index_select(0, idx_tensor)
        positions = positions.index_select(0, idx_tensor)
        centers = centers.index_select(0, idx_tensor)
        labels = labels.index_select(0, idx_tensor)
        adj = adj.index_select(0, idx_tensor).index_select(1, idx_tensor)
        if tls_ratio is not None:
            tls_ratio = tls_ratio.index_select(0, idx_tensor)

        keep = adj.sum(1) > 0
        keep_idx = keep.nonzero(as_tuple=False).squeeze(1)

        features = features.index_select(0, keep_idx)
        positions = positions.index_select(0, keep_idx)
        centers = centers.index_select(0, keep_idx)
        labels = labels.index_select(0, keep_idx)
        adj = adj.index_select(0, keep_idx).index_select(1, keep_idx)
        if tls_ratio is not None:
            tls_ratio = tls_ratio.index_select(0, keep_idx)

        if tls_ratio is not None:
            return features, positions, centers, labels, adj, tls_ratio
        return features, positions, centers, labels, adj

    def __getitem__(self, index):
        data = self.cache[index]

        features = data["features"]
        positions = data["positions"]
        centers = data["centers"]
        labels = data["labels"].clone()
        adj = data["adj"]
        tls_ratio = data.get("tls_ratio", None)

        # 根据 ratio 阈值过滤标签
        if tls_ratio is not None and self.ratio_threshold > 0:
            labels[tls_ratio < self.ratio_threshold] = 0

        if tls_ratio is not None:
            features, positions, centers, labels, adj, tls_ratio = self._sample_subgraph(
                features, positions, centers, labels, adj, tls_ratio
            )
        else:
            features, positions, centers, labels, adj = self._sample_subgraph(
                features, positions, centers, labels, adj
            )
            tls_ratio = torch.zeros_like(labels, dtype=torch.float32)

        positions = positions.long()
        centers_ft = centers.long()

        return [features, positions, centers_ft, labels, adj, tls_ratio]

    def __len__(self):
        return len(self.samples)


# ========================= Model =========================

class PatchClassifier(pl.LightningModule):
    def __init__(self,
                 dim=2560,
                 dropout=0.2,
                 n_pos=135,
                 num_class=2,
                 depth2=8,
                 depth3=4,
                 heads=16,
                 policy='mean',
                 predict_ratio=False,
                 proj_dim=0,
                 gnn_mode='orig',
                 jk_mode='lstm'):
        super().__init__()

        self.input_dim = dim
        self.predict_ratio = predict_ratio
        self.gnn_mode = gnn_mode
        self.jk_mode = jk_mode
        # proj_dim>0 时先把 Virchow 2560 维特征投影到低维再做后续计算（E3）
        self.dim = proj_dim if proj_dim and proj_dim > 0 else dim
        dim = self.dim
        dim_head = dim // heads

        self.dropout = nn.Dropout(dropout)

        if proj_dim and proj_dim > 0:
            self.input_proj = nn.Sequential(
                nn.LayerNorm(self.input_dim),
                nn.Linear(self.input_dim, dim),
            )
        else:
            self.input_proj = nn.Identity()

        self.x_embed = nn.Embedding(n_pos, dim)
        self.y_embed = nn.Embedding(n_pos, dim)

        self.layer2 = nn.Sequential(
            *[attn_block(dim, heads, dim_head, dim, dropout) for i in range(depth2)]
        )

        self.layer3 = nn.ModuleList(
            [gs_block(dim, dim, policy, True) for i in range(depth3)]
        )
        # E2: GNN 残差分支每层配一个 LayerNorm，稳定残差叠加
        if gnn_mode == 'selfloop_residual':
            self.layer3_norms = nn.ModuleList(
                [nn.LayerNorm(dim) for _ in range(depth3)]
            )
        else:
            self.layer3_norms = None

        if jk_mode == 'lstm':
            self.jknet = nn.Sequential(
                nn.LSTM(dim, dim, 2),
                SelectItem(0),
            )
        else:
            self.jknet = None  # 'mean'/'last' 在 forward 中直接聚合，不建 LSTM

        self.class_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_class),
        )

        if predict_ratio:
            self.tls_ratio_head = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, 1),
                nn.Sigmoid(),
            )

    def forward(self, features, positions, adj):
        B, N, D = features.shape
        x = features.reshape(B * N, D)
        x = self.input_proj(x)  # E3 时 2560->proj_dim；否则 Identity

        g = x.unsqueeze(0)

        centers_x = self.x_embed(positions[:, :, 0])
        centers_y = self.y_embed(positions[:, :, 1])
        ct = centers_x + centers_y

        layer2_input = g + ct
        g = self.layer2(layer2_input).squeeze(0)

        # E2: 给邻接加自环，使 gs_block 的均值聚合保留 patch 自身特征
        if self.gnn_mode == 'selfloop_residual':
            eye = torch.eye(N, device=adj.device, dtype=adj.dtype)
            adj_gnn = adj.clone()
            if adj_gnn.dim() == 3:
                adj_gnn[0] = torch.clamp(adj_gnn[0] + eye, max=1.0)
            else:
                adj_gnn = torch.clamp(adj_gnn + eye, max=1.0)
        else:
            adj_gnn = adj

        jk = []
        for i, layer in enumerate(self.layer3):
            if self.gnn_mode == 'selfloop_residual':
                g = self.layer3_norms[i](g + layer(g, adj_gnn))
            else:
                g = layer(g, adj_gnn)
            jk.append(g.unsqueeze(0))

        g = torch.cat(jk, 0)

        if self.jk_mode == 'lstm':
            g = self.jknet(g).mean(0)
        elif self.jk_mode == 'last':
            g = g[-1]
        else:  # 'mean'：逐层均值替代 JK-LSTM
            g = g.mean(0)

        x = self.class_head(g)

        if self.predict_ratio:
            ratio = self.tls_ratio_head(g).squeeze(-1)
            return x, ratio
        return x


# ========================= Loss & Training =========================

class BinaryLossWithRatio(nn.Module):
    """二分类 CrossEntropy + patch 级别 tls_ratio 回归

    label_mode='soft' 时，分类改为软标签 CE：TLS patch 的正类目标概率为
    p = clip(tls_ratio / soft_ratio_ref, 0, 1)（非 TLS patch 仍为 0），
    即覆盖率 >= soft_ratio_ref 的 patch 仍是完整正样本，低覆盖 patch
    不再被硬标为负类，而是按覆盖率获得部分正类目标。
    """
    def __init__(self, class_weight, alpha=1.0, delta=1.0, device='cuda',
                 label_mode='hard', soft_ratio_ref=0.05):
        super().__init__()
        self.alpha = alpha
        self.delta = delta
        self.label_mode = label_mode
        self.soft_ratio_ref = soft_ratio_ref
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weight, reduction='mean')
        self.register_buffer('class_weight_buf', class_weight.detach().clone())
        self.ratio_mse = nn.MSELoss(reduction='mean')

    def forward(self, preds, targets, ratio_pred=None, ratio_target=None):
        if self.label_mode == 'soft' and ratio_target is not None:
            p_pos = torch.where(
                targets == 1,
                torch.clamp(ratio_target / self.soft_ratio_ref, 0.0, 1.0),
                torch.zeros_like(ratio_target),
            )
            target_dist = torch.stack([1.0 - p_pos, p_pos], dim=1)
            logp = torch.log_softmax(preds, dim=1)
            sample_weight = self.class_weight_buf[targets]
            loss_cls = -(sample_weight.unsqueeze(1) * target_dist * logp).sum(1)
            loss_cls = loss_cls.sum() / sample_weight.sum().clamp(min=1e-8)
        else:
            loss_cls = self.ce_loss(preds, targets)
        total_loss = self.alpha * loss_cls

        loss_ratio = torch.tensor(0.0, device=preds.device)
        if ratio_pred is not None and ratio_target is not None:
            nonzero_ratio_mask = ratio_target > 0
            if nonzero_ratio_mask.sum() > 0:
                loss_ratio = self.ratio_mse(ratio_pred[nonzero_ratio_mask], ratio_target[nonzero_ratio_mask])
            total_loss = total_loss + self.delta * loss_ratio

        self.last_losses = {
            'cls': loss_cls.item(),
            'ratio_mse': loss_ratio.item(),
            'total': total_loss.item()
        }
        return total_loss


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter("[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])
    fh = logging.FileHandler(filename, 'w')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def _r1_at_r0(probs, labels, target_r0=0.95):
    """在给定概率上求 R0>=target 时的最高 R1（选模用，阈值粗扫即可）。"""
    p = probs.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    best = 0.0
    for thr in np.quantile(p, np.linspace(0, 1, 401)):
        pred = p >= thr
        n0 = (y == 0).sum()
        n1 = (y == 1).sum()
        if n0 == 0 or n1 == 0:
            continue
        r0 = ((~pred) & (y == 0)).sum() / n0
        if r0 >= target_r0:
            r1 = ((pred) & (y == 1)).sum() / n1
            best = max(best, float(r1))
    return best


def train_model(model, loss_fn, optimizer, StepLR, dataloaders, num_epochs=350,
                patience=30, checkpoint_dir=None, train_logger=None, val_logger=None,
                train_id=None, csv_dir=None, select_metric='f4'):
    if train_logger is None:
        train_logger = logging.getLogger()
    if val_logger is None:
        val_logger = logging.getLogger()
    if train_id is None:
        train_id = BASE_TRAIN_ID
    if csv_dir is None:
        csv_dir = os.path.join(checkpoint_dir, 'csv')
        os.makedirs(csv_dir, exist_ok=True)

    since = time.time()
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(runs_dir, f'checkpoints_{train_id}')
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_f2 = 0.0
    patience_counter = 0
    best_model_state = None
    best_optimizer_state = None
    best_epoch = 0

    accuracy_metric = Accuracy(task="multiclass", num_classes=2).to(device)
    binary_f2 = FBetaScore(task="binary", beta=4.0).to(device)
    auroc_binary = BinaryAUROC().to(device)

    loss_fn_name = loss_fn.__class__.__name__
    train_logger.info(f'Loss function: {loss_fn_name}')
    if hasattr(loss_fn, 'alpha') and hasattr(loss_fn, 'delta'):
        train_logger.info(f'Loss params: alpha={loss_fn.alpha}, delta={loss_fn.delta}')
        val_logger.info(f'Loss params: alpha={loss_fn.alpha}, delta={loss_fn.delta}')

    train_csv_file = os.path.join(csv_dir, f'train_metrics_{train_id}.csv')
    val_csv_file = os.path.join(csv_dir, f'val_metrics_{train_id}.csv')
    checkpoint_train_csv = os.path.join(checkpoint_dir, f'train_metrics_{train_id}.csv')
    checkpoint_val_csv = os.path.join(checkpoint_dir, f'val_metrics_{train_id}.csv')

    header = [
        'epoch', 'phase',
        'total_loss', 'weighted_cls', 'weighted_ratio',
        'raw_cls', 'raw_ratio',
        'accuracy', 'binary_f2',
        'ratio_mse',
        'auroc_binary',
        'recall_0', 'recall_1'
    ]
    for csv_path in [train_csv_file, val_csv_file, checkpoint_train_csv, checkpoint_val_csv]:
        pd.DataFrame([header]).to_csv(csv_path, mode='w', header=False, index=False)

    for epoch in range(num_epochs):
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_loss_cls = 0.0
            running_loss_ratio = 0.0
            running_raw_cls = 0.0
            running_raw_ratio = 0.0

            all_preds = []
            all_labels = []
            all_binary_preds = []
            all_binary_labels = []
            all_logits = []
            all_ratio_preds = []
            all_ratio_targets = []
            num_batches = 0

            for batch_idx, batch in enumerate(dataloaders[phase]):
                if len(batch) == 6:
                    features, position, _, label, adj, tls_ratio = batch
                    ratio_target = tls_ratio.float().to(device).squeeze(0)
                else:
                    features, position, _, label, adj = batch
                    ratio_target = None

                features = features.to(device)
                position = position.to(device)
                adj = adj.to(device)
                label = label.to(device).squeeze(0)
                batch_size = label.size(0)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    if getattr(model, 'predict_ratio', False) and ratio_target is not None:
                        preds, ratio_pred = model(features, position, adj)
                        _, probs = torch.max(preds, 1)
                        loss = loss_fn(preds, label, ratio_pred, ratio_target)
                    else:
                        preds = model(features, position, adj)
                        ratio_pred = None
                        _, probs = torch.max(preds, 1)
                        loss = loss_fn(preds, label)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * batch_size
                if hasattr(loss_fn, 'last_losses'):
                    running_loss_cls += loss_fn.last_losses['cls'] * loss_fn.alpha * batch_size
                    running_raw_cls += loss_fn.last_losses['cls'] * batch_size
                    if 'ratio_mse' in loss_fn.last_losses:
                        running_loss_ratio += loss_fn.last_losses['ratio_mse'] * getattr(loss_fn, 'delta', 1.0) * batch_size
                        running_raw_ratio += loss_fn.last_losses['ratio_mse'] * batch_size

                all_preds.append(probs)
                all_labels.append(label)
                all_logits.append(preds.detach())
                binary_pred = probs.long()
                binary_label = label.long()
                all_binary_preds.append(binary_pred)
                all_binary_labels.append(binary_label)
                if ratio_pred is not None:
                    all_ratio_preds.append(ratio_pred.detach())
                    all_ratio_targets.append(ratio_target)
                num_batches += 1

            all_preds = torch.cat(all_preds)
            all_labels = torch.cat(all_labels)
            all_logits = torch.cat(all_logits)
            all_binary_preds = torch.cat(all_binary_preds)
            all_binary_labels = torch.cat(all_binary_labels)
            total_patches = all_labels.size(0)

            epoch_loss = running_loss / total_patches
            epoch_loss_cls = running_loss_cls / total_patches
            epoch_loss_ratio = running_loss_ratio / total_patches
            epoch_raw_cls = running_raw_cls / total_patches
            epoch_raw_ratio = running_raw_ratio / total_patches

            epoch_acc = accuracy_metric(all_preds, all_labels).item()
            epoch_binary_f2 = binary_f2(all_binary_preds, all_binary_labels).item()

            softmax_probs = torch.softmax(all_logits, dim=1)
            epoch_auroc_binary = auroc_binary(softmax_probs[:, 1], all_binary_labels).item()

            if len(all_ratio_preds) > 0:
                all_ratio_pred = torch.cat(all_ratio_preds)
                all_ratio_target = torch.cat(all_ratio_targets)
                epoch_ratio_mse = torch.nn.functional.mse_loss(all_ratio_pred, all_ratio_target).item()
            else:
                epoch_ratio_mse = 0.0

            total_weighted = epoch_loss_cls + epoch_loss_ratio
            if total_weighted > 0:
                ratio_cls = epoch_loss_cls / total_weighted * 100
                ratio_loss_ratio = epoch_loss_ratio / total_weighted * 100
            else:
                ratio_cls = ratio_loss_ratio = 0

            # recall per class (手动计算，二分类)
            recall_0 = (all_preds[all_labels == 0] == 0).float().mean().item() if (all_labels == 0).sum() > 0 else 0.0
            recall_1 = (all_preds[all_labels == 1] == 1).float().mean().item() if (all_labels == 1).sum() > 0 else 0.0

            phase_logger = train_logger if phase == 'train' else val_logger
            phase_logger.info(
                'Epoch:[{}/{}]\t {}\t LossFn={}\t TotalLoss={:.4f}\t '
                'LossComp[cls({:.1f}%):{:.4f}|ratio({:.1f}%):{:.4f}]\t '
                'RawLoss[c:{:.4f}|r:{:.4f}]\t '
                'Acc={:.4f}\t BinaryF2={:.4f}\t '
                'RatioMSE={:.4f}\t '
                'AUROC[binary={:.4f}] '
                '[0:{:.3f} 1:{:.3f}]'.format(
                    epoch, num_epochs, phase, loss_fn_name,
                    epoch_loss,
                    ratio_cls, epoch_loss_cls,
                    ratio_loss_ratio, epoch_loss_ratio,
                    epoch_raw_cls, epoch_raw_ratio,
                    epoch_acc, epoch_binary_f2,
                    epoch_ratio_mse,
                    epoch_auroc_binary,
                    recall_0, recall_1
                )
            )

            list_data = [
                epoch, phase,
                epoch_loss,
                epoch_loss_cls,
                epoch_loss_ratio,
                epoch_raw_cls,
                epoch_raw_ratio,
                epoch_acc, epoch_binary_f2,
                epoch_ratio_mse,
                epoch_auroc_binary,
                recall_0, recall_1
            ]
            data = pd.DataFrame([list_data])

            if phase == 'train':
                data.to_csv(train_csv_file, mode='a', header=False, index=False)
                data.to_csv(checkpoint_train_csv, mode='a', header=False, index=False)
            else:
                data.to_csv(val_csv_file, mode='a', header=False, index=False)
                data.to_csv(checkpoint_val_csv, mode='a', header=False, index=False)

            if phase == 'val':
                if select_metric == 'auroc':
                    select_score = epoch_auroc_binary
                elif select_metric == 'auroc_r1':
                    # 均衡选模：排序能力与目标工作点各占一半
                    select_score = 0.5 * epoch_auroc_binary + 0.5 * _r1_at_r0(softmax_probs[:, 1], all_binary_labels)
                elif select_metric == 'r1_at_r0':
                    select_score = _r1_at_r0(softmax_probs[:, 1], all_binary_labels)
                else:
                    select_score = epoch_binary_f2
                improved = False
                if select_score > best_f2 + 1e-4:
                    improved = True
                    best_f2 = select_score

                if improved:
                    patience_counter = 0
                    best_epoch = epoch
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                    val_logger.info(
                        '*** New best {}={:.4f} at epoch {} ***'.format(
                            select_metric, best_f2, epoch
                        )
                    )
                else:
                    patience_counter += 1
                    val_logger.info('EarlyStopping counter: {}/{}'.format(patience_counter, patience))

                if patience_counter >= patience:
                    val_logger.info(
                        'Early stopping triggered! Best binary_f2: {:.4f} at epoch {}'.format(
                            best_f2, best_epoch
                        )
                    )
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
                        torch.save({
                            'epoch': best_epoch,
                            'model_state_dict': best_model_state,
                            'optimizer_state_dict': best_optimizer_state,
                            'best_f2': best_f2,
                            'train_id': train_id,
                        }, best_path)
                        val_logger.info('Best model saved to {}'.format(best_path))
                    return model, checkpoint_dir

        # 修复：原代码在此处误判 phase（恒为 'val'），调度器从未被调用，历史实验实际为恒定 lr
        if StepLR is not None:
            StepLR.step()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        train_logger.info('Training finished. Best binary_f2: {:.4f}'.format(best_f2))
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save({
            'epoch': best_epoch,
            'model_state_dict': best_model_state,
            'optimizer_state_dict': best_optimizer_state,
            'best_f2': best_f2,
            'train_id': train_id,
        }, best_path)
        train_logger.info('Best model saved to {}'.format(best_path))

    time_elapsed = time.time() - since
    train_logger.info(
        'Training complete in {:.0f}m {:.0f}s. Best binary_f2: {:.4f}'.format(
            time_elapsed // 60, time_elapsed % 60, best_f2
        )
    )

    return model, checkpoint_dir


def test_model(model, loss_fn, dataloader, checkpoint_dir, device, test_logger=None, train_id=None):
    if test_logger is None:
        test_logger = logging.getLogger()
    if train_id is None:
        train_id = BASE_TRAIN_ID

    best_ckpt_path = os.path.join(checkpoint_dir, 'best_model.pth')
    if not os.path.exists(best_ckpt_path):
        test_logger.warning(f'Best checkpoint not found at {best_ckpt_path}, skipping test.')
        return None

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    test_logger.info(f'Loaded best checkpoint from {best_ckpt_path} (epoch {ckpt.get("epoch", "?")})')

    accuracy_metric = Accuracy(task="multiclass", num_classes=2).to(device)
    binary_f2 = FBetaScore(task="binary", beta=4.0).to(device)
    auroc_binary = BinaryAUROC().to(device)

    running_loss = 0.0
    running_loss_cls = 0.0
    running_loss_ratio = 0.0
    running_raw_cls = 0.0
    running_raw_ratio = 0.0

    all_preds = []
    all_labels = []
    all_binary_preds = []
    all_binary_labels = []
    all_logits = []
    all_ratio_preds = []
    all_ratio_targets = []
    total_patches = 0

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 6:
                features, position, _, label, adj, tls_ratio = batch
                ratio_target = tls_ratio.float().to(device).squeeze(0)
            else:
                features, position, _, label, adj = batch
                ratio_target = None

            features = features.to(device)
            position = position.to(device)
            adj = adj.to(device)
            label = label.to(device).squeeze(0)
            batch_size = label.size(0)

            if getattr(model, 'predict_ratio', False) and ratio_target is not None:
                preds, ratio_pred = model(features, position, adj)
                _, probs = torch.max(preds, 1)
                loss = loss_fn(preds, label, ratio_pred, ratio_target)
            else:
                preds = model(features, position, adj)
                ratio_pred = None
                _, probs = torch.max(preds, 1)
                loss = loss_fn(preds, label)

            running_loss += loss.item() * batch_size
            if hasattr(loss_fn, 'last_losses'):
                running_loss_cls += loss_fn.last_losses['cls'] * loss_fn.alpha * batch_size
                running_raw_cls += loss_fn.last_losses['cls'] * batch_size
                if 'ratio_mse' in loss_fn.last_losses:
                    running_loss_ratio += loss_fn.last_losses['ratio_mse'] * getattr(loss_fn, 'delta', 1.0) * batch_size
                    running_raw_ratio += loss_fn.last_losses['ratio_mse'] * batch_size

            all_preds.append(probs)
            all_labels.append(label)
            all_logits.append(preds)
            binary_pred = probs.long()
            binary_label = label.long()
            all_binary_preds.append(binary_pred)
            all_binary_labels.append(binary_label)
            if ratio_pred is not None:
                all_ratio_preds.append(ratio_pred)
                all_ratio_targets.append(ratio_target)
            total_patches += batch_size

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_logits = torch.cat(all_logits)
    all_binary_preds = torch.cat(all_binary_preds)
    all_binary_labels = torch.cat(all_binary_labels)

    epoch_loss = running_loss / total_patches
    epoch_loss_cls = running_loss_cls / total_patches
    epoch_loss_ratio = running_loss_ratio / total_patches
    epoch_raw_cls = running_raw_cls / total_patches
    epoch_raw_ratio = running_raw_ratio / total_patches

    epoch_acc = accuracy_metric(all_preds, all_labels).item()
    epoch_binary_f2 = binary_f2(all_binary_preds, all_binary_labels).item()

    softmax_probs = torch.softmax(all_logits, dim=1)
    epoch_auroc_binary = auroc_binary(softmax_probs[:, 1], all_binary_labels).item()

    if len(all_ratio_preds) > 0:
        all_ratio_pred = torch.cat(all_ratio_preds)
        all_ratio_target = torch.cat(all_ratio_targets)
        epoch_ratio_mse = torch.nn.functional.mse_loss(all_ratio_pred, all_ratio_target).item()
    else:
        epoch_ratio_mse = 0.0

    recall_0 = (all_preds[all_labels == 0] == 0).float().mean().item() if (all_labels == 0).sum() > 0 else 0.0
    recall_1 = (all_preds[all_labels == 1] == 1).float().mean().item() if (all_labels == 1).sum() > 0 else 0.0

    total_weighted = epoch_loss_cls + epoch_loss_ratio
    if total_weighted > 0:
        ratio_cls = epoch_loss_cls / total_weighted * 100
        ratio_loss_ratio = epoch_loss_ratio / total_weighted * 100
    else:
        ratio_cls = ratio_loss_ratio = 0

    test_logger.info(
        'TEST\t LossFn={}\t TotalLoss={:.4f}\t '
        'LossComp[cls({:.1f}%):{:.4f}|ratio({:.1f}%):{:.4f}]\t '
        'RawLoss[c:{:.4f}|r:{:.4f}]\t '
        'Acc={:.4f}\t BinaryF2={:.4f}\t '
        'RatioMSE={:.4f}\t '
        'AUROC[binary={:.4f}] '
        '[0:{:.3f} 1:{:.3f}]'.format(
            loss_fn.__class__.__name__,
            epoch_loss,
            ratio_cls, epoch_loss_cls,
            ratio_loss_ratio, epoch_loss_ratio,
            epoch_raw_cls, epoch_raw_ratio,
            epoch_acc, epoch_binary_f2,
            epoch_ratio_mse,
            epoch_auroc_binary,
            recall_0, recall_1
        )
    )

    csv_dir = os.path.join(checkpoint_dir, 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    test_csv_file = os.path.join(csv_dir, f'test_metrics_{train_id}.csv')
    header = [
        'epoch', 'phase',
        'total_loss', 'weighted_cls', 'weighted_ratio',
        'raw_cls', 'raw_ratio',
        'accuracy', 'binary_f2',
        'ratio_mse',
        'auroc_binary',
        'recall_0', 'recall_1'
    ]
    list_data = [
        ckpt.get('epoch', -1), 'test',
        epoch_loss,
        epoch_loss_cls,
        epoch_loss_ratio,
        epoch_raw_cls,
        epoch_raw_ratio,
        epoch_acc, epoch_binary_f2,
        epoch_ratio_mse,
        epoch_auroc_binary,
        recall_0, recall_1
    ]
    if not os.path.exists(test_csv_file):
        pd.DataFrame([header]).to_csv(test_csv_file, mode='w', header=False, index=False)
    pd.DataFrame([list_data]).to_csv(test_csv_file, mode='a', header=False, index=False)

    test_logger.info(f'Test results saved to {test_csv_file}')
    return {
        'loss': epoch_loss,
        'accuracy': epoch_acc,
        'binary_f2': epoch_binary_f2,
        'ratio_mse': epoch_ratio_mse,
        'auroc_binary': epoch_auroc_binary,
        'recalls': [recall_0, recall_1],
    }


# ========================= Pipeline =========================

def build_dataloaders(split, max_patches_train, ratio_threshold=0.0):
    datasets = {
        'train': WSIVirchowPacked(
            sample_list=split['train'],
            max_patches=max_patches_train,
            deterministic=False,
            ratio_threshold=ratio_threshold,
        ),
        'val': WSIVirchowPacked(
            sample_list=split['val'],
            max_patches=None,
            deterministic=True,
            ratio_threshold=0.0,  # 验证集使用完整标签，不过滤
        ),
        'test': WSIVirchowPacked(
            sample_list=split['test'],
            max_patches=None,
            deterministic=True,
            ratio_threshold=0.0,  # 测试集使用完整标签，不过滤
        )
    }
    dataloaders = {
        x: DataLoader(
            datasets[x],
            batch_size=1,
            num_workers=4,
            shuffle=(x == 'train')
        )
        for x in ['train', 'val', 'test']
    }
    return datasets, dataloaders


def compute_class_weight(datasets):
    tr_labs = list(datasets['train'].lbl_dict.values())
    labels_all = torch.cat(tr_labs).cpu().numpy()
    classes = np.unique(labels_all)
    class_counts = np.bincount(labels_all.astype(int), minlength=len(classes))
    class_counts = np.where(class_counts == 0, 1, class_counts)
    class_weight_raw = 1.0 / np.sqrt(class_counts)
    class_weight = class_weight_raw / class_weight_raw[0]
    class_weight = np.clip(class_weight, 0.1, 20.0)
    class_weight = torch.tensor(class_weight, dtype=torch.float32)
    print(f'Class counts: {class_counts}')
    print(f'Class weights: {class_weight.numpy()}')
    if len(classes) < 2:
        class_weight = nn.functional.pad(class_weight, (0, 2 - len(classes)), mode='constant', value=1.0)
    return class_weight.to(device)


def run_single_config(cfg, split):
    config_name = cfg['name']
    train_id = f"{BASE_TRAIN_ID}_{config_name}"
    print(f"\n{'='*60}")
    print(f"开始训练配置: {config_name} (ID: {train_id})")
    print(f"{'='*60}")

    checkpoint_dir = os.path.join(runs_dir, f'checkpoints_{train_id}')
    log_dir = os.path.join(checkpoint_dir, 'logs')
    csv_dir = os.path.join(checkpoint_dir, 'csv')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    datasets, dataloaders = build_dataloaders(split, cfg['max_patches'], ratio_threshold=cfg.get('ratio_threshold', 0.0))
    class_weight = compute_class_weight(datasets)

    model = PatchClassifier(
        dim=cfg['virchow_dim'],
        dropout=cfg['dropout'],
        n_pos=cfg['n_pos'],
        num_class=cfg['num_class'],
        depth2=cfg['depth2'],
        depth3=cfg['depth3'],
        heads=cfg['heads'],
        policy=cfg['policy'],
        predict_ratio=cfg.get('predict_ratio', False),
        proj_dim=cfg.get('proj_dim', 0),
        gnn_mode=cfg.get('gnn_mode', 'orig'),
        jk_mode=cfg.get('jk_mode', 'lstm')
    ).to(device)

    loss_fn = BinaryLossWithRatio(
        class_weight=class_weight,
        alpha=cfg.get('loss_alpha', 1.0),
        delta=cfg.get('loss_delta', 20.0),
        device=device,
        label_mode=cfg.get('label_mode', 'hard'),
        soft_ratio_ref=cfg.get('soft_ratio_ref', 0.05),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler_type = cfg.get('scheduler_type', 'step')
    if scheduler_type == 'cosine':
        StepLR = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.get('cosine_tmax', 100), eta_min=cfg['lr'] * 0.01)
    elif scheduler_type == 'none':
        StepLR = None
    else:
        StepLR = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['scheduler_step_size'], gamma=cfg['scheduler_gamma'])

    train_log_file = os.path.join(log_dir, f'train_{train_id}.log')
    val_log_file = os.path.join(log_dir, f'val_{train_id}.log')
    train_logger = get_logger(train_log_file, name=f'train_{train_id}')
    val_logger = get_logger(val_log_file, name=f'val_{train_id}')

    train_logger.info(f'start training... [Config: {config_name}, ID: {train_id}]')
    train_logger.info('========== Hyperparameters ==========')
    for k, v in cfg.items():
        train_logger.info(f'{k}={v}')
    train_logger.info(f'Device: {device}')
    train_logger.info('=====================================')

    model, best_ckpt_dir = train_model(
        model, loss_fn, optimizer, StepLR, dataloaders,
        num_epochs=cfg['num_epochs'],
        patience=cfg['patience'],
        checkpoint_dir=checkpoint_dir,
        train_logger=train_logger,
        val_logger=val_logger,
        train_id=train_id,
        csv_dir=csv_dir,
        select_metric=cfg.get('select_metric', 'f4')
    )

    train_logger.info(f'Training finished! [Config: {config_name}, ID: {train_id}]')

    # ========== Test with best checkpoint ==========
    test_log_file = os.path.join(log_dir, f'test_{train_id}.log')
    test_logger = get_logger(test_log_file, name=f'test_{train_id}')
    test_logger.info(f'start testing... [Config: {config_name}, ID: {train_id}]')
    test_results = test_model(
        model, loss_fn, dataloaders['test'],
        checkpoint_dir=checkpoint_dir,
        device=device,
        test_logger=test_logger,
        train_id=train_id
    )
    if test_results is not None:
        train_logger.info(
            f'Test results [Config: {config_name}] - '
            f'Acc={test_results["accuracy"]:.4f} '
            f'BinaryF2={test_results["binary_f2"]:.4f} '
            f'AUROC_binary={test_results["auroc_binary"]:.4f}'
        )
    # ================================================

    return model, checkpoint_dir


# ========================= Main =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Virchow2 Precomputed Feature Binary Training')
    parser.add_argument('--device', type=str, default='cuda:1',
                        help='Device to use, e.g. cuda:0, cuda:3, or cpu')
    parser.add_argument('--split', type=str,
                        required=True,
                        help='packed_split.json 路径（可用全量统一拆分版本）')
    parser.add_argument('--n-pos', type=int, default=0,
                        help='位置 embedding 表大小，0=使用 CONFIGS 中的 n_pos；'
                             '大坐标网格数据（如 mpp 0.5/1.0）需调大，建议不小于 max(coord)+1')
    parser.add_argument('--loss-delta', type=float, default=-1.0,
                        help='tls_ratio 回归损失权重，-1=使用 CONFIGS 中的 loss_delta；'
                             '0=完全去掉 ratio 辅助损失；6 月最佳模型实际值为 1')
    parser.add_argument('--depth2', type=int, default=0, help='Transformer 层数，0=用 CONFIGS')
    parser.add_argument('--depth3', type=int, default=0, help='GNN 层数，0=用 CONFIGS')
    parser.add_argument('--heads', type=int, default=0, help='注意力头数，0=用 CONFIGS')
    parser.add_argument('--dropout', type=float, default=-1.0, help='dropout，-1=用 CONFIGS')
    parser.add_argument('--run-name', type=str, default='',
                        help='覆盖 CONFIGS 中的 name，用于区分实验输出目录')
    parser.add_argument('--ratio-threshold', type=float, default=-1.0,
                        help='训练集 tls_ratio 改标阈值，-1=使用 CONFIGS；0=不改标（训练/评估标签同定义）')
    parser.add_argument('--label-mode', type=str, default='', choices=['', 'hard', 'soft'],
                        help='标签模式，空=使用 CONFIGS；soft=按 tls_ratio 生成软标签（自动关闭 ratio 改标）')
    parser.add_argument('--soft-ratio-ref', type=float, default=-1.0,
                        help='软标签参考值 p_pos=clip(tls_ratio/ref,0,1)，-1=使用 CONFIGS')
    parser.add_argument('--proj-dim', type=int, default=-1,
                        help='入口投影维度（E3），-1=使用 CONFIGS；0=不投影，512=投影到 512')
    parser.add_argument('--gnn-mode', type=str, default='', choices=['', 'orig', 'selfloop_residual'],
                        help='GNN 模式，空=使用 CONFIGS；selfloop_residual=E2 自环+残差')
    parser.add_argument('--jk-mode', type=str, default='', choices=['', 'lstm', 'mean', 'last'],
                        help='JK 聚合模式，空=使用 CONFIGS；mean/last=E3 去 LSTM')
    parser.add_argument('--select-metric', type=str, default='', choices=['', 'f4', 'auroc', 'r1_at_r0', 'auroc_r1'],
                        help='选模/早停指标，空=使用 CONFIGS；auroc_r1=0.5*AUROC+0.5*R1@R0')
    parser.add_argument('--lr', type=float, default=-1.0, help='学习率，-1=使用 CONFIGS')
    parser.add_argument('--scheduler-type', type=str, default='', choices=['', 'step', 'cosine', 'none'],
                        help='调度类型，空=使用 CONFIGS')
    parser.add_argument('--cosine-tmax', type=int, default=0, help='cosine T_max，0=使用 CONFIGS')
    parser.add_argument('--out-dir', type=str, default=str(_PROJECT_ROOT / 'runs'), help='Output root directory for checkpoints and logs')
    args = parser.parse_args()

    runs_dir = args.out_dir
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f'CUDA 可用: {torch.cuda.is_available()}')
    print(f'使用设备: {device}')

    split_path = args.split

    if not os.path.exists(split_path):
        print(f"[ERROR] 找不到特征 split 文件: {split_path}")
        print("Please run src/preprocessing/pack_virchow2.py first to generate packed_split.json.")
        exit(1)

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    for cfg in CONFIGS:
        if args.n_pos > 0 or args.loss_delta >= 0 or args.depth2 > 0 or args.depth3 > 0 or args.heads > 0 or args.dropout >= 0 or args.ratio_threshold >= 0 or args.label_mode or args.soft_ratio_ref >= 0 or args.proj_dim >= 0 or args.gnn_mode or args.jk_mode or args.select_metric or args.lr >= 0 or args.scheduler_type or args.cosine_tmax > 0:
            cfg = dict(cfg)
        if args.n_pos > 0:
            cfg['n_pos'] = args.n_pos
        if args.loss_delta >= 0:
            cfg['loss_delta'] = args.loss_delta
        if args.depth2 > 0:
            cfg['depth2'] = args.depth2
        if args.depth3 > 0:
            cfg['depth3'] = args.depth3
        if args.heads > 0:
            cfg['heads'] = args.heads
        if args.dropout >= 0:
            cfg['dropout'] = args.dropout
        if args.ratio_threshold >= 0:
            cfg['ratio_threshold'] = args.ratio_threshold
        if args.label_mode:
            cfg['label_mode'] = args.label_mode
            if args.label_mode == 'soft':
                cfg['ratio_threshold'] = 0.0  # 软标签模式下不做硬改标，否则低 ratio 正样本拿不到 ratio 信号
        if args.soft_ratio_ref >= 0:
            cfg['soft_ratio_ref'] = args.soft_ratio_ref
        if args.proj_dim >= 0:
            cfg['proj_dim'] = args.proj_dim
        if args.gnn_mode:
            cfg['gnn_mode'] = args.gnn_mode
        if args.jk_mode:
            cfg['jk_mode'] = args.jk_mode
        if args.select_metric:
            cfg['select_metric'] = args.select_metric
        if args.lr >= 0:
            cfg['lr'] = args.lr
        if args.scheduler_type:
            cfg['scheduler_type'] = args.scheduler_type
        if args.cosine_tmax > 0:
            cfg['cosine_tmax'] = args.cosine_tmax
        if args.run_name:
            cfg['name'] = args.run_name
        try:
            model, ckpt_dir = run_single_config(cfg, split)
        except Exception as e:
            print(f"配置 {cfg['name']} 训练失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n所有配置训练完成！全局ID: {BASE_TRAIN_ID}")
