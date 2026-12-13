#!/usr/bin/env python
# coding: utf-8

"""
Virchow2 特征打包脚本
=====================
基于 data_pack.py 修改，在打包时直接提取 Virchow2 特征。

与原版 data_pack.py 的区别：
    - 不再保存原始 patch 图像 [N, 3, H, W]
    - 保存 Virchow2 预计算特征 [N, virchow_dim]
    - 每个 sample 内部用 chunk 切分，防止单张 WSI patch 过多导致 OOM

输出 .pt 结构（兼容 train_model_virchow_precomputed.py）：
    - features:   [N, virchow_dim]
    - positions:  [N, 2]   (coord_x, coord_y)
    - centers:    [N, 2]   (image_x, image_y)
    - labels:     [N]
    - adj:        [N, N]
    - sample_id:  str

前置依赖：
    pip install 'timm>=0.9.11' torch torchvision pillow numpy pandas tqdm
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import transforms
from scipy.spatial import distance


# ========================= Virchow2 加载 =========================

def load_virchow(checkpoint_path):
    try:
        import timm
        from timm.layers import SwiGLUPacked
    except ImportError:
        print("[ERROR] 请先安装 timm: pip install 'timm>=0.9.11'")
        sys.exit(1)

    model = timm.create_model(
        "vit_huge_patch14_224",
        pretrained=False,
        num_classes=0,
        reg_tokens=4,
        mlp_ratio=5.3375,
        init_values=1e-5,
        global_pool="",
        mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    )

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if any(k.startswith("model.") for k in state_dict.keys()):
        state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


# ========================= 图像预处理 =========================

VIRCHOW_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def read_patch_for_virchow(patch_path):
    """读取 patch 图像并做 Virchow2 标准预处理，返回 [3, 224, 224]"""
    img = Image.open(patch_path).convert("RGB")
    tensor = VIRCHOW_TRANSFORM(img)  # [3, 224, 224]
    return tensor


# ========================= 邻接矩阵（与原版一致）=========================

def calcADJ(coord, k=8, distanceType='euclidean', pruneTag='Grid'):
    spatialMatrix = coord
    nodes = spatialMatrix.shape[0]
    Adj = torch.zeros((nodes, nodes), dtype=torch.float32)

    for i in np.arange(spatialMatrix.shape[0]):
        tmp = spatialMatrix[i, :].reshape(1, -1)
        distMat = distance.cdist(tmp, spatialMatrix, distanceType)

        kk = k
        if kk == 0:
            kk = spatialMatrix.shape[0] - 1

        res = distMat.argsort()[:, :kk + 1]
        tmpdist = distMat[0, res[0][1:kk + 1]]
        boundary = np.mean(tmpdist) + np.std(tmpdist)

        for j in np.arange(1, kk + 1):
            if pruneTag == 'NA':
                Adj[i][res[0][j]] = 1.0
            elif pruneTag == 'STD':
                if distMat[0, res[0][j]] <= boundary:
                    Adj[i][res[0][j]] = 1.0
            elif pruneTag == 'Grid':
                if distMat[0, res[0][j]] <= 2 ** (1 / 2):
                    Adj[i][res[0][j]] = 1.0
    return Adj


# ========================= 核心打包函数 =========================

def pack_one_sample_virchow(sample, out_dir, model, device,
                            virchow_dim=2560, chunk_size=64,
                            neighs=8, prune='Grid'):
    """
    打包单个样本：读取 patch → 提取 Virchow2 特征 → 保存 .pt
    """
    sample_id = sample["id"]
    csv_dir = sample["csv_dir"]
    patch_root = sample["patch_root"]

    csv_path = os.path.join(csv_dir, f"{sample_id}.csv")
    meta_df = pd.read_csv(csv_path)

    # 兼容新旧 CSV 列名
    if "label" in meta_df.columns:
        labels = pd.to_numeric(meta_df["label"], errors="raise").astype(np.int64).values
    else:
        labels = pd.to_numeric(meta_df["TLS"], errors="raise").astype(np.int64).values
    labels = torch.tensor(labels, dtype=torch.long)

    coord = meta_df[["coord_x", "coord_y"]].values.astype(np.float32)
    centers = meta_df[["image_x", "image_y"]].values.astype(np.float32)

    if "tls_ratio" in meta_df.columns:
        tls_ratio = pd.to_numeric(meta_df["tls_ratio"], errors="coerce").fillna(0.0).values.astype(np.float32)
    else:
        tls_ratio = np.zeros(len(meta_df), dtype=np.float32)
    tls_ratio = torch.from_numpy(tls_ratio)

    sample_patch_dir = os.path.join(patch_root, sample_id)
    patch_col = "patch_name" if "patch_name" in meta_df.columns else "Unnamed: 0"
    patch_paths = [
        os.path.join(sample_patch_dir, f"{str(row[patch_col])}.png")
        for _, row in meta_df.iterrows()
    ]

    # ---- 读取所有 patch 图像（多线程并行：PNG 解码在 C 层释放 GIL，IO 密集场景近线性加速）----
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=32) as ex:
        patch_tensors = list(ex.map(read_patch_for_virchow, patch_paths))
    patches = torch.stack(patch_tensors, dim=0)  # [N, 3, 224, 224]

    # ---- 计算邻接矩阵 ----
    adj = calcADJ(coord, neighs, pruneTag=prune)

    # ---- 过滤孤立节点（与原版一致）----
    num_neigh = adj.sum(1, keepdim=True)
    keep = num_neigh.nonzero()[:, 0]

    patches = patches.index_select(0, keep)
    coord = coord[keep.numpy()]
    centers = centers[keep.numpy()]
    labels = labels.index_select(0, keep)
    tls_ratio = tls_ratio.index_select(0, keep)
    adj = adj.index_select(0, keep).index_select(1, keep)

    N = patches.shape[0]

    # ---- chunk 切分过 Virchow2 ----
    features = []
    with torch.inference_mode():
        for i in range(0, N, chunk_size):
            chunk = patches[i:i + chunk_size].to(device)
            if chunk.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(chunk)
            else:
                output = model(chunk)

            class_token = output[:, 0]       # [chunk, 1280]
            patch_tokens = output[:, 5:]     # [chunk, 256, 1280]

            if virchow_dim == 2560:
                emb = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
            else:
                emb = class_token

            features.append(emb.cpu().float())

    features = torch.cat(features, dim=0)  # [N, virchow_dim]

    coord_tensor = torch.from_numpy(coord)
    centers_tensor = torch.from_numpy(centers)

    packed = {
        "sample_id": sample_id,
        "features": features,           # [N, virchow_dim]
        "positions": coord_tensor,      # [N, 2]
        "centers": centers_tensor,      # [N, 2]
        "labels": labels,               # [N]
        "tls_ratio": tls_ratio,         # [N]
        "adj": adj,                     # [N, N]
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{sample_id}.pt")
    torch.save(packed, out_path)
    return out_path


# ========================= 批量打包 =========================

def pack_all_samples(split_json, out_dir, model, device,
                     virchow_dim=2560, chunk_size=64,
                     phases=("train", "val", "test"),
                     neighs=8, prune='Grid', skip_existing=False):
    with open(split_json, "r", encoding="utf-8") as f:
        split = json.load(f)

    packed_index = {}

    for phase in phases:
        if phase not in split:
            continue

        packed_index[phase] = []
        for sample in tqdm(split[phase], desc=f"Packing {phase} (Virchow2)"):
            sample_id = sample["id"]
            pt_path = os.path.join(out_dir, f"{sample_id}.pt")

            if skip_existing and os.path.exists(pt_path):
                pass
            else:
                pt_path = pack_one_sample_virchow(
                    sample, out_dir, model, device,
                    virchow_dim=virchow_dim, chunk_size=chunk_size,
                    neighs=neighs, prune=prune
                )

            sample_new = dict(sample)
            sample_new["pt_path"] = pt_path
            packed_index[phase].append(sample_new)

    packed_index_path = os.path.join(out_dir, "packed_split.json")
    with open(packed_index_path, "w", encoding="utf-8") as f:
        json.dump(packed_index, f, indent=2, ensure_ascii=False)

    print(f"Saved packed index to: {packed_index_path}")


# ========================= Main =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Virchow2 特征打包")
    parser.add_argument("--split", type=str, required=True,
                        help="原始 split.json 路径（包含 csv_dir / patch_root 信息）")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="输出目录（存放 Virchow2 特征 .pt 文件）")
    parser.add_argument("--virchow-dim", type=int, default=2560, choices=[1280, 2560],
                        help="输出特征维度")
    parser.add_argument("--chunk-size", type=int, default=64,
                        help="单 sample 内部 chunk 大小")
    parser.add_argument("--ckpt", type=str,
                        default=os.environ.get("VIRCHOW2_CKPT", ""),
                        help="Virchow2 本地权重路径")
    parser.add_argument("--neighs", type=int, default=8)
    parser.add_argument("--prune", type=str, default="Grid", choices=["NA", "STD", "Grid"])
    parser.add_argument("--skip-existing", action="store_true",
                        help="跳过已存在的 .pt 文件")
    parser.add_argument("--gpu", type=int, default=0,
                        help="指定 GPU 卡号，例如 0 或 1")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 使用设备: {device}")
    print(f"[INFO] 加载 Virchow2...")
    if not args.ckpt or not os.path.exists(args.ckpt):
        raise SystemExit("[ERROR] Virchow2 checkpoint not found. Pass --ckpt or set VIRCHOW2_CKPT.")
    model = load_virchow(args.ckpt).to(device)
    print(f"[INFO] Virchow2 加载完成，特征维度: {args.virchow_dim}")

    pack_all_samples(
        split_json=args.split,
        out_dir=args.out_dir,
        model=model,
        device=device,
        virchow_dim=args.virchow_dim,
        chunk_size=args.chunk_size,
        phases=("train", "val", "test"),
        neighs=args.neighs,
        prune=args.prune,
        skip_existing=args.skip_existing,
    )

    print("\n[OK] 全部打包完成！")
    print(f"    输出目录: {args.out_dir}")
    print(f"    Next step: pass --split {args.out_dir}/packed_split.json to Stage-1/Stage-2 training.")
