#!/usr/bin/env python
# coding: utf-8
"""Two-stage cascade inference core (Stage-1 mpp 1.0 -> region building -> Stage-2 mpp 0.5).

Implements the frozen inference methodology:
1. Stage-1 (mpp 1.0, 224x224 px): patch-level TLS probability (p) and area ratio (rhat).
2. Post-processing:
   - Threshold p >= 0.5
   - 5x5 grid neighborhood isolated-positive filter (Chebyshev distance <= 2)
   - Core-expansion region building: 8-connected cores (p >= 0.5 & rhat >= 0.3)
     expanded via multi-source BFS to adjacent positives with rhat >= 0.05
   - Physical footprint mapping (+-112 um) onto mpp 0.5 patches
3. Stage-2 (mpp 0.5, 224x224 px): 4-fold deployment ensemble, each binarized at its
   own frozen validation threshold (max recall subject to specificity >= 0.92),
   with >= 2/4 majority voting for TLS-3. Single-patch regions (n_patches == 1)
   are marked as `size1_below_training_support` and not scored as TLS-3.
"""
import argparse
import json
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.training.train_stage1 import PatchClassifier  # noqa: E402
from src.training import stage2_core as v4  # noqa: E402

DEFAULT_STAGE1_THR = 0.5
STAGE1_MPP = 1.0
STAGE2_MPP = 0.5
FOOTPRINT_HALF_UM = 112.0 * STAGE1_MPP  # half of 224 px * 1.0 um/px
RATIO_CORE = 0.3
RATIO_EDGE = 0.05


# ================= Stage-1 =================

def load_stage1(ckpt_path: Path | str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    n_pos = int(sd["x_embed.weight"].shape[0])
    model = PatchClassifier(
        dim=2560, dropout=0.2, n_pos=n_pos, num_class=2,
        depth2=4, depth3=2, heads=8, policy="mean",
        predict_ratio=True, proj_dim=512, gnn_mode="orig",
        jk_mode="mean",
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


def stage1_infer(model, pt_path: Path | str, device):
    """Whole-slide Stage-1 inference returning (prob, gt_binary, positions, centers)."""
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    feats = d["features"].unsqueeze(0).to(device)
    pos = d["positions"].long().unsqueeze(0).to(device)
    adj = d["adj"].unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(feats, pos, adj)
    logits = out[0] if isinstance(out, tuple) else out
    prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    labels = d["labels"].numpy()
    gt_binary = np.where(labels > 0, 1, 0) if (labels >= 0).any() else None
    return prob, gt_binary, d["positions"].numpy(), d["centers"].numpy()


def stage1_infer_with_ratio(model, pt_path: Path | str, device):
    """Whole-slide Stage-1 inference returning (prob, rhat, gt_binary, positions, centers)."""
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    feats = d["features"].unsqueeze(0).to(device)
    pos = d["positions"].long().unsqueeze(0).to(device)
    adj = d["adj"].unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(feats, pos, adj)
    logits, rhat = out[0], out[1]
    prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    labels = d["labels"].numpy()
    gt_binary = np.where(labels > 0, 1, 0) if (labels >= 0).any() else None
    return (
        prob,
        rhat.cpu().numpy().reshape(-1),
        gt_binary,
        d["positions"].numpy(),
        d["centers"].numpy(),
    )


def remove_isolated_positives(pos_mask: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Remove positive patches with zero other positives in their 5x5 grid neighborhood."""
    pos_idx = np.where(pos_mask)[0]
    if len(pos_idx) == 0:
        return pos_mask
    pos_set = set(map(tuple, positions[pos_idx].tolist()))
    keep = pos_mask.copy()
    for i in pos_idx:
        x, y = int(positions[i][0]), int(positions[i][1])
        neighbours = sum(
            (x + dx, y + dy) in pos_set
            for dx in (-2, -1, 0, 1, 2)
            for dy in (-2, -1, 0, 1, 2)
            if not (dx == 0 and dy == 0)
        )
        if neighbours == 0:
            keep[i] = False
    return keep


# ================= Region Building =================

def build_candidate_regions(prob, pos_mask, centers2_um, pack05):
    """Baseline region building: connected components of Stage-1 positive footprints."""
    centers5_um = pack05["centers"].numpy().astype(float) * STAGE2_MPP
    covered = np.zeros(len(centers5_um), dtype=bool)
    cover_prob = np.full(len(centers5_um), np.nan)
    for i in np.where(pos_mask)[0]:
        m = (
            (np.abs(centers5_um[:, 0] - centers2_um[i][0]) <= FOOTPRINT_HALF_UM)
            & (np.abs(centers5_um[:, 1] - centers2_um[i][1]) <= FOOTPRINT_HALF_UM)
        )
        covered |= m
        cover_prob[m] = np.fmax(cover_prob[m], prob[i])
    idx = np.where(covered)[0]
    if len(idx) == 0:
        return [], cover_prob
    adj = pack05["adj"].numpy()
    sub = csr_matrix(adj[np.ix_(idx, idx)] > 0)
    n_comp, comp = connected_components(sub, directed=False)
    regions = [{"indices": idx[comp == r]} for r in range(n_comp)]
    return regions, cover_prob


def _grid_neighbors(positions: np.ndarray) -> dict[int, list[int]]:
    cell = {tuple(p): i for i, p in enumerate(positions.tolist())}
    nbrs = {}
    for (x, y), i in cell.items():
        ns = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = cell.get((x + dx, y + dy))
                if j is not None:
                    ns.append(j)
        nbrs[i] = ns
    return nbrs


def build_regions_by_ratio(
    prob,
    rhat,
    pos_mask,
    positions,
    centers,
    pack05,
    r_core: float = RATIO_CORE,
    r_edge: float = RATIO_EDGE,
):
    """Frozen ratio-guided core-expansion region construction."""
    nbrs = _grid_neighbors(positions)
    core_mask = pos_mask & (rhat >= r_core)
    grow_mask = pos_mask & (rhat >= r_edge)
    seen, cores = set(), []
    for i in np.where(core_mask)[0]:
        if i in seen:
            continue
        stack, comp = [int(i)], []
        seen.add(int(i))
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in nbrs[u]:
                if core_mask[v] and v not in seen:
                    seen.add(v)
                    stack.append(v)
        cores.append(comp)
    assign = np.full(len(prob), -1, dtype=int)
    dq = deque()
    for ci, comp in enumerate(cores):
        for u in comp:
            assign[u] = ci
            dq.append(u)
    while dq:
        u = dq.popleft()
        for v in nbrs[u]:
            if grow_mask[v] and assign[v] == -1:
                assign[v] = assign[u]
                dq.append(v)
    centers_um = centers.astype(float) * STAGE1_MPP
    regions, cover_prob = [], np.full(len(pack05["centers"]), np.nan)
    centers5_um = pack05["centers"].numpy().astype(float) * STAGE2_MPP
    for ci in range(len(cores)):
        group = np.where(assign == ci)[0]
        covered = np.zeros(len(centers5_um), dtype=bool)
        for i in group:
            covered |= (
                (np.abs(centers5_um[:, 0] - centers_um[i][0]) <= FOOTPRINT_HALF_UM)
                & (np.abs(centers5_um[:, 1] - centers_um[i][1]) <= FOOTPRINT_HALF_UM)
            )
            cover_prob[covered] = np.fmax(cover_prob[covered], prob[i])
        idx = np.where(covered)[0]
        if len(idx):
            regions.append({"indices": idx})
    return regions, cover_prob


# ================= Stage-2 =================

def spec92_thr(y, s) -> float:
    """Select the score threshold maximizing recall subject to specificity >= 0.92."""
    best_rec, best_thr = -1.0, 0.5
    for t in np.unique(np.concatenate([[0.0], s, [1.0001]])):
        p = (s >= t).astype(int)
        tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        if tn / max(tn + fp, 1) >= 0.92:
            r = int(((p == 1) & (y == 1)).sum()) / max((y == 1).sum(), 1)
            if r > best_rec:
                best_rec, best_thr = r, float(t)
    return best_thr


class Stage2Deploy:
    """4-fold Stage-2 deployment ensemble using frozen per-fold thresholds."""

    def __init__(self, run_dir: Path | str, device, manifest_path: Path | str | None = None):
        run_dir = Path(run_dir)
        self.v4 = v4
        self.device = device
        mpath = Path(manifest_path) if manifest_path else (run_dir / "deployment_manifest.json")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        self.models, self.thresholds = [], []
        for fold in manifest["folds"]:
            ckpt_spec = Path(fold["checkpoint"])
            ckpt_path = ckpt_spec if ckpt_spec.is_absolute() else (run_dir / ckpt_spec)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt.get("config", v4.CONFIG)
            model = v4.LightweightPatchClassifierStage2(
                input_dim=cfg["virchow_dim"],
                model_dim=cfg["model_dim"],
                position_bins=cfg["position_bins"],
                transformer_depth=cfg["transformer_depth"],
                gnn_depth=cfg["gnn_depth"],
                heads=cfg["heads"],
                dropout=cfg["dropout"],
            ).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.models.append(model)
            self.thresholds.append(float(fold["threshold_spec92"]))
        self.n = len(self.models)

    @torch.no_grad()
    def score_region(self, features, positions, adj):
        feats = features.unsqueeze(0).to(self.device)
        pos = positions.long().unsqueeze(0).to(self.device)
        adj_d = adj.to(self.device)
        scores = []
        for model in self.models:
            logits = model(feats, pos, adj_d)
            region_logit = self.v4.topk_region_logit(
                logits,
                self.v4.CONFIG["topk_fraction"],
                self.v4.CONFIG["topk_min"],
                self.v4.CONFIG["topk_max"],
            )
            scores.append(float(torch.sigmoid(region_logit).item()))
        scores = np.array(scores)
        votes = int((scores >= np.array(self.thresholds)).sum())
        return scores, float(scores.mean()), votes


class Stage2Ensemble:
    """Nested 5x4 CV ensemble (recomputes spec >= 0.92 thresholds from inner validation predictions)."""

    def __init__(self, run_dir: Path | str, device, outer=None):
        run_dir = Path(run_dir)
        self.device = device
        self.models, self.thresholds = [], []
        outers = [outer] if outer is not None else range(5)
        for o in outers:
            for inner in range(4):
                fold_dir = run_dir / f"outer_{o}" / f"fold_{inner}"
                ckpt = torch.load(fold_dir / "best_model.pth", map_location=device, weights_only=False)
                cfg = ckpt.get("config", v4.CONFIG)
                model = v4.LightweightPatchClassifierStage2(
                    input_dim=cfg["virchow_dim"],
                    model_dim=cfg["model_dim"],
                    position_bins=cfg["position_bins"],
                    transformer_depth=cfg["transformer_depth"],
                    gnn_depth=cfg["gnn_depth"],
                    heads=cfg["heads"],
                    dropout=cfg["dropout"],
                ).to(device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                val = pd.read_csv(fold_dir / "val_predictions.csv")
                thr = spec92_thr(val.region_label.values, val.region_score.values)
                self.models.append(model)
                self.thresholds.append(thr)
        self.n = len(self.models)

    @torch.no_grad()
    def score_region(self, features, positions, adj):
        feats = features.unsqueeze(0).to(self.device)
        pos = positions.long().unsqueeze(0).to(self.device)
        adj_d = adj.to(self.device)
        scores = []
        for model in self.models:
            logits = model(feats, pos, adj_d)
            region_logit = v4.topk_region_logit(
                logits,
                v4.CONFIG["topk_fraction"],
                v4.CONFIG["topk_min"],
                v4.CONFIG["topk_max"],
            )
            scores.append(float(torch.sigmoid(region_logit).item()))
        scores = np.array(scores)
        votes = int((scores >= np.array(self.thresholds)).sum())
        return scores, float(scores.mean()), votes


# ================= Batch CLI (Precomputed Packs) =================

def parse_args():
    ap = argparse.ArgumentParser(description="Two-stage cascade inference on precomputed Virchow2 packs")
    ap.add_argument("--slides", default=None, help="Comma-separated slide IDs")
    ap.add_argument("--from-split", default=None, choices=["train", "val", "test", "all"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage1-ckpt", required=True)
    ap.add_argument("--stage1-split", required=True, help="mpp 1.0 packed_split.json")
    ap.add_argument("--stage1-thr", type=float, default=DEFAULT_STAGE1_THR)
    ap.add_argument("--stage2-pack-dir", required=True, help="Directory containing mpp 0.5 <slide>.pt packs")
    ap.add_argument("--stage2-dir", required=True,
                    help="Stage-2 deployment dir (with deployment_manifest.json) or nested CV run dir")
    ap.add_argument("--stage2-mode", default="deploy", choices=["deploy", "nested"])
    ap.add_argument("--no-outlier-filter", action="store_true")
    ap.add_argument("--region-mode", default="ratio", choices=["ratio", "base"])
    ap.add_argument("--vote-frac", type=float, default=0.5)
    ap.add_argument("--save-stage1-probs", action="store_true")
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.stage1_split).read_text(encoding="utf-8"))
    entries = {s["id"]: s for k in ("train", "val", "test") for s in split.get(k, [])}
    if args.slides:
        slide_ids = [x.strip() for x in args.slides.split(",") if x.strip()]
    elif args.from_split:
        keys = ("train", "val", "test") if args.from_split == "all" else (args.from_split,)
        slide_ids = [s["id"] for k in keys for s in split.get(k, [])]
    else:
        raise SystemExit("Must specify --slides or --from-split")

    missing = [s for s in slide_ids if s not in entries]
    if missing:
        raise SystemExit(f"Slides not found in stage1-split: {missing}")

    stage1 = load_stage1(args.stage1_ckpt, device)
    if args.stage2_mode == "deploy":
        stage2 = Stage2Deploy(args.stage2_dir, device)
    else:
        stage2 = Stage2Ensemble(args.stage2_dir, device)
    need_votes = int(np.ceil(args.vote_frac * stage2.n))

    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "stage1_ckpt": args.stage1_ckpt,
        "stage1_thr": args.stage1_thr,
        "stage1_mpp": STAGE1_MPP,
        "stage2_mpp": STAGE2_MPP,
        "outlier_filter": not args.no_outlier_filter,
        "region_mode": args.region_mode,
        "ratio_core": RATIO_CORE if args.region_mode == "ratio" else None,
        "ratio_edge": RATIO_EDGE if args.region_mode == "ratio" else None,
        "stage2_dir": args.stage2_dir,
        "stage2_mode": args.stage2_mode,
        "stage2_models": stage2.n,
        "vote_frac": args.vote_frac,
        "slides": slide_ids,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    slide_rows, region_rows = [], []
    for sid in slide_ids:
        entry = entries[sid]
        prob, rhat, _gt_bin, pos2, centers2 = stage1_infer_with_ratio(stage1, entry["pt_path"], device)
        pos_mask = prob >= args.stage1_thr
        n_pos_raw = int(pos_mask.sum())
        if not args.no_outlier_filter:
            pos_mask = remove_isolated_positives(pos_mask, pos2)
        pack05_path = Path(args.stage2_pack_dir) / f"{sid}.pt"
        if not pack05_path.exists():
            raise SystemExit(f"Missing mpp 0.5 feature pack: {pack05_path}")
        pack05 = torch.load(pack05_path, map_location="cpu", weights_only=False)
        centers2_um = centers2.astype(float) * STAGE1_MPP
        if args.region_mode == "ratio":
            regions, cover_prob = build_regions_by_ratio(prob, rhat, pos_mask, pos2, centers2, pack05)
        else:
            regions, cover_prob = build_candidate_regions(prob, pos_mask, centers2_um, pack05)

        labels5 = pack05["labels"].numpy()
        n_tls3_regions = 0
        for rid, reg in enumerate(regions):
            idx = reg["indices"]
            idx_t = torch.from_numpy(idx).long()
            row = {
                "sample_id": sid,
                "region_id": rid,
                "n_patches": int(len(idx)),
                "stage1_prob_max_covered": float(np.nanmax(cover_prob[idx])),
            }
            if len(idx) == 1:
                row.update({
                    "stage2_score_mean": np.nan,
                    "stage2_votes": 0,
                    "stage2_pred": 0,
                    "stage2_note": "size1_below_training_support",
                })
            else:
                scores, mean_score, votes = stage2.score_region(
                    pack05["features"].index_select(0, idx_t),
                    pack05["positions"].index_select(0, idx_t),
                    pack05["adj"].index_select(0, idx_t).index_select(1, idx_t),
                )
                pred = int(votes >= need_votes)
                n_tls3_regions += pred
                row.update({
                    "stage2_score_mean": mean_score,
                    "stage2_votes": votes,
                    "stage2_pred": pred,
                    "stage2_note": "",
                })
            if (labels5 >= 0).any():
                lab = labels5[idx]
                row["gt_n_tls3_patches"] = int((lab == 3).sum())
                row["gt_n_tls_patches"] = int((lab > 0).sum())
                row["gt_region_label"] = int((lab == 3).any())
            region_rows.append(row)

        slide_rows.append({
            "sample_id": sid,
            "source": entry.get("source", "default"),
            "n_patches_stage1": int(len(prob)),
            "n_pos_before_filter": n_pos_raw,
            "n_pos_after_filter": int(pos_mask.sum()),
            "n_regions": len(regions),
            "n_tls3_regions": int(n_tls3_regions),
            "wsi_tls3_call": int(n_tls3_regions > 0),
            "gt_wsi_tls3": (int((labels5 == 3).any()) if (labels5 >= 0).any() else None),
        })
        if args.save_stage1_probs:
            pdir = out_dir / "stage1_probs"
            pdir.mkdir(exist_ok=True)
            np.savez_compressed(pdir / f"{sid}.npz", prob=prob, pos_mask=pos_mask, positions=pos2)

    pd.DataFrame(slide_rows).to_csv(out_dir / "slides.csv", index=False)
    pd.DataFrame(region_rows).to_csv(out_dir / "regions.csv", index=False)
    print(f"Done: {len(slide_rows)} slides, {len(region_rows)} candidate regions -> {out_dir}")


if __name__ == "__main__":
    main()
