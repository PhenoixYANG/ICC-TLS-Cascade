#!/usr/bin/env python
# coding: utf-8
"""End-to-end single-WSI inference pipeline for two-stage ICC TLS detection & grading.

Steps (resumable per-step via cached artifacts; pass --force to rerun):
  1. GrandQC tissue + artifact QC -> work/qc_out/**/geojson_qc/*.geojson
  2. Dual-resolution tiling (mpp 1.0 & mpp 0.5, 224x224 px) with QC + foreground filtering
  3. Virchow2 (frozen ViT-H/14) 2560D feature packing + 8-neighbor spatial graph
  4. Stage-1 (mpp 1.0): TLS probability + area ratio -> 5x5 isolated filter -> core-expansion regions
  5. Stage-2 (mpp 0.5): 4-fold deployment ensemble with frozen spec>=0.92 thresholds, >=2/4 votes = TLS-3
  6. External tumour segmentation (5 um/px binary mask)
  7. Intra-/extra-tumoral merge (tumour_fraction >= 0.5 = intra-tumoral) + footprint overlay.png
  8. Non-blocking GeoJSON & outline export (regions.geojson, tumour.geojson, overlay_outline.png)

Configuration precedence: CLI flags > YAML config (--config) > environment variables > repo defaults.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.inference import cascade as e2e  # noqa: E402
from src.inference.export_geojson import export_slide_geojson  # noqa: E402

STAGE1_THR = 0.5
STAGE2_VOTES_NEEDED = 2
PATCH_UM_05 = 224 * 0.5  # 112.0 um

_STAGE = {"step": "-", "name": "init", "detail_log": None}
_FAIL_CTX: dict = {}
_STATUS: dict = {"stages": [], "history": []}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_status(state: str | None = None):
    work = _FAIL_CTX.get("work")
    if work is None:
        return
    if state:
        _STATUS["state"] = state
    _STATUS.update(
        slide=_FAIL_CTX.get("slide"),
        gpu=_FAIL_CTX.get("gpu"),
        current_stage=_STAGE["step"],
        current_stage_name=_STAGE["name"],
        detail_log=_STAGE["detail_log"],
        updated_at=_now(),
    )
    try:
        tmp = work / f"status.json.tmp{os.getpid()}"
        tmp.write_text(json.dumps(_STATUS, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, work / "status.json")
    except Exception:
        pass


def init_status():
    work = _FAIL_CTX.get("work")
    if work is None:
        return
    try:
        prev = json.loads((work / "status.json").read_text(encoding="utf-8"))
    except Exception:
        prev = {}
    history = prev.get("history", [])
    if prev.get("stages") or prev.get("state") in ("failed", "done", "frontend_done"):
        history.append({
            "gpu": prev.get("gpu"),
            "state": prev.get("state", ""),
            "started_at": prev.get("started_at", ""),
            "updated_at": prev.get("updated_at", ""),
            "failed_stage_step": prev.get("current_stage", "") if prev.get("state") == "failed" else "",
            "failed_stage_name": prev.get("current_stage_name", "") if prev.get("state") == "failed" else "",
            "stages": prev.get("stages", []),
        })
    _STATUS.update(state="running", started_at=_now(), stages=[], history=history[-10:])
    _write_status()


def set_stage(step, name: str, detail_log=None):
    _STAGE.update(step=str(step), name=name, detail_log=str(detail_log) if detail_log else None)
    if _STATUS["stages"] and _STATUS["stages"][-1].get("finished_at") is None:
        _STATUS["stages"][-1]["finished_at"] = _now()
    _STATUS["stages"].append({"step": str(step), "name": name, "started_at": _now(), "finished_at": None})
    _write_status()


def write_failure_record(exc):
    work = _FAIL_CTX.get("work")
    if work is None:
        return
    err_text = str(exc.code) if isinstance(exc, SystemExit) else f"{type(exc).__name__}: {exc}"
    rec = {
        "slide": _FAIL_CTX.get("slide"),
        "failed_stage_step": _STAGE["step"],
        "failed_stage_name": _STAGE["name"],
        "error_type": type(exc).__name__,
        "error": err_text[:500],
        "detail_log": _STAGE["detail_log"],
        "gpu": _FAIL_CTX.get("gpu"),
        "at": _now(),
    }
    try:
        (work / "failure.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    _STATUS["last_failure"] = rec
    if _STATUS["stages"] and _STATUS["stages"][-1].get("finished_at") is None:
        _STATUS["stages"][-1]["finished_at"] = _now()
    _write_status(state="failed")
    print(f"[FAILED] Step {_STAGE['step']} ({_STAGE['name']}): {err_text[:200]}", flush=True)


def sh(cmd, log_path: Path, env_extra: dict | None = None, cwd: Path | None = None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        lf.flush()
        rc = subprocess.run(
            [str(c) for c in cmd],
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(cwd) if cwd else None,
        ).returncode
    if rc != 0:
        raise SystemExit(f"Subprocess failed (rc={rc}); see log: {log_path}")


def resolve_paths(args) -> dict:
    cfg = {}
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    def pick(cli_val, cfg_key, env_key, default=""):
        if cli_val:
            return cli_val
        if cfg.get(cfg_key):
            return cfg[cfg_key]
        if env_key and os.environ.get(env_key):
            return os.environ[env_key]
        return default

    tls_py = pick(args.tls_python, "tls_python", "TLS_PYTHON", sys.executable)
    grandqc_py = pick(args.grandqc_python, "grandqc_python", "GRANDQC_PYTHON", "")
    grandqc_dir = pick(args.grandqc_dir, "grandqc_dir", "GRANDQC_DIR", "")
    grandqc_cache = pick(args.grandqc_encoder_cache, "grandqc_encoder_cache", "GRANDQC_ENCODER_CACHE", "")
    virchow_ckpt = pick(args.virchow_ckpt, "virchow_ckpt", "VIRCHOW2_CKPT", "")
    tumour_py = pick(args.tumour_python, "tumour_python", "TUMOUR_PYTHON", "")
    tumour_repo = pick(args.tumour_repo, "tumour_repo", "TUMOUR_REPO", "")
    tumour_weights = pick(args.tumour_weights, "tumour_weights", "TUMOUR_WEIGHTS", "")
    stage1_ckpt = pick(
        args.stage1_ckpt, "stage1_ckpt", "STAGE1_CKPT",
        str(_PROJECT_ROOT / "weights" / "stage1_mpp1_best_model.pth"),
    )
    stage2_dir = pick(
        args.stage2_dir, "stage2_dir", "STAGE2_DIR",
        str(_PROJECT_ROOT / "weights" / "stage2_deploy"),
    )

    return {
        "tls_py": tls_py,
        "grandqc_py": grandqc_py,
        "grandqc_dir": Path(grandqc_dir) if grandqc_dir else None,
        "grandqc_encoder_cache": Path(grandqc_cache) if grandqc_cache else None,
        "virchow_ckpt": virchow_ckpt,
        "tumour_py": tumour_py,
        "tumour_bin": str(Path(tumour_py).parent) if tumour_py else "",
        "tumour_repo": Path(tumour_repo) if tumour_repo else None,
        "tumour_weights": Path(tumour_weights) if tumour_weights else None,
        "stage1_ckpt": Path(stage1_ckpt),
        "stage2_dir": Path(stage2_dir),
        "tile_script": _PROJECT_ROOT / "src" / "preprocessing" / "tile_wsi.py",
        "pack_script": _PROJECT_ROOT / "src" / "preprocessing" / "pack_virchow2.py",
    }


# ---------------- Step 1: GrandQC ----------------

def step_grandqc(slide: Path, work: Path, paths: dict, force: bool, gpu: int) -> Path:
    set_stage(1, "GrandQC", work / "logs" / "grandqc.log")
    qc_out = work / "qc_out"
    hits = [h for h in sorted(qc_out.glob("**/geojson_qc/*.geojson")) if h.name.startswith(slide.name)]
    if hits and not force:
        print(f"[1/7] GrandQC cached, skipping: {hits[0]}")
        return hits[0]
    if not paths["grandqc_py"] or not Path(paths["grandqc_py"]).exists():
        raise SystemExit(f"GrandQC python not found: {paths['grandqc_py']!r}")
    if not paths["grandqc_dir"] or not paths["grandqc_dir"].exists():
        raise SystemExit(f"GrandQC inference directory not found: {paths['grandqc_dir']!r}")

    if paths["grandqc_encoder_cache"]:
        dst = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        src = paths["grandqc_encoder_cache"] / "tf_efficientnet_b0_aa-827b6e33.pth"
        if src.exists() and not (dst / src.name).exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / src.name)

    qc_in = work / "qc_in"
    qc_in.mkdir(parents=True, exist_ok=True)
    link = qc_in / slide.name
    if not link.exists():
        link.symlink_to(slide.resolve())
    if slide.suffix.lower() == ".mrxs":
        data_dir = slide.with_suffix("")
        if data_dir.is_dir() and not (qc_in / data_dir.name).exists():
            (qc_in / data_dir.name).symlink_to(data_dir.resolve())

    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
    }
    log = work / "logs" / "grandqc.log"
    print("[1/7] Running GrandQC tissue + artifact segmentation ...")
    sh([paths["grandqc_py"], "wsi_tis_detect.py", "--slide_folder", qc_in, "--output_dir", qc_out],
       log, env, cwd=paths["grandqc_dir"])

    from PIL import Image
    mask_png = qc_out / "tis_det_mask" / f"{slide.name}_MASK.png"
    with Image.open(mask_png) as im:
        if im.mode != "L":
            im.convert("L").save(mask_png)

    sh([paths["grandqc_py"], "main.py", "--slide_folder", qc_in, "--output_dir", qc_out,
        "--create_geojson", "Y", "--mpp_model", "2.0"],
       log, env, cwd=paths["grandqc_dir"])

    hits = [h for h in sorted(qc_out.glob("**/geojson_qc/*.geojson")) if h.name.startswith(slide.name)]
    if not hits:
        raise SystemExit("GrandQC did not produce geojson_qc; check work/logs/grandqc.log")
    return hits[0]


# ---------------- Step 2: Dual-Resolution Tiling ----------------

def step_tile(slide: Path, qc_geojson: Path, work: Path, paths: dict, mpp: float, stem: str, force: bool) -> Path:
    tag = "tiles1" if mpp == 1.0 else "tiles05"
    set_stage(2, f"Tiling mpp {mpp}", work / "logs" / f"tile_{tag}.log")
    csv_path = work / tag / "csv" / f"{stem}.csv"
    if csv_path.exists() and not force:
        print(f"[2/7] Tiling mpp {mpp} cached, skipping")
        return csv_path
    out = work / tag
    (out / "logs").mkdir(parents=True, exist_ok=True)
    print(f"[2/7] Tiling patches @ mpp {mpp} (QC + foreground filter) ...")
    sh([
        paths["tls_py"], paths["tile_script"],
        "--slide", slide, "--geojson", "", "--qc-geojson", qc_geojson,
        "--output-dir", out / "patches" / stem,
        "--csv", csv_path,
        "--debug-png", out / "logs" / f"result_{stem}.png",
        "--count-log", out / "logs" / "count.log",
        "--error-log", out / "logs" / "error.log",
        "--target-mpp", mpp, "--patch-size", 224,
    ], work / "logs" / f"tile_{tag}.log")
    if not csv_path.exists():
        raise SystemExit(f"Tiling did not produce CSV: {csv_path}")
    return csv_path


# ---------------- Step 3: Virchow2 Feature Packing ----------------

def step_pack(csv_path: Path, work: Path, paths: dict, mpp: float, stem: str,
              gpu: int, force: bool, keep_patches: bool) -> Path:
    tag = "tiles1" if mpp == 1.0 else "tiles05"
    ptag = "packs1" if mpp == 1.0 else "packs05"
    set_stage(3, f"Virchow2 packing mpp {mpp}", work / "logs" / f"pack_{tag}.log")
    pt_path = work / ptag / f"{stem}.pt"
    if pt_path.exists() and not force:
        print(f"[3/7] Feature pack mpp {mpp} cached, skipping")
        return pt_path
    if not paths["virchow_ckpt"] or not Path(paths["virchow_ckpt"]).exists():
        raise SystemExit(f"Virchow2 checkpoint not found: {paths['virchow_ckpt']!r}")
    tiles = work / tag
    split = {"train": [{
        "source": "inference",
        "id": stem,
        "csv_path": str(csv_path),
        "csv_dir": str(csv_path.parent),
        "patch_root": str(tiles / "patches"),
        "pt_path": str(pt_path),
    }]}
    split_path = work / f"split_{tag}.json"
    split_path.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/7] Packing Virchow2 2560D features @ mpp {mpp} ...")
    sh([
        paths["tls_py"], paths["pack_script"],
        "--split", split_path, "--out-dir", work / ptag,
        "--ckpt", paths["virchow_ckpt"],
        "--virchow-dim", 2560, "--gpu", gpu, "--skip-existing",
    ], work / "logs" / f"pack_{tag}.log")
    if not pt_path.exists():
        raise SystemExit(f"Packing did not produce .pt: {pt_path}")
    if not keep_patches:
        shutil.rmtree(tiles / "patches" / stem, ignore_errors=True)
    return pt_path


# ---------------- Step 6: External Tumour Segmentation ----------------

def step_tumour(slide: Path, work: Path, paths: dict, gpu: int, force: bool) -> Path:
    set_stage(6, "Tumour segmentation", work / "tumour_out" / slide.stem / "tile_inference" / "logs" / "runlog.txt")
    out = work / "tumour_out"
    mask = out / slide.stem / "result_segmentation.png"
    if mask.exists() and not force:
        print(f"[6/7] Tumour mask cached, skipping: {mask}")
        return mask
    if not paths["tumour_py"] or not Path(paths["tumour_py"]).exists():
        raise SystemExit(f"Tumour python not found: {paths['tumour_py']!r}")
    if not paths["tumour_repo"] or not paths["tumour_repo"].exists():
        raise SystemExit(f"Tumour repo not found: {paths['tumour_repo']!r}")
    if not paths["tumour_weights"] or not paths["tumour_weights"].exists():
        raise SystemExit(f"Tumour weights symlink not found: {paths['tumour_weights']!r}")
    print("[6/7] Running external tumour segmentation ...")
    env = {"PATH": f"{paths['tumour_bin']}:{os.environ.get('PATH', '')}"}
    sh([
        paths["tumour_py"], "full_scan_segmentation.py",
        slide.resolve(), out, work / "tumour_cache", paths["tumour_weights"], "-g", gpu,
    ], work / "logs" / "tumour.log", env, cwd=paths["tumour_repo"])
    if not mask.exists():
        raise SystemExit(f"Tumour segmentation did not produce mask: {mask}")
    return mask


# ---------------- Steps 4 + 5 + 7: Cascade & Merge ----------------

def _patch_score_rows(prob, rhat, pos_raw, pos_kept, positions, centers, centers5_um, regions, region_rows):
    nbrs = e2e._grid_neighbors(positions)
    core_mask = pos_kept & (rhat >= e2e.RATIO_CORE)
    grow_mask = pos_kept & (rhat >= e2e.RATIO_EDGE)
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
    region_of = np.full(len(prob), -1, dtype=int)
    dq = deque()
    for ci, comp in enumerate(cores):
        for u in comp:
            region_of[u] = ci
            dq.append(u)
    while dq:
        u = dq.popleft()
        for v in nbrs[u]:
            if grow_mask[v] and region_of[v] == -1:
                region_of[v] = region_of[u]
                dq.append(v)
    centers_um = centers.astype(float) * e2e.STAGE1_MPP
    reg_sets = {tuple(np.sort(reg["indices"]).tolist()): rid for rid, reg in enumerate(regions)}
    group_to_region = {}
    for ci in range(len(cores)):
        covered = np.zeros(len(centers5_um), dtype=bool)
        for i in np.where(region_of == ci)[0]:
            covered |= (
                (np.abs(centers5_um[:, 0] - centers_um[i][0]) <= e2e.FOOTPRINT_HALF_UM)
                & (np.abs(centers5_um[:, 1] - centers_um[i][1]) <= e2e.FOOTPRINT_HALF_UM)
            )
        key = tuple(np.sort(np.where(covered)[0]).tolist())
        if key and key in reg_sets:
            group_to_region[ci] = reg_sets[key]
    region_of = np.array([group_to_region.get(int(a), -1) if a >= 0 else -1 for a in region_of])
    in_core = pos_kept & (rhat >= e2e.RATIO_CORE)
    by_id = {r["region_id"]: r for r in region_rows}
    out = []
    for i in range(len(prob)):
        rid = int(region_of[i])
        rr = by_id.get(rid, {}) if rid >= 0 else {}
        out.append({
            "patch_idx": i,
            "grid_x": int(positions[i][0]),
            "grid_y": int(positions[i][1]),
            "center_x_um": round(float(centers_um[i][0]), 1),
            "center_y_um": round(float(centers_um[i][1]), 1),
            "stage1_prob": float(prob[i]),
            "stage1_rhat": float(rhat[i]),
            "above_thr": int(pos_raw[i]),
            "kept": int(pos_kept[i]),
            "in_core": int(in_core[i]),
            "region_id": rid,
            "region_is_tls3": rr.get("is_tls3", ""),
            "region_stage1_prob_max": rr.get("stage1_prob_max", ""),
        })
    return out


def run_cascade(pack1: Path, pack05: Path, stage1_ckpt: Path, stage2_dir: Path,
                device, tumour_mask: Path | None, tumour_in_thr: float):
    stage1 = e2e.load_stage1(stage1_ckpt, device)
    stage2 = e2e.Stage2Deploy(stage2_dir, device)

    prob, rhat, _gt, pos2, centers2 = e2e.stage1_infer_with_ratio(stage1, pack1, device)
    pos_mask = prob >= STAGE1_THR
    pos_raw_mask = pos_mask
    n_pos_raw = int(pos_mask.sum())
    pos_mask = e2e.remove_isolated_positives(pos_mask, pos2)
    pack05d = torch.load(pack05, map_location="cpu", weights_only=False)
    regions, cover_prob = e2e.build_regions_by_ratio(prob, rhat, pos_mask, pos2, centers2, pack05d)
    centers5_um = pack05d["centers"].numpy().astype(float) * 0.5

    mask_arr = None
    if tumour_mask is not None:
        from PIL import Image
        mask_arr = np.asarray(Image.open(tumour_mask)) > 0

    rows, footprints, n_tls3 = [], [], 0
    half = PATCH_UM_05 / 2.0
    for rid, reg in enumerate(regions):
        idx = reg["indices"]
        idx_t = torch.from_numpy(idx).long()
        xy = centers5_um[idx]
        footprints.append(xy)
        row = {
            "region_id": rid,
            "n_patches": int(len(idx)),
            "center_x_um": float(xy[:, 0].mean()),
            "center_y_um": float(xy[:, 1].mean()),
            "x_min_um": float(xy[:, 0].min() - half),
            "x_max_um": float(xy[:, 0].max() + half),
            "y_min_um": float(xy[:, 1].min() - half),
            "y_max_um": float(xy[:, 1].max() + half),
            "stage1_prob_max": float(np.nanmax(cover_prob[idx])),
        }
        if len(idx) == 1:
            row.update({
                "stage2_score_mean": np.nan,
                "stage2_votes": 0,
                "is_tls3": 0,
                "note": "size1_below_training_support",
            })
            for k in range(stage2.n):
                row[f"stage2_score_m{k + 1}"] = np.nan
        else:
            scores, mean_score, votes = stage2.score_region(
                pack05d["features"].index_select(0, idx_t),
                pack05d["positions"].index_select(0, idx_t),
                pack05d["adj"].index_select(0, idx_t).index_select(1, idx_t),
            )
            pred = int(votes >= STAGE2_VOTES_NEEDED)
            n_tls3 += pred
            row.update({
                "stage2_score_mean": mean_score,
                "stage2_votes": votes,
                "is_tls3": pred,
                "note": "",
            })
            for k in range(stage2.n):
                row[f"stage2_score_m{k + 1}"] = float(scores[k])
        if mask_arr is not None:
            px = np.clip((xy[:, 0] / 5.0).astype(int), 0, mask_arr.shape[1] - 1)
            py = np.clip((xy[:, 1] / 5.0).astype(int), 0, mask_arr.shape[0] - 1)
            frac = float(mask_arr[py, px].mean())
            row["tumour_fraction"] = frac
            row["in_tumour"] = int(frac >= tumour_in_thr)
        rows.append(row)

    if rows:
        slide_score = float(max(r["stage1_prob_max"] for r in rows))
        slide_score_source = "region_max"
    else:
        slide_score = float(prob.max()) if len(prob) else float("nan")
        slide_score_source = "patch_max_fallback"

    slide_row = {
        "n_patches_stage1": int(len(prob)),
        "n_pos_before_filter": n_pos_raw,
        "n_pos_after_filter": int(pos_mask.sum()),
        "n_regions": len(regions),
        "n_tls3_regions": int(n_tls3),
        "wsi_tls3_call": int(n_tls3 > 0),
        "slide_score": slide_score,
        "slide_score_source": slide_score_source,
    }
    if mask_arr is not None and rows:
        df = pd.DataFrame(rows)
        slide_row["n_tls3_in_tumour"] = int(((df.is_tls3 == 1) & (df.in_tumour == 1)).sum())
        slide_row["n_tls3_out_tumour"] = int(((df.is_tls3 == 1) & (df.in_tumour == 0)).sum())
    patch_rows = _patch_score_rows(prob, rhat, pos_raw_mask, pos_mask, pos2, centers2, centers5_um, regions, rows)
    return rows, slide_row, footprints, patch_rows


def _dashed_square(dr, cx, cy, half, color, width, seg=11, gap=8):
    x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
    x = x0
    while x < x1:
        dr.line([(x, y0), (min(x + seg, x1), y0)], fill=color, width=width)
        dr.line([(x, y1), (min(x + seg, x1), y1)], fill=color, width=width)
        x += seg + gap
    y = y0
    while y < y1:
        dr.line([(x0, y), (x0, min(y + seg, y1))], fill=color, width=width)
        dr.line([(x1, y), (x1, min(y + seg, y1))], fill=color, width=width)
        y += seg + gap


def draw_overlay(rows, footprints, tumour_mask: Path | None, base_img: Path | None, out_path: Path):
    from PIL import Image, ImageDraw
    if base_img is not None and Path(base_img).exists():
        img = Image.open(base_img).convert("RGB")
    elif tumour_mask is not None:
        m = np.asarray(Image.open(tumour_mask)) > 0
        img = Image.fromarray((m * 255).astype(np.uint8)).convert("RGB")
    else:
        return
    half_px = (PATCH_UM_05 / 2.0) / 5.0
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for r, xy in zip(rows, footprints):
        color = (255, 40, 40) if r["is_tls3"] else (40, 120, 255)
        out_t = (tumour_mask is not None and r.get("in_tumour", 1) == 0)
        for x_um, y_um in xy:
            cx, cy = x_um / 5.0, y_um / 5.0
            ld.rectangle([cx - half_px, cy - half_px, cx + half_px, cy + half_px], fill=color + (75,))
            if out_t:
                _dashed_square(ld, cx, cy, half_px, color + (255,), width=3)
            else:
                ld.rectangle([cx - half_px, cy - half_px, cx + half_px, cy + half_px],
                             outline=color + (255,), width=3)
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    dr = ImageDraw.Draw(img)
    for r, xy in zip(rows, footprints):
        color = (255, 40, 40) if r["is_tls3"] else (40, 120, 255)
        cx, cy = float(xy[:, 0].mean()) / 5.0, float(xy[:, 1].mean()) / 5.0
        dr.text((cx, cy), str(r["region_id"]), fill=color, stroke_width=2, stroke_fill=(255, 255, 255))
    img.save(out_path)


def parse_args():
    ap = argparse.ArgumentParser(description="End-to-end single-WSI ICC TLS detection & grading pipeline")
    ap.add_argument("--config", default=None, help="YAML config file (see configs/pipeline.example.yaml)")
    ap.add_argument("--slide", default=None, help="Input WSI path (.svs / .mrxs / .ndpi)")
    ap.add_argument("--pack1", default=None, help="Precomputed mpp 1.0 .pt pack (skips Steps 1-3)")
    ap.add_argument("--pack05", default=None, help="Precomputed mpp 0.5 .pt pack (skips Steps 1-3)")
    ap.add_argument("--tumour-mask", default=None, help="Existing 5 um/px tumour mask PNG (skips Step 6)")
    ap.add_argument("--out-dir", required=True, help="Output directory for this slide")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index")
    ap.add_argument("--cpu", action="store_true", help="Force CPU for Stage-1/Stage-2 cascade inference")
    ap.add_argument("--skip-tumour", action="store_true", help="Skip Step 6 tumour segmentation")
    ap.add_argument("--stop-after-pack", action="store_true", help="Stop after Steps 1-3 feature packing")
    ap.add_argument("--tumour-in-thr", type=float, default=0.5, help="tumour_fraction >= thr -> intra-tumoral")
    ap.add_argument("--keep-patches", action="store_true", help="Retain intermediate patch PNGs after packing")
    ap.add_argument("--force", action="store_true", help="Ignore cached step outputs and recompute")
    # Path overrides (optional; can also be supplied via --config or env vars)
    ap.add_argument("--tls-python", default=None)
    ap.add_argument("--grandqc-python", default=None)
    ap.add_argument("--grandqc-dir", default=None)
    ap.add_argument("--grandqc-encoder-cache", default=None)
    ap.add_argument("--virchow-ckpt", default=None)
    ap.add_argument("--tumour-python", default=None)
    ap.add_argument("--tumour-repo", default=None)
    ap.add_argument("--tumour-weights", default=None)
    ap.add_argument("--stage1-ckpt", default=None)
    ap.add_argument("--stage2-dir", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    paths = resolve_paths(args)

    if args.slide:
        slide = Path(args.slide).resolve()
        stem = slide.stem
    elif args.pack1 and args.pack05:
        slide, stem = None, Path(args.pack1).stem
    else:
        raise SystemExit("Must provide --slide, or both --pack1 and --pack05")

    out_dir = Path(args.out_dir).resolve()
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    _FAIL_CTX.update(work=work, slide=stem, gpu=args.gpu)
    init_status()
    set_stage(0, "Init")
    print(f"Slide: {stem} | Output: {out_dir}")

    if args.pack1 and args.pack05:
        pack1, pack05 = Path(args.pack1).resolve(), Path(args.pack05).resolve()
        print("[Frontend] Using precomputed packs, skipping GrandQC / tiling / Virchow2")
    else:
        qc_geojson = step_grandqc(slide, work, paths, args.force, args.gpu)
        csv1 = step_tile(slide, qc_geojson, work, paths, 1.0, stem, args.force)
        csv05 = step_tile(slide, qc_geojson, work, paths, 0.5, stem, args.force)
        pack1 = step_pack(csv1, work, paths, 1.0, stem, args.gpu, args.force, args.keep_patches)
        pack05 = step_pack(csv05, work, paths, 0.5, stem, args.gpu, args.force, args.keep_patches)

    if args.stop_after_pack:
        sentinel = work / "frontend_done.json"
        sentinel.write_text(json.dumps({
            "slide": stem, "pack1": str(pack1), "pack05": str(pack05), "created": _now(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if _STATUS["stages"] and _STATUS["stages"][-1].get("finished_at") is None:
            _STATUS["stages"][-1]["finished_at"] = _now()
        _write_status(state="frontend_done")
        print(f"[Frontend] Done, stopped after packing: {sentinel}")
        return

    tumour_mask, tumour_base = None, None
    if args.tumour_mask:
        tumour_mask = Path(args.tumour_mask).resolve()
        cand = tumour_mask.parent / "downsampled_scan" / f"{stem}.png"
        tumour_base = cand if cand.exists() else None
    elif not args.skip_tumour:
        if slide is None:
            raise SystemExit("Pack mode requires --tumour-mask or --skip-tumour")
        tumour_mask = step_tumour(slide, work, paths, args.gpu, args.force)
        cand = work / "tumour_out" / stem / "downsampled_scan" / f"{stem}.png"
        tumour_base = cand if cand.exists() else None

    print("[4-5,7/7] Running Stage-1 region building + Stage-2 voting + tumour merge ...")
    set_stage("4-5,7", "Cascade inference & merge")
    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else f"cuda:{args.gpu}")
    rows, slide_row, footprints, patch_rows = run_cascade(
        pack1, pack05, paths["stage1_ckpt"], paths["stage2_dir"], device, tumour_mask, args.tumour_in_thr
    )

    set_stage(7, "Write outputs")
    slide_row = {"slide": stem, **slide_row}
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(0, "slide", stem)
    df.to_csv(out_dir / "regions.csv", index=False)
    pd.DataFrame([slide_row]).to_csv(out_dir / "slides.csv", index=False)
    dfp = pd.DataFrame(patch_rows)
    if len(dfp):
        dfp.insert(0, "slide", stem)
    dfp.to_csv(out_dir / "patch_scores.csv", index=False)
    draw_overlay(rows, footprints, tumour_mask, tumour_base, out_dir / "overlay.png")

    config = {
        "created": _now(),
        "slide": str(slide) if slide else None,
        "pack1": str(pack1),
        "pack05": str(pack05),
        "stage1_ckpt": str(paths["stage1_ckpt"]),
        "stage1_thr": STAGE1_THR,
        "region_rule": "prob>=0.5 & rhat>=0.3 cores + rhat>=0.05 multi-source BFS (5x5 isolated filter on)",
        "stage2_dir": str(paths["stage2_dir"]),
        "stage2_vote_rule": f">={STAGE2_VOTES_NEEDED}/4 (frozen per-fold spec>=0.92 thresholds)",
        "tumour_mask": str(tumour_mask) if tumour_mask else None,
        "tumour_in_thr": args.tumour_in_thr,
        "gpu": args.gpu,
        "patch_scores_csv": "patch_scores.csv",
    }
    (out_dir / "pipeline_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    set_stage(8, "GeoJSON export")
    if slide is not None:
        try:
            _STATUS["geojson_export"] = {
                "ok": True,
                **export_slide_geojson(stem, str(out_dir.parent), str(out_dir), write_tables=False,
                                       slide_out_dir=str(out_dir)),
                "at": _now(),
            }
            print("[8/8] Exported regions.geojson / tumour.geojson / overlay_outline.png")
        except Exception as e:
            _STATUS["geojson_export"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500], "at": _now()}
            print(f"[WARN] GeoJSON export failed (non-blocking): {e}")
    else:
        _STATUS["geojson_export"] = {"ok": False, "skipped": True, "reason": "no_raw_wsi_in_pack_mode", "at": _now()}
        print("[8/8] Pack mode without --slide: skipped level-0 pixel GeoJSON export")

    try:
        (work / "failure.json").unlink()
    except FileNotFoundError:
        pass
    if _STATUS["stages"] and _STATUS["stages"][-1].get("finished_at") is None:
        _STATUS["stages"][-1]["finished_at"] = _now()
    _STATUS.pop("last_failure", None)
    _write_status(state="done")
    print(
        f"Done: {slide_row['n_regions']} candidate regions, {slide_row['n_tls3_regions']} TLS-3 "
        f"(intra-tumoral {slide_row.get('n_tls3_in_tumour', '-')} / "
        f"extra-tumoral {slide_row.get('n_tls3_out_tumour', '-')}) -> {out_dir}"
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        write_failure_record(e)
        raise
