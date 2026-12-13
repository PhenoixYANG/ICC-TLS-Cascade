#!/usr/bin/env python
# coding: utf-8
"""Export QuPath-compatible level-0 GeoJSON contours, region areas, and outline overlays.

Generates:
  - regions.geojson      Union footprints of mpp 0.5 (112 um) member patches in level-0 pixels
  - tumour.geojson       Tumour mask contours converted from 5 um/px to level-0 pixels
  - overlay_outline.png  Contour-only slide overview (red=TLS-3, blue=TLS-1/2, solid=intra, dashed=extra)
  - Optional (write_tables=True): regions.csv (+area_um2/mm2), slides.csv (+wsi_tls_call, slide dims),
    stage2_thresholds.json
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import deque

import numpy as np

FOOTPRINT_HALF_UM = 112.0
CELL_UM = 112.0
TUMOUR_UM_PER_PX = 5.0


class ExportError(RuntimeError):
    """Raised when footprint verification fails or required inputs are missing."""


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fieldnames=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def round_coords(geom, nd=1):
    from shapely.ops import transform
    return transform(lambda x, y: (np.round(x, nd), np.round(y, nd)), geom)


def export_slide_geojson(slide, outputs_dir, out_dir, write_tables=True, slide_out_dir=None):
    import openslide
    import torch
    from shapely.geometry import MultiPolygon, Polygon, box, mapping
    from shapely.ops import unary_union

    src = slide_out_dir if slide_out_dir else os.path.join(outputs_dir, slide)
    cfg = json.loads(open(os.path.join(src, "pipeline_config.json"), encoding="utf-8").read())
    regions = read_rows(os.path.join(src, "regions.csv"))
    with open(os.path.join(src, "regions.csv"), newline="", encoding="utf-8-sig") as f:
        regions_header = next(csv.reader(f))
    slides = read_rows(os.path.join(src, "slides.csv"))
    patches = read_rows(os.path.join(src, "patch_scores.csv"))

    if not cfg.get("slide") or not os.path.exists(cfg["slide"]):
        raise ExportError(f"{slide}: raw WSI path missing or unavailable: {cfg.get('slide')}")

    wsi = openslide.OpenSlide(cfg["slide"])
    width_px, height_px = wsi.dimensions
    mpp_x = float(wsi.properties["openslide.mpp-x"])
    mpp_y = float(wsi.properties["openslide.mpp-y"])
    wsi.close()

    pack05_path = cfg.get("pack05") or os.path.join(src, "work", "packs05", f"{slide}.pt")
    pack1_path = cfg.get("pack1") or os.path.join(src, "work", "packs1", f"{slide}.pt")
    pack05 = torch.load(pack05_path, map_location="cpu", weights_only=False)
    centers5 = pack05["centers"].numpy().astype(float) * 0.5
    pack1 = torch.load(pack1_path, map_location="cpu", weights_only=False)
    centers1 = pack1["centers"].numpy().astype(float)

    try:
        gx = [int(p["grid_x"]) for p in patches]
        gy = [int(p["grid_y"]) for p in patches]
        rhat = np.array([float(p["stage1_rhat"]) for p in patches])
        kept = np.array([str(p["kept"]).strip().lower() in ("1", "true") for p in patches])
    except (KeyError, ValueError) as e:
        raise ExportError(f"{slide} patch_scores.csv missing required columns: {e}")

    pos_index = {(gx[i], gy[i]): i for i in range(len(patches))}

    def neighbours(i):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = pos_index.get((gx[i] + dx, gy[i] + dy))
                if j is not None and j != i:
                    yield j

    core_mask = kept & (rhat >= 0.3)
    grow_mask = kept & (rhat >= 0.05)
    seen_core = np.zeros(len(patches), dtype=bool)
    core_comps = []
    for i in np.where(core_mask)[0]:
        if seen_core[i]:
            continue
        comp, stack = [], [int(i)]
        seen_core[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in neighbours(u):
                if core_mask[v] and not seen_core[v]:
                    seen_core[v] = True
                    stack.append(v)
        core_comps.append(comp)

    assign = {}
    dq = deque()
    for ci, comp in enumerate(core_comps):
        for u in comp:
            assign[u] = ci
            dq.append(u)
    while dq:
        u = dq.popleft()
        for v in neighbours(u):
            if grow_mask[v] and v not in assign:
                assign[v] = assign[u]
                dq.append(v)
    groups = [sorted(i for i, c in assign.items() if c == ci) for ci in range(len(core_comps))]

    members = {}
    for g in groups:
        pidx = [int(patches[i]["patch_idx"]) for i in g]
        mc = centers1[pidx]
        covered = np.zeros(len(centers5), dtype=bool)
        for c in mc:
            covered |= (
                (np.abs(centers5[:, 0] - c[0]) <= FOOTPRINT_HALF_UM)
                & (np.abs(centers5[:, 1] - c[1]) <= FOOTPRINT_HALF_UM)
            )
        if not covered.any():
            continue
        xy = centers5[covered]
        key = (
            int(covered.sum()),
            round(float(xy[:, 0].min()) - CELL_UM / 2, 3),
            round(float(xy[:, 0].max()) + CELL_UM / 2, 3),
            round(float(xy[:, 1].min()) - CELL_UM / 2, 3),
            round(float(xy[:, 1].max()) + CELL_UM / 2, 3),
        )
        cands = [
            int(r["region_id"])
            for r in regions
            if (
                int(r["n_patches"]),
                round(float(r["x_min_um"]), 3),
                round(float(r["x_max_um"]), 3),
                round(float(r["y_min_um"]), 3),
                round(float(r["y_max_um"]), 3),
            )
            == key
        ]
        if len(cands) != 1:
            raise ExportError(f"{slide}: region footprint mismatch for key {key} (candidates={cands})")
        members[cands[0]] = pidx

    if set(members) != {int(r["region_id"]) for r in regions}:
        raise ExportError(f"{slide}: reconstructed region IDs do not match regions.csv")

    footprints, areas_um2, footprint_cells = {}, {}, {}
    for r in regions:
        rid = int(r["region_id"])
        mc = centers1[members.get(rid, [])]
        covered = np.zeros(len(centers5), dtype=bool)
        for c in mc:
            covered |= (
                (np.abs(centers5[:, 0] - c[0]) <= FOOTPRINT_HALF_UM)
                & (np.abs(centers5[:, 1] - c[1]) <= FOOTPRINT_HALF_UM)
            )
        idx = np.where(covered)[0]
        if len(idx) != int(r["n_patches"]):
            raise ExportError(f"{slide} region {rid}: patch count {len(idx)} != {r['n_patches']}")
        cells = [
            box(
                centers5[i, 0] - CELL_UM / 2,
                centers5[i, 1] - CELL_UM / 2,
                centers5[i, 0] + CELL_UM / 2,
                centers5[i, 1] + CELL_UM / 2,
            )
            for i in idx
        ]
        footprints[rid] = unary_union(cells)
        areas_um2[rid] = float(footprints[rid].area)
        footprint_cells[rid] = centers5[idx]

    tumour_poly_um, tumour_area_mm2, tumour_empty = None, None, False
    mask_path = cfg.get("tumour_mask")
    if mask_path and os.path.exists(mask_path):
        import cv2
        from PIL import Image

        mask = (np.asarray(Image.open(mask_path)) > 0).astype(np.uint8)
        mask_area_um2 = float(mask.sum()) * TUMOUR_UM_PER_PX ** 2
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for i, cnt in enumerate(contours):
            if hierarchy[0][i][3] != -1 or len(cnt) < 3:
                continue
            holes = []
            child = hierarchy[0][i][2]
            while child != -1:
                if len(contours[child]) >= 3:
                    holes.append(contours[child][:, 0, :].astype(float) * TUMOUR_UM_PER_PX)
                child = hierarchy[0][child][0]
            polys.append(Polygon(cnt[:, 0, :].astype(float) * TUMOUR_UM_PER_PX, holes))
        tumour_poly_um = unary_union([p for p in polys if p.is_valid])
        tumour_poly_um = tumour_poly_um.simplify(TUMOUR_UM_PER_PX, preserve_topology=True)
        if mask_area_um2 == 0:
            tumour_poly_um = None
            tumour_empty = True
        tumour_area_mm2 = mask_area_um2 / 1e6

    os.makedirs(out_dir, exist_ok=True)

    def to_px(geom_um):
        from shapely.affinity import scale
        return round_coords(scale(geom_um, xfact=1.0 / mpp_x, yfact=1.0 / mpp_y, origin=(0, 0)))

    feats = []
    for r in regions:
        rid = int(r["region_id"])
        a = areas_um2[rid]
        feats.append({
            "type": "Feature",
            "geometry": mapping(to_px(footprints[rid])),
            "properties": {
                "slide": slide,
                "region_id": rid,
                "is_tls3": int(r["is_tls3"]),
                "stage2_votes": int(float(r["stage2_votes"])),
                "stage2_score_mean": (None if r["stage2_score_mean"] in ("", "nan") else float(r["stage2_score_mean"])),
                "stage1_prob_max": float(r["stage1_prob_max"]),
                "n_patches_112um": int(r["n_patches"]),
                "area_um2": round(a, 1),
                "area_mm2": round(a / 1e6, 4),
                "center_x_um": float(r["center_x_um"]),
                "center_y_um": float(r["center_y_um"]),
                "tumour_fraction": (None if r.get("tumour_fraction") in (None, "") else float(r["tumour_fraction"])),
                "in_tumour": (None if r.get("in_tumour") in (None, "") else int(float(r["in_tumour"]))),
            },
        })
    with open(os.path.join(out_dir, "regions.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False, separators=(",", ":"))

    if tumour_empty:
        with open(os.path.join(out_dir, "tumour.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f, ensure_ascii=False, separators=(",", ":"))
    elif tumour_poly_um is not None:
        geom = to_px(tumour_poly_um)
        if isinstance(geom, Polygon):
            geom = MultiPolygon([geom])
        with open(os.path.join(out_dir, "tumour.geojson"), "w", encoding="utf-8") as f:
            json.dump({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "geometry": mapping(geom),
                    "properties": {
                        "slide": slide,
                        "class": "tumour",
                        "area_mm2": round(tumour_area_mm2, 2),
                        "source": os.path.basename(mask_path),
                        "mask_um_per_px": TUMOUR_UM_PER_PX,
                    },
                }],
            }, f, ensure_ascii=False, separators=(",", ":"))

    base_path = None
    if mask_path:
        cand = os.path.join(os.path.dirname(mask_path), "downsampled_scan", f"{slide}.png")
        base_path = cand if os.path.exists(cand) else None
    if base_path:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.open(base_path).convert("RGB")
        dr = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=26)
        except TypeError:
            font = ImageFont.load_default()
        by_id = {int(r["region_id"]): r for r in regions}

        def dashed(pts, fill, width, seg=26, gap=16):
            pts = list(pts)
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            on, remain = True, float(seg)
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                if length == 0:
                    continue
                ux, uy = (x2 - x1) / length, (y2 - y1) / length
                d = 0.0
                while d < length:
                    step = min(remain, length - d)
                    if on:
                        dr.line([(x1 + ux * d, y1 + uy * d),
                                 (x1 + ux * (d + step), y1 + uy * (d + step))], fill=fill, width=width)
                    d += step
                    remain -= step
                    if remain <= 0:
                        on = not on
                        remain = float(seg if on else gap)

        for rid, geom in footprints.items():
            r = by_id[rid]
            col = (235, 30, 30) if int(r["is_tls3"]) else (30, 90, 235)
            geoms = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
            for gg in geoms:
                for ring in [gg.exterior, *gg.interiors]:
                    pts = [(x / TUMOUR_UM_PER_PX, y / TUMOUR_UM_PER_PX) for x, y in ring.coords]
                    if int(float(r.get("in_tumour") or 1)) == 0:
                        dashed(pts, col, 3)
                    else:
                        dr.line(pts, fill=col, width=3, joint="curve")
            dr.text(
                (float(footprint_cells[rid][:, 0].mean()) / TUMOUR_UM_PER_PX,
                 float(footprint_cells[rid][:, 1].mean()) / TUMOUR_UM_PER_PX),
                str(rid), fill=col, stroke_width=3, stroke_fill=(255, 255, 255), font=font, anchor="mm",
            )
        img.save(os.path.join(out_dir, "overlay_outline.png"))

    total_mm2 = sum(areas_um2.values()) / 1e6
    info = {
        "n_regions": len(regions),
        "tls_footprint_mm2": round(total_mm2, 4),
        "tumour_mm2": (None if tumour_area_mm2 is None else round(tumour_area_mm2, 4)),
        "tumour_empty": bool(tumour_empty),
    }
    if not write_tables:
        return info

    for r in regions:
        a = areas_um2[int(r["region_id"])]
        r["area_um2"] = f"{a:.1f}"
        r["area_mm2"] = f"{a / 1e6:.4f}"
    write_rows(
        os.path.join(out_dir, "regions.csv"),
        regions,
        fieldnames=(None if regions else regions_header + ["area_um2", "area_mm2"]),
    )

    s = slides[0]
    s["wsi_tls_call"] = "1" if int(s["n_regions"]) >= 1 else "0"
    s["mpp_x"] = f"{mpp_x:.6f}"
    s["mpp_y"] = f"{mpp_y:.6f}"
    s["width_px"] = str(width_px)
    s["height_px"] = str(height_px)
    write_rows(os.path.join(out_dir, "slides.csv"), slides)

    manifest_path = os.path.join(cfg["stage2_dir"], "deployment_manifest.json")
    if os.path.exists(manifest_path):
        manifest = json.loads(open(manifest_path, encoding="utf-8").read())
        thr = {
            "stage1_threshold": cfg.get("stage1_thr"),
            "stage1_region_rule": cfg.get("region_rule"),
            "stage2_vote_rule": ">=2/4",
            "stage2_threshold_rule": manifest.get("threshold_rule"),
            "stage2_models": [
                {"score_column": f"stage2_score_m{i + 1}", "fold": f["fold"], "threshold": f["threshold_spec92"]}
                for i, f in enumerate(manifest["folds"])
            ],
            "continuous_maturity_score": "stage2_score_mean",
            "single_patch_region_rule": "n_patches=1 regions are excluded from Stage-2 scoring (is_tls3=0)",
        }
        with open(os.path.join(out_dir, "stage2_thresholds.json"), "w", encoding="utf-8") as f:
            json.dump(thr, f, ensure_ascii=False, indent=2)

    for fn in ("patch_scores.csv", "overlay.png", "pipeline_config.json"):
        p = os.path.join(src, fn)
        if os.path.exists(p) and os.path.abspath(p) != os.path.abspath(os.path.join(out_dir, fn)):
            shutil.copy2(p, os.path.join(out_dir, fn))

    return info


def main():
    ap = argparse.ArgumentParser(description="Offline GeoJSON & contour export from pipeline outputs")
    ap.add_argument("--slide", required=True, help="Slide stem ID")
    ap.add_argument("--outputs-dir", required=True, help="Parent directory containing <slide>/ outputs")
    ap.add_argument("--out-dir", required=True, help="Destination directory for GeoJSON and enriched tables")
    args = ap.parse_args()
    try:
        info = export_slide_geojson(args.slide, args.outputs_dir, args.out_dir, write_tables=True)
        print(f"[OK] {args.slide}: {info}")
    except ExportError as e:
        print(f"[FAIL] {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
