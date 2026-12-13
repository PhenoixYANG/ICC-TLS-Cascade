"""
WSI Patch 提取与标注流水线 —— v11

v11 变更：
  - 恢复 dual_sat 前景筛选（区块 4.5）
  - 原因：GrandQC 只输出异常区域多边形，正常组织与切片空白在 QC 掩码中
    均表现为像素值 0，ArtifactFilter 无法区分两者。
    因此前景筛选（颜色/饱和度）仍须保留，承担「有没有组织」的判断；
    ArtifactFilter 只负责「有组织但质量差」的判断。两者职责互补。
  - 主循环过滤顺序：ArtifactFilter → ForegroundFilter → StainNormalizer → LabelVoter

GrandQC 类别映射：
  1: Normal Tissue   ← 有效组织（不写入 GeoJSON，QC 掩码中为 0）
  2: Fold
  3: Darkspot & Foreign Object
  4: PenMarking
  5: Edge & Air Bubble
  6: OOF (Out of Focus)
  7: Background      ← 切片空白（不写入 GeoJSON，QC 掩码中为 0）
"""

import argparse
import os
import math
import csv
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import openslide
from skimage.color import rgb2hsv

# ─────────────────────────────────────────────
# 日志
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 区块 0：Config —— 所有超参数的唯一入口
# ═══════════════════════════════════════════════════════════════

@dataclass
class Config:
    """
    所有超参数集中在此处。用户修改参数只需改这里，其他代码无需改动。

    过滤流程说明（主循环中按序执行）：
      第一关 ArtifactFilter：基于 GrandQC QC 掩码，识别并丢弃已知伪影区域
             （折叠、污点、笔迹、气泡、失焦等）。
             注意：GrandQC 只输出异常区域，正常组织/背景均不写入 GeoJSON，
             因此 QC 掩码中值为 0 的区域无法区分「正常组织」和「切片空白」。
      第二关 ForegroundFilter：基于 dual_sat 饱和度指标，判断 patch 内是否
             存在足够的有色组织，过滤切片空白边缘及无效区域。
             两关互补，缺一不可。

    ArtifactFilter 阈值说明（artifact_discard_thresholds）：
      key   = GrandQC 类别名称字符串
      value = 该类别像素在 patch 内的占比阈值（0~1），>= 阈值即丢弃
      未列出的类别不参与丢弃判断

    ForegroundFilter 阈值说明（dual_sat 方案）：
      fg_mean_sat_min   : patch 内有效像素平均饱和度下限
      fg_low_sat_max    : 低饱和度像素占比上限（超出则认为组织太少）
      fg_low_sat_thresh : 判定「低饱和度」的饱和度阈值
      fg_max_black      : 黑色像素占比上限（超出直接丢弃）
      fg_black_sum_max  : RGB 三通道之和低于此值视为黑色像素

    LabelVoter 标签说明：
      label_int > 0   → TLS1 / TLS2 / TLS3（有正式标注）
      label_int = -1  → Unlabeled（有效组织，但标注 GeoJSON 中无对应标注）
    """

    # ── 路径 ──────────────────────────────────────────────────────────────
    slide_path:               str = ""
    annotation_geojson_path:  str = ""
    qc_geojson_path:          str = ""
    output_dir:               str = "./output/patches"
    csv_path:                 str = "./output/output.csv"
    debug_png_path:           str = "./output/result.png"
    count_log_path:           str = "./output/count.log"
    error_log_path:           str = "./output/error.log"

    # ── 分辨率 ────────────────────────────────────────────────────────────
    target_mpp: float = 2.0

    # ── Patch ─────────────────────────────────────────────────────────────
    patch_size: int   = 128
    overlap:    int   = 1

    # ── 标注掩码（LabelVoter）────────────────────────────────────────────
    # min_label_ratio: float = 0.10
    min_label_ratio: float = 0.001

    # ── 第一关：伪影过滤阈值（ArtifactFilter）────────────────────────────
    # 背景/伪影过滤核心参数
    # Fold                折叠区域
    # Darkspot            黑点或异物
    # PenMarking          标记笔痕
    # Edge & Air Bubble   边缘或气泡
    # OOF                 失焦
    artifact_discard_thresholds: dict = field(default_factory=lambda: {
        "Fold":                      0.10,
        "Darkspot & Foreign Object": 0.05,
        "PenMarking":                0.05,
        "Edge & Air Bubble":         0.10,
        "OOF":                       0.15,
    })

    # ── 第二关：前景筛选阈值（ForegroundFilter，dual_sat 方案）──────────
    fg_mean_sat_min:   float = 0.10   # 有效像素平均饱和度下限
    fg_low_sat_max:    float = 0.70   # 低饱和度像素占比上限
    fg_low_sat_thresh: float = 0.08   # 低饱和度判定阈值
    fg_max_black:      float = 0.05   # 黑色像素占比上限
    fg_black_sum_max:  int   = 30     # RGB 三通道之和低于此值视为黑色像素

    # ── Macenko 染色归一化 ────────────────────────────────────────────────
    enable_macenko: bool          = True
    macenko_target: Optional[str] = None

    # ── 并发 ──────────────────────────────────────────────────────────────
    save_workers: int = 4


# GrandQC 类别名称 → 整数
QC_LABEL_MAP = {
    "Normal Tissue":             1,
    "Fold":                      2,
    "Darkspot & Foreign Object": 3,
    "PenMarking":                4,
    "Edge & Air Bubble":         5,
    "OOF":                       6,
    "Background":                7,
}

# 标注类别 → 整数
ANNOTATION_LABEL_MAP = {
    "TLS1": 1,
    "TLS2": 2,
    "TLS3": 3,
}

VALID_ANNOTATION_CLASSES = set(ANNOTATION_LABEL_MAP.keys())

# 可视化颜色
CLASS_COLOR_MAP = {
    "TLS1":      (255,  50,  50),
    "TLS2":      ( 50, 200,  50),
    "TLS3":      ( 50, 120, 255),
    "Unlabeled": (230, 180,  80),
}


# ═══════════════════════════════════════════════════════════════
# 区块 1：SlideReader —— 切片读取与精确缩放
# ═══════════════════════════════════════════════════════════════

class SlideReader:
    """
    封装 OpenSlide 读取逻辑。

    对外只暴露：
      img_array   (H×W×3, uint8)      — 图像A
      coord_scale (scale_x, scale_y)  — GeoJSON L0 坐标 × coord_scale = 图像A像素坐标
      bounds      (bx, by)             — MRXS 有效区域偏移

    coord_scale 推导：
      coord_scale = src_mpp / target_mpp
      （与选中层级无关，保证 GeoJSON 坐标始终精确对齐图像A）
    """

    def __init__(self, slide_path: str, target_mpp: float):
        self.slide_path = slide_path
        self.target_mpp = target_mpp

    def open(self) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
        with openslide.OpenSlide(self.slide_path) as slide:
            src_mpp_x, src_mpp_y       = self._get_mpp(slide)
            best_level, actual_ds, effective_mpp = self._select_level(slide, src_mpp_x)
            bounds                     = self._get_bounds(slide)
            img_array, _, _            = self._read_and_resize(slide, best_level,
                                                                bounds, effective_mpp)

        coord_scale_x = src_mpp_x / self.target_mpp
        coord_scale_y = src_mpp_y / self.target_mpp
        logger.info(f"[SlideReader] 图像A shape={img_array.shape}，"
                    f"coord_scale=({coord_scale_x:.6f}, {coord_scale_y:.6f})")
        return img_array, (coord_scale_x, coord_scale_y), bounds

    @staticmethod
    def _get_mpp(slide) -> tuple[float, float]:
        mx = slide.properties.get("openslide.mpp-x")
        my = slide.properties.get("openslide.mpp-y")
        if mx is None or my is None:
            raise ValueError(
                "切片缺少 mpp 元数据（openslide.mpp-x / mpp-y）。"
                "本流水线仅支持含物理分辨率信息的切片。"
            )
        return float(mx), float(my)

    @staticmethod
    def _get_bounds(slide) -> tuple[int, int]:
        try:
            bx = int(slide.properties.get("openslide.bounds-x", 0))
            by = int(slide.properties.get("openslide.bounds-y", 0))
        except (ValueError, TypeError):
            bx, by = 0, 0
        logger.info(f"[SlideReader] 坐标偏移 bounds=({bx},{by})")
        return bx, by

    def _select_level(self, slide, src_mpp_x: float) -> tuple[int, float, float]:
        target_ds  = self.target_mpp / src_mpp_x
        best_level = 0
        for lvl in range(slide.level_count - 1, -1, -1):
            if slide.level_downsamples[lvl] <= target_ds + 1e-6:
                best_level = lvl
                break
        actual_ds     = slide.level_downsamples[best_level]
        effective_mpp = src_mpp_x * actual_ds
        lw, lh = slide.level_dimensions[best_level]
        logger.info(f"[SlideReader] Level={best_level}，actual_ds={actual_ds:.4f}，"
                    f"effective_mpp={effective_mpp:.4f}，层级尺寸={lw}×{lh}")
        return best_level, actual_ds, effective_mpp

    def _read_and_resize(self, slide, best_level: int,
                         bounds: tuple[int, int],
                         effective_mpp: float) -> tuple[np.ndarray, float, float]:
        lw, lh  = slide.level_dimensions[best_level]
        pil_img = slide.read_region(bounds, best_level, (lw, lh)).convert("RGB")
        eff_w   = int(round(lw * effective_mpp / self.target_mpp))
        eff_h   = int(round(lh * effective_mpp / self.target_mpp))
        if (lw, lh) != (eff_w, eff_h):
            logger.info(f"[SlideReader] PIL LANCZOS 缩放：{lw}×{lh} → {eff_w}×{eff_h}")
            pil_img = pil_img.resize((eff_w, eff_h), resample=Image.LANCZOS)
            return np.array(pil_img), eff_w / lw, eff_h / lh
        return np.array(pil_img), 1.0, 1.0


# ═══════════════════════════════════════════════════════════════
# 区块 2：MaskBuilder —— 通用 GeoJSON → 整数掩码
# ═══════════════════════════════════════════════════════════════

class MaskBuilder:
    """
    将 GeoJSON 光栅化为整数掩码，不感知掩码语义。
    被主流程调用两次（标注掩码 / QC 掩码），传入不同 label_map 即可。
    """

    def __init__(self, geojson_path: str, coord_scale: tuple[float, float],
                 img_w: int, img_h: int, label_map: dict):
        self.geojson_path = geojson_path
        self.coord_scale  = coord_scale
        self.img_w        = img_w
        self.img_h        = img_h
        self.label_map    = label_map

    def build(self) -> tuple[np.ndarray, dict]:
        """
        Returns
        -------
        mask     : (H×W, int32)
        polygons : {"类别名": [ring, ...]}, 图像A空间，供 Visualizer 使用
        """
        if not self.geojson_path or not os.path.isfile(self.geojson_path):
            if self.geojson_path:
                logger.warning(f"[MaskBuilder] 文件不存在：{self.geojson_path}")
            else:
                logger.info("[MaskBuilder] 未提供路径，返回空掩码")
            return np.zeros((self.img_h, self.img_w), dtype=np.int32), {}

        polygons_img = self._load_and_transform()
        mask         = self._rasterize(polygons_img)
        return mask, polygons_img

    def _load_and_transform(self) -> dict:
        with open(self.geojson_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        sx, sy = self.coord_scale
        polygons: dict[str, list] = defaultdict(list)
        invalid_count = 0
        for feat in data.get("features", []):
            cls  = (feat.get("properties", {}).get("classification") or "Unknown").strip()
            geom = feat.get("geometry", {})
            rings = self._extract_rings(geom)
            if not rings:
                continue
            if cls not in self.label_map:
                invalid_count += 1
                continue
            for ring in rings:
                pts = [(x * sx, y * sy) for x, y in ring]
                if len(pts) >= 3:
                    polygons[cls].append(pts)
        total_polys = sum(len(v) for v in polygons.values())
        logger.info(f"[MaskBuilder] {os.path.basename(self.geojson_path)} → "
                    f"{total_polys} 个多边形，跳过未知类别 {invalid_count} 个")
        return dict(polygons)

    @staticmethod
    def _extract_rings(geom: dict) -> list:
        gtype = geom.get("type")
        rings = []
        if gtype == "Polygon":
            coords = geom.get("coordinates", [])
            if coords:
                rings.append(coords[0])
        elif gtype == "MultiPolygon":
            for poly in geom.get("coordinates", []):
                if poly:
                    rings.append(poly[0])
        return rings

    def _rasterize(self, polygons_img: dict) -> np.ndarray:
        mask = np.zeros((self.img_h, self.img_w), dtype=np.int32)
        for cls in sorted(polygons_img.keys()):
            label_int = self.label_map.get(cls, 0)
            pil_m     = Image.new("L", (self.img_w, self.img_h), 0)
            draw      = ImageDraw.Draw(pil_m)
            for ring in polygons_img[cls]:
                pts = [(int(round(x)), int(round(y))) for x, y in ring]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=label_int)
            arr  = np.array(pil_m, dtype=np.int32)
            mask = np.where(arr > 0, arr, mask)
        unique, counts = np.unique(mask, return_counts=True)
        logger.info(f"[MaskBuilder] 掩码标签分布：{dict(zip(unique.tolist(), counts.tolist()))}")
        return mask


# ═══════════════════════════════════════════════════════════════
# 区块 3：StainNormalizer —— Macenko 染色归一化
# ═══════════════════════════════════════════════════════════════

class StainNormalizer:
    """
    封装 Macenko 归一化，对外只暴露 normalize()。
    库未安装或初始化失败时静默降级，返回原图。
    """

    def __init__(self, target_path: Optional[str] = None):
        self._normalizer = None
        self._init(target_path)

    def _init(self, target_path: Optional[str]) -> None:
        try:
            from wsi_normalizer import MacenkoNormalizer, imread as wsi_imread
            normalizer = MacenkoNormalizer()
            if target_path and os.path.isfile(target_path):
                normalizer.fit(wsi_imread(target_path))
                logger.info(f"[StainNormalizer] fit 参考图：{target_path}")
            else:
                try:
                    normalizer.fit(None)
                except Exception:
                    pass
                logger.info("[StainNormalizer] 使用库内置默认参考")
            self._normalizer = normalizer
            logger.info("[StainNormalizer] 初始化完成")
        except ImportError:
            logger.warning("[StainNormalizer] wsi_normalizer 未安装，归一化跳过")
        except Exception as e:
            logger.warning(f"[StainNormalizer] 初始化失败：{e}，归一化跳过")

    def normalize(self, patch_rgb: np.ndarray) -> np.ndarray:
        if self._normalizer is None:
            return patch_rgb
        try:
            normed = self._normalizer.transform(patch_rgb)
            if normed.shape != patch_rgb.shape:
                return patch_rgb
            return normed.astype(np.uint8)
        except Exception as e:
            logger.debug(f"[StainNormalizer] transform 失败：{e}")
            return patch_rgb


# ═══════════════════════════════════════════════════════════════
# 区块 4：ArtifactFilter —— 第一关：基于 QC 掩码的伪影过滤
# ═══════════════════════════════════════════════════════════════

class ArtifactFilter:
    """
    基于 GrandQC QC 掩码，识别并丢弃已知伪影 patch。

    重要前提：GrandQC 只将异常区域写入 GeoJSON，因此 QC 掩码中值为 0
    的区域同时包含「正常组织」和「切片空白」，无法区分。
    本类只负责「有组织但质量差」的判断，切片空白的过滤由第二关
    ForegroundFilter 承担。

    判断逻辑：对 artifact_discard_thresholds 中每个类别独立计算其在
    patch 内的像素占比；任一类别 >= 对应阈值 → DISCARD，否则 → KEEP。
    """

    KEEP    = "KEEP"
    DISCARD = "DISCARD"

    def __init__(self, qc_mask: np.ndarray, thresholds: dict):
        self.qc_mask = qc_mask
        # 预先将类别名阈值转为整数标签阈值，供 numpy 高效查找
        self.int_thresholds: dict[int, tuple[str, float]] = {}
        for cls_name, thresh in thresholds.items():
            label_int = QC_LABEL_MAP.get(cls_name)
            if label_int is None:
                logger.warning(f"[ArtifactFilter] 未知 QC 类别：{cls_name}，跳过")
                continue
            self.int_thresholds[label_int] = (cls_name, thresh)

    def judge(self, x0: int, y0: int, pw: int, ph: int) -> tuple[str, str]:
        """
        Returns
        -------
        decision : KEEP 或 DISCARD
        reason   : DISCARD 时说明触发的类别，KEEP 时为空字符串
        """
        h, w   = self.qc_mask.shape
        region = self.qc_mask[y0: min(y0 + ph, h), x0: min(x0 + pw, w)]
        total  = region.size
        if total == 0:
            return self.DISCARD, "空区域"
        for label_int, (cls_name, thresh) in self.int_thresholds.items():
            ratio = float((region == label_int).sum()) / total
            if ratio >= thresh:
                return self.DISCARD, f"{cls_name} 占比 {ratio:.1%} >= 阈值 {thresh:.1%}"
        return self.KEEP, ""


# ═══════════════════════════════════════════════════════════════
# 区块 4.5：ForegroundFilter —— 第二关：dual_sat 前景筛选
# ═══════════════════════════════════════════════════════════════

class ForegroundFilter:
    """
    基于饱和度的前景筛选（dual_sat 方案），判断 patch 内是否存在足够的有色组织。

    与 ArtifactFilter 的职责分工：
      ArtifactFilter  → 识别「有组织但有伪影」，依赖 GrandQC QC 掩码
      ForegroundFilter → 识别「切片空白/无组织」，依赖像素颜色统计

    判断条件（两条均须满足，否则丢弃）：
      1. 有效像素（非黑色）的平均饱和度 >= fg_mean_sat_min
      2. 有效像素中低饱和度像素的占比   <= fg_low_sat_max

    黑色像素预过滤：
      RGB 三通道之和 < fg_black_sum_max 的像素视为黑色；
      若黑色像素占比 > fg_max_black，直接丢弃（无需后续计算）。
    """

    def __init__(self, cfg: Config):
        self.mean_sat_min   = cfg.fg_mean_sat_min
        self.low_sat_max    = cfg.fg_low_sat_max
        self.low_sat_thresh = cfg.fg_low_sat_thresh
        self.max_black      = cfg.fg_max_black
        self.black_sum_max  = cfg.fg_black_sum_max

    def is_foreground(self, patch_rgb: np.ndarray) -> tuple[bool, str]:
        """
        Parameters
        ----------
        patch_rgb : (H×W×3, uint8)

        Returns
        -------
        is_fg  : True = 有效前景，False = 丢弃
        reason : 丢弃时的说明，保留时为空字符串
        """
        pixel_sum  = patch_rgb.astype(np.int32).sum(axis=2)
        black_mask = pixel_sum < self.black_sum_max
        black_ratio = float(black_mask.mean())

        if black_ratio > self.max_black:
            return False, f"黑色像素占比 {black_ratio:.1%} > 上限 {self.max_black:.1%}"

        valid_mask  = ~black_mask
        valid_count = int(valid_mask.sum())
        if valid_count == 0:
            return False, "全黑 patch"

        hsv = rgb2hsv(patch_rgb)
        sat = hsv[:, :, 1]
        sat_valid     = sat[valid_mask]
        mean_sat      = float(sat_valid.mean())
        low_sat_ratio = float((sat_valid < self.low_sat_thresh).sum()) / valid_count

        if mean_sat < self.mean_sat_min:
            return False, f"平均饱和度 {mean_sat:.3f} < 下限 {self.mean_sat_min}"
        if low_sat_ratio > self.low_sat_max:
            return False, f"低饱和度像素占比 {low_sat_ratio:.1%} > 上限 {self.low_sat_max:.1%}"

        return True, ""


# ═══════════════════════════════════════════════════════════════
# 区块 5：LabelVoter —— 基于标注掩码的 patch 标签投票
# ═══════════════════════════════════════════════════════════════

class LabelVoter:
    """
    基于标注掩码，对 patch 投票得出 TLS 标签。

    标签语义（两分法，到达此处的 patch 均为有效组织）：
      label_int > 0   → TLS1 / TLS2 / TLS3（有正式标注）
      label_int = -1  → Unlabeled（有效组织，但标注 GeoJSON 中无对应标注）

    Background 不会出现在此处：
      切片空白已由 ForegroundFilter 过滤，伪影已由 ArtifactFilter 过滤。
    """

    def __init__(self, label_mask: np.ndarray, min_label_ratio: float):
        self.label_mask      = label_mask
        self.min_label_ratio = min_label_ratio

    def vote(self, x0: int, y0: int, pw: int, ph: int) -> tuple[str, int, float]:
        """
        Returns
        -------
        label_str : "TLS1" / "TLS2" / "TLS3" / "Unlabeled"
        label_int : 1 / 2 / 3 / -1
        tls_ratio : patch 内占比最高的 TLS 类别的像素覆盖比（0~1）
                    Unlabeled patch 中若存在少量 TLS 像素仍会记录此值
        """
        h, w   = self.label_mask.shape
        region = self.label_mask[y0: min(y0 + ph, h), x0: min(x0 + pw, w)]
        total  = region.size
        if total == 0:
            return "Unlabeled", -1, 0.0

        ratios: dict[str, float] = {
            cls: float((region == lbl).sum()) / total
            for cls, lbl in ANNOTATION_LABEL_MAP.items()
        }
        best_cls   = max(ratios, key=ratios.get)
        best_ratio = ratios[best_cls]

        if best_ratio >= self.min_label_ratio:
            return best_cls, ANNOTATION_LABEL_MAP[best_cls], best_ratio
        return "Unlabeled", -1, best_ratio


# ═══════════════════════════════════════════════════════════════
# 区块 6：PatchExtractor —— 网格生成与主循环
# ═══════════════════════════════════════════════════════════════

class PatchExtractor:
    """
    编排主循环：网格坐标生成 → 逐 patch 双重过滤 → 归一化 → 标签投票 → 保存。

    过滤顺序：
      第一关 ArtifactFilter  → 丢弃已知伪影（依赖 QC 掩码）
      第二关 ForegroundFilter → 丢弃切片空白/无组织区域（依赖像素饱和度）
      通过两关后：StainNormalizer → LabelVoter → 保存
    """

    def __init__(
        self,
        img_array:          np.ndarray,
        label_mask:         np.ndarray,
        artifact_filter:    ArtifactFilter,
        foreground_filter:  ForegroundFilter,
        label_voter:        LabelVoter,
        stain_normalizer:   StainNormalizer,
        cfg:                Config,
    ):
        self.img               = img_array
        self.label_mask        = label_mask
        self.artifact_filter   = artifact_filter
        self.foreground_filter = foreground_filter
        self.voter             = label_voter
        self.normalizer        = stain_normalizer
        self.cfg               = cfg

    def run(self) -> tuple[list[dict], Image.Image]:
        pw = ph = self.cfg.patch_size
        img_h, img_w = self.img.shape[:2]

        grid = self._calc_grid(img_w, img_h, pw, ph, self.cfg.overlap)
        if grid is None:
            return [], Image.new("RGB", (1, 1))

        x_start, y_start, x_cnt, y_cnt, step_x, step_y = grid
        all_coords = [
            (xi, yi, x_start + xi * step_x, y_start + yi * step_y)
            for xi in range(x_cnt + 1)
            for yi in range(y_cnt + 1)
        ]

        CELL   = 8
        canvas = Image.new("RGB", ((x_cnt + 1) * CELL, (y_cnt + 1) * CELL), (180, 180, 180))
        draw   = ImageDraw.Draw(canvas)

        csv_records: list[dict] = []
        total = len(all_coords)
        kept = drop_artifact = drop_fg = 0

        save_exec = ThreadPoolExecutor(max_workers=self.cfg.save_workers)
        os.makedirs(self.cfg.output_dir, exist_ok=True)

        for idx, (xi, yi, xp, yp) in enumerate(all_coords):
            x0, y0 = xp, yp
            x1, y1 = xp + pw, yp + ph
            if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h:
                continue

            # ── 第一关：伪影过滤 ──────────────────────────────────────────
            decision, reason = self.artifact_filter.judge(x0, y0, pw, ph)
            if decision == ArtifactFilter.DISCARD:
                drop_artifact += 1
                logger.debug(f"[丢弃-伪影] ({xi},{yi}) {reason}")
                continue

            # ── 第二关：前景筛选 ──────────────────────────────────────────
            patch_arr = self.img[y0:y1, x0:x1].copy()
            is_fg, reason = self.foreground_filter.is_foreground(patch_arr)
            if not is_fg:
                drop_fg += 1
                logger.debug(f"[丢弃-前景] ({xi},{yi}) {reason}")
                continue

            # ── 染色归一化 ────────────────────────────────────────────────
            if self.cfg.enable_macenko:
                patch_arr = self.normalizer.normalize(patch_arr)

            # ── 标签投票 ──────────────────────────────────────────────────
            label_str, label_int, tls_ratio = self.voter.vote(x0, y0, pw, ph)

            # ── 保存 patch ────────────────────────────────────────────────
            save_exec.submit(
                Image.fromarray(patch_arr).save,
                os.path.join(self.cfg.output_dir, f"{xi}_{yi}.png")
            )

            # ── 更新画布 ──────────────────────────────────────────────────
            color = CLASS_COLOR_MAP.get(label_str, CLASS_COLOR_MAP["Unlabeled"])
            px0, py0_c = xi * CELL, yi * CELL
            draw.rectangle([px0, py0_c, px0 + CELL - 1, py0_c + CELL - 1], fill=color)

            # ── 记录 CSV ──────────────────────────────────────────────────
            csv_records.append({
                "patch_name": f"{xi}_{yi}",
                "coord_x":    xi,
                "coord_y":    yi,
                "image_x":    xp,
                "image_y":    yp,
                "label":      label_int,
                "label_name": label_str,
                "tls_ratio":  round(tls_ratio, 6),
            })
            kept += 1

            if (idx + 1) % 500 == 0 or (idx + 1) == total:
                logger.info(f"[进度] {idx+1}/{total}  保留={kept}  "
                            f"丢弃(伪影)={drop_artifact}  丢弃(前景不足)={drop_fg}")

        save_exec.shutdown(wait=True)
        logger.info(f"[PatchExtractor] 完成：保留={kept}，"
                    f"丢弃(伪影)={drop_artifact}，丢弃(前景不足)={drop_fg}，总计={total}")
        return csv_records, canvas

    @staticmethod
    def _calc_grid(img_w, img_h, pw, ph, overlap):
        if img_w < pw or img_h < ph:
            logger.error(f"[PatchExtractor] 图像({img_w}×{img_h}) < patch({pw}×{ph})")
            return None
        if overlap >= pw or overlap >= ph:
            logger.error(f"[PatchExtractor] overlap={overlap} >= patch 尺寸")
            return None
        step_x  = pw - overlap
        step_y  = ph - overlap
        x_cnt   = math.floor((img_w - pw) / step_x)
        y_cnt   = math.floor((img_h - ph) / step_y)
        x_start = math.floor((img_w - x_cnt * step_x - pw) / 2)
        y_start = math.floor((img_h - y_cnt * step_y - ph) / 2)
        x_last  = x_start + x_cnt * step_x + pw
        y_last  = y_start + y_cnt * step_y + ph
        if x_last > img_w or y_last > img_h:
            logger.error("[PatchExtractor] 网格越界，请检查参数")
            return None
        logger.info(f"[PatchExtractor] 网格 {x_cnt+1}×{y_cnt+1}={(x_cnt+1)*(y_cnt+1)} 个 patch，"
                    f"步长=({step_x},{step_y})，起点=({x_start},{y_start})")
        return x_start, y_start, x_cnt, y_cnt, step_x, step_y


# ═══════════════════════════════════════════════════════════════
# 区块 7：Visualizer —— debug 三格拼图输出
# ═══════════════════════════════════════════════════════════════

class Visualizer:
    """
    生成 debug PNG（原图 / 标注叠加 / Patch 标签总览），独立于计算流程。
    出错不影响主流程。
    """

    OVERLAY_ALPHA = 0.35

    def __init__(self, slide_path: str, bounds: tuple[int, int], img_w: int, img_h: int):
        self.slide_path = slide_path
        self.bounds     = bounds
        self.img_w      = img_w
        self.img_h      = img_h

    def save(self, annotation_polygons: dict, label_canvas: Image.Image,
             output_path: str) -> None:
        try:
            self._render(annotation_polygons, label_canvas, output_path)
        except Exception as e:
            logger.warning(f"[Visualizer] 生成失败（不影响主流程）：{e}")

    def _render(self, polygons: dict, label_canvas: Image.Image, output_path: str) -> None:
        with openslide.OpenSlide(self.slide_path) as slide:
            tw, th, thumb_level = self._pick_thumbnail_size(slide)
            thumb_rgb = np.array(
                slide.read_region(self.bounds, thumb_level, (tw, th)).convert("RGB")
            )

        class_names = sorted(polygons.keys())
        img_orig    = thumb_rgb.copy()
        img_overlay = thumb_rgb.copy().astype(np.float32)

        if class_names and self.img_w > 0 and self.img_h > 0:
            sx, sy = tw / self.img_w, th / self.img_h
            for cls in class_names:
                color = CLASS_COLOR_MAP.get(cls, (128, 128, 128))
                pil_m = Image.new("L", (tw, th), 0)
                draw  = ImageDraw.Draw(pil_m)
                for ring in polygons[cls]:
                    pts = [(int(x * sx), int(y * sy)) for x, y in ring]
                    if len(pts) >= 3:
                        draw.polygon(pts, fill=255)
                mask_arr = np.array(pil_m) > 127
                c_arr    = np.array(color, dtype=np.float32)
                img_overlay[mask_arr] = (
                    img_overlay[mask_arr] * (1 - self.OVERLAY_ALPHA)
                    + c_arr * self.OVERLAY_ALPHA
                )

        img_overlay = np.clip(img_overlay, 0, 255).astype(np.uint8)
        label_disp  = np.array(label_canvas.resize((tw, th), Image.NEAREST))
        x_cnt = label_canvas.width  // 8
        y_cnt = label_canvas.height // 8

        fig = plt.figure(figsize=(16, 8.8))
        mx, gx, my, gy = 0.04, 0.02, 0.06, 0.06
        cw = (1 - 2 * mx - gx) / 2
        rh = (1 - 2 * my - gy) / 2
        ax0 = fig.add_axes([mx,               my + rh + gy, cw, rh])
        ax1 = fig.add_axes([mx + cw + gx,     my + rh + gy, cw, rh])
        ax2 = fig.add_axes([mx + (cw + gx)/2, my,           cw, rh])

        ax0.imshow(img_orig);    ax0.set_title("Ori H&E", fontsize=13);          ax0.axis("off")
        ax1.imshow(img_overlay); ax1.set_title("Annotation Overlay", fontsize=13); ax1.axis("off")
        if class_names:
            ax1.legend(
                handles=[mpatches.Patch(
                    color=np.array(CLASS_COLOR_MAP.get(c, (128, 128, 128))) / 255.0, label=c
                ) for c in class_names],
                loc="lower right", fontsize=9, framealpha=0.7
            )

        ax2.imshow(label_disp, interpolation="nearest")
        ax2.set_title(f"Patch Labels {x_cnt}×{y_cnt}", fontsize=13)
        ax2.axis("off")
        ax2.legend(handles=[
            mpatches.Patch(color=(0.71, 0.71, 0.71), label="Discarded"),
            mpatches.Patch(color=np.array(CLASS_COLOR_MAP["Unlabeled"]) / 255.0, label="Unlabeled"),
        ] + [
            mpatches.Patch(color=np.array(CLASS_COLOR_MAP.get(c, (128, 128, 128))) / 255.0, label=c)
            for c in class_names
        ], loc="lower right", fontsize=9, framealpha=0.7)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"[Visualizer] 已保存：{output_path}")

    @staticmethod
    def _pick_thumbnail_size(slide) -> tuple[int, int, int]:
        thumb_level = slide.level_count - 1
        for lv in range(slide.level_count):
            w, h = slide.level_dimensions[lv]
            if max(w, h) <= 3000:
                thumb_level = lv
                break
        tw, th = slide.level_dimensions[thumb_level]
        return min(tw, 4096), min(th, 4096), thumb_level


# ═══════════════════════════════════════════════════════════════
# 区块 8：OutputWriter —— 所有文件写出
# ═══════════════════════════════════════════════════════════════

class OutputWriter:
    """集中管理 CSV 与 count log 写出，主流程只需调一次 write_all()。"""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def write_all(self, csv_records: list[dict], total_patches: int) -> None:
        self._write_csv(csv_records)
        self._write_count_log(csv_records, total_patches)

    def _write_csv(self, records: list[dict]) -> None:
        if not records:
            logger.warning("[OutputWriter] 无有效 patch，CSV 不写出")
            return
        sorted_records = sorted(
            records,
            key=lambda r: tuple(int(v) for v in r["patch_name"].split("_"))
        )
        fieldnames = ["patch_name", "coord_x", "coord_y", "image_x", "image_y",
                      "label", "label_name", "tls_ratio"]
        os.makedirs(os.path.dirname(os.path.abspath(self.cfg.csv_path)), exist_ok=True)
        with open(self.cfg.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted_records)
        logger.info(f"[OutputWriter] CSV 已保存 {len(sorted_records)} 行：{self.cfg.csv_path}")

    def _write_count_log(self, records: list[dict], total: int) -> None:
        counts: dict[str, int] = defaultdict(int)
        for r in records:
            counts[r["label_name"]] += 1
        ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        name = os.path.basename(self.cfg.slide_path)
        lines = [
            "", "=" * 60,
            f"[{ts}]  {name}", "=" * 60,
            f"  Total    patches : {total}",
            f"  Kept     patches : {len(records)}",
            f"  Discarded        : {total - len(records)}",
            "",
            "  Label breakdown (kept patches):",
        ]
        for lname in ["TLS1", "TLS2", "TLS3", "Unlabeled"]:
            lines.append(f"    {lname:<12s}: {counts.get(lname, 0)}")
        lines.append("")
        os.makedirs(os.path.dirname(os.path.abspath(self.cfg.count_log_path)), exist_ok=True)
        with open(self.cfg.count_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        for line in lines:
            if line.strip():
                logger.info(line)


# ═══════════════════════════════════════════════════════════════
# 区块 9：Pipeline —— 主流程编排（只做编排，不做计算）
# ═══════════════════════════════════════════════════════════════

def run_pipeline(cfg: Config) -> None:
    """
    主流程，顺序调用各区块，不含任何计算逻辑。

    数据流：
      slide → SlideReader → img_array, coord_scale
      annotation GeoJSON → MaskBuilder → label_mask, annotation_polygons
      QC GeoJSON         → MaskBuilder → qc_mask
      img_array + qc_mask → ArtifactFilter   （第一关）
      patch_array         → ForegroundFilter  （第二关）
      patch_array         → StainNormalizer
      label_mask          → LabelVoter
      → PatchExtractor → csv_records, label_canvas
      → OutputWriter / Visualizer
    """
    logger.info("=" * 65)
    logger.info("WSI Patch 提取流水线 v12 启动")
    logger.info(f"  切片         : {cfg.slide_path}")
    logger.info(f"  标注 GeoJSON : {cfg.annotation_geojson_path}")
    logger.info(f"  QC GeoJSON   : {cfg.qc_geojson_path}")
    logger.info(f"  输出目录     : {cfg.output_dir}")
    logger.info(f"  目标 mpp={cfg.target_mpp}  Patch={cfg.patch_size}×{cfg.patch_size}")
    logger.info("=" * 65)

    os.makedirs(cfg.output_dir, exist_ok=True)

    # ── Step 1：读取切片 ──────────────────────────────────────────────
    img_array, coord_scale, bounds = SlideReader(cfg.slide_path, cfg.target_mpp).open()
    img_h, img_w = img_array.shape[:2]

    # ── Step 2：生成标注掩码 ──────────────────────────────────────────
    label_mask, annotation_polygons = MaskBuilder(
        geojson_path = cfg.annotation_geojson_path,
        coord_scale  = coord_scale,
        img_w        = img_w,
        img_h        = img_h,
        label_map    = ANNOTATION_LABEL_MAP,
    ).build()

    # ── Step 3：生成 QC 掩码 ──────────────────────────────────────────
    qc_mask, _ = MaskBuilder(
        geojson_path = cfg.qc_geojson_path,
        coord_scale  = coord_scale,
        img_w        = img_w,
        img_h        = img_h,
        label_map    = QC_LABEL_MAP,
    ).build()

    # ── Step 4：初始化各功能组件 ──────────────────────────────────────
    artifact_filter   = ArtifactFilter(qc_mask, cfg.artifact_discard_thresholds)
    foreground_filter = ForegroundFilter(cfg)
    label_voter       = LabelVoter(label_mask, cfg.min_label_ratio)
    stain_normalizer  = StainNormalizer(cfg.macenko_target)

    # ── Step 5：主循环 ────────────────────────────────────────────────
    csv_records, label_canvas = PatchExtractor(
        img_array         = img_array,
        label_mask        = label_mask,
        artifact_filter   = artifact_filter,
        foreground_filter = foreground_filter,
        label_voter       = label_voter,
        stain_normalizer  = stain_normalizer,
        cfg               = cfg,
    ).run()

    # ── Step 6：写出结果 ──────────────────────────────────────────────
    total_patches = (label_canvas.width // 8) * (label_canvas.height // 8)
    OutputWriter(cfg).write_all(csv_records, total_patches)

    # ── Step 7：debug 可视化 ──────────────────────────────────────────
    Visualizer(cfg.slide_path, bounds, img_w, img_h).save(
        annotation_polygons, label_canvas, cfg.debug_png_path
    )

    logger.info("流水线执行完毕")


# ═══════════════════════════════════════════════════════════════
# 命令行入口
# ═══════════════════════════════════════════════════════════════

def parse_args() -> Config:
    p = argparse.ArgumentParser(
        description="WSI Patch 提取流水线 v12",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── 路径 ──────────────────────────────────────────────────────────────
    p.add_argument("--slide",      dest="slide_path",
                   required=True, help="Path to input WSI (.svs/.mrxs/.ndpi)")
    p.add_argument("--geojson",    dest="annotation_geojson_path",
                   default="", help="Optional annotation GeoJSON (empty string for inference mode)")
    p.add_argument("--qc-geojson", dest="qc_geojson_path",
                   default="", help="Optional GrandQC artifact GeoJSON")
    p.add_argument("--output-dir", dest="output_dir",     default="./output/patches")
    p.add_argument("--csv",        dest="csv_path",       default="./output/output.csv")
    p.add_argument("--debug-png",  dest="debug_png_path", default="./output/result.png")
    p.add_argument("--count-log",  dest="count_log_path", default="./output/count.log")
    p.add_argument("--error-log",  dest="error_log_path", default="./output/error.log")

    # ── 分辨率与 patch ────────────────────────────────────────────────────
    p.add_argument("--target-mpp",       dest="target_mpp",       type=float, default=2.0)
    p.add_argument("--patch-size",       dest="patch_size",       type=int,   default=224)
    p.add_argument("--overlap",          dest="overlap",          type=int,   default=1)
    # p.add_argument("--min-label-ratio",  dest="min_label_ratio",  type=float, default=0.10)
    p.add_argument("--min-label-ratio",  dest="min_label_ratio",  type=float, default=0.001)

    # ── 前景筛选（dual_sat）──────────────────────────────────────────────
    p.add_argument("--fg-mean-sat-min",   dest="fg_mean_sat_min",   type=float, default=0.10)
    p.add_argument("--fg-low-sat-max",    dest="fg_low_sat_max",    type=float, default=0.70)
    p.add_argument("--fg-low-sat-thresh", dest="fg_low_sat_thresh", type=float, default=0.08)
    p.add_argument("--fg-max-black",      dest="fg_max_black",      type=float, default=0.05)

    # ── Macenko ───────────────────────────────────────────────────────────
    p.add_argument("--no-macenko",      dest="no_macenko",    action="store_true")
    p.add_argument("--macenko-target",  dest="macenko_target",default=None)

    args = p.parse_args()

    return Config(
        slide_path               = args.slide_path,
        annotation_geojson_path  = args.annotation_geojson_path,
        qc_geojson_path          = args.qc_geojson_path,
        output_dir               = args.output_dir,
        csv_path                 = args.csv_path,
        debug_png_path           = args.debug_png_path,
        count_log_path           = args.count_log_path,
        error_log_path           = args.error_log_path,
        target_mpp               = args.target_mpp,
        patch_size               = args.patch_size,
        overlap                  = args.overlap,
        min_label_ratio          = args.min_label_ratio,
        fg_mean_sat_min          = args.fg_mean_sat_min,
        fg_low_sat_max           = args.fg_low_sat_max,
        fg_low_sat_thresh        = args.fg_low_sat_thresh,
        fg_max_black             = args.fg_max_black,
        enable_macenko           = not args.no_macenko,
        macenko_target           = args.macenko_target,
        artifact_discard_thresholds = {
            "Fold":                      0.10,
            "Darkspot & Foreign Object": 0.05,
            "PenMarking":                0.05,
            "Edge & Air Bubble":         0.10,
            "OOF":                       0.15,
        },
    )


if __name__ == "__main__":
    cfg = parse_args()
    try:
        run_pipeline(cfg)
    except ValueError as e:
        logger.error(f"[配置错误] {e}")
    except Exception as e:
        logger.error(f"[运行错误] {e}")
        import traceback
        traceback.print_exc()