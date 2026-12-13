#!/usr/bin/env python
# coding: utf-8
"""Stage-2 final deployment training (4-fold WSI-grouped cross-validation).

Trains 4 models on all regions with WSI-grouped 4-fold splits, freezes each fold's
decision threshold on its own validation fold (maximum recall subject to specificity >= 0.92),
and writes `fold_{0..3}/best_model.pth` plus `deployment_manifest.json`.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.training import stage2_core as v4  # noqa: E402
from src.training import train_stage2_nested as v5  # noqa: E402


def spec92_thr(y, s):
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


def main():
    parser = argparse.ArgumentParser(description="Stage-2 final deployment model (4-fold vote)")
    parser.add_argument("--device", type=str, required=True)
    parser.add_argument("--split_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=str(v4.RUNS_DIR))
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    cfg = dict(v5.CONFIG)
    cfg["name"] = "virchow2_2560_stage2_region_merged12_vs_3_final_deploy"
    cfg["inner_folds"] = 4
    v4.set_seed(v4.SEED)
    device = v4.torch.device(args.device if v4.torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / f"{cfg['name']}_{timestamp}_final_deploy_224_05"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = v4.setup_logger(run_dir / "run.log")
    with open(run_dir / "run_metadata.json", "w") as f:
        json.dump({"config": cfg, "split_path": str(Path(args.split_path).resolve()),
                   "command": sys.argv, "device": str(device), "seed": v4.SEED,
                   "note": "Final deployment model: single-level 4-fold over all regions; "
                           "per-model spec>=0.92 thresholds frozen from own val fold; vote >=2/4."},
                  f, indent=2, ensure_ascii=False)

    with open(args.split_path) as f:
        split = json.load(f)
    all_samples = split["train"] + split["val"] + split.get("test", [])
    logger.info("Pooling all splits: WSI=%d", len(all_samples))
    all_regions = v4.load_all_regions(all_samples,
                                      keep_no_tls3_wsi_prob=cfg["keep_no_tls3_wsi_prob"])
    v4.describe_regions("all regions", all_regions, logger)

    folds = v4.make_group_folds(all_regions, n_splits=4, seed=v4.SEED)
    manifest = {"created": timestamp, "vote_rule": ">=2 of 4 models (each binarized at its own threshold)",
                "threshold_rule": "max recall subject to specificity>=0.92 on the model's own val fold",
                "folds": []}
    for k, (train_regions, val_regions) in enumerate(folds):
        v5.assert_wsi_disjoint(train_regions, val_regions, f"final fold {k} train/val")
        logger.info("========== Final fold %d/4 ==========", k)
        v4.set_seed(v4.SEED + k)
        result, _, _ = v4.train_fold(
            fold_idx=k,
            train_regions=train_regions,
            val_regions=val_regions,
            test_regions=val_regions,
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            num_workers=args.num_workers,
        )
        vp = pd.read_csv(run_dir / f"fold_{k}" / "val_predictions.csv")
        y, s = vp.region_label.values, vp.region_score.values
        thr = spec92_thr(y, s)
        pred = (s >= thr).astype(int)
        rec = float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))
        spec = float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
        entry = {
            "fold": k,
            "checkpoint": f"fold_{k}/best_model.pth",
            "threshold_spec92": thr,
            "val_regions": int(len(y)),
            "val_tls3": int((y == 1).sum()),
            "val_auroc": float(roc_auc_score(y, s)) if 0 < (y == 1).sum() < len(y) else None,
            "val_pr_auc": float(average_precision_score(y, s)),
            "val_recall_at_thr": rec,
            "val_specificity_at_thr": spec,
            "train_result": {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else str(vv))
                             for kk, vv in result.items()},
        }
        manifest["folds"].append(entry)
        logger.info("fold %d: thr=%.6f val AUROC=%.3f PR-AUC=%.3f recall=%.3f spec=%.3f",
                    k, thr, entry["val_auroc"], entry["val_pr_auc"], rec, spec)

    with open(run_dir / "deployment_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    logger.info("Deployment manifest saved: %s", run_dir / "deployment_manifest.json")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
