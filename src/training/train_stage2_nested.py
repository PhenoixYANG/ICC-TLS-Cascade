#!/usr/bin/env python
# coding: utf-8

"""
Virchow2 Stage-2 v5：嵌套 WSI 分组交叉验证
============================================================

外层 K 折：
    只用于最终泛化评估，外层 test WSI 不参与早停、选 epoch 或选阈值。

内层 K 折：
    在外层 train WSI 内训练多个模型。
    每个内层 validation fold 用于早停、checkpoint 选择和 F2 阈值校准。

最终：
    每个外层 test fold 由该外层的多个内层模型集成预测。
    拼接所有外层 test 预测，得到无模型选择偏差的 nested OOF 指标。

默认池化 packed_split.json 中原始 train/val/test 的全部 WSI。此时不再保留
单独的固定 test；每张 WSI 都只在某一个外层 test fold 中被评估一次。
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.training import stage2_core as v4  # noqa: E402


CONFIG = {
    **v4.CONFIG,
    "name": "virchow2_2560_stage2_region_split_merged12_vs_3_v5_nested",
    "outer_folds": 5,
    "inner_folds": 4,
}


def sample_id(sample):
    return (
        sample.get("id")
        or sample.get("sample_id")
        or os.path.basename(sample["pt_path"])
    )


def assert_wsi_disjoint(left_regions, right_regions, context):
    left_ids = {r["sample_id"] for r in left_regions}
    right_ids = {r["sample_id"] for r in right_regions}
    overlap = left_ids & right_ids
    if overlap:
        raise RuntimeError(
            f"{context} 出现 WSI 泄漏：{sorted(overlap)[:10]}"
        )


def metrics_from_predictions(targets, scores, predictions):
    targets = np.asarray(targets, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "decision": "nested inner-model calibrated majority vote",
        "accuracy": float(accuracy_score(targets, predictions)),
        "f2": float(
            fbeta_score(targets, predictions, beta=2, zero_division=0)
        ),
        "precision": float(
            precision_score(targets, predictions, zero_division=0)
        ),
        "recall_1": float(
            recall_score(targets, predictions, zero_division=0)
        ),
        "recall_0": float(tn / max(tn + fp, 1)),
        "auroc": (
            float(roc_auc_score(targets, scores))
            if len(np.unique(targets)) == 2
            else float("nan")
        ),
        "pr_auc": (
            float(average_precision_score(targets, scores))
            if len(np.unique(targets)) == 2
            else float("nan")
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def ensemble_outer_test(inner_test_frames):
    """
    对同一个外层 test fold 的内层模型预测做集成。

    排序分数使用各模型 region_score 的平均值；
    分类结果使用各模型按自身 inner-val 阈值得到的多数投票。
    """
    base = inner_test_frames[0][
        ["sample_id", "region_id", "n_patches", "region_label"]
    ].reset_index(drop=True).copy()
    score_columns = []
    pred_columns = []

    for inner_idx, frame in enumerate(inner_test_frames):
        frame = frame.reset_index(drop=True)
        if not frame[["sample_id", "region_id"]].equals(
            base[["sample_id", "region_id"]]
        ):
            raise RuntimeError(
                f"Inner fold {inner_idx} 的 outer-test region 顺序不一致"
            )
        score_name = f"inner_{inner_idx}_score"
        pred_name = f"inner_{inner_idx}_pred"
        base[score_name] = frame["region_score"].to_numpy(dtype=float)
        base[pred_name] = frame["region_pred"].to_numpy(dtype=int)
        score_columns.append(score_name)
        pred_columns.append(pred_name)

    base["nested_score"] = base[score_columns].mean(axis=1)
    required_votes = math.ceil(len(pred_columns) / 2)
    base["nested_pred"] = (
        base[pred_columns].sum(axis=1) >= required_votes
    ).astype(int)
    metrics = metrics_from_predictions(
        base["region_label"],
        base["nested_score"],
        base["nested_pred"],
    )
    return base, metrics


def run_outer_fold(
    outer_idx,
    outer_train_regions,
    outer_test_regions,
    cfg,
    device,
    run_dir,
    num_workers,
):
    outer_dir = run_dir / f"outer_{outer_idx}"
    outer_dir.mkdir(parents=True, exist_ok=True)
    logger = v4.setup_logger(outer_dir / "outer.log")

    assert_wsi_disjoint(
        outer_train_regions,
        outer_test_regions,
        f"Outer fold {outer_idx}",
    )
    v4.describe_regions("outer train", outer_train_regions, logger)
    v4.describe_regions("outer test", outer_test_regions, logger)

    with open(outer_dir / "outer_split.json", "w") as f:
        json.dump(
            {
                "outer_fold": outer_idx,
                "train": v4.region_records(outer_train_regions),
                "test": v4.region_records(outer_test_regions),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    inner_folds = v4.make_group_folds(
        outer_train_regions,
        n_splits=cfg["inner_folds"],
        seed=v4.SEED + outer_idx,
    )
    inner_results = []
    inner_test_frames = []

    for inner_idx, (inner_train, inner_val) in enumerate(inner_folds):
        assert_wsi_disjoint(
            inner_train,
            inner_val,
            f"Outer {outer_idx} inner {inner_idx} train/val",
        )
        assert_wsi_disjoint(
            inner_train,
            outer_test_regions,
            f"Outer {outer_idx} inner {inner_idx} train/test",
        )
        assert_wsi_disjoint(
            inner_val,
            outer_test_regions,
            f"Outer {outer_idx} inner {inner_idx} val/test",
        )

        logger.info(
            "----- Outer %d | Inner %d/%d -----",
            outer_idx,
            inner_idx,
            len(inner_folds),
        )
        v4.set_seed(v4.SEED + outer_idx * 100 + inner_idx)
        result, _, outer_test_frame = v4.train_fold(
            fold_idx=inner_idx,
            train_regions=inner_train,
            val_regions=inner_val,
            test_regions=outer_test_regions,
            cfg=cfg,
            device=device,
            run_dir=outer_dir,
            num_workers=num_workers,
        )
        result["outer_fold"] = outer_idx
        result["inner_fold"] = inner_idx
        inner_results.append(result)
        inner_test_frames.append(outer_test_frame)

    pd.DataFrame(inner_results).to_csv(
        outer_dir / "inner_summary.csv",
        index=False,
    )
    outer_predictions, outer_metrics = ensemble_outer_test(
        inner_test_frames
    )
    outer_predictions["outer_fold"] = outer_idx
    outer_predictions.to_csv(
        outer_dir / "outer_test_predictions.csv",
        index=False,
    )
    outer_metrics["outer_fold"] = outer_idx
    with open(outer_dir / "outer_metrics.json", "w") as f:
        json.dump(outer_metrics, f, indent=2, ensure_ascii=False)

    logger.info(
        "Outer fold %d metrics: %s",
        outer_idx,
        json.dumps(outer_metrics, ensure_ascii=False),
    )
    return outer_predictions, outer_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Virchow2 Stage-2 v5 nested WSI-grouped cross-validation"
    )
    parser.add_argument(
        "--split_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--device",
        type=str,
        required=True,
        help="Compute device, e.g. cuda:0 or cpu",
    )
    parser.add_argument("--outer_folds", type=int, default=None)
    parser.add_argument("--inner_folds", type=int, default=None)
    parser.add_argument("--model_dim", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--positive_sampling_fraction",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--keep_no_tls3_wsi_prob",
        type=float,
        default=None,
    )
    parser.add_argument("--train_id", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=str(v4.RUNS_DIR))
    args = parser.parse_args()

    cfg = CONFIG.copy()
    for key in [
        "outer_folds",
        "inner_folds",
        "model_dim",
        "num_epochs",
        "patience",
        "positive_sampling_fraction",
        "keep_no_tls3_wsi_prob",
    ]:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    v4.set_seed(v4.SEED)
    device = v4.torch.device(
        args.device if v4.torch.cuda.is_available() else "cpu"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_id = f"{cfg['name']}_{timestamp}"
    if args.train_id:
        train_id += f"_{args.train_id}"
    run_dir = Path(args.out_dir) / train_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = v4.setup_logger(run_dir / "run.log")

    run_metadata = {
        "config": cfg,
        "split_path": str(Path(args.split_path).resolve()),
        "command": sys.argv,
        "device": str(device),
        "seed": v4.SEED,
    }
    with open(run_dir / "run_metadata.json", "w") as f:
        json.dump(run_metadata, f, indent=2, ensure_ascii=False)
    logger.info("Run metadata: %s", json.dumps(run_metadata, ensure_ascii=False))

    with open(args.split_path, "r") as f:
        split = json.load(f)
    all_samples = (
        split["train"]
        + split["val"]
        + split.get("test", [])
    )
    all_ids = [sample_id(sample) for sample in all_samples]
    if len(all_ids) != len(set(all_ids)):
        duplicates = [
            item
            for item, count in pd.Series(all_ids).value_counts().items()
            if count > 1
        ]
        raise RuntimeError(
            f"packed_split 中存在重复 WSI：{duplicates[:10]}"
        )

    logger.info(
        "Pooling all original splits for nested CV: WSI=%d "
        "(train=%d, val=%d, test=%d)",
        len(all_samples),
        len(split["train"]),
        len(split["val"]),
        len(split.get("test", [])),
    )
    all_regions = v4.load_all_regions(
        all_samples,
        keep_no_tls3_wsi_prob=cfg["keep_no_tls3_wsi_prob"],
    )
    v4.describe_regions("all nested-CV regions", all_regions, logger)

    outer_folds = v4.make_group_folds(
        all_regions,
        n_splits=cfg["outer_folds"],
        seed=v4.SEED,
    )
    outer_predictions = []
    outer_metrics = []

    for outer_idx, (outer_train, outer_test) in enumerate(outer_folds):
        logger.info(
            "========== Outer fold %d/%d ==========",
            outer_idx,
            len(outer_folds),
        )
        predictions, metrics = run_outer_fold(
            outer_idx,
            outer_train,
            outer_test,
            cfg,
            device,
            run_dir,
            args.num_workers,
        )
        outer_predictions.append(predictions)
        outer_metrics.append(metrics)

    nested_oof = pd.concat(outer_predictions, ignore_index=True)
    nested_metrics = metrics_from_predictions(
        nested_oof["region_label"],
        nested_oof["nested_score"],
        nested_oof["nested_pred"],
    )
    nested_oof.to_csv(
        run_dir / "nested_oof_predictions.csv",
        index=False,
    )
    pd.DataFrame(outer_metrics).to_csv(
        run_dir / "outer_fold_summary.csv",
        index=False,
    )
    with open(run_dir / "nested_oof_metrics.json", "w") as f:
        json.dump(nested_metrics, f, indent=2, ensure_ascii=False)

    logger.info(
        "Nested OOF metrics: %s",
        json.dumps(nested_metrics, ensure_ascii=False),
    )
    logger.info("Finished. Results: %s", run_dir)


if __name__ == "__main__":
    main()
