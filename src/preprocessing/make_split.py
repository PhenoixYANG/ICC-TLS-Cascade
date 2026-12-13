#!/usr/bin/env python
# coding: utf-8
"""Patient-grouped, TLS-grade-stratified train/val/test split generator.

Generates matched split JSON files for dual-resolution patch directories
(e.g., mpp 1.0 and mpp 0.5) so that Stage-1 and Stage-2 share identical
patient-level train/val/test assignments without cross-split leakage.

Example:
    python -m src.preprocessing.make_split \
        --mpp1-csv-dir /data/tiles_mpp1/csv \
        --mpp1-patch-dir /data/tiles_mpp1/patches \
        --mpp05-csv-dir /data/tiles_mpp05/csv \
        --mpp05-patch-dir /data/tiles_mpp05/patches \
        --out-dir ./splits
"""
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

TLS_GRADE = {"TLS1": 1, "TLS2": 2, "TLS3": 3}


def default_patient_id(sample_id: str) -> str:
    """Extract patient prefix from slide IDs such as '170840 A', '180843-A', '181065(2)'."""
    return re.split(r"[-(\s]", sample_id)[0]


def wsi_tls_grade(csv_path: Path) -> int:
    """Compute slide-level maximum TLS grade (0..3) from patch metadata CSV."""
    grade = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "label_name" in row:
                g = TLS_GRADE.get(row.get("label_name", ""), 0)
            else:
                val = row.get("label", row.get("TLS", "0"))
                try:
                    g = max(0, int(float(val)))
                except (TypeError, ValueError):
                    g = 0
            if g > grade:
                grade = g
                if g == 3:
                    break
    return grade


def load_patient_map(map_csv: Path | None) -> dict[str, tuple[str, str]]:
    """Optional CSV with columns: slide_id, patient_id[, cohort]."""
    mapping: dict[str, tuple[str, str]] = {}
    if map_csv is None:
        return mapping
    with open(map_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row["slide_id"].strip()
            pid = row.get("patient_id", "").strip() or default_patient_id(sid)
            cohort = row.get("cohort", "default").strip() or "default"
            mapping[sid] = (cohort, pid)
    return mapping


def main():
    ap = argparse.ArgumentParser(description="Patient-grouped stratified train/val/test split")
    ap.add_argument("--mpp1-csv-dir", required=True, help="Directory of mpp 1.0 patch CSVs")
    ap.add_argument("--mpp1-patch-dir", required=True, help="Directory of mpp 1.0 patch folders")
    ap.add_argument("--mpp05-csv-dir", default=None, help="Optional directory of mpp 0.5 patch CSVs")
    ap.add_argument("--mpp05-patch-dir", default=None, help="Optional directory of mpp 0.5 patch folders")
    ap.add_argument("--patient-map-csv", default=None,
                    help="Optional CSV mapping slide_id -> patient_id[,cohort]")
    ap.add_argument("--exclude-txt", default=None, help="Optional newline-separated slide IDs to exclude")
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True, help="Output directory for split JSON files")
    args = ap.parse_args()

    mpp1_csv = Path(args.mpp1_csv_dir).resolve()
    mpp1_patch = Path(args.mpp1_patch_dir).resolve()
    mpp05_csv = Path(args.mpp05_csv_dir).resolve() if args.mpp05_csv_dir else None
    mpp05_patch = Path(args.mpp05_patch_dir).resolve() if args.mpp05_patch_dir else None
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded = set()
    if args.exclude_txt and Path(args.exclude_txt).exists():
        excluded = {
            line.strip()
            for line in Path(args.exclude_txt).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    pmap = load_patient_map(Path(args.patient_map_csv) if args.patient_map_csv else None)

    raw = []
    for csv_file in sorted(mpp1_csv.glob("*.csv")):
        sid = csv_file.stem
        if sid in excluded:
            continue
        if mpp05_csv is not None and not (mpp05_csv / f"{sid}.csv").exists():
            print(f"[SKIP] {sid}: missing mpp 0.5 CSV")
            continue
        cohort, pid = pmap.get(sid, ("default", default_patient_id(sid)))
        raw.append({"source": cohort, "id": sid, "patient": pid, "csv_path": csv_file})

    patients = defaultdict(list)
    for s in raw:
        patients[(s["source"], s["patient"])].append(s)

    samples, precords = [], []
    for (source, patient), ss in sorted(patients.items()):
        grade = max(wsi_tls_grade(s["csv_path"]) for s in ss)
        precords.append({"source": source, "patient": patient, "tls_grade": grade})
        for s in ss:
            samples.append({"source": source, "id": s["id"], "patient": patient, "tls_grade": grade})

    print(f"Total slides: {len(samples)}, unique patients: {len(precords)}")

    strata = defaultdict(list)
    for p in precords:
        strata[(p["source"], p["tls_grade"])].append(p)

    rng = random.Random(args.seed)
    patient_fold = {}
    for stratum in sorted(strata):
        ps = sorted(strata[stratum], key=lambda x: x["patient"])
        rng.shuffle(ps)
        n = len(ps)
        n_train = int(round(n * args.train_ratio))
        n_val = int(round(n * args.val_ratio))
        if n >= 3:
            n_val = max(1, n_val)
            n_test = max(1, n - n_train - n_val)
            n_train = n - n_val - n_test
        for i, p in enumerate(ps):
            patient_fold[(p["source"], p["patient"])] = (
                "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            )

    assignment = {s["id"]: patient_fold[(s["source"], s["patient"])] for s in samples}

    def write_variant(name: str, csv_dir: Path, patch_root: Path):
        split = {"train": [], "val": [], "test": []}
        for s in samples:
            split[assignment[s["id"]]].append({
                "source": s["source"],
                "id": s["id"],
                "csv_path": str(csv_dir / f"{s['id']}.csv"),
                "csv_dir": str(csv_dir),
                "patch_root": str(patch_root),
            })
        out_path = out_dir / f"split_{name}.json"
        out_path.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{name}] train={len(split['train'])} val={len(split['val'])} "
              f"test={len(split['test'])} -> {out_path}")

    write_variant("mpp1", mpp1_csv, mpp1_patch)
    if mpp05_csv is not None and mpp05_patch is not None:
        write_variant("mpp05", mpp05_csv, mpp05_patch)

    (out_dir / "all_samples.json").write_text(
        json.dumps({"all": samples}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pat_fold = {}
    leak = 0
    for s in samples:
        key = (s["source"], s["patient"])
        f_ = assignment[s["id"]]
        if key in pat_fold and pat_fold[key] != f_:
            leak += 1
        pat_fold[key] = f_
    print(f"Patient-level leakage check: {'PASS' if leak == 0 else f'FAIL ({leak})'}")


if __name__ == "__main__":
    main()
