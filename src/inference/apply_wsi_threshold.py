#!/usr/bin/env python3
# coding: utf-8
"""WSI-level TLS presence post-processing rule.

Default decision rule:
    A slide is called TLS-positive if:
        n_regions > threshold  (default threshold = 1, i.e., >= 2 candidate regions)
        OR n_tls3_regions >= 1 (any mature TLS-3 region present)

Also supports per-compartment evaluation when intra-/extra-tumoral counts are provided.
Works on either a single `slides.csv` or a combined multi-slide summary CSV.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def decide_wsi_tls(n_regions: int, n_tls3_regions: int, threshold: int = 1) -> int:
    return int((n_regions > threshold) or (n_tls3_regions >= 1))


def main():
    ap = argparse.ArgumentParser(description="Apply WSI-level region-count threshold rule")
    ap.add_argument("--input-csv", required=True, help="Path to slides.csv (or merged cohort summary CSV)")
    ap.add_argument("--output-csv", required=True, help="Destination CSV path")
    ap.add_argument("--threshold", type=int, default=1,
                    help="Minimum candidate region threshold (positive if n_regions > threshold or n_tls3 >= 1)")
    args = ap.parse_args()

    in_path = Path(args.input_csv)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    stat = defaultdict(lambda: [0, 0])
    out_rows = []
    for r in rows:
        slide = r.get("slide") or r.get("sample_id") or ""
        cohort = r.get("cohort", "all")
        n_reg = int(r["n_regions"])
        n_tls3 = int(r["n_tls3_regions"])
        call = decide_wsi_tls(n_reg, n_tls3, args.threshold)
        stat[cohort][0] += call
        stat[cohort][1] += 1
        stat["ALL"][0] += call
        stat["ALL"][1] += 1
        out_rows.append({
            "cohort": cohort,
            "slide": slide,
            "n_regions": n_reg,
            "n_tls3_regions": n_tls3,
            "wsi_tls_call": call,
            "wsi_tls3_call": int(n_tls3 >= 1),
        })

    fieldnames = ["cohort", "slide", "n_regions", "n_tls3_regions", "wsi_tls_call", "wsi_tls3_call"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    for k, (pos, tot) in stat.items():
        if k == "ALL" and len(stat) == 2 and "all" in stat:
            continue
        print(f"[{k}] TLS-positive: {pos}/{tot} ({pos / max(tot, 1):.1%})")
    print(f"Wrote {len(out_rows)} slide decisions -> {out_path}")


if __name__ == "__main__":
    main()
