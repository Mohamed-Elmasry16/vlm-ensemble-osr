"""Generate camera-ready LaTeX tables from ResNet-50 and DINOv3 fusion CSV exports.

Usage:
    python scripts/build_paper_tables.py \
        --resnet results/resnet50_all3/fusion_results_all3_per_seed_e100.csv \
        --dinov3 results/dinov3_all3/dinov3_fusion_results_last8_e30_s3.csv \
        --out paper/tables
"""

import argparse
from pathlib import Path
import pandas as pd

DATASETS = ["cub", "scars", "aircraft"]
LEVELS = ["Easy", "Medium", "Hard"]
SYSTEM_ORDER = ["none", "CLIP", "SigLIP", "EVA", "V2-uniform", "V2-acc", "V3-acc", "V2-cv", "V3-cv"]
SYSTEM_LABELS = {
    "none": "Vision only (MLS)",
    "CLIP": "CMC-rw (CLIP, baseline)",
    "SigLIP": "CMC-rw (SigLIP)",
    "EVA": "CMC-rw (EVA02)",
    "V2-uniform": "Virtual VLM-2 (uniform)",
    "V2-acc": "Virtual VLM-2 (acc)",
    "V3-acc": "Virtual VLM-3 (acc)",
    "V2-cv": "Virtual VLM-2 (CV)",
    "V3-cv": "Virtual VLM-3 (CV)",
}


def build_table1(df: pd.DataFrame, metric: str = "AUROC") -> pd.DataFrame:
    sub = df[(df["method"] == "MLS") & (df["level"].isin(LEVELS))]
    piv = sub.groupby(["system", "dataset", "level"])[metric].mean().unstack(["dataset", "level"])
    cols = [(ds, lv) for ds in DATASETS for lv in LEVELS]
    order = [s for s in SYSTEM_ORDER if s in piv.index]
    tbl = piv[cols].loc[order].copy()
    tbl[("SSB", "Mean")] = tbl.mean(axis=1)
    tbl.index = [SYSTEM_LABELS.get(s, s) for s in tbl.index]
    return tbl.round(2)


def build_plugin_table(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["level"].isin(LEVELS)]
    methods = ["MSP", "MLS", "Energy", "KNN", "Mahalanobis", "RMDS", "ViM"]
    systems = [s for s in ["CLIP", "V2-acc", "V3-acc", "V3-cv"] if s in sub["system"].unique()]
    rows = {}
    for s in systems:
        rows[SYSTEM_LABELS.get(s, s)] = {
            m: round(
                sub[(sub["method"] == m) & (sub["system"] == s)]["AUROC"].mean()
                - sub[(sub["method"] == m) & (sub["system"] == "none")]["AUROC"].mean(),
                2,
            )
            for m in methods
        }
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resnet", type=Path, required=True, help="Path to ResNet-50 per-seed CSV")
    parser.add_argument("--dinov3", type=Path, default=None, help="Path to DINOv3 per-seed CSV (optional)")
    parser.add_argument("--out", type=Path, default=Path("paper/tables"), help="Output directory")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [("resnet50", pd.read_csv(args.resnet))]
    if args.dinov3 and args.dinov3.is_file():
        jobs.append(("dinov3", pd.read_csv(args.dinov3)))

    for name, df in jobs:
        t1_auroc = build_table1(df, "AUROC")
        t1_oscr = build_table1(df, "OSCR")
        t_plug = build_plugin_table(df)

        t1_auroc.to_csv(args.out / f"{name}_table1_auroc.csv")
        t1_oscr.to_csv(args.out / f"{name}_table1_oscr.csv")
        t_plug.to_csv(args.out / f"{name}_table2_plugin.csv")

        (args.out / f"{name}_table1_auroc.tex").write_text(
            t1_auroc.to_latex(float_format="%.2f", multicolumn=True, multicolumn_format="c"),
            encoding="utf-8",
        )
        (args.out / f"{name}_table2_plugin.tex").write_text(
            t_plug.to_latex(float_format="%+.2f"),
            encoding="utf-8",
        )
        print(f"[{name}] Exported CSV + LaTeX tables to {args.out}")


if __name__ == "__main__":
    main()
