"""Generate publication-ready figures from ResNet-50 and DINOv3 fusion + bootstrap CSVs.

Figures generated:
    1. fig1_auroc_comparison.{pdf,png}  -- MLS AUROC comparison across CUB, Cars, Aircraft (Easy/Medium/Hard/Mean)
    2. fig2_plugin_heatmap.{pdf,png}     -- 7-detector plug-in AUROC gain (delta over vision-only) across 9 SSB splits
    3. fig3_bootstrap_forest.{pdf,png}   -- Paired-bootstrap 95% CI forest plot (Virtual VLMs vs CLIP baseline)

Usage:
    python scripts/plot_paper_figures.py \
        --resnet results/resnet50_all3/fusion_results_all3_per_seed_e100.csv \
        --resnet-boot results/resnet50_all3/bootstrap_all3_MLS_e100.csv \
        --dinov3 results/dinov3_all3/dinov3_fusion_results_last8_e30_s3.csv \
        --dinov3-boot results/dinov3_all3/dinov3_bootstrap_MLS_last8_e30_s3.csv \
        --out paper/figures
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = ["cub", "scars", "aircraft"]
DATASET_LABELS = {
    "cub": "CUB-200-2011",
    "scars": "Stanford Cars",
    "aircraft": "FGVC-Aircraft",
}
LEVELS = ["Easy", "Medium", "Hard"]
LEVELS_WITH_MEAN = ["Easy", "Medium", "Hard", "Mean"]
METHODS = ["MSP", "MLS", "Energy", "KNN", "Mahalanobis", "RMDS", "ViM"]

BAR_SYSTEMS = ["none", "CLIP", "V2-acc", "V3-acc", "V3-cv"]
HEATMAP_SYSTEMS = ["CLIP", "SigLIP", "EVA", "V2-uniform", "V2-acc", "V3-acc", "V3-cv"]

SYSTEM_LABELS = {
    "none": "Vision only (MLS)",
    "CLIP": "CLIP (CMC-rw)",
    "SigLIP": "SigLIP",
    "EVA": "EVA02",
    "V2-uniform": "V2-uniform",
    "V2-acc": "Virtual VLM-2 (acc)",
    "V3-acc": "Virtual VLM-3 (acc)",
    "V2-cv": "Virtual VLM-2 (CV)",
    "V3-cv": "Virtual VLM-3 (CV)",
}

SYSTEM_COLORS = {
    "none": "#7f8c8d",
    "CLIP": "#2980b9",
    "SigLIP": "#16a085",
    "EVA": "#8e44ad",
    "V2-uniform": "#d35400",
    "V2-acc": "#e67e22",
    "V3-acc": "#c0392b",
    "V2-cv": "#27ae60",
    "V3-cv": "#2c3e50",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: List[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


def plot_auroc_comparison(
    jobs: List[Tuple[str, pd.DataFrame]],
    out_dir: Path,
    formats: List[str],
) -> None:
    """Grouped bar chart of MLS AUROC across CUB, Cars, Aircraft (Easy/Medium/Hard/Mean)."""
    n_rows = len(jobs)
    fig, axes = plt.subplots(
        n_rows,
        len(DATASETS),
        figsize=(14.5, 4.2 * n_rows),
        sharey="row",
        squeeze=False,
    )

    legend_handles: Dict[str, object] = {}
    x = np.arange(len(LEVELS_WITH_MEAN))

    for r_idx, (backbone_name, df) in enumerate(jobs):
        sub = df[(df["method"] == "MLS") & (df["level"].isin(LEVELS))].copy()
        # Compute per-seed Mean across the 3 difficulty levels so error bars reflect seed variance
        per_seed_mean = (
            sub.groupby(["dataset", "seed", "system"], as_index=False)["AUROC"]
            .mean()
            .assign(level="Mean")
        )
        combined = pd.concat([sub, per_seed_mean], ignore_index=True)

        avail_systems = [s for s in BAR_SYSTEMS if s in combined["system"].unique()]
        width = 0.78 / max(len(avail_systems), 1)
        offsets = (np.arange(len(avail_systems)) - (len(avail_systems) - 1) / 2.0) * width

        for c_idx, ds in enumerate(DATASETS):
            ax = axes[r_idx, c_idx]
            ds_df = combined[combined["dataset"] == ds]

            ymin = 100.0
            for s_idx, sysname in enumerate(avail_systems):
                sys_df = ds_df[ds_df["system"] == sysname]
                stats = sys_df.groupby("level")["AUROC"].agg(["mean", "std"]).reindex(LEVELS_WITH_MEAN)
                means = stats["mean"].values
                stds = stats["std"].fillna(0.0).values
                ymin = min(ymin, float(np.nanmin(means)))

                bars = ax.bar(
                    x + offsets[s_idx],
                    means,
                    width=width * 0.92,
                    yerr=stds if np.any(stds > 0) else None,
                    capsize=2.5,
                    color=SYSTEM_COLORS.get(sysname, "#555555"),
                    edgecolor="white",
                    linewidth=0.5,
                    label=SYSTEM_LABELS.get(sysname, sysname),
                    zorder=3,
                )
                if sysname not in legend_handles:
                    legend_handles[sysname] = bars[0]

            ax.set_xticks(x)
            ax.set_xticklabels(LEVELS_WITH_MEAN)
            ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
            ax.set_ylim(max(50.0, np.floor((ymin - 4.0) / 5.0) * 5.0), 100.0)
            if r_idx == 0:
                ax.set_title(DATASET_LABELS.get(ds, ds.upper()))
            if c_idx == 0:
                ax.set_ylabel(f"{backbone_name}\nMLS AUROC (%)")

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            [SYSTEM_LABELS.get(k, k) for k in legend_handles.keys()],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=min(len(legend_handles), 5),
            frameon=False,
        )

    fig.suptitle("SSB Open-Set Recognition AUROC Comparison (MLS Vision Score)", y=1.07, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out_dir, "fig1_auroc_comparison", formats)


def plot_plugin_heatmap(
    jobs: List[Tuple[str, pd.DataFrame]],
    out_dir: Path,
    formats: List[str],
) -> None:
    """Heatmap of 7-detector plug-in AUROC gain (delta over vision-only) averaged over 9 SSB splits."""
    n_cols = len(jobs)
    fig, axes = plt.subplots(1, n_cols, figsize=(7.2 * n_cols, 5.2), squeeze=False)

    matrices = []
    for _, df in jobs:
        sub = df[df["level"].isin(LEVELS)]
        systems = [s for s in HEATMAP_SYSTEMS if s in sub["system"].unique()]
        mat = pd.DataFrame(index=METHODS, columns=[SYSTEM_LABELS.get(s, s) for s in systems], dtype=float)
        for m in METHODS:
            base = sub[(sub["method"] == m) & (sub["system"] == "none")]["AUROC"].mean()
            for s in systems:
                val = sub[(sub["method"] == m) & (sub["system"] == s)]["AUROC"].mean()
                mat.loc[m, SYSTEM_LABELS.get(s, s)] = val - base
        matrices.append(mat)

    vmax = max(float(np.nanmax(np.abs(m.values))) for m in matrices)
    vmax = max(vmax, 1.0)

    for idx, ((backbone_name, _), mat) in enumerate(zip(jobs, matrices)):
        ax = axes[0, idx]
        data = mat.values.astype(float)
        im = ax.imshow(data, cmap="RdYlGn", vmin=-0.35 * vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(np.arange(mat.shape[1]))
        ax.set_xticklabels(mat.columns, rotation=28, ha="right")
        ax.set_yticks(np.arange(mat.shape[0]))
        ax.set_yticklabels(mat.index)
        ax.set_title(f"{backbone_name}: Mean $\\Delta$AUROC over Vision-Only")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                if np.isnan(val):
                    continue
                txt_color = "white" if val > 0.72 * vmax or val < -0.25 * vmax else "#1a1a1a"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="medium")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("AUROC Gain (pts)")

    fig.suptitle("Plug-In Consistency Across 7 Vision OSR Detectors (9 SSB Splits)", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out_dir, "fig2_plugin_heatmap", formats)


def plot_bootstrap_forest(
    boot_jobs: List[Tuple[str, pd.DataFrame]],
    out_dir: Path,
    formats: List[str],
    vs_target: str = "CLIP",
    stem: str = "fig3_bootstrap_forest",
) -> None:
    """Paired-bootstrap 95% CI forest plot for Virtual VLM ensembles vs a reference system."""
    filtered_jobs: List[Tuple[str, pd.DataFrame]] = []
    for name, bdf in boot_jobs:
        sub = bdf[bdf["vs"] == vs_target].copy()
        if not sub.empty:
            filtered_jobs.append((name, sub))

    if not filtered_jobs:
        print(f"Skipping {stem}: no bootstrap rows with vs='{vs_target}'.")
        return

    n_rows = len(filtered_jobs)
    fig, axes = plt.subplots(
        n_rows,
        len(DATASETS),
        figsize=(14.5, 4.4 * n_rows),
        sharey="row",
        squeeze=False,
    )

    preferred_sys = ["V2-acc", "V3-acc", "V2-cv", "V3-cv", "V2-uniform"]
    legend_handles: Dict[str, object] = {}

    for r_idx, (backbone_name, sub) in enumerate(filtered_jobs):
        avail_sys = [s for s in preferred_sys if s in sub["system"].unique()]
        if not avail_sys:
            avail_sys = list(sub["system"].unique())

        n_sys = len(avail_sys)
        y_base = np.arange(len(LEVELS_WITH_MEAN))[::-1].astype(float)
        offsets = np.linspace(-0.22, 0.22, n_sys) if n_sys > 1 else np.array([0.0])

        for c_idx, ds in enumerate(DATASETS):
            ax = axes[r_idx, c_idx]
            ds_df = sub[sub["dataset"] == ds]
            ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)

            for s_idx, sysname in enumerate(avail_sys):
                sys_df = ds_df[ds_df["system"] == sysname].set_index("level").reindex(LEVELS_WITH_MEAN)
                diffs = sys_df["diff"].values
                lo = sys_df["lo"].values
                hi = sys_df["hi"].values
                y_pos = y_base + offsets[s_idx]
                color = SYSTEM_COLORS.get(sysname, "#2c3e50")

                xerr = np.vstack([diffs - lo, hi - diffs])
                err = ax.errorbar(
                    diffs,
                    y_pos,
                    xerr=xerr,
                    fmt="o",
                    color=color,
                    ecolor=color,
                    elinewidth=1.6,
                    capsize=3,
                    markersize=5.5,
                    label=SYSTEM_LABELS.get(sysname, sysname),
                    zorder=3,
                )
                if sysname not in legend_handles:
                    legend_handles[sysname] = err

            ax.set_yticks(y_base)
            ax.set_yticklabels(LEVELS_WITH_MEAN)
            ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
            ax.set_xlabel(f"$\\Delta$ AUROC vs {vs_target} (95% CI)")
            if r_idx == 0:
                ax.set_title(DATASET_LABELS.get(ds, ds.upper()))
            if c_idx == 0:
                ax.set_ylabel(backbone_name)

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            [SYSTEM_LABELS.get(k, k) for k in legend_handles.keys()],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=min(len(legend_handles), 4),
            frameon=False,
        )

    fig.suptitle(
        f"Paired Bootstrap 95% Confidence Intervals vs {vs_target} (1000 Resamples, MLS)",
        y=1.07,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, out_dir, stem, formats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures from fusion and bootstrap CSVs.")
    parser.add_argument(
        "--resnet",
        type=Path,
        default=Path("results/resnet50_all3/fusion_results_all3_per_seed_e100.csv"),
        help="Path to ResNet-50 per-seed CSV",
    )
    parser.add_argument(
        "--resnet-boot",
        type=Path,
        default=Path("results/resnet50_all3/bootstrap_all3_MLS_e100.csv"),
        help="Path to ResNet-50 bootstrap CSV",
    )
    parser.add_argument(
        "--dinov3",
        type=Path,
        default=Path("results/dinov3_all3/dinov3_fusion_results_last8_e30_s3.csv"),
        help="Path to DINOv3 per-seed CSV",
    )
    parser.add_argument(
        "--dinov3-boot",
        type=Path,
        default=Path("results/dinov3_all3/dinov3_bootstrap_MLS_last8_e30_s3.csv"),
        help="Path to DINOv3 bootstrap CSV",
    )
    parser.add_argument("--out", type=Path, default=Path("paper/figures"), help="Output directory")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], help="Output image formats")
    args = parser.parse_args()

    configure_style()

    jobs: List[Tuple[str, pd.DataFrame]] = []
    if args.resnet and args.resnet.is_file():
        jobs.append(("ResNet-50", pd.read_csv(args.resnet)))
    if args.dinov3 and args.dinov3.is_file():
        jobs.append(("DINOv3 ViT-L/16", pd.read_csv(args.dinov3)))

    if jobs:
        plot_auroc_comparison(jobs, args.out, args.formats)
        plot_plugin_heatmap(jobs, args.out, args.formats)
    else:
        print("No per-seed fusion CSVs found; skipping fig1 and fig2.")

    boot_jobs: List[Tuple[str, pd.DataFrame]] = []
    if args.resnet_boot and args.resnet_boot.is_file():
        boot_jobs.append(("ResNet-50", pd.read_csv(args.resnet_boot)))
    if args.dinov3_boot and args.dinov3_boot.is_file():
        boot_jobs.append(("DINOv3 ViT-L/16", pd.read_csv(args.dinov3_boot)))

    if boot_jobs:
        plot_bootstrap_forest(boot_jobs, args.out, args.formats, vs_target="CLIP", stem="fig3_bootstrap_forest")
        plot_bootstrap_forest(boot_jobs, args.out, args.formats, vs_target="none", stem="fig3b_bootstrap_vs_vision")
    else:
        print("No bootstrap CSVs found; skipping fig3.")


if __name__ == "__main__":
    main()
