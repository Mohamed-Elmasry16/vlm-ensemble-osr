<div align="center">

# Virtual VLM Ensembles for Open-Set Recognition

### Training-Free Reliability-Weighted Score Fusion (`CMC-rw+`)

[Python](https://www.python.org/) ·
[PyTorch](https://pytorch.org/) ·
[OpenCLIP](https://github.com/mlfoundations/open_clip) ·
[DINOv3](https://github.com/facebookresearch/dinov3) ·
[SSB Benchmark](https://github.com/sgvaze/SSB)

<p align="center">
  <em>Extending <strong>CMC-rw</strong> (Pattern Recognition Letters, 2027) from a single CLIP encoder to a parameter-free Virtual VLM Ensemble across 3 fine-grained benchmarks, 2 vision backbones, 7 OSR detectors, and 3 seeds.</em>
</p>

[Highlights](#key-highlights) • [Architecture](#method--pipeline) • [Results](#main-results-3-seeds) • [Quickstart](#quickstart) • [Structure](#repository-structure) • [Citation](#reference)

</div>

---

## Key Highlights

| Metric | Result | Context |
| :--- | :---: | :--- |
| **DINOv3 SSB Mean AUROC** | **`91.82%`** | Beats Paper CLIP baseline (`91.29%`) & MLS (`89.46%`) with **zero tuning** (`V3-acc`) |
| **ResNet-50 SSB Mean AUROC** | **`87.33%`** | Beats Paper CLIP baseline (`86.70%`) & MLS (`82.58%`) — `V3-cv` reaches `87.35%` |
| **FGVC-Aircraft Gain vs. CLIP** | **`+2.19` / `+2.04`** | Statistically significant across all 3 splits on DINOv3 & ResNet-50 (1,000-resample bootstrap) |
| **Plug-in Consistency** | **`14 / 14`** | Outperforms single-CLIP CMC-rw on **all 7 vision detectors × both backbones** |
| **Free Parameters / Unknowns** | **`0`** | Strictly validation-only standardization and reliability weighting on known set $\mathcal{V}$ |

> [!TIP]
> **Main Takeaway:** Replacing single CLIP with the parameter-free **`V3-acc`** virtual ensemble delivers its largest gains where a single VLM is weak (**FGVC-Aircraft**: `w` rises from `0.634` → `0.719`, lifting Aircraft AUROC by **`+2.04` to `+2.19`** points over CLIP), while remaining 100% training-free and plug-in compatible with any vision OSR score.

---

## Method & Pipeline

```mermaid
flowchart LR
    X["Input Image x"] --> V["Fine-Tuned Vision Classifier h<br/>(ResNet-50 / DINOv3 ViT-L/16)"]
    X --> M1["Frozen CLIP ViT-L/14<br/>(DataComp-1B)"]
    X --> M2["Frozen SigLIP SO400M<br/>(WebLI)"]
    X --> M3["Frozen EVA02-L/14<br/>(Merged-2B)"]

    V -->|"s_v(x), y_hat(x)"| ZV["Val-Only z-score<br/>z_V(s_v)"]
    M1 -->|"z_V(sim_1)"| ENS["Virtual VLM Ensemble<br/>S_virt = sum(alpha_m * z_V(sim_m))"]
    M2 -->|"z_V(sim_2)"| ENS
    M3 -->|"z_V(sim_3)"| ENS

    V -->|"predicted class y_hat(x)"| SL["Language Score<br/>s_l(x) = S_virt(x, y_hat)"]
    ENS --> SL
    SL --> ZL["Val-Only z-score<br/>w * z_V(s_l)"]

    ZV --> FUSE["CMC-rw+ Open-Set Score<br/>S(x) = z_V(s_v) + w * z_V(s_l)"]
    ZL --> FUSE
```

We align $M$ frozen VLM similarity matrices using statistics measured **exclusively on the held-out known validation set $\mathcal{V}$**, combine them via validation-accuracy weights $\alpha_m$, and plug the resulting virtual similarity $s_\ell(x) = S_{\text{virt}}(x, \hat{y}(x))$ and its reliability $w = \text{Acc}_{\mathcal{V}}(S_{\text{virt}})$ into CMC-rw:

$$
S_{\text{virt}}(x, k) = \sum_{m=1}^{M} \alpha_m \, z_{\mathcal{V}}\!\left(\langle f_m(x), t_{m,k} \rangle\right), \qquad
\alpha_m = \frac{\text{Acc}_{\mathcal{V}}(m)}{\sum_{j=1}^{M} \text{Acc}_{\mathcal{V}}(j)}
$$

$$
S(x) = z_{\mathcal{V}}\!\left(s_v(x)\right) + w \, z_{\mathcal{V}}\!\left(s_{\ell}(x)\right)
$$

---

## Main Results (3 Seeds)

All evaluations use identical SSB splits (`*_splits_seed42.json`) with verified bit-exact image alignment (`min cosine = 1.0000` on `val` and `test` across CUB, Cars, and Aircraft).

### Cross-Backbone Summary (MLS Vision Score, Mean of 3 Seeds)

| Method | Tuning | ResNet-50 AUROC / OSCR | DINOv3 AUROC / OSCR | Aircraft Mean vs. CLIP (R50 / DINOv3) |
| :--- | :---: | :---: | :---: | :---: |
| Vision only (`MLS`) | — | 82.58 / 74.97 | 89.46 / 87.40 | — |
| **CLIP (Paper CMC-rw)** | None | 86.70 / 79.38 | 91.29 / 89.11 | Baseline |
| Virtual VLM-2 (`V2-acc`) | None | 87.33 / 79.97 | 91.69 / 89.42 | `+2.08` / `+2.00` |
| **Virtual VLM-3 (`V3-acc`)** | **None** | **87.33 / 79.99** | **91.82 / 89.58** | **`+2.04` / `+2.19`** |
| Virtual VLM-3 (`V3-cv`) | Val CV | **87.35 / 80.01** | 91.80 / 89.56 | `+1.95` / `+2.06` |

<details>
<summary><b>📊 Full Table 1 — ResNet-50 (ImageNet, 448px, 100 ep, 3 seeds)</b></summary>
<br>

| System | CUB (E / M / H) | Cars (E / M / H) | Aircraft (E / M / H) | SSB Mean AUROC | SSB Mean OSCR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vision only (`MLS`) | 88.03 / 82.59 / 75.79 | 89.55 / 81.47 / 83.35 | 89.07 / 82.27 / 71.08 | 82.58 | 74.97 |
| **CLIP (Paper CMC-rw)** | 94.00 / 89.39 / 81.51 | 94.09 / **87.21 / 84.75** | 92.95 / 83.97 / 72.45 | 86.70 | 79.38 |
| SigLIP (single) | 94.11 / 88.28 / 80.27 | 93.88 / 85.38 / 83.34 | **95.04 / 88.37** / 72.40 | 86.79 | 79.43 |
| EVA02 (single) | 93.00 / 86.92 / 79.57 | 93.84 / 86.50 / 84.44 | 90.40 / 82.28 / **75.97** | 85.88 | 78.66 |
| Virtual VLM-2 (`V2-acc`) | **94.38** / 89.39 / 81.61 | 94.16 / 86.72 / 84.14 | 94.89 / 87.83 / 72.86 | 87.33 | 79.97 |
| **Virtual VLM-3 (`V3-acc`)** | 94.24 / 89.19 / 81.64 | 94.19 / 86.91 / 84.34 | 94.04 / 86.63 / 74.82 | 87.33 | 79.99 |
| Virtual VLM-3 (`V3-cv`) | 94.33 / **89.45 / 81.78** | **94.19** / 86.88 / 84.28 | 94.23 / 86.79 / 74.20 | **87.35** | **80.01** |

</details>

<details>
<summary><b>📊 Full Table 1 — DINOv3 ViT-L/16 (last8, 448px, 30 ep, 3 seeds)</b></summary>
<br>

| System | CUB (E / M / H) | Cars (E / M / H) | Aircraft (E / M / H) | SSB Mean AUROC | SSB Mean OSCR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vision only (`MLS`) | 95.90 / 92.32 / 85.24 | 96.17 / 87.86 / 90.32 | 94.47 / 87.20 / 75.68 | 89.46 | 87.40 |
| **CLIP (Paper CMC-rw)** | 97.82 / **94.90** / 88.74 | 97.99 / **92.29 / 90.53** | 95.39 / 87.45 / 76.48 | 91.29 | 89.11 |
| SigLIP (single) | 97.80 / 93.85 / 87.83 | 97.72 / 87.99 / 88.23 | **98.07 / 92.07** / 74.85 | 90.93 | 88.67 |
| EVA02 (single) | 96.81 / 93.28 / 87.16 | 97.68 / 91.27 / 89.72 | 93.36 / 85.75 / **80.72** | 90.64 | 88.52 |
| Virtual VLM-2 (`V2-acc`) | **98.00** / 94.77 / 88.91 | 98.08 / 91.03 / 89.07 | 97.82 / 91.67 / 75.82 | 91.69 | 89.42 |
| **Virtual VLM-3 (`V3-acc`)** | 97.84 / 94.65 / 88.95 | 98.09 / 91.76 / 89.25 | 96.91 / 90.34 / 78.62 | **91.82** | **89.58** |
| Virtual VLM-3 (`V3-cv`) | 97.95 / 94.86 / **89.07** | **98.11** / 91.56 / 89.20 | 97.09 / 90.55 / 77.84 | 91.80 | 89.56 |

</details>

<details>
<summary><b>🔌 Table 2 — Plug-in Gains Across All 7 Vision Detectors (14/14 Improved over CLIP)</b></summary>
<br>

Mean AUROC $\Delta$ (points over vision-only) across all 9 SSB splits:

| Vision Detector | R50 + CLIP | R50 + `V2-acc` | R50 + `V3-acc` | DINOv3 + CLIP | DINOv3 + `V2-acc` | DINOv3 + `V3-acc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MSP** | +4.08 | **+4.69** | +4.68 | +1.57 | +2.06 | **+2.16** |
| **MLS** | +4.12 | **+4.76** | **+4.76** | +1.82 | +2.22 | **+2.36** |
| **Energy** | +4.76 | **+5.47** | +5.46 | +1.84 | +2.22 | **+2.34** |
| **KNN** | +16.50 | **+18.13** | +18.09 | +4.98 | **+6.39** | +6.21 |
| **Mahalanobis** | +18.60 | **+20.49** | +20.42 | +3.60 | **+4.83** | +4.75 |
| **RMDS** | +6.06 | **+7.20** | +7.15 | +3.11 | +3.82 | **+4.06** |
| **ViM** | +13.35 | **+14.76** | +14.74 | +4.20 | **+5.37** | +5.27 |

</details>

<details>
<summary><b>📈 VLM Validation Reliability (w) & Paired Bootstrap 95% CIs</b></summary>
<br>

**Zero-Shot Validation Reliability $w$ on $\mathcal{V}$:**

| System | CUB ($K=100$) | Stanford Cars ($K=98$) | FGVC-Aircraft ($K=50$) |
| :--- | :---: | :---: | :---: |
| CLIP ViT-L/14 | 0.9481 | 0.9709 | 0.6338 |
| SigLIP SO400M | 0.9012 | 0.9524 | 0.6323 |
| EVA02-L/14 | 0.8224 | 0.9564 | 0.5077 |
| **Virtual VLM-2 (`V2-acc`)** | 0.9581 | 0.9868 | 0.7169 |
| **Virtual VLM-3 (`V3-acc`)** | 0.9548 | 0.9855 | 0.7185 |
| Virtual VLM-3 (`V3-cv`) | **0.9598** | **0.9881** | **0.7200** |

**Paired Bootstrap (1,000 resamples, MLS — CI excluding 0 is statistically significant):**

| Comparison vs. `CLIP` | Dataset | ResNet-50 Mean [95% CI] | DINOv3 Mean [95% CI] |
| :--- | :--- | :---: | :---: |
| **`V3-acc` vs `CLIP`** | **FGVC-Aircraft** | **+2.04 [+1.66, +2.41]** (Hard +2.37) | **+2.19 [+1.77, +2.63]** (Hard +2.15) |
| **`V2-acc` vs `CLIP`** | **FGVC-Aircraft** | **+2.08 [+1.68, +2.45]** (Med +3.87) | **+2.00 [+1.55, +2.45]** (Med +4.24) |
| **`V3-cv` vs `CLIP`** | **CUB-200-2011** | **+0.22 [+0.10, +0.36]** (Hard +0.27) | **+0.13 [+0.03, +0.23]** (Hard +0.32) |
| `V3-acc` vs `CLIP` | Stanford Cars | -0.20 [-0.37, -0.01] (Easy +0.10) | -0.56 [-0.82, -0.30] (Easy +0.11) |

</details>

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate camera-ready LaTeX & CSV tables from exported results
python scripts/build_paper_tables.py \
    --resnet results/resnet50_all3/fusion_results_all3_per_seed_e100.csv \
    --dinov3 results/dinov3_all3/dinov3_fusion_results_last8_e30_s3.csv \
    --out paper/tables

# 3. Generate publication figures
python scripts/plot_paper_figures.py
```

---

## Repository Structure

```text
virtual-vlm-osr/
├── notebooks/
│   ├── 01_vlm_ensemble_extraction.ipynb         # Frozen VLM embeddings & SSB splits
│   ├── 02_resnet50_fusion_all3_ssb.ipynb        # ResNet-50 (3 seeds x 3 datasets) + Fusion + Bootstrap
│   ├── 03_dinov3_fusion_all3_ssb.ipynb          # DINOv3 ViT-L/16 (3 seeds x 3 datasets) + Fusion + Bootstrap
│   ├── archive/                                 # Legacy CUB-only single-dataset vision baselines
│   └── README.md
├── scripts/
│   ├── build_paper_tables.py                    # Auto-generates CSV & LaTeX tables
│   └── plot_paper_figures.py                    # Auto-generates bar, heatmap & bootstrap CI plots
├── configs/splits/                              # *_splits_seed42.json & final_vlm_config.json
├── results/                                     # Exported CSV/JSON metrics (vlm, resnet50, dinov3)
└── paper/                                       # Generated LaTeX tables & manuscript figures
```

> [!NOTE]
> **Reproducibility Notes:** ResNet-50 uses torchvision `IMAGENET1K_V2` weights (448px, 100 epochs, SGD + cosine schedule, label smoothing 0.1). DINOv3 ViT-L/16 fine-tunes the last 8 blocks (`last8`, 448px, 30 epochs, AdamW, `bfloat16`) via the ungated mirror `LibreYOLO/LibreDINOv3vitl16` (identical LVD-1689M weights).

---

## Reference

Built on top of **CMC-rw**:

```bibtex
@article{bui2027cmcrw,
  title={When does language evidence help open-set recognition? A reliability-weighted plug-in for vision detectors},
  author={Bui, Anh Tuan and Nguyen, Huu Dat},
  journal={Pattern Recognition Letters},
  volume={211},
  pages={216--221},
  year={2027},
  doi={10.1016/j.patrec.2026.11.009}
}
```
