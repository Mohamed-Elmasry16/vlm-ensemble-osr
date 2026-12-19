# Notebooks Execution Order

1. **`01_vlm_ensemble_extraction.ipynb`** *(from `VLM_models_clean_(3).ipynb`)*
   - Downloads/verifies CUB-200-2011, Stanford Cars, and FGVC-Aircraft.
   - Generates official SSB splits (`*_splits_seed42.json`) with 20% known-class validation set `V`.
   - Extracts frozen embeddings (`img_val`, `img_test`, `txt_orig`) for CLIP ViT-L/14 (DataComp-1B), SigLIP SO400M, and EVA02-L/14.
   - Evaluates individual VLMs vs Virtual VLM-2 / VLM-3 and exports `final_vlm_config.json`.

2. **`02_resnet50_fusion_all3_ssb.ipynb`**
   - Trains ImageNet-pretrained ResNet-50 (448px, 100 epochs, 3 seeds) on the exact VLM `Fit` splits across all 3 SSB datasets.
   - Computes all 7 vision OSR scores (`MSP`, `MLS`, `Energy`, `KNN`, `Mahalanobis`, `RMDS`, `ViM`) on both `V` and `Test`.
   - Runs reliability-weighted CMC-rw fusion with single VLMs and Virtual VLM ensembles + 1000-resample paired bootstrap.

3. **`03_dinov3_fusion_all3_ssb.ipynb`**
   - Fine-tunes DINOv3 ViT-L/16 (`last8`, 448px, 30 epochs, 3 seeds) on the exact same splits across all 3 SSB datasets.
   - Runs identical 7-detector fusion evaluation and 1000-resample paired bootstrap.

## Archive (`notebooks/archive/`)

The following notebooks are **legacy single-dataset (CUB-200-2011) vision-only baselines** kept for reference and are **not used for the final multi-dataset fusion**:
- `archive/Vision_Resnet.ipynb`: Earlier CUB-only ResNet-50 vision-branch baseline.
- `archive/dinov3_vit_l_16_seed42_colab_updated.ipynb`: Earlier CUB-only DINOv3 ViT-L/16 vision-branch baseline.
