# CMI-Flu-Internal-Challenge-models-from-CMI-PB-third-challenge

# Models

This folder contains a set of **R / RMarkdown notebooks** and helper scripts used to build baseline and multi-omics models for the **CMI Flu Internal Challenge**.

Most notebooks follow the same high-level pattern:

1. **Load training data** (primarily the 2019 UGA cohort) and **challenge data** (baseline values).
2. Build **baseline features** from:
   - HAI titers (often log2-transformed and summarized with a median across strains)
   - Transcriptomics TPM counts (e.g., TNFRSF17 and the CHI4 gene signature)
   - Optional latent factors / components (PCA, MOFA, MCIA)
3. Train a model to predict challenge targets.
4. Write prediction tables (typically `*.tsv` or `*.csv`).

> Notes
> - Many notebooks contain **hard-coded absolute paths** (e.g. `/home/pshinde/...`). You will likely need to change these to run locally.
> - Rendered `*.nb.html` files are notebook outputs and are not required to understand or rerun the models.

---

## Baseline-only models (no learning)

### `baseline_only/baseline_model.Rmd`
A **naive baseline** that uses **Day 0 / baseline values directly** to generate submissions.

- **Inputs** (challenge data):
  - `challenge_transcriptomics.tsv` (TPM counts)
  - `challenge_hai.tsv` (HAI titers)
- **What it predicts / outputs**:
  - **Task 2.1**: TNFRSF17 baseline TPM (`ENSG00000048462.TNFRSF17.protein_coding`) used as prediction.
  - **Task 2.6**: CHI4 signature = geometric mean over 9 genes using `exp(mean(log(tpm+1)))`.
  - **Task 3.4**: geometric mean of HAI titers (3 vaccine strains) using `exp(mean(log(value+1)))`.
  - **Task 3.5**: geometric mean of HAI titers (all 17 strains) using `exp(mean(log(value+1)))`.
  - Joins these into a submission-like table keyed by `participant_id`.

### `baseline_only/baseline_log2_model.Rmd`
Same idea as `baseline_model.Rmd`, but computes geometric means in **log2 space**:

- Uses `2 ^ mean(log2(x + 1))` for CHI4 and HAI summaries.

Related outputs in `baseline_only/`:
- `baseline_only_model_submission.csv`
- `baseline_log2_model_submission.csv`
- `baseline_log2_all_model_submission.csv`

---

## PCA-based models (transcriptomics PCA + LASSO)

### `PCA_model_Phase1/PCAbased_model.Rmd`
Builds PCA features from **baseline (Day 0) transcriptomics**, then trains **LASSO (glmnet)** models (LOOCV) to predict multiple outcomes.

- **Training data (UGA2019)**:
  - `PCA_model_Phase1/train_transcriptomics_UGA_long_UGA2019.tsv` (long TPM)
  - `PCA_model_Phase1/train_hai_UGA_anal_UGA2019.tsv` (HAI wide-ish)
- **Challenge data**:
  - `challenge_transcriptomics.tsv`, `challenge_hai.tsv`
- **Feature engineering**:
  - Selects **top variable genes** (top 1000 by variance) and runs PCA (`prcomp`).
  - Keeps PCs (commonly `PC1..PC12`).
  - Adds baseline summary features:
    - `HAI_target` = median of log2(titers+1) across all strains.
    - `TNFRSF17` baseline expression.
    - `chi4_geo_mean` baseline CHI4 signature (9-gene geo mean).
- **Targets (training labels)**:
  - `TNFRSF17_d7`
  - `chi4_geo_mean_d7`
  - `HAI_target_d28`
- **Outputs**:
  - A prediction table (in notebook; writing `pca_model_predictions.tsv` is present but commented in places).

### `PCA_model_Phase1/codebase.R`
Helper functions used by PCA/MCIA notebooks:

- `lasso_loocv_fit_plot(...)`: LASSO LOOCV training + Spearman evaluation; optionally returns a final CV fit.
- `enet_loocv_fit_plot(...)`: ElasticNet LOOCV helper.
- `rank_xgb_loocv_fit_plot(...)`: ranking XGBoost LOOCV helper.
- `extract_lasso_predictors(...)`: extracts non-zero coefficients at a chosen lambda.

### `PCA_model_Phase2/PCA_model_d7.Rmd`
A Phase 2 variant using **Day 7 transcriptomics** PCA to predict **Day 28 HAI target**.

- Trains with UGA2019 Day 7 transcriptomics (PCA) + baseline features.
- Predicts `HAI_target_d28`.
- Writes are present but may be commented; produced predictions include `PCA_model_Phase2/pca_model_d7_predictions.tsv`.

### `PCA_model_Phase2/PCA_model_d7_coeficientScaled.Rmd`
Similar to `PCA_model_d7.Rmd` but **z-scales PCs and weights them** by explained variance before modeling.

Outputs in `PCA_model_Phase2/`:
- `pca_model_d7_predictions.tsv`
- `pca_model_d7_scaled_predictions.tsv`
- `pca_model_d7_scaled_predictions_PCAOnly.tsv`

---

## MOFA model (multi-omics latent factors + XGBoost)

### `MOFA_model/1_data_prep_MOFA_model.Rmd`
Prepares matched **multi-omics** training and challenge matrices and saves them as `MultiAssayExperiment` objects.

- **Training view(s)**:
  - `seq`: baseline transcriptomics (common genes across train+challenge, forced inclusion of `ENSG00000048462`)
  - `hai`: baseline HAI summaries (log2 + median summaries)
- **Challenge view(s)**: constructed to match the training view features.
- **Outputs**:
  - `MOFA_model/data/mae_training.rds`
  - `MOFA_model/data/mae_challenge.rds`
  - `MOFA_model/data/uga2019_target_data.tsv` containing at least:
    - `TNFRSF17_D7`
    - `HAI_target_D28`

### `MOFA_model/2_Run_mofa_predictions.Rmd`
Trains MOFA models (via MOFA2) and then uses the learned **MOFA factors + baseline summary features** to train an **XGBoost regressor** per target.

- **Steps**:
  1. Train MOFA on `mae_training` and `mae_challenge` (`run_integrated_mofa`).
  2. Create feature table `X_train` from:
     - MOFA factors (`get_factors(MOFA_train)`)
     - Baseline `TNFRSF17_D0`
     - Baseline `HAI_target_D0` (median across strains)
  3. Fit models using `run_xgb_spearman_targets(...)` for targets:
     - `TNFRSF17_D7`
     - `HAI_target_D28`
  4. Predict on challenge features and optionally write:
     - `MOFA_model/data/mofa_challenge_predictions.tsv` (write line present but may be commented)

### `MOFA_model/codebaseMOFA.R`
Core utilities for MOFA workflow:

- `clean_block_knn(...)`: converts to numeric, sets non-finite to NA, KNN-imputes, and adds jitter to zero-variance columns.
- `run_integrated_mofa(...)`: runs MOFA2 with basilisk (`run_mofa(..., use_basilisk=TRUE)`).
- `run_xgb_spearman_targets(...)` / `predict_xgb_targets(...)`: XGBoost per-target regression with Spearman-based CV selection.

Artifacts under `MOFA_model/data/` include trained objects (`MOFA_train_trained.rds`, `MOFA_challenge_trained.rds`) and saved MAEs.

---

## MCIA model (multi-omics component analysis + LASSO)

### `MCIA_model/MCIA_model.Rmd`
Uses **MCIA** (Multiple Co-Inertia Analysis) via `nipalsMCIA` to compute **global scores** from multi-omics baseline data, then fits **LASSO** models.

- **Feature generation**:
  - Starts with baseline transcriptomics (top variable genes) and baseline HAI.
  - Builds a `MultiAssayExperiment` and runs `nipals_multiblock(...)` to get global scores (`X1..X10`).
  - Assembles baseline predictors by joining global scores with baseline `TNFRSF17`, CHI4 signature, and baseline HAI summaries.
- **Modeling**:
  - Fits `glmnet` LASSO models (LOOCV) to predict:
    - `TNFRSF17_d7`
    - `chi4_geo_mean_d7`
    - `HAI_target_d28`
- **Challenge inference**:
  - Uses `predict_gs(...)` to project challenge data into the training MCIA space.
  - Applies the trained LASSO models to generate predictions.
- **Output**:
  - `MCIA_model/mcia_model_predictions.tsv`

---

## Elastic Net and Random Forest baselines (using saved MAE objects)

These notebooks reuse the MAE objects produced in `MOFA_model/1_data_prep_MOFA_model.Rmd`.

### `ElasticNet/ElasticNetModel.Rmd`
Trains **Elastic Net** models (glmnet) to predict targets from baseline transcriptomics + baseline HAI.

- Sources `ElasticNet/codebase.R`.
- Loads:
  - `MOFA_model/data/mae_training.rds`
  - `MOFA_model/data/mae_challenge.rds`
  - `MOFA_model/data/uga2019_target_data.tsv`
- Builds feature matrix from:
  - baseline `TNFRSF17_D0`
  - baseline HAI features
- Fits `run_enet_spearman_targets(...)` for:
  - `TNFRSF17_D7`
  - `HAI_target_D28`
- Writes:
  - `ElasticNet/data/elasticNET_challenge_predictions.tsv`

### `ElasticNet/codebase.R`
Implements Elastic Net training and prediction:

- `run_enet_spearman_targets(...)`: manual CV over glmnet lambda grid with Spearman selection.
- `predict_enet_targets(...)`: apply fitted models to new data.

### `ElasticNet/RF_Model.Rmd`
Trains a **Random Forest** model per target using `ranger`.

- Sources `ElasticNet/codebaseRF.R`.
- Similar training inputs/feature construction to `ElasticNetModel.Rmd`.

### `ElasticNet/codebaseRF.R`
Implements RF training and prediction:

- `run_rf_spearman_targets(...)`: Spearman-CV grid search over RF hyperparameters.
- `predict_rf_targets(...)`: generate predictions from trained per-target RFs.

---

## Data preparation notebooks (not models, but prerequisites)

### `Extract_data.Rmd`
Downloads and reshapes Kaggle-provided challenge/training data into analysis-friendly formats.

- Produces, for example:
  - `PCA_model_Phase1/train_hai_UGA_anal_UGA2019.tsv`
  - `PCA_model_Phase1/train_transcriptomics_UGA_long_UGA2019.tsv`
  - `PCA_model_Phase1/train_participants_short_2019_UGA2019.tsv`

### `extract_data_phase2.Rmd`
A shorter/simplified extraction notebook for phase 2.

### `codebase_basic.R`
Shared utilities (including a `pvca_run(...)` helper) and package setup used by extraction notebooks.

---

## Other files / artifacts

- `pc_genes_protein_coding.tsv`: list of protein-coding genes used to filter transcriptomics.
- `train_hai_UGA_anal.tsv`: training HAI file snapshot.
- `*.nb.html`: rendered notebook outputs.
- `*/data/*.rds`, `*/data/*.tsv`, `*_predictions.tsv`: model artifacts and predictions.