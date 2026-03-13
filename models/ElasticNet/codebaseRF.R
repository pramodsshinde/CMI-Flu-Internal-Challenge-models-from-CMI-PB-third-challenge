# Random Forest per-target, selecting hyperparameters by Spearman CV
# Uses ranger (fast RF). Trains separate model for each target.

run_rf_spearman_targets <- function(X_train,
                                    target_data,
                                    target_list = NULL,
                                    id_col = "participant_id",
                                    nfold = 5,
                                    seed = 1,
                                    # hyperparameter grid (set NULL to use defaults below)
                                    grid = NULL,
                                    importance = "impurity",
                                    num_trees = 1000) {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(purrr)
    library(tidyr)
    library(ranger)
  })
  
  dat <- X_train %>% inner_join(target_data, by = id_col)
  
  all_targets <- setdiff(colnames(target_data), id_col)
  if (is.null(target_list)) target_list <- all_targets
  
  feature_cols <- setdiff(colnames(X_train), id_col)
  numeric_feature_cols <- feature_cols[sapply(dat[, feature_cols, drop = FALSE], is.numeric)]
  if (length(numeric_feature_cols) == 0) stop("No numeric feature columns found in X_train.")
  
  # Feature matrix (clean)
  X_all <- as.matrix(dat[, numeric_feature_cols, drop = FALSE])
  
  # Drop zero-variance columns
  col_sd <- apply(X_all, 2, sd, na.rm = TRUE)
  keep <- which(is.finite(col_sd) & col_sd > 0)
  X_all <- X_all[, keep, drop = FALSE]
  kept_features <- colnames(X_all)
  
  # Hard checks
  if (any(!is.finite(X_all))) {
    bad <- which(!is.finite(X_all), arr.ind = TRUE)
    stop("Found non-finite values in X (NA/Inf/NaN). Example at row ",
         bad[1,1], ", col ", bad[1,2], " (", kept_features[bad[1,2]], ").")
  }
  
  spearman_cor <- function(y_true, y_pred) {
    if (length(unique(y_true)) < 2 || length(unique(y_pred)) < 2) return(NA_real_)
    suppressWarnings(cor(y_true, y_pred, method = "spearman", use = "pairwise.complete.obs"))
  }
  
  # Default grid: small but sensible
  if (is.null(grid)) {
    p <- ncol(X_all)
    grid <- tidyr::expand_grid(
      mtry = unique(pmax(1L, round(c(sqrt(p), p/3, p/2)))),
      min_node_size = c(1L, 3L, 5L),
      max_depth = c(0L, 3L, 5L, 8L) # 0 = unlimited in ranger
    )
  }
  
  fit_one <- function(target_name) {
    
    y_all <- dat[[target_name]]
    ok <- !is.na(y_all)
    
    X <- X_all[ok, , drop = FALSE]
    y <- y_all[ok]
    ids <- dat[[id_col]][ok]
    
    n <- length(y)
    if (n < nfold * 3) {
      return(list(
        target = target_name,
        model = NULL,
        best_params = NULL,
        cv_best_spearman = NA_real_,
        train_spearman = NA_real_,
        preds = tibble(!!id_col := ids, target = target_name, truth = y, pred = NA_real_)
      ))
    }
    
    set.seed(seed)
    foldid <- sample(rep(seq_len(nfold), length.out = n))
    
    # Pre-convert to data.frame for ranger; y must be included
    X_df <- as.data.frame(X)
    
    # CV over grid
    grid_scores <- purrr::pmap_dfr(grid, function(mtry, min_node_size, max_depth) {
      
      fold_scores <- numeric(nfold)
      
      for (k in seq_len(nfold)) {
        tr_idx <- which(foldid != k)
        te_idx <- which(foldid == k)
        
        train_df <- X_df[tr_idx, , drop = FALSE]
        train_df$y <- y[tr_idx]
        test_df <- X_df[te_idx, , drop = FALSE]
        
        rf_k <- ranger::ranger(
          dependent.variable.name = "y",
          data = train_df,
          num.trees = num_trees,
          mtry = mtry,
          min.node.size = min_node_size,
          max.depth = if (max_depth == 0L) NULL else max_depth,
          importance = "none",
          seed = seed,
          respect.unordered.factors = "order",
          write.forest = TRUE
        )
        
        pred <- predict(rf_k, data = test_df)$predictions
        fold_scores[k] <- spearman_cor(y[te_idx], pred)
      }
      
      tibble(
        mtry = as.integer(mtry),
        min_node_size = as.integer(min_node_size),
        max_depth = as.integer(max_depth),
        cv_spearman = mean(fold_scores, na.rm = TRUE)
      )
    })
    
    best_row <- grid_scores %>% slice_max(cv_spearman, n = 1, with_ties = FALSE)
    
    # Fit final model with best params on all data
    full_df <- X_df
    full_df$y <- y
    
    final_model <- ranger::ranger(
      dependent.variable.name = "y",
      data = full_df,
      num.trees = num_trees,
      mtry = best_row$mtry[[1]],
      min.node.size = best_row$min_node_size[[1]],
      max.depth = if (best_row$max_depth[[1]] == 0L) NULL else best_row$max_depth[[1]],
      importance = importance,
      seed = seed,
      respect.unordered.factors = "order",
      write.forest = TRUE
    )
    
    pred_train <- predict(final_model, data = X_df)$predictions
    
    preds <- tibble(
      !!id_col := ids,
      target = target_name,
      truth = y,
      pred = pred_train
    )
    
    list(
      target = target_name,
      model = final_model,
      best_params = best_row %>% select(mtry, min_node_size, max_depth),
      cv_best_spearman = best_row$cv_spearman[[1]],
      train_spearman = spearman_cor(y, pred_train),
      preds = preds,
      grid_scores = grid_scores
    )
  }
  
  fit_list <- set_names(target_list) %>% purrr::map(fit_one)
  
  metrics <- purrr::map_dfr(fit_list, \(x) tibble(
    target = x$target,
    best_mtry = if (is.null(x$best_params)) NA_integer_ else x$best_params$mtry[[1]],
    best_min_node_size = if (is.null(x$best_params)) NA_integer_ else x$best_params$min_node_size[[1]],
    best_max_depth = if (is.null(x$best_params)) NA_integer_ else x$best_params$max_depth[[1]],
    cv_best_spearman = x$cv_best_spearman,
    train_spearman = x$train_spearman
  ))
  
  preds_long <- purrr::map_dfr(fit_list, "preds")
  
  list(
    models = purrr::map(fit_list, "model"),
    best_params = purrr::map(fit_list, "best_params"),
    metrics = metrics,
    preds_long = preds_long,
    feature_cols = kept_features,
    grid_scores = purrr::map(fit_list, "grid_scores"),
    num_trees = num_trees
  )
}


predict_rf_targets <- function(rf_result, X_new, id_col = "participant_id") {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(purrr)
    library(tidyr)
  })
  
  feature_cols <- rf_result$feature_cols
  missing_cols <- setdiff(feature_cols, colnames(X_new))
  if (length(missing_cols) > 0) {
    stop("X_new is missing these required feature columns: ", paste(missing_cols, collapse = ", "))
  }
  
  X <- as.matrix(X_new[, feature_cols, drop = FALSE])
  if (any(!is.finite(X))) stop("X_new has NA/Inf/NaN in feature columns.")
  
  X_df <- as.data.frame(X)
  
  preds_long <- purrr::map_dfr(names(rf_result$models), function(target_name) {
    model <- rf_result$models[[target_name]]
    if (is.null(model)) {
      return(tibble(!!id_col := X_new[[id_col]], target = target_name, pred = NA_real_))
    }
    p <- predict(model, data = X_df)$predictions
    tibble(!!id_col := X_new[[id_col]], target = target_name, pred = p)
  })
  
  preds_wide <- preds_long %>%
    tidyr::pivot_wider(names_from = target, values_from = pred)
  
  list(preds_long = preds_long, preds_wide = preds_wide)
}