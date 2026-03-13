run_enet_spearman_targets <- function(X_train,
                                      target_data,
                                      target_list = NULL,
                                      id_col = "participant_id",
                                      alpha = 1,
                                      nfold = 5,
                                      seed = 1,
                                      standardize = TRUE) {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(purrr)
    library(tidyr)
    library(glmnet)
  })
  
  dat <- X_train %>% inner_join(target_data, by = id_col)
  
  all_targets <- setdiff(colnames(target_data), id_col)
  if (is.null(target_list)) target_list <- all_targets
  
  feature_cols <- setdiff(colnames(X_train), id_col)
  numeric_feature_cols <- feature_cols[sapply(dat[, feature_cols, drop = FALSE], is.numeric)]
  if (length(numeric_feature_cols) == 0) stop("No numeric feature columns found in X_train.")
  
  # Build feature matrix once (and clean it)
  X_all <- as.matrix(dat[, numeric_feature_cols, drop = FALSE])
  
  # Drop zero-variance columns (glmnet can choke / waste time otherwise)
  col_sd <- apply(X_all, 2, sd, na.rm = TRUE)
  keep <- which(is.finite(col_sd) & col_sd > 0)
  X_all <- X_all[, keep, drop = FALSE]
  kept_features <- colnames(X_all)
  
  # Hard checks for NA/Inf/NaN
  if (any(!is.finite(X_all))) {
    bad <- which(!is.finite(X_all), arr.ind = TRUE)
    stop("Found non-finite values in X (NA/Inf/NaN). Example at row ",
         bad[1,1], ", col ", bad[1,2], " (", kept_features[bad[1,2]], ").")
  }
  
  spearman_cor <- function(y_true, y_pred) {
    if (length(unique(y_true)) < 2 || length(unique(y_pred)) < 2) return(NA_real_)
    suppressWarnings(cor(y_true, y_pred, method = "spearman", use = "pairwise.complete.obs"))
  }
  
  fit_one <- function(target_name) {
    
    y_all <- dat[[target_name]]
    ok <- !is.na(y_all)
    
    X <- X_all[ok, , drop = FALSE]
    y <- y_all[ok]
    
    n <- length(y)
    if (n < nfold * 3) {
      return(list(
        target = target_name,
        model = NULL,
        lambda_star = NA_real_,
        cv_best_spearman = NA_real_,
        train_spearman = NA_real_,
        preds = tibble(!!id_col := dat[[id_col]][ok], target = target_name, truth = y, pred = NA_real_)
      ))
    }
    
    set.seed(seed)
    foldid <- sample(rep(seq_len(nfold), length.out = n))
    
    # Fit once to get lambda grid
    base_fit <- glmnet::glmnet(X, y, alpha = alpha, standardize = standardize)
    lambda_grid <- base_fit$lambda
    L <- length(lambda_grid)
    
    fold_spearman <- matrix(NA_real_, nrow = nfold, ncol = L)
    
    for (k in seq_len(nfold)) {
      tr_idx <- which(foldid != k)
      te_idx <- which(foldid == k)
      
      fit_k <- glmnet::glmnet(
        x = X[tr_idx, , drop = FALSE],
        y = y[tr_idx],
        alpha = alpha,
        lambda = lambda_grid,
        standardize = standardize
      )
      
      # IMPORTANT: deterministic glmnet prediction
      pred_mat <- glmnet::predict.glmnet(
        fit_k,
        newx = X[te_idx, , drop = FALSE],
        s = lambda_grid
      )
      
      for (j in seq_len(L)) {
        fold_spearman[k, j] <- spearman_cor(y[te_idx], pred_mat[, j])
      }
    }
    
    mean_spear <- colMeans(fold_spearman, na.rm = TRUE)
    best_j <- which.max(mean_spear)
    lambda_star <- lambda_grid[best_j]
    cv_best <- mean_spear[best_j]
    
    # Final fit on all data
    model <- glmnet::glmnet(X, y, alpha = alpha, lambda = lambda_grid, standardize = standardize)
    
    pred_train <- as.numeric(glmnet::predict.glmnet(model, newx = X, s = lambda_star))
    
    preds <- tibble(
      !!id_col := dat[[id_col]][ok],
      target = target_name,
      truth = y,
      pred = pred_train
    )
    
    list(
      target = target_name,
      model = model,
      lambda_star = lambda_star,
      cv_best_spearman = cv_best,
      train_spearman = spearman_cor(y, pred_train),
      preds = preds
    )
  }
  
  fit_list <- set_names(target_list) %>% purrr::map(fit_one)
  
  metrics <- purrr::map_dfr(fit_list, \(x) tibble(
    target = x$target,
    best_lambda = x$lambda_star,
    cv_best_spearman = x$cv_best_spearman,
    train_spearman = x$train_spearman
  ))
  
  preds_long <- purrr::map_dfr(fit_list, "preds")
  
  list(
    models = purrr::map(fit_list, "model"),
    lambdas = purrr::map_dbl(fit_list, "lambda_star"),
    metrics = metrics,
    preds_long = preds_long,
    feature_cols = kept_features,
    alpha = alpha,
    standardize = standardize
  )
}


predict_enet_targets <- function(enet_result, X_new, id_col = "participant_id") {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(purrr)
    library(tidyr)
    library(glmnet)
  })
  
  feature_cols <- enet_result$feature_cols
  missing_cols <- setdiff(feature_cols, colnames(X_new))
  if (length(missing_cols) > 0) {
    stop("X_new is missing these required feature columns: ", paste(missing_cols, collapse = ", "))
  }
  
  X <- as.matrix(X_new[, feature_cols, drop = FALSE])
  
  preds_long <- purrr::map_dfr(names(enet_result$models), function(target_name) {
    model <- enet_result$models[[target_name]]
    lam <- enet_result$lambdas[[target_name]]
    
    p <- as.numeric(glmnet::predict.glmnet(model, newx = X, s = lam))
    
    tibble(!!id_col := X_new[[id_col]], target = target_name, pred = p)
  })
  
  preds_wide <- preds_long %>%
    tidyr::pivot_wider(names_from = target, values_from = pred)
  
  list(preds_long = preds_long, preds_wide = preds_wide)
}