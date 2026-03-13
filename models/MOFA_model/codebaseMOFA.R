library(data.table)
library(MOFA2)
library(glmnet)
library(tidyverse)
library(MultiAssayExperiment)
library(SummarizedExperiment)

clean_block_knn <- function(x, k = 10, seed = 1, jitter_sd = 1e-8) {
  stopifnot(requireNamespace("impute", quietly = TRUE))
  
  orig_rows <- rownames(x)
  
  # Convert to numeric matrix while handling quoted strings
  x_num <- as.matrix(as.data.frame(lapply(as.data.frame(x), function(v) as.numeric(as.character(v)))))
  
  # Restore row names
  rownames(x_num) <- orig_rows
  
  # Convert non-finite to NA for KNN
  x_num[!is.finite(x_num)] <- NA_real_
  
  # KNN (Transpose to Features x Samples for the tool, then flip back)
  set.seed(seed)
  x_imp <- t(impute::impute.knn(t(x_num), k = k)$data)
  
  # Handle zero-variance
  sds <- apply(x_imp, 2, stats::sd, na.rm = TRUE)
  zero_var <- which(!is.finite(sds) | sds == 0)
  if (length(zero_var) > 0) {
    set.seed(seed)
    x_imp[, zero_var] <- x_imp[, zero_var, drop = FALSE] + 
      matrix(rnorm(nrow(x_imp) * length(zero_var), sd = jitter_sd), nrow = nrow(x_imp))
  }
  
  return(x_imp)
}


# Function to setup and run MOFA with Basilisk support
run_integrated_mofa <- function(mae_obj, num_factors = 10, seed = 42, conv_mode = "medium") {
  
  # 1. Initialize
  mofa_obj <- create_mofa(mae_obj)
  
  # 2. Set Options
  model_opts <- get_default_model_options(mofa_obj)
  model_opts$num_factors <- num_factors
  
  train_opts <- get_default_training_options(mofa_obj)
  train_opts$convergence_mode <- conv_mode
  train_opts$seed <- seed
  
  data_opts <- get_default_data_options(mofa_obj)
  data_opts$scale_views <- TRUE 
  
  # 3. Prepare
  mofa_prepared <- prepare_mofa(
    object = mofa_obj,
    data_options = data_opts,
    model_options = model_opts,
    training_options = train_opts
  )
  
  # 4. Run with Basilisk (isolates the Python environment)
  # This handles the Python mofapy2 connection automatically
  mofa_trained <- run_mofa(mofa_prepared, use_basilisk = TRUE)
  
  return(mofa_trained)
}


`%||%` <- function(x, y) if (!is.null(x)) x else y

run_xgb_spearman_targets <- function(X_train,
                                     target_data,
                                     target_list = NULL,
                                     id_col = "participant_id",
                                     nfold = 5,
                                     nrounds = 5000,
                                     early_stopping_rounds = 50,
                                     seed = 1,
                                     params = NULL) {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(purrr)
    library(tidyr)
    library(xgboost)
  })
  
  dat <- X_train %>% inner_join(target_data, by = id_col)
  
  all_targets <- setdiff(colnames(target_data), id_col)
  if (is.null(target_list)) target_list <- all_targets
  
  missing_targets <- setdiff(target_list, colnames(dat))
  if (length(missing_targets) > 0) {
    stop("These targets are missing after join: ", paste(missing_targets, collapse = ", "))
  }
  
  feature_cols <- setdiff(colnames(X_train), id_col)
  numeric_feature_cols <- feature_cols[sapply(dat[, feature_cols, drop = FALSE], is.numeric)]
  if (length(numeric_feature_cols) == 0) stop("No numeric feature columns found in X_train.")
  
  spearman_cor <- function(y_true, y_pred) {
    if (length(unique(y_true)) < 2 || length(unique(y_pred)) < 2) return(NA_real_)
    suppressWarnings(cor(y_true, y_pred, method = "spearman", use = "pairwise.complete.obs"))
  }
  
  feval_spearman <- function(preds, dtrain) {
    y <- xgboost::getinfo(dtrain, "label")
    val <- spearman_cor(y, preds)
    list(metric = "spearman", value = ifelse(is.na(val), -Inf, val))
  }
  
  if (is.null(params)) {
    params <- list(
      objective = "reg:squarederror",
      eta = 0.05,
      max_depth = 4,
      min_child_weight = 1,
      subsample = 0.8,
      colsample_bytree = 0.8,
      lambda = 1.0,
      alpha = 0.0
    )
  } else {
    params$objective <- params$objective %||% "reg:squarederror"
  }
  
  fit_one <- function(target_name) {
    
    df <- dat %>%
      select(all_of(c(id_col, numeric_feature_cols, target_name))) %>%
      filter(!is.na(.data[[target_name]]))
    
    if (nrow(df) < (nfold * 3)) {
      return(list(
        target = target_name,
        model = NULL,
        best_iter = NA_integer_,
        cv_best_spearman = NA_real_,
        train_spearman = NA_real_,
        preds = tibble(
          !!id_col := df[[id_col]],
          target = target_name,
          truth = df[[target_name]],
          pred = NA_real_
        )
      ))
    }
    
    X <- as.matrix(df[, numeric_feature_cols, drop = FALSE])
    y <- df[[target_name]]
    dtrain <- xgboost::xgb.DMatrix(X, label = y)
    
    set.seed(seed)
    cv <- xgboost::xgb.cv(
      params = params,
      data = dtrain,
      nrounds = nrounds,
      nfold = nfold,
      early_stopping_rounds = early_stopping_rounds,
      feval = feval_spearman,
      maximize = TRUE,
      verbose = 0
    )
    
    best_iter <- cv$best_iteration
    cv_best <- cv$evaluation_log %>%
      dplyr::slice(best_iter) %>%
      dplyr::pull(test_spearman_mean)
    
    model <- xgboost::xgb.train(
      params = params,
      data = dtrain,
      nrounds = best_iter,
      feval = feval_spearman,
      maximize = TRUE,
      verbose = 0
    )
    
    # IMPORTANT: use base generic to avoid MOFA predict() masking
    pred <- stats::predict(model, X)
    
    preds <- tibble(
      !!id_col := df[[id_col]],
      target = target_name,
      truth = y,
      pred = pred
    )
    
    list(
      target = target_name,
      model = model,
      best_iter = best_iter,
      cv_best_spearman = cv_best,
      train_spearman = spearman_cor(y, pred),
      preds = preds
    )
  }
  
  fit_list <- set_names(target_list) %>% purrr::map(fit_one)
  
  metrics <- purrr::map_dfr(fit_list, \(x) tibble(
    target = x$target,
    n = nrow(x$preds),
    best_iter = x$best_iter,
    cv_best_spearman = x$cv_best_spearman,
    train_spearman = x$train_spearman
  ))
  
  preds_long <- purrr::map_dfr(fit_list, "preds")
  
  preds_wide <- preds_long %>%
    select(all_of(id_col), target, pred) %>%
    tidyr::pivot_wider(names_from = target, values_from = pred)
  
  list(
    models = purrr::map(fit_list, "model"),
    metrics = metrics,
    preds_long = preds_long,
    preds_wide = preds_wide,
    feature_cols = numeric_feature_cols
  )
}