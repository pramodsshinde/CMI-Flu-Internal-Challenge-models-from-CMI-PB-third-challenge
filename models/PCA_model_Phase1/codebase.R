rank_xgb_loocv_fit_plot <- function(df,
                                    outcome,
                                    predictors,
                                    id_col = NULL,
                                    seed = 1,
                                    params = list(
                                      objective = "rank:pairwise",
                                      eval_metric = "ndcg",
                                      max_depth = 3,
                                      eta = 0.05,
                                      subsample = 1,
                                      colsample_bytree = 1,
                                      nthread = 1
                                    ),
                                    nrounds = 400,
                                    verbose = 0) {
  
  stopifnot(is.data.frame(df))
  stopifnot(outcome %in% names(df))
  stopifnot(all(predictors %in% names(df)))
  if (!is.null(id_col)) stopifnot(id_col %in% names(df))
  
  df_use <- df %>%
    dplyr::select(dplyr::all_of(c(id_col, outcome, predictors))) %>%
    dplyr::filter(!is.na(.data[[outcome]]))
  
  n <- nrow(df_use)
  oof_pred <- rep(NA_real_, n)
  
  for (i in seq_len(n)) {
    
    train_idx <- setdiff(seq_len(n), i)
    test_idx <- i
    
    train_df <- df_use[train_idx, , drop = FALSE] %>%
      dplyr::arrange(.data[[outcome]])
    test_df <- df_use[test_idx, , drop = FALSE]
    
    X_train <- train_df %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    y_train <- train_df[[outcome]]
    
    X_test <- test_df %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    dtrain <- xgboost::xgb.DMatrix(data = X_train, label = y_train)
    xgboost::setinfo(dtrain, "group", nrow(X_train))
    
    params_i <- params
    params_i$seed <- seed + i
    
    fit <- xgboost::xgb.train(
      params = params_i,
      data = dtrain,
      nrounds = nrounds,
      verbose = verbose
    )
    
    oof_pred[i] <- predict(fit, X_test)
  }
  
  y <- df_use[[outcome]]
  rho <- cor(y, oof_pred, method = "spearman", use = "complete.obs")
  
  plot_df <- tibble::tibble(
    observed = y,
    predicted = oof_pred
  ) %>%
    dplyr::mutate(
      observed_rank  = rank(observed, ties.method = "average"),
      predicted_rank = rank(predicted, ties.method = "average")
    )
  
  if (!is.null(id_col)) {
    plot_df <- dplyr::bind_cols(
      df_use %>% dplyr::select(dplyr::all_of(id_col)),
      plot_df
    )
  }
  
  p_rank <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed_rank, y = predicted_rank)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    ggplot2::labs(
      x = paste0("Observed ", outcome, " (rank)"),
      y = "Predicted rank (LOOCV)",
      title = paste0("Ranking XGBoost (LOOCV) | Spearman ρ = ", round(rho, 2))
    )
  
  p_value <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed, y = predicted)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_smooth(method = "lm", se = FALSE) +
    ggplot2::labs(
      x = paste0("Observed ", outcome),
      y = "Predicted score (LOOCV)",
      title = "Ranking XGBoost: values shown for intuition"
    )
  
  list(
    rho = rho,
    preds = plot_df,
    plot_rank = p_rank,
    plot_value = p_value
  )
}

enet_loocv_fit_plot <- function(df,
                                outcome,
                                predictors,
                                id_col = NULL,
                                seed = 1,
                                alpha = 0.3,
                                use_lambda = c("lambda.1se", "lambda.min")) {
  
  use_lambda <- match.arg(use_lambda)
  
  stopifnot(is.data.frame(df))
  stopifnot(outcome %in% names(df))
  stopifnot(all(predictors %in% names(df)))
  if (!is.null(id_col)) stopifnot(id_col %in% names(df))
  
  df_use <- df %>%
    dplyr::select(dplyr::all_of(c(id_col, outcome, predictors))) %>%
    dplyr::filter(!is.na(.data[[outcome]]))
  
  n <- nrow(df_use)
  oof_pred <- rep(NA_real_, n)
  
  for (i in seq_len(n)) {
    
    train_idx <- setdiff(seq_len(n), i)
    test_idx <- i
    
    X_train <- df_use[train_idx, , drop = FALSE] %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    y_train <- df_use[train_idx, , drop = FALSE][[outcome]]
    
    X_test <- df_use[test_idx, , drop = FALSE] %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    set.seed(seed + i)
    cv_fit <- glmnet::cv.glmnet(
      x = X_train,
      y = y_train,
      alpha = alpha,
      nfolds = 5,
      standardize = TRUE
    )
    
    oof_pred[i] <- as.numeric(
      predict(cv_fit, newx = X_test, s = use_lambda)
    )
  }
  
  y <- df_use[[outcome]]
  rho <- cor(y, oof_pred, method = "spearman", use = "complete.obs")
  
  plot_df <- tibble::tibble(
    observed = y,
    predicted = oof_pred
  ) %>%
    dplyr::mutate(
      observed_rank  = rank(observed, ties.method = "average"),
      predicted_rank = rank(predicted, ties.method = "average")
    )
  
  if (!is.null(id_col)) {
    plot_df <- dplyr::bind_cols(
      df_use %>% dplyr::select(dplyr::all_of(id_col)),
      plot_df
    )
  }
  
  p_rank <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed_rank, y = predicted_rank)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    ggplot2::labs(
      x = paste0("Observed ", outcome, " (rank)"),
      y = "Predicted rank (LOOCV)",
      title = paste0("Elastic net (alpha=", alpha, ", ", use_lambda, ") LOOCV | Spearman ρ = ", round(rho, 2))
    )
  
  p_value <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed, y = predicted)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_smooth(method = "lm", se = FALSE) +
    ggplot2::labs(
      x = paste0("Observed ", outcome),
      y = "Predicted value (LOOCV)",
      title = paste0("Elastic net: observed vs predicted (LOOCV) | alpha=", alpha)
    )
  
  list(
    rho = rho,
    preds = plot_df,
    plot_rank = p_rank,
    plot_value = p_value
  )
}

lasso_loocv_fit_plot <- function(df,
                                 outcome,
                                 predictors,
                                 id_col = NULL,
                                 seed = 1,
                                 use_lambda = c("lambda.1se", "lambda.min"),
                                 nfolds = 10,
                                 return_final_model = TRUE) {
  
  use_lambda <- match.arg(use_lambda)
  
  stopifnot(is.data.frame(df))
  stopifnot(outcome %in% names(df))
  stopifnot(all(predictors %in% names(df)))
  if (!is.null(id_col)) stopifnot(id_col %in% names(df))
  
  df_use <- df %>%
    dplyr::select(dplyr::all_of(c(id_col, outcome, predictors))) %>%
    dplyr::filter(!is.na(.data[[outcome]]))
  
  n <- nrow(df_use)
  if (n < 3) stop("Not enough non-NA rows for LOOCV (need at least 3).")
  
  oof_pred <- rep(NA_real_, n)
  
  for (i in seq_len(n)) {
    
    train_idx <- setdiff(seq_len(n), i)
    test_idx <- i
    
    X_train <- df_use[train_idx, , drop = FALSE] %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    y_train <- as.numeric(df_use[train_idx, , drop = FALSE][[outcome]])
    
    X_test <- df_use[test_idx, , drop = FALSE] %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    n_train <- length(y_train)
    nfolds_use <- min(nfolds, n_train)   # prevents error when n_train < nfolds
    if (nfolds_use < 2) next
    
    set.seed(seed + i)
    cv_fit <- glmnet::cv.glmnet(
      x = X_train,
      y = y_train,
      alpha = 1,
      nfolds = nfolds_use,
      standardize = TRUE
    )
    
    oof_pred[i] <- as.numeric(predict(cv_fit, newx = X_test, s = use_lambda))
  }
  
  y <- as.numeric(df_use[[outcome]])
  rho <- cor(y, oof_pred, method = "spearman", use = "complete.obs")
  
  plot_df <- tibble::tibble(
    observed = y,
    predicted = oof_pred
  ) %>%
    dplyr::mutate(
      observed_rank  = rank(observed, ties.method = "average"),
      predicted_rank = rank(predicted, ties.method = "average")
    )
  
  if (!is.null(id_col)) {
    plot_df <- dplyr::bind_cols(
      df_use %>% dplyr::select(dplyr::all_of(id_col)),
      plot_df
    )
  }
  
  p_rank <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed_rank, y = predicted_rank)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    ggplot2::labs(
      x = paste0("Observed ", outcome, " (rank)"),
      y = "Predicted rank (LOOCV)",
      title = paste0("LASSO (", use_lambda, ") LOOCV | Spearman ρ = ", round(rho, 2))
    )
  
  p_value <- ggplot2::ggplot(plot_df, ggplot2::aes(x = observed, y = predicted)) +
    ggplot2::geom_point(alpha = 0.7) +
    ggplot2::geom_smooth(method = "lm", se = FALSE) +
    ggplot2::labs(
      x = paste0("Observed ", outcome),
      y = "Predicted value (LOOCV)",
      title = "LASSO: observed vs predicted (LOOCV)"
    )
  
  final_cv_fit <- NULL
  lambda_use_value <- NULL
  
  if (isTRUE(return_final_model)) {
    X_all <- df_use %>%
      dplyr::select(dplyr::all_of(predictors)) %>%
      dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric)) %>%
      as.matrix()
    
    y_all <- as.numeric(df_use[[outcome]])
    nfolds_all <- min(nfolds, length(y_all))
    if (nfolds_all < 2) nfolds_all <- 2
    
    set.seed(seed)
    final_cv_fit <- glmnet::cv.glmnet(
      x = X_all,
      y = y_all,
      alpha = 1,
      nfolds = nfolds_all,
      standardize = TRUE
    )
    
    lambda_use_value <- if (use_lambda == "lambda.min") final_cv_fit$lambda.min else final_cv_fit$lambda.1se
  }
  
  list(
    rho = rho,
    preds = plot_df,
    plot_rank = p_rank,
    plot_value = p_value,
    final_cv_fit = final_cv_fit,
    lambda_use = lambda_use_value,
    outcome = outcome,
    predictors = predictors,
    df_use = df_use
  )
}

extract_lasso_predictors <- function(cv_fit, lambda, drop_intercept = TRUE) {
  coef_mat <- coef(cv_fit, s = lambda)
  
  coef_df <- as.data.frame(as.matrix(coef_mat)) %>%
    tibble::rownames_to_column("predictor")
  
  # Rename the coefficient column safely (whatever it's called)
  colnames(coef_df)[2] <- "coef"
  
  if (drop_intercept) {
    coef_df <- coef_df %>% dplyr::filter(predictor != "(Intercept)")
  }
  
  coef_df %>%
    dplyr::filter(coef != 0)
}

