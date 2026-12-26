# ==============================================================================
# Logistic Regression & Class Imbalance (RStudio / Base R)
# Dataset: BreastCancer (from the 'mlbench' package)
# Target:  Class ("benign" = 0, "malignant" = 1)
# ==============================================================================

# Clean workspace (optional during live demo)
# rm(list = ls())

# Set seed for reproducibility across all splits and resampling
set.seed(142)

# ==============================================================================
# 1. LOAD PACKAGE & DATASET
# ==============================================================================
# Note for trainees: BreastCancer is not in base 'datasets'; it is bundled in
# the standard 'mlbench' package. This check installs it only if missing.
if (!requireNamespace("mlbench", quietly = TRUE)) {
  install.packages("mlbench")
}
library(mlbench)

data("BreastCancer", package = "mlbench")

# Keep an untouched copy of the raw data and work on 'bc'
bc_raw <- BreastCancer
bc     <- BreastCancer

cat("Raw dataset dimensions:", nrow(bc), "rows x", ncol(bc), "columns\n")
str(bc)
head(bc, 6)

# ==============================================================================
# 2. DATA CLEANING & PREPARATION
# ==============================================================================
# 2a. Remove the ID column (identifier only, not a predictor)
bc$Id <- NULL

# 2b. Check missing values per column
cat("\nMissing values per column:\n")
print(colSums(is.na(bc)))

# Drop rows with missing values (Bare.nuclei contains 16 NAs)
n_before <- nrow(bc)
bc <- na.omit(bc)
cat(sprintf("Removed %d rows with NAs. Remaining rows: %d\n", n_before - nrow(bc), nrow(bc)))

# 2c. Convert ordered factor predictors (1-10) to numeric
# note: Never run as.numeric(factor_col) directly on factors with
# custom labels; always convert via as.character() first so values stay exact.
feature_cols <- setdiff(names(bc), "Class")
for (col in feature_cols) {
  bc[[col]] <- as.numeric(as.character(bc[[col]]))
}

# 2d. Ensure target factor levels are explicitly ordered: benign (0), malignant (1)
# In glm(..., family = binomial), R models P(second level) = P(malignant).
bc$Class <- factor(bc$Class, levels = c("benign", "malignant"))
cat("\nTarget factor levels (reference first):", levels(bc$Class), "\n")
str(bc)

# ==============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA) & CLASS IMBALANCE CHECK
# ==============================================================================
class_counts <- table(bc$Class)
class_props  <- prop.table(class_counts)
imbalance_ratio <- max(class_counts) / min(class_counts)

cat("\n--- Class Distribution (Full Clean Dataset) ---\n")
print(data.frame(
  Class      = names(class_counts),
  Count      = as.integer(class_counts),
  Percentage = round(100 * as.numeric(class_props), 2)
))
cat(sprintf("Imbalance ratio (majority : minority) = %.2f : 1\n", imbalance_ratio))

# Plot 1: Class Distribution Bar Chart
barplot(
  class_counts,
  col    = c("#2E86AB", "#D95D39"),
  ylim   = c(0, max(class_counts) * 1.18),
  main   = "BreastCancer Target Class Distribution",
  ylab   = "Number of Observations",
  xlab   = "Diagnosis Class"
)
text(
  x      = c(0.7, 1.9),
  y      = class_counts + max(class_counts) * 0.05,
  labels = sprintf("%d (%.1f%%)", class_counts, 100 * class_props),
  cex    = 0.95
)

# Summary statistics of numeric predictors
cat("\n--- Predictor Summary Statistics ---\n")
print(summary(bc[, feature_cols]))

# Plot 2: Feature Distributions by Class (3x3 grid of boxplots)
par(mfrow = c(3, 3), mar = c(3, 3, 2, 1))
for (col in feature_cols) {
  boxplot(
    bc[[col]] ~ bc$Class,
    col  = c("#2E86AB", "#D95D39"),
    main = col,
    xlab = "",
    ylab = "Score (1-10)"
  )
}
par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)

# Correlation matrix (watch for multicollinearity, e.g. Cell.size vs Cell.shape)
cor_mat <- round(cor(bc[, feature_cols]), 2)
cat("\n--- Correlation Matrix (Predictors) ---\n")
print(cor_mat)

# ==============================================================================
# 4. STRATIFIED TRAIN / TEST SPLIT (70% TRAIN / 30% TEST)
# ==============================================================================
# note: Always split BEFORE resampling or tuning. Never resample the
# test set—evaluation must reflect the real-world class distribution.
stratified_split <- function(y, train_prop = 0.70, seed = 42) {
  set.seed(seed)
  train_idx <- integer(0)
  for (lvl in levels(y)) {
    lvl_idx <- which(y == lvl)
    n_take  <- floor(length(lvl_idx) * train_prop)
    train_idx <- c(train_idx, sample(lvl_idx, size = n_take, replace = FALSE))
  }
  sort(train_idx)
}

train_idx <- stratified_split(bc$Class, train_prop = 0.70, seed = 42)
train_df  <- bc[train_idx, ]
test_df   <- bc[-train_idx, ]

cat("\n--- Stratified Split Check ---\n")
cat("Train rows:", nrow(train_df), "| Proportions:",
    paste(names(prop.table(table(train_df$Class))),
          sprintf("%.1f%%", 100 * prop.table(table(train_df$Class))),
          collapse = ", "), "\n")
cat("Test  rows:", nrow(test_df), "| Proportions:",
    paste(names(prop.table(table(test_df$Class))),
          sprintf("%.1f%%", 100 * prop.table(table(test_df$Class))),
          collapse = ", "), "\n")

# ==============================================================================
# 5. HELPER FUNCTIONS: CONFUSION MATRIX, METRICS, ROC & AUC (BASE R)
# ==============================================================================
# Computes confusion matrix and classification metrics for positive class
evaluate_predictions <- function(actual, prob, threshold = 0.50, model_name = "Model") {
  y_true <- ifelse(actual == "malignant", 1L, 0L)
  y_pred <- ifelse(prob >= threshold, 1L, 0L)

  TP <- sum(y_true == 1L & y_pred == 1L)
  TN <- sum(y_true == 0L & y_pred == 0L)
  FP <- sum(y_true == 0L & y_pred == 1L)
  FN <- sum(y_true == 1L & y_pred == 0L)

  accuracy    <- (TP + TN) / (TP + TN + FP + FN)
  sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA_real_  # Recall for malignant
  specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA_real_  # Recall for benign
  precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA_real_
  f1_score    <- if (!is.na(precision) && !is.na(sensitivity) && (precision + sensitivity) > 0) {
    2 * precision * sensitivity / (precision + sensitivity)
  } else {
    NA_real_
  }
  balanced_acc <- mean(c(sensitivity, specificity), na.rm = TRUE)

  roc_obj <- compute_roc(actual, prob)

  list(
    name = model_name,
    confusion_matrix = matrix(
      c(TN, FN, FP, TP), nrow = 2,
      dimnames = list(
        Predicted = c("benign", "malignant"),
        Actual    = c("benign", "malignant")
      )
    ),
    metrics = data.frame(
      Model        = model_name,
      Threshold    = round(threshold, 3),
      Accuracy     = round(accuracy, 4),
      Sensitivity  = round(sensitivity, 4),
      Specificity  = round(specificity, 4),
      Precision    = round(precision, 4),
      F1_Score     = round(f1_score, 4),
      Balanced_Acc = round(balanced_acc, 4),
      AUC          = round(roc_obj$auc, 4),
      stringsAsFactors = FALSE
    ),
    roc = roc_obj
  )
}

# Exact base-R ROC curve & trapezoidal AUC calculation
compute_roc <- function(actual, prob) {
  y <- ifelse(actual == "malignant", 1L, 0L)
  ord <- order(prob, decreasing = TRUE)
  y_ord <- y[ord]
  p_ord <- prob[ord]

  P <- sum(y_ord == 1L)
  N <- sum(y_ord == 0L)

  tpr <- c(0, cumsum(y_ord == 1L) / P)
  fpr <- c(0, cumsum(y_ord == 0L) / N)
  thresholds <- c(Inf, p_ord)

  # Trapezoidal integration for AUC
  auc <- sum((fpr[-1] - fpr[-length(fpr)]) * (tpr[-1] + tpr[-length(tpr)]) / 2)

  list(fpr = fpr, tpr = tpr, thresholds = thresholds, auc = auc)
}

# Base-R Variance Inflation Factor (VIF) for logistic regression predictors
calc_vif_glm <- function(df, features) {
  vifs <- numeric(length(features))
  names(vifs) <- features
  for (f in features) {
    others <- setdiff(features, f)
    fml <- as.formula(paste(f, "~", paste(others, collapse = " + ")))
    r2 <- summary(lm(fml, data = df))$r.squared
    vifs[f] <- 1 / (1 - r2)
  }
  round(vifs, 2)
}

# ==============================================================================
# 6. MODEL A: BASELINE LOGISTIC REGRESSION (NO IMBALANCE HANDLING)
# ==============================================================================
model_base <- glm(Class ~ ., data = train_df, family = binomial(link = "logit"))

cat("\n--- Baseline Logistic Regression Summary ---\n")
print(summary(model_base))

# Odds ratios and 95% Wald confidence intervals
coef_est <- coef(model_base)
ci_wald  <- confint.default(model_base)
odds_table <- data.frame(
  Estimate   = round(coef_est, 4),
  Odds_Ratio = round(exp(coef_est), 4),
  CI_Low_95  = round(exp(ci_wald[, 1]), 4),
  CI_High_95 = round(exp(ci_wald[, 2]), 4),
  p_value    = signif(summary(model_base)$coefficients[, 4], 3)
)
cat("\n--- Odds Ratios (Baseline Model) ---\n")
print(odds_table)

# Multicollinearity check (VIF)
cat("\n--- Multicollinearity Check (VIF) ---\n")
print(calc_vif_glm(train_df, feature_cols))

# Predict on untouched test set
prob_base <- predict(model_base, newdata = test_df, type = "response")
res_base  <- evaluate_predictions(test_df$Class, prob_base, threshold = 0.50,
                                  model_name = "A. Baseline (t = 0.50)")

cat("\n--- Confusion Matrix: Baseline (Threshold = 0.50) ---\n")
print(res_base$confusion_matrix)

# ==============================================================================
# 7. DEALING WITH CLASS IMBALANCE (4 METHODS ON TRAINING DATA ONLY)
# ==============================================================================

# ------------------------------------------------------------------------------
# Method B: Decision Threshold Tuning (Youden's J = Sensitivity + Specificity - 1)
# ------------------------------------------------------------------------------
# Choose optimal threshold using TRAINING probabilities (never tune on test!)
prob_train_base <- predict(model_base, newdata = train_df, type = "response")
roc_train_base  <- compute_roc(train_df$Class, prob_train_base)
youden_j        <- roc_train_base$tpr - roc_train_base$fpr
opt_idx         <- which.max(youden_j)
opt_threshold   <- roc_train_base$thresholds[opt_idx]

cat(sprintf("\nOptimal threshold from training ROC (Youden's J): %.3f\n", opt_threshold))
res_thresh <- evaluate_predictions(test_df$Class, prob_base, threshold = opt_threshold,
                                   model_name = sprintf("B. Threshold Tuned (t = %.2f)", opt_threshold))

cat("\n--- Confusion Matrix: Threshold Tuned ---\n")
print(res_thresh$confusion_matrix)

# ------------------------------------------------------------------------------
# Method C: Class-Weighted Logistic Regression (Inverse Class Frequency)
# ------------------------------------------------------------------------------
# Give the minority class ("malignant") higher penalty weight during fitting.
# Note: non-integer weights produce a standard R warning with family = binomial
# ("non-integer #successes in a binomial glm!"). The coefficients remain valid.
n_total <- nrow(train_df)
n_ben   <- sum(train_df$Class == "benign")
n_mal   <- sum(train_df$Class == "malignant")

w_ben <- n_total / (2 * n_ben)
w_mal <- n_total / (2 * n_mal)
train_weights <- ifelse(train_df$Class == "malignant", w_mal, w_ben)

cat(sprintf("\nClass weights: benign = %.3f | malignant = %.3f\n", w_ben, w_mal))

model_weighted <- suppressWarnings(
  glm(Class ~ ., data = train_df, family = binomial(link = "logit"), weights = train_weights)
)
prob_weighted <- predict(model_weighted, newdata = test_df, type = "response")
res_weighted  <- evaluate_predictions(test_df$Class, prob_weighted, threshold = 0.50,
                                      model_name = "C. Class-Weighted GLM")

cat("\n--- Confusion Matrix: Class-Weighted GLM ---\n")
print(res_weighted$confusion_matrix)

# ------------------------------------------------------------------------------
# Method D: Random Undersampling (Downsampling Majority Class in Train)
# ------------------------------------------------------------------------------
set.seed(142)
idx_ben <- which(train_df$Class == "benign")
idx_mal <- which(train_df$Class == "malignant")

idx_ben_down <- sample(idx_ben, size = length(idx_mal), replace = FALSE)
train_down   <- train_df[c(idx_ben_down, idx_mal), ]

cat("\nDownsampled train class counts:\n")
print(table(train_down$Class))

model_down <- glm(Class ~ ., data = train_down, family = binomial(link = "logit"))
prob_down  <- predict(model_down, newdata = test_df, type = "response")
res_down   <- evaluate_predictions(test_df$Class, prob_down, threshold = 0.50,
                                   model_name = "D. Undersampling (Down)")

cat("\n--- Confusion Matrix: Undersampling ---\n")
print(res_down$confusion_matrix)

# ------------------------------------------------------------------------------
# Method E: Random Oversampling (Upsampling Minority Class in Train)
# ------------------------------------------------------------------------------
set.seed(142)
idx_mal_up <- sample(idx_mal, size = length(idx_ben), replace = TRUE)
train_up   <- train_df[c(idx_ben, idx_mal_up), ]

cat("\nOversampled train class counts:\n")
print(table(train_up$Class))

model_up <- glm(Class ~ ., data = train_up, family = binomial(link = "logit"))
prob_up  <- predict(model_up, newdata = test_df, type = "response")
res_up   <- evaluate_predictions(test_df$Class, prob_up, threshold = 0.50,
                                 model_name = "E. Oversampling (Up)")

cat("\n--- Confusion Matrix: Oversampling ---\n")
print(res_up$confusion_matrix)

# Note (requires external packages):
#   - SMOTE (synthetic minority oversampling): package 'smotefamily' or 'themis'
#   - ROSE (smoothed bootstrap resampling):    package 'ROSE'
#   - pROC (DeLong test comparing AUCs):       package 'pROC'

# ==============================================================================
# 8. SIDE-BY-SIDE MODEL COMPARISON (UNTOUCHED TEST SET)
# ==============================================================================
comparison_df <- rbind(
  res_base$metrics,
  res_thresh$metrics,
  res_weighted$metrics,
  res_down$metrics,
  res_up$metrics
)

cat("\n==============================================================================\n")
cat("FINAL COMPARISON ON UNTOUCHED TEST SET (n =", nrow(test_df), ")\n")
cat("==============================================================================\n")
print(comparison_df, row.names = FALSE)

# Plot 3: Overlaid ROC Curves
plot(
  res_base$roc$fpr, res_base$roc$tpr, type = "l", lwd = 2.2, col = "#1F4E79",
  xlab = "False Positive Rate (1 - Specificity)",
  ylab = "True Positive Rate (Sensitivity / Recall)",
  main = "ROC Curves on Untouched Test Set"
)
abline(a = 0, b = 1, lty = 2, col = "gray55")
lines(res_weighted$roc$fpr, res_weighted$roc$tpr, lwd = 2.0, col = "#D95D39", lty = 2)
lines(res_down$roc$fpr,     res_down$roc$tpr,     lwd = 2.0, col = "#2A9D8F", lty = 3)
lines(res_up$roc$fpr,       res_up$roc$tpr,       lwd = 2.0, col = "#8E44AD", lty = 4)

legend(
  "bottomright",
  legend = c(
    sprintf("Baseline / Thresh (AUC = %.3f)", res_base$roc$auc),
    sprintf("Class-Weighted (AUC = %.3f)",    res_weighted$roc$auc),
    sprintf("Undersampling (AUC = %.3f)",     res_down$roc$auc),
    sprintf("Oversampling (AUC = %.3f)",      res_up$roc$auc)
  ),
  col = c("#1F4E79", "#D95D39", "#2A9D8F", "#8E44AD"),
  lty = c(1, 2, 3, 4),
  lwd = 2,
  bty = "n",
  cex = 0.88
)

# Plot 4: Key Imbalance Metrics Comparison (Grouped Bar Chart)
metric_matrix <- t(as.matrix(comparison_df[, c("Sensitivity", "Specificity", "F1_Score", "Balanced_Acc")]))
colnames(metric_matrix) <- c("Base", "Thresh", "Weighted", "Down", "Up")

barplot(
  metric_matrix,
  beside = TRUE,
  col    = c("#D95D39", "#2E86AB", "#2A9D8F", "#E9C46A"),
  ylim   = c(0, 1.15),
  main   = "Classification Metrics Across Imbalance Strategies",
  ylab   = "Score (0 to 1)",
  xlab   = "Strategy"
)
legend(
  "topright",
  legend = c("Sensitivity (Recall)", "Specificity", "F1-Score", "Balanced Accuracy"),
  fill   = c("#D95D39", "#2E86AB", "#2A9D8F", "#E9C46A"),
  bty    = "n",
  cex    = 0.82,
  horiz  = FALSE
)

# ==============================================================================
# 9. STEPWISE FEATURE SELECTION (AIC) — PARSIMONIOUS MODEL DEMO
# ==============================================================================
model_step <- step(model_base, direction = "backward", trace = 0)
cat("\n--- Backward Stepwise Selected Model (AIC) ---\n")
print(summary(model_step))

cat(sprintf("AIC: Full Model = %.2f | Stepwise Model = %.2f\n",
            AIC(model_base), AIC(model_step)))

prob_step <- predict(model_step, newdata = test_df, type = "response")
res_step  <- evaluate_predictions(test_df$Class, prob_step, threshold = 0.50,
                                  model_name = "Stepwise AIC (t = 0.50)")
cat("\nStepwise Model Metrics on Test Set:\n")
print(res_step$metrics, row.names = FALSE)