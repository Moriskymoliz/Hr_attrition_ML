# =============================================================================
# EMPLOYEE ATTRITION PREDICTION USING MACHINE LEARNING
# =============================================================================
# Author: Your Name
# Date: 2025
# Description: This project builds and compares ML models to predict employee
#              attrition using the IBM HR Analytics dataset
# =============================================================================

# =============================================================================
# 1. SETUP AND LIBRARIES
# =============================================================================

# Load required libraries
library(tidyverse)
library(corrplot)
library(ggplot2)
library(reshape2)
library(caret)
library(randomForest)
library(xgboost)
library(pROC)

# Set working directory
setwd("~/VF R/r")

# =============================================================================
# 2. DATA LOADING AND EXPLORATION
# =============================================================================

# Load data
hr_data <- read.csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Initial data inspection
names(hr_data)
summary(hr_data)
attach(hr_data)

# -----------------------------------------------------------------------------
# 2.1 Exploratory Data Analysis
# -----------------------------------------------------------------------------

# Attrition by department
ggplot(hr_data, aes(Department, fill = Attrition)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion", title = "Attrition Rate by Department") +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# -----------------------------------------------------------------------------
# 2.2 Correlation Matrix
# -----------------------------------------------------------------------------

# Select numeric columns
numeric_cols <- hr_data %>% 
  select_if(is.numeric)

# Calculate correlation matrix
cor_matrix <- cor(numeric_cols, use = "pairwise.complete.obs")

# Convert to long format for ggplot
cor_melted <- melt(cor_matrix, na.rm = TRUE) %>%
  filter(is.finite(value))

# Create correlation heatmap
ggplot(cor_melted, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white") +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, limit = c(-1, 1),
                       name = "Correlation") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1)) +
  geom_text(aes(label = round(value, 2)), size = 3) +
  labs(title = "Correlation Matrix of Numeric Features", x = "", y = "")

# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================

hr_data <- hr_data %>% 
  mutate(
    # Age groups
    AgeGroup = case_when(
      Age < 30 ~ "Young",
      Age < 45 ~ "Mid",
      TRUE ~ "Senior"
    ),
    
    # Tenure groups
    TenureGroup = case_when(
      YearsAtCompany < 2 ~ "New",
      YearsAtCompany < 5 ~ "Medium",
      TRUE ~ "Long-term"
    ),
    
    # Derived financial metrics
    IncomePerYear = MonthlyIncome * 12,
    
    # Composite satisfaction score
    SatisfactionScore = (JobSatisfaction + WorkLifeBalance) / 2,
    
    # Binary target variable
    Attrition_binary = case_when(
      Attrition == "Yes" ~ 1,
      Attrition == "No" ~ 0,
      TRUE ~ NA_real_
    ),
    
    # Binary predictors
    OverTime_binary = ifelse(OverTime == "Yes", 1, 0)
  )

# =============================================================================
# 4. TRAIN-TEST SPLIT
# =============================================================================

set.seed(123)  # For reproducibility

train_index <- createDataPartition(
  hr_data$Attrition_binary, 
  p = 0.8, 
  list = FALSE
)

train_data <- hr_data[train_index, ]
test_data <- hr_data[-train_index, ]

# =============================================================================
# 5. MODEL 1: LOGISTIC REGRESSION
# =============================================================================

# -----------------------------------------------------------------------------
# 5.1 Train Model
# -----------------------------------------------------------------------------

model_logistic <- glm(
  Attrition_binary ~ Age + MonthlyIncome + YearsAtCompany + 
    OverTime_binary + JobSatisfaction,
  data = train_data,
  family = binomial
)

summary(model_logistic)

# -----------------------------------------------------------------------------
# 5.2 Make Predictions
# -----------------------------------------------------------------------------

logistic_pred_prob <- predict(model_logistic, test_data, type = "response")
logistic_pred_class <- ifelse(logistic_pred_prob > 0.5, "Yes", "No")

# Ensure factor levels match
test_data$Attrition <- factor(test_data$Attrition, levels = c("No", "Yes"))
logistic_pred_class <- factor(logistic_pred_class, levels = levels(test_data$Attrition))

# -----------------------------------------------------------------------------
# 5.3 Evaluate Model
# -----------------------------------------------------------------------------

logistic_cm <- confusionMatrix(logistic_pred_class, test_data$Attrition)
print("=== LOGISTIC REGRESSION CONFUSION MATRIX ===")
print(logistic_cm)

# ROC Curve
logistic_roc <- roc(test_data$Attrition, logistic_pred_prob)
print(paste("Logistic Regression AUC:", round(auc(logistic_roc), 3)))

# =============================================================================
# 6. MODEL 2: RANDOM FOREST
# =============================================================================

# -----------------------------------------------------------------------------
# 6.1 Prepare Data
# -----------------------------------------------------------------------------

# Convert categorical variables to factors
train_data$Attrition <- as.factor(train_data$Attrition)
test_data$Attrition <- as.factor(test_data$Attrition)
train_data$OverTime <- as.factor(train_data$OverTime)
test_data$OverTime <- as.factor(test_data$OverTime)
train_data$Department <- as.factor(train_data$Department)
test_data$Department <- as.factor(test_data$Department)

# -----------------------------------------------------------------------------
# 6.2 Train Model
# -----------------------------------------------------------------------------

model_rf <- randomForest(
  Attrition ~ Age + MonthlyIncome + YearsAtCompany + OverTime_binary + 
    JobSatisfaction + Department,
  data = train_data,
  ntree = 100,
  importance = TRUE
)

print("=== RANDOM FOREST MODEL ===")
print(model_rf)

# -----------------------------------------------------------------------------
# 6.3 Feature Importance
# -----------------------------------------------------------------------------

print("=== RANDOM FOREST FEATURE IMPORTANCE ===")
importance(model_rf)
varImpPlot(model_rf, main = "Random Forest Variable Importance")

# -----------------------------------------------------------------------------
# 6.4 Make Predictions
# -----------------------------------------------------------------------------

rf_pred <- predict(model_rf, test_data)
rf_pred_prob <- predict(model_rf, test_data, type = "prob")[, "Yes"]

# -----------------------------------------------------------------------------
# 6.5 Evaluate Model
# -----------------------------------------------------------------------------

rf_cm <- confusionMatrix(rf_pred, test_data$Attrition)
print("=== RANDOM FOREST CONFUSION MATRIX ===")
print(rf_cm)

# ROC Curve
rf_roc <- roc(test_data$Attrition, rf_pred_prob)
print(paste("Random Forest AUC:", round(auc(rf_roc), 3)))

# =============================================================================
# 7. MODEL 3: XGBOOST
# =============================================================================

# -----------------------------------------------------------------------------
# 7.1 Prepare Data for XGBoost (Requires Numeric Matrices)
# -----------------------------------------------------------------------------

train_matrix <- train_data %>% 
  select(Age, MonthlyIncome, YearsAtCompany, JobSatisfaction, OverTime, Department) %>% 
  mutate(across(where(is.character), as.factor)) %>%
  mutate(across(where(is.factor), as.numeric)) %>%
  as.matrix()

test_matrix <- test_data %>% 
  select(Age, MonthlyIncome, YearsAtCompany, JobSatisfaction, OverTime, Department) %>% 
  mutate(across(where(is.character), as.factor)) %>%
  mutate(across(where(is.factor), as.numeric)) %>%
  as.matrix()

print(paste("Training matrix dimensions:", nrow(train_matrix), "x", ncol(train_matrix)))
print(paste("Test matrix dimensions:", nrow(test_matrix), "x", ncol(test_matrix)))

# -----------------------------------------------------------------------------
# 7.2 Train Initial XGBoost Model
# -----------------------------------------------------------------------------

set.seed(123)
model_xgb <- xgboost(
  data = train_matrix,
  label = train_data$Attrition_binary,
  nrounds = 100,
  objective = "binary:logistic",
  eval_metric = "auc",
  verbose = 0
)

# -----------------------------------------------------------------------------
# 7.3 Make Predictions
# -----------------------------------------------------------------------------

xgb_pred_prob <- predict(model_xgb, test_matrix)
xgb_pred_class <- ifelse(xgb_pred_prob > 0.5, "Yes", "No")
xgb_pred_class <- factor(xgb_pred_class, levels = c("No", "Yes"))
test_data$Attrition <- factor(test_data$Attrition, levels = c("No", "Yes"))

# -----------------------------------------------------------------------------
# 7.4 Evaluate Model
# -----------------------------------------------------------------------------

xgb_cm <- confusionMatrix(xgb_pred_class, test_data$Attrition)
print("=== XGBOOST CONFUSION MATRIX ===")
print(xgb_cm)

# ROC Curve
xgb_roc <- roc(test_data$Attrition, xgb_pred_prob)
xgb_auc <- auc(xgb_roc)
print(paste("XGBoost AUC:", round(xgb_auc, 3)))

# Plot ROC curve
plot(xgb_roc, col = "green", lwd = 2, 
     main = paste("XGBoost ROC Curve (AUC =", round(xgb_auc, 3), ")"))

# -----------------------------------------------------------------------------
# 7.5 Feature Importance
# -----------------------------------------------------------------------------

importance_matrix <- xgb.importance(
  feature_names = colnames(train_matrix),
  model = model_xgb
)

print("=== XGBOOST FEATURE IMPORTANCE ===")
print(importance_matrix)

# Plot feature importance
xgb.plot.importance(importance_matrix, top_n = 5, 
                    main = "XGBoost Top 5 Feature Importance")

# -----------------------------------------------------------------------------
# 7.6 Cross-Validation to Find Optimal Rounds
# -----------------------------------------------------------------------------

set.seed(123)
cv_results <- xgb.cv(
  data = train_matrix,
  label = train_data$Attrition_binary,
  nrounds = 200,
  nfold = 5,
  objective = "binary:logistic",
  eval_metric = "auc",
  verbose = 0,
  early_stopping_rounds = 20
)

best_rounds <- cv_results$best_iteration
best_auc <- max(cv_results$evaluation_log$test_auc_mean)

print(paste("Optimal number of rounds:", best_rounds))
print(paste("Best CV AUC:", round(best_auc, 4)))

# Plot cross-validation results
plot(cv_results$evaluation_log$iter, 
     cv_results$evaluation_log$test_auc_mean,
     type = "l", col = "blue", lwd = 2,
     xlab = "Number of Rounds", ylab = "AUC",
     main = "XGBoost Cross-Validation Performance")
lines(cv_results$evaluation_log$iter, 
      cv_results$evaluation_log$train_auc_mean,
      col = "red", lwd = 2)
legend("bottomright", 
       legend = c("Test AUC", "Train AUC"),
       col = c("blue", "red"), lwd = 2)
abline(v = best_rounds, col = "gray", lty = 2)

# =============================================================================
# 8. HYPERPARAMETER TUNING FOR XGBOOST
# =============================================================================

# -----------------------------------------------------------------------------
# 8.1 Create Parameter Grid
# -----------------------------------------------------------------------------

param_grid <- expand.grid(
  max_depth = c(3, 6, 9),
  eta = c(0.01, 0.1, 0.3),
  subsample = c(0.7, 0.8, 1),
  colsample_bytree = c(0.7, 0.8, 1),
  min_child_weight = c(1, 3, 5)
)

# -----------------------------------------------------------------------------
# 8.2 Random Search
# -----------------------------------------------------------------------------

set.seed(123)
tuning_results <- data.frame()

cat("\nStarting hyperparameter tuning (20 random combinations)...\n")

for(i in 1:min(20, nrow(param_grid))) {
  # Pick random parameters
  params <- param_grid[sample(nrow(param_grid), 1), ]
  
  # Cross-validation with these parameters
  cv <- xgb.cv(
    data = train_matrix,
    label = train_data$Attrition_binary,
    params = list(
      max_depth = params$max_depth,
      eta = params$eta,
      subsample = params$subsample,
      colsample_bytree = params$colsample_bytree,
      min_child_weight = params$min_child_weight,
      objective = "binary:logistic",
      eval_metric = "auc"
    ),
    nrounds = best_rounds,
    nfold = 5,
    verbose = 0
  )
  
  # Store results
  tuning_results <- rbind(
    tuning_results,
    cbind(params, auc = max(cv$evaluation_log$test_auc_mean))
  )
  
  cat("Combination", i, "complete - AUC:", 
      round(max(cv$evaluation_log$test_auc_mean), 4), "\n")
}

# -----------------------------------------------------------------------------
# 8.3 Select Best Parameters
# -----------------------------------------------------------------------------

best_params <- tuning_results[which.max(tuning_results$auc), ]
print("=== BEST HYPERPARAMETERS ===")
print(best_params)

# -----------------------------------------------------------------------------
# 8.4 Train Final Tuned Model
# -----------------------------------------------------------------------------

final_xgb <- xgboost(
  data = train_matrix,
  label = train_data$Attrition_binary,
  params = list(
    max_depth = best_params$max_depth,
    eta = best_params$eta,
    subsample = best_params$subsample,
    colsample_bytree = best_params$colsample_bytree,
    min_child_weight = best_params$min_child_weight,
    objective = "binary:logistic"
  ),
  nrounds = best_rounds,
  verbose = 0
)

# =============================================================================
# 9. MODEL COMPARISON
# =============================================================================

# -----------------------------------------------------------------------------
# 9.1 Create Comparison DataFrame
# -----------------------------------------------------------------------------

model_comparison <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "XGBoost", "XGBoost Tuned"),
  Accuracy = c(
    logistic_cm$overall["Accuracy"],
    rf_cm$overall["Accuracy"],
    xgb_cm$overall["Accuracy"],
    NA  # Add after evaluating tuned model
  ),
  Sensitivity = c(
    logistic_cm$byClass["Sensitivity"],
    rf_cm$byClass["Sensitivity"],
    xgb_cm$byClass["Sensitivity"],
    NA
  ),
  Specificity = c(
    logistic_cm$byClass["Specificity"],
    rf_cm$byClass["Specificity"],
    xgb_cm$byClass["Specificity"],
    NA
  ),
  AUC = c(
    auc(logistic_roc),
    auc(rf_roc),
    auc(xgb_roc),
    NA
  )
)

print("=== MODEL COMPARISON ===")
print(model_comparison)

# -----------------------------------------------------------------------------
# 9.2 Visual Comparison - ROC Curves
# -----------------------------------------------------------------------------

plot(logistic_roc, col = "blue", lwd = 2, 
     main = "ROC Curve Comparison")
plot(rf_roc, col = "red", lwd = 2, add = TRUE)
plot(xgb_roc, col = "green", lwd = 2, add = TRUE)
legend("bottomright", 
       legend = c(paste("Logistic (AUC =", round(auc(logistic_roc), 3), ")"),
                  paste("RF (AUC =", round(auc(rf_roc), 3), ")"),
                  paste("XGB (AUC =", round(auc(xgb_roc), 3), ")")),
       col = c("blue", "red", "green"), lwd = 2)

# -----------------------------------------------------------------------------
# 9.3 Visual Comparison - Accuracy Bar Plot
# -----------------------------------------------------------------------------

ggplot(model_comparison[1:3,], aes(x = Model, y = Accuracy, fill = Model)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = round(Accuracy, 3)), vjust = -0.5) +
  labs(title = "Model Accuracy Comparison", y = "Accuracy") +
  theme_minimal() +
  scale_y_continuous(limits = c(0, 1))

# =============================================================================
# 10. EXTRACT ACTIONABLE INSIGHTS
# =============================================================================

# -----------------------------------------------------------------------------
# 10.1 Feature Importance Comparison
# -----------------------------------------------------------------------------

# Random Forest importance
rf_importance <- as.data.frame(importance(model_rf))
rf_importance$Feature <- rownames(rf_importance)
rf_importance <- rf_importance[order(-rf_importance$MeanDecreaseGini), ]

# XGBoost importance
xgb_importance <- as.data.frame(importance_matrix)
xgb_importance <- xgb_importance[order(-xgb_importance$Gain), ]

# -----------------------------------------------------------------------------
# 10.2 Department Risk Analysis
# -----------------------------------------------------------------------------

dept_risk <- hr_data %>%
  group_by(Department) %>%
  summarise(
    Employee_Count = n(),
    Attrition_Count = sum(Attrition == "Yes"),
    Attrition_Rate = round(mean(Attrition == "Yes") * 100, 2),
    Avg_JobSatisfaction = mean(JobSatisfaction, na.rm = TRUE),
    Avg_WorkLifeBalance = mean(WorkLifeBalance, na.rm = TRUE),
    Overtime_Percent = round(mean(OverTime == "Yes") * 100, 2)
  ) %>%
  arrange(desc(Attrition_Rate))

print("=== DEPARTMENT RISK ANALYSIS ===")
print(dept_risk)

# -----------------------------------------------------------------------------
# 10.3 Overtime Impact Analysis
# -----------------------------------------------------------------------------

ot_impact <- hr_data %>%
  group_by(OverTime) %>%
  summarise(
    Count = n(),
    Attrition_Rate = round(mean(Attrition == "Yes") * 100, 2),
    Avg_MonthlyIncome = mean(MonthlyIncome),
    Avg_YearsAtCompany = mean(YearsAtCompany)
  )

print("=== OVERTIME IMPACT ===")
print(ot_impact)

# -----------------------------------------------------------------------------
# 10.4 Age Group Analysis
# -----------------------------------------------------------------------------

age_analysis <- hr_data %>%
  group_by(AgeGroup) %>%
  summarise(
    Count = n(),
    Attrition_Rate = round(mean(Attrition == "Yes") * 100, 2),
    Avg_Satisfaction = mean(JobSatisfaction),
    Avg_Tenure = mean(YearsAtCompany)
  )

print("=== AGE GROUP ANALYSIS ===")
print(age_analysis)

# -----------------------------------------------------------------------------
# 10.5 Tenure Analysis
# -----------------------------------------------------------------------------

tenure_analysis <- hr_data %>%
  group_by(TenureGroup) %>%
  summarise(
    Count = n(),
    Attrition_Rate = round(mean(Attrition == "Yes") * 100, 2),
    Avg_Satisfaction = mean(JobSatisfaction)
  )

print("=== TENURE ANALYSIS ===")
print(tenure_analysis)

# -----------------------------------------------------------------------------
# 10.6 Individual Risk Scoring
# -----------------------------------------------------------------------------

test_data$predicted_prob <- xgb_pred_prob
test_data$risk_level <- case_when(
  test_data$predicted_prob >= 0.7 ~ "High Risk",
  test_data$predicted_prob >= 0.4 ~ "Medium Risk",
  TRUE ~ "Low Risk"
)

risk_summary <- test_data %>%
  group_by(risk_level) %>%
  summarise(
    Count = n(),
    Actual_Attrition = sum(Attrition == "Yes"),
    Accuracy = round(mean((predicted_prob > 0.5) == (Attrition == "Yes")), 3)
  )

print("=== RISK SEGMENTATION ===")
print(risk_summary)

# =============================================================================
# 11. EXECUTIVE SUMMARY DASHBOARD
# =============================================================================

# Create multi-panel visualization
par(mfrow = c(2, 3))

# 11.1 Attrition by Department
barplot(dept_risk$Attrition_Rate, 
        names.arg = dept_risk$Department,
        main = "Attrition Rate by Department",
        ylab = "Rate (%)", col = "steelblue",
        las = 2, cex.names = 0.7)

# 11.2 Feature Importance (Top 5)
barplot(head(rf_importance$MeanDecreaseGini, 5),
        names.arg = head(rf_importance$Feature, 5),
        main = "Top 5 Predictors (RF)",
        ylab = "Importance", col = "darkorange",
        las = 2, cex.names = 0.7)

# 11.3 ROC Curves
plot(logistic_roc, col = "blue", lwd = 2, main = "ROC Curves")
plot(rf_roc, col = "red", lwd = 2, add = TRUE)
plot(xgb_roc, col = "green", lwd = 2, add = TRUE)
legend("bottomright", legend = c("Logistic", "RF", "XGB"), 
       col = c("blue", "red", "green"), lwd = 2, cex = 0.6)

# 11.4 Overtime Impact
barplot(ot_impact$Attrition_Rate, 
        names.arg = ot_impact$OverTime,
        main = "Overtime vs Attrition",
        ylab = "Attrition Rate (%)", 
        col = c("forestgreen", "firebrick"))

# 11.5 Age Group Analysis
barplot(age_analysis$Attrition_Rate, 
        names.arg = age_analysis$AgeGroup,
        main = "Attrition by Age Group",
        ylab = "Rate (%)", col = "purple")

# 11.6 Model Accuracy Comparison
barplot(model_comparison$Accuracy[1:3],
        names.arg = model_comparison$Model[1:3],
        main = "Model Accuracy",
        ylab = "Accuracy", col = c("blue", "red", "green"),
        ylim = c(0, 1))
abline(h = 0.8, col = "gray", lty = 2)

# Reset plot parameters
par(mfrow = c(1, 1))

# =============================================================================
# 12. IDENTIFY HIGH-RISK EMPLOYEES
# =============================================================================

# Get probability scores for ALL employees

hr_data$Attrition <- factor(hr_data$Attrition, levels = c("No", "Yes"))
hr_data$OverTime <- factor(hr_data$OverTime, levels = c("No", "Yes"))
hr_data$Department <- factor(hr_data$Department, 
                             levels = unique(c(levels(train_data$Department), 
                                               unique(hr_data$Department))))


all_employees_pred_prob <- predict(model_rf, hr_data, type = "prob")[, "Yes"]

# Add predictions to dataframe
hr_data$attrition_probability <- all_employees_pred_prob
hr_data$risk_level <- case_when(
  hr_data$attrition_probability >= 0.7 ~ "CRITICAL RISK",
  hr_data$attrition_probability >= 0.5 ~ "HIGH RISK",
  hr_data$attrition_probability >= 0.3 ~ "MEDIUM RISK",
  TRUE ~ "LOW RISK"
)

# View high-risk employees
high_risk_employees <- hr_data %>%
  filter(risk_level %in% c("CRITICAL RISK", "HIGH RISK")) %>%
  select(EmployeeNumber, Age, Department, JobRole, 
         MonthlyIncome, OverTime, JobSatisfaction,
         attrition_probability, risk_level) %>%
  arrange(desc(attrition_probability))

print("=== EMPLOYEES MOST LIKELY TO LEAVE ===")
print(head(high_risk_employees, 20))

# Save risk report to CSV
write.csv(high_risk_employees, "high_risk_employees.csv", row.names = FALSE)

# =============================================================================
# 13. GENERATE FINAL REPORT
# =============================================================================

sink("HR_Attrition_Analysis_Report.txt")

cat("========================================================\n")
cat("      EMPLOYEE ATTRITION PREDICTION PROJECT REPORT\n")
cat("========================================================\n\n")
cat("Date:", format(Sys.Date(), "%B %d, %Y"), "\n\n")

cat("1. PROJECT OVERVIEW\n")
cat("-------------------\n")
cat("This project applies machine learning to predict employee attrition\n")
cat("using the IBM HR Analytics dataset.\n\n")

cat("2. DATA SUMMARY\n")
cat("---------------\n")
cat("Total employees:", nrow(hr_data), "\n")
cat("Features:", ncol(hr_data), "\n")
cat("Attrition rate:", round(mean(hr_data$Attrition == "Yes") * 100, 2), "%\n\n")

cat("3. MODEL PERFORMANCE\n")
cat("--------------------\n")
print(model_comparison)
cat("\n")

cat("4. KEY PREDICTORS OF ATTRITION\n")
cat("-------------------------------\n")
print(head(rf_importance[, c("Feature", "MeanDecreaseGini")], 5))
cat("\n")

cat("5. HIGH-RISK SEGMENTS\n")
cat("---------------------\n")
print(dept_risk)
cat("\n")
print(ot_impact)
cat("\n")

cat("6. BUSINESS RECOMMENDATIONS\n")
cat("---------------------------\n")
cat("• Focus retention on", dept_risk$Department[1], 
    "department (", dept_risk$Attrition_Rate[1], "% attrition)\n")
cat("• Address overtime: Employees working overtime have",
    round(ot_impact$Attrition_Rate[ot_impact$OverTime == "Yes"], 1),
    "% attrition vs",
    round(ot_impact$Attrition_Rate[ot_impact$OverTime == "No"], 1),
    "%\n")
cat("• Monitor employees with low job satisfaction (< 2)\n")
cat("• Consider retention programs for new hires (tenure < 2 years)\n")
cat("• Implement early warning system using top 5 predictors\n\n")

cat("7. MODEL DEPLOYMENT\n")
cat("-------------------\n")
cat("Best model: Random Forest (AUC:", round(auc(rf_roc), 3), ")\n")
cat("Model saved as: rf_model.rds\n")
cat("Can be deployed to score current employees monthly\n")

sink()

cat("\n✅ Report generated: HR_Attrition_Analysis_Report.txt")
cat("\n✅ High-risk employees saved to: high_risk_employees.csv")
cat("\n✅ Project completed successfully!\n")

# Save models
saveRDS(model_logistic, "logistic_model.rds")
saveRDS(model_rf, "rf_model.rds")
saveRDS(model_xgb, "xgb_model.rds")
saveRDS(final_xgb, "xgb_tuned_model.rds")
# =============================================================================
# END OF SCRIPT
# =============================================================================