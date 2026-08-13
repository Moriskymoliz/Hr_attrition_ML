# HR Employee Attrition Prediction

An end-to-end machine learning project that predicts employee attrition using HR data, enabling HR teams to identify at-risk employees and act on retention **before** they leave.

## Problem

Employee turnover is costly and often reactive — HR teams typically only find out an employee is a flight risk when they resign. This project builds a predictive model that flags attrition risk in advance, using historical HR data, so retention efforts can be targeted rather than blanket.

## Dataset

- **Source:** IBM HR Analytics Employee Attrition dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`)
- **Size:** 1,470 employees
- **Target variable:** `Attrition` (Yes/No) — 16.1% overall attrition rate
- **Key features:** Age, MonthlyIncome, OverTime, JobSatisfaction, YearsAtCompany, Department, and other HR/demographic variables

## Approach

1. **Data cleaning & preprocessing** — engineered derived features including age groups, tenure groups, annual income, and a composite satisfaction score (average of job satisfaction and work-life balance); converted categorical variables (OverTime, Attrition) to binary/factor form for modeling; split data 80/20 into train/test sets with a fixed seed for reproducibility
2. **Exploratory analysis** — examined attrition patterns across departments, overtime status, age groups, and tenure, plus a full correlation matrix of numeric features
3. **Modeling** — trained and compared three models:
   - Logistic Regression (baseline) — Age, MonthlyIncome, YearsAtCompany, OverTime, JobSatisfaction
   - Random Forest (100 trees) — same features plus Department
   - XGBoost, including a hyperparameter-tuned variant (grid search over max depth, learning rate, subsample, column sample, and min child weight, validated via 5-fold cross-validation)
4. **Evaluation** — compared models on accuracy, sensitivity, specificity, and AUC via confusion matrices and ROC curves, selecting the best-performing model for deployment
5. **Deployment** — built an interactive Shiny dashboard for HR teams covering exploratory data analysis, model performance, feature importance, risk scoring, and individual employee predictions, plus a rule-based AI assistant for natural-language queries about attrition drivers

## Results

Of 1,470 employees, **166 are flagged as high-risk** for attrition. Attrition is highest in **Sales (~20.5%)**, followed by **HR (~19%)** and **R&D (~14%)**.

| Model | Accuracy | AUC | Notes |
|---|---|---|---|
| Logistic Regression | 0.771 | 0.771 | Baseline |
| Random Forest | 0.732 | 0.732 | |
| **XGBoost** | **0.880** | **0.880** | Best-performing model — used for deployment |

**Top predictors of attrition** (Random Forest feature importance), from strongest to weakest: **MonthlyIncome, Age, YearsAtCompany, JobSatisfaction, OverTime**. Compensation and tenure-related factors were the most influential signals, with overtime and job satisfaction also contributing meaningfully.

## Dashboard

The project includes an interactive dashboard with the following views:

- **Dashboard Overview** — headline metrics (total employees, attrition rate, high-risk count)
- **Exploratory Data Analysis** — attrition patterns by department and other variables
- **Model Performance** — accuracy/AUC comparison across all three models
- **Feature Importance** — ranked drivers of attrition
- **Risk Analysis** — attrition risk breakdown
- **High-Risk Employees** — list of employees currently flagged as high-risk
- **Predict New Employee** — score a new/hypothetical employee's attrition risk
- **AI Assistant** — natural-language querying of the model and results

[Add a screenshot or GIF of the dashboard here for visual impact]

## Repository Structure

```
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Raw dataset
├── attrition.R                              # Main analysis, modeling & hyperparameter tuning script
├── app.R                                    # Shiny dashboard + AI assistant (add if filename differs)
├── logistic_model.rds                       # Saved logistic regression model
├── rf_model.rds                              # Saved random forest model
├── xgb_model.rds                             # Saved XGBoost model
├── xgb_tuned_model.rds                       # Tuned XGBoost variant (best — 88% accuracy)
```

> **Known issue:** `attrition.R` saves models as `logistic_model.rds`, `rf_model.rds`, `xgb_model.rds`, and `xgb_tuned_model.rds`, but `app.R` looks for `model_rf.rds`, `model_logistic.rds`, and `model_xgb.rds`. Rename the saved files (or update the `*_FILE` constants at the top of `app.R`) so the dashboard loads your actual trained models instead of silently retraining fresh ones at startup.

## How to Run

```r
# Clone the repo
git clone https://github.com/Moriskymoliz/Hr_attrition_ML.git
cd Hr_attrition_ML

# 1. Run the analysis & train/save the models
source("attrition.R")

# 2. Launch the dashboard (in R/RStudio)
shiny::runApp("app.R")
```

**Requirements:** R with the following packages:
`tidyverse`, `caret`, `randomForest`, `xgboost`, `pROC`, `corrplot`, `reshape2` (for `attrition.R`), plus `shiny`, `shinydashboard`, `plotly`, `DT` (for `app.R`)

```r
install.packages(c("tidyverse", "caret", "randomForest", "xgboost", "pROC",
                    "corrplot", "reshape2", "shiny", "shinydashboard", "plotly", "DT"))
```

## Next Steps

- [ ] Fix the model filename mismatch between `attrition.R` and `app.R` (see Known Issue above)
- [ ] Add a live/hosted demo link for the dashboard
- [ ] Expand the AI Assistant's query coverage beyond rule-based matching
- [ ] Add automated retraining as new HR data comes in

## Author

**Maurice Odhiambo**
[LinkedIn](https://www.linkedin.com/in/maurice-odhiambo/) · [GitHub](https://github.com/Moriskymoliz)
