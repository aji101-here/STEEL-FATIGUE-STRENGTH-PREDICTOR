# STEEL-FATIGUE-STRENGTH-PREDICTOR
Steel Fatigue is an important measure in determining the life of steel varying by their application. In this project, we will try designing the machine learning pipeline for the same, using physics informed domain knowledge.

### Project Overview

This project benchmarks baseline linear models against tree-based and gradient boosting ensembles to capture the non-linear relationships behind steel fatigue strength. It also investigates whether a pruned feature set can match the accuracy of a full-feature, log-transformed boosting model.

## Tech Stack & Tools

- **Language:** Python 3
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Visualization:** `matplotlib` (and `seaborn` if used in your notebook)
- **Dimensionality Reduction & Modeling:** `scikit-learn` (`PCA`, `DecisionTreeRegressor`, `RandomForestRegressor`, cross-validation utilities)
- **Gradient Boosting:** `XGBoost` (log-transformed target modeling)
- **Environment:** Jupyter Notebook

## Project Conclusion

1. **Model Performance:**
   - **Linear Regression (PCA):** Mean 5-Fold CV R² = **0.8026**. The dataset has strong non-linear relationships that a linear model misses.
   - **Decision Tree (reduced features):** Single split R² = **0.9681**, 5-Fold CV Mean R² = **~0.9612**.
   - **Random Forest (reduced features):** 5-Fold CV Mean R² = **0.9775**.
   - **XGBoost (log-transformed target):** 5-Fold CV Mean R² = **0.9830** (exponentiated `cross_val_predict` R² = **0.9849**).

2. **Feature Reduction Takeaway:**
   Dropping `Mn`, `P`, `S`, `Ni`, `dA`, `dB`, and `dC` still allowed a standard Random Forest to hit **0.9775** R²—barely behind the full-feature log-transformed XGBoost model (**0.9830**). The remaining features capture nearly all the predictive signal.

3. **LIMITATIONS AND FUTURE WORK[IF I WISH TO]:**
   - Compare errors in **MPa (RMSE/MAE)** rather than just R², since a 0.98 R² can still hide large percentage errors at the lower or upper extremes of fatigue strength.
   - Check the residual plot of `rf` to verify whether it handles high-strength steels as cleanly as the log-transformed XGBoost model.
