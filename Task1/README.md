# Telco Churn ML Pipeline

## 1. Objective
The primary objective of this project is to build a reusable, production-ready machine learning pipeline capable of predicting customer churn in the telecommunications industry. This entails ingesting raw data, applying robust preprocessing techniques, training a classification model, optimizing hyperparameters, and persisting the final pipeline for deployment.

## 2. Methodology / Approach
The solution leverages an end-to-end `scikit-learn` Pipeline to ensure reproducibility and prevent data leakage:
*   **Preprocessing:** We utilized a `ColumnTransformer` to handle different feature types simultaneously.
    *   *Numeric Features:* Missing values are imputed using the median, followed by feature scaling via `StandardScaler`.
    *   *Categorical Features:* Missing values are imputed with a constant, followed by one-hot encoding using `OneHotEncoder` (configured to ignore unknown categories).
*   **Modeling:** A `RandomForestClassifier` was integrated into the pipeline to capture complex, non-linear relationships.
*   **Hyperparameter Tuning:** We employed `GridSearchCV` to systematically search and identify the optimal parameters for the classifier (e.g., number of estimators and maximum depth) directly through the pipeline structure.

## 3. Key Results
*   **Accuracy:** 80.20%
*   **F1-Score (Churn):** 0.58
*   **Artifact:** The finalized, fully-trained pipeline has been exported and saved as `churn_pipeline.pkl`, ready for immediate inference on new data.
