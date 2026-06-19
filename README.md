# Customer Churn Prediction Dashboard

An end-to-end customer-retention analytics project using the IBM Telco Customer Churn dataset. The repository combines SQL feature engineering, model comparison, XGBoost, SHAP explanations, and an interactive Streamlit dashboard.

## Business question

**Which customers are most likely to leave, and what signals drive that risk?**

ChurnScope treats the model as a prioritization tool for retention teams. It ranks likely churners while keeping business decisions, intervention costs, and treatment design outside the prediction layer.

## Technical workflow

1. Download the public IBM Telco dataset.
2. Load raw customer records into SQLite.
3. Build a modeling table with `sql/customer_features.sql`.
4. Compare logistic regression, random forest, and XGBoost on one stratified holdout set.
5. Select the champion by ROC-AUC and save reproducible artifacts.
6. Generate global SHAP importance for the XGBoost candidate, even when a simpler model wins.
7. Explore performance and score customer profiles in Streamlit.

## Skills demonstrated

- Python, pandas, scikit-learn, XGBoost, SHAP
- SQL and SQLite feature engineering
- Exploratory analysis and business metric selection
- Reproducible train/test evaluation
- Interactive Streamlit product development
- Responsible interpretation of predictive models

## Results

| Model | ROC-AUC | PR-AUC | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.844** | **0.668** | **0.805** | **0.619** |
| Random Forest | 0.834 | 0.639 | 0.764 | **0.619** |
| XGBoost | 0.833 | 0.647 | 0.535 | 0.582 |

Logistic regression wins the held-out ROC-AUC comparison, so it remains the deployed champion. XGBoost is retained as an explainable challenger and supplies the global SHAP analysis. This is intentional: model selection follows evidence rather than algorithm complexity.

## Project structure

```text
customer-churn-prediction/
├── app.py
├── train.py
├── requirements.txt
├── sql/customer_features.sql
├── src/data.py
├── src/model.py
├── tests/test_pipeline.py
└── artifacts/
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The trained artifacts are committed so the dashboard can launch immediately on Streamlit Community Cloud. The raw customer CSV and SQLite database remain excluded from Git.

## Evaluation design

The split is stratified because churn is imbalanced. ROC-AUC is the champion-selection metric because the business use case is ranking customers for limited outreach. PR-AUC, precision, recall, F1, and accuracy are also reported to prevent a single metric from hiding poor behavior.

For a production system, hyperparameter selection would occur inside cross-validation, probability calibration would be assessed, thresholds would be chosen from intervention economics, and subgroup monitoring would be added before deployment.

## Data source

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d). The source CSV is downloaded by `train.py` and is not committed to the repository.
