from pathlib import Path

import pandas as pd

from src.data import build_feature_table


def test_sql_feature_table(tmp_path: Path) -> None:
    row = {
        "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 12,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "One year", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0, "TotalCharges": "600", "Churn": "No",
    }
    csv_path = tmp_path / "customers.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    sql_path = Path(__file__).parents[1] / "sql" / "customer_features.sql"
    features = build_feature_table(csv_path, tmp_path / "test.db", sql_path)
    assert features.loc[0, "service_count"] == 4
    assert features.loc[0, "churn"] == 0
    assert features.loc[0, "monthly_to_total_ratio"] == 50 / 600
