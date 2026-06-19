from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


TARGET = "churn"
CATEGORICAL = ["partner", "dependents", "phone_service", "internet_service", "online_security", "tech_support", "contract", "paperless_billing", "payment_method"]
NUMERIC = ["senior_citizen", "tenure", "monthly_charges", "total_charges", "service_count", "monthly_to_total_ratio"]
FEATURES = NUMERIC + CATEGORICAL


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)], verbose_feature_names_out=False)


def candidates(random_state: int = 42) -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=4, class_weight="balanced", n_jobs=-1, random_state=random_state),
        "XGBoost": XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.045, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", n_jobs=-1, random_state=random_state),
    }


def metric_row(name: str, y_true: pd.Series, probability: np.ndarray) -> dict[str, float | str]:
    prediction = (probability >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "accuracy": accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
    }


def train_and_save(features: pd.DataFrame, artifact_dir: Path, random_state: int = 42) -> pd.DataFrame:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    X = features[FEATURES].copy()
    y = features[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.22, stratify=y, random_state=random_state)

    trained: dict[str, Pipeline] = {}
    metrics: list[dict[str, float | str]] = []
    for name, estimator in candidates(random_state).items():
        pipeline = Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        metrics.append(metric_row(name, y_test, probability))
        trained[name] = pipeline

    metrics_frame = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    champion_name = str(metrics_frame.iloc[0]["model"])
    champion = trained[champion_name]
    joblib.dump(champion, artifact_dir / "champion.joblib")
    metrics_frame.to_csv(artifact_dir / "model_metrics.csv", index=False)

    test_sample = X_test.copy()
    test_sample["actual_churn"] = y_test.values
    test_sample["predicted_probability"] = champion.predict_proba(X_test)[:, 1]
    test_sample.to_csv(artifact_dir / "evaluation_sample.csv", index=False)

    defaults = {column: float(X_train[column].median()) for column in NUMERIC}
    defaults.update({column: str(X_train[column].mode().iloc[0]) for column in CATEGORICAL})
    (artifact_dir / "feature_defaults.json").write_text(json.dumps(defaults, indent=2), encoding="utf-8")

    # Explain the XGBoost candidate even when a simpler model wins the leaderboard.
    # This keeps champion selection honest while still demonstrating tree SHAP.
    explanation_model = trained["XGBoost"]
    joblib.dump(explanation_model, artifact_dir / "xgboost_candidate.joblib")
    if explanation_model:
        preprocessor = explanation_model.named_steps["preprocessor"]
        transformed = preprocessor.transform(X_test.iloc[:500])
        explainer = shap.TreeExplainer(explanation_model.named_steps["model"])
        values = np.asarray(explainer.shap_values(transformed))
        if values.ndim == 3:
            values = values[:, :, 1]
        importance = pd.DataFrame({"feature": preprocessor.get_feature_names_out(), "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
        importance.to_csv(artifact_dir / "shap_importance.csv", index=False)
    return metrics_frame
