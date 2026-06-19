from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def download_dataset(destination: Path, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if force or not destination.exists():
        urlretrieve(DATA_URL, destination)
    return destination


def build_feature_table(csv_path: Path, database_path: Path, sql_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        raw.to_sql("customers", connection, if_exists="replace", index=False)
        features = pd.read_sql_query(sql_path.read_text(encoding="utf-8"), connection)
    return features
