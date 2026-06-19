from pathlib import Path

from src.data import build_feature_table, download_dataset
from src.model import train_and_save


ROOT = Path(__file__).resolve().parent


def main() -> None:
    csv_path = download_dataset(ROOT / "data" / "telco_customer_churn.csv")
    features = build_feature_table(csv_path, ROOT / "data" / "churn.db", ROOT / "sql" / "customer_features.sql")
    metrics = train_and_save(features, ROOT / "artifacts")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
