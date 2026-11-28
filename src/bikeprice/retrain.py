from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

from bikeprice.clean_rows import clean_rows
from bikeprice.clean_columns import clean_columns
from bikeprice.features import create_pipeline


ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
LATER_PATH = ROOT / "data" / "raw" / "later.csv"

TARGET = "resale_thousand_rs"
FEATURES = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owners",
    "service_records",
    "accidents",
    "brand_tier",
    "city_zone",
]

V1_RUN_ID = "af541dcb1eb54672845f3f3d120f8065"


def clean(df):
    df = clean_rows(df)
    df = clean_columns(df)
    return df.dropna(subset=[TARGET]).copy()


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("mp295-bike-price-stage4")

    # Load v1 from its existing MLflow run artifact
    v1 = mlflow.sklearn.load_model(f"runs:/{V1_RUN_ID}/model")

    # Prepare original cleaned training data
    train_df = clean(pd.read_csv(TRAIN_PATH))

    # Sort later data chronologically, then split 70% / 30%
    later = pd.read_csv(LATER_PATH)
    later["date"] = pd.to_datetime(later["date"], errors="coerce")
    later = later.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    split_at = int(len(later) * 0.70)
    later_train = clean(later.iloc[:split_at].copy())
    later_test = clean(later.iloc[split_at:].copy())

    # V2 training data = cleaned original train + first 70% of later data
    v2_train = pd.concat([train_df, later_train], ignore_index=True)
    X_train = v2_train[FEATURES]
    y_train = v2_train[TARGET]

    # Evaluate both models on the same final 30% holdout
    X_test = later_test[FEATURES]
    y_test = later_test[TARGET]

    v1_mae = mean_absolute_error(y_test, v1.predict(X_test))

    v2 = create_pipeline(
        RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        )
    )
    v2.fit(X_train, y_train)
    v2_mae = mean_absolute_error(y_test, v2.predict(X_test))

    improvement_pct = ((v1_mae - v2_mae) / v1_mae) * 100
    qualifies = v2_mae <= v1_mae * 0.90

    print(f"V1 holdout MAE: {v1_mae:.4f}")
    print(f"V2 holdout MAE: {v2_mae:.4f}")
    print(f"MAE improvement: {improvement_pct:.2f}%")
    print("V2 qualifies for promotion:", qualifies)

    with mlflow.start_run(run_name="v2-retrain-evaluation") as run:
        mlflow.log_param("v1_run_id", V1_RUN_ID)
        mlflow.log_param("later_train_rows_before_cleaning", split_at)
        mlflow.log_param("later_test_rows_before_cleaning", len(later) - split_at)
        mlflow.log_param("v2_n_estimators", 300)
        mlflow.log_param("v2_max_depth", "None")
        mlflow.log_metric("v1_holdout_mae", v1_mae)
        mlflow.log_metric("v2_holdout_mae", v2_mae)
        mlflow.log_metric("mae_improvement_pct", improvement_pct)
        mlflow.log_metric("v2_qualifies_for_promotion", int(qualifies))

        mlflow.sklearn.log_model(v2, artifact_path="model")

        print("V2 MLflow run ID:", run.info.run_id)


if __name__ == "__main__":
    main()