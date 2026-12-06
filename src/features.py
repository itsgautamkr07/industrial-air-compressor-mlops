# src/features.py
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "discharge_pressure",
    "motor_temperature",
    "vibration",
    "duty_cycle",
    "days_since_service",
    "filter_pressure_drop",
    "cooling_airflow",
    "standby_compressor",
]

DERIVED_FEATURES = [
    "thermal_load",
    "cooling_stress",
    "maintenance_age",
    "filter_stress",
]

FEATURE_SETS = {
    "A_Original_8": RAW_FEATURES,
    "B_Thermal_Cooling": RAW_FEATURES + ["thermal_load", "cooling_stress"],
    "C_All_Derived": RAW_FEATURES + DERIVED_FEATURES,
}

TARGET_COL = "unscheduled_stop"
ID_COL = "record_id"


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Identical feature calculation function used in training, feature store, and inference."""
    out = df.copy()
    out["thermal_load"] = out["motor_temperature"] * (out["duty_cycle"] / 100.0)
    out["cooling_stress"] = out["motor_temperature"] / (out["cooling_airflow"] + 1.0)
    out["maintenance_age"] = out["vibration"] * np.log1p(out["days_since_service"])
    out["filter_stress"] = out["filter_pressure_drop"] * out["discharge_pressure"]
    return out


class FeatureEngineerTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, selected_features=None):
        self.selected_features = selected_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        enriched = compute_derived_features(X)
        cols = self.selected_features if self.selected_features is not None else (RAW_FEATURES + DERIVED_FEATURES)
        return enriched[cols]


def materialize_feature_store():
    os.makedirs("data/feature_store", exist_ok=True)
    splits = {}
    for name in ["V1_train", "V1_validation", "V1_test", "V2_train", "V2_validation", "V2_test"]:
        path = f"data/processed/{name}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["dataset_version"] = name.split("_")[0]
            df["split"] = name.split("_")[1]
            splits[name] = df

    combined = pd.concat(splits.values(), ignore_index=True)
    enriched = compute_derived_features(combined)
    ordered_cols = [ID_COL, "dataset_version", "split"] + RAW_FEATURES + DERIVED_FEATURES + [TARGET_COL]
    feature_store_df = enriched[ordered_cols]

    out_path = "data/feature_store/compressor_feature_store.csv"
    feature_store_df.to_csv(out_path, index=False)
    print(f"Feature store saved to {out_path} | Shape: {feature_store_df.shape}")
    return feature_store_df


if __name__ == "__main__":
    materialize_feature_store()