# src/data_pipeline.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.features import (
    FeatureEngineerTransformer,
    RAW_FEATURES,
    DERIVED_FEATURES,
    TARGET_COL,
    materialize_feature_store,
)


def split_60_20_20(df: pd.DataFrame, seed: int = 21):
    # Separate 20% locked test set first
    train_val_df, test_df = train_test_split(
        df, test_size=0.20, random_state=seed, stratify=df[TARGET_COL]
    )
    # Split remaining 80% into 60% train and 20% validation (0.25 of 0.80 = 0.20)
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, random_state=seed, stratify=train_val_df[TARGET_COL]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_preprocessing_pipeline(feature_cols):
    numeric_cols = [c for c in feature_cols if c != "standby_compressor"]
    binary_cols = ["standby_compressor"]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    bin_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("bin", bin_pipe, binary_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineerTransformer(selected_features=feature_cols)),
            ("column_preprocessing", col_transformer),
        ]
    )


def run_data_pipeline():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    v1 = pd.read_csv("data/raw/V1.csv")
    v2 = pd.read_csv("data/raw/V2.csv")

    v1_train, v1_val, v1_test = split_60_20_20(v1, seed=21)
    v2_train, v2_val, v2_test = split_60_20_20(v2, seed=21)

    v1_train.to_csv("data/processed/V1_train.csv", index=False)
    v1_val.to_csv("data/processed/V1_validation.csv", index=False)
    v1_test.to_csv("data/processed/V1_test.csv", index=False)

    v2_train.to_csv("data/processed/V2_train.csv", index=False)
    v2_val.to_csv("data/processed/V2_validation.csv", index=False)
    v2_test.to_csv("data/processed/V2_test.csv", index=False)

    print("Saved 6 split datasets to data/processed/:")
    for name, d in [
        ("V1_train", v1_train), ("V1_validation", v1_val), ("V1_test", v1_test),
        ("V2_train", v2_train), ("V2_validation", v2_val), ("V2_test", v2_test),
    ]:
        print(f"  {name}: {len(d)} rows")

    # Fit standalone preprocessor strictly on pooled training data
    pooled_train = pd.concat([v1_train, v2_train], ignore_index=True)
    all_cols = RAW_FEATURES + DERIVED_FEATURES
    fitted_preprocessor = build_preprocessing_pipeline(all_cols)
    fitted_preprocessor.fit(pooled_train[RAW_FEATURES])
    joblib.dump(fitted_preprocessor, "models/preprocessor.joblib")
    print("Fitted preprocessor saved to models/preprocessor.joblib")

    # Build reusable feature store
    materialize_feature_store()


if __name__ == "__main__":
    run_data_pipeline()