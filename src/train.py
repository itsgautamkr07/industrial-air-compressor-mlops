import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
from src.data_pipeline import build_preprocessing_pipeline
from src.features import FEATURE_SETS, RAW_FEATURES, TARGET_COL
def compute_metrics(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
def train_and_register():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    v1_train = pd.read_csv("data/processed/V1_train.csv")
    v2_train = pd.read_csv("data/processed/V2_train.csv")
    v1_val = pd.read_csv("data/processed/V1_validation.csv")
    v2_val = pd.read_csv("data/processed/V2_validation.csv")
    train_df = pd.concat([v1_train, v2_train], ignore_index=True)
    val_df = pd.concat([v1_val, v2_val], ignore_index=True)
    X_train, y_train = train_df[RAW_FEATURES], train_df[TARGET_COL]
    X_val, y_val = val_df[RAW_FEATURES], val_df[TARGET_COL]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Compressor_Abnormal_Operation_SET08")
    experiments = [
        ("LogisticRegression", "A_Original_8", LogisticRegression, [{"C": 1.0, "max_iter": 1000, "random_state": 42}]),
        ("LogisticRegression", "B_Thermal_Cooling", LogisticRegression, [{"C": 1.0, "max_iter": 1000, "random_state": 42}]),
        ("LogisticRegression", "C_All_Derived", LogisticRegression, [{"C": 1.0, "max_iter": 1000, "random_state": 42}]),
        (
            "RandomForest",
            "C_All_Derived",
            RandomForestClassifier,
            list(
                ParameterGrid(
                    {
                        "n_estimators": [100, 200],
                        "max_depth": [6, 10, None],
                        "min_samples_leaf": [1, 3],
                        "class_weight": [None, "balanced"],
                        "random_state": [42],
                    }
                )
            ),
        ),
        (
            "HistGradientBoosting",
            "C_All_Derived",
            HistGradientBoostingClassifier,
            list(
                ParameterGrid(
                    {
                        "max_iter": [100, 200],
                        "max_depth": [3, 5, None],
                        "learning_rate": [0.05, 0.1],
                        "random_state": [42],
                    }
                )
            ),
        ),
    ]
    best_val_f1 = -1.0
    best_pipeline = None
    best_meta = None
    baseline_pipeline = None
    all_runs = []
    for algo_name, feat_set_name, model_cls, param_list in experiments:
        feat_cols = FEATURE_SETS[feat_set_name]
        for idx, params in enumerate(param_list):
            run_name = f"{algo_name}_{feat_set_name}_cfg{idx+1}"
            with mlflow.start_run(run_name=run_name):
                mlflow.log_param("dataset_version", "V1+V2_Pooled")
                mlflow.log_param("feature_set", feat_set_name)
                mlflow.log_param("algorithm", algo_name)
                mlflow.log_params(params)
                pipe = Pipeline(
                    steps=[
                        ("preprocess", build_preprocessing_pipeline(feat_cols)),
                        ("model", model_cls(**params)),
                    ]
                )
                pipe.fit(X_train, y_train)
                val_preds = pipe.predict(X_val)
                metrics = compute_metrics(y_val, val_preds)
                mlflow.log_metric("val_macro_f1", metrics["macro_f1"])
                mlflow.log_metric("val_precision", metrics["precision"])
                mlflow.log_metric("val_recall", metrics["recall"])
                mlflow.log_metric("val_accuracy", metrics["accuracy"])
                mlflow.log_dict({"confusion_matrix": metrics["confusion_matrix"]}, "val_confusion_matrix.json")
                mlflow.sklearn.log_model(
                    pipe,
                    name="model",
                    serialization_format="cloudpickle",
                )
                record = {
                    "run_name": run_name,
                    "algorithm": algo_name,
                    "feature_set": feat_set_name,
                    "params": params,
                    **metrics,
                }
                all_runs.append(record)
                if algo_name == "LogisticRegression" and feat_set_name == "A_Original_8":
                    baseline_pipeline = pipe
                if metrics["macro_f1"] > best_val_f1:
                    best_val_f1 = metrics["macro_f1"]
                    best_pipeline = pipe
                    best_meta = record
    with mlflow.start_run(run_name=f"REGISTERED_{best_meta['run_name']}"):
        mlflow.log_param("selected_run", best_meta["run_name"])
        mlflow.log_param("algorithm", best_meta["algorithm"])
        mlflow.log_param("feature_set", best_meta["feature_set"])
        mlflow.log_metric("val_macro_f1", best_val_f1)
        mlflow.sklearn.log_model(
            best_pipeline,
            name="registered_model",
            registered_model_name="IndustrialCompressorShutdownModel",
            serialization_format="cloudpickle",
        )
    joblib.dump(baseline_pipeline, "models/baseline_logreg_pipeline.joblib")
    joblib.dump(best_pipeline, "models/final_model_pipeline.joblib")
    with open("reports/validation_results.json", "w") as f:
        json.dump({"best_model": best_meta, "all_runs": all_runs}, f, indent=2)
    print("\n=== Validation Selection Summary ===")
    print(f"Selected Model : {best_meta['run_name']}")
    print(f"Validation Macro F1: {best_val_f1:.4f}")
    print("Frozen model saved to: models/final_model_pipeline.joblib")
if __name__ == "__main__":
    train_and_register()
