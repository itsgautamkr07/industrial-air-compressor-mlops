# src/evaluate.py
import json
import joblib
import pandas as pd
from src.features import RAW_FEATURES, TARGET_COL
from src.train import compute_metrics


def evaluate_locked_tests():
    v1_test = pd.read_csv("data/processed/V1_test.csv")
    v2_test = pd.read_csv("data/processed/V2_test.csv")
    pooled_test = pd.concat([v1_test, v2_test], ignore_index=True)

    baseline_model = joblib.load("models/baseline_logreg_pipeline.joblib")
    final_model = joblib.load("models/final_model_pipeline.joblib")

    datasets = {
        "V1_Locked_Test": v1_test,
        "V2_Locked_Test": v2_test,
        "Pooled_Locked_Test": pooled_test,
    }
    models = {
        "Baseline_LogisticRegression": baseline_model,
        "Selected_Best_Model": final_model,
    }

    rows = []
    detailed = {}
    for model_name, clf in models.items():
        detailed[model_name] = {}
        for ds_name, df in datasets.items():
            preds = clf.predict(df[RAW_FEATURES])
            m = compute_metrics(df[TARGET_COL], preds)
            detailed[model_name][ds_name] = m
            rows.append(
                {
                    "Model": model_name,
                    "Dataset": ds_name,
                    "Macro_F1": round(m["macro_f1"], 4),
                    "Precision": round(m["precision"], 4),
                    "Recall": round(m["recall"], 4),
                    "Accuracy": round(m["accuracy"], 4),
                    "Confusion_Matrix": str(m["confusion_matrix"]),
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv("reports/model_comparison.csv", index=False)
    with open("reports/locked_test_evaluation.json", "w") as f:
        json.dump(detailed, f, indent=2)

    print("\n=== Locked Test Set Evaluation ===")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    evaluate_locked_tests()