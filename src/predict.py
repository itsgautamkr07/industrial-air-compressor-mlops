import argparse
import joblib
import pandas as pd
from src.features import RAW_FEATURES, ID_COL
def main():
    parser = argparse.ArgumentParser(description="Batch inference for Industrial Air Compressor")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    model = joblib.load("models/final_model_pipeline.joblib")
    preds = model.predict(df[RAW_FEATURES]).astype(int)
    out_df = pd.DataFrame({
        ID_COL: df[ID_COL],
        "prediction": preds,
    })
    out_df.to_csv(args.output, index=False)
    print(f"Saved {len(out_df)} predictions to {args.output}")
if __name__ == "__main__":
    main()
