"""Predict the final observed cycle of every engine in a raw FD001 CSV."""
from pathlib import Path
import argparse
import joblib
import pandas as pd
import sklearn
from preprocessing import columns, clean, audit, engineer, keys

BASE = Path(__file__).resolve().parents[1]

def load_csv(source):
    try:
        raw = pd.read_csv(source, low_memory=False)
    except (pd.errors.EmptyDataError, UnicodeError, pd.errors.ParserError):
        raise ValueError("Empty or invalid CSV. Choose a UTF-8 file with a header.") from None
    if raw.empty:
        raise ValueError("The CSV has no data rows.")
    missing = sorted(set(columns)-set(raw.columns))
    if missing:
        raise ValueError("Required columns missing: " + ", ".join(missing))
    raw = raw[columns].copy()
    for col in set(columns)-{"sensor_3","sensor_4"}:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    issues = audit(raw)
    prepared = clean(raw)
    return raw, prepared, issues

def forecast(prepared):
    # Only load the project's own trusted joblib files.
    folder = BASE / "Models"
    bundle = joblib.load(folder/"preprocessors.joblib")
    if sklearn.__version__ != bundle["sklearn"]:
        raise ValueError("Use scikit-learn " + bundle["sklearn"] + " to match the saved models.")
    last = engineer(prepared,bundle["keep"]).groupby("engine_id").tail(1)
    X = last[bundle["features"]]
    Z = bundle["scaler"].transform(X)
    output = last[keys].copy()
    for name,key,values in zip(bundle["names"],bundle["files"],[Z,X,Z,X]):
        model = joblib.load(folder/(key+".joblib"))
        output[name] = model.predict(values)
    return output.reset_index(drop=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path,nargs="?",default=BASE/"Prediction"/"sample_input.csv")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.csv.suffix.lower() != ".csv":
        parser.error("Please select a CSV file.")
    try:
        _,data,issues = load_csv(args.csv)
        predictions = forecast(data)
    except (ValueError,OSError) as error:
        parser.error(str(error))
    print(predictions.round(2).to_string(index=False))
    print("Regression in cycles. Class 1 means 30 cycles or fewer. Negative estimates are invalid.")
    if args.output:
        predictions.to_csv(args.output,index=False)
