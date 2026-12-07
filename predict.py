#!/usr/bin/env python3
"""Predict computer/laptop prices with the saved best model (Gradient Boosting).

  python predict.py --demo                 # predict 5 random rows from the dataset and compare
  python predict.py --csv my_specs.csv     # CSV with the same raw columns as the Kaggle file (price optional)
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from run_analysis import engineer

ROOT = Path(__file__).resolve().parent


def predict(raw: pd.DataFrame) -> pd.Series:
    bundle = joblib.load(ROOT / "models" / "best_model.joblib")
    raw = raw.copy()
    if "price" not in raw:          # engineer() expects the column to exist; it is dropped below
        raw["price"] = 0.0
    X = engineer(raw.drop(columns=[c for c in ["ID"] if c in raw])).drop(columns="price")[bundle["columns"]]
    return pd.Series(bundle["model"].predict(X), index=raw.index, name="predicted_price")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        df = pd.read_csv(ROOT / "data" / "computer_prices_all.csv").sample(5, random_state=1)
        out = pd.concat([df[["device_type", "brand", "cpu_model", "gpu_model", "ram_gb", "price"]], predict(df).round(2)], axis=1)
        out["abs_error"] = (out.price - out.predicted_price).abs().round(2)
        print(out.to_string())
    elif a.csv:
        df = pd.read_csv(a.csv)
        print(pd.concat([df, predict(df).round(2)], axis=1).to_string())
    else:
        ap.print_help()
