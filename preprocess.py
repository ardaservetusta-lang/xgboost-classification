

import pandas as pd
import numpy as np


FEATURE_ORDER = ["x1", "x2", "x3", "x4"]

TRAIN_MEDIAN = {
    "x1": -0.0063448448,
    "x2":  29.7234666587,
    "x3":  2472.0620640621,
    "x4":  0.5114326911,
}

TRAIN_MEAN = {
    "x1": -0.0065069374,
    "x2":  18.5719890178,
    "x3":  2501.1389032882,
    "x4":  0.5052829814,
}

TRAIN_STD = {
    "x1": 0.7462335953,
    "x2": 747.8864499096,
    "x3": 1451.7384178440,
    "x4": 0.2852845322,
}


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    for col in FEATURE_ORDER:
        if col not in df.columns:
            df[col] = np.nan
    df = df[FEATURE_ORDER]

    for col in FEATURE_ORDER:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    for col in FEATURE_ORDER:
        df[col] = df[col].fillna(TRAIN_MEDIAN[col])

    for col in FEATURE_ORDER:
        df[col] = (df[col] - TRAIN_MEAN[col]) / TRAIN_STD[col]

    df = df.astype(np.float64)

    return df

if __name__ == "__main__":
    INPUT_FILE  = "X_test.csv"
    OUTPUT_FILE = "X_test_preprocessed.csv"

    print(f"Reading {INPUT_FILE} ...")
    raw = pd.read_csv(INPUT_FILE)
    print(f"  Input shape : {raw.shape}")

    processed = preprocess(raw)
    print(f"  Output shape: {processed.shape}")

    processed.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}.")
