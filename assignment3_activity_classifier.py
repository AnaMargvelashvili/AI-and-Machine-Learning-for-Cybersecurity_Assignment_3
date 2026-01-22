
import argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

def pick_label_column(df):
    for c in ["Label2", "Label", "Label1"]:
        if c in df.columns:
            return c
    raise ValueError("No label column found")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    label_col = pick_label_column(df)

    X = df.drop(columns=[label_col]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = LabelEncoder().fit_transform(df[label_col].astype(str))

    counts = pd.Series(y).value_counts()
    keep = counts[counts >= 2].index
    mask = pd.Series(y).isin(keep)
    X, y = X[mask], y[mask]

    if len(set(y)) < 2:
        raise ValueError("Not enough classes")

    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(Xtr, ytr)

    acc = accuracy_score(yte, model.predict(Xte))
    results = {"accuracy": float(acc), "classes": int(len(set(y)))}

    with open("results_activity.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved results_activity.json")

if __name__ == "__main__":
    main()
