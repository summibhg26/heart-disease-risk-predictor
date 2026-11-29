"""Train the heart disease risk model and save the artifacts used by app.py.

Usage:
    python train.py                         # Logistic Regression (default, explainable in the app)
    python train.py --model random_forest   # best CV F1 in the notebook, but no factor breakdown in the app
    python train.py --data path/to/heart.csv

Outputs (in models/):
    heart_pipeline.pkl   preprocessing + classifier in one sklearn Pipeline
    meta.pkl             values the app needs (mean cholesterol used for imputation)
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent
NUM_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CAT_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
BIN_COLS = ["FastingBS", "Chol_missing"]

MODELS = {
    "logistic_regression": ("Logistic Regression", lambda: LogisticRegression(max_iter=1000)),
    "knn": ("KNN (k=9)", lambda: KNeighborsClassifier(n_neighbors=9)),
    "svm": ("SVM (RBF)", lambda: SVC(random_state=42)),
    "random_forest": ("Random Forest", lambda: RandomForestClassifier(n_estimators=300, random_state=42)),
}


def clean(df: pd.DataFrame):
    """Replace impossible zeros with the mean of valid values. Returns (df, cholesterol mean)."""
    df = df.copy()
    chol_mean = df.loc[df["Cholesterol"] != 0, "Cholesterol"].mean()
    # Flag unrecorded cholesterol BEFORE imputing; the flag itself is informative.
    df["Chol_missing"] = (df["Cholesterol"] == 0).astype(int)
    df["Cholesterol"] = df["Cholesterol"].replace(0, chol_mean).round(2)

    bp_mean = df.loc[df["RestingBP"] != 0, "RestingBP"].mean()
    df["RestingBP"] = df["RestingBP"].replace(0, bp_mean).round(2)
    return df, chol_mean


def make_pipe(clf) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("bin", "passthrough", BIN_COLS),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "data" / "heart.csv"))
    parser.add_argument("--model", choices=MODELS, default="logistic_regression",
                        help="Model to save as the final pipeline")
    parser.add_argument("--out", default=str(ROOT / "models"))
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found at {data_path}. See data/README.md for where to get heart.csv.")

    df, chol_mean = clean(pd.read_csv(data_path))
    X, y = df.drop("HeartDisease", axis=1), df["HeartDisease"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"{'Model':20s} {'CV F1':>14s}   test acc   test F1")
    for _, (name, factory) in MODELS.items():
        pipe = make_pipe(factory())
        cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1")
        pred = pipe.fit(X_train, y_train).predict(X_test)
        print(f"{name:20s} {cv.mean():.3f} ± {cv.std():.3f}   "
              f"{accuracy_score(y_test, pred):.3f}      {f1_score(y_test, pred):.3f}")

    name, factory = MODELS[args.model]
    final = make_pipe(factory()).fit(X, y)  # refit on all data for the deployed model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out / "heart_pipeline.pkl")
    joblib.dump({"chol_mean": chol_mean}, out / "meta.pkl")
    print(f"\nSaved {name} pipeline to {out}/")


if __name__ == "__main__":
    main()
