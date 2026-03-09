from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

TOXIC_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
TEXT_COLUMN = "comment_text"
BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train binary toxicity classifier (TF-IDF + Logistic Regression).")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=BASE_DIR / "train.csv",
        help="Path to training CSV file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20_000,
        help="Number of rows sampled from train.csv for faster MVP training.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=BASE_DIR / "models/toxicity_tfidf_lr.pkl",
        help="Output path for serialized model pipeline.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=BASE_DIR / "models/model_metadata.json",
        help="Output path for metadata/metrics JSON.",
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame) -> None:
    required = [TEXT_COLUMN, *TOXIC_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_training_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    df = pd.read_csv(data_path)
    validate_columns(df)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    df["is_toxic"] = (df[TOXIC_COLUMNS].sum(axis=1) > 0).astype(int)
    return df


def build_pipeline(random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_model(model: Pipeline, x_val: pd.Series, y_val: pd.Series) -> dict[str, float]:
    y_pred = model.predict(x_val)
    y_proba = model.predict_proba(x_val)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, y_proba)),
    }


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    data_path = args.data_path.resolve()
    model_path = args.model_path.resolve()
    metadata_path = args.metadata_path.resolve()

    df = load_training_data(data_path)
    total_rows = len(df)
    sample_size = min(args.sample_size, total_rows)

    if sample_size < total_rows:
        sample_df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["is_toxic"],
            random_state=args.random_state,
        )
    else:
        sample_df = df.copy()

    x = sample_df[TEXT_COLUMN]
    y = sample_df["is_toxic"]

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    pipeline = build_pipeline(args.random_state)
    pipeline.fit(x_train, y_train)

    metrics = evaluate_model(pipeline, x_val, y_val)

    ensure_parent(model_path)
    ensure_parent(metadata_path)

    joblib.dump(pipeline, model_path)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "binary_toxicity_classification",
        "input_column": TEXT_COLUMN,
        "target_column": "is_toxic",
        "source_data": str(data_path),
        "rows_total_in_train_csv": int(total_rows),
        "rows_used_for_training_pipeline": int(sample_size),
        "class_distribution_used": {
            "toxic_ratio": float(y.mean()),
            "non_toxic_ratio": float(1 - y.mean()),
        },
        "split": {
            "train_size": int(len(x_train)),
            "validation_size": int(len(x_val)),
            "test_size_ratio": args.test_size,
            "random_state": args.random_state,
        },
        "model": {
            "pipeline": "TfidfVectorizer + LogisticRegression",
            "vectorizer_params": {
                "ngram_range": [1, 2],
                "min_df": 3,
                "max_df": 0.95,
                "max_features": 50_000,
                "sublinear_tf": True,
            },
            "classifier_params": {
                "solver": "liblinear",
                "class_weight": "balanced",
                "max_iter": 1_000,
                "random_state": args.random_state,
            },
        },
        "metrics": metrics,
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete.")
    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")
    print("Validation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
