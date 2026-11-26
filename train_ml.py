from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from utils import load_dataset, save_metrics


def build_model(max_features: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--max-features", type=int, default=30000)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_dataset(args.train)
    x_test, y_test = load_dataset(args.test)

    model = build_model(args.max_features)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    joblib.dump(model, outdir / "model.joblib")

    report_path = Path("reports") / "ml_metrics.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_metrics(str(report_path), y_test, preds, "tfidf_logreg")

    print(f"Saved model to {outdir / 'model.joblib'}")
    print(f"Saved metrics to {report_path}")


if __name__ == "__main__":
    main()
