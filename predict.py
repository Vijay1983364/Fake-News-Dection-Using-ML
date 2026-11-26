from __future__ import annotations

import argparse
from pathlib import Path

import joblib


def predict_news(model_path: Path, title: str, text: str) -> None:
    model = joblib.load(model_path)
    combined_text = f"{title} {text}".strip()
    prediction = model.predict([combined_text])[0]
    probabilities = model.predict_proba([combined_text])[0]

    labels = list(model.classes_)
    confidence = {label: round(float(score), 4) for label, score in zip(labels, probabilities)}
    predicted_score = confidence[prediction]

    print("Prediction")
    print("==========")
    print(f"Label: {prediction}")
    print(f"Predicted label confidence: {predicted_score:.4f}")
    print(f"Confidence: {confidence}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a news article is fake or real.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/ml/model.joblib"),
        help="Path to the trained model file.",
    )
    parser.add_argument("--title", type=str, required=True, help="News headline.")
    parser.add_argument("--text", type=str, required=True, help="News body text.")
    args = parser.parse_args()
    predict_news(args.model, args.title, args.text)


if __name__ == "__main__":
    main()
