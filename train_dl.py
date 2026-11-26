from __future__ import annotations

import argparse
from pathlib import Path

import json
import pickle

import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from utils import load_dataset, save_metrics


def build_model(vocab_size: int, max_len: int) -> models.Model:
    model = models.Sequential(
        [
            layers.Embedding(vocab_size, 128, input_length=max_len),
            layers.Bidirectional(layers.LSTM(64)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--max-words", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_dataset(args.train)
    x_test, y_test = load_dataset(args.test)

    tokenizer = Tokenizer(num_words=args.max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_train)

    train_seq = tokenizer.texts_to_sequences(x_train)
    test_seq = tokenizer.texts_to_sequences(x_test)

    x_train_pad = pad_sequences(train_seq, maxlen=args.max_len, padding="post", truncating="post")
    x_test_pad = pad_sequences(test_seq, maxlen=args.max_len, padding="post", truncating="post")

    model = build_model(args.max_words, args.max_len)
    model.fit(
        x_train_pad,
        np.array(y_train),
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        verbose=1,
    )

    preds = (model.predict(x_test_pad).ravel() >= 0.5).astype(int)

    model.save(outdir / "model.keras")
    with open(outdir / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    with open(outdir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"max_len": args.max_len, "max_words": args.max_words}, f)

    report_path = Path("reports") / "dl_metrics.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_metrics(str(report_path), y_test, preds, "bilstm")

    print(f"Saved model to {outdir / 'model.keras'}")
    print(f"Saved tokenizer to {outdir / 'tokenizer.pkl'}")
    print(f"Saved config to {outdir / 'config.json'}")
    print(f"Saved metrics to {report_path}")


if __name__ == "__main__":
    main()
