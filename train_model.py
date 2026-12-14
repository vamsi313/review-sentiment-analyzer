"""Train TF-IDF + Logistic Regression, choose on validation, test once, save."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
LABELS = ["negative", "neutral", "positive"]


def evaluate(model, frame):
    """Compare predicted labels with the human labels in one prepared split."""
    predictions = model.predict(frame["review"])
    return {"accuracy": float(accuracy_score(frame["sentiment"], predictions)),
            "macro_f1": float(f1_score(frame["sentiment"], predictions, average="macro")),
            "per_class": classification_report(frame["sentiment"], predictions,
                                                labels=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(frame["sentiment"], predictions,
                                                  labels=LABELS).tolist()}


def train():
    """Learn from train, choose with validation, then measure the frozen choice on test."""
    start = time.monotonic()
    for split in ["train", "validation", "test"]:
        if not (DATA / f"{split}.csv").exists():
            raise FileNotFoundError("First run: python prepare_data.py")
    train_data = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    validation = pd.read_csv(DATA / "validation.csv", keep_default_na=False)
    print(f"Loaded {len(train_data):,} training and {len(validation):,} validation examples.", flush=True)

    candidates = []
    best_model = None
    best_f1 = -1
    # Three small experiments; test data is not used to pick a model.
    for strength in [0.5, 2.0, 4.0]:
        print(f"Training candidate C={strength}...", flush=True)
        model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                     max_features=60000, sublinear_tf=True)),
            ("classifier", LogisticRegression(C=strength, max_iter=1000,
                                               class_weight="balanced", random_state=42)),
        ])
        model.fit(train_data["review"], train_data["sentiment"])
        scores = evaluate(model, validation)
        candidates.append({"C": strength, "validation_accuracy": scores["accuracy"],
                           "validation_macro_f1": scores["macro_f1"]})
        print("Validation:", candidates[-1], flush=True)
        if scores["macro_f1"] > best_f1:
            best_model = model
            best_f1 = scores["macro_f1"]
            best_strength = strength

    # The official cleaned test split is opened only after model selection.
    test_data = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    test_scores = evaluate(best_model, test_data)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train_data), 1)), train_data["sentiment"])
    baseline_predictions = baseline.predict(np.zeros((len(test_data), 1)))

    features = best_model.named_steps["tfidf"].get_feature_names_out()
    classifier = best_model.named_steps["classifier"]
    top_words = {}
    for label, weights in zip(classifier.classes_, classifier.coef_):
        top_words[label] = features[np.argsort(weights)[-10:][::-1]].tolist()

    MODELS.mkdir(exist_ok=True)
    temporary = MODELS / "sentiment.tmp.joblib"
    joblib.dump(best_model, temporary, compress=3)
    model_path = MODELS / "sentiment.joblib"
    temporary.replace(model_path)
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "TF-IDF (words + two-word phrases) + Logistic Regression",
        "sklearn_version": sklearn.__version__, "selected_C": best_strength,
        "labels": LABELS, "train_rows": len(train_data),
        "validation_rows": len(validation), "test_rows": len(test_data),
        "candidates": candidates, "test": test_scores,
        "majority_baseline_accuracy": float(accuracy_score(test_data["sentiment"], baseline_predictions)),
        "majority_baseline_macro_f1": float(f1_score(test_data["sentiment"], baseline_predictions, average="macro")),
        "top_learned_terms": top_words,
        "training_seconds": round(time.monotonic() - start, 2),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset": json.loads((DATA / "source.json").read_text(encoding="utf-8")),
    }
    (MODELS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Held-out test:", json.dumps({"accuracy": test_scores["accuracy"],
                                        "macro_f1": test_scores["macro_f1"]}), flush=True)
    print("Saved models/sentiment.joblib and models/metrics.json", flush=True)
    return report


if __name__ == "__main__":
    train()
