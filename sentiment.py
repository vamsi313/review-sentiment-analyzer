"""Small, reusable prediction and CSV functions. This file does not build the UI."""
from pathlib import Path
import csv
import hashlib
import io
import json

import joblib
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
LABELS = ["Negative", "Neutral", "Positive"]
MAX_REVIEW_LENGTH = 5000
MAX_CSV_ROWS = 1000
MAX_FILE_BYTES = 2 * 1024 * 1024
RESULT_COLUMNS = ["predicted_sentiment", "model_score", "analysis_note"]


def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError("The model is not trained yet. Run python train_model.py first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_model():
    """Load only the model created inside this project, never an uploaded model file."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("The model is not trained yet. Run python train_model.py first.")
    report = load_metrics()
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("The saved model is damaged or does not match its report. Train it again.")
    if report["sklearn_version"] != sklearn.__version__:
        raise ValueError("The model needs its original scikit-learn version. Install requirements.txt or retrain.")
    return joblib.load(MODEL_PATH)


def validate_review(value):
    """Return usable trimmed text, or explain why this review cannot be analyzed."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Please enter a review containing some words.")
    text = value.strip()
    if len(text) > MAX_REVIEW_LENGTH:
        raise ValueError(f"Please keep each review within {MAX_REVIEW_LENGTH:,} characters.")
    if not any(character.isalpha() for character in text):
        raise ValueError("Please enter words, rather than only numbers, punctuation or emoji.")
    return text


def analyze_reviews(model, reviews):
    """Predict a batch, keeping an explicit result for blank or unsupported rows."""
    results = []
    valid_texts = []
    positions = []
    for value in reviews:
        row = {"predicted_sentiment": "Not analyzed", "model_score": None, "analysis_note": ""}
        try:
            text = validate_review(value)
            # Keep the original row position, even when some other rows are skipped.
            positions.append(len(results))
            valid_texts.append(text)
        except ValueError as error:
            row["analysis_note"] = str(error)
        results.append(row)

    if valid_texts:
        # The saved pipeline uses the very same TF-IDF learned during training.
        probabilities = model.predict_proba(valid_texts)
        # Count nonzero learned features (words and phrases) in each input.
        known_terms = model.named_steps["tfidf"].transform(valid_texts).getnnz(axis=1)
        for position, scores, feature_count in zip(positions, probabilities, known_terms):
            if feature_count == 0:
                results[position]["analysis_note"] = "No familiar words were found. Try a complete English review."
                continue
            best = int(scores.argmax())
            score = float(scores[best])
            # classes_ maps probability positions to the actual trained labels.
            results[position] = {
                "predicted_sentiment": model.classes_[best].title(),
                "model_score": round(score, 4),
                "analysis_note": "Low model score; check manually." if score < 0.55 else "Analyzed",
            }
    return pd.DataFrame(results, columns=RESULT_COLUMNS)


def read_review_csv(content):
    """Read UTF-8 CSV with one review column and useful, bounded error messages."""
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("Please upload a CSV no larger than 2 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Please save the CSV using UTF-8 encoding and upload it again.") from None
    if "\x00" in text:
        raise ValueError("This does not look like a text CSV file.")
    try:
        # A long review should get a row-level message, not hit csv's smaller default field limit.
        csv.field_size_limit(MAX_FILE_BYTES)
        reader = csv.reader(io.StringIO(text), strict=True)
        headers = next(reader, [])
        normalized = [name.strip().casefold() for name in headers]
        if any(not name for name in normalized):
            raise ValueError("Please give every CSV column a name.")
        if len(normalized) != len(set(normalized)):
            raise ValueError("CSV column names must be unique.")
        if normalized.count("review") != 1:
            raise ValueError("The CSV must contain one column named review.")
        if any(column in normalized for column in RESULT_COLUMNS):
            raise ValueError("Upload the original CSV without predicted_sentiment, model_score or analysis_note columns.")
        rows = []
        for row in reader:
            if not row:  # Ignore completely empty lines; quoted empty cells are kept.
                continue
            if len(row) != len(headers):
                raise ValueError("Every CSV row must have the same number of columns as the header.")
            rows.append(row)
            if len(rows) > MAX_CSV_ROWS:
                raise ValueError(f"Please upload at most {MAX_CSV_ROWS:,} reviews at a time.")
        if not rows:
            raise ValueError("The CSV has a header but no review rows.")
        # Keep the other columns, while standardising the selected review column.
        names = list(headers)
        names[normalized.index("review")] = "review"
        return pd.DataFrame(rows, columns=names)
    except csv.Error:
        raise ValueError("The CSV could not be read. Check its commas and quoted values.") from None


def export_csv(frame):
    """Protect text cells that spreadsheet programs could interpret as formulas."""
    def safe_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    safe = frame.copy()
    for column in safe.columns:
        safe[column] = safe[column].map(safe_cell)
    safe.columns = [safe_cell(name) for name in safe.columns]
    return safe.to_csv(index=False).encode("utf-8-sig")
