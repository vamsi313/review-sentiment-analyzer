# Model card

## Purpose

Predict **Negative, Neutral or Positive** sentiment for short English review text as a beginner NLP learning project. The app supports one review and bounded CSV batches. People should inspect outputs before making important decisions.

## Model and training

- Pipeline: `TfidfVectorizer` → `LogisticRegression`.
- Features: words and adjacent two-word phrases; up to 60,000 vocabulary entries; terms need at least two training-document occurrences; sublinear term frequency.
- Text preprocessing: scikit-learn's default lowercasing/tokenization. No stemming or stop-word deletion, preserving useful terms such as `not`.
- Training: 92,596 prepared DynaSent v1.1 examples, human majority sentiment labels.
- Class imbalance: `class_weight="balanced"` adjusts training weights; it does not create new examples.
- Settings compared: `C = 0.5, 2.0, 4.0`; selected **2.0** using validation macro F1 on 1,741 examples.
- Maximum iterations: 1,000. Random seed: 42. Library: scikit-learn 1.9.0.
- Final model is the selected training-fitted pipeline; it is not refitted on validation or test.
- The saved model is loaded from a trusted local path. The app checks its recorded hash and library version. A matching hash is a consistency check, not proof that an externally supplied model is safe.

## Held-out evaluation

The test data was opened after choosing the setting. The test contains **1,667** examples after duplicate and source-review-group exclusions; see DATA_SOURCE.md. These figures come directly from `models/metrics.json`.

| Metric | Value |
|---|---:|
| Accuracy | **67.37%** |
| Macro F1 | **0.6731** |
| Weighted F1 | 0.6724 |
| Most-common-training-class baseline accuracy | 30.29% |
| Baseline macro F1 | 0.1550 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 0.6845 | 0.6161 | 0.6485 | 560 |
| Neutral | 0.6252 | 0.7861 | 0.6965 | 505 |
| Positive | 0.7216 | 0.6329 | 0.6743 | 602 |

Confusion matrix: rows are actual labels, columns are predicted labels.

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 345 | 121 | 94 |
| Neutral | 55 | 397 | 53 |
| Positive | 104 | 117 | 381 |

Correct predictions are on the diagonal: `(345 + 397 + 381) / 1667 = 67.37%`.

Validation macro F1 was 0.6550 for C=0.5, **0.6597 for C=2.0**, and 0.6498 for C=4.0. No test-based setting selection was used. Multiple later reruns of evaluation are verification of the frozen pipeline, not new independent experiments.

## Understanding a displayed score

The classifier supplies three class probabilities; the largest determines the prediction. The displayed **model score** is that largest value. It is not the measured accuracy, a guarantee of correctness or a separately calibrated confidence estimate.

Below 0.55, the app adds a manual-check note but **keeps the predicted class**. Neutral is selected only when Neutral has the largest class probability. Invalid inputs or texts with no known TF-IDF features are marked **Not analyzed** without a score.

## Limitations

- Training is mainly business/service review sentences, including crowd-written difficult examples. Retail products, Amazon/Flipkart, long reviews and other domains may perform differently.
- Intended for English. There is no reliable automatic language detector. Some non-English input can share familiar words and still receive an unreliable prediction.
- Word and two-word features have limited understanding of long-distance negation, mixed feelings, sarcasm, irony and context.
- Mixed/no-majority training labels were excluded; a mixed review may still receive one of the three labels.
- Human labels can be ambiguous and reflect annotation bias. Vocabulary may reflect social and domain biases in the source data.
- Source review separation reduces one type of leakage but does not eliminate every shared topic or paraphrase.
- Aggregate scores do not establish per-product, demographic, language or platform reliability. No fairness or probability-calibration study was performed.
- No scraping, fake-review detection, topic extraction, live monitoring, factual verification or business recommendation engine is implemented.

## Files and reproducibility

Run `prepare_data.py`, then `train_model.py` using the pinned dependencies. Source revision, dataset checksum, selected parameters, metrics and model checksum are recorded in JSON. Exact floating-point results can vary with underlying numerical libraries or machines.

The application makes no external inference call and does not save uploaded reviews to application files. Initial dataset acquisition and installing dependencies require internet access.
