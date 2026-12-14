# Review Sentiment Analyzer

A small **Python + Streamlit + machine learning** project that predicts whether an English customer review is **Positive, Negative, or Neutral**.

Type one review, or upload a CSV to see sentiment counts and download the results. The classifier is trained locally; it does not ask Gemini to produce an answer.

## Start the app

On this computer, double-click **START_APP.cmd** in this folder. Then open:

**http://localhost:8501**

Keep the terminal window open while using the app. Press **Ctrl+C** in that window to stop it. If it is already running, simply use the existing browser tab.

The trained model is already included in `models/`, so normal use does not require downloading data or training again.

## Set up on another computer

Install Python 3.13, open PowerShell in this folder, and run:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
```

You do not need to activate the virtual environment. These commands explicitly use its Python. The saved model requires the scikit-learn version pinned in `requirements.txt`.

## What you can do

| Page | Purpose |
|---|---|
| Analyze a review | Enter a review and get a sentiment and model score |
| Analyze CSV | Upload reviews, see a chart, filter results and download all rows |
| Model report | See measured accuracy, macro F1, per-class results and confusion matrix |
| How it works | Read the short training and prediction workflows |

CSV requirements: UTF-8 encoding, a `review` column, at most **1,000 rows**, and at most **2 MB**. Other columns, such as product names or review IDs, are preserved. A sample is provided at `data/demo_reviews.csv` and can be downloaded in the app.

```csv
review_id,review
1,"Excellent quality and great value."
2,"The product arrived broken."
3,"The box contains a charging cable."
```

Blank, numeric-only, too-long, or completely unfamiliar reviews receive **Not analyzed** with a reason. That is an input outcome, not a fourth sentiment class. A low score does not automatically become Neutral.

## The small technology stack

- **Python:** application and training code.
- **Streamlit:** forms, pages, charts, upload and download controls.
- **scikit-learn:** TF-IDF, Logistic Regression and evaluation.
- **pandas:** tables and CSV exports.
- **joblib:** saving and loading the trained pipeline.
- **Altair:** chart support used by Streamlit's built-in bar chart.

No React, Spring Boot, database, login system, Gemini key or paid API is needed. This is a focused NLP project. NLP means working with human language; it is not a separate API you must install.

## How it works

**Training, done separately:** labelled DynaSent examples → learn TF-IDF vocabulary → train Logistic Regression → choose settings on validation data → evaluate on held-out test data → save pipeline and report.

**Using the app:** review → saved TF-IDF numbers → saved classifier → predicted sentiment and model score → Streamlit displays the result.

Clicking Analyze does **not** train the model again. Streamlit caches the loaded model for reuse.

## Measured results

| Item | Result |
|---|---:|
| Training examples | 92,596 |
| Validation examples | 1,741 |
| Held-out test examples | 1,667 |
| Test accuracy | 67.37% |
| Test macro F1 | 0.6731 |
| Always-predict-most-common-class accuracy | 30.29% |

The source is [DynaSent v1.1](https://github.com/cgpotts/dynasent), using human-labelled review sentences and crowd-written examples. The dataset mainly concerns businesses and services. These results do **not** prove equivalent accuracy on Amazon or Flipkart products, long reviews, sarcasm or other languages. This app does not scrape those websites.

See **MODEL_CARD.md** for detailed results and limitations, and **DATA_SOURCE.md** for attribution, source revision, licensing notes and preparation steps. The report inside the app reads actual `models/metrics.json` values.

## Learn the code in this order

1. **STUDY_GUIDE.md** — beginner explanations, workflow, important snippets and interview questions.
2. **app.py** — the website and its four pages.
3. **sentiment.py** — validation, model loading, predictions and CSV handling.
4. **train_model.py** — learning and evaluation.
5. **prepare_data.py** — reproducible dataset preparation; study this last.

Open **LEARNING_EXAMPLES.md** for observed predictions, a sarcasm failure example and small practice exercises.

There are only **four application/training Python files**. Tests are kept separately in `tests/`. Styling lives in `style.css` so the Python stays focused on the workflow.

## Retrain, only when you want to

The initial dataset download needs internet access. Prediction does not.

```powershell
.venv/Scripts/python.exe prepare_data.py
.venv/Scripts/python.exe train_model.py
```

Training compares three settings on validation macro F1 and evaluates the selected model on the cleaned held-out test set. It writes `models/sentiment.joblib` and `models/metrics.json`. Never use uploaded or untrusted joblib/pickle models.

## Run the checks

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

See **VERIFICATION.md** for the actual local checks performed for this build.

The full suite includes checks on the prepared training/validation/test CSVs. They are present in this local build. If you later copy only source files and the saved model, run `prepare_data.py` first before running the full suite. Normal prediction does not need those training CSVs.

## Hosting and privacy

The Windows launcher binds to `127.0.0.1` for local use. On a hosted deployment, reviews are processed by the hosting server. The app keeps uploaded reviews in the current Streamlit session and does not write them to application files. Streamlit may temporarily buffer uploads in memory. Closing a browser tab is not a promise of immediate memory erasure. Downloaded CSVs are saved only when you choose to download them in your browser.

There is no external inference request or application tracking integration. Streamlit usage telemetry is disabled in local configuration, but a hosting platform can override this setting and has its own policies. See **[DEPLOYMENT.md](DEPLOYMENT.md)** for the GitHub repository and hosting setup/status. No AI API key is required.

## Common questions

**Why is the result sometimes wrong?** This is a small statistical model trained on limited data. It learns word patterns, not human understanding. Mixed opinions, negation, sarcasm and domain changes can confuse it.

**Does 90% model score mean 90% measured accuracy?** No. A score describes the model's preference for a class on that input. Accuracy measures how often it was correct across labelled test examples. The probabilities have not been separately calibrated.

**Why does the CSV need quotes?** A review containing commas or newlines must be wrapped in double quotes. Most spreadsheet programs do this automatically when saving CSV.

**Why is my output text prefixed with an apostrophe?** Formula-like text is escaped when exporting to reduce the chance that a spreadsheet treats review text as a formula.

**Why can't the page open?** Start `START_APP.cmd`, check the terminal for errors and use `http://localhost:8501`. If that port is already in use, stop the old app or use `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502` with the environment's Python.
