# Review Sentiment Analyzer — learn it step by step

Read this in short sessions. You do not need to memorize the whole project at once. Start with the journey of one review, then study the four Python files.

**For your first code-reading session, follow only this path:**

```text
app.py: main()
    → show_single_review()
        → sentiment.py: validate_review()
        → sentiment.py: analyze_reviews()
    → display the result
```

The saved model already exists, so you can understand this path before learning dataset preparation or training. In `analyze_reviews()`, focus first on `predict_proba()`, `argmax()` and `classes_`. After that, study how invalid rows are kept in their original positions. Leave CSV details and evaluation tables for another session.

## 1. What problem are we solving?

A shop may receive hundreds of reviews. Reading every review takes time. Our app groups review text into **Positive**, **Negative** or **Neutral**, shows how many reviews fall into each group and lets the user download the results.

Example: “The sound is amazing” expresses approval. “It arrived broken” expresses dissatisfaction. “The package contains two cables” mainly states a fact. The model tries to learn patterns like these from labelled examples. These examples explain the intended categories; they do not guarantee the model will classify every similar sentence correctly.

The app is a study project, so it also shows its real evaluation results and limitations. It does not fetch reviews directly from Amazon or Flipkart. You paste text or upload your own CSV.

## 2. First, separate five terms

| Term | Simple meaning | In this project |
|---|---|---|
| Python | Programming language | All application and training code |
| AI | Broad field of making computers do intelligent tasks | The overall area |
| Machine learning | Learning patterns from examples | Our classifier learns from labelled reviews |
| NLP | Processing human language | Sentiment analysis is our NLP task |
| Streamlit | Python library for browser interfaces | Forms, sidebar, tables, charts and downloads |

NLP is still part of this project. We do not need a separate NLP web service. TF-IDF and our text classifier form a basic NLP pipeline.

## 3. Compare it to your Spring Boot projects

| Familiar concept | Approximate equivalent here |
|---|---|
| React interface | Streamlit commands in `app.py` |
| Service methods | Functions in `sentiment.py` |
| Input validation | `validate_review()` and `read_review_csv()` |
| Backend business operation | `analyze_reviews()` |
| Stored application resource | The trained model file |
| Application configuration | `.streamlit/config.toml` |

This is an analogy, not the same architecture. There is no separate React app calling REST controllers. Streamlit runs Python on the server process and communicates with its browser UI. When you click a button, Python calls the prediction function directly.

No database is necessary because this version does not offer accounts or permanent review history. A model file is not a replacement for a database: it stores learned parameters, not customer records.

## 4. Two different workflows

### Training: the model learns before normal use

```text
Download labelled data
        ↓
Prepare separate train / validation / test CSVs
        ↓
TF-IDF learns vocabulary from training text
        ↓
Logistic Regression learns class weights from training labels
        ↓
Compare three settings using validation macro F1
        ↓
Evaluate the chosen pipeline on held-out test data
        ↓
Save sentiment.joblib + metrics.json
```

### Prediction: the user uses the learned model

```text
User types a review and clicks Analyze
        ↓
Validate text
        ↓
Use saved TF-IDF to turn text into numbers
        ↓
Saved classifier produces three class probabilities
        ↓
Choose the class with the largest probability
        ↓
Display the sentiment and model score
```

Training is like studying with worked examples. Prediction is like answering a new question using what you learned. Clicking Analyze does not start training again.

## 5. The folder map

```text
REVIEW SENTIMENT ANALYZER/
  app.py                 website
  sentiment.py           reusable prediction / CSV functions
  train_model.py         train, evaluate, save
  prepare_data.py        acquire and prepare dataset
  style.css              small appearance adjustments
  requirements.txt       dependency versions
  START_APP.cmd          Windows start button
  .streamlit/config.toml local server and theme settings
  models/
    sentiment.joblib     trained pipeline
    metrics.json         actual scores and training information
  data/
    demo_reviews.csv     synthetic sample you can upload
    source.json          dataset provenance and counts
    train.csv            prepared training data
    validation.csv       prepared development data
    test.csv             prepared held-out data
    raw/                 original downloaded dataset archive
  tests/                 automated checks
```

The `.venv/` folder holds the Python environment. Do not study its library source. You can also ignore `.venv-bootstrap/`, an unused setup backup. Likewise, the model file is a binary file loaded by Python; it is not intended for hand editing.

## 6. Minimum Python you need

### Variables and strings

```python
review = "The quality is excellent."
maximum_length = 5000
```

A variable gives a name to a value. Quotes create text, called a string.

### Lists and dictionaries

```python
labels = ["Negative", "Neutral", "Positive"]
result = {"predicted_sentiment": "Positive", "model_score": 0.81}
```

A list holds items in order. A dictionary associates keys with values. `result["model_score"]` retrieves the score. The numbers here are illustrative.

### Functions, conditions and loops

```python
def clean_review(text):
    if not text.strip():
        raise ValueError("Enter a review")
    return text.strip()

for review in reviews:
    print(review)
```

`def` defines a reusable function. `return` sends a value back. `if` chooses a path. `for` repeats an operation. Indentation marks the code belonging to a block; Python does not use Java-style braces.

### Imports and paths

```python
from pathlib import Path
ROOT = Path(__file__).resolve().parent
```

An import makes code from another module available. `ROOT` identifies this project's folder, so files can be found even when the start command is launched from somewhere else.

### Error handling

```python
try:
    text = validate_review(review)
except ValueError as error:
    st.error(str(error))
```

A bad input raises a meaningful error. The UI catches it and displays a readable message instead of crashing.

### pandas DataFrame

A DataFrame is a table with rows and columns. `frame["review"]` selects a column. `frame.head(10)` previews ten rows. `pd.concat([...], axis=1)` joins tables side by side. It is useful for CSV input, prediction results and chart counts.

### A few Python expressions you will see in the actual code

| Expression | Meaning here |
|---|---|
| `len(reviews)` | Number of items in the list |
| `text.strip()` | Remove whitespace at the beginning and end |
| `name.casefold()` | Normalize letter case for comparisons |
| `character.isalpha()` | Check whether a character is a letter |
| `result.get("text", "")` | Read a dictionary value, or use an empty string if missing |
| `state.pop("single_result", None)` | Remove the previous result if present |
| `frame.iloc[0]` | Get the first table row by its position |
| `row.to_dict()` | Turn a table row into a dictionary |
| `scores.argmax()` | Position of the highest number |
| `["All reviews", *LABELS]` | Insert every item from LABELS into a new list |
| `[name for name in columns if name != "review"]` | Build a list excluding the review column |

`zip(positions, probabilities, known_terms)` walks through corresponding items together. Each prediction row is paired with its original input position and feature-match count, so skipped rows do not shift someone else's answer into the wrong row.

`with st.form(...):` groups the indented widgets into a form. Other `with` blocks can manage resources, such as reading a ZIP file and closing it afterward. The meaning depends on the object after `with`.

Uploads arrive as **bytes**. `.decode("utf-8-sig")` converts UTF-8 file bytes to text and handles an optional byte-order mark. `.encode("utf-8-sig")` converts the exported CSV text back to bytes for downloading.

At the bottom of the training files:

```python
if __name__ == "__main__":
    train()
```

This means “call train when this file is run directly.” Importing a function from the file does not automatically train a model. In `app.py`, the corresponding block calls `main()` to start building the page.

## 7. Understand TF-IDF

A classifier needs numbers, so text must become numerical features.

**Term frequency** describes how often a term occurs in a document. **Inverse document frequency** gives less weight to terms common across many training documents and relatively more weight to rarer terms. A useful rough description is **TF × IDF**. scikit-learn also applies smoothing, sublinear term frequency in our configuration and vector normalization.

Imagine a tiny vocabulary: `excellent`, `broken`, `not good`. A review becomes a vector containing a weight for each feature. The real model learns up to 60,000 features, but a particular review uses only a small number of them. This is stored efficiently as a sparse matrix.

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_features=60000,
    sublinear_tf=True,
)
```

- `ngram_range=(1, 2)`: learn single words and adjacent two-word phrases, such as `not good`.
- `min_df=2`: a feature must occur in at least two training documents.
- `max_features=60000`: cap vocabulary size.
- `sublinear_tf=True`: repeated occurrences grow in influence more slowly.

Default tokenization generally ignores one-character terms. We keep stop words because words like **not** can change sentiment. The model still has limited contextual understanding; retaining `not` does not solve every negation example.

**Fit** learns a vocabulary and IDF values from training text. **Transform** applies that saved vocabulary to new text. Never fit a new TF-IDF separately for each user review: its feature numbers would no longer match the classifier's learned weights.

## 8. Understand Logistic Regression

Despite its name, Logistic Regression is used here for **classification**. It learns a weight for each feature and sentiment class. For a new vector it combines feature weights and intercepts, then produces class probabilities.

Conceptually, positive words can increase a positive-class score; negative phrases can increase a negative-class score. The learned relationships come from examples, not from a hand-written list of good and bad words.

```python
LogisticRegression(
    C=2.0,
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)
```

- `C`: controls regularization. Smaller C applies stronger regularization. We choose it using validation results.
- `max_iter`: upper bound on optimizer iterations, not the number of examples.
- `class_weight="balanced"`: gives relatively more training weight to less frequent classes.
- `random_state`: fixes a seed for operations that use randomness; it does not guarantee identical results across every platform.

This is a classical machine-learning model. It is not a neural network, large language model or generative AI system. Its simplicity makes it a good first project to understand and explain.

## 9. Why use a Pipeline?

Important snippet from `train_model.py`:

```python
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                             max_features=60000, sublinear_tf=True)),
    ("classifier", LogisticRegression(C=strength, max_iter=1000,
                                       class_weight="balanced", random_state=42)),
])
model.fit(train_data["review"], train_data["sentiment"])
```

The Pipeline keeps the vectorizer and classifier together. During `fit`, the vectorizer learns from training reviews and passes numbers to the classifier. During prediction, the same saved vectorizer transforms new reviews before the classifier sees them. This avoids mixing an old classifier with a new vocabulary.

`fit(X, y)` means learn from inputs X and correct answers y. Here X is review text and y is the human sentiment label.

## 10. Why three data splits?

| Split | Purpose | Our rows |
|---|---|---:|
| Training | Learn vocabulary, IDF values and classifier weights | 92,596 |
| Validation | Compare settings without looking at test answers | 1,741 |
| Test | Measure the final chosen model on held-out examples | 1,667 |

If the same review appears in training and test, the test may be easier because the model has already seen it. This is data leakage. We remove repeated normalized text and source-review groups across the splits. The code cannot promise to catch every paraphrase, but it prevents these specific overlaps.

Only the review text enters TF-IDF. Label, source ID and review-group metadata do not become features. TF-IDF is fitted on training data only. The test is not used to select C.

## 11. How `prepare_data.py` works

| Function or step | Job |
|---|---|
| `text_key(text)` | Normalize text for duplicate detection |
| `prepare()` | Download, verify, read, filter and save the dataset |
| SHA-256 check | Detect a download that differs from the documented archive |
| Read known ZIP members | Access JSONL data without extracting arbitrary archive paths |
| Keep three gold labels | Use human-labelled positive/negative/neutral examples |
| Remove conflicts and overlaps | Reduce duplicate and source-review leakage |
| Save CSV and source JSON | Make training inputs and provenance reproducible |

JSONL means one JSON object per line. The script reads each object and selects relevant fields. The source uses Yelp-derived material and crowd-written examples; see DATA_SOURCE.md for full attribution and terms.

## 12. How `train_model.py` works

`evaluate(model, frame)` calls `predict()` and compares predictions with the true labels. It returns accuracy, macro F1, per-class measures and a confusion matrix.

`train()` performs the full training run:

1. Check that prepared CSV files exist.
2. Read train and validation data.
3. Fit three pipelines using C values 0.5, 2.0 and 4.0.
4. Keep the pipeline with the highest validation macro F1.
5. Read test data and evaluate the selected pipeline.
6. Compare with a dummy classifier that always predicts the most common training class.
7. Record high-weight features, counts and configuration.
8. Save the trained pipeline and JSON metrics.

```python
joblib.dump(best_model, temporary, compress=3)
temporary.replace(model_path)
```

The first line serializes the model to a temporary file. The second replaces the previous model after writing finishes. Loading a joblib/pickle file can execute code, so only use models created by trusted code. This app does not accept uploaded models.

## 13. How `sentiment.py` works

| Function | Input | Output / purpose |
|---|---|---|
| `load_metrics()` | No argument | Read saved evaluation JSON |
| `load_model()` | No argument | Check local artifact hash/version and load the pipeline |
| `validate_review(value)` | One value | Return trimmed text or raise a readable validation error |
| `analyze_reviews(model, reviews)` | Model and list of review values | One result row per input, including skipped rows |
| `read_review_csv(content)` | Uploaded file bytes | Validated table with a `review` column |
| `export_csv(frame)` | Results table | UTF-8 CSV bytes with formula-like text escaped |

Prediction logic, shortened to show the important idea:

```python
probabilities = model.predict_proba(valid_texts)
for scores in probabilities:
    best = int(scores.argmax())
    label = model.classes_[best]
    score = float(scores[best])
```

`predict_proba` returns one probability per class for each review. `argmax()` finds the position of the largest value. `classes_` maps that position to the label, so we do not accidentally assume an incorrect class order.

The real function also checks whether TF-IDF found any known terms. If it found none, the classifier's intercept alone would still produce numbers. We avoid presenting those as meaningful sentiment and return Not analyzed.

Input checks reject blanks, text longer than 5,000 characters and strings containing no letters. This is basic validation, not a full English-language detector. A review with some known English words can still be outside the model's reliable scope.

### Try the model without opening the website

This small exercise helps separate the classifier from its interface. Open PowerShell in the project folder and start the project's Python:

```powershell
.venv/Scripts/python.exe
```

When Python displays its `>>>` prompt, enter these Python lines:

```python
from sentiment import load_model, analyze_reviews
model = load_model()
result = analyze_reviews(model, ["The quality is excellent."])
print(result)
```

For the supplied model, the row shows **Positive**, a score of approximately **0.975**, and **Analyzed**. This is the same prediction function the website uses. Streamlit adds the form and displays the answer; it does not create a different AI model.

The brackets around the sentence make a list containing one review. Try two sentences in that list and you will get two rows. Type `exit()` to leave the Python prompt. You do not need to create another application file for this exercise.

## 14. A model score is not accuracy

Suppose an input receives hypothetical probabilities:

| Class | Score |
|---|---:|
| Negative | 0.10 |
| Neutral | 0.15 |
| Positive | 0.75 |

The model chooses Positive and displays 75%. It can still be wrong. Accuracy is measured by comparing many predictions to labelled correct answers. Our measured test accuracy is **67.37%**.

A low score means the model has no strong preference among its classes. It does **not** mean the review is Neutral. Neutral is an actual learned class. Below 0.55 we show a caution but preserve the chosen label.

## 15. How the Streamlit UI works

Streamlit runs `app.py` from top to bottom when a user opens the page or interacts with most widgets. We use small page functions to keep related UI code together.

| Function | Job |
|---|---|
| `main()` | Sidebar, load model/report and choose page |
| `cached_model(modified_at)` | Load the model once, reuse it; reload after the model file changes |
| `show_single_review(model)` | Example buttons, form and one review result |
| `show_csv_analysis(model)` | File upload, preview, batch analysis, counts, chart and download |
| `show_model_report(report)` | Actual measured scores, matrix and training details |
| `show_learning_page()` | Short explanation inside the website |

```python
with st.form("review_form"):
    review = st.text_area("Customer review", key="single_review")
    submitted = st.form_submit_button("Analyze review")
```

A form groups inputs so typing does not run prediction at every keystroke. Submission triggers validation and prediction. `st.error`, `st.success` and `st.info` show messages; their colors communicate the result.

```python
@st.cache_resource
def cached_model(modified_at):
    return load_model()
```

The decorator caches the resource. The file modification timestamp is part of the cache key, so replacing the trained model triggers a new load. The shared model is used for prediction, not modified by user requests.

## 16. Session state: why the result stays visible

A normal local variable is recreated when Streamlit reruns the script. `st.session_state` keeps values across reruns in the current user's session.

We use it for:

- `single_review`: text in the input.
- `single_result`: the most recent submitted result and its original analyzed text.
- `batch_file_hash`: identify whether the uploaded file changed.
- `batch_result`: reuse calculated results while the user changes a result filter.

Choosing an example clears an earlier single result. Submitting bad input also clears the old result. Uploading a different CSV clears the old batch result. This avoids showing a prediction from an earlier input beside a new input.

When returning to the single-review page, the input restores the last analyzed text. Streamlit can clean up widgets that are hidden by page changes, so switching away from the CSV page may require uploading the file again. There is no permanent history in this version.

## 17. The CSV workflow

```text
Upload UTF-8 CSV
   ↓
Check bytes, encoding, headers, row widths and row count
   ↓
Preview input
   ↓
Analyze CSV button
   ↓
Validate each review and predict valid reviews as a batch
   ↓
Join original columns with sentiment, model_score and analysis_note
   ↓
Count labels → chart → filter table → download all results
```

Bad file structure stops analysis with an explanation. A bad **review value** does not stop the entire batch: that row is preserved as Not analyzed with a reason. Blank rows containing other values, such as an ID, are preserved; completely empty physical lines are ignored.

The CSV reader accepts quoted commas and quoted newlines. Duplicate or blank column names, reserved result column names and mismatched row widths are rejected. This avoids confusing output.

The screen puts Sentiment and Model score first so long review text does not hide the answer. Column configuration changes display labels and widths only. The table shows scores as percentages; the CSV keeps their numeric 0-to-1 values.

When exporting, formula-like text starting with `=`, `+`, `-` or `@` after whitespace is prefixed with an apostrophe. This is an intentional change to reduce spreadsheet formula interpretation. Numeric score values remain numeric. The download contains all rows even if the displayed table is filtered.

## 18. Understand evaluation

**Accuracy:** number of correct predictions divided by total examples. Here 1,123 of 1,667 are correct: 67.37%.

**Precision for Positive:** of all reviews predicted Positive, how many are truly Positive?

**Recall for Positive:** of all truly Positive reviews, how many did the model find?

**F1:** harmonic mean of precision and recall: `2 × precision × recall / (precision + recall)`.

**Macro F1:** calculate F1 for each class and take their simple average. This gives every class equal importance even when class sizes differ.

**Confusion matrix:** rows are true classes; columns are predictions. Diagonal entries are correct. An actual Negative row predicted Neutral is a specific kind of mistake visible outside the diagonal.

**Baseline:** a deliberately simple comparison. Always predicting Neutral, the most common training class, gets 30.29% accuracy on this test. Our model improves over it, but a 67.37% score still means many errors. We show both.

## 19. Why not use Gemini for the first version?

Gemini could classify reviews through an API, but then you would mainly be studying an API integration, prompt design and response handling. This project teaches a complete classical ML workflow: dataset, features, training, validation, evaluation, saving and inference.

There is no API key to manage and no external inference bill. Once installed and trained, the app can predict locally. A future comparison with an API is possible, but it is not part of this version.

## 20. Why Streamlit instead of React + FastAPI?

React + FastAPI is useful when you need a separate frontend, multiple clients or custom application architecture. It adds another runtime, endpoint contracts, network error handling and two codebases.

Here the main learning goal is NLP and machine learning. Streamlit supplies the basic browser widgets in Python, so you can focus on how the model learns and predicts. The UI remains a real browser application served by Python. Streamlit is a reasonable choice for this focused project; it is not required for every Python project.

## 21. Honest limitations to remember

The model does not understand language like a person. A short review with an obvious word can still be misclassified. It cannot reliably detect sarcasm, fake reviews, multilingual text or fine-grained product aspects. It predicts one overall label even when a review says both good and bad things.

Dataset source matters. Business/service sentences are not the same distribution as electronics reviews on a shopping website. To claim retail-platform accuracy, collect appropriately licensed retail data and evaluate independently. Do not promise accuracy based only on a handful of nice examples.

The app does not save permanent history and has no login. Those features are outside the current problem; their absence keeps the learning code small.

## 22. Local running and stopping

1. Double-click `START_APP.cmd`.
2. Open `http://localhost:8501`.
3. Try a review and the sample CSV.
4. Visit Model report to inspect real results.
5. Keep the terminal open while using the app.
6. Press Ctrl+C in the terminal to stop it.

The Windows launcher binds to the local computer. A hosted copy runs the same prediction code on its hosting server; see DEPLOYMENT.md for hosting status. Installing packages and downloading the training data need internet; prediction does not make an external AI call.

## 23. Interview questions you can answer

**What did you build?** A local NLP application that classifies English review sentiment, analyzes CSV batches, visualizes counts and exposes measured model quality.

**What is your ML algorithm?** TF-IDF word and bigram features with a multiclass Logistic Regression classifier, packaged in one scikit-learn Pipeline.

**Where did labels come from?** DynaSent human majority labels. I used positive, negative and neutral, excluded mixed/no-majority cases and documented the source and filtering.

**Why not call it a deep-learning model?** It is a classical linear ML classifier, not a neural network. Its small size and clear workflow make it easier to study.

**How did you avoid leakage?** I kept official split membership, removed repeated normalized sentences and source-review groups across splits, fitted TF-IDF only on training text and selected C using validation data.

**How good is it?** On the cleaned 1,667-example held-out DynaSent subset, accuracy is 67.37% and macro F1 is 0.6731, compared with a 30.29% accuracy majority-class baseline. This does not establish Amazon/Flipkart accuracy.

**How are unknown inputs handled?** Invalid reviews and texts with no vocabulary matches are marked Not analyzed. Low-score predictions retain their class and show a caution.

**Where is the database?** This version does not need one. Session state keeps temporary UI results; the model is a saved resource, not a customer database.

**Where does inference run?** In the local Python Streamlit server process using the saved model; the browser displays results.

**What would you improve next?** Evaluate on a properly licensed target-domain dataset, review errors, measure calibration, then consider better models while comparing against this baseline. Add features only when a real use case requires them.

## 24. A practical learning plan

| Session | Study task |
|---|---|
| 1 | Run the app and explain training versus prediction |
| 2 | Read `show_single_review()` and learn the Streamlit form |
| 3 | Read `validate_review()` and `analyze_reviews()` |
| 4 | Learn TF-IDF, Logistic Regression and the Pipeline snippet |
| 5 | Read training selection and explain train/validation/test |
| 6 | Analyze a CSV and trace upload → prediction → chart → export |
| 7 | Explain metrics and limitations using MODEL_CARD.md |

Try changing a review and predicting what might happen before pressing Analyze. When the model surprises you, inspect the sentence and the model limitations. Understanding the path is more useful than memorizing every line.

## 25. Official references, when you want more detail

- [Python tutorial](https://docs.python.org/3/tutorial/) — useful because you already know Java and programming basics. Focus first on lists, dictionaries, functions and exceptions.
- [Streamlit basic concepts](https://docs.streamlit.io/get-started/fundamentals/main-concepts) — explains Python scripts, widgets and rerunning.
- [scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — deeper explanation of text features and TF-IDF.
- [scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression) — classifier details after you understand this project's short example.
- [DynaSent paper](https://aclanthology.org/2021.acl-long.186/) — dataset authors, purpose and methodology.

These websites can show newer library versions than the ones pinned in this project. Keep the pinned versions for running the supplied saved model.
