# Local verification record

Build date: **14 December 2026**. This record describes the local build, not a public deployment or a claim of production certification.

## Automated checks

Command:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

**40 tests passed** in the final application-code run. Output is recorded in `test-results.log`.

The checks cover:

- Blank, whitespace-only, non-text, numeric-only and too-long review inputs.
- Correct model class mapping, probability totals and repeatable single/batch predictions.
- Demonstration positive, negative and neutral examples.
- Unknown-vocabulary input and preservation of skipped CSV row positions.
- UTF-8/BOM CSVs, quoted commas/newlines, leading-zero IDs and literal `NA` text.
- Missing, duplicate, blank and reserved column names; broken rows and bad encoding.
- Empty files, 1,000/1,001-row boundaries and the 2 MB upload cap.
- Large CSV fields reaching the per-review validation check.
- Escaping formula-like cells and headers in the dedicated results export without mutating the source table.
- Complete sample-CSV analysis/export, including the two invalid demonstration rows.
- Missing/corrupt model files and incompatible scikit-learn versions.
- Prepared split counts, labels, normalized-text separation and source-review-group separation.
- Selected C matching the best recorded validation macro F1.
- The frozen model reproducing the saved test accuracy, macro F1 and confusion matrix.
- Streamlit page navigation, real form submissions, clearing stale predictions and restoring analyzed text.
- CSV chart creation, filtering, upload changes and removing uploads.
- Batches where every row is skipped, and a sentiment filter that matches zero rows.

Streamlit AppTest does not currently provide a file-upload helper in this test setup. CSV UI tests supply an in-memory file at the uploader boundary; the real file chooser and download were separately exercised in the browser.

## Environment check

A fresh isolated `.venv` was created using **Python 3.13.5**. Its configuration has `include-system-site-packages = false`. Installing the pinned `requirements.txt` completed successfully.

`python -m pip check` reported **No broken requirements found**.

An initial chart test revealed a missing Altair package in the bootstrap environment. The final requirements explicitly pin **Altair 6.4.0**, the clean installation contains it, and both the browser chart and automated chart test passed afterward. The final launcher uses the clean isolated `.venv` environment.

## Manual browser checks

At **http://localhost:8501**, checked:

1. The initial review form renders with examples and English-input guidance.
2. Submitting the positive demonstration review displays Positive sentiment and an estimated model score.
3. The file chooser accepts `data/demo_reviews.csv`, and the app identifies all 12 rows.
4. Analysis renders **2 Negative, 3 Neutral, 5 Positive and 2 Not analyzed** counts and the actual bar chart.
5. The Negative filter displays the two matching rows.
6. The dedicated **Download all analyzed results** button downloads a readable CSV. Reading that actual browser download confirms **all 12 rows**, both original columns and all three result columns.
7. Display widths/order keep sentiment and model score visible before long review text. Percentages on screen correspond to 0-to-1 numeric values in the CSV.
8. The Model report page displays **67.4%** rounded accuracy, **67.3%** rounded macro F1, and **1,667** held-out examples.
9. The How it works page renders the separate training/prediction flows and file map.
10. A CSV with only blank, numeric, symbol-only and unknown-word reviews renders four Not analyzed rows and zero sentiment predictions without crashing.
11. The sample CSV was downloaded through the app, uploaded from the browser's actual Downloads folder and analyzed successfully. Removing a previous upload clears its old result.

The Windows `START_APP.cmd` launcher was run from the parent `final year projects` folder. It correctly changes into its own folder, uses the isolated environment and serves the app on port 8501. Python compilation checks also passed for all four application/training files.

During the final stability check, the running server's `/_stcore/health` endpoint returned **ok**. The four Python files, saved model/report, demonstration CSV, launcher and learning documents were all present. The app was left on the single-review entry page for local review.

These are local desktop-browser checks at the available viewport. They are not a comprehensive browser/device compatibility certification.

## A small performance observation

The saved pipeline has **60,000 features**. After imports, model loading took approximately **1.55 seconds** during the measurement.

Three in-process batches of 1,000 short synthetic review strings took **0.1068, 0.0618 and 0.0621 seconds**, with a median of **0.0621 seconds**. Raw measurements are in `test-results/benchmark.json`.

This measures prediction/validation code only. It excludes Python/library startup, browser rendering, network transport and upload time. It uses repeated short examples on this computer and is not a throughput promise or concurrent-user load test. First startup after installation can be slower while Python imports and caches libraries.

## ML evaluation is a separate result

Software checks passing does not mean every sentiment prediction is correct. Held-out accuracy is **67.37%**, and macro F1 is **0.6731** on the cleaned DynaSent subset. Read MODEL_CARD.md for per-class results and DATA_SOURCE.md for provenance and exclusions.

LEARNING_EXAMPLES.md intentionally includes an observed sarcasm failure. No special-case rule was added to hide it.

## Scope

This record covers the initial local build. No deployment, external inference API, database, account system, Git repository initialization or GitHub push was performed during that initial phase. Later hosting preparation/status is recorded separately in DEPLOYMENT.md. No PDFs were generated. Other project folders were not modified.
