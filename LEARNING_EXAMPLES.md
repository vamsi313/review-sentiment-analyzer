# Try these reviews and understand the result

These are **author-written demonstration sentences**, evaluated with the saved model for this build. They are not an independent accuracy benchmark and were not added to training. The main evaluation remains the held-out dataset report in MODEL_CARD.md.

| Review | Observed prediction | Model score |
|---|---|---:|
| I love this product. Excellent quality and great value. | Positive | 99.86% |
| Terrible product. A complete waste of money. | Negative | 97.80% |
| The box contains a charging cable and an instruction booklet. | Neutral | 75.29% |
| The quality is not good. | Negative | 93.48% |
| The product is not bad. | Positive | 57.90% |
| The camera is excellent but the battery is terrible. | Negative | 49.62% |
| Great, another broken charger. Just what I needed. | Positive | 65.27% |
| The battery lasts two hours. | Neutral | 61.91% |
| The product arrived yesterday. | Neutral | 81.92% |
| Customer support fixed my issue quickly and was very helpful. | Positive | 99.19% |
| I am disappointed because the screen broke after one day. | Negative | 92.92% |
| This is a good product but I would never buy it again. | Negative | 49.12% |

## What can you learn?

The first three examples show the intended three labels. The two negation examples show that word pairs can help: `not good` and `not bad` need different interpretations. That does not guarantee all negation cases will work.

The camera/battery sentence contains both praise and criticism. Our app produces one overall class. Its score is below 0.55, so it adds a manual-check note. A more advanced aspect-based system could analyze camera quality and battery life separately; that is outside this small project.

The broken-charger sentence is a useful **failure example**. It is likely sarcastic dissatisfaction, but our model predicts Positive. Words such as “Great” and “needed” can mislead a model that sees limited context. The 65.27% model score does not make that prediction correct. We keep this example visible instead of hiding an inconvenient result.

“The battery lasts two hours” may sound neutral as a standalone statement. Whether two hours is good or bad depends on the product and expectations. Our classifier has no product specifications or conversation context.

The last sentence combines the word “good” with a negative intention. The model selects Negative but with a low score. Again, a low score is uncertainty, not the definition of Neutral.

## A five-minute exercise

1. Analyze “The quality is good.”
2. Change it to “The quality is not good.”
3. Add a conflicting opinion: “The quality is good but delivery was terrible.”
4. Compare the label and model score each time.
5. Explain why a model using short word patterns might struggle.

Do not alter labels or add special-case rules just to make these examples pass. Improvements should be evaluated with a sensible dataset and split strategy.

## Check the CSV workflow

Upload `data/demo_reviews.csv`, then select Analyze CSV. For the supplied model, the 12-row demonstration gives:

- **2 Negative** predictions.
- **3 Neutral** predictions.
- **5 Positive** predictions.
- **2 Not analyzed** rows: one blank review and one numeric-only review.

These counts describe the model's outputs, not verified correctness. Filter to one class, then download the results. The downloaded CSV still includes all 12 original rows, the original columns and the three added result columns.

## Practice explaining the project aloud

“I used Python and Streamlit to build a simple review-analysis interface. A saved scikit-learn Pipeline turns English review text into TF-IDF word and phrase features and predicts one of three sentiment classes using Logistic Regression. I prepared documented human-labelled data, separated source reviews across splits, selected a setting using validation macro F1 and measured the final held-out performance. The app supports single reviews, CSV batches, charts and downloads. I also expose errors and limits, such as sarcasm and domain changes.”

Then open the code and point to `model.fit(...)` in training and `model.predict_proba(...)` in prediction. Being able to show those two places helps distinguish learning from using the learned model.

## Optional: see actual numbers inside one prediction

Input: **The quality is excellent.**

The saved TF-IDF vector has 60,000 possible positions. Only the familiar terms below are nonzero for this review. Values are rounded for display.

| Feature | TF-IDF weight |
|---|---:|
| `excellent` | 0.3821 |
| `is` | 0.1712 |
| `is excellent` | 0.5146 |
| `quality` | 0.3455 |
| `quality is` | 0.5089 |
| `the` | 0.0985 |
| `the quality` | 0.4146 |

The classifier combines each feature value with learned coefficients and an intercept. These are its resulting raw class scores; a raw score is not a probability. A softmax transformation turns the three raw scores into probabilities.

| Class | Raw score | Probability |
|---|---:|---:|
| Negative | -1.0953 | 1.70% |
| Neutral | -1.8574 | 0.79% |
| Positive | 2.9527 | 97.50% |

The probabilities sum to 1 before display rounding. The largest probability chooses the label. These particular numbers depend on the saved model and will change if you retrain a different model.

You do not need this calculation to use the app. It simply shows that the answer comes from learned numerical features and weights, rather than a hard-coded word list or a Gemini call.
