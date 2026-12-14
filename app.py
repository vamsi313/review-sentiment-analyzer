"""The Streamlit website. Locally, use START_APP.cmd or bind to 127.0.0.1 explicitly."""
from pathlib import Path
import hashlib

import pandas as pd
import streamlit as st

from sentiment import (
    LABELS, MODEL_PATH, analyze_reviews, export_csv, load_metrics,
    load_model, read_review_csv, validate_review,
)

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="wide")
st.markdown((ROOT / "style.css").read_text(encoding="utf-8"), unsafe_allow_html=True)


@st.cache_resource
def cached_model(modified_at):
    # The timestamp changes after retraining, so Streamlit then reloads the model.
    return load_model()


def show_single_review(model):
    # Streamlit removes hidden widget state when changing pages. Restore the last analyzed text.
    if "single_review" not in st.session_state:
        st.session_state["single_review"] = st.session_state.get("single_result", {}).get("text", "")
    st.caption("ONE REVIEW. A CLEARER PICTURE.")
    st.title("What is your customer saying?")
    st.write("Paste an English review to explore its positive, negative, or neutral sentiment.")
    examples = {
        "Try a positive review": "Excellent quality and great value for money. I love this product and highly recommend it.",
        "Try a negative review": "The product stopped working after two days. Terrible quality and a complete waste of money.",
        "Try a neutral review": "The box contains a charging cable and an instruction booklet.",
    }
    columns = st.columns(3)
    for column, (label, text) in zip(columns, examples.items()):
        if column.button(label, width="stretch"):
            st.session_state["single_review"] = text
            st.session_state.pop("single_result", None)

    with st.container(border=True):
        with st.form("review_form"):
            review = st.text_area("Customer review", key="single_review", height=165,
                                  max_chars=5000, placeholder="For example: The headphones are comfortable and the sound is excellent.")
            st.caption("English text · Up to 5,000 characters · No account or API key needed")
            submitted = st.form_submit_button("Analyze review", type="primary", width="stretch")
        if submitted:
            st.session_state.pop("single_result", None)
            try:
                text = validate_review(review)
                result = analyze_reviews(model, [text]).iloc[0].to_dict()
                st.session_state["single_result"] = {"text": text, **result}
            except ValueError as error:
                st.error(str(error))

    result = st.session_state.get("single_result")
    if result:
        st.subheader("Your analysis")
        label = result["predicted_sentiment"]
        if label == "Not analyzed":
            st.warning(result["analysis_note"])
            return
        message = f"{label} sentiment"
        if label == "Positive":
            st.success(message, icon="😊")
        elif label == "Negative":
            st.error(message, icon="☹️")
        else:
            st.info(message, icon="😐")
        score = result["model_score"]
        st.progress(float(score), text=f"Model score: {score:.1%}")
        st.caption("This is the model's estimated class score, not a guarantee or the model's measured accuracy.")
        if result["analysis_note"] != "Analyzed":
            st.warning(result["analysis_note"] + " Uncertainty does not automatically mean Neutral.")
        with st.expander("View the analyzed text"):
            st.write(result["text"])
    else:
        st.info("Your result will appear here after you select Analyze review.", icon="💬")


def show_csv_analysis(model):
    st.caption("MANY REVIEWS. ONE USEFUL OVERVIEW.")
    st.title("See the bigger picture.")
    st.write("Upload a UTF-8 CSV with a review column. Other columns are kept in your results.")
    sample = (ROOT / "data" / "demo_reviews.csv").read_bytes()
    st.download_button("Download sample CSV", sample, "sample_reviews.csv", "text/csv")
    with st.container(border=True):
        uploaded = st.file_uploader("Choose your reviews CSV", type=["csv"],
                                    help="Maximum 2 MB and 1,000 rows. One column must be named review.")
        if uploaded is None:
            st.session_state.pop("batch_result", None)
            st.session_state.pop("batch_file_hash", None)
            st.info("Start with the sample CSV above, or upload your own file.")
            return
        content = uploaded.getvalue()
        file_hash = hashlib.sha256(content).hexdigest()
        if file_hash != st.session_state.get("batch_file_hash"):
            st.session_state.pop("batch_result", None)
            st.session_state["batch_file_hash"] = file_hash
        try:
            frame = read_review_csv(content)
        except ValueError as error:
            st.error(str(error))
            return
        st.caption(f"{len(frame):,} rows loaded. Blank or unsupported reviews will be marked Not analyzed.")
        with st.expander("Preview your input"):
            st.dataframe(frame.head(10), hide_index=True, width="stretch")
        if st.button("Analyze CSV", type="primary", width="stretch"):
            with st.spinner("Reading the sentiment in your reviews..."):
                predictions = analyze_reviews(model, frame["review"].tolist())
                st.session_state["batch_result"] = pd.concat([frame.reset_index(drop=True), predictions], axis=1)

    result = st.session_state.get("batch_result")
    if result is None:
        return
    st.subheader("Your review overview")
    counts = result["predicted_sentiment"].value_counts().reindex(LABELS, fill_value=0)
    skipped = int((result["predicted_sentiment"] == "Not analyzed").sum())
    columns = st.columns(4)
    for column, label in zip(columns[:3], LABELS):
        column.metric(label, int(counts[label]))
    columns[3].metric("Not analyzed", skipped)
    chart, summary = st.columns([1.5, 1])
    with chart:
        st.bar_chart(counts.rename("Reviews"), color="#2563eb", height=260)
    with summary:
        st.markdown("#### Read the results")
        st.write(f"**{int(counts.sum()):,}** reviews received a sentiment prediction.")
        st.write(f"**{skipped:,}** rows need corrected input or more familiar English words.")
        st.caption("Mixed opinions, sarcasm and unfamiliar products can be difficult. Check important decisions manually.")
    selected = st.selectbox("Show reviews", ["All reviews", *LABELS, "Not analyzed"])
    visible = result if selected == "All reviews" else result[result["predicted_sentiment"] == selected]
    # Put the answer first, so a long review cannot push sentiment off the screen.
    display_columns = ["predicted_sentiment", "model_score", "review", "analysis_note"]
    display_columns += [name for name in frame.columns if name != "review"]
    st.dataframe(visible, hide_index=True, width="stretch", column_order=display_columns,
                 column_config={
                     "predicted_sentiment": st.column_config.TextColumn("Sentiment", width=130),
                     "model_score": st.column_config.NumberColumn("Model score", format="percent", width=120),
                     "review": st.column_config.TextColumn("Review", width=260),
                     "analysis_note": st.column_config.TextColumn("Note", width=250),
                 })
    st.download_button("Download all analyzed results", export_csv(result), "sentiment_results.csv", "text/csv",
                       type="primary", help="Downloads all rows, including rows needing correction.")
    st.caption("Model scores are estimates, not guarantees. CSV scores use 0–1 values. Formula-like text is escaped for safer opening.")


def show_model_report(report):
    st.caption("MEASURED ON REVIEWS THE MODEL DID NOT TRAIN ON.")
    st.title("Know the model behind the answer.")
    st.write(report["algorithm"])
    columns = st.columns(3)
    columns[0].metric("Held-out accuracy", f"{report['test']['accuracy']:.1%}")
    columns[1].metric("Macro F1", f"{report['test']['macro_f1']:.1%}")
    columns[2].metric("Held-out test examples", f"{report['test_rows']:,}")
    st.caption("Accuracy is the share of correct predictions. Macro F1 gives each class equal importance.")
    st.subheader("How well does each label work?")
    rows = []
    for label in report["labels"]:
        values = report["test"]["per_class"][label]
        rows.append({"Sentiment": label.title(), "Precision": round(values["precision"], 3),
                     "Recall": round(values["recall"], 3), "F1": round(values["f1-score"], 3),
                     "Examples": int(values["support"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("Understand precision, recall and F1"):
        st.write("Precision: when the model chooses a class, how often is it right? Recall: how many true examples of that class does it find? F1 balances the two.")
    st.subheader("Where does the model get confused?")
    matrix = pd.DataFrame(report["test"]["confusion_matrix"], index=LABELS, columns=LABELS)
    matrix.index.name = "Actual sentiment"
    matrix.columns.name = "Predicted sentiment"
    st.dataframe(matrix, width="stretch")
    st.caption("Rows are actual labels; columns are predictions. The diagonal contains correct answers.")
    with st.expander("Training details and honest limitations"):
        st.write(f"Training: {report['train_rows']:,} rows. Validation: {report['validation_rows']:,} rows. Test: {report['test_rows']:,} rows.")
        st.write("Three regularization settings were compared using validation macro F1. The test set was used only after model selection.")
        st.dataframe(pd.DataFrame(report["candidates"]), hide_index=True, width="stretch")
        st.write(f"A baseline that always chooses the most common training class has test accuracy {report['majority_baseline_accuracy']:.1%} and macro F1 {report['majority_baseline_macro_f1']:.1%}.")
        st.write("Data: human-labelled DynaSent review sentences and crowd-written examples. Neutral is a human label, not a guessed threshold. Mixed/no-majority examples are excluded.")
        st.write("The data is mainly about businesses/services and review sentences. These scores do not establish accuracy on Amazon, Flipkart, long reviews, other languages, or sarcasm.")
        st.markdown("[Dataset and authors](https://github.com/cgpotts/dynasent) · See DATA_SOURCE.md and MODEL_CARD.md locally.")
    with st.expander("Some word patterns learned during training"):
        columns = st.columns(3)
        for column, label in zip(columns, report["labels"]):
            column.markdown(f"**{label.title()}**")
            column.write(", ".join(report["top_learned_terms"][label]))
        st.caption("These are high-weight features, not a complete explanation of any individual prediction.")


def show_learning_page():
    st.caption("SMALL FILES. A WORKFLOW YOU CAN EXPLAIN.")
    st.title("Learn one step at a time.")
    st.markdown("""
    **Training, before using the website**

    Labelled examples → TF-IDF numbers → Logistic Regression → Evaluate → Save the model

    **Prediction, when you click Analyze**

    Your review → The saved TF-IDF → The saved classifier → Sentiment + model score

    1. **Python** is the programming language.
    2. **NLP** is the task of processing human language.
    3. **TF-IDF** converts words and two-word phrases into numerical features.
    4. **Logistic Regression** learns which feature patterns tend to accompany each label.
    5. **Streamlit** builds this website from Python commands.

    The model is trained separately and loaded once for reuse. Clicking Analyze does not retrain it.
    """)
    st.dataframe(pd.DataFrame([
        {"File": "app.py", "Job": "Page layout, forms, charts and downloads"},
        {"File": "sentiment.py", "Job": "Load the saved model, validate input and predict"},
        {"File": "train_model.py", "Job": "Train, evaluate and save the model"},
        {"File": "prepare_data.py", "Job": "One-time dataset download, filtering and split preparation"},
    ]), hide_index=True, width="stretch")
    st.info("Reviews are processed by the server running this app and kept in the current session. The app does not write review files or call an external AI API.")
    st.caption("For detailed explanations and interview revision, open STUDY_GUIDE.md in the project folder.")


def main():
    with st.sidebar:
        st.markdown('<div class="app-brand">💬 Review<span>Analyzer</span></div>', unsafe_allow_html=True)
        st.caption("CUSTOMER WORDS. CLEARER INSIGHTS.")
        st.divider()
        page = st.radio("Workspace", ["Analyze a review", "Analyze CSV", "Model report", "How it works"])
        st.divider()
        st.markdown("**A small model. A useful first step.**")
        st.caption("English review sentiment · Positive / Negative / Neutral")
        st.caption("Your uploads stay in the current session. No account or API key is needed.")
    try:
        report = load_metrics()
        model = cached_model(MODEL_PATH.stat().st_mtime_ns)
    except (FileNotFoundError, ValueError, OSError) as error:
        st.title("Review Sentiment Analyzer")
        st.error(str(error))
        st.code("python prepare_data.py\npython train_model.py")
        st.stop()
    if page == "Analyze a review":
        show_single_review(model)
    elif page == "Analyze CSV":
        show_csv_analysis(model)
    elif page == "Model report":
        show_model_report(report)
    else:
        show_learning_page()
    st.divider()
    st.caption("Review Sentiment Analyzer · A local NLP learning project · Predictions can be wrong.")


if __name__ == "__main__":
    main()
