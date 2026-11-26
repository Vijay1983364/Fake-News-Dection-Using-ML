from pathlib import Path

import joblib
import streamlit as st


st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")

MODEL_PATH = Path("models/ml/model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_article(title: str, article_text: str) -> tuple[str, dict[str, float]]:
    model = load_model()
    combined_text = f"{title} {article_text}".strip()
    probabilities = model.predict_proba([combined_text])[0]
    labels = list(model.classes_)
    scores = {label: float(score) for label, score in zip(labels, probabilities)}
    prediction = model.predict([combined_text])[0]
    return prediction, scores


if "headline" not in st.session_state:
    st.session_state["headline"] = ""
if "article" not in st.session_state:
    st.session_state["article"] = ""

st.title("Fake News Detection")
st.write(
    
    "Analyze a headline and article snippet with a TF-IDF + Logistic Regression classifier "
    "trained on labeled news examples."
)

with st.sidebar:
    st.header("About the model")
    st.write("Pipeline: TF-IDF vectorizer + Logistic Regression")
    st.write("Labels: `FAKE` or `REAL`")
    st.write(f"Model file: `{MODEL_PATH}`")

title = st.text_input(
    "Headline",
    key="headline",
    placeholder="Enter the news headline",
)
text = st.text_area(
    "Article text",
    key="article",
    height=220,
    placeholder="Paste the article body or a short news summary",
)

example_col1, example_col2 = st.columns(2)
with example_col1:
    if st.button("Load REAL example"):
        st.session_state["headline"] = "City launches public health vaccination drive"
        st.session_state["article"] = (
            "Health officials announced a phased rollout plan with clinic locations, staffing "
            "support, and a published budget update."
        )
with example_col2:
    if st.button("Load FAKE example"):
        st.session_state["headline"] = "Secret machine on the moon controls all weather"
        st.session_state["article"] = (
            "An anonymous source claims a hidden lunar device changes storms worldwide without "
            "any evidence or official confirmation."
        )

if st.button("Predict", type="primary", use_container_width=True):
    if not title.strip() and not text.strip():
        st.warning("Enter a headline or article text to analyze.")
    elif not MODEL_PATH.exists():
        st.error("Model not found. Train it first with `PYTHONPATH=src python3 -m fake_news_detector.train`.")
    else:
        try:
            prediction, scores = predict_article(title, text)
            confidence = scores[prediction]
            fake_probability = scores.get("FAKE", 0.0)

            st.subheader(f"Prediction: {prediction}")
            st.progress(int(confidence * 100))
            st.write(f"Model confidence for `{prediction}`: **{confidence:.2%}**")

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Fake probability", f"{fake_probability:.2%}")
            metric_col2.metric("Real probability", f"{scores.get('REAL', 0.0):.2%}")

            if prediction == "FAKE":
                st.error("This text shows patterns the model associates more strongly with fake news.")
            else:
                st.success("This text looks more like the real-news examples seen during training.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.caption("This is an educational ML demo, not a fact-checking system for real-world verification.")
