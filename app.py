from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models/toxicity_tfidf_lr.pkl"
METADATA_PATH = BASE_DIR / "models/model_metadata.json"
MIN_CHARS = 3
MAX_CHARS = 5_000


@st.cache_resource
def load_model(model_path: Path):
    return joblib.load(model_path)


def risk_band(prob_toxic: float) -> tuple[str, str]:
    if prob_toxic < 0.30:
        return "Low Risk", "#198754"
    if prob_toxic < 0.70:
        return "Medium Risk", "#fd7e14"
    return "High Risk", "#dc3545"


def main() -> None:
    st.set_page_config(page_title="Real-time Content Moderation Dashboard", layout="centered")
    st.markdown(
        """
        <style>
        :root {
            --apple-bg: #F5F5F7;
            --apple-card: #FFFFFF;
            --apple-blue: #0071e3;
            --apple-text: #1d1d1f;
            --apple-muted: #6e6e73;
            --apple-shadow: 0 4px 24px rgba(0, 0, 0, 0.06);
            --apple-radius: 20px;
        }
        .stApp {
            background: var(--apple-bg);
            color: var(--apple-text);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        .app-title {
            text-align: center;
            font-weight: 500;
            letter-spacing: -0.02em;
            margin: 0.25rem 0 0.35rem 0;
            color: var(--apple-text);
        }
        .app-subtitle {
            text-align: center;
            color: var(--apple-muted);
            margin-bottom: 1.4rem;
            font-size: 0.98rem;
        }
        [data-testid="stTextArea"] {
            background: var(--apple-card);
            border-radius: var(--apple-radius);
            box-shadow: var(--apple-shadow);
            padding: 0.75rem 0.75rem 0.35rem 0.75rem;
            border: 1px solid rgba(0, 0, 0, 0.04);
            margin-bottom: 0.95rem;
        }
        [data-testid="stTextArea"] textarea {
            background: transparent !important;
            border: none !important;
            color: var(--apple-text) !important;
            font-size: 1rem !important;
            line-height: 1.5 !important;
        }
        [data-testid="stTextArea"] textarea:focus {
            box-shadow: none !important;
        }
        [data-testid="stButton"] > button {
            border-radius: 999px;
            background: var(--apple-blue);
            color: #fff;
            border: none;
            font-weight: 600;
            padding: 0.55rem 1.35rem;
            transition: transform 160ms ease, opacity 160ms ease, box-shadow 160ms ease;
            box-shadow: 0 6px 18px rgba(0, 113, 227, 0.24);
        }
        [data-testid="stButton"] > button:hover {
            opacity: 0.92;
            transform: scale(1.02);
        }
        [data-testid="stButton"] > button:active {
            transform: scale(0.99);
        }
        [data-testid="stButton"] > button:focus:not(:active) {
            border: none;
            box-shadow: 0 0 0 0.2rem rgba(0, 113, 227, 0.2);
        }
        .result-card {
            background: var(--apple-card);
            border-radius: var(--apple-radius);
            box-shadow: var(--apple-shadow);
            border: 1px solid rgba(0, 0, 0, 0.04);
            padding: 1rem 1.1rem;
            margin-top: 1rem;
        }
        .result-title {
            margin: 0 0 0.45rem 0;
            font-size: 0.96rem;
            color: var(--apple-muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .result-label {
            font-size: 1.48rem;
            font-weight: 600;
            color: var(--apple-text);
            margin: 0 0 0.3rem 0;
        }
        .result-meta {
            color: var(--apple-muted);
            font-size: 0.95rem;
            margin-bottom: 0.6rem;
        }
        .band-chip {
            display: inline-block;
            padding: 0.26rem 0.62rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: #f2f2f2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<h1 class="app-title">Real-time Content Moderation Dashboard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">MVP model: TF-IDF + Logistic Regression (binary toxicity classifier)</p>',
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(
            "Model artifact not found. Run `python train_model.py` first to create "
            "`models/toxicity_tfidf_lr.pkl`."
        )
        st.stop()

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    with st.expander("Model Info", expanded=False):
        if METADATA_PATH.exists():
            with METADATA_PATH.open("r", encoding="utf-8") as f:
                st.json(json.load(f))
        else:
            st.info("Metadata file not found. Train the model to generate metadata.")

    comment_text = st.text_area(
        "Enter text to analyze",
        placeholder="Type or paste a comment here...",
        height=180,
    )
    analyze_clicked = st.button("Scan Content", type="primary")

    if analyze_clicked:
        cleaned = comment_text.strip()
        if not cleaned:
            st.warning("Please enter some text before clicking Analyze.")
            st.stop()
        if len(cleaned) < MIN_CHARS:
            st.warning(f"Input is too short. Enter at least {MIN_CHARS} characters.")
            st.stop()
        if len(cleaned) > MAX_CHARS:
            st.warning(f"Input is too long. Maximum allowed length is {MAX_CHARS} characters.")
            st.stop()

        prob_toxic = float(model.predict_proba([cleaned])[0][1])
        pred = int(model.predict([cleaned])[0])
        label = "Toxic" if pred == 1 else "Non-toxic"
        confidence = prob_toxic if pred == 1 else (1 - prob_toxic)
        band, color = risk_band(prob_toxic)

        st.markdown(
            f"""
            <div class="result-card">
              <p class="result-title">Prediction</p>
              <p class="result-label">{label}</p>
              <p class="result-meta">Confidence: {confidence:.2%}</p>
              <p class="result-meta">P(toxic): {prob_toxic:.2%}</p>
              <span class="band-chip" style="color:{color}; border:1px solid {color}33;">{band}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob_toxic, 0.0), 1.0))


if __name__ == "__main__":
    main()
