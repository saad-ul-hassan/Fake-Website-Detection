"""Streamlit app for Fake Website Detection Using Machine Learning."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from feature_extraction import FEATURE_COLUMNS, explain_features, extract_features
from train_model import MODEL_PATH, train_and_save_model


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Fake Website Detection",
    page_icon=":lock:",
    layout="wide",
)


@st.cache_resource
def load_model_package():
    """Load the saved model, training it once if the file is missing."""
    if not MODEL_PATH.exists():
        return train_and_save_model()
    return joblib.load(MODEL_PATH)


def prediction_label(probability: float) -> str:
    """Convert phishing probability into a readable risk level."""
    if probability >= 0.70:
        return "High Risk - Phishing"
    if probability >= 0.40:
        return "Medium Risk - Suspicious"
    return "Low Risk - Likely Safe"


def render_prediction_page(model_package: dict):
    """Main URL prediction interface."""
    st.title("Fake Website Detection Using Machine Learning")
    st.caption("URL-based phishing detection for Information Security analysis")

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        url = st.text_input(
            "Enter website URL",
            placeholder="https://example.com/login",
        )
        predict = st.button("Predict", type="primary", use_container_width=True)

        if predict:
            if not url.strip():
                st.warning("Please enter a website URL.")
                return

            features = extract_features(url)
            feature_row = pd.DataFrame([features])[FEATURE_COLUMNS]
            model = model_package["model"]

            if hasattr(model, "predict_proba"):
                phishing_probability = float(model.predict_proba(feature_row)[0][1])
            else:
                phishing_probability = float(model.predict(feature_row)[0])

            result = prediction_label(phishing_probability)
            is_phishing = phishing_probability >= 0.40

            st.metric("Risk Score", f"{phishing_probability * 100:.1f}%")
            if is_phishing:
                st.error(result)
            else:
                st.success(result)

            st.subheader("Security Explanation")
            explanations = explain_features(features)
            for title, explanation in explanations.items():
                st.info(f"**{title}:** {explanation}")

            st.subheader("Extracted URL Features")
            st.dataframe(feature_row.T.rename(columns={0: "Value"}), use_container_width=True)

    with right:
        st.subheader("Model Summary")
        st.write(f"Best selected model: **{model_package['best_model_name']}**")
        st.write(
            "The system compares Logistic Regression, Decision Tree, Random Forest, "
            "and SVM, then selects the best model using F1-score and accuracy."
        )
        st.image(str(BASE_DIR / "assets" / "feature_importance.png"))


def render_performance_page(model_package: dict):
    """Show model comparison and confusion matrix."""
    st.title("Model Performance")
    metrics = model_package["metrics"].copy()
    percentage_metrics = metrics.copy()
    for column in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        percentage_metrics[column] = (percentage_metrics[column] * 100).round(2)

    st.dataframe(percentage_metrics, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Confusion Matrix")
        st.image(str(BASE_DIR / "assets" / "confusion_matrix.png"))
    with col2:
        st.subheader("Accuracy Comparison")
        st.image(str(BASE_DIR / "assets" / "accuracy_comparison.png"))


def render_feature_analysis_page(model_package: dict):
    """Show feature importance and explain the selected URL signals."""
    st.title("Feature Analysis")
    st.write(
        "The model focuses on URL structure and security indicators that commonly "
        "separate legitimate websites from phishing attempts."
    )

    importance_df = model_package["feature_importance"].copy()
    st.image(str(BASE_DIR / "assets" / "feature_importance.png"))
    st.dataframe(importance_df, use_container_width=True, hide_index=True)

    st.subheader("Feature Meanings")
    descriptions = pd.DataFrame(
        [
            ("URL length", "Long URLs can hide malicious parameters."),
            ("Number of dots", "Many dots may indicate confusing subdomains."),
            ("Number of hyphens", "Hyphens are often used in fake brand domains."),
            ("IP address", "Phishing links sometimes use IPs instead of domains."),
            ("HTTPS usage", "Missing HTTPS is risky for credential entry."),
            ("Subdomains", "Extra subdomains can imitate trusted services."),
            ("Suspicious keywords", "Words like login or verify often appear in scams."),
            ("Special characters", "Unusual symbols can support obfuscation."),
            ("Domain age", "New or unknown domains can be higher risk."),
            ("URL entropy", "Random-looking URLs may indicate generated links."),
        ],
        columns=["Feature", "Explanation"],
    )
    st.dataframe(descriptions, use_container_width=True, hide_index=True)


def main():
    model_package = load_model_package()

    page = st.sidebar.radio(
        "Navigation",
        ["URL Prediction", "Model Performance", "Feature Analysis"],
    )
    st.sidebar.markdown("---")
    st.sidebar.write("Final semester project")
    st.sidebar.write("BS Artificial Intelligence / Information Security")

    if page == "URL Prediction":
        render_prediction_page(model_package)
    elif page == "Model Performance":
        render_performance_page(model_package)
    else:
        render_feature_analysis_page(model_package)


if __name__ == "__main__":
    main()
