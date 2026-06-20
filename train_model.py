"""Train and compare fake website detection models."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_extraction import FEATURE_COLUMNS, extract_features


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "phishing_dataset.csv"
MODEL_PATH = BASE_DIR / "saved_model.pkl"
ASSETS_DIR = BASE_DIR / "assets"


def load_dataset() -> pd.DataFrame:
    """Load the URL dataset and build feature columns if needed."""
    dataset = pd.read_csv(DATASET_PATH)
    if "label" not in dataset.columns:
        raise ValueError("Dataset must contain a label column: 0=safe, 1=phishing")

    if not set(FEATURE_COLUMNS).issubset(dataset.columns):
        if "url" not in dataset.columns:
            raise ValueError("Dataset needs either feature columns or a url column.")
        features = dataset["url"].apply(
            lambda value: extract_features(value, include_domain_age=False)
        )
        features_df = pd.DataFrame(features.tolist())
        dataset = pd.concat([dataset[["url", "label"]], features_df], axis=1)

    return dataset


def build_models() -> dict:
    """Create the required machine learning models."""
    def make_scaler() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[("scale", StandardScaler(), FEATURE_COLUMNS)],
            remainder="drop",
        )

    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", make_scaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=160, max_depth=9, random_state=42, class_weight="balanced"
        ),
        "SVM": Pipeline(
            [
                ("scaler", make_scaler()),
                ("model", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
    }


def evaluate_models(x_train, x_test, y_train, y_test) -> tuple:
    """Train all candidate models and return metrics plus the best model."""
    results = []
    trained_models = {}

    for name, model in build_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1 Score": f1_score(y_test, predictions, zero_division=0),
            }
        )
        trained_models[name] = model

    metrics_df = pd.DataFrame(results).sort_values(
        by=["F1 Score", "Accuracy"], ascending=False
    )
    best_model_name = metrics_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    return metrics_df, best_model_name, best_model


def save_visualizations(metrics_df: pd.DataFrame, model, x_test, y_test) -> dict:
    """Save confusion matrix, accuracy chart, and feature importance images."""
    ASSETS_DIR.mkdir(exist_ok=True)
    image_paths = {
        "confusion_matrix": ASSETS_DIR / "confusion_matrix.png",
        "accuracy_chart": ASSETS_DIR / "accuracy_comparison.png",
        "feature_importance": ASSETS_DIR / "feature_importance.png",
    }

    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Safe", "Phishing"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Best Model")
    plt.tight_layout()
    plt.savefig(image_paths["confusion_matrix"], dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(metrics_df["Model"], metrics_df["Accuracy"], color="#2f80ed")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Accuracy Comparison")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(image_paths["accuracy_chart"], dpi=160)
    plt.close()

    importances = get_feature_importance(model, x_test)
    plt.figure(figsize=(8, 5))
    plt.barh(importances["Feature"], importances["Importance"], color="#27ae60")
    plt.xlabel("Importance")
    plt.title("Feature Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(image_paths["feature_importance"], dpi=160)
    plt.close()

    return {key: str(value) for key, value in image_paths.items()}


def get_feature_importance(model, x_sample: pd.DataFrame) -> pd.DataFrame:
    """Return feature importance for tree models or permutation-style fallback."""
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_[0])
    else:
        baseline = model.predict_proba(x_sample)[:, 1].mean()
        values = []
        for column in FEATURE_COLUMNS:
            modified = x_sample.copy()
            modified[column] = modified[column].sample(frac=1, random_state=42).values
            values.append(abs(baseline - model.predict_proba(modified)[:, 1].mean()))

    importance_df = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": values})
    return importance_df.sort_values("Importance", ascending=False)


def train_and_save_model() -> dict:
    """Main training function used by both CLI and Streamlit."""
    dataset = load_dataset()
    x = dataset[FEATURE_COLUMNS]
    y = dataset["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    metrics_df, best_model_name, best_model = evaluate_models(
        x_train, x_test, y_train, y_test
    )
    image_paths = save_visualizations(metrics_df, best_model, x_test, y_test)
    feature_importance_df = get_feature_importance(best_model, x_test)

    model_package = {
        "model": best_model,
        "best_model_name": best_model_name,
        "metrics": metrics_df,
        "feature_columns": FEATURE_COLUMNS,
        "feature_importance": feature_importance_df,
        "image_paths": image_paths,
    }
    joblib.dump(model_package, MODEL_PATH)
    metrics_df.to_csv(ASSETS_DIR / "model_metrics.csv", index=False)
    feature_importance_df.to_csv(ASSETS_DIR / "feature_importance.csv", index=False)
    return model_package


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "42")
    package = train_and_save_model()
    print("Training complete")
    print(f"Best model: {package['best_model_name']}")
    print(f"Saved model: {MODEL_PATH}")
    print(package["metrics"].to_string(index=False))
