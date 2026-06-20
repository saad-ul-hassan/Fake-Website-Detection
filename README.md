# Fake Website Detection Using Machine Learning

This is a complete BS Artificial Intelligence / Information Security final semester project. It detects whether a website URL is likely safe or phishing by extracting security-related URL features and comparing multiple machine learning models.

## Features

- Modern Streamlit web application
- URL input and phishing prediction
- Risk score with Safe / Suspicious / Phishing result
- Security explanation panel
- Model performance page
- Feature analysis page
- Confusion matrix visualization
- Accuracy comparison chart
- Feature importance graph
- Saved trained model using Joblib

## Extracted Security Features

The system extracts these features from each URL:

- URL length
- Number of dots
- Number of hyphens
- Presence of IP address
- HTTPS usage
- Number of subdomains
- Presence of suspicious keywords: `login`, `verify`, `update`, `secure`, `banking`, `account`, `password`
- Number of special characters
- Domain age, when WHOIS data is available
- URL entropy

## Machine Learning Models

The training script compares:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine

The best model is selected automatically using F1-score and accuracy. The trained package is saved as `saved_model.pkl`.

## Project Structure

```text
fake_website_detection/
│
├── app.py
├── train_model.py
├── feature_extraction.py
├── phishing_dataset.csv
├── saved_model.pkl
├── requirements.txt
├── README.md
└── assets/
```

## Installation

1. Open a terminal in the project folder.

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the virtual environment:

```bash
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

4. Install requirements:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train_model.py
```

This creates:

- `saved_model.pkl`
- `assets/confusion_matrix.png`
- `assets/accuracy_comparison.png`
- `assets/feature_importance.png`
- `assets/model_metrics.csv`

## Run the Streamlit App

Run:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Dataset

The included `phishing_dataset.csv` is a starter educational dataset containing safe and phishing-style URLs. For final reporting, you can also replace it with a larger public phishing URL dataset, as long as it contains:

- `url`
- `label`

Where:

- `0` means safe
- `1` means phishing

The training script will automatically extract the required feature columns from URLs.

## Sample Screenshots Description

Use these descriptions in your report if you capture screenshots from the running app:

1. **URL Prediction Page:** Shows the project title, URL input box, Predict button, risk score, result message, explanation panel, and extracted feature table.
2. **Model Performance Page:** Shows model comparison metrics and visualizations for confusion matrix and accuracy comparison.
3. **Feature Analysis Page:** Shows feature importance graph and explains how each URL feature contributes to phishing detection.

## Viva Explanation

In a viva, explain the project in this flow:

1. The user enters a website URL.
2. The system extracts URL-based security features.
3. The trained machine learning model predicts phishing probability.
4. The app converts the probability into a risk score.
5. The explanation panel shows which URL properties increased or reduced risk.
6. The model performance page proves that multiple algorithms were compared before selecting the best model.

## Limitations

- URL-based models cannot guarantee perfect phishing detection.
- Domain age depends on WHOIS availability and may be unknown.
- Real-world deployment should use a larger and frequently updated phishing dataset.
- A production system should also inspect page content, SSL certificate details, redirects, and blacklist reputation.
