"""
train_model.py
--------------
Trains the phishing-detection ML model with scikit-learn.

Pipeline:
  1. Load labeled emails.csv (subject, body, from_header, auth_header, label)
  2. For each row: extract URLs + engineered numeric features (feature_extraction.py)
  3. Combine TWO feature sources:
       a) TF-IDF vector over subject+body text
       b) Engineered numeric features (urgency words, URL risk flags, SPF/DKIM/DMARC, ...)
     via sklearn's FeatureUnion / ColumnTransformer equivalent (we hstack sparse matrices)
  4. Train a RandomForestClassifier
  5. Evaluate: accuracy, precision/recall/F1, confusion matrix (printed + saved as PNG)
  6. Persist model + vectorizer + scaler to disk with joblib, for app.py to load

Run:
    python model/train_model.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score,
)
from scipy.sparse import hstack, csr_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from feature_extraction import extract_urls, analyze_urls, build_feature_row, FEATURE_COLUMNS

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "emails.csv")
MODEL_DIR = os.path.dirname(__file__)


def load_data():
    df = pd.read_csv(DATA_PATH).fillna("")
    return df


def build_features(df):
    text_inputs = []
    numeric_rows = []
    for _, row in df.iterrows():
        subject, body = row["subject"], row["body"]
        urls = extract_urls(body)
        url_details = analyze_urls(urls)
        feats = build_feature_row(subject, body, row["from_header"], row["auth_header"], url_details)
        numeric_rows.append([feats[c] for c in FEATURE_COLUMNS])
        text_inputs.append(f"{subject}\n{body}")
    numeric_df = pd.DataFrame(numeric_rows, columns=FEATURE_COLUMNS)
    return text_inputs, numeric_df


def main():
    print("Loading dataset...")
    df = load_data()
    print(f"  {len(df)} rows loaded. Label distribution:\n{df['label'].value_counts()}\n")

    print("Extracting features (TF-IDF text + engineered numeric features)...")
    text_inputs, numeric_df = build_features(df)
    y = df["label"].values

    X_text_train, X_text_test, X_num_train, X_num_test, y_train, y_test = train_test_split(
        text_inputs, numeric_df.values, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english", ngram_range=(1, 2))
    X_text_train_vec = vectorizer.fit_transform(X_text_train)
    X_text_test_vec = vectorizer.transform(X_text_test)

    print("Scaling numeric features...")
    scaler = StandardScaler()
    X_num_train_scaled = scaler.fit_transform(X_num_train)
    X_num_test_scaled = scaler.transform(X_num_test)

    X_train = hstack([X_text_train_vec, csr_matrix(X_num_train_scaled)])
    X_test = hstack([X_text_test_vec, csr_matrix(X_num_test_scaled)])

    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    clf.fit(X_train, y_train)

    print("\nEvaluating on held-out test set...")
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"])

    print(f"\nAccuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print("                 Pred: Legit   Pred: Phishing")
    print(f"Actual: Legit      {cm[0][0]:>6}         {cm[0][1]:>6}")
    print(f"Actual: Phishing   {cm[1][0]:>6}         {cm[1][1]:>6}")
    print("\nClassification report:\n", report)

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legitimate", "Phishing"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix (Accuracy: {acc:.2%})")
    plt.tight_layout()
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"\nSaved confusion matrix plot -> {cm_path}")

    # Persist everything app.py needs at inference time
    joblib.dump(clf, os.path.join(MODEL_DIR, "phishing_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "numeric_scaler.pkl"))

    metrics = {
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
        "labels": ["Legitimate", "Phishing"],
        "n_train": len(y_train),
        "n_test": len(y_test),
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics.json, phishing_model.pkl, tfidf_vectorizer.pkl, numeric_scaler.pkl in {MODEL_DIR}")


if __name__ == "__main__":
    main()
