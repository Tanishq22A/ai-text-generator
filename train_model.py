"""
train_model.py
--------------
Trains a TF-IDF + Logistic Regression classifier on the HC3 dataset.
Dataset: Hello-SimpleAI/HC3 (HuggingFace)
  - Label 0 → Human written
  - Label 1 → AI generated (ChatGPT)
"""

import re
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report


# ── 1. Load Dataset ──────────────────────────────────────────────────────────

def load_hc3():
    """Load HC3 dataset from HuggingFace and return raw dataset object."""
    print("Loading HC3 dataset...")
    dataset = load_dataset("Hello-SimpleAI/HC3", "all")
    return dataset["train"]


# ── 2. Preprocess ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, strip extra whitespace and non-ASCII characters."""
    text = text.lower()
    text = re.sub(r"[^\x00-\x7F]+", " ", text)   # remove non-ASCII
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_dataframe(raw_dataset) -> pd.DataFrame:
    """
    Flatten HC3 into a DataFrame with columns [text, label].
    Each row in HC3 has:
      - human_answers: list of human responses
      - chatgpt_answers: list of ChatGPT responses
    """
    records = []

    for row in raw_dataset:
        for answer in row["human_answers"]:
            if answer.strip():
                records.append({"text": clean_text(answer), "label": 0})

        for answer in row["chatgpt_answers"]:
            if answer.strip():
                records.append({"text": clean_text(answer), "label": 1})

    df = pd.DataFrame(records)
    df = df[df["text"].str.len() > 30]   # drop very short texts
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset size: {len(df)} samples  |  Human: {(df.label==0).sum()}  AI: {(df.label==1).sum()}")
    return df


# ── 3. Train ─────────────────────────────────────────────────────────────────

def train(df: pd.DataFrame):
    """Vectorize text and train Logistic Regression. Return model + vectorizer."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # TF-IDF: captures word importance across the corpus
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),    # unigrams + bigrams
        sublinear_tf=True,     # apply log normalization to TF
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # Logistic Regression: fast, interpretable, strong baseline for text
    model = LogisticRegression(max_iter=1000, C=5.0, solver="lbfgs")
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Human", "AI"]))

    return model, vectorizer


# ── 4. Save ───────────────────────────────────────────────────────────────────

def save_artifacts(model, vectorizer):
    joblib.dump(model,      "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("Saved: model.pkl, vectorizer.pkl")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    raw  = load_hc3()
    df   = build_dataframe(raw)
    model, vectorizer = train(df)
    save_artifacts(model, vectorizer)
