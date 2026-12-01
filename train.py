"""Train, evaluate and compare spam classifiers; save the best model.

Run:  python train.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_loader import load_dataset
from src.preprocess import clean_text

RANDOM_STATE = 42
OUT_DIR = "outputs"
MODEL_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def eda(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts()
    print("\nClass distribution:\n", counts.to_string())

    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x="label", data=df, hue="label", palette=["#4C72B0", "#DD5555"], legend=False)
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Class Distribution (Ham vs Spam)")
    plt.xlabel("Label"); plt.ylabel("Number of messages")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig1_class_distribution.png", dpi=150); plt.close()

    df = df.assign(length=df["message"].str.len())
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="length", hue="label", bins=60, element="step",
                 palette=["#4C72B0", "#DD5555"])
    plt.xlim(0, 300)
    plt.title("Message Length Distribution"); plt.xlabel("Characters")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig2_message_length.png", dpi=150); plt.close()
    print("\nMean length by class:\n", df.groupby("label")["length"].mean().round(1).to_string())


def build_models() -> dict:
    tfidf = dict(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    return {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)), ("clf", MultinomialNB(alpha=0.1))]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE))]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced",
                                                     random_state=RANDOM_STATE), cv=5))]),
    }


def plot_confusion(cm, name, idx):
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig{idx}_cm_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()


def main():
    df = load_dataset()
    print(f"Loaded {len(df)} unique messages")
    eda(df)

    df["clean"] = df["message"].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["target"], test_size=0.2, stratify=df["target"],
        random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}  "
          f"(spam share train {y_train.mean():.3f}, test {y_test.mean():.3f})")

    rows, fitted = [], {}
    for i, (name, model) in enumerate(build_models().items(), start=3):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred), 4),
            "Recall": round(recall_score(y_test, pred), 4),
            "F1-Score": round(f1_score(y_test, pred), 4),
        })
        cm = confusion_matrix(y_test, pred)
        plot_confusion(cm, name, i)
        print(f"\n=== {name} ===\n{classification_report(y_test, pred, target_names=['ham', 'spam'], digits=4)}")
        print("Confusion matrix [[TN FP] [FN TP]]:", cm.tolist())
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
    results.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
    print("\nModel comparison:\n", results.to_string(index=False))

    melted = results.melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0.8, 1.0); plt.title("Model Comparison on Test Set")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, frameon=False)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7, padding=1)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig6_model_comparison.png", dpi=150); plt.close()

    best_name = results.iloc[0]["Model"]
    joblib.dump(fitted[best_name], f"{MODEL_DIR}/spam_model.joblib")
    with open(f"{MODEL_DIR}/model_info.json", "w") as f:
        json.dump({"best_model": best_name, "metrics": results.iloc[0].to_dict(),
                   "train_size": len(X_train), "test_size": len(X_test)}, f, indent=2)
    print(f"\nBest model: {best_name} -> saved to {MODEL_DIR}/spam_model.joblib")


if __name__ == "__main__":
    main()
