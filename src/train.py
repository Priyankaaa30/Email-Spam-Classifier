"""
train.py
--------
Email Spam Classifier - Full pipeline:
1. Load & explore the dataset (EDA)
2. Clean text
3. TF-IDF feature extraction
4. Train & compare Naive Bayes and Logistic Regression
5. Evaluate best model (accuracy, precision, recall, F1, confusion matrix)
6. Save visualizations to outputs/
7. Save trained model + vectorizer to outputs/ for reuse in predict.py
"""

import sys
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

sys.path.append(os.path.dirname(__file__))
from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "emails.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_style("whitegrid")

def main():
    # ---------- 1. Load data ----------
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} emails. Columns: {list(df.columns)}")
    print(df['label'].value_counts())

    # ---------- 2. EDA: class distribution ----------
    plt.figure(figsize=(6, 4))
    sns.countplot(x="label", data=df, hue="label", palette=["#4C72B0", "#DD8452"], legend=False)
    plt.title("Class Distribution: Spam vs Ham")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # message length feature (for EDA)
    df["length"] = df["text"].apply(len)
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="length", hue="label", bins=30, kde=True, palette=["#4C72B0", "#DD8452"])
    plt.title("Email Length Distribution by Class")
    plt.xlabel("Character Length")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "length_distribution.png"), dpi=150)
    plt.close()

    # ---------- 3. Clean text ----------
    df["clean_text"] = df["text"].apply(clean_text)

    # ---------- 4. Train/test split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # ---------- 5. TF-IDF vectorization ----------
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ---------- 6. Train & compare models ----------
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, pos_label="spam"),
            "recall": recall_score(y_test, preds, pos_label="spam"),
            "f1": f1_score(y_test, preds, pos_label="spam"),
            "preds": preds
        }
        print(f"\n=== {name} ===")
        print(f"Accuracy : {results[name]['accuracy']:.4f}")
        print(f"Precision: {results[name]['precision']:.4f}")
        print(f"Recall   : {results[name]['recall']:.4f}")
        print(f"F1 Score : {results[name]['f1']:.4f}")

    # ---------- 7. Model comparison chart ----------
    comp_df = pd.DataFrame({
        name: {k: v for k, v in res.items() if k in ["accuracy", "precision", "recall", "f1"]}
        for name, res in results.items()
    }).T
    comp_df.plot(kind="bar", figsize=(8, 5), colormap="viridis")
    plt.title("Model Comparison: Naive Bayes vs Logistic Regression")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # ---------- 8. Pick best model (by F1) ----------
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name}")

    # ---------- 9. Confusion matrix for best model ----------
    cm = confusion_matrix(y_test, results[best_name]["preds"], labels=["ham", "spam"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ---------- 10. Top predictive words (for Logistic Regression / NB) ----------
    feature_names = vectorizer.get_feature_names_out()
    if best_name == "Logistic Regression":
        coefs = best_model.coef_[0]
        top_spam_idx = coefs.argsort()[-15:][::-1]
        top_ham_idx = coefs.argsort()[:15]
        top_spam_words = [(feature_names[i], coefs[i]) for i in top_spam_idx]
        top_ham_words = [(feature_names[i], coefs[i]) for i in top_ham_idx]
    else:
        log_prob = best_model.feature_log_prob_
        classes = list(best_model.classes_)
        spam_i, ham_i = classes.index("spam"), classes.index("ham")
        diff = log_prob[spam_i] - log_prob[ham_i]
        top_spam_idx = diff.argsort()[-15:][::-1]
        top_ham_idx = diff.argsort()[:15]
        top_spam_words = [(feature_names[i], diff[i]) for i in top_spam_idx]
        top_ham_words = [(feature_names[i], diff[i]) for i in top_ham_idx]

    words, scores = zip(*top_spam_words)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=list(scores), y=list(words), color="#DD8452")
    plt.title("Top Words Indicating SPAM")
    plt.xlabel("Weight")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "top_spam_words.png"), dpi=150)
    plt.close()

    # ---------- 11. Save classification report ----------
    report = classification_report(y_test, results[best_name]["preds"])
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Best Model: {best_name}\n\n")
        f.write(report)
        f.write("\n\nModel Comparison:\n")
        f.write(comp_df.to_string())

    # ---------- 12. Save model + vectorizer ----------
    joblib.dump(best_model, os.path.join(OUT_DIR, "spam_classifier_model.pkl"))
    joblib.dump(vectorizer, os.path.join(OUT_DIR, "tfidf_vectorizer.pkl"))
    with open(os.path.join(OUT_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    print("\nAll outputs saved to:", OUT_DIR)
    print(report)

if __name__ == "__main__":
    main()
