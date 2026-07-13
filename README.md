# 📧 Email Spam Classifier

**Intern Name:** Priyanka Rajput
**Intern ID:** CITS5464
**Internship Domain:** Artificial Intelligence
**No. of Weeks:** 4 Weeks
**Project Name:** Task 1 — Email Spam Classifier
**Project Scope:** Build a machine learning model that classifies emails as **Spam** or **Ham (legitimate)** using Natural Language Processing (NLP) and classification algorithms.

---

## 📌 Project Overview

This project implements a complete end-to-end email spam detection pipeline:

1. **Data Loading & Exploratory Data Analysis (EDA)** — class balance, message length distribution
2. **Text Preprocessing** — lowercasing, URL/number normalization, punctuation removal, stopword removal
3. **Feature Extraction** — TF-IDF vectorization (unigrams + bigrams)
4. **Model Training & Comparison** — Naive Bayes vs Logistic Regression
5. **Evaluation** — Accuracy, Precision, Recall, F1-score, Confusion Matrix
6. **Explainability** — top words driving spam predictions
7. **Prediction Interface** — classify any custom email text

---

## 🗂️ Project Structure

```
EmailSpamClassifier/
│
├── data/
│   ├── generate_dataset.py     # generates the labeled email dataset
│   └── emails.csv              # 700 labeled emails (spam/ham)
│
├── src/
│   ├── preprocess.py           # text cleaning utilities
│   ├── train.py                # full training + evaluation pipeline
│   └── predict.py              # classify new/custom email text
│
├── notebooks/
│   └── EmailSpamClassifier.ipynb   # notebook version for walkthrough
│
├── outputs/
│   ├── class_distribution.png
│   ├── length_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── top_spam_words.png
│   ├── classification_report.txt
│   ├── spam_classifier_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The dataset (`data/emails.csv`) contains **700 labeled emails** (350 spam, 350 ham), generated
via `generate_dataset.py` using realistic templated spam/marketing/legitimate-email patterns
with injected noise (typos, varied phrasing) to reflect real-world text variability.

> In place of this, you may substitute a public dataset such as the
> [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) or a
> Kaggle spam-mail dataset — the pipeline (`src/train.py`) works with any CSV that has
> `text` and `label` columns.

---

## ⚙️ How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate the dataset
python data/generate_dataset.py

# 3. Train the model (saves plots + model to outputs/)
python src/train.py

# 4. Classify a custom email
python src/predict.py "Congratulations! You've won a free prize, click here!"
```

---

## 🤖 Models Used

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Naive Bayes | 0.993 | 0.986 | 1.000 | 0.993 |
| **Logistic Regression (Best)** | **1.000** | **1.000** | **1.000** | **1.000** |

*(Exact metrics may vary slightly on regeneration due to the random train/test split.)*

---

## 📈 Results & Visualizations

| Visualization | Description |
|---|---|
| `class_distribution.png` | Spam vs Ham balance in the dataset |
| `length_distribution.png` | Email character length by class |
| `model_comparison.png` | Naive Bayes vs Logistic Regression metrics |
| `confusion_matrix.png` | True vs predicted labels for the best model |
| `top_spam_words.png` | Words most strongly associated with spam |

---

## 🧠 Key Learnings

- Preprocessing (stopword removal, normalization) significantly affects classifier quality
- TF-IDF with bigrams captures phrase-level spam cues (e.g. "click here", "act now")
- Logistic Regression slightly outperformed Naive Bayes on this dataset, likely due to its
  ability to weigh overlapping/ambiguous vocabulary more effectively
- Precision/Recall trade-off matters in spam detection — false positives (legit mail marked spam)
  are usually costlier than false negatives

---

## 🔮 Future Improvements

- Train on a larger, real-world public dataset for stronger generalization
- Add deep learning models (LSTM / BERT-based classifiers)
- Deploy as a Flask/Streamlit web app for live email checking
- Add cross-validation and hyperparameter tuning (GridSearchCV)

---

## 🛠️ Tech Stack

Python · pandas · scikit-learn · matplotlib · seaborn · joblib
