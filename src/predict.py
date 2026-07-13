"""
predict.py
----------
Load the trained model + vectorizer and classify new email text as
spam or ham. Can be used interactively or imported as a function.

Usage:
    python src/predict.py "You have won a free prize, click here!"
"""

import sys
import os
import joblib

sys.path.append(os.path.dirname(__file__))
from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

_model = None
_vectorizer = None


def _load():
    global _model, _vectorizer
    if _model is None:
        _model = joblib.load(os.path.join(OUT_DIR, "spam_classifier_model.pkl"))
        _vectorizer = joblib.load(os.path.join(OUT_DIR, "tfidf_vectorizer.pkl"))


def predict_email(text: str):
    """Returns (label, confidence) for a given email text."""
    _load()
    cleaned = clean_text(text)
    vec = _vectorizer.transform([cleaned])
    label = _model.predict(vec)[0]
    proba = _model.predict_proba(vec)[0]
    classes = list(_model.classes_)
    confidence = proba[classes.index(label)]
    return label, confidence


if __name__ == "__main__":
    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:])
    else:
        email_text = input("Enter email text to classify:\n> ")

    label, confidence = predict_email(email_text)
    print(f"\nPrediction: {label.upper()}  (confidence: {confidence:.2%})")

    # A few built-in demo examples
    print("\n--- Demo predictions ---")
    demos = [
        "Congratulations! You've won a $1000 gift card, click here to claim now!",
        "Hi team, please review the attached report before our meeting tomorrow.",
        "URGENT: verify your account now or it will be suspended within 24 hours.",
        "Hey, are we still on for lunch on Friday at 1pm?",
    ]
    for d in demos:
        lbl, conf = predict_email(d)
        print(f"[{lbl.upper():5s} {conf:.0%}] {d}")
