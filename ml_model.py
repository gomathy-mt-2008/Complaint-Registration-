"""
Machine Learning Auto-Triage Module.
Uses TF-IDF Vectorization + Logistic Regression (scikit-learn) to automatically
predict a complaint's Category and Priority from its text description.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEPT_MAP = {
    "Billing": "Finance & Billing",
    "Technical": "IT & Engineering",
    "Delivery/Logistics": "Logistics & Dispatch",
    "Service Quality": "Customer Experience",
    "Safety/Compliance": "Trust, Safety & Legal",
    "Other": "General Support"
}


class ComplaintClassifier:
    """Lightweight NLP classifier trained on the complaints CSV."""

    def __init__(self):
        self.category_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))
        ])
        self.priority_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))
        ])
        self.is_trained = False

    def train(self, df: pd.DataFrame):
        """Train both category and priority models on the provided DataFrame."""
        clean_df = df.dropna(subset=["description", "category", "priority"])
        if len(clean_df) < 10:
            self.is_trained = False
            return

        X = clean_df["description"].astype(str)
        y_cat = clean_df["category"].astype(str)
        y_pri = clean_df["priority"].astype(str)

        self.category_pipeline.fit(X, y_cat)
        self.priority_pipeline.fit(X, y_pri)
        self.is_trained = True

    def predict(self, text: str):
        """Return predicted category, priority, department, and confidence scores."""
        if not self.is_trained or not text.strip():
            return {
                "category": "Other",
                "category_confidence": 0.0,
                "priority": "Medium",
                "priority_confidence": 0.0,
                "department": "General Support"
            }

        cat_pred = self.category_pipeline.predict([text])[0]
        cat_proba = float(max(self.category_pipeline.predict_proba([text])[0]))

        pri_pred = self.priority_pipeline.predict([text])[0]
        pri_proba = float(max(self.priority_pipeline.predict_proba([text])[0]))

        return {
            "category": cat_pred,
            "category_confidence": round(cat_proba * 100, 1),
            "priority": pri_pred,
            "priority_confidence": round(pri_proba * 100, 1),
            "department": DEPT_MAP.get(cat_pred, "General Support")
        }
