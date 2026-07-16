"""
mlJudge.py
----------
This module is the "Predictive Regression Model" that scores each agent's
argument. It converts raw debate TEXT into NUMERIC features, then feeds those
features into a scikit-learn RandomForestRegressor trained on a mock dataset
of historical debates (historical_debates.csv) to predict a 1-10
"persuasiveness score".

Why these specific features (documented per the Code Cleanliness rubric):
- word_count: Longer, more developed arguments generally correlate with
  higher perceived effort/persuasiveness in the mock training data.
- complexity_score (avg word length): A rough, dependency-free proxy for
  vocabulary sophistication. Longer average word length tends to signal
  more technical/formal language, which historically scores higher.
- sentiment_score: A lightweight lexicon-based polarity score (-1 to 1).
  We deliberately avoid pulling in NLTK/VADER here so the project has ZERO
  extra downloads beyond `pip install scikit-learn` - this keeps the
  "Step 1: Initialize the Environment" instructions accurate. Strongly
  positive OR strongly negative language (conviction) tends to be more
  persuasive than flat, neutral language.
- exclamation_count: A crude proxy for rhetorical emphasis/emotional appeal.

We use a RandomForestRegressor (rather than plain LinearRegression) because
the relationship between these features and a human persuasiveness rating is
unlikely to be purely linear, and a small forest handles that non-linearity
without needing much data or tuning.
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Feature column order MUST match between training and inference,
# otherwise the model will silently score on mismatched columns.
FEATURE_COLUMNS = ["word_count", "complexity_score", "sentiment_score", "exclamation_count"]

# A tiny, dependency-free sentiment lexicon. This is intentionally simple -
# it is a *feature engineering* shortcut, not a claim of state-of-the-art
# sentiment analysis.
_POSITIVE_WORDS = {
    "great", "strong", "clear", "proven", "effective", "success", "successful",
    "benefit", "benefits", "improve", "improves", "improved", "advantage",
    "advantages", "growth", "opportunity", "innovative", "reliable", "efficient",
    "confident", "undeniable", "compelling", "powerful", "significant", "gains",
}
_NEGATIVE_WORDS = {
    "fail", "fails", "failed", "failure", "risk", "risks", "risky", "danger",
    "dangerous", "flawed", "weak", "weakness", "problem", "problems", "crisis",
    "threat", "threats", "unemployment", "collapse", "unfair", "harmful",
    "wrong", "mistaken", "unsustainable", "concerning", "alarming",
}


class DebateRegressionJudge:
    def __init__(self):
        self.model = None  # Trained RandomForestRegressor lives here after train_model()
        self.last_training_metrics = None

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def extract_NLP_features(self, text):
        """
        Machine Learning models require NUMBERS, not text.
        Convert the raw text into mathematical features.
        """
        if not text or not text.strip():
            return {"word_count": 0, "complexity_score": 0.0, "sentiment_score": 0.0, "exclamation_count": 0}

        words = text.split()
        word_count = len(words)

        # complexity_score: average word length, a cheap proxy for
        # vocabulary/formality without needing a syllable-counting library.
        clean_words = [w.strip(".,!?;:\"'()") for w in words]
        clean_words = [w for w in clean_words if w]
        avg_word_len = (sum(len(w) for w in clean_words) / len(clean_words)) if clean_words else 0.0
        complexity_score = round(avg_word_len, 3)

        # sentiment_score: lexicon-based polarity in range [-1, 1]
        lowered = [w.lower().strip(".,!?;:\"'()") for w in words]
        pos_hits = sum(1 for w in lowered if w in _POSITIVE_WORDS)
        neg_hits = sum(1 for w in lowered if w in _NEGATIVE_WORDS)
        total_hits = pos_hits + neg_hits
        sentiment_score = round((pos_hits - neg_hits) / total_hits, 3) if total_hits > 0 else 0.0

        exclamation_count = text.count("!")

        return {
            "word_count": word_count,
            "complexity_score": complexity_score,
            "sentiment_score": sentiment_score,
            "exclamation_count": exclamation_count,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train_model(self, dataset_path):
        """
        Trains the Regression Model to score debates based on the mock
        historical dataset (historical_debates.csv).
        """
        if not os.path.isabs(dataset_path):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            dataset_path = os.path.join(project_root, dataset_path)

        print(f"Loading dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)

        # If the CSV only has raw text (no precomputed features), derive
        # the numeric features from it. Our shipped CSV already has the
        # numeric columns directly, which keeps training fast.
        if "argument_text" in df.columns:
            extracted = df["argument_text"].apply(self.extract_NLP_features).apply(pd.Series)
            df = pd.concat([df, extracted], axis=1)

        X = df[FEATURE_COLUMNS]
        y = df["human_persuasiveness_score"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)
        mse = float(mean_squared_error(y_test, predictions))
        r2 = float(r2_score(y_test, predictions))

        self.last_training_metrics = {"mse": round(mse, 4), "r2_score": round(r2, 4)}
        print(f"Model Trained! MSE={mse:.4f}  R2={r2:.4f}")

        return self.last_training_metrics

    # ------------------------------------------------------------------
    # Inference (called live during the debate)
    # ------------------------------------------------------------------
    def predict_score(self, text):
        """
        This is called live during the AI debate to judge the LLM's argument.
        Returns a float score clamped to the 1-10 range expected by the UI.
        """
        if self.model is None:
            raise Exception("Model is not trained yet! Call train_model() first.")

        features = self.extract_NLP_features(text)
        feature_vector = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

        raw_score = self.model.predict(feature_vector)[0]
        clamped = max(1.0, min(10.0, float(raw_score)))
        return round(clamped, 2)
    def predict_score_for_turns(self, texts):
        """
        Scores a LIST of individual argument turns (rather than one giant
        concatenated blob) and returns the AVERAGE score.

        Why this matters: our training data (historical_debates.csv) only
        contains single-argument word counts in the 20-140 range. If we
        concatenate an entire multi-round debate into one string before
        scoring, word_count can balloon to 400-600+, which is far outside
        anything the RandomForestRegressor was trained on. Tree-based models
        don't extrapolate well - out-of-range inputs tend to fall into the
        same extreme leaf node for both agents, producing identical (tied)
        scores. Scoring each turn individually and averaging keeps every
        input within the model's trained range, so scores stay meaningful
        and differentiated between agents.
        """
        if not texts:
            return 1.0

        scores = [self.predict_score(t) for t in texts if t and t.strip()]
        if not scores:
            return 1.0

        return round(sum(scores) / len(scores), 2)