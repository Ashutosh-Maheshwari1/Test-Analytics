import os
import pickle
import sys
from pathlib import Path

# ensure project root is on sys.path so `src` imports work during pytest
sys.path.append(str(Path(__file__).resolve().parents[1]))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fastapi.testclient import TestClient


def _ensure_dummy_model_exists():
    os.makedirs("models", exist_ok=True)
    vec_path = os.path.join("models", "vectorizer.pkl")
    model_path = os.path.join("models", "text_classification_model.pkl")
    if os.path.exists(vec_path) and os.path.exists(model_path):
        return

    corpus = ["this is spam", "this is ham", "buy now", "hello friend"]
    y = [1, 0, 1, 0]
    vec = TfidfVectorizer()
    X = vec.fit_transform(corpus)
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)

    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)


# Ensure models are present before importing the app (startup will load them)
_ensure_dummy_model_exists()

from src.api import app  # noqa: E402


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json().get("status") in ("ok", "healthy", "up")


def test_predict():
    with TestClient(app) as client:
        payload = {"text": "buy cheap products now"}
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert "prediction" in data
        assert "confidence" in data or "probability" in data or "score" in data
