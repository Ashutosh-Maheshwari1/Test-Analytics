import os
import time
import pickle
import requests


def _ensure_dummy_model_exists():
    os.makedirs("models", exist_ok=True)
    vec_path = os.path.join("models", "vectorizer.pkl")
    model_path = os.path.join("models", "text_classification_model.pkl")
    if os.path.exists(vec_path) and os.path.exists(model_path):
        return
    # If not present, create simple dummy model (this normally is done in CI job)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    corpus = ["this is spam", "this is ham"]
    y = [1, 0]
    vec = TfidfVectorizer()
    X = vec.fit_transform(corpus)
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)


API_URL = os.environ.get("API_URL", "http://localhost:8000")


def test_health_http():
    r = requests.get(f"{API_URL}/health", timeout=5)
    assert r.status_code == 200


def test_predict_http():
    # Ensure models exist on host (CI step creates them and mounts into container)
    _ensure_dummy_model_exists()
    payload = {"text": "buy cheap products now"}
    r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert "prediction" in data
    assert "confidence" in data or data.get("confidence") is None
