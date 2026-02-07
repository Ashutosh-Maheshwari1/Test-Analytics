from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn
import logging
from src.utils import load_config, setup_logging
from src.model_trainer import ModelTrainer
from src.feature_extractor import FeatureExtractor

app = FastAPI(title="Text Classification API")


class PredictRequest(BaseModel):
    text: str


@app.on_event("startup")
def load_artifacts():
    global cfg, logger, trainer, extractor
    cfg = load_config()
    logger = setup_logging(cfg['logging']['level'])
    trainer = ModelTrainer(cfg)
    trainer.load_model("models/text_classification_model.pkl")
    extractor = FeatureExtractor(cfg)
    extractor.load_vectorizer("models/vectorizer.pkl")
    logger.info("Model and vectorizer loaded")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    processed = cfg and extractor.transform([req.text])
    pred = trainer.predict(processed)[0]
    confidence = None
    try:
        if hasattr(trainer.model, 'predict_proba'):
            confidence = trainer.model.predict_proba(processed).max()
        else:
            confidence = abs(trainer.model.decision_function(processed)[0])
    except Exception:
        confidence = None
    label = "positive" if pred == 1 else "negative"
    return {"label": label, "prediction": int(pred), "confidence": float(confidence) if confidence is not None else None}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
