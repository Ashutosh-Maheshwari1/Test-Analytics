"""
Script for predicting on new text data
"""
import sys
import logging
from src.utils import load_config, setup_logging
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer

def predict_text(text: str, model_path: str, vectorizer_path: str):
    """
    Make prediction on new text
    
    Args:
        text: Input text to classify
        model_path: Path to saved model
        vectorizer_path: Path to saved vectorizer
        
    Returns:
        Prediction (0 or 1) and confidence
    """
    config = load_config()
    logger = setup_logging("INFO")
    
    # Load model and vectorizer
    trainer = ModelTrainer(config)
    trainer.load_model(model_path)
    
    extractor = FeatureExtractor(config)
    extractor.load_vectorizer(vectorizer_path)
    
    # Preprocess text
    preprocessor = TextPreprocessor(config)
    processed_text = preprocessor.preprocess(text)
    
    if not processed_text:
        logger.warning("Text too short after preprocessing")
        return None, 0.0
    
    # Extract features
    features = extractor.transform([processed_text])
    
    # Predict
    prediction = trainer.predict(features)[0]
    
    # Get confidence if available
    if hasattr(trainer.model, 'predict_proba'):
        confidence = trainer.model.predict_proba(features).max()
    else:
        confidence = abs(trainer.model.decision_function(features)[0])
    
    label = "Positive" if prediction == 1 else "Negative"
    
    logger.info(f"Input: {text}")
    logger.info(f"Prediction: {label} (Confidence: {confidence:.4f})")
    
    return prediction, confidence

if __name__ == "__main__":
    if len(sys.argv) > 3:
        text = sys.argv[1]
        model_path = sys.argv[2]
        vectorizer_path = sys.argv[3]
        predict_text(text, model_path, vectorizer_path)
    else:
        print("Usage: python predict.py '<text>' <model_path> <vectorizer_path>")
        print("Example: python predict.py 'This movie is great!' models/text_classification_model.pkl models/vectorizer.pkl")
