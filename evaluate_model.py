"""
Script to evaluate a trained model on new data
"""
import sys
import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import load_config, setup_logging
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.evaluator import ModelEvaluator

def evaluate_model(model_path: str, vectorizer_path: str, data_path: str = None):
    """
    Evaluate a trained model on test data
    
    Args:
        model_path: Path to saved model
        vectorizer_path: Path to saved vectorizer
        data_path: Path to test data (optional)
    """
    config = load_config()
    logger = setup_logging(config['logging']['level'])
    
    logger.info("Loading trained model...")
    
    # Load model and vectorizer
    trainer = ModelTrainer(config)
    trainer.load_model(model_path)
    
    extractor = FeatureExtractor(config)
    extractor.load_vectorizer(vectorizer_path)
    
    # Load data
    if data_path and Path(data_path).exists():
        data_path = data_path
    else:
        data_path = config['data']['processed_path']
    
    df = pd.read_csv(data_path)
    
    # Preprocess
    preprocessor = TextPreprocessor(config)
    df = preprocessor.preprocess_dataframe(df, config['data']['text_column'])
    
    # Split data
    X = df[config['data']['text_column']]
    y = df[config['data']['target_column']]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state'],
        stratify=y
    )
    
    # Extract features
    X_train_features = extractor.transform(X_train)
    X_test_features = extractor.transform(X_test)
    
    # Evaluate
    evaluator = ModelEvaluator(config)
    
    train_metrics = evaluator.evaluate(trainer.model, X_train_features, y_train, stage="train")
    test_metrics = evaluator.evaluate(trainer.model, X_test_features, y_test, stage="test")
    
    logger.info("\nEvaluation Complete!")
    logger.info(f"Train Accuracy: {train_metrics.get('accuracy', 'N/A'):.4f}")
    logger.info(f"Test Accuracy: {test_metrics.get('accuracy', 'N/A'):.4f}")
    
    return test_metrics

if __name__ == "__main__":
    if len(sys.argv) > 2:
        evaluate_model(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python evaluate_model.py <model_path> <vectorizer_path> [data_path]")
