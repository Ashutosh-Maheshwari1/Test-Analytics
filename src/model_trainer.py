"""
Model training module
"""
import logging
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
import mlflow
import mlflow.sklearn

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handle model training"""
    
    def __init__(self, config: dict):
        """
        Initialize ModelTrainer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None
        
    def create_model(self):
        """
        Create model based on configuration
        
        Returns:
            Initialized model
        """
        model_type = self.config['model']['type']
        hyperparams = self.config['model']['hyperparameters']
        
        if model_type == 'logistic_regression':
            self.model = LogisticRegression(**hyperparams)
        elif model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(**hyperparams)
        elif model_type == 'svm':
            self.model = LinearSVC(**hyperparams)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        logger.info(f"Created {model_type} model")
        return self.model
    
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train: Training features (sparse matrix or array)
            y_train: Training labels
            
        Returns:
            Trained model
        """
        if self.model is None:
            self.create_model()
        
        logger.info("Starting model training...")
        self.model.fit(X_train, y_train)
        
        # Log training accuracy
        train_score = self.model.score(X_train, y_train)
        logger.info(f"Training accuracy: {train_score:.4f}")
        
        mlflow.log_metric("train_accuracy", train_score)
        
        return self.model
    
    def save_model(self, filepath: str):
        """
        Save trained model
        
        Args:
            filepath: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load trained model
        
        Args:
            filepath: Path to model file
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Features to predict on
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X: Features to predict on
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # For SVM, use decision function
            return self.model.decision_function(X)
