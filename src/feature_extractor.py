"""
Feature extraction module for converting text to numerical features
"""
import logging
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Handle feature extraction from text"""
    
    def __init__(self, config: dict):
        """
        Initialize FeatureExtractor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['feature_extraction']
        self.vectorizer = None
        self.method = self.config['method']
        
    def create_vectorizer(self):
        """Create feature extraction vectorizer"""
        
        if self.method == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=self.config['max_features'],
                ngram_range=tuple(self.config['ngram_range']),
                min_df=self.config['min_df'],
                max_df=self.config['max_df'],
                stop_words='english'
            )
        elif self.method == 'count':
            self.vectorizer = CountVectorizer(
                max_features=self.config['max_features'],
                ngram_range=tuple(self.config['ngram_range']),
                min_df=self.config['min_df'],
                max_df=self.config['max_df'],
                stop_words='english'
            )
        else:
            raise ValueError(f"Unsupported feature extraction method: {self.method}")
        
        logger.info(f"Created {self.method.upper()} vectorizer")
        return self.vectorizer
    
    def fit_and_transform(self, texts):
        """
        Fit vectorizer and transform texts
        
        Args:
            texts: Iterable of texts
            
        Returns:
            Sparse matrix of features
        """
        if self.vectorizer is None:
            self.create_vectorizer()
        
        logger.info(f"Fitting {self.method.upper()} vectorizer...")
        features = self.vectorizer.fit_transform(texts)
        
        logger.info(f"Feature matrix shape: {features.shape}")
        logger.info(f"Number of features: {features.shape[1]}")
        
        return features
    
    def transform(self, texts):
        """
        Transform texts using fitted vectorizer
        
        Args:
            texts: Iterable of texts
            
        Returns:
            Sparse matrix of features
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_and_transform first.")
        
        return self.vectorizer.transform(texts)
    
    def save_vectorizer(self, filepath: str):
        """
        Save fitted vectorizer
        
        Args:
            filepath: Path to save vectorizer
        """
        if self.vectorizer is None:
            raise ValueError("No vectorizer to save")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        logger.info(f"Vectorizer saved to {filepath}")
    
    def load_vectorizer(self, filepath: str):
        """
        Load fitted vectorizer
        
        Args:
            filepath: Path to vectorizer file
        """
        with open(filepath, 'rb') as f:
            self.vectorizer = pickle.load(f)
        logger.info(f"Vectorizer loaded from {filepath}")
    
    def get_feature_names(self):
        """
        Get feature names
        
        Returns:
            List of feature names
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted")
        
        return self.vectorizer.get_feature_names_out()
