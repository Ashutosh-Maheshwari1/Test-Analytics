"""
Data loading module for fetching and preparing datasets
"""
import pandas as pd
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

class DataLoader:
    """Handle data loading from various sources"""
    
    def __init__(self, config: dict):
        """
        Initialize DataLoader
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.raw_path = config['data']['raw_path']
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from local file or download if not exists
        
        Returns:
            DataFrame containing the data
        """
        if os.path.exists(self.raw_path):
            logger.info(f"Loading data from {self.raw_path}")
            return pd.read_csv(self.raw_path)
        else:
            logger.info("Data not found locally. Downloading from source...")
            return self._download_data()
    
    def _download_data(self) -> pd.DataFrame:
        """
        Download sample data (Movie Reviews dataset)
        
        Returns:
            DataFrame with movie reviews
        """
        try:
            # Using a publicly available movie reviews dataset
            url = "https://raw.githubusercontent.com/datasets/movie-lens-100k/master/ml-100k/u.data"
            # For this example, we'll create synthetic data
            logger.info("Creating synthetic text classification dataset...")
            
            # Create synthetic movie reviews dataset
            data = {
                'text': [
                    'This movie is absolutely fantastic! I loved every minute of it.',
                    'Terrible film. Complete waste of time and money.',
                    'Not bad, but could have been better. Average movie.',
                    'Outstanding performance by all actors. Highly recommended!',
                    'Boring and predictable plot. Disappointed.',
                    'Best movie I have seen in years!',
                    'Poor screenplay and direction. Not worth watching.',
                    'Excellent cinematography and great storytelling.',
                    'The movie was okay, nothing special.',
                    'Amazing! I watched it twice. Buy the DVD!',
                ] * 100,  # Repeat 100 times to get 1000 samples
                'label': [1, 0, 0, 1, 0, 1, 0, 1, 0, 1] * 100
            }
            
            df = pd.DataFrame(data)
            df = df.reset_index(drop=True)
            
            # Create raw data directory
            Path(self.raw_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Save the dataset
            df.to_csv(self.raw_path, index=False)
            logger.info(f"Data saved to {self.raw_path}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error downloading data: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate data quality
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        required_columns = [self.config['data']['text_column'], 
                           self.config['data']['target_column']]
        
        if not all(col in df.columns for col in required_columns):
            logger.error(f"Missing required columns: {required_columns}")
            return False
        
        if df[self.config['data']['text_column']].isnull().any():
            logger.warning("Found null values in text column")
            return False
        
        logger.info(f"Data validation passed. Shape: {df.shape}")
        return True
