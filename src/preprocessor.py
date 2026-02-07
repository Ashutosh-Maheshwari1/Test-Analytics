"""
Text preprocessing module
"""
import re
import logging
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class TextPreprocessor:
    """Handle text preprocessing"""
    
    def __init__(self, config: dict):
        """
        Initialize TextPreprocessor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['preprocessing']
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess(self, text: str) -> str:
        """
        Preprocess a single text
        
        Args:
            text: Text to preprocess
            
        Returns:
            Preprocessed text
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        if self.config['lowercase']:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation
        if self.config['remove_punctuation']:
            text = re.sub(r'[^\w\s]', '', text)
        
        # Remove numbers
        if self.config['remove_numbers']:
            text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stopwords
        if self.config['remove_stopwords']:
            tokens = word_tokenize(text)
            tokens = [word for word in tokens if word not in self.stop_words]
            text = ' '.join(tokens)
        
        # Apply length constraints
        if len(text) < self.config['min_length']:
            return ""
        
        if len(text) > self.config['max_length']:
            text = text[:self.config['max_length']]
        
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Preprocess entire dataframe
        
        Args:
            df: DataFrame with text data
            text_column: Name of text column
            
        Returns:
            DataFrame with preprocessed text
        """
        logger.info(f"Starting preprocessing of {len(df)} texts...")
        df[text_column] = df[text_column].apply(self.preprocess)
        
        # Remove empty texts
        initial_len = len(df)
        df = df[df[text_column].str.len() > 0].reset_index(drop=True)
        removed = initial_len - len(df)
        
        if removed > 0:
            logger.info(f"Removed {removed} empty texts after preprocessing")
        
        logger.info(f"Preprocessing complete. Final dataset size: {len(df)}")
        return df
