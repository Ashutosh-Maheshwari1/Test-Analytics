"""
Main ML Pipeline Orchestration Script
Coordinates all pipeline stages: data loading, preprocessing, feature extraction,
model training, and evaluation with MLOps best practices.
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn

from src.utils import load_config, setup_logging, ensure_directories_exist
from src.data_loader import DataLoader
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.evaluator import ModelEvaluator

def run_pipeline():
    """Execute the complete ML pipeline"""
    
    # Load configuration
    config = load_config("config/config.yaml")
    
    # Setup logging
    logger = setup_logging(config['logging']['level'])
    
    # Ensure directories exist
    ensure_directories_exist(config)
    
    logger.info("="*80)
    logger.info("Starting Text Classification ML Pipeline")
    logger.info("="*80)
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    with mlflow.start_run(description=f"Pipeline run - {datetime.now().isoformat()}"):
        
        # Log configuration
        mlflow.log_dict(config, "config.yaml")
        
        try:
            # ==================== STAGE 1: DATA LOADING ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 1: DATA LOADING")
            logger.info("="*80)
            
            data_loader = DataLoader(config)
            df = data_loader.load_data()
            
            if not data_loader.validate_data(df):
                raise ValueError("Data validation failed")
            
            logger.info(f"Dataset info:")
            logger.info(f"  - Total samples: {len(df)}")
            logger.info(f"  - Columns: {list(df.columns)}")
            logger.info(f"  - Class distribution:\n{df[config['data']['target_column']].value_counts()}")
            
            mlflow.log_metric("initial_dataset_size", len(df))
            
            # ==================== STAGE 2: TEXT PREPROCESSING ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 2: TEXT PREPROCESSING")
            logger.info("="*80)
            
            preprocessor = TextPreprocessor(config)
            df = preprocessor.preprocess_dataframe(df, config['data']['text_column'])
            
            logger.info(f"After preprocessing: {len(df)} samples")
            mlflow.log_metric("preprocessed_dataset_size", len(df))
            
            # Save preprocessed data
            df.to_csv(config['data']['processed_path'], index=False)
            logger.info(f"Preprocessed data saved to {config['data']['processed_path']}")
            
            # ==================== STAGE 3: TRAIN-TEST SPLIT ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 3: TRAIN-TEST SPLIT")
            logger.info("="*80)
            
            X = df[config['data']['text_column']]
            y = df[config['data']['target_column']]
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=config['data']['test_size'],
                random_state=config['data']['random_state'],
                stratify=y
            )
            
            logger.info(f"Training set: {len(X_train)} samples")
            logger.info(f"Test set: {len(X_test)} samples")
            logger.info(f"Training set class distribution:\n{y_train.value_counts()}")
            
            mlflow.log_metric("train_size", len(X_train))
            mlflow.log_metric("test_size", len(X_test))
            
            # ==================== STAGE 4: FEATURE EXTRACTION ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 4: FEATURE EXTRACTION")
            logger.info("="*80)
            
            feature_extractor = FeatureExtractor(config)
            X_train_features = feature_extractor.fit_and_transform(X_train)
            X_test_features = feature_extractor.transform(X_test)
            
            logger.info(f"Feature extraction complete")
            logger.info(f"  - Method: {config['feature_extraction']['method']}")
            logger.info(f"  - Training features shape: {X_train_features.shape}")
            logger.info(f"  - Test features shape: {X_test_features.shape}")
            
            mlflow.log_metric("num_features", X_train_features.shape[1])
            
            # Save vectorizer
            vectorizer_path = "models/vectorizer.pkl"
            feature_extractor.save_vectorizer(vectorizer_path)
            
            # ==================== STAGE 5: MODEL TRAINING ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 5: MODEL TRAINING")
            logger.info("="*80)
            
            model_trainer = ModelTrainer(config)
            model = model_trainer.create_model()
            model_trainer.train(X_train_features, y_train)
            
            logger.info(f"Model type: {config['model']['type']}")
            
            mlflow.log_params(config['model']['hyperparameters'])
            
            # ==================== STAGE 6: MODEL EVALUATION ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 6: MODEL EVALUATION")
            logger.info("="*80)
            
            evaluator = ModelEvaluator(config)
            
            # Test evaluation
            test_metrics = evaluator.evaluate(model, X_test_features, y_test, stage="test")
            
            # Training evaluation for comparison
            train_metrics = evaluator.evaluate(model, X_train_features, y_train, stage="train")
            
            # Get classification report
            class_report = evaluator.get_classification_report(model, X_test_features, y_test)
            
            # Create artifacts directory
            Path("artifacts").mkdir(exist_ok=True)
            
            # Save classification report
            report_path = "artifacts/classification_report.txt"
            with open(report_path, 'w') as f:
                f.write(class_report)
            mlflow.log_artifact(report_path)
            
            # Plot confusion matrix
            evaluator.plot_confusion_matrix(model, X_test_features, y_test)
            
            # Plot ROC curve
            evaluator.plot_roc_curve(model, X_test_features, y_test)
            
            # Get results summary
            results_summary = evaluator.summarize_results()
            
            # ==================== STAGE 7: MODEL PERSISTENCE ====================
            logger.info("\n" + "="*80)
            logger.info("STAGE 7: MODEL PERSISTENCE")
            logger.info("="*80)
            
            model_path = "models/text_classification_model.pkl"
            model_trainer.save_model(model_path)
            
            # Log model to MLflow
            mlflow.sklearn.log_model(model, "model")
            
            # ==================== FINAL SUMMARY ====================
            logger.info("\n" + "="*80)
            logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY ✓")
            logger.info("="*80)
            logger.info(f"Summary:")
            logger.info(f"  - Model Type: {config['model']['type']}")
            logger.info(f"  - Feature Extraction: {config['feature_extraction']['method']}")
            logger.info(f"  - Test Accuracy: {test_metrics.get('accuracy', 'N/A'):.4f}")
            logger.info(f"  - Test F1 Score: {test_metrics.get('f1', 'N/A'):.4f}")
            logger.info(f"  - Model saved to: {model_path}")
            logger.info(f"  - MLflow Run ID: {mlflow.active_run().info.run_id}")
            logger.info("="*80 + "\n")
            
            return {
                'status': 'success',
                'model': model,
                'feature_extractor': feature_extractor,
                'metrics': test_metrics,
                'model_path': model_path
            }
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}", exc_info=True)
            mlflow.log_param("error", str(e))
            raise

if __name__ == "__main__":
    run_pipeline()
