"""
Model evaluation module
"""
import logging
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Handle model evaluation"""
    
    def __init__(self, config: dict):
        """
        Initialize ModelEvaluator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.results = {}
        
    def evaluate(self, model, X_test, y_test, stage: str = "test"):
        """
        Evaluate model on test data
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            stage: Stage name (train/test/validation)
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating model on {stage} set...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {}
        
        if self.config['evaluation']['metrics']:
            for metric in self.config['evaluation']['metrics']:
                if metric == 'accuracy':
                    score = accuracy_score(y_test, y_pred)
                    metrics[metric] = score
                    logger.info(f"Accuracy: {score:.4f}")
                    
                elif metric == 'precision':
                    score = precision_score(y_test, y_pred, average=self.config['evaluation']['average_type'], zero_division=0)
                    metrics[metric] = score
                    logger.info(f"Precision: {score:.4f}")
                    
                elif metric == 'recall':
                    score = recall_score(y_test, y_pred, average=self.config['evaluation']['average_type'], zero_division=0)
                    metrics[metric] = score
                    logger.info(f"Recall: {score:.4f}")
                    
                elif metric == 'f1':
                    score = f1_score(y_test, y_pred, average=self.config['evaluation']['average_type'], zero_division=0)
                    metrics[metric] = score
                    logger.info(f"F1 Score: {score:.4f}")
        
        # Log metrics to MLflow
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(f"{stage}_{metric_name}", metric_value)
        
        self.results[stage] = metrics
        return metrics
    
    def get_classification_report(self, model, X_test, y_test):
        """
        Get detailed classification report
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Classification report as string
        """
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred)
        logger.info(f"Classification Report:\n{report}")
        return report
    
    def plot_confusion_matrix(self, model, X_test, y_test, output_path: str = "artifacts/confusion_matrix.png"):
        """
        Plot confusion matrix
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            output_path: Path to save plot
        """
        try:
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {output_path}")
            plt.close()
            
            # Log to MLflow
            mlflow.log_artifact(output_path, "plots")
            
        except Exception as e:
            logger.error(f"Error plotting confusion matrix: {e}")
    
    def plot_roc_curve(self, model, X_test, y_test, output_path: str = "artifacts/roc_curve.png"):
        """
        Plot ROC curve
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            output_path: Path to save plot
        """
        try:
            # Get prediction probabilities
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_pred_proba = model.decision_function(X_test)
            
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend(loc="lower right")
            plt.tight_layout()
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {output_path}")
            plt.close()
            
            # Log to MLflow
            mlflow.log_metric("auc_score", auc_score)
            mlflow.log_artifact(output_path, "plots")
            
        except Exception as e:
            logger.error(f"Error plotting ROC curve: {e}")
    
    def summarize_results(self) -> pd.DataFrame:
        """
        Summarize evaluation results
        
        Returns:
            DataFrame with results summary
        """
        results_df = pd.DataFrame(self.results).T
        logger.info(f"Results Summary:\n{results_df}")
        return results_df
