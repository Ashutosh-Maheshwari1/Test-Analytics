"""
Script to generate metrics.json for DVC tracking
"""
import json
import os
from src.utils import load_config

def generate_metrics():
    """Generate metrics file for DVC"""
    config = load_config()
    
    # Placeholder metrics - these will be populated by the pipeline
    metrics = {
        "train_accuracy": 0.0,
        "test_accuracy": 0.0,
        "test_precision": 0.0,
        "test_recall": 0.0,
        "test_f1": 0.0,
        "train_f1": 0.0,
        "auc_score": 0.0,
        "dataset_size": 0,
        "train_size": 0,
        "test_size": 0,
        "num_features": 0
    }
    
    # Create metrics file
    os.makedirs('metrics', exist_ok=True)
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print("Metrics file created: metrics.json")

if __name__ == "__main__":
    generate_metrics()
