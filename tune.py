"""Hyperparameter tuning script using GridSearchCV and MLflow logging"""
import json
import os
from pathlib import Path
import mlflow
import mlflow.sklearn

import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.utils import load_config
from src.feature_extractor import FeatureExtractor


def run_tuning():
    config = load_config()
    df = pd.read_csv(config['data']['processed_path'])
    X = df[config['data']['text_column']]
    y = df[config['data']['target_column']]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'], random_state=config['data']['random_state'], stratify=y
    )

    fe = FeatureExtractor(config)
    X_train_ft = fe.fit_and_transform(X_train)
    X_test_ft = fe.transform(X_test)

    param_grid = {
        'C': [0.01, 0.1, 1.0, 10.0],
        'max_iter': [100, 500]
    }

    gs = GridSearchCV(LogisticRegression(solver='liblinear'), param_grid, cv=3, n_jobs=-1)

    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'] + "_tuning")

    with mlflow.start_run():
        gs.fit(X_train_ft, y_train)
        best = gs.best_estimator_
        y_pred = best.predict(X_test_ft)
        acc = accuracy_score(y_test, y_pred)

        mlflow.log_param('best_params', gs.best_params_)
        mlflow.log_metric('test_accuracy', acc)
        mlflow.sklearn.log_model(best, 'best_model')

        # Save best params
        os.makedirs('artifacts', exist_ok=True)
        with open('artifacts/best_params.json', 'w') as f:
            json.dump(gs.best_params_, f)

    print('Tuning complete. Best params:', gs.best_params_)


if __name__ == '__main__':
    run_tuning()
