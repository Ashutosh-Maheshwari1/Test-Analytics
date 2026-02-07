# End-to-End Automated ML Pipeline for Text Classification

An enterprise-grade machine learning pipeline demonstrating MLOps best practices for text classification tasks. This project showcases automated data processing, feature extraction, model training, and experiment tracking.

## 🎯 Project Overview

This project implements a complete ML pipeline for text classification with:
- **Modular Architecture**: Separate, reusable components for each stage
- **Automation**: DVC for pipeline orchestration and dependency management
- **Experiment Tracking**: MLflow for model versioning and performance monitoring
- **Configuration Management**: YAML-based configuration for easy parameter updates
- **Reproducibility**: Version control with Git and deterministic pipeline execution

## 📋 Requirements Met

✅ Data collection from online sources (synthetic dataset with option for real data)  
✅ Modular Python files for each pipeline stage  
✅ DVC pipeline automation  
✅ Configuration file for parameter management  
✅ MLflow experiment tracking  
✅ Git version control  
✅ Comprehensive README  

## 🏗️ Project Structure

```
Vibe/
├── src/                              # Python modules
│   ├── data_loader.py               # Data loading and validation
│   ├── preprocessor.py              # Text preprocessing
│   ├── feature_extractor.py         # Feature extraction
│   ├── model_trainer.py             # Model training
│   ├── evaluator.py                 # Model evaluation
│   └── utils.py                     # Utility functions
├── config/
│   └── config.yaml                  # Configuration file
├── data/
│   ├── raw/                         # Raw input data
│   └── processed/                   # Preprocessed data
├── models/                          # Trained models and vectorizers
├── artifacts/                       # Evaluation plots and reports
├── pipeline.py                      # Main pipeline orchestration
├── dvc.yaml                         # DVC pipeline definition
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
└── README.md                        # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip or conda
- Git
- DVC

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd Vibe
```

You can also visit the public repository: https://github.com/Ashutosh-Maheshwari1/Test-Analytics

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Initialize DVC**
```bash
dvc init
```

## 🔄 Pipeline Stages

### Stage 1: Data Loading
- **File**: `src/data_loader.py`
- **Purpose**: Load data from sources (CSV, APIs, or generate synthetic data)
- **Output**: Raw dataset in `data/raw/`

### Stage 2: Text Preprocessing
- **File**: `src/preprocessor.py`
- **Operations**: Lowercasing, punctuation removal, stopword removal, tokenization
- **Output**: Cleaned dataset in `data/processed/`

### Stage 3: Feature Extraction
- **File**: `src/feature_extractor.py`
- **Methods**: TF-IDF, Count Vectorization, or Word2Vec
- **Output**: Feature vectorizer saved to `models/`

### Stage 4: Model Training
- **File**: `src/model_trainer.py`
- **Models**: Logistic Regression, Naive Bayes, Random Forest, SVM
- **Output**: Trained model in `models/`

### Stage 5: Model Evaluation
- **File**: `src/evaluator.py`
- **Metrics**: Accuracy, Precision, Recall, F1 Score
- **Outputs**: 
  - Classification report
  - Confusion matrix plot
  - ROC curve plot

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
# Data Configuration
data:
  raw_path: "data/raw/reviews.csv"
  test_size: 0.2
  target_column: "label"
  text_column: "text"

# Preprocessing options
preprocessing:
  lowercase: true
  remove_stopwords: true
  max_length: 500

# Feature extraction
feature_extraction:
  method: "tfidf"
  max_features: 5000
  ngram_range: [1, 2]

# Model selection
model:
  type: "logistic_regression"
  hyperparameters:
    C: 1.0
    max_iter: 1000
```

## ▶️ Running the Pipeline

### Option 1: Run the entire pipeline with Python
```bash
python pipeline.py
```

### Option 2: Run with DVC (Recommended)
```bash
# Run the full pipeline
dvc repro

# Run a specific stage
dvc repro --single-stage data_load
```

### Option 3: Run individual stages
```python
from pipeline import run_pipeline
run_pipeline()
```

## 📊 MLflow Experiment Tracking

MLflow automatically tracks all experiments. To view results:

```bash
# Start MLflow UI
mlflow ui

# Open browser to http://localhost:5000
```

The UI displays:
- Experiment runs with timestamps
- Parameters used in each run
- Metrics (accuracy, F1, etc.)
- Artifacts (plots, reports, models)
- Model comparison

## 📈 Output Artifacts

After pipeline execution, you'll find:

```
artifacts/
├── confusion_matrix.png          # Confusion matrix visualization
├── roc_curve.png                 # ROC curve
└── classification_report.txt     # Detailed classification metrics

models/
├── text_classification_model.pkl # Trained model
└── vectorizer.pkl                # Fitted TF-IDF vectorizer
```

## 🔍 Monitoring and Logging

All pipeline activities are logged with timestamps and levels:

## CI Status

- GitHub Actions: ![CI](https://github.com/Ashutosh-Maheshwari1/Test-Analytics/actions/workflows/ci.yml/badge.svg)

## DVC Artifacts

Large artifacts (models) are tracked with DVC — see `dvc_remote/` for stored files when using a local DVC remote.
- **INFO**: Pipeline progress milestones
- **WARNING**: Data quality issues
- **ERROR**: Critical pipeline failures

Logs are output to console and can be configured in `config/config.yaml`

## 🐛 Troubleshooting

### Issue: Missing NLTK data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### Issue: DVC not initialized
```bash
dvc init
dvc config core.autostage true
```

### Issue: MLflow not found
```bash
pip install mlflow --upgrade
```

## 📚 Project Features

| Feature | Implementation |
|---------|-----------------|
| **Data Validation** | Schema checking, null handling |
| **Error Handling** | Try-catch blocks with logging |
| **Hyperparameter Tuning** | Configuration-based parameter management |
| **Model Persistence** | Pickle serialization |
| **Experiment Tracking** | MLflow with artifact storage |
| **Reproducibility** | Fixed random seeds, deterministic pipeline |
| **Documentation** | Inline comments, docstrings |

## 📖 Example Workflow

```python
# 1. Load and validate data
from src.data_loader import DataLoader
loader = DataLoader(config)
df = loader.load_data()

# 2. Preprocess text
from src.preprocessor import TextPreprocessor
preprocessor = TextPreprocessor(config)
df = preprocessor.preprocess_dataframe(df, 'text')

# 3. Extract features
from src.feature_extractor import FeatureExtractor
extractor = FeatureExtractor(config)
X_features = extractor.fit_and_transform(df['text'])

# 4. Train model
from src.model_trainer import ModelTrainer
trainer = ModelTrainer(config)
model = trainer.create_model()
trainer.train(X_features, y_train)

# 5. Evaluate
from src.evaluator import ModelEvaluator
evaluator = ModelEvaluator(config)
metrics = evaluator.evaluate(model, X_test, y_test)
```

## 🤝 Contributing

To extend this project:

1. **Add new preprocessing techniques**: Modify `src/preprocessor.py`
2. **Implement new models**: Extend `src/model_trainer.py`
3. **Add custom metrics**: Expand `src/evaluator.py`
4. **Update pipeline**: Modify `dvc.yaml` and `pipeline.py`

## 📝 Version Control

```bash
# Initialize and configure Git
git config user.name "Your Name"
git config user.email "your.email@example.com"

# Add files and commit
git add .
git commit -m "Initial ML pipeline setup"

# Push to remote
git remote add origin <your-repo-url>
git push -u origin main
```

## 🎓 Learning Resources

This project demonstrates:
- **MLOps**: DVC, MLflow, configuration management
- **Software Engineering**: Modular design, error handling, logging
- **Data Science**: NLP preprocessing, feature extraction, model evaluation
- **DevOps**: Version control, artifact management, experiment tracking

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

Created as an end-to-end ML pipeline demonstration project.

## 🔗 Related Resources

- [DVC Documentation](https://dvc.org/doc)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Scikit-learn Text Processing](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [NLTK Documentation](https://www.nltk.org/)

---

**Last Updated**: February 2026  
**Version**: 1.0.0
