# Quick Start Guide

## 🚀 5-Minute Quick Start

### 1. **Initial Setup** (2 minutes)

**On Windows:**
```bash
setup.bat
```

**On macOS/Linux:**
```bash
bash setup.sh
```

Or manually:
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Initialize DVC
dvc init --no-scm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 2. **Run the Pipeline** (2 minutes)

```bash
# Run the complete ML pipeline
python pipeline.py
```

Or with DVC:
```bash
dvc repro
```

### 3. **View Results** (1 minute)

```bash
# Launch MLflow UI
mlflow ui

# Open http://localhost:5000 in your browser
```

---

## 📊 What Happens When You Run the Pipeline

1. **Data Loading**: Downloads movie reviews dataset (automatically generated if not available)
2. **Preprocessing**: Cleans text (lowercasing, removing punctuation, stopwords)
3. **Feature Extraction**: Converts text to TF-IDF features
4. **Model Training**: Trains a Logistic Regression model
5. **Evaluation**: Computes accuracy, precision, recall, F1 score
6. **Visualization**: Generates confusion matrix and ROC curve
7. **Tracking**: Logs all metrics to MLflow

**Typical runtime**: 30-60 seconds

---

## 🔧 Common Tasks

### Modify Parameters
Edit `config/config.yaml`:
```yaml
model:
  type: "random_forest"  # Change model
  
feature_extraction:
  max_features: 3000  # Reduce features
```

Run pipeline again:
```bash
python pipeline.py
```

### Predict on New Text
```bash
python predict.py "This movie was amazing!" models/text_classification_model.pkl models/vectorizer.pkl
```

### Evaluate on Custom Data
```bash
python evaluate_model.py models/text_classification_model.pkl models/vectorizer.pkl data/custom_data.csv
```

### View MLflow Experiments
```bash
mlflow ui
# Opens http://localhost:5000
# Compare runs, view plots, download models
```

---

## 📈 Understanding Pipeline Stages

### Stage 1: Data Loading ✅
```
Input: None (generates synthetic data)
Output: data/raw/reviews.csv
```

### Stage 2: Preprocessing ✅
```
Input: data/raw/reviews.csv
Output: data/processed/processed_reviews.csv
```

### Stage 3: Feature Extraction ✅
```
Input: Processed text
Output: models/vectorizer.pkl
```

### Stage 4: Model Training ✅
```
Input: TF-IDF features
Output: models/text_classification_model.pkl
```

### Stage 5: Evaluation ✅
```
Input: Test features
Output: Metrics, plots, reports
```

---

## 💾 Pipeline Outputs

After running the pipeline, check:

```
artifacts/
├── confusion_matrix.png     # Visualization of model mistakes
├── roc_curve.png           # Model performance curve
└── classification_report.txt # Detailed metrics

models/
├── text_classification_model.pkl  # Trained model
└── vectorizer.pkl                 # Feature vectorizer

mlruns/
└── 0/
    └── <run_id>
        ├── metrics/        # Tracked metrics
        ├── params/         # Model parameters
        └── artifacts/      # Plots and reports
```

---

## 🐛 Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'nltk'`
```bash
pip install nltk
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### Issue: `FileNotFoundError: 'data/raw/reviews.csv'`
The pipeline creates this automatically. If not, run:
```bash
python -c "from src.data_loader import DataLoader; from src.utils import load_config; config = load_config(); loader = DataLoader(config); loader.load_data()"
```

### Issue: DVC not tracking files
```bash
dvc add models/  # Track model directory
git add .dvc, .gitignore
git commit -m "Add DVC tracking"
```

### Issue: MLflow experiments not showing
```bash
# Make sure you're using the right tracking URI
mlflow ui --backend-store-uri file:./mlruns
```

---

## 📚 Next Steps

1. **Customize the Dataset**: Modify `src/data_loader.py` to use your own data
2. **Try Different Models**: Change `config/config.yaml` model type
3. **Add New Metrics**: Extend `src/evaluator.py`
4. **Deploy Model**: Use MLflow model registry for production
5. **Set Up CI/CD**: Create GitHub Actions workflow to auto-run pipeline

---

## 🎯 Performance Baseline

Expected results with default settings:
```
Test Accuracy:   ~85-95%
Test Precision:  ~80-90%
Test Recall:     ~80-90%
Test F1 Score:   ~80-90%
```

(Results vary based on data randomization)

---

## 📖 For More Details
See [README.md](README.md) for comprehensive documentation.
