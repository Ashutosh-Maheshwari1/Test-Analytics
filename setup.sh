#!/bin/bash
# Quick setup script for the ML pipeline

echo "======================================================"
echo "Text Classification ML Pipeline - Setup Script"
echo "======================================================"

# Check Python installation
echo "Checking Python installation..."
python --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Initialize DVC
echo ""
echo "Initializing DVC..."
dvc init --no-scm

# Create necessary directories
echo ""
echo "Creating data directories..."
mkdir -p data/raw data/processed models artifacts

# Download NLTK data
echo ""
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

echo ""
echo "======================================================"
echo "Setup Complete!"
echo "======================================================"
echo ""
echo "To start the pipeline, run:"
echo "  python pipeline.py"
echo ""
echo "To view MLflow results, run:"
echo "  mlflow ui"
echo ""
echo "To run with DVC, run:"
echo "  dvc repro"
echo ""
