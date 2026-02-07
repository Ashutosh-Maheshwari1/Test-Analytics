@echo off
REM Quick setup script for Windows

echo ======================================================
echo Text Classification ML Pipeline - Setup Script
echo ======================================================

REM Check Python installation
echo.
echo Checking Python installation...
python --version

REM Create virtual environment
echo.
echo Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Initialize DVC
echo.
echo Initializing DVC...
dvc init --no-scm

REM Create necessary directories
echo.
echo Creating data directories...
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "models" mkdir models
if not exist "artifacts" mkdir artifacts

REM Download NLTK data
echo.
echo Downloading NLTK data...
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

echo.
echo ======================================================
echo Setup Complete!
echo ======================================================
echo.
echo To start the pipeline, run:
echo   python pipeline.py
echo.
echo To view MLflow results, run:
echo   mlflow ui
echo.
echo To run with DVC, run:
echo   dvc repro
echo.
pause
