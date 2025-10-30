@echo off
REM Quick Start Script for Accent Identifier Project (Windows)

echo ========================================
echo   ACCENT IDENTIFIER - QUICK SETUP
echo ========================================
echo.

REM Check Python
echo Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.8 or higher.
    pause
    exit /b 1
)
echo [OK] Python detected

REM Create directory structure
echo.
echo Creating directory structure...
mkdir data\raw\cv-corpus-22.0-delta-2025 2>nul
mkdir data\processed 2>nul
mkdir data\features 2>nul
mkdir models 2>nul
mkdir src\data 2>nul
mkdir src\features 2>nul
mkdir src\models 2>nul
mkdir src\utils 2>nul
mkdir src\inference 2>nul
mkdir scripts 2>nul
mkdir webapp\pages 2>nul
mkdir webapp\utils 2>nul
mkdir outputs\figures 2>nul
mkdir outputs\logs 2>nul
mkdir configs 2>nul
echo [OK] Directories created

REM Create __init__.py files
echo.
echo Creating Python package files...
type nul > src\__init__.py
type nul > src\data\__init__.py
type nul > src\features\__init__.py
type nul > src\models\__init__.py
type nul > src\utils\__init__.py
type nul > src\inference\__init__.py
type nul > webapp\__init__.py
type nul > webapp\utils\__init__.py
echo [OK] Package files created

REM Create virtual environment
echo.
echo Setting up virtual environment...
if not exist ".venv\" (
    python -m venv .venv
    echo [OK] Virtual environment created
) else (
    echo [INFO] Virtual environment already exists
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Create requirements.txt
echo.
echo Creating requirements.txt...
(
echo numpy^>=1.21.0
echo pandas^>=1.3.0
echo scikit-learn^>=1.0.0
echo librosa^>=0.9.0
echo soundfile^>=0.10.0
echo pydub^>=0.25.0
echo tensorflow^>=2.8.0
echo matplotlib^>=3.4.0
echo seaborn^>=0.11.0
echo streamlit^>=1.25.0
echo joblib^>=1.1.0
echo tqdm^>=4.62.0
echo scipy^>=1.7.0
echo pyyaml^>=6.0
) > requirements.txt
echo [OK] requirements.txt created

REM Install dependencies
echo.
echo Installing dependencies (this may take 5-10 minutes)...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt >nul 2>&1
if %errorlevel% equ 0 (
    echo [OK] Dependencies installed
) else (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

REM Create config.yaml
echo.
echo Creating configuration file...
(
echo data:
echo   raw_dir: "data/raw/cv-corpus-22.0-delta-2025"
echo   processed_dir: "data/processed"
echo   features_dir: "data/features"
echo   clips_dir: "clips"
echo   max_samples_per_accent: 300
echo   min_samples: 50
echo   test_size: 0.2
echo   val_size: 0.1
echo.
echo audio:
echo   sample_rate: 22050
echo   duration: 3.0
echo   n_mfcc: 40
echo.
echo model:
echo   type: "neural_network"
echo   epochs: 50
echo   batch_size: 32
echo   learning_rate: 0.001
echo.
echo nn_architecture:
echo   layers:
echo     - {units: 512, activation: "relu", dropout: 0.3}
echo     - {units: 256, activation: "relu", dropout: 0.3}
echo     - {units: 128, activation: "relu", dropout: 0.2}
echo     - {units: 64, activation: "relu", dropout: 0.2}
echo.
echo training:
echo   early_stopping_patience: 10
echo   reduce_lr_patience: 5
echo   reduce_lr_factor: 0.5
echo.
echo output:
echo   models_dir: "models"
echo   figures_dir: "outputs/figures"
echo   logs_dir: "outputs/logs"
) > configs\config.yaml
echo [OK] Configuration file created

REM Create .gitignore
echo.
echo Creating .gitignore...
(
echo __pycache__/
echo *.py[cod]
echo .venv/
echo data/raw/
echo data/processed/
echo data/features/
echo *.npy
echo models/*.keras
echo models/*.pkl
echo outputs/
echo *.log
echo .DS_Store
) > .gitignore
echo [OK] .gitignore created

REM Create README
echo.
echo Creating README.md...
(
echo # 🎙️ Accent Identifier
echo.
echo A deep learning project for identifying English accents from audio recordings.
echo.
echo ## Quick Start
echo.
echo 1. Place your dataset in `data/raw/cv-corpus-22.0-delta-2025/`
echo 2. Copy all Python files from the artifacts
echo 3. Run: `python scripts/run_pipeline.py`
echo 4. Launch app: `streamlit run webapp/app.py`
echo.
echo ## Next Steps
echo.
echo 1. Copy all Python files into their respective directories
echo 2. Ensure dataset is in correct location
echo 3. Run the training pipeline
echo 4. Test with web application
) > README.md
echo [OK] README.md created

REM Final summary
echo.
echo ========================================
echo   SETUP COMPLETE!
echo ========================================
echo.
echo [OK] Directory structure created
echo [OK] Virtual environment ready
echo [OK] Dependencies installed
echo [OK] Configuration files created
echo.
echo NEXT STEPS:
echo   1. Copy all Python files from artifacts into their directories
echo   2. Move dataset to data\raw\cv-corpus-22.0-delta-2025\
echo   3. Run: python scripts\run_pipeline.py
echo   4. Launch: streamlit run webapp\app.py
echo.
echo Virtual environment activated. To deactivate, run: deactivate
echo.
echo Happy coding! 🚀
echo.
pause