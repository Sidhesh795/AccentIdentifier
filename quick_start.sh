#!/bin/bash

# Quick Start Script for Accent Identifier Project
# This script sets up the entire project structure

echo "========================================"
echo "  ACCENT IDENTIFIER - QUICK SETUP"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Check Python version
echo "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then 
    print_success "Python $python_version detected"
else
    print_error "Python 3.8 or higher required. Found: $python_version"
    exit 1
fi

# Create directory structure
echo ""
echo "Creating directory structure..."
mkdir -p data/{raw/cv-corpus-22.0-delta-2025,processed,features}
mkdir -p models
mkdir -p src/{data,features,models,utils,inference}
mkdir -p scripts
mkdir -p webapp/{pages,utils}
mkdir -p outputs/{figures,logs}
mkdir -p configs
print_success "Directories created"

# Create __init__.py files
echo ""
echo "Creating Python package files..."
touch src/__init__.py
touch src/data/__init__.py
touch src/features/__init__.py
touch src/models/__init__.py
touch src/utils/__init__.py
touch src/inference/__init__.py
touch webapp/__init__.py
touch webapp/utils/__init__.py
print_success "Package files created"

# Create virtual environment
echo ""
echo "Setting up virtual environment..."
if [ ! -d ".venv" ]; then
    python -m venv .venv
    print_success "Virtual environment created"
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment
echo ""
print_info "Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source .venv/Scripts/activate
else
    source .venv/bin/activate
fi

# Create requirements.txt
echo ""
echo "Creating requirements.txt..."
cat > requirements.txt << 'EOF'
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
librosa>=0.9.0
soundfile>=0.10.0
pydub>=0.25.0
tensorflow>=2.8.0
matplotlib>=3.4.0
seaborn>=0.11.0
streamlit>=1.25.0
joblib>=1.1.0
tqdm>=4.62.0
scipy>=1.7.0
pyyaml>=6.0
EOF
print_success "requirements.txt created"

# Install dependencies
echo ""
echo "Installing dependencies (this may take 5-10 minutes)..."
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1
if [ $? -eq 0 ]; then
    print_success "Dependencies installed"
else
    print_error "Failed to install dependencies"
    exit 1
fi

# Create config.yaml
echo ""
echo "Creating configuration file..."
cat > configs/config.yaml << 'EOF'
data:
  raw_dir: "data/raw/cv-corpus-22.0-delta-2025"
  processed_dir: "data/processed"
  features_dir: "data/features"
  clips_dir: "clips"
  max_samples_per_accent: 300
  min_samples: 50
  test_size: 0.2
  val_size: 0.1

audio:
  sample_rate: 22050
  duration: 3.0
  n_mfcc: 40

model:
  type: "neural_network"
  epochs: 50
  batch_size: 32
  learning_rate: 0.001
  
nn_architecture:
  layers:
    - {units: 512, activation: "relu", dropout: 0.3}
    - {units: 256, activation: "relu", dropout: 0.3}
    - {units: 128, activation: "relu", dropout: 0.2}
    - {units: 64, activation: "relu", dropout: 0.2}

training:
  early_stopping_patience: 10
  reduce_lr_patience: 5
  reduce_lr_factor: 0.5
  
output:
  models_dir: "models"
  figures_dir: "outputs/figures"
  logs_dir: "outputs/logs"
EOF
print_success "Configuration file created"

# Create .gitignore
echo ""
echo "Creating .gitignore..."
cat > .gitignore << 'EOF'
__pycache__/
*.py[cod]
.venv/
data/raw/
data/processed/
data/features/
*.npy
models/*.keras
models/*.pkl
outputs/
*.log
.DS_Store
temp*
EOF
print_success ".gitignore created"

# Create README
echo ""
echo "Creating README.md..."
cat > README.md << 'EOF'
# 🎙️ Accent Identifier

A deep learning project for identifying English accents from audio recordings.

## Quick Start

1. Place your dataset in `data/raw/cv-corpus-22.0-delta-2025/`
2. Copy all Python files from the artifacts
3. Run: `python scripts/run_pipeline.py`
4. Launch app: `streamlit run webapp/app.py`

## Project Structure

```
accent-identifier/
├── data/           # Dataset
├── models/         # Trained models
├── src/            # Source code
├── scripts/        # Training scripts
├── webapp/         # Web application
└── outputs/        # Results & logs
```

## Next Steps

1. Copy all Python files into their respective directories
2. Ensure dataset is in correct location
3. Run the training pipeline
4. Test with web application

For detailed instructions, see the COMPLETE SETUP & TRAINING GUIDE.
EOF
print_success "README.md created"

# Final summary
echo ""
echo "========================================"
echo "  SETUP COMPLETE!"
echo "========================================"
echo ""
print_success "Directory structure created"
print_success "Virtual environment ready"
print_success "Dependencies installed"
print_success "Configuration files created"
echo ""
print_info "NEXT STEPS:"
echo "  1. Copy all Python files from artifacts into their directories"
echo "  2. Move dataset to data/raw/cv-corpus-22.0-delta-2025/"
echo "  3. Run: python scripts/run_pipeline.py"
echo "  4. Launch: streamlit run webapp/app.py"
echo ""
print_info "Virtual environment activated. To deactivate, run: deactivate"
echo ""
echo "Happy coding! 🚀"