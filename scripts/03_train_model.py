"""
Script to train the accent classification model
"""
import os
import sys
import yaml
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.neural_network import AccentClassifierNN
from src.utils.logger import setup_logger
from src.utils.visualization import plot_training_history

def main():
    # Setup logger
    logger = setup_logger(__name__, log_file='outputs/logs/training.log')
    
    logger.info("="*60)
    logger.info("STEP 3: MODEL TRAINING")
    logger.info("="*60)
    
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Check if features exist
    features_dir = config['data']['features_dir']
    if not Path(features_dir).exists():
        logger.error(f"Features directory not found: {features_dir}")
        logger.error("Please run 02_extract_features.py first!")
        sys.exit(1)
    
    # Initialize classifier
    classifier = AccentClassifierNN(config)
    
    # Load data
    X, y = classifier.load_data(features_dir)
    
    # Prepare data (split and scale)
    X_train, X_val, X_test, y_train, y_val, y_test = classifier.prepare_data(X, y)
    
    # Train model
    history = classifier.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    test_loss, test_accuracy = classifier.evaluate(X_test, y_test)
    
    # Save model
    models_dir = config['output']['models_dir']
    classifier.save_model(models_dir)
    
    # Plot training history
    figures_dir = config['output']['figures_dir']
    plot_training_history(
        history,
        output_path=Path(figures_dir) / 'training_history.png'
    )
    
    logger.info("\n" + "="*60)
    logger.info("MODEL TRAINING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    logger.info(f"Model saved to: {models_dir}")

if __name__ == "__main__":
    main()