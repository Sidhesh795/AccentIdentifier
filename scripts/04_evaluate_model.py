"""
Script to evaluate trained model
"""
import sys
import numpy as np
from pathlib import Path
import yaml
import matplotlib.pyplot as plt

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.models.neural_network import AccentClassifierNN
from src.utils.logger import setup_logger
from src.utils.metrics import (
    calculate_metrics, 
    print_metrics, 
    analyze_errors,
    save_metrics_to_file,
    plot_training_history
)


def main():
    # Setup logger
    logger = setup_logger(__name__)
    
    logger.info("="*60)
    logger.info("STEP 4: MODEL EVALUATION")
    logger.info("="*60)
    
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize classifier
    classifier = AccentClassifierNN(config)
    
    # Load test data
    features_dir = Path('data/features')
    X_test = np.load(features_dir / 'X_test.npy')
    y_test = np.load(features_dir / 'y_test.npy')
    
    logger.info(f"Test set shape: {X_test.shape}")
    logger.info(f"Test labels shape: {y_test.shape}")
    
    # Load trained model
    classifier.load_model('models')
    
    # Evaluate model on test set
    logger.info("\nEvaluating model on test set...")
    test_loss, test_accuracy = classifier.evaluate(X_test, y_test)
    
    # Get predictions
    logger.info("Generating predictions...")
    y_pred_proba = classifier.predict(X_test)
    
    # Extract class names from label encoder
    class_names = classifier.label_encoder.classes_
    logger.info(f"Number of classes: {len(class_names)}")
    logger.info(f"Classes: {class_names.tolist()}")
    
    # Calculate detailed metrics
    logger.info("\nCalculating detailed metrics...")
    metrics = calculate_metrics(y_test, y_pred_proba, class_names)
    
    # Print metrics to console
    print_metrics(metrics, class_names)
    
    # Analyze errors with visualizations
    logger.info("\nAnalyzing classification errors...")
    analyze_errors(y_test, y_pred_proba, class_names, top_n=10)
    
    # Save metrics to file
    logger.info("\nSaving metrics to file...")
    save_metrics_to_file(metrics, 'outputs/evaluation_metrics.txt')
    
    # Plot training history if available
    if hasattr(classifier, 'history') and classifier.history is not None:
        logger.info("Plotting training history...")
        plot_training_history(classifier.history, 'outputs/figures')
    else:
        logger.info("Training history not available (model was loaded from file)")
    
    logger.info("\n" + "="*60)
    logger.info("EVALUATION COMPLETE!")
    logger.info("="*60)
    logger.info(f"\nResults saved to:")
    logger.info(f"  - outputs/figures/confusion_matrix.png")
    logger.info(f"  - outputs/figures/confusion_matrix_normalized.png")
    logger.info(f"  - outputs/evaluation_metrics.txt")
    if hasattr(classifier, 'history') and classifier.history is not None:
        logger.info(f"  - outputs/figures/training_history.png")


if __name__ == "__main__":
    main()