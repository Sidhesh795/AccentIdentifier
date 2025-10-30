"""
Evaluation metrics for model performance
"""
import os
import sys
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def calculate_metrics(y_true, y_pred_proba, class_names):
    """
    Calculate comprehensive classification metrics
    
    Args:
        y_true: True labels (one-hot encoded)
        y_pred_proba: Predicted probabilities
        class_names: Array/list of class names
        
    Returns:
        Dictionary containing classification report and confusion matrix
    """
    # Convert one-hot to class indices
    y_true_idx = np.argmax(y_true, axis=1)
    y_pred_idx = np.argmax(y_pred_proba, axis=1)
    
    # Generate classification report
    report = classification_report(
        y_true_idx, 
        y_pred_idx, 
        target_names=class_names, 
        output_dict=True, 
        zero_division=0
    )
    
    # Generate confusion matrix
    cm = confusion_matrix(y_true_idx, y_pred_idx)
    
    # Calculate additional metrics
    accuracy = accuracy_score(y_true_idx, y_pred_idx)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_idx, 
        y_pred_idx, 
        average='weighted',
        zero_division=0
    )
    
    metrics = {
        'report': report,
        'confusion_matrix': cm,
        'class_names': class_names,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'y_true': y_true_idx,
        'y_pred': y_pred_idx
    }
    
    logger.info(f"Overall Accuracy: {accuracy:.4f}")
    logger.info(f"Weighted Precision: {precision:.4f}")
    logger.info(f"Weighted Recall: {recall:.4f}")
    logger.info(f"Weighted F1-Score: {f1:.4f}")
    
    return metrics


def print_metrics(metrics, class_names):
    """
    Print formatted metrics report
    
    Args:
        metrics: Dictionary of metrics from calculate_metrics
        class_names: Array/list of class names
    """
    report = metrics['report']
    
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    
    # Print per-class metrics
    print(f"\n{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-"*70)
    
    for cname in class_names:
        if cname in report:
            r = report[cname]
            print(f"{cname:<20} {r['precision']:>10.3f} {r['recall']:>10.3f} "
                  f"{r['f1-score']:>10.3f} {int(r['support']):>10}")
    
    print("-"*70)
    
    # Print overall metrics
    print("\nOVERALL METRICS:")
    print(f"  Accuracy:        {report.get('accuracy', 0):.4f}")
    
    macro_avg = report.get('macro avg', {})
    print(f"  Macro Precision: {macro_avg.get('precision', 0):.4f}")
    print(f"  Macro Recall:    {macro_avg.get('recall', 0):.4f}")
    print(f"  Macro F1:        {macro_avg.get('f1-score', 0):.4f}")
    
    weighted_avg = report.get('weighted avg', {})
    print(f"  Weighted Precision: {weighted_avg.get('precision', 0):.4f}")
    print(f"  Weighted Recall:    {weighted_avg.get('recall', 0):.4f}")
    print(f"  Weighted F1:        {weighted_avg.get('f1-score', 0):.4f}")
    
    print("="*70 + "\n")


def get_classification_report(y_true, y_pred_proba, class_names):
    """
    Get classification report (wrapper for calculate_metrics)
    
    Args:
        y_true: True labels (one-hot encoded)
        y_pred_proba: Predicted probabilities
        class_names: Array/list of class names
        
    Returns:
        Dictionary of metrics
    """
    return calculate_metrics(y_true, y_pred_proba, class_names)


def plot_confusion_matrix(cm, class_names, output_path=None, normalize=False):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: Array/list of class names
        output_path: Path to save figure (optional)
        normalize: Whether to normalize the confusion matrix
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt=fmt, 
        xticklabels=class_names, 
        yticklabels=class_names, 
        cmap='Blues',
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {output_path}")
    
    plt.close()


def analyze_errors(y_true, y_pred_proba, class_names, top_n=10):
    """
    Analyze and visualize classification errors
    
    Args:
        y_true: True labels (one-hot encoded)
        y_pred_proba: Predicted probabilities
        class_names: Array/list of class names
        top_n: Number of top errors to display
    """
    logger.info("Analyzing classification errors...")
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred_proba, class_names)
    cm = metrics['confusion_matrix']
    y_true_idx = metrics['y_true']
    y_pred_idx = metrics['y_pred']
    
    # Create output directory
    out_dir = Path('outputs/figures')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot regular confusion matrix
    plot_confusion_matrix(
        cm, 
        class_names, 
        output_path=out_dir / 'confusion_matrix.png',
        normalize=False
    )
    
    # Plot normalized confusion matrix
    plot_confusion_matrix(
        cm, 
        class_names, 
        output_path=out_dir / 'confusion_matrix_normalized.png',
        normalize=True
    )
    
    # Analyze misclassifications
    errors = np.where(y_true_idx != y_pred_idx)[0]
    logger.info(f"\nTotal misclassified samples: {len(errors)} out of {len(y_true_idx)} "
                f"({100*len(errors)/len(y_true_idx):.2f}%)")
    
    if len(errors) > 0:
        # Count common misclassifications
        misclass_pairs = {}
        for idx in errors:
            true_label = class_names[y_true_idx[idx]]
            pred_label = class_names[y_pred_idx[idx]]
            pair = (true_label, pred_label)
            misclass_pairs[pair] = misclass_pairs.get(pair, 0) + 1
        
        # Sort by frequency
        sorted_pairs = sorted(misclass_pairs.items(), key=lambda x: x[1], reverse=True)
        
        # Print top misclassifications
        print("\n" + "="*70)
        print("TOP MISCLASSIFICATION PAIRS")
        print("="*70)
        print(f"{'True Label':<20} {'Predicted Label':<20} {'Count':>10} {'%':>10}")
        print("-"*70)
        
        for (true_label, pred_label), count in sorted_pairs[:top_n]:
            percentage = 100 * count / len(errors)
            print(f"{true_label:<20} {pred_label:<20} {count:>10} {percentage:>9.1f}%")
        
        print("="*70 + "\n")
        
        # Sample a few specific errors
        logger.info(f"\nShowing {min(top_n, len(errors))} example misclassifications:")
        for i, idx in enumerate(errors[:top_n]):
            true_label = class_names[y_true_idx[idx]]
            pred_label = class_names[y_pred_idx[idx]]
            confidence = y_pred_proba[idx][y_pred_idx[idx]]
            logger.info(f"  {i+1}. Sample {idx}: True={true_label}, "
                       f"Predicted={pred_label}, Confidence={confidence:.3f}")
    
    # Calculate per-class accuracy
    print("\n" + "="*70)
    print("PER-CLASS ACCURACY")
    print("="*70)
    print(f"{'Class':<30} {'Correct':>10} {'Total':>10} {'Accuracy':>10}")
    print("-"*70)
    
    for i, class_name in enumerate(class_names):
        mask = y_true_idx == i
        if mask.sum() > 0:
            correct = (y_pred_idx[mask] == i).sum()
            total = mask.sum()
            accuracy = 100 * correct / total
            print(f"{class_name:<30} {correct:>10} {total:>10} {accuracy:>9.1f}%")
    
    print("="*70 + "\n")
    
    logger.info("Error analysis complete!")


def plot_training_history(history, output_dir='outputs/figures'):
    """
    Plot training history (accuracy and loss curves)
    
    Args:
        history: Keras History object from model.fit()
        output_dir: Directory to save plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot accuracy
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved training history plot to {output_dir / 'training_history.png'}")


def save_metrics_to_file(metrics, output_path='outputs/metrics.txt'):
    """
    Save metrics to a text file
    
    Args:
        metrics: Dictionary of metrics from calculate_metrics
        output_path: Path to save metrics file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("MODEL EVALUATION METRICS\n")
        f.write("="*70 + "\n\n")
        
        # Overall metrics
        f.write("OVERALL METRICS:\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics['precision']:.4f}\n")
        f.write(f"  Recall: {metrics['recall']:.4f}\n")
        f.write(f"  F1-Score: {metrics['f1_score']:.4f}\n\n")
        
        # Per-class metrics
        report = metrics['report']
        class_names = metrics['class_names']
        
        f.write("PER-CLASS METRICS:\n")
        f.write(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}\n")
        f.write("-"*70 + "\n")
        
        for cname in class_names:
            if cname in report:
                r = report[cname]
                f.write(f"{cname:<20} {r['precision']:>10.3f} {r['recall']:>10.3f} "
                       f"{r['f1-score']:>10.3f} {int(r['support']):>10}\n")
        
        f.write("="*70 + "\n")
    
    logger.info(f"Saved metrics to {output_path}")