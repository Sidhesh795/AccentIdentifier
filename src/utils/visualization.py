"""
Visualization utilities for model evaluation
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

def plot_training_history(history, output_path=None):
    """
    Plot training history
    
    Args:
        history: Keras training history
        output_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {output_path}")
    
    plt.close()

def plot_confusion_matrix(cm, class_names, output_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        output_path: Path to save figure
    """
    # Calculate figure size based on number of classes
    n_classes = len(class_names)
    figsize = max(10, n_classes * 0.8)
    
    plt.figure(figsize=(figsize, figsize))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Count'}
    )
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {output_path}")
    
    plt.close()

def plot_class_distribution(y, class_names, title="Class Distribution", output_path=None):
    """
    Plot class distribution
    
    Args:
        y: Labels
        class_names: List of class names
        title: Plot title
        output_path: Path to save figure
    """
    unique, counts = np.unique(y, return_counts=True)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(unique)), counts)
    
    # Color bars
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.xlabel('Accent', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.title(title, fontsize=14)
    plt.xticks(range(len(unique)), [class_names[i] for i in unique], rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {output_path}")
    
    plt.close()

def plot_prediction_confidence(y_true, y_pred_proba, class_names, output_path=None):
    """
    Plot prediction confidence distribution
    
    Args:
        y_true: True labels
        y_pred_proba: Prediction probabilities
        class_names: List of class names
        output_path: Path to save figure
    """
    # Get max probabilities
    max_probs = np.max(y_pred_proba, axis=1)
    predictions = np.argmax(y_pred_proba, axis=1)
    
    # Separate correct and incorrect predictions
    correct_mask = predictions == y_true
    correct_probs = max_probs[correct_mask]
    incorrect_probs = max_probs[~correct_mask]
    
    plt.figure(figsize=(10, 6))
    
    plt.hist(correct_probs, bins=50, alpha=0.7, label='Correct Predictions', color='green')
    plt.hist(incorrect_probs, bins=50, alpha=0.7, label='Incorrect Predictions', color='red')
    
    plt.xlabel('Confidence (Max Probability)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Prediction Confidence Distribution', fontsize=14)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confidence distribution plot saved to {output_path}")
    
    plt.close()