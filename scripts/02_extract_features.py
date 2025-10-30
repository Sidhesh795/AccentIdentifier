"""
Script to extract features from audio files
"""
import os
import sys
import yaml
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.features.audio_features import AudioFeatureExtractor
from src.utils.logger import setup_logger

def main():
    # Setup logger
    logger = setup_logger(__name__, log_file='outputs/logs/feature_extraction.log')
    
    logger.info("="*60)
    logger.info("STEP 2: FEATURE EXTRACTION")
    logger.info("="*60)
    
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load processed metadata
    metadata_path = Path(config['data']['processed_dir']) / 'processed_metadata.csv'
    
    if not metadata_path.exists():
        logger.error(f"Processed metadata not found: {metadata_path}")
        logger.error("Please run 01_preprocess_data.py first!")
        sys.exit(1)
    
    df = pd.read_csv(metadata_path)
    logger.info(f"Loaded {len(df)} samples from processed metadata")
    logger.info(f"Columns in metadata: {df.columns.tolist()}")  # Add this line
    
    # Initialize feature extractor
    extractor = AudioFeatureExtractor(config)
    
    # Create output directory
    output_dir = Path(config['data']['features_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract features
    X, y = extractor.process_dataset(df, str(output_dir))
    
    if X is None:
        logger.error("Feature extraction failed!")
        sys.exit(1)
    
    logger.info("\n" + "="*60)
    logger.info("FEATURE EXTRACTION COMPLETE!")
    logger.info("="*60)
    logger.info(f"Features saved to: {output_dir}")
    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Number of samples: {len(X)}")
    logger.info(f"Number of classes: {len(set(y))}")
    logger.info(f"Success rate: {len(X)}/{len(df)} samples ({len(X)/len(df)*100:.1f}%)")

if __name__ == "__main__":
    main()