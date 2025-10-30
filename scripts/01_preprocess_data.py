"""
Script to preprocess the dataset
"""
import os
import sys
import yaml
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.data_loader import CommonVoiceLoader
from src.data.preprocessor import AccentDataPreprocessor
from src.utils.logger import setup_logger

def main():
    # Setup logger
    logger = setup_logger(__name__, log_file='outputs/logs/preprocessing.log')
    
    logger.info("="*60)
    logger.info("STEP 1: DATA PREPROCESSING")
    logger.info("="*60)
    
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize data loader
    data_dir = config['data']['raw_dir']
    loader = CommonVoiceLoader(data_dir)
    
    # Load all TSV files
    df = loader.load_all_data()
    
    # Show dataset info
    info = loader.get_dataset_info(df)
    logger.info(f"\nDataset Information:")
    logger.info(f"  Total samples: {info['total_samples']}")
    if 'num_accents' in info:
        logger.info(f"  Number of accents: {info['num_accents']}")
    
    # Initialize preprocessor
    preprocessor = AccentDataPreprocessor(config)
    
    # Preprocess data
    output_path = Path(config['data']['processed_dir']) / 'processed_metadata.csv'
    df_processed = preprocessor.preprocess(df, output_path)
    
    logger.info("\n" + "="*60)
    logger.info("PREPROCESSING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Processed dataset saved to: {output_path}")
    logger.info(f"Total samples: {len(df_processed)}")
    logger.info(f"Number of accents: {df_processed[preprocessor.accent_column].nunique()}")

if __name__ == "__main__":
    main()