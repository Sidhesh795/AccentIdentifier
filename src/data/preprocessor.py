"""
Data preprocessing for accent classification
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class AccentDataPreprocessor:
    """Preprocess accent data"""
    
    def __init__(self, config):
        """
        Initialize preprocessor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.accent_column = None
        logger.info("Initialized AccentDataPreprocessor")
    
    def identify_accent_column(self, df):
        """
        Identify which column contains accent information
        
        Args:
            df: DataFrame
            
        Returns:
            Column name or None
        """
        possible_names = ['accent', 'accents', 'accent_type', 'dialect']
        
        for col in possible_names:
            if col in df.columns:
                self.accent_column = col
                logger.info(f"Found accent column: {col}")
                return col
        
        logger.error(f"No accent column found. Available columns: {df.columns.tolist()}")
        return None
    
    def filter_by_accent(self, df, min_samples=50):
        """
        Filter dataset to keep only accents with sufficient samples
        
        Args:
            df: Input DataFrame
            min_samples: Minimum samples per accent
            
        Returns:
            Filtered DataFrame
        """
        if self.accent_column is None:
            self.identify_accent_column(df)
        
        if self.accent_column is None:
            logger.error("Cannot filter without accent column")
            return df
        
        logger.info(f"Filtering accents with at least {min_samples} samples...")
        
        # Remove NaN accents
        df_clean = df.dropna(subset=[self.accent_column])
        logger.info(f"Removed {len(df) - len(df_clean)} rows with missing accent")
        
        # Count samples per accent
        accent_counts = df_clean[self.accent_column].value_counts()
        logger.info(f"\nTop 10 accents before filtering:")
        for accent, count in accent_counts.head(10).items():
            logger.info(f"  {accent}: {count}")
        
        # Keep only accents with minimum samples
        valid_accents = accent_counts[accent_counts >= min_samples].index
        df_filtered = df_clean[df_clean[self.accent_column].isin(valid_accents)]
        
        logger.info(f"\nKept {len(valid_accents)} accents:")
        for accent in valid_accents:
            count = accent_counts[accent]
            logger.info(f"  {accent}: {count}")
        
        logger.info(f"\nFiltered dataset: {len(df_filtered)} samples")
        
        return df_filtered
    
    def balance_dataset(self, df, max_samples_per_accent=500):
        """
        Balance dataset by limiting samples per accent
        
        Args:
            df: Input DataFrame
            max_samples_per_accent: Maximum samples per accent class
            
        Returns:
            Balanced DataFrame
        """
        if self.accent_column is None:
            self.identify_accent_column(df)
        
        logger.info(f"Balancing dataset (max {max_samples_per_accent} per accent)...")
        
        df_balanced = df.groupby(self.accent_column).apply(
            lambda x: x.sample(n=min(len(x), max_samples_per_accent), random_state=42)
        ).reset_index(drop=True)
        
        logger.info(f"Balanced dataset: {len(df_balanced)} samples")
        
        # Show final distribution
        final_counts = df_balanced[self.accent_column].value_counts()
        logger.info("\nFinal accent distribution:")
        for accent, count in final_counts.items():
            logger.info(f"  {accent}: {count}")
        
        return df_balanced
    
    def add_file_path(self, df, clips_dir):
        """
        Add full file path column
        
        Args:
            df: DataFrame
            clips_dir: Path to clips directory
            
        Returns:
            DataFrame with full_path column
        """
        path_col = 'path' if 'path' in df.columns else 'clip'
        
        df['full_path'] = df[path_col].apply(
            lambda x: str(Path(clips_dir) / x)
        )
        
        return df
    
    def preprocess(self, df, output_path=None):
        """
        Complete preprocessing pipeline
        
        Args:
            df: Input DataFrame
            output_path: Path to save processed data
            
        Returns:
            Processed DataFrame
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Identify accent column
        self.identify_accent_column(df)
        
        # Filter by minimum samples
        df = self.filter_by_accent(
            df, 
            min_samples=self.config['data']['min_samples']
        )
        
        # Balance dataset
        df = self.balance_dataset(
            df,
            max_samples_per_accent=self.config['data']['max_samples_per_accent']
        )
        
        # Add full file paths
        clips_dir = Path(self.config['data']['raw_dir']) / self.config['data']['clips_dir']
        df = self.add_file_path(df, clips_dir)
        
        # Save processed data
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info(f"Saved processed data to {output_path}")
        
        logger.info("Preprocessing complete!")
        
        return df