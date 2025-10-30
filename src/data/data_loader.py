"""
Data loading utilities for Common Voice dataset
"""
import os
import pandas as pd
from pathlib import Path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class CommonVoiceLoader:
    """Load Common Voice dataset"""
    
    def __init__(self, data_dir, clips_dir='clips'):
        """
        Initialize data loader
        
        Args:
            data_dir: Path to cv-corpus directory
            clips_dir: Name of clips subdirectory
        """
        self.data_dir = Path(data_dir)
        self.clips_dir = self.data_dir / clips_dir
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        logger.info(f"Initialized CommonVoiceLoader with data_dir: {self.data_dir}")
    
    def load_tsv(self, filename):
        """
        Load a TSV file
        
        Args:
            filename: Name of TSV file
            
        Returns:
            DataFrame or None if file doesn't exist
        """
        file_path = self.data_dir / filename
        
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return None
        
        try:
            df = pd.read_csv(file_path, sep='\t')
            logger.info(f"Loaded {len(df)} records from {filename}")
            return df
        except Exception as e:
            logger.error(f"Error loading {filename}: {e}")
            return None
    
    def load_all_data(self):
        """
        Load all available TSV files and combine them
        
        Returns:
            Combined DataFrame
        """
        logger.info("Loading all TSV files...")
        
        dfs = []
        
        # Try to load different splits
        for filename in ['validated_sentences.tsv', 'validated.tsv', 
                        'train.tsv', 'dev.tsv', 'test.tsv', 'other.tsv']:
            df = self.load_tsv(filename)
            if df is not None:
                df['source_file'] = filename
                dfs.append(df)
        
        if not dfs:
            raise ValueError("No TSV files found in data directory")
        
        # Combine all dataframes
        combined_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Combined dataset: {len(combined_df)} total records")
        
        return combined_df
    
    def verify_audio_exists(self, df, sample_size=None):
        """
        Verify that audio files exist for the records
        
        Args:
            df: DataFrame with audio file paths
            sample_size: Optional number of files to check
            
        Returns:
            DataFrame with only valid audio files
        """
        logger.info("Verifying audio files exist...")
        
        # Determine path column name
        path_col = 'path' if 'path' in df.columns else 'clip'
        
        if path_col not in df.columns:
            logger.error(f"No path column found. Available: {df.columns.tolist()}")
            return df
        
        # Check sample if specified
        check_df = df.sample(n=min(sample_size or len(df), len(df)))
        
        valid_indices = []
        for idx, row in check_df.iterrows():
            audio_path = self.clips_dir / row[path_col]
            if audio_path.exists():
                valid_indices.append(idx)
        
        if sample_size:
            logger.info(f"Verified {len(valid_indices)}/{len(check_df)} sampled files exist")
        else:
            df_valid = df.loc[valid_indices]
            logger.info(f"Found {len(df_valid)} valid audio files")
            return df_valid
        
        return df
    
    def get_dataset_info(self, df):
        """
        Get information about the dataset
        
        Args:
            df: DataFrame
            
        Returns:
            Dictionary with dataset statistics
        """
        info = {
            'total_samples': len(df),
            'columns': df.columns.tolist(),
        }
        
        # Check for accent column
        accent_col = None
        if 'accent' in df.columns:
            accent_col = 'accent'
        elif 'accents' in df.columns:
            accent_col = 'accents'
        
        if accent_col:
            accent_counts = df[accent_col].value_counts()
            info['accent_column'] = accent_col
            info['num_accents'] = len(accent_counts)
            info['accent_distribution'] = accent_counts.to_dict()
            info['accents_with_counts'] = {
                k: v for k, v in accent_counts.items() if pd.notna(k)
            }
        
        return info
