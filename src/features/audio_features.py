"""
Audio feature extraction functionality
"""
import numpy as np
import librosa
import logging
from pathlib import Path
from tqdm import tqdm

class AudioFeatureExtractor:
    def __init__(self, config):
        self.sample_rate = config['audio']['sample_rate']
        self.duration = config['audio']['duration']
        self.n_mfcc = config['audio']['n_mfcc']
        self.data_dir = Path(config['data']['raw_dir'])
        self.clips_dir = Path(config['data']['clips_dir'])
        # Update column names to match your metadata
        self.audio_path_col = 'path'  # this matches your metadata
        self.accent_col = 'accents'   # changed from 'accent_label' to 'accents'
        self.failed_files = []
        self.logger = logging.getLogger(__name__)

    def extract_features(self, audio_path):
        """Extract MFCC features with consistent dimensions"""
        try:
            # Convert relative path to absolute path
            if not Path(audio_path).is_absolute():
                # Try multiple possible locations for the audio file
                possible_paths = [
                    Path(audio_path),  # Try as-is first
                    self.data_dir / audio_path,  # Try relative to data_dir
                    self.data_dir / self.clips_dir / audio_path,  # Try in clips directory
                    self.data_dir / self.clips_dir / Path(audio_path).name  # Try just the filename in clips directory
                ]
                
                for path in possible_paths:
                    if path.exists():
                        audio_path = str(path)
                        break
                else:
                    raise FileNotFoundError(f"Audio file not found in any expected location: {possible_paths}")

            # Load and trim audio
            y, sr = librosa.load(audio_path, sr=self.sample_rate, duration=self.duration)
            
            # Ensure consistent length
            target_length = int(self.duration * self.sample_rate)
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)))
            else:
                y = y[:target_length]
            
            # Extract MFCCs
            mfccs = librosa.feature.mfcc(
                y=y, 
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc
            )
            
            return mfccs.T

        except Exception as e:
            self.failed_files.append(str(audio_path))
            self.logger.error(f"Error extracting features from {audio_path}: {str(e)}")
            return None

    def process_dataset(self, df, output_dir):
        """Process all audio files in the dataset"""
        features = []
        labels = []
        valid_indices = []
        
        self.logger.info(f"Looking for audio files in: {self.data_dir}")
        self.logger.info(f"Clips directory: {self.clips_dir}")
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
            feature = self.extract_features(row[self.audio_path_col])
            if feature is not None:
                features.append(feature)
                labels.append(row[self.accent_col])
                valid_indices.append(idx)
        
        if not features:
            self.logger.error("No valid features extracted!")
            return None, None
            
        X = np.array(features)
        y = np.array(labels)
        
        # Save features
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        np.save(output_dir / 'X_features.npy', X)
        np.save(output_dir / 'y_labels.npy', y)
        
        # Log extraction statistics
        self.logger.info(f"Successfully processed {len(valid_indices)}/{len(df)} files")
        if self.failed_files:
            failed_log = output_dir / 'failed_extractions.txt'
            with open(failed_log, 'w') as f:
                f.write('\n'.join(self.failed_files))
            self.logger.warning(f"Failed files logged to: {failed_log}")
        
        return X, y