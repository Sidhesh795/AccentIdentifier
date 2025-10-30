"""
Feature extraction configuration
"""

class FeatureConfig:
    """Configuration for audio feature extraction"""
    
    def __init__(self, config):
        """
        Initialize feature configuration
        
        Args:
            config: Main configuration dictionary
        """
        audio_config = config['audio']
        
        # Audio parameters
        self.sample_rate = audio_config['sample_rate']
        self.duration = audio_config['duration']
        self.max_len = int(self.sample_rate * self.duration)
        
        # MFCC parameters
        self.n_mfcc = audio_config['n_mfcc']
        self.n_fft = 2048
        self.hop_length = 512
        
        # Spectral parameters
        self.n_chroma = 12
        
        # Feature dimensions
        self.mfcc_dim = self.n_mfcc * 2  # mean + std
        self.spectral_dim = 6  # 3 features × (mean + std)
        self.rhythm_dim = 3  # tempo + zcr (mean + std)
        self.chroma_dim = self.n_chroma * 2  # mean + std
        
        self.total_features = (
            self.mfcc_dim + 
            self.spectral_dim + 
            self.rhythm_dim + 
            self.chroma_dim
        )
    
    def get_feature_names(self):
        """Get list of all feature names"""
        features = []
        
        # MFCC features
        for i in range(self.n_mfcc):
            features.append(f'mfcc_{i}_mean')
        for i in range(self.n_mfcc):
            features.append(f'mfcc_{i}_std')
        
        # Spectral features
        features.extend([
            'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std',
            'spectral_bandwidth_mean', 'spectral_bandwidth_std'
        ])
        
        # Rhythm features
        features.extend([
            'tempo', 'zcr_mean', 'zcr_std'
        ])
        
        # Chroma features
        for i in range(self.n_chroma):
            features.append(f'chroma_{i}_mean')
        for i in range(self.n_chroma):
            features.append(f'chroma_{i}_std')
        
        return features
    
    def __str__(self):
        return f"""FeatureConfig:
  Sample Rate: {self.sample_rate}
  Duration: {self.duration}s
  Max Length: {self.max_len}
  MFCC Coefficients: {self.n_mfcc}
  Total Features: {self.total_features}
"""