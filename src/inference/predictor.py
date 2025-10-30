"""
Inference class for making predictions on new audio files
"""
import numpy as np
import librosa
import joblib
from pathlib import Path
from tensorflow import keras
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class AccentPredictor:
    """Make predictions on new audio files"""
    
    def __init__(self, model_dir, config):
        """
        Initialize predictor
        
        Args:
            model_dir: Directory containing saved model
            config: Configuration dictionary
        """
        self.config = config
        self.sample_rate = config['audio']['sample_rate']
        self.duration = config['audio']['duration']
        self.max_len = int(self.sample_rate * self.duration)
        self.n_mfcc = config['audio']['n_mfcc']
        
        # Load model and preprocessors
        self._load_model(model_dir)
        
        logger.info("AccentPredictor initialized successfully")
    
    def _load_model(self, model_dir):
        """Load model and preprocessors"""
        model_path = Path(model_dir)
        
        try:
            self.model = keras.models.load_model(model_path / 'accent_classifier_nn.keras')
            self.label_encoder = joblib.load(model_path / 'label_encoder.pkl')
            self.scaler = joblib.load(model_path / 'scaler.pkl')
            logger.info(f"Model loaded from {model_dir}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def load_audio(self, file_path):
        """Load and preprocess audio file"""
        try:
            audio, sr = librosa.load(
                file_path,
                sr=self.sample_rate,
                duration=self.duration
            )
            
            # Pad or trim
            if len(audio) < self.max_len:
                audio = np.pad(audio, (0, self.max_len - len(audio)))
            else:
                audio = audio[:self.max_len]
            
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading audio: {e}")
            return None, None
    
    def extract_features(self, audio, sr):
        """Extract features from audio"""
        # MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        # Spectral
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
        
        spectral_features = np.array([
            np.mean(spectral_centroids), np.std(spectral_centroids),
            np.mean(spectral_rolloff), np.std(spectral_rolloff),
            np.mean(spectral_bandwidth), np.std(spectral_bandwidth)
        ])
        
        # Rhythm
        try:
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        except:
            tempo = 0.0
        
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        rhythm_features = np.array([tempo, np.mean(zcr), np.std(zcr)])
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        
        # Combine all
        features = np.concatenate([
            mfccs_mean, mfccs_std,
            spectral_features,
            rhythm_features,
            chroma_mean, chroma_std
        ])
        
        return features
    
    def predict(self, file_path, return_proba=True):
        """
        Predict accent from audio file
        
        Args:
            file_path: Path to audio file
            return_proba: Whether to return probabilities
            
        Returns:
            Dictionary with prediction results
        """
        # Load audio
        audio, sr = self.load_audio(file_path)
        if audio is None:
            return None
        
        # Extract features
        features = self.extract_features(audio, sr)
        features = features.reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Predict
        predictions = self.model.predict(features_scaled, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        # Get accent name
        predicted_accent = self.label_encoder.inverse_transform([predicted_class])[0]
        
        result = {
            'accent': predicted_accent,
            'confidence': float(confidence),
            'class_index': int(predicted_class)
        }
        
        if return_proba:
            # Get top 5 predictions
            top_5_indices = np.argsort(predictions[0])[-5:][::-1]
            top_5 = []
            for idx in top_5_indices:
                accent_name = self.label_encoder.inverse_transform([idx])[0]
                prob = float(predictions[0][idx])
                top_5.append({'accent': accent_name, 'probability': prob})
            
            result['top_5'] = top_5
            result['all_probabilities'] = predictions[0].tolist()
        
        return result
    
    def predict_batch(self, file_paths):
        """
        Predict accents for multiple files
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of prediction results
        """
        results = []
        for file_path in file_paths:
            result = self.predict(file_path)
            if result:
                result['file'] = str(file_path)
                results.append(result)
        
        return results