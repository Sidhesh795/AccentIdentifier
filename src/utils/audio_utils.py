"""
Audio utilities for web application
"""
import numpy as np
import librosa
import matplotlib.pyplot as plt
import io

def plot_waveform(audio, sr):
    """
    Plot audio waveform
    
    Args:
        audio: Audio signal
        sr: Sample rate
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    time = np.arange(len(audio)) / sr
    ax.plot(time, audio, linewidth=0.5)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Amplitude', fontsize=12)
    ax.set_title('Audio Waveform', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_spectrogram(audio, sr):
    """
    Plot audio spectrogram
    
    Args:
        audio: Audio signal
        sr: Sample rate
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(audio)), 
        ref=np.max
    )
    
    img = librosa.display.specshow(
        D, 
        y_axis='hz', 
        x_axis='time',
        sr=sr,
        ax=ax,
        cmap='viridis'
    )
    
    ax.set_title('Spectrogram', fontsize=14)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    return fig

def plot_mfcc(audio, sr, n_mfcc=13):
    """
    Plot MFCC features
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_mfcc: Number of MFCCs
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    
    img = librosa.display.specshow(
        mfccs,
        x_axis='time',
        ax=ax,
        cmap='viridis'
    )
    
    ax.set_ylabel('MFCC Coefficient', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_title('MFCC Features', fontsize=14)
    fig.colorbar(img, ax=ax)
    
    return fig

def get_audio_info(audio, sr):
    """
    Get information about audio file
    
    Args:
        audio: Audio signal
        sr: Sample rate
        
    Returns:
        Dictionary with audio information
    """
    duration = len(audio) / sr
    
    info = {
        'duration': f"{duration:.2f}s",
        'sample_rate': f"{sr} Hz",
        'samples': len(audio),
        'channels': '1 (Mono)',
        'max_amplitude': f"{np.max(np.abs(audio)):.4f}",
        'rms': f"{np.sqrt(np.mean(audio**2)):.4f}"
    }
    
    return info