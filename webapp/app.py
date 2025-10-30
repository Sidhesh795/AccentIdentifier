"""
Streamlit web application for Accent Identifier
"""
import streamlit as st
import sys
import os
from pathlib import Path
import yaml
import tempfile

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.inference.predictor import AccentPredictor
from webapp.utils.audio_utils import (
    plot_waveform, plot_spectrogram, plot_mfcc, get_audio_info
)

# Page configuration
st.set_page_config(
    page_title="Accent Identifier",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .accent-box {
        padding: 2rem;
        background-color: #f0f8ff;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    """Load the predictor model (cached)"""
    try:
        with open('configs/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        models_dir = config['output']['models_dir']
        predictor = AccentPredictor(models_dir, config)
        return predictor, None
    except Exception as e:
        return None, str(e)

def get_confidence_class(confidence):
    """Get CSS class based on confidence level"""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"

def main():
    # Header
    st.markdown('<h1 class="main-header">🎙️ Accent Identifier</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Identify English accents from audio recordings using AI</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/voice-recognition.png", width=100)
        st.title("About")
        st.info(
            "This application uses deep learning to identify English accents from audio recordings. "
            "Upload an audio file or record your voice to get started!"
        )
        
        st.subheader("Supported Formats")
        st.write("• WAV")
        st.write("• MP3")
        st.write("• OGG")
        st.write("• FLAC")
        
        st.subheader("Tips")
        st.write("✓ Clear audio quality")
        st.write("✓ Minimal background noise")
        st.write("✓ 1-3 seconds of speech")
        
        st.divider()
        st.caption("Built with ❤️ using TensorFlow & Streamlit")
    
    # Load predictor
    predictor, error = load_predictor()
    
    if error:
        st.error(f"Error loading model: {error}")
        st.info("Please make sure the model is trained by running: `python scripts/run_pipeline.py`")
        return
    
    st.success("✓ Model loaded successfully!")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎵 Upload Audio", "📊 Visualizations", "ℹ️ Info"])
    
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Upload Audio File")
            audio_file = st.file_uploader(
                "Choose an audio file",
                type=['wav', 'mp3', 'ogg', 'flac'],
                help="Upload a clear audio recording (1-3 seconds recommended)"
            )
            
            if audio_file is not None:
                st.audio(audio_file)
                
                # Analyze button
                if st.button("🔍 Identify Accent", type="primary", use_container_width=True):
                    with st.spinner("Analyzing audio..."):
                        # Save to temporary file
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                            tmp_file.write(audio_file.getbuffer())
                            tmp_path = tmp_file.name
                        
                        try:
                            # Predict
                            result = predictor.predict(tmp_path)
                            
                            if result:
                                # Display main result
                                accent = result['accent']
                                confidence = result['confidence']
                                
                                st.markdown('<div class="accent-box">', unsafe_allow_html=True)
                                st.markdown(
                                    f'<h2 style="text-align: center;">Detected Accent: '
                                    f'<span style="color: #1f77b4;">{accent.upper()}</span></h2>',
                                    unsafe_allow_html=True
                                )
                                
                                confidence_class = get_confidence_class(confidence)
                                st.markdown(
                                    f'<p style="text-align: center; font-size: 1.5rem;" '
                                    f'class="{confidence_class}">Confidence: {confidence*100:.2f}%</p>',
                                    unsafe_allow_html=True
                                )
                                st.markdown('</div>', unsafe_allow_html=True)
                                
                                # Top 5 predictions
                                st.subheader("Top 5 Predictions")
                                for i, pred in enumerate(result['top_5'], 1):
                                    col_a, col_b = st.columns([3, 1])
                                    with col_a:
                                        st.write(f"**{i}. {pred['accent']}**")
                                    with col_b:
                                        st.write(f"{pred['probability']*100:.2f}%")
                                    st.progress(pred['probability'])
                                
                            else:
                                st.error("Failed to analyze audio. Please try another file.")
                        
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                        
                        finally:
                            # Clean up
                            if os.path.exists(tmp_path):
                                os.unlink(tmp_path)
        
        with col2:
            st.subheader("Instructions")
            st.markdown("""
            **How to use:**
            
            1. 📁 Upload an audio file
            2. 🔊 Play it to verify
            3. 🔍 Click "Identify Accent"
            4. 📊 View results!
            
            **Best Results:**
            - Clear speech
            - No music/noise
            - Natural speaking
            - 1-3 seconds long
            """)
    
    with tab2:
        st.subheader("Audio Visualizations")
        
        if audio_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(audio_file.getbuffer())
                tmp_path = tmp_file.name
            
            try:
                import librosa
                audio, sr = librosa.load(tmp_path, sr=None)
                
                # Audio info
                st.subheader("Audio Information")
                info = get_audio_info(audio, sr)
                cols = st.columns(3)
                for i, (key, value) in enumerate(info.items()):
                    with cols[i % 3]:
                        st.metric(key.replace('_', ' ').title(), value)
                
                # Waveform
                st.subheader("Waveform")
                fig = plot_waveform(audio, sr)
                st.pyplot(fig)
                
                # Spectrogram
                st.subheader("Spectrogram")
                fig = plot_spectrogram(audio, sr)
                st.pyplot(fig)
                
                # MFCC
                st.subheader("MFCC Features")
                fig = plot_mfcc(audio, sr)
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error visualizing audio: {e}")
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        else:
            st.info("Upload an audio file to see visualizations")
    
    with tab3:
        st.subheader("About the Project")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Project Overview
            
            This accent identification system uses deep learning to classify 
            different English accents from audio recordings.
            
            ### 🧠 Technology Stack
            
            - **Deep Learning**: TensorFlow/Keras
            - **Audio Processing**: Librosa
            - **Web Framework**: Streamlit
            - **Feature Extraction**: MFCC, Spectral, Rhythm, Chroma
            
            ### 📊 Model Architecture
            
            - Neural Network with 512-256-128-64 neurons
            - Dropout and Batch Normalization
            - Adam Optimizer
            - Early Stopping
            """)
        
        with col2:
            st.markdown("""
            ### 🎓 Features Extracted
            
            1. **MFCC**: Mel-frequency cepstral coefficients
            2. **Spectral**: Centroid, Rolloff, Bandwidth
            3. **Rhythm**: Tempo, Zero-crossing rate
            4. **Chroma**: Pitch class profiles
            
            ### 📈 Performance
            
            The model achieves competitive accuracy on the test set,
            successfully distinguishing between multiple English accents.
            
            ### 🔬 Dataset
            
            Trained on the Common Voice dataset from Mozilla,
            containing diverse English accent samples.
            """)
        
        st.divider()
        
        st.markdown("""
        ### 🚀 Project Structure
        
        ```
        accent-identifier/
        ├── data/           # Dataset
        ├── models/         # Trained models
        ├── src/            # Source code
        ├── scripts/        # Training scripts
        ├── webapp/         # This web app
        └── outputs/        # Results & logs
        ```
        """)

if __name__ == "__main__":
    main()