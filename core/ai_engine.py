"""
Module: ai_engine.py
Architecture: Tier-1 Predictive Telemetry
Description: Natively extracts 5 classification vectors. Replicates the exact 
             per-chunk normalization pipeline used during the model's training phase.
"""
import warnings
warnings.filterwarnings("ignore")
from transformers import pipeline
import streamlit as st
import scipy.io.wavfile as wav
import numpy as np
import io

@st.cache_resource(show_spinner=False)
def load_neural_brain():
    try:
        # Enforce retrieval of all 5 classes
        return pipeline("audio-classification", model="./Trained_AI_Brain", top_k=None)
    except Exception as e:
        return str(e)

def run_streaming_diagnostics(audio_bytes: bytes, chunk_sec: int = 3, progress_callback=None):
    brain = load_neural_brain()
    if isinstance(brain, str): 
        return {"status": "error", "message": brain}

    try:
        sr, data = wav.read(io.BytesIO(audio_bytes))
        if len(data.shape) > 1: 
            data = data[:, 0]
            
        # Convert PCM to float
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)

        samples_per_chunk = int(sr * chunk_sec)
        total_chunks = len(data) // samples_per_chunk
        timeline_data = []
        
        # EMA for visual trajectory smoothing
        alpha = 0.15 
        smoothed_probs = {}

        for i in range(total_chunks):
            start_idx = i * samples_per_chunk
            chunk = data[start_idx : start_idx + samples_per_chunk]
            
            # --- CRITICAL TRAINING ALIGNMENT ---
            # We must replicate the `save_sound` function from your Colab script.
            # Every 3-second chunk must be normalized to [-1.0, 1.0] so the AI's 
            # volume-blind feature extractor can properly read the spectrogram.
            max_val = np.max(np.abs(chunk))
            if max_val > 0:
                chunk = chunk / max_val
            
            # Pass the perfectly prepared chunk to the AI
            results = brain({"raw": chunk, "sampling_rate": sr})
            
            raw_probs = {res['label'].upper(): res['score'] * 100 for res in results}
            
            if not smoothed_probs:
                smoothed_probs = raw_probs.copy()
            else:
                for label in raw_probs.keys():
                    smoothed_probs[label] = (alpha * raw_probs.get(label, 0)) + ((1 - alpha) * smoothed_probs.get(label, 0))

            timeline_data.append({
                "time_sec": (i + 1) * chunk_sec,
                "probabilities": smoothed_probs.copy()
            })

            if progress_callback: 
                progress_callback(i + 1, total_chunks)

        return {"status": "success", "timeline": timeline_data}
    except Exception as e:
        return {"status": "error", "message": str(e)}