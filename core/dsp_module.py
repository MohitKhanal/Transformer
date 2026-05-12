"""
Module: dsp_module.py
Description: Core Digital Signal Processing (DSP) engine.
             Optimized for high-density acoustic payloads with cinematic,
             aerospace-grade Plotly visualization.
"""

import numpy as np
import scipy.io.wavfile as wav
import plotly.graph_objects as go
import io

def generate_waveform_plot(audio_bytes: bytes) -> go.Figure:
    """
    Ingests raw audio bytes, extracts the sampling rate, and constructs 
    a highly refined, transparent interactive oscilloscope plot.
    """
    try:
        # 1. Read the audio byte stream
        sample_rate, data = wav.read(io.BytesIO(audio_bytes))
        
        # 2. Isolate single channel if stereo
        if len(data.shape) > 1:
            data = data[:, 0]
            
        # 3. Aggressive Downsampling for UI Clarity
        # Increased to 150 to prevent the line from bleeding into a solid neon block
        downsample_factor = 150
        data_downsampled = data[::downsample_factor]
        
        # 4. Generate the time axis (X-axis)
        time_array = np.linspace(
            0, 
            len(data) / sample_rate, 
            num=len(data_downsampled)
        )
        
        # 5. Construct the interactive Plotly figure
        fig = go.Figure()
        
        # Inject the wave trace using Electric Sapphire with a delicate stroke
        fig.add_trace(go.Scatter(
            x=time_array,
            y=data_downsampled,
            mode='lines',
            line=dict(color='#4A90E2', width=0.5), # Sophisticated blue, ultra-thin
            opacity=0.85, # Slight transparency to show grid behind it
            fill='tozeroy', # Anchors the wave to the center axis
            fillcolor='rgba(74, 144, 226, 0.08)', # Subtle glass-like under-glow
            name="Acoustic Amplitude"
        ))
        
        # 6. Apply strict aerospace dark-theme styling
        fig.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(
                title="Time (Seconds)",
                color="#A0B2C9",
                showgrid=True,
                gridcolor="rgba(255, 255, 255, 0.05)", # Softened grid lines
                zerolinecolor="rgba(255, 255, 255, 0.1)"
            ),
            yaxis=dict(
                title="Amplitude",
                color="#A0B2C9",
                showgrid=True,
                gridcolor="rgba(255, 255, 255, 0.05)",
                zerolinecolor="rgba(255, 255, 255, 0.1)"
            ),
            font=dict(family="Roboto Mono", size=10),
            hovermode="x unified"
        )
        
        return fig
        
    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"DSP Error: {str(e)}", font=dict(color="#FF4B4B"))
        return fig