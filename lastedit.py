'''the ai_engine.py last code


"""
Module: ai_engine.py
Description: Advanced Streaming Neural Telemetry. 
             Pre-computes temporal audio chunks with live progress callbacks.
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
        classifier = pipeline("audio-classification", model="./Trained_AI_Brain")
        return classifier
    except Exception as e:
        return str(e)

def run_streaming_diagnostics(audio_bytes: bytes, chunk_sec: int = 3, progress_callback=None):
    """
    Slices audio into chunks, runs AI inference on each.
    Now accepts a progress_callback function to update the UI in real-time.
    """
    brain = load_neural_brain()
    if isinstance(brain, str):
        return {"status": "error", "message": brain}

    try:
        # 1. Decode Audio
        sr, data = wav.read(io.BytesIO(audio_bytes))
        if len(data.shape) > 1:
            data = data[:, 0]
        
        data = data.astype(np.float32)
        max_val = np.max(np.abs(data))
        if max_val > 0:
            data = data / max_val

        # 2. Math for Chunking
        total_samples = len(data)
        samples_per_chunk = int(sr * chunk_sec)
        total_chunks = total_samples // samples_per_chunk
        
        timeline_data = []
        predictive_warning_triggered = False
        warning_time = None
        prev_fault_prob = 0.0

        # 3. The Temporal Processing Loop
        for i in range(total_chunks):
            start_idx = i * samples_per_chunk
            end_idx = start_idx + samples_per_chunk
            chunk = data[start_idx:end_idx]
            
            # AI Inference
            results = brain({"raw": chunk, "sampling_rate": sr})
            
            chunk_probs = {res['label'].upper(): res['score'] * 100 for res in results}
            current_time = (i + 1) * chunk_sec
            
            # Predictive Calculus
            current_fault_prob = chunk_probs.get("OVERLOAD", 0) + chunk_probs.get("LOOSENESS", 0)
            delta = current_fault_prob - prev_fault_prob
            
            if not predictive_warning_triggered and i > 2: 
                if delta > 15.0 or current_fault_prob > 60.0:
                    predictive_warning_triggered = True
                    warning_time = current_time

            prev_fault_prob = current_fault_prob
            
            timeline_data.append({
                "time_sec": current_time,
                "probabilities": chunk_probs
            })

            # --- FIRE THE PROGRESS CALLBACK TO THE FRONTEND ---
            if progress_callback:
                progress_callback(i + 1, total_chunks)

        return {
            "status": "success", 
            "timeline": timeline_data,
            "prediction": {
                "triggered": predictive_warning_triggered,
                "warning_time_sec": warning_time
            }
        }

    except Exception as e:
        return {"status": "error", "message": f"Temporal Processing Failed: {str(e)}"}
        
        
        
       
        
        
        
        
        
the workspace_split.py



"""
Module: workspace_split.py
Description: The split-screen acoustic workspace. Engineered with a Live Streaming 
             Telemetry loop, visible audio sync, and Predictive Warning UI.
"""

import streamlit as st
import time
import base64
import pandas as pd
import plotly.graph_objects as go
from core import dsp_module, ai_engine

def svg_header(title: str, path_d: str) -> None:
    html = f"""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px; border-bottom: 1px solid rgba(0, 229, 255, 0.2); padding-bottom: 8px;">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="{path_d}"></path>
        </svg>
        <h3 style='color: #EFECE3; margin: 0; padding: 0; font-size: 1.2rem;'>{title}</h3>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

def autoplay_audio(audio_bytes: bytes):
    b64 = base64.b64encode(audio_bytes).decode()
    md = f"""
        <div style="margin-bottom: 15px; padding: 10px; background-color: rgba(0, 229, 255, 0.05); border: 1px solid rgba(0, 229, 255, 0.2); border-radius: 5px;">
            <p style="color: #00E5FF; font-family: 'Roboto Mono', monospace; font-size: 0.8rem; margin-top: 0; margin-bottom: 8px;">// SECURE AUDIO FEED [READY]</p>
            <audio controls autoplay="true" style="width: 100%;">
                <source src="data:audio/wav;base64,{b64}" type="audio/wav">
            </audio>
        </div>
        """
    st.markdown(md, unsafe_allow_html=True)

def render_dynamic_line_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = {"NORMAL": "#00FF00", "OVERLOAD": "#FF003C", "LOOSENESS": "#FFB800", "ARAMID": "#9D00FF", "BACKGROUND": "#4A90E2"}

    for col in df.columns:
        if col != "Time (s)":
            fig.add_trace(go.Scatter(
                x=df["Time (s)"], y=df[col], mode='lines+markers', name=col,
                line=dict(color=colors.get(col, "#FFFFFF"), width=3), marker=dict(size=6)
            ))

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(title="Time (Seconds)", color="#A0B2C9", showgrid=True, gridcolor="rgba(255,255,255,0.05)", range=[0, 120]),
        yaxis=dict(title="Probability (%)", color="#A0B2C9", showgrid=True, gridcolor="rgba(255,255,255,0.05)", range=[0, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#EFECE3")),
        height=350
    )
    return fig

def render() -> None:
    col_back, col_title = st.columns([1.5, 8.5])
    
    with col_back:
        st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
        if st.button("RETURN TO HUB"):
            st.session_state.current_page = "landing_hub"
            st.session_state.live_audio_bytes = None
            st.rerun()
            
    with col_title:
        st.markdown("<h2 style='color: #00E5FF; margin-top: 0px;'>LIVE PREDICTIVE TELEMETRY</h2>", unsafe_allow_html=True)

    st.write("---")
    col_physics, col_logic = st.columns(2, gap="medium")

    # ==========================================
    # LEFT HEMISPHERE
    # ==========================================
    with col_physics:
        svg_header("SIGNAL ACQUISITION", "M22 12h-4l-3 9L9 3l-3 9H2")
        uploaded_file = st.file_uploader("Upload target transformer acoustic signature (.wav)", type=["wav"])
        
        if uploaded_file is not None:
            audio_bytes = uploaded_file.read()
            svg_header("TIME-DOMAIN WAVEFORM", "M4 6h16M4 12h16M4 18h7")
            fig = dsp_module.generate_waveform_plot(audio_bytes)
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            st.write("")
            if st.button("INITIATE LIVE TELEMETRY", use_container_width=True):
                st.session_state.live_audio_bytes = audio_bytes
                st.rerun()
        else:
            st.warning("[ AWAITING DATA ] Please input acoustic signature...")
            st.session_state.live_audio_bytes = None

    # ==========================================
    # RIGHT HEMISPHERE
    # ==========================================
    with col_logic:
        svg_header("NEURAL TELEMETRY STREAM", "M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m14-6h2m-2 6h2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z")
        
        if getattr(st.session_state, 'live_audio_bytes', None) is None:
            st.markdown("**System Status:** <span style='color:#A0B2C9'>[ STANDBY ]</span>", unsafe_allow_html=True)
            st.info("[ PENDING ] Awaiting execution command...")
        else:
            st.markdown("**System Status:** <span style='color:#FFB800'>[ PRE-COMPUTING AI TRAJECTORIES ]</span>", unsafe_allow_html=True)
            
            # --- THE NEW PROGRESS UI CONTAINERS ---
            progress_bar = st.progress(0)
            progress_text = st.empty()
            
            def update_ui_progress(current_chunk, total_chunks):
                percentage = current_chunk / total_chunks
                progress_bar.progress(percentage)
                progress_text.markdown(f"**Crunching Neural Math:** Chunk {current_chunk} of {total_chunks}...")

            # Run engine with the callback
            results = ai_engine.run_streaming_diagnostics(
                st.session_state.live_audio_bytes, 
                chunk_sec=3, 
                progress_callback=update_ui_progress
            )
            
            # Clear the progress bars once finished
            progress_bar.empty()
            progress_text.empty()
            
            if results["status"] == "error":
                st.error(f"[ CRITICAL ERROR ] {results['message']}")
            else:
                st.markdown("**System Status:** <span style='color:#00FF00'>[ ACTIVE MONITORING ]</span>", unsafe_allow_html=True)
                timeline = results["timeline"]
                prediction_data = results["prediction"]
                
                autoplay_audio(st.session_state.live_audio_bytes)
                
                loop_tracker = st.empty()
                chart_placeholder = st.empty()
                warning_placeholder = st.empty()
                live_df = pd.DataFrame(columns=["Time (s)"])
                
                for idx, step in enumerate(timeline):
                    current_time = step["time_sec"]
                    probs = step["probabilities"]
                    
                    loop_tracker.markdown(f"<span style='color:#A0B2C9; font-family: monospace;'>[ Syncing Telemetry Frame: {idx+1}/{len(timeline)} | T+{current_time}s ]</span>", unsafe_allow_html=True)
                    
                    row_data = {"Time (s)": current_time}
                    row_data.update(probs)
                    new_row = pd.DataFrame([row_data])
                    
                    if not new_row.isna().all().all(): 
                        live_df = pd.concat([live_df, new_row], ignore_index=True)
                    
                    live_fig = render_dynamic_line_chart(live_df)
                    chart_placeholder.plotly_chart(live_fig, use_container_width=True, config={'displayModeBar': False})
                    
                    if prediction_data["triggered"] and current_time >= prediction_data["warning_time_sec"]:
                        warning_placeholder.markdown("""
                        <div style="background-color: rgba(255, 0, 60, 0.1); border: 1px solid #FF003C; padding: 15px; border-radius: 5px; animation: blinker 1.5s linear infinite;">
                            <h3 style="color: #FF003C; margin-top: 0;">⚠️ CRITICAL PREDICTION ALERT</h3>
                            <p style="color: #EFECE3; font-family: 'Roboto Mono';">
                            <strong>AI TRAJECTORY ANALYSIS DETECTS IMMINENT MECHANICAL FAILURE.</strong>
                            </p>
                        </div>
                        <style>@keyframes blinker { 50% { opacity: 0.5; } }</style>
                        """, unsafe_allow_html=True)
                    else:
                        warning_placeholder.markdown("""
                        <div style="background-color: rgba(0, 255, 0, 0.05); border: 1px solid #00FF00; padding: 15px; border-radius: 5px;">
                            <h3 style="color: #00FF00; margin-top: 0;">✅ SYSTEM STABLE</h3>
                        </div>
                        """, unsafe_allow_html=True)

                    time.sleep(3)
                
                st.session_state.live_audio_bytes = None
        
        
        
        
        
        
        
        
        
        
        
        '''