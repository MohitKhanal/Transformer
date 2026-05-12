"""
Module: live_stream.py
Architecture: Tier-3 Enterprise Edge Control Surface
Description: Professional real-time telemetry dashboard. Features a 70/30 
             spatial split, auto-scaling DSP graphs, and live report generation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.graph_objects as go
from core.edge_sensor import EdgeAcousticSensor

def svg_icon(path_d: str, color="#00FF9D", size=18) -> str:
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 8px;"><path d="{path_d}"></path></svg>'

def initialize_hardware():
    """Initializes the sensor and the historical memory buffer."""
    if "edge_sensor" not in st.session_state:
        st.session_state.edge_sensor = EdgeAcousticSensor()
    if "live_history" not in st.session_state:
        st.session_state.live_history = pd.DataFrame(columns=["HEALTHY", "OVERLOAD", "LOOSENESS", "CORE_DAMAGE", "DISCHARGE"])

def render_telemetry_guages(probs):
    """Renders the right-side digital readout gauges in a compact format."""
    colors = {"HEALTHY": "#FFFFFF", "OVERLOAD": "#FF003C", "LOOSENESS": "#FFFF00", "CORE_DAMAGE": "#00E5FF", "DISCHARGE": "#9D00FF"}
    for fault, prob in probs.items():
        color = colors.get(fault, "#FFFFFF")
        st.markdown(f"""
        <div style="background-color:rgba(255,255,255,0.02); border-left: 4px solid {color}; padding: 8px 15px; margin-bottom: 8px; border-radius: 2px; display: flex; justify-content: space-between; align-items: center;">
            <span style="color:#A0B2C9; font-size: 0.85rem; letter-spacing: 1px; font-weight: 600;">{fault}</span>
            <span style="color:{color}; font-size: 1.2rem; font-weight: bold;">{prob:.1f}%</span>
        </div>
        """, unsafe_allow_html=True)

def generate_live_report(probs):
    """Generates an automated text report based on top probabilities."""
    if not probs:
        return
    top_fault = max(probs, key=probs.get)
    top_prob = probs[top_fault]
    colors = {"HEALTHY": "#FFFFFF", "OVERLOAD": "#FF003C", "LOOSENESS": "#FFFF00", "CORE_DAMAGE": "#00E5FF", "DISCHARGE": "#9D00FF"}
    color = colors.get(top_fault, "#FFFFFF")

    st.markdown(f"<div style='color: {color}; font-size: 0.9rem; font-weight: bold; margin-bottom: 5px;'>Top Detection: {top_fault} ({top_prob:.1f}%)</div>", unsafe_allow_html=True)
    
    if top_prob < 40:
        msg = "SYSTEM SEARCHING: Analyzing ambient acoustics. Awaiting strong transformer signature."
        bg_color = "rgba(160, 178, 201, 0.1)"
        border_color = "#A0B2C9"
    elif top_fault == "HEALTHY":
        msg = "SYSTEM STABLE: Normal acoustic baseline detected. No anomalous harmonics present."
        bg_color = "rgba(255, 255, 255, 0.05)"
        border_color = "#FFFFFF"
    else:
        msg = f"CRITICAL ALERT: High probability of {top_fault} detected. Recommend immediate physical inspection."
        bg_color = f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.1)"
        border_color = color

    st.markdown(f"""
    <div style="background-color: {bg_color}; border: 1px solid {border_color}; padding: 15px; border-radius: 4px; color: #E2E8F0; font-size: 0.85rem; line-height: 1.4;">
        {msg}
    </div>
    """, unsafe_allow_html=True)


def render():
    initialize_hardware()
    
    # ==========================================
    # HEADER ARCHITECTURE
    # ==========================================
    c_title, c_status, c_abort = st.columns([6, 4, 2])
    with c_title:
        st.markdown("<h2 style='color:#00FF9D; margin:0;'>LIVE EDGE SENSOR LINK</h2>", unsafe_allow_html=True)
    with c_status:
        if st.session_state.edge_sensor.is_listening:
            st.markdown("<div style='color:#00FF9D; text-align:right; margin-top:10px; font-weight:bold;'>🟢 SENSOR ACTIVE (Microphone Uplink Established)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color:#FF003C; text-align:right; margin-top:10px; font-weight:bold;'>🔴 SENSOR OFFLINE</div>", unsafe_allow_html=True)
    with c_abort:
        if st.button("<< SYSTEM HUB", use_container_width=True):
            st.session_state.edge_sensor.stop_sensor()
            st.session_state.current_page = "landing_hub"
            st.rerun()

    st.write("---")
    
    # ==========================================
    # HARDWARE CONTROL SURFACE
    # ==========================================
    # We use a tight 2-column layout to eliminate empty boxes
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("▶ INITIALIZE SECURE UPLINK", use_container_width=True, disabled=st.session_state.edge_sensor.is_listening):
            st.session_state.live_history = pd.DataFrame(columns=["HEALTHY", "OVERLOAD", "LOOSENESS", "CORE_DAMAGE", "DISCHARGE"])
            st.session_state.edge_sensor.start_sensor()
            st.rerun()
    with col_btn2:
        if st.button("⏹ TERMINATE CONNECTION", use_container_width=True, disabled=not st.session_state.edge_sensor.is_listening):
            st.session_state.edge_sensor.stop_sensor()
            st.rerun()

    st.write("")

    # ==========================================
    # LIVE DATA DISPLAYS
    # ==========================================
    if st.session_state.edge_sensor.is_listening:
        
        # ------------------------------------------
        # TOP TIER: 70/30 SPLIT (History vs Live Matrix)
        # ------------------------------------------
        col_history, col_matrix = st.columns([7, 3])
        
        with col_history:
            st.markdown(f"{svg_icon('M3 3v18h18', color='#A0B2C9')} **PREDICTIVE TELEMETRY HISTORY**", unsafe_allow_html=True)
            history_placeholder = st.empty()
            
        with col_matrix:
            st.markdown(f"{svg_icon('M2 12h4l3-9 5 18 3-9h5')} **NEURAL PROBABILITY MATRIX**", unsafe_allow_html=True)
            matrix_placeholder = st.empty()
            st.write("")
            st.markdown(f"{svg_icon('M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z', color='#A0B2C9')} **LIVE DIAGNOSTIC REPORT**", unsafe_allow_html=True)
            report_placeholder = st.empty()

        st.write("---")

        # ------------------------------------------
        # BOTTOM TIER: 50/50 SPLIT (DSP Engineering Tools)
        # ------------------------------------------
        col_wave, col_fft = st.columns(2)
        with col_wave:
            st.markdown(f"{svg_icon('M4 6h16M4 12h16M4 18h7', color='#A0B2C9')} **RAW TIME-DOMAIN ACQUISITION (AUTO-SCALED)**", unsafe_allow_html=True)
            wave_placeholder = st.empty()
        with col_fft:
            st.markdown(f"{svg_icon('M12 2v20M17 5v14M7 9v10M22 2v20', color='#A0B2C9')} **HARMONIC SPECTRUM (0-500Hz)**", unsafe_allow_html=True)
            fft_placeholder = st.empty()

        # ==========================================
        # THE KINEMATIC RENDERING LOOP
        # ==========================================
        while st.session_state.edge_sensor.is_listening:
            probs = st.session_state.edge_sensor.latest_telemetry
            wave_data = st.session_state.edge_sensor.latest_waveform

            if probs and wave_data is not None:
                unique_frame_id = str(time.time())

                # Update Memory Buffer
                new_row = pd.DataFrame([probs])
                st.session_state.live_history = pd.concat([st.session_state.live_history, new_row], ignore_index=True)
                df_hist = st.session_state.live_history

                # 1. Render Historical Graph (70% Area)
                fig_hist = go.Figure()
                colors_hist = {"HEALTHY": "#FFFFFF", "OVERLOAD": "#FF003C", "LOOSENESS": "#FFFF00", "CORE_DAMAGE": "#00E5FF", "DISCHARGE": "#9D00FF"}
                for col in df_hist.columns:
                    fig_hist.add_trace(go.Scatter(x=df_hist.index, y=df_hist[col], mode='lines', name=col, line=dict(color=colors_hist.get(col, "#FFFFFF"), width=2.5)))
                
                fig_hist.update_layout(
                    margin=dict(l=0,r=0,t=10,b=0), height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    yaxis=dict(title="Probability (%)", range=[-5, 105], gridcolor="rgba(255,255,255,0.05)"),
                    xaxis=dict(title="Inference Time (Cycles)", gridcolor="rgba(255,255,255,0.05)"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                history_placeholder.plotly_chart(fig_hist, use_container_width=True, key=f"hist_{unique_frame_id}")

                # 2. Render Gauges & Report (30% Area)
                with matrix_placeholder.container():
                    render_telemetry_guages(probs)
                with report_placeholder.container():
                    generate_live_report(probs)

                # 3. Render Waveform (Auto-Scaled)
                # Normalize visualization waveform
                vis_wave = wave_data / (np.max(np.abs(wave_data)) + 1e-8)

                downsampled_wave = vis_wave[::10]
                # Auto-scaling logic based on actual microphone volume
                max_amp = np.max(np.abs(downsampled_wave))
                y_limit = max(0.05, max_amp * 1.5) # Prevents zooming in too far on absolute silence

                fig_wave = go.Figure(go.Scatter(y=downsampled_wave, line=dict(color="#4A90E2", width=1)))
                fig_wave.update_layout(
                    margin=dict(l=0,r=0,t=10,b=0), height=200, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                    yaxis=dict(range=[-y_limit, y_limit], gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.2)"), 
                    xaxis=dict(showgrid=False, showticklabels=False)
                )
                wave_placeholder.plotly_chart(fig_wave, use_container_width=True, key=f"wave_{unique_frame_id}")

                # 4. Render FFT (Engineer Focused 0-500Hz)
                fft_vals = np.abs(np.fft.rfft(wave_data))
                fft_freqs = np.fft.rfftfreq(len(wave_data),1.0 / st.session_state.edge_sensor.sample_rate)
                valid_idx = np.where(fft_freqs <= 500)
                
                fig_fft = go.Figure(go.Scatter(x=fft_freqs[valid_idx], y=fft_vals[valid_idx], fill='tozeroy', line=dict(color="#00E5FF", width=1.5)))
                fig_fft.update_layout(
                    margin=dict(l=0,r=0,t=10,b=0), height=200, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                    yaxis=dict(showticklabels=False, showgrid=False), 
                    xaxis=dict(title="Frequency (Hz)", gridcolor="rgba(255,255,255,0.05)", tickmode='linear', tick0=0, dtick=100)
                )
                fft_placeholder.plotly_chart(fig_fft, use_container_width=True, key=f"fft_{unique_frame_id}")

            time.sleep(1.5) 
    else:
        st.info("SYSTEM STANDBY: The acoustic inference engine is idle. Awaiting initialization command.")