"""
Module: workspace_split.py
Architecture: Tier-1 Control Surface
Description: Split-screen acoustic workspace featuring persisted telemetry arrays 
             and absolute execution synchronization.
"""
import streamlit as st
import time, base64
import pandas as pd
import plotly.graph_objects as go
from core import dsp_module, ai_engine

def svg_icon(path_d: str, color="#00E5FF", size=18) -> str:
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 8px;"><path d="{path_d}"></path></svg>'

def svg_header(title: str, path_d: str) -> None:
    st.markdown(f"""<div style="display:flex;align-items:center;margin-bottom:12px;border-bottom:1px solid rgba(0,229,255,0.2);padding-bottom:8px;">
        {svg_icon(path_d, size=22)}
        <h3 style='color:#EFECE3;margin:0;padding:0;font-size:1.2rem;'>{title}</h3></div>""", unsafe_allow_html=True)

def render_dynamic_line_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = {
        "HEALTHY": "#FFFFFF", 
        "OVERLOAD": "#FF003C", 
        "LOOSENESS": "#FFFF00", 
        "CORE_DAMAGE": "#00E5FF", 
        "DISCHARGE": "#9D00FF"
    }
    
    for col in df.columns:
        if col != "Time (s)":
            fig.add_trace(go.Scatter(x=df["Time (s)"], y=df[col], mode='lines', name=col, line=dict(color=colors.get(col, "#A0B2C9"), width=4)))

    fig.update_layout(
        margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(title="Time (s)", color="#A0B2C9", range=[0, 120], gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Prob (%)", color="#A0B2C9", range=[0, 105], gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(orientation="h", y=1.2, font=dict(color="#EFECE3", size=11)), height=380
    )
    return fig

def render() -> None:
    if "telemetry_frame" not in st.session_state: st.session_state.telemetry_frame = 0
    if "is_playing" not in st.session_state: st.session_state.is_playing = False
    
    col_back, col_title = st.columns([1.5, 9])
    with col_back: 
        if st.button("RETURN TO HUB"): 
            st.session_state.clear()
            st.rerun()
    with col_title: 
        st.markdown("<h2 style='color:#00E5FF;margin-top:0px;'>LIVE PREDICTIVE TELEMETRY</h2>", unsafe_allow_html=True)
            
    st.write("---")
    col_phys, col_logic = st.columns(2, gap="medium")

    with col_phys:
        svg_header("SIGNAL ACQUISITION", "M22 12h-4l-3 9L9 3l-3 9H2")
        uploaded_file = st.file_uploader("Upload target transformer acoustic signature (.wav)", type=["wav"], key="file_upload")
        
        svg_header("TIME-DOMAIN WAVEFORM", "M4 6h16M4 12h16M4 18h7")
        waveform_placeholder = st.empty()
        
        if uploaded_file:
            audio_bytes = uploaded_file.read()
            base_fig = dsp_module.generate_waveform_plot(audio_bytes)
            waveform_placeholder.plotly_chart(base_fig, use_container_width=True)
            
            if st.button("PRE-COMPUTE NEURAL PATHS", use_container_width=True):
                p_bar = st.progress(0)
                p_txt = st.empty()
                results = ai_engine.run_streaming_diagnostics(audio_bytes, 3, lambda c, t: (p_bar.progress(c/t), p_txt.write(f"Crunching Neural Math: Chunk {c}/{t}...")))
                st.session_state.precompute = results
                st.session_state.audio_cache = audio_bytes
                st.session_state.telemetry_frame = 0
                st.session_state.is_playing = False
                st.rerun()

    with col_logic:
        svg_header("NEURAL TELEMETRY STREAM", "M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m14-6h2m-2 6h2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2z")
        
        if "precompute" in st.session_state:
            if st.session_state.precompute.get("status") == "error":
                st.error(f"Engine Failure: {st.session_state.precompute.get('message')}")
                return

            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("PLAY / RESUME", use_container_width=True): 
                    st.session_state.is_playing = True
                    st.rerun()
            with c2:
                if st.button("PAUSE LOOP", use_container_width=True): 
                    st.session_state.is_playing = False
                    st.rerun()
            with c3:
                if st.button("STOP & RESET", use_container_width=True): 
                    st.session_state.is_playing = False
                    st.session_state.telemetry_frame = 0
                    st.rerun()

            audio_placeholder = st.empty()
            chart_spot = st.empty()
            status_spot = st.empty()
            report_spot = st.empty()
            
            timeline = st.session_state.precompute["timeline"]
            total_frames = len(timeline)
            
            if st.session_state.is_playing and st.session_state.telemetry_frame < total_frames:
                current_time_sec = max(0, timeline[st.session_state.telemetry_frame]["time_sec"] - 3)
                b64 = base64.b64encode(st.session_state.audio_cache).decode()
                audio_html = f'<audio autoplay style="width:100%; margin-bottom:10px;"><source src="data:audio/wav;base64,{b64}#t={current_time_sec}" type="audio/wav"></audio>'
                audio_placeholder.markdown(audio_html, unsafe_allow_html=True)
            
            df = pd.DataFrame(columns=["Time (s)"])
            for i in range(st.session_state.telemetry_frame):
                new_row = {"Time (s)": timeline[i]["time_sec"], **timeline[i]["probabilities"]}
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            
            if st.session_state.telemetry_frame > 0:
                chart_spot.plotly_chart(render_dynamic_line_chart(df), use_container_width=True)
                sync_fig = go.Figure(base_fig)
                sync_fig.add_vline(x=timeline[st.session_state.telemetry_frame-1]["time_sec"], line_width=4, line_dash="solid", line_color="#FF003C")
                waveform_placeholder.plotly_chart(sync_fig, use_container_width=True)
                
                current_step = timeline[st.session_state.telemetry_frame - 1]
                probs = current_step["probabilities"]
                top_fault = max(probs, key=probs.get)
                conf = probs[top_fault]
                
                param_str = " | ".join([f"<b>{k}</b>: {v:.1f}%" for k, v in probs.items()])
                status_spot.markdown(f"""
                <div style='background-color:rgba(0,229,255,0.05); padding:10px; border-radius:5px; border-left: 3px solid #00E5FF; margin-bottom: 10px;'>
                    {svg_icon('M21 12a9 9 0 11-18 0 9 9 0 0118 0z')} <span style='color:#A0B2C9;'>Top Detection:</span> <b style='color:#00E5FF'>{top_fault} ({conf:.1f}%)</b><br>
                    <div style='font-size:0.85rem; color:#A0B2C9; margin-top:5px;'>{param_str}</div>
                </div>
                """, unsafe_allow_html=True)
                
                if conf > 60 and top_fault not in ["HEALTHY", "NORMAL"]:
                    report_spot.error(f"CRITICAL VECTOR: {top_fault} detected. Confidence: {conf:.2f}%")
                else:
                    report_spot.success("SYSTEM STABLE: Normal acoustic signature.")
            else:
                init_df = pd.DataFrame({"Time (s)":[0], "HEALTHY":[0], "OVERLOAD":[0], "LOOSENESS":[0], "CORE_DAMAGE":[0], "DISCHARGE":[0]})
                chart_spot.plotly_chart(render_dynamic_line_chart(init_df), use_container_width=True)

            if st.session_state.is_playing:
                while st.session_state.telemetry_frame < total_frames:
                    loop_start_time = time.time()
                    
                    step = timeline[st.session_state.telemetry_frame]
                    t_now = step["time_sec"]
                    probs = step["probabilities"]
                    
                    new_row = {"Time (s)": t_now, **probs}
                    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                    chart_spot.plotly_chart(render_dynamic_line_chart(df), use_container_width=True)
                    
                    sync_fig = go.Figure(base_fig)
                    sync_fig.add_vline(x=t_now, line_width=4, line_dash="solid", line_color="#FF003C")
                    waveform_placeholder.plotly_chart(sync_fig, use_container_width=True)

                    top_fault = max(probs, key=probs.get)
                    conf = probs[top_fault]
                    
                    param_str = " | ".join([f"<b>{k}</b>: {v:.1f}%" for k, v in probs.items()])
                    status_spot.markdown(f"""
                    <div style='background-color:rgba(0,229,255,0.05); padding:10px; border-radius:5px; border-left: 3px solid #00E5FF; margin-bottom: 10px;'>
                        {svg_icon('M21 12a9 9 0 11-18 0 9 9 0 0118 0z')} <span style='color:#A0B2C9;'>Top Detection:</span> <b style='color:#00E5FF'>{top_fault} ({conf:.1f}%)</b><br>
                        <div style='font-size:0.85rem; color:#A0B2C9; margin-top:5px;'>{param_str}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if conf > 60 and top_fault not in ["HEALTHY", "NORMAL"]:
                        report_spot.error(f"CRITICAL VECTOR: {top_fault} detected. Confidence: {conf:.2f}%")
                    else:
                        report_spot.success("SYSTEM STABLE: Normal acoustic signature.")
                    
                    st.session_state.telemetry_frame += 1
                    
                    processing_time = time.time() - loop_start_time
                    time.sleep(max(0.1, 3.0 - processing_time))
                
                st.session_state.is_playing = False
                st.rerun()
        else:
            st.info("Awaiting Pre-computation...")