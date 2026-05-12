import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import librosa
import os
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Transformer Acoustic Twin", layout="wide")
st.title("⚡ Transformer: Autonomous Live Monitoring")
st.markdown("---")

# ==========================================
# 2. SIDEBAR
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2991/2991163.png", width=100)
st.sidebar.title("Command Center")
app_mode = st.sidebar.selectbox("Select View", ["City Grid Map", "Autonomous Live Monitor", "Manual Diagnostics"])

# ==========================================
# 3. AI ENGINE
# ==========================================
@st.cache_resource
def load_brain():
    model_path = "./Trained_AI_Brain" 
    extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path)
    return extractor, model

# Using the calibrated labels we found earlier
labels = ["Core Damage", "Partial Discharge", "Mechanical Looseness", "Overload", "Healthy"]

# ==========================================
# 4. VIEW: CITY GRID MAP
# ==========================================
if app_mode == "City Grid Map":
    st.subheader("📍 Kathmandu Metropolitan Substation Grid")
    m = folium.Map(location=[27.7000, 85.3200], zoom_start=13, tiles="CartoDB dark_matter")
    st_folium(m, width=1200, height=500)

# ==========================================
# 5. VIEW: AUTONOMOUS LIVE MONITOR
# ==========================================
elif app_mode == "Autonomous Live Monitor":
    st.subheader("🚀 Real-Time Diagnostic Stream")
    col1, col2 = st.columns([2, 1])
    
    pitch_file = "2_Min_Looseness_Degradation.wav"
    
    if os.path.exists(pitch_file):
        with col2:
            start_btn = st.button("▶️ Start Live Stream", use_container_width=True)
            stop_btn = st.button("⏹️ Stop Stream", use_container_width=True)
            status_box = st.empty()
            confidence_box = st.empty()
            chart_placeholder = st.empty()

        with col1:
            plot_placeholder = st.empty()
            audio_placeholder = st.empty()

        if start_btn:
            extractor, model = load_brain()
            # Loop through the audio file in 3-second chunks
            for second in range(0, 117, 2): # Advance 2 seconds each time for smoothness
                
                # 1. Load Audio Chunk
                y, sr = librosa.load(pitch_file, sr=16000, offset=second, duration=3.0)
                
                # 2. AI Inference
                inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    logits = model(**inputs).logits
                scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
                prediction = labels[np.argmax(scores)]
                conf = np.max(scores) * 100

                # 3. Dynamic UI Updates
                with plot_placeholder:
                    fig = px.line(y=y, title=f"Live Acoustic Signature (T + {second}s)", range_y=[-0.5, 0.5])
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)
                
                with status_box:
                    if prediction == "Healthy":
                        st.success(f"System: {prediction}")
                    else:
                        st.error(f"ALERT: {prediction}")

                with confidence_box:
                    st.metric("AI Confidence", f"{conf:.1f}%")

                with chart_placeholder:
                    chart_df = pd.DataFrame({"Prob": scores}, index=labels)
                    st.bar_chart(chart_df)

                # Small sleep to make it look "Real-Time"
                time.sleep(0.5) 
                
    else:
        st.error("Simulation file missing!")

# ==========================================
# 6. VIEW: MANUAL DIAGNOSTICS (Upload)
# ==========================================
elif app_mode == "Manual Diagnostics":
    st.subheader("📁 Static File Analysis")
    uploaded_file = st.file_uploader("Upload Transformer Recording", type=["wav"])
    if uploaded_file:
        extractor, model = load_brain()
        y, sr = librosa.load(uploaded_file, sr=16000)
        st.audio(uploaded_file)
        if st.button("Analyze Upload"):
            inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
            logits = model(**inputs).logits
            scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
            st.write(f"Result: **{labels[np.argmax(scores)]}**")
            st.bar_chart(pd.DataFrame({"Prob": scores}, index=labels))


'''import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import librosa
import os
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Transformer Acoustic Twin", layout="wide")
st.title("⚡ Transformer: Autonomous Live Monitoring")
st.markdown("---")

# ==========================================
# 2. SIDEBAR
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2991/2991163.png", width=100)
st.sidebar.title("Command Center")
app_mode = st.sidebar.selectbox("Select View", ["City Grid Map", "Autonomous Live Monitor", "Manual Diagnostics"])

# ==========================================
# 3. AI ENGINE
# ==========================================
@st.cache_resource
def load_brain():
    model_path = "./Trained_AI_Brain" 
    extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path)
    return extractor, model

# Using the calibrated labels we found earlier
labels = ["Core Damage", "Partial Discharge", "Mechanical Looseness", "Overload", "Healthy"]

# ==========================================
# 4. VIEW: CITY GRID MAP
# ==========================================
if app_mode == "City Grid Map":
    st.subheader("📍 Kathmandu Metropolitan Substation Grid")
    m = folium.Map(location=[27.7000, 85.3200], zoom_start=13, tiles="CartoDB dark_matter")
    st_folium(m, width=1200, height=500)

# ==========================================
# 5. VIEW: AUTONOMOUS LIVE MONITOR
# ==========================================
elif app_mode == "Autonomous Live Monitor":
    st.subheader("🚀 Real-Time Diagnostic Stream")
    col1, col2 = st.columns([2, 1])
    
    pitch_file = "2_Min_Looseness_Degradation.wav"
    
    if os.path.exists(pitch_file):
        with col2:
            start_btn = st.button("▶️ Start Live Stream", use_container_width=True)
            stop_btn = st.button("⏹️ Stop Stream", use_container_width=True)
            status_box = st.empty()
            confidence_box = st.empty()
            chart_placeholder = st.empty()

        with col1:
            plot_placeholder = st.empty()
            audio_placeholder = st.empty()

        if start_btn:
            extractor, model = load_brain()
            # Loop through the audio file in 3-second chunks
            for second in range(0, 117, 2): # Advance 2 seconds each time for smoothness
                
                # 1. Load Audio Chunk
                y, sr = librosa.load(pitch_file, sr=16000, offset=second, duration=3.0)
                
                # 2. AI Inference
                inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    logits = model(**inputs).logits
                scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
                prediction = labels[np.argmax(scores)]
                conf = np.max(scores) * 100

                # 3. Dynamic UI Updates
                with plot_placeholder:
                    fig = px.line(y=y, title=f"Live Acoustic Signature (T + {second}s)", range_y=[-0.5, 0.5])
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)
                
                with status_box:
                    if prediction == "Healthy":
                        st.success(f"System: {prediction}")
                    else:
                        st.error(f"ALERT: {prediction}")

                with confidence_box:
                    st.metric("AI Confidence", f"{conf:.1f}%")

                with chart_placeholder:
                    chart_df = pd.DataFrame({"Prob": scores}, index=labels)
                    st.bar_chart(chart_df)

                # Small sleep to make it look "Real-Time"
                time.sleep(0.5) 
                
    else:
        st.error("Simulation file missing!")

# ==========================================
# 6. VIEW: MANUAL DIAGNOSTICS (Upload)
# ==========================================
elif app_mode == "Manual Diagnostics":
    st.subheader("📁 Static File Analysis")
    uploaded_file = st.file_uploader("Upload Transformer Recording", type=["wav"])
    if uploaded_file:
        extractor, model = load_brain()
        y, sr = librosa.load(uploaded_file, sr=16000)
        st.audio(uploaded_file)
        if st.button("Analyze Upload"):
            inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
            logits = model(**inputs).logits
            scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
            st.write(f"Result: **{labels[np.argmax(scores)]}**")
            st.bar_chart(pd.DataFrame({"Prob": scores}, index=labels))'''









'''import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import librosa

# ==========================================
# 1. PAGE CONFIGURATION & THEME
# ==========================================
st.set_page_config(page_title="Transformer Acoustic Twin", layout="wide")

st.title("⚡ Electrical Transformer: Acoustic Digital Twin")
st.markdown("---")

# ==========================================
# 2. SIDEBAR NAVIGATION
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2991/2991163.png", width=100)
st.sidebar.title("Command Center")
app_mode = st.sidebar.selectbox("Select View", ["City Grid Map", "Live AI Diagnostics", "Physics Simulator"])

st.sidebar.success("AI Brain: Connected")
st.sidebar.info("System Status: Online")

# ==========================================
# 3. SHARED AI LOADING FUNCTION
# ==========================================
@st.cache_resource
def load_brain():
    # Make sure this folder name matches your AI folder in VS Code
    model_path = "./Trained_AI_Brain" 
    extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path)
    return extractor, model

#labels = ["Core Damage", "Healthy", "Partial Discharge", "Mechanical Looseness", "Overload"]
# Updated labels based on your AI's internal map
labels = ["Core Damage", "Partial Discharge", "Mechanical Looseness", "Overload", "Healthy"]
# ==========================================
# 4. VIEW: CITY GRID MAP (Mohit's Module)
# ==========================================
if app_mode == "City Grid Map":
    st.subheader("📍 Kathmandu Metropolitan Substation Grid")
    
    m = folium.Map(location=[27.7000, 85.3200], zoom_start=13, tiles="CartoDB dark_matter")

    substations = [
        {"name": "Teku Substation", "loc": [27.6938, 85.3031], "status": "Healthy"},
        {"name": "Balaju Substation", "loc": [27.7317, 85.3000], "status": "Warning"},
        {"name": "Baneshwor Substation", "loc": [27.6915, 85.3422], "status": "Healthy"},
    ]

    for sub in substations:
        color = "green" if sub["status"] == "Healthy" else "red"
        folium.CircleMarker(
            location=sub["loc"],
            radius=10,
            popup=f"{sub['name']}: {sub['status']}",
            color=color,
            fill=True,
        ).add_to(m)

    st_folium(m, width=1200, height=500)
    st.write("🟢 Green = Optimal | 🔴 Red = Fault Detected")

# ==========================================
# 5. VIEW: LIVE AI DIAGNOSTICS (Samrat's Module)
# ==========================================
elif app_mode == "Live AI Diagnostics":
    st.subheader("🤖 Artificial Intelligence Diagnostic Hub")
    
    extractor, model = load_brain()
    uploaded_file = st.file_uploader("Upload Transformer Acoustic Recording (.wav)", type=["wav"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("🔍 Run Deep Learning Analysis"):
            with st.spinner("AI is analyzing acoustic harmonics..."):
                y, sr = librosa.load(uploaded_file, sr=16000)
                inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
                
                with torch.no_grad():
                    logits = model(**inputs).logits
                
                scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
                prediction = labels[np.argmax(scores)]
                confidence = np.max(scores) * 100

                if prediction == "Healthy":
                    st.success(f"Diagnosis: {prediction} ({confidence:.2f}%)")
                else:
                    st.error(f"DANGER DETECTED: {prediction} ({confidence:.2f}%)")

                df_results = pd.DataFrame({"Fault Type": labels, "Probability": scores})
                fig = px.bar(df_results, x="Fault Type", y="Probability", color="Probability", 
                             color_continuous_scale="Reds", title="AI Confidence Distribution")
                st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 6. VIEW: PHYSICS SIMULATOR (The "Time Machine")
# ==========================================
elif app_mode == "Physics Simulator":
    st.subheader("🛠️ Digital Twin: Time-Lapse Stress Test")
    st.write("Simulate transformer degradation over a 2-month period.")

    timeline = st.slider("Select Timeline (Simulation Months)", 0.0, 2.0, 0.0, step=0.1)
    start_sec = int(timeline * 60)
    
    # We use a raw string for the path to avoid Windows errors
    pitch_file = "2_Min_Looseness_Degradation.wav"
    
    try:
        # Load 3-second window
        y, sr = librosa.load(pitch_file, sr=16000, offset=start_sec, duration=3.0)
        
        # UI Elements
        st.audio(y, sample_rate=sr)
        fig_wave = px.line(y=y, title=f"Acoustic Signature at Month {timeline}")
        st.plotly_chart(fig_wave, use_container_width=True)

        if st.button("🚀 Run Predictive Diagnostics"):
            extractor, model = load_brain()
            
            inputs = extractor(y, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inputs).logits
            
            scores = torch.nn.functional.softmax(logits, dim=-1).numpy()[0]
            prediction = labels[np.argmax(scores)]
            confidence = np.max(scores) * 100
            
            # This will show us if the AI is actually thinking!
            st.write(f"**AI Confidence:** {confidence:.2f}%")
            
            if prediction == "Healthy" and confidence > 60:
                st.success(f"STATUS: Operational - Monthly Wear within limits.")
            elif prediction == "Healthy" and confidence <= 60:
                st.warning("Status: Uncertain. Background noise detected.")
            else:
                st.warning(f"PREDICTIVE ALERT: Early signs of {prediction} detected!")
                st.error("Action: Predictive Maintenance Recommended.")

            # Show a small chart of ALL possibilities so we see if 'Healthy' is 2nd place
            chart_data = pd.DataFrame({"Fault": labels, "Prob": scores})
            st.bar_chart(chart_data, x="Fault", y="Prob")
                
    except Exception as e:
        st.error("Error: Could not find the simulation file '2_Min_Looseness_Degradation.wav'. Please check your folder.")'''