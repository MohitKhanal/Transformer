"""
Module: appeal.py
Architecture: Master Application Switchboard
Description: Handles page configuration, global CSS injection, and 
             state-based routing across all platform modules.
"""

import streamlit as st

# Import our custom UI components
from components import landing_page
from components import workspace_split
from components import live_stream  # [NEW] Importing the Edge Sensor Interface

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
# We set layout to 'wide' to utilize the full monitor width for our dashboards.
st.set_page_config(
    page_title="Acoustic Digital Twin",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. INJECT ENTERPRISE CSS
# ==========================================
def load_css() -> None:
    """Reads the style.css file and injects it into the Streamlit app DOM."""
    try:
        with open("assets/style.css", "r") as f:
            css = f"<style>{f.read()}</style>"
            st.markdown(css, unsafe_allow_html=True)
    except FileNotFoundError:
        st.error("[ SYSTEM ERROR ] style.css not found in the assets directory.")

# Execute CSS injection immediately
load_css()

# ==========================================
# 3. STATE MANAGER (The App's Memory)
# ==========================================
# If the app just initialized, set the default route to the landing hub
if 'current_page' not in st.session_state:
    st.session_state.current_page = "landing_hub"

# ==========================================
# 4. THE ROUTER (Traffic Controller)
# ==========================================
# Route 00: Main System Hub
if st.session_state.current_page == "landing_hub":
    landing_page.render()

# Route 01: Offline Analysis Workspace
elif st.session_state.current_page == "offline_workspace":
    workspace_split.render()

# Route 02: Live Edge Monitor (Hardware Integration Complete)
elif st.session_state.current_page == "live_workspace":
    live_stream.render()

# Route 03: Geospatial Map (Placeholder for Module 03)
elif st.session_state.current_page == "map_view":
    st.markdown("<h2 style='color: #8FABD4;'>[ MOD 03 ] GRID TOPOLOGY MAP</h2>", unsafe_allow_html=True)
    st.write("Folium map integration pending.")
    if st.button("<< SYSTEM HUB"):
        st.session_state.current_page = "landing_hub"
        st.rerun()