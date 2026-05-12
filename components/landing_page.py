"""
Module: landing_page.py
Description: The main system hub utilizing inline SVGs for premium iconography.
"""

import streamlit as st

def svg_header(title: str, path_d: str, color: str = "#8FABD4") -> None:
    """Helper function to render a crisp SVG icon alongside a header."""
    html = f"""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="{path_d}"></path>
        </svg>
        <h3 style='color: {color}; margin: 0; padding: 0;'>{title}</h3>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

def render() -> None:
    st.write("") 
    st.write("") 
    
    st.markdown("<h1 style='text-align: center; font-size: 3.5rem; margin-bottom: 0px;'>ACOUSTIC DIGITAL TWIN</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align: center; color: #8FABD4; margin-top: 5px; font-weight: 500;'>AI-POWERED PREDICTIVE DIAGNOSTICS</h4>", unsafe_allow_html=True)
    st.write("---")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        # SVG Path for a Folder/File Analysis icon
        svg_header("OFFLINE ANALYSIS", "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z")
        st.write("Inject high-fidelity static `.wav` signatures for offline spectral feature extraction and deep neural network batch processing.")
        st.write("")
        if st.button("INITIALIZE MODULE 01", use_container_width=True):
            st.session_state.current_page = "offline_workspace"
            st.rerun()

    with col2:
        # SVG Path for a Radio/Live Stream icon
        svg_header("LIVE EDGE STREAM", "M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6", color="#B6DBF8")
        st.write("Deploy real-time acoustic sensors. Streams continuous IoT audio buffers directly into the predictive inference engine.")
        st.write("")
        if st.button("ENGAGE LIVE STREAM", use_container_width=True):
            st.session_state.current_page = "live_workspace"
            st.rerun()

    with col3:
        # SVG Path for a Map/Grid icon
        svg_header("GRID TOPOLOGY", "M3 6l9-4 9 4v12l-9 4-9-4zM12 2v20M3 6l9 4 9-4")
        st.write("Access geospatial overlay of infrastructure. Monitor localized transformer clusters and macro-grid health.")
        st.write("")
        if st.button("ACCESS COMMAND MAP", use_container_width=True):
            st.session_state.current_page = "map_view"
            st.rerun()
if __name__ == "__main__":
    render()
    