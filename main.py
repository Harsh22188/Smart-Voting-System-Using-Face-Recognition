import os
import sys
import html
import hashlib
import pickle
import numpy as np
import pandas as pd
import time
import shutil
from datetime import datetime


# Check if we are running inside the Streamlit runtime
def is_running_in_streamlit():
    try:
        from streamlit import runtime
        return runtime.exists()
    except ImportError:
        return False

# Bootstrapper: If not in Streamlit, run streamlit CLI programmatically
if not is_running_in_streamlit():
    import subprocess
    script_path = os.path.abspath(__file__)
    try:
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", script_path]
        sys.exit(stcli.main())
    except Exception:
        subprocess.run(["streamlit", "run", script_path])
        sys.exit(0)

# ----------------- STREAMLIT APP CODE STARTS HERE -----------------
import streamlit as st

# Add local path to import backend functions
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Core backend functions
from database import (
    setup_database, get_all_voters, delete_voter, get_vote_counts,
    reset_all_votes, check_login, has_voted, CSV_PATH,
    cast_vote, register_voter, find_voter_case_insensitive,
    find_voter_by_biometric_hash, log_audit_event, get_audit_logs
)
from biometrics import (
    DATA_DIR, DATASET_DIR, NAMES_PATH, FACES_PATH,
    preprocess_face, compute_biometric_hash, check_frame_quality,
    check_liveness_motion, load_biometric_index, identify_face,
    verify_batch_not_duplicate
)
from train_model import train_and_optimize
from export_data import export_all

# Initialize database
setup_database()

# Set up page configurations
st.set_page_config(
    page_title="Smart Election System",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

/* Apply font to all elements */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Outfit', sans-serif !important;
}

/* Page background */
.stApp {
    background-color: #f8fafc !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] * {
    color: #475569 !important;
}

/* Custom card wrapper */
.custom-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -1px rgba(0, 0, 0, 0.01);
    border: 1px solid #e2e8f0;
    margin-bottom: 20px;
}

/* Title and Subtitle */
.main-title {
    font-size: 2.8rem;
    font-weight: 700;
    color: #0f172a;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.1rem;
    margin-top: -10px;
}

.sub-title {
    font-size: 1.15rem;
    color: #64748b;
    margin-bottom: 2.5rem;
    font-weight: 400;
}

/* Metric card specific styling */
.metric-card-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #ffffff;
    border-radius: 16px;
    padding: 24px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -1px rgba(0, 0, 0, 0.01);
    margin-bottom: 20px;
    height: 110px;
}
.metric-text-group {
    display: flex;
    flex-direction: column;
}
.metric-val {
    font-size: 2.2rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.1;
}
.metric-lbl {
    font-size: 0.8rem;
    color: #64748b;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-top: 4px;
}
.metric-icon-box {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 12px;
    background-color: #f1f5f9;
    color: #2563eb;
}

/* System overview styling */
.info-list-item {
    display: flex;
    gap: 16px;
    margin-top: 20px;
    align-items: flex-start;
}
.info-list-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    min-width: 44px;
    height: 44px;
    border-radius: 10px;
    background-color: #eff6ff;
    color: #2563eb;
}
.info-list-content h5 {
    margin: 0 0 4px 0;
    font-size: 1rem;
    font-weight: 600;
    color: #0f172a;
}
.info-list-content p {
    margin: 0;
    font-size: 0.85rem;
    color: #64748b;
    line-height: 1.4;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] button {
    text-align: left !important;
    justify-content: flex-start !important;
    border: none !important;
    padding: 10px 16px !important;
    border-radius: 12px !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    margin-bottom: 6px !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
    background-color: #2563eb !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] button:hover {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] button * {
    color: #ffffff !important;
}

/* Main content button styling override */
div.stButton > button {
    background-color: #2563eb !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    border: none !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease-in-out !important;
}
div.stButton > button:hover {
    background-color: #1d4ed8 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2) !important;
}

/* Remove default sidebar divider/decorations */
div[data-testid="stSidebarCollapseButton"] {
    color: #64748b !important;
}

/* ECI Logo Card Container */
.eci-logo-card {
    background-color: #ffffff;
    border-radius: 16px;
    padding: 20px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02);
    text-align: center;
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)

# Helper function to execute local GUI blocks in the main thread of a subprocess
def run_in_subprocess(cmd_content):
    import subprocess
    import sys
    
    cmd = f"""
import sys
import os
sys.path.append({repr(os.path.dirname(os.path.abspath(__file__)))})
""" + cmd_content

    process = subprocess.run(
        [sys.executable, "-c", cmd],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    
    res_code = None
    for line in process.stdout.splitlines():
        if line.startswith("RESULT_CODE:"):
            res_code = line.split(":", 1)[1].strip()
            
    if process.stderr:
        print("Subprocess stderr:", process.stderr)
        
    return res_code

# Helper function to delete facial data from pickles
def delete_facial_data(voter_id):
    # Also delete captured images directory for this voter
    voter_img_dir = os.path.join(DATASET_DIR, str(voter_id))
    if os.path.exists(voter_img_dir):
        try:
            shutil.rmtree(voter_img_dir)
            print(f"Deleted captured images directory for {voter_id}")
        except Exception as e:
            print(f"Error deleting captured images directory: {e}")

    if not os.path.exists(NAMES_PATH) or not os.path.exists(FACES_PATH):
        return

    try:
        with open(NAMES_PATH, 'rb') as f:
            names = pickle.load(f)
        with open(FACES_PATH, 'rb') as f:
            faces = pickle.load(f)

        names = np.array(names)
        # Find indices that do not match the voter_id
        keep_indices = (names != str(voter_id))

        new_names = names[keep_indices].tolist()
        new_faces = faces[keep_indices]

        with open(NAMES_PATH, 'wb') as f:
            pickle.dump(new_names, f)
        with open(FACES_PATH, 'wb') as f:
            pickle.dump(new_faces, f)

        print(f"Removed facial data for {voter_id}")
        train_and_optimize()
    except Exception as e:
        print(f"Error deleting facial data: {e}")


# Speech synthesis helper using Windows SAPI
def speak(text_to_speak):
    try:
        from win32com.client import Dispatch
        speak_obj = Dispatch("SAPI.SpVoice")
        speak_obj.Speak(text_to_speak)
    except Exception as e:
        print("Speech synthesis error:", e)

# Initialize page navigation state if not present
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

# Sidebar Navigation
dir_path = os.path.dirname(os.path.abspath(__file__))
logo_path = os.path.join(dir_path, "eci_logo_tricolor.png")
if not os.path.exists(logo_path):
    logo_path = os.path.join(dir_path, "eci_logo.png")
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, use_container_width=True)
    st.sidebar.markdown("<h3 style='text-align: center; color: #0f172a; margin-top: 10px; margin-bottom: 20px; font-weight: 700; font-size: 1.25rem;'>Smart Voting System</h3>", unsafe_allow_html=True)

st.sidebar.markdown("<p style='color: #64748b; font-weight: 600; font-size: 0.8rem; margin-top: 10px; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.5px;'>Navigation</p>", unsafe_allow_html=True)

# Navigation items
nav_items = {
    "Dashboard": "🏠 Dashboard",
    "Prediction Page": "🗳️ Cast Votes",
    "Reports Page": "📄 Reports Page",
    "Admin/Settings Page": "⚙️ Admin/Settings Page"
}

for page_key, page_label in nav_items.items():
    is_active = (st.session_state.page == page_key)
    if st.sidebar.button(
        page_label, 
        key=f"nav_btn_{page_key}", 
        use_container_width=True,
        type="primary" if is_active else "secondary"
    ):
        if page_key != "Prediction Page":
            st.session_state.vote_step = "login"
            st.session_state.reg_step = "input"
            st.session_state.pop("biometric_verified_for", None)
        st.session_state.page = page_key
        st.rerun()

page = st.session_state.page

# ----------------- PAGE 1: DASHBOARD -----------------
if page == "Dashboard":
    # Load seal image as base64 for inline display
    import base64
    seal_path = os.path.join(dir_path, "eci_seal.png")
    if os.path.exists(seal_path):
        with open(seal_path, "rb") as f:
            seal_base64 = base64.b64encode(f.read()).decode("utf-8")
        logo_html = f'<img src="data:image/png;base64,{seal_base64}" style="width: 84px; height: 84px; object-fit: contain; flex-shrink: 0;">'
    else:
        logo_html = ""

    st.markdown(f"""
    <div style="display: flex; justify-content: center; align-items: center; gap: 20px; margin-top: -10px; margin-bottom: 1.5rem;">
        {logo_html}
        <div style="display: flex; flex-direction: column; text-align: left;">
            <div class="main-title" style="margin: 0; line-height: 1.15;">Smart Voting System</div>
            <div class="sub-title" style="margin: 4px 0 0 0;">Secure, Transparent, and Accessible Voting powered by AI Biometrics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    
    # Fetch data
    voters = get_all_voters()
    votes_dict = get_vote_counts()
    
    total_registered = len(voters)
    total_voted = sum(votes_dict.values())
    turnout = (total_voted / total_registered * 100) if total_registered > 0 else 0.0
    
    # Metrics display
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card-container">
            <div class="metric-text-group">
                <div class="metric-val">{total_registered}</div>
                <div class="metric-lbl">Registered Voters</div>
            </div>
            <div class="metric-icon-box">
                <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 18a4 4 0 0 0-8 0"/><circle cx="12" cy="10" r="4"/><path d="M18 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2z"/></svg>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card-container">
            <div class="metric-text-group">
                <div class="metric-val">{total_voted}</div>
                <div class="metric-lbl">Total Votes Cast</div>
            </div>
            <div class="metric-icon-box">
                <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card-container">
            <div class="metric-text-group">
                <div class="metric-val">{turnout:.2f}%</div>
                <div class="metric-lbl">Voter Turnout Rate</div>
            </div>
            <div class="metric-icon-box">
                <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
    
    # Grid for Chart and Info
    chart_col, info_col = st.columns([3, 2])
    
    with chart_col:
        # Pre-populate vote dictionary with zeros for candidates
        all_parties = ["BJP", "CONGRESS", "AAP", "NOTA"]
        plot_votes = {p: 0 for p in all_parties}
        for p, v in votes_dict.items():
            plot_votes[p] = v
            
        import plotly.graph_objects as go
        
        st.markdown('<div class="custom-card" style="padding: 24px;">', unsafe_allow_html=True)
        
        header_col1, header_col2 = st.columns([3, 1])
        with header_col1:
            st.markdown("<h3 style='margin: 0; font-size: 1.4rem; color: #0f172a;'>📊 Real-time Election Results</h3>", unsafe_allow_html=True)
        with header_col2:
            st.selectbox("Election Year Selection", ["Election Year 2026", "Election Year 2024"], label_visibility="collapsed")
        
        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
        
        col_bar, col_donut = st.columns([3, 2])
        
        with col_bar:
            parties = list(plot_votes.keys())
            votes = list(plot_votes.values())
            
            color_map = {
                "BJP": "#ff9933",
                "CONGRESS": "#19afec",
                "AAP": "#00b300",
                "NOTA": "#94a3b8"
            }
            colors = [color_map.get(p, "#2563eb") for p in parties]
            
            fig_bar = go.Figure(data=[
                go.Bar(
                    x=parties,
                    y=votes,
                    text=votes,
                    textposition='auto',
                    hoverinfo='x+y',
                    marker=dict(color=colors, line=dict(width=0), cornerradius=8)
                )
            ])
            
            fig_bar.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(
                    gridcolor='#e2e8f0',
                    zeroline=False,
                    showgrid=True
                ),
                xaxis=dict(
                    zeroline=False,
                    showgrid=False
                ),
                font=dict(
                    family="Outfit, sans-serif",
                    size=12,
                    color="#64748b"
                )
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
            
        with col_donut:
            has_votes = sum(votes) > 0
            pie_values = votes if has_votes else [1, 1, 1, 1]
            pie_labels = parties
            
            fig_donut = go.Figure(data=[
                go.Pie(
                    labels=pie_labels,
                    values=pie_values,
                    hole=.6,
                    marker=dict(colors=colors),
                    hoverinfo='label+percent' if has_votes else 'label',
                    textinfo='percent' if has_votes else 'none',
                    textposition='inside',
                    showlegend=True
                )
            ])
            
            fig_donut.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                paper_bgcolor='rgba(0,0,0,0)',
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.25,
                    xanchor="center",
                    x=0.5
                ),
                font=dict(
                    family="Outfit, sans-serif",
                    size=11,
                    color="#64748b"
                )
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})
            
        st.markdown('</div>', unsafe_allow_html=True)
            
    with info_col:
        st.markdown('<div class="custom-card" style="height: 100%;">', unsafe_allow_html=True)
        st.markdown("<h3 style='margin: 0; font-size: 1.4rem; color: #0f172a;'>🔍 System Overview</h3>", unsafe_allow_html=True)
        
        # Facial Recognition
        st.markdown("""
        <div class="info-list-item">
            <div class="info-list-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/><path d="m19 12-1.5-1.5"/></svg>
            </div>
            <div class="info-list-content">
                <h5>Facial Recognition</h5>
                <p>Facial recognition is used to securely verify the voter's identity in real-time, preventing duplicate voting or impersonation.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Secure Voting
        st.markdown("""
        <div class="info-list-item">
            <div class="info-list-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
            </div>
            <div class="info-list-content">
                <h5>Secure Voting</h5>
                <p>Every vote is securely logged in the SQLite ledger and mirrored in a redundant local CSV file to ensure complete data integrity.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div style="margin-top: 24px; border-top: 1px solid #e2e8f0; padding-top: 16px;"></div>', unsafe_allow_html=True)
        st.markdown("💡 **Redundant Backups**: Every vote is recorded in a local SQLite database and also appended to a CSV file for physical redundancy.")
        st.markdown('</div>', unsafe_allow_html=True)

# ----------------- PAGE 2: PREDICTION PAGE -----------------
elif page == "Prediction Page":
    st.markdown('<div class="main-title">Biometric Prediction & Enrollment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Verify voter identity or enroll new biometric face profiles</div>', unsafe_allow_html=True)
    
    # Initialize session states
    if "vote_step" not in st.session_state:
        st.session_state.vote_step = "login"
    if "reg_step" not in st.session_state:
        st.session_state.reg_step = "input"
        
    # Check if we should show tabs (only when both flows are in idle states)
    show_tabs = (st.session_state.vote_step == "login" and st.session_state.reg_step == "input")
    
    if show_tabs:
        tab1, tab2 = st.tabs(["🗳️ Cast Your Vote", "📸 Register New Voter"])
        
        with tab1:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Voter Authentication & Voting")
            st.write("Please enter your registered credentials to launch biometric verification.")
            
            with st.form("vote_login_form"):
                voter_id = st.text_input("Voter ID", placeholder="Enter unique Voter ID")
                name = st.text_input("Full Name", placeholder="Enter your full name")
                submit_btn = st.form_submit_button("Start Biometric Authentication")
            st.markdown('</div>', unsafe_allow_html=True)
                
            if submit_btn:
                voter_id = voter_id.strip()
                name = name.strip()
                
                if not voter_id or not name:
                    st.warning("Please fill in both fields.")
                else:
                    if check_login(voter_id, name):
                        if has_voted(voter_id):
                            log_audit_event("DUPLICATE_VOTE_BLOCKED", voter_id, "Blocked at login: voter has already voted")
                            st.error("Access Denied: You have already cast your vote!")
                        else:
                            st.session_state.vote_voter_id = voter_id
                            st.session_state.vote_voter_name = name
                            st.session_state.pop("biometric_verified_for", None)
                            st.session_state.vote_step = "verifying"
                            st.rerun()
                    else:
                        log_audit_event("AUTH_FAILED", voter_id, "Invalid Voter ID or Name at voting login")
                        st.error("Invalid Voter ID or Name!")
                        
        with tab2:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("### Face Profile Enrollment")
            st.write("Enter the registration details below. Click register to open the camera and capture facial structures (35 samples).")
            
            with st.form("registration_form"):
                reg_voter_id = st.text_input("New Voter ID", placeholder="Create unique Voter ID")
                reg_name = st.text_input("Full Name", placeholder="Enter voter's full name")
                reg_submit = st.form_submit_button("Initialize Camera Capture")
            st.markdown('</div>', unsafe_allow_html=True)
                
            if reg_submit:
                reg_voter_id = reg_voter_id.strip()
                reg_name = reg_name.strip()
                
                if not reg_voter_id or not reg_name:
                    st.warning("Please fill in both Voter ID and Name.")
                else:
                    existing_voter = find_voter_case_insensitive(reg_voter_id)
                    if existing_voter:
                        log_audit_event("DUPLICATE_REG_BLOCKED", reg_voter_id, f"Blocked re-registration for existing ID {existing_voter[0]}")
                        st.error(f"Registration Blocked: Voter ID '{existing_voter[0]}' is already registered in the system.")
                    else:
                        st.session_state.reg_voter_id = reg_voter_id
                        st.session_state.reg_name = reg_name
                        st.session_state.reg_step = "capturing"
                        st.rerun()

    else:
        # HIDE TABS - Render direct flow states
        if st.session_state.vote_step != "login":
            
            # --- VERIFYING STEP ---
            if st.session_state.vote_step == "verifying":
                import cv2
                import cv2.data
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                st.markdown("### 📸 Biometric Face Verification")
                st.write("Please look at the camera for verification. Keep your face inside the bounding box.")
                
                voter_id = st.session_state.vote_voter_id
                
                # Streamlit placeholder for live video
                st_frame = st.empty()
                status_container = st.empty()
                
                # Button to go back
                if st.button("⬅️ Cancel Authentication"):
                    st.session_state.vote_step = "login"
                    st.session_state.pop("biometric_verified_for", None)
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

                # Load dual LBPH + cosine biometric index
                all_db_ids = [v[0] for v in get_all_voters()]
                biometric_index = load_biometric_index(all_db_ids)
                has_profile = (
                    voter_id in biometric_index.get("centroids", {})
                    or voter_id in biometric_index.get("id_map", {}).values()
                )

                if (biometric_index.get("recognizer") is None and not biometric_index.get("centroids")) or not has_profile:
                    status_container.error("Biometric model or profile not found for this Voter ID! Please register your face profile first.")
                    st.session_state.vote_step = "login"
                    st.session_state.pop("biometric_verified_for", None)
                    st.button("Click to go back")
                else:
                    # Setup video capture
                    video = cv2.VideoCapture(0)
                    facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

                    match_found = False
                    result_status = None
                    window_size = 20
                    matches = []
                    verified_frames = []
                    recognized_counts = {}
                    start_time = time.time()
                    timeout_seconds = 45

                    try:
                        while True:
                            if time.time() - start_time > timeout_seconds:
                                result_status = "timeout"
                                break

                            ret, frame = video.read()
                            if not ret:
                                status_container.error("Error: Failed to read from webcam.")
                                break

                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            faces = facedetect.detectMultiScale(gray, 1.3, 5)

                            for (x, y, w, h) in faces:
                                crop_img = gray[y:y+h, x:x+w]
                                quality_ok, quality_msg = check_frame_quality(crop_img)
                                if not quality_ok:
                                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                                    cv2.putText(frame, quality_msg[:32], (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1)
                                    continue

                                resized_img_100 = preprocess_face(crop_img)
                                res = identify_face(resized_img_100, biometric_index, claimed_voter_id=voter_id)

                                other_id = res["duplicate_match_id"]
                                if other_id is not None and other_id != voter_id:
                                    recognized_counts[other_id] = recognized_counts.get(other_id, 0) + 1
                                    if recognized_counts[other_id] >= 6:
                                        if has_voted(other_id):
                                            log_audit_event("DUPLICATE_VOTE_BLOCKED", voter_id, f"Live face matched already-voted voter {other_id}")
                                            speak("Alert: Duplicate voting attempt detected.")
                                            result_status = "duplicate"
                                            break
                                        else:
                                            log_audit_event("IMPERSONATION_BLOCKED", voter_id, f"Live face matched registered voter {other_id}")
                                            speak("Alert: Impersonation attempt detected.")
                                            result_status = "impersonation"
                                            break

                                display_id = voter_id if res["verified_match"] else (other_id if other_id else res["lbph_id"])
                                color = (0, 255, 0) if res["verified_match"] else (0, 0, 255)
                                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                                cv2.putText(frame, f"ID: {display_id}", (x, max(25, y-15)), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 1)
                                cv2.putText(frame, f"Conf: {int(res['lbph_conf'])} | Sim: {res['claimed_cos_score']:.2f}", (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                                if res["verified_match"]:
                                    matches.append(1)
                                    verified_frames.append(resized_img_100)
                                    if len(verified_frames) > window_size:
                                        verified_frames.pop(0)
                                else:
                                    matches.append(0)

                                if len(matches) > window_size:
                                    matches.pop(0)

                            if result_status is not None:
                                break

                            if len(matches) == window_size and sum(matches) >= 12:
                                liveness_ok, avg_diff = check_liveness_motion(verified_frames)
                                if not liveness_ok:
                                    log_audit_event("LIVENESS_FAILED", voter_id, f"Static photo/frozen frame detected during verification (diff={avg_diff:.2f})")
                                    speak("Alert: Liveness check failed. Please use live face.")
                                    result_status = "spoof"
                                    break
                                match_found = True
                                break

                            # Display the frame inline
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            st_frame.image(frame_rgb, channels="RGB", use_container_width=True)
                            time.sleep(0.01)
                    finally:
                        video.release()
                        st_frame.empty()

                    if result_status == "duplicate":
                        st.error("Security Alert: Duplicate voting attempt detected! This face has already cast a vote.")
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.button("Click to return")
                    elif result_status == "impersonation":
                        st.error("Security Alert: Impersonation attempt detected! Your face does not match this Voter ID.")
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.button("Click to return")
                    elif result_status == "spoof":
                        st.error("Security Alert: Liveness check failed! Static photo or frozen video is not allowed.")
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.button("Click to return")
                    elif result_status == "timeout":
                        st.error("Verification timed out. Please ensure proper lighting and try again.")
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.button("Click to return")
                    elif match_found:
                        st.session_state.biometric_verified_for = voter_id
                        st.success("Face verified successfully! Loading voting booth...")
                        st.session_state.vote_step = "voting"
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("Biometric verification failed or was cancelled.")
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.button("Click to return")
                        
            # --- VOTING STEP (WITH IMPROVED CAMERA RETRY LOOP & CHECKBOX HEADER) ---
            elif st.session_state.vote_step == "voting":
                active_voter_id = st.session_state.get("vote_voter_id", "")
                if (
                    not active_voter_id
                    or st.session_state.get("biometric_verified_for") != active_voter_id
                    or has_voted(active_voter_id)
                ):
                    log_audit_event("UNAUTHORIZED_VOTE_STEP", active_voter_id, "Blocked voting booth access without valid biometric verification or after voting")
                    st.error("Security Alert: Unauthorized or duplicate voting session blocked.")
                    st.session_state.vote_step = "login"
                    st.session_state.pop("biometric_verified_for", None)
                    st.button("Click to return")
                    st.stop()
                import cv2
                
                # Inject CSS for custom elements in the premium voting interface
                st.markdown("""
                <style>
                /* Header Styling */
                .voting-header {
                    text-align: center;
                    margin-bottom: 2rem;
                    margin-top: -10px;
                }
                .voting-title {
                    font-size: 2.4rem !important;
                    font-weight: 800 !important;
                    color: #1e3a8a !important; /* Premium Dark Blue */
                    letter-spacing: 0.5px !important;
                    margin-bottom: 6px !important;
                }
                .voting-subtitle {
                    font-size: 1.1rem !important;
                    font-weight: 600 !important;
                    color: #475569 !important;
                }
                .sub-secure { color: #f97316 !important; }      /* Orange */
                .sub-transparent { color: #3b82f6 !important; } /* Blue */
                .sub-reliable { color: #22c55e !important; }    /* Green */
    
                /* Webcam Container styling */
                div[data-testid="stVerticalBlockBorderWrapper"]:has(.webcam-container) {
                    border: 2px solid #cbd5e1 !important;
                    border-radius: 16px !important;
                    overflow: hidden !important;
                    background-color: #f8fafc !important;
                    padding: 12px !important;
                    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
                }
    
                /* Candidate Card Wrapper */
                div[data-testid="stVerticalBlockBorderWrapper"]:has(.candidate-card-mark) {
                    background-color: #ffffff !important;
                    border: 1px solid #e2e8f0 !important;
                    border-radius: 12px !important;
                    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -1px rgba(0, 0, 0, 0.01) !important;
                    padding: 12px 16px !important;
                    margin-bottom: 12px !important;
                }
    
                /* Number Badge */
                .num-badge {
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    width: 38px;
                    height: 38px;
                    border-radius: 8px;
                    font-weight: 700;
                    color: white;
                    font-size: 1.15rem;
                    margin-top: 2px;
                }
                .num-1 { background-color: #f97316 !important; } /* BJP: Orange */
                .num-2 { background-color: #22c55e !important; } /* CONGRESS: Green */
                .num-3 { background-color: #3b82f6 !important; } /* AAP: Blue */
                .num-4 { background-color: #ec4899 !important; } /* NOTA: Pink/Red */
    
                /* Color Circle */
                .color-circle {
                    width: 24px;
                    height: 24px;
                    border-radius: 50%;
                    margin-top: 9px;
                    margin-left: auto;
                    margin-right: auto;
                    box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
                }
                .circle-1 { background-color: #f97316 !important; }
                .circle-2 { background-color: #3b82f6 !important; }
                .circle-3 { background-color: #22c55e !important; }
                .circle-4 { background-color: #cbd5e1 !important; }
    
                /* Candidate Text */
                .candidate-text {
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    height: 100%;
                    padding-left: 8px;
                }
                .press-to-vote {
                    font-size: 0.75rem !important;
                    color: #94a3b8 !important;
                    text-transform: uppercase !important;
                    font-weight: 600 !important;
                    letter-spacing: 0.5px !important;
                    margin-bottom: 2px !important;
                }
                .party-name {
                    font-size: 1.25rem !important;
                    font-weight: 700 !important;
                    color: #1e293b !important;
                }
    
                /* Custom Vote Button Container */
                div[data-testid="stVerticalBlockBorderWrapper"]:has(.vote-btn-container) button {
                    background-color: #2563eb !important;
                    color: white !important;
                    font-weight: 700 !important;
                    border-radius: 8px !important;
                    padding: 6px 12px !important;
                    font-size: 1.05rem !important;
                    line-height: 1.2 !important;
                    height: auto !important;
                    min-height: 52px !important;
                    white-space: pre-line !important;
                    border: none !important;
                    width: 100% !important;
                    box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.15) !important;
                    transition: all 0.2s ease-in-out !important;
                }
                div[data-testid="stVerticalBlockBorderWrapper"]:has(.vote-btn-container) button:hover {
                    background-color: #1d4ed8 !important;
                    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.3) !important;
                    transform: translateY(-1px) !important;
                }
                div[data-testid="stVerticalBlockBorderWrapper"]:has(.vote-btn-container) button:active {
                    transform: translateY(1px) !important;
                }
    
                /* Security banner */
                .security-banner {
                    display: flex;
                    align-items: center;
                    gap: 16px;
                    background-color: #f0fdf4;
                    border: 1px solid #bbf7d0;
                    padding: 14px 18px;
                    border-radius: 12px;
                    margin-top: 18px;
                }
                .security-icon {
                    font-size: 1.6rem;
                    color: #16a34a;
                    display: flex;
                    align-items: center;
                }
                .security-text-group {
                    display: flex;
                    flex-direction: column;
                }
                .security-title {
                    font-size: 0.95rem !important;
                    font-weight: 700 !important;
                    color: #15803d !important;
                    margin-bottom: 2px !important;
                }
                .security-desc {
                    font-size: 0.8rem !important;
                    color: #16a34a !important;
                    margin: 0 !important;
                }
                </style>
                """, unsafe_allow_html=True)
                
                # Load seal image as base64 for inline display
                import base64
                seal_path = os.path.join(dir_path, "eci_seal.png")
                if os.path.exists(seal_path):
                    with open(seal_path, "rb") as f:
                        seal_base64 = base64.b64encode(f.read()).decode("utf-8")
                    logo_html = f'<img src="data:image/png;base64,{seal_base64}" style="width: 44px; height: 44px; object-fit: contain;">'
                else:
                    logo_html = """
                    <div style="background-color: #eff6ff; border: 2px solid #2563eb; border-radius: 8px; width: 38px; height: 38px; display: flex; align-items: center; justify-content: center;">
                        <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
                    </div>
                    """

                # Header title section matching image (with flex logo box)
                st.markdown(f"""
                <div class="voting-header" style="display: flex; flex-direction: column; align-items: center;">
                    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 6px;">
                        {logo_html}
                        <div class="voting-title" style="margin: 0;">SMART VOTING SYSTEM</div>
                    </div>
                    <div class="voting-subtitle">
                        <span class="sub-secure">Secure</span> • 
                        <span class="sub-transparent">Transparent</span> • 
                        <span class="sub-reliable">Reliable</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Define candidates list data
                candidates_data = [
                    {"idx": 1, "name": "BJP"},
                    {"idx": 2, "name": "CONGRESS"},
                    {"idx": 3, "name": "AAP"},
                    {"idx": 4, "name": "NOTA"}
                ]
                
                # Use two equal/balanced columns for layout
                col_webcam, col_candidates = st.columns([1.2, 1.0])
                
                with col_webcam:
                    # Bordered Webcam Container
                    with st.container(border=True):
                        st.markdown('<div class="webcam-container"></div>', unsafe_allow_html=True)
                        st_frame = st.empty()
                        st_status = st.empty()
                
                clicked_party = None
                
                with col_candidates:
                    st.markdown('<h4 style="margin-top: 0; margin-bottom: 14px; font-weight: 700; color: #334155; letter-spacing: 0.5px;">CANDIDATE LIST</h4>', unsafe_allow_html=True)
                    
                    # Render each candidate row as a beautiful card matching the image
                    for cand in candidates_data:
                        idx = cand["idx"]
                        cand_name = cand["name"]
                        
                        with st.container(border=True):
                            st.markdown('<div class="candidate-card-mark"></div>', unsafe_allow_html=True)
                            c1, c2, c3, c4 = st.columns([1, 1, 3.8, 2.7])
                            
                            with c1:
                                st.markdown(f'<div class="num-badge num-{idx}">{idx}</div>', unsafe_allow_html=True)
                            with c2:
                                st.markdown(f'<div class="color-circle circle-{idx}"></div>', unsafe_allow_html=True)
                            with c3:
                                st.markdown(f'''
                                <div class="candidate-text">
                                    <div class="press-to-vote">PRESS TO VOTE</div>
                                    <div class="party-name">{cand_name}</div>
                                </div>
                                ''', unsafe_allow_html=True)
                            with c4:
                                st.markdown('<div class="vote-btn-container"></div>', unsafe_allow_html=True)
                                if st.button("VOTE\n🗳️", key=f"vote_btn_{cand_name}", use_container_width=True):
                                    clicked_party = cand_name
                    
                    # Render the green secure banner below the candidates list
                    st.markdown("""
                    <div class="security-banner">
                        <div class="security-icon">🛡️</div>
                        <div class="security-text-group">
                            <div class="security-title">Every vote counts.</div>
                            <div class="security-desc">Every vote is secure.</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Exit button below columns
                st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)
                col_exit_l, col_exit_c, col_exit_r = st.columns([1, 2, 1])
                with col_exit_c:
                    if st.button("⬅️ Cancel & Exit Voting Booth", key="exit_voting_booth", use_container_width=True):
                        st.session_state.vote_step = "login"
                        st.session_state.pop("biometric_verified_for", None)
                        st.session_state.pop("vote_voter_id", None)
                        st.session_state.pop("vote_voter_name", None)
                        st.rerun()
    
                # Execution logic for click or loop
                if clicked_party:
                    voter_id = st.session_state.vote_voter_id
                    voter_name = st.session_state.vote_voter_name
                    
                    with st.spinner("Recording your vote..."):
                        if st.session_state.get("biometric_verified_for") != voter_id or has_voted(voter_id):
                            log_audit_event("DUPLICATE_VOTE_BLOCKED", voter_id, "Blocked duplicate/unverified vote submission at booth")
                            st.error("Security Alert: Duplicate or unauthorized vote attempt blocked!")
                            st.session_state.pop("biometric_verified_for", None)
                            st.session_state.vote_step = "login"
                        else:
                            ts = time.time()
                            date_str = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
                            time_str = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
                            
                            # Cast vote in SQL (Single Source of Truth)
                            success = cast_vote(voter_id, voter_name, clicked_party, date_str, time_str)
                            if success:
                                st.session_state.pop("biometric_verified_for", None)
                                # Play spoken prompt
                                speak("YOUR VOTE HAS BEEN RECORDED")
                                speak("THANK YOU FOR PARTICIPATING IN THE ELECTIONS")
                                
                                # Set receipt state
                                st.session_state.vote_party = clicked_party
                                st.session_state.vote_timestamp = f"{date_str} {time_str}"
                                st.session_state.vote_step = "success"
                                st.rerun()
                            else:
                                st.error("Vote blocked: Duplicate voting attempt or database constraint triggered.")
                else:
                    # If no party is clicked, stream the webcam live in the box with retries
                    video = None
                    for attempt in range(5):
                        video = cv2.VideoCapture(0)
                        if video is not None and video.isOpened():
                            break
                        if video is not None:
                            video.release()
                        time.sleep(0.5)
                        
                    if video is None or not video.isOpened():
                        st_status.warning("⚠️ Webcam is not available or is being used by another application.")
                    else:
                        try:
                            while True:
                                ret, frame = video.read()
                                if not ret:
                                    st_status.warning("⚠️ Failed to read frame from webcam.")
                                    break
                                
                                # Mirror frame for intuitive user feedback
                                frame = cv2.flip(frame, 1)
                                
                                # Display live camera frame
                                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                st_frame.image(frame_rgb, channels="RGB", use_container_width=True)
                                time.sleep(0.03)  # Small sleep to manage CPU usage
                        except Exception as e:
                            st_status.error(f"Webcam Error: {e}")
                        finally:
                            video.release()
                            
            # --- SUCCESS STEP ---
            elif st.session_state.vote_step == "success":
                safe_vid = html.escape(str(st.session_state.vote_voter_id))
                safe_vname = html.escape(str(st.session_state.vote_voter_name))
                safe_party = html.escape(str(st.session_state.vote_party))
                safe_ts = html.escape(str(st.session_state.vote_timestamp))
                st.markdown('<div class="main-title">Voting Successful</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="custom-card" style="border: 2px solid #2e7d32; background-color: #f1f8e9; text-align: center;">
                    <h3 style="color: #2e7d32;">🗳️ VOTE RECORDED SUCCESSFULLY</h3>
                    <p>Your democratic voice has been recorded in the secure election ledger.</p>
                    <hr style="border-top: 1px solid #c5e1a5;">
                    <table style="margin: auto; text-align: left; font-size: 1.1rem; border-collapse: separate; border-spacing: 10px;">
                        <tr><td><b>Voter ID:</b></td><td>{safe_vid}</td></tr>
                        <tr><td><b>Voter Name:</b></td><td>{safe_vname}</td></tr>
                        <tr><td><b>Candidate Choice:</b></td><td><span style="background-color: #e8f5e9; padding: 2px 8px; border-radius: 4px; font-weight: bold; color: #2e7d32;">{safe_party}</span></td></tr>
                        <tr><td><b>Timestamp:</b></td><td>{safe_ts}</td></tr>
                    </table>
                    <br>
                    <p style="color: #c62828; font-weight: 600;">Thank you for participating in the elections!</p>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button("Return to Homepage"):
                    # Clear session state
                    st.session_state.vote_step = "login"
                    st.session_state.pop("vote_voter_id", None)
                    st.session_state.pop("vote_voter_name", None)
                    st.session_state.pop("vote_party", None)
                    st.session_state.pop("vote_timestamp", None)
                    st.rerun()
                    
        elif st.session_state.reg_step != "input":
            
            # --- CAPTURING STEP ---
            if st.session_state.reg_step == "capturing":
                import cv2
                import cv2.data
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                st.markdown("### 📸 Biometric Registration Capture")
                st.write("Align the face inside the bounding box. Keep looking straight. Capturing 35 samples...")
                
                reg_voter_id = st.session_state.reg_voter_id
                reg_name = st.session_state.reg_name
                
                # Streamlit placeholders
                st_frame = st.empty()
                progress_bar = st.progress(0)
                status_container = st.empty()
                
                if st.button("⬅️ Cancel Registration"):
                    st.session_state.reg_step = "input"
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

                existing_voter = find_voter_case_insensitive(reg_voter_id)
                if existing_voter:
                    log_audit_event("DUPLICATE_REG_BLOCKED", reg_voter_id, f"Blocked re-registration for existing ID {existing_voter[0]}")
                    st.error(f"Registration Blocked: Voter ID '{existing_voter[0]}' is already registered.")
                    st.session_state.reg_step = "input"
                    st.button("Click to return")
                else:
                    # Setup video capture
                    video = cv2.VideoCapture(0)
                    facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    faces_data = []

                    # Load dual LBPH + cosine biometric index for strong duplicate face detection
                    all_db_ids = [v[0] for v in get_all_voters()]
                    biometric_index = load_biometric_index(all_db_ids)

                    duplicate_counts = {}
                    i = 0
                    framesTotal = 35
                    captureAfterFrame = 2
                    duplicate_detected = False
                    matched_id = None
                    timed_out = False
                    start_time = time.time()
                    timeout_seconds = 45

                    try:
                        while True:
                            if time.time() - start_time > timeout_seconds:
                                timed_out = True
                                break

                            ret, frame = video.read()
                            if not ret:
                                status_container.error("Failed to read from webcam.")
                                break

                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            faces = facedetect.detectMultiScale(gray, 1.3, 5)

                            for (x, y, w, h) in faces:
                                crop_img = gray[y:y+h, x:x+w]
                                quality_ok, quality_msg = check_frame_quality(crop_img)
                                if not quality_ok:
                                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                                    cv2.putText(frame, quality_msg[:32], (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1)
                                    continue

                                resized_img_100 = preprocess_face(crop_img)
                                res = identify_face(resized_img_100, biometric_index, claimed_voter_id=reg_voter_id)

                                dup_id = res["duplicate_match_id"]
                                if dup_id is not None and dup_id != reg_voter_id:
                                    duplicate_counts[dup_id] = duplicate_counts.get(dup_id, 0) + 1
                                    if duplicate_counts[dup_id] >= 6:
                                        duplicate_detected = True
                                        matched_id = dup_id
                                        break

                                if biometric_index.get("recognizer") is not None:
                                    cv2.putText(frame, f"Conf: {int(res['lbph_conf'])} | Sim: {res['cos_score']:.2f}", (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                                if len(faces_data) < framesTotal and i % captureAfterFrame == 0:
                                    faces_data.append(resized_img_100)
                                    progress_bar.progress(len(faces_data) / framesTotal)

                                i += 1
                                cv2.putText(frame, f"{len(faces_data)}/{framesTotal}", (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
                                cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 1)

                            if duplicate_detected:
                                break

                            # Show inline frame
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            st_frame.image(frame_rgb, channels="RGB", use_container_width=True)

                            if len(faces_data) >= framesTotal:
                                break

                            time.sleep(0.01)
                    finally:
                        video.release()
                        st_frame.empty()
                        progress_bar.empty()

                    # Post-loop frame-level duplicate check
                    if not duplicate_detected:
                        for pred_id, count in duplicate_counts.items():
                            if pred_id != reg_voter_id and pred_id != "Unknown" and count >= 5:
                                duplicate_detected = True
                                matched_id = pred_id
                                break

                    # Post-loop full-batch template duplicate check
                    if not duplicate_detected and len(faces_data) >= framesTotal:
                        batch_dup, batch_match_id, batch_sim = verify_batch_not_duplicate(
                            faces_data, reg_voter_id, biometric_index
                        )
                        if batch_dup:
                            duplicate_detected = True
                            matched_id = f"{batch_match_id} (similarity {batch_sim:.2f})"

                    # DB-level biometric hash check
                    bio_hash = compute_biometric_hash(faces_data) if len(faces_data) >= framesTotal else None
                    if not duplicate_detected and bio_hash:
                        hash_match = find_voter_by_biometric_hash(bio_hash)
                        if hash_match:
                            duplicate_detected = True
                            matched_id = hash_match[0]

                    liveness_ok, avg_diff = check_liveness_motion(faces_data) if len(faces_data) >= framesTotal else (False, 0.0)

                    if duplicate_detected:
                        log_audit_event("DUPLICATE_FACE_REG_BLOCKED", reg_voter_id, f"Face matched existing voter {matched_id}")
                        speak("Alert: This face is already registered in the system.")
                        st.error(f"Registration Failed: This face is already registered under Voter ID: {matched_id}")
                        st.session_state.reg_step = "input"
                        st.button("Click to return")
                    elif timed_out:
                        st.error("Capture timed out. Please ensure your face is clearly visible and try again.")
                        st.session_state.reg_step = "input"
                        st.button("Click to return")
                    elif len(faces_data) >= framesTotal and not liveness_ok:
                        log_audit_event("LIVENESS_FAILED", reg_voter_id, f"Static photo/frozen frame rejected during registration (diff={avg_diff:.2f})")
                        speak("Alert: Liveness check failed. Please use live camera.")
                        st.error("Registration Failed: Liveness check failed (static photo or frozen frame detected).")
                        st.session_state.reg_step = "input"
                        st.button("Click to return")
                    elif len(faces_data) >= framesTotal:
                        # Register in DB FIRST so integrity checks cannot leave orphaned pickle entries
                        if not register_voter(reg_voter_id, reg_name, FACES_PATH, biometric_hash=bio_hash):
                            st.error("Registration Failed: Voter ID or biometric profile already exists in database.")
                            st.session_state.reg_step = "input"
                            st.button("Click to return")
                        else:
                            # Save captured images to dataset folder for gallery/fallback indexing
                            voter_img_dir = os.path.join(DATASET_DIR, reg_voter_id)
                            os.makedirs(voter_img_dir, exist_ok=True)
                            for idx, img in enumerate(faces_data):
                                img_path = os.path.join(voter_img_dir, f"sample_{idx + 1}.jpg")
                                cv2.imwrite(img_path, img)

                            # Compile and save facial data
                            faces_arr = np.asarray(faces_data).reshape((framesTotal, -1))
                            os.makedirs(DATA_DIR, exist_ok=True)

                            if not os.path.exists(NAMES_PATH) or not os.path.exists(FACES_PATH):
                                names = [reg_voter_id] * framesTotal
                                with open(NAMES_PATH, 'wb') as f:
                                    pickle.dump(names, f)
                                with open(FACES_PATH, 'wb') as f:
                                    pickle.dump(faces_arr, f)
                            else:
                                with open(NAMES_PATH, 'rb') as f:
                                    names = pickle.load(f)
                                with open(FACES_PATH, 'rb') as f:
                                    faces = pickle.load(f)

                                if len(faces) == 0 or faces.shape[1] == faces_arr.shape[1]:
                                    names = list(names) + [reg_voter_id] * framesTotal
                                    updated_faces = faces_arr if len(faces) == 0 else np.append(faces, faces_arr, axis=0)
                                    with open(NAMES_PATH, 'wb') as f:
                                        pickle.dump(names, f)
                                    with open(FACES_PATH, 'wb') as f:
                                        pickle.dump(updated_faces, f)
                                else:
                                    names = [reg_voter_id] * framesTotal
                                    with open(NAMES_PATH, 'wb') as f:
                                        pickle.dump(names, f)
                                    with open(FACES_PATH, 'wb') as f:
                                        pickle.dump(faces_arr, f)

                            train_and_optimize()
                            st.session_state.reg_step = "success"
                            st.rerun()
                    else:
                        st.error("Failed to capture sufficient samples. Please try again.")
                        st.session_state.reg_step = "input"
                        st.button("Click to return")
                    
            # --- SUCCESS REGISTRATION STEP ---
            elif st.session_state.reg_step == "success":
                safe_reg_id = html.escape(str(st.session_state.reg_voter_id))
                safe_reg_name = html.escape(str(st.session_state.reg_name))
                st.markdown('<div class="main-title">Enrollment Successful</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="custom-card" style="border: 2px solid #1a73e8; background-color: #e8f0fe; text-align: center;">
                    <h3 style="color: #1a73e8;">📸 BIOMETRICS REGISTRATION COMPLETE</h3>
                    <p>New voter record and face encodings have been added and trained.</p>
                    <hr style="border-top: 1px solid #d2e3fc;">
                    <table style="margin: auto; text-align: left; font-size: 1.1rem; border-collapse: separate; border-spacing: 10px;">
                        <tr><td><b>Voter ID:</b></td><td>{safe_reg_id}</td></tr>
                        <tr><td><b>Full Name:</b></td><td>{safe_reg_name}</td></tr>
                        <tr><td><b>Status:</b></td><td><span style="background-color: #ceead6; padding: 2px 8px; border-radius: 4px; font-weight: bold; color: #1e7e34;">ACTIVE & TRAINED</span></td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button("Register Another Voter"):
                    st.session_state.reg_step = "input"
                    st.session_state.pop("reg_voter_id", None)
                    st.session_state.pop("reg_name", None)
                    st.rerun()


# ----------------- PAGE 3: REPORTS PAGE -----------------
elif page == "Reports Page":
    st.markdown('<div class="main-title">Election Reports & Records</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Compile and download reports of votes cast and voter registries</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.markdown("### 🔄 Generate Master Election Report", unsafe_allow_html=True)
    st.write("Click below to compile all SQLite records and CSV inputs into the Master Election Report.")
    
    if st.button("🔄 Generate Master Election Report"):
        with st.spinner("Compiling database records from SQLite..."):
            counts = get_vote_counts()
            total_votes = sum(counts.values()) if counts else 0
            
            if total_votes == 0:
                st.warning("No voting records found in the database.")
                
            success, total_records = export_all()
            
        if success:
            st.success(f"Master Election Report generated successfully! Loaded {total_records} voter records ({total_votes} votes cast).")
            # Need to avoid double reruns if st.success is sufficient, but let's just let it be.
            time.sleep(1)
            st.rerun()
        else:
            st.error("Failed to generate report. Please check the logs.")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Load and display report if it exists
    report_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Master_Election_Report.csv")
    if os.path.exists(report_file):
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### 📋 Master Election Report View", unsafe_allow_html=True)
        try:
            df = pd.read_csv(report_file)
            st.dataframe(df, use_container_width=True)
            
            st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
            # Download button
            with open(report_file, "rb") as file:
                st.download_button(
                    label="📥 Download Master Report (CSV)",
                    data=file,
                    file_name="Master_Election_Report.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error displaying report: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No Master Election Report exists yet. Click 'Generate Master Election Report' to compile the database data.")

# ----------------- PAGE 4: ADMIN/SETTINGS PAGE -----------------
elif page == "Admin/Settings Page":
    st.markdown('<div class="main-title">Admin Management Console</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Configure election databases, manage voter entries, and run secure training</div>', unsafe_allow_html=True)
    
    # Store admin authentication state & rate-limiting counters
    if "admin_logged_in" not in st.session_state:
        st.session_state.admin_logged_in = False
    if "admin_failed_attempts" not in st.session_state:
        st.session_state.admin_failed_attempts = 0
    if "admin_lockout_until" not in st.session_state:
        st.session_state.admin_lockout_until = 0.0

    admin_user = os.environ.get("SMART_VOTING_ADMIN_USER", "Harsh")
    admin_pass_hash = os.environ.get(
        "SMART_VOTING_ADMIN_PASS_HASH",
        hashlib.sha256("Harsh@123".encode("utf-8")).hexdigest(),
    )

    if not st.session_state.admin_logged_in:
        # Sign in form
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### 🔒 Admin Authentication Required", unsafe_allow_html=True)
        now_ts = time.time()
        if now_ts < st.session_state.admin_lockout_until:
            remaining = int(st.session_state.admin_lockout_until - now_ts) + 1
            st.error(f"Too many failed attempts. Try again in {remaining} seconds.")
        else:
            with st.form("admin_login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                login_submit = st.form_submit_button("Sign In")

            if login_submit:
                entered_hash = hashlib.sha256(password.strip().encode("utf-8")).hexdigest()
                if username.strip() == admin_user and entered_hash == admin_pass_hash:
                    st.session_state.admin_logged_in = True
                    st.session_state.admin_failed_attempts = 0
                    log_audit_event("ADMIN_LOGIN_SUCCESS", None, f"Admin {admin_user} signed in")
                    st.success("Access Granted! Loading Admin Console...")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.session_state.admin_failed_attempts += 1
                    log_audit_event("ADMIN_LOGIN_FAILED", None, f"Failed admin login attempt #{st.session_state.admin_failed_attempts}")
                    if st.session_state.admin_failed_attempts >= 5:
                        st.session_state.admin_lockout_until = time.time() + 30
                        st.session_state.admin_failed_attempts = 0
                        st.error("Too many failed attempts. Admin login locked for 30 seconds.")
                    else:
                        st.error("Invalid Admin Username or Password!")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        # Logged in admin views
        col_title, col_logout = st.columns([5, 1])
        with col_title:
            st.markdown(f"### Welcome, {html.escape(admin_user)} (System Administrator)")
        with col_logout:
            if st.button("🚪 Logout"):
                st.session_state.admin_logged_in = False
                st.rerun()
                
        # Main Admin controls
        voters = get_all_voters()
        
        # Section 1: Voter Registry Management
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### 👤 Registered Voters List", unsafe_allow_html=True)
        if voters:
            # Convert list of tuples (id, name, voted) into a nice dataframe
            df_voters = pd.DataFrame(voters, columns=["Voter ID", "Full Name", "Voted Status"])
            df_voters["Voted Status"] = df_voters["Voted Status"].apply(lambda x: "🟢 YES" if x == 1 else "🔴 NO")
            st.dataframe(df_voters, use_container_width=True)
            
            # Deletion console
            st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
            st.markdown("#### ❌ Delete Voter Registry")
            voter_options = {f"{v[0]} - {v[1]}": v[0] for v in voters}
            selected_voter_label = st.selectbox("Select voter to delete:", list(voter_options.keys()))
            
            if st.button("Delete Voter Profile"):
                selected_id = voter_options[selected_voter_label]
                with st.spinner(f"Removing voter {selected_id}..."):
                    if delete_voter(selected_id):
                        # Also delete facial data and retrain
                        delete_facial_data(selected_id)
                        st.success(f"Successfully deleted voter {selected_id} and purged biometric signatures.")
                        time.sleep(1.5)
                        st.rerun()
                    else:
                        st.error("Failed to delete voter from database.")
        else:
            st.info("No voters registered in the system yet.")
        st.markdown('</div>', unsafe_allow_html=True)

        # Section 1.5: Voter Biometrics Gallery
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### 🖼️ Voter Biometrics Gallery", unsafe_allow_html=True)
        if voters:
            view_voter_options = {f"{v[0]} - {v[1]}": v[0] for v in voters}
            selected_view_voter = st.selectbox("Select voter to view captured biometric images:", list(view_voter_options.keys()), key="view_voter_select")
            if selected_view_voter:
                voter_id_to_view = view_voter_options[selected_view_voter]
                dir_path = os.path.dirname(os.path.abspath(__file__))
                voter_dir = os.path.join(dir_path, 'dataset', voter_id_to_view)
                if os.path.exists(voter_dir):
                    try:
                        images = sorted([os.path.join(voter_dir, f) for f in os.listdir(voter_dir) if f.endswith(('.jpg', '.png', '.jpeg'))], key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split('_')[1]))
                    except Exception:
                        images = sorted([os.path.join(voter_dir, f) for f in os.listdir(voter_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
                    
                    if images:
                        st.markdown(f"Showing **{len(images)}** captured samples for Voter ID: `{voter_id_to_view}`:")
                        # Display images in a grid layout (7 columns)
                        cols = st.columns(7)
                        for idx, img_path in enumerate(images):
                            with cols[idx % 7]:
                                st.image(img_path, caption=f"Sample {idx+1}", use_container_width=True)
                    else:
                        st.info("No captured images found in this voter's folder.")
                else:
                    st.info("No image folder found for this voter. They may have been registered before this feature was introduced.")
        else:
            st.info("No voters registered in the system yet.")
        st.markdown('</div>', unsafe_allow_html=True)
            
        # Section 2: Advanced Maintenance Actions
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ Maintenance & System Operations", unsafe_allow_html=True)
        
        col_train, col_reset = st.columns(2)
        
        with col_train:
            st.markdown("#### Biometric Optimization")
            st.write("Runs secure training algorithms to clean, organize, and optimize the LBPH classifier.")
            if st.button("🛡️ Run Secure Training"):
                with st.spinner("Recalibrating facial algorithms..."):
                    success = train_and_optimize()
                if success:
                    st.success("Secure Training completed successfully! The model has been optimized.")
                else:
                    st.error("Secure Training failed. Make sure you have biometric samples registered first.")
                    
        with col_reset:
            st.markdown("#### Reset System Records")
            st.write("Clears all votes from the SQLite database and deletes the redundancy CSV backups. Voter profiles remain intact.")
            
            confirm_reset = st.checkbox("I verify that I want to delete ALL voting records.")
            if st.button("⚠️ Reset All Votes", disabled=not confirm_reset):
                with st.spinner("Purging voting logs..."):
                    if reset_all_votes():
                        # Delete Votes.csv
                        if os.path.exists(CSV_PATH):
                            try:
                                os.remove(CSV_PATH)
                            except Exception as e:
                                print(f"Error deleting CSV: {e}")  
                                
                                
                        st.success("All voting records have been cleared.")
                        time.sleep(1.5)
                        st.rerun()
                    else:
                        st.error("Failed to reset database records.")
        st.markdown('</div>', unsafe_allow_html=True)

        # Section 3: Security Audit Logs
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown("### 🛡️ Security & Duplicate Attempt Audit Logs", unsafe_allow_html=True)
        logs = get_audit_logs(50)
        if logs:
            df_logs = pd.DataFrame(logs, columns=["Log ID", "Event Type", "Voter ID", "Details", "Timestamp"])
            st.dataframe(df_logs, use_container_width=True)
        else:
            st.info("No security events logged yet.")
        st.markdown('</div>', unsafe_allow_html=True)
