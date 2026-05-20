import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os
import pickle
import time
from deepface import DeepFace
import db  # ← PostgreSQL abstraction layer

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG — must be the very first Streamlit call
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="PresenceX",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
# ◈  IMPECCABLE DESIGN SYSTEM
#    Palette: warm off-whites, deep slate, amber-gold accents, sage green.
#    Typography: DM Serif Display (headlines) + DM Sans (body) — elegant pairing.
#    Mood: luxury biometric studio — dark, warm, tactile, authoritative.
# ══════════════════════════════════════════════════════════════════════════════
def inject_css():
    st.markdown("""
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

    /* ══════════════════════════════════════════════
       CSS CUSTOM PROPERTIES — THE DESIGN TOKEN LAYER
    ══════════════════════════════════════════════ */
    :root {
        /* Surfaces */
        --bg-canvas:      #0f0e0d;
        --bg-card:        #191815;
        --bg-card-hover:  #1f1e1b;
        --bg-input:       #141310;
        --bg-glass:       rgba(30, 28, 25, 0.85);

        /* Borders */
        --border-subtle:  rgba(255, 245, 220, 0.07);
        --border-mid:     rgba(255, 245, 220, 0.13);
        --border-accent:  rgba(212, 170, 80, 0.45);

        /* Typography */
        --text-primary:   #f5f0e8;
        --text-secondary: #a09880;
        --text-muted:     #5a5245;
        --text-inverse:   #0f0e0d;

        /* Brand accent — burnished gold */
        --accent:         #d4aa50;
        --accent-dim:     rgba(212, 170, 80, 0.15);
        --accent-glow:    rgba(212, 170, 80, 0.08);

        /* Status */
        --success:        #5a9e78;
        --success-dim:    rgba(90, 158, 120, 0.12);
        --warning:        #c4883a;
        --warning-dim:    rgba(196, 136, 58, 0.12);
        --error:          #b55a52;
        --error-dim:      rgba(181, 90, 82, 0.12);

        /* Radius */
        --radius-sm:      8px;
        --radius-md:      14px;
        --radius-lg:      20px;
        --radius-xl:      28px;

        /* Shadows */
        --shadow-card:    0 1px 3px rgba(0,0,0,0.4), 0 8px 24px rgba(0,0,0,0.35);
        --shadow-lift:    0 2px 8px rgba(0,0,0,0.5), 0 20px 48px rgba(0,0,0,0.4);
        --shadow-glow:    0 0 40px rgba(212, 170, 80, 0.12);

        /* Fonts */
        --font-display:   'DM Serif Display', Georgia, serif;
        --font-body:      'DM Sans', system-ui, sans-serif;
    }

    /* ══════════════════════════════════════════════
       GLOBAL RESET & BASE
    ══════════════════════════════════════════════ */
    html, body, [class*="css"] {
        font-family: var(--font-body) !important;
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    /* Kill Streamlit's white flash */
    .stApp {
        background-color: var(--bg-canvas) !important;
        background-image:
            radial-gradient(ellipse 80% 50% at 50% -10%, rgba(212,170,80,0.06) 0%, transparent 60%),
            radial-gradient(ellipse 60% 40% at 80% 90%, rgba(90,158,120,0.04) 0%, transparent 50%);
        min-height: 100vh;
    }

    /* Remove default padding artifacts */
    .block-container {
        padding: 2rem 3.5rem 4rem !important;
        max-width: 1280px !important;
    }

    /* ══════════════════════════════════════════════
       WORDMARK / HERO
    ══════════════════════════════════════════════ */
    .px-wordmark {
        display: flex;
        align-items: flex-end;
        gap: 1.2rem;
        padding: 3rem 0 2.5rem;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 2.5rem;
    }
    .px-wordmark .logotype {
        font-family: var(--font-display);
        font-size: 3.2rem;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1;
        margin: 0;
    }
    .px-wordmark .logotype em {
        color: var(--accent);
        font-style: italic;
    }
    .px-wordmark .tagline {
        font-size: 0.78rem;
        font-weight: 300;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--text-muted);
        padding-bottom: 0.35rem;
        line-height: 1;
    }
    .px-pill {
        margin-left: auto;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.85rem;
        border: 1px solid var(--border-accent);
        border-radius: 99px;
        font-size: 0.7rem;
        font-weight: 500;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--accent);
        background: var(--accent-dim);
        align-self: center;
    }
    .px-pill::before {
        content: '';
        display: inline-block;
        width: 5px; height: 5px;
        border-radius: 50%;
        background: var(--success);
        animation: pulse-dot 2s ease-in-out infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(0.7); }
    }

    /* ══════════════════════════════════════════════
       TABS — Refined navigation rail
    ══════════════════════════════════════════════ */
    .stTabs [data-baseweb="tab-list"] {
        background: transparent !important;
        border-bottom: 1px solid var(--border-subtle) !important;
        gap: 0 !important;
        padding: 0 !important;
        margin-bottom: 2.5rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        color: var(--text-muted) !important;
        font-family: var(--font-body) !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        padding: 0.85rem 1.6rem !important;
        margin-right: 0 !important;
        transition: color 0.25s ease, border-color 0.25s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-secondary) !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding: 0 !important;
    }

    /* ══════════════════════════════════════════════
       CARDS
    ══════════════════════════════════════════════ */
    .px-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-lg);
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: var(--shadow-card);
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .px-card:hover {
        border-color: var(--border-mid);
        box-shadow: var(--shadow-lift);
    }
    .px-card-accent {
        border-left: 3px solid var(--accent);
    }
    .px-card-title {
        font-family: var(--font-display);
        font-size: 1.35rem;
        color: var(--text-primary);
        letter-spacing: -0.01em;
        margin: 0 0 0.35rem;
        line-height: 1.2;
    }
    .px-card-subtitle {
        font-size: 0.78rem;
        font-weight: 300;
        color: var(--text-muted);
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin: 0 0 1.5rem;
    }

    /* ══════════════════════════════════════════════
       SECTION LABELS
    ══════════════════════════════════════════════ */
    .px-section-label {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 1.2rem;
        padding-left: 0;
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .px-section-label::after {
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border-subtle);
    }

    /* ══════════════════════════════════════════════
       BUTTONS
    ══════════════════════════════════════════════ */
    div.stButton > button {
        background: var(--accent) !important;
        color: var(--text-inverse) !important;
        border: none !important;
        border-radius: var(--radius-md) !important;
        font-family: var(--font-body) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
        padding: 0.75rem 1.8rem !important;
        width: 100% !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 2px 8px rgba(212, 170, 80, 0.25) !important;
        cursor: pointer !important;
    }
    div.stButton > button:hover {
        background: #c49a40 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(212, 170, 80, 0.35) !important;
    }
    div.stButton > button:active {
        transform: translateY(0) !important;
        box-shadow: 0 2px 6px rgba(212, 170, 80, 0.2) !important;
    }

    /* ── Secondary button variant via container class ── */
    .px-btn-secondary div.stButton > button {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border-mid) !important;
        box-shadow: none !important;
    }
    .px-btn-secondary div.stButton > button:hover {
        border-color: var(--accent) !important;
        color: var(--accent) !important;
        background: var(--accent-dim) !important;
    }

    /* ══════════════════════════════════════════════
       FORM INPUTS
    ══════════════════════════════════════════════ */
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stSelectbox"] select {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-mid) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
        font-size: 0.9rem !important;
        padding: 0.7rem 1rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-dim) !important;
        outline: none !important;
    }
    div[data-testid="stTextInput"] input::placeholder {
        color: var(--text-muted) !important;
        font-weight: 300 !important;
    }
    /* Input labels */
    div[data-testid="stTextInput"] label,
    div[data-testid="stTextArea"] label {
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        color: var(--text-secondary) !important;
        margin-bottom: 0.4rem !important;
    }

    /* Form submit button */
    div[data-testid="stForm"] div.stButton > button {
        margin-top: 0.5rem;
    }

    /* ══════════════════════════════════════════════
       METRICS
    ══════════════════════════════════════════════ */
    div[data-testid="stMetric"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: var(--radius-md) !important;
        padding: 1.4rem 1.6rem !important;
        box-shadow: var(--shadow-card) !important;
        transition: border-color 0.3s ease !important;
    }
    div[data-testid="stMetric"]:hover {
        border-color: var(--border-accent) !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.68rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.16em !important;
        text-transform: uppercase !important;
        color: var(--text-muted) !important;
    }
    div[data-testid="stMetricValue"] {
        font-family: var(--font-display) !important;
        font-size: 2.4rem !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.02em !important;
        line-height: 1.1 !important;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
        color: var(--success) !important;
    }

    /* ══════════════════════════════════════════════
       DATAFRAME / TABLE
    ══════════════════════════════════════════════ */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle) !important;
        border-radius: var(--radius-md) !important;
        overflow: hidden !important;
    }
    div[data-testid="stDataFrame"] iframe {
        border-radius: var(--radius-md) !important;
    }

    /* ══════════════════════════════════════════════
       ALERTS / MESSAGES
    ══════════════════════════════════════════════ */
    div[data-testid="stAlert"] {
        border-radius: var(--radius-md) !important;
        border-left-width: 3px !important;
        font-size: 0.87rem !important;
        font-weight: 400 !important;
    }
    /* Success */
    div[data-testid="stAlert"][data-type="success"] {
        background: var(--success-dim) !important;
        border-left-color: var(--success) !important;
        color: #8fcca8 !important;
    }
    /* Warning */
    div[data-testid="stAlert"][data-type="warning"] {
        background: var(--warning-dim) !important;
        border-left-color: var(--warning) !important;
        color: #d4a060 !important;
    }
    /* Error */
    div[data-testid="stAlert"][data-type="error"] {
        background: var(--error-dim) !important;
        border-left-color: var(--error) !important;
        color: #cc8880 !important;
    }
    /* Info */
    div[data-testid="stAlert"][data-type="info"] {
        background: var(--accent-glow) !important;
        border-left-color: var(--accent) !important;
        color: var(--text-secondary) !important;
    }

    /* ══════════════════════════════════════════════
       PROGRESS BAR
    ══════════════════════════════════════════════ */
    div[data-testid="stProgressBar"] > div {
        background: var(--border-subtle) !important;
        border-radius: 99px !important;
        height: 3px !important;
    }
    div[data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, var(--accent), #e8c870) !important;
        border-radius: 99px !important;
        transition: width 0.4s ease !important;
    }

    /* ══════════════════════════════════════════════
       CODE BLOCKS
    ══════════════════════════════════════════════ */
    code, pre {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--accent) !important;
        font-size: 0.82rem !important;
    }

    /* ══════════════════════════════════════════════
       DOWNLOAD BUTTON
    ══════════════════════════════════════════════ */
    div[data-testid="stDownloadButton"] button {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border-mid) !important;
        border-radius: var(--radius-md) !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        padding: 0.6rem 1.4rem !important;
        box-shadow: none !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stDownloadButton"] button:hover {
        border-color: var(--accent) !important;
        color: var(--accent) !important;
        background: var(--accent-dim) !important;
        transform: none !important;
    }

    /* ══════════════════════════════════════════════
       CAMERA / VIDEO FRAME CONTAINER
    ══════════════════════════════════════════════ */
    .px-camera-wrap {
        background: var(--bg-input);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-lg);
        overflow: hidden;
        position: relative;
        min-height: 200px;
    }
    .px-camera-wrap img {
        border-radius: var(--radius-lg) !important;
        display: block;
    }

    /* ══════════════════════════════════════════════
       GUIDE / INFO SIDEBAR BLOCK
    ══════════════════════════════════════════════ */
    .px-guide {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-lg);
        padding: 1.6rem 1.8rem;
    }
    .px-guide-title {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 1.1rem;
    }
    .px-guide-item {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.9rem;
        font-size: 0.84rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }
    .px-guide-icon {
        color: var(--accent);
        flex-shrink: 0;
        font-size: 0.8rem;
        margin-top: 0.1rem;
    }
    .px-clock {
        font-family: var(--font-display);
        font-size: 2rem;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin-top: 1.4rem;
        padding-top: 1.2rem;
        border-top: 1px solid var(--border-subtle);
    }
    .px-clock-label {
        font-size: 0.65rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-top: 0.1rem;
    }

    /* ══════════════════════════════════════════════
       STATUS BADGE
    ══════════════════════════════════════════════ */
    .px-status {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.7rem;
        border-radius: 99px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .px-status-online {
        background: var(--success-dim);
        color: var(--success);
        border: 1px solid rgba(90, 158, 120, 0.25);
    }
    .px-status-dot {
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: currentColor;
        animation: pulse-dot 2s ease-in-out infinite;
    }

    /* ══════════════════════════════════════════════
       TOAST OVERRIDE (can't fully target, but soften)
    ══════════════════════════════════════════════ */
    div[data-testid="stToast"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-accent) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
    }

    /* ══════════════════════════════════════════════
       SCROLLBAR — thin, elegant
    ══════════════════════════════════════════════ */
    ::-webkit-scrollbar { width: 4px; height: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: var(--border-mid); border-radius: 99px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

    /* ══════════════════════════════════════════════
       HIDE STREAMLIT DEFAULT CHROME
    ══════════════════════════════════════════════ */
    #MainMenu, footer, header { visibility: hidden; }
    div[data-testid="stDecoration"] { display: none; }
    .st-emotion-cache-z5fcl4 { padding-top: 1rem !important; }

    /* Image placeholders */
    div[data-testid="stImage"] img {
        border-radius: var(--radius-md) !important;
    }

    /* Column gaps */
    div[data-testid="column"] {
        padding: 0 0.75rem !important;
    }
    div[data-testid="column"]:first-child { padding-left: 0 !important; }
    div[data-testid="column"]:last-child { padding-right: 0 !important; }

    </style>
    """, unsafe_allow_html=True)

inject_css()

# ══════════════════════════════════════════════════════════════════════════════
# ⚙️  DATABASE INIT (PostgreSQL via db.py)
# ══════════════════════════════════════════════════════════════════════════════
EMBEDDINGS_DIR = "embeddings"   # kept for one-time migration only
os.makedirs("database", exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

try:
    db.init_db()
    db.add_profile_image_column()   # safe: adds BYTEA column if upgrade needed
    DB_ONLINE = True
except Exception as _db_err:
    DB_ONLINE = False
    st.sidebar.error(f"⚠️ DB Offline: {_db_err}")

# Fast face detector (shared)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ══════════════════════════════════════════════════════════════════════════════
# ◈  WORDMARK HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="px-wordmark">
    <div>
        <p class="logotype">Presence<em>X</em></p>
    </div>
    <div class="tagline">Biometric<br>Intelligence</div>
    <div class="px-pill">System Online</div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# ◈  MAIN NAVIGATION TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["◎  Vision Scanner", "◈  Enroll Member", "◉  Insight Lab"])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — MARK ATTENDANCE
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    col_main, col_side = st.columns([3, 1], gap="large")

    with col_main:
        st.markdown('<p class="px-section-label">Live Biometric Scan</p>', unsafe_allow_html=True)

        st.markdown("""
        <div class="px-card px-card-accent">
            <p class="px-card-title">Vision Scanner</p>
            <p class="px-card-subtitle">Position your face within the frame to authenticate</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<p class="px-section-label">Attendance Protocol</p>', unsafe_allow_html=True)
        
        # Manual Mode selection as requested
        att_mode = st.radio(
            "Select Attendance Mode",
            ["IN", "OUT"],
            horizontal=True,
            help="System will strictly follow this mode. Auto-guessing is disabled."
        )

        if st.button("Activate Live Recognition", key="start_att"):
            if not DB_ONLINE:
                st.error("Database is offline. Please start Docker and refresh.")
            else:
                # Auto-scroll to webcam
                st.components.v1.html("""
                    <script>
                        var el = window.parent.document.querySelector('[data-testid="stImage"]');
                        if (el) el.scrollIntoView({behavior:'smooth', block:'center'});
                    </script>
                """, height=0)

                st.markdown('<div id="vision-feed"></div>', unsafe_allow_html=True)
                st_frame          = st.empty()
                attendance_marked = False
                start_time        = time.time()
                frames_processed  = 0
                cap               = cv2.VideoCapture(0)

                while time.time() - start_time < 30 and not attendance_marked:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Webcam access failed. Please check permissions.")
                        break

                    display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    gray          = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces         = face_cascade.detectMultiScale(gray, 1.3, 5)

                    for (x, y, w, h) in faces:
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (212, 170, 80), 2)

                        if frames_processed % 5 == 0:
                            margin   = int(0.1 * w)
                            y1, y2   = max(0, y-margin), min(frame.shape[0], y+h+margin)
                            x1, x2   = max(0, x-margin), min(frame.shape[1], x+w+margin)
                            face_roi = frame[y1:y2, x1:x2]

                            try:
                                obj = DeepFace.represent(
                                    img_path=face_roi,
                                    model_name="Facenet",
                                    detector_backend="skip",
                                    enforce_detection=False,
                                )
                                if obj:
                                    emb               = obj[0]["embedding"]
                                    # ▶︎ Vector search runs inside PostgreSQL via pgvector
                                    name, member_id, distance = db.find_best_match(emb)

                                    if name:
                                        if att_mode == "IN":
                                            ok, msg = db.mark_in(name, member_id)
                                        else:
                                            ok, msg = db.mark_out(name, member_id)

                                        if ok:
                                            st.toast(msg)
                                        else:
                                            st.warning(msg)
                                        attendance_marked = True
                                        break
                                    else:
                                        cv2.putText(
                                            display_frame, "Identifying...",
                                            (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 152, 128), 1,
                                        )
                            except Exception:
                                pass

                    st_frame.image(display_frame, use_container_width=True)
                    frames_processed += 1
                    time.sleep(0.01)

                cap.release()
                st_frame.empty()
                if not attendance_marked:
                    st.warning("Session timed out — no face matched. Please try again.")
                else:
                    st.success(f"✅ Attendance Log [{att_mode}] Committed to PostgreSQL")

    with col_side:
        st.markdown("""
        <div class="px-guide">
            <p class="px-guide-title">Quick Guide</p>
            <div class="px-guide-item">
                <span class="px-guide-icon">◦</span>
                <span>Position face centrally, 30–60 cm from camera</span>
            </div>
            <div class="px-guide-item">
                <span class="px-guide-icon">◦</span>
                <span>Maintain a neutral expression for fastest match</span>
            </div>
            <div class="px-guide-item">
                <span class="px-guide-icon">◦</span>
                <span>Ensure good ambient lighting from the front</span>
            </div>
            <div class="px-guide-item">
                <span class="px-guide-icon">◦</span>
                <span>Session runs for 30 seconds automatically</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Live clock rendered as static text — refreshes on interaction
        now = datetime.now()
        st.markdown(f"""
        <div class="px-guide" style="margin-top:1rem;">
            <p class="px-guide-title">Terminal Status</p>
            <span class="px-status px-status-online">
                <span class="px-status-dot"></span>DeepFace Online
            </span>
            <div class="px-clock">{now.strftime("%I:%M")}<span style="color:var(--accent)">{now.strftime(" %p")}</span></div>
            <p class="px-clock-label">{now.strftime("%A, %d %B %Y")}</p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — REGISTER NEW USER
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="px-section-label">Identity Enrollment</p>', unsafe_allow_html=True)

    col_form, col_cam = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("""
        <div class="px-card">
            <p class="px-card-title">New Member</p>
            <p class="px-card-subtitle">Fill in credentials to begin biometric capture</p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("registration_form", clear_on_submit=False):
            reg_name = st.text_input("Full Name", placeholder="e.g. Amara Okafor")
            reg_roll = st.text_input("Member ID", placeholder="e.g. CS2024001")
            submitted = st.form_submit_button("Begin Biometric Enrollment")

        progress_placeholder = st.empty()
        status_msg           = st.empty()

    with col_cam:
        status_card_placeholder = st.empty()
        with status_card_placeholder.container():
            st.markdown("""
            <div class="px-card" style="min-height: 340px;">
                <p class="px-card-title">Live Capture</p>
                <p class="px-card-subtitle">15 facial samples will be collected over 12 seconds</p>
            </div>
            """, unsafe_allow_html=True)
            
        st_cam_frame = st.empty()

    if submitted:
        if not reg_name or not reg_roll:
            st.error("Both name and member ID are required to proceed.")
        elif not DB_ONLINE:
            st.error("Database is offline. Please start Docker and refresh.")
        else:
            status_card_placeholder.empty()
            status_msg.info(f"Enrolling **{reg_name}** — please look at the camera.")

            os.makedirs(os.path.join("database", reg_roll), exist_ok=True)

            cap              = cv2.VideoCapture(0)
            p_bar            = progress_placeholder.progress(0.0)
            start_time       = time.time()
            capture_duration = 12
            collected_faces  = 0
            frame_counter    = 0
            all_embeddings   = []
            best_frame_bytes = None   # JPEG bytes of the clearest face — stored in PostgreSQL

            while time.time() - start_time < capture_duration and collected_faces < 15:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_counter += 1
                elapsed = time.time() - start_time
                p_bar.progress(min(elapsed / capture_duration, 1.0))

                display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces         = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.3, 5)

                for (x, y, w, h) in faces:
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (212, 170, 80), 2)
                    cv2.putText(
                        display_frame,
                        f"Vectorizing {collected_faces}/15",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (212, 170, 80), 1,
                    )

                    if frame_counter % 5 == 0:
                        try:
                            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (90, 158, 120), 4)
                            face_img = frame[y:y+h, x:x+w]
                            if face_img.size > 0:
                                obj = DeepFace.represent(
                                    img_path=face_img,
                                    model_name="Facenet",
                                    detector_backend="skip",
                                    enforce_detection=False,
                                )
                                if obj:
                                    all_embeddings.append(obj[0]["embedding"])
                                    # Capture the FIRST detected face as profile photo
                                    if best_frame_bytes is None:
                                        # Encode the full face crop as JPEG bytes — stored in PostgreSQL
                                        _, jpg_buf = cv2.imencode(".jpg", face_img,
                                                                  [cv2.IMWRITE_JPEG_QUALITY, 90])
                                        best_frame_bytes = jpg_buf.tobytes()
                                    collected_faces += 1
                        except Exception:
                            pass

                st_cam_frame.image(display_frame, use_container_width=True)
                time.sleep(0.01)

            cap.release()
            st_cam_frame.empty()
            progress_placeholder.empty()

            if collected_faces > 0:
                avg_embedding = list(np.mean(all_embeddings, axis=0))
                # Store vector AND profile photo directly in PostgreSQL — zero disk writes
                db.register_user(reg_name, reg_roll, avg_embedding, best_frame_bytes)
                status_msg.success(
                    f"✅ Identity for **{reg_name}** vectorized ({collected_faces} samples averaged) "
                    f"and stored in PostgreSQL with profile photo."
                )
            else:
                status_msg.error("Enrollment failed — no face detected. Please retry in better lighting.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — ATTENDANCE HISTORY / INSIGHT LAB
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="px-section-label">Operational Insights</p>', unsafe_allow_html=True)

    if not DB_ONLINE:
        st.error("Database is offline. Start Docker and refresh to see logs.")
    else:
        stats       = db.get_today_stats()
        total_today = stats["total_today"]
        checked_out = stats["checked_out"]
        records     = db.get_all_attendance()
        df          = pd.DataFrame(records) if records else pd.DataFrame(
            columns=["name", "member_id", "date", "In Time", "Out Time"]
        )
        today_str = datetime.now().strftime("%Y-%m-%d")

        # Metrics row
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Checked IN Today",  f"{total_today}")
        m2.metric("Checked OUT Today", f"{checked_out}")
        m3.metric("Total Log Entries", f"{len(df)}", delta=f"+{total_today} today")
        m4.metric("DB Engine",         "PostgreSQL")

        st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

        # ── IDENTITY GALLERY ─────────────────────────────────────────
        st.markdown('<p class="px-section-label">Identity Registry</p>', unsafe_allow_html=True)
        users = db.get_all_users_with_images()
        if not users:
            st.info("No identities enrolled yet. Use the Enroll Member tab to register.")
        else:
            gallery_cols = st.columns(4, gap="medium")
            for i, user in enumerate(users):
                with gallery_cols[i % 4]:
                    if user["image_bytes"]:
                        import io
                        st.image(io.BytesIO(user["image_bytes"]),
                                 use_container_width=True)
                    else:
                        st.markdown("""
                        <div style='background:#1e2330;border-radius:12px;
                                    height:140px;display:flex;align-items:center;
                                    justify-content:center;font-size:2.5rem;'>
                            👤
                        </div>""", unsafe_allow_html=True)
                    st.markdown(
                        f"**{user['name']}**   `{user['member_id']}`",
                        unsafe_allow_html=True
                    )

        st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

        # ── ATTENDANCE LOG ──────────────────────────────────────────
        # Filter bar
        st.markdown('<p class="px-section-label">Log Repository</p>', unsafe_allow_html=True)
        fcol1, fcol2 = st.columns([2, 1], gap="medium")
        with fcol1:
            search_name = st.text_input("Search by name or ID", placeholder="Type to filter records…")
        with fcol2:
            filter_date = st.text_input("Filter by date (YYYY-MM-DD)", placeholder=today_str)

        filtered_df = df.copy()
        if search_name:
            mask = (
                filtered_df["name"].astype(str).str.contains(search_name, case=False, na=False) |
                filtered_df["member_id"].astype(str).str.contains(search_name, case=False, na=False)
            )
            filtered_df = filtered_df[mask]
        if filter_date:
            filtered_df = filtered_df[filtered_df["date"].astype(str) == filter_date.strip()]

        st.dataframe(
            filtered_df.reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="↓  Export Audit Log (CSV)",
            data=csv_bytes,
            file_name=f"presencex_attendance_{today_str}.csv",
            mime="text/csv",
        )

        # ── One-time migration tool ─────────────────────────────────────────
        with st.expander("🔧 Data Migration Tool (one-time use)"):
            st.write("Migrate existing pickle embeddings from the old system into PostgreSQL.")
            if st.button("Run Migration from embeddings/"):
                total = 0
                for pkl_file in os.listdir(EMBEDDINGS_DIR):
                    if pkl_file.endswith(".pkl"):
                        n = db.migrate_from_pickle(os.path.join(EMBEDDINGS_DIR, pkl_file))
                        st.write(f"  • `{pkl_file}` → {n} records migrated")
                        total += n
                st.success(f"Migration complete. {total} identities now in PostgreSQL.")

        # ── USER MANAGEMENT PANEL ───────────────────────────────────────────
        st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
        st.markdown('<p class="px-section-label">User Management</p>', unsafe_allow_html=True)

        all_users = db.get_all_users()
        if not all_users:
            st.info("No users enrolled yet.")
        else:
            for user in all_users:
                uid   = user["member_id"]
                uname = user["name"]

                with st.expander(f"👤  {uname}   ·   ID: `{uid}`"):
                    ucol1, ucol2 = st.columns([3, 1], gap="large")

                    with ucol1:
                        st.markdown("**✏️ Edit Identity**")
                        new_name = st.text_input(
                            "Name", value=uname,
                            key=f"edit_name_{uid}"
                        )
                        new_id = st.text_input(
                            "Member ID", value=uid,
                            key=f"edit_id_{uid}"
                        )
                        if st.button("💾  Save Changes", key=f"save_{uid}"):
                            if not new_name.strip() or not new_id.strip():
                                st.error("Name and Member ID cannot be empty.")
                            else:
                                ok, msg = db.update_user(uid, new_name.strip(), new_id.strip())
                                if ok:
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)

                    with ucol2:
                        st.markdown("**🗑️ Delete User**")
                        st.caption("Permanently removes the user and all their attendance records.")
                        confirm = st.checkbox(
                            "I understand this is irreversible",
                            key=f"confirm_del_{uid}"
                        )
                        if st.button("Delete", key=f"del_{uid}", type="primary",
                                     disabled=not confirm):
                            ok, msg = db.delete_user(uid)
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)