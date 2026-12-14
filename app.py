"""
CurrencyGuard AI — Multi-Agent Counterfeit Currency Detection & Forensic Assistant
Built with Streamlit, LangChain, OpenCV, Dual-Stream CNN (MobileNetV3 + EfficientNetB0),
and Google Gemini Vision API for Multimodal Spatial Grounding.
Enforces Bharatiya Nyaya Sanhita (BNS) 2023 (Sec 178-182) and RBI Master Direction 2025.
"""

import os
import sys
import json
import base64
import datetime
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from src.gemini_engine import get_gemini_engine

# LangChain & Google GenAI Imports
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.agents import create_agent
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False

from src.agent_tools import (
    ALL_FORENSIC_TOOLS,
    check_optical_quality_and_blur,
    rectify_and_enhance_banknote,
    dual_stream_cnn_classify,
    inspect_security_features,
    predict_physical_dimensions,
    get_bns_and_rbi_legal_advisory,
    rag_banknote_knowledge_retriever
)
from src.currency_spec import INR_DENOMINATIONS
from src.chatbot_engine import CurrencyChatbotEngine

chatbot_helper = CurrencyChatbotEngine()

# ============================================================================
# Page Configuration & Modern Glassmorphic Dark Theme
# ============================================================================
st.set_page_config(
    page_title="CurrencyGuard AI — Forensic Currency Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Luxury Obsidian & 24K Gold Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 10%, rgba(30, 20, 10, 0.4) 0%, transparent 50%),
                    radial-gradient(circle at 90% 90%, rgba(10, 25, 30, 0.4) 0%, transparent 50%),
                    linear-gradient(to bottom, #07090e, #0c101a);
        color: #f1f5f9;
    }
    
    /* Header Container */
    .app-header-box {
        background: rgba(15, 23, 42, 0.75);
        border: 1.5px solid rgba(212, 175, 55, 0.45);
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    
    .app-title-group h1 {
        font-size: 1.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #f5d060 50%, #d4af37 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.02em;
    }
    
    .app-title-group p {
        font-size: 0.82rem;
        color: #94a3b8;
        margin: 2px 0 0 0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(212, 175, 55, 0.25);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        backdrop-filter: blur(12px);
    }
    
    .metric-title {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #94a3b8;
        letter-spacing: 0.05em;
    }
    
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 2px;
    }
    
    .metric-sub {
        font-size: 0.68rem;
        color: #d4af37;
        margin-top: 2px;
    }
    
    /* Badges */
    .status-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .status-badge.pass { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }
    .status-badge.warning { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }
    .status-badge.fail { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
    
    /* BNS Statute Box */
    .bns-statute-box {
        background: rgba(30, 15, 20, 0.65);
        border: 1.5px solid rgba(239, 68, 68, 0.4);
        border-radius: 10px;
        padding: 12px 16px;
        margin: 12px 0;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Session State Initialization
# ============================================================================
if "chat_lang" not in st.session_state:
    st.session_state.chat_lang = "english"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content=chatbot_helper.get_welcome_message(is_tamil=(st.session_state.chat_lang == "tamil")))
    ]
if "active_image_path" not in st.session_state:
    st.session_state.active_image_path = None
if "last_analysis_results" not in st.session_state:
    st.session_state.last_analysis_results = None

# ============================================================================
# Sidebar: Controls, Sample Selector, API Key & BNS Reference
# ============================================================================
with st.sidebar:
    st.markdown("### 🛡️ CurrencyGuard Manager")
    st.markdown("<p style='font-size: 0.75rem; color: #94a3b8;'>Multi-Agent Counterfeit Banknote Detection System</p>", unsafe_allow_html=True)
    dashboard_url = os.getenv("FLASK_DASHBOARD_URL", "http://127.0.0.1:5000")
    st.link_button("🔬 Open Cyber Forensic Dashboard", dashboard_url, use_container_width=True)
    st.divider()

    # Gemini API Key Input & Status
    g_engine = get_gemini_engine()
    g_status = g_engine.get_status()
    if g_status["configured"]:
        st.markdown(f"<div style='font-size: 0.75rem; color: #10b981; margin-bottom: 6px;'><span style='display:inline-block; width:8px; height:8px; border-radius:50%; background:#10b981; margin-right:4px;'></span><strong>Gemini Online</strong> ({g_status['active_model']})</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size: 0.72rem; color: #f5d060; margin-bottom: 6px;'>⚪ <strong>Offline Mode</strong> (Add Gemini Key for Neural AI)</div>", unsafe_allow_html=True)

    gemini_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        value="",
        placeholder="Configured on server (or enter custom key)" if g_status["configured"] else "Enter Google AI Studio Key",
        help="Enter Google AI Studio Key for live Multimodal Tool-Calling Agent"
    )
    if gemini_key and gemini_key != g_engine._api_key:
        res = g_engine.save_api_key(gemini_key, persist_to_file=not bool(os.getenv("SPACE_ID")))
        if res.get("success"):
            st.toast("✨ Gemini API Key Saved!", icon="🟢")
            st.rerun()

    # Banknote Input Mode
    input_mode = st.radio(
        "Select Banknote Source:",
        ["🎯 Preloaded Specimen Preset", "📁 Upload Image (JPG/PNG)", "📸 Live Camera Capture"],
        index=0
    )

    selected_image_path = None

    if input_mode == "🎯 Preloaded Specimen Preset":
        sample_options = {
            "₹500 Authentic Specimen (Stone Grey)": "static/samples/sample_500_authentic.png",
            "₹500 Counterfeit Specimen (Missing Security Thread)": "static/samples/sample_500_counterfeit_thread.png",
            "₹500 Counterfeit Specimen (Degraded Print Quality)": "static/samples/sample_500_counterfeit_blur.png",
            "₹2000 Authentic Specimen (Magenta)": "static/samples/sample_2000_authentic.png",
            "₹2000 Counterfeit Specimen (Photocopied)": "static/samples/sample_2000_counterfeit.png",
            "₹200 Authentic Specimen (Bright Yellow)": "static/samples/sample_200_authentic.png",
            "₹100 Authentic Specimen (Lavender)": "static/samples/sample_100_authentic.png",
            "₹50 Authentic Specimen (Fluorescent Blue)": "static/samples/all_denominations/specimen_inr_50_real_1.jpg",
            "₹20 Authentic Specimen (Greenish Yellow)": "static/samples/all_denominations/specimen_inr_20_real_1.jpg",
            "₹10 Authentic Specimen (Chocolate Brown)": "static/samples/all_denominations/specimen_inr_10_real_1.jpg"
        }
        chosen_sample = st.selectbox("Choose Preloaded Specimen:", list(sample_options.keys()))
        selected_image_path = sample_options[chosen_sample]

    elif input_mode == "📁 Upload Image (JPG/PNG)":
        uploaded_file = st.file_uploader("Upload Banknote Photo", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            from werkzeug.utils import secure_filename
            upload_dir = os.path.join("static", "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            safe_name = secure_filename(uploaded_file.name) or "banknote.jpg"
            save_path = os.path.join(upload_dir, f"uploaded_{safe_name}")
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            selected_image_path = save_path

    elif input_mode == "📸 Live Camera Capture":
        camera_img = st.camera_input("Capture Banknote via Webcam")
        if camera_img is not None:
            upload_dir = os.path.join("static", "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            save_path = os.path.join(upload_dir, "webcam_capture.jpg")
            with open(save_path, "wb") as f:
                f.write(camera_img.getbuffer())
            selected_image_path = save_path

    # Denomination Selector Override
    selected_denom = st.selectbox(
        "Denomination Target:",
        ["auto", "500", "2000", "200", "100", "50", "20", "10"],
        index=0,
        format_func=lambda x: "Auto-Detect Note (MobileNetV3)" if x == "auto" else f"₹{x}"
    )

    # Statutory Reference Expander
    with st.expander("⚖️ Bharatiya Nyaya Sanhita (BNS) 2023 Guide"):
        st.markdown("""
        **BNS 2023 Penal Provisions:**
        - **Sec 178**: Counterfeiting notes (Life / 10 yrs + Fine).
        - **Sec 179**: Passing/circulating fake notes.
        - **Sec 180**: Possession with intent to use.
        - **Sec 181**: Manufacturing equipment/plates.
        - **Sec 182**: Documents resembling currency.
        
        **RBI Master Direction 2025:**
        - Stamp: *'COUNTERFEIT BANKNOTE IMPOUNDED'*
        - Strict Zero-Refund Mandate.
        - 1–4 Notes: Monthly police reporting.
        - 5+ Notes: Immediate FIR registration.
        """)

# Update active image in session
if selected_image_path and os.path.exists(selected_image_path):
    st.session_state.active_image_path = selected_image_path

# ============================================================================
# Main Header Dashboard
# ============================================================================
st.markdown("""
<div class="app-header-box">
    <div class="app-title-group">
        <h1>CurrencyGuard AI — Multi-Agent Forensic Agent</h1>
        <p>Autonomous Orchestration • Dual-Stream CNN (MobileNetV3 + EfficientNetB0) • Spatial Grounding • BNS 2023 Compliance</p>
    </div>
    <div style="display: flex; gap: 8px; align-items: center;">
        <span class="status-badge pass"><i class="fa fa-shield"></i> RBI 2025 Master Direction</span>
        <span class="status-badge pass">BNS 2023 (Sec 178-182)</span>
        <span class="status-badge pass">English & Tanglish</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# Core Pipeline Execution & Spatial Grounding Annotation
# ============================================================================
def execute_deterministic_pipeline(img_path: str, denom_choice: str = "auto"):
    """
    Executes the 6-stage progressive disclosure pipeline deterministically via our tool suite.
    """
    # 1. Blur Check
    blur_raw = check_optical_quality_and_blur.invoke({"image_path": img_path})
    blur_res = json.loads(blur_raw)
    
    # 2. Rectification & CLAHE
    rect_raw = rectify_and_enhance_banknote.invoke({"image_path": img_path})
    rect_res = json.loads(rect_raw)
    
    # Target image for feature checks (rectified if available)
    eval_img_path = rect_res.get("rectified_image_path", img_path)
    if not os.path.exists(eval_img_path):
        eval_img_path = img_path

    # 3. Dual-Stream CNN
    cnn_raw = dual_stream_cnn_classify.invoke({"image_path": eval_img_path, "denomination": denom_choice})
    cnn_res = json.loads(cnn_raw)
    resolved_denom = cnn_res.get("denomination", {}).get("key", "500") if denom_choice == "auto" else denom_choice

    # 4. Forensic Security Features
    feat_raw = inspect_security_features.invoke({"image_path": eval_img_path, "denomination": resolved_denom})
    feat_res = json.loads(feat_raw)

    # 5. Dimensions Prediction
    dim_raw = predict_physical_dimensions.invoke({"image_path": eval_img_path, "denomination": resolved_denom})
    dim_res = json.loads(dim_raw)

    # Composite Verdict Determination
    sec_feats = feat_res.get("security_features", {})
    failed_features = []
    
    for k, v in sec_feats.items():
        if v.get("status") == "FAIL":
            failed_features.append(k)

    is_counterfeit = len(failed_features) > 0 or not cnn_res.get("is_cnn_authentic", True)
    
    # 6. BNS 2023 Legal Advisory
    legal_raw = get_bns_and_rbi_legal_advisory.invoke({
        "is_counterfeit": is_counterfeit,
        "note_count": 1,
        "denomination": resolved_denom
    })
    legal_res = json.loads(legal_raw)

    # Generate Spatially Grounded Annotated Image with Red Bounding Boxes
    img = cv2.imread(eval_img_path)
    annotated = img.copy()
    h, w = annotated.shape[:2]

    # Draw bounding boxes for any anomalous or failed features
    for fname, fval in sec_feats.items():
        st_val = fval.get("status")
        box = fval.get("box_normalized", [0, 0, 1, 1])
        y1, x1, y2, x2 = int(box[0] * h), int(box[1] * w), int(box[2] * h), int(box[3] * w)

        if st_val == "FAIL":
            # Solid RED bounding box for counterfeit flaw
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 235), 3)
            label = f"ANOMALY: {fname.upper()} (FAILED)"
            cv2.putText(annotated, label, (x1 + 4, max(y1 + 18, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        elif st_val == "WARNING":
            # Amber bounding box for warning
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 180, 245), 2)
            cv2.putText(annotated, f"WARNING: {fname.upper()}", (x1 + 4, max(y1 + 18, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 245), 1)

    os.makedirs(os.path.join("static", "uploads"), exist_ok=True)
    annotated_path = os.path.join("static", "uploads", "spatially_grounded_anomalies.jpg")
    cv2.imwrite(annotated_path, annotated)

    return {
        "blur": blur_res,
        "rectification": rect_res,
        "cnn": cnn_res,
        "security_features": feat_res,
        "dimensions": dim_res,
        "legal": legal_res,
        "is_counterfeit": is_counterfeit,
        "failed_features": failed_features,
        "annotated_path": annotated_path,
        "eval_image_path": eval_img_path
    }

# ============================================================================
# Main Visual Layout: 2 Columns (Forensic Vision + Agent Reasoning)
# ============================================================================
col_vision, col_agent = st.columns([1.15, 1.0], gap="medium")

# ----------------------------------------------------------------------------
# Column 1: Computer Vision & Spatial Grounding HUD
# ----------------------------------------------------------------------------
with col_vision:
    st.markdown("### 🔬 Multi-Spectral & Spatial Grounding HUD")
    
    active_path = st.session_state.active_image_path

    if active_path and os.path.exists(active_path):
        if st.button("🚀 Run Agentic Forensic Verification", type="primary", use_container_width=True):
            with st.spinner("Executing OpenCV Gating, CLAHE, Dual-Stream CNN & Spatial Grounding..."):
                results = execute_deterministic_pipeline(active_path, selected_denom)
                st.session_state.last_analysis_results = results

        results = st.session_state.last_analysis_results

        if results:
            # Top Verdict Strip
            is_fake = results["is_counterfeit"]
            verdict_text = "🚨 COUNTERFEIT / FORGED CURRENCY DETECTED" if is_fake else "✅ VERIFIED AUTHENTIC SPECIMEN"
            banner_bg = "rgba(220, 38, 38, 0.2)" if is_fake else "rgba(16, 185, 129, 0.2)"
            border_c = "#ef4444" if is_fake else "#10b981"
            denom_info = results["cnn"]["denomination"]

            st.markdown(f"""
            <div style="background: {banner_bg}; border: 2px solid {border_c}; border-radius: 12px; padding: 14px 18px; margin-bottom: 14px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span class="status-badge {'fail' if is_fake else 'pass'}">{'CRITICAL RISK' if is_fake else 'AUTHENTIC'}</span>
                        <h3 style="margin: 4px 0 2px 0; font-size: 1.15rem; color: {'#f87171' if is_fake else '#34d399'};">{verdict_text}</h3>
                        <p style="margin: 0; font-size: 0.8rem; color: #cbd5e1;">{denom_info['name']} • MobileNetV3 + EfficientNetB0 Consensus: {results['cnn']['composite_cnn_authenticity_score']}%</p>
                    </div>
                    <div style="text-align: right;">
                        <span style="font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; font-weight: 800; color: {'#f87171' if is_fake else '#34d399'};">
                            {results['cnn']['composite_cnn_authenticity_score']}%
                        </span>
                        <p style="font-size: 0.65rem; color: #94a3b8; margin: 0;">Authenticity Index</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Spatially Grounded Visualizer (Red Bounding Boxes for Anomalies)
            tab_grounded, tab_clahe, tab_original = st.tabs([
                "🎯 Spatial Anomaly Bounding Boxes",
                "✨ CLAHE Enhanced Micro-Texture",
                "📷 Raw Input Banknote"
            ])
            
            with tab_grounded:
                if os.path.exists(results["annotated_path"]):
                    st.image(results["annotated_path"], caption="Spatial Grounding: Red Boxes highlight anomalous or failed security features", use_container_width=True)
                else:
                    st.image(active_path, use_container_width=True)

            with tab_clahe:
                clahe_p = results["rectification"].get("clahe_enhanced_image_path")
                if clahe_p and os.path.exists(clahe_p):
                    st.image(clahe_p, caption="CLAHE L* Luminance Equalization (Micro-ridges & watermark gradients)", use_container_width=True)
                else:
                    st.info("CLAHE preview unavailable.")

            with tab_original:
                st.image(active_path, caption="Original Banknote Specimen", use_container_width=True)

            # 4 Key Metrics Bar
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Laplacian Blur</div>
                    <div class="metric-value">{results['blur']['laplacian_variance']}</div>
                    <div class="metric-sub">{results['blur']['optical_quality'].split('/')[0]}</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                pdim = results["dimensions"]["predicted_physical_dimensions"]
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Predicted Size</div>
                    <div class="metric-value">{pdim.split(' ')[0]} mm</div>
                    <div class="metric-sub">Target: {results['dimensions']['target_rbi_dimensions']}</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">MobileNetV3</div>
                    <div class="metric-value">{results['cnn']['dual_stream_metrics']['stream_a_mobilenet_v3']['semantic_confidence']}%</div>
                    <div class="metric-sub">Global Residuals</div>
                </div>
                """, unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">EfficientNetB0</div>
                    <div class="metric-value">{results['cnn']['dual_stream_metrics']['stream_b_efficientnet_b0']['texture_regularity_score']}%</div>
                    <div class="metric-sub">Texture Anomaly</div>
                </div>
                """, unsafe_allow_html=True)

            # Statutory BNS 2023 & RBI 2025 Advisory Card
            st.markdown(f"""
            <div class="bns-statute-box">
                <strong style="color: {'#f87171' if is_fake else '#34d399'};"><i class="fa fa-gavel"></i> Statutory Mandate (BNS 2023 & RBI 2025):</strong><br>
                {results['legal']['tanglish_summary']}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.image(active_path, caption="Selected Banknote Specimen (Click 'Run Agentic Forensic Verification' above)", use_container_width=True)
    else:
        st.info("👈 Please select a preloaded sample or upload a banknote in the left sidebar to begin verification.")

# ----------------------------------------------------------------------------
# Column 2: LangChain Agentic Tool-Calling & Tanglish Multimodal Chatbot
# ----------------------------------------------------------------------------
with col_agent:
    st.markdown("### 💬 Agentic Forensic Chatbot (English & Tanglish)")
    st.markdown("<p style='font-size: 0.75rem; color: #94a3b8;'>Multimodal spatial grounding, BNS 2023 legal advisory & tool orchestration</p>", unsafe_allow_html=True)

    # Render Chat History
    chat_box = st.container(height=420)
    with chat_box:
        for msg in st.session_state.chat_history:
            if isinstance(msg, HumanMessage):
                with st.chat_message("user"):
                    st.write(msg.content)
            else:
                with st.chat_message("assistant", avatar="🛡️"):
                    st.markdown(msg.content)

    if "chat_lang" not in st.session_state:
        st.session_state.chat_lang = "english"

    # Language Toggle Buttons (English & தமிழ்) and Reset
    l1, l2, l3, l4 = st.columns([1, 1, 1.2, 0.8])
    with l1:
        if st.button("🇬🇧 English", key="btn_lang_en", use_container_width=True, type="primary" if st.session_state.chat_lang == "english" else "secondary"):
            if st.session_state.chat_lang != "english":
                st.session_state.chat_lang = "english"
                if len(st.session_state.chat_history) <= 1:
                    st.session_state.chat_history = [
                        AIMessage(content=chatbot_helper.get_welcome_message(is_tamil=False))
                    ]
                else:
                    st.session_state.chat_history.append(AIMessage(content="Language switched to **English**. All forensic analysis and real-time solutions will now be provided in English."))
                st.rerun()
    with l2:
        if st.button("🇮🇳 தமிழ் (Tamil)", key="btn_lang_ta", use_container_width=True, type="primary" if st.session_state.chat_lang == "tamil" else "secondary"):
            if st.session_state.chat_lang != "tamil":
                st.session_state.chat_lang = "tamil"
                if len(st.session_state.chat_history) <= 1:
                    st.session_state.chat_history = [
                        AIMessage(content=chatbot_helper.get_welcome_message(is_tamil=True))
                    ]
                else:
                    st.session_state.chat_history.append(AIMessage(content="மொழி **தமிழுக்கு** மாற்றப்பட்டது. அனைத்து தீர்வுகள் மற்றும் சட்ட ஆலோசனைகள் தமிழில் வழங்கப்படும்."))
                st.rerun()
    with l3:
        st.markdown(f"<div style='font-size: 0.75rem; color: #cbd5e1; padding-top: 6px;'>Active: <strong style='color: #f5d060;'>{'தமிழ் (Tamil)' if st.session_state.chat_lang == 'tamil' else 'English'}</strong></div>", unsafe_allow_html=True)
    with l4:
        if st.button("🔄 Reset", key="btn_reset_chat", use_container_width=True):
            st.session_state.chat_history = [
                AIMessage(content=chatbot_helper.get_welcome_message(is_tamil=(st.session_state.chat_lang == "tamil")))
            ]
            st.rerun()

    is_ta = (st.session_state.chat_lang == "tamil")

    # High Priority Complaint Authority Button (யாரிடம் புகார் செய்வது?)
    clicked_p = None
    if is_ta:
        complaint_label = "🚨 போலி நோட்டு வந்தால் யாரிடம் புகார் செய்வது? (காவல் துறை & வங்கி வழிகாட்டி)"
        complaint_prompt_val = "fake note vandha yaar kitta complaint pannanum"
    else:
        complaint_label = "🚨 Fake Note Received? Whom & Where To Complain? (Police & Bank Protocol)"
        complaint_prompt_val = "who to complain if fake note received rbi police reporting"

    if st.button(complaint_label, key="btn_complaint_top", use_container_width=True):
        clicked_p = complaint_prompt_val

    # Quick action prompt chips for real-world currency problems
    st.markdown(f"<div style='font-size: 0.72rem; color: #f5d060; margin: 4px 0 2px 0;'><strong>{'🚨 நடைமுறை பிரச்சனைகள் உடனடி தீர்வு:' if is_ta else '🚨 Real-World Currency Problems (Instant Solution):'}</strong></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🖊️ " + ("பேனா கிறுக்கல் நோட்டு" if is_ta else "Pen Mark Note"), key="btn_rt_pen", use_container_width=True):
            clicked_p = "notela pen ezhudhirukku selluma" if is_ta else "is pen written note legal tender"
        if st.button("🌊 " + ("துவைக்கப்பட்ட நோட்டு" if is_ta else "Washed / Wet Note"), key="btn_rt_wash", use_container_width=True):
            clicked_p = "washing machine-la thovachuten thanni nananjiruchu" if is_ta else "note washed in washing machine exchange"
        if st.button("🏪 " + ("5-நொடி சோதனை" if is_ta else "5-Sec Counter Test"), key="btn_rt_5s", use_container_width=True):
            clicked_p = "5-நொடி கல்லாப்பெட்டி சோதனை" if is_ta else "5-second shopkeeper counter test"
    with c2:
        if st.button("🩹 " + ("டேப் ஒட்டிய நோட்டு" if is_ta else "Cello-Taped Note"), key="btn_rt_tape", use_container_width=True):
            clicked_p = "rendaa kizhiji tape ottina note bank edukkuma" if is_ta else "can i exchange cello taped note in bank"
        if st.button("🧮 " + ("ரீபண்ட் கணக்கீடு (60%)" if is_ta else "Torn Note Calculator (60%)"), key="btn_rt_calc", use_container_width=True):
            clicked_p = "500 note 60% area kizhinjirukku refund evlo" if is_ta else "calculate refund for 60% area of 500 note"
        if st.button("🏧 " + ("ஏடிஎம் போலி நோட்டு" if is_ta else "ATM Fake Note"), key="btn_rt_atm", use_container_width=True):
            clicked_p = "ATM la fake note vandhuduchu what to do" if is_ta else "what to do if ATM gave counterfeit note"
    with c3:
        if st.button("🤡 " + ("பொம்மை பணம் (Toy Note)" if is_ta else "Children Bank Note"), key="btn_rt_toy", use_container_width=True):
            clicked_p = "change-la children bank note vandhuduchu" if is_ta else "received children bank toy note what to do"
        if st.button("🏛️ " + ("வங்கி மாற்ற மறுத்தால்" if is_ta else "Bank Refusal Rights"), key="btn_rt_refuse", use_container_width=True):
            clicked_p = "bank cashier note maatha mudiyadhu nu refuse panran" if is_ta else "bank cashier refused to exchange soiled note"
        if st.button("⚖️ " + ("போலீஸ் சட்ட பாதுகாப்பு" if is_ta else "BNS Police Rights"), key="btn_rt_bns", use_container_width=True):
            clicked_p = "will police arrest me for fake note bns sattam" if is_ta else "will police arrest me for fake note bns statutory protection"

    input_placeholder = "Ask about complaints, pen marks, washed notes, torn calculator, or in Tanglish..." if not is_ta else "புகார் யாரிடம் செய்வது, பேனா கிறுக்கல், நனைந்த நோட்டு, கிழிந்த நோட்டு பற்றி கேட்கவும்..."
    user_prompt = st.chat_input(input_placeholder)
    if clicked_p:
        user_prompt = clicked_p

    if user_prompt:
        st.session_state.chat_history.append(HumanMessage(content=user_prompt))
        with chat_box:
            with st.chat_message("user"):
                st.write(user_prompt)

        # Agent Execution Logic
        with chat_box:
            with st.chat_message("assistant", avatar="🛡️"):
                with st.spinner("Agent analyzing with forensic tools..."):
                    response_text = ""
                    api_key = g_engine._api_key or os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))

                    # Attempt LangChain Gemini Tool Calling Agent if API key is provided
                    if api_key and HAS_LANGCHAIN:
                        try:
                            active_model = os.getenv("GEMINI_MODEL", g_engine._active_model)
                            llm = ChatGoogleGenerativeAI(
                                model=active_model,
                                google_api_key=api_key,
                                temperature=0.2
                            )
                            
                            system_instruction = (
                                "You are the CurrencyGuard Senior Forensic Banknote Examiner and Indian Banking Law Specialist.\n"
                                "You have access to OpenCV, Dual-Stream CNN, and Hybrid RAG tools: check_optical_quality_and_blur, "
                                "rectify_and_enhance_banknote, dual_stream_cnn_classify, inspect_security_features, "
                                "predict_physical_dimensions, get_bns_and_rbi_legal_advisory, and rag_banknote_knowledge_retriever.\n"
                                f"Active Language Directive: Answer in {'TAMIL (தமிழ்)' if is_ta else 'ENGLISH'}.\n"
                                "Directives: Strictly cite the Bharatiya Nyaya Sanhita (BNS) 2023 (Sections 178-182) and RBI Master Direction 2025.\n"
                                f"Current Active Banknote Path: '{st.session_state.active_image_path}'"
                            )

                            agent = create_agent(
                                model=llm,
                                tools=ALL_FORENSIC_TOOLS,
                                system_prompt=system_instruction
                            )

                            result = agent.invoke({"messages": [HumanMessage(content=user_prompt)]})
                            if isinstance(result, dict) and "messages" in result:
                                response_text = result["messages"][-1].content
                            else:
                                response_text = str(result)
                        except Exception as agent_err:
                            response_text = None

                    # If no API key or agent error, use intelligent local forensic engine
                    if not response_text:
                        results = st.session_state.last_analysis_results
                        scan_ctx = {}
                        if results:
                            scan_ctx = {
                                "denomination": results.get("cnn", {}).get("denomination", {}).get("key", "500"),
                                "is_counterfeit": results.get("is_counterfeit", False),
                                "composite_score": results.get("cnn", {}).get("composite_cnn_authenticity_score", 85.0),
                                "dimensions": results.get("dimensions", {})
                            }

                        cb_resp = chatbot_helper.respond(user_prompt, context=scan_ctx, lang=st.session_state.chat_lang)
                        response_text = cb_resp.get("reply", "")

                    st.markdown(response_text)
                    st.session_state.chat_history.append(AIMessage(content=response_text))


# ============================================================================
# Bottom Section: Quick Diagnostic Matrix & Denomination Geometry
# ============================================================================
st.divider()
st.markdown("#### 📊 RBI महात्मा गांधी (Mahatma Gandhi) Series Geometric & Security Benchmark")
geo_cols = st.columns(7)
for idx, (dk, dv) in enumerate(INR_DENOMINATIONS.items()):
    with geo_cols[idx]:
        st.markdown(f"""
        <div style="background: rgba(15, 23, 42, 0.5); border: 1px solid rgba(212, 175, 55, 0.2); border-radius: 8px; padding: 8px; text-align: center;">
            <strong style="color: #f5d060;">₹{dk}</strong><br>
            <span style="font-size: 0.72rem; color: #94a3b8;">{dv['dimensions_mm']['width']}×{dv['dimensions_mm']['height']} mm</span><br>
            <span style="font-size: 0.65rem; color: #cbd5e1;">Ratio: {dv['aspect_ratio']}</span>
        </div>
        """, unsafe_allow_html=True)
