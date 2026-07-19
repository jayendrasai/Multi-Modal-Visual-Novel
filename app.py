"""Choose Your Own Adventure - Multi-Modal Visual Novel Engine.

Streamlit frontend and state coordinator. Integrates with the core
narrative engine and renders immersive glassmorphism card designs,
images, and audio narration.
"""

import io
import os
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import streamlit as st
import google.generativeai as genai
import PIL.Image

# Load local environment variables (for dev environments)
load_dotenv()

# Import the core engine
from engine import (
    NarrativeEngine,
    NarrativeEngineError,
    JSONValidationError,
    GeminiAPIError,
    fetch_story_image,
    generate_audio_narrative,
    logger
)

# -------------------------------------------------------------
# Phase 1: Configuration & Page Setup
# -------------------------------------------------------------

# Page Config
st.set_page_config(
    page_title="Multi-Modal Visual Novel",
    page_icon="📖",
    layout="centered"
)

# Load custom CSS to apply rich, immersive dark-mode visuals (Glassmorphism & animations)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

/* Global Fonts & Aesthetic overrides */
html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif;
    background: radial-gradient(circle at top right, #1a162b, #0d0b14);
    color: #e2e8f0;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: rgba(20, 16, 32, 0.95);
    border-right: 1px solid rgba(139, 92, 246, 0.2);
}

/* Main Container Card (Glassmorphism) */
.story-card {
    background: rgba(25, 20, 40, 0.45);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(139, 92, 246, 0.25);
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.story-card:hover {
    border-color: rgba(139, 92, 246, 0.5);
    transform: translateY(-2px);
}

/* Choice Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 14px 24px;
    font-weight: 600;
    font-size: 16px;
    width: 100%;
    text-align: left;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.25);
}

.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    transform: scale(1.02);
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4);
    border: none !important;
}

.stButton > button:active {
    transform: scale(0.98);
}

/* User Selection Display */
.user-choice-bubble {
    background: rgba(99, 102, 241, 0.15);
    border-left: 4px solid #6366f1;
    border-radius: 8px;
    padding: 12px 18px;
    margin: 16px 0;
    font-style: italic;
    font-weight: 500;
}

/* Typography styles */
.story-header {
    background: linear-gradient(135deg, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.5rem;
    margin-bottom: 8px;
}

.story-text {
    font-size: 1.15rem;
    line-height: 1.7;
    margin-bottom: 16px;
    color: #e2e8f0;
}

/* Decorative divider */
.story-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.4), transparent);
    margin: 20px 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Initialize NarrativeEngine using cached resource
@st.cache_resource
def get_narrative_engine() -> Optional[NarrativeEngine]:
    """Retrieves and caches the NarrativeEngine instance using the configured OpenRouter API Key.

    Returns:
        A NarrativeEngine instance or None if setup fails.
    """
    try:
        api_key = st.secrets.get("OPENROUTER_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None

    try:
        api_url = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
        model_name = os.getenv("STORY_MODEL", "google/gemini-2.0-flash-exp:free")
        # Construct and configure engine
        return NarrativeEngine(api_key=api_key, model_name=model_name, api_url=api_url)
    except Exception as err:
        logger.error(f"Error instantiating NarrativeEngine: {str(err)}")
        return None


engine = get_narrative_engine()

# -------------------------------------------------------------
# Session State Initialization
# -------------------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []
if "started" not in st.session_state:
    st.session_state.started = False
if "chat_session" not in st.session_state:
    st.session_state.chat_session = None

# -------------------------------------------------------------
# Sidebar Configurations
# -------------------------------------------------------------

st.sidebar.title("🎬 Story Settings")
st.sidebar.markdown("Customize your visual novel's tone, direction, and style.")

# Genre selection
GENRES = ["Cyberpunk", "Fantasy", "Sci-Fi", "Horror", "Steampunk", "Noir Mystery"]
story_genre = st.sidebar.selectbox(
    "Choose Story Genre",
    options=GENRES,
    index=0,
    disabled=st.session_state.started
)

# Art Style selection
ART_STYLES = ["Anime Sketch", "Digital Art / Synthwave", "Oil Painting", "Realistic Cinematic", "Watercolor Illustration"]
art_style = st.sidebar.selectbox(
    "Choose Visual Art Style",
    options=ART_STYLES,
    index=1,
    disabled=st.session_state.started
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Core Orchestrations:**\n"
    "- 🧠 **Google Gemini** (Story generation)\n"
    "- 🎨 **Pollinations.ai** (AI visual context)\n"
    "- 🔊 **Google TTS** (Voice narrative)"
)

# -------------------------------------------------------------
# Helper Generation & Turn Handling Functions
# -------------------------------------------------------------

def process_turn(choice_text: str) -> None:
    """Sends the user's choice to Gemini and processes the response to create a new story turn.

    Args:
        choice_text: The action/choice selected by the user.
    """
    if not engine or not st.session_state.chat_session:
        st.error("Engine or Chat Session not initialized properly.")
        return

    # Add the player's choice to narrative history logs
    st.session_state.history.append({
        "role": "user",
        "text": choice_text
    })

    # Prepare placeholder for visual loading indicators
    with st.spinner("Writing the next page..."):
        try:
            # 1. Generate text narrative and options
            data = engine.send_message(st.session_state.chat_session, choice_text)
            story_text = data["story_text"]
            image_prompt = data["image_prompt"]
            options = data["options"]

            # 2. Call external media generators (Visual & Audio)
            # Fetch image (Failure defaults to None, alerts user)
            image_obj = fetch_story_image(image_prompt)
            if not image_obj:
                st.toast("🖼️ Image server is busy, skipping visual...")

            # Generate audio narrator bytes (Failure defaults to None)
            audio_bytes = generate_audio_narrative(story_text)
            if not audio_bytes:
                st.toast("🔊 Audio generation failed...")

            # Append the completed turn payload to local session history
            st.session_state.history.append({
                "role": "assistant",
                "story": story_text,
                "image": image_obj,
                "audio": audio_bytes,
                "options": options
            })

        except JSONValidationError as err:
            logger.error(f"Structured response extraction failed: {str(err)}")
            st.toast("⚠️ Response format anomaly. Attempting recovery...")
            
            # Send corrective feedback to Gemini to self-correct
            recovery_prompt = (
                "CRITICAL ERROR: Your previous response was not properly formatted JSON or did not conform "
                "to the requested schema. Please re-generate the current turn. You MUST return valid JSON "
                "with exactly keys: 'story_text', 'image_prompt', 'options'. Do NOT return markdown "
                "wrappers or additional explanation text."
            )
            try:
                data = engine.send_message(st.session_state.chat_session, recovery_prompt)
                image_obj = fetch_story_image(data["image_prompt"])
                audio_bytes = generate_audio_narrative(data["story_text"])
                
                st.session_state.history.append({
                    "role": "assistant",
                    "story": data["story_text"],
                    "image": image_obj,
                    "audio": audio_bytes,
                    "options": data["options"]
                })
            except Exception as nested_err:
                logger.error(f"Fallback recovery failed: {str(nested_err)}")
                st.error("The story engine encountered an unrecoverable format error. Please reset and try again.")
        
        except GeminiAPIError as err:
            logger.error(f"Gemini API failure during turn generation: {str(err)}")
            st.error(f"Story generation failed: {str(err)}")
        except Exception as err:
            logger.error(f"Unexpected error: {str(err)}")
            st.error("An unexpected error occurred during turn processing.")


def initialize_adventure() -> None:
    """Initializes the game state and generates the opening scene."""
    if not engine:
        st.error("Engine configuration issue. Make sure OPENROUTER_API_KEY is configured.")
        return

    # Start chat and generate opening scene
    st.session_state.chat_session = engine.start_chat_session()
    
    # Formulate starting instruction prompt
    init_prompt = engine.get_initial_system_prompt(story_genre, art_style)
    
    with st.spinner("Conceiving the opening act..."):
        try:
            data = engine.send_message(st.session_state.chat_session, init_prompt)
            
            # Retrieve visuals and audio
            image_obj = fetch_story_image(data["image_prompt"])
            if not image_obj:
                st.toast("🖼️ Image server is busy, skipping visual...")
            
            audio_bytes = generate_audio_narrative(data["story_text"])
            if not audio_bytes:
                st.toast("🔊 Audio generation failed...")

            # Store the initial assistant turn
            st.session_state.history = [{
                "role": "assistant",
                "story": data["story_text"],
                "image": image_obj,
                "audio": audio_bytes,
                "options": data["options"]
            }]
            st.session_state.started = True
            
        except Exception as err:
            logger.error(f"Failed to start story: {str(err)}")
            st.error(f"Initialization Failed: {str(err)}")

# -------------------------------------------------------------
# Main Visual Novel Layout
# -------------------------------------------------------------

# Render app header
st.markdown('<div class="story-header">📖 Multi-Modal Visual Novel</div>', unsafe_allow_html=True)
st.markdown("Orchestrating Gemini text, Pollinations art, and gTTS audio in real-time.")

# API Key Validation Message (Prompt user if missing)
if not engine:
    st.warning(
        "🔑 **API Key Missing**: Please set the `OPENROUTER_API_KEY` environment variable "
        "or add it to your Streamlit secrets (`.streamlit/secrets.toml`)."
    )
    st.stop()

# Game Flow Routing
if not st.session_state.started:
    # Render Intro and Start Options
    st.markdown(
        '<div class="story-card">'
        '<div class="story-text">'
        "Welcome to the Multi-Modal Narrative Sandbox. "
        "Select your preferred genre and art style from the sidebar, then click "
        "the button below to generate your initial world prompt, visual frame, and narration."
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )
    
    if st.button("Begin Adventure 🚀", key="btn_start_adventure"):
        initialize_adventure()
        st.rerun()

else:
    # 1. Render Chronological Story logs
    for idx, turn in enumerate(st.session_state.history):
        if turn["role"] == "user":
            st.markdown(
                f'<div class="user-choice-bubble">🧭 Player choice: <b>{turn["text"]}</b></div>',
                unsafe_allow_html=True
            )
        elif turn["role"] == "assistant":
            # Glassmorphism container card for the turn
            st.markdown('<div class="story-card">', unsafe_allow_html=True)
            
            # Visual Scene Image
            if turn.get("image"):
                st.image(turn["image"], use_container_width=True, caption=f"Style: {art_style}")
            
            # Story Narrative Text
            st.markdown(f'<div class="story-text">{turn["story"]}</div>', unsafe_allow_html=True)
            
            # Narrator Audio Player
            if turn.get("audio"):
                st.audio(turn["audio"], format="audio/mp3")
                
            st.markdown('</div>', unsafe_allow_html=True)

    # 2. Render choice options for the LATEST turn
    latest_turn = st.session_state.history[-1]
    if latest_turn["role"] == "assistant" and latest_turn.get("options"):
        st.markdown('<div class="story-divider"></div>', unsafe_allow_html=True)
        st.write("#### 🧭 What will you do next?")
        
        # Display options side-by-side or stacked cleanly
        options = latest_turn["options"]
        
        # We loop and create buttons using unique keys to prevent streamlit rerun collisions
        for opt_idx, option in enumerate(options):
            # To avoid key collision we combine the history length and index
            button_key = f"opt_btn_{len(st.session_state.history)}_{opt_idx}"
            if st.button(option, key=button_key):
                process_turn(option)
                st.rerun()

    # Reset Option
    st.sidebar.divider()
    if st.sidebar.button("Restart Story 🔄", key="btn_reset_story"):
        st.session_state.history = []
        st.session_state.started = False
        st.session_state.chat_session = None
        st.rerun()
