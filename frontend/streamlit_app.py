# frontend/streamlit_app.py

import os
import io
import time
import shutil
import httpx
import tempfile
import streamlit as st
from typing import Optional

# Audio / Voice deps
import whisper
from gtts import gTTS
from audiorecorder import audiorecorder
from pydub import AudioSegment
from pydub.utils import which

# ================================
# Ensure ffmpeg/ffprobe are visible to pydub (fixes FileNotFoundError: ffprobe)
# ================================
# Prepend Homebrew bin to PATH for this process (macOS ARM default)
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "")

FFMPEG_PATH = "/opt/homebrew/bin/ffmpeg"
FFPROBE_PATH = "/opt/homebrew/bin/ffprobe"

# Fallback to auto-detect if not at the expected path
if not os.path.exists(FFMPEG_PATH):
    FFMPEG_PATH = shutil.which("ffmpeg") or ""
if not os.path.exists(FFPROBE_PATH):
    FFPROBE_PATH = shutil.which("ffprobe") or ""

AudioSegment.converter = FFMPEG_PATH
AudioSegment.ffprobe = FFPROBE_PATH

# ================================
# Config
# ================================
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="FAQ Agent", page_icon="💬", layout="centered")
st.title("💬 Multi-Channel FAQ Agent (Chat + Voice)")

# ================================
# Minimal styling (chat bubbles)
# ================================
st.markdown(
    """
<style>
.chat-wrap { width: 100%; max-width: 780px; margin: 0 auto; }
.user-bubble {
    background-color: #e8f2ff; color: #0b3d91;
    padding: 10px 14px; border-radius: 14px; margin: 6px 0;
    display: inline-block; max-width: 90%;
}
.assistant-bubble {
    background-color: #f5f5f5; color: #222;
    padding: 10px 14px; border-radius: 14px; margin: 6px 0;
    display: inline-block; max-width: 90%;
}
.meta { color: #999; font-size: 12px; }
</style>
""",
    unsafe_allow_html=True,
)

# ================================
# Sidebar
# ================================
with st.sidebar:
    st.subheader("Session")
    if st.button("Start new session"):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.session_state.last_audio_file = None
        st.session_state.last_transcript = None
        st.success("New session started.")

    st.divider()
    st.caption(f"API: {API_URL}")
    st.caption(f"ffmpeg: {AudioSegment.converter or 'NOT FOUND'}")
    st.caption(f"ffprobe: {AudioSegment.ffprobe or 'NOT FOUND'}")

    st.divider()
    st.subheader("Voice Settings")
    # English-optimized models → better accuracy than generic tiny/base
    whisper_size = st.selectbox(
        "Whisper model",
        ["base.en", "small.en"],  # base.en default; small.en = more accurate, slower
        index=0,
        help="Use 'small.en' if accuracy is still poor and your machine can handle it."
    )
    auto_tts = st.checkbox("Auto-play TTS for answers", value=False)

# ================================
# Session state
# ================================
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio_file" not in st.session_state:
    st.session_state.last_audio_file = None
if "last_transcript" not in st.session_state:
    st.session_state.last_transcript = None

# ================================
# Voice helpers
# ================================
@st.cache_resource(show_spinner=False)
def load_whisper(model_size: str = "base.en"):
    return whisper.load_model(model_size)

def save_wav_16k_mono(raw_audio: AudioSegment, suffix: str = ".wav") -> str:
    """
    Normalize recorded audio for Whisper:
    - 16 kHz sample rate
    - mono channel
    - 16-bit sample width
    """
    audio = raw_audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    audio.export(tmp.name, format="wav")
    return tmp.name

def transcribe_audio(file_path: str, model_size: str = "base.en") -> str:
    model = load_whisper(model_size)
    # fp16=False for CPU; assume English for better decoding; reduce randomness
    result = model.transcribe(
        file_path,
        task="transcribe",
        language="en",
        fp16=False,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return (result.get("text") or "").strip()

@st.cache_data(show_spinner=False)
def tts_bytes_cache(text: str) -> bytes:
    """Cache gTTS output for identical text to avoid regenerating audio."""
    buf = io.BytesIO()
    gTTS(text=text, lang="en").write_to_fp(buf)
    buf.seek(0)
    return buf.read()

def render_message(role: str, content: str):
    if role == "user":
        st.markdown(f"<div class='chat-wrap'><div class='user-bubble'>{content}</div></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat-wrap'><div class='assistant-bubble'>{content}</div></div>", unsafe_allow_html=True)

# ================================
# Render history
# ================================
for msg in st.session_state.messages:
    render_message(msg["role"], msg["content"])

# ================================
# Voice input (record button) — robust flow
# ================================
st.markdown("### 🎙️ Voice Input")
audio = audiorecorder("Click to record", "Recording...")

prompt: Optional[str] = None

# When user stops recording, component returns audio data (len(audio) > 0).
# Export once, normalize to 16k/mono/16-bit → store path → transcribe next rerun.
if len(audio) > 0:
    try:
        wav_path = save_wav_16k_mono(audio)
        st.session_state.last_audio_file = wav_path
        st.toast("Audio captured. Transcribing…", icon="🎙️")
    except Exception as e:
        st.error(f"Audio processing error: {e}")

# If we have a captured file and no transcript yet, transcribe it
if st.session_state.last_audio_file and st.session_state.last_transcript is None:
    try:
        text = transcribe_audio(st.session_state.last_audio_file, model_size=whisper_size)
        st.session_state.last_transcript = text if text else ""
    except Exception as e:
        st.error(f"Transcription error: {e}")
        st.session_state.last_transcript = ""
    finally:
        # Clear the file path so we don't reprocess
        st.session_state.last_audio_file = None

# If we have a transcript from voice, show it and use it as prompt
if st.session_state.last_transcript:
    st.info(f"**You said:** {st.session_state.last_transcript}")
    prompt = st.session_state.last_transcript
    # Clear so it won't re-use on next rerun
    st.session_state.last_transcript = None

# ================================
# Text input (fallback if no voice)
# ================================
if not prompt:
    prompt = st.chat_input("Ask a question about your FAQs…")

# ================================
# Send message to backend + reply
# ================================
if prompt:
    # show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message("user", prompt)

    # call backend
    with st.spinner("Thinking…"):
        payload = {"session_id": st.session_state.session_id, "message": prompt}
        try:
            with httpx.Client(timeout=60) as client:
                r = client.post(f"{API_URL}/chat/", json=payload)
                r.raise_for_status()
                data = r.json()
        except Exception as e:
            st.error(f"Backend error: {e}")
            data = {"answer": "(backend error)", "context": [], "session_id": None}

    st.session_state.session_id = data.get("session_id", st.session_state.session_id)
    answer = data.get("answer", "") or ""
    ctx = data.get("context", []) or []

    # render assistant message
    render_message("assistant", answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    # TTS: on-demand button or auto-play
    if auto_tts:
        try:
            audio_bytes = tts_bytes_cache(answer)
            st.audio(audio_bytes, format="audio/mp3")
        except Exception as e:
            st.warning(f"TTS error: {e}")
    else:
        col1, col2 = st.columns([1, 5])
        with col1:
            play = st.button("🔊 Play answer", key=f"play_{len(st.session_state.messages)}")
        if play:
            try:
                audio_bytes = tts_bytes_cache(answer)
                st.audio(audio_bytes, format="audio/mp3")
            except Exception as e:
                st.warning(f"TTS error: {e}")

    # retrieval context
    if ctx:
        with st.expander("Show context (retrieved passages)"):
            for i, c in enumerate(ctx, 1):
                st.markdown(f"**Hit {i}:**\n\n{c}")
