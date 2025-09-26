import os
import shutil
import httpx
import streamlit as st
import tempfile
import whisper
from gtts import gTTS
from audiorecorder import audiorecorder
from pydub import AudioSegment
from pydub.utils import which

# -------------------------------
# Ensure ffmpeg/ffprobe are visible to pydub (fixes FileNotFoundError: ffprobe)
# -------------------------------
# Prepend Homebrew bin to PATH for this process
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

# -------------------------------
# Backend API URL (default local)
# -------------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="FAQ Agent", page_icon="💬", layout="centered")
st.title("💬 Multi-Channel FAQ Agent (Chat + Voice)")

# -------------------------------
# Sidebar controls + debug info
# -------------------------------
with st.sidebar:
    st.markdown("### Session")
    if st.button("Start new session"):
        st.session_state.session_id = None
        st.session_state.messages = []
        st.session_state.last_audio_file = None
    st.divider()
    st.caption(f"API: {API_URL}")
    # helpful diagnostics for ffmpeg/ffprobe visibility
    st.caption(f"ffmpeg: {AudioSegment.converter or 'NOT FOUND'}")
    st.caption(f"ffprobe: {AudioSegment.ffprobe or 'NOT FOUND'}")

# -------------------------------
# Voice utilities
# -------------------------------
@st.cache_resource
def load_whisper():
    # "tiny" is fastest on CPU; switch to "base" if you want a bit more accuracy
    return whisper.load_model("tiny")

def transcribe_audio(file_path: str) -> str:
    model = load_whisper()
    result = model.transcribe(file_path)
    return result["text"].strip()

def text_to_speech(text: str) -> str:
    tts = gTTS(text=text, lang="en")
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_out.name)
    return tmp_out.name

# -------------------------------
# Session state
# -------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio_file" not in st.session_state:
    st.session_state.last_audio_file = None

# -------------------------------
# Show chat history
# -------------------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# -------------------------------
# Voice input (record button) — robust handling
# -------------------------------
st.markdown("### 🎙️ Voice Input")
audio = audiorecorder("Click to record", "Recording...")

prompt = None

# When user stops recording, the component returns audio bytes.
# Export once, stash path in session, and transcribe on next rerun to avoid loops.
if len(audio) > 0:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio.export(tmp.name, format="wav")
        st.session_state.last_audio_file = tmp.name
    st.success("Audio captured. Transcribing… (please wait)")

# If we have a captured file and we haven't created a prompt yet, transcribe it
if st.session_state.last_audio_file and prompt is None:
    try:
        prompt = transcribe_audio(st.session_state.last_audio_file)
        st.info(f"You said: {prompt}")
    except Exception as e:
        st.error(f"Transcription error: {e}")
        prompt = None
    finally:
        # Clear so we don't re-transcribe on every rerun
        st.session_state.last_audio_file = None

# -------------------------------
# Text input (fallback if no voice)
# -------------------------------
if not prompt:
    prompt = st.chat_input("Ask a question about your FAQs…")

# -------------------------------
# Send message to backend + reply
# -------------------------------
if prompt:
    # show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # send to backend
    with st.chat_message("assistant"):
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

            # update session + answer
            st.session_state.session_id = data.get("session_id", st.session_state.session_id)
            answer = data.get("answer", "")
            ctx = data.get("context", [])

            # show assistant answer
            st.markdown(answer)

            # play answer as audio
            try:
                audio_path = text_to_speech(answer)
                st.audio(audio_path, format="audio/mp3")
            except Exception as e:
                st.warning(f"TTS error: {e}")

            # show retrieval context
            if ctx:
                with st.expander("Show context"):
                    for i, c in enumerate(ctx, 1):
                        st.markdown(f"**Hit {i}:**\n\n{c}")

            st.session_state.messages.append({"role": "assistant", "content": answer})
