"""
app.py
------
Streamlit UI for the YouTube RAG Assistant.

The video is processed from the sidebar; the main area is a real chat interface for asking questions about
it, grounded strictly in the transcript content.

Run with:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from utils import extract_video_id, InvalidURLError, TranscriptError, format_timestamp, youtube_timestamp_url
from rag_pipeline import (
    configure_gemini,
    process_video,
    answer_question,
    RAGError,
    GEMINI_CHAT_MODEL,
    GEMINI_EMBEDDING_MODEL,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="YouTube RAG Assistant",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS - red & white minimalist dashboard theme
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
    :root {
        --primary-red: #FF3B3B;
        --primary-red-dark: #E02020;
        --bg-white: #FFFFFF;
        --accent-gray: #F2F3F5;
        --border-gray: #E5E7EB;
        --text-dark: #1A1A1A;
        --text-muted: #6B7280;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    .main {
        background-color: var(--bg-white);
    }

    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }

    /* Header */
    .app-header {
        text-align: center;
        margin-bottom: 1.2rem;
    }
    .app-header h1 {
        color: var(--primary-red);
        font-weight: 800;
        font-size: 1.9rem;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    .app-header p {
        color: var(--text-muted);
        font-size: 0.95rem;
        margin-top: 0;
    }

    /* Sidebar brand */
    .sidebar-brand {
        font-weight: 800;
        font-size: 1.15rem;
        color: var(--primary-red);
        margin-bottom: 0.1rem;
    }

    /* Buttons */
    div.stButton > button {
        background-color: var(--primary-red);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.15s ease-in-out;
        box-shadow: 0 2px 6px rgba(255, 59, 59, 0.25);
    }
    div.stButton > button:hover {
        background-color: var(--primary-red-dark);
        box-shadow: 0 4px 12px rgba(255, 59, 59, 0.35);
        transform: translateY(-1px);
    }
    div.stButton > button:disabled {
        background-color: var(--border-gray);
        color: var(--text-muted);
        box-shadow: none;
        transform: none;
    }

    /* Text inputs */
    div.stTextInput > div > div > input {
        border-radius: 10px;
        border: 1px solid var(--border-gray);
        padding: 0.6rem 0.8rem;
    }
    div.stTextInput > div > div > input:focus {
        border-color: var(--primary-red);
        box-shadow: 0 0 0 1px var(--primary-red);
    }

    /* Source chips */
    .source-chip {
        display: inline-block;
        background-color: white;
        border: 1px solid var(--border-gray);
        border-radius: 8px;
        padding: 0.4rem 0.7rem;
        margin: 0.25rem 0.3rem 0.25rem 0;
        font-size: 0.85rem;
        color: var(--text-muted);
    }
    .source-chip a {
        color: var(--primary-red-dark);
        text-decoration: none;
        font-weight: 600;
    }

    /* Badges */
    .status-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-success {
        background-color: #E7F7EC;
        color: #1E9E4A;
    }
    .badge-cached {
        background-color: #FFF2E5;
        color: #C9760A;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid var(--border-gray);
        margin: 1.2rem 0;
    }

    /* Video thumbnail in sidebar */
    .video-thumbnail {
        width: 100%;
        border-radius: 12px;
        margin-bottom: 0.6rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
    }

    /* Debug panel */
    .debug-chunk {
        background-color: white;
        border: 1px dashed var(--border-gray);
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: var(--text-muted);
    }

    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 0.3rem 0.2rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "video_processed" not in st.session_state:
    st.session_state.video_processed = False
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"question", "answer", "sources"}
if "last_status" not in st.session_state:
    st.session_state.last_status = None

api_key_input = os.environ.get("GEMINI_API_KEY", "")


def render_source_chips(sources):
    chips_html = "".join(
        f'<span class="source-chip">⏱ <a href="{youtube_timestamp_url(st.session_state.video_id, s["timestamp"])}" '
        f'target="_blank">{format_timestamp(s["timestamp"])}</a></span>'
        for s in sources
    )
    st.markdown(chips_html, unsafe_allow_html=True)


def render_debug_chunks(sources):
    with st.expander("Debug: retrieved chunks"):
        for s in sources:
            st.markdown(
                f'<div class="debug-chunk"><b>[{format_timestamp(s["timestamp"])}]</b> {s["text"]}</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Sidebar - video processing, about, tips
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="sidebar-brand">YouTube RAG Assistant</div>', unsafe_allow_html=True)
    st.caption("Chat with any YouTube video - answers are grounded strictly in its transcript.")

    st.markdown("---")

    if st.session_state.video_processed:
        thumbnail_url = f"https://img.youtube.com/vi/{st.session_state.video_id}/hqdefault.jpg"
        st.markdown(f'<img class="video-thumbnail" src="{thumbnail_url}">', unsafe_allow_html=True)

        status = st.session_state.last_status or {}
        if status.get("status") == "cached":
            st.markdown(
                f'<span class="status-badge badge-cached">Cached - {status.get("chunk_count", 0)} chunks</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<span class="status-badge badge-success">Processed - {status.get("chunk_count", 0)} chunks</span>',
                unsafe_allow_html=True,
            )
        st.caption(f"Video ID: `{st.session_state.video_id}`")

        if st.button("Process a new video", use_container_width=True):
            st.session_state.video_processed = False
            st.session_state.video_id = None
            st.session_state.chat_history = []
            st.session_state.last_status = None
            st.rerun()
    else:
        video_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
        process_clicked = st.button("Process Video", use_container_width=True)

        if process_clicked:
            if not api_key_input:
                st.error("GEMINI_API_KEY is not set. Add it to your .env file (see .env.example) and restart the app.")
            else:
                try:
                    with st.spinner("Extracting video ID and fetching transcript..."):
                        video_id = extract_video_id(video_url)
                        configure_gemini(api_key_input)

                    with st.spinner("Chunking transcript and generating embeddings..."):
                        result = process_video(video_id)

                    st.session_state.video_processed = True
                    st.session_state.video_id = video_id
                    st.session_state.chat_history = []
                    st.session_state.last_status = result
                    st.rerun()

                except InvalidURLError as e:
                    st.error(f"{str(e)}")
                except TranscriptError as e:
                    st.error(f"{str(e)}")
                except RAGError as e:
                    st.error(f"{str(e)}")
                except Exception as e:
                    st.error(f"Unexpected error: {str(e)}")

    st.markdown("---")
    st.markdown("### Tips")
    st.markdown(
        "- Paste any YouTube URL that has captions\n"
        "- Ask follow-up questions - the video stays cached\n"
        "- Click a timestamp chip to jump to that moment"
    )

    st.markdown("---")
    show_debug = st.checkbox("Show debug info", value=False)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="app-header">
        <h1>YouTube RAG Assistant</h1>
        <p>Chat with any YouTube video</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------

if not st.session_state.chat_history:
    if st.session_state.video_processed:
        st.info("Video ready - ask your first question below.")
    else:
        st.info("Paste a YouTube link in the sidebar to get started.")

for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.markdown(entry["answer"])
        if entry["sources"]:
            render_source_chips(entry["sources"])
            if show_debug:
                render_debug_chunks(entry["sources"])

prompt = st.chat_input(
    "Ask a question about the video..." if st.session_state.video_processed else "Process a video in the sidebar first...",
    disabled=not st.session_state.video_processed,
)

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving relevant transcript chunks and generating answer..."):
                result = answer_question(prompt, st.session_state.video_id)
            st.markdown(result["answer"])
            if result["sources"]:
                render_source_chips(result["sources"])
                if show_debug:
                    render_debug_chunks(result["sources"])
            st.session_state.chat_history.append({
                "question": prompt,
                "answer": result["answer"],
                "sources": result["sources"],
            })
        except RAGError as e:
            st.markdown(f"{str(e)}")
        except Exception as e:
            st.markdown(f"Unexpected error: {str(e)}")
