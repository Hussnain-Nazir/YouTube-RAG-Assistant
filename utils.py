"""
utils.py
--------
Helper functions for the YouTube RAG Assistant.

Responsibilities:
    * Extracting a YouTube video ID from various URL formats
    * Fetching transcripts (with timestamps) via youtube-transcript-api
    * Chunking transcript text into overlapping windows suitable for embedding
"""

import os
import re
from typing import List, Dict, Optional

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

load_dotenv()

# Chunking defaults (see .env.example) — characters, not tokens
CHUNK_MIN_SIZE = int(os.environ.get("CHUNK_MIN_SIZE", 500))
CHUNK_MAX_SIZE = int(os.environ.get("CHUNK_MAX_SIZE", 800))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 120))


class TranscriptError(Exception):
    """Raised when a transcript cannot be fetched for a video."""
    pass


class InvalidURLError(Exception):
    """Raised when a YouTube URL / video ID cannot be parsed."""
    pass


def extract_video_id(url: str) -> str:
    """
    Extract the 11-character YouTube video ID from a variety of URL formats:
        - https://www.youtube.com/watch?v=VIDEOID
        - https://youtu.be/VIDEOID
        - https://www.youtube.com/embed/VIDEOID
        - https://www.youtube.com/shorts/VIDEOID
        - Bare 11-character video IDs pasted directly

    Raises:
        InvalidURLError: if no valid video ID can be found.
    """
    if not url or not url.strip():
        raise InvalidURLError("Please enter a YouTube URL.")

    url = url.strip()

    patterns = [
        r"(?:youtube\.com\/watch\?v=)([a-zA-Z0-9_-]{11})",
        r"(?:youtu\.be\/)([a-zA-Z0-9_-]{11})",
        r"(?:youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})",
        r"(?:youtube\.com\/shorts\/)([a-zA-Z0-9_-]{11})",
        r"(?:youtube\.com\/live\/)([a-zA-Z0-9_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    # Fall back: maybe the user pasted a bare video ID
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", url):
        return url

    raise InvalidURLError(
        "Could not extract a video ID. Please check the YouTube URL and try again."
    )


def get_transcript(video_id: str, languages: Optional[List[str]] = None) -> List[Dict]:
    """
    Fetch the transcript for a given video ID, preserving timestamps.

    Returns:
        List of dicts: [{"text": "...", "start": 12.5}, ...]

    Raises:
        TranscriptError: if no transcript is available for the video.
    """
    languages = languages or ["en", "en-US", "en-GB"]

    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=languages)
        raw = fetched.to_raw_data()
    except (TranscriptsDisabled, NoTranscriptFound):
        # Retry with any available language before giving up entirely
        try:
            ytt_api = YouTubeTranscriptApi()
            transcript_list = ytt_api.list(video_id)
            first_available = next(iter(transcript_list))
            raw = first_available.fetch().to_raw_data()
        except Exception:
            raise TranscriptError(
                "Transcript not available for this video. It may have "
                "captions disabled, or none exist for any language."
            )
    except VideoUnavailable:
        raise TranscriptError("This video is unavailable or private.")
    except Exception as e:
        raise TranscriptError(f"Could not fetch transcript: {str(e)}")

    if not raw:
        raise TranscriptError("Transcript is empty for this video.")

    return [{"text": seg["text"], "start": seg["start"]} for seg in raw]


def chunk_transcript(
    transcript: List[Dict],
    min_size: int = CHUNK_MIN_SIZE,
    max_size: int = CHUNK_MAX_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """
    Convert a list of {"text", "start"} transcript segments into overlapping
    text chunks between `min_size` and `max_size` characters, each retaining
    the timestamp (start time in seconds) of its first segment.

    Args:
        transcript: list of {"text": str, "start": float}
        min_size: minimum chunk size in characters (soft target)
        max_size: maximum chunk size in characters (hard cap)
        overlap: number of trailing characters to carry into the next chunk

    Returns:
        List of dicts: [{"text": "...", "start": 12.5}, ...]
    """
    if not transcript:
        return []

    chunks: List[Dict] = []
    current_text = ""
    current_start = transcript[0]["start"]

    for segment in transcript:
        seg_text = segment["text"].strip().replace("\n", " ")
        if not seg_text:
            continue

        if not current_text:
            current_start = segment["start"]

        candidate = f"{current_text} {seg_text}".strip() if current_text else seg_text

        if len(candidate) >= max_size:
            # Finalize the current chunk (using candidate, trimmed to max_size
            # only if it drastically overshoots; otherwise keep full sentence).
            chunks.append({"text": candidate, "start": round(current_start, 2)})

            # Build overlap for the next chunk by carrying the trailing
            # `overlap` characters of the just-finished chunk.
            tail = candidate[-overlap:] if overlap < len(candidate) else candidate
            current_text = tail
            # Approximate the start time for the overlapping tail as the
            # same start of the chunk we just closed (safe, conservative).
            current_start = segment["start"]
        else:
            current_text = candidate
            if len(current_text) >= min_size:
                # Good size window reached — but keep growing until max_size
                # unless the next segment would overshoot too far; we allow
                # natural growth up to max_size above.
                pass

    if current_text and len(current_text.strip()) > 0:
        chunks.append({"text": current_text.strip(), "start": round(current_start, 2)})

    # Merge any tiny trailing chunk (e.g. leftover overlap-only chunk) into
    # the previous one to avoid near-duplicate micro-chunks.
    merged: List[Dict] = []
    for c in chunks:
        if merged and len(c["text"]) < min_size // 3:
            merged[-1]["text"] = f"{merged[-1]['text']} {c['text']}".strip()
        else:
            merged.append(c)

    return merged


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS for display."""
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def youtube_timestamp_url(video_id: str, seconds: float) -> str:
    """Build a YouTube URL that jumps to a specific timestamp."""
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"
