"""
rag_pipeline.py
---------------
Core RAG (Retrieval-Augmented Generation) logic for the YouTube RAG Assistant.

Responsibilities:
    * Generating embeddings via the Gemini embedding model
    * Storing/retrieving chunks in a persistent ChromaDB collection
    * Preventing duplicate processing of the same video
    * Retrieving the most relevant chunks for a user query
    * Generating a grounded answer via Gemini, strictly from retrieved context

All tunables below are read from environment variables (see .env.example),
falling back to sensible defaults if unset.

Uses the current `google-genai` SDK (the older `google-generativeai` package
has been fully deprecated by Google and no longer receives updates).
"""

import logging
import os
import time
from typing import List, Dict, Optional

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

from utils import chunk_transcript, get_transcript  # noqa: F401 (re-exported for app.py convenience)

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration (env-driven — see .env.example)
# ---------------------------------------------------------------------------

GEMINI_CHAT_MODEL = os.environ.get("MODEL_NAME", "gemini-3.6-flash")
GEMINI_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")

CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "youtube_transcripts")

EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", 10))
RETRIEVAL_TOP_K = int(os.environ.get("TOP_K", 4))
EMBED_RETRY_ATTEMPTS = int(os.environ.get("GEMINI_MAX_RETRIES", 3))
EMBED_RETRY_BACKOFF_SECONDS = int(os.environ.get("GEMINI_RETRY_BACKOFF_SECONDS", 2))
GEMINI_REQUEST_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_REQUEST_TIMEOUT_SECONDS", 30))

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Module-level client, initialized via configure_gemini()
_client: Optional["genai.Client"] = None


class RAGError(Exception):
    """Generic error raised by the RAG pipeline (embedding / generation / storage)."""
    pass


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def configure_gemini(api_key: str) -> None:
    """Configure the Gemini client with the provided API key."""
    global _client
    if not api_key:
        raise RAGError("Gemini API key is missing. Please set GEMINI_API_KEY in your .env file.")
    _client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_REQUEST_TIMEOUT_SECONDS * 1000),  # ms
    )
    logger.info("Gemini client configured (chat=%s, embedding=%s)", GEMINI_CHAT_MODEL, GEMINI_EMBEDDING_MODEL)


def _get_client() -> "genai.Client":
    if _client is None:
        raise RAGError("Gemini client not configured. Call configure_gemini(api_key) first.")
    return _client


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client rooted at CHROMA_PERSIST_DIR."""
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def get_collection(client: chromadb.PersistentClient):
    """Get or create the single shared collection used for all videos."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """
    Generate a single embedding vector for a piece of text using the Gemini
    embedding model.

    Args:
        text: the text to embed
        task_type: "RETRIEVAL_DOCUMENT" for stored chunks,
                    "RETRIEVAL_QUERY" for user questions

    Returns:
        A list of floats representing the embedding vector.
    """
    client = _get_client()
    last_err = None
    for attempt in range(1, EMBED_RETRY_ATTEMPTS + 1):
        try:
            result = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return result.embeddings[0].values
        except Exception as e:
            last_err = e
            if attempt < EMBED_RETRY_ATTEMPTS:
                logger.warning("Embedding attempt %d/%d failed: %s", attempt, EMBED_RETRY_ATTEMPTS, e)
                time.sleep(EMBED_RETRY_BACKOFF_SECONDS * attempt)
    raise RAGError(f"Failed to generate embedding after {EMBED_RETRY_ATTEMPTS} attempts: {last_err}")


def generate_embeddings_batch(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    """
    Generate embeddings for a list of texts, batching requests to minimize
    API call overhead, and gracefully falling back to one-by-one calls if a
    batch request fails.
    """
    client = _get_client()
    embeddings: List[List[float]] = []

    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[i : i + EMBEDDING_BATCH_SIZE]
        try:
            # A single request can embed a list of contents in one call.
            result = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            embeddings.extend([e.values for e in result.embeddings])
        except Exception:
            # Fallback: embed one at a time for this batch
            for text in batch:
                embeddings.append(generate_embedding(text, task_type=task_type))

    return embeddings


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def video_already_processed(video_id: str) -> bool:
    """Check whether chunks for this video already exist in ChromaDB."""
    client = get_chroma_client()
    collection = get_collection(client)
    existing = collection.get(where={"video_id": video_id}, limit=1)
    return len(existing.get("ids", [])) > 0


def store_chunks_in_chroma(chunks: List[Dict], video_id: str) -> int:
    """
    Embed and store transcript chunks in ChromaDB, tagged with video_id and
    timestamp metadata. Skips storage entirely if the video was already
    processed (duplicate prevention).

    Args:
        chunks: [{"text": str, "start": float}, ...]
        video_id: the YouTube video ID these chunks belong to

    Returns:
        Number of chunks newly stored (0 if the video was already processed).
    """
    if video_already_processed(video_id):
        return 0

    if not chunks:
        raise RAGError("No chunks to store — transcript may be empty.")

    client = get_chroma_client()
    collection = get_collection(client)

    texts = [c["text"] for c in chunks]
    embeddings = generate_embeddings_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    ids = [f"{video_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"video_id": video_id, "timestamp": c["start"]} for c in chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return len(chunks)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(query: str, video_id: str, top_k: int = RETRIEVAL_TOP_K) -> List[Dict]:
    """
    Embed the user query and retrieve the top-k most relevant chunks for the
    given video from ChromaDB.

    Returns:
        List of dicts: [{"text": str, "timestamp": float, "distance": float}, ...]
    """
    if not query or not query.strip():
        raise RAGError("Query cannot be empty.")

    client = get_chroma_client()
    collection = get_collection(client)

    query_embedding = generate_embedding(query, task_type="RETRIEVAL_QUERY")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"video_id": video_id},
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0] if results.get("distances") else [None] * len(documents)

    chunks = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        chunks.append({
            "text": doc,
            "timestamp": meta.get("timestamp", 0),
            "distance": dist,
        })

    return chunks


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

ANSWER_SYSTEM_PROMPT = """You are a precise assistant that answers questions about a YouTube video using ONLY the transcript excerpts provided as context.

Rules:
1. Answer strictly using information found in the context below. Do not use outside knowledge.
2. If the answer is not present in the context, respond exactly with: "Not found in the video"
3. Keep answers concise and clear (2-5 sentences unless the question requires a list).
4. Do not mention "the context" or "the transcript" in your answer — just answer naturally as if you watched the video.
"""


def generate_answer(context: str, query: str) -> str:
    """
    Generate a grounded answer to `query` using only `context` via the Gemini
    chat model.

    Args:
        context: concatenated relevant transcript chunks
        query: the user's question

    Returns:
        The generated answer text.
    """
    if not context or not context.strip():
        return "Not found in the video"

    client = _get_client()

    prompt = f"Context from video transcript:\n\"\"\"\n{context}\n\"\"\"\n\nQuestion: {query}\n\nAnswer:"

    try:
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ANSWER_SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=512,
            ),
        )
        answer = (response.text or "").strip()
        return answer if answer else "Not found in the video"
    except Exception as e:
        raise RAGError(f"Gemini generation failed: {str(e)}")


# ---------------------------------------------------------------------------
# High-level orchestration helpers (used directly by app.py)
# ---------------------------------------------------------------------------

def process_video(video_id: str) -> Dict:
    """
    Full pipeline for a new video: fetch transcript -> chunk -> embed -> store.
    Skips work if the video was already processed.

    Returns:
        {"status": "processed" | "cached", "chunk_count": int}
    """
    if video_already_processed(video_id):
        client = get_chroma_client()
        collection = get_collection(client)
        existing = collection.get(where={"video_id": video_id})
        logger.info("Video %s already processed, using cache (%d chunks)", video_id, len(existing.get("ids", [])))
        return {"status": "cached", "chunk_count": len(existing.get("ids", []))}

    logger.info("Processing new video %s", video_id)
    transcript = get_transcript(video_id)
    chunks = chunk_transcript(transcript)
    stored_count = store_chunks_in_chroma(chunks, video_id)
    return {"status": "processed", "chunk_count": stored_count}


def answer_question(query: str, video_id: str, top_k: int = RETRIEVAL_TOP_K) -> Dict:
    """
    Full pipeline for answering a question: retrieve -> build context -> generate.

    Returns:
        {"answer": str, "sources": [{"text": str, "timestamp": float}, ...]}
    """
    chunks = retrieve_relevant_chunks(query, video_id, top_k=top_k)

    if not chunks:
        return {"answer": "Not found in the video", "sources": []}

    context = "\n\n".join(
        f"[{c['timestamp']:.1f}s] {c['text']}" for c in chunks
    )

    answer = generate_answer(context, query)

    sources = [{"text": c["text"], "timestamp": c["timestamp"]} for c in chunks]
    return {"answer": answer, "sources": sources}
