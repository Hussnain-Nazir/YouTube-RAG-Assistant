# YouTube RAG Assistant

Chat with any YouTube video. Paste a URL, and ask questions - answers are generated
strictly from the video's transcript using Retrieval-Augmented Generation (RAG),
Gemini, and ChromaDB.

---

## Tech Stack

| Layer            | Tool                                   |
|------------------|-----------------------------------------|
| UI               | Streamlit (custom red/white theme)      |
| LLM              | Gemini (`gemini-embedding-001` embeds, `gemini-3.6-flash` chats - configurable) |
| Vector Database  | ChromaDB (persistent, local)             |
| Transcript API   | `youtube-transcript-api`                 |
| Config           | `python-dotenv` (loads `.env`)           |

> **Model name note:** model IDs live in `.env`, not hardcoded in the code.
> Google occasionally renames or retires models - if you get a "model not
> found" error, check [ai.google.dev/models](https://ai.google.dev/models)
> for the current equivalent and update `MODEL_NAME` / `EMBEDDING_MODEL` in
> `.env`. No code changes needed.

---

## File Structure

```
YouTube-RAG-Assistant/
├── app.py               # Streamlit UI
├── rag_pipeline.py      # RAG logic: embeddings, ChromaDB, retrieval, generation
├── utils.py             # Helpers: video ID extraction, transcript fetch, chunking
├── chroma_db/           # Persistent vector store (created automatically)
├── .env.example         # Template for required environment variables
├── .env                 # Your local API key (gitignored, not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone / copy the project files

Place `app.py`, `rag_pipeline.py`, `utils.py`, and `requirements.txt` in the same
directory.

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your environment

Go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and create
a free API key.

Copy the example env file and fill in your key:

```bash
cp .env.example .env
```

Then edit `.env` and set at minimum:

```
GEMINI_API_KEY=your-api-key-here
```

The app loads this automatically via `python-dotenv` on startup - there's no
API key field in the UI, so nothing sensitive is typed or displayed in the app.

Every other setting has a working default, but all of them are tunable without
touching code:

| Variable                         | Default                 | What it controls                                  |
|-----------------------------------|--------------------------|----------------------------------------------------|
| `GEMINI_API_KEY`                  | *(required)*             | Your Gemini API key                                |
| `MODEL_NAME`                      | `gemini-3.6-flash`        | Chat model used to generate answers                |
| `EMBEDDING_MODEL`                 | `gemini-embedding-001`    | Embedding model used for chunks and queries        |
| `CHROMA_PATH`                     | `./chroma_db`             | Where ChromaDB persists its local vector store     |
| `CHROMA_COLLECTION_NAME`          | `youtube_transcripts`     | Collection name shared across all processed videos |
| `CHUNK_MIN_SIZE`                  | `500`                     | Soft minimum chunk size (characters)               |
| `CHUNK_MAX_SIZE`                  | `800`                     | Hard maximum chunk size (characters)               |
| `CHUNK_OVERLAP`                   | `120`                     | Trailing characters carried into the next chunk    |
| `TOP_K`                           | `4`                       | Number of chunks retrieved per question             |
| `GEMINI_REQUEST_TIMEOUT_SECONDS`  | `30`                      | Per-request timeout for Gemini API calls           |
| `GEMINI_MAX_RETRIES`              | `3`                       | Retry attempts for failed embedding calls          |
| `GEMINI_RETRY_BACKOFF_SECONDS`    | `2`                       | Backoff multiplier between embedding retries       |
| `EMBEDDING_BATCH_SIZE`            | `10`                      | Chunks sent per embedding API batch                |
| `LOG_LEVEL`                       | `INFO`                    | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, ...) |

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Example Usage

1. In the **sidebar**, paste a YouTube URL, e.g. `https://www.youtube.com/watch?v=dQw4w9WgXcQ`,
   and click **Process Video** - the app fetches the transcript, chunks it,
   generates embeddings, and stores everything in ChromaDB (`./chroma_db`).
2. Once processed, the sidebar shows the video thumbnail and a **Process a
   new video** button, and the chat box at the bottom of the main area
   unlocks. Ask things like:
   - "What is the main topic of this video?"
   - "What did the speaker say about X?"
   - "Summarize the first 5 minutes."
3. Questions and answers appear as chat bubbles, with clickable timestamp
   chips below each answer that jump directly to the relevant moment in
   the video.
4. Check **Show debug info** in the sidebar to inspect the raw retrieved
   chunks and their timestamps for any answer.
5. Ask as many follow-up questions as you like - the video is only processed
   once. Processing the same URL again reuses the cached chunks instantly.

---

## How Duplicate Processing Is Avoided

Every chunk stored in ChromaDB is tagged with `video_id` metadata. Before
processing a new URL, the app checks whether any chunks already exist for
that `video_id`. If they do, it skips transcript fetching and embedding
entirely and reuses what's already stored - saving both time and API calls.

---

## Error Handling Covered

- Invalid or unparseable YouTube URLs
- Videos with transcripts disabled or unavailable
- Empty/blank questions submitted
- Gemini API errors (embedding or generation failures), with automatic retry
  on embedding calls
- Missing API key
