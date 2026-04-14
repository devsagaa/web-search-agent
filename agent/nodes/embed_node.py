import re
import asyncio
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from agent.state import AgentState

logger = logging.getLogger(__name__)

# ── Chunking config ──────────────────────────────────────────────────────────
MODEL_NAME          = "all-MiniLM-L6-v2"
SENTENCES_PER_CHUNK = 5
OVERLAP_SENTENCES   = 1
MIN_SENTENCE_WORDS  = 4
TOP_CHUNKS          = 3
MIN_SIMILARITY      = 0.35   # raised from 0.15 — filters genuinely irrelevant chunks


# ── Sentence splitter ────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    raw = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in raw if len(s.split()) >= MIN_SENTENCE_WORDS]


# ── Chunker with overlap ─────────────────────────────────────────────────────

def _build_chunks(sentences: list[str]) -> list[str]:
    if not sentences:
        return []
    step   = SENTENCES_PER_CHUNK - OVERLAP_SENTENCES
    chunks = []
    i      = 0
    while i < len(sentences):
        chunks.append(" ".join(sentences[i: i + SENTENCES_PER_CHUNK]))
        i += step
    return chunks


# ── Similarity selector ──────────────────────────────────────────────────────

def _select_top_chunks(chunks: list[str], query: str, model: SentenceTransformer) -> str:
    if not chunks:
        return ""

    query_vec  = model.encode([query])
    chunk_vecs = model.encode(chunks)
    scores     = cosine_similarity(query_vec, chunk_vecs).flatten()

    valid = [(idx, score) for idx, score in enumerate(scores) if score >= MIN_SIMILARITY]

    if not valid:
        # Nothing passed threshold — return top 2 by score as fallback
        top_indices = sorted(scores.argsort()[-2:][::-1])
        logger.debug(
            "embed_node | no chunk passed threshold=%.2f | "
            "falling back to top 2 | best_score=%.3f",
            MIN_SIMILARITY, scores.max(),
        )
        return " ".join(chunks[i] for i in top_indices)

    top = sorted(valid, key=lambda x: x[1], reverse=True)[:TOP_CHUNKS]
    top = sorted(top, key=lambda x: x[0])   # restore reading order

    logger.debug(
        "embed_node | kept %d/%d chunks | scores=%s",
        len(top), len(chunks), [f"{s:.2f}" for _, s in top],
    )
    return " ".join(chunks[idx] for idx, _ in top)


# ── Node ─────────────────────────────────────────────────────────────────────

class EmbedNode:
    """
    Node 3: Compresses each source's content to the passages most relevant to
    the query using sentence-level embedding similarity.

    The SentenceTransformer model is loaded lazily on first use (not at import
    time) so server startup is fast.  Concurrent requests that arrive before the
    model is ready are serialised by an asyncio.Lock.
    """

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None
        self._lock = asyncio.Lock()

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    async def _get_model(self) -> SentenceTransformer:
        """Return the model, loading it in a thread pool on first call."""
        if self._model is not None:
            return self._model

        async with self._lock:
            if self._model is None:   # re-check after acquiring lock
                logger.info("embed_node | loading model %s …", MODEL_NAME)
                loop = asyncio.get_event_loop()
                self._model = await loop.run_in_executor(
                    None, lambda: SentenceTransformer(MODEL_NAME)
                )
                logger.info("embed_node | model ready")

        return self._model

    async def run(self, state: AgentState) -> AgentState:
        if state.has_error:
            return state

        model = await self._get_model()
        compressed_sources = []

        for source in state.reranked_results:
            original_content = source.get("content", "")
            sentences = _split_sentences(original_content)

            if not sentences:
                compressed_sources.append(source)
                continue

            chunks           = _build_chunks(sentences)
            relevant_content = _select_top_chunks(chunks, state.query, model)

            logger.debug(
                "embed_node | url=%s | sentences=%d | chunks=%d | "
                "before=%d chars | after=%d chars",
                source["url"], len(sentences), len(chunks),
                len(original_content), len(relevant_content),
            )

            compressed_sources.append({**source, "content": relevant_content})

        state.reranked_results = compressed_sources
        return state


# Singleton — instantiation is now cheap (no model load at import time)
embed_node = EmbedNode()
