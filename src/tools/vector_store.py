"""ChromaDB vector store operations for paper summaries."""

from __future__ import annotations

import logging
from typing import List, Optional

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

from src.config import CHROMA_COLLECTION_NAME, CHROMA_PATH, OPENAI_API_KEY, ensure_runtime_paths
from src.models.schemas import PaperSummary

logger = logging.getLogger(__name__)

_client: Optional[chromadb.ClientAPI] = None
_collection: Optional[Collection] = None


def _build_embedding_function():
    if OPENAI_API_KEY:
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name="text-embedding-3-small",
        )
    return embedding_functions.DefaultEmbeddingFunction()


def get_collection() -> Collection:
    """Get or lazily create the Chroma collection used by this project."""
    global _client, _collection

    if _collection is not None:
        return _collection

    ensure_runtime_paths()
    _client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            embedding_function=_build_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        # Existing persisted collections may lock a different embedding function.
        # Fall back to opening the collection without overriding embedding config.
        if "Embedding function conflict" not in str(exc):
            raise

        logger.warning(
            "Embedding function conflict for collection '%s'. Reusing persisted embedding configuration.",
            CHROMA_COLLECTION_NAME,
        )
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    logger.info("Chroma collection ready name=%s count=%s", CHROMA_COLLECTION_NAME, _collection.count())
    return _collection


def embed_and_store(paper_id: str, summary: PaperSummary) -> None:
    """Store or update one paper summary document."""
    collection = get_collection()
    payload = summary.model_dump_json()
    summary_year = summary.year if summary.year is not None else summary.processed_at.year

    try:
        existing = collection.get(ids=[paper_id], include=[])
        ids = existing.get("ids") or []
        if ids:
            collection.update(
                ids=[paper_id],
                documents=[payload],
                metadatas=[
                    {
                        "title": summary.title,
                        "year": str(summary_year),
                        "relevance": str(summary.relevance_score),
                    }
                ],
            )
        else:
            collection.add(
                ids=[paper_id],
                documents=[payload],
                metadatas=[
                    {
                        "title": summary.title,
                        "year": str(summary_year),
                        "relevance": str(summary.relevance_score),
                    }
                ],
            )
        logger.info("Stored summary for paper_id=%s", paper_id)
    except Exception as exc:
        logger.warning("Failed storing summary for paper_id=%s: %s", paper_id, exc)


def get_existing_ids(paper_ids: List[str]) -> List[str]:
    """Return only paper ids that already exist in Chroma."""
    if not paper_ids:
        return []

    try:
        collection = get_collection()
        results = collection.get(ids=paper_ids, include=[])
        ids = results.get("ids") or []
        return [paper_id for paper_id in ids if paper_id]
    except Exception as exc:
        logger.warning("Failed checking existing ids: %s", exc)
        return []


def get_summary(paper_id: str) -> Optional[PaperSummary]:
    """Get one cached summary if present."""
    try:
        collection = get_collection()
        results = collection.get(ids=[paper_id], include=["documents"])
        docs = results.get("documents") or []
        if not docs:
            return None

        first_doc = docs[0]
        if isinstance(first_doc, list):
            if not first_doc:
                return None
            first_doc = first_doc[0]

        return PaperSummary.model_validate_json(first_doc)
    except Exception as exc:
        logger.warning("Failed loading summary for paper_id=%s: %s", paper_id, exc)
        return None


def similarity_search(query: str, n_results: int = 5) -> List[PaperSummary]:
    """Query similar summaries by semantic similarity."""
    try:
        collection = get_collection()
        results = collection.query(query_texts=[query], n_results=n_results, include=["documents"])
        docs_groups = results.get("documents") or []
        if not docs_groups:
            return []

        output: List[PaperSummary] = []
        for doc in docs_groups[0]:
            try:
                output.append(PaperSummary.model_validate_json(doc))
            except Exception:
                continue
        return output
    except Exception as exc:
        logger.warning("Similarity search failed: %s", exc)
        return []
