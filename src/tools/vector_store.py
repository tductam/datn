"""ChromaDB vector store operations for paper summaries."""

from __future__ import annotations

import logging
from typing import List, Optional

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

from src.config import (
    ARXIV_LOOKUP_MAX_VERSIONS,
    CHROMA_COLLECTION_NAME,
    CHROMA_PATH,
    OPENAI_API_KEY,
    ensure_runtime_paths,
)
from src.models.schemas import PaperSummary
from src.tools.paper_ids import canonicalize_paper_id, expand_lookup_aliases
from src.utils.errors import classify_error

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
        error_info = classify_error(exc, source="vector_store.get_collection")
        # Existing persisted collections may lock a different embedding function.
        # Fall back to opening the collection without overriding embedding config.
        if "Embedding function conflict" not in str(exc):
            raise

        logger.warning(
            "Embedding function conflict for collection '%s'. Reusing persisted embedding configuration. error=%s",
            CHROMA_COLLECTION_NAME,
            error_info,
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
    canonical_id = canonicalize_paper_id(paper_id)
    payload = summary.model_dump_json()
    summary_year = summary.year if summary.year is not None else summary.processed_at.year

    try:
        existing = collection.get(ids=[canonical_id], include=[])
        ids = existing.get("ids") or []
        if ids:
            collection.update(
                ids=[canonical_id],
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
                ids=[canonical_id],
                documents=[payload],
                metadatas=[
                    {
                        "title": summary.title,
                        "year": str(summary_year),
                        "relevance": str(summary.relevance_score),
                    }
                ],
            )
        logger.info("Stored summary for paper_id=%s canonical_id=%s", paper_id, canonical_id)
    except Exception as exc:
        error_info = classify_error(exc, source="vector_store.embed_and_store")
        logger.warning("Failed storing summary for paper_id=%s: %s", paper_id, error_info)


def get_existing_ids(paper_ids: List[str]) -> List[str]:
    """Return only paper ids that already exist in Chroma."""
    if not paper_ids:
        return []

    try:
        collection = get_collection()
        canonical_ids = [canonicalize_paper_id(paper_id) for paper_id in paper_ids]
        lookup_ids: list[str] = []
        for canonical_id in canonical_ids:
            lookup_ids.extend(expand_lookup_aliases(canonical_id, max_arxiv_versions=ARXIV_LOOKUP_MAX_VERSIONS))
        lookup_ids = list(dict.fromkeys(lookup_ids))

        results = collection.get(ids=lookup_ids, include=[])
        ids = results.get("ids") or []
        found_canonical = {canonicalize_paper_id(found_id) for found_id in ids if found_id}

        output: list[str] = []
        seen: set[str] = set()
        for canonical_id in canonical_ids:
            if canonical_id in found_canonical and canonical_id not in seen:
                seen.add(canonical_id)
                output.append(canonical_id)
        return output
    except Exception as exc:
        error_info = classify_error(exc, source="vector_store.get_existing_ids")
        logger.warning("Failed checking existing ids: %s", error_info)
        return []


def get_summary(paper_id: str) -> Optional[PaperSummary]:
    """Get one cached summary if present."""
    try:
        collection = get_collection()
        canonical_id = canonicalize_paper_id(paper_id)
        lookup_ids = expand_lookup_aliases(canonical_id, max_arxiv_versions=ARXIV_LOOKUP_MAX_VERSIONS)
        for lookup_id in lookup_ids:
            results = collection.get(ids=[lookup_id], include=["documents"])
            docs = results.get("documents") or []
            if not docs:
                continue

            first_doc = docs[0]
            if isinstance(first_doc, list):
                if not first_doc:
                    continue
                first_doc = first_doc[0]

            return PaperSummary.model_validate_json(first_doc)
        return None
    except Exception as exc:
        error_info = classify_error(exc, source="vector_store.get_summary")
        logger.warning("Failed loading summary for paper_id=%s: %s", paper_id, error_info)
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
        error_info = classify_error(exc, source="vector_store.similarity_search")
        logger.warning("Similarity search failed: %s", error_info)
        return []
