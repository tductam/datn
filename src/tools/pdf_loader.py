"""PDF loading and extraction helpers."""

from __future__ import annotations

import asyncio
import logging
from io import BytesIO

import requests
from pypdf import PdfReader

from src.utils.errors import classify_error

logger = logging.getLogger(__name__)


def _download_pdf(url: str, timeout: int) -> tuple[bytes, str]:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content, response.headers.get("Content-Type", "")


def _extract_pdf_text(content: bytes, max_pages: int) -> str:
    reader = PdfReader(BytesIO(content))
    pages = reader.pages[:max_pages]
    parts: list[str] = []

    for page in pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text.strip())

    return "\n\n".join(parts)


async def load_pdf(url: str, max_pages: int = 20, timeout_seconds: int = 60) -> str:
    """Download a PDF and extract plain text with graceful fallback."""
    if not url:
        return ""

    logger.info("Loading PDF: %s", url)

    try:
        raw_bytes, content_type = await asyncio.to_thread(_download_pdf, url, timeout_seconds)
        if content_type and "pdf" not in content_type.lower():
            logger.warning("PDF loader received non-PDF content-type for %s: %s", url, content_type)
            return ""
        text = await asyncio.to_thread(_extract_pdf_text, raw_bytes, max_pages)
        logger.info("Extracted PDF text length=%s", len(text))
        return text.strip()
    except requests.RequestException as exc:
        error_info = classify_error(exc, source="pdf_loader.download")
        logger.warning("PDF download failed for %s: %s", url, error_info)
        return ""
    except Exception as exc:
        error_info = classify_error(exc, source="pdf_loader.parse")
        logger.warning("PDF parsing failed for %s: %s", url, error_info)
        return ""


def needs_full_text(page_estimate: int = 0) -> bool:
    """Heuristic for deciding whether full-text extraction is worth it."""
    return page_estimate <= 8
