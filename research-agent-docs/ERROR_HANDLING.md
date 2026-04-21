# ERROR_HANDLING.md — Chiến lược Xử lý Lỗi

> Catalog tất cả error scenarios trong hệ thống. Mỗi error có: nguyên nhân, cách detect, cách handle, fallback strategy, và log format. AI coding tools tham khảo file này khi implement error handling.

---

## Nguyên tắc chung

1. **KHÔNG bao giờ crash toàn bộ pipeline** — một agent fail không được ảnh hưởng agents khác
2. **Log trước khi fallback** — luôn `logger.warning()` hoặc `logger.error()` trước khi dùng fallback
3. **Return safe defaults** — empty list, empty string, hoặc default values
4. **Retry có giới hạn** — tối đa 3 lần, exponential backoff
5. **Phân biệt recoverable vs fatal** — chỉ fatal errors mới nên stop pipeline

---

## Error Categories

### Category 1: LLM Errors

#### E1.1 — LLM trả JSON invalid

**Nguyên nhân:** LLM output text thêm trước/sau JSON, hoặc JSON syntax sai.

**Cách detect:** `json.JSONDecodeError` khi parse response.

**Handling:**
```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry_error_callback=lambda state: None  # return None after max retries
)
async def parse_llm_response(llm, prompt: str) -> Optional[dict]:
    try:
        result = await llm.ainvoke(prompt)
        content = result.content.strip()
        
        # Try to extract JSON from response
        if content.startswith("```"):
            # Strip markdown code block
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        
        return json.loads(content)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse failed (will retry): {e}")
        raise  # triggers retry
```

**Fallback:** Sau 3 lần retry, return None và agent dùng safe default.

**Log format:**
```
WARNING [agent_name] JSON parse failed (will retry): Expecting value: line 1 column 1
ERROR [agent_name] JSON parse failed after 3 retries, using fallback
```

---

#### E1.2 — LLM API rate limit / quota exceeded

**Nguyên nhân:** Quá nhiều requests, vượt quota API key.

**Cách detect:** HTTP 429 (rate limit) hoặc HTTP 401/403.

**Handling:**
```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from openai import RateLimitError, AuthenticationError

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=5, max=60),
    retry=retry_if_exception_type(RateLimitError)
)
async def call_llm_safe(llm, prompt: str):
    try:
        return await llm.ainvoke(prompt)
    except AuthenticationError:
        logger.error("API key invalid or quota exceeded — CANNOT retry")
        raise  # Fatal — stop pipeline
    except RateLimitError:
        logger.warning("Rate limited, backing off...")
        raise  # Will retry with exponential backoff
```

**Fallback:** Rate limit → retry. Auth error → FATAL, raise to stop pipeline.

---

#### E1.3 — LLM output không match Pydantic schema

**Nguyên nhân:** LLM trả JSON hợp lệ nhưng thiếu required fields hoặc sai type.

**Handling:**
```python
from pydantic import ValidationError

async def validate_agent_output(raw_output: dict, schema_class, agent_name: str):
    try:
        return schema_class(**raw_output)
    except ValidationError as e:
        logger.warning(f"[{agent_name}] Schema validation failed: {e.errors()}")
        
        # Try to fix common issues
        if "relevance_score" in str(e):
            raw_output["relevance_score"] = max(0.0, min(1.0, raw_output.get("relevance_score", 0.5)))
        
        try:
            return schema_class(**raw_output)
        except ValidationError:
            logger.error(f"[{agent_name}] Cannot fix validation errors, returning None")
            return None
```

---

#### E1.4 — LLM timeout

**Nguyên nhân:** Network issues, LLM server overloaded.

**Handling:**
```python
import asyncio

async def call_with_timeout(llm, prompt: str, timeout_seconds: int = 120):
    try:
        return await asyncio.wait_for(
            llm.ainvoke(prompt),
            timeout=timeout_seconds
        )
    except asyncio.TimeoutError:
        logger.error(f"LLM call timed out after {timeout_seconds}s")
        return None
```

---

### Category 2: Tool/API Errors

#### E2.1 — ArXiv API failure

**Nguyên nhân:** Rate limit (1 req/3s), network timeout, API downtime.

**Handling:**
```python
async def search_arxiv_safe(query: str, **kwargs) -> List[Paper]:
    try:
        await asyncio.sleep(ARXIV_RATE_LIMIT_SECONDS)  # Prevent rate limit
        return await search_arxiv(query, **kwargs)
    except Exception as e:
        logger.warning(f"ArXiv search failed for '{query}': {e}")
        return []  # Return empty — Searcher sẽ dùng kết quả từ Semantic Scholar
```

**Fallback:** Return empty list. Searcher sử dụng kết quả từ source khác.

---

#### E2.2 — Semantic Scholar API failure

**Nguyên nhân:** Rate limit (100 req/5 min), timeout, API key invalid.

**Handling:** Tương tự ArXiv — return empty list, log warning.

**Fallback:** Searcher chỉ dùng ArXiv results.

---

#### E2.3 — PDF download / parse failure

**Nguyên nhân:** URL 404, PDF encrypted, non-standard PDF format, timeout.

**Handling:**
```python
async def load_pdf_safe(url: str) -> str:
    """Load PDF with fallback to empty string."""
    if not url:
        return ""
    try:
        return await load_pdf(url, max_pages=20)
    except Exception as e:
        logger.warning(f"PDF load failed for {url}: {e}")
        return ""  # Summarizer sẽ dùng abstract thay thế
```

**Fallback:** Summarizer tự động dùng `paper.abstract` khi full text = empty string.

```python
# Trong summarizer_node:
text = await load_pdf_safe(paper.pdf_url)
if not text:
    text = paper.abstract  # Fallback
    logger.info(f"Using abstract only for {paper.id}")
```

---

#### E2.4 — ChromaDB connection / operation failure

**Nguyên nhân:** Chroma directory not writable, corrupted data, embedding API down.

**Handling:**
```python
def get_collection_safe():
    """Get Chroma collection with fallback."""
    try:
        return get_collection()
    except Exception as e:
        logger.error(f"ChromaDB init failed: {e}")
        return None

def embed_and_store_safe(paper_id: str, summary: PaperSummary) -> bool:
    """Store summary with error handling."""
    try:
        embed_and_store(paper_id, summary)
        return True
    except Exception as e:
        logger.error(f"Failed to store summary for {paper_id}: {e}")
        return False  # Summarizer continues, just no cache
```

**Fallback:** Memory agent treats all papers as "new" if Chroma is unavailable. Summarizer skips caching but still returns summaries.

---

### Category 3: Pipeline/State Errors

#### E3.1 — Empty search results

**Nguyên nhân:** Query quá specific, API down, year filter quá strict.

**Handling:**
```python
async def searcher_node(state: ResearchState) -> Dict[str, Any]:
    papers = await run_all_searches(state["search_queries"])
    
    if not papers:
        logger.warning("No papers found — broadening search")
        # Retry with broader queries (remove year, simplify terms)
        broad_queries = [q.split(" 202")[0] for q in state["search_queries"]]
        papers = await run_all_searches(broad_queries)
    
    if not papers:
        logger.error("No papers found even with broadened queries")
        return {"raw_papers": [], "error": "No papers found for this query"}
    
    return {"raw_papers": papers}
```

---

#### E3.2 — Critic infinite loop

**Nguyên nhân:** Critic luôn reject, hoặc counter không increment.

**Prevention:**
```python
# Trong critic_node — LUÔN increment counter
return {
    "critique_iterations": state.get("critique_iterations", 0) + 1,
    "critic_approved": approved,
    ...
}

# Trong conditions.py — LUÔN check max retries TRƯỚC
def critic_routing(state: ResearchState) -> str:
    if state.get("critique_iterations", 0) >= MAX_CRITIQUE_ITERATIONS:
        return "max_retry"  # Escape hatch — ALWAYS
    ...
```

---

#### E3.3 — State missing required fields

**Nguyên nhân:** Agent trước bị skip hoặc return incomplete data.

**Handling:**
```python
# State access pattern — LUÔN dùng .get() với defaults
subtopics = state.get("subtopics", [])
raw_papers = state.get("raw_papers", [])
summaries = state.get("summaries", [])
critique_iterations = state.get("critique_iterations", 0)
```

---

## Error Severity Classification

| Severity | Action | Example |
|----------|--------|---------|
| **FATAL** | Stop pipeline, return error to user | API key invalid, config missing |
| **HIGH** | Log error, try alternate path | All search APIs down |
| **MEDIUM** | Log warning, use fallback | PDF load fail → use abstract |
| **LOW** | Log info, continue normally | One duplicate paper filtered |

---

## Logging Standards

### Format
```python
import logging
logger = logging.getLogger(__name__)

# INFO: Normal operation milestones
logger.info(f"[Searcher] Found {len(papers)} papers for '{query}'")

# WARNING: Recoverable errors requiring fallback
logger.warning(f"[Summarizer] PDF load failed for {paper_id}, using abstract")

# ERROR: Non-recoverable errors affecting output quality
logger.error(f"[Critic] All search APIs failed, cannot retry")

# DEBUG: Detailed diagnostics
logger.debug(f"[Memory] Chroma query returned {len(ids)} existing IDs")
```

### Logging Setup
```python
# src/__init__.py hoặc main entry point
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
```

---

## Error Recovery Matrix

| Error | Agent | Fallback | Impact |
|-------|-------|----------|--------|
| ArXiv API down | Searcher | Use S2 only | Fewer papers |
| S2 API down | Searcher | Use ArXiv only | No citation counts |
| PDF load fail | Summarizer | Use abstract | Less detailed summaries |
| LLM JSON fail (3x) | Any | Return safe default | Agent produces empty output |
| Chroma down | Memory | Treat all as new | No caching, slower |
| LLM rate limit | Any | Exponential backoff | Slower execution |
| Empty search results | Searcher | Broaden queries | May find less relevant papers |
| Critic always rejects | Critic | Max retry = 3 | Report with available evidence |
