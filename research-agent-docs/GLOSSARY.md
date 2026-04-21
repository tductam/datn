# GLOSSARY.md — Thuật ngữ Domain

> Tham khảo nhanh các thuật ngữ chuyên ngành trong project. AI coding tools cần hiểu các khái niệm này để sinh code đúng ngữ cảnh.

---

## A

### Agent
Một đơn vị xử lý độc lập trong hệ thống multi-agent. Mỗi agent có system prompt riêng, tool set riêng, và chỉ truy cập được phần state cần thiết. Trong project này có 6 agents: Planner, Searcher, Memory, Summarizer, Critic, Writer.

### Agent Node
Hàm Python async đại diện cho một agent trong LangGraph graph. Signature chuẩn: `async def <name>_node(state: ResearchState) -> Dict[str, Any]`. Mỗi node nhận toàn bộ state, xử lý, và return một dict chứa các fields cần cập nhật.

### ArXiv
Kho lưu trữ bài báo khoa học mở (open access), chủ yếu trong lĩnh vực CS, Physics, Math. API miễn phí nhưng rate limit 1 request/3 seconds. Dùng qua thư viện `arxiv` Python.

### Annotated Bibliography
Danh sách các papers đã đọc kèm tóm tắt ngắn về mỗi paper — nội dung, methodology, và đóng góp chính. Là một phần output của Writer agent.

---

## C

### Chain-of-Thought (CoT)
Kỹ thuật prompting yêu cầu LLM trình bày quá trình suy luận từng bước trước khi đưa ra kết luận. Không dùng trực tiếp trong project nhưng liên quan đến khái niệm self-correction.

### Checkpointing
Tính năng của LangGraph cho phép lưu state tại mỗi node. Nếu pipeline crash giữa chừng, có thể resume từ checkpoint cuối thay vì chạy lại từ đầu.

### ChromaDB (Chroma)
Vector database chạy local, lưu embeddings của papers đã xử lý. Memory agent query Chroma để kiểm tra papers nào đã từng được tóm tắt. Dùng `PersistentClient` để data không mất khi restart.

### Citation Count
Số lần một paper được trích dẫn bởi papers khác. Lấy từ Semantic Scholar API. Dùng làm signal cho relevance scoring.

### Claim
Một khẳng định cụ thể trong paper, ví dụ: "Self-RAG đạt 88.3% accuracy trên PopQA". Được extract bởi Summarizer agent và so sánh bởi Critic agent. Pydantic model: `Claim(text, metric, value, dataset, confidence)`.

### Conditional Edge
Cạnh có điều kiện trong LangGraph graph. Thay vì luôn đi đến node kế tiếp, hàm routing quyết định đi đâu dựa trên state. Ví dụ: `critic_routing()` quyết định retry Searcher hay forward đến Writer.

### Contradiction Detection
Chức năng của Critic agent: phát hiện khi hai papers đưa ra claims mâu thuẫn trên cùng metric/dataset. Ví dụ: Paper A nói accuracy 88%, Paper B nói accuracy 72% trên cùng benchmark.

### Context Contamination
Vấn đề khi một LLM duy nhất xử lý quá nhiều vai trò — prompt quá dài, vai trò bị lẫn lộn, output giảm chất lượng. Đây là lý do kỹ thuật chính cho kiến trúc multi-agent.

### Coverage Assessment
Chức năng thứ hai của Critic agent: đánh giá xem tất cả subtopics đã có đủ evidence (≥2 papers với relevance >0.7) hay cần tìm thêm.

---

## D

### Deduplication
Quá trình loại bỏ papers trùng lặp (cùng ID nhưng tìm thấy từ nhiều queries). Thực hiện trong Searcher agent bằng cách track `paper.id` trong set.

### Depth Level
Config cho mức độ chi tiết của research: `quick` (5-8 papers), `standard` (10-15 papers), `comprehensive` (15-25 papers). Ảnh hưởng số queries Planner tạo ra.

---

## E

### Embedding
Vector số học đại diện cho ý nghĩa ngữ nghĩa của text. Dùng `text-embedding-3-small` (OpenAI) để embed paper summaries vào Chroma. Hai texts có ý nghĩa tương tự sẽ có embeddings gần nhau trong không gian vector.

### Executive Summary
Phần mở đầu 3-4 câu của research report, tóm tắt toàn bộ findings. Được Writer agent tạo ra.

---

## F

### Faithfulness
Metric đánh giá Summarizer: summary có bịa ra thông tin không có trong paper gốc không? Đo bằng LLM-as-judge trên thang 1-5.

### Finding Coverage
Metric đánh giá system-level: report có cover được các findings quan trọng so với reference report không? Dùng embedding similarity, threshold 0.75.

---

## G

### Graceful Degradation
Chiến lược xử lý lỗi: khi một phần hệ thống fail (ví dụ: PDF download timeout), hệ thống tiếp tục hoạt động bằng cách dùng fallback (ví dụ: dùng abstract thay vì full text). KHÔNG crash toàn bộ pipeline.

### Graph (LangGraph)
Cấu trúc dữ liệu directed graph trong LangGraph: nodes là agent functions, edges là luồng chuyển tiếp. Có thể có cycles (vòng lặp) thông qua conditional edges.

---

## H

### Hierarchical Multi-Agent System
Kiến trúc multi-agent trong đó có agent "cấp trên" (Critic) có quyền yêu cầu agents khác làm lại. Khác với flat multi-agent (mọi agents ngang hàng).

---

## L

### LangChain
Framework Python cho ứng dụng LLM. Cung cấp abstractions cho LLM calls, prompt templates, tool wrappers. Project dùng `langchain-openai`, `langchain-anthropic`.

### LangGraph
Extension của LangChain cho phép xây dựng multi-agent systems dạng state machine. Mỗi node là một function, shared state là TypedDict, edges có thể conditional. Hỗ trợ cycles (retry loops).

### LLM-as-Judge
Phương pháp evaluation: dùng một LLM (thường mạnh hơn) để đánh giá output của hệ thống. Ví dụ: dùng GPT-4o chấm điểm faithfulness của summaries.

### Low Confidence Topic
Subtopic mà Critic agent đánh giá chưa có đủ evidence (<2 papers với relevance >0.7). Khi có low confidence topics, Critic trigger retry về Searcher.

---

## M

### Memory Agent
Agent kiểm tra Chroma DB xem paper nào đã được xử lý trước đó. Tránh re-embedding và re-summarizing cùng một paper. Output: tách `raw_papers` thành `new_papers` + `cached_summaries`.

### Multi-hop Reasoning
Khả năng suy luận qua nhiều bước/nhiều nguồn thông tin. Ví dụ: "Paper A nói X, Paper B nói Y, kết hợp lại suy ra Z". Là một challenge cho RAG systems.

---

## P

### Paper
Bài báo khoa học. Pydantic model: `Paper(id, title, authors, abstract, year, pdf_url, source, citation_count)`. ID prefix: `arxiv:` hoặc `s2:`.

### Pipeline
Luồng xử lý tuần tự với vòng lặp: Planner → Searcher → Memory → Summarizer → Critic → (retry | Writer). Không đơn thuần tuyến tính vì có conditional routing.

### Pydantic
Thư viện Python cho data validation. Mọi data structures trong project dùng Pydantic v2 models để đảm bảo type safety và validation tự động.

---

## R

### RAG (Retrieval-Augmented Generation)
Kỹ thuật kết hợp retrieval (tìm kiếm thông tin) với generation (sinh text). Hệ thống retrieve papers từ ArXiv → feed vào LLM để generate summaries/reports. Khác với pure generation (LLM tự bịa).

### Recall@K
Metric đánh giá Searcher: trong K papers tìm được, bao nhiêu % papers quan trọng (ground truth) được tìm thấy? Target: ≥0.70.

### Relevance Score
Điểm 0.0-1.0 đánh giá mức độ liên quan của paper với research question. Được Summarizer agent gán cho mỗi paper dựa trên nội dung.

### Research Synthesis
Quá trình tổng hợp kiến thức từ nhiều papers thành một báo cáo có cấu trúc. Bao gồm: tìm kiếm → đọc → tóm tắt → đối chiếu → viết báo cáo.

### ResearchState
TypedDict chứa toàn bộ shared state của LangGraph pipeline. Mỗi agent đọc và ghi vào state này. Xem chi tiết trong [DATA_FLOW.md](./DATA_FLOW.md).

---

## S

### Self-Correction Loop
Vòng lặp phản hồi của Critic agent: đánh giá quality → phát hiện thiếu sót → yêu cầu Searcher tìm thêm → đánh giá lại. Tối đa 3 iterations. Đây là điểm novelty chính của đề tài.

### Semantic Scholar
Cơ sở dữ liệu học thuật với citation metrics và influence scores. API endpoint: `api.semanticscholar.org`. Rate limit: 100 requests/5 phút (không có key).

### State Machine
Mô hình tính toán mà hệ thống luôn ở một trạng thái, chuyển sang trạng thái khác dựa trên điều kiện. LangGraph implement state machine pattern.

### Structured Output
LLM trả về JSON theo schema định sẵn, thay vì free-form text. Dùng `response_format={"type": "json_object"}` với OpenAI. Luôn validate bằng Pydantic.

### Subtopic
Nhóm chủ đề con được Planner agent tạo ra từ research question gốc. Ví dụ: "RAG limitations" → ["RAG architecture", "Multi-hop challenges", "RAG benchmarks"]. Dùng để evaluate coverage.

---

## T

### Tool (trong context Agent)
Hàm external mà agent được phép gọi. Ví dụ: Searcher agent có tools `search_arxiv()`, `search_papers()`. Mỗi agent có tool set riêng, không chia sẻ.

### TypedDict
Python type cho dictionary với keys cố định và typed. Dùng cho `ResearchState` để LangGraph biết cấu trúc state.

---

## V

### Vector Database
Database lưu trữ và truy vấn vectors (embeddings). Project dùng ChromaDB. Cho phép similarity search: "tìm papers có nội dung tương tự với query này".

### Vector Store
Module `src/tools/vector_store.py` — wrapper cho ChromaDB operations: `embed_and_store()`, `similarity_search()`, `get_existing_ids()`, `get_summary()`.
