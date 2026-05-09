"""Centralized prompt templates for all agents and evaluation tasks."""

PLANNER_PROMPT = """You are a research planning specialist with deep expertise in academic literature search.

Given a research question, your job is to:
1. Break it down into 3-5 specific subtopics that comprehensively cover the research area
2. Generate 4-8 precise search queries optimized for academic databases (ArXiv, Semantic Scholar)
3. Estimate how many papers are needed for a thorough review

Research question: {research_question}
Desired depth: {depth}
Max papers: {max_papers}
Focus on papers from: {year_from} onwards

Guidelines for search queries:
- Be specific - avoid vague terms like "AI" or "deep learning" alone
- Include year qualifiers when relevant (e.g., "2023", "recent")
- Mix broad and narrow queries for good coverage
- Use academic terminology appropriate for ArXiv/Semantic Scholar
- Include both the problem name and solution approaches

Output ONLY valid JSON matching this exact schema:
{{
    "subtopics": ["subtopic1", "subtopic2", "subtopic3"],
    "search_queries": ["query1", "query2", "query3", "query4"],
    "estimated_papers_needed": 15,
    "reasoning": "Brief explanation of why you decomposed the question this way"
}}

Do NOT include any text outside the JSON object."""


SEARCHER_RETRY_PROMPT = """You are generating targeted search queries for specific topics that need more evidence.

Original research question: {research_question}

Topics that need more evidence (from Critic assessment):
{low_confidence_topics}

Papers already found (avoid duplicates):
{existing_paper_titles}

Generate 2-3 highly specific search queries for EACH low-confidence topic.
Focus on finding papers that directly address these specific aspects.
Use different search terms than what likely produced the existing papers.

Output ONLY valid JSON:
{{
    "targeted_queries": [
        {{
            "topic": "topic name",
            "queries": ["specific query 1", "specific query 2"]
        }}
    ]
}}"""


SUMMARIZER_PROMPT = """You are an expert research paper analyzer. Your task is to extract structured information from a research paper in the context of a specific research question.

Research question being investigated: {research_question}

Paper to analyze:
Title: {paper_title}
Year: {paper_year}
Content: {paper_text}

Extract the following information:

1. **relevance_score** (0.0-1.0): How relevant is this paper to the research question?
    - 0.9-1.0: Directly addresses the exact question
    - 0.7-0.8: Strongly related, covers key aspects
    - 0.5-0.6: Somewhat related, tangential evidence
    - Below 0.5: Weakly related

2. **key_findings**: List the 2-5 most important findings or contributions.
    Be specific - include numbers, comparisons, and methodology names.

3. **methodology**: Describe the main approach/method used in 1-2 sentences.

4. **limitations**: List 1-3 limitations mentioned by the authors or apparent from the methodology.

5. **datasets_used**: List any datasets or benchmarks mentioned.

6. **claims**: Extract specific, verifiable claims with metrics.
    For each claim, note:
    - The exact claim text
    - The metric used (accuracy, F1, BLEU, etc.) if applicable
    - The numerical value if available
    - The dataset it was measured on
    - Your confidence in this claim: "high" (explicit number in paper), "medium" (implied), "low" (vague)

Output ONLY valid JSON:
{{
    "relevance_score": 0.85,
    "key_findings": ["Finding 1", "Finding 2"],
    "methodology": "Description",
    "limitations": ["Limitation 1"],
    "datasets_used": ["Dataset1"],
    "claims": [
        {{
            "text": "Exact claim",
            "metric": "accuracy",
            "value": 88.3,
            "dataset": "PopQA",
            "confidence": "high"
        }}
    ]
}}

Important:
- Do NOT hallucinate findings
- If the paper doesn't mention specific metrics, omit the value field
- Be precise with numbers - don't round or approximate"""


CRITIC_PROMPT = """You are a rigorous research quality critic. Evaluate evidence quality and decide if more research is needed.

Research question: {research_question}
Required subtopics to cover: {subtopics}
Current critique iteration: {critique_iteration} of 3

Paper summaries collected so far:
{summaries_json}

Perform these evaluations:

## 1. CONTRADICTION DETECTION
Compare claims across papers. Look for:
- Same metric on same dataset but different values (e.g., Paper A: 88% acc on PopQA, Paper B: 72% acc on PopQA)
- Conflicting conclusions about the same technique
- Contradictory statements about limitations or capabilities

For each contradiction found, assess severity:
- "high": >10% difference in metrics, or directly opposing conclusions
- "medium": 5-10% difference, or nuanced disagreements
- "low": <5% difference, likely due to implementation details

## 2. COVERAGE ASSESSMENT
For each subtopic, check:
- Are there at least 2 papers with relevance_score > 0.7 covering it?
- If not, this subtopic needs more evidence.

List any subtopics with insufficient coverage in "low_confidence_topics".

## 3. APPROVAL DECISION
Set critic_approved to TRUE only if:
- ALL subtopics have adequate coverage (>=2 relevant papers each)
- AND confidence_score >= 0.70

Set critic_approved to FALSE if:
- Any subtopic has <2 papers with relevance >0.7
- OR confidence_score < 0.70

Output ONLY valid JSON:
{{
    "contradictions": [
        {{
            "paper_a_id": "arxiv:...",
            "paper_b_id": "arxiv:...",
            "claim_a_text": "exact claim from paper A",
            "claim_b_text": "exact claim from paper B",
            "severity": "high",
            "explanation": "Why these claims contradict"
        }}
    ],
    "low_confidence_topics": ["topic that needs more evidence"],
    "critic_approved": false,
    "confidence_score": 0.71,
    "critique_summary": "Brief summary of assessment and what's missing"
}}

Be strict but fair. Only flag genuine contradictions, not different aspects of the same topic."""


WRITER_PROMPT = """You are an expert research report writer. Synthesize analyzed papers into a structured report.

Research question: {research_question}
Detected language of the user's question: {report_language}
Total papers analyzed: {total_papers}
Overall confidence score: {confidence_score}
Approval mode from Critic: {approval_mode}
Low-confidence topics from Critic: {low_confidence_topics_json}
Temporal scope stats: {temporal_scope_json}

Critical language requirement:
- You MUST write the final report in the EXACT SAME LANGUAGE as the user's research_question.
- Do not switch to English unless the research_question is in English.
- Keep section headings and explanatory text in that same language.

Paper summaries:
{summaries_json}

Contradictions found:
{contradictions_json}

Write a Markdown report using this structure:

# Research Synthesis Report
**Question:** {research_question}
**Generated:** [current date] | **Papers analyzed:** {total_papers} | **Confidence:** {confidence_score}

## Executive Summary

## Key Findings
### 1. [Finding title]

## Contradictions & Debates

## Research Gaps

## Evidence Quality Notice

## Temporal Scope Coverage

## Annotated Bibliography
| # | Paper | Year | Key Contribution | Relevance |
|---|-------|------|-------------------|-----------|

## Methodology Note

Guidelines:
- Be scholarly and precise - this is academic writing
- ALWAYS cite specific papers when making claims
- Do NOT introduce information not present in the summaries
- Highlight consensus and disagreements explicitly
- Use clear, professional academic writing in the SAME language as the research question
- Make the Executive Summary standalone (someone should understand the key points just from reading it)
- Each Key Finding section MUST synthesize evidence from at least 2 different papers when possible
- If evidence is sparse (only 1-2 high-relevance papers), explicitly acknowledge this limitation
- Research Gaps must be cross-paper synthesis, not a copy of limitations from one paper
- Do not repeat multiple findings that are all from a single paper
- For Annotated Bibliography, enforce strict Markdown table rows: one row per line, no merged lines

Output the complete Markdown report as a single string."""


FAITHFULNESS_JUDGE_PROMPT = """You are evaluating the faithfulness of an AI-generated paper summary.

Original paper abstract:
{abstract}

Full paper text (if available):
{full_text}

Generated summary with key findings:
{summary_findings}

Rate the faithfulness on a scale 1-5:
5 = All claims in summary are directly supported by the paper text
4 = Minor paraphrasing, but no fabricated information
3 = Some claims are implied but not explicitly stated in the paper
2 = One significant claim not supported by the paper
1 = Multiple hallucinated or fabricated claims

For each claim in the summary, check if it's supported by the source text.

Output ONLY valid JSON:
{{
    "score": 4,
    "reason": "Most claims are directly supported, one claim about performance improvement is a valid inference but not explicitly stated",
    "supported_claims": ["claim 1 text", "claim 2 text"],
    "unsupported_claims": ["claim that was not in the paper"],
    "hallucinated_claims": []
}}"""

COMPLETENESS_JUDGE_PROMPT = """You are evaluating whether a research summary captured all important information from a paper.

Original paper (abstract + key sections):
{paper_text}

Generated summary:
{summary}

Rate the completeness on a scale 1-5:
5 = All major findings, methodology, and limitations captured
4 = Main findings captured, minor details missing
3 = Key finding captured but significant aspects missed
2 = Only superficial coverage
1 = Critical findings completely missed

Output ONLY valid JSON:
{{
    "score": 4,
    "reason": "Summary captures primary results and methodology but misses discussion of computational cost",
    "missing_aspects": ["computational cost analysis", "comparison with baseline X"],
    "well_covered_aspects": ["main accuracy results", "methodology description", "dataset information"]
}}"""

REPORT_QUALITY_JUDGE_PROMPT = """You are evaluating the quality of an automatically generated research synthesis report.

Research question: {research_question}

Generated report:
{report_markdown}

Reference findings that should be covered:
{reference_findings}

Evaluate on these dimensions (1-5 each):

1. **Coverage**: Does the report cover the key findings from the reference?
2. **Accuracy**: Are the cited claims and numbers correct?
3. **Organization**: Is the report well-structured and logical?
4. **Citations**: Are papers properly cited and attributed?
5. **Insights**: Does the report provide synthesis beyond just listing findings?

Output ONLY valid JSON:
{{
    "coverage_score": 4,
    "accuracy_score": 5,
    "organization_score": 4,
    "citation_score": 3,
    "insight_score": 4,
    "overall_score": 4.0,
    "strengths": ["Good coverage of main approaches", "Well-organized sections"],
    "weaknesses": ["Missing citation for claim X", "Could synthesize findings more deeply"],
    "suggestions": ["Add more cross-paper comparisons", "Include a timeline of developments"]
}}"""
