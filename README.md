# Eliza SEC Filing RAG Demo

This repo implements a single-call RAG demo over SEC EDGAR filings for Eliza's forward-deployed engineer assessment. The system builds a local retrieval index over the provided corpus, retrieves a curated evidence packet for a business question, and sends exactly one LLM API request for the final answer.

## What this demo is optimizing for
- A believable live demo that is easy for reviewers to run.
- Clear architectural decisions that are easy to defend in discussion.
- Grounded answers with citations and explicit uncertainty.

## Assignment interpretation
I interpret the "single LLM API call" constraint to apply to final answer generation only. Indexing, preprocessing, retrieval, and query planning all run locally before the answer step. That keeps the architecture honest: retrieval is deterministic and inspectable, while the model is used once for synthesis.

## Architecture in one line
Ingest -> preprocess -> section-aware chunks -> hybrid retrieval -> diversified evidence packet -> single LLM answer

## Repository layout
- `app.py`: Streamlit demo UI.
- `scripts/build_index.py`: downloads the corpus if needed and builds the local index.
- `src/eliza_rag/`: preprocessing, indexing, retrieval, and answer-generation modules.
- `final_prompt.txt`: the prompt used in the single synthesis call.
- `prompt_iterations.md`: prompt iteration log.
- `evaluation.md`: small manual evaluation plan and known failure modes.

## Setup
1. Create a virtual environment.
2. Install the package.
3. Build the index.
4. Launch the Streamlit app.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
python scripts/build_index.py
streamlit run app.py
```

Environment variables:
- `OPENAI_API_KEY`: required for the final synthesis call.
- `OPENAI_MODEL`: optional, defaults to `gpt-4.1-mini`.
- `OPENAI_BASE_URL`: optional, useful for an OpenAI-compatible proxy.

## How it works

### 1. Ingestion and preprocessing
The build script downloads `edgar_corpus.zip` if it is not already present, extracts the filings, parses header metadata, strips obvious XBRL-style noise, and normalizes the text.

Why this matters:
- Raw EDGAR text is noisy.
- Naive fixed-window chunking would surface irrelevant boilerplate.
- Cleaning before chunking improves retrieval quality and makes the design easier to explain.

### 2. Section-aware chunking
The preprocessor looks for section headings such as `Item 1`, `Item 1A`, and `Item 7`, then chunks within each section.

Why this matters:
- The business questions in the prompt map naturally to sections like Risk Factors and MD&A.
- Section-aware chunks are easier to cite and reason about than anonymous text windows.

### 3. Hybrid retrieval
Retrieval combines:
- BM25 over tokenized chunk text.
- Local dense semantic vectors built with TF-IDF plus truncated SVD.
- Reciprocal-rank fusion to blend the two signals.

Why this matters:
- Exact-match retrieval is good for company names, filing terms, and specific phrases.
- Dense retrieval helps when the query language paraphrases the filing language.
- The corpus is small enough that a lightweight local dense encoder is a pragmatic fit.

### 4. Query understanding and diversity
Before ranking, the system detects:
- company names and ticker symbols,
- explicit or implied time windows,
- likely target sections such as risk factors or legal/regulatory disclosures.

The retriever also enforces diversity limits so one filing cannot dominate the context window.

Why this matters:
- Comparison questions need evidence from each named company.
- Trend questions benefit from time-aware retrieval.
- Diversity constraints make the final answer more balanced and easier to trust.

### 5. Single-call answer generation
The final prompt receives the question, query-plan metadata, and a compact evidence packet with citations. The model is instructed to answer only from the provided evidence and to include an explicit uncertainty section.

Why this matters:
- The assignment requires a single LLM call for the answer.
- A tightly curated evidence packet is more reliable than sending large raw documents.
- Fixed output sections make the live demo easy to scan.

## Main decisions and why

### Python over TypeScript
Python is the fastest way to build ingestion, indexing, and retrieval in a short time window. It also makes it easier to keep the demo small and readable.

### Streamlit over CLI or notebook
The hiring team said they will type a business question into the system live. Streamlit gives them a literal input field, a readable answer surface, and expanders for evidence and prompt inspection.

### Hybrid retrieval over vector-only retrieval
SEC questions often depend on both exact phrasing and semantic similarity. BM25 and dense vectors solve different parts of that problem, and reciprocal-rank fusion is a simple, explainable way to combine them.

### Section-aware chunking over naive chunking
The source files contain noisy machine-generated content. By chunking around filing sections, the system is more likely to retrieve the right evidence and less likely to cite junk.

### One synthesis call over a multi-step chain
The constraint rewards disciplined context assembly. Using one generation call keeps the design simple and makes it easy to prove compliance.

### Structured answers with citations
The answer format is intentionally opinionated: direct answer, company-by-company comparison or timeline, evidence and citations, then uncertainties. This improves trust and makes it easy to walk reviewers through the reasoning.

## Alternatives considered and rejected
- Full-document retrieval:
  too coarse, too noisy, and hard to fit into a single prompt cleanly.
- Embedding-API-only indexing:
  adds cost and another remote dependency when local indexing is sufficient.
- Reranker-heavy pipeline:
  potentially stronger, but too much complexity for a small timeboxed demo.
- Notebook-first demo:
  good for exposition, weaker for a live "type a question here" workflow.

## Evaluation approach
See [evaluation.md](evaluation.md) for the full notes. The short version:
- test cross-company comparisons,
- test time-based questions,
- verify that retrieved evidence comes from the right sections,
- verify that the answer cites evidence instead of hand-waving.

## Limitations and assumptions
- Section parsing is heuristic and filings are not perfectly uniform.
- The dense semantic encoder is intentionally lightweight to keep the demo reproducible.
- Answer quality is bounded by retrieved evidence quality.
- This is a demo architecture, not a production-scale retrieval system.

## If I had more time
- Add a stronger neural local embedding model and compare it against the current lightweight encoder.
- Add a cross-encoder reranker after retrieval.
- Capture traces and retrieval diagnostics for every question.
- Cache prompt/evidence bundles for reproducible evaluation.
- Expand the eval set and add automated regression checks.

## Demo walkthrough
1. Run `python scripts/build_index.py`.
2. Start `streamlit run app.py`.
3. Ask a question such as the one in [example_request.json](example_request.json).
4. Review the answer, the query plan, and the retrieved evidence.
5. If asked about hallucination risk, open the evidence and prompt expanders to show how the single synthesis call is grounded.
