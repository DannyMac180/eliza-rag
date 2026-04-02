# Evaluation Notes

## Goal
Show that the system can retrieve the right filing sections, preserve company coverage, and produce a single-call answer that is well grounded.

## Manual eval set
1. Cross-company comparison:
   "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?"
2. Single-company trend:
   "How has NVIDIA's revenue and growth outlook changed over the last two years?"
3. Sector-specific regulatory question:
   "What regulatory risks do the major pharmaceutical companies face, and how are they addressing them?"

## Rubric
- Retrieval relevance: are the returned chunks from the right companies and sections?
- Coverage: for comparison questions, is each named company represented?
- Grounding: does every substantive claim trace back to evidence?
- Temporal discipline: are "changed over time" questions anchored to filing dates?
- Abstention: does the answer note gaps instead of overreaching?

## What I would inspect in practice
- The top evidence chunks shown in the Streamlit expander.
- Whether the query planner detected the correct tickers and year hints.
- Whether the final answer includes concrete citations tied to the retrieved evidence.

## Known failure modes
- Section parsing is heuristic and may miss edge-case headings.
- Dense retrieval is lightweight rather than state-of-the-art, so subtle semantic matches can still be missed.
- Some filings contain noisy markup that may leak through preprocessing.

## Why this evaluation is enough for the assignment
The exercise is timeboxed and demo-oriented. The point is to show disciplined retrieval, grounded answer generation, and explicit reasoning about tradeoffs rather than to produce a full benchmark suite.
