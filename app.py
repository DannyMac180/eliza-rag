from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eliza_rag.answering import AnswerGenerator
from eliza_rag.config import AppConfig
from eliza_rag.indexer import load_index
from eliza_rag.retrieval import HybridRetriever


@st.cache_resource(show_spinner=False)
def bootstrap() -> tuple[AppConfig, HybridRetriever]:
    config = AppConfig.from_env(project_root=ROOT)
    chunks, embeddings, encoder = load_index(config.index_dir)
    retriever = HybridRetriever(chunks, embeddings, encoder)
    return config, retriever


def main() -> None:
    st.set_page_config(page_title="Eliza SEC Filing RAG Demo", layout="wide")
    st.title("Eliza SEC Filing RAG Demo")
    st.caption("Single-call answer generation over locally indexed SEC filings.")

    try:
        config, retriever = bootstrap()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python scripts/build_index.py` first.")
        return

    prompt_path = ROOT / "final_prompt.txt"
    generator = AnswerGenerator(config=config, prompt_path=prompt_path)

    default_question = "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?"
    question = st.text_input("Business question", value=default_question)

    if st.button("Run analysis", type="primary"):
        if not question.strip():
            st.warning("Enter a business question first.")
            return

        with st.spinner("Retrieving evidence and preparing the single synthesis call..."):
            plan, results = retriever.search(question, top_k=config.evidence_k)
            bundle = generator.generate(plan, results)

        st.subheader("Answer")
        st.markdown(bundle.answer_markdown)

        st.subheader("Detected query plan")
        st.json(
            {
                "tickers": plan.tickers,
                "companies": plan.companies,
                "years": plan.years,
                "section_hints": plan.section_hints,
                "is_comparison": plan.is_comparison,
                "is_trend_question": plan.is_trend_question,
                "single_generation_api_calls": bundle.api_calls,
            }
        )

        with st.expander("Retrieved evidence"):
            st.text(bundle.evidence_markdown)

        with st.expander("Prompt preview"):
            st.text(bundle.prompt_preview)


if __name__ == "__main__":
    main()
