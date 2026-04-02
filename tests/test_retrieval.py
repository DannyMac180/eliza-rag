import numpy as np

from eliza_rag.embeddings import LocalDenseEncoder
from eliza_rag.models import ChunkRecord, FilingMetadata
from eliza_rag.preprocessing import tokenize
from eliza_rag.retrieval import HybridRetriever


def make_chunk(chunk_id: str, ticker: str, company: str, filing_date: str, section: str, key: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        tokenized_text=tokenize(text),
        metadata=FilingMetadata(
            ticker=ticker,
            company=company,
            filing_type="10-K",
            filing_date=filing_date,
            report_period=filing_date,
            cik=None,
            source_url=None,
            source_filename=f"{ticker}_{filing_date}.txt",
            section_title=section,
        ),
        section_key=key,
        filing_year=int(filing_date[:4]),
    )


def test_hybrid_retriever_keeps_multi_company_coverage() -> None:
    chunks = [
        make_chunk("1", "AAPL", "Apple Inc.", "2024-11-01", "Risk Factors", "risk_factors", "Apple faces supply chain and China exposure risks."),
        make_chunk("2", "TSLA", "Tesla, Inc.", "2024-01-25", "Risk Factors", "risk_factors", "Tesla faces manufacturing scale and regulatory risks."),
        make_chunk("3", "JPM", "JPMorgan Chase & Co.", "2024-02-16", "Risk Factors", "risk_factors", "JPMorgan faces credit, capital, and regulatory risks."),
        make_chunk("4", "AAPL", "Apple Inc.", "2024-11-01", "Management Discussion", "mda", "Apple revenue growth slowed while services remained resilient."),
    ]
    encoder = LocalDenseEncoder(n_components=8)
    embeddings = encoder.fit_transform([chunk.text for chunk in chunks])
    retriever = HybridRetriever(chunks, embeddings, encoder)

    plan, results = retriever.search(
        "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?",
        top_k=6,
    )

    assert plan.is_comparison is True
    assert {"AAPL", "TSLA", "JPM"}.issubset({result.chunk.metadata.ticker for result in results})
