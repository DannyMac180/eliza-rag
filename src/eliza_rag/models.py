from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class FilingMetadata:
    ticker: str
    company: str
    filing_type: str
    filing_date: str
    report_period: str
    cik: str | None
    source_url: str | None
    source_filename: str
    section_title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    text: str
    tokenized_text: list[str]
    metadata: FilingMetadata
    section_key: str | None
    filing_year: int | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["metadata"] = self.metadata.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChunkRecord":
        metadata = FilingMetadata(**payload["metadata"])
        return cls(
            chunk_id=payload["chunk_id"],
            text=payload["text"],
            tokenized_text=list(payload["tokenized_text"]),
            metadata=metadata,
            section_key=payload.get("section_key"),
            filing_year=payload.get("filing_year"),
        )


@dataclass(slots=True)
class QueryPlan:
    query: str
    companies: list[str]
    tickers: list[str]
    years: list[int]
    section_hints: list[str]
    is_comparison: bool
    is_trend_question: bool
    normalized_query: str


@dataclass(slots=True)
class SearchResult:
    chunk: ChunkRecord
    score: float
    bm25_score: float
    dense_score: float
    reasons: list[str]

    def citation_label(self) -> str:
        meta = self.chunk.metadata
        section = meta.section_title or meta.filing_type
        return f"{meta.ticker} {meta.filing_type} {meta.filing_date} - {section}"
