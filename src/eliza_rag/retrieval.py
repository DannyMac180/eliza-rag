from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .bm25 import BM25Index
from .embeddings import LocalDenseEncoder
from .models import ChunkRecord, QueryPlan, SearchResult
from .preprocessing import tokenize

SECTION_KEYWORDS = {
    "risk_factors": ["risk", "risks", "headwind", "challenge", "exposure"],
    "mda": ["revenue", "growth", "outlook", "trend", "guidance", "operations", "margin"],
    "legal": ["regulatory", "legal", "litigation", "investigation", "compliance"],
    "cybersecurity": ["cyber", "security", "breach"],
    "business": ["business", "segment", "product", "strategy"],
}


class QueryAnalyzer:
    def __init__(self, chunks: list[ChunkRecord]):
        self.ticker_to_company: dict[str, str] = {}
        self.name_to_ticker: dict[str, str] = {}
        self.available_years = sorted(
            {chunk.filing_year for chunk in chunks if chunk.filing_year is not None}
        )
        for chunk in chunks:
            ticker = chunk.metadata.ticker.upper()
            company = chunk.metadata.company.strip()
            self.ticker_to_company[ticker] = company
            for alias in self._aliases_for_company(company):
                self.name_to_ticker[alias] = ticker

    def analyze(self, query: str) -> QueryPlan:
        normalized = re.sub(r"\s+", " ", query).strip()
        lowered = normalized.lower()
        alias_query = self._normalize_alias(lowered)

        tickers = sorted(
            {
                ticker
                for ticker in self.ticker_to_company
                if len(ticker) >= 2 and re.search(rf"\b{re.escape(ticker.lower())}\b", lowered)
            }
        )
        for name, ticker in self.name_to_ticker.items():
            if name and re.search(rf"\b{re.escape(name)}\b", alias_query):
                tickers.append(ticker)
        tickers = sorted(set(tickers))
        companies = [self.ticker_to_company[ticker] for ticker in tickers]

        years = sorted({int(value) for value in re.findall(r"\b(20\d{2})\b", normalized)})
        if not years and ("last two years" in lowered or "past two years" in lowered):
            years = self.available_years[-3:] if len(self.available_years) >= 3 else self.available_years
        elif not years and "last year" in lowered:
            years = self.available_years[-2:] if len(self.available_years) >= 2 else self.available_years

        section_hints: list[str] = []
        for key, keywords in SECTION_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                section_hints.append(key)

        is_comparison = any(word in lowered for word in ["compare", "comparison", "versus", "vs"]) or len(tickers) > 1
        is_trend_question = any(word in lowered for word in ["trend", "changed", "over time", "last two years", "growth outlook"])

        return QueryPlan(
            query=query,
            companies=companies,
            tickers=tickers,
            years=years,
            section_hints=sorted(set(section_hints)),
            is_comparison=is_comparison,
            is_trend_question=is_trend_question,
            normalized_query=normalized,
        )

    @staticmethod
    def _normalize_alias(value: str) -> str:
        value = re.sub(r"&", " and ", value.lower())
        value = re.sub(r"[^a-z0-9]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    def _aliases_for_company(self, company: str) -> list[str]:
        normalized = self._normalize_alias(company)
        aliases = {normalized}
        simplified = re.sub(
            r"\b(inc|corp|corporation|company|co|group|holdings|plc|ltd|limited)\b",
            " ",
            normalized,
        )
        simplified = re.sub(r"\s+", " ", simplified).strip()
        if simplified:
            aliases.add(simplified)
            first_two = " ".join(simplified.split()[:2]).strip()
            if len(first_two) >= 4:
                aliases.add(first_two)
            first_token = simplified.split()[0]
            if len(first_token) >= 4:
                aliases.add(first_token)
        return sorted(alias for alias in aliases if alias)


class HybridRetriever:
    def __init__(self, chunks: list[ChunkRecord], embeddings: np.ndarray, encoder: LocalDenseEncoder):
        self.chunks = chunks
        self.embeddings = embeddings
        self.encoder = encoder
        self.bm25 = BM25Index([chunk.tokenized_text for chunk in chunks])
        self.query_analyzer = QueryAnalyzer(chunks)

    def search(self, query: str, top_k: int = 12) -> tuple[QueryPlan, list[SearchResult]]:
        plan = self.query_analyzer.analyze(query)
        query_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        dense_query = self.encoder.transform([query])[0]
        dense_scores = (self.embeddings @ dense_query).astype(np.float32)

        candidate_indices = self._candidate_indices(plan, bm25_scores, dense_scores)
        fused_scores = self._fuse_scores(candidate_indices, bm25_scores, dense_scores, plan)
        ranked_indices = sorted(candidate_indices, key=lambda idx: fused_scores[idx], reverse=True)

        diversified = self._diversify(ranked_indices, plan, limit=top_k)
        results: list[SearchResult] = []
        for idx in diversified:
            chunk = self.chunks[idx]
            reasons = []
            if chunk.metadata.ticker in plan.tickers:
                reasons.append("company match")
            if plan.section_hints and chunk.section_key in plan.section_hints:
                reasons.append(f"section match: {chunk.section_key}")
            if plan.years and chunk.filing_year in plan.years:
                reasons.append("time-window match")
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=float(fused_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    dense_score=float(dense_scores[idx]),
                    reasons=reasons,
                )
            )
        return plan, results

    def _candidate_indices(
        self,
        plan: QueryPlan,
        bm25_scores: np.ndarray,
        dense_scores: np.ndarray,
    ) -> list[int]:
        filtered: list[int] = []
        for idx, chunk in enumerate(self.chunks):
            if plan.tickers and chunk.metadata.ticker not in plan.tickers:
                continue
            if plan.years and chunk.filing_year is not None and chunk.filing_year not in plan.years:
                continue
            filtered.append(idx)

        if not filtered:
            filtered = list(range(len(self.chunks)))

        ranked_by_bm25 = sorted(filtered, key=lambda idx: bm25_scores[idx], reverse=True)[:80]
        ranked_by_dense = sorted(filtered, key=lambda idx: dense_scores[idx], reverse=True)[:80]
        return sorted(set(ranked_by_bm25 + ranked_by_dense))

    def _fuse_scores(
        self,
        candidate_indices: list[int],
        bm25_scores: np.ndarray,
        dense_scores: np.ndarray,
        plan: QueryPlan,
    ) -> dict[int, float]:
        bm25_rank = {idx: rank for rank, idx in enumerate(sorted(candidate_indices, key=lambda i: bm25_scores[i], reverse=True), start=1)}
        dense_rank = {idx: rank for rank, idx in enumerate(sorted(candidate_indices, key=lambda i: dense_scores[i], reverse=True), start=1)}
        fused: dict[int, float] = {}
        for idx in candidate_indices:
            fused[idx] = (1.0 / (60 + bm25_rank[idx])) + (1.0 / (60 + dense_rank[idx]))
            if self.chunks[idx].section_key in SECTION_KEYWORDS:
                fused[idx] += 0.002
            if plan.section_hints and self.chunks[idx].section_key in plan.section_hints:
                fused[idx] += 0.015
            if plan.is_trend_question and self.chunks[idx].filing_year is not None:
                latest_year = self.query_analyzer.available_years[-1] if self.query_analyzer.available_years else self.chunks[idx].filing_year
                fused[idx] += max(0, self.chunks[idx].filing_year - (latest_year - 3)) * 0.001
        return fused

    def _diversify(self, ranked_indices: list[int], plan: QueryPlan, limit: int) -> list[int]:
        if not ranked_indices:
            return []

        selected: list[int] = []
        per_filing_counts: dict[str, int] = defaultdict(int)
        per_ticker_counts: dict[str, int] = defaultdict(int)
        target_tickers = plan.tickers or []

        def can_take(chunk: ChunkRecord) -> bool:
            if per_filing_counts[chunk.metadata.source_filename] >= 2:
                return False
            if plan.is_comparison and per_ticker_counts[chunk.metadata.ticker] >= 4:
                return False
            return True

        if target_tickers:
            by_ticker: dict[str, list[int]] = defaultdict(list)
            for idx in ranked_indices:
                by_ticker[self.chunks[idx].metadata.ticker].append(idx)
            for ticker in target_tickers:
                for idx in by_ticker.get(ticker, []):
                    if idx in selected:
                        continue
                    chunk = self.chunks[idx]
                    if can_take(chunk):
                        selected.append(idx)
                        per_filing_counts[chunk.metadata.source_filename] += 1
                        per_ticker_counts[chunk.metadata.ticker] += 1
                        break
                    continue

        for idx in ranked_indices:
            if len(selected) >= limit:
                break
            if idx in selected:
                continue
            chunk = self.chunks[idx]
            if not can_take(chunk):
                continue
            selected.append(idx)
            per_filing_counts[chunk.metadata.source_filename] += 1
            per_ticker_counts[chunk.metadata.ticker] += 1
        return selected[:limit]


def evidence_packet(query_plan: QueryPlan, results: list[SearchResult], max_chars: int = 1200) -> str:
    lines = [
        f"Question: {query_plan.normalized_query}",
        f"Detected companies: {', '.join(query_plan.tickers) if query_plan.tickers else 'none explicit'}",
        f"Detected years: {', '.join(str(year) for year in query_plan.years) if query_plan.years else 'none explicit'}",
        "",
        "Retrieved evidence:",
    ]
    for index, result in enumerate(results, start=1):
        meta = result.chunk.metadata
        snippet = result.chunk.text[:max_chars].strip()
        lines.extend(
            [
                f"[{index}] {meta.ticker} | {meta.company} | {meta.filing_type} | {meta.filing_date} | {meta.section_title or 'Unlabeled section'}",
                f"Source file: {meta.source_filename}",
                f"Why retrieved: {', '.join(result.reasons) if result.reasons else 'hybrid relevance'}",
                f"Snippet: {snippet}",
                "",
            ]
        )
    return "\n".join(lines).strip()
