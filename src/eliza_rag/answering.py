from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from .config import AppConfig
from .models import QueryPlan, SearchResult
from .retrieval import evidence_packet


@dataclass(slots=True)
class AnswerBundle:
    answer_markdown: str
    evidence_markdown: str
    prompt_preview: str
    api_calls: int


class AnswerGenerator:
    def __init__(self, config: AppConfig, prompt_path: Path):
        self.config = config
        self.prompt_template = prompt_path.read_text(encoding="utf-8")

    def generate(self, plan: QueryPlan, results: list[SearchResult]) -> AnswerBundle:
        evidence = evidence_packet(plan, results)
        prompt = self.prompt_template.format(
            question=plan.normalized_query,
            evidence=evidence,
            comparison_mode="true" if plan.is_comparison else "false",
            trend_mode="true" if plan.is_trend_question else "false",
        )

        if not self.config.openai_api_key:
            fallback = (
                "## Direct answer\n"
                "OPENAI_API_KEY is not set, so the app stopped before the single synthesis call.\n\n"
                "## Company-by-company comparison or timeline\n"
                "Use the retrieved evidence panel below to inspect the evidence packet that would be sent.\n\n"
                "## Evidence and citations\n"
                "The evidence packet is available below.\n\n"
                "## Uncertainties or missing evidence\n"
                "No final synthesis was produced because the generation API credentials are missing."
            )
            return AnswerBundle(
                answer_markdown=fallback,
                evidence_markdown=evidence,
                prompt_preview=prompt,
                api_calls=0,
            )

        client = OpenAI(api_key=self.config.openai_api_key, base_url=self.config.openai_base_url)
        try:
            response = client.responses.create(
                model=self.config.openai_model,
                input=prompt,
                temperature=0.15,
            )
            answer = getattr(response, "output_text", "").strip()
            api_calls = 1
        except Exception as exc:  # noqa: BLE001 - surface the API issue in the demo instead of crashing
            answer = (
                "## Direct answer\n"
                f"The final synthesis call failed: `{exc}`.\n\n"
                "## Company-by-company comparison or timeline\n"
                "No synthesized answer was produced because the single generation call failed.\n\n"
                "## Evidence and citations\n"
                "Use the retrieved evidence panel below to inspect the grounded context.\n\n"
                "## Uncertainties or missing evidence\n"
                "The retrieval stage succeeded, but answer generation could not complete."
            )
            api_calls = 1
        return AnswerBundle(
            answer_markdown=answer,
            evidence_markdown=evidence,
            prompt_preview=prompt,
            api_calls=api_calls,
        )
