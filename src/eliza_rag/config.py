from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATASET_URL = (
    "https://eliza-fde-assessment.s3.us-east-2.amazonaws.com/sec-filings/edgar_corpus.zip"
)


@dataclass(slots=True)
class AppConfig:
    project_root: Path
    raw_dir: Path
    index_dir: Path
    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str
    retrieve_k: int
    evidence_k: int
    max_chunk_chars: int

    @classmethod
    def from_env(cls, project_root: str | Path | None = None) -> "AppConfig":
        root = Path(project_root or os.getenv("PROJECT_ROOT") or Path.cwd()).resolve()
        data_root = root / "data"
        return cls(
            project_root=root,
            raw_dir=Path(os.getenv("RAW_DATA_DIR", data_root / "raw")).resolve(),
            index_dir=Path(os.getenv("INDEX_DIR", data_root / "index")).resolve(),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_base_url=os.getenv("OPENAI_BASE_URL"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            retrieve_k=int(os.getenv("RETRIEVE_K", "18")),
            evidence_k=int(os.getenv("EVIDENCE_K", "10")),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "1600")),
        )
