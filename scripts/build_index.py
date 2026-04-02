from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from eliza_rag.config import AppConfig
    from eliza_rag.indexer import build_index, ensure_dataset
except ModuleNotFoundError as exc:
    missing = exc.name or "a required package"
    raise SystemExit(
        "Missing dependency while starting the index build: "
        f"`{missing}`.\n"
        "Create and activate the project virtualenv, then install dependencies:\n"
        "  python3 -m venv .venv\n"
        "  source .venv/bin/activate\n"
        "  pip install -e '.[dev]'"
    ) from exc


def main() -> None:
    config = AppConfig.from_env(project_root=ROOT)
    corpus_dir = ensure_dataset(config.raw_dir)
    summary = build_index(
        corpus_dir=corpus_dir,
        index_dir=config.index_dir,
        max_chunk_chars=config.max_chunk_chars,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
