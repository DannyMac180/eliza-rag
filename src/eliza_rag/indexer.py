from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from .config import DEFAULT_DATASET_URL
from .embeddings import LocalDenseEncoder
from .models import ChunkRecord
from .preprocessing import build_chunks_for_filing


def ensure_dataset(raw_dir: Path, dataset_url: str = DEFAULT_DATASET_URL) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "edgar_corpus.zip"
    corpus_dir = raw_dir / "edgar_corpus"
    manifest_path = corpus_dir / "manifest.json"

    if manifest_path.exists():
        return corpus_dir

    if not zip_path.exists():
        urlretrieve(dataset_url, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(corpus_dir)

    return corpus_dir


def build_index(corpus_dir: Path, index_dir: Path, max_chunk_chars: int = 1600) -> dict[str, int]:
    txt_files = sorted(corpus_dir.glob("*.txt"))
    chunks: list[ChunkRecord] = []
    for path in txt_files:
        chunks.extend(build_chunks_for_filing(path, max_chunk_chars=max_chunk_chars))

    encoder = LocalDenseEncoder()
    embeddings = encoder.fit_transform([chunk.text for chunk in chunks])

    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = index_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict()) + "\n")

    np.save(index_dir / "embeddings.npy", embeddings.astype(np.float32))
    encoder.save(index_dir)

    summary = {
        "filings_indexed": len(txt_files),
        "chunks_indexed": len(chunks),
        "embedding_dim": int(embeddings.shape[1] if len(embeddings) else 0),
    }
    (index_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_index(index_dir: Path) -> tuple[list[ChunkRecord], np.ndarray, LocalDenseEncoder]:
    chunks_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    if not chunks_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(
            "Index files were not found. Run scripts/build_index.py before launching the app."
        )

    with chunks_path.open("r", encoding="utf-8") as handle:
        chunks = [ChunkRecord.from_dict(json.loads(line)) for line in handle if line.strip()]
    embeddings = np.load(embeddings_path)
    encoder = LocalDenseEncoder.load(index_dir)
    return chunks, embeddings, encoder
