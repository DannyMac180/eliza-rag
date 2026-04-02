from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class LocalDenseEncoder:
    """Lightweight dense semantic encoder using TF-IDF + SVD."""

    def __init__(self, n_components: int = 256):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.92,
        )
        self.reducer: TruncatedSVD | None = None
        self._is_fit = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.n_components), dtype=np.float32)

        matrix = self.vectorizer.fit_transform(texts)
        n_features = matrix.shape[1]
        n_components = max(8, min(self.n_components, max(8, n_features - 1)))
        if n_features <= 8:
            dense = matrix.toarray().astype(np.float32)
            dense = _row_normalize(dense)
            self.reducer = None
            self.n_components = dense.shape[1]
            self._is_fit = True
            return dense

        self.reducer = TruncatedSVD(n_components=n_components, random_state=42)
        dense = self.reducer.fit_transform(matrix).astype(np.float32)
        dense = _row_normalize(dense)
        self.n_components = n_components
        self._is_fit = True
        return dense

    def transform(self, texts: list[str]) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("Encoder must be fit before transform().")
        matrix = self.vectorizer.transform(texts)
        if self.reducer is None:
            dense = matrix.toarray().astype(np.float32)
        else:
            dense = self.reducer.transform(matrix).astype(np.float32)
        return _row_normalize(dense)

    def save(self, directory: Path) -> None:
        if not self._is_fit:
            raise RuntimeError("Cannot save an unfitted encoder.")
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "encoder.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "n_components": self.n_components,
                    "vectorizer": self.vectorizer,
                    "reducer": self.reducer,
                },
                handle,
            )

    @classmethod
    def load(cls, directory: Path) -> "LocalDenseEncoder":
        with (directory / "encoder.pkl").open("rb") as handle:
            metadata = pickle.load(handle)
        encoder = cls(n_components=int(metadata["n_components"]))
        encoder.vectorizer = metadata["vectorizer"]
        encoder.reducer = metadata["reducer"]
        encoder._is_fit = True
        return encoder


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
