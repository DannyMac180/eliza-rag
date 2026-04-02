from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25Index:
    def __init__(self, tokenized_corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.tokenized_corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self.doc_count = len(tokenized_corpus)
        self.doc_lengths = np.array([len(doc) for doc in tokenized_corpus], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lengths)) if self.doc_count else 0.0
        self.term_frequencies = [Counter(doc) for doc in tokenized_corpus]
        self.doc_freq: dict[str, int] = defaultdict(int)
        for doc in tokenized_corpus:
            for term in set(doc):
                self.doc_freq[term] += 1

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count, dtype=np.float32)
        if not query_tokens or not self.doc_count:
            return scores

        for term in query_tokens:
            df = self.doc_freq.get(term)
            if not df:
                continue
            idf = math.log(1 + (self.doc_count - df + 0.5) / (df + 0.5))
            for doc_index, tf in enumerate(self.term_frequencies):
                term_freq = tf.get(term, 0)
                if not term_freq:
                    continue
                denom = term_freq + self.k1 * (
                    1 - self.b + self.b * (self.doc_lengths[doc_index] / max(self.avgdl, 1e-9))
                )
                scores[doc_index] += idf * (term_freq * (self.k1 + 1) / denom)
        return scores
