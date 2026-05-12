"""
BM25 keyword search index.

Maintains an in-memory BM25 index over chunk texts for keyword-based retrieval.
Handles insurance-specific tokenization (preserving regulatory reference numbers,
policy terms, etc. as single tokens).
"""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class BM25Result:
    """A single BM25 search result."""
    chunk_id: str
    text: str
    score: float
    rank: int


# =============================================================================
# Tokenizer
# =============================================================================

# Patterns to preserve as single tokens (insurance-specific)
_PRESERVE_PATTERNS = [
    r"IRDAI/\S+",               # IRDAI circular numbers: IRDAI/NL/CIR/2024/123
    r"[A-Z]{2,}/\S+",           # Other regulatory refs: SEBI/HO/...
    r"\d+(?:\.\d+)+",           # Section numbers: 3.2.1
    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+",  # Multi-word proper nouns
]

_PRESERVE_RE = re.compile("|".join(_PRESERVE_PATTERNS))

# Standard split pattern
_TOKEN_SPLIT_RE = re.compile(r"[^\w/.-]+")


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25 indexing.

    - Preserves insurance-specific compound tokens (IRDAI refs, section numbers)
    - Lowercases everything
    - Strips single-character tokens (except numbers)
    """
    # Extract preserved tokens first
    preserved = _PRESERVE_RE.findall(text)

    # Standard tokenization
    tokens = _TOKEN_SPLIT_RE.split(text.lower())

    # Combine: standard tokens + preserved (lowercased)
    all_tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
    all_tokens.extend(t.lower() for t in preserved)

    return all_tokens


# =============================================================================
# BM25 Index
# =============================================================================

class BM25Index:
    """
    BM25 keyword search index over chunk texts.

    Build the index once after ingestion, then query it for keyword-based
    retrieval. The index is in-memory — rebuild after adding new chunks.
    """

    def __init__(self):
        self._index: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []
        self._tokenized_corpus: list[list[str]] = []

    @property
    def is_built(self) -> bool:
        """Whether the index has been built."""
        return self._index is not None

    @property
    def size(self) -> int:
        """Number of documents in the index."""
        return len(self._chunk_ids)

    def build_index(self, texts: list[str], chunk_ids: list[str]):
        """
        Build the BM25 index from scratch.

        Args:
            texts: List of chunk texts.
            chunk_ids: Parallel list of chunk identifiers.
        """
        if len(texts) != len(chunk_ids):
            raise ValueError("texts and chunk_ids must have the same length")

        self._texts = texts
        self._chunk_ids = chunk_ids
        self._tokenized_corpus = [tokenize(t) for t in texts]
        self._index = BM25Okapi(self._tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> list[BM25Result]:
        """
        Search the index with a query.

        Args:
            query: Search query string.
            top_k: Number of top results to return.

        Returns:
            List of BM25Result ordered by descending score.
        """
        if not self.is_built:
            raise RuntimeError("BM25 index not built. Call build_index() first.")

        tokenized_query = tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        # Get top-k indices sorted by score (descending)
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] > 0:  # skip zero-score results
                results.append(BM25Result(
                    chunk_id=self._chunk_ids[idx],
                    text=self._texts[idx],
                    score=float(scores[idx]),
                    rank=rank + 1,
                ))

        return results
