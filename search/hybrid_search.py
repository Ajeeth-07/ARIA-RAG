"""
Hybrid search engine — combines vector similarity and BM25 keyword search
using Reciprocal Rank Fusion (RRF) or weighted scoring.

RRF is rank-based and immune to score scale differences between vector
and BM25, making it the recommended fusion strategy.
"""

from dataclasses import dataclass
from typing import Optional

import config
from vectorstore.chroma_store import ChromaStore, SearchResult
from search.bm25_search import BM25Index


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class HybridResult:
    """A search result with scores from both vector and BM25 search."""
    chunk_id: str
    text: str
    vector_score: float
    bm25_score: float
    hybrid_score: float
    metadata: dict
    vector_rank: int
    bm25_rank: int


# =============================================================================
# Hybrid Search Engine
# =============================================================================

class HybridSearchEngine:
    """
    Combines vector similarity search (pgvector) and BM25 keyword search.

    Usage:
        engine = HybridSearchEngine(vector_store, bm25_index, embedder)
        results = engine.search("What are the exclusions?", filters={"insurer": "HDFC Ergo"})
    """

    def __init__(
        self,
        vector_store: ChromaStore,
        bm25_index: BM25Index,
        embedder=None,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder

    def search(
        self,
        query: str,
        query_embedding: Optional[list[float]] = None,
        filters: Optional[dict] = None,
        top_k: int = config.SEARCH_TOP_K,
        alpha: float = config.HYBRID_ALPHA,
        fusion: str = "rrf",
    ) -> list[HybridResult]:
        """
        Run hybrid search combining vector and BM25 results.

        Args:
            query: Search query text.
            query_embedding: Pre-computed query embedding. If None and embedder
                             is set, it will be computed automatically.
            filters: Metadata filters for vector search (e.g. {'insurer': 'HDFC Ergo'}).
            top_k: Number of final results to return.
            alpha: Weight for vector score in weighted fusion (0.0-1.0).
            fusion: Fusion strategy — 'rrf' (Reciprocal Rank Fusion) or 'weighted'.

        Returns:
            List of HybridResult ordered by hybrid_score descending.
        """
        # Get query embedding
        if query_embedding is None:
            if self.embedder is None:
                raise ValueError(
                    "Either provide query_embedding or set embedder on the engine."
                )
            query_embedding = self.embedder.embed_text(query, input_type="query")

        # --- Run both searches ---
        # Retrieve more candidates than top_k for better fusion
        candidate_k = top_k * 3

        # Vector search (with metadata filtering)
        vector_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            filters=filters,
        )

        # BM25 search
        bm25_results = self.bm25_index.search(
            query=query,
            top_k=candidate_k,
        ) if self.bm25_index.is_built else []

        # --- Fuse results ---
        if fusion == "rrf":
            return self._fuse_rrf(vector_results, bm25_results, top_k)
        elif fusion == "weighted":
            return self._fuse_weighted(vector_results, bm25_results, alpha, top_k)
        else:
            raise ValueError(f"Unknown fusion strategy: {fusion}. Use 'rrf' or 'weighted'.")

    def _fuse_rrf(
        self,
        vector_results: list[SearchResult],
        bm25_results: list,
        top_k: int,
    ) -> list[HybridResult]:
        """
        Reciprocal Rank Fusion (RRF).

        RRF_score(d) = Σ 1/(k + rank_i(d))

        This is rank-based, so it's immune to score scale differences
        between vector and BM25.
        """
        k = config.RRF_K
        scores: dict[str, dict] = {}

        # Build a metadata lookup from vector results (the DB source of truth)
        metadata_lookup: dict[str, dict] = {}

        # Process vector results
        for rank, result in enumerate(vector_results, 1):
            metadata_lookup[result.chunk_id] = result.metadata
            scores[result.chunk_id] = {
                "text": result.text,
                "metadata": result.metadata,
                "vector_score": result.score,
                "bm25_score": 0.0,
                "vector_rank": rank,
                "bm25_rank": 0,
                "rrf_score": 1.0 / (k + rank),
            }

        # Process BM25 results
        for result in bm25_results:
            rank = result.rank
            if result.chunk_id in scores:
                # Chunk found by both — update BM25 info
                scores[result.chunk_id]["bm25_score"] = result.score
                scores[result.chunk_id]["bm25_rank"] = rank
                scores[result.chunk_id]["rrf_score"] += 1.0 / (k + rank)
            else:
                # BM25-only result — look up metadata from DB
                meta = metadata_lookup.get(result.chunk_id)
                if meta is None:
                    meta = self._lookup_metadata(result.chunk_id)

                scores[result.chunk_id] = {
                    "text": result.text,
                    "metadata": meta,
                    "vector_score": 0.0,
                    "bm25_score": result.score,
                    "vector_rank": 0,
                    "bm25_rank": rank,
                    "rrf_score": 1.0 / (k + rank),
                }

        # Sort by RRF score and return top_k
        sorted_ids = sorted(
            scores.keys(),
            key=lambda cid: scores[cid]["rrf_score"],
            reverse=True,
        )[:top_k]

        return [
            HybridResult(
                chunk_id=cid,
                text=scores[cid]["text"],
                vector_score=scores[cid]["vector_score"],
                bm25_score=scores[cid]["bm25_score"],
                hybrid_score=scores[cid]["rrf_score"],
                metadata=scores[cid]["metadata"],
                vector_rank=scores[cid]["vector_rank"],
                bm25_rank=scores[cid]["bm25_rank"],
            )
            for cid in sorted_ids
        ]

    def _fuse_weighted(
        self,
        vector_results: list[SearchResult],
        bm25_results: list,
        alpha: float,
        top_k: int,
    ) -> list[HybridResult]:
        """
        Weighted score fusion: hybrid = α × vector + (1-α) × bm25_normalized.

        BM25 scores are normalized to [0, 1] range before combining.
        """
        scores: dict[str, dict] = {}
        metadata_lookup: dict[str, dict] = {}

        # Process vector results
        for rank, result in enumerate(vector_results, 1):
            metadata_lookup[result.chunk_id] = result.metadata
            scores[result.chunk_id] = {
                "text": result.text,
                "metadata": result.metadata,
                "vector_score": result.score,
                "bm25_score": 0.0,
                "vector_rank": rank,
                "bm25_rank": 0,
            }

        # Normalize BM25 scores to [0, 1]
        if bm25_results:
            max_bm25 = max(r.score for r in bm25_results) if bm25_results else 1.0
            max_bm25 = max_bm25 if max_bm25 > 0 else 1.0

            for result in bm25_results:
                normalized_score = result.score / max_bm25
                rank = result.rank
                if result.chunk_id in scores:
                    scores[result.chunk_id]["bm25_score"] = normalized_score
                    scores[result.chunk_id]["bm25_rank"] = rank
                else:
                    meta = metadata_lookup.get(result.chunk_id)
                    if meta is None:
                        meta = self._lookup_metadata(result.chunk_id)

                    scores[result.chunk_id] = {
                        "text": result.text,
                        "metadata": meta,
                        "vector_score": 0.0,
                        "bm25_score": normalized_score,
                        "vector_rank": 0,
                        "bm25_rank": rank,
                    }

        # Compute hybrid scores
        for cid in scores:
            vs = scores[cid]["vector_score"]
            bs = scores[cid]["bm25_score"]
            scores[cid]["hybrid_score"] = alpha * vs + (1 - alpha) * bs

        # Sort and return
        sorted_ids = sorted(
            scores.keys(),
            key=lambda cid: scores[cid].get("hybrid_score", 0),
            reverse=True,
        )[:top_k]

        return [
            HybridResult(
                chunk_id=cid,
                text=scores[cid]["text"],
                vector_score=scores[cid]["vector_score"],
                bm25_score=scores[cid]["bm25_score"],
                hybrid_score=scores[cid].get("hybrid_score", 0),
                metadata=scores[cid]["metadata"],
                vector_rank=scores[cid]["vector_rank"],
                bm25_rank=scores[cid]["bm25_rank"],
            )
            for cid in sorted_ids
        ]

    def _lookup_metadata(self, chunk_id: str) -> dict:
        """
        Fetch metadata from ChromaDB for a chunk that was only found by BM25.
        Returns empty dict if chunk not found.
        """
        try:
            result = self.vector_store._collection.get(
                ids=[chunk_id],
                include=["metadatas"],
            )
            metas = result.get("metadatas") or []
            if metas:
                return metas[0] or {}
        except Exception:
            pass
        return {}
