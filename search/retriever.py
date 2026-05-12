"""
Unified retriever — main interface for all search modes.

Provides a single `retrieve()` method that dispatches to vector-only,
BM25-only, or hybrid search based on the selected mode.
"""

from dataclasses import dataclass
from typing import Optional

import config
from embeddings.voyage_embedder import VoyageEmbedder
from vectorstore.chroma_store import ChromaStore, SearchResult
from search.bm25_search import BM25Index
from search.hybrid_search import HybridSearchEngine


# =============================================================================
# Data Model
# =============================================================================

@dataclass
class RetrievalResult:
    """Unified search result across all search modes."""
    chunk_id: str
    text: str
    score: float
    rank: int
    mode: str  # 'vector', 'bm25', or 'hybrid'
    metadata: dict
    # Breakdown scores (only for hybrid)
    vector_score: float = 0.0
    bm25_score: float = 0.0


# =============================================================================
# Retriever
# =============================================================================

class Retriever:
    """
    Main retrieval interface. Supports three search modes:
        - 'vector': Pure vector similarity search via pgvector
        - 'bm25': Pure BM25 keyword search
        - 'hybrid': Combined vector + BM25 with RRF/weighted fusion

    Usage:
        retriever = Retriever(vector_store, bm25_index, embedder)
        results = retriever.retrieve(
            query="What are the exclusions for motor insurance?",
            mode="hybrid",
            filters={"insurer": "HDFC Ergo", "lob": "Motor"},
        )
    """

    def __init__(
        self,
        vector_store: ChromaStore,
        bm25_index: BM25Index,
        embedder: VoyageEmbedder,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.hybrid_engine = HybridSearchEngine(
            vector_store=vector_store,
            bm25_index=bm25_index,
            embedder=embedder,
        )

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        filters: Optional[dict] = None,
        top_k: int = config.SEARCH_TOP_K,
        alpha: float = config.HYBRID_ALPHA,
        fusion: str = "rrf",
    ) -> list[RetrievalResult]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: Search query text.
            mode: Search mode — 'vector', 'bm25', or 'hybrid'.
            filters: Metadata filters (e.g. {'insurer': 'HDFC Ergo'}).
            top_k: Number of results.
            alpha: Weight for vector vs BM25 in weighted fusion.
            fusion: Fusion strategy for hybrid — 'rrf' or 'weighted'.

        Returns:
            List of RetrievalResult ordered by score descending.
        """
        if mode == "vector":
            return self._vector_search(query, filters, top_k)
        elif mode == "bm25":
            return self._bm25_search(query, top_k)
        elif mode == "hybrid":
            return self._hybrid_search(query, filters, top_k, alpha, fusion)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'vector', 'bm25', or 'hybrid'.")

    def _vector_search(
        self, query: str, filters: Optional[dict], top_k: int
    ) -> list[RetrievalResult]:
        """Pure vector similarity search."""
        query_embedding = self.embedder.embed_text(query, input_type="query")
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
        )

        return [
            RetrievalResult(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                rank=i + 1,
                mode="vector",
                metadata=r.metadata,
                vector_score=r.score,
            )
            for i, r in enumerate(results)
        ]

    def _bm25_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Pure BM25 keyword search with metadata lookup from DB."""
        if not self.bm25_index.is_built:
            print("⚠ BM25 index not built. Returning empty results.")
            return []

        results = self.bm25_index.search(query=query, top_k=top_k)

        retrieval_results = []
        for r in results:
            # Look up metadata from the DB for each BM25 result
            meta = self._lookup_metadata(r.chunk_id)
            retrieval_results.append(
                RetrievalResult(
                    chunk_id=r.chunk_id,
                    text=r.text,
                    score=r.score,
                    rank=r.rank,
                    mode="bm25",
                    metadata=meta,
                    bm25_score=r.score,
                )
            )

        return retrieval_results

    def _hybrid_search(
        self, query: str, filters: Optional[dict], top_k: int,
        alpha: float, fusion: str,
    ) -> list[RetrievalResult]:
        """Hybrid vector + BM25 search."""
        results = self.hybrid_engine.search(
            query=query,
            filters=filters,
            top_k=top_k,
            alpha=alpha,
            fusion=fusion,
        )

        return [
            RetrievalResult(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.hybrid_score,
                rank=i + 1,
                mode="hybrid",
                metadata=r.metadata,
                vector_score=r.vector_score,
                bm25_score=r.bm25_score,
            )
            for i, r in enumerate(results)
        ]

    def _lookup_metadata(self, chunk_id: str) -> dict:
        """Fetch metadata from ChromaDB for a chunk."""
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
