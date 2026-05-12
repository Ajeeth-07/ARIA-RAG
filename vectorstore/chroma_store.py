"""
ChromaDB-backed vector store with metadata filtering.

Uses ChromaDB in embedded (persistent) mode — no external database required.
Data is persisted to disk at CHROMA_PERSIST_DIR and survives restarts.

ChromaDB handles:
    - Vector storage and HNSW indexing automatically
    - Metadata filtering via `where` dicts (same as our SQL WHERE clauses)
    - Cosine similarity search out of the box
"""

from typing import Optional
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

import config


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class SearchResult:
    """A single search result from the vector store."""
    chunk_id: str
    text: str
    score: float        # cosine similarity (1.0 = identical)
    metadata: dict


# =============================================================================
# ChromaStore
# =============================================================================

class ChromaStore:
    """
    Vector store backed by ChromaDB (embedded, persistent).

    Exposes the same public interface as the old PGVectorStore so all
    dependent code (hybrid_search, retriever, server) only needs an
    import swap.

    Features:
        - Zero-config setup — persists to ./chroma_db automatically
        - HNSW indexing managed by ChromaDB
        - Metadata filtering via ChromaDB `where` syntax
        - Batch upsert with automatic deduplication
        - Collection stats via ChromaDB metadata queries
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or config.CHROMA_COLLECTION_NAME
        self._client: chromadb.PersistentClient = None
        self._collection = None

    def connect(self):
        """
        Initialize ChromaDB client and get/create the collection.

        ChromaDB creates the persist_dir automatically if it doesn't exist.
        """
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        # get_or_create ensures idempotent startup
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},   # use cosine similarity
        )

        count = self._collection.count()
        print(f"[OK] ChromaDB connected - collection '{self.collection_name}' "
              f"({count} chunks, persist_dir={self.persist_dir})")

    def close(self):
        """
        ChromaDB embedded client doesn't need explicit closing.
        Data is flushed to disk automatically on each write.
        """
        self._client = None
        self._collection = None

    def add_chunks(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata_list: list[dict],
    ):
        """
        Batch upsert chunks with embeddings and metadata.

        ChromaDB's `upsert` handles duplicates automatically —
        existing chunk_ids are updated, new ones are inserted.
        """
        if not chunk_ids:
            return

        # Deduplicate by chunk_id (keep last occurrence, same as before)
        seen: dict[str, tuple] = {}
        for chunk_id, text, embedding, meta in zip(
            chunk_ids, texts, embeddings, metadata_list
        ):
            # ChromaDB metadata values must be str/int/float/bool — no None
            clean_meta = {
                k: (v if v is not None else "")
                for k, v in meta.items()
            }
            seen[chunk_id] = (text, [float(v) for v in embedding], clean_meta)

        ids = list(seen.keys())
        docs = [seen[cid][0] for cid in ids]
        embs = [seen[cid][1] for cid in ids]
        metas = [seen[cid][2] for cid in ids]

        # ChromaDB upserts in batches automatically
        self._collection.upsert(
            ids=ids,
            documents=docs,
            embeddings=embs,
            metadatas=metas,
        )

        total = self._collection.count()
        print(f"   ✓ Upserted {len(ids)} chunks — total in store: {total}")

    def search(
        self,
        query_embedding: list[float],
        top_k: int = config.SEARCH_TOP_K,
        filters: Optional[dict] = None,
    ) -> list[SearchResult]:
        """
        Vector similarity search with optional metadata filtering.

        Args:
            query_embedding: Query embedding vector (1024-dim).
            top_k: Number of results to return.
            filters: Optional metadata filters, e.g. {'insurer': 'HDFC Ergo'}.

        Returns:
            List of SearchResult ordered by descending similarity.
        """
        # Build ChromaDB `where` filter from our filters dict
        where = self._build_where(filters)

        query_kwargs = {
            "query_embeddings": [[float(v) for v in query_embedding]],
            "n_results": min(top_k, self._collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        results = self._collection.query(**query_kwargs)

        search_results = []
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            # ChromaDB cosine distance = 1 - similarity → convert back
            similarity = 1.0 - float(distance)
            search_results.append(SearchResult(
                chunk_id=chunk_id,
                text=text,
                score=max(0.0, similarity),  # clamp to [0, 1]
                metadata=meta or {},
            ))

        return search_results

    def get_all_texts_and_ids(self) -> tuple[list[str], list[str]]:
        """
        Retrieve all chunk texts and IDs. Used to rebuild the BM25 index.

        Returns:
            (texts, chunk_ids) — parallel lists.
        """
        total = self._collection.count()
        if total == 0:
            return [], []

        result = self._collection.get(
            include=["documents"],
            limit=total,
        )
        chunk_ids = result["ids"]
        texts = result["documents"]
        return texts, chunk_ids

    def delete_by_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to a specific document."""
        # Find all chunk_ids for this doc_id
        result = self._collection.get(
            where={"doc_id": doc_id},
            include=[],  # just IDs
        )
        ids_to_delete = result["ids"]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def clear_all(self) -> int:
        """Delete ALL chunks from the collection."""
        total = self._collection.count()
        if total > 0:
            # Delete and recreate the collection (fastest way to clear)
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return total

    def get_collection_stats(self) -> dict:
        """Get statistics about the stored collection."""
        total = self._collection.count()
        if total == 0:
            return {
                "total_chunks": 0,
                "by_insurer": {},
                "by_lob": {},
                "by_product": {},
                "by_document": {},
            }

        # Fetch all metadata for aggregation
        result = self._collection.get(include=["metadatas"], limit=total)
        metas = result["metadatas"] or []

        by_insurer: dict[str, int] = {}
        by_lob: dict[str, int] = {}
        by_product: dict[str, int] = {}
        by_document: dict[str, int] = {}

        for meta in metas:
            if not meta:
                continue
            insurer = meta.get("insurer") or "(empty)"
            lob = meta.get("lob") or "(empty)"
            product = meta.get("product") or "(empty)"
            source = meta.get("source_file") or "(empty)"

            by_insurer[insurer] = by_insurer.get(insurer, 0) + 1
            by_lob[lob] = by_lob.get(lob, 0) + 1
            by_product[product] = by_product.get(product, 0) + 1
            by_document[source] = by_document.get(source, 0) + 1

        return {
            "total_chunks": total,
            "by_insurer": by_insurer,
            "by_lob": by_lob,
            "by_product": by_product,
            "by_document": by_document,
        }

    def create_vector_index(self, index_type: str = "hnsw"):
        """
        ChromaDB manages HNSW indexing automatically — no manual step needed.
        This method exists for API compatibility with the old PGVectorStore.
        """
        print(f"ℹ ChromaDB manages HNSW indexing automatically. "
              f"No manual index creation required.")

    @staticmethod
    def _build_where(filters: Optional[dict]) -> Optional[dict]:
        """
        Convert our flat filters dict to ChromaDB `where` format.

        Single filter:  {"insurer": "HDFC Ergo"}
        Multiple:       {"$and": [{"insurer": {"$eq": "HDFC Ergo"}},
                                   {"lob": {"$eq": "Motor"}}]}
        """
        if not filters:
            return None

        valid_keys = {
            "insurer", "lob", "product", "document_type",
            "section_type", "source_file", "doc_id",
        }
        clauses = [
            {key: {"$eq": value}}
            for key, value in filters.items()
            if key in valid_keys and value
        ]

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}
