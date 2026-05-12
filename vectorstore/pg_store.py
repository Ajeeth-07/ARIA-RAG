"""
pgvector-backed vector store with metadata filtering.

Connects to NeonDB (cloud PostgreSQL + pgvector) via DATABASE_URL.
Provides ACID-compliant vector storage with SQL-based metadata filtering
and HNSW/IVFFlat indexing.
"""

from typing import Optional
from dataclasses import dataclass

import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
from pgvector.psycopg2 import register_vector

import config


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class SearchResult:
    """A single search result from the vector store."""
    chunk_id: str
    text: str
    score: float  # cosine similarity (1.0 = identical)
    metadata: dict


# =============================================================================
# PGVectorStore
# =============================================================================

class PGVectorStore:
    """
    Vector store backed by NeonDB (PostgreSQL + pgvector).

    Features:
        - HNSW index for fast approximate nearest neighbor search
        - SQL WHERE clause for metadata filtering
        - Batch upsert with ON CONFLICT handling
        - Collection stats via SQL aggregates
    """

    TABLE_NAME = "chunks"

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or config.DATABASE_URL
        if not self.database_url:
            raise ValueError(
                "DATABASE_URL is required. Set it in .env or pass it directly.\n"
                "NeonDB format: postgresql://user:pass@ep-xxx.us-east-2.aws.neon.tech/neondb?sslmode=require"
            )
        self.conn = None

    def connect(self):
        """Establish connection to NeonDB and ensure schema exists."""
        self.conn = psycopg2.connect(self.database_url)
        self.conn.autocommit = True

        # Ensure pgvector extension and table exist first
        self._ensure_schema()

        # Then register pgvector mapping
        register_vector(self.conn)

    def close(self):
        """Close the database connection."""
        if self.conn and not self.conn.closed:
            self.conn.close()

    def _ensure_schema(self):
        """Create the pgvector extension and chunks table if they don't exist."""
        with self.conn.cursor() as cur:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Create chunks table
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.TABLE_NAME} (
                    chunk_id        TEXT PRIMARY KEY,
                    doc_id          TEXT NOT NULL,
                    section_id      TEXT NOT NULL,
                    text            TEXT NOT NULL,
                    embedding       vector({config.VOYAGE_EMBEDDING_DIM}),

                    -- Document-level metadata
                    insurer         TEXT DEFAULT '',
                    lob             TEXT DEFAULT '',
                    product         TEXT DEFAULT '',
                    document_type   TEXT DEFAULT '',
                    source_file     TEXT DEFAULT '',

                    -- Section-level metadata
                    section_title   TEXT DEFAULT '',
                    section_type    TEXT DEFAULT '',
                    section_level   INTEGER DEFAULT 1,

                    -- Chunk metadata
                    chunk_index     INTEGER DEFAULT 0,
                    token_count     INTEGER DEFAULT 0,
                    chunk_size_config   INTEGER DEFAULT 0,
                    chunk_overlap_config INTEGER DEFAULT 0,
                    content_hash    TEXT DEFAULT '',
                    ingested_at     TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            # Create indexes for metadata filtering
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_insurer
                ON {self.TABLE_NAME} (insurer);
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_lob
                ON {self.TABLE_NAME} (lob);
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_product
                ON {self.TABLE_NAME} (product);
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
                ON {self.TABLE_NAME} (doc_id);
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_section_type
                ON {self.TABLE_NAME} (section_type);
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_chunks_content_hash
                ON {self.TABLE_NAME} (content_hash);
            """)

    def create_vector_index(self, index_type: str = "hnsw"):
        """
        Create a vector similarity index. Call after bulk ingestion.

        Args:
            index_type: 'hnsw' (faster search, more RAM) or 'ivfflat' (less RAM).
        """
        with self.conn.cursor() as cur:
            if index_type == "hnsw":
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                    ON {self.TABLE_NAME}
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 200);
                """)
            elif index_type == "ivfflat":
                # IVFFlat needs to know the number of lists; sqrt(n) is a good default
                cur.execute(f"""
                    SELECT COUNT(*) FROM {self.TABLE_NAME};
                """)
                count = cur.fetchone()[0]
                n_lists = max(1, int(count ** 0.5))
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_ivfflat
                    ON {self.TABLE_NAME}
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = {n_lists});
                """)
            else:
                raise ValueError(f"Unknown index type: {index_type}. Use 'hnsw' or 'ivfflat'.")

    def add_chunks(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadata_list: list[dict],
    ):
        """
        Batch insert chunks with embeddings and metadata.
        Uses ON CONFLICT to upsert (update on duplicate chunk_id).

        NOTE: Embeddings are converted to pgvector string format because
        execute_values bypasses psycopg2 type adapters (numpy arrays
        would be stored as NULL otherwise).
        """
        # Build rows and deduplicate by chunk_id (keep last occurrence)
        seen: dict[str, tuple] = {}
        for chunk_id, text, embedding, meta in zip(
            chunk_ids, texts, embeddings, metadata_list
        ):
            # Convert embedding to pgvector string format: '[0.1,0.2,...]'
            emb_str = "[" + ",".join(str(float(v)) for v in embedding) + "]"

            seen[chunk_id] = (
                chunk_id,
                meta.get("doc_id", ""),
                meta.get("section_id", ""),
                text,
                emb_str,
                meta.get("insurer", ""),
                meta.get("lob", ""),
                meta.get("product", ""),
                meta.get("document_type", ""),
                meta.get("source_file", ""),
                meta.get("section_title", ""),
                meta.get("section_type", ""),
                meta.get("section_level", 1),
                meta.get("chunk_index", 0),
                meta.get("token_count", 0),
                meta.get("chunk_size_config", 0),
                meta.get("chunk_overlap_config", 0),
                meta.get("content_hash", ""),
            )
        rows = list(seen.values())

        with self.conn.cursor() as cur:
            execute_values(
                cur,
                f"""
                INSERT INTO {self.TABLE_NAME} (
                    chunk_id, doc_id, section_id, text, embedding,
                    insurer, lob, product, document_type, source_file,
                    section_title, section_type, section_level,
                    chunk_index, token_count,
                    chunk_size_config, chunk_overlap_config, content_hash
                ) VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    insurer = EXCLUDED.insurer,
                    lob = EXCLUDED.lob,
                    product = EXCLUDED.product,
                    document_type = EXCLUDED.document_type,
                    source_file = EXCLUDED.source_file,
                    section_title = EXCLUDED.section_title,
                    section_type = EXCLUDED.section_type,
                    section_level = EXCLUDED.section_level,
                    chunk_index = EXCLUDED.chunk_index,
                    token_count = EXCLUDED.token_count,
                    chunk_size_config = EXCLUDED.chunk_size_config,
                    chunk_overlap_config = EXCLUDED.chunk_overlap_config,
                    content_hash = EXCLUDED.content_hash
                """,
                rows,
            )

            # Verify embeddings were actually stored
            cur.execute(f"""
                SELECT COUNT(*) FROM {self.TABLE_NAME}
                WHERE embedding IS NULL;
            """)
            null_count = cur.fetchone()[0]
            if null_count > 0:
                print(f"   ⚠ WARNING: {null_count} chunks have NULL embeddings!")
            else:
                print(f"   ✓ All {len(rows)} embeddings stored successfully")

    def clear_all(self) -> int:
        """Delete ALL chunks from the store. Use before re-ingestion."""
        with self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.TABLE_NAME};")
            deleted = cur.rowcount
            # Also drop and recreate vector indexes
            cur.execute(f"DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;")
            cur.execute(f"DROP INDEX IF EXISTS idx_chunks_embedding_ivfflat;")
            return deleted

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
            filters: Optional dict of metadata filters.

        Returns:
            List of SearchResult ordered by descending similarity.
        """
        # Convert to pgvector string format for consistency
        query_vec = "[" + ",".join(str(float(v)) for v in query_embedding) + "]"

        # Build WHERE clause from filters
        where_clauses = []
        params = []

        if filters:
            for key, value in filters.items():
                if value and key in (
                    "insurer", "lob", "product", "document_type",
                    "section_type", "source_file", "doc_id"
                ):
                    where_clauses.append(f"{key} = %s")
                    params.append(value)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        query = f"""
            SELECT
                chunk_id, text,
                1 - (embedding <=> %s::vector) AS similarity,
                doc_id, section_id, insurer, lob, product,
                document_type, source_file, section_title,
                section_type, section_level, chunk_index, token_count
            FROM {self.TABLE_NAME}
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """

        all_params = [query_vec] + params + [query_vec, top_k]

        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, all_params)
            rows = cur.fetchall()

        results = []
        for row in rows:
            metadata = {
                "doc_id": row["doc_id"],
                "section_id": row["section_id"],
                "insurer": row["insurer"],
                "lob": row["lob"],
                "product": row["product"],
                "document_type": row["document_type"],
                "source_file": row["source_file"],
                "section_title": row["section_title"],
                "section_type": row["section_type"],
                "section_level": row["section_level"],
                "chunk_index": row["chunk_index"],
                "token_count": row["token_count"],
            }
            results.append(SearchResult(
                chunk_id=row["chunk_id"],
                text=row["text"],
                score=float(row["similarity"]),
                metadata=metadata,
            ))

        return results

    def delete_by_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document."""
        with self.conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.TABLE_NAME} WHERE doc_id = %s;",
                (doc_id,),
            )
            return cur.rowcount

    def get_all_texts_and_ids(self) -> tuple[list[str], list[str]]:
        """
        Retrieve all chunk texts and IDs. Used for building the BM25 index.

        Returns:
            (texts, chunk_ids) — parallel lists.
        """
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_id, text FROM {self.TABLE_NAME} ORDER BY chunk_id;"
            )
            rows = cur.fetchall()

        chunk_ids = [row[0] for row in rows]
        texts = [row[1] for row in rows]
        return texts, chunk_ids

    def get_collection_stats(self) -> dict:
        """Get statistics about the stored collection."""
        stats = {}

        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(f"SELECT COUNT(*) as total FROM {self.TABLE_NAME};")
            stats["total_chunks"] = cur.fetchone()["total"]

            cur.execute(f"""
                SELECT insurer, COUNT(*) as count
                FROM {self.TABLE_NAME}
                GROUP BY insurer ORDER BY count DESC;
            """)
            stats["by_insurer"] = {
                row["insurer"] or "(empty)": row["count"]
                for row in cur.fetchall()
            }

            cur.execute(f"""
                SELECT lob, COUNT(*) as count
                FROM {self.TABLE_NAME}
                GROUP BY lob ORDER BY count DESC;
            """)
            stats["by_lob"] = {
                row["lob"] or "(empty)": row["count"]
                for row in cur.fetchall()
            }

            cur.execute(f"""
                SELECT product, COUNT(*) as count
                FROM {self.TABLE_NAME}
                GROUP BY product ORDER BY count DESC;
            """)
            stats["by_product"] = {
                row["product"] or "(empty)": row["count"]
                for row in cur.fetchall()
            }

            cur.execute(f"""
                SELECT source_file, COUNT(*) as count
                FROM {self.TABLE_NAME}
                GROUP BY source_file ORDER BY count DESC;
            """)
            stats["by_document"] = {
                row["source_file"] or "(empty)": row["count"]
                for row in cur.fetchall()
            }

        return stats
