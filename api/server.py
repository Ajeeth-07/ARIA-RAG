"""
FastAPI server — API endpoints for document ingestion, search, and evaluation.

Run with:
    uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import shutil
import traceback
from typing import Optional
from contextlib import asynccontextmanager

# Ensure project root is on sys.path for local module imports
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, File, UploadFile, Form, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from ingestion.pipeline import IngestionPipeline, DocumentMetadata
from embeddings.voyage_embedder import VoyageEmbedder
from vectorstore.chroma_store import ChromaStore
from search.bm25_search import BM25Index
from search.retriever import Retriever


# =============================================================================
# Shared State (initialized on startup)
# =============================================================================

store: ChromaStore = None  # type: ignore
embedder: VoyageEmbedder = None  # type: ignore
bm25_index: BM25Index = None  # type: ignore
retriever: Retriever = None  # type: ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup, cleanup on shutdown."""
    global store, embedder, bm25_index, retriever

    # Ensure upload directory exists
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)

    # Initialize embedder
    embedder = VoyageEmbedder()

    # Connect to ChromaDB (embedded, persists to disk)
    store = ChromaStore()
    store.connect()

    # Initialize BM25 index
    bm25_index = BM25Index()
    _rebuild_bm25()

    # Initialize unified retriever
    retriever = Retriever(store, bm25_index, embedder)
    print("✓ Retriever initialized")

    yield

    # Cleanup (ChromaDB flushes to disk automatically)
    store.close()
    print("✓ ChromaDB closed")


app = FastAPI(
    title="AI RAG System",
    description="Insurance Sales Companion — Document Ingestion & Retrieval API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Helpers
# =============================================================================

def _rebuild_bm25():
    """Rebuild the BM25 index from all stored chunks."""
    global bm25_index
    texts, chunk_ids = store.get_all_texts_and_ids()
    if texts:
        bm25_index.build_index(texts, chunk_ids)
        print(f"✓ BM25 index built: {bm25_index.size} documents")
    else:
        print("⚠ No chunks in store — BM25 index is empty")


def _rebuild_bm25_with_enriched(records):
    """Rebuild BM25 using enriched texts from freshly ingested records."""
    global bm25_index
    # Get existing texts from DB + add new enriched texts
    existing_texts, existing_ids = store.get_all_texts_and_ids()
    new_texts = [r.enriched_text for r in records]
    new_ids = [r.chunk_id for r in records]
    
    # Combine (dedup by chunk_id, preferring new)
    seen = {}
    for cid, txt in zip(existing_ids, existing_texts):
        seen[cid] = txt
    for cid, txt in zip(new_ids, new_texts):
        seen[cid] = txt
    
    all_ids = list(seen.keys())
    all_texts = list(seen.values())
    
    if all_texts:
        bm25_index.build_index(all_texts, all_ids)
        print(f"✓ BM25 index built: {bm25_index.size} documents (enriched)")
    else:
        print("⚠ No chunks — BM25 index is empty")


# =============================================================================
# Request / Response Models
# =============================================================================

class SearchRequest(BaseModel):
    query: str
    mode: str = "hybrid"  # 'vector', 'bm25', 'hybrid'
    top_k: int = 10
    alpha: float = 0.7
    fusion: str = "rrf"  # 'rrf' or 'weighted'
    # Metadata filters
    insurer: Optional[str] = None
    lob: Optional[str] = None
    product: Optional[str] = None
    document_type: Optional[str] = None
    section_type: Optional[str] = None


class SearchResultItem(BaseModel):
    chunk_id: str
    text: str
    score: float
    rank: int
    mode: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    metadata: dict


class IngestResponse(BaseModel):
    status: str
    filename: str
    chunks_created: int
    chunks_embedded: int
    chunk_size: int
    chunk_overlap: int
    message: str


class EvalRequest(BaseModel):
    queries: list[dict]  # [{query, relevant_keywords, filters, description}]
    mode: str = "hybrid"
    top_k: int = 10
    alpha: float = 0.7
    fusion: str = "rrf"


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check — verifies NeonDB connection and index status."""
    try:
        stats = store.get_collection_stats()
        return {
            "status": "healthy",
            "database": "connected",
            "total_chunks": stats["total_chunks"],
            "bm25_index_size": bm25_index.size if bm25_index.is_built else 0,
            "embedder_cache_size": embedder.cache_size,
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(..., description="PDF, DOCX, or TXT file"),
    insurer: str = Form(default="", description="Insurer name"),
    lob: str = Form(default="", description="Line of Business"),
    product: str = Form(default="", description="Product name"),
    document_type: str = Form(default="", description="Document type"),
    chunk_size: int = Form(default=config.DEFAULT_CHUNK_SIZE, description="Chunk size in tokens"),
    chunk_overlap: int = Form(default=config.DEFAULT_CHUNK_OVERLAP, description="Overlap tokens"),
):
    """
    Ingest a document: upload → parse → chunk → embed → store in NeonDB.

    Supports PDF, DOCX, and TXT files. Metadata (insurer, LOB, product)
    is attached to every chunk for filtering during search.
    """
    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}",
        )

    # Save uploaded file temporarily
    upload_path = os.path.join(config.UPLOAD_DIR, file.filename)
    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Process: parse → chunk
        metadata = DocumentMetadata(
            insurer=insurer,
            lob=lob,
            product=product,
            document_type=document_type,
        )
        pipeline = IngestionPipeline(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        records = pipeline.process_file(upload_path, metadata)

        if not records:
            raise HTTPException(status_code=422, detail="No chunks could be extracted from the file.")

        # Embed using ENRICHED text (has metadata header for better semantic match)
        enriched_texts = [r.enriched_text for r in records]
        embeddings = embedder.embed_batch(enriched_texts, input_type="document")

        # Store RAW text in DB (for display), but embeddings are from enriched text
        chunk_ids = [r.chunk_id for r in records]
        raw_texts = [r.text for r in records]
        metadata_list = [
            {
                "doc_id": r.doc_id,
                "section_id": r.section_id,
                "insurer": r.insurer,
                "lob": r.lob,
                "product": r.product,
                "document_type": r.document_type,
                "source_file": r.source_file,
                "section_title": r.section_title,
                "section_type": r.section_type or "",
                "section_level": r.section_level,
                "chunk_index": r.chunk_index,
                "token_count": r.token_count,
                "chunk_size_config": r.chunk_size_config,
                "chunk_overlap_config": r.chunk_overlap_config,
                "content_hash": r.content_hash,
            }
            for r in records
        ]
        store.add_chunks(chunk_ids, raw_texts, embeddings, metadata_list)

        # Rebuild BM25 index with enriched texts
        _rebuild_bm25_with_enriched(records)

        return IngestResponse(
            status="success",
            filename=file.filename,
            chunks_created=len(records),
            chunks_embedded=len(embeddings),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            message=f"Successfully ingested {file.filename}: {len(records)} chunks stored in ChromaDB.",
        )

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # Cleanup uploaded file
        if os.path.exists(upload_path):
            os.remove(upload_path)


@app.post("/search", response_model=list[SearchResultItem])
async def search_documents(request: SearchRequest):
    """
    Search the knowledge base using vector, BM25, or hybrid mode.

    Supports metadata filtering by insurer, LOB, product, document_type, section_type.
    """
    if request.mode not in ("vector", "bm25", "hybrid"):
        raise HTTPException(status_code=400, detail="Mode must be 'vector', 'bm25', or 'hybrid'.")

    # Build filters
    filters = {}
    if request.insurer:
        filters["insurer"] = request.insurer
    if request.lob:
        filters["lob"] = request.lob
    if request.product:
        filters["product"] = request.product
    if request.document_type:
        filters["document_type"] = request.document_type
    if request.section_type:
        filters["section_type"] = request.section_type

    try:
        results = retriever.retrieve(
            query=request.query,
            mode=request.mode,
            filters=filters if filters else None,
            top_k=request.top_k,
            alpha=request.alpha,
            fusion=request.fusion,
        )

        return [
            SearchResultItem(
                chunk_id=r.chunk_id,
                text=r.text,
                score=round(r.score, 6),
                rank=r.rank,
                mode=r.mode,
                vector_score=round(r.vector_score, 6),
                bm25_score=round(r.bm25_score, 6),
                metadata=r.metadata,
            )
            for r in results
        ]

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get collection statistics — total chunks, breakdown by insurer/LOB/product."""
    try:
        stats = store.get_collection_stats()
        stats["bm25_index_size"] = bm25_index.size if bm25_index.is_built else 0
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete all chunks belonging to a specific document."""
    try:
        deleted = store.delete_by_document(doc_id)
        if deleted > 0:
            _rebuild_bm25()
        return {
            "status": "success",
            "doc_id": doc_id,
            "chunks_deleted": deleted,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/build-index")
async def build_vector_index(index_type: str = Query(default="hnsw", enum=["hnsw", "ivfflat"])):
    """ChromaDB manages HNSW indexing automatically. This endpoint is a no-op kept for API compatibility."""
    store.create_vector_index(index_type=index_type)
    return {
        "status": "success",
        "index_type": "hnsw",
        "message": "ChromaDB manages HNSW indexing automatically — no manual step needed.",
    }


@app.post("/eval")
async def evaluate_retrieval(request: EvalRequest):
    """
    Run retrieval evaluation on provided test queries.

    Send queries with expected keywords to measure retrieval quality.
    """
    from evaluation.eval_harness import (
        EvalHarness, EvalConfig, TestQuery,
        keyword_hit_rate,
    )

    test_queries = [
        TestQuery(
            query=q["query"],
            relevant_keywords=q.get("relevant_keywords", []),
            filters=q.get("filters"),
            description=q.get("description", ""),
        )
        for q in request.queries
    ]

    harness = EvalHarness(retriever)
    eval_config = EvalConfig(
        name=f"{request.mode}_eval",
        search_mode=request.mode,
        chunk_size=config.DEFAULT_CHUNK_SIZE,
        chunk_overlap=config.DEFAULT_CHUNK_OVERLAP,
        alpha=request.alpha,
        fusion=request.fusion,
        top_k=request.top_k,
    )

    metrics = harness.evaluate(test_queries, eval_config)

    return {
        "config": eval_config.name,
        "search_mode": request.mode,
        "top_k": request.top_k,
        "metrics": {
            "precision_at_k": round(metrics.precision_at_k, 4),
            "recall_at_k": round(metrics.recall_at_k, 4),
            "mrr": round(metrics.mrr, 4),
            "ndcg": round(metrics.ndcg, 4),
            "hit_rate": round(metrics.hit_rate, 4),
        },
    }


@app.post("/rebuild-bm25")
async def rebuild_bm25_index():
    """Manually rebuild the BM25 index."""
    _rebuild_bm25()
    return {
        "status": "success",
        "bm25_index_size": bm25_index.size,
    }


@app.delete("/clear-all")
async def clear_all_data():
    """
    Delete ALL chunks from ChromaDB and reset BM25 index.
    Use this before re-ingesting documents with updated pipeline.
    """
    try:
        deleted = store.clear_all()
        bm25_index._index = None
        bm25_index._chunk_ids = []
        bm25_index._texts = []
        bm25_index._tokenized_corpus = []
        return {
            "status": "success",
            "chunks_deleted": deleted,
            "message": f"Deleted {deleted} chunks. BM25 index reset. Ready for re-ingestion.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
