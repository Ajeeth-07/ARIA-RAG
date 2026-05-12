"""
AI RAG System — CLI Entry Point

Commands:
    ingest      Ingest a file or directory with metadata
    search      Interactive search with mode selection
    eval        Run evaluation harness on test queries
    compare     Compare chunk sizes and search modes
    stats       Show collection statistics
    build-index Build HNSW vector index (run after bulk ingestion)
"""

import argparse
import sys
import os
import json

from rich.console import Console
from rich.panel import Panel

import config

console = Console()


def cmd_ingest(args):
    """Ingest a file or directory into the RAG system."""
    from ingestion.pipeline import IngestionPipeline, DocumentMetadata
    from embeddings.voyage_embedder import VoyageEmbedder
    from vectorstore.pg_store import PGVectorStore
    from search.bm25_search import BM25Index

    metadata = DocumentMetadata(
        insurer=args.insurer or "",
        lob=args.lob or "",
        product=args.product or "",
        document_type=args.doc_type or "",
    )

    # Process files
    pipeline = IngestionPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if os.path.isfile(args.path):
        records = pipeline.process_file(args.path, metadata)
    elif os.path.isdir(args.path):
        records = pipeline.process_directory(args.path, metadata)
    else:
        console.print(f"[red]✗ Path not found: {args.path}[/]")
        sys.exit(1)

    if not records:
        console.print("[yellow]No chunks produced.[/]")
        return

    # Embed
    console.print("\n[bold cyan]🔗 Generating embeddings...[/]")
    embedder = VoyageEmbedder()
    texts = [r.text for r in records]
    embeddings = embedder.embed_batch(texts, input_type="document")
    console.print(f"   Embedded {len(embeddings)} chunks ({embedder.cache_size} unique)")

    # Store in pgvector
    console.print("\n[bold cyan]💾 Storing in pgvector...[/]")
    store = PGVectorStore()
    store.connect()

    chunk_ids = [r.chunk_id for r in records]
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

    store.add_chunks(chunk_ids, texts, embeddings, metadata_list)
    store.close()

    console.print(f"\n[bold green]✓ Ingestion complete![/] {len(records)} chunks stored.")


def cmd_search(args):
    """Run a search query."""
    from embeddings.voyage_embedder import VoyageEmbedder
    from vectorstore.pg_store import PGVectorStore
    from search.bm25_search import BM25Index
    from search.retriever import Retriever

    # Initialize components
    embedder = VoyageEmbedder()
    store = PGVectorStore()
    store.connect()

    bm25 = BM25Index()
    if args.mode in ("bm25", "hybrid"):
        console.print("[dim]Building BM25 index...[/]")
        texts, chunk_ids = store.get_all_texts_and_ids()
        if texts:
            bm25.build_index(texts, chunk_ids)
            console.print(f"[dim]BM25 index: {bm25.size} documents[/]")

    retriever = Retriever(store, bm25, embedder)

    # Build filters
    filters = {}
    if args.insurer:
        filters["insurer"] = args.insurer
    if args.lob:
        filters["lob"] = args.lob
    if args.product:
        filters["product"] = args.product

    # Run search
    console.print(f"\n[bold]Query:[/] {args.query}")
    console.print(f"[dim]Mode: {args.mode} | Top-K: {args.top_k} | Filters: {filters or 'none'}[/]\n")

    results = retriever.retrieve(
        query=args.query,
        mode=args.mode,
        filters=filters if filters else None,
        top_k=args.top_k,
        alpha=args.alpha,
        fusion=args.fusion,
    )

    retriever.print_results(results, show_text=not args.no_text)
    store.close()


def cmd_eval(args):
    """Run evaluation on test queries."""
    from embeddings.voyage_embedder import VoyageEmbedder
    from vectorstore.pg_store import PGVectorStore
    from search.bm25_search import BM25Index
    from search.retriever import Retriever
    from evaluation.eval_harness import EvalHarness, EvalConfig, load_test_queries

    # Load test queries
    test_queries = load_test_queries(args.queries_file)
    console.print(f"Loaded {len(test_queries)} test queries from {args.queries_file}")

    # Initialize components
    embedder = VoyageEmbedder()
    store = PGVectorStore()
    store.connect()

    bm25 = BM25Index()
    texts, chunk_ids = store.get_all_texts_and_ids()
    if texts:
        bm25.build_index(texts, chunk_ids)

    retriever = Retriever(store, bm25, embedder)
    harness = EvalHarness(retriever)

    # Run evaluation
    eval_config = EvalConfig(
        name=f"{args.mode}_{args.chunk_size}",
        search_mode=args.mode,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        alpha=args.alpha,
        fusion=args.fusion,
        top_k=args.top_k,
    )

    metrics = harness.evaluate(test_queries, eval_config)

    console.print(Panel(
        f"[green]Precision@{metrics.k}:[/] {metrics.precision_at_k:.4f}\n"
        f"[green]Recall@{metrics.k}:[/]    {metrics.recall_at_k:.4f}\n"
        f"[blue]MRR:[/]            {metrics.mrr:.4f}\n"
        f"[magenta]nDCG@{metrics.k}:[/]      {metrics.ndcg:.4f}\n"
        f"[yellow]Hit Rate:[/]       {metrics.hit_rate:.2%}",
        title=f"Evaluation: {eval_config.name}",
    ))

    store.close()


def cmd_compare(args):
    """Compare multiple chunk sizes and search modes."""
    from embeddings.voyage_embedder import VoyageEmbedder
    from vectorstore.pg_store import PGVectorStore
    from search.bm25_search import BM25Index
    from search.retriever import Retriever
    from evaluation.eval_harness import EvalHarness, EvalConfig, load_test_queries

    # Load test queries
    test_queries = load_test_queries(args.queries_file)

    # Initialize
    embedder = VoyageEmbedder()
    store = PGVectorStore()
    store.connect()

    bm25 = BM25Index()
    texts, chunk_ids = store.get_all_texts_and_ids()
    if texts:
        bm25.build_index(texts, chunk_ids)

    retriever = Retriever(store, bm25, embedder)
    harness = EvalHarness(retriever)

    # Build configs to compare
    sizes = [int(s) for s in args.sizes.split(",")]
    modes = args.modes.split(",")

    configs = []
    for mode in modes:
        for size in sizes:
            configs.append(EvalConfig(
                name=f"{mode}_{size}",
                search_mode=mode,
                chunk_size=size,
                chunk_overlap=int(size * config.CHUNK_OVERLAP_RATIO),
                alpha=args.alpha,
                fusion=args.fusion,
                top_k=args.top_k,
            ))

    # Run comparison
    harness.compare(configs, test_queries)
    store.close()


def cmd_stats(args):
    """Show collection statistics."""
    from vectorstore.pg_store import PGVectorStore

    store = PGVectorStore()
    store.connect()
    stats = store.get_collection_stats()
    store.close()

    console.print(Panel(
        f"[bold]Total Chunks:[/] {stats['total_chunks']}\n\n"
        f"[bold]By Insurer:[/]\n" +
        "\n".join(f"  {k}: {v}" for k, v in stats.get("by_insurer", {}).items()) + "\n\n"
        f"[bold]By LOB:[/]\n" +
        "\n".join(f"  {k}: {v}" for k, v in stats.get("by_lob", {}).items()) + "\n\n"
        f"[bold]By Product:[/]\n" +
        "\n".join(f"  {k}: {v}" for k, v in stats.get("by_product", {}).items()) + "\n\n"
        f"[bold]By Document:[/]\n" +
        "\n".join(f"  {k}: {v}" for k, v in stats.get("by_document", {}).items()),
        title="📊 Collection Stats",
    ))


def cmd_build_index(args):
    """Build HNSW/IVFFlat vector index."""
    from vectorstore.pg_store import PGVectorStore

    store = PGVectorStore()
    store.connect()
    console.print(f"[bold]Building {args.type} index...[/]")
    store.create_vector_index(index_type=args.type)
    store.close()
    console.print(f"[bold green]✓ {args.type.upper()} index created.[/]")


# =============================================================================
# Argument Parser
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="AI RAG System for Insurance Sales Companion",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- ingest ---
    p_ingest = subparsers.add_parser("ingest", help="Ingest a file or directory")
    p_ingest.add_argument("path", help="File or directory path")
    p_ingest.add_argument("--insurer", help="Insurer name (e.g. 'HDFC Ergo')")
    p_ingest.add_argument("--lob", help="Line of Business (e.g. 'Motor')")
    p_ingest.add_argument("--product", help="Product name (e.g. 'Motor OD')")
    p_ingest.add_argument("--doc-type", help="Document type (e.g. 'policy_wording')")
    p_ingest.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE)
    p_ingest.add_argument("--chunk-overlap", type=int, default=config.DEFAULT_CHUNK_OVERLAP)

    # --- search ---
    p_search = subparsers.add_parser("search", help="Search the knowledge base")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    p_search.add_argument("--insurer", help="Filter by insurer")
    p_search.add_argument("--lob", help="Filter by LOB")
    p_search.add_argument("--product", help="Filter by product")
    p_search.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    p_search.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    p_search.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    p_search.add_argument("--no-text", action="store_true", help="Hide text previews")

    # --- eval ---
    p_eval = subparsers.add_parser("eval", help="Run retrieval evaluation")
    p_eval.add_argument("--queries-file", default=os.path.join(config.PROJECT_ROOT, "evaluation", "test_queries.json"))
    p_eval.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="hybrid")
    p_eval.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE)
    p_eval.add_argument("--chunk-overlap", type=int, default=config.DEFAULT_CHUNK_OVERLAP)
    p_eval.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    p_eval.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    p_eval.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")

    # --- compare ---
    p_compare = subparsers.add_parser("compare", help="Compare configurations")
    p_compare.add_argument("--sizes", default="512,1024,1536", help="Comma-separated chunk sizes")
    p_compare.add_argument("--modes", default="vector,hybrid", help="Comma-separated search modes")
    p_compare.add_argument("--queries-file", default=os.path.join(config.PROJECT_ROOT, "evaluation", "test_queries.json"))
    p_compare.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    p_compare.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    p_compare.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")

    # --- stats ---
    subparsers.add_parser("stats", help="Show collection statistics")

    # --- build-index ---
    p_index = subparsers.add_parser("build-index", help="Build vector index")
    p_index.add_argument("--type", choices=["hnsw", "ivfflat"], default="hnsw")

    return parser


# =============================================================================
# Main
# =============================================================================

def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    console.print(Panel(
        "[bold]AI RAG System[/] — Insurance Sales Companion",
        style="bold blue",
    ))

    commands = {
        "ingest": cmd_ingest,
        "search": cmd_search,
        "eval": cmd_eval,
        "compare": cmd_compare,
        "stats": cmd_stats,
        "build-index": cmd_build_index,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
