"""
Retrieval evaluation harness.

Computes standard IR metrics (Precision@K, Recall@K, MRR, nDCG)
and supports comparing multiple configurations (chunk sizes, search modes).
"""

import json
import math
from dataclasses import dataclass, field
from typing import Optional
from rich.console import Console
from rich.table import Table

console = Console()


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class TestQuery:
    """A test query with known relevant chunks/keywords."""
    query: str
    relevant_chunk_ids: list[str] = field(default_factory=list)
    relevant_keywords: list[str] = field(default_factory=list)  # keywords expected in results
    filters: Optional[dict] = None
    description: str = ""


@dataclass
class EvalMetrics:
    """Evaluation metrics for a single query or averaged across queries."""
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    mrr: float = 0.0  # Mean Reciprocal Rank
    ndcg: float = 0.0  # Normalized Discounted Cumulative Gain
    k: int = 10
    hit_rate: float = 0.0  # % of queries with at least one relevant result


@dataclass
class EvalConfig:
    """Configuration for an evaluation run."""
    name: str  # e.g. "vector_512", "hybrid_1024"
    search_mode: str  # 'vector', 'bm25', 'hybrid'
    chunk_size: int
    chunk_overlap: int
    alpha: float = 0.7
    fusion: str = "rrf"
    top_k: int = 10


# =============================================================================
# Metric Computation
# =============================================================================

def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k results that are relevant."""
    if k == 0:
        return 0.0
    top_k_ids = retrieved_ids[:k]
    relevant_count = sum(1 for rid in top_k_ids if rid in relevant_ids)
    return relevant_count / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant documents found in top-k results."""
    if not relevant_ids:
        return 0.0
    top_k_ids = retrieved_ids[:k]
    found = sum(1 for rid in top_k_ids if rid in relevant_ids)
    return found / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Reciprocal of the rank of the first relevant result."""
    for i, rid in enumerate(retrieved_ids):
        if rid in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    # DCG
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        rel = 1.0 if rid in relevant_ids else 0.0
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1) = 0

    # Ideal DCG
    ideal_rels = sorted(
        [1.0 if rid in relevant_ids else 0.0 for rid in retrieved_ids[:k]],
        reverse=True,
    )
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def keyword_hit_rate(
    retrieved_texts: list[str],
    expected_keywords: list[str],
) -> float:
    """
    Fraction of expected keywords found in any of the retrieved texts.
    Useful when exact chunk IDs aren't known but expected content is.
    """
    if not expected_keywords:
        return 0.0

    combined_text = " ".join(retrieved_texts).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined_text)
    return hits / len(expected_keywords)


# =============================================================================
# Evaluation Harness
# =============================================================================

class EvalHarness:
    """
    Runs retrieval evaluation across test queries and configurations.

    Usage:
        harness = EvalHarness(retriever)
        metrics = harness.evaluate(test_queries, config)
        harness.compare([config1, config2, config3], test_queries)
    """

    def __init__(self, retriever):
        self.retriever = retriever

    def evaluate(
        self,
        test_queries: list[TestQuery],
        eval_config: EvalConfig,
    ) -> EvalMetrics:
        """
        Run evaluation for a single configuration.

        Args:
            test_queries: List of test queries with ground truth.
            eval_config: Search configuration to evaluate.

        Returns:
            Averaged metrics across all queries.
        """
        all_precision = []
        all_recall = []
        all_mrr = []
        all_ndcg = []
        hits = 0

        for tq in test_queries:
            # Run retrieval
            results = self.retriever.retrieve(
                query=tq.query,
                mode=eval_config.search_mode,
                filters=tq.filters,
                top_k=eval_config.top_k,
                alpha=eval_config.alpha,
                fusion=eval_config.fusion,
            )

            retrieved_ids = [r.chunk_id for r in results]
            retrieved_texts = [r.text for r in results]
            relevant_ids = set(tq.relevant_chunk_ids)

            # If no explicit relevant IDs, use keyword matching as proxy
            if relevant_ids:
                p = precision_at_k(retrieved_ids, relevant_ids, eval_config.top_k)
                r = recall_at_k(retrieved_ids, relevant_ids, eval_config.top_k)
                m = reciprocal_rank(retrieved_ids, relevant_ids)
                n = ndcg_at_k(retrieved_ids, relevant_ids, eval_config.top_k)
                hit = any(rid in relevant_ids for rid in retrieved_ids)
            else:
                # Keyword-based proxy evaluation
                khr = keyword_hit_rate(retrieved_texts, tq.relevant_keywords)
                p = khr
                r = khr
                m = 1.0 if khr > 0 else 0.0
                n = khr
                hit = khr > 0

            all_precision.append(p)
            all_recall.append(r)
            all_mrr.append(m)
            all_ndcg.append(n)
            if hit:
                hits += 1

        n_queries = len(test_queries) or 1

        return EvalMetrics(
            precision_at_k=sum(all_precision) / n_queries,
            recall_at_k=sum(all_recall) / n_queries,
            mrr=sum(all_mrr) / n_queries,
            ndcg=sum(all_ndcg) / n_queries,
            k=eval_config.top_k,
            hit_rate=hits / n_queries,
        )

    def compare(
        self,
        configs: list[EvalConfig],
        test_queries: list[TestQuery],
    ) -> list[tuple[EvalConfig, EvalMetrics]]:
        """
        Compare multiple configurations on the same test queries.

        Returns:
            List of (config, metrics) tuples.
        """
        results = []

        for cfg in configs:
            console.print(f"\n[bold]Running: {cfg.name}[/] (mode={cfg.search_mode}, chunk={cfg.chunk_size})")
            metrics = self.evaluate(test_queries, cfg)
            results.append((cfg, metrics))

        # Print comparison table
        self._print_comparison(results)

        return results

    def _print_comparison(self, results: list[tuple[EvalConfig, EvalMetrics]]):
        """Print a comparison table of all evaluated configurations."""
        table = Table(
            title="📊 Retrieval Quality Comparison",
            show_lines=True,
        )
        table.add_column("Config", style="bold cyan", min_width=20)
        table.add_column("Mode", style="dim", width=8)
        table.add_column("Chunk", width=6)
        table.add_column(f"P@K", style="green", width=8)
        table.add_column(f"R@K", style="green", width=8)
        table.add_column("MRR", style="blue", width=8)
        table.add_column("nDCG", style="magenta", width=8)
        table.add_column("Hit Rate", style="yellow", width=8)

        for cfg, metrics in results:
            table.add_row(
                cfg.name,
                cfg.search_mode,
                str(cfg.chunk_size),
                f"{metrics.precision_at_k:.4f}",
                f"{metrics.recall_at_k:.4f}",
                f"{metrics.mrr:.4f}",
                f"{metrics.ndcg:.4f}",
                f"{metrics.hit_rate:.2%}",
            )

        console.print(table)


# =============================================================================
# Helpers
# =============================================================================

def load_test_queries(filepath: str) -> list[TestQuery]:
    """Load test queries from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    queries = []
    for item in data:
        queries.append(TestQuery(
            query=item["query"],
            relevant_chunk_ids=item.get("relevant_chunk_ids", []),
            relevant_keywords=item.get("relevant_keywords", []),
            filters=item.get("filters"),
            description=item.get("description", ""),
        ))

    return queries
