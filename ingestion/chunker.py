"""
Document chunking powered by Docling's HybridChunker.

HybridChunker combines:
    - Structure-aware splitting (respects headings, tables, lists)
    - Variable chunk sizes (not fixed — adapts to document structure)
    - Token-aware boundaries (respects embedding model token limits)
    - Peer merging (kills orphan chunks by merging small adjacent chunks)
    - Context enrichment (prepends section heading path to each chunk)

This replaces our custom fixed-size chunker entirely.
"""

from dataclasses import dataclass
from typing import Optional

from docling.chunking import HybridChunker

import config


# =============================================================================
# Data Model
# =============================================================================

@dataclass
class Chunk:
    """A single text chunk with metadata."""
    text: str              # Raw chunk text
    enriched_text: str     # Text with section context prepended
    chunk_index: int
    token_count: int
    sub_header: str = ""   # Section heading path from Docling
    # Page tracking
    page_start: Optional[int] = None
    page_end: Optional[int] = None


# =============================================================================
# Chunker
# =============================================================================

class Chunker:
    """
    Docling-powered chunker with variable chunk sizes.

    Args:
        max_tokens: Maximum tokens per chunk (soft limit — Docling respects
                    structure boundaries, so some chunks may be slightly larger).
        merge_peers: If True, merge small adjacent chunks to reduce orphans.
    """

    def __init__(
        self,
        max_tokens: int = config.DEFAULT_CHUNK_SIZE,
        merge_peers: bool = True,
    ):
        self.max_tokens = max_tokens
        self.merge_peers = merge_peers
        self._chunker = HybridChunker(
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )

    def chunk_document(self, docling_doc) -> list[Chunk]:
        """
        Chunk a Docling DoclingDocument into Chunk objects.

        Args:
            docling_doc: A DoclingDocument from Docling's DocumentConverter.

        Returns:
            List of Chunk objects with both raw and enriched text.
        """
        raw_chunks = list(self._chunker.chunk(docling_doc))

        chunks = []
        for i, chunk in enumerate(raw_chunks):
            # Get enriched text (includes section heading path)
            enriched_text = self._chunker.contextualize(chunk)
            raw_text = chunk.text

            # Estimate token count
            token_count = len(raw_text.split()) * 4 // 3  # rough estimate

            # Extract page info if available
            page_start = None
            page_end = None
            try:
                if hasattr(chunk, 'meta') and chunk.meta:
                    if hasattr(chunk.meta, 'doc_items') and chunk.meta.doc_items:
                        pages = []
                        for item in chunk.meta.doc_items:
                            if hasattr(item, 'prov') and item.prov:
                                for prov in item.prov:
                                    if hasattr(prov, 'page_no'):
                                        pages.append(prov.page_no)
                        if pages:
                            page_start = min(pages)
                            page_end = max(pages)
            except Exception:
                pass

            # Extract section heading path
            sub_header = ""
            try:
                if hasattr(chunk, 'meta') and chunk.meta:
                    headings = getattr(chunk.meta, 'headings', None)
                    if headings:
                        sub_header = " > ".join(headings)
            except Exception:
                pass

            chunks.append(Chunk(
                text=raw_text,
                enriched_text=enriched_text,
                chunk_index=i,
                token_count=token_count,
                sub_header=sub_header,
                page_start=page_start,
                page_end=page_end,
            ))

        return chunks
