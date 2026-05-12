"""
Ingestion pipeline — Docling parse → HybridChunker → ChunkRecords.

Orchestrates:
    1. Parse document with Docling (ML layout analysis + table reconstruction)
    2. Chunk with HybridChunker (variable-size, structure-aware)
    3. Enrich chunks with document metadata (insurer, LOB, product)
    4. Emit ChunkRecords ready for embedding and storage
"""

import os
import hashlib
from dataclasses import dataclass
from typing import Optional
from datetime import datetime, timezone

from ingestion.parsers import parse_document
from ingestion.chunker import Chunker
import config


# =============================================================================
# Data Models
# =============================================================================

@dataclass
class DocumentMetadata:
    """User-provided metadata for the entire document."""
    insurer: str = ""
    lob: str = ""
    product: str = ""
    document_type: str = ""


@dataclass
class ChunkRecord:
    """A chunk ready for embedding and storage, with full metadata."""
    chunk_id: str
    doc_id: str
    section_id: str
    text: str              # Raw text (for display)
    enriched_text: str     # Metadata-enriched text (for embedding & BM25)
    chunk_index: int
    token_count: int
    # Document-level metadata
    insurer: str
    lob: str
    product: str
    document_type: str
    source_file: str
    # Section-level metadata
    section_title: str
    section_type: Optional[str]
    section_level: int
    # Chunking config
    chunk_size_config: int
    chunk_overlap_config: int
    # Deduplication
    content_hash: str
    ingested_at: str = ""


# =============================================================================
# Pipeline
# =============================================================================

class IngestionPipeline:
    """
    Orchestrates: Docling parse → HybridChunk → enrich → emit ChunkRecords.
    """

    def __init__(
        self,
        chunk_size: int = config.DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    ):
        self.chunker = Chunker(max_tokens=chunk_size, merge_peers=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_file(
        self,
        filepath: str,
        metadata: DocumentMetadata,
    ) -> list[ChunkRecord]:
        """
        Parse a file with Docling and produce ChunkRecords.

        Args:
            filepath: Path to PDF, DOCX, etc.
            metadata: Document-level metadata (insurer, LOB, product).

        Returns:
            List of ChunkRecord objects ready for embedding.
        """
        print(f"\n[INGEST] Processing: {os.path.basename(filepath)}")

        # 1. Parse with Docling (returns our Document + raw DoclingDocument)
        document, docling_doc = parse_document(filepath)
        print(f"  Parsed: {document.page_count} pages, "
              f"{len(document.sections)} sections")

        # 2. Chunk with HybridChunker (variable-size, structure-aware)
        chunks = self.chunker.chunk_document(docling_doc)
        print(f"  Chunked: {len(chunks)} chunks (variable size, max={self.chunk_size})")

        # 3. Build ChunkRecords with metadata enrichment
        doc_id = self._generate_doc_id(filepath)
        timestamp = datetime.now(timezone.utc).isoformat()

        all_records = []
        for chunk in chunks:
            content_hash = hashlib.sha256(chunk.text.encode()).hexdigest()

            # Determine section info from chunk's heading path
            section_title = chunk.sub_header or "General"
            section_id = self._generate_section_id(doc_id, section_title)

            # Build our metadata-enriched text on TOP of Docling's context
            enriched_text = self._build_enriched_text(
                docling_enriched=chunk.enriched_text,
                metadata=metadata,
            )

            record = ChunkRecord(
                chunk_id=f"{doc_id}_c{chunk.chunk_index}",
                doc_id=doc_id,
                section_id=section_id,
                text=chunk.text,
                enriched_text=enriched_text,
                chunk_index=chunk.chunk_index,
                token_count=chunk.token_count,
                insurer=metadata.insurer,
                lob=metadata.lob,
                product=metadata.product,
                document_type=metadata.document_type,
                source_file=document.filename,
                section_title=section_title,
                section_type=None,
                section_level=1,
                chunk_size_config=self.chunk_size,
                chunk_overlap_config=self.chunk_overlap,
                content_hash=content_hash,
                ingested_at=timestamp,
            )
            all_records.append(record)

        # Log chunk size distribution
        sizes = [r.token_count for r in all_records]
        if sizes:
            print(f"  Chunk sizes: min={min(sizes)}, max={max(sizes)}, "
                  f"avg={sum(sizes)//len(sizes)}")

        return all_records

    @staticmethod
    def _build_enriched_text(
        docling_enriched: str,
        metadata: DocumentMetadata,
    ) -> str:
        """
        Prepend our metadata header on top of Docling's contextualized text.

        Docling already prepends section heading paths. We add insurer/LOB/product
        on top so embeddings capture document-level context.

        Result:
            [Insurer: HDFC Ergo | LOB: Motor | Product: Motor OD]
            ## Exclusions > War and Nuclear Risk
            The following are excluded from coverage...
        """
        parts = []
        if metadata.insurer:
            parts.append(f"Insurer: {metadata.insurer}")
        if metadata.lob:
            parts.append(f"LOB: {metadata.lob}")
        if metadata.product:
            parts.append(f"Product: {metadata.product}")
        if metadata.document_type:
            parts.append(f"Document: {metadata.document_type}")

        if parts:
            header = "[" + " | ".join(parts) + "]\n"
            return header + docling_enriched
        else:
            return docling_enriched

    def process_directory(
        self,
        dirpath: str,
        metadata: DocumentMetadata,
    ) -> list[ChunkRecord]:
        """Process all supported files in a directory."""
        all_records = []
        files = []

        for fname in os.listdir(dirpath):
            ext = os.path.splitext(fname)[1].lower()
            if ext in config.SUPPORTED_EXTENSIONS:
                files.append(os.path.join(dirpath, fname))

        if not files:
            print(f"[WARN] No supported files found in {dirpath}")
            return []

        print(f"\n[INGEST] Processing directory: {dirpath}")
        print(f"  Found {len(files)} supported files\n")

        for filepath in files:
            try:
                records = self.process_file(filepath, metadata)
                all_records.extend(records)
            except Exception as e:
                print(f"  [ERROR] {os.path.basename(filepath)}: {e}")

        print(f"\n[OK] Total: {len(all_records)} chunks from {len(files)} files")
        return all_records

    @staticmethod
    def _generate_doc_id(filepath: str) -> str:
        """Generate a deterministic document ID."""
        path_hash = hashlib.md5(os.path.abspath(filepath).encode()).hexdigest()[:12]
        return f"doc_{path_hash}"

    @staticmethod
    def _generate_section_id(doc_id: str, section_title: str) -> str:
        """Generate a deterministic section ID."""
        combined = f"{doc_id}_{section_title}"
        section_hash = hashlib.md5(combined.encode()).hexdigest()[:8]
        return f"{doc_id}_sec_{section_hash}"
