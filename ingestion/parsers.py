"""
Document parser powered by Docling (IBM).

Docling provides ML-based layout analysis, proper table reconstruction,
and structure-aware section detection — far superior to raw text extraction.

Supports: PDF, DOCX, PPTX, HTML, and more.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode


# =============================================================================
# Data Models (unchanged interface — downstream code stays the same)
# =============================================================================

@dataclass
class Section:
    """A logical section within a document."""
    title: str
    text: str
    level: int = 1
    section_number: Optional[str] = None
    section_type: Optional[str] = None


@dataclass
class Document:
    """Parsed document with sections."""
    filename: str
    filepath: str
    full_text: str
    sections: list[Section] = field(default_factory=list)
    page_count: int = 0


# =============================================================================
# Section Type Classification
# =============================================================================

SECTION_TYPE_KEYWORDS = {
    "definitions": ["definition", "definitions", "glossary", "interpretation"],
    "coverage": ["coverage", "scope of cover", "what is covered", "insuring clause", "sum insured"],
    "exclusions": ["exclusion", "exclusions", "what is not covered", "not covered"],
    "claims": ["claim", "claims", "claims procedure", "claims process", "intimation"],
    "premium": ["premium", "premium payment", "premium calculation"],
    "conditions": ["condition", "conditions", "general conditions", "terms and conditions"],
    "endorsements": ["endorsement", "endorsements", "add-on", "add-ons", "rider"],
    "schedule": ["schedule", "policy schedule"],
    "compliance": ["compliance", "regulatory", "irdai", "guidelines"],
    "benefits": ["benefit", "benefits", "death benefit", "maturity benefit", "survival benefit"],
    "charges": ["charge", "charges", "mortality charge", "fund management charge", "allocation charge"],
    "general": ["general", "preamble", "introduction", "overview"],
}


def classify_section_type(title: str) -> Optional[str]:
    """Classify a section title into a known type."""
    title_lower = title.lower().strip()
    for section_type, keywords in SECTION_TYPE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in title_lower:
                return section_type
    return None


# =============================================================================
# Docling Converter (singleton — expensive to initialize)
# =============================================================================

_converter: DocumentConverter = None


def _get_converter() -> DocumentConverter:
    """
    Get or create the Docling DocumentConverter singleton.

    First call downloads ML models (~1-2GB) and takes 30-60s.
    Subsequent calls reuse the cached converter.
    """
    global _converter
    if _converter is None:
        print("  Initializing Docling converter...")
        pipeline_options = PdfPipelineOptions(
            do_table_structure=True,   # ML table reconstruction
            do_ocr=False,              # Disable OCR — PDFs are text-based, not scanned
        )
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

        _converter = DocumentConverter(
            format_options={
                "pdf": PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
        print("  Docling converter ready.")
    return _converter


# =============================================================================
# Main Parser
# =============================================================================

def parse_document(filepath: str) -> tuple:
    """
    Parse a document using Docling.

    Returns:
        (Document, docling_doc) — our Document dataclass AND the raw Docling
        DoclingDocument (needed by HybridChunker downstream).
    """
    filename = os.path.basename(filepath)
    converter = _get_converter()

    print(f"  Docling converting: {filename}...")
    result = converter.convert(filepath)
    docling_doc = result.document

    # Export full text as markdown (tables come out as proper markdown tables)
    full_text = docling_doc.export_to_markdown()

    # Extract sections from Docling's document structure
    sections = _extract_sections(docling_doc)

    # Count pages (Docling tracks this)
    page_count = 0
    try:
        page_count = len(set(
            prov.page_no
            for item in docling_doc.texts
            if hasattr(item, 'prov') and item.prov
            for prov in item.prov
        ))
    except Exception:
        pass

    doc = Document(
        filename=filename,
        filepath=filepath,
        full_text=full_text,
        sections=sections,
        page_count=page_count,
    )

    print(f"  Parsed: {page_count} pages, {len(sections)} sections, "
          f"{len(full_text)} chars")

    return doc, docling_doc


def _extract_sections(docling_doc) -> list[Section]:
    """
    Extract sections from Docling's document model.

    Docling's DoclingDocument has a tree of headings, paragraphs, tables, etc.
    We walk this tree and group content under headings into our Section objects.
    """
    md_text = docling_doc.export_to_markdown()

    # Split markdown by heading patterns (## Heading)
    import re
    heading_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

    matches = list(heading_pattern.finditer(md_text))

    if not matches:
        # No headings found — treat as single section
        return [Section(
            title="Document",
            text=md_text.strip(),
            level=1,
            section_type="general",
        )]

    sections = []

    # Text before first heading
    if matches[0].start() > 0:
        preamble = md_text[:matches[0].start()].strip()
        if preamble and len(preamble) > 30:
            sections.append(Section(
                title="Preamble",
                text=preamble,
                level=1,
                section_type="general",
            ))

    # Build sections from headings
    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()

        # Get text until next heading
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        text = md_text[start:end].strip()

        if text or title:
            sections.append(Section(
                title=title,
                text=text if text else title,
                level=level,
                section_type=classify_section_type(title),
            ))

    return sections
