"""
Centralized configuration for the AI RAG system.
All settings are loaded from environment variables with sensible defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# =============================================================================
# Voyage AI Embeddings
# =============================================================================
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
VOYAGE_MODEL = os.getenv("VOYAGE_MODEL", "voyage-large-2")
VOYAGE_EMBEDDING_DIM = 1536  # voyage-large-2 outputs 1536-dim vectors
VOYAGE_BATCH_SIZE = 8        # max texts per API call (Voyage recommends <=8 for large)
VOYAGE_MAX_RETRIES = 3
VOYAGE_RETRY_BASE_DELAY = 1.0  # seconds, exponential backoff base


# =============================================================================
# ChromaDB (Embedded Vector Store)
# Persists to disk — no external database required.
# =============================================================================
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"),
)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "insurance_chunks")


# =============================================================================
# API Server
# =============================================================================
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")


# =============================================================================
# Chunking Configuration
# =============================================================================
DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "512"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "50"))

# Chunk sizes to experiment with
CHUNK_SIZES = [512, 1024, 1536]

# Overlap as a ratio of chunk size (used when overlap not explicitly set)
CHUNK_OVERLAP_RATIO = 0.1

# Tokenizer encoding (cl100k_base is used by GPT-4/embedding models)
TOKENIZER_ENCODING = "cl100k_base"


# =============================================================================
# Search Configuration
# =============================================================================
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.7"))  # weight for vector score
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "10"))
RRF_K = 60  # Reciprocal Rank Fusion constant


# =============================================================================
# Supported File Types
# =============================================================================
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


# =============================================================================
# Data Directories
# =============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
