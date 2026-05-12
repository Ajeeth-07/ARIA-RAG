"""
Voyage AI embedder with rate limiting, retry, batching, and dedup cache.

Uses voyage-large-2 (1024-dim) by default. Voyage distinguishes between
'document' and 'query' input types for asymmetric retrieval.

Rate limits (free tier): 3 RPM, 10K TPM.
"""

import time
import hashlib
from typing import Optional
from collections import deque

import tiktoken
import voyageai

import config


# =============================================================================
# Rate Limiter
# =============================================================================

class RateLimiter:
    """
    Sliding-window rate limiter for RPM and TPM.

    Tracks timestamps and token counts within a 60-second window.
    Blocks (sleeps) when a request would exceed either limit.
    """

    def __init__(self, max_rpm: int = 3, max_tpm: int = 10_000):
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm

        # Each entry: (timestamp, token_count)
        self._requests: deque[tuple[float, int]] = deque()
        self._tokenizer = tiktoken.get_encoding(config.TOKENIZER_ENCODING)

    def count_tokens(self, texts: list[str]) -> int:
        """Count total tokens across a list of texts."""
        total = 0
        for text in texts:
            total += len(self._tokenizer.encode(text))
        return total

    def _purge_old(self):
        """Remove entries older than 60 seconds."""
        now = time.time()
        while self._requests and (now - self._requests[0][0]) >= 60.0:
            self._requests.popleft()

    def _current_rpm(self) -> int:
        """Number of requests in the current 60-second window."""
        self._purge_old()
        return len(self._requests)

    def _current_tpm(self) -> int:
        """Total tokens consumed in the current 60-second window."""
        self._purge_old()
        return sum(tokens for _, tokens in self._requests)

    def wait_if_needed(self, token_count: int):
        """
        Block until both RPM and TPM limits allow the next request.

        Args:
            token_count: Number of tokens in the upcoming request.
        """
        while True:
            self._purge_old()

            rpm_ok = self._current_rpm() < self.max_rpm
            tpm_ok = (self._current_tpm() + token_count) <= self.max_tpm

            if rpm_ok and tpm_ok:
                break

            # Calculate how long to wait
            if not rpm_ok:
                oldest_ts = self._requests[0][0]
                wait = 60.0 - (time.time() - oldest_ts) + 0.5
                reason = f"RPM limit ({self.max_rpm}/min)"
            else:
                oldest_ts = self._requests[0][0]
                wait = 60.0 - (time.time() - oldest_ts) + 0.5
                reason = f"TPM limit ({self.max_tpm}/min)"

            wait = max(wait, 1.0)
            print(f"   ⏳ Rate limit: {reason}. Waiting {wait:.1f}s...")
            time.sleep(wait)

    def record(self, token_count: int):
        """Record a completed request."""
        self._requests.append((time.time(), token_count))

    @property
    def status(self) -> dict:
        """Current rate limiter state."""
        self._purge_old()
        return {
            "rpm_used": self._current_rpm(),
            "rpm_max": self.max_rpm,
            "tpm_used": self._current_tpm(),
            "tpm_max": self.max_tpm,
        }


# =============================================================================
# VoyageEmbedder
# =============================================================================

class VoyageEmbedder:
    """
    Wrapper around the Voyage AI embedding API.

    Features:
        - Rate limiting (3 RPM, 10K TPM for free tier)
        - Batch embedding with automatic chunking
        - Retry with exponential backoff on 429/503
        - Content-hash deduplication cache (in-memory)
        - Separate input_type for documents vs queries
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = config.VOYAGE_MODEL,
        batch_size: int = config.VOYAGE_BATCH_SIZE,
        max_retries: int = config.VOYAGE_MAX_RETRIES,
        max_rpm: int = 3,
        max_tpm: int = 10_000,
    ):
        self.api_key = api_key or config.VOYAGE_API_KEY
        if not self.api_key:
            raise ValueError(
                "VOYAGE_API_KEY is required. Set it in .env or pass it directly."
            )

        self.client = voyageai.Client(api_key=self.api_key)
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries

        # Rate limiter
        self.rate_limiter = RateLimiter(max_rpm=max_rpm, max_tpm=max_tpm)

        # In-memory dedup cache: content_hash -> embedding
        self._cache: dict[str, list[float]] = {}

    def embed_text(
        self,
        text: str,
        input_type: str = "document",
    ) -> list[float]:
        """
        Embed a single text string.

        Args:
            text: The text to embed.
            input_type: 'document' for ingestion, 'query' for search.

        Returns:
            1024-dim embedding vector.
        """
        # Check dedup cache
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        if content_hash in self._cache:
            return self._cache[content_hash]

        result = self._call_with_retry([text], input_type)
        embedding = result[0]
        self._cache[content_hash] = embedding
        return embedding

    def embed_batch(
        self,
        texts: list[str],
        input_type: str = "document",
    ) -> list[list[float]]:
        """
        Embed a batch of texts. Automatically splits into sub-batches
        of `batch_size` to respect API limits and rate limits.

        Args:
            texts: List of texts to embed.
            input_type: 'document' for ingestion, 'query' for search.

        Returns:
            List of 1024-dim embedding vectors, one per input text.
        """
        all_embeddings = []
        # Track which indices have cached embeddings
        uncached_indices = []
        uncached_texts = []

        for i, text in enumerate(texts):
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            if content_hash in self._cache:
                all_embeddings.append(self._cache[content_hash])
            else:
                all_embeddings.append(None)  # placeholder
                uncached_indices.append(i)
                uncached_texts.append(text)

        # Embed uncached texts in batches
        if uncached_texts:
            total_batches = (len(uncached_texts) + self.batch_size - 1) // self.batch_size
            print(f"   🔗 Embedding {len(uncached_texts)} texts in {total_batches} batches "
                  f"({len(texts) - len(uncached_texts)} cached)")

            uncached_embeddings = []
            for batch_idx, start in enumerate(range(0, len(uncached_texts), self.batch_size)):
                batch = uncached_texts[start : start + self.batch_size]

                # Count tokens and wait if needed
                token_count = self.rate_limiter.count_tokens(batch)
                print(f"   📦 Batch {batch_idx + 1}/{total_batches}: "
                      f"{len(batch)} texts, ~{token_count} tokens "
                      f"[RPM: {self.rate_limiter.status['rpm_used']}/{self.rate_limiter.status['rpm_max']}, "
                      f"TPM: {self.rate_limiter.status['tpm_used']}/{self.rate_limiter.status['tpm_max']}]")

                self.rate_limiter.wait_if_needed(token_count)

                batch_result = self._call_with_retry(batch, input_type)
                uncached_embeddings.extend(batch_result)

                # Record successful request
                self.rate_limiter.record(token_count)

            # Fill in the placeholders and update cache
            for idx, embedding in zip(uncached_indices, uncached_embeddings):
                all_embeddings[idx] = embedding
                content_hash = hashlib.sha256(texts[idx].encode()).hexdigest()
                self._cache[content_hash] = embedding

        return all_embeddings

    def _call_with_retry(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:
        """
        Call the Voyage API with exponential backoff retry.

        Retries on:
            - 429 (rate limit)
            - 503 (service unavailable)
            - Connection errors
        """
        last_exception = None

        for attempt in range(self.max_retries):
            try:
                result = self.client.embed(
                    texts=texts,
                    model=self.model,
                    input_type=input_type,
                )
                return result.embeddings

            except Exception as e:
                last_exception = e
                error_str = str(e).lower()

                # Check if this is a retryable error
                is_retryable = any(
                    indicator in error_str
                    for indicator in ["429", "rate limit", "503", "overloaded", "timeout", "connection"]
                )

                if is_retryable and attempt < self.max_retries - 1:
                    # For rate limit errors, wait longer (full minute + backoff)
                    if "rate limit" in error_str or "429" in error_str:
                        delay = 60.0 + (5 * attempt)
                        print(f"   ⏳ Rate limited by Voyage API. Waiting {delay:.0f}s before retry "
                              f"({attempt + 1}/{self.max_retries})...")
                    else:
                        delay = config.VOYAGE_RETRY_BASE_DELAY * (2 ** attempt)
                        print(f"   ⚠ Voyage API error (attempt {attempt + 1}/{self.max_retries}), "
                              f"retrying in {delay:.1f}s: {e}")
                    time.sleep(delay)
                else:
                    raise

        raise last_exception  # should never reach here, but just in case

    def clear_cache(self):
        """Clear the in-memory deduplication cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Number of embeddings in the dedup cache."""
        return len(self._cache)
