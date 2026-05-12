"""
Diagnostic script — traces the full embedding pipeline to find
why vector_score is always 0.0.

Run: python diagnose.py
"""
import sys
import os

# Force UTF-8 output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import numpy as np
import chromadb
from chromadb.config import Settings

print("=" * 60)
print("DIAGNOSTIC: Full Pipeline Trace")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# Step 1: Check Voyage embedding
# ─────────────────────────────────────────────────────────────
print("\n--- STEP 1: Voyage Embedding ---")
from embeddings.voyage_embedder import VoyageEmbedder

embedder = VoyageEmbedder()
print(f"  Model: {embedder.model}")
print(f"  API Key: {embedder.api_key[:10]}...")

doc_text = "Motor insurance exclusions include war, nuclear risk, and drunk driving."
query_text = "What are the exclusions in motor insurance?"

print(f"\n  Embedding document: '{doc_text[:50]}...'")
doc_emb = embedder.embed_text(doc_text, input_type="document")
print(f"  -> Dimension: {len(doc_emb)}")
print(f"  -> First 5 values: {doc_emb[:5]}")
print(f"  -> Magnitude: {np.linalg.norm(doc_emb):.6f}")
print(f"  -> All zeros? {all(v == 0.0 for v in doc_emb)}")

print(f"\n  Embedding query: '{query_text}'")
query_emb = embedder.embed_text(query_text, input_type="query")
print(f"  -> Dimension: {len(query_emb)}")
print(f"  -> First 5 values: {query_emb[:5]}")
print(f"  -> Magnitude: {np.linalg.norm(query_emb):.6f}")
print(f"  -> All zeros? {all(v == 0.0 for v in query_emb)}")

# Compute raw cosine similarity
doc_np = np.array(doc_emb)
query_np = np.array(query_emb)
cosine_sim = np.dot(doc_np, query_np) / (np.linalg.norm(doc_np) * np.linalg.norm(query_np))
print(f"\n  Raw cosine similarity (numpy): {cosine_sim:.6f}")
print(f"  (Should be > 0.5 for related texts)")

if cosine_sim < 0.1:
    print("  *** PROBLEM: Cosine similarity is very low! Embeddings may be wrong.")

# ─────────────────────────────────────────────────────────────
# Step 2: ChromaDB round-trip test
# ─────────────────────────────────────────────────────────────
print("\n--- STEP 2: ChromaDB Round-Trip ---")

# Create a fresh test collection
test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db_test")
client = chromadb.PersistentClient(
    path=test_dir,
    settings=Settings(anonymized_telemetry=False),
)

# Delete test collection if exists
try:
    client.delete_collection("diag_test")
except:
    pass

collection = client.get_or_create_collection(
    name="diag_test",
    metadata={"hnsw:space": "cosine"},
)

# Store the document embedding
doc_emb_floats = [float(v) for v in doc_emb]
collection.add(
    ids=["test_doc_1"],
    documents=[doc_text],
    embeddings=[doc_emb_floats],
    metadatas=[{"insurer": "Test Corp"}],
)
print(f"  Stored 1 document in test collection")
print(f"  Collection count: {collection.count()}")

# Verify embeddings are stored (retrieve them back)
stored = collection.get(ids=["test_doc_1"], include=["embeddings"])
stored_emb = stored["embeddings"][0]
print(f"  Retrieved embedding dim: {len(stored_emb)}")
print(f"  Retrieved first 5 values: {stored_emb[:5]}")
emb_match = all(abs(a - b) < 1e-6 for a, b in zip(doc_emb_floats[:10], stored_emb[:10]))
print(f"  Stored == Original? {emb_match}")

# Query with the SAME embedding (should give distance ~0, similarity ~1)
results_same = collection.query(
    query_embeddings=[doc_emb_floats],
    n_results=1,
    include=["documents", "distances"],
)
same_distance = results_same["distances"][0][0]
same_similarity = 1.0 - same_distance
print(f"\n  Self-query (same embedding):")
print(f"    Distance: {same_distance:.6f}")
print(f"    Similarity: {same_similarity:.6f}")
print(f"    (Should be ~1.0)")

# Query with the QUERY embedding (should give reasonable similarity)
query_emb_floats = [float(v) for v in query_emb]
results_query = collection.query(
    query_embeddings=[query_emb_floats],
    n_results=1,
    include=["documents", "distances", "metadatas"],
)
query_distance = results_query["distances"][0][0]
query_similarity = 1.0 - query_distance
print(f"\n  Cross-query (query vs document):")
print(f"    Distance: {query_distance:.6f}")
print(f"    Similarity: {query_similarity:.6f}")
print(f"    Metadata: {results_query['metadatas'][0][0]}")
print(f"    (Should be > 0.5 for related texts)")

# ─────────────────────────────────────────────────────────────
# Step 3: Test with ChromaStore class
# ─────────────────────────────────────────────────────────────
print("\n--- STEP 3: ChromaStore Class Test ---")
from vectorstore.chroma_store import ChromaStore

store = ChromaStore(persist_dir=test_dir, collection_name="diag_store_test")
store.connect()

# Add via our API
store.add_chunks(
    chunk_ids=["chunk_1"],
    texts=[doc_text],
    embeddings=[doc_emb],
    metadata_list=[{"insurer": "Test", "lob": "Motor", "doc_id": "d1", "section_id": "s1",
                     "product": "", "document_type": "", "source_file": "test.pdf",
                     "section_title": "Exclusions", "section_type": "exclusions",
                     "section_level": 1, "chunk_index": 0, "token_count": 20,
                     "chunk_size_config": 512, "chunk_overlap_config": 50, "content_hash": "abc"}],
)

# Search via our API
results = store.search(query_embedding=query_emb, top_k=5)
print(f"  Results count: {len(results)}")
for r in results:
    print(f"    chunk_id={r.chunk_id}, score={r.score:.6f}, meta={r.metadata.get('insurer')}")

if results and results[0].score == 0.0:
    print("  *** PROBLEM: ChromaStore.search() returns 0.0 score!")
    print("  *** This means the conversion from distance to similarity is wrong,")
    print("  *** or embeddings were not stored correctly via add_chunks().")
elif results and results[0].score > 0.0:
    print("  [OK] ChromaStore is working correctly!")

# ─────────────────────────────────────────────────────────────
# Step 4: Check the actual production collection
# ─────────────────────────────────────────────────────────────
print("\n--- STEP 4: Production Collection Check ---")
prod_store = ChromaStore()
prod_store.connect()
stats = prod_store.get_collection_stats()
print(f"  Total chunks: {stats['total_chunks']}")

if stats['total_chunks'] > 0:
    # Grab a random stored embedding and check it
    stored_data = prod_store._collection.get(limit=1, include=["embeddings", "documents"])
    if stored_data["embeddings"] and stored_data["embeddings"][0]:
        prod_emb = stored_data["embeddings"][0]
        print(f"  Sample embedding dim: {len(prod_emb)}")
        print(f"  Sample first 5: {prod_emb[:5]}")
        print(f"  All zeros? {all(v == 0.0 for v in prod_emb)}")
    else:
        print("  *** No embeddings stored in production!")

    # Try a search on production
    prod_results = prod_store.search(query_embedding=query_emb, top_k=3)
    print(f"\n  Production search results:")
    for r in prod_results:
        print(f"    score={r.score:.6f} | {r.text[:60]}...")
else:
    print("  Collection is empty (expected since user cleared data)")

# Cleanup test dir
import shutil
try:
    client.delete_collection("diag_test")
    client.delete_collection("diag_store_test")
except:
    pass

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)
