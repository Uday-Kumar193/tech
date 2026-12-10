
import json
import faiss
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_DIR = BASE_DIR / "data/vector_store"
EMBEDDINGS_FILE = VECTOR_DIR / "embeddings.npy"
CHUNKS_FILE = BASE_DIR / "data/processed/chunks.json"

INDEX_FILE = VECTOR_DIR / "faiss.index"
METADATA_FILE = VECTOR_DIR / "metadata.json"

# Load embeddings
print("Loading embeddings...")

embeddings = np.load(EMBEDDINGS_FILE)
embeddings = np.ascontiguousarray(
    embeddings, dtype=np.float32
)

# Load chunks
with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Validate data
if len(embeddings) != len(chunks):
    raise ValueError("Embeddings and chunks count mismatch!")

if len(chunks) == 0:
    raise ValueError("No chunks available!")

dimension = embeddings.shape[1]

print(f"Total vectors: {len(embeddings)}")
print(f"Vector dimension: {dimension}")

# Normalize vectors for cosine similarity
faiss.normalize_L2(embeddings)

# Create FAISS index
print("Creating FAISS index...")

index = faiss.IndexFlatIP(dimension)

# Add embeddings
index.add(embeddings)

# Save index
faiss.write_index(index, str(INDEX_FILE))

# Save corresponding chunk metadata
with open(METADATA_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("\nFAISS vector database created successfully!")
print(f"Total indexed vectors: {index.ntotal}")
print(f"Index saved to: {INDEX_FILE}")
print(f"Metadata saved to: {METADATA_FILE}")
