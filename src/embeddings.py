
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data/processed/chunks.json"
VECTOR_DIR = BASE_DIR / "data/vector_store"

VECTOR_DIR.mkdir(parents=True, exist_ok=True)

# Load text chunks
print("Loading text chunks...")

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

print(f"Total chunks: {len(texts)}")

# Load pretrained embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
print("Generating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings
output_path = VECTOR_DIR / "embeddings.npy"

np.save(output_path, embeddings)

print("\nEmbedding generation completed!")
print(f"Total embeddings: {len(embeddings)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Saved to: {output_path}")
