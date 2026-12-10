
import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_DIR = BASE_DIR / "data/vector_store"
INDEX_FILE = VECTOR_DIR / "faiss.index"
METADATA_FILE = VECTOR_DIR / "metadata.json"

# Load FAISS index
print("Loading FAISS index...")
index = faiss.read_index(str(INDEX_FILE))

# Load metadata
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

if index.ntotal != len(chunks):
    raise ValueError("Index and metadata count mismatch!")

# Load the same embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")


# Retrieval function
def retrieve(query, top_k=5):

    if not query.strip():
        return []

    # Convert query into embedding
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_vector = np.ascontiguousarray(
        query_vector, dtype=np.float32
    )

    # Search FAISS database
    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    # Collect relevant chunks
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        results.append({
            **chunk,
            "similarity_score": float(score)
        })

    return results


# Test retrieval
if __name__ == "__main__":

    print("\nResearchIQ Retrieval Engine Ready!")

    while True:

        query = input("\nEnter your question: ")

        if query.lower().strip() == "exit":
            break

        results = retrieve(query, top_k=5)

        print("\nTop Retrieved Results:")

        for i, result in enumerate(results, start=1):

            print("\n" + "=" * 60)
            print(f"Result {i}")
            print(
                f"Similarity: "
                f"{result['similarity_score']:.4f}"
            )

            # Show source metadata
            for key, value in result.items():
                if key not in ["text", "similarity_score"]:
                    print(f"{key}: {value}")

            print("\nContent:")
            print(result["text"][:700])
