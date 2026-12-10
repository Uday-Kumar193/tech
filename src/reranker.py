
import numpy as np

from functools import lru_cache
from sentence_transformers import CrossEncoder

from src.hybrid_retriever import retrieve as hybrid_retrieve


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

CANDIDATE_K = 15
DEFAULT_TOP_K = 3


# ==========================================
# LOAD CROSS-ENCODER MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_reranker():

    print("Loading Cross-Encoder reranking model...")

    model = CrossEncoder(
        MODEL_NAME,
        max_length=512
    )

    print("Reranking model loaded successfully!")

    return model


# ==========================================
# RERANK RETRIEVED CHUNKS
# ==========================================

def rerank(query, candidates, top_k=DEFAULT_TOP_K):

    if not candidates:
        return []

    model = load_reranker()

    # Create question-document pairs
    pairs = [
        (query, chunk["text"])
        for chunk in candidates
    ]

    # Calculate relevance scores
    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False
    )

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(candidates):
        raise ValueError("Reranking score count mismatch.")

    # Attach reranking scores
    ranked_chunks = []

    for rank, (chunk, score) in enumerate(
        zip(candidates, scores),
        start=1
    ):

        ranked_chunks.append({
            **chunk,
            "original_rank": rank,
            "rerank_score": float(score)
        })

    # Sort by relevance
    ranked_chunks.sort(
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )

    # Select final top-K chunks
    results = ranked_chunks[:top_k]

    for rank, chunk in enumerate(results, start=1):

        chunk["rerank_position"] = rank

    return results


# ==========================================
# COMPLETE RETRIEVAL WITH RERANKING
# ==========================================

def retrieve(query, top_k=DEFAULT_TOP_K):

    query = query.strip()

    if not query:
        return []

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    print("\nPerforming hybrid retrieval...")

    candidates = hybrid_retrieve(
        query,
        top_k=max(CANDIDATE_K, top_k)
    )

    print(f"Retrieved {len(candidates)} candidates.")

    print("Reranking candidate chunks...")

    results = rerank(
        query,
        candidates,
        top_k=top_k
    )

    print(f"Selected {len(results)} final chunks.")

    return results


# ==========================================
# TEST RERANKING
# ==========================================

def main():

    print("\n" + "=" * 60)
    print("ResearchIQ Cross-Encoder Reranker")
    print("=" * 60)

    print("Type 'exit' to stop.")

    try:

        while True:

            query = input("\nEnter your question: ")

            if query.strip().lower() == "exit":
                break

            if not query.strip():
                continue

            results = retrieve(
                query,
                top_k=3
            )

            for i, result in enumerate(
                results,
                start=1
            ):

                print("\n" + "=" * 60)

                print(f"Result {i}")

                print(
                    "Original Rank:",
                    result["original_rank"]
                )

                print(
                    "Reranked Position:",
                    result["rerank_position"]
                )

                print(
                    f"Semantic Score: "
                    f"{result['similarity_score']:.4f}"
                )

                print(
                    f"BM25 Score: "
                    f"{result['bm25_score']:.4f}"
                )

                print(
                    f"Hybrid Score: "
                    f"{result['hybrid_score']:.6f}"
                )

                print(
                    f"Reranking Score: "
                    f"{result['rerank_score']:.4f}"
                )

                print("\nSource Information:")

                for key, value in result.items():

                    if key not in [
                        "text",
                        "similarity_score",
                        "bm25_score",
                        "hybrid_score",
                        "rerank_score",
                        "original_rank",
                        "rerank_position"
                    ]:

                        print(f"{key}: {value}")

                print("\nEvidence:")
                print(result["text"][:500])

    except (KeyboardInterrupt, EOFError):

        print("\nReranker stopped successfully.")


if __name__ == "__main__":

    main()
