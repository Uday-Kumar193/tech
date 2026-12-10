
import re
import numpy as np

from collections import defaultdict
from rank_bm25 import BM25Okapi

# Reuse existing FAISS index and embedding model
from src.retriever import index, chunks, model


# Configuration
DEFAULT_TOP_K = 5
CANDIDATE_K = 20
RRF_CONSTANT = 60


# Tokenization for keyword search
def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.casefold()
    )


# Initialize BM25
print("Building BM25 keyword index...")

tokenized_corpus = [
    tokenize(chunk["text"])
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_corpus)

document_tokens = [
    set(tokens)
    for tokens in tokenized_corpus
]

print("BM25 index created successfully!")
print(f"Total indexed chunks: {len(chunks)}")


# Hybrid retrieval function
def retrieve(query, top_k=DEFAULT_TOP_K):

    query = query.strip()

    if not query:
        return []

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    top_k = min(top_k, len(chunks))

    candidate_k = min(
        max(CANDIDATE_K, top_k),
        len(chunks)
    )

    # ----------------------------------------
    # STEP 1: SEMANTIC SEARCH
    # ----------------------------------------

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_vector = np.ascontiguousarray(
        query_vector,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_vector,
        index.ntotal
    )

    semantic_scores = {
        int(idx): float(score)
        for score, idx in zip(
            scores[0], indices[0]
        )
        if idx != -1
    }

    semantic_results = [
        int(idx)
        for idx in indices[0][:candidate_k]
        if idx != -1
    ]

    # ----------------------------------------
    # STEP 2: BM25 KEYWORD SEARCH
    # ----------------------------------------

    query_tokens = tokenize(query)

    keyword_scores = bm25.get_scores(
        query_tokens
    )

    query_terms = set(query_tokens)

    ranked_keyword_ids = np.argsort(
        -keyword_scores,
        kind="stable"
    )

    keyword_results = [
        int(idx)
        for idx in ranked_keyword_ids
        if query_terms.intersection(
            document_tokens[int(idx)]
        )
    ][:candidate_k]

    # ----------------------------------------
    # STEP 3: RECIPROCAL RANK FUSION
    # ----------------------------------------

    fused_scores = defaultdict(float)

    for rank, idx in enumerate(
        semantic_results, start=1
    ):

        fused_scores[idx] += (
            1 / (RRF_CONSTANT + rank)
        )

    for rank, idx in enumerate(
        keyword_results, start=1
    ):

        fused_scores[idx] += (
            1 / (RRF_CONSTANT + rank)
        )

    # Sort using combined ranking
    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # ----------------------------------------
    # STEP 4: RETURN TOP-K CHUNKS
    # ----------------------------------------

    results = []

    for idx, hybrid_score in ranked_results[:top_k]:

        results.append({
            **chunks[idx],
            "similarity_score": semantic_scores[idx],
            "bm25_score": float(keyword_scores[idx]),
            "hybrid_score": float(hybrid_score)
        })

    return results


# ----------------------------------------
# TEST HYBRID RETRIEVAL
# ----------------------------------------

def main():

    print("\n" + "=" * 60)
    print("ResearchIQ Hybrid Retrieval Engine")
    print("FAISS + BM25 + RRF")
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
                top_k=5
            )

            print("\nTop Retrieved Results:")

            for i, result in enumerate(
                results, start=1
            ):

                print("\n" + "=" * 60)
                print(f"Result {i}")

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

                print("\nSource Information:")

                for key, value in result.items():

                    if key not in [
                        "text",
                        "similarity_score",
                        "bm25_score",
                        "hybrid_score"
                    ]:
                        print(f"{key}: {value}")

                print("\nEvidence:")
                print(result["text"][:500])

    except (KeyboardInterrupt, EOFError):

        print("\nHybrid retrieval stopped.")


if __name__ == "__main__":
    main()
