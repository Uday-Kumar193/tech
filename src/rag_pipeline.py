
import time
from google.genai import errors

# Hybrid retrieval: FAISS + BM25 + RRF
from src.reranker import retrieve
from src.llm import generate_answer
from src.prompts import build_prompt, SYSTEM_PROMPT


# ==========================================
# CONFIGURATION
# ==========================================

DEFAULT_TOP_K = 3
MAX_ATTEMPTS = 3
RETRY_DELAY = 2

RETRYABLE_CODES = {500, 502, 503, 504, 529}


# ==========================================
# GEMINI ANSWER GENERATION WITH RETRY
# ==========================================

def generate_with_retry(prompt):

    for attempt in range(MAX_ATTEMPTS):

        try:

            return generate_answer(
                prompt,
                system_instruction=SYSTEM_PROMPT
            )

        except errors.APIError as error:

            if (
                error.code not in RETRYABLE_CODES
                or attempt == MAX_ATTEMPTS - 1
            ):
                raise

            delay = RETRY_DELAY * (2 ** attempt)

            print(f"\nGemini server error: {error.code}")
            print(f"Retrying in {delay} seconds...")

            time.sleep(delay)


# ==========================================
# COMPLETE HYBRID RAG PIPELINE
# ==========================================

def ask_question(question, top_k=DEFAULT_TOP_K):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Step 1: Hybrid retrieval

    print("\nSearching research papers...")
    print("Retrieval method: FAISS + BM25 + RRF + Cross-Encoder")

    retrieved_chunks = retrieve(
        question,
        top_k=top_k
    )

    if not retrieved_chunks:

        return {
            "question": question,
            "answer": "No relevant evidence was found.",
            "sources": []
        }

    print(f"Retrieved {len(retrieved_chunks)} chunks.")

    # Step 2: Build research prompt

    print("Building research prompt...")

    prompt = build_prompt(
        question,
        retrieved_chunks
    )

    print(f"Prompt length: {len(prompt)} characters")

    # Step 3: Generate answer using Gemini

    print("Generating answer using Gemini...")

    answer = generate_with_retry(prompt)

    # Step 4: Prepare source references

    sources = []

    for i, chunk in enumerate(retrieved_chunks, 1):

        sources.append({
            **chunk,
            "source_id": f"S{i}"
        })

    # Step 5: Return final response

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


# ==========================================
# API ERROR HANDLING
# ==========================================

def display_api_error(error):

    print("\n" + "=" * 60)
    print("GEMINI API ERROR")
    print("=" * 60)

    print("Error code:", error.code)
    print("Status:", getattr(error, "status", "Unknown"))

    messages = {
        400: "Invalid API request.",
        401: "Check your API credentials.",
        403: "Check your API permissions.",
        404: "Check your Gemini model name in .env.",
        429: "API quota or rate limit exceeded.",
        500: "Gemini internal server error.",
        502: "Gemini gateway error.",
        503: "Gemini service is temporarily overloaded.",
        504: "Gemini request timed out.",
        529: "Gemini service is temporarily overloaded."
    }

    print(
        messages.get(
            error.code,
            "Unable to complete the API request."
        )
    )


# ==========================================
# DISPLAY ANSWER AND RESEARCH SOURCES
# ==========================================

def display_result(result):

    print("\n" + "=" * 60)
    print("AI ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for source in result["sources"]:

        print("\n" + "-" * 60)
        print("Source:", source["source_id"])

        # Display semantic similarity

        if "similarity_score" in source:

            print(
                f"Semantic Score: "
                f"{source['similarity_score']:.4f}"
            )

        # Display BM25 keyword score

        if "bm25_score" in source:

            print(
                f"BM25 Score: "
                f"{source['bm25_score']:.4f}"
            )

        # Display combined hybrid score

        if "hybrid_score" in source:

            print(
                f"Hybrid Score: "
                f"{source['hybrid_score']:.6f}"
            )

        # Display paper metadata

        print("\nSource Information:")

        for key, value in source.items():

            if key not in [
                "text",
                "source_id",
                "similarity_score",
                "bm25_score",
                "hybrid_score"
            ]:

                print(f"{key}: {value}")

        # Display supporting evidence

        print("\nEvidence:")
        print(source["text"][:500])


# ==========================================
# MAIN TERMINAL APPLICATION
# ==========================================

def main():

    print("\n" + "=" * 60)
    print("ResearchIQ Multimodal AI Research Assistant")
    print("Hybrid RAG: FAISS + BM25 + RRF + Gemini")
    print("=" * 60)

    print("Ask questions about your research papers.")
    print("Type 'exit' to stop.")

    try:

        while True:

            question = input("\nAsk a question: ")

            if question.lower().strip() == "exit":

                print("\nResearchIQ stopped successfully.")
                break

            if not question.strip():
                continue

            try:

                result = ask_question(question)

                display_result(result)

            except errors.APIError as error:

                display_api_error(error)

            except Exception as error:

                print("\nUnable to generate an answer.")
                print("Error type:", type(error).__name__)

    except (KeyboardInterrupt, EOFError):

        print("\n\nResearchIQ stopped successfully.")


if __name__ == "__main__":

    main()
