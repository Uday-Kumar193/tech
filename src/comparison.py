
from pathlib import Path
from google.genai import errors

from src.retriever import chunks

from src.hybrid_retriever import (
    retrieve as hybrid_retrieve
)

from src.reranker import rerank
from src.prompts import build_prompt
from src.rag_pipeline import generate_with_retry


# ==========================================
# CONFIGURATION
# ==========================================

CANDIDATE_K = 10
TOP_K_PER_PAPER = 2

DEFAULT_QUESTION = (
    "Compare the objectives, methodology, "
    "architecture, datasets, evaluation metrics, "
    "results and limitations of these papers."
)


# ==========================================
# GET AVAILABLE RESEARCH PAPERS
# ==========================================

def list_papers():

    papers = {}

    for chunk in chunks:

        paper_id = str(chunk["paper_id"])

        source = str(
            chunk.get("source", paper_id)
        )

        filename = Path(
            source.replace("\\", "/")
        ).name

        if paper_id not in papers:

            papers[paper_id] = {
                "paper_id": paper_id,
                "source": filename,
                "total_chunks": 0
            }

        papers[paper_id]["total_chunks"] += 1

    return sorted(
        papers.values(),
        key=lambda paper: paper["paper_id"]
    )


# ==========================================
# RETRIEVE EVIDENCE FOR INDIVIDUAL PAPERS
# ==========================================

def retrieve_comparison_evidence(
    question,
    paper_a,
    paper_b,
    top_k_per_paper=TOP_K_PER_PAPER
):

    paper_a = str(paper_a)
    paper_b = str(paper_b)

    if paper_a == paper_b:
        raise ValueError(
            "Select two different research papers."
        )

    if top_k_per_paper < 1:
        raise ValueError(
            "top_k_per_paper must be at least 1."
        )

    available_ids = {
        paper["paper_id"]
        for paper in list_papers()
    }

    if (
        paper_a not in available_ids
        or paper_b not in available_ids
    ):

        raise ValueError("Invalid paper selection.")

    print("\nPerforming hybrid retrieval...")

    # Rank the complete collection so both selected
    # papers remain available for filtering.

    ranked_chunks = hybrid_retrieve(
        question,
        top_k=len(chunks)
    )

    combined_evidence = []

    # Retrieve and rerank each paper separately

    for label, paper_id in [
        ("Paper A", paper_a),
        ("Paper B", paper_b)
    ]:

        print(f"\nRetrieving evidence for {label}...")

        candidates = [

            chunk
            for chunk in ranked_chunks

            if str(chunk["paper_id"]) == paper_id

        ][:max(CANDIDATE_K, top_k_per_paper)]

        print(f"Found {len(candidates)} candidates.")

        if not candidates:
            continue

        selected_chunks = rerank(
            question,
            candidates,
            top_k=top_k_per_paper
        )

        print(
            f"Selected {len(selected_chunks)} "
            f"chunks from {label}."
        )

        for chunk in selected_chunks:

            combined_evidence.append({
                **chunk,
                "comparison_group": label
            })

    return combined_evidence


# ==========================================
# COMPLETE CROSS-PAPER COMPARISON
# ==========================================

def compare_papers(
    question,
    paper_a,
    paper_b,
    top_k_per_paper=TOP_K_PER_PAPER
):

    question = question.strip()

    if not question:
        question = DEFAULT_QUESTION

    evidence = retrieve_comparison_evidence(
        question,
        paper_a,
        paper_b,
        top_k_per_paper=top_k_per_paper
    )

    available_groups = {
        chunk["comparison_group"]
        for chunk in evidence
    }

    if available_groups != {"Paper A", "Paper B"}:

        return {
            "question": question,
            "answer": (
                "Insufficient evidence was retrieved "
                "from both selected papers."
            ),
            "sources": []
        }

    comparison_question = f"""
Perform an evidence-grounded comparison of
the two selected research papers.

Paper A ID: {paper_a}
Paper B ID: {paper_b}

User question:
{question}

Instructions:

1. Identify the objectives of both papers.
2. Compare their proposed methodologies.
3. Compare architecture and major components.
4. Compare datasets and evaluation metrics.
5. Compare reported experimental results.
6. Identify similarities and differences.
7. Discuss advantages, limitations and trade-offs.
8. Use a Markdown comparison table when appropriate.
9. Cite important claims using source IDs.
10. Do not invent missing experimental results.
11. Do not directly compare numerical results from
    incompatible datasets or evaluation settings.
12. Clearly state when evidence is insufficient.
13. Distinguish research findings from AI-generated
    interpretations or suggested research gaps.
14. Focus on the user's question.
"""

    print("\nBuilding comparison prompt...")

    prompt = build_prompt(
        comparison_question,
        evidence
    )

    print("Generating comparison using Gemini...")

    answer = generate_with_retry(prompt)

    sources = []

    for i, chunk in enumerate(evidence, 1):

        sources.append({
            **chunk,
            "source_id": f"S{i}"
        })

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


# ==========================================
# DISPLAY COMPARISON RESULTS
# ==========================================

def display_comparison(result):

    print("\n" + "=" * 60)
    print("CROSS-PAPER COMPARISON")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("SUPPORTING SOURCES")
    print("=" * 60)

    for source in result["sources"]:

        print("\n" + "-" * 40)

        print("Source:", source["source_id"])

        print(
            "Group:",
            source["comparison_group"]
        )

        print(
            "Paper ID:",
            source["paper_id"]
        )

        filename = Path(
            str(source.get("source", "Unknown"))
            .replace("\\", "/")
        ).name

        print("Paper:", filename)

        print(
            "Page:",
            source.get("page_number", "Unknown")
        )

        if "rerank_score" in source:

            print(
                f"Rerank score: "
                f"{source['rerank_score']:.4f}"
            )

        print("\nEvidence:")
        print(source["text"][:500])


# ==========================================
# MAIN TERMINAL APPLICATION
# ==========================================

def main():

    papers = list_papers()

    print("\n" + "=" * 60)
    print("ResearchIQ Cross-Paper Comparison")
    print("=" * 60)

    print(f"Available research papers: {len(papers)}")

    if len(papers) < 2:

        print("At least two papers are required.")
        return

    for i, paper in enumerate(papers, 1):

        print(
            f"{i}. {paper['source']} | "
            f"ID: {paper['paper_id']} | "
            f"Chunks: {paper['total_chunks']}"
        )

    print("\nType 'exit' to stop.")

    try:

        while True:

            choice_a = input(
                "\nSelect first paper number: "
            ).strip()

            if choice_a.lower() == "exit":
                break

            choice_b = input(
                "Select second paper number: "
            ).strip()

            if choice_b.lower() == "exit":
                break

            try:

                a = int(choice_a)
                b = int(choice_b)

                if not (
                    1 <= a <= len(papers)
                    and 1 <= b <= len(papers)
                ):

                    print("Invalid paper number.")
                    continue

                if a == b:

                    print("Select two different papers.")
                    continue

                paper_a = papers[a - 1]["paper_id"]
                paper_b = papers[b - 1]["paper_id"]

                question = input(
                    "\nEnter comparison question "
                    "(Enter for default): "
                ).strip()

                if question.lower() == "exit":
                    break

                result = compare_papers(
                    question,
                    paper_a,
                    paper_b
                )

                display_comparison(result)

            except errors.APIError as error:

                print("\nGemini API error:", error.code)

                print(
                    "Status:",
                    getattr(error, "status", "Unknown")
                )

            except ValueError:

                print("Invalid input or paper selection.")

            except Exception as error:

                print(
                    "Comparison failed:",
                    type(error).__name__
                )

    except (KeyboardInterrupt, EOFError):

        print("\nResearchIQ stopped successfully.")


if __name__ == "__main__":

    main()
