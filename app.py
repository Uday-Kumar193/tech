
import csv
import streamlit as st

from pathlib import Path
from google.genai import errors


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ResearchIQ",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "data/images/pages"


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📚 ResearchIQ")

st.sidebar.caption(
    "Multimodal AI Research Assistant"
)

st.sidebar.divider()

mode = st.sidebar.radio(
    "Navigation",
    [
        "Research Q&A",
        "Visual Analysis",
        "Compare Papers",
        "Paper Library",
        "Upload Papers"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Technology Stack")

st.sidebar.markdown("""
- Google Gemini API
- Sentence Transformers
- FAISS Vector Search
- BM25 Keyword Search
- Reciprocal Rank Fusion
- Cross-Encoder Reranking
- PyMuPDF
- Streamlit
""")

st.sidebar.divider()

st.sidebar.caption(
    "Selected topic: Advanced RAG"
)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("📚 ResearchIQ")

st.markdown(
    "### Evidence-Grounded Multimodal AI Research Assistant"
)

st.caption(
    "Research Paper Analysis | Hybrid RAG | "
    "Visual Understanding | Cross-Paper Comparison"
)

st.divider()


# ==========================================
# HELPER: DISPLAY SOURCE NAME
# ==========================================

def get_source_name(source):

    name = (
        source.get("paper_name")
        or source.get("source")
        or source.get("pdf_file")
        or source.get("paper_id")
        or "Unknown paper"
    )

    return Path(
        str(name).replace("\\", "/")
    ).name


# ==========================================
# HELPER: DISPLAY SOURCES
# ==========================================

def display_sources(sources):

    st.subheader("📑 Supporting Sources")

    if not sources:
        st.info("No supporting sources were retrieved.")
        return

    for i, source in enumerate(sources, 1):

        source_id = source.get(
            "source_id",
            f"S{i}"
        )

        paper_name = get_source_name(source)

        page = source.get(
            "page_number",
            source.get("page", "Unknown")
        )

        with st.expander(
            f"[{source_id}] {paper_name} | Page {page}"
        ):

            st.write("**Paper:**", paper_name)
            st.write("**Page:**", page)

            if "paper_id" in source:

                st.write(
                    "**Paper ID:**",
                    source["paper_id"]
                )

            if "comparison_group" in source:

                st.write(
                    "**Comparison group:**",
                    source["comparison_group"]
                )

            score_names = {
                "similarity_score": "Semantic Score",
                "bm25_score": "BM25 Score",
                "hybrid_score": "Hybrid Score",
                "rerank_score": "Reranking Score",
                "visual_score": "Visual Retrieval Score"
            }

            available_scores = [
                (key, label)
                for key, label in score_names.items()
                if key in source
            ]

            if available_scores:

                cols = st.columns(
                    len(available_scores)
                )

                for col, (key, label) in zip(
                    cols, available_scores
                ):

                    col.metric(
                        label,
                        f"{source[key]:.4f}"
                    )

            # Display figure or table captions
            captions = source.get(
                "caption_candidates",
                []
            )

            if captions:

                st.markdown("**Detected Captions**")

                for caption in captions:
                    st.text(caption)

            # Display extracted evidence
            evidence = (
                source.get("text")
                or source.get("page_text")
                or ""
            )

            if evidence:

                st.markdown("**Retrieved Evidence**")
                st.text(evidence[:5000])

            # Display actual research paper image
            if "image_path" in source:

                image_path = (
                    BASE_DIR / source["image_path"]
                ).resolve()

                if (
                    image_path.is_relative_to(
                        IMAGES_DIR.resolve()
                    )
                    and image_path.is_file()
                ):

                    st.image(
                        str(image_path),
                        caption=(
                            f"{paper_name} | Page {page}"
                        )
                    )

                else:

                    st.warning(
                        "Source image is unavailable."
                    )


# ==========================================
# HELPER: DISPLAY ANSWER
# ==========================================

def display_result(result):

    st.divider()

    st.subheader("🤖 ResearchIQ Answer")

    st.caption(
        f"Question: {result.get('question', '')}"
    )

    st.markdown(
        result["answer"],
        unsafe_allow_html=False
    )

    st.divider()

    display_sources(
        result.get("sources", [])
    )


# ==========================================
# HELPER: EXECUTE BACKEND SAFELY
# ==========================================

def execute_request(task):

    try:

        with st.spinner(
            "Retrieving evidence and generating answer..."
        ):

            result = task()

        st.session_state[f"result_{mode}"] = result

    except errors.APIError as error:

        st.error(
            f"Gemini API error: {error.code}"
        )

        if error.code == 429:

            st.warning(
                "API quota or rate limit exceeded."
            )

        elif error.code in {500, 502, 503, 504, 529}:

            st.warning(
                "Gemini is temporarily unavailable. "
                "Please try again."
            )

    except FileNotFoundError:

        st.error(
            "Required project data is missing. "
            "Verify your vector index and image metadata."
        )

    except Exception as error:

        st.error(
            f"Request failed: {type(error).__name__}"
        )


# ==========================================
# PAGE 1: RESEARCH QUESTION ANSWERING
# ==========================================

def research_qa():

    from src.rag_pipeline import ask_question

    st.header("💬 Research Question Answering")

    st.write(
        "Ask questions across the indexed research "
        "paper collection."
    )

    question = st.text_area(
        "Enter your research question",
        placeholder=(
            "What are the limitations of "
            "traditional RAG systems?"
        ),
        height=120,
        max_chars=3000
    )

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=3
    )

    if st.button(
        "Generate Answer",
        type="primary",
        key="text_answer"
    ):

        st.session_state.pop(
            f"result_{mode}",
            None
        )

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            execute_request(
                lambda: ask_question(
                    question,
                    top_k=top_k
                )
            )


# ==========================================
# PAGE 2: MULTIMODAL VISUAL ANALYSIS
# ==========================================

def visual_analysis():

    from src.multimodal import (
        ask_visual_question,
        load_image_metadata
    )

    st.header("🖼️ Multimodal Visual Analysis")

    st.write(
        "Analyze research paper architecture diagrams, "
        "figures, charts, graphs and tables."
    )

    records = load_image_metadata()

    papers = sorted({
        record["pdf_path"]
        for record in records
    })

    selected_paper = st.selectbox(
        "Select a research paper",
        options=[None] + papers,
        format_func=lambda value: (
            Path(value).name
            if value is not None
            else "Search all papers"
        )
    )

    selected_page = None

    if selected_paper is not None:

        pages = sorted({
            record["page_number"]
            for record in records
            if record["pdf_path"] == selected_paper
        })

        selected_page = st.selectbox(
            "Select page",
            options=[None] + pages,
            format_func=lambda value: (
                f"Page {value}"
                if value is not None
                else "Automatic visual search"
            )
        )

    question = st.text_area(
        "Ask a question about the visual content",
        placeholder=(
            "Explain the architecture diagram "
            "on this page."
        ),
        height=120,
        max_chars=3000
    )

    top_k = st.slider(
        "Number of visual pages",
        min_value=1,
        max_value=3,
        value=2
    )

    if st.button(
        "Analyze Visual Evidence",
        type="primary",
        key="visual_answer"
    ):

        st.session_state.pop(
            f"result_{mode}",
            None
        )

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            execute_request(
                lambda: ask_visual_question(
                    question,
                    paper=selected_paper,
                    page=selected_page,
                    top_k=top_k
                )
            )


# ==========================================
# PAGE 3: CROSS-PAPER COMPARISON
# ==========================================

def paper_comparison():

    from src.comparison import (
        compare_papers,
        list_papers
    )

    st.header("⚖️ Cross-Paper Comparison")

    st.write(
        "Compare research methodologies, architectures, "
        "experimental results and limitations."
    )

    papers = list_papers()

    if len(papers) < 2:

        st.warning(
            "At least two research papers are required."
        )

        return

    paper_ids = [
        paper["paper_id"]
        for paper in papers
    ]

    paper_labels = {
        paper["paper_id"]:
        f"{paper['source']} ({paper['paper_id']})"
        for paper in papers
    }

    col1, col2 = st.columns(2)

    with col1:

        paper_a = st.selectbox(
            "Select Paper A",
            options=paper_ids,
            format_func=lambda value: paper_labels[value],
            index=0
        )

    with col2:

        paper_b = st.selectbox(
            "Select Paper B",
            options=paper_ids,
            format_func=lambda value: paper_labels[value],
            index=1
        )

    question = st.text_area(
        "Comparison question",
        value=(
            "Compare the methodologies, architectures, "
            "experimental results and limitations "
            "of these two papers."
        ),
        height=120,
        max_chars=3000
    )

    top_k_per_paper = st.slider(
        "Evidence chunks per paper",
        min_value=1,
        max_value=5,
        value=2
    )

    if st.button(
        "Compare Research Papers",
        type="primary",
        key="comparison_answer"
    ):

        st.session_state.pop(
            f"result_{mode}",
            None
        )

        if paper_a == paper_b:

            st.warning(
                "Please select two different papers."
            )

        else:

            execute_request(
                lambda: compare_papers(
                    question,
                    paper_a,
                    paper_b,
                    top_k_per_paper=top_k_per_paper
                )
            )


# ==========================================
# PAGE 4: RESEARCH PAPER LIBRARY
# ==========================================

def paper_library():

    from src.multimodal import load_image_metadata
    from src.retriever import chunks

    st.header("📚 Research Paper Library")

    records = load_image_metadata()

    papers = {}

    for record in records:

        paper_path = record["pdf_path"]

        if paper_path not in papers:

            papers[paper_path] = {
                "Paper": record["pdf_file"],
                "Total Pages": 0,
                "Pages with Captions": 0
            }

        papers[paper_path]["Total Pages"] += 1

        if record.get("caption_candidates"):

            papers[paper_path]["Pages with Captions"] += 1

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Research Papers",
        len(papers)
    )

    col2.metric(
        "Text Chunks",
        len(chunks)
    )

    col3.metric(
        "Page Images",
        len(records)
    )

    st.divider()

    st.subheader("Indexed Research Papers")

    st.dataframe(
        list(papers.values()),
        hide_index=True
    )

    # Display paper catalogue if available
    catalogue_paths = [
        BASE_DIR / "paper_catalogue.csv",
        BASE_DIR / "data/paper_catalogue.csv",
        BASE_DIR / "data/papers/paper_catalogue.csv"
    ]

    for catalogue in catalogue_paths:

        if catalogue.is_file():

            with open(
                catalogue,
                "r",
                encoding="utf-8-sig"
            ) as file:

                catalogue_rows = list(
                    csv.DictReader(file)
                )

            if catalogue_rows:

                st.subheader("Paper Catalogue")

                st.dataframe(
                    catalogue_rows,
                    hide_index=True
                )

            break

    st.divider()

    st.subheader("System Architecture")

    st.code(
        """
Research Papers
       |
PDF Text and Image Extraction
       |
Text Chunking and Metadata
       |
Sentence Transformer Embeddings
       |
FAISS + BM25 Hybrid Retrieval
       |
Reciprocal Rank Fusion
       |
Cross-Encoder Reranking
       |
Gemini API
       |
Evidence-Grounded Answer
       |
Streamlit User Interface
        """,
        language="text"
    )


# ==========================================
# PAGE 5: UPLOAD RESEARCH PAPERS
# ==========================================

def upload_papers():

    import os

    st.header("📤 Upload Research Papers")

    st.write(
        "Expand your research paper collection "
        "by uploading new PDF documents."
    )

    # Enable uploads only in local administrator mode
    if os.getenv("RESEARCHIQ_ALLOW_UPLOADS") != "1":

        st.info(
            "Paper uploads are available in "
            "local administrator mode only."
        )

        return

    from src.ingestion import stage_pdf, PENDING_DIR

    st.info(
        "Upload open-access papers related to "
        "Advanced Retrieval-Augmented Generation. "
        "Maximum 25 MB and 100 pages per PDF."
    )

    # Multiple PDF file uploader
    uploaded_files = st.file_uploader(
        "Choose research paper PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    # Display selected files
    if uploaded_files:

        st.write(
            f"Selected files: {len(uploaded_files)}"
        )

        for uploaded_file in uploaded_files:

            st.write(
                uploaded_file.name,
                f"({uploaded_file.size / 1024:.2f} KB)"
            )

    # Save uploaded research papers
    if st.button(
        "Add Research Papers",
        type="primary",
        key="upload_papers_button"
    ):

        if not uploaded_files:

            st.warning("Please select PDF files.")

        else:

            for uploaded_file in uploaded_files:

                try:

                    filename = stage_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue()
                    )

                    st.success(
                        f"{filename} uploaded successfully. "
                        "Waiting for indexing."
                    )

                except ValueError as error:

                    st.warning(str(error))

                except Exception:

                    st.error(
                        "Unable to save the selected PDF."
                    )

    st.divider()

    # Display pending papers
    st.subheader("Pending Research Papers")

    pending = sorted(
        PENDING_DIR.glob("*.pdf")
    )

    st.metric(
        "Papers waiting for indexing",
        len(pending)
    )

    if pending:

        for paper in pending:

            st.write("📄", paper.name)

        st.markdown("### Process Uploaded Papers")

        st.write(
            "Stop Streamlit using Ctrl + C in your "
            "VS Code terminal and run:"
        )

        st.code(
            "python -m src.ingestion",
            language="powershell"
        )

        st.write(
            "After successful processing, restart Streamlit "
            "to load the new index. Update the paper catalogue "
            "with the source details for each new paper."
        )

        st.code(
            '$env:RESEARCHIQ_ALLOW_UPLOADS = "1"\n'
            'python -m streamlit run app.py '
            '--server.address 127.0.0.1',
            language="powershell"
        )

    else:

        st.caption("No papers waiting for indexing.")


# ==========================================
# APPLICATION ROUTING
# ==========================================

try:

    if mode == "Research Q&A":

        research_qa()

    elif mode == "Visual Analysis":

        visual_analysis()

    elif mode == "Compare Papers":

        paper_comparison()

    elif mode == "Paper Library":

        paper_library()

    elif mode == "Upload Papers":

        upload_papers()

    result = st.session_state.get(
        f"result_{mode}"
    )

    if result is not None:

        display_result(result)

except FileNotFoundError:

    st.error(
        "Required project files are missing. "
        "Complete the ingestion and indexing steps first."
    )

except Exception as error:

    st.error(
        f"Application error: {type(error).__name__}"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ResearchIQ | Advanced Multimodal RAG | "
    "AI Research Assistant"
)
