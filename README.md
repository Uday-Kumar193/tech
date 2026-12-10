# 📚 ResearchIQ – Multimodal AI Research Assistant

**Evidence-Grounded Research Analysis using Advanced Hybrid RAG**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge)
![RAG](https://img.shields.io/badge/Advanced-Hybrid_RAG-8A2BE2?style=for-the-badge)

## 🚀 Live Demo

[![Launch ResearchIQ](https://img.shields.io/badge/Launch_Live_Demo-ResearchIQ-00C853?style=for-the-badge&logo=streamlit&logoColor=white)](https://kfhhymn4kubvztk5rrtuky.streamlit.app/)

**Application:** [https://kfhhymn4kubvztk5rrtuky.streamlit.app/](https://kfhhymn4kubvztk5rrtuky.streamlit.app/)

**GitHub Repository:** [ResearchIQ Source Code](https://github.com/Uday-Kumar193/tech)

---

## 📖 Project Overview

ResearchIQ is an intelligent multimodal research assistant developed for the HCLTech Future Ready AI Engineer Hackathon.

The application enables researchers, students and engineers to explore academic research papers, retrieve relevant information, compare research methodologies, interpret visual content and generate evidence-grounded answers with traceable source references.

Unlike conventional PDF chatbots, ResearchIQ implements an Advanced Hybrid Retrieval-Augmented Generation architecture combining semantic search, keyword retrieval, rank fusion, neural reranking and multimodal large language model integration.

### Selected Research Topic

**Advanced Retrieval-Augmented Generation (RAG)**

---

## 🎯 Problem Statement

Understanding multiple research papers manually is time-consuming and challenging. Important information is often distributed across lengthy documents, technical diagrams, experimental graphs, tables and mathematical explanations.

Traditional document-search systems primarily rely on keyword matching, while standalone large language models may generate unsupported or inaccurate information.

ResearchIQ addresses these challenges through intelligent evidence retrieval, multimodal understanding and cross-paper synthesis.

## 💡 Proposed Solution

ResearchIQ combines:

- Semantic retrieval using FAISS.
- Lexical retrieval using BM25.
- Reciprocal Rank Fusion (RRF).
- Cross-Encoder neural reranking.
- Gemini-powered answer generation.
- Multimodal analysis of research paper images.
- Page-level source attribution.
- Interactive research assistant interface.

The system retrieves relevant evidence before generating answers, reducing dependence on the LLM's pretrained knowledge alone.

---

## ✨ Key Features

### 🔍 Research Question Answering

Ask natural-language questions across the indexed research paper collection and receive answers supported by retrieved evidence.

### 🧠 Advanced Hybrid Retrieval

Combines dense semantic retrieval and sparse keyword retrieval to capture both contextual meaning and exact technical terminology.

### 📊 Multimodal Visual Analysis

Analyzes research paper content, including:

- Architecture diagrams
- Performance graphs
- Experimental charts
- Tables
- Figures and captions
- Technical illustrations

Relevant visual pages are retrieved using associated text, captions and metadata before being supplied to Gemini for interpretation.

### ⚖️ Cross-Paper Comparison

Compare research papers based on objectives, methodologies, architectures, datasets, evaluation metrics, experimental results and limitations.

### 📑 Evidence and Citations

Inspect retrieved text, source paper names, page numbers and available retrieval scores.

### 📂 Paper Library

Explore the available research paper collection.

### 📤 Paper Upload

Provides an interface for adding research paper PDFs to the collection.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Research Paper PDFs] --> B[PyMuPDF Processing]

    B --> C[Text Extraction]
    B --> D[Page Image Rendering]

    C --> E[Text Chunking]
    E --> F[MiniLM Embedding Model]
    F --> G[FAISS Vector Index]
    E --> H[BM25 Keyword Index]

    I[User Question] --> J[Streamlit Frontend]
    J --> K[Python Backend]

    K --> L[Query Embedding]
    L --> G
    K --> H

    G --> M[Reciprocal Rank Fusion]
    H --> M

    M --> N[Cross-Encoder Reranking]
    N --> O[Top-K Research Evidence]

    D --> P[Visual Page Retrieval]
    K --> P

    O --> Q[Prompt Construction]
    P --> Q

    Q --> R[Google Gemini API]
    R --> S[Evidence-Grounded Answer]
    S --> T[Answer and Source Citations]
```

---

## ⚙️ Backend Workflow

### Phase 1 — Document Processing and Indexing

1. Collect research papers related to Advanced RAG.
2. Extract text and page-level metadata using PyMuPDF.
3. Render PDF pages into PNG images.
4. Split extracted text into overlapping chunks.
5. Generate 384-dimensional document embeddings using a pretrained Sentence Transformers model.
6. Store embeddings in a FAISS vector index.
7. Preserve original text and source metadata for evidence attribution.
8. Initialize BM25 keyword retrieval over the indexed chunks.

### Phase 2 — Hybrid Retrieval

When a user submits a research question:

1. Convert the question into a 384-dimensional query embedding.
2. Perform FAISS semantic similarity search.
3. Perform BM25 keyword retrieval.
4. Combine both rankings using Reciprocal Rank Fusion.
5. Pass the highest-ranked candidates to a Cross-Encoder reranker.
6. Select the final Top-K research evidence.
7. Construct an augmented prompt containing the question and retrieved context.
8. Send the prompt to Gemini.
9. Display the generated answer and supporting sources.

### Phase 3 — Multimodal Analysis

1. Retrieve relevant research paper pages using captions, page text and metadata.
2. Load the corresponding PNG page images.
3. Supply the selected images and contextual information to Gemini.
4. Interpret diagrams, graphs, tables and experimental results.
5. Return visual explanations with source references.

---

## 🔬 Technical Specifications

| Parameter | Configuration |
|---|---|
| Research topic | Advanced RAG |
| Research papers processed | 10 |
| Total PDF pages | 152 |
| Total text chunks | 930 |
| Rendered page images | 152 |
| Chunk size | 120 words |
| Chunk overlap | 30 words |
| Chunk stride | 90 words |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Embedding matrix | 930 × 384 |
| Semantic retrieval | FAISS |
| Keyword retrieval | BM25Okapi |
| Rank fusion | Reciprocal Rank Fusion |
| RRF constant | 60 |
| Initial candidates per retrieval method | 20 for standard Q&A |
| Cross-Encoder candidates | 15 by default |
| Default final Top-K | 3 |
| Evidence chunks per paper | 2 by default |
| Reranking model | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Reranker maximum sequence length | 512 tokens |
| Reranker batch size | 8 |
| Default LLM | Gemini 3.8 Flash |
| Model training | Not required |
| Deployment | Streamlit Community Cloud |

---

## 🧮 Retrieval Algorithms

### 1. Semantic Similarity — FAISS

Semantic retrieval identifies relevant passages by comparing query and document embeddings.

$$
Similarity(Q,D)=\frac{Q\cdot D}{||Q||\,||D||}
$$

Normalized embeddings allow inner-product search to represent cosine similarity.

### 2. Keyword Retrieval — BM25

BM25 ranks document chunks according to keyword relevance, term frequency, inverse document frequency and document length.

It is particularly useful for retrieving exact research terminology, model names, acronyms and technical identifiers.

### 3. Reciprocal Rank Fusion

RRF combines semantic and keyword retrieval rankings without requiring their raw scores to have the same numerical scale.

$$
RRF(d)=\sum_{r\in R}\frac{1}{60+rank_r(d)}
$$

### 4. Cross-Encoder Reranking

The Cross-Encoder jointly evaluates the user question and each retrieved passage to calculate a more detailed relevance score.

The highest-ranked evidence is selected for final answer generation.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| AI generation | Google Gemini API |
| Embeddings | Sentence Transformers |
| Vector indexing | FAISS |
| Keyword retrieval | Rank-BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Neural reranking | Cross-Encoder |
| Document processing | PyMuPDF |
| Numerical computation | NumPy |
| Data processing | Pandas |
| Image processing | Pillow |
| Metadata storage | JSON |
| Environment configuration | Python-dotenv |
| Testing | Pytest |
| Development environment | VS Code |
| Version control | Git and GitHub |
| Cloud deployment | Streamlit Community Cloud |

---

## 📁 Project Structure

```text
ResearchIQ/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│
├── data/
│   ├── processed/
│   │   ├── extracted_text.json
│   │   └── chunks.json
│   │
│   ├── vector_store/
│   │   ├── embeddings.npy
│   │   ├── faiss.index
│   │   └── metadata.json
│   │
│   └── images/
│       ├── pages/
│       └── image_metadata.json
│
├── src/
│   ├── chunking.py
│   ├── retriever.py
│   ├── hybrid_retriever.py
│   ├── reranker.py
│   ├── rag_pipeline.py
│   ├── llm.py
│   ├── prompts.py
│   ├── multimodal.py
│   └── comparison.py
│
├── evaluation/
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
├── app.py
└── README.md
```

---

## 🚀 Installation and Local Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Uday-Kumar193/tech.git
cd tech
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the API Key

Generate a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

Create a `.env` file in the project's root directory:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.8-flash
```

Ensure that the configured model is available to your API account.

Never commit the `.env` file or actual API credentials to GitHub.

### Step 5: Test API Connectivity

```bash
python -m src.llm
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The embedding and reranking models may require an initial download.

Ensure that the required FAISS index, chunk metadata and page images are available before running the application.

---

## 🧪 Testing and Evaluation

The retrieval engine can be tested independently of the Gemini generation service.

### Test Semantic Retrieval

```bash
python -m src.retriever
```

### Test Hybrid Retrieval

```bash
python -m src.hybrid_retriever
```

### Test Cross-Encoder Reranking

```bash
python -m src.reranker
```

### Test Complete RAG Pipeline

```bash
python -m src.rag_pipeline
```

### Run Automated Tests

```bash
python -m pytest tests/
```

### Evaluation Metrics

The system should be evaluated using:

| Metric | Purpose |
|---|---|
| Precision@K | Relevance of retrieved chunks |
| Recall@K | Coverage of relevant evidence |
| MRR | Ranking position of relevant evidence |
| Answer correctness | Factual accuracy of generated answers |
| Faithfulness | Consistency with retrieved evidence |
| Citation accuracy | Correctness of source references |
| Retrieval latency | Time required for evidence retrieval |
| End-to-end latency | Total question-answer processing time |
| Visual understanding | Correctness of graph and diagram interpretations |

Measured evaluation results and latency benchmarks should be recorded in the `evaluation/` directory following actual testing.

---

## 💬 Example Research Questions

- What are the limitations of traditional RAG systems?
- How does hybrid retrieval improve information retrieval?
- Compare dense and sparse retrieval methods.
- Explain the architecture of the proposed RAG framework.
- What are the advantages of Cross-Encoder reranking?
- Interpret the performance graph from the selected research paper.
- Compare the methodologies and experimental results of two papers.
- Identify potential research gaps in Advanced RAG.

---

## 🔐 Security and Responsible AI

ResearchIQ incorporates and emphasizes:

- Environment-based API key configuration.
- Exclusion of credentials from public source control.
- Evidence-grounded prompts.
- Treatment of retrieved document content as untrusted data.
- Instructions against fabricated research findings.
- Transparent source attribution.
- Handling of insufficient research evidence.
- Bounded retries for temporary Gemini server errors.

Prompt-based safeguards reduce risk but do not guarantee complete protection against hallucinations or prompt injection.

Research papers remain the property of their respective authors and publishers. Redistribution is subject to their applicable licences.

---

## ⚠️ Current Limitations

- Answer generation depends on Gemini API availability and usage limits.
- PDF text extraction may be affected by complex layouts or scanned documents.
- Fixed-word chunking may separate related technical information.
- Visual analysis depends on page resolution and model interpretation.
- Retrieval operates over the available indexed research collection.
- Retrieval scores do not directly represent answer accuracy.
- Generated answers require verification against original research sources.

---

## 🔮 Future Enhancements

- Automatic fallback between multiple LLM providers.
- Retrieval-only mode during API outages.
- Local LLM integration using Ollama.
- GraphRAG-based knowledge representation.
- Dedicated multimodal image embeddings.
- Semantic and section-aware chunking.
- Automated claim-level citation verification.
- Advanced research gap identification.
- Scalable vector database integration.
- Comprehensive retrieval latency benchmarking.
- Enhanced prompt-injection protection.

---

## ☁️ Deployment

ResearchIQ is hosted using Streamlit Community Cloud.

```text
VS Code
   ↓
Git and GitHub
   ↓
Streamlit Community Cloud
   ↓
Live ResearchIQ Application
```

Cloud API credentials are configured through Streamlit Secrets rather than committed to GitHub.

**Live Application:** [Launch ResearchIQ](https://kfhhymn4kubvztk5rrtuky.streamlit.app/)

---

## 🏆 Hackathon

**HCLTech Future Ready AI Engineer Hackathon**

**Project:** ResearchIQ – Multimodal AI Research Assistant

**Domain:** Advanced Retrieval-Augmented Generation

**Approach:** Hybrid RAG + Cross-Encoder Reranking + Multimodal Generative AI

---

## 🙏 Acknowledgements

This project uses existing pretrained models, open-source libraries, academic research papers and AI-assisted development tools.

Special thanks to the developers and research communities behind:

- Google Gemini
- Sentence Transformers
- FAISS
- Rank-BM25
- PyMuPDF
- Streamlit
- Python

---

**ResearchIQ — Retrieve intelligently. Analyze deeply. Research with evidence.**
