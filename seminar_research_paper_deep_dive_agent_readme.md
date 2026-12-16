# Seminar & Research Paper Deep-Dive Agent

An applied AI agent built with **LangGraph**, **Docling**, and **Qdrant** to help students and researchers deeply analyze academic PDFs, compare methodologies across papers, identify research gaps via live arXiv search, and generate strictly cited literature summaries without hallucinating metrics.

---

## Problem Statement

Preparing for technical seminars and literature surveys requires reading dense, multi-column IEEE/ACM papers filled with tables, formulas, and baselines. Standard "chat with PDF" wrappers fail on academic papers because:
1. Basic PDF extractors (`pypdf`) scramble two-column layouts and destroy benchmark tables.
2. Pure vector search misses exact acronyms, dataset names, and hyperparameter values.
3. LLMs frequently hallucinate numbers or fail to abstain when a paper omits a requested detail.

This agent solves these issues using **layout-aware parsing**, **section-aware hybrid retrieval**, **live external literature tools**, and an **automated evaluation harness**.

---

## Key Features

* **Layout-Aware PDF Ingestion:** Uses **Docling** to convert multi-column academic PDFs into clean Markdown while preserving tables and reading order.
* **Section-Aware RAG:** Chunks documents by heading hierarchy (`Abstract`, `Methodology`, `Experiments`, `Limitations`) and attaches metadata (`paper`, `section`) for verifiable citations.
* **Live Research Gap Discovery:** Integrates an **arXiv API tool** to fetch newer follow-up papers and related work published after the uploaded PDFs.
* **Strict Citation & Abstention Guardrails:** Enforces `[Paper: <name> | Section: <section>]` citations for every claim and explicitly states *"Not reported in the indexed papers"* when information is missing.
* **Automated Eval Harness:** Tracks faithfulness, context precision, abstention accuracy, and tool-call accuracy across prompt and retrieval iterations.

---

## Architecture

```text
+-------------------+      +-----------------------+      +--------------------+
|   Academic PDFs   | ---> |  Docling PDF Parser   | ---> |  Section-Aware     |
| (IEEE / ACM / etc)|      | (Tables & 2-Col Safe) |      |  Markdown Chunker  |
+-------------------+      +-----------------------+      +--------------------+
                                                                    |
                                                                    v
+-------------------+      +-----------------------+      +--------------------+
|   Streamlit UI    | <--> |    LangGraph Agent    | <--> |  Qdrant Vector DB  |
| (Chat & Compare)  |      |  (Gemini 2.5 Flash)   |      | (Local FastEmbed)  |
+-------------------+      +-----------------------+      +--------------------+
                                       |
                                       v
                           +-----------------------+
                           |   External Tools      |
                           | - arXiv Search API    |
                           | - BibTeX / Table Gen  |
                           +-----------------------+
```

### Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Orchestration** | LangGraph | Stateful ReAct agent loop and tool routing |
| **LLM** | Gemini 2.5 Flash | Reasoning, synthesis, and structured table generation |
| **PDF Parsing** | Docling | Layout-aware parsing for multi-column text and tables |
| **Vector Store** | Qdrant (Local) + FastEmbed | Persistent local vector storage with metadata filtering |
| **External Search** | `arxiv` Python SDK | Fetching recent follow-up papers and related literature |
| **UI** | Streamlit | Interactive interface for PDF uploads and cited Q&A |

---

## Project Structure

```text
paper-deepdive-agent/
├── data/                   # Drop target research PDFs here
├── qdrant_db/              # Local persistent Qdrant vector store (auto-generated)
├── src/
│   ├── ingestion.py        # Docling parser + section-aware chunking + Qdrant upsert
│   ├── tools.py            # Local RAG search tool & live arXiv search tool
│   └── agent.py            # LangGraph ReAct agent + strict citation system prompt
├── evals/
│   ├── golden_set.json     # 20–30 curated Q&A pairs (including unanswerable cases)
│   └── run_eval.py         # Automated evaluation script
├── app.py                  # Streamlit frontend
├── .env                    # API keys (excluded from Git)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/paper-deepdive-agent.git
cd paper-deepdive-agent
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS / WSL
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## Usage

### 1. Ingest Research Papers
Place 3–5 PDFs inside the `data/` folder and run the ingestion pipeline:
```bash
python src/ingestion.py
```

### 2. Run the Agent via CLI
```bash
python src/agent.py
```

### 3. Launch the Streamlit UI
```bash
streamlit run app.py
```

---

## Evaluation & Benchmarks

The `evals/` directory contains a golden dataset (`golden_set.json`) built from real academic papers, testing four core dimensions:
1. **Faithfulness:** Do reported metrics, datasets, and baselines match the exact tables in the PDF?
2. **Context Precision:** Does retrieval pull the `Experiments` section for benchmark queries rather than just the `Abstract`?
3. **Abstention Accuracy:** Does the agent refuse to guess on unanswerable questions (e.g., unreported GPU training costs)?
4. **Tool-Call Accuracy:** Does the agent invoke `search_arxiv_papers` only when asked for external or newer literature?

### Iteration Tracking (Template)

| Version | Pipeline Configuration | Faithfulness | Abstention Acc. | Tool Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **v1 (Baseline)** | `pypdf` + fixed 500-char chunking | *TBD* | *TBD* | *TBD* |
| **v2 (Current)** | `Docling` + section-aware chunking + Qdrant | *TBD* | *TBD* | *TBD* |
| **v3 (Planned)** | v2 + Hybrid BM25/Dense + Cross-Encoder Reranker | *TBD* | *TBD* | *TBD* |

Run the evaluation suite with:
```bash
python evals/run_eval.py
```

---

## Engineering Choices & Trade-Offs

* **Docling vs. `pypdf`:** `pypdf` is faster at ingestion time, but it breaks two-column reading order and flattens tables into unreadable strings. Paying a few extra seconds during one-time PDF ingestion dramatically improves downstream RAG accuracy.
* **Section-Aware RAG vs. Long-Context Dumping:** Dumping 5 full PDFs into a large context window increases latency, token cost, and suffers from "lost in the middle" degradation on dense tables. Chunk-level RAG with metadata enables fast, verifiable `[Paper | Section]` citations.
* **Local Qdrant + FastEmbed:** Keeps the development and demo stack zero-cost and self-contained while remaining trivially swappable to Qdrant Cloud for production deployment.

---

## Roadmap

- [ ] Add hybrid BM25 + dense vector search with reranking.
- [ ] Add a **BibTeX & IEEE LaTeX Comparison Table** export tool.
- [ ] Add a **GitHub / Papers With Code** tool to locate official implementations.
- [ ] Deploy live demo on Streamlit Community Cloud / Render.