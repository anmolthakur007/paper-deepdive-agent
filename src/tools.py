"""
Tools module for Seminar & Research Paper Deep-Dive Agent.
Provides:
1. search_indexed_papers: Section-aware hybrid/filtered vector search over local Qdrant.
2. search_arxiv_papers: Live arXiv search API tool for recent literature and research gaps.
3. compare_methodologies: Structured cross-paper comparison tool.
4. generate_bibtex: Academic BibTeX citation generator.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Lazy loader for Qdrant and embeddings to avoid circular imports
_qdrant_client = None
_embedding_model = None

COLLECTION_NAME = "papers_collection"
DEFAULT_DB_PATH = os.getenv("QDRANT_STORAGE_PATH", "./qdrant_db")


def get_qdrant_client():
    """Get or initialize the local Qdrant client."""
    global _qdrant_client
    if _qdrant_client is None:
        try:
            from qdrant_client import QdrantClient
            db_path = os.getenv("QDRANT_STORAGE_PATH", DEFAULT_DB_PATH)
            # Create directory if it doesn't exist
            os.makedirs(db_path, exist_ok=True)
            _qdrant_client = QdrantClient(path=db_path)
            logger.info(f"Initialized local Qdrant client at {db_path}")
        except Exception as e:
            logger.warning(f"Could not initialize persistent Qdrant at {DEFAULT_DB_PATH}: {e}. Falling back to in-memory.")
            from qdrant_client import QdrantClient
            _qdrant_client = QdrantClient(":memory:")
    return _qdrant_client


def get_embedding_model():
    """Get or initialize the FastEmbed model."""
    global _embedding_model
    if _embedding_model is None:
        try:
            from fastembed import TextEmbedding
            cache_dir = os.path.abspath(os.getenv("FASTEMBED_CACHE_PATH", "./fastembed_cache"))
            # Using BAAI/bge-small-en-v1.5: fast, lightweight (384-dim), strong retrieval
            _embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir=cache_dir)
            logger.info(f"Initialized FastEmbed BAAI/bge-small-en-v1.5 model from {cache_dir}.")
        except Exception as e:
            logger.error(f"Error loading FastEmbed model: {e}")
            raise
    return _embedding_model


@tool
def search_indexed_papers(
    query: str,
    paper_filter: Optional[str] = None,
    section_filter: Optional[str] = None,
    top_k: int = 5
) -> str:
    """
    Search the local vector database of indexed academic papers for precise evidence,
    tables, metrics, baselines, and architectural details.

    Args:
        query: The search question or semantic query (e.g. 'Transformer big BLEU score WMT14', 'LoRA rank r comparison').
        paper_filter: Optional filename or title substring to narrow search to a specific paper (e.g. 'attention', 'lora', 'flashattention').
        section_filter: Optional section substring to narrow search (e.g. 'Experiments', 'Results', 'Methodology', 'Table').
        top_k: Number of most relevant passages/chunks to retrieve (default: 5).

    Returns:
        Formatted passages with verified citations in [Paper: <name> | Section: <section>] format.
    """
    client = get_qdrant_client()
    try:
        from qdrant_client.http import models as qmodels
        
        # Check if collection exists
        collections = client.get_collections().collections
        col_names = [c.name for c in collections]
        if COLLECTION_NAME not in col_names:
            return (
                "No indexed papers found in the local vector database. "
                "Please run ingestion first using `python src/ingestion.py` or through the Streamlit sidebar."
            )

        embed_model = get_embedding_model()
        query_embeddings = list(embed_model.embed([query]))
        query_vector = query_embeddings[0].tolist()

        # Build Qdrant filter if paper_filter or section_filter provided
        must_conditions = []
        if paper_filter:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="filename",
                    match=qmodels.MatchText(text=paper_filter)
                )
            )
        if section_filter:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="section_title",
                    match=qmodels.MatchText(text=section_filter)
                )
            )

        qdrant_filter = qmodels.Filter(must=must_conditions) if must_conditions else None

        # Execute search via query_points (qdrant-client v1.10+)
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=top_k
        )
        hits = response.points if hasattr(response, "points") else response

        if not hits:
            return (
                f"No matching passages found for query '{query}' "
                f"(paper_filter={paper_filter}, section_filter={section_filter}). "
                "The requested detail is not reported in the indexed papers."
            )

        formatted_chunks = []
        for i, hit in enumerate(hits, 1):
            payload = hit.payload or {}
            paper = payload.get("paper_title") or payload.get("filename", "Unknown Paper")
            section = payload.get("section_title", "General")
            hierarchy = payload.get("section_hierarchy", section)
            content_type = payload.get("content_type", "text")
            page = payload.get("page_numbers", "N/A")
            text = payload.get("text", "").strip()

            chunk_header = (
                f"--- EVIDENCE CHUNK #{i} (Score: {hit.score:.4f}) ---\n"
                f"[Paper: {paper} | Section: {hierarchy} | Type: {content_type} | Page: {page}]"
            )
            formatted_chunks.append(f"{chunk_header}\n{text}\n")

        return "\n".join(formatted_chunks)

    except Exception as e:
        logger.error(f"Search failed: {e}")
        return f"Error executing vector search over indexed papers: {str(e)}"


@tool
def search_arxiv_papers(query: str, max_results: int = 5) -> str:
    """
    Search live arXiv for recent follow-up literature, subsequent empirical evaluations,
    and emerging research gaps beyond the local indexed papers.
    
    Use this tool when the user asks for:
    - Recent or follow-up works (e.g. 2023-2026 developments)
    - Literature outside the locally indexed papers
    - Research gaps, alternative methods, or real-world extensions

    Args:
        query: Search keywords, topics, or method names (e.g. 'FlashAttention-2', 'LoRA variants QLoRA', 'linear attention state space models').
        max_results: Number of papers to fetch (default: 5, max 10).

    Returns:
        Structured summary of recent papers including arXiv ID, Title, Authors, Published Date, Abstract, and Links.
    """
    try:
        import arxiv
        max_results = min(max(1, max_results), 10)
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        results = list(client.results(search))
        if not results:
            return f"No papers found on arXiv matching query: '{query}'."

        formatted_results = []
        for i, paper in enumerate(results, 1):
            authors_str = ", ".join([a.name for a in paper.authors[:4]])
            if len(paper.authors) > 4:
                authors_str += " et al."
            
            pub_date = paper.published.strftime("%Y-%m-%d") if paper.published else "Unknown"
            arxiv_id = paper.get_short_id()
            clean_summary = " ".join(paper.summary.split())
            if len(clean_summary) > 400:
                clean_summary = clean_summary[:397] + "..."

            entry = (
                f"### [{i}] {paper.title}\n"
                f"- **arXiv ID**: `{arxiv_id}` | **Published**: {pub_date}\n"
                f"- **Authors**: {authors_str}\n"
                f"- **PDF Link**: {paper.pdf_url}\n"
                f"- **Abstract Summary**: {clean_summary}\n"
            )
            formatted_results.append(entry)

        return "\n".join(formatted_results)

    except Exception as e:
        logger.error(f"arXiv search error: {e}")
        return f"Error searching arXiv: {str(e)}"


@tool
def compare_methodologies(paper_names: List[str], aspect: str) -> str:
    """
    Compare multiple indexed papers along a specific dimension (e.g. 'complexity', 'memory usage',
    'benchmarks and metrics', 'training cost', 'limitations').

    Args:
        paper_names: List of paper names or substrings (e.g. ['attention', 'flashattention'] or ['lora']).
        aspect: The specific aspect to compare (e.g. 'memory complexity', 'BLEU / GLUE scores', 'parameters').

    Returns:
        Passages extracted from each paper specifically discussing that aspect for structured comparison.
    """
    results_by_paper = {}
    for p_name in paper_names:
        evidence = search_indexed_papers.invoke({
            "query": f"{aspect}",
            "paper_filter": p_name,
            "top_k": 3
        })
        results_by_paper[p_name] = evidence

    output = [f"## Cross-Paper Comparison: Aspect '{aspect}'\n"]
    for p_name, evidence in results_by_paper.items():
        output.append(f"### Evidence for Paper: {p_name}\n{evidence}\n")
    
    return "\n".join(output)


@tool
def generate_bibtex(paper_title_or_id: str) -> str:
    """
    Generate an academic BibTeX entry for a cited paper or arXiv paper.

    Args:
        paper_title_or_id: The title, keywords, or arXiv ID of the paper.

    Returns:
        A formatted BibTeX entry string.
    """
    # Check known landmark papers first for pristine formatting
    key = paper_title_or_id.lower()
    if "attention is all you need" in key or "1706.03762" in key or "vaswani" in key:
        return (
            "@inproceedings{vaswani2017attention,\n"
            "  title={Attention is all you need},\n"
            "  author={Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N and Kaiser, {\\L}ukasz and Polosukhin, Illia},\n"
            "  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},\n"
            "  volume={30},\n"
            "  year={2017}\n"
            "}"
        )
    elif "lora" in key or "2106.09685" in key or "hu2021" in key:
        return (
            "@article{hu2021lora,\n"
            "  title={LoRA: Low-Rank Adaptation of Large Language Models},\n"
            "  author={Hu, Edward J and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},\n"
            "  journal={International Conference on Learning Representations (ICLR)},\n"
            "  year={2022}\n"
            "}"
        )
    elif "flashattention" in key or "2205.14135" in key or "dao2022" in key:
        return (
            "@inproceedings{dao2022flashattention,\n"
            "  title={FlashAttention: Fast and memory-efficient exact attention with IO-awareness},\n"
            "  author={Dao, Tri and Fu, Daniel Y and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},\n"
            "  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},\n"
            "  volume={35},\n"
            "  pages={16344--16359},\n"
            "  year={2022}\n"
            "}"
        )

    # Otherwise query arXiv for exact metadata
    try:
        import arxiv
        client = arxiv.Client()
        search = arxiv.Search(query=paper_title_or_id, max_results=1)
        res = list(client.results(search))
        if res:
            p = res[0]
            first_author = p.authors[0].name.split()[-1].lower() if p.authors else "unknown"
            year = p.published.year if p.published else 2024
            clean_title = p.title.replace('"', '').replace('\n', ' ')
            authors = " and ".join([a.name for a in p.authors])
            cite_key = f"{first_author}{year}{clean_title.split()[0].lower()}"
            
            return (
                f"@article{{{cite_key},\n"
                f"  title={{{clean_title}}},\n"
                f"  author={{{authors}}},\n"
                f"  journal={{arXiv preprint arXiv:{p.get_short_id()}}},\n"
                f"  year={{{year}}},\n"
                f"  url={{{p.pdf_url}}}\n"
                f"}}"
            )
    except Exception:
        pass

    clean_key = "".join(c for c in paper_title_or_id if c.isalnum())[:12].lower()
    return (
        f"@misc{{{clean_key}2024,\n"
        f"  title={{{paper_title_or_id}}},\n"
        f"  note={{Indexed in Seminar & Research Paper Deep-Dive Agent}},\n"
        f"  year={{2024}}\n"
        f"}}"
    )
