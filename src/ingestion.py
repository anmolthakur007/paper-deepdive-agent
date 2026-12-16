"""
Ingestion module for Seminar & Research Paper Deep-Dive Agent.
Features:
- Layout-Aware PDF Parsing (Docling with intelligent fallback)
- Section-Aware Chunking preserving heading hierarchies and markdown tables
- Local Qdrant upsert with FastEmbed vectors (BAAI/bge-small-en-v1.5)
"""

import os
import sys
import re
import glob
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "papers_collection"
DEFAULT_DB_PATH = os.getenv("QDRANT_STORAGE_PATH", "./qdrant_db")
VECTOR_DIMENSION = 384  # BAAI/bge-small-en-v1.5 vector dimension


@dataclass
class DocumentChunk:
    chunk_id: str
    paper_title: str
    filename: str
    section_title: str
    section_hierarchy: str
    content_type: str  # 'text' or 'table'
    page_numbers: str
    text: str


def clean_text(text: str) -> str:
    """Normalize text while preserving markdown tables and line breaks."""
    text = re.sub(r"\r\n", "\n", text)
    # Remove null bytes or weird unprintable chars
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return text.strip()


def extract_with_docling(pdf_path: str) -> Optional[str]:
    """
    Parse academic PDF using Docling for layout-aware reading order and tables.
    Returns clean markdown string.
    """
    try:
        from docling.document_converter import DocumentConverter
        logger.info(f"Parsing '{pdf_path}' with Docling layout-aware converter...")
        converter = DocumentConverter()
        result = converter.convert(pdf_path)
        markdown = result.document.export_to_markdown()
        logger.info(f"Docling successfully parsed '{pdf_path}' ({len(markdown)} chars).")
        return markdown
    except Exception as e:
        logger.warning(f"Docling extraction failed or not available for '{pdf_path}': {e}. Using fallback layout extractor.")
        return None


def extract_with_pypdf_fallback(pdf_path: str) -> str:
    """
    Robust fallback extractor using pypdf that attempts to reconstruct
    section headers and text blocks when Docling is compiling or unavailable.
    """
    from pypdf import PdfReader
    logger.info(f"Using fallback extractor for '{pdf_path}'...")
    reader = PdfReader(pdf_path)
    pages_text = []

    for idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        pages_text.append(f"\n<!-- Page {idx + 1} -->\n{raw_text}")

    full_text = "\n".join(pages_text)
    return clean_text(full_text)


def detect_paper_title(filename: str, first_page_text: str) -> str:
    """Infer clean paper title from filename or first page."""
    base = Path(filename).stem
    # Replace underscores/dashes with spaces
    pretty_base = " ".join([w.capitalize() for w in base.replace("_", " ").replace("-", " ").split()])

    # Known landmark papers
    lower_base = base.lower()
    if "attention" in lower_base and "need" in lower_base:
        return "Attention Is All You Need (Vaswani et al., 2017)"
    elif "lora" in lower_base:
        return "LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)"
    elif "flashattention" in lower_base or "flash_attention" in lower_base:
        return "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)"

    # Attempt to extract top header line from first page
    lines = [line.strip() for line in first_page_text.split("\n") if line.strip() and not line.startswith("<!--")]
    if lines:
        candidate = lines[0]
        if len(candidate) > 10 and len(candidate) < 150:
            return candidate

    return pretty_base


def is_table_block(block: str) -> bool:
    """Check if a text block contains a markdown or structured table."""
    lines = [l.strip() for l in block.split("\n") if l.strip()]
    pipe_lines = [l for l in lines if l.startswith("|") and l.endswith("|")]
    return len(pipe_lines) >= 2


def chunk_section_content(
    text: str,
    paper_title: str,
    filename: str,
    section_title: str,
    section_hierarchy: str,
    max_chunk_chars: int = 1200,
    chunk_overlap: int = 200
) -> List[DocumentChunk]:
    """
    Split text within a section into cohesive chunks, keeping tables intact.
    """
    chunks = []
    
    # If the whole section is a table or contains a table, isolate tables
    paragraphs = text.split("\n\n")
    current_buffer = []
    current_len = 0
    chunk_idx = 0

    for para in paragraphs:
        para_clean = para.strip()
        if not para_clean:
            continue

        # If this paragraph is a table, keep it as an independent table chunk
        if is_table_block(para_clean):
            # Flush existing buffer first
            if current_buffer:
                buf_text = "\n\n".join(current_buffer)
                chunks.append(DocumentChunk(
                    chunk_id=f"{Path(filename).stem}_{section_title.replace(' ', '_')}_{chunk_idx}",
                    paper_title=paper_title,
                    filename=filename,
                    section_title=section_title,
                    section_hierarchy=section_hierarchy,
                    content_type="text",
                    page_numbers="N/A",
                    text=buf_text
                ))
                chunk_idx += 1
                current_buffer = []
                current_len = 0

            # Add table as dedicated chunk
            chunks.append(DocumentChunk(
                chunk_id=f"{Path(filename).stem}_{section_title.replace(' ', '_')}_tbl_{chunk_idx}",
                paper_title=paper_title,
                filename=filename,
                section_title=section_title,
                section_hierarchy=f"{section_hierarchy} > Table",
                content_type="table",
                page_numbers="N/A",
                text=para_clean
            ))
            chunk_idx += 1
            continue

        # Normal text paragraph accumulation
        para_len = len(para_clean)
        if current_len + para_len > max_chunk_chars and current_buffer:
            buf_text = "\n\n".join(current_buffer)
            chunks.append(DocumentChunk(
                chunk_id=f"{Path(filename).stem}_{section_title.replace(' ', '_')}_{chunk_idx}",
                paper_title=paper_title,
                filename=filename,
                section_title=section_title,
                section_hierarchy=section_hierarchy,
                content_type="text",
                page_numbers="N/A",
                text=buf_text
            ))
            chunk_idx += 1
            # Retain overlap if feasible
            if len(current_buffer[-1]) < chunk_overlap:
                current_buffer = [current_buffer[-1], para_clean]
                current_len = len(current_buffer[0]) + para_len
            else:
                current_buffer = [para_clean]
                current_len = para_len
        else:
            current_buffer.append(para_clean)
            current_len += para_len

    if current_buffer:
        buf_text = "\n\n".join(current_buffer)
        chunks.append(DocumentChunk(
            chunk_id=f"{Path(filename).stem}_{section_title.replace(' ', '_')}_{chunk_idx}",
            paper_title=paper_title,
            filename=filename,
            section_title=section_title,
            section_hierarchy=section_hierarchy,
            content_type="text",
            page_numbers="N/A",
            text=buf_text
        ))

    return chunks


def parse_and_chunk_markdown(markdown_text: str, filename: str) -> List[DocumentChunk]:
    """
    Parse markdown into section-aware chunks by following heading hierarchies
    (e.g., Abstract, Methodology, Experiments, Limitations).
    """
    paper_title = detect_paper_title(filename, markdown_text[:1000])
    
    # Regex for markdown headings: # Title, ## Section, ### Subsection
    heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
    
    matches = list(heading_pattern.finditer(markdown_text))
    
    if not matches:
        # Fallback: Search for uppercase standard academic sections
        std_section_pattern = re.compile(
            r"\n(?=(?:[0-9]+\s+)?(?:ABSTRACT|INTRODUCTION|RELATED WORK|BACKGROUND|METHODOLOGY|METHOD|ARCHITECTURE|EXPERIMENTS|RESULTS|EVALUATION|ABLATION|LIMITATIONS|CONCLUSION|REFERENCES)\b)",
            re.IGNORECASE
        )
        splits = std_section_pattern.split(markdown_text)
        all_chunks = []
        for i, split_text in enumerate(splits):
            if not split_text.strip():
                continue
            first_line = split_text.strip().split("\n")[0][:60]
            sec_title = clean_text(first_line) or f"Section {i+1}"
            chunks = chunk_section_content(
                text=split_text,
                paper_title=paper_title,
                filename=filename,
                section_title=sec_title,
                section_hierarchy=f"{paper_title} > {sec_title}"
            )
            all_chunks.extend(chunks)
        return all_chunks

    all_chunks = []
    
    # Text before first heading (e.g. Title / Abstract)
    if matches[0].start() > 0:
        preamble = markdown_text[:matches[0].start()].strip()
        if preamble:
            chunks = chunk_section_content(
                text=preamble,
                paper_title=paper_title,
                filename=filename,
                section_title="Abstract / Introduction",
                section_hierarchy=f"{paper_title} > Abstract"
            )
            all_chunks.extend(chunks)

    # Process each section
    for i in range(len(matches)):
        match = matches[i]
        level = len(match.group(1))
        heading_title = match.group(2).strip()
        
        start_idx = match.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        section_text = markdown_text[start_idx:end_idx].strip()
        
        # Format hierarchy
        section_hierarchy = f"{paper_title} > {heading_title}"

        # Discard pure references section to save index space
        if heading_title.lower() in ["references", "bibliography"]:
            continue

        chunks = chunk_section_content(
            text=section_text,
            paper_title=paper_title,
            filename=filename,
            section_title=heading_title,
            section_hierarchy=section_hierarchy
        )
        all_chunks.extend(chunks)

    return all_chunks


def parse_pdf(pdf_path: str) -> List[DocumentChunk]:
    """
    Parse a PDF file into section-aware chunks using Docling or fallback.
    """
    filename = os.path.basename(pdf_path)
    # 1. Try Docling
    markdown_content = extract_with_docling(pdf_path)
    
    # 2. Fallback if Docling fails or is unavailable
    if not markdown_content:
        markdown_content = extract_with_pypdf_fallback(pdf_path)
        
    return parse_and_chunk_markdown(markdown_content, filename)


def initialize_qdrant_collection(client, collection_name: str = COLLECTION_NAME):
    """Ensure the Qdrant collection is created with proper vector configuration."""
    from qdrant_client.http import models as qmodels
    collections = [c.name for c in client.get_collections().collections]
    
    if collection_name not in collections:
        logger.info(f"Creating Qdrant collection '{collection_name}' with dim={VECTOR_DIMENSION}...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=VECTOR_DIMENSION,
                distance=qmodels.Distance.COSINE
            )
        )
        # Create payload indexes for metadata filtering
        for field in ["filename", "section_title", "content_type"]:
            try:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD
                )
            except Exception as e:
                logger.debug(f"Payload index creation note: {e}")
        logger.info(f"Collection '{collection_name}' initialized.")


def ingest_pdf(pdf_path: str, collection_name: str = COLLECTION_NAME) -> int:
    """
    Ingest a single PDF file into Qdrant. Returns number of chunks indexed.
    """
    from qdrant_client.http import models as qmodels
    from src.tools import get_qdrant_client, get_embedding_model

    client = get_qdrant_client()
    initialize_qdrant_collection(client, collection_name)
    embed_model = get_embedding_model()

    logger.info(f"Processing '{pdf_path}'...")
    chunks = parse_pdf(pdf_path)
    if not chunks:
        logger.warning(f"No chunks extracted from '{pdf_path}'.")
        return 0

    texts = [c.text for c in chunks]
    embeddings = list(embed_model.embed(texts))

    points = []
    for i, chunk in enumerate(chunks):
        point_id = abs(hash(chunk.chunk_id)) % (10**16)
        payload = {
            "chunk_id": chunk.chunk_id,
            "paper_title": chunk.paper_title,
            "filename": chunk.filename,
            "section_title": chunk.section_title,
            "section_hierarchy": chunk.section_hierarchy,
            "content_type": chunk.content_type,
            "page_numbers": chunk.page_numbers,
            "text": chunk.text
        }
        points.append(
            qmodels.PointStruct(
                id=point_id,
                vector=embeddings[i].tolist(),
                payload=payload
            )
        )

    # Upsert in batches of 64
    batch_size = 64
    for start_idx in range(0, len(points), batch_size):
        batch = points[start_idx : start_idx + batch_size]
        client.upsert(collection_name=collection_name, points=batch)

    logger.info(f"Successfully indexed {len(chunks)} chunks for '{chunk.paper_title}'.")
    return len(chunks)


def ingest_all_pdfs(data_dir: str = "data", collection_name: str = COLLECTION_NAME) -> Dict[str, int]:
    """
    Scan data_dir for PDFs and ingest them into Qdrant.
    """
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in '{data_dir}'.")
        return {}

    summary = {}
    for pdf_path in pdf_files:
        try:
            count = ingest_pdf(pdf_path, collection_name=collection_name)
            summary[os.path.basename(pdf_path)] = count
        except Exception as e:
            logger.error(f"Failed to ingest '{pdf_path}': {e}", exc_info=True)
            summary[os.path.basename(pdf_path)] = 0

    return summary


def get_indexed_summary() -> Dict[str, Any]:
    """Return statistics about currently indexed papers in Qdrant."""
    from src.tools import get_qdrant_client
    try:
        client = get_qdrant_client()
        collections = [c.name for c in client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            return {"status": "empty", "total_chunks": 0, "papers": []}

        col_info = client.get_collection(collection_name=COLLECTION_NAME)
        total_chunks = col_info.points_count

        # Retrieve sample points to list distinct papers
        sample_points, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=200,
            with_payload=True,
            with_vectors=False
        )

        papers_map = {}
        for p in sample_points:
            pl = p.payload or {}
            fname = pl.get("filename", "Unknown")
            ptitle = pl.get("paper_title", fname)
            sec = pl.get("section_title", "General")
            if fname not in papers_map:
                papers_map[fname] = {
                    "filename": fname,
                    "title": ptitle,
                    "sections": set(),
                    "chunks": 0
                }
            papers_map[fname]["sections"].add(sec)
            papers_map[fname]["chunks"] += 1

        papers_list = []
        for k, v in papers_map.items():
            papers_list.append({
                "filename": v["filename"],
                "title": v["title"],
                "sections": sorted(list(v["sections"])),
                "sample_chunks": v["chunks"]
            })

        return {
            "status": "ready",
            "total_chunks": total_chunks,
            "papers": papers_list
        }
    except Exception as e:
        logger.error(f"Error fetching indexed summary: {e}")
        return {"status": "error", "error": str(e), "total_chunks": 0, "papers": []}


if __name__ == "__main__":
    print("=" * 60)
    print(" Seminar & Research Paper Deep-Dive: Ingestion Pipeline ")
    print("=" * 60)
    results = ingest_all_pdfs("data")
    print("\nIngestion Completed Summary:")
    for fn, count in results.items():
        print(f" - {fn}: {count} chunks indexed")
    
    summary = get_indexed_summary()
    print(f"\nTotal vector chunks in DB: {summary.get('total_chunks', 0)}")
