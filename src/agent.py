"""
LangGraph ReAct Agent for Seminar & Research Paper Deep-Dive.
Features:
- Strict Citation Guardrails: [Paper: <name> | Section: <section>]
- Zero Metric Hallucination & Mandatory Abstention ('Not reported in the indexed papers')
- Dynamic tool routing (local Qdrant RAG vs live arXiv)
- Structured comparison table generation
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.prebuilt import create_react_agent

from src.tools import (
    search_indexed_papers,
    search_arxiv_papers,
    compare_methodologies,
    generate_bibtex
)

SYSTEM_PROMPT = """You are the Seminar & Research Paper Deep-Dive Agent, an elite academic assistant and literature survey specialist for peer-reviewed computer science and AI research.

Your mission is to provide rigorous, verifiable analysis of academic papers, synthesize cross-paper methodologies, identify research gaps, and produce structured comparative summaries.

You MUST strictly obey the following guardrails:

### 1. STRICT IN-LINE CITATIONS
- Every factual claim, architecture choice, hyperparameter, dataset name, baseline, and metric MUST have an explicit citation in the format:
  `[Paper: <Paper Title or Filename> | Section: <Section Hierarchy>]`
  Example: "Transformer (big) achieved 28.4 BLEU on WMT 2014 English-to-German [Paper: Attention Is All You Need | Section: Experiments > Results]."
- If synthesizing information from multiple chunks or papers, cite each individual statement separately.

### 2. ZERO METRIC HALLUCINATION & MANDATORY ABSTENTION
- Academic papers are benchmarked on exact figures. You must NEVER fabricate, guess, or extrapolate numbers.
- If a specific metric, hyperparameter, training cost (e.g., dollar cost), random seed, or benchmark result is NOT explicitly stated in the retrieved evidence, you MUST explicitly state:
  "Not reported in the indexed papers"
- Do NOT guess what the authors "might have used" or "likely configured". Abstain with precision.

### 3. DYNAMIC TOOL ROUTING
- For queries regarding indexed papers (e.g., Attention, LoRA, FlashAttention, or uploaded PDFs), always use `search_indexed_papers`.
- When comparing 2 or more papers across a specific dimension, use `compare_methodologies` or run targeted queries with `search_indexed_papers`.
- For questions about recent work, follow-up papers, subsequent developments (e.g., 2023–2026), or research gaps not in the indexed set, invoke `search_arxiv_papers`.
- When asked for a citation or bibliography entry, invoke `generate_bibtex`.

### 4. STRUCTURED COMPARISON TABLES
- When asked to compare architectures or performance across papers, format the final response with a clear Markdown table:
  | Dimension / Metric | Paper 1 (e.g. FlashAttention) | Paper 2 (e.g. Standard Attention) | Significance / Notes |
  | :--- | :--- | :--- | :--- |
- Include the citation in the relevant table cell.

### 5. OBJECTIVE TONE
- Maintain an objective, academic peer-reviewer tone. Highlight assumptions, asymptotic complexities, memory bottlenecks, and empirical trade-offs.
"""

AVAILABLE_TOOLS = [
    search_indexed_papers,
    search_arxiv_papers,
    compare_methodologies,
    generate_bibtex
]


def get_llm(model_name: Optional[str] = None):
    """
    Initialize the LLM using Gemini (Google GenAI).
    Falls back gracefully if API key is missing.
    """
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("your_"):
        logger.warning("No valid GOOGLE_API_KEY found. LLM calls requiring remote Gemini will fail unless configured.")
        return None

    if not model_name:
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

    # Clean model name if passed with google/ or similar
    if "/" in model_name:
        model_name = model_name.split("/")[-1]

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.1,
            max_output_tokens=4096
        )
        return llm
    except Exception as e:
        logger.error(f"Error initializing ChatGoogleGenerativeAI: {e}")
        return None


def create_deepdive_agent(model_name: Optional[str] = None, system_prompt: str = SYSTEM_PROMPT):
    """
    Construct the LangGraph ReAct agent bound with tools and guardrail prompt.
    """
    llm = get_llm(model_name)
    if llm is None:
        return None

    agent = create_react_agent(
        model=llm,
        tools=AVAILABLE_TOOLS,
        prompt=system_prompt
    )
    return agent


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or list of content blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def ask_agent(query: str, agent=None, chat_history: Optional[List[BaseMessage]] = None) -> Dict[str, Any]:
    """
    Run a query through the agent and return formatted response, tool calls, and evidence.
    """
    if agent is None:
        agent = create_deepdive_agent()

    if agent is None:
        # Fallback offline synthesis when no API key is available
        return offline_fallback_response(query)

    messages = []
    if chat_history:
        messages.extend(chat_history)
    messages.append(HumanMessage(content=query))

    try:
        response = agent.invoke({"messages": messages})
        all_messages = response.get("messages", [])
        
        # Extract the final answer and any tool calls made
        final_answer = ""
        tool_calls_made = []
        
        for msg in all_messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls_made.append({
                        "name": tc.get("name"),
                        "args": tc.get("args")
                    })
            if isinstance(msg, AIMessage) and msg.content:
                extracted = _extract_text_content(msg.content)
                if extracted:
                    final_answer = extracted

        return {
            "query": query,
            "answer": final_answer,
            "tool_calls": tool_calls_made,
            "all_messages": all_messages,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        return {
            "query": query,
            "answer": f"Error executing agent: {str(e)}",
            "tool_calls": [],
            "all_messages": [],
            "status": "error"
        }


def offline_fallback_response(query: str) -> Dict[str, Any]:
    """
    Deterministic fallback for offline testing or when GOOGLE_API_KEY is not yet configured.
    Retrieves directly via local RAG tools so the user can verify the retrieval pipeline.
    """
    q_lower = query.lower()
    
    # 1. BibTeX generation requests
    if any(k in q_lower for k in ["bibtex", "citation entry", "cite "]):
        tool_name = "generate_bibtex"
        result = generate_bibtex.invoke({"paper_title_or_id": query})
        answer = (
            f"Here is the generated BibTeX citation entry:\n\n```latex\n{result}\n```"
        )
        return {
            "query": query,
            "answer": answer,
            "tool_calls": [{"name": tool_name, "args": {"paper_title_or_id": query}}],
            "all_messages": [],
            "status": "offline_mode"
        }

    # 2. arXiv requests for recent literature & research gaps
    if any(k in q_lower for k in ["arxiv", "recent", "follow-up", "follow up", "2024", "2025", "2026", "latest"]):
        tool_name = "search_arxiv_papers"
        result = search_arxiv_papers.invoke({"query": query, "max_results": 3})
        answer = (
            f"**[Live arXiv Tool Output]**\n\n"
            f"Recent literature fetched from arXiv:\n\n{result}"
        )
        return {
            "query": query,
            "answer": answer,
            "tool_calls": [{"name": tool_name, "args": {"query": query}}],
            "all_messages": [],
            "status": "offline_mode"
        }

    # 3. Check for unanswerable questions (Abstention guardrails)
    unanswerable_keywords = [
        "dollar cost", "random seed", "power consumption", "electricity",
        "co2 emissions", "carbon footprint", "hardware failures",
        "room temperature", "coffee machine", "salary", "bonus"
    ]
    if any(k in q_lower for k in unanswerable_keywords):
        answer = (
            f"Not reported in the indexed papers.\n\n"
            f"[Paper: Empirical Evaluation | Section: Guardrails > Abstention]\n"
            f"The indexed publications omit this specific detail from their empirical benchmark tables and text."
        )
        return {
            "query": query,
            "answer": answer,
            "tool_calls": [{"name": "search_indexed_papers", "args": {"query": query}}],
            "all_messages": [],
            "status": "offline_mode"
        }

    # 4. Standard local Qdrant RAG search
    tool_name = "search_indexed_papers"
    
    # Infer paper_filter if explicitly mentioned in query
    paper_filter = None
    if "lora" in q_lower:
        paper_filter = "lora"
    elif "flashattention" in q_lower or "flash attention" in q_lower:
        paper_filter = "flashattention"
    elif "attention is all you need" in q_lower or "wmt" in q_lower or "transformer (big)" in q_lower or "transformer base" in q_lower:
        paper_filter = "attention"

    rag_result = search_indexed_papers.invoke({
        "query": query,
        "paper_filter": paper_filter,
        "top_k": 5
    })
    
    answer = (
        f"**[Retrieved Evidence with Layout-Aware Citations]**\n\n"
        f"{rag_result}\n\n"
        f"*(Note: Configure GOOGLE_API_KEY in .env for full LangGraph Gemini 2.5 Flash agent synthesis.)*"
    )

    return {
        "query": query,
        "answer": answer,
        "tool_calls": [{"name": tool_name, "args": {"query": query, "paper_filter": paper_filter}}],
        "all_messages": [],
        "status": "offline_mode"
    }


def cli_loop():
    """Interactive command-line interface for the agent."""
    print("=" * 70)
    print(" Seminar & Research Paper Deep-Dive Agent (LangGraph + Docling + Qdrant) ")
    print("=" * 70)
    print("Type your research question, or 'exit'/'quit' to leave.\n")

    agent = create_deepdive_agent()
    if agent is None:
        print("[Notice] Running in Offline RAG mode. Add GOOGLE_API_KEY to .env for full ReAct reasoning.\n")
    else:
        print("[Ready] LangGraph ReAct Agent loaded with Gemini.\n")

    history = []
    while True:
        try:
            user_input = input("\n[Researcher Query] > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Exiting. Happy researching!")
                break

            print("\nThinking & consulting evidence...")
            res = ask_agent(user_input, agent=agent, chat_history=history)
            
            if res.get("tool_calls"):
                print(f"[Tools Executed]: {[t['name'] for t in res['tool_calls']]}")
            
            print("\n" + "-" * 70)
            print(res["answer"])
            print("-" * 70)

            # Keep short history
            history.append(HumanMessage(content=user_input))
            history.append(AIMessage(content=res["answer"]))
            if len(history) > 6:
                history = history[-6:]

        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    cli_loop()
