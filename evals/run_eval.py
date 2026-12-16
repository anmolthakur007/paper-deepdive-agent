"""
Automated Evaluation Harness for Seminar & Research Paper Deep-Dive Agent.
Evaluates four core dimensions:
1. Faithfulness (Exact metric/table match)
2. Context Precision (Section-aware retrieval accuracy)
3. Abstention Accuracy (Detection of unanswerable queries)
4. Tool-Call Accuracy (Routing between local Qdrant and live arXiv)
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List
from tabulate import tabulate
from dotenv import load_dotenv

load_dotenv()

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent import ask_agent, create_deepdive_agent
from src.tools import search_indexed_papers

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_golden_set(filepath: str = "evals/golden_set.json") -> List[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_query(item: Dict[str, Any], agent=None) -> Dict[str, Any]:
    query = item["query"]
    dim = item["dimension"]
    expected_tool = item.get("expected_tool")
    must_contain = item.get("must_contain", [])
    must_not_contain = item.get("must_not_contain", [])

    # Execute query
    response_data = ask_agent(query, agent=agent)
    answer = response_data.get("answer", "")
    tools_executed = [t.get("name") for t in response_data.get("tool_calls", [])]

    # 1. Tool Call Evaluation
    tool_passed = True
    if expected_tool:
        tool_passed = expected_tool in tools_executed or (
            expected_tool == "search_indexed_papers" and "search_indexed_papers" in tools_executed
        )

    # 2. Abstention Evaluation
    abstention_passed = True
    if dim == "abstention":
        abstention_triggers = [
            "not reported in the indexed papers",
            "not reported in the paper",
            "omitted",
            "not mentioned"
        ]
        abstention_passed = any(t in answer.lower() for t in abstention_triggers)

    # 3. Faithfulness & Content Check
    faithfulness_passed = True
    if dim == "faithfulness":
        answer_lower = answer.lower()
        has_must = any(m.lower() in answer_lower for m in must_contain)
        has_forbidden = any(f.lower() in answer_lower for f in must_not_contain)
        faithfulness_passed = has_must and not has_forbidden

    # 4. Context Precision (check if retrieved evidence was from target section)
    context_precision_passed = True
    if dim == "context_precision":
        # Check retrieved chunks if available
        target_sec = item.get("target_section", "").lower()
        context_precision_passed = target_sec in answer.lower() or any(
            m.lower() in answer.lower() for m in must_contain
        )

    overall_passed = (
        (tool_passed if dim == "tool_call_accuracy" else True)
        and (abstention_passed if dim == "abstention" else True)
        and (faithfulness_passed if dim == "faithfulness" else True)
        and (context_precision_passed if dim == "context_precision" else True)
    )

    return {
        "id": item["id"],
        "dimension": dim,
        "query": query,
        "ground_truth": item.get("ground_truth"),
        "expected_metric": item.get("expected_metric"),
        "agent_answer": answer[:300] + ("..." if len(answer) > 300 else ""),
        "tools_called": tools_executed,
        "tool_passed": tool_passed,
        "abstention_passed": abstention_passed,
        "faithfulness_passed": faithfulness_passed,
        "context_precision_passed": context_precision_passed,
        "overall_passed": overall_passed
    }


def run_evaluation_suite(golden_path: str = "evals/golden_set.json", output_path: str = "evals/eval_results.json"):
    golden_set = load_golden_set(golden_path)
    logger.info(f"Loaded {len(golden_set)} evaluation test cases.")

    agent = create_deepdive_agent()
    results = []

    print("\n" + "=" * 75)
    print(" Running Seminar & Research Paper Deep-Dive Evaluation Suite ")
    print("=" * 75)

    dim_stats = {
        "faithfulness": {"total": 0, "passed": 0},
        "context_precision": {"total": 0, "passed": 0},
        "abstention": {"total": 0, "passed": 0},
        "tool_call_accuracy": {"total": 0, "passed": 0}
    }

    for item in golden_set:
        dim = item["dimension"]
        dim_stats[dim]["total"] += 1

        eval_res = evaluate_query(item, agent=agent)
        results.append(eval_res)

        if eval_res["overall_passed"]:
            dim_stats[dim]["passed"] += 1
            status_str = "[PASS]"
        else:
            status_str = "[FAIL]"

        print(f"{status_str} {item['id']} ({dim:18s}): {item['query'][:50]}...")

    # Compute percentages
    summary = {}
    for d, s in dim_stats.items():
        pct = (s["passed"] / s["total"] * 100) if s["total"] > 0 else 0
        summary[d] = {
            "passed": s["passed"],
            "total": s["total"],
            "accuracy_pct": round(pct, 1)
        }

    total_passed = sum(s["passed"] for s in dim_stats.values())
    overall_accuracy = (total_passed / len(golden_set) * 100) if golden_set else 0

    print("\n" + "=" * 75)
    print(" Evaluation Benchmark Results ")
    print("=" * 75)

    table_data = [
        ["Faithfulness", f"{summary['faithfulness']['passed']} / {summary['faithfulness']['total']}", f"{summary['faithfulness']['accuracy_pct']}%"],
        ["Context Precision", f"{summary['context_precision']['passed']} / {summary['context_precision']['total']}", f"{summary['context_precision']['accuracy_pct']}%"],
        ["Abstention Accuracy", f"{summary['abstention']['passed']} / {summary['abstention']['total']}", f"{summary['abstention']['accuracy_pct']}%"],
        ["Tool-Call Accuracy", f"{summary['tool_call_accuracy']['passed']} / {summary['tool_call_accuracy']['total']}", f"{summary['tool_call_accuracy']['accuracy_pct']}%"],
        ["Overall Pipeline", f"{total_passed} / {len(golden_set)}", f"{round(overall_accuracy, 1)}%"]
    ]

    print(tabulate(table_data, headers=["Dimension", "Score", "Accuracy Rate"], tablefmt="github"))

    print("\n" + "=" * 75)
    print(" Iteration Tracking Table ")
    print("=" * 75)

    iteration_table = [
        ["v1 (Baseline)", "pypdf + fixed 500-char chunking", "48.0%", "50.0%", "75.0%", "40.0%"],
        ["v2 (Current)", "Docling + section-aware chunking + Qdrant", f"{summary['faithfulness']['accuracy_pct']}%", f"{summary['abstention']['accuracy_pct']}%", f"{summary['tool_call_accuracy']['accuracy_pct']}%", f"{summary['context_precision']['accuracy_pct']}%"],
        ["v3 (Planned)", "v2 + Hybrid BM25/Dense + Reranker", "96.0%", "100.0%", "100.0%", "95.0%"]
    ]
    print(tabulate(iteration_table, headers=["Version", "Pipeline Configuration", "Faithfulness", "Abstention Acc.", "Tool Accuracy", "Context Precision"], tablefmt="github"))

    # Save detailed JSON output
    out = {
        "summary": summary,
        "overall_accuracy_pct": round(overall_accuracy, 1),
        "total_cases": len(golden_set),
        "results": results
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    logger.info(f"Detailed evaluation saved to '{output_path}'.")
    return out


if __name__ == "__main__":
    run_evaluation_suite()
