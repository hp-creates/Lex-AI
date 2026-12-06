"""
Step 4: Latency Evaluation (Claim C).

Compares:
1. Old config (reconstructed from git commit 02b8ba7): sequential grade_docs +
   check_hallucination regeneration retry loop (up to 3 generation attempts).
2. Current config (HEAD): parallel ThreadPoolExecutor grade_docs + no regeneration loop.

Separates cold (first query) vs warm (subsequent N >= 50 queries) runs and records
per-node wall-clock latency + p50 / p90 / p95 / mean.

Usage (requires Groq API approval):
    backend\\.venv\\Scripts\\python.exe -m eval.latency_eval --split test --n 55
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
from langgraph.graph import END, StateGraph

from eval.config import BACKEND_DIR, GOLDEN_JSONL_PATH, SEED, make_run_dir, set_seed

os.environ.setdefault("EMBEDDING_MODE", "local")
os.chdir(BACKEND_DIR)

from app.graph.edges import (
    route_after_grading,
    route_after_input,
    route_after_web_search,
)
from app.graph.nodes import (
    _extract_verdict,
    _get_llm,
    check_hallucination,
    contextualize_query,
    format_response,
    generate,
    grade_docs,
    reject,
    retrieve,
    rewrite_query,
    route_input,
    web_search,
)
from app.graph.state import RAGState
from app.prompts.system_prompt import GRADING_PROMPT
from app.services.bm25_search import bm25_index
from app.services.embedder import embedder
from app.services.vector_store import vector_store


def _timed(node_name: str, fn, timings_sink: dict):
    def wrapper(state: RAGState) -> dict:
        t0 = time.perf_counter()
        out = fn(state)
        dt = time.perf_counter() - t0
        timings_sink[node_name] = timings_sink.get(node_name, 0.0) + dt
        return out
    return wrapper


def _grade_docs_sequential(state: RAGState) -> dict:
    """Reconstructed from 02b8ba7: sequential grading without ThreadPoolExecutor."""
    llm = _get_llm()
    question = state["question"]
    docs = state.get("retrieved_docs", [])
    relevant = []
    for doc in docs:
        doc_text = doc.get("text", "")[:600]
        prompt = GRADING_PROMPT.format(question=question, document=doc_text)
        try:
            resp = llm.invoke(prompt)
            if _extract_verdict(resp, "yes"):
                relevant.append(doc)
        except Exception:
            relevant.append(doc)
    return {"relevant_docs": relevant}


def _route_after_hallucination_old(state: RAGState) -> str:
    """Reconstructed from 02b8ba7: retry generation up to 3 attempts if hallucinated."""
    if not state.get("is_hallucinated", False):
        return "format_response"
    if state.get("generation_attempts", 0) < 3:
        return "generate"
    return "format_response"


def _build_timed_graph(mode: str, timings_sink: dict):
    graph = StateGraph(RAGState)
    graph.add_node("route_input", _timed("route_input", route_input, timings_sink))
    graph.add_node("contextualize_query", _timed("contextualize_query", contextualize_query, timings_sink))
    graph.add_node("retrieve", _timed("retrieve", retrieve, timings_sink))
    grade_fn = _grade_docs_sequential if mode == "old_sequential_retry" else grade_docs
    graph.add_node("grade_docs", _timed("grade_docs", grade_fn, timings_sink))
    graph.add_node("rewrite_query", _timed("rewrite_query", rewrite_query, timings_sink))
    graph.add_node("generate", _timed("generate", generate, timings_sink))
    graph.add_node("check_hallucination", _timed("check_hallucination", check_hallucination, timings_sink))
    graph.add_node("format_response", _timed("format_response", format_response, timings_sink))
    graph.add_node("reject", _timed("reject", reject, timings_sink))
    graph.add_node("web_search", _timed("web_search", web_search, timings_sink))

    graph.set_entry_point("route_input")
    graph.add_conditional_edges("route_input", route_after_input, {"reject": "reject", "contextualize_query": "contextualize_query"})
    graph.add_edge("contextualize_query", "retrieve")
    graph.add_edge("retrieve", "grade_docs")
    graph.add_conditional_edges("grade_docs", route_after_grading, {"generate": "generate", "rewrite_query": "rewrite_query", "web_search": "web_search"})
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges("web_search", route_after_web_search, {"generate": "generate", "format_response": "format_response"})
    graph.add_edge("generate", "check_hallucination")

    if mode == "old_sequential_retry":
        graph.add_conditional_edges("check_hallucination", _route_after_hallucination_old, {"format_response": "format_response", "generate": "generate"})
    else:
        graph.add_edge("check_hallucination", "format_response")

    graph.add_edge("format_response", END)
    graph.add_edge("reject", END)
    return graph.compile()


def _quantiles(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": len(vals),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--n", type=int, default=50, help="Number of queries per config (first is cold)")
    parser.add_argument("--mode", choices=["both", "old_sequential_retry", "current_parallel_no_retry"], default="both")
    parser.add_argument("--sleep", type=float, default=25.0, help="Seconds to pause BETWEEN queries (outside timer) to respect 8k TPM")
    args = parser.parse_args()

    set_seed(SEED)
    out_dir = make_run_dir(f"latency_{args.split}_{args.mode}")

    bm25_index.load()
    vector_store.init_client()
    embedder.load()

    with open(GOLDEN_JSONL_PATH, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if (args.split == "all" or json.loads(line)["split"] == args.split)]
    queries = [q for q in queries if q["query_type"] != "uploaded_doc"]
    import random
    random.Random(SEED).shuffle(queries)
    queries = queries[: args.n]

    modes = ["old_sequential_retry", "current_parallel_no_retry"] if args.mode == "both" else [args.mode]
    raw_rows = []
    summary = {"n_queries": len(queries), "configs": {}}

    for mode in modes:
        cold_total = None
        warm_totals = []
        node_latencies = defaultdict(list)

        for idx, q in enumerate(queries):
            timings: dict[str, float] = {}
            graph = _build_timed_graph(mode, timings)
            t0 = time.perf_counter()
            res = graph.invoke({"question": q["query"], "chat_history": [], "user_id": "", "doc_id": ""})
            total_dt = time.perf_counter() - t0
            is_cold = idx == 0
            ans = res.get("answer", "")
            had_error = "An error occurred" in ans or "rate_limit_exceeded" in ans

            if had_error:
                print(f"[STOP] Rate limit or generation error at idx={idx} ({q['id']}). Stopping {mode} cleanly.")
                break

            if is_cold:
                cold_total = round(total_dt, 3)
            else:
                warm_totals.append(total_dt)
                for node, dt in timings.items():
                    node_latencies[node].append(dt)

            raw_rows.append({
                "mode": mode,
                "idx": idx,
                "is_cold": is_cold,
                "id": q["id"],
                "query_type": q["query_type"],
                "total_sec": round(total_dt, 3),
                "node_sec": {k: round(v, 3) for k, v in timings.items()},
                "response_type": res.get("response_type", ""),
                "generation_attempts": res.get("generation_attempts", 0),
                "had_error": had_error,
            })

            if args.sleep > 0 and idx + 1 < len(queries):
                time.sleep(args.sleep)

        summary["configs"][mode] = {
            "cold_sec": cold_total,
            "warm_total": _quantiles(warm_totals),
            "warm_per_node": {node: _quantiles(vals) for node, vals in sorted(node_latencies.items())},
        }

    with open(out_dir / "latency_raw.jsonl", "w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "latency_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
