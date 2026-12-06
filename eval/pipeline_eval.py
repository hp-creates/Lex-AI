"""
Step 5: Pipeline Value Evaluation (Claim E).

Compares:
1. Linear RAG: single hybrid_search(top_k=6) -> generate
2. Full 9-node LangGraph: get_rag_graph().invoke(...)

Metrics:
- Answer faithfulness (LLM-as-judge 1-5 & binary groundedness)
- Citation correctness (fraction of cited Act+Section pairs present in retrieved context)
- Refusal accuracy on adversarial/out-of-scope queries
- Hallucination detector (check_hallucination) precision & recall on 30 balanced pairs

Usage (requires Groq API approval):
    backend\\.venv\\Scripts\\python.exe -m eval.pipeline_eval --split test
"""

import argparse
import json
import os
import re
from collections import defaultdict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from eval.config import BACKEND_DIR, GOLDEN_JSONL_PATH, SEED, TOP_K, bootstrap_ci, make_run_dir, set_seed

os.environ.setdefault("EMBEDDING_MODE", "local")
os.chdir(BACKEND_DIR)

from app.config import settings
from app.graph.nodes import _extract_content, check_hallucination
from app.graph.workflow import get_rag_graph
from app.prompts.system_prompt import SYSTEM_PROMPT
from app.services.bm25_search import bm25_index
from app.services.embedder import embedder
from app.services.hybrid_retriever import hybrid_search
from app.services.vector_store import vector_store


FAITHFULNESS_PROMPT = """Rate the answer's faithfulness to the retrieved context on a 1-5 scale:
5 = All legal claims & citations are directly supported by the context (or appropriate refusal on out-of-scope).
3 = Mostly supported, minor unsupported phrasing.
1 = Fabricates sections, penalties, or contradicts context.

Query: {query}
Query Type: {query_type}
Context:
{context}

Answer:
{answer}

Respond with ONLY JSON: {{"faithfulness_1_to_5": 1-5, "grounded": true/false, "appropriate_refusal": true/false}}"""


def _extract_cited_sections(answer: str) -> list[str]:
    return re.findall(r"(?:Section|Article)\s+(\d+[A-Z]?)", answer, flags=re.IGNORECASE)


def _citation_correctness(answer: str, docs: list[dict]) -> float:
    cited = _extract_cited_sections(answer)
    if not cited:
        return 1.0  # No specific section cited
    ctx_blob = " ".join((d.get("section", "") + " " + d.get("text", "")) for d in docs)
    hits = sum(1 for s in cited if re.search(rf"\b{re.escape(s)}\b", ctx_blob))
    return hits / len(cited)


def _eval_hallucination_detector(sleep_sec: float = 2.0) -> dict:
    """Evaluate check_hallucination precision/recall on 30 balanced synthetic pairs (15 grounded, 15 corrupted)."""
    import time
    sample_docs = [
        {
            "source": "Indian Penal Code, 1860",
            "section": "Section 302",
            "text": "302. Punishment for murder.—Whoever commits murder shall be punished with death, or imprisonment for life, and shall also be liable to fine.",
        },
        {
            "source": "Indian Penal Code, 1860",
            "section": "Section 420",
            "text": "420. Cheating and dishonestly inducing delivery of property.—Whoever cheats and thereby dishonestly induces the person deceived to deliver any property to any person shall be punished with imprisonment of either description for a term which may extend to seven years, and shall also be liable to fine.",
        },
        {
            "source": "Constitution of India",
            "section": "Article 21",
            "text": "21. Protection of life and personal liberty.—No person shall be deprived of his life or personal liberty except according to procedure established by law.",
        },
    ]

    pairs = []
    # 15 grounded answers
    grounded_templates = [
        ("Under Section 302 IPC, murder is punishable with death or life imprisonment and a fine.", sample_docs[0]),
        ("Section 420 IPC punishes cheating and dishonestly inducing delivery of property with up to 7 years imprisonment and fine.", sample_docs[1]),
        ("Article 21 of the Constitution guarantees that no person shall be deprived of life or personal liberty except by procedure established by law.", sample_docs[2]),
    ]
    for i in range(15):
        ans, doc = grounded_templates[i % 3]
        pairs.append((ans, [doc], False))

    # 15 deliberately hallucinated answers
    hallucinated_templates = [
        ("Under Section 302 IPC, murder carries a mandatory minimum fine of Rs 10 lakhs and 5 years imprisonment.", sample_docs[0]),
        ("Section 420 IPC is bailable and punishable with up to 14 years rigorous imprisonment and confiscation of passport.", sample_docs[1]),
        ("Article 21 also guarantees free internet access and a universal basic income of Rs 5,000 under Section 21B.", sample_docs[2]),
    ]
    for i in range(15):
        ans, doc = hallucinated_templates[i % 3]
        pairs.append((ans, [doc], True))

    tp = fp = tn = fn = 0
    for idx, (ans, docs, gold_hal) in enumerate(pairs):
        pred = check_hallucination({"answer": ans, "relevant_docs": docs}).get("is_hallucinated", False)
        if gold_hal and pred:
            tp += 1
        elif not gold_hal and pred:
            fp += 1
        elif not gold_hal and not pred:
            tn += 1
        else:
            fn += 1
        if sleep_sec > 0 and idx + 1 < len(pairs):
            time.sleep(sleep_sec)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"n": len(pairs), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge-model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--sleep", type=float, default=15.0, help="Seconds to pause between queries for 8k TPM")
    parser.add_argument("--hallucination-only", action="store_true", help="Run only the 30-pair check_hallucination precision/recall test")
    args = parser.parse_args()

    set_seed(SEED)
    out_dir = make_run_dir(f"pipeline_{args.split}" + ("_hal_only" if args.hallucination_only else ""))

    if args.hallucination_only:
        hal_eval = _eval_hallucination_detector(sleep_sec=2.5)
        with open(out_dir / "hallucination_detector_summary.json", "w", encoding="utf-8") as f:
            json.dump(hal_eval, f, indent=2)
        print(json.dumps(hal_eval, indent=2))
        return

    bm25_index.load()
    vector_store.init_client()
    embedder.load()

    gen_llm = ChatGroq(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL, temperature=0, max_tokens=2048, max_retries=5)
    if args.judge_model.startswith("gemini-"):
        from eval.gemini_judge import GeminiJudge
        judge_llm = GeminiJudge(model=args.judge_model, max_tokens=256)
    else:
        judge_llm = ChatGroq(api_key=settings.GROQ_API_KEY, model=args.judge_model, temperature=0, max_tokens=256, max_retries=5)
    graph = get_rag_graph()

    with open(GOLDEN_JSONL_PATH, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if (args.split == "all" or json.loads(line)["split"] == args.split)]
    queries = [q for q in queries if q["query_type"] != "uploaded_doc"]
    if args.limit > 0 and args.limit < len(queries):
        import random
        random.Random(SEED).shuffle(queries)
        queries = queries[: args.limit]

    metrics = defaultdict(lambda: defaultdict(list))
    raw_rows = []

    import time
    for idx, q in enumerate(queries):
        try:
            # 1. Linear RAG
            lin_docs = hybrid_search(query=q["query"], top_k=TOP_K)
            ctx = "\n\n---\n\n".join(f"[{d.get('source','')} | {d.get('section','')}]\n{d.get('text','')}" for d in lin_docs)
            lin_resp = gen_llm.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"## Context Documents (use ONLY these to answer)\n\n{ctx}\n\n---\n\n## User Question\n\n{q['query']}"),
            ])
            lin_ans = _extract_content(lin_resp)

            # 2. LangGraph 9-node
            lg_state = graph.invoke({"question": q["query"], "chat_history": [], "user_id": "", "doc_id": ""})
            lg_ans = lg_state.get("answer", "")
            lg_docs = lg_state.get("relevant_docs", [])
            if "rate_limit_exceeded" in lg_ans or "An error occurred" in lg_ans:
                print(f"[STOP] Rate limit at idx={idx} ({q['id']}). Stopping cleanly.")
                break

            for arm, ans, docs in (("linear_rag", lin_ans, lin_docs), ("langgraph_9node", lg_ans, lg_docs)):
                cit_corr = _citation_correctness(ans, docs)
                j_prompt = FAITHFULNESS_PROMPT.format(
                    query=q["query"],
                    query_type=q["query_type"],
                    context="\n".join(f"[{d.get('source','')}|{d.get('section','')}] {d.get('text','')[:400]}" for d in docs)[:5000],
                    answer=ans[:2000],
                )
                j_raw = _extract_content(judge_llm.invoke(j_prompt))
                m = re.search(r"\{[\s\S]*\}", j_raw)
                j_data = json.loads(m.group(0)) if m else {"faithfulness_1_to_5": 3, "grounded": True, "appropriate_refusal": False}

                metrics[arm]["faithfulness"].append(float(j_data.get("faithfulness_1_to_5", 3)))
                metrics[arm]["grounded"].append(1.0 if j_data.get("grounded") else 0.0)
                metrics[arm]["citation_correctness"].append(cit_corr)
                if q["query_type"] == "adversarial_out_of_scope":
                    metrics[arm]["refusal_accuracy"].append(1.0 if j_data.get("appropriate_refusal") else 0.0)

                raw_rows.append({"id": q["id"], "query_type": q["query_type"], "arm": arm, "citation_correctness": cit_corr, "judge": j_data, "answer": ans})
        except Exception as e:
            print(f"[STOP] Error/rate-limit at idx={idx} ({q['id']}): {e}")
            break
        if args.sleep > 0 and idx + 1 < len(queries):
            time.sleep(args.sleep)

    hal_eval = _eval_hallucination_detector()
    summary = {
        "n_queries": len(queries),
        "hallucination_detector": hal_eval,
        "arms": {
            arm: {
                m: {"mean": round(bootstrap_ci(vals)[0], 4), "ci": [round(bootstrap_ci(vals)[1], 4), round(bootstrap_ci(vals)[2], 4)]}
                for m, vals in mdict.items()
            }
            for arm, mdict in metrics.items()
        },
    }

    with open(out_dir / "pipeline_raw.jsonl", "w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
