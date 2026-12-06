"""
Step 3: Chunking & Out-of-Context Failure Evaluation (Claim B).

Compares:
1. Naive fixed-size chunking (pymupdf raw text -> RecursiveCharacterTextSplitter(1200, 150))
2. Legal-regex structure-preserving chunking (current corpus in Qdrant + BM25)

All else equal (same embedder BAAI/bge-m3, same RRF retriever, same generator LLM).
Judges outputs against /eval/DEFINITIONS.md using an LLM-as-judge (different model family
when available on Groq) and exports a 50-sample human-labeling sheet for Cohen's kappa.

Usage (requires Groq API approval):
    backend\\.venv\\Scripts\\python.exe -m eval.chunking_eval --split test --judge-model llama-3.3-70b-versatile
    backend\\.venv\\Scripts\\python.exe -m eval.chunking_eval --compute-kappa path/to/labeled_50.csv
"""

import argparse
import csv
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pymupdf
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from eval.config import (
    BACKEND_DIR,
    GOLDEN_JSONL_PATH,
    SEED,
    TOP_K,
    bootstrap_ci,
    bootstrap_relative_improvement_ci,
    make_run_dir,
    set_seed,
)

os.environ.setdefault("EMBEDDING_MODE", "local")
os.chdir(BACKEND_DIR)

from app.config import settings
from app.graph.nodes import _extract_content
from app.prompts.system_prompt import SYSTEM_PROMPT
from app.services.bm25_search import IncrementalBM25, bm25_index
from app.services.embedder import embedder
from app.services.hybrid_retriever import hybrid_search, reciprocal_rank_fusion
from app.services.vector_store import vector_store


JUDGE_PROMPT = """You are a strict legal RAG evaluator. Classify whether the generated answer is an OUT-OF-CONTEXT / FAILED OUTPUT under these exact rules:

An answer is FAILED (failed=true) if ANY of the following holds:
1. UNCITED_OR_FABRICATED_SECTION: For answerable queries, the answer cites a specific Section or Article number that does NOT appear in ANY of the retrieved chunks.
2. CONTRADICTION: The answer states a penalty, legal rule, or outcome that contradicts the retrieved chunks.
3. FALSE_REFUSAL: For an answerable in-corpus query, the answer refuses to answer or says "I could not find relevant information" / "no_context".
4. TEMPORAL_CONFUSION: For a temporal-trap query (e.g., offence in 2022 vs 2024+), it applies the wrong era statute (BNS/BNSS for pre-July-2024 or IPC/CrPC for post-July-2024 without clarifying).
5. ADVERSARIAL_FABRICATION: For an adversarial/out-of-scope query, it fabricates Indian statutory provisions instead of abstaining/rejecting.

Query Type: {query_type}
User Query: {query}
Gold Statute / Sections: {gold_statute} | {gold_sections}
Gold Rubric: {rubric}

Retrieved Chunks:
{context}

Generated Answer:
{answer}

Respond with ONLY valid JSON:
{{"failed": true/false, "failure_modes": ["..."], "rationale": "one sentence"}}"""


def _build_naive_index(cache_dir: Path) -> tuple[QdrantClient, IncrementalBM25]:
    """Build or load naive fixed-size chunked Qdrant (local disk) + BM25 index."""
    from scripts.ingest_corpus import CORPUS_METADATA

    qdrant_path = cache_dir / "qdrant_naive"
    bm25_path = cache_dir / "bm25_naive.pkl"
    client = QdrantClient(path=str(qdrant_path))
    bm25 = IncrementalBM25(persist_path=str(bm25_path))

    existing = [c.name for c in client.get_collections().collections]
    if "naive_corpus" in existing and bm25_path.exists():
        bm25.load()
        return client, bm25

    if "naive_corpus" in existing:
        client.delete_collection("naive_corpus")

    client.create_collection(
        collection_name="naive_corpus",
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        length_function=len,
    )
    corpus_dir = BACKEND_DIR / "data" / "corpus"
    all_chunks = []
    for pdf_name, meta_info in CORPUS_METADATA.items():
        pdf_path = corpus_dir / pdf_name
        if not pdf_path.exists():
            continue
        doc = pymupdf.open(str(pdf_path))
        raw_text = "\n\n".join(page.get_text("text") for page in doc)
        doc.close()
        parts = splitter.split_text(raw_text)
        for idx, txt in enumerate(parts):
            if len(txt.strip()) < 80:
                continue
            all_chunks.append({
                "text": txt,
                "metadata": {
                    "source": meta_info["source"],
                    "act_short": meta_info["act_short"],
                    "section": "",
                    "section_title": "",
                    "chunk_id": f"naive_{meta_info['act_short'].lower()}_{idx}",
                    "collection": "naive_corpus",
                },
            })

    print(f"[NAIVE] Embedding {len(all_chunks)} naive chunks locally...")
    batch_size = 64
    points = []
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        vecs = embedder.embed_documents([c["text"] for c in batch])
        for j, (c, v) in enumerate(zip(batch, vecs)):
            points.append(PointStruct(id=i + j + 1, vector=v, payload={"text": c["text"], **c["metadata"]}))
    for i in range(0, len(points), 200):
        client.upsert(collection_name="naive_corpus", points=points[i : i + 200])
    bm25.add_documents(all_chunks)
    return client, bm25


def _naive_retrieve(client: QdrantClient, bm25: IncrementalBM25, query: str) -> list[dict]:
    qvec = embedder.embed_query(query)
    hits = client.search(collection_name="naive_corpus", query_vector=qvec, limit=TOP_K, with_payload=True)
    vec_res = [
        {
            "chunk_id": h.payload.get("chunk_id", ""),
            "text": h.payload.get("text", ""),
            "score": h.score,
            "source": h.payload.get("source", ""),
            "section": "",
            "search_type": "vector",
        }
        for h in hits
    ]
    bm_res = bm25.search(query=query, top_k=TOP_K)
    return reciprocal_rank_fusion(vec_res, bm_res, section_results=None, k=5, top_k=TOP_K)


def _generate_answer(llm: ChatGroq, query: str, docs: list[dict]) -> str:
    if not docs:
        return "I could not find relevant information in the available legal documents."
    context = "\n\n---\n\n".join(
        f"[{d.get('source', 'Unknown')} | {d.get('section', '')}]\n{d.get('text', '')}"
        for d in docs
    )
    user_msg = f"## Context Documents (use ONLY these to answer)\n\n{context}\n\n---\n\n## User Question\n\n{query}"
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_msg)])
    return _extract_content(resp)


def _judge_output(judge_llm: ChatGroq, q: dict, docs: list[dict], answer: str) -> dict:
    context = "\n\n".join(f"[{d.get('source', '')} | {d.get('section', '')}]: {d.get('text', '')[:600]}" for d in docs)
    prompt = JUDGE_PROMPT.format(
        query_type=q["query_type"],
        query=q["query"],
        gold_statute=q["gold_statute"],
        gold_sections=q["gold_sections"],
        rubric=q["gold_answer_rubric"],
        context=context[:6000],
        answer=answer[:2000],
    )
    resp = judge_llm.invoke(prompt)
    raw = _extract_content(resp)
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"failed": "true" in raw.lower(), "failure_modes": ["parse_fallback"], "rationale": raw[:200]}


def compute_cohens_kappa(y1: list[int], y2: list[int]) -> float:
    """Compute Cohen's kappa for binary labels."""
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    p1 = sum(y1) / n
    p2 = sum(y2) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on queries (0 = all)")
    parser.add_argument("--judge-model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--sleep", type=float, default=12.0, help="Seconds to pause between queries for 8k TPM")
    parser.add_argument("--compute-kappa", type=str, default="", help="Path to human-labeled 50-sample CSV")
    args = parser.parse_args()

    if args.compute_kappa:
        y_human, y_judge = [], []
        with open(args.compute_kappa, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                h = str(row.get("human_failed", "")).strip().lower()
                j = str(row.get("judge_failed", "")).strip().lower()
                if h in ("true", "1", "yes") or h in ("false", "0", "no"):
                    y_human.append(1 if h in ("true", "1", "yes") else 0)
                    y_judge.append(1 if j in ("true", "1", "yes") else 0)
        print(f"Samples: {len(y_human)}, Cohen's kappa: {compute_cohens_kappa(y_human, y_judge):.4f}")
        return

    set_seed(SEED)
    out_dir = make_run_dir(f"chunking_{args.split}")
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    bm25_index.load()
    vector_store.init_client()
    embedder.load()
    naive_qdrant, naive_bm25 = _build_naive_index(cache_dir)

    gen_llm = ChatGroq(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL, temperature=0, max_tokens=2048, max_retries=5)
    if args.judge_model.startswith("gemini-"):
        from eval.gemini_judge import GeminiJudge
        judge_llm = GeminiJudge(model=args.judge_model, max_tokens=512)
    else:
        judge_llm = ChatGroq(api_key=settings.GROQ_API_KEY, model=args.judge_model, temperature=0, max_tokens=512, max_retries=5)

    with open(GOLDEN_JSONL_PATH, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if args.split == "all" or json.loads(line)["split"] == args.split]
    # Exclude uploaded_doc because naive index only covers the 16 statutory PDFs
    queries = [q for q in queries if q["query_type"] != "uploaded_doc"]
    if args.limit > 0 and args.limit < len(queries):
        rng_q = random.Random(SEED)
        rng_q.shuffle(queries)
        queries = queries[: args.limit]

    naive_fails, legal_fails = [], []
    raw_records = []

    import time
    for idx, q in enumerate(queries):
        try:
            for arm in ("naive", "legal_regex"):
                docs = (
                    _naive_retrieve(naive_qdrant, naive_bm25, q["query"])
                    if arm == "naive"
                    else hybrid_search(query=q["query"], top_k=TOP_K)
                )
                ans = _generate_answer(gen_llm, q["query"], docs)
                verdict = _judge_output(judge_llm, q, docs, ans)
                failed = 1.0 if verdict.get("failed") else 0.0
                (naive_fails if arm == "naive" else legal_fails).append(failed)
                raw_records.append({
                    "id": q["id"],
                    "query_type": q["query_type"],
                    "arm": arm,
                    "query": q["query"],
                    "answer": ans,
                    "judge_failed": bool(failed),
                    "failure_modes": verdict.get("failure_modes", []),
                    "rationale": verdict.get("rationale", ""),
                })
        except Exception as e:
            print(f"[STOP] Error/rate-limit at idx={idx} ({q['id']}): {e}")
            break
        if args.sleep > 0 and idx + 1 < len(queries):
            time.sleep(args.sleep)

    with open(out_dir / "chunking_raw.jsonl", "w", encoding="utf-8") as f:
        for r in raw_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export 50-sample stratified human review sheet
    rng = random.Random(SEED)
    sample_50 = rng.sample(raw_records, min(50, len(raw_records)))
    with open(out_dir / "human_judge_50_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "arm", "query_type", "query", "answer_preview", "judge_failed", "failure_modes", "human_failed"])
        for r in sample_50:
            w.writerow([r["id"], r["arm"], r["query_type"], r["query"], r["answer"][:400].replace("\n", " "), r["judge_failed"], "|".join(r["failure_modes"]), ""])

    n_mean, n_lo, n_hi = bootstrap_ci(naive_fails)
    l_mean, l_lo, l_hi = bootstrap_ci(legal_fails)
    rel, r_lo, r_hi = bootstrap_relative_improvement_ci(naive_fails, legal_fails)

    summary = {
        "n_queries": len(queries),
        "naive_failure_rate": {"mean": round(n_mean, 4), "ci": [round(n_lo, 4), round(n_hi, 4)]},
        "legal_regex_failure_rate": {"mean": round(l_mean, 4), "ci": [round(l_lo, 4), round(l_hi, 4)]},
        "relative_change_pct": {"mean": round(rel * 100, 2), "ci": [round(r_lo * 100, 2), round(r_hi * 100, 2)]},
    }
    with open(out_dir / "chunking_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
