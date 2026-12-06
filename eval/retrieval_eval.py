"""
Step 2: Retrieval Ablation (Claim A) & Chunk/Metadata Audit (Claim D).

100% local ($0 API cost): uses local BAAI/bge-m3 + local Qdrant + local BM25Plus.

Configs compared:
1. dense_only: Qdrant vector search only
2. bm25_only: BM25Plus keyword search only
3. dense_bm25_rrf: Dense + BM25 merged with RRF (no metadata lookup)
4. full_hybrid_metadata: Dense + BM25 + section metadata lookup merged with RRF

Usage:
    backend\\.venv\\Scripts\\python.exe -m eval.retrieval_eval --split test
"""

import argparse
import csv
import json
import math
import os
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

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

# Force local embedding mode and backend cwd so relative BM25 path resolves
os.environ.setdefault("EMBEDDING_MODE", "local")
os.chdir(BACKEND_DIR)

from app.config import settings
from app.services.bm25_search import bm25_index
from app.services.embedder import embedder
from app.services.hybrid_retriever import (
    _section_metadata_lookup,
    hybrid_search,
    reciprocal_rank_fusion,
    vector_only_search,
)
from app.services.vector_store import vector_store


def _load_golden(split: str) -> list[dict]:
    rows = []
    with open(GOLDEN_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if split == "all" or row["split"] == split:
                rows.append(row)
    return rows


def _chunk_matches_gold(chunk: dict, gold_statute: str, gold_sections: list[str], strict_meta: bool = True) -> list[str]:
    """Return list of gold_sections matched by this chunk."""
    src = chunk.get("source", "")
    if src != gold_statute:
        return []
    if "*" in gold_sections:
        return ["*"]

    sec_meta = chunk.get("section", "")
    text = chunk.get("text", "")
    matched = []
    for gs in gold_sections:
        pat = rf"\b{re.escape(gs)}\b"
        if re.search(pat, sec_meta):
            matched.append(gs)
        elif not strict_meta:
            # Check if the section header or bare section number appears in chunk text
            if re.search(rf"(?:##\s*(?:Section|Article)\s+{re.escape(gs)}\b|(?:^|\n){re.escape(gs)}\.\s+[A-Z])", text):
                matched.append(gs)
    return matched


def _compute_metrics(retrieved: list[dict], gold_statute: str, gold_sections: list[str], strict_meta: bool = True) -> dict:
    """Compute Hit@1, Hit@3, Hit@5, Recall@5, MRR, NDCG@5 for a single query."""
    hits_at_rank = []
    covered_sections = set()
    first_hit_rank = None

    for rank, chunk in enumerate(retrieved[:TOP_K], 1):
        m = _chunk_matches_gold(chunk, gold_statute, gold_sections, strict_meta=strict_meta)
        is_hit = len(m) > 0
        hits_at_rank.append(is_hit)
        if is_hit and first_hit_rank is None:
            first_hit_rank = rank
        if rank <= 5:
            covered_sections.update(m)

    hit1 = 1.0 if any(hits_at_rank[:1]) else 0.0
    hit3 = 1.0 if any(hits_at_rank[:3]) else 0.0
    hit5 = 1.0 if any(hits_at_rank[:5]) else 0.0
    recall5 = len(covered_sections) / max(len(gold_sections), 1)
    mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    # Binary NDCG@5 (deduplicated per gold section so NDCG@5 is bounded in [0, 1])
    seen_secs: set[str] = set()
    dcg = 0.0
    for rank, chunk in enumerate(retrieved[:5], 1):
        m = _chunk_matches_gold(chunk, gold_statute, gold_sections, strict_meta=strict_meta)
        new_secs = [s for s in m if s not in seen_secs]
        if new_secs:
            seen_secs.update(new_secs)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_sections), 5)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg5 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit@1": hit1,
        "hit@3": hit3,
        "hit@5": hit5,
        "recall@5": recall5,
        "mrr": mrr,
        "ndcg@5": ndcg5,
    }


def _run_config(config_name: str, query: str, doc_id: str) -> list[dict]:
    collections = (
        [settings.QDRANT_LAW_COLLECTION, settings.QDRANT_USER_COLLECTION]
        if doc_id
        else [settings.QDRANT_LAW_COLLECTION]
    )
    if config_name == "dense_only":
        return vector_only_search(query=query, collections=collections, doc_id=None, top_k=TOP_K)
    elif config_name == "bm25_only":
        # Pass filter_doc_id if uploaded_doc; note bm25_index checks doc_id exact match if collection==user_documents
        # For Demo_FIR_Document.pdf we inspect its actual doc_id from corpus if needed
        return bm25_index.search(query=query, top_k=TOP_K, filter_doc_id=doc_id or None)
    elif config_name == "dense_bm25_rrf":
        qvec = embedder.embed_query(query)
        vec_res = vector_store.search(query_vector=qvec, collections=collections, top_k=TOP_K)
        bm_res = bm25_index.search(query=query, top_k=TOP_K, filter_doc_id=doc_id or None)
        return reciprocal_rank_fusion(vec_res, bm_res, section_results=None, k=5, top_k=TOP_K)
    elif config_name == "full_hybrid_metadata":
        return hybrid_search(query=query, collections=collections, doc_id=doc_id or None, top_k=TOP_K, rrf_k=5)
    else:
        raise ValueError(f"Unknown config: {config_name}")


def run_metadata_audit(out_dir: Path) -> dict:
    """Claim D: Per-statute metadata coverage + 100-chunk random sample precision audit."""
    corpus = bm25_index.corpus
    stats_by_source: dict[str, dict] = defaultdict(lambda: {"total": 0, "has_section": 0, "valid_format": 0, "multi_section_merged": 0})
    valid_sec_re = re.compile(r"^(?:Section|Article|Rule|Order|Schedule)\s+\d+[A-Z]?$")
    multi_sec_re = re.compile(r"(?m)^##\s+(?:Section|Article)\s+\d+[A-Z]?\.")

    for doc in corpus:
        meta = doc.get("metadata", {})
        src = meta.get("source", "UNKNOWN")
        sec = meta.get("section", "").strip()
        text = doc.get("text", "")

        stats_by_source[src]["total"] += 1
        if sec:
            stats_by_source[src]["has_section"] += 1
        if valid_sec_re.match(sec):
            stats_by_source[src]["valid_format"] += 1
        if len(multi_sec_re.findall(text)) > 1:
            stats_by_source[src]["multi_section_merged"] += 1

    # Save per-statute coverage CSV
    cov_csv = out_dir / "metadata_coverage_by_statute.csv"
    total_chunks = 0
    total_valid = 0
    with open(cov_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "total_chunks", "has_section", "valid_format", "coverage_pct", "multi_section_merged"])
        for src, s in sorted(stats_by_source.items()):
            pct = 100.0 * s["valid_format"] / s["total"] if s["total"] else 0.0
            writer.writerow([src, s["total"], s["has_section"], s["valid_format"], f"{pct:.2f}", s["multi_section_merged"]])
            total_chunks += s["total"]
            total_valid += s["valid_format"]

    # 100-chunk random sample for precision audit
    rng = random.Random(SEED)
    sample = rng.sample(corpus, min(100, len(corpus)))
    sample_csv = out_dir / "metadata_audit_100_sample.csv"
    precise_count = 0
    with open(sample_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_idx", "chunk_id", "source", "section_meta", "section_title_meta", "auto_precise", "text_preview"])
        for idx, doc in enumerate(sample, 1):
            meta = doc.get("metadata", {})
            sec = meta.get("section", "").strip()
            title = meta.get("section_title", "").strip()
            text = doc.get("text", "")
            # Precision check: section number appears in text body (beyond the prepended [Section X] prefix)
            body = text.split("\n", 1)[1] if text.startswith("[Act:") and "\n" in text else text
            m = re.search(r"(\d+[A-Z]?)", sec)
            sec_num = m.group(1) if m else ""
            is_precise = bool(
                sec
                and sec_num
                and re.search(rf"\b{re.escape(sec_num)}\b", body[:400])
            )
            if is_precise:
                precise_count += 1
            writer.writerow([
                idx,
                meta.get("chunk_id", ""),
                meta.get("source", ""),
                sec,
                title,
                is_precise,
                text[:220].replace("\n", " "),
            ])

    return {
        "total_chunks": total_chunks,
        "total_valid_section_metadata": total_valid,
        "overall_coverage_pct": 100.0 * total_valid / total_chunks if total_chunks else 0.0,
        "sample_100_auto_precision_pct": float(precise_count),
        "coverage_csv": str(cov_csv),
        "sample_csv": str(sample_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    args = parser.parse_args()

    set_seed(SEED)
    out_dir = make_run_dir(f"retrieval_{args.split}")

    print("[INIT] Loading BM25, Qdrant, and local BAAI/bge-m3...")
    bm25_index.load()
    vector_store.init_client()
    embedder.load()

    # Resolve actual doc_id of Demo_FIR_Document.pdf if present in BM25
    fir_doc_id = ""
    for doc in bm25_index.corpus:
        if doc.get("metadata", {}).get("source") == "Demo_FIR_Document.pdf":
            fir_doc_id = doc["metadata"].get("doc_id", "")
            break
    print(f"[INIT] Demo_FIR_Document.pdf doc_id={fir_doc_id!r}")

    # 1. Claim D Metadata Audit
    audit_summary = run_metadata_audit(out_dir)
    print("\n=== CLAIM D: METADATA AUDIT ===")
    print(json.dumps(audit_summary, indent=2))

    # 2. Claim A Retrieval Ablation
    queries = [q for q in _load_golden(args.split) if q["query_type"] != "adversarial_out_of_scope"]
    configs = ["dense_only", "bm25_only", "dense_bm25_rrf", "full_hybrid_metadata"]

    raw_rows = []
    per_config_metrics_strict = defaultdict(lambda: defaultdict(list))
    per_config_metrics_text = defaultdict(lambda: defaultdict(list))
    by_type_metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    print(f"\n=== CLAIM A: RETRIEVAL ABLATION ({len(queries)} queries, split={args.split}) ===")
    for q in queries:
        doc_id = fir_doc_id if q["query_type"] == "uploaded_doc" else ""
        for cfg in configs:
            res = _run_config(cfg, q["query"], doc_id)
            m_strict = _compute_metrics(res, q["gold_statute"], q["gold_sections"], strict_meta=True)
            m_text = _compute_metrics(res, q["gold_statute"], q["gold_sections"], strict_meta=False)

            for k, v in m_strict.items():
                per_config_metrics_strict[cfg][k].append(v)
                by_type_metrics[cfg][q["query_type"]][k].append(v)
            for k, v in m_text.items():
                per_config_metrics_text[cfg][k].append(v)

            raw_rows.append({
                "id": q["id"],
                "query_type": q["query_type"],
                "config": cfg,
                "gold_statute": q["gold_statute"],
                "gold_sections": q["gold_sections"],
                "strict_metrics": m_strict,
                "text_metrics": m_text,
                "top_retrieved": [
                    {
                        "chunk_id": r.get("chunk_id", ""),
                        "source": r.get("source", ""),
                        "section": r.get("section", ""),
                    }
                    for r in res[:TOP_K]
                ],
            })

    # Save raw JSONL
    raw_jsonl = out_dir / "retrieval_raw.jsonl"
    with open(raw_jsonl, "w", encoding="utf-8") as f:
        for row in raw_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary with 95% bootstrap CI
    summary = {"split": args.split, "n_queries": len(queries), "audit": audit_summary, "strict": {}, "text_verified": {}, "relative_improvement_full_vs_dense": {}, "by_query_type_strict": {}}

    for cfg in configs:
        summary["strict"][cfg] = {}
        summary["text_verified"][cfg] = {}
        for metric in ["hit@1", "hit@3", "hit@5", "recall@5", "mrr", "ndcg@5"]:
            mean, lo, hi = bootstrap_ci(per_config_metrics_strict[cfg][metric])
            summary["strict"][cfg][metric] = {"mean": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
            mean_t, lo_t, hi_t = bootstrap_ci(per_config_metrics_text[cfg][metric])
            summary["text_verified"][cfg][metric] = {"mean": round(mean_t, 4), "ci_low": round(lo_t, 4), "ci_high": round(hi_t, 4)}

        summary["by_query_type_strict"][cfg] = {}
        for qt, mdict in by_type_metrics[cfg].items():
            summary["by_query_type_strict"][cfg][qt] = {
                m: round(sum(vals) / len(vals), 4) for m, vals in mdict.items()
            }

    for metric in ["hit@1", "hit@3", "hit@5", "recall@5", "mrr", "ndcg@5"]:
        rel, lo, hi = bootstrap_relative_improvement_ci(
            per_config_metrics_strict["dense_only"][metric],
            per_config_metrics_strict["full_hybrid_metadata"][metric],
        )
        summary["relative_improvement_full_vs_dense"][metric] = {
            "rel_pct": round(rel * 100, 2),
            "ci_low_pct": round(lo * 100, 2),
            "ci_high_pct": round(hi * 100, 2),
        }

    summary_path = out_dir / "retrieval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to {out_dir}")
    print("\n--- Strict Metadata Match Summary ---")
    for cfg in configs:
        s = summary["strict"][cfg]
        print(f"  {cfg:22s} | Hit@1={s['hit@1']['mean']:.3f} | Hit@3={s['hit@3']['mean']:.3f} | Hit@5={s['hit@5']['mean']:.3f} | MRR={s['mrr']['mean']:.3f} | NDCG@5={s['ndcg@5']['mean']:.3f}")

    print("\n--- Relative Improvement (full_hybrid_metadata vs dense_only, strict) ---")
    for m, d in summary["relative_improvement_full_vs_dense"].items():
        print(f"  {m:10s}: {d['rel_pct']:+.2f}% (95% CI: [{d['ci_low_pct']:+.2f}%, {d['ci_high_pct']:+.2f}%])")


if __name__ == "__main__":
    main()
