# Lex-AI Reproducible Evaluation Suite

This directory contains the reproducible evaluation suite for Lex-AI.

## Directory Layout
- `DEFINITIONS.md` — Operational definitions frozen before running evaluations.
- `config.py` — Pinned random seed (`SEED=42`), bootstrap CI helpers, paths.
- `golden_set.py` — Builds/validates the 160-query golden dataset (`golden_set.csv` + `golden_set.jsonl`) with `dev` (40) / `test` (120) split.
- `retrieval_eval.py` — Step 2: Retrieval ablation (Dense vs BM25 vs Dense+BM25 RRF vs Full Hybrid+Metadata) + Claim D metadata coverage & 100-chunk sample audit. (**$0 API cost**, runs locally.)
- `chunking_eval.py` — Step 3: Naive fixed-size chunking vs legal-regex chunking + out-of-context failure rate + LLM-as-judge & Cohen's kappa. (**Uses Groq API.**)
- `latency_eval.py` — Step 4: Old sequential+retry LangGraph (from `02b8ba7`) vs current parallel LangGraph, p50/p90/p95 + per-node breakdown. (**Uses Groq API.**)
- `pipeline_eval.py` — Step 5: Linear RAG vs 9-node LangGraph + hallucination detector precision/recall. (**Uses Groq API.**)
- `run_all.py` — Master runner saving raw JSONL/CSV outputs to `eval/results/<timestamp>/`.

## Running

```powershell
# From repo root (using backend venv)
# 1. Free local evaluations ($0 API cost):
backend\.venv\Scripts\python.exe -m eval.retrieval_eval --split test

# 2. Full suite (requires user approval for Groq API spend):
backend\.venv\Scripts\python.exe -m eval.run_all --split test
```
