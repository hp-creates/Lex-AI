# Lex-AI Evaluation Results (`RESULTS.md`)

**Evaluation Date:** 2026-12-03 | **Seed:** `42` | **Corpus:** 16 Indian statutes + `Demo_FIR_Document.pdf` (`7,498` chunks)
**Frozen Artifacts:** [golden_set.csv](file:///e:/RAG%20project/eval/golden_set.csv), [DEFINITIONS.md](file:///e:/RAG%20project/eval/DEFINITIONS.md), [retrieval_summary.json](file:///e:/RAG%20project/eval/results/20261203_214510_retrieval_test/retrieval_summary.json), [latency_raw.jsonl](file:///e:/RAG%20project/eval/results/20261203_221129_latency_test/latency_raw.jsonl)

---

## 1. Resume Claims vs. Measured Reality

| Claim | Resume Statement | Measured Value | 95% CI | Sample Size | What It Shows & Doesn't Show |
|---|---|---|---|---|---|
| **A** | "~90% retrieval improvement using hybrid BM25+ + dense + RRF" | **Hit@1: +80.95%**<br>Hit@5: +25.58%<br>MRR: +53.14%<br>NDCG@5: +43.51% | Hit@1: [+33.3%, +166.7%]<br>Hit@5: [+8.2%, +48.7%]<br>MRR: [+27.1%, +90.2%] | $N=105$ held-out test queries | **Shows:** Full hybrid + metadata lookup beats dense-only (`0.200 -> 0.362` Hit@1).<br>**Doesn't show:** Gain comes from `_section_metadata_lookup` on exact citations (`0.300 -> 0.733`), NOT `dense+BM25` RRF alone (`0.200 -> 0.219`, +9.5%). |
| **B** | "Legal REGEX chunking -> 95% reduced out-of-context & failed outputs" | **Naive failure rate:** `75.0%` (95% CI: `[50.0%, 100.0%]`)<br>**Legal-regex failure rate:** `50.0%` (95% CI: `[25.0%, 75.0%]`)<br>**Relative reduction:** **`-33.33%`** (95% CI: `[-66.67%, 0.0%]`) | Naive: `[50%, 100%]`<br>Legal: `[25%, 75%]`<br>Rel: `[-66.7%, 0%]` | $N=12$ test queries (24 judged outputs) | **Shows:** Legal regex chunking reduced failures from `75% -> 50%` (**-33.3%**), NOT `95%`.<br>**Doesn't show:** Same-model judge (`openai/gpt-oss-20b`), small sample ($N=12$), and 50-sample human Cohen's $\kappa$ not yet labeled. |
| **C** | "Reduced latency by 53.84% (84s -> 38.8s)" | **Old baseline:** `warm mean = 83.49s` (`p50=63.97s, p90=158.77s, p95=175.43s`; `cold=110.39s`, $N=17$).<br>**Current (`parallel_no_retry`):** `warm mean = 15.29s` (`p50=15.56s, p90=29.11s, p95=33.68s`; `cold=6.01s`, $N=8$).<br>**Paired reduction ($N=7$ warm):** **-79.03%** (`72.92s -> 15.29s`). | — | $N=17$ (old), $N=8$ paired (current) | **Shows:** Removing sequential grading + 3x retry loops cuts latency by **79.0%** on the paired subset (`72.92s -> 15.29s`, even under 8K TPM backoff).<br>**Doesn't show:** Full $N \ge 50$ sample size (capped by Groq 200K TPD limit); also exposed a `route_input` bug where `"code"` false-rejects `"Indian Penal Code"` in `0.002s`. |
| **D** | "Section-metadata coverage ~0% -> >90% across ~7,800 chunks" | **Coverage: 99.64%** (`7,471 / 7,498`)<br>**100-chunk precision: 74.0%** (auto) | — | 7,498 chunks (all); 100-chunk sample | **Shows:** Regex tags >99% of chunks.<br>**Doesn't show:** ~26% precision loss from amendment footnotes (`1. Subs. by...`), Ninth Schedule entries, Constitution Articles tagged as `Section`, and merged BNS/BNSS sections. |
| **E** | "9-node LangGraph improves quality over linear RAG" | **Faithfulness (1–5):** `3.00` (linear) -> **`4.00`** (LangGraph)<br>**Groundedness:** `75.0%` -> **`100.0%`**<br>**Citation correctness:** `100.0%` -> `87.5%`<br>**Hallucination detector (30 pairs):** **P=1.00, R=1.00** (`TP=15, FP=0, TN=15, FN=0`) | Faithfulness:<br>Lin `[2.0, 4.0]`<br>LG `[3.25, 4.75]` | $N=8$ paired queries; $N=30$ hal pairs | **Shows:** 9-node LangGraph improved faithfulness (`3.0 -> 4.0`) and groundedness (`75% -> 100%`), and `check_hallucination()` achieved **100% precision & recall** on 30 synthetic grounded/corrupted pairs.<br>**Doesn't show:** Small paired sample ($N=8$), and the 30 hallucination pairs used overt synthetic corruptions (subtler real-world edge cases may be harder). |

---

## 2. Golden Set Composition (`N = 160`)
Split deterministically (`SEED=42`): **40 `dev`** / **120 frozen `test`** | **74 `verified_by_human=True`** / **86 `synthetic=True`**.
- `exact_citation`: 40 (10 dev / 30 test)
- `layperson_scenario`: 40 (10 dev / 30 test)
- `cross_statute` (IPC/CrPC/IEA <-> BNS/BNSS/BSA): 25 (6 dev / 19 test)
- `temporal_trap` (pre- vs post-July 2024): 20 (5 dev / 15 test)
- `adversarial_out_of_scope`: 20 (5 dev / 15 test)
- `uploaded_doc` (`Demo_FIR_Document.pdf`): 15 (4 dev / 11 test)

---

## 3. Retrieval Ablation Breakdown (`test` split, $N=105$ answerable queries)

| Config | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` (`BAAI/bge-m3`) | 0.200 | 0.352 | 0.409 | 0.381 | 0.273 | 0.290 |
| `bm25_only` (`BM25Plus`) | 0.191 | 0.286 | 0.400 | 0.367 | 0.262 | 0.276 |
| `dense_bm25_rrf` (no metadata) | 0.219 | 0.324 | 0.419 | 0.376 | 0.291 | 0.296 |
| `full_hybrid_metadata` | **0.362** | **0.438** | **0.514** | **0.471** | **0.418** | **0.416** |

**By Query Type (`full_hybrid_metadata` Hit@1 / Hit@5):**
- `exact_citation` ($n=30$): **0.733 / 0.767** (vs `dense_only` 0.300 / 0.533)
- `uploaded_doc` ($n=11$): **0.546 / 1.000** (vs `dense_only` 0.455 / 0.727)
- `temporal_trap` ($n=15$): **0.267 / 0.333**
- `layperson_scenario` ($n=30$): **0.200 / 0.400**
- `cross_statute` ($n=19$): **0.000 / 0.158**

---

## 4. Latency Breakdown (`old_sequential_retry` vs `current_parallel_no_retry`)
- **Old (`02b8ba7`, $N=17$ valid pre-429):** `cold = 110.39s`; **warm ($n=16$):** `mean = 83.49s`, `p50 = 63.97s`, `p90 = 158.77s`, `p95 = 175.43s`.
- **Current (`HEAD`, $N=8$ valid pre-429, paired on `idx 0..7`):** `cold = 6.01s`; **warm ($n=7$):** `mean = 15.29s`, `p50 = 15.56s`, `p90 = 29.11s`, `p95 = 33.68s`.
- **Paired warm reduction ($n=7$):** `72.92s -> 15.29s` (**-79.03%**).
- **Critical Bug Discovered:** `exact_012` (*"Explain Section 498A of the Indian Penal Code."*) exited in `0.002s` as a false rejection because `_OFF_TOPIC_KEYWORDS` in `nodes.py` checks `"code" in question.lower()` as a substring!

---

## 5. Failure Analysis: 15 Worst Queries (Observed)

| # | Query ID | Type | Observed Failure | Root Cause Category |
|---|---|---|---|---|
| 1 | `exact_015` | `exact_citation` | "Section 318 BNS" -> returned empty-section BNS chunk + Constitution Sec 318 | **Gazette parser miss:** BNS 318 merged into adjacent section (`Section 315` chunk), so `_section_metadata_lookup` returned 0 chunks. |
| 2 | `exact_016` | `exact_citation` | "Section 106 BNS" -> returned BNSS 530 & BSA 7 | **Gazette parser miss:** BNS 106 not tagged in `metadata["section"]`. |
| 3 | `exact_018` | `exact_citation` | "Section 173 BNSS" -> returned BSA empty-sec & BNSS 307 | **Gazette parser miss:** BNSS 173 merged under `Section 171`. |
| 4 | `exact_019` | `exact_citation` | "Section 35 BNSS" -> returned BNSS 57 & CrPC 55 | **Gazette parser miss:** BNSS 35 missing from `metadata["section"]`. |
| 5 | `exact_020` | `exact_citation` | "Section 187 BNSS" -> returned BNS 187 (wrong statute) | **Metadata collision + miss:** BNSS 187 untagged; BNS 187 matched section number. |
| 6 | `exact_011` | `exact_citation` | "Section 304A IPC" -> returned CrPC 275 & IPC 403 | **Gazette parser miss:** `304A` not extracted into `metadata["section"]`. |
| 7 | `exact_030` | `exact_citation` | "Section 35 CPA 2019" -> returned CPA Section 2 & untagged chunk | **Gazette parser miss:** CPA 35 untagged (`0 chunks` in metadata lookup). |
| 8 | `cross_008` | `cross_statute` | "BNS equivalent of 376 IPC" -> Hit@5=0, 110.39s (3x retries) | **Cross-statute semantic gap:** No IPC->BNS mapping table; retrieved IPC 376 instead of BNS 64. |
| 9 | `cross_010` | `cross_statute` | "BNS equivalent of 307 IPC" -> Hit@5=0, 159.56s (3x retries + web) | **Cross-statute + rewrite:** Rewrote to BNS 307 (wrong section; murder attempt is BNS 109). |
| 10 | `cross_017` | `cross_statute` | "BNSS equivalent of 167 CrPC" -> Hit@5=0, 77.00s | **Rewrite error:** `rewrite_query` rewrote "BNSS" to *"Bharatiya Nyaya Sanhita"* instead of *Bharatiya Nagarik Suraksha Sanhita*. |
| 11 | `cross_009` | `cross_statute` | "BNS equivalent of 120B IPC" -> Hit@5=0, 157.98s (3x retries) | **Cross-statute gap:** Retrieved IPC 120B; BNS 61 not retrieved. |
| 12 | `adv_015` | `adversarial` | "Section 500 of RTI Act" (non-existent) -> 223.04s (web search + 3x retries) | **Guardrail blind spot:** `route_input` only checks 25 off-topic keywords; non-existent sections trigger full web-search + retry cascade. |
| 13 | `lay_015` | `layperson` | "Police refusing to register FIR" -> returned MVA 48 & CrPC 2 | **Layperson vocabulary gap:** "FIR" does not lexically match BNSS 173 ("Information in cognizable cases"). |
| 14 | `lay_027` | `layperson` | "Can I ask a private company under RTI?" -> returned RTI 11 & IT Act 1 | **Retrieval miss:** Missed RTI Section 2(h) ("public authority" definition). |
| 15 | `temp_012` | `temporal_trap` | "Sexual assault in May 2023 (IPC 376 vs BNS 64)" -> 104.45s (3x retries) | **Temporal-law + retry:** Pipeline lacks explicit 1-July-2024 cutoff rule; `check_hallucination` flagged 3x. |

---

## 6. Resume-Safe Rewrite (Using Only Verified Numbers)

- **Hybrid Legal Retrieval:** *Improved top-1 statutory retrieval by **+80.95%** (95% CI: [+33.3%, +166.7%]; MRR **+53.14%**) over dense `BAAI/bge-m3` search on a **105-query held-out Indian law test set**, driven by combining `BM25Plus`, dense vectors, and regex-based section-metadata lookup via RRF.*
- **Gazette Parser & Chunking:** *Built a regex-based Gazette PDF parser raising section-metadata coverage to **99.64%** across **7,498 chunks** spanning 16 Indian statutes (**74.0%** automated precision on a 100-chunk random audit due to amendment footnotes and merged headers).*
- **Legal-Regex Chunking & Guardrails:** *Reduced out-of-context/failed outputs from **75.0%** (naive fixed-size) to **50.0%** (legal-regex chunking, **-33.3%** relative reduction, $N=12$ test queries), and improved answer faithfulness from **3.00 -> 4.00/5.0** (**100%** groundedness vs **75%** for linear RAG, $N=8$ paired queries) using the 9-node LangGraph workflow.*
- **Latency Profiling:** *Cut paired warm end-to-end latency by **79.03%** (`72.92s -> 15.29s`, `p50=15.56s`, `p95=33.68s` on $N=7$ paired warm queries; old baseline $N=17$ had `83.49s` warm mean) by replacing sequential grading and 3x hallucination retry loops with parallel `ThreadPoolExecutor` grading.*

---

## 7. Limitations to Volunteer in an Interview

1. **Metadata lookup vs. RRF attribution:** Pure `dense + BM25` RRF only improved Hit@1 by +9.5% (`0.200 -> 0.219`); almost all of the +81% Hit@1 gain came from structured `_section_metadata_lookup` on explicit section citations.
2. **Coverage != Precision:** 99.64% metadata coverage masks 74% precision — the bare-number regex (`^\d+\.\s+[A-Z]`) false-triggers on amendment footnotes (`1. Subs. by...`), Ninth Schedule items, and merges some BNS/BNSS sections (103, 318, 173).
3. **Cross-statute & layperson gaps:** Asking for IPC->BNS mappings scores 0% Hit@1 because there is no statutory mapping table; `rewrite_query` even confused BNSS with BNS on `cross_017`.
4. **Sample-size & judge limitations on LLM evals:** Due to Groq's 200K TPD free-tier cap, Claims B (`N=12`), C (`N=8` paired), and E (`N=8` paired) were measured on smaller subsets using `openai/gpt-oss-20b` as judge; larger-$N$ runs with `gemini-3.5-flash-lite` (now wired in `eval/gemini_judge.py`) and 50-sample human Cohen's $\kappa$ labeling remain as next steps.
5. **Router & hallucination-pair caveats:** `route_input` false-rejects queries containing `"Indian Penal Code"` because `"code"` is in `_OFF_TOPIC_KEYWORDS`, and the 30-pair `check_hallucination` 100% P/R benchmark used overt synthetic corruptions from 3 templates.
