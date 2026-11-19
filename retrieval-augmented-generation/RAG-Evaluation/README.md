# RAG Evaluation

Evaluates `../rag_pipeline.py` using [RAGAS](https://github.com/explodinggradients/ragas) metrics.

## Files

- `reference_dataset.json` — 10 question/ground-truth pairs sourced verbatim from
  the Milvus FAQ markdown files in `../data/` (the same files `rag_pipeline.py`
  indexes). One question (about Bentonville weather) is intentionally
  unanswerable from the knowledge base — `rag_pipeline.py`'s prompt explicitly
  falls back to the model's internal knowledge when context doesn't help, so
  expect low `faithfulness`/`context_recall` on that row. That's the pipeline's
  documented behavior, not a bug in the eval.
- `ragas_eval.py` — runs each question through the real pipeline (retrieve +
  generate), then scores the result with four RAGAS metrics.
- `results.json` — written after each run: per-row scores + retrieved context +
  generated answer, plus averages across the dataset.

## Metrics

| Metric | Question it answers |
|---|---|
| Faithfulness | Is the generated answer grounded in the retrieved context (no hallucination)? |
| Answer Relevancy | Does the answer actually address what was asked? |
| Context Precision@K | Of the `TOP_K` retrieved chunks, what fraction are actually relevant? |
| Context Recall | Does the retrieved context contain what's needed to produce the reference answer? |

All four are LLM-as-judge metrics — scored by the same Element Gateway model
`rag_pipeline.py` already uses for generation (`rp.GENERATION_DEPLOYMENT`).

### How each metric is actually computed

Based on reading the `ragas.metrics.collections` source directly (not just the
docstrings), since the exact mechanism changes what "needs a reference answer"
and what a given score actually means:

- **Faithfulness** — no reference needed. Breaks the *generated response* into
  atomic statements, then NLI-checks each one against the retrieved context
  (supported / not supported). `score = supported_statements / total_statements`.

- **Answer Relevancy** — no reference, no retrieved context needed. Asks the
  LLM to reverse-generate `strictness` (default 3) questions that the response
  would be answering, flagging any as "noncommittal" (evasive/non-answer).
  Embeds the original question and each generated question, takes mean cosine
  similarity. If *all* generated questions are flagged noncommittal, the score
  is forced to `0` regardless of similarity.

- **Context Precision@K** (`ContextPrecisionAtK` in `ragas_eval.py`) — needs a
  reference answer. For each retrieved chunk, asks the LLM "is this chunk
  relevant to producing the reference answer for this question?" (0/1
  verdict), then `score = sum(verdicts) / len(verdicts)`. This is a custom
  override of RAGAS's stock `ContextPrecision`, which instead computes
  *rank-weighted average precision* — it only checks whether relevant chunks
  are ranked above irrelevant ones, so a perfect ranking scores `1.0` even if
  2 of 3 retrieved chunks are irrelevant, as long as the relevant one is on
  top. `ContextPrecisionAtK` reuses the exact same per-chunk LLM verdicts but
  aggregates them as plain `relevant / TOP_K` instead, which is the more
  intuitive number when `TOP_K` is fixed (as it is here).

- **Context Recall** — needs a reference answer, but *not* a ground-truth set
  of "ideal chunks" from the corpus. It only decomposes the **reference
  answer** into individual claims, then asks the LLM whether each claim is
  attributable to the retrieved context (True/False). `score = attributed_claims
  / total_claims`. So you never need to know which chunks in the corpus are
  "ideal" — a correct reference answer is enough.

## Running

1. Make sure the Chroma collection is populated — run `../rag_pipeline.py`
   once first (it indexes on first run and persists to
   `../chroma_demo/`; `ragas_eval.py` does not index anything itself).
2. Install `ragas` if you haven't:
   ```
   pip3 install ragas
   ```
3. Run:
   ```
   python3 ragas_eval.py
   ```
   It'll prompt for your Element Gateway API key, then print per-question
   scores and a final average, and write `results.json`.

## Known dependency issue

`ragas` (0.4.x) unconditionally imports `langchain_community.chat_models.vertexai`,
a submodule that newer `langchain-community` releases removed (Vertex AI moved
to the standalone `langchain-google-vertexai` package, which pulls in the full
`google-cloud-aiplatform` SDK — a large, unrelated dependency that also kept
failing to download behind Walmart's proxy). Since this project never uses
Vertex AI, `ragas_eval.py` registers a small stub module for that one import
path before importing `ragas`, instead of installing the real package. See
`_patch_ragas_vertexai_import()` at the top of `ragas_eval.py`.
