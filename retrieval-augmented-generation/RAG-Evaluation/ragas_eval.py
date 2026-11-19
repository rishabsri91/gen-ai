"""
ragas_eval.py
=============
Evaluates the RAG pipeline in ../rag_pipeline.py using RAGAS metrics:

  - Faithfulness         : is the generated answer grounded in the retrieved context?
  - Answer Relevancy     : does the answer actually address the question asked?
  - Context Precision@K  : of the TOP_K retrieved chunks, what fraction are actually relevant?
  - Context Recall       : does the retrieved context cover what the reference answer needs?

All four metrics use an LLM-as-judge. This script points the judge at the same
Element LLM Gateway deployment that rag_pipeline.py already uses for generation,
so no extra credentials are needed.

NOTE on Context Precision: RAGAS's stock `ContextPrecision` metric is actually
*average precision* (an information-retrieval ranking metric): it only checks
whether relevant chunks are ranked above irrelevant ones, so a perfect ranking
scores 1.0 even if 2 of your 3 retrieved chunks are irrelevant, as long as the
relevant one is on top. That's a valid thing to measure, but it's not what
"precision" usually means colloquially, and it doesn't reflect retrieval
quality at a fixed TOP_K the way you'd expect. Since this pipeline always
retrieves a fixed `TOP_K` (rag_pipeline.TOP_K), this script instead uses
`ContextPrecisionAtK` (defined below) — a subclass that keeps RAGAS's
per-chunk LLM relevance judgments but aggregates them as plain
`relevant_chunks / TOP_K` instead of rank-weighted average precision.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRST-TIME SETUP

Step 1 — Install ragas (Walmart internal PyPI mirror):

    pip3 install ragas

Step 2 — Make sure the Chroma collection is already populated:

    This script does NOT index documents. Run ../rag_pipeline.py at least once
    (through the "Question:" prompt, or just start it and Ctrl+C after indexing
    finishes) so retrieval has something to return. If the collection is empty,
    this script raises a clear error telling you to do that.

Step 3 — Run:

    python3 ragas_eval.py

KNOWN ISSUE — read before debugging an ImportError from `ragas`:
As of ragas 0.4.x, `ragas/llms/base.py` unconditionally imports
`langchain_community.chat_models.vertexai`. Newer `langchain-community`
releases (0.4.x) removed that submodule (Vertex AI support moved to the
standalone `langchain-google-vertexai` package). We don't use Google Vertex AI
anywhere in this project, so rather than pulling in the entire
`google-cloud-aiplatform` SDK just to satisfy an import we never use (this is
also a large download that kept failing behind Walmart's proxy), we register a
small stub module for that one import path before `ragas` is imported. See
`_patch_ragas_vertexai_import()` below. If a future `ragas` release fixes this
upstream, this patch becomes a harmless no-op (it checks whether the real
module already imports fine first).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import asyncio
import getpass
import json
import ssl
import sys
import types
from pathlib import Path

import httpx
from openai import AsyncAzureOpenAI


def _patch_ragas_vertexai_import() -> None:
    """See module docstring KNOWN ISSUE. Must run before `import ragas`."""
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
        return  # real module resolved fine, no patch needed
    except ModuleNotFoundError:
        stub = types.ModuleType(module_name)

        class _UnavailableChatVertexAI:
            def __init__(self, *args, **kwargs):
                raise ImportError(
                    "ChatVertexAI is not installed/used in this project; "
                    "this is a stub inserted so `ragas` can import cleanly."
                )

        stub.ChatVertexAI = _UnavailableChatVertexAI
        sys.modules[module_name] = stub


_patch_ragas_vertexai_import()

# ── Make rag_pipeline.py importable regardless of the current working dir ─────
SCRIPT_DIR = Path(__file__).parent
RAG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(RAG_DIR))

import rag_pipeline as rp  # noqa: E402

from ragas.embeddings import OpenAIEmbeddings  # noqa: E402
from ragas.llms.base import llm_factory  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

# ─── Config ───────────────────────────────────────────────────────────────────

REFERENCE_DATASET_PATH = SCRIPT_DIR / "reference_dataset.json"
RESULTS_PATH = SCRIPT_DIR / "results.json"

# Judge model — reuses the same gateway deployment rag_pipeline.py generates with.
# Swap this for a stronger/independent model if you want a judge that isn't
# grading its own homework.
JUDGE_MODEL = rp.GENERATION_DEPLOYMENT

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision_at_k", "context_recall")


class ContextPrecisionAtK(ContextPrecisionWithReference):
    """
    Plain precision@K variant of RAGAS's ContextPrecision.

    Reuses RAGAS's exact same per-chunk LLM relevance judgments (question +
    reference vs. each retrieved chunk) but aggregates them as
    `relevant_chunks / len(retrieved_contexts)` instead of RAGAS's default
    rank-weighted average precision. See the module docstring NOTE above for
    why the default metric can read as "1.0" even when most retrieved chunks
    are irrelevant.
    """

    def __init__(self, llm: "InstructorBaseRagasLLM", **kwargs):  # noqa: F821
        super().__init__(llm, name="context_precision_at_k", **kwargs)

    def _calculate_average_precision(self, verdicts: list[int]) -> float:
        if not verdicts:
            return 0.0
        return sum(verdicts) / len(verdicts)


def load_reference_dataset() -> list[dict]:
    with open(REFERENCE_DATASET_PATH) as f:
        return json.load(f)


def _build_async_client(api_key: str, deployment: str) -> AsyncAzureOpenAI:
    headers = {"X-Api-Key": api_key, "Content-Type": "application/json"}
    context = ssl.create_default_context()
    context.load_verify_locations(rp.WMT_CA_PATH)
    http_client = httpx.AsyncClient(verify=context, headers=headers)

    return AsyncAzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=rp.GATEWAY_URL,
        azure_deployment=deployment,
        api_version=rp.API_VERSION,
    )


def build_async_judge_clients(api_key: str) -> tuple[AsyncAzureOpenAI, AsyncAzureOpenAI]:
    """
    Build async judge (LLM + embedding) clients for RAGAS's metrics.

    RAGAS's metric.ascore() calls agenerate()/aembed_text() under the hood,
    both of which reject sync clients outright ("Cannot use agenerate() with a
    synchronous client" / "Cannot use aembed_text() with a synchronous
    client"). rag_pipeline.build_clients() returns sync AzureOpenAI clients
    (used for retrieval/generation in the pipeline itself), so the judge needs
    its own async clients pointed at the same gateway deployments/credentials.
    """
    async_generation_client = _build_async_client(api_key, JUDGE_MODEL)
    async_embedding_client = _build_async_client(api_key, rp.EMBEDDING_DEPLOYMENT)
    return async_generation_client, async_embedding_client


async def score_row(row: dict, retrieved_contexts: list[str], answer: str, metrics: tuple) -> dict:
    """Score one (question, answer, retrieved context) triple against all four metrics."""
    faithfulness, answer_relevancy, context_precision_at_k, context_recall = metrics
    question = row["question"]
    reference = row["ground_truth"]

    scores = {}
    try:
        result = await faithfulness.ascore(
            user_input=question, response=answer, retrieved_contexts=retrieved_contexts
        )
        scores["faithfulness"] = result.value
    except Exception as exc:
        scores["faithfulness"] = None
        print(f"    faithfulness FAILED: {exc}")

    try:
        result = await answer_relevancy.ascore(user_input=question, response=answer)
        scores["answer_relevancy"] = result.value
    except Exception as exc:
        scores["answer_relevancy"] = None
        print(f"    answer_relevancy FAILED: {exc}")

    try:
        result = await context_precision_at_k.ascore(
            user_input=question, reference=reference, retrieved_contexts=retrieved_contexts
        )
        scores["context_precision_at_k"] = result.value
    except Exception as exc:
        scores["context_precision_at_k"] = None
        print(f"    context_precision_at_k FAILED: {exc}")

    try:
        result = await context_recall.ascore(
            user_input=question, retrieved_contexts=retrieved_contexts, reference=reference
        )
        scores["context_recall"] = result.value
    except Exception as exc:
        scores["context_recall"] = None
        print(f"    context_recall FAILED: {exc}")

    return scores


def format_score(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "n/a"


async def main_async() -> None:
    api_key = getpass.getpass("Enter your Element Gateway API key: ")
    embedding_client, generation_client = rp.build_clients(api_key)

    # rag_pipeline.py's Chroma path is absolute (fixed to be __file__-relative),
    # so this resolves to the same persisted collection no matter which
    # directory this script is run from.
    collection = rp.setup_chroma()
    if collection.count() == 0:
        raise RuntimeError(
            f"Chroma collection '{rp.COLLECTION_NAME}' at {rp.CHROMA_DB_PATH} is empty. "
            "Run rag_pipeline.py first so it indexes the documents, then re-run this script."
        )

    async_generation_client, async_embedding_client = build_async_judge_clients(api_key)
    judge_llm = llm_factory(JUDGE_MODEL, client=async_generation_client)
    # AnswerRelevancy calls aembed_text() internally, which — like agenerate() —
    # rejects sync clients, so this needs the async embedding client too.
    judge_embeddings = OpenAIEmbeddings(client=async_embedding_client, model=rp.EMBEDDING_DEPLOYMENT)

    metrics = (
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecisionAtK(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    )

    dataset = load_reference_dataset()
    rows_out = []

    for i, row in enumerate(dataset, 1):
        question = row["question"]
        print(f"[{i}/{len(dataset)}] {question}")

        retrieved = rp.retrieve(question, collection, embedding_client)
        retrieved_contexts = [text for text, _score in retrieved]
        answer = rp.generate_answer(question, retrieved, generation_client)

        scores = await score_row(row, retrieved_contexts, answer, metrics)
        print(
            "    "
            + "  ".join(f"{name}={format_score(scores[name])}" for name in METRIC_NAMES)
        )

        rows_out.append(
            {
                "question": question,
                "ground_truth": row["ground_truth"],
                "answer": answer,
                "retrieved_contexts": retrieved_contexts,
                "scores": scores,
            }
        )

    averages = {}
    for name in METRIC_NAMES:
        values = [r["scores"][name] for r in rows_out if isinstance(r["scores"][name], (int, float))]
        averages[name] = sum(values) / len(values) if values else None

    print("\n" + "=" * 60)
    print("AVERAGE SCORES")
    print("=" * 60)
    for name in METRIC_NAMES:
        print(f"  {name:<20} {format_score(averages[name])}")

    with open(RESULTS_PATH, "w") as f:
        json.dump({"rows": rows_out, "averages": averages}, f, indent=2)
    print(f"\nFull results saved to: {RESULTS_PATH}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
