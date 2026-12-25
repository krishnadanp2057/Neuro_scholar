"""Ragas + LangSmith evaluation with on/off switches (ablation).

    python -m evaluation.ragas_eval --variants full,no_mmr,no_compression,no_routing --limit 10

Metrics: faithfulness, answer_relevancy, context_precision, context_recall (Ragas).
Context for Ragas is the exact text the writer saw. ``reference`` answers in questions.json were drafted
by an AI: read them and set "reference_reviewed": true. Context recall is only as good as they are.

Free tiers: Ragas makes many LLM calls. Use --limit 5 first and --pause to slow down.
LangSmith: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env to trace every run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).parent
VARIANTS = {
    "full": {},
    "no_mmr": {"use_mmr": False},
    "no_compression": {"use_compression": False},
    "no_routing": {"use_routing": False},
    "no_fulltext": {"use_fulltext": False},
    "reranker": {"use_reranker": True},
    "dense": {"use_dense": True},
}
METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def to_sample(item: dict, state: dict) -> dict:
    contexts = [e.get("context") or e["abstract"] for e in state.get("evidence", [])]
    return {"user_input": item["question"], "response": state.get("answer", ""),
            "retrieved_contexts": contexts, "reference": item["reference"]}


def build_metrics(llm_wrapper, emb_wrapper):
    from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall,
                               ResponseRelevancy)
    return [Faithfulness(llm=llm_wrapper), ResponseRelevancy(llm=llm_wrapper, embeddings=emb_wrapper),
            LLMContextPrecisionWithReference(llm=llm_wrapper), LLMContextRecall(llm=llm_wrapper)]


class LocalEmbeddings:
    """LangChain-style embeddings backed by fastembed (no API key)."""

    def __init__(self, model: str):
        from neuroscholar.embeddings import Embedder
        self._e = Embedder(model)

    def embed_documents(self, texts):
        return self._e.embed(list(texts)).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)

    async def aembed_query(self, text):
        return self.embed_query(text)


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for m in METRIC_NAMES:
        vals = [r[m] for r in rows if isinstance(r.get(m), (int, float)) and r[m] == r[m]]
        out[m] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def table(summaries: dict[str, dict]) -> str:
    cols = ["n", *METRIC_NAMES]
    lines = ["| variant | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, s in summaries.items():
        lines.append(f"| {name} | " + " | ".join("–" if s[c] is None else str(s[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="full")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (rate limits)")
    ap.add_argument("--judge-model", default="", help="model for Ragas (default: same as the agent)")
    args = ap.parse_args()

    from langchain_openai import ChatOpenAI  # noqa: F401  (ensures the provider package is present)
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig

    from neuroscholar import service
    from neuroscholar.cache import PaperCache
    from neuroscholar.config import Settings

    base = Settings.from_env()
    if not base.api_key:
        raise SystemExit(f"Set {base.key_env} in .env first.")
    questions = json.loads((HERE / "questions.json").read_text())[: args.limit]
    judge = service.LLMClient(api_key=base.api_key, model=args.judge_model or base.model,
                              provider=base.provider, base_url=base.base_url).chat
    metrics = build_metrics(LangchainLLMWrapper(judge), LangchainEmbeddingsWrapper(LocalEmbeddings(base.dense_model)))

    summaries, rows_by_variant = {}, {}
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if name not in VARIANTS:
            raise SystemExit(f"Unknown variant {name!r}. Choose from {', '.join(VARIANTS)}.")
        settings = base.with_overrides(**VARIANTS[name])
        cache = PaperCache(":memory:")                 # fresh cache per variant keeps runs comparable
        samples = []
        for item in questions:
            agent = service.make_agent(settings, settings.api_key, cache=cache)
            state = agent.run(item["question"])
            samples.append(to_sample(item, state))
            print(f"  [{name}] {item['id']} evidence={len(state.get('evidence', []))}")
            time.sleep(args.pause)
        samples = [s for s in samples if s["retrieved_contexts"]]
        result = evaluate(EvaluationDataset.from_list(samples), metrics=metrics,
                          run_config=RunConfig(max_workers=2, timeout=120), show_progress=False)
        rows = result.to_pandas().to_dict("records")
        rows_by_variant[name], summaries[name] = rows, summarize(rows)

    md = table(summaries)
    print("\n" + md)
    (HERE / "ragas_results.json").write_text(json.dumps(rows_by_variant, indent=2, default=str))
    (HERE / "RAGAS_RESULTS.md").write_text("# Ragas results\n\n" + md + "\n")


if __name__ == "__main__":
    main()
