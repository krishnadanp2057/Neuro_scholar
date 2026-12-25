import json
from pathlib import Path

from evaluation.ragas_eval import METRIC_NAMES, summarize, table, to_sample


def test_questions_file_is_complete():
    qs = json.loads((Path("evaluation") / "questions.json").read_text())
    assert len(qs) == 30 and len({q["id"] for q in qs}) == 30
    assert all(q["reference"] and q["expected_terms"] for q in qs)


def test_sample_uses_context_the_writer_saw():
    s = to_sample({"question": "q", "reference": "r"},
                  {"answer": "a", "evidence": [{"abstract": "abs", "context": "ctx"}, {"abstract": "only abs"}]})
    assert s["retrieved_contexts"] == ["ctx", "only abs"] and s["reference"] == "r"


def test_summary_ignores_nan_and_renders_table():
    rows = [{"faithfulness": 1.0, "answer_relevancy": float("nan"), "context_precision": 0.5, "context_recall": None}]
    s = summarize(rows)
    assert s["faithfulness"] == 1.0 and s["answer_relevancy"] is None
    assert "| full |" in table({"full": s}) and all(m in table({"full": s}) for m in METRIC_NAMES)
