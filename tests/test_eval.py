import json
from pathlib import Path

from evaluation import run_eval
from neuroscholar.cache import PaperCache
from neuroscholar.config import Settings
from neuroscholar.graph import ResearchAgent
from neuroscholar.llm import LLMClient
from tests.fakes import FakeChat, make_searchers
from langchain_core.messages import AIMessage


class FakeJudge:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return AIMessage(content=self.reply, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})


def test_metric_functions():
    assert run_eval.term_coverage("Sleep and the Hippocampus", ["sleep", "hippocamp", "dopamine"]) == 2 / 3
    assert run_eval.citation_validity("a [1] b [2, 9]", 3) == 2 / 3
    assert run_eval.citation_validity("no citations", 3) == 0.0
    ok = LLMClient(chat=FakeJudge('{"total": 4, "supported": 3}'))
    assert run_eval.faithfulness(ok, "draft", [{"title": "t", "abstract": "a", "authors": ""}]) == 0.75
    bad = LLMClient(chat=FakeJudge("garbage"))
    assert run_eval.faithfulness(bad, "draft", [{"title": "t", "abstract": "a"}]) is None
    assert run_eval.faithfulness(ok, "", []) is None


def test_questions_file_is_valid():
    items = json.loads((Path(run_eval.HERE) / "questions.json").read_text())
    assert len(items) >= 10
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["question"].endswith("?") and i["expected_terms"] for i in items)


def test_both_modes_run_end_to_end_with_fakes(tmp_path):
    settings = Settings()
    searchers = make_searchers()
    questions = json.loads((Path(run_eval.HERE) / "questions.json").read_text())[:2]
    questions[0]["question"] = "How does sleep affect hippocampal memory consolidation?"
    questions[1]["question"] = "How do sleep spindles relate to memory retention?"
    judge = LLMClient(chat=FakeJudge('{"total": 5, "supported": 5}'))

    result = run_eval.evaluate(
        ["baseline", "agentic"], questions,
        make_agent=lambda: ResearchAgent(LLMClient(chat=FakeChat()), searchers, PaperCache(":memory:"), settings),
        make_baseline_llm=lambda: LLMClient(chat=FakeChat()),
        searchers=searchers, settings=settings, judge=judge)

    base, agent = result["summary"]["baseline"], result["summary"]["agentic"]
    assert base["n"] == agent["n"] == 2
    assert base["faithfulness"] == agent["faithfulness"] == 1.0
    assert base["citation_validity"] == agent["citation_validity"] == 1.0
    assert agent["tokens"] > base["tokens"]                      # the agent costs more - and the table shows it
    table = run_eval.markdown_table(result["summary"])
    assert table.count("\n") == 3 and "| agentic |" in table and "| baseline |" in table
