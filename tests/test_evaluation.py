import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import pytest  # noqa: E402
from conftest import PAPER  # noqa: E402
from deepeval.metrics.answer_relevancy.schema import Verdicts  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402

from evaluation.judge import LangChainJudge  # noqa: E402
from evaluation.metrics import CitationValidityMetric, ReferenceRecallMetric  # noqa: E402
from evaluation.run_deepeval import to_test_case  # noqa: E402


def make_case(answer, retrieved, expected):
    return LLMTestCase(input="q", actual_output=answer, metadata={"retrieved_ids": retrieved, "expected_ids": expected})


def test_citation_validity_detects_invented_ids():
    m = CitationValidityMetric()
    assert m.measure(make_case("A [arXiv:2005.11401] B [arXiv:9999.99999]", ["2005.11401"], [])) == 0.5
    assert not m.is_successful()
    assert m.measure(make_case("sans citation", ["2005.11401"], [])) == 0.0
    assert m.measure(make_case("[arXiv:2005.11401]", ["2005.11401"], [])) == 1.0


def test_reference_recall():
    m = ReferenceRecallMetric()
    assert m.measure(make_case("[arXiv:2308.08155]", [], ["2308.08155", "2308.00352"])) == 0.5
    assert m.is_successful()


def test_to_test_case_builds_metadata():
    ex = {"id": "q01", "question": "RAG ?", "expected_output": "...", "expected_arxiv_ids": ["2005.11401"]}
    result = {
        "mode": "multi",
        "answer": "Le RAG [arXiv:2005.11401]",
        "papers": [PAPER],
        "retrieval_context": ["x" * 5000],
        "latency_s": 3.2,
        "revisions": 0,
        "tools_called": [{"name": "search_papers"}, {"name": "search_papers"}, {"name": "query_documents"}],
    }
    tc = to_test_case(ex, result)
    assert [t.name for t in tc.tools_called] == ["search_papers", "query_documents"]
    assert len(tc.retrieval_context[0]) == 1500
    assert tc.metadata["cited_ids"] == ["2005.11401"]


@pytest.mark.asyncio
async def test_judge_coerces_json_to_schema():
    llm = GenericFakeChatModel(
        messages=iter(
            [
                '```json\n{"verdicts": [{"verdict": "yes", "reason": null}]}\n```',
                "réponse non JSON",
            ]
        )
    )
    judge = LangChainJudge(llm, "fake")
    out = await judge.a_generate("prompt", schema=Verdicts)
    assert isinstance(out, Verdicts) and out.verdicts[0].verdict == "yes"
    assert await judge.a_generate("prompt", schema=Verdicts) == "réponse non JSON"
