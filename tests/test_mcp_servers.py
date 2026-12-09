from scholarmind.mcp_servers.arxiv_server import build_query, normalize_arxiv_id, parse_feed, title_similarity
from scholarmind.mcp_servers.rag_server import chunk_text

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2210.03629v3</id>
    <published>2022-10-06T01:00:32Z</published>
    <title>ReAct: Synergizing Reasoning and
      Acting in Language Models</title>
    <summary>  While large language models have demonstrated impressive capabilities... </summary>
    <author><name>Shunyu Yao</name></author>
    <author><name>Jeffrey Zhao</name></author>
  </entry>
</feed>"""


def test_parse_feed():
    papers = parse_feed(ATOM)
    assert len(papers) == 1
    p = papers[0]
    assert p["arxiv_id"] == "2210.03629"
    assert p["title"] == "ReAct: Synergizing Reasoning and Acting in Language Models"
    assert p["authors"] == ["Shunyu Yao", "Jeffrey Zhao"]
    assert p["published"] == "2022-10-06"
    assert p["pdf_url"].endswith("2210.03629")


def test_normalize_and_query():
    assert normalize_arxiv_id("arXiv:2005.11401v4") == "2005.11401"
    assert normalize_arxiv_id("https://arxiv.org/abs/2106.09685") == "2106.09685"
    assert build_query("retrieval-augmented generation") == "all:retrieval-augmented AND all:generation"


def test_title_similarity():
    assert title_similarity("ReAct: synergizing reasoning", "ReAct: Synergizing Reasoning") == 1.0
    assert title_similarity("LoRA", "Attention Is All You Need") < 0.5


def test_chunk_text_overlap_and_coverage():
    text = " ".join(f"Phrase numéro {i}." for i in range(500))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0].startswith("Phrase numéro 0.")
    assert chunks[-1].endswith("Phrase numéro 499.")
    assert chunk_text("   ") == []
