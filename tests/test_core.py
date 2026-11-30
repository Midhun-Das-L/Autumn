import asyncio
import io

import pytest

from app.ingest import Page, UnsupportedFile, chunk_pages, guess_title, parse_document
from app.llm import DemoAnswerer, Turn, build_messages, used_citations
from app.retrieval import BM25Index, IndexedChunk, build_query, is_small_talk, tokenize
from app.store import PUBLIC, Store


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Why do the Leaves turn RED?") == ["leaf", "turn", "red"]
    assert tokenize("carried policies") == ["carry", "policy"]


def test_parse_and_chunk_markdown_keeps_sections():
    text = "# Handbook\n\n## Vacation\n\n" + ("Employees get 25 days of vacation. " * 40) + "\n\n## Sick leave\n\nTen days per year."
    pages = parse_document("handbook.md", text.encode())
    chunks = chunk_pages(pages, chunk_chars=400, overlap=80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 600 for c in chunks)
    assert {c.section for c in chunks} >= {"Vacation", "Sick leave"}
    assert chunks[-1].section == "Sick leave"
    assert guess_title("handbook.md", pages) == "Handbook"


def test_parse_docx_and_html():
    import docx

    d = docx.Document()
    d.add_heading("Quarterly Report", level=1)
    d.add_paragraph("Revenue grew by 12 percent.")
    buf = io.BytesIO()
    d.save(buf)
    pages = parse_document("report.docx", buf.getvalue())
    assert "# Quarterly Report" in pages[0].text and "12 percent" in pages[0].text

    html = b"<html><style>.x{}</style><h1>Title</h1><p>Hello <b>world</b></p><script>bad()</script></html>"
    page = parse_document("page.html", html)[0]
    assert "# Title" in page.text and "Hello world" in page.text and "bad()" not in page.text


def test_unsupported_and_empty_files():
    with pytest.raises(UnsupportedFile):
        parse_document("virus.exe", b"MZ")
    with pytest.raises(UnsupportedFile):
        parse_document("empty.txt", b"   \n  ")


def _index(texts):
    from collections import Counter

    chunks = [IndexedChunk(i, i // 2, f"Doc {i // 2}", 1, "", t, Counter(tokenize(t)), len(tokenize(t))) for i, t in enumerate(texts)]
    return BM25Index(chunks)


def test_bm25_ranks_relevant_chunk_first_and_filters_docs():
    idx = _index([
        "Red leaves come from anthocyanins produced in autumn.",
        "Yellow leaves come from carotenoids.",
        "Employees receive 25 vacation days per year.",
        "The office is open on weekdays.",
    ])
    hits = idx.search(build_query("why are leaves red", []), top_k=3)
    assert hits[0].chunk.id == 0
    hits = idx.search(build_query("vacation days", []), top_k=3, doc_ids={1})
    assert [h.chunk.id for h in hits] == [2]


def test_follow_up_queries_borrow_context():
    q = build_query("can they carry them over?", ["how many vacation days do employees get"])
    assert "carry" in q and "vacation" in q and q["vacation"] < q["carry"]
    assert "vacation" not in build_query("what is the parental leave policy for new parents", ["vacation days"])


def test_small_talk_detection():
    assert is_small_talk("hello!") and is_small_talk("thanks") and not is_small_talk("hello, what is the leave policy?")


def test_build_messages_alternates_roles_and_embeds_sources():
    idx = _index(["Alpha beta gamma.", "Delta epsilon."])
    hits = idx.search({"alpha": 1.0}, 2)
    msgs = build_messages([Turn("assistant", "orphan"), Turn("user", "hi"), Turn("assistant", "hello")], "alpha?", hits)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert '<source id="1"' in msgs[-1]["content"] and "<question>" in msgs[-1]["content"]
    assert used_citations("See [1] and [2][9].", 2) == [1, 2]


def test_demo_answerer_cites_sources():
    idx = _index(["Project Falcon launches on 12 March 2027 with a large budget.", "Unrelated text about gardening and soil."])
    q = "When does Project Falcon launch?"
    hits = idx.search(build_query(q, []), 3)

    async def collect():
        return "".join([t async for t in DemoAnswerer().stream([], q, hits)])

    text = asyncio.run(collect())
    assert "12 March 2027" in text and "[1]" in text


def test_store_workspace_isolation():
    st = Store(":memory:")
    chunk = {"index": 0, "page": 1, "section": "", "text": "secret plans for the moon base"}
    pub = st.add_document(PUBLIC, "Sample", "sample.md", None, 10, 1, [{**chunk, "text": "public moon facts"}])
    mine = st.add_document("alice12345", "Mine", "mine.md", None, 10, 1, [chunk])
    assert {d["id"] for d in st.list_documents("alice12345")} == {pub["id"], mine["id"]}
    assert {d["id"] for d in st.list_documents("bob1234567")} == {pub["id"]}
    assert len(st.index_for("bob1234567").search({"secret": 1.0}, 5)) == 0
    assert not st.delete_document("bob1234567", mine["id"])
    assert not st.delete_document("alice12345", pub["id"])
    assert st.delete_document("alice12345", mine["id"])
