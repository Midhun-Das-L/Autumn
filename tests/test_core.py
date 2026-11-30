"""Unit tests for the index layer (01–05, 12) and the context layer (09–11)."""
import io

import numpy as np
import pytest

from app.context import ContextBlock, compress_block, pack, small_to_big
from app.embeddings import HashingEmbedder
from app.graph import GraphIndex, extract_graph
from app.ingest import Page, UnsupportedFile, build_hierarchy, guess_title, parse_document
from app.pipeline import Filters
from app.rerank import Candidate, FeatureReranker
from app.retrieval import BM25Index, IndexedChunk, build_query, is_small_talk, reciprocal_rank_fusion, tokenize
from app.store import PUBLIC, Store
from app.vectorstore import VectorIndex


# ----------------------------------------------------------------- 01 chunking
def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Why do the Leaves turn RED?") == ["leaf", "turn", "red"]
    assert tokenize("carried policies") == ["carry", "policy"]


def test_hierarchy_parents_contain_children_and_keep_sections():
    text = "# Handbook\n\n## Vacation\n\n" + ("Employees get 25 days of vacation each year. " * 60) + "\n\n## Sick leave\n\nTen days per year."
    parents = build_hierarchy(parse_document("h.md", text.encode()), parent_chars=800, child_chars=300, child_overlap=60)
    assert len(parents) >= 3
    assert all(len(p.text) <= 900 for p in parents)
    for p in parents:
        assert p.children and all(len(c.text) <= 360 for c in p.children)
        assert all(c.section == p.section for c in p.children)
    assert parents[-1].section == "Sick leave"
    # overlap: consecutive children of a long parent share text
    kids = parents[0].children
    assert len(kids) > 1 and kids[0].text.split(". ")[-1][:20] in kids[1].text


def test_parse_docx_html_and_rejects():
    import docx

    d = docx.Document()
    d.add_heading("Quarterly Report", level=1)
    d.add_paragraph("Revenue grew by 12 percent.")
    buf = io.BytesIO()
    d.save(buf)
    pages = parse_document("report.docx", buf.getvalue())
    assert "# Quarterly Report" in pages[0].text and guess_title("report.docx", pages) == "Quarterly Report"
    page = parse_document("p.html", b"<h1>T</h1><p>Hello <b>world</b></p><script>bad()</script>")[0]
    assert "Hello world" in page.text and "bad()" not in page.text
    with pytest.raises(UnsupportedFile):
        parse_document("virus.exe", b"MZ")
    with pytest.raises(UnsupportedFile):
        parse_document("empty.txt", b"  \n ")


# ----------------------------------------------------------------- 02 embeddings / 03 vector DB
def test_hashing_embeddings_are_normalised_and_similarity_tracks_overlap():
    e = HashingEmbedder()
    a, b, c = e.embed_documents(["vacation days for employees", "employee vacation day policy", "chlorophyll in leaves"])
    assert np.isclose(np.linalg.norm(a), 1.0, atol=1e-5)
    assert float(a @ b) > float(a @ c)


def test_vector_index_topk_allowlist_and_floor():
    e = HashingEmbedder()
    texts = ["red maple leaves", "parental leave policy", "yellow birch leaves", "office hours"]
    idx = VectorIndex([10, 11, 12, 13], e.embed_documents(texts))
    q = e.embed_query("red leaves")
    hits = idx.search(q, k=2)
    assert hits[0][0] == 10 and len(hits) == 2
    assert all(cid in {11, 13} for cid, _ in idx.search(q, k=4, allowed={11, 13}))
    assert idx.search(q, k=4, min_score=0.99) == []


# ----------------------------------------------------------------- 04 hybrid
def _bm25(texts):
    from collections import Counter

    chunks = [IndexedChunk(i, i // 2, f"Doc {i // 2}", 1, "", t, Counter(tokenize(t)), len(tokenize(t))) for i, t in enumerate(texts)]
    return BM25Index(chunks)


def test_bm25_and_rrf_fusion():
    idx = _bm25(["Red leaves come from anthocyanins.", "Yellow leaves come from carotenoids.", "Employees get 25 vacation days.", "Office hours."])
    assert idx.search(build_query("why are leaves red", []), 3)[0].chunk.id == 0
    fused = reciprocal_rank_fusion({"a": [(1, 9.0), (2, 5.0)], "b": [(2, 0.9), (3, 0.8)]}, k=60)
    assert fused[0][0] == 2  # appears in both lists
    assert fused[0][2] == {"a": 2, "b": 1}


def test_follow_up_and_light_terms():
    q = build_query("can they carry them over?", ["how many vacation days do employees get"])
    assert "vacation" in q and q["vacation"] < q["carry"]
    assert build_query("why do leaves turn red", [])["turn"] < 1.0
    assert is_small_talk("thanks!") and not is_small_talk("thanks, what is the leave policy?")


# ----------------------------------------------------------------- 05 metadata filters
def test_filters_by_doc_tag_type_and_date():
    docs = {
        1: {"tags": ["hr"], "filetype": "pdf", "created_at": 1_700_000_000},  # 2023-11-14
        2: {"tags": ["science"], "filetype": "md", "created_at": 1_800_000_000},  # 2027-01-15
    }
    assert Filters.from_dict({"tags": ["HR"]}).allowed_docs(docs) == {1}
    assert Filters.from_dict({"types": [".md"]}).allowed_docs(docs) == {2}
    assert Filters.from_dict({"after": "2025-01-01"}).allowed_docs(docs) == {2}
    assert Filters.from_dict({"before": "2023-11-14"}).allowed_docs(docs) == {1}
    assert Filters.from_dict({"doc_ids": [2], "tags": ["hr"]}).allowed_docs(docs) == set()
    assert not Filters().active()


# ----------------------------------------------------------------- 09 rerank
def test_feature_reranker_prefers_coverage_and_proximity():
    idf = {"parental": 2.0, "leave": 1.0, "apply": 1.5}
    cands = [
        Candidate(1, "Leave is great. Many words here about nothing. Parental matters too.", "", 1.0, section="Misc"),
        Candidate(2, "To apply for parental leave, notify your manager.", "", 0.5, section="Parental leave"),
    ]
    out = FeatureReranker(idf).score("how do I apply for parental leave", cands)
    assert out[0].chunk_id == 2 and out[0].features["coverage"] == 1.0


# ----------------------------------------------------------------- 10 small-to-big / 11 compression
def test_small_to_big_merges_children_of_one_parent_and_compression_saves_tokens():
    parent_text = ("Intro sentence about the company and its history. " * 6) + "Parental leave lasts 20 weeks. " + ("Unrelated note about parking spaces. " * 6)
    meta = {1: {"parent_id": 9, "doc_id": 1, "doc_title": "H", "section": "S", "page": 1, "text": "Parental leave lasts 20 weeks."},
            2: {"parent_id": 9, "doc_id": 1, "doc_title": "H", "section": "S", "page": 1, "text": "Intro sentence about the company"}}
    blocks = small_to_big([(1, 0.9), (2, 0.5)], meta, {9: {"text": parent_text}})
    assert len(blocks) == 1 and blocks[0].child_ids == [1, 2]
    packed, stats = pack(blocks, {"parental", "leave"}, 2000, compress=True)
    assert "Parental leave lasts 20 weeks." in packed[0].text
    assert stats["tokens_after"] < stats["tokens_before"] and "…" in packed[0].text
    _, raw = pack(small_to_big([(1, 0.9)], meta, {9: {"text": parent_text}}), set(), 2000, compress=False)
    assert raw["saved_pct"] == 0


# ----------------------------------------------------------------- 12 GraphRAG
def test_graph_extracts_entities_relations_and_retrieves_by_entity():
    texts = ["Project Falcon launches in March. The lead engineer of Project Falcon is Priya Nair.",
             "Priya Nair previously worked at Northwind Labs on Project Osprey.",
             "The cafeteria serves lunch daily."]
    g = extract_graph(texts)
    assert {"project falcon", "priya nair", "northwind lab"} <= set(g.entities)
    assert any({"priya nair", "project falcon"} == {a, b} for a, b, _ in g.edges)
    ents = [{"doc_id": 1, "norm": n, **e} for n, e in g.entities.items()]
    ments = [(n, i) for n, idxs in g.mentions.items() for i in idxs]
    edges = [{"a": a, "b": b, "relation": r, "weight": w} for (a, b, r), w in g.edges.items()]
    gi = GraphIndex(ents, ments, edges)
    ranked, sub = gi.search("What did Priya Nair work on before?")
    assert ranked and ranked[0][0] in (0, 1) and 2 not in dict(ranked)
    assert any(n["seed"] for n in sub["nodes"])


# ----------------------------------------------------------------- store
def test_store_workspace_isolation_and_index():
    st = Store(":memory:")
    e = HashingEmbedder()
    mk = lambda t: build_hierarchy([Page(1, t)])  # noqa: E731
    pub = st.add_document(PUBLIC, "Sample", "s.md", None, 10, 1, mk("public moon facts"), ["sample"], e)
    mine = st.add_document("alice12345", "Mine", "m.md", None, 10, 1, mk("secret plans for the moon base"), ["team-a"], e)
    assert {d["id"] for d in st.list_documents("alice12345")} == {pub["id"], mine["id"]}
    assert {d["id"] for d in st.list_documents("bob1234567")} == {pub["id"]}
    bob = st.index_for("bob1234567", e)
    assert len(bob.bm25.search({"secret": 1.0}, 5)) == 0 and len(bob.vectors) == 1
    assert not st.delete_document("bob1234567", mine["id"]) and not st.delete_document("alice12345", pub["id"])
    assert st.set_tags("alice12345", mine["id"], ["x"])["tags"] == ["x"]
    assert st.delete_document("alice12345", mine["id"])
