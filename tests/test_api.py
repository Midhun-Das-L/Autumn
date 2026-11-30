"""End-to-end API tests: a real server, real SSE parsing, every pipeline stage."""
import json
import urllib.error
import urllib.request
import uuid

WS = {"X-Workspace": "pytest-" + uuid.uuid4().hex[:12]}
ADMIN = {"Authorization": "Bearer test-admin-token-1234567890"}


def call(base, path, method="GET", body=None, headers=WS, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            payload = r.read().decode()
            return r.status, (payload if raw else json.loads(payload))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "null")


def upload(base, name, content: bytes, tags=""):
    b = "----autumn" + uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"tags\"\r\n\r\n{tags}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{name}\"\r\nContent-Type: text/plain\r\n\r\n").encode()
    body += content + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(base + "/api/documents", data=body, method="POST",
                                 headers={**WS, "Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        ev = next((l[6:].strip() for l in block.splitlines() if l.startswith("event:")), None)
        data = "".join(l[5:].strip() for l in block.splitlines() if l.startswith("data:"))
        if ev and data:
            out.append((ev, json.loads(data)))
    return out


def ask(base, conv_id, content, **extra):
    status, text = call(base, f"/api/conversations/{conv_id}/messages", "POST", {"content": content, **extra}, raw=True)
    assert status == 200
    return sse(text)


FALCON = (b"# Project Falcon Brief\n\n## Team\n\nThe lead engineer of Project Falcon is Priya Nair. "
          b"Priya Nair reports to Omar Haddad, who runs Northwind Labs.\n\n## Timeline\n\n"
          b"Project Falcon launches on 12 March 2027. Beta testing starts in January 2027.")


def test_health_config_pipeline_never_leak_secrets(server_url):
    status, health = call(server_url, "/api/health")
    assert status == 200 and health["documents"] >= 3 and health["entities"] > 0
    _, cfg = call(server_url, "/api/config")
    assert cfg["secrets"] == {"anthropic": False, "voyage": False, "admin": True}
    assert "test-admin-token" not in json.dumps(cfg)
    _, info = call(server_url, "/api/pipeline")
    assert [t["number"] for t in info["techniques"]] == [f"{i:02d}" for i in range(1, 16)]
    assert all(t["implementation"] for t in info["techniques"])


def test_workspace_header_required(server_url):
    assert call(server_url, "/api/documents", headers={})[0] == 400


def test_full_pipeline_stream_with_citations_eval_and_export(server_url):
    res = upload(server_url, "falcon.md", FALCON, tags="Engineering, team-a")
    assert res["errors"] == []
    doc = res["documents"][0]
    assert doc["title"] == "Project Falcon Brief" and doc["tags"] == ["engineering", "team-a"] and doc["parents"] == 2

    status, conv = call(server_url, "/api/conversations", "POST", {})
    events = ask(server_url, conv["id"], "Who is the lead engineer of Project Falcon?",
                 filters={"tags": ["engineering"]})
    kinds = [e for e, _ in events]
    steps = [d["id"] for e, d in events if e == "step"]
    assert {"filter", "rewrite", "retrieve", "rerank"} <= set(steps)
    assert kinds.index("sources") < kinds.index("token") < kinds.index("eval") < kinds.index("done")
    sources = next(d for e, d in events if e == "sources")["sources"]
    assert sources and all(s["doc_id"] == doc["id"] for s in sources)  # tag filter applied
    assert "keyword" in sources[0]["retrievers"]
    ev = next(d for e, d in events if e == "eval")
    assert ev["faithfulness"]["score"] == 1.0 and 0 < ev["context_precision"] <= 1
    done = next(d for e, d in events if e == "done")
    assert "Priya Nair" in done["message"]["content"] and done["message"]["sources"][0]["cited"]
    assert done["message"]["meta"]["steps"] and done["message"]["meta"]["eval"]["faithfulness"]["score"] == 1.0
    assert "context" not in done["message"]["sources"][0]

    # follow-up → rewritten with context from the previous turn
    events = ask(server_url, conv["id"], "When does it launch?")
    rewrite = next(d for e, d in events if e == "step" and d["id"] == "rewrite")
    assert "falcon" in rewrite["detail"].lower() or "launch" in rewrite["detail"].lower()
    assert "12 March 2027" in next(d for e, d in events if e == "done")["message"]["content"]

    # source panel: child passage + its parent section (small-to-big)
    status, chunk = call(server_url, f"/api/chunks/{sources[0]['chunk_id']}")
    assert status == 200 and chunk["text"] in chunk["parent_text"]

    # graph view knows the entities
    _, graph = call(server_url, f"/api/graph?doc_ids={doc['id']}")
    labels = {n["label"] for n in graph["nodes"]}
    assert {"Project Falcon", "Priya Nair"} <= labels and graph["edges"]

    # regenerate with techniques switched off via options
    status, text = call(server_url, f"/api/conversations/{conv['id']}/regenerate", "POST",
                        {"options": {"rerank": False, "hybrid": False, "evaluate": False}}, raw=True)
    regen = sse(text)
    assert "rerank" not in [d["id"] for e, d in regen if e == "step"] and "eval" not in [e for e, _ in regen]

    status, md = call(server_url, f"/api/conversations/{conv['id']}/export", raw=True)
    assert "Priya Nair" in md and "Sources" in md

    other = {"X-Workspace": "intruder-" + uuid.uuid4().hex[:8]}
    assert call(server_url, f"/api/conversations/{conv['id']}", headers=other)[0] == 404
    assert call(server_url, f"/api/chunks/{sources[0]['chunk_id']}", headers=other)[0] == 404
    assert call(server_url, f"/api/documents/{doc['id']}", "PATCH", {"tags": ["x"]})[1]["tags"] == ["x"]
    assert call(server_url, f"/api/documents/{doc['id']}", "DELETE")[0] == 200


def test_out_of_scope_and_small_talk_skip_sources(server_url):
    _, conv = call(server_url, "/api/conversations", "POST", {})
    events = ask(server_url, conv["id"], "Who won the 1998 football world cup?")
    assert next(d for e, d in events if e == "sources")["sources"] == []
    assert "couldn't find" in next(d for e, d in events if e == "done")["message"]["content"].lower()
    events = ask(server_url, conv["id"], "thanks!")
    assert [d["id"] for e, d in events if e == "step"] == ["plan"]


def test_decomposition_and_graph_steps_for_comparisons(server_url):
    _, conv = call(server_url, "/api/conversations", "POST", {})
    events = ask(server_url, conv["id"], "Compare sick leave and parental leave")
    dec = next(d for e, d in events if e == "step" and d["id"] == "decompose")
    assert "2 sub-questions" in dec["detail"]
    sections = {s["section"] for s in next(d for e, d in events if e == "sources")["sources"]}
    assert {"Sick leave", "Parental leave"} <= sections


def test_validation_and_admin(server_url):
    _, conv = call(server_url, "/api/conversations", "POST", {})
    assert call(server_url, f"/api/conversations/{conv['id']}/messages", "POST", {"content": ""})[0] == 422
    assert call(server_url, "/api/conversations/doesnotexist")[0] == 404
    assert call(server_url, "/api/admin/stats", headers={})[0] == 401
    assert call(server_url, "/api/admin/stats", headers={"Authorization": "Bearer wrong"})[0] == 401
    status, stats = call(server_url, "/api/admin/stats", headers=ADMIN)
    assert status == 200 and stats["secrets"]["AUTUMN_ADMIN_TOKEN"] == {"configured": True, "source": "environment"}
    assert "test-admin-token" not in json.dumps(stats)


def test_frontend_served(server_url):
    with urllib.request.urlopen(server_url + "/") as r:
        assert b"Autumn" in r.read()
