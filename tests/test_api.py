import json
import urllib.error
import urllib.request
import uuid

WS = {"X-Workspace": "pytest-" + uuid.uuid4().hex[:12]}


def call(base, path, method="GET", body=None, headers=WS, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            payload = r.read().decode()
            return r.status, (payload if raw else json.loads(payload))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "null")


def upload(base, name, content: bytes):
    boundary = "----autumn" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{name}\"\r\n"
        f"Content-Type: text/plain\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(base + "/api/documents", data=body, method="POST",
                                 headers={**WS, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        ev = next((l[6:].strip() for l in block.splitlines() if l.startswith("event:")), None)
        data = "".join(l[5:].strip() for l in block.splitlines() if l.startswith("data:"))
        if ev and data:
            events.append((ev, json.loads(data)))
    return events


def test_health_and_config(server_url):
    status, health = call(server_url, "/api/health")
    assert status == 200 and health["ok"] and health["documents"] >= 3
    status, cfg = call(server_url, "/api/config")
    assert cfg["demo_mode"] is True and ".pdf" in cfg["extensions"]


def test_workspace_header_required(server_url):
    status, _ = call(server_url, "/api/documents", headers={})
    assert status == 400


def test_upload_chat_with_citations_and_export(server_url):
    res = upload(server_url, "falcon.md", b"# Project Falcon\n\n## Team\n\nThe lead engineer of Project Falcon is Priya Nair.")
    assert res["errors"] == [] and res["documents"][0]["title"] == "Project Falcon"
    doc_id = res["documents"][0]["id"]

    status, conv = call(server_url, "/api/conversations", "POST", {"doc_ids": [doc_id]})
    assert status == 200 and conv["title"] == "New chat"

    status, text = call(server_url, f"/api/conversations/{conv['id']}/messages", "POST",
                        {"content": "Who is the lead engineer of Project Falcon?"}, raw=True)
    events = parse_sse(text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "done" and "token" in kinds
    sources = events[0][1]["sources"]
    assert sources and all(s["doc_id"] == doc_id for s in sources)
    done = events[-1][1]
    assert "Priya Nair" in done["message"]["content"]
    assert done["message"]["sources"][0]["cited"] is True
    assert done["conversation"]["title"].startswith("Who is the lead engineer")

    status, chunk = call(server_url, f"/api/chunks/{sources[0]['chunk_id']}")
    assert status == 200 and "Priya Nair" in chunk["text"]

    msg_id = done["message"]["id"]
    assert call(server_url, f"/api/messages/{msg_id}/feedback", "POST", {"value": 1})[0] == 200

    status, regen = call(server_url, f"/api/conversations/{conv['id']}/regenerate", "POST", raw=True)
    assert parse_sse(regen)[-1][0] == "done"
    status, full = call(server_url, f"/api/conversations/{conv['id']}")
    assert [m["role"] for m in full["messages"]] == ["user", "assistant"]

    status, md = call(server_url, f"/api/conversations/{conv['id']}/export", raw=True)
    assert "# Who is the lead engineer" in md and "Priya Nair" in md

    # other workspaces can't see this conversation or document
    other = {"X-Workspace": "intruder-" + uuid.uuid4().hex[:8]}
    assert call(server_url, f"/api/conversations/{conv['id']}", headers=other)[0] == 404
    assert call(server_url, f"/api/chunks/{sources[0]['chunk_id']}", headers=other)[0] == 404

    assert call(server_url, f"/api/documents/{doc_id}", "DELETE")[0] == 200
    assert call(server_url, f"/api/conversations/{conv['id']}", "DELETE")[0] == 200


def test_validation_errors(server_url):
    status, conv = call(server_url, "/api/conversations", "POST", {})
    assert call(server_url, f"/api/conversations/{conv['id']}/messages", "POST", {"content": ""})[0] == 422
    assert call(server_url, "/api/conversations/doesnotexist")[0] == 404


def test_frontend_served(server_url):
    with urllib.request.urlopen(server_url + "/") as r:
        assert b"Autumn" in r.read()
