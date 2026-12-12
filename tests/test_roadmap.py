from datetime import date

import pytest
import yaml
from fastapi.testclient import TestClient

from webapp.app import accounts, main, roadmap

EDITOR = "editor@example.com"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("ASCULTO_DB", str(tmp_path_factory.mktemp("db") / "roadmap.db"))
    with TestClient(main.app) as c:
        _signin(c, EDITOR)
        me = accounts.user_for_token(c.cookies.get(accounts.SESSION_COOKIE))
        mp.setenv("ASCULTO_ROADMAP_EDITORS", roadmap.editor_key(me))
        c.cookies.clear()
        yield c
    mp.undo()


def _signin(client, email):
    client.cookies.clear()
    r = client.post("/register", data={"email": email, "password": "correct horse"}, follow_redirects=False)
    if r.status_code != 303:
        r = client.post("/login", data={"email": email, "password": "correct horse"}, follow_redirects=False)
    assert r.status_code == 303


def _write(tmp_path, data):
    p = tmp_path / "rm.yaml"
    p.write_text(yaml.safe_dump(data))
    return str(p)


def test_canonical_roadmap_is_valid():
    nodes, edges, gates, problems = roadmap.validate(roadmap.load())
    assert problems == []
    assert {n["kind"] for n in nodes} >= {"phase", "workstream", "decision", "gate"}
    assert all(e["type"] in roadmap.EDGE_TYPES for e in edges)


def test_docs_roadmap_up_to_date():
    from scripts import render_roadmap
    with open(render_roadmap.OUT, encoding="utf-8") as f:
        assert f.read() == render_roadmap.render()


def test_validation_reports_malformed_entries(tmp_path):
    path = _write(tmp_path, {
        "nodes": [
            {"id": "a", "kind": "phase", "title": "A"},
            {"id": "a", "kind": "phase", "title": "dup"},
            {"id": "b", "kind": "nonsense", "title": "B"},
            {"id": "w", "kind": "phase", "title": "W", "window": "2027"},
            {"id": "c", "kind": "workstream", "title": "C", "scaffold_pct": 140, "parent": "zz",
             "evidence": [{"label": "Guess", "text": "x"}]},
        ],
        "edges": [{"source": "a", "target": "missing", "type": "depends_on"},
                  {"source": "a", "target": "c", "type": "likes"}],
    })
    nodes, edges, _, problems = roadmap.validate(roadmap.load(path))
    text = "\n".join(problems)
    for needle in ("duplicate id", "unknown kind", "scaffold_pct", "unknown parent", "evidence needs", "unknown node",
                   "unknown type", "window must be"):
        assert needle in text
    assert [n["id"] for n in nodes] == ["a", "w", "c"] and edges == []


def test_cycle_detected(tmp_path):
    path = _write(tmp_path, {"nodes": [{"id": "a", "kind": "phase", "title": "A"}, {"id": "b", "kind": "phase", "title": "B"}],
                             "edges": [{"source": "a", "target": "b", "type": "depends_on"},
                                       {"source": "b", "target": "a", "type": "blocks"}]})
    assert any("cycle" in p for p in roadmap.validate(roadmap.load(path))[3])


def test_sentinel_findings(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCULTO_DB", str(tmp_path / "s.db"))
    path = _write(tmp_path, {
        "nodes": [
            {"id": "p", "kind": "phase", "title": "P", "status": "in_progress", "window": {"start": "2020-01-01", "end": "2020-06-01"}},
            {"id": "d", "kind": "decision", "title": "Pick host", "status": "open", "parent": "p"},
            {"id": "w", "kind": "workstream", "title": "W", "status": "complete", "parent": "p", "scaffold_pct": 50,
             "exit_status": "passed", "gate": "g"},
        ],
        "edges": [{"source": "d", "target": "w", "type": "blocks"}],
        "gates": [{"id": "g", "check": "no_such_check"}],
    })
    s = roadmap.build(path, today=date(2026, 12, 7))["sentinel"]
    msgs = [(f["severity"], f["node"], f["message"]) for f in s["findings"]]
    assert ("critical", "w", "Marked complete without evidence.") in msgs
    assert any(sev == "warning" and n == "w" and "scaffold below" in m for sev, n, m in msgs)
    assert any(sev == "critical" and n == "w" and "live gate fails" in m for sev, n, m in msgs)
    assert any(n == "p" and "Window ended" in m for _, n, m in msgs)
    assert any(n == "w" and "decision 'Pick host' is open" in m for _, n, m in msgs)
    assert s["counts"]["critical"] >= 2


def test_unavailable_store_reported_not_raised(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("ASCULTO_DB", str(blocker / "sub" / "db.sqlite"))  # parent is a file
    g = roadmap.build()
    assert any(f["message"] == "Activity store unavailable." for f in g["sentinel"]["findings"])
    assert not next(r for r in g["readiness"] if r["id"] == "g-db")["pass"]


def test_read_only_db_fails_write_gate(tmp_path, monkeypatch):
    import os
    import stat
    db = tmp_path / "ro.db"
    monkeypatch.setenv("ASCULTO_DB", str(db))
    roadmap.list_activity()
    db.chmod(stat.S_IRUSR)
    try:
        if os.access(db, os.W_OK):
            pytest.skip("running as a user that ignores file permissions")
        assert roadmap._check_db()[0] is False
    finally:
        db.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_editor_key_binds_one_account():
    a = {"id": 7, "email": "e@x.org", "created_at": "2026-12-08T00:00:00+00:00"}
    reused_id = dict(a, created_at="2026-12-09T00:00:00+00:00")
    assert roadmap.editor_key(a) != roadmap.editor_key(reused_id)
    assert roadmap.editor_key(a) != roadmap.editor_key(dict(a, email="f@x.org"))


def test_phase_rollup(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCULTO_DB", str(tmp_path / "r.db"))
    path = _write(tmp_path, {"nodes": [
        {"id": "p", "kind": "phase", "title": "P"},
        {"id": "a", "kind": "workstream", "title": "A", "parent": "p", "scaffold_pct": 20},
        {"id": "b", "kind": "workstream", "title": "B", "parent": "p", "scaffold_pct": 80}]})
    p = next(n for n in roadmap.build(path)["nodes"] if n["id"] == "p")
    assert p["scaffold_pct"] == 50 and p["scaffold_rollup"]


@pytest.mark.parametrize("details", [[1], {"x": float("nan")}, {"x": "a\x00b"}, {"x": "y" * 5000}, {1: "a"}])
def test_details_rejected(details):
    with pytest.raises(ValueError):
        roadmap.validate_details(details)


def test_page_and_read_endpoints(client):
    client.cookies.clear()
    r = client.get("/roadmap")
    assert r.status_code == 200 and "Stage 1" in r.text and "Sentinel" in r.text
    g = client.get("/api/roadmap").json()
    assert g["phase_order"][0] == "p0-poc" and g["summary"]["gates_total"] == len(g["readiness"])
    assert "counts" in client.get("/api/roadmap/sentinel").json()
    assert isinstance(client.get("/api/roadmap/readiness").json(), list)
    assert client.get("/api/roadmap/activity").status_code == 401


def test_activity_permissions_and_append_only(client):
    _signin(client, "viewer@example.com")
    assert client.get("/api/roadmap/activity").status_code == 200
    assert client.post("/api/roadmap/activity", json={"type": "note", "text": "hi"}).status_code == 403
    assert "editor key" in client.get("/roadmap").text

    _signin(client, EDITOR)
    assert "rm-form" in client.get("/roadmap").text
    bad = client.post("/api/roadmap/activity", json={"type": "nope", "text": "x"})
    assert bad.status_code == 400
    assert client.post("/api/roadmap/activity", json={"type": "note", "text": "x", "node": "ghost"}).status_code == 400
    assert client.post("/api/roadmap/activity", json={"type": "note", "text": "x"},
                       headers={"origin": "https://evil.example"}).status_code == 403
    r = client.post("/api/roadmap/activity",
                    json={"type": "evidence", "node": "ws-retrain", "text": "Cluster split drafted",
                          "details": {"link": "https://github.com/Tnzr/VitalSense-ai"}})
    assert r.status_code == 201 and r.json()["persistence"] == "sqlite" and r.json()["actor"] == EDITOR
    client.post("/api/roadmap/activity", json={"type": "note", "text": "second"})
    items = client.get("/api/roadmap/activity").json()
    assert [i["text"] for i in items[:2]] == ["second", "Cluster split drafted"]
    assert client.get("/api/roadmap/activity", params={"node": "ws-retrain"}).json()[0]["type"] == "evidence"
    assert client.get("/api/roadmap/activity", params={"q": "second"}).json()[0]["text"] == "second"
    # no update or delete routes exist for activity
    assert client.delete("/api/roadmap/activity").status_code == 405
