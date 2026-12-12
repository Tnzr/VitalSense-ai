"""Smart roadmap: canonical YAML -> validated graph, live readiness gates,
append-only activity feed and a read-only Sentinel consistency report.

`roadmap/asculto.yaml` is the single source of truth; the /roadmap page,
docs/ROADMAP.md and ClickUp stage tasks are projections of it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import yaml

from . import accounts

REPO = accounts.REPO
ROADMAP_FILE = os.environ.get("ASCULTO_ROADMAP", os.path.join(REPO, "roadmap", "asculto.yaml"))

NODE_KINDS = ("phase", "submodule", "workstream", "decision", "artifact", "evidence", "gate")
EDGE_TYPES = ("depends_on", "informs", "blocks", "produces", "validates", "supersedes")
STATUSES = ("planned", "in_progress", "complete", "blocked", "open", "decided")
EXIT_STATUSES = ("pending", "passed", "blocked")
EVIDENCE_LABELS = ("Measured", "Estimated", "Projected", "Modeled")
ACTIVITY_TYPES = ("note", "progress", "evidence", "decision", "blocker")
MAX_DETAILS_BYTES = 4096
MAX_TEXT = 1000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS activity_events (
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  type TEXT NOT NULL,
  node TEXT NOT NULL DEFAULT '',
  actor TEXT NOT NULL,
  text TEXT NOT NULL,
  details TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS activity_ts ON activity_events(ts);
"""


# ---------------------------------------------------------------- loading
def _parse_date(value) -> Optional[date]:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def load(path: Optional[str] = None) -> Dict:
    with open(path or ROADMAP_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate(raw: Dict) -> Tuple[List[Dict], List[Dict], List[Dict], List[str]]:
    """Return (nodes, edges, gates, problems). Malformed items are dropped
    individually and reported, so one bad entry never hides the rest."""
    problems: List[str] = []
    nodes: List[Dict] = []
    seen = set()
    for i, n in enumerate(raw.get("nodes") or []):
        if not isinstance(n, dict) or not n.get("id") or not n.get("title"):
            problems.append(f"node #{i}: missing id or title")
            continue
        nid = str(n["id"])
        if nid in seen:
            problems.append(f"node {nid}: duplicate id")
            continue
        if n.get("kind") not in NODE_KINDS:
            problems.append(f"node {nid}: unknown kind {n.get('kind')!r}")
            continue
        node = dict(n, id=nid)
        node.setdefault("status", "planned")
        if node["status"] not in STATUSES:
            problems.append(f"node {nid}: unknown status {node['status']!r}")
            node["status"] = "planned"
        if node.get("exit_status") is not None and node["exit_status"] not in EXIT_STATUSES:
            problems.append(f"node {nid}: unknown exit_status {node['exit_status']!r}")
            node["exit_status"] = "pending"
        pct = node.get("scaffold_pct")
        if pct is not None and not (isinstance(pct, (int, float)) and 0 <= pct <= 100):
            problems.append(f"node {nid}: scaffold_pct must be 0-100")
            node["scaffold_pct"] = None
        ev = []
        for e in node.get("evidence") or []:
            if isinstance(e, dict) and e.get("label") in EVIDENCE_LABELS and e.get("text"):
                ev.append(e)
            else:
                problems.append(f"node {nid}: evidence needs a label in {EVIDENCE_LABELS} and text")
        node["evidence"] = ev
        win = node.get("window") or {}
        if not isinstance(win, dict):
            problems.append(f"node {nid}: window must be a mapping with start/end")
            win = {}
        node["start"] = _parse_date(win.get("start"))
        node["end"] = _parse_date(win.get("end"))
        seen.add(nid)
        nodes.append(node)

    for n in nodes:
        if n.get("parent") and n["parent"] not in seen:
            problems.append(f"node {n['id']}: unknown parent {n['parent']!r}")
            n["parent"] = None

    edges: List[Dict] = []
    for i, e in enumerate(raw.get("edges") or []):
        if not isinstance(e, dict):
            problems.append(f"edge #{i}: not a mapping")
            continue
        s, t, typ = e.get("source"), e.get("target"), e.get("type")
        if s not in seen or t not in seen:
            problems.append(f"edge #{i} {s}->{t}: unknown node")
        elif typ not in EDGE_TYPES:
            problems.append(f"edge #{i} {s}->{t}: unknown type {typ!r}")
        elif s == t:
            problems.append(f"edge #{i} {s}->{t}: self-loop")
        else:
            edges.append({"source": s, "target": t, "type": typ, "label": e.get("label", "")})

    gates: List[Dict] = []
    for i, g in enumerate(raw.get("gates") or []):
        if isinstance(g, dict) and g.get("id") and g.get("check"):
            gates.append(g)
        else:
            problems.append(f"gate #{i}: missing id or check")
    gate_ids = {g["id"] for g in gates}
    for n in nodes:
        if n.get("gate") and n["gate"] not in gate_ids:
            problems.append(f"node {n['id']}: unknown gate {n['gate']!r}")

    if _has_cycle(nodes, edges):
        problems.append("depends_on/blocks edges contain a cycle")
    return nodes, edges, gates, problems


def _has_cycle(nodes: List[Dict], edges: List[Dict]) -> bool:
    adj: Dict[str, List[str]] = {n["id"]: [] for n in nodes}
    for e in edges:
        if e["type"] in ("depends_on", "blocks"):
            adj[e["source"]].append(e["target"])
    state: Dict[str, int] = {}

    def visit(u: str) -> bool:
        state[u] = 1
        for v in adj[u]:
            if state.get(v) == 1 or (v not in state and visit(v)):
                return True
        state[u] = 2
        return False

    return any(u not in state and visit(u) for u in adj)


# ---------------------------------------------------------------- gates
def _check_heads_loaded() -> Tuple[bool, str]:
    from . import inference

    reg = inference.get_registry()
    have = reg.available()
    return len(have) >= 5, f"{len(have)} heads loaded: {', '.join(have) or 'none'}"


def _check_dataset() -> Tuple[bool, str]:
    from . import inference

    missing = [f for f in ("HS.csv", "LS.csv", "Mix.csv")
               if not os.path.isfile(os.path.join(inference.config.DATA_DIR, f))]
    return not missing, "HS/LS/Mix metadata found" if not missing else "missing " + ", ".join(missing) + " (run ./setup.sh)"


def _check_db() -> Tuple[bool, str]:
    try:
        with _conn() as con:
            # Real write probe, rolled back: BEGIN alone succeeds on read-only files.
            con.execute("INSERT INTO activity_events (ts, type, actor, text) VALUES ('', 'probe', '', '')")
            con.rollback()
        return True, "SQLite store writable"
    except (sqlite3.Error, OSError) as e:
        return False, f"database error: {e.__class__.__name__}"


def _check_legal() -> Tuple[bool, str]:
    need = ("PRIVACY_POLICY.md", "TERMS_OF_SERVICE.md", "COOKIE_POLICY.md", "DPA.md")
    missing = [f for f in need if not os.path.isfile(os.path.join(REPO, "legal", f))]
    return not missing, "all drafts present (counsel review pending)" if not missing else "missing: " + ", ".join(missing)


def _check_license() -> Tuple[bool, str]:
    ok = os.path.isfile(os.path.join(REPO, "LICENSE"))
    return ok, "LICENSE present" if ok else "LICENSE missing"


def _check_roadmap() -> Tuple[bool, str]:
    try:
        _, _, _, problems = validate(load())
    except (OSError, yaml.YAMLError) as e:
        return False, f"cannot load roadmap: {e.__class__.__name__}"
    return not problems, "valid" if not problems else f"{len(problems)} schema problem(s)"


CHECKS: Dict[str, Callable[[], Tuple[bool, str]]] = {
    "heads_loaded": _check_heads_loaded,
    "dataset_present": _check_dataset,
    "db_writable": _check_db,
    "legal_docs_present": _check_legal,
    "license_present": _check_license,
    "roadmap_valid": _check_roadmap,
}


def readiness(gates: List[Dict]) -> List[Dict]:
    out = []
    for g in gates:
        fn = CHECKS.get(g["check"])
        if fn is None:
            ok, detail = False, f"unknown check {g['check']!r}"
        else:
            try:
                ok, detail = fn()
            except Exception as e:  # a broken check reports, never crashes the page
                ok, detail = False, f"check failed: {e.__class__.__name__}"
        out.append({"id": g["id"], "title": g.get("title", g["id"]), "pass": bool(ok), "detail": detail})
    return out


# ---------------------------------------------------------------- assembly
def _rollup(nodes: List[Dict]) -> None:
    """Phases without their own scaffold_pct get the mean of their children."""
    kids: Dict[str, List[Dict]] = {}
    for n in nodes:
        if n.get("parent"):
            kids.setdefault(n["parent"], []).append(n)
    for n in nodes:
        n["children"] = [c["id"] for c in kids.get(n["id"], [])]
        if n.get("scaffold_pct") is None and n["kind"] == "phase":
            pcts = [c["scaffold_pct"] for c in kids.get(n["id"], []) if c.get("scaffold_pct") is not None]
            n["scaffold_pct"] = round(sum(pcts) / len(pcts)) if pcts else (100 if n["status"] == "complete" else 0)
            n["scaffold_rollup"] = True


def build(path: Optional[str] = None, today: Optional[date] = None) -> Dict:
    raw = load(path)
    nodes, edges, gates, problems = validate(raw)
    _rollup(nodes)
    base = raw.get("clickup_base", "")
    for n in nodes:
        n["clickup_url"] = base + n["clickup"] if n.get("clickup") and base else None
        n["depends_on"] = [e["source"] for e in edges if e["target"] == n["id"]]
        n["enables"] = [e["target"] for e in edges if e["source"] == n["id"]]
    gate_results = readiness(gates)
    phases = sorted([n for n in nodes if n["kind"] == "phase"], key=lambda n: (n["start"] or date.max, n["id"]))
    leaf = [n for n in nodes if n["kind"] in ("submodule", "workstream", "artifact")]
    done = sum(1 for n in leaf if n["status"] == "complete")
    summary = {
        "work_items": len(leaf),
        "complete": done,
        "exit_passed": sum(1 for n in leaf if n.get("exit_status") == "passed"),
        "open_decisions": sum(1 for n in nodes if n["kind"] == "decision" and n["status"] == "open"),
        "gates_passing": sum(1 for g in gate_results if g["pass"]),
        "gates_total": len(gate_results),
        "current_phase": next((p["id"] for p in phases if p["status"] == "in_progress"), None),
    }
    graph = {
        "topic": raw.get("topic", ""),
        "as_of": str(raw.get("as_of", "")),
        "nodes": nodes,
        "edges": edges,
        "phase_order": [p["id"] for p in phases],
        "readiness": gate_results,
        "schema_problems": problems,
        "summary": summary,
    }
    graph["sentinel"] = sentinel(graph, today=today)
    return graph


def sentinel(graph: Dict, today: Optional[date] = None) -> Dict:
    """Read-only consistency inspection. Never mutates roadmap state."""
    today = today or date.today()
    findings: List[Dict] = []
    add = lambda sev, node, msg, action: findings.append(  # noqa: E731
        {"severity": sev, "node": node, "message": msg, "action": action})
    by_id = {n["id"]: n for n in graph["nodes"]}
    gate_ok = {g["id"]: g for g in graph["readiness"]}

    for p in graph["schema_problems"]:
        add("critical", "", p, "Fix the roadmap YAML entry.")
    for n in graph["nodes"]:
        nid = n["id"]
        if n["status"] == "complete" and n["kind"] != "decision" and not n["evidence"]:
            add("critical", nid, "Marked complete without evidence.", "Add a PR, commit or document link, or reopen it.")
        if n.get("exit_status") == "passed" and (n.get("scaffold_pct") or 0) < 100:
            add("warning", nid, "Exit passed but scaffold below 100%.", "Check whether the scaffold value is stale.")
        if n.get("exit_status") == "passed" and not any(e["label"] == "Measured" for e in n["evidence"]):
            add("warning", nid, "Exit passed without Measured evidence.", "Attach a measured result.")
        g = gate_ok.get(n.get("gate") or "")
        if g and not g["pass"] and n["status"] == "complete":
            add("critical", nid, f"Complete, but its live gate fails: {g['detail']}.", "Restore the environment or reopen the node.")
        if n["kind"] == "phase" and n["status"] != "complete" and n.get("end") and n["end"] < today:
            add("warning", nid, f"Window ended {n['end']} but phase is {n['status']}.", "Re-plan the window or close the phase.")
        if n["kind"] == "phase" and n["status"] == "planned" and n.get("start") and n["start"] <= today:
            add("info", nid, f"Window started {n['start']} but phase is still planned.", "Move it to in progress if work began.")
        for dep in n["depends_on"]:
            d = by_id.get(dep)
            if d and n["status"] in ("in_progress", "complete") and d["kind"] == "decision" and d["status"] == "open":
                add("warning", nid, f"Proceeding while decision '{d['title']}' is open.", "Ask the owner to decide.")
            if d and n["status"] == "complete" and d["kind"] != "decision" and d["status"] not in ("complete",) \
                    and any(e["source"] == dep and e["target"] == nid and e["type"] in ("depends_on", "blocks")
                            for e in graph["edges"]):
                add("critical", nid, f"Complete before prerequisite '{d['title']}'.", "Check dependency order.")
        if n["kind"] in ("workstream", "submodule") and n["status"] != "complete" and not n.get("methodology") \
                and n.get("parent") == graph["summary"].get("current_phase"):
            add("info", nid, "Current-phase work item has no methodology.", "Write the smallest verifiable milestone.")
    for g in graph["readiness"]:
        if not g["pass"]:
            add("warning", g["id"], f"Readiness gate failing: {g['detail']}.", "Investigate before shipping.")
    try:
        with _conn() as con:
            con.execute("SELECT 1 FROM activity_events LIMIT 1")
    except (sqlite3.Error, OSError):
        add("critical", "", "Activity store unavailable.", "Check ASCULTO_DB path and permissions.")

    order = {"critical": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: order[f["severity"]])
    counts = {k: sum(1 for f in findings if f["severity"] == k) for k in order}
    return {"counts": counts, "findings": findings, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


# ---------------------------------------------------------------- activity
@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    path = accounts.db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _check_json(value, depth: int = 0) -> None:
    if depth > 5:
        raise ValueError("details nested too deeply")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("details keys must be strings")
            _check_json(k, depth + 1)
            _check_json(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _check_json(v, depth + 1)
    elif isinstance(value, str):
        if "\x00" in value:
            raise ValueError("details must not contain null bytes")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("details must not contain NaN or Infinity")
    elif not (value is None or isinstance(value, (bool, int))):
        raise ValueError("details values must be JSON types")


def validate_details(details) -> Dict:
    if details in (None, ""):
        return {}
    if not isinstance(details, dict):
        raise ValueError("details must be a JSON object")
    _check_json(details)
    if len(json.dumps(details, allow_nan=False)) > MAX_DETAILS_BYTES:
        raise ValueError(f"details exceed {MAX_DETAILS_BYTES} bytes")
    return details


def editor_key(user: Dict) -> str:
    """Fingerprint of one specific account (id + email + creation time).
    Not an email allowlist, because registration does not verify ownership, and
    not a bare id, because SQLite can reuse the id of a deleted account."""
    raw = f"{user['id']}|{user['email']}|{user['created_at']}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def editor_keys() -> List[str]:
    return [k.strip().lower() for k in os.environ.get("ASCULTO_ROADMAP_EDITORS", "").split(",") if k.strip()]


def can_edit(user: Optional[Dict]) -> bool:
    return bool(user) and editor_key(user) in editor_keys()


def append_activity(actor: str, type_: str, text: str, node: str = "", details=None,
                    known_nodes: Optional[set] = None) -> Dict:
    if type_ not in ACTIVITY_TYPES:
        raise ValueError(f"type must be one of {ACTIVITY_TYPES}")
    text = (text or "").strip()
    if not text or len(text) > MAX_TEXT or "\x00" in text:
        raise ValueError(f"text must be 1-{MAX_TEXT} characters")
    node = (node or "").strip()
    if node and known_nodes is not None and node not in known_nodes:
        raise ValueError("unknown roadmap node")
    clean = validate_details(details)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO activity_events (ts, type, node, actor, text, details) VALUES (?,?,?,?,?,?)",
            (ts, type_, node, actor, text, json.dumps(clean, allow_nan=False)))
        eid = cur.lastrowid
    return {"id": eid, "ts": ts, "type": type_, "node": node, "actor": actor, "text": text,
            "details": clean, "persistence": "sqlite"}


def list_activity(limit: int = 100, type_: str = "", node: str = "", actor: str = "", q: str = "") -> List[Dict]:
    sql, args = "SELECT * FROM activity_events WHERE 1=1", []
    for col, val in (("type", type_), ("node", node), ("actor", actor)):
        if val:
            sql += f" AND {col} = ?"
            args.append(val)
    if q:
        sql += " AND text LIKE ?"
        args.append(f"%{q}%")
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(max(1, min(int(limit), 500)))
    with _conn() as con:
        rows = con.execute(sql, args).fetchall()
    return [{"id": r["id"], "ts": r["ts"], "type": r["type"], "node": r["node"], "actor": r["actor"],
             "text": r["text"], "details": json.loads(r["details"] or "{}"), "persistence": "sqlite"} for r in rows]


# ---------------------------------------------------------------- projections
def to_mermaid(graph: Dict) -> str:
    shape = {"phase": ("[[", "]]"), "decision": ("{", "}"), "gate": ("{{", "}}"), "artifact": ("[/", "/]")}
    arrow = {"depends_on": "-->", "blocks": "-.->|blocks|", "informs": "-.->", "produces": "==>",
             "validates": "-->|validates|", "supersedes": "-.->|supersedes|"}
    lines = ["flowchart LR"]
    by_parent: Dict[str, List[Dict]] = {}
    for n in graph["nodes"]:
        by_parent.setdefault(n.get("parent") or "", []).append(n)

    def label(n):
        t = n["title"].replace('"', "'")
        pct = n.get("scaffold_pct")
        return f'"{t}' + (f"<br/>{pct}% · {n['status']}" if pct is not None else f"<br/>{n['status']}") + '"'

    for pid in graph["phase_order"]:
        p = next(n for n in graph["nodes"] if n["id"] == pid)
        lines.append(f'  subgraph {pid.replace("-", "_")}_lane["{p["title"]}"]')
        lo, hi = shape["phase"]
        lines.append(f"    {pid.replace('-', '_')}{lo}{label(p)}{hi}")
        for c in by_parent.get(pid, []):
            lo, hi = shape.get(c["kind"], ("[", "]"))
            lines.append(f"    {c['id'].replace('-', '_')}{lo}{label(c)}{hi}")
        lines.append("  end")
    for e in graph["edges"]:
        a = arrow[e["type"]]
        if e["label"] and "|" not in a:
            a = a + f"|{e['label']}|"
        lines.append(f"  {e['source'].replace('-', '_')} {a} {e['target'].replace('-', '_')}")
    for st, style in (("complete", "fill:#1f4d33,stroke:#55a868"), ("in_progress", "fill:#163a52,stroke:#4c72b0"),
                      ("open", "fill:#4a3a12,stroke:#e0a030")):
        ids = [n["id"].replace("-", "_") for n in graph["nodes"] if n["status"] == st]
        if ids:
            lines.append(f"  classDef {st} {style}")
            lines.append(f"  class {','.join(ids)} {st}")
    return "\n".join(lines)
