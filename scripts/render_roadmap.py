"""Validate roadmap/asculto.yaml and regenerate docs/ROADMAP.md (Mermaid + tables).

    python scripts/render_roadmap.py          # write docs/ROADMAP.md
    python scripts/render_roadmap.py --check  # exit 1 if invalid or out of date
"""
import os
import sys
from datetime import date

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from webapp.app import roadmap  # noqa: E402

OUT = os.path.join(REPO, "docs", "ROADMAP.md")


def render() -> str:
    raw = roadmap.load()
    nodes, edges, gates, problems = roadmap.validate(raw)
    if problems:
        raise SystemExit("roadmap invalid:\n  " + "\n  ".join(problems))
    roadmap._rollup(nodes)
    for n in nodes:
        n["depends_on"] = [e["source"] for e in edges if e["target"] == n["id"]]
    phases = sorted([n for n in nodes if n["kind"] == "phase"], key=lambda n: (n["start"] or date.max, n["id"]))
    graph = {"nodes": nodes, "edges": edges, "phase_order": [p["id"] for p in phases]}
    base = raw.get("clickup_base", "")
    out = [
        "# Asculto roadmap",
        "",
        f"Generated from `roadmap/asculto.yaml` (as of {raw.get('as_of')}) by `scripts/render_roadmap.py`; "
        "do not edit by hand. The live page with readiness gates, activity and Sentinel findings is `/roadmap`.",
        "",
        "**Built** = scaffold % (repository/document evidence exists). **Exit** = validated in real use. "
        "Educational and research use only; the FDA 510(k) track is planned, not completed.",
        "",
        "```mermaid",
        roadmap.to_mermaid(graph),
        "```",
        "",
    ]
    for p in phases:
        cost = f" · {p['cost']['text']} ({p['cost']['label']})" if p.get("cost") else ""
        cu = f" · [ClickUp]({base}{p['clickup']})" if p.get("clickup") else ""
        out += [f"## {p['title']}", "", f"{p['start']} → {p['end']} · {p['status']} · built {p['scaffold_pct']}%"
                f" · exit {p.get('exit_status') or 'pending'}{cost}{cu}", ""]
        out += ["| Item | Kind | Status | Built | Exit | Depends on |", "|---|---|---|---|---|---|"]
        for c in [n for n in nodes if n.get("parent") == p["id"]]:
            title = f"[{c['title']}]({base}{c['clickup']})" if c.get("clickup") else c["title"]
            pct = "" if c.get("scaffold_pct") is None else f"{c['scaffold_pct']}%"
            out.append(f"| {title} | {c['kind']} | {c['status']} | {pct} | {c.get('exit_status') or ''} | "
                       f"{', '.join(c['depends_on']) or '—'} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        current = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if current != text:
            raise SystemExit("docs/ROADMAP.md is out of date; run python scripts/render_roadmap.py")
        print("roadmap valid and docs/ROADMAP.md up to date")
    else:
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(OUT, REPO)}")
