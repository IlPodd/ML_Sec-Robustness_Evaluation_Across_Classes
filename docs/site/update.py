"""Copy the generated results into docs/index.html, so that the page needs no server.

Run it after `classrobust frontiers` or after replacing docs/check: python docs/site/update.py
"""

import csv
import json
import re
from pathlib import Path

DOCS = Path(__file__).parent.parent


def page(text: str) -> str:
    with open(DOCS / "frontiers/class_curves.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["norm"] == "Linf"]
    with open(DOCS / "frontiers/shared_failures.csv") as f:
        shared = [float(r["observed"]) for r in csv.DictReader(f)]
    classes = [c for c in rows[0] if c not in ("norm", "eps")]
    data = {"eps": [float(r["eps"]) for r in rows], "shared": shared,
            "curves": {c: [float(r[c]) for r in rows] for c in classes}}
    points = re.findall(r"^- \*\*(.+?)\.\*\* (.+)$", (DOCS / "check/summary.md").read_text(), re.M)
    found = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in points)  # already escaped
    text = _fill(text, "<!--CLIP-->", "<!--/CLIP-->", _clip_rows())
    text = _fill(text, '<script type="application/json" id="data">', "</script>",
                 json.dumps(data, separators=(",", ":")))
    return _fill(text, "<!--FINDINGS-->", "<!--/FINDINGS-->", f"<dl>{found}</dl>")


def _clip_rows() -> str:
    with open(DOCS / "clip/prompts.csv") as f:
        rows = [r for r in csv.DictReader(f) if (r["names"], r["prompt"]) == ("short", "This is a photo of a {}")]
    out = []
    for model, title in (("clip-b32", "CLIP"), ("clip-b32-tecoa4", "CLIP after TeCoA"),
                         ("clip-b32-fare4", "CLIP after FARE")):
        mine = {r["class"]: (float(r["accuracy"]), float(r["share_of_predictions"])) for r in rows if r["model"] == model}
        top = max(mine, key=lambda c: mine[c][1])
        cells = [sum(a for a, _ in mine.values()) / len(mine), mine["cat"][0], mine["dog"][0]]
        out.append(f"<tr><td>{title}</td>" + "".join(f"<td>{c:.0%}</td>" for c in cells)
                   + f"<td>{top}, {mine[top][1]:.0%}</td></tr>")
    return "".join(out)


def _fill(text: str, start: str, end: str, new: str) -> str:
    before, rest = text.split(start, 1)
    return before + start + new + end + rest.split(end, 1)[1]


if __name__ == "__main__":
    index = DOCS / "index.html"
    index.write_text(page(index.read_text(encoding="utf-8")), encoding="utf-8")
