"""The demo page must show the committed results, and local links must lead somewhere."""

import importlib.util
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs"


def test_page_matches_the_results():
    spec = importlib.util.spec_from_file_location("update", DOCS / "site/update.py")
    update = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(update)
    text = (DOCS / "index.html").read_text(encoding="utf-8")
    assert update.page(text) == text, "run python docs/site/update.py"


@pytest.mark.parametrize("page", ["index.html", "check/report.html"])
def test_local_links_exist(page):
    path = DOCS / page
    text = path.read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"|url\(([^)]+)\)', text)
    for link in {a or b for a, b in links}:
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in text
        elif not link.startswith(("https://", "data:")):
            assert (path.parent / link).exists(), link


@pytest.mark.parametrize("page", ["README.md", "docs/usage.md", "docs/frontiers/report.md", "docs/clip/README.md", "docs/clip/report.md"])
def test_markdown_links_exist(page):
    path = DOCS.parent / page
    for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
        if link.startswith("https://"):
            continue
        name, _, anchor = link.partition("#")
        target = path.parent / name if name else path
        assert target.exists(), link
        if anchor:
            titles = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
            assert anchor in {re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles}, link
