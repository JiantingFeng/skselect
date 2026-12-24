"""Verify local assets, internal anchors, downloadable results and agent exports."""

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from benchmark_tables import COMPARISON, GUIDE, render

import skselect

SITE = Path(__file__).resolve().parents[1] / "site"


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.markdown: str | None = None
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.add(values["id"])
        for key in ("href", "src"):
            link = values.get(key)
            if not link:
                continue
            if tag == "link" and values.get("rel") == "canonical":
                assert link.startswith("https://jiantingfeng.github.io/skselect/")
                continue
            if urlsplit(link).scheme:
                if tag in {"script", "img", "link"} and not link.startswith("data:"):
                    raise ValueError(f"Offline site has a remote asset: {link}")
            else:
                self.links.append(link)
        if tag == "link" and values.get("type") == "text/markdown":
            self.markdown = values["href"]


def main() -> None:
    for page in (GUIDE, COMPARISON):
        assert page.read_text() == render(page), "Run python tools/benchmark_tables.py"
    pages = {p: Page(p) for p in SITE.glob("*.html") if p.name != "404.html"}
    assert {p.stem for p in pages} == {
        p.stem for p in (SITE.parent / "docs").glob("*.md")
    }
    for path, page in pages.items():
        assert page.markdown and Path(page.markdown) == path.with_suffix(
            ".md"
        ).relative_to(SITE)
        for href in page.links:
            link = urlsplit(href)
            dest = (path.parent / unquote(link.path)).resolve() if link.path else path
            if dest.is_dir():
                dest = dest / "index.html"
            assert dest.is_relative_to(SITE) and dest.is_file(), (path.name, href)
            if link.fragment and dest in pages:
                assert unquote(link.fragment) in pages[dest].ids, (path.name, href)

    for path in [*SITE.glob("*.md"), *SITE.glob("llms*.txt")]:
        text = path.read_text()
        assert "::: skselect." not in text
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            url = urlsplit(link)
            if not url.scheme and url.path:
                assert (SITE / url.path).is_file(), (path.name, link)

    full = (SITE / "llms-full.txt").read_text()
    assert "$$" in full and "```python" in full and "Conditional permutation" in full
    for name in skselect.__all__:
        if not name.startswith("_"):
            assert f"### skselect.{name}\n" in full, name
    assert (SITE / "search.js").stat().st_size > 1000
    assert (SITE / "vendor/katex.min.js").is_file()
    assert '<ol start="9">' in (SITE / "references.html").read_text()
    assert len(list((SITE / "vendor/fonts").glob("ibm-plex*.woff2"))) == 3
    print(f"Verified {len(pages)} offline pages, navigation and agent exports.")


if __name__ == "__main__":
    main()
