"""Build offline HTML and portable Markdown from the same documentation sources."""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from shutil import copyfile, copytree, rmtree

import skselect

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "build" / "docs"
SITE = ROOT / "site"
RESULTS = ROOT / "benchmarks" / "results"
MODULES = ROOT / "tools" / "node_modules"


def stage_sources() -> None:
    """Keep repository links usable in GitHub and in the standalone site."""
    if DOCS.exists():
        rmtree(DOCS)
    DOCS.mkdir(parents=True)
    (DOCS / "assets").mkdir()
    for name in ("stylesheets", "javascripts"):
        copytree(ROOT / "docs" / name, DOCS / name)
    copyfile(ROOT / "docs/references.bib", DOCS / "references.bib")
    for page in (ROOT / "docs").glob("*.md"):
        text = page.read_text()
        # GitHub supports explicit anchors. Zensical expects heading attributes.
        text = re.sub(
            r'^<a id="([\w-]+)"></a>\n\n(#+ .+)$', r"\2 {#\1}", text, flags=re.M
        )
        for prefix in ("examples/", "benchmarks/results/", "benchmarks/"):
            text = text.replace(f"](../{prefix}", "](downloads/")
        text = text.replace("](../llms.txt)", "](llms.txt)")
        text = text.replace("`llms-full.txt`", "[llms-full.txt](llms-full.txt)")
        (DOCS / page.name).write_text(text)


def prepare_assets() -> None:
    """Keep third-party web assets and build tools out of the Python distribution."""
    subprocess.run(
        ["bun", "install", "--frozen-lockfile", "--ignore-scripts"],
        cwd=MODULES.parent,
        check=True,
    )
    vendor = DOCS / "vendor"
    fonts = vendor / "fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    copyfile(ROOT / "assets/icon.svg", DOCS / "assets/mark.svg")
    katex = MODULES / "katex" / "dist"
    for name in ("katex.min.css", "katex.min.js"):
        copyfile(katex / name, vendor / name)
    copytree(katex / "fonts", fonts, dirs_exist_ok=True)
    copyfile(MODULES / "iframe-worker/shim/index.js", vendor / "iframe-worker.js")
    for package, pattern in (
        ("@fontsource-variable/ibm-plex-sans", "*-latin-wght-normal.woff2"),
        ("@fontsource/ibm-plex-mono", "*-latin-[46]00-normal.woff2"),
    ):
        for path in (MODULES / package / "files").glob(pattern):
            copyfile(path, fonts / path.name)
    for name in (
        "katex",
        "iframe-worker",
        "@fontsource-variable/ibm-plex-sans",
        "@fontsource/ibm-plex-mono",
    ):
        copyfile(MODULES / name / "LICENSE", vendor / f"{Path(name).name}-LICENSE.txt")


def prepare_results() -> None:
    """Store actual Suite A selection frequencies without runtime network requests."""
    downloads = DOCS / "downloads"
    downloads.mkdir(exist_ok=True)
    for path in RESULTS.iterdir():
        if path.suffix in {".json", ".csv", ".jsonl"}:
            copyfile(path, downloads / path.name)
    copyfile(ROOT / "examples/quickstart_demo.py", downloads / "quickstart_demo.py")
    copyfile(ROOT / "examples/real_data.py", downloads / "real_data.py")
    copyfile(ROOT / "benchmarks/run_benchmark.py", downloads / "run_benchmark.py")
    summary = json.loads((RESULTS / "benchmark_results.json").read_text())
    rows = summary["collinearity_summary"]
    counts = {(r["rho"], r["method"]): [0] * 20 for r in rows}
    seeds: dict[tuple[float, str], set[int]] = {k: set() for k in counts}
    for line in (RESULTS / "replicates.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["suite"] != "A":
            continue
        key = record["rho"], record["method"]
        if record["seed"] in seeds[key]:
            raise ValueError(f"Duplicate seed for {key}")
        seeds[key].add(record["seed"])
        for j in record["selected"]:
            if j < 20:
                counts[key][j] += 1
    for row in rows:
        key = row["rho"], row["method"]
        if len(seeds[key]) != 12:
            raise ValueError(f"Incomplete Suite A data for {key}")
        row["counts"] = counts[key]
    (DOCS / "assets/benchmark-data.js").write_text(
        "window.skselectResults = " + json.dumps(rows, allow_nan=False) + ";\n"
    )
    real_data = json.loads((RESULTS / "real_data.json").read_text())
    (DOCS / "assets/real-data.js").write_text(
        "window.skselectFolds = " + json.dumps(real_data, allow_nan=False) + ";\n"
    )


def export_markdown() -> None:
    """Keep LaTeX, code fences and relative links intact for agents and offline use."""
    index = (ROOT / "llms.txt").read_text().replace("](docs/", "](")
    index = index.replace("](examples/", "](downloads/").replace(
        "](benchmarks/results/", "](downloads/"
    )
    index = index.replace(
        "## Optional",
        "## Complete guide\n\n- [English pages](llms-full.txt)\n\n## Optional",
    )
    (SITE / "llms.txt").write_text(index)
    pages = list(dict.fromkeys(re.findall(r"\]\(([\w-]+\.md)\)", index)))
    if set(pages) != {p.name for p in DOCS.glob("*.md")}:
        raise ValueError("List each documentation page in llms.txt")
    sections = []
    for name in pages:
        text = (DOCS / name).read_text()
        text = re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.S)
        text = re.sub(r"^::: skselect\.(\w+)$", signature, text, flags=re.M)
        text = re.sub(
            r"^(#+ .+) \{#([\w-]+)\}$", r'<a id="\2"></a>\n\n\1', text, flags=re.M
        )
        (SITE / name).write_text(text.strip() + "\n")
        if not name.endswith("_zh.md"):
            sections.append(text.strip())
    (SITE / "llms-full.txt").write_text("\n\n---\n\n".join(sections) + "\n")


def signature(match: re.Match[str]) -> str:
    """Expand API directives for readers without a docstring renderer."""
    name = match.group(1)
    sig = inspect.signature(getattr(skselect, name))
    params = [
        p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()
    ]
    clean = sig.replace(parameters=params, return_annotation=inspect.Signature.empty)
    return f"### skselect.{name}\n\n```text\n{name}{clean}\n```"


def main() -> None:
    stage_sources()
    prepare_assets()
    prepare_results()
    subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--clean", "--strict"],
        cwd=ROOT,
        check=True,
    )
    export_markdown()


if __name__ == "__main__":
    main()
