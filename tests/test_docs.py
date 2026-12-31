"""Documentation: links and heading anchors resolve, dated files are named and indexed, and every document
can be reached from AGENTS.md."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
LINKED = [*DOCUMENTS, *(ROOT / ".github").rglob("*.md")]
DATED = re.compile(r"(\d{4})_(\d{2})_(\d{2})_[a-z0-9_]+")
NOT_DATED = {"README.md", "TEMPLATE.md"}


def _without_code_blocks(text: str) -> str:
    """The text without fenced blocks and without indented blocks (outside lists)."""
    text = re.sub(r"^( *)(```|~~~).*?^ *\2", "", text, flags=re.MULTILINE | re.DOTALL)
    lines, in_list, after_blank, in_code = [], False, True, False
    for line in text.splitlines():
        if line.strip():
            indented = line.startswith(("    ", "\t"))
            in_code = indented and not in_list and (after_blank or in_code)
            if re.match(r" *([-*+]|\d+[.)]) ", line):
                in_list = in_list or not in_code
            elif not line.startswith(" "):
                in_list = in_list and not after_blank
        after_blank = not line.strip()
        lines.append("" if in_code else line)
    return "\n".join(lines)


def _links(path: Path) -> list[tuple[Path, str]]:
    """The relative links of a document (inline and reference definitions) as (target path, anchor)."""
    text = re.sub(r"`[^`\n]*`", "", _without_code_blocks(path.read_text(encoding="utf-8")))
    targets = re.findall(r"\]\(\s*<?([^)\s>]+)", text) + re.findall(
        r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)", text, re.M
    )
    links = []
    for target in targets:
        if not re.match(r"[a-z]+:", target):
            name, _, anchor = target.partition("#")
            links.append(((path.parent / name).resolve() if name else path, anchor))
    return links


def _anchors(path: Path) -> set[str]:
    """GitHub's anchors of the headings of a document; repeated headings get -1, -2, ..."""
    anchors: set[str] = set()
    counts: Counter[str] = Counter()
    for heading in re.findall(r"^#+ (.+)$", _without_code_blocks(path.read_text(encoding="utf-8")), re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        anchors.add(f"{slug}-{counts[slug]}" if counts[slug] else slug)
        counts[slug] += 1
    return anchors


@pytest.mark.parametrize("path", LINKED, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_resolve(path: Path) -> None:
    for target, anchor in _links(path):
        assert target.exists(), f"{target} does not exist"
        if anchor:
            assert anchor in _anchors(target), f"no heading #{anchor} in {target.name}"


@pytest.mark.parametrize("directory", ["experiments", "history"])
def test_dated_files_are_named_and_indexed(directory: str) -> None:
    root = ROOT / "docs" / directory
    indexed = {target for target, _ in _links(root / "README.md")}
    for path in root.iterdir():
        if path.name in NOT_DATED or path.name.startswith("."):
            continue
        match = DATED.fullmatch(path.stem)
        assert match, f"{path.name}: expected YYYY_MM_DD_goal"
        date(*map(int, match.groups()))  # a real date
        if path.is_dir():
            assert path.with_suffix(".md").exists(), f"{path.name}/ has no report"
        else:
            assert path in indexed, f"{path.name} is not listed in {directory}/README.md"


def test_every_document_is_reachable_from_the_agent_entry_point() -> None:
    reached, pending = set[Path](), [ROOT / "AGENTS.md"]
    while pending:
        path = pending.pop()
        if path not in reached:
            reached.add(path)
            pending += [target for target, _ in _links(path) if target.suffix == ".md"]
    assert set(DOCUMENTS) <= reached


def test_source_references_to_documents_exist() -> None:
    sources = [p for d in ("src", "configs", "benchmarks", "tests", ".github") for p in (ROOT / d).rglob("*")]
    for path in sources:
        if path.suffix in {".py", ".yaml", ".yml"}:
            for name in re.findall(r"\bdocs/[\w/.-]+\.md\b", path.read_text(encoding="utf-8")):
                assert (ROOT / name).exists(), f"{path.relative_to(ROOT)} refers to {name}"


def test_no_merge_conflict_markers() -> None:
    """A resolved merge leaves no conflict markers in documents, code, tests or configs."""
    files = [
        *DOCUMENTS,
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("tests/**/*.py"),
        *ROOT.glob("configs/**/*.yaml"),
    ]
    marker = re.compile(r"^(<{7}|>{7})( |$)|^={7}$", re.M)
    assert [
        str(path.relative_to(ROOT)) for path in files if marker.search(path.read_text(encoding="utf-8"))
    ] == []
