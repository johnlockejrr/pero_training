"""Documentation: links and heading anchors resolve, dated files are named and indexed, and every document
can be reached from AGENTS.md."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
DATED = re.compile(r"(\d{4})_(\d{2})_(\d{2})_[a-z0-9_]+")
NOT_DATED = {"README.md", "TEMPLATE.md"}


def _prose(path: Path) -> str:
    """The text of a document without code blocks and code spans."""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.MULTILINE | re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", text)


def _links(path: Path) -> list[tuple[Path, str]]:
    """The relative links of a document as (target path, anchor)."""
    links = []
    for target in re.findall(r"\]\(([^)\s]+)\)", _prose(path)):
        if not re.match(r"[a-z]+:", target):
            name, _, anchor = target.partition("#")
            links.append(((path.parent / name).resolve() if name else path, anchor))
    return links


def _anchors(path: Path) -> set[str]:
    """GitHub's anchors of the headings of a document."""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.MULTILINE | re.DOTALL)
    headings = re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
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
        if path.name in NOT_DATED:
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
    assert set(DOCUMENTS) - reached <= {ROOT / "CLAUDE.md"}


def test_source_references_to_documents_exist() -> None:
    sources = [p for d in ("src", "configs", "benchmarks", "tests", ".github") for p in (ROOT / d).rglob("*")]
    for path in sources:
        if path.suffix in {".py", ".yaml", ".yml"}:
            for name in re.findall(r"\bdocs/[\w/.-]+\.md\b", path.read_text(encoding="utf-8")):
                assert (ROOT / name).exists(), f"{path.relative_to(ROOT)} refers to {name}"
