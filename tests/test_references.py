"""docs/references.md and the module docstrings cite the same papers."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
# A DOI may hold parentheses, but does not end with a separator or a closing bracket of its own.
DOI = re.compile(r"https://doi\.org/(\S+?)(?=,?(?:\s|$)|\)(?:\s|$))")


def test_references_page_matches_docstrings():
    cited = {}
    for path in (ROOT / "morpha" / "algorithms").rglob("*.py"):
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
        name = ".".join(path.relative_to(ROOT / "morpha" / "algorithms").with_suffix("").parts)
        for doi in DOI.findall(doc):
            cited.setdefault(doi, set()).add(name)

    listed = {}
    for section in (ROOT / "docs" / "references.md").read_text().split("\n## ")[1:]:
        modules = section.split("Used by ", 1)[1]
        listed[DOI.search(section).group(1)] = set(re.findall(r"`([^`]+)`", modules))

    assert cited == listed
