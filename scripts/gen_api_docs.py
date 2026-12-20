"""Writes docs/api/*.md, one page per package of mkdocstrings directives.

Run before `zensical build`. The pages are generated, so they are not
committed. The nav in mkdocs.yml lists them; this fails if it misses one.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "api"


def modules(path: Path) -> list[str]:
    files = [path] if path.suffix == ".py" else sorted(path.rglob("*.py"))
    names = []
    for f in files:
        parts = f.relative_to(ROOT).with_suffix("").parts
        if not parts[-1].startswith("_"):
            names.append(".".join(parts))
    return names


def main() -> None:
    morpha = ROOT / "morpha"
    pages = {"core": [m for f in sorted(morpha.glob("*.py")) for m in modules(f)]}
    pages["util"] = modules(morpha / "util")
    for pkg in sorted((morpha / "algorithms").iterdir()):
        if (pkg / "__init__.py").exists():
            pages[pkg.name] = modules(pkg)

    nav = (ROOT / "mkdocs.yml").read_text()
    missing = [name for name in pages if f"api/{name}.md" not in nav]
    if missing:
        sys.exit(f"mkdocs.yml nav is missing API pages: {missing}")

    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for name, mods in pages.items():
        body = "".join(f"::: {m}\n\n" for m in mods)
        (OUT / f"{name}.md").write_text(f"# {name}\n\n{body}")
    print(f"wrote {len(pages)} pages, {sum(map(len, pages.values()))} modules")


if __name__ == "__main__":
    main()
