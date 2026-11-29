# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Every ```python block of docs/guide.md runs as written.

A usage page whose snippets do not run teaches the wrong call. Recipes use the
shared setup (water and a rock-salt NaCl cell). Worked examples that reload
files first run the corresponding CLI calculation. Each snippet runs in a
temporary directory. Blocks whose first line starts with
``# expensive`` run only with ``GXTB_DOC_EXPENSIVE=1``.
"""

from __future__ import annotations

import os
import pathlib
import re

import pytest

pytest.importorskip("numpy")

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "guide.md"


def _blocks() -> list[tuple[str, str]]:
    text = DOC.read_text(encoding="utf-8")
    heading = "top"
    out = []
    # `[^\n]*`, not `.*`: under re.S a `.*` heading would run to the end of
    # the page and swallow every block after the first heading.
    for match in re.finditer(r"^#{2,3} ([^\n]*)$|^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL):
        if match.group(1):
            heading = match.group(1).strip()
        else:
            out.append((heading, match.group(2)))
    return out


BLOCKS = _blocks()
SETUP, = [code for title, code in BLOCKS if title == "Shared setup"]
EXAMPLES = [(title, code) for title, code in BLOCKS if title != "Shared setup"]


def _ids() -> list[str]:
    seen: dict[str, int] = {}
    ids = []
    for heading, _ in EXAMPLES:
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        seen[slug] = seen.get(slug, 0) + 1
        ids.append(f"{slug}-{seen[slug]}")
    return ids


def test_the_page_has_a_setup_and_snippets():
    assert "gxtb_native" in SETUP and "nacl_cell" in SETUP
    assert len(BLOCKS) > 10


@pytest.mark.parametrize("block", [code for _, code in EXAMPLES], ids=_ids())
def test_usage_snippet_runs(
    block: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if block.lstrip().startswith("# expensive") and os.environ.get("GXTB_DOC_EXPENSIVE") != "1":
        pytest.skip("expensive snippet; set GXTB_DOC_EXPENSIVE=1 to run it")
    if "from ase" in block:
        pytest.importorskip("ase")
    monkeypatch.chdir(tmp_path)
    if "water.hess.txt" in block or "water.apt.txt" in block:
        from gxtb_rs import cli_main

        flags = (
            ["--hessian-analytic", "--hessian-save", "water.hess.txt"]
            if "water.hess.txt" in block
            else ["--ir", "--raman", "--apt-save", "water.apt.txt", "--dalphadr-save", "water.dadr.txt"]
        )
        assert cli_main(["--opt", *flags, str(ROOT / "data" / "water.xyz")]) == 0

    namespace: dict[str, object] = {}
    exec(compile(SETUP, f"{DOC.name}:setup", "exec"), namespace)
    exec(compile(block, f"{DOC.name}:snippet", "exec"), namespace)
