# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Sphinx configuration for the documentation site."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import tomllib
from gxtb_rs import __version__
from gxtb_rs import gxtb_rs as native_extension
from gxtb_rs.gxtb_ase import ASE_AVAILABLE
from sphinx.addnodes import download_reference, pending_xref
from sphinx.errors import ConfigError

if TYPE_CHECKING:
    from docutils import nodes  # type: ignore[import-untyped]
    from sphinx.application import Sphinx

ROOT = Path(__file__).resolve().parent.parent
RUSTDOC = ROOT / "target" / "site-rust" / "doc"
sys.path.insert(0, str(ROOT))

project = "gxtb-rs"
author = "ss0832"
with (ROOT / "Cargo.toml").open("rb") as manifest:
    release = tomllib.load(manifest)["package"]["version"]

if release != __version__:
    raise ConfigError(
        f"Sphinx must import the current source revision's extension: "
        f"Cargo version {release}, installed Python version {__version__}."
    )
if not ASE_AVAILABLE:
    raise ConfigError(
        "Install the package with its ASE extra before building the documentation."
    )

extensions = ["myst_parser", "sphinx.ext.autodoc"]
exclude_patterns = ["_build", "sphinx"]
nitpicky = True
myst_heading_anchors = 6
myst_enable_extensions = ["amsmath", "dollarmath"]
autodoc_typehints = "none"
html_theme = "alabaster"
html_title = f"{project} {release}"

ANCHOR = re.compile(r'^<a id="([a-z0-9_-]+)"></a>$', flags=re.MULTILINE)
ROLE = re.compile(r":(?:py:)?(?:class|func|meth|mod|ref):`([^`]+)`")
INLINE_CODE = re.compile(r"(`{1,2})([^`]+)\1")


@cache
def generated_reference() -> str:
    """Read the CLI help and source-typed reference from this revision."""
    from tools.scripts.gen_reference_docs import (
        _ase_section,
        _cli_section,
        _page,
        _python_section,
    )

    help_text = subprocess.run(
        [sys.executable, "-m", "gxtb_rs._cli", "--help-all"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
        encoding="utf-8",
    ).stdout
    return _page(
        {
            "cli": _cli_section(help_text),
            "python": _python_section(),
            "ase": _ase_section(),
        }
    )


def prepare_source(app: Sphinx, docname: str, source: list[str]) -> None:
    """Make the repository Markdown's explicit anchors visible to Sphinx."""
    assert app.env
    if docname in {"api", "reference"}:
        package = ROOT / "python" / "gxtb_rs"
        for path in (*package.glob("*.py"), *package.glob("*.pyi")):
            app.env.note_dependency(str(path))
        app.env.note_dependency(str(ROOT / "tools/scripts" / "gen_reference_docs.py"))
        if native_extension.__file__:
            app.env.note_dependency(native_extension.__file__)
    if docname == "reference":
        source[0] = generated_reference()
    if app.env.doc2path(docname).suffix != ".md":
        return
    app.env.metadata[docname]["gxtb_anchors"] = ANCHOR.findall(source[0])
    source[0] = ANCHOR.sub(r"(\1)=", source[0])


def link_checkout_sources(app: Sphinx, doctree: nodes.document) -> None:
    """Resolve explicit anchors and let users download linked checkout files."""
    assert app.env
    metadata = app.env.metadata[app.env.docname]
    slugs = metadata.setdefault("myst_slugs", {})
    for label in metadata.get("gxtb_anchors", ()):
        if label in doctree.nameids:
            slugs.setdefault(label, (None, doctree.nameids[label], label))
    for target in tuple(doctree.findall(pending_xref)):
        if target.get("reftype") != "myst" or target.get("refdomain") != "doc":
            continue
        docpath = Path(target["reftarget"] + ".md")
        if not docpath.is_absolute():
            continue
        docpath = docpath.resolve()
        if not docpath.is_relative_to(ROOT) or not docpath.is_file():
            continue
        source = app.srcdir / Path(app.env.docname).parent
        relative = Path(os.path.relpath(docpath, source)).as_posix()
        download = download_reference(target.rawsource, "", reftarget=relative)
        download.extend(target.children)
        target.replace_self(download)


def introduce_api(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    lines: list[str],
) -> None:
    """Use the live first paragraph above a link to the typed API details."""
    if not name.startswith("gxtb_rs."):
        return
    paragraphs = "\n".join(lines).strip().split("\n\n", maxsplit=1)
    summary = ROLE.sub(r"`\1`", " ".join(paragraphs[0].split()))
    # Autodoc parses reStructuredText. Keep inline code and ordinary scientific
    # punctuation such as a multiplication sign or an absolute-value bar.
    words = []
    start = 0
    for code in INLINE_CODE.finditer(summary):
        words.append(re.sub(r"([*|`\\])", r"\\\1", summary[start : code.start()]))
        words.append(f"``{code[2]}``")
        start = code.end()
    words.append(re.sub(r"([*|`\\])", r"\\\1", summary[start:]))
    lines[:] = ["".join(words)]
    member = name.rsplit(".", maxsplit=1)[-1].lower().replace("_", "-")
    if what == "module":
        label = "python-native-api-reference"
    elif name.startswith("gxtb_rs.gxtb_ase.GxTB"):
        label = f"ase-{member}" if what == "method" else "ase-calculator-reference"
    else:
        label = f"py-{member}"
    if f'id="{label}"' in generated_reference():
        lines.extend(["", f":ref:`Read the full API entry <{label}>`.", ""])


def copy_rustdoc(app: Sphinx, exception: Exception | None) -> None:
    """Put the matching Rust API alongside the Sphinx HTML."""
    if exception is not None or app.builder.name != "html":
        return
    rustdoc = Path(os.environ.get("GXTB_RUSTDOC_DIR", RUSTDOC))
    index = rustdoc / "gxtb_rs" / "index.html"
    if not index.is_file():
        raise ConfigError(
            "Build the Rust API with "
            "`cargo doc --locked --lib --no-deps --target-dir target/site-rust`."
        )
    if f'<span class="version">{release}</span>' not in index.read_text(
        encoding="utf-8"
    ):
        raise ConfigError(
            f"The Rust API does not match the documented crate version {release}."
        )
    shutil.copytree(rustdoc, Path(app.outdir) / "rust-api", dirs_exist_ok=True)


def setup(app: Sphinx) -> None:
    app.connect("source-read", prepare_source)
    app.connect("doctree-read", link_checkout_sources, priority=400)
    app.connect("autodoc-process-docstring", introduce_api)
    app.connect("build-finished", copy_rustdoc)
