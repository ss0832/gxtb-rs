# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Sphinx configuration for a documentation-only build."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from sphinx.addnodes import download_reference, pending_xref

if TYPE_CHECKING:
    from docutils import nodes  # type: ignore[import-untyped]
    from sphinx.application import Sphinx

ROOT = Path(__file__).resolve().parent.parent
project = "gxtb-rs"
author = "ss0832"
with (ROOT / "Cargo.toml").open("rb") as manifest:
    release = tomllib.load(manifest)["package"]["version"]
version = release

extensions = ["myst_parser"]
exclude_patterns = ["_build", "sphinx"]
nitpicky = True
myst_heading_anchors = 6
myst_enable_extensions = ["amsmath", "dollarmath"]
html_theme = "furo"
html_title = f"{project} {release}"
html_static_path = ["_static"]
html_css_files = ["gxtb.css"]

ANCHOR = re.compile(r'^<a id="([a-z0-9_-]+)"></a>$', flags=re.MULTILINE)


def prepare_source(app: Sphinx, docname: str, source: list[str]) -> None:
    """Make the repository Markdown's explicit anchors visible to Sphinx."""
    assert app.env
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


def setup(app: Sphinx) -> None:
    app.connect("source-read", prepare_source)
    app.connect("doctree-read", link_checkout_sources, priority=400)


# Ignore unresolved MyST cross-references.
suppress_warnings = [
    "myst.xref_missing",
]
