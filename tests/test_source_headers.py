# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Ownership comments must preserve executable and language preambles."""

import ast
import codecs
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "tools/scripts"
SPEC = importlib.util.spec_from_file_location("source_headers", SCRIPTS / "source_headers.py")
assert SPEC and SPEC.loader
headers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(headers)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_insert_preserves_script_interpreter_encoding_and_docstring(newline):
    original = newline.join([b"#!/usr/bin/env python3", b"# coding: latin-1",
                             b'"""Caf\xe9."""', b"from __future__ import annotations", b""])
    updated, errors = headers.inspect(original, b"#", "#!/usr/bin/env python3", python=True)
    assert errors == ["missing ownership header"]
    before = ast.parse(original)
    after = ast.parse(updated)
    assert ast.dump(before) == ast.dump(after)
    assert updated.splitlines()[:2] == original.splitlines()[:2]
    assert updated.replace(b"# " + headers.MARKER + newline, b"") == original
    assert headers.inspect(updated, b"#", "#!/usr/bin/env python3", python=True) == (updated, [])


def test_missing_duplicate_and_displaced_shebang_are_reported():
    interpreter = b"#!/usr/bin/env bash"
    comment = b"# " + headers.MARKER + b"\n"
    for malformed in [comment + interpreter + b"\n", b"#!/usr/bin/env bashx\n" + comment,
                      comment, codecs.BOM_UTF8 + interpreter + b"\n" + comment]:
        assert any("shebang" in e for e in headers.inspect(malformed, b"#", interpreter.decode())[1])
    assert "duplicate ownership header" in headers.inspect(comment * 2, b"#")[1]
    rust = b"//! Documented Rust module.\n#![allow(unused_imports)]\n"
    result, _ = headers.inspect(rust, b"//")
    assert result.split(b"\n", 1)[1] == rust
    assert headers.inspect(result, b"//")[1] == []


def test_inventory_finds_extensionless_scripts_and_excludes_pinned_code(tmp_path):
    (tmp_path / "runner").write_bytes(b"#!/usr/bin/env bash\nexit 0\n")
    (tmp_path / "demo.py.in").write_bytes(b'"""Generated example."""\n')
    (tmp_path / "third_party/vendor").mkdir(parents=True)
    (tmp_path / "third_party/vendor" / "upstream.rs").write_bytes(b"fn upstream() {}\n")
    entries = {p: (style, reason) for p, style, reason in headers.inventory(tmp_path, {})}
    assert entries["runner"][0] == b"#"
    assert entries["demo.py.in"][0] == b"#"
    assert entries["third_party/vendor/"] == (None, "pinned upstream original")
    assert "third_party/vendor/upstream.rs" not in entries
