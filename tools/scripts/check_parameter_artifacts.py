# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Verify parameters, documentation, and licenses in wheel and source archives."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import zipfile
from collections import Counter
from collections.abc import Callable
from email import message_from_bytes
from pathlib import Path, PurePosixPath


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(archive: Path, canonical: Path) -> int:
    expected = {p.relative_to(canonical).as_posix(): digest(p.read_bytes())
                for p in canonical.rglob("*") if p.is_file()}
    if "manifest.json" not in expected:
        raise ValueError(f"missing canonical parameter manifest in {canonical}")
    observed: dict[str, str] = {}

    def record(name: str, data: bytes, prefix: tuple[str, ...]) -> None:
        parts = PurePosixPath(name).parts
        if parts[:len(prefix)] != prefix:
            raise ValueError(f"unexpected parameter location in {archive}: {name}")
        relative = PurePosixPath(*parts[len(prefix):]).as_posix()
        if relative in observed:
            raise ValueError(f"duplicate parameter file in {archive}: {name}")
        observed[relative] = digest(data)

    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            for entry in wheel.infolist():
                if "/data/parameters/" in "/" + entry.filename and not entry.is_dir():
                    record(entry.filename, wheel.read(entry), ("gxtb_rs", "data", "parameters"))
    else:
        with tarfile.open(archive) as sdist:
            roots = {PurePosixPath(entry.name).parts[0] for entry in sdist.getmembers()
                     if entry.name.endswith("/pyproject.toml")
                     and len(PurePosixPath(entry.name).parts) == 2}
            if len(roots) != 1:
                raise ValueError(f"expected one root pyproject.toml in {archive}")
            root = roots.pop()
            for member in sdist.getmembers():
                if "/data/parameters/" in "/" + member.name and not member.isdir():
                    if not member.isfile():
                        raise ValueError(f"non-regular parameter asset: {member.name}")
                    handle = sdist.extractfile(member)
                    if handle is None:
                        raise ValueError(f"unreadable parameter asset: {member.name}")
                    with handle:
                        record(member.name, handle.read(), (root, "data", "parameters"))
    if observed != expected:
        changed = sorted(k for k in observed.keys() & expected if observed[k] != expected[k])
        raise ValueError(f"{archive}: missing={sorted(expected.keys() - observed)}, "
                         f"unexpected={sorted(observed.keys() - expected)}, changed={changed}")
    return len(expected)


def check_distribution(archive: Path, root: Path) -> tuple[int, int]:
    docs = {
        p.relative_to(root).as_posix(): p
        for p in (root / "docs").rglob("*")
        if p.is_file() and p.suffix != ".pyc"
        and not any(part.startswith(".") or part == "__pycache__"
                    for part in p.relative_to(root).parts)
    }
    required_docs = {"docs/index.rst", "docs/guide.md", "docs/reference.md"}
    if not required_docs <= docs.keys():
        raise ValueError(f"missing documentation sources: {sorted(required_docs - docs.keys())}")
    licenses = {
        p.relative_to(root).as_posix(): p
        for p in (root / "third_party/licenses").rglob("*") if p.is_file()
    }
    for name in (
        "LICENSE", "THIRD_PARTY_NOTICES.md", "PARAMETER_NOTICES.md",
        "data/ionic_core/qvszp/LICENSE", "data/ionic_core/README.md",
    ):
        licenses[name] = root / name

    def verify(
        members: list[str],
        read: Callable[[str], bytes],
        metadata: str,
        doc_prefix: str,
        license_prefix: str,
    ) -> tuple[int, int]:
        counts = Counter(members)
        if counts[metadata] != 1:
            raise ValueError(f"{archive}: missing or repeated {metadata}")
        observed_docs = {name for name in counts if name.startswith(doc_prefix + "docs/")}
        if observed_docs != {doc_prefix + name for name in docs}:
            missing = sorted({doc_prefix + name for name in docs} - observed_docs)
            extra = sorted(observed_docs - {doc_prefix + name for name in docs})
            raise ValueError(f"{archive}: documentation files missing={missing}, unexpected={extra}")
        metadata_fields = message_from_bytes(read(metadata))
        if metadata_fields.get("License-Expression") != "GPL-3.0-or-later":
            raise ValueError(f"{archive}: missing or unexpected License-Expression")
        if Counter(metadata_fields.get_all("License-File", [])) != Counter(licenses.keys()):
            raise ValueError(f"{archive}: License-File entries differ from the source inventory")
        for prefix, sources in ((doc_prefix, docs), (license_prefix, licenses)):
            for name, source in sources.items():
                member = prefix + name
                if counts[member] != 1:
                    raise ValueError(f"{archive}: missing or repeated {member}")
                if read(member) != source.read_bytes():
                    raise ValueError(f"{archive}: {member} differs from {source}")
        return len(docs), len(licenses)

    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            names = [entry.filename for entry in wheel.infolist() if not entry.is_dir()]
            metadata, = [name for name in names if name.endswith(".dist-info/METADATA")]
            return verify(names, wheel.read, metadata, "gxtb_rs/", metadata.removesuffix("METADATA") + "licenses/")
    with tarfile.open(archive) as sdist:
        names = [entry.name for entry in sdist.getmembers() if entry.isfile()]
        metadata, = [name for name in names if name.count("/") == 1 and name.endswith("/PKG-INFO")]
        prefix = metadata.removesuffix("PKG-INFO")

        def read_sdist(name: str) -> bytes:
            stream = sdist.extractfile(name)
            if stream is None:
                raise ValueError(f"{archive}: cannot read {name}")
            with stream:
                return stream.read()

        return verify(names, read_sdist, metadata, prefix, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    for artifact in options.archives:
        parameters = check(artifact, root / "data/parameters")
        docs, licenses = check_distribution(artifact, root)
        print(
            f"{artifact.name}: verified {parameters} parameter, "
            f"{docs} documentation, and {licenses} license and notice files"
        )
