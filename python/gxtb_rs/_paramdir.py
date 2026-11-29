# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Locate readable parameter files and normalize external calculation overrides.

Standard calculations use the compiled data. The public directory locator
provides the corresponding files for inspection and modification.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["parameter_directory", "PARAMETER_MARKER"]

#: A file that must exist in a real parameter directory. Used to reject a
#: directory that exists but is empty — the shape a partially-built wheel or a
#: stale ``GXTB_PARAMS`` takes, and one that otherwise surfaces as a confusing
#: "missing parameter" error deep inside the SCF.
PARAMETER_MARKER = "gxtb_globals.tsv"


def _is_parameter_directory(path: Path) -> bool:
    try:
        if not path.is_dir():
            return False
    except OSError:
        return False
    if (path / PARAMETER_MARKER).is_file():
        return True
    # Fall back to "contains any TSV": the marker name is a convenience, not a
    # contract, and refusing a valid directory over it would be worse than
    # accepting one that is merely unusual.
    try:
        return any(path.glob("*.tsv"))
    except OSError:
        return False


def _packaged() -> Path | None:
    """The parameter tree shipped inside this wheel, if present."""
    try:
        from importlib.resources import files
    except ImportError:  # pragma: no cover - Python < 3.9
        return None
    # `__package__` is empty when this file is loaded as a standalone module
    # (a vendored copy, or a test importing it by path), and `files("")` raises
    # rather than returning nothing. Resolution must degrade to the next
    # candidate instead of taking the whole lookup down with it.
    if not __package__:
        return None
    try:
        base = files(__package__) / "data" / "parameters"
    except (TypeError, ValueError, ModuleNotFoundError):  # pragma: no cover
        return None
    # `files()` may return a non-filesystem Traversable (a zip import). The
    # native extension needs a real path, so only a materialized directory
    # counts here.
    try:
        candidate = Path(str(base))
    except TypeError:  # pragma: no cover
        return None
    return candidate if _is_parameter_directory(candidate) else None


def _walk_up() -> Path | None:
    """Locate canonical source data or an older installation layout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "parameters"
        if _is_parameter_directory(candidate):
            return candidate
    return None


def parameter_argument(explicit: str | os.PathLike[str] | None = None) -> str | None:
    """Return the selected external parameter source or request the built-in tables."""
    value = os.environ.get("GXTB_PARAMS") if explicit is None else os.fspath(explicit)
    if value is None or (explicit is None and value == ""):
        return None
    path = Path(value)
    if value and (_is_parameter_directory(path) or path.is_file()):
        return str(path.resolve())
    origin = "GXTB_PARAMS" if explicit is None else "params"
    raise FileNotFoundError(f"{origin}={value!r} must select a parameter directory or TSV file")


def parameter_directory(explicit: str | os.PathLike[str] | None = None) -> str:
    """Return a parameter directory for tools that need the source files."""
    selected = parameter_argument(explicit)
    if selected is not None:
        if Path(selected).is_dir():
            return selected
        raise NotADirectoryError(selected)

    tried = []
    packaged = _packaged()
    if packaged is not None:
        return str(packaged.resolve())
    tried.append("gxtb_rs/data/parameters inside the package")

    walked = _walk_up()
    if walked is not None:
        return str(walked.resolve())
    tried.append("data/parameters in any parent directory of this file")

    raise FileNotFoundError(
        "could not locate the g-xTB parameter set. Tried, in order: "
        + "; ".join(tried)
        + ". Pass params='/path/to/data/parameters', set GXTB_PARAMS, or "
        "reinstall the wheel (the parameters are meant to ship inside it)."
    )
