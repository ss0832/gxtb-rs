# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The ``gxtb-rs`` console script.

``pip install gxtb-rs-python`` puts a ``gxtb-rs`` command on PATH that behaves
identically to the native Rust binary, because both call the same
``run_cli`` in the Rust library — one argument parser, one help text.

Rust resolves external overrides and includes the verified standard parameters.
"""

from __future__ import annotations

import sys


def main() -> None:
    from . import gxtb_rs as _native  # the compiled extension

    raise SystemExit(_native.cli_main(sys.argv[1:]))


if __name__ == "__main__":  # pragma: no cover
    main()
