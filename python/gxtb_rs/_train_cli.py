# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The ``gxtb-rs-train`` console script.

The training and evaluation CLI, exposed the same way ``gxtb-rs`` is: both
call into the Rust library, so there is one argument parser, one help text and
one set of error messages.

Training is included in every standard native and Python installation.
"""

from __future__ import annotations

import sys

def main() -> None:
    from . import gxtb_rs as _native  # the compiled extension

    raise SystemExit(_native.train_cli_main(sys.argv[1:]))


if __name__ == "__main__":  # pragma: no cover
    main()
