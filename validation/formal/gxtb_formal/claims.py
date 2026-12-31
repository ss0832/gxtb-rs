# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Loads every claim module."""

from . import (
    claims_derivatives,  # noqa: F401
    claims_index,  # noqa: F401
    claims_jets,  # noqa: F401
    claims_kpoints,  # noqa: F401
    claims_reals,  # noqa: F401
    claims_words,  # noqa: F401
)
from .harness import REGISTRY  # noqa: F401
