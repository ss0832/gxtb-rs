# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The unknown-mixer refusal of the native surface is one readable line.

An earlier change widened the list of mixers in `src/python.rs`, and the new message
literal carried the signature of a line-continuation lost in an edit: a raw
newline followed by the next source line's indentation, INSIDE the string
Python users see. The test pins the text itself, not only the exception type.
"""

from __future__ import annotations

import pytest

from gxtb_rs import gxtb_native


def test_an_unknown_mixer_is_refused_on_one_line_naming_every_kind(water):
    numbers, positions = water
    with pytest.raises(ValueError) as caught:
        gxtb_native.single_point(numbers, positions, mixer="no-such-mixer")
    message = str(caught.value)
    assert "\n" not in message, repr(message)
    assert "  " not in message, repr(message)
    for kind in ("hybrid", "legacy", "cdiis", "adiis", "gdm", "soscf", "adiis-cdiis-soscf", "adiis-gdm"):
        assert f"'{kind}'" in message, (kind, message)
