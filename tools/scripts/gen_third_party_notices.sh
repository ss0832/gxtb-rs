#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
#
# Regenerate THIRD_PARTY_NOTICES.md from the resolved dependency graph.
#
# Run it after ANY change to Cargo.toml or Cargo.lock: `tests/attribution.rs`
# fails when a crate in Cargo.lock has no entry, which is the point — a new
# dependency must not ship unattributed.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The coverage decision first, on fixed inputs: the generator judges whether a
# bundled file actually carries a licence's permission grant, and a regression
# there is silent -- it produces a notices file that looks complete. `set -e`
# stops before regenerating anything if these fail.
python3 "$root/tools/scripts/gen_third_party_notices.py" --self-test
python3 "$root/tools/scripts/gen_third_party_notices.py" "$root" "$root/THIRD_PARTY_NOTICES.md"
