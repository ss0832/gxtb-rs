#!/usr/bin/env bash
# This file is part of gxtb-rs.
# Dev helper: compare converged energies + inner-SCF cycle counts across --mixer choices.
set -u
BIN=./target/release/gxtb-rs
for case in "benzene:" "caffeine:" "ch3:--uhf 1" "metallocenes/cobaltocene:--uhf 1" "sf6:" "charged/nitrate:--charge -1" "large/water_cluster_17:" "cisplatin:"; do
  mol="${case%%:*}"
  extra="${case#*:}"
  for mix in legacy hybrid; do
    out=$($BIN --params data/parameters --scf-verbose --mixer "$mix" $extra "validation/oracle/parity_cases/$mol.xyz" 2>&1)
    energy=$(printf '%s\n' "$out" | grep -m1 '^total = ' | awk '{print $3}')
    cycles=$(printf '%s\n' "$out" | grep -cE '^(scf|uhf) +[0-9]+ ')
    printf '%-28s %-7s E=%-20s cycles=%s\n' "$mol" "$mix" "${energy:-FAILED}" "$cycles"
  done
done
