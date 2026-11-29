#!/usr/bin/env bash
# This file is part of gxtb-rs.
# Calibration harness for the phonon validation suite
# (tests/phonon_structures*.rs and tests/phonon_fixtures.rs).
#
# WHY THIS EXISTS
#
# Every structural gate in that suite runs one or more analytic BvK supercell
# Hessians, and those are expensive enough that the gates are `#[ignore]`d with
# their MEASURED cost quoted in the reason string. A quoted number is only
# useful if it can be re-measured, and re-measuring must not require running
# the whole test suite — hence this script. It runs the ignored phonon gates
# ONE AT A TIME, times each, and prints a table in the same order the suite
# lists the structures.
#
# Usage:
#   tools/scripts/phonon_suite_calibration.sh                 # every tier
#   tools/scripts/phonon_suite_calibration.sh equilibrium     # the cheap probes first
#   tools/scripts/phonon_suite_calibration.sh cheap           # everything under ~20 min/gate
#   tools/scripts/phonon_suite_calibration.sh gamma           # only the Γ batteries
#   tools/scripts/phonon_suite_calibration.sh <substring>...  # named tests
#
# MEASURED WALL TIMES (WSL release, 16 cores; "contended" = the machine was
# running three to five of these at once, which costs a factor of three to six).
# A single gate uses only about 2.5 cores, so running two or three queues in
# parallel is the efficient way to work through the list — but the numbers below
# are then not comparable with an uncontended one, and the `#[ignore]` reason
# strings say which kind each is.
#
#   fixtures (all three)                                   0 s
#   equilibrium cubic / anisotropic / ferrocene    188 / 595 / 236 s
#   rocksalt_nacl_identities_and_cubic_degeneracy        ~150 s
#   ferrocene_molecule ... no_triples                     ~90 s
#   rocksalt_charge_flow_vanishes ...                     147 s
#   zincblende_zns_identities_and_cubic_degeneracy        541 s
#   fluorite_born_charges_are_not_the_response_free       683 s
#   dfpt_born_charges ... move_with_the_bvk_length        874 s
#   wurtzite_zno_gamma_has_four_doublets ...              803 s
#   rocksalt_lo_to_splitting_is_direction_independent    1954 s
#   layered_licoo2_born_charges ... stacking_axis        1527 s
#   wurtzite_zno_anisotropic_born_charges ...            2654 s
#   zincblende_zns_complex_wavevector_identities         3306 s
#   fluorite_caf2_complex_wavevector_identities          4385 s
#   wurtzite_zno_zone_boundary_identities ...            6075 s
#   rutile_tio2_gamma_pattern_survives_the_screw_axis   11712 s
#
# NOT AFFORDABLE in any calibration run so far, and left that way on purpose
# rather than being deleted — each is the twelve-to-forty-two-atom partner of a
# gate that HAS been measured, so the list records what a bigger machine should
# run next:
#
#   rutile_tio2_zone_boundary_identities_along_the_screw_axis   (12 atoms)
#   spinel_mgal2o4_gamma_is_three_singlets ...                  (14 atoms)
#   ferrocene_crystal_identities_and_the_librational_band       (42 atoms)
#   perovskite_srtio3_soft_mode_against_the_torus               (10 atoms)
#
# Start with `equilibrium`: those probes cost one SCF + gradient + stress per
# fixture instead of a Hessian, they assert the site-symmetry identities that
# catch a broken image sum or gradient block, and they produce the residual
# force and pressure that every imaginary-mode attribution in the structure
# files quotes.
#
# Environment:
#   CARGO_TARGET_DIR   honoured as usual; set it to a private directory when
#                      other contributors or shells are building the same tree.
#   GXTB_PHONON_LOG    directory for the per-test logs (default: a temporary
#                      directory printed at the end).
#
# The script never edits the tests. If a measured time disagrees with the
# `#[ignore]` reason string, update the reason string — do not widen a
# threshold, and do not drop a structure that misbehaves.

set -u
cd "$(dirname "$0")/../.."

log_dir="${GXTB_PHONON_LOG:-$(mktemp -d)}"
mkdir -p "$log_dir"

# (target, test name) pairs, in the suite's own order: high symmetry and few
# atoms first, so a phase or assignment error is pinned down on a small system
# before the atom count grows. Reversing this order leaves a discrepancy in a
# large system unattributable to any mechanism.
ALL_TESTS=(
  # tier "fixtures": integrity — no SCF, milliseconds, NOT ignored
  "phonon_fixtures:the_cubic_binary_fixtures_have_their_defining_coordination"
  "phonon_fixtures:the_anisotropic_fixtures_have_their_defining_coordination"
  "phonon_fixtures:the_large_fixtures_have_their_defining_coordination"
  # tier "equilibrium": site-symmetry identities and the distance from the
  # model's own stationary point — one SCF + gradient + stress per fixture,
  # far cheaper than a Hessian. Run these FIRST: they attribute every
  # imaginary mode the structure files report, and they catch a broken image
  # sum or gradient block before any Hessian is paid for.
  "phonon_equilibrium:cubic_fixtures_have_zero_force_and_isotropic_stress_by_symmetry"
  "phonon_equilibrium:anisotropic_fixtures_respect_their_site_symmetry"
  "phonon_equilibrium:ferrocene_probes_report_how_far_the_idealized_geometries_are_from_equilibrium"
  # tier "control": the torus-shape and axis-relabelling attribution controls.
  # Run these when a degeneracy gate fails — they say whether the k mesh or
  # the assembly is responsible.
  "phonon_structures:nacl_gamma_degeneracy_depends_on_the_shape_of_the_bvk_torus"
  "phonon_structures:rocksalt_spectra_are_invariant_under_relabelling_equivalent_lattice_axes"
  # tier "gamma": Γ identity + degeneracy batteries, structures 1-3
  "phonon_structures:rocksalt_nacl_identities_and_cubic_degeneracy"
  "phonon_structures:distorted_rocksalt_keeps_the_identities_without_the_symmetry"
  "phonon_structures:zincblende_zns_identities_and_cubic_degeneracy"
  "phonon_structures:fluorite_caf2_identities_and_three_threefold_multiplets"
  # tier "gamma": structures 4-7
  "phonon_structures_polar:wurtzite_zno_gamma_has_four_doublets_and_four_singlets"
  "phonon_structures_polar:rutile_tio2_gamma_pattern_survives_the_screw_axis"
  "phonon_structures_polar:perovskite_srtio3_gamma_is_five_threefold_multiplets"
  "phonon_structures_polar:perovskite_srtio3_soft_mode_against_the_torus"
  "phonon_structures_polar:layered_licoo2_gamma_pattern_and_stacking_anisotropy"
  # tier "anisotropy": the polar-crystal Z*/ε∞ site-symmetry gates, the
  # frozen-phonon two-route gate and the direction-dependent LO-TO splitting
  # (structure 4); the perovskite Born-charge anomaly gated on site symmetry
  # (structure 6)
  "phonon_structures_polar:wurtzite_zno_anisotropic_born_charges_and_direction_dependent_lo_to"
  "phonon_structures_polar:perovskite_srtio3_born_charges_respect_site_symmetry_and_report_the_anomaly"
  "phonon_structures_polar:layered_licoo2_born_charges_and_screening_are_uniaxial_about_the_stacking_axis"
  # tier "gamma": structures 8-9
  "phonon_structures_complex:spinel_mgal2o4_gamma_is_three_singlets_three_doublets_and_eleven_triples"
  "phonon_structures_complex:ferrocene_molecule_projects_six_rigid_body_directions_and_has_no_triples"
  "phonon_structures_complex:ferrocene_in_a_box_reproduces_the_molecular_frequencies"
  "phonon_structures_complex:ferrocene_crystal_identities_and_the_librational_band"
  # tier: complex-q identities (no degeneracy claim on the anisotropic tori;
  # the [1,1,2] ones DO preserve the point group and gate the zone-boundary
  # doubling the screw axis forces)
  "phonon_structures:rocksalt_nacl_complex_wavevector_identities"
  "phonon_structures:zincblende_zns_complex_wavevector_identities"
  "phonon_structures:fluorite_caf2_complex_wavevector_identities"
  "phonon_structures_polar:wurtzite_zno_zone_boundary_identities_on_a_symmetry_preserving_torus"
  "phonon_structures_polar:rutile_tio2_zone_boundary_identities_along_the_screw_axis"
  "phonon_structures_polar:layered_licoo2_identities_at_a_nontrivial_wavevector"
  # tier: Born charges and LO-TO
  "phonon_structures:rocksalt_charge_flow_vanishes_on_the_inversion_centre_and_survives_the_distortion"
  "phonon_structures:fluorite_born_charges_are_not_the_response_free_answer"
  "phonon_structures:dfpt_born_charges_of_the_cubic_binaries_move_with_the_bvk_length"
  "phonon_structures:rocksalt_lo_to_splitting_is_direction_independent_in_a_cubic_crystal"
  # tier: two-route agreement and the supercell-folding identity
  "phonon_structures:rocksalt_nacl_analytic_and_frozen_phonon_agree"
  "phonon_structures:rocksalt_nacl_dfpt_matches_the_supercell_folding_at_a_complex_phase"
  # tier "gaps" (added): the four gates the suite was missing.
  #  * eps_inf symmetric AND positive definite, on all five fixtures at once —
  #    the CHEAPEST gate in the whole file (measured 11 s) and the only one
  #    that falsifies a eps_inf the crystal cannot have.
  #  * the SPECTRUM-UNION folding identity (the design notes gate (d) in the form the
  #    matrix-level gates do not state) + the measured degeneracy floor.
  #  * the degeneracy floor of all four leading structures against the design notes'
  #    0.05 cm^-1 target (measured: NaCl 1.262e-10, ZnS 6.025e-10, CaF2
  #    1.223e-10, ZnO 2.000e-9 cm^-1 — 891 s for the four).
  #  * ZnS and CaF2 brought up to the NaCl protocol: two-route frozen phonon,
  #    eps_inf + LO-TO, acoustic-dispersion sign (ZnS measured 725 s).
  "phonon_structures_gaps:every_structure_has_a_symmetric_positive_definite_dielectric_tensor"
  "phonon_structures_gaps:the_spectrum_union_folds_and_the_degeneracy_floor_is_measured"
  "phonon_structures_gaps:the_degeneracy_floor_of_every_structure_is_measured"
  "phonon_structures_gaps:zincblende_zns_two_route_lo_to_and_acoustic_dispersion"
  "phonon_structures_gaps:fluorite_caf2_two_route_lo_to_and_acoustic_dispersion"
)

GAMMA_ONLY="_gamma_|gamma_has|gamma_pattern|gamma_is_|identities_and_cubic|identities_and_three|survives_the_screw_axis"
EQUILIBRIUM_ONLY="by_symmetry|site_symmetry|from_equilibrium"
# The subset that has been measured at under ~20 minutes per gate, i.e. what
# fits in one sitting. Everything outside it is listed in the cost table above.
CHEAP_ONLY="defining_coordination|by_symmetry|site_symmetry|from_equilibrium|\
rocksalt_nacl_identities_and_cubic|distorted_rocksalt|zincblende_zns_identities|\
fluorite_caf2_identities|no_triples|charge_flow_vanishes|response_free_answer|\
move_with_the_bvk_length|wurtzite_zno_gamma_has|licoo2_gamma_pattern|\
srtio3_gamma_is_five|relabelling|shape_of_the_bvk_torus|nacl_complex_wavevector|\
frozen_phonon_agree"

selection=()
if [ "$#" -eq 0 ]; then
  selection=("${ALL_TESTS[@]}")
elif [ "$1" = "gamma" ] || [ "$1" = "equilibrium" ] || [ "$1" = "cheap" ]; then
  case "$1" in
    gamma) filter="$GAMMA_ONLY" ;;
    cheap) filter="$CHEAP_ONLY" ;;
    *) filter="$EQUILIBRIUM_ONLY" ;;
  esac
  for entry in "${ALL_TESTS[@]}"; do
    if printf '%s' "${entry#*:}" | grep -qE "$filter"; then
      selection+=("$entry")
    fi
  done
else
  for pattern in "$@"; do
    for entry in "${ALL_TESTS[@]}"; do
      case "${entry#*:}" in
        *"$pattern"*) selection+=("$entry") ;;
      esac
    done
  done
fi

if [ "${#selection[@]}" -eq 0 ]; then
  echo "no phonon-suite test matched: $*"
  exit 2
fi

echo "== building the test binaries (release) =="
if ! cargo build --release --tests >"$log_dir/build.log" 2>&1; then
  tail -40 "$log_dir/build.log"
  echo "BUILD FAILED — see $log_dir/build.log"
  exit 1
fi

printf '\n%-58s %-34s %9s %s\n' "TEST" "TARGET" "SECONDS" "RESULT"
printf '%s\n' "---------------------------------------------------------------------------------------------------------"

failures=0
for entry in "${selection[@]}"; do
  target="${entry%%:*}"
  name="${entry#*:}"
  started=$(date +%s)
  # `--ignored` is harmless for the non-ignored fixture tests: an exact test
  # name that is not ignored simply reports "0 filtered out", so the two tiers
  # are run in one loop rather than in two that could drift apart.
  if cargo test --release --test "$target" -- --nocapture --test-threads=1 --exact "$name" \
      >"$log_dir/$name.log" 2>&1; then
    result="ok"
  elif cargo test --release --test "$target" -- --ignored --nocapture --test-threads=1 --exact "$name" \
      >"$log_dir/$name.log" 2>&1; then
    result="ok"
  else
    result="FAILED"
    failures=$((failures + 1))
  fi
  elapsed=$(( $(date +%s) - started ))
  printf '%-58s %-34s %9s %s\n' "${name:0:58}" "$target" "$elapsed" "$result"
done

printf '\n== measured wall time per gate is what the #[ignore] reason strings quote ==\n'
echo "logs: $log_dir"

# The measured identity values, pulled out of the logs so a calibration run
# produces the numbers a report needs without re-reading every log by hand.
printf '\n== identity measurements ==\n'
grep -h -E "RAW translation invariance|RAW ‖D\(Γ\)|RAW Hermiticity|degeneracy signature|multiplet multiset|worst \|D_DFPT|worst frequency gap|time reversal|deviation from diag|anisotropy [0-9]|two-route|differ by at most|screw partners|spread in \(Z|Σ_κ Z\*_κ|ω_LO|charge-flow magnitude|Z\* − Z\*_frozen|rigid-body rank|translational sum rule|SPECTRUM-UNION|DEGENERACY FLOOR|ε∞ eigenvalues|uniaxial ε∞" \
  "$log_dir"/*.log 2>/dev/null | sed 's/^/  /' | sort -u

printf '\n== findings (typed refusals and measured model-convention terms) ==\n'
grep -h -E "^FINDING|convention term|representative" "$log_dir"/*.log 2>/dev/null | sed 's/^/  /'

printf '\n== qualitative observations (reported, never gated) ==\n'
grep -h "QUALITATIVE" "$log_dir"/*.log 2>/dev/null | sed 's/^/  /'

if [ "$failures" != "0" ]; then
  echo ""
  echo "$failures phonon gate(s) FAILED — read the log before touching a threshold."
  exit 1
fi
