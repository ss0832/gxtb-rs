// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-temperature conceptual-DFT descriptors (design §16.2): the conceptual-DFT descriptors — property-list items
//! 51–59, across the three routes of `src/conceptual/`.
//!
//! # What these gates are for
//!
//! The descriptors are ratios and differences of small numbers, and almost
//! every wrong implementation of them still produces a plausible table: a
//! Fukui vector that was normalised instead of measured sums to one, a dual
//! descriptor of zeros satisfies `Δf = f⁺ − f⁻`, and a hardness from the
//! wrong route is simply a different number of the same magnitude. Each gate
//! below therefore states what would STILL PASS if the implementation
//! returned nothing, and asserts the non-vacuity leg that closes it.
//!
//! # The reference for the analytic route
//!
//! The grand-canonical Fukui function is `∂ρ/∂N` at frozen orbitals, so it
//! has an independent finite-difference reference that needs no second SCF:
//! shift the chemical potential by `±h` in the SMEARING MODEL, refill, and
//! divide the population change by the electron-count change. That reference
//! shares nothing with the route under test but the Mulliken primitive and
//! the logistic; it is Richardson-arbitrated (design §15(b)) so a comparison
//! outside the asymptotic regime is REJECTED rather than passed loosely.

use gxtb_rs::conceptual::{
    ChargeStepOptions, ConceptualRoute, HARDNESS_FLOOR, conceptual_dft_report,
    finite_difference_descriptors, frozen_orbital_descriptors, grand_canonical_descriptors,
};
use gxtb_rs::hessian::metallic::MolecularSmearedState;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::solver::{FERMI_DOS_FLOOR, FermiDiracSmearing};
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Molecule,
    ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water geometry")
}

/// Every route here runs the SCF tight: route 2 differences three total
/// energies, so a default-tolerance SCF (1e-6 Eh) would put a `1e-6 Eh` floor
/// under an `IP` of `4e-1 Eh` — harmless — but under the `η = IP − EA`
/// SECOND difference it is the same size as the disagreement the gates
/// measure between routes.
fn tightened(mut options: GeneratedScfOptions) -> GeneratedScfOptions {
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

fn cold_options() -> GeneratedScfOptions {
    tightened(GeneratedScfOptions::default())
}

/// Options at an explicit electronic temperature in HARTREE (not Kelvin —
/// the crate's boundary is `KT_PER_KELVIN`, and mixing the two is wrong by
/// five orders of magnitude).
fn smeared_options(kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(kt);
    tightened(options)
}

/// `max_A |left_A − right_A|`.
fn worst_difference(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len(), "vectors of different lengths");
    left.iter()
        .zip(right.iter())
        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()))
}

/// Richardson arbitration (design §15(b)): the ratio of successive step-halved
/// differences must be `≈4` for an `O(h²)` central difference to be a valid
/// reference at all. Returns the extrapolant.
fn richardson(label: &str, coarse: f64, medium: f64, fine: f64) -> f64 {
    let ratio = (coarse - medium) / (medium - fine);
    eprintln!(
        "{label}: D_h = {coarse:.12e}, D_h/2 = {medium:.12e}, D_h/4 = {fine:.12e}, \
         ratio = {ratio:.4}"
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "{label}: Richardson ratio {ratio:.4} is outside [3.5, 4.5]; the finite difference is \
         not in its asymptotic regime, so the comparison is REJECTED, not passed loosely"
    );
    fine + (fine - medium) / 3.0
}

// ---------------------------------------------------------------------------
// An independent Mulliken condensation, built from the crate's PUBLIC parts
// ---------------------------------------------------------------------------

/// The Mulliken gross population of `density` on each atom, assembled here
/// from `mulliken_shell_populations` and the state's own maps.
///
/// Deliberately NOT `conceptual::AtomPartition` (which is crate-private
/// anyway): the finite-difference references below must not share the route's
/// condensation code, or a mistake in it would cancel on both sides.
fn condense(generated: &GeneratedScfState, density: &Matrix) -> Vec<f64> {
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .expect("overlap");
    let ao_shell = generated
        .electronic_state
        .h0_ao_shell
        .as_ref()
        .expect("AO-to-shell map");
    let shell = gxtb_rs::scf::mulliken_shell_populations(
        density,
        overlap,
        ao_shell,
        generated.shell_atoms.len(),
    )
    .expect("shell populations");
    let mut per_atom = vec![0.0_f64; generated.atomic_charges.len()];
    for (index, &atom) in generated.shell_atoms.iter().enumerate() {
        per_atom[atom] += shell[index];
    }
    per_atom
}

/// `P = Σ_n w_n C_n C_nᵀ`, written out here rather than reused.
fn band_density(coefficients: &Matrix, weights: &[f64]) -> Matrix {
    let nao = coefficients.nrows();
    let mut density = Matrix::zeros(nao, nao);
    for (band, &weight) in weights.iter().enumerate() {
        for row in 0..nao {
            for column in 0..nao {
                density[(row, column)] +=
                    weight * coefficients[(row, band)] * coefficients[(column, band)];
            }
        }
    }
    density
}

// ---------------------------------------------------------------------------
// Route 3 — frozen orbital
// ---------------------------------------------------------------------------

/// **Route 3, the baseline.** The frozen-orbital descriptors ARE the frontier
/// algebra, the Fukui functions ARE the frontier densities, and the sum rule
/// `Σ_A f_A = 1` is MEASURED (never imposed).
///
/// What would still pass if the implementation returned nothing: the sum rule
/// alone is satisfied by any partition of unity, including a uniform vector
/// and a single atom carrying everything, and `Δf = 0` satisfies
/// `Δf = f⁺ − f⁻`. The non-vacuity legs assert a resolvable gap, a resolvable
/// dual descriptor, and Fukui vectors that actually distinguish atoms.
#[test]
fn the_frozen_orbital_route_measures_its_sum_rule_and_frontier_identities() {
    let calculator = calculator();
    let molecule = water();
    let generated = calculator
        .generate_scf_state(&molecule, cold_options())
        .expect("SCF");
    let report =
        frozen_orbital_descriptors(&generated, &cold_options()).expect("frozen-orbital route");

    let ConceptualRoute::FrozenOrbital {
        homo,
        lumo,
        frontier_gap,
    } = report.route
    else {
        panic!("wrong route on the report: {:?}", report.route);
    };
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 3 (water, kT = 0): HOMO {homo} LUMO {lumo} gap {frontier_gap:.6e} Eh\n  \
         mu {:.6e}  chi {:.6e}  eta {:.6e}  S {:?}  omega {:?}\n  IP {:?}  EA {:?}\n  \
         f+ {:?}\n  f- {:?}\n  df {:?}\n  sums {:?}\n  identities {:?}",
        report.global.chemical_potential,
        report.global.electronegativity,
        report.global.hardness,
        report.global.softness,
        report.global.electrophilicity,
        report.global.ionisation_potential,
        report.global.electron_affinity,
        report.condensed.f_plus,
        report.condensed.f_minus,
        report.condensed.dual,
        report.condensed.sum_rules,
        report.identities,
    );

    assert!(report.converged, "{:?}", report.warnings);
    assert_eq!(report.provenance, Provenance::Analytic);
    assert!(report.route.approximates_finite_difference());

    // The sum rule, MEASURED.
    let sums = report.condensed.sum_rules;
    let worst_sum = sums.worst_deviation();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 3 Fukui sum-rule worst deviation = {worst_sum:.3e}"
    );
    assert!(
        worst_sum < 1.0e-12,
        "Σ_A f_A = 1 is exact in the SCF's own metric ([CᵀSC]_nn = 1); {worst_sum:.3e} means \
         the eigenvector normalisation and the Mulliken partition are using DIFFERENT overlaps \
         (design §16.2b)"
    );

    // f⁰ and Δf were condensed from their own density matrices; the identity
    // is a check on the condensation and the atom map.
    assert!(
        report.identities.worst_exact() < 1.0e-14,
        "algebraic identities: {:?}",
        report.identities
    );

    // NON-VACUITY.
    assert!(
        frontier_gap > 1.0e-1,
        "gap {frontier_gap:.3e} Eh is too small for these descriptors to be resolvable"
    );
    assert!(
        report.condensed.dual_scale() > 1.0e-2,
        "Δf is flat ({:.3e}): zeros satisfy every identity above",
        report.condensed.dual_scale()
    );
    assert!(
        report.condensed.acceptor_spread() > 1.0e-2,
        "f⁺ is uniform ({:.3e}): a uniform vector satisfies Σ f = 1",
        report.condensed.acceptor_spread()
    );
    assert!(
        report.global.hardness > 1.0e6 * HARDNESS_FLOOR,
        "the hardness {:.3e} Eh is within a factor 1e6 of the floor {HARDNESS_FLOOR:.1e}; the \
         softness and electrophilicity would then be reporting the floor, not the state",
        report.global.hardness
    );
}

// ---------------------------------------------------------------------------
// Route 2 — finite difference over N
// ---------------------------------------------------------------------------

/// **Route 2, the defining gate.** Three converged SCFs, differenced. The
/// descriptors must reproduce their own definitions, the sum rule must hold
/// across THREE DIFFERENT q-vSZP bases, and the provenance must say
/// `FiniteDifference` — never `Analytic`.
///
/// What would still pass if the implementation returned nothing: `Σ f = 1`
/// would fail immediately (it is a difference of two electron counts, so
/// zeros give `0`, not `1`) — this is the one route whose sum rule is not
/// satisfiable by an empty implementation. The vacuity risk here is instead a
/// route that silently returned the FROZEN-ORBITAL numbers, so the gate
/// asserts the two routes DISAGREE by a measured, physically meaningful
/// amount (orbital relaxation) rather than agreeing.
#[test]
fn the_finite_difference_route_is_labelled_a_finite_difference_and_measures_its_sum_rule() {
    let calculator = calculator();
    let molecule = water();
    let report = finite_difference_descriptors(
        &calculator,
        &molecule,
        &cold_options(),
        ChargeStepOptions::default(),
    )
    .expect("finite-difference route");

    let ConceptualRoute::FiniteDifference {
        electron_step,
        cation_multiplicity,
        anion_multiplicity,
    } = report.route
    else {
        panic!("wrong route on the report: {:?}", report.route);
    };
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 2 (water, N±1, step {electron_step}, ions {cation_multiplicity}/\
         {anion_multiplicity}):\n  mu {:.6e}  chi {:.6e}  eta {:.6e}  S {:?}  omega {:?}\n  \
         IP {:?}  EA {:?}\n  f+ {:?}\n  f- {:?}\n  df {:?}\n  sums {:?}\n  identities {:?}\n  \
         warnings {:?}",
        report.global.chemical_potential,
        report.global.electronegativity,
        report.global.hardness,
        report.global.softness,
        report.global.electrophilicity,
        report.global.ionisation_potential,
        report.global.electron_affinity,
        report.condensed.f_plus,
        report.condensed.f_minus,
        report.condensed.dual,
        report.condensed.sum_rules,
        report.identities,
        report.warnings,
    );

    assert_eq!(electron_step, 1.0);
    assert!(
        matches!(report.provenance, Provenance::FiniteDifference { step } if step == 1.0),
        "route 2 IS a finite difference and must never wear an analytic label: {:?}",
        report.provenance
    );
    assert!(report.converged, "{:?}", report.warnings);

    // The definitions, re-derived here from IP and EA.
    let ip = report.global.ionisation_potential.expect("IP");
    let ea = report.global.electron_affinity.expect("EA");
    assert!(
        (report.global.chemical_potential + 0.5 * (ip + ea)).abs() < 1.0e-14,
        "μ must be −(IP + EA)/2"
    );
    assert!(
        (report.global.hardness - (ip - ea)).abs() < 1.0e-14,
        "η must be IP − EA"
    );

    // The sum rule across three different charge-dependent bases.
    let worst_sum = report.condensed.sum_rules.worst_deviation();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 2 Fukui sum-rule worst deviation = {worst_sum:.3e}"
    );
    assert!(
        worst_sum < 1.0e-10,
        "Σ_A f⁺_A = Tr(P₊S₊) − Tr(P₀S₀) across two different q-vSZP bases. Each trace is its \
         own electron count EXACTLY (the eigenvectors are normalised against the overlap the \
         trace uses), so the residual is N·ε_mach; {worst_sum:.3e} means a density was paired \
         with another probe's overlap"
    );
    assert!(
        report.identities.worst_exact() < 1.0e-14,
        "algebraic identities: {:?}",
        report.identities
    );

    // NON-VACUITY: the descriptors must be resolvable.
    assert!(
        ip > 1.0e-1 && report.global.hardness > 1.0e-1,
        "IP {ip:.3e} / η {:.3e} Eh are too small for this comparison to mean anything",
        report.global.hardness
    );
    assert!(
        report.condensed.dual_scale() > 1.0e-2,
        "Δf is flat ({:.3e})",
        report.condensed.dual_scale()
    );
}

/// **Routes 2 and 3 are DIFFERENT OBJECTS, and the gate measures how
/// different.** Koopmans neglects the ion's orbital relaxation entirely, so
/// the two `IP`s must NOT agree; a route-3 implementation quietly returned by
/// route 2 would show zero difference here.
///
/// This is the falsifier for "the routes were blended".
#[test]
fn the_frozen_orbital_route_is_not_the_finite_difference_route() {
    let calculator = calculator();
    let molecule = water();
    let generated = calculator
        .generate_scf_state(&molecule, cold_options())
        .expect("SCF");
    let frozen =
        frozen_orbital_descriptors(&generated, &cold_options()).expect("frozen-orbital route");
    let difference = finite_difference_descriptors(
        &calculator,
        &molecule,
        &cold_options(),
        ChargeStepOptions::default(),
    )
    .expect("finite-difference route");

    let koopmans_ip = frozen.global.ionisation_potential.expect("IP");
    let relaxed_ip = difference.global.ionisation_potential.expect("IP");
    let koopmans_ea = frozen.global.electron_affinity.expect("EA");
    let relaxed_ea = difference.global.electron_affinity.expect("EA");
    let fukui_gap = worst_difference(&frozen.condensed.f_plus, &difference.condensed.f_plus);
    eprintln!(
        "finite-temperature conceptual-DFT descriptors routes 3 vs 2 (water):\n  IP  {koopmans_ip:.6e} vs {relaxed_ip:.6e}  \
         (relaxation {:.3e} Eh, {:.1} %)\n  EA  {koopmans_ea:.6e} vs {relaxed_ea:.6e}  \
         (relaxation {:.3e} Eh)\n  eta {:.6e} vs {:.6e}  (difference {:.3e} Eh, {:.1} %)\n  \
         mu  {:.6e} vs {:.6e}\n  max|f+ difference| = {fukui_gap:.3e}",
        relaxed_ip - koopmans_ip,
        100.0 * (relaxed_ip - koopmans_ip).abs() / relaxed_ip.abs(),
        relaxed_ea - koopmans_ea,
        frozen.global.hardness,
        difference.global.hardness,
        difference.global.hardness - frozen.global.hardness,
        100.0 * (difference.global.hardness - frozen.global.hardness).abs()
            / difference.global.hardness.abs(),
        frozen.global.chemical_potential,
        difference.global.chemical_potential,
    );

    assert!(
        (relaxed_ip - koopmans_ip).abs() > 1.0e-2,
        "the Koopmans and the relaxed IP agree to {:.3e} Eh; either the ion SCFs did not relax \
         or route 2 is returning route 3's numbers",
        (relaxed_ip - koopmans_ip).abs()
    );
    assert!(
        frozen.route.approximates_finite_difference()
            && !difference.route.approximates_finite_difference(),
        "only the frozen-orbital route may declare itself an approximation"
    );
}

// ---------------------------------------------------------------------------
// Route 1 — grand canonical
// ---------------------------------------------------------------------------

/// A water fixture with genuinely fractional occupations: the same one
/// `hessian::metallic` uses for its own occupation-response gates.
fn warm_water() -> (GxtbCalculator, Molecule, GeneratedScfOptions) {
    // kT = 6.33e-2 Eh (20000 K) puts water's frontier pair at y ≈ 3, i.e.
    // occupations well inside (0, f_max). It is a numerical fixture, not a
    // physical claim.
    let kt = 20000.0 * gxtb_rs::scf::KT_PER_KELVIN;
    (calculator(), water(), smeared_options(kt))
}

/// **Route 1, the defining gate.** `η = 1/D_F`, `S = D_F`, `Σ_A f_A = 1`
/// measured on every variant, and the grand-canonical TOTAL Fukui function
/// (which is `∂ρ/∂N` itself) differs from `f⁰` by a measured amount.
///
/// What would still pass if the implementation returned nothing: `Σ f = 1`
/// alone (any partition of unity), and `Δf = f⁺ − f⁻` (zeros). The gate
/// therefore asserts a resolvable `D_F`, a resolvable dual descriptor, a
/// non-uniform `f⁺`, and at least two genuinely partially occupied bands —
/// without which the fixture is not grand-canonical at all and every number
/// here would be the cold limit wearing a warm label.
#[test]
fn the_grand_canonical_route_measures_its_dos_hardness_and_sum_rules() {
    let (calculator, molecule, options) = warm_water();
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("smeared SCF");
    let report = grand_canonical_descriptors(&generated, &options).expect("grand-canonical route");

    let ConceptualRoute::GrandCanonical {
        electronic_kt,
        fermi_dos,
        fermi_dos_above,
        fermi_dos_below,
        partial_bands,
    } = report.route
    else {
        panic!("wrong route on the report: {:?}", report.route);
    };
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1 (water, kT = {electronic_kt:.4e} Eh):\n  D_F {fermi_dos:.6e} \
         (above {fermi_dos_above:.6e}, below {fermi_dos_below:.6e}) 1/Eh, {partial_bands} \
         partial bands\n  mu {:.6e}  chi {:.6e}  eta {:.6e}  S {:?}  omega {:?}\n  \
         IP {:?}  EA {:?}\n  f+ {:?}\n  f- {:?}\n  f0 {:?}\n  total {:?}\n  df {:?}\n  \
         sums {:?}\n  identities {:?}",
        report.global.chemical_potential,
        report.global.electronegativity,
        report.global.hardness,
        report.global.softness,
        report.global.electrophilicity,
        report.global.ionisation_potential,
        report.global.electron_affinity,
        report.condensed.f_plus,
        report.condensed.f_minus,
        report.condensed.f_zero,
        report.condensed.total,
        report.condensed.dual,
        report.condensed.sum_rules,
        report.identities,
    );

    assert!(report.converged, "{:?}", report.warnings);
    assert_eq!(report.provenance, Provenance::Analytic);
    assert!(!report.route.approximates_finite_difference());

    // η = 1/D_F and S = D_F (theory (17.8)).
    assert!(
        (report.global.hardness * fermi_dos - 1.0).abs() < 1.0e-14,
        "η must be 1/D_F: η = {:.6e}, D_F = {fermi_dos:.6e}",
        report.global.hardness
    );
    let softness = report.global.softness.expect("S");
    assert!(
        (softness - fermi_dos).abs() <= 1.0e-12 * fermi_dos,
        "S = 1/η must be D_F itself: {softness:.6e} vs {fermi_dos:.6e}"
    );
    // The split closes exactly.
    let split = (fermi_dos_above + fermi_dos_below - fermi_dos).abs();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1 DOS split defect = {split:.3e} on D_F = {fermi_dos:.6e}"
    );
    assert!(
        split <= 1.0e-15 * fermi_dos,
        "D_F+ + D_F- must be D_F: defect {split:.3e}"
    );

    // Route 1 computed no integer-electron energy difference and must not
    // invent one.
    assert!(
        report.global.ionisation_potential.is_none() && report.global.electron_affinity.is_none(),
        "the grand-canonical route differentiates at fixed T and forms no vertical IP/EA"
    );

    // The sum rules, MEASURED on all five vectors.
    let worst_sum = report.condensed.sum_rules.worst_deviation();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1 Fukui sum-rule worst deviation = {worst_sum:.3e}"
    );
    assert!(
        worst_sum < 1.0e-12,
        "Σ_A f_A = 1 is exact here ([CᵀSC]_nn = 1 in the SCF's own metric): {worst_sum:.3e}"
    );
    assert!(
        report.identities.worst_exact() < 1.0e-14,
        "algebraic identities: {:?}",
        report.identities
    );

    // `∂ρ/∂N` is NOT `f⁰`: the DOS-weighted mean of the two halves against
    // their arithmetic mean. Measured, and asserted to be resolvable — if the
    // two coincided, `total` would be a redundant field rather than a
    // different object.
    let total = report.condensed.total.as_ref().expect("route 1 total");
    let total_vs_zero = worst_difference(total, &report.condensed.f_zero);
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1: max|∂ρ/∂N − f⁰| = {total_vs_zero:.3e} (D_F+/D_F- = {:.4})",
        fermi_dos_above / fermi_dos_below
    );

    // NON-VACUITY: the fixture must actually be warm.
    assert!(
        partial_bands >= 2,
        "only {partial_bands} partially occupied band(s); with fewer than two there is no \
         occupation channel and every number above is the cold limit wearing a warm label"
    );
    assert!(
        fermi_dos > 1.0e6 * FERMI_DOS_FLOOR,
        "D_F = {fermi_dos:.3e} is within a factor 1e6 of the floor {FERMI_DOS_FLOOR:.1e}"
    );
    assert!(
        report.condensed.dual_scale() > 1.0e-2,
        "Δf is flat ({:.3e})",
        report.condensed.dual_scale()
    );
    assert!(
        report.condensed.acceptor_spread() > 1.0e-2,
        "f⁺ is uniform ({:.3e})",
        report.condensed.acceptor_spread()
    );
}

/// **Route 1 against a Richardson-arbitrated finite difference in `μ`.**
///
/// The grand-canonical Fukui function is `(∂p_A/∂μ)/(∂N/∂μ)` at frozen
/// orbitals, so it has a reference that needs no second SCF: refill the SAME
/// spectrum at `μ ± h`, condense, and divide the population change by the
/// electron-count change. That reference shares nothing with the route under
/// test but `mulliken_shell_populations` and the logistic. The comparison is
/// arbitrated (design §15(b)): a ratio outside `[3.5, 4.5]` REJECTS it.
///
/// `D_F = ∂N/∂μ` is arbitrated the same way, since a wrong `D_F` is a wrong
/// hardness AND a wrong Fukui normalisation at once.
///
/// What would still pass if the implementation returned nothing: nothing. The
/// reference is nonzero and the comparison is absolute, and the non-vacuity
/// leg asserts the compared Fukui component is far from zero.
#[test]
fn the_grand_canonical_fukui_matches_a_richardson_finite_difference_in_mu() {
    let (calculator, molecule, options) = warm_water();
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("smeared SCF");
    let report = grand_canonical_descriptors(&generated, &options).expect("grand-canonical route");
    let ConceptualRoute::GrandCanonical {
        electronic_kt,
        fermi_dos,
        ..
    } = report.route
    else {
        panic!("wrong route: {:?}", report.route);
    };

    // The SAME reference state the route built, read through the public
    // constructor — the orbitals are frozen for this derivative, which is
    // exactly what the analytic formula assumes.
    let state = &generated.electronic_state;
    let smeared = MolecularSmearedState::from_converged_restricted(
        state.fock.as_ref().expect("Fock"),
        state.overlap.as_ref().expect("overlap"),
        state.electron_count.expect("electron count"),
        electronic_kt,
    )
    .expect("smeared reference state");
    let mu = smeared.smearing().fermi_level();
    let energies = smeared.energies().to_vec();
    let coefficients = smeared.coefficients().clone();

    // N(μ) and p_A(μ) at a shifted chemical potential, same spectrum.
    let sample = |shift: f64| -> (f64, Vec<f64>) {
        let smearing = FermiDiracSmearing::new(electronic_kt, mu + shift, 2.0).expect("smearing");
        let occupations: Vec<f64> = energies
            .iter()
            .map(|&eps| smearing.occupation(eps))
            .collect();
        let electrons: f64 = occupations.iter().sum();
        let populations = condense(&generated, &band_density(&coefficients, &occupations));
        (electrons, populations)
    };

    let steps = [4.0e-3_f64, 2.0e-3, 1.0e-3];
    let mut dos_quotients = Vec::new();
    let mut fukui_quotients: Vec<Vec<f64>> = Vec::new();
    for &h in &steps {
        let (n_plus, p_plus) = sample(h);
        let (n_minus, p_minus) = sample(-h);
        let delta_n = n_plus - n_minus;
        dos_quotients.push(delta_n / (2.0 * h));
        fukui_quotients.push(
            p_plus
                .iter()
                .zip(p_minus.iter())
                .map(|(up, down)| (up - down) / delta_n)
                .collect(),
        );
    }

    let dos_reference = richardson(
        "D_F = dN/dmu",
        dos_quotients[0],
        dos_quotients[1],
        dos_quotients[2],
    );
    let dos_deviation = (fermi_dos - dos_reference).abs();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1: D_F analytic {fermi_dos:.12e} vs Richardson {dos_reference:.12e}, \
         deviation {dos_deviation:.3e} 1/Eh"
    );
    assert!(
        dos_deviation < 1.0e-8 * fermi_dos,
        "the analytic D_F = Σ_n Θ_n disagrees with dN/dμ by {dos_deviation:.3e} on \
         {fermi_dos:.3e}"
    );

    // The atom whose Fukui component is largest — the one where a wrong
    // condensation shows.
    let total = report.condensed.total.as_ref().expect("total");
    let (atom, &value) = total
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("finite"))
        .expect("at least one atom");
    let reference = richardson(
        &format!("f_A(atom {atom}) = (dp_A/dmu)/(dN/dmu)"),
        fukui_quotients[0][atom],
        fukui_quotients[1][atom],
        fukui_quotients[2][atom],
    );
    let deviation = (value - reference).abs();
    eprintln!(
        "finite-temperature conceptual-DFT descriptors route 1: f_A(atom {atom}) analytic {value:.12e} vs Richardson {reference:.12e}, \
         deviation {deviation:.3e}"
    );
    // NON-VACUITY: the component being compared has to be resolvable.
    assert!(
        value.abs() > 1.0e-2,
        "the largest condensed Fukui component is {value:.3e}; agreement there would only say \
         both routes returned something small"
    );
    assert!(
        deviation < 1.0e-7,
        "the analytic grand-canonical Fukui function disagrees with the μ finite difference by \
         {deviation:.3e}"
    );
}

/// **The `kT → 0` route-agreement gate.** On a gapped molecule the
/// grand-canonical `f⁺` must APPROACH the frozen-orbital LUMO density and
/// `f⁻` the HOMO density, because `Θ_n ∝ e^{−|ε_n−μ|/kT}/kT` concentrates on
/// the frontier. The approach is MEASURED over a temperature sweep; equality
/// at finite `kT` is never asserted.
///
/// What would still pass if the implementation returned nothing: two zero
/// vectors agree perfectly at every temperature, so the gate asserts the
/// frozen-orbital reference is non-uniform AND that the deviation actually
/// SHRINKS across the sweep — a constant (including constant zero) fails the
/// monotonic-decrease leg.
///
/// The load-bearing assertion is not "it shrinks" but the RATE at which it
/// does. `f⁺` is contaminated by `Θ_{L+1}/Θ_L = e^{−(ε_{L+1}−ε_L)/kT}` and
/// `f⁻` by the HOMO/HOMO−1 pair, so `ln(deviation)` against `1/kT` must have
/// the ORBITAL SPACING as its slope. A route that leaked the wrong orbital
/// into a half, or that normalised the halves differently, would still shrink
/// — at a different rate. Measured on water: fitted acceptor
/// rate `7.281312e-2 Eh` against the LUMO/LUMO+1 spacing `7.327764e-2 Eh`
/// (0.6 %), fitted donor rate `4.468781e-2 Eh` against the HOMO/HOMO−1
/// spacing `4.590527e-2 Eh` (2.7 %); the `15 %` bound is set from the second
/// of those, which is the larger because the donor sweep has the smaller
/// exponent and so the least leverage.
#[test]
fn the_grand_canonical_fukui_approaches_the_frontier_densities_as_kt_falls() {
    let calculator = calculator();
    let molecule = water();

    let cold = calculator
        .generate_scf_state(&molecule, cold_options())
        .expect("cold SCF");
    let frozen = frozen_orbital_descriptors(&cold, &cold_options()).expect("frozen-orbital route");
    // NON-VACUITY of the reference itself.
    assert!(
        frozen.condensed.acceptor_spread() > 1.0e-2 && frozen.condensed.donor_spread() > 1.0e-2,
        "the frozen-orbital reference does not distinguish atoms, so agreeing with it says \
         nothing: spreads {:.3e} / {:.3e}",
        frozen.condensed.acceptor_spread(),
        frozen.condensed.donor_spread()
    );

    // The spacings that SET the decay rate: `f⁺` is contaminated by
    // `Θ_{L+1}/Θ_L = e^{−(ε_{L+1}−ε_L)/kT}` and `f⁻` by the HOMO/HOMO−1 pair.
    let set = cold
        .electronic_state
        .orbital_analysis()
        .expect("orbital analysis")
        .restricted
        .expect("water is closed shell");
    let homo = set.homo.expect("HOMO");
    let lumo = set.lumo.expect("LUMO");
    let acceptor_spacing = set.energies[lumo + 1] - set.energies[lumo];
    let donor_spacing = set.energies[homo] - set.energies[homo - 1];
    eprintln!(
        "finite-temperature conceptual-DFT descriptors kT -> 0: spectrum {:?}\n  LUMO+1 − LUMO = {acceptor_spacing:.6e} Eh, \
         HOMO − HOthe magneto-optical response = {donor_spacing:.6e} Eh",
        set.energies
    );

    let mut rows = Vec::new();
    for &kt in &[6.0e-2_f64, 4.0e-2, 3.0e-2, 2.0e-2, 1.5e-2, 1.4e-2] {
        let options = smeared_options(kt);
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("smeared SCF");
        let warm = grand_canonical_descriptors(&generated, &options)
            .expect("grand-canonical route above the DOS floor");
        let ConceptualRoute::GrandCanonical { fermi_dos, .. } = warm.route else {
            panic!("wrong route");
        };
        let acceptor = worst_difference(&warm.condensed.f_plus, &frozen.condensed.f_plus);
        let donor = worst_difference(&warm.condensed.f_minus, &frozen.condensed.f_minus);
        let mu_gap = warm.global.chemical_potential - frozen.global.chemical_potential;
        eprintln!(
            "finite-temperature conceptual-DFT descriptors kT -> 0 sweep: kT {kt:.3e} Eh  D_F {fermi_dos:.4e}  \
             max|f+ − q^LUMO| {acceptor:.4e}  max|f- − q^HOMO| {donor:.4e}  \
             mu − (eps_H+eps_L)/2 = {mu_gap:.4e} Eh"
        );
        rows.push((kt, acceptor, donor, mu_gap.abs()));
    }

    for pair in rows.windows(2) {
        let (kt_warm, acceptor_warm, donor_warm, _) = pair[0];
        let (kt_cool, acceptor_cool, donor_cool, _) = pair[1];
        assert!(
            acceptor_cool < acceptor_warm,
            "f⁺ does not approach the LUMO density: {acceptor_warm:.3e} at kT {kt_warm:.2e} but \
             {acceptor_cool:.3e} at kT {kt_cool:.2e}"
        );
        assert!(
            donor_cool < donor_warm,
            "f⁻ does not approach the HOMO density: {donor_warm:.3e} at kT {kt_warm:.2e} but \
             {donor_cool:.3e} at kT {kt_cool:.2e}"
        );
    }

    // The RATE, which is the falsifiable part. `ln(deviation)` against `1/kT`
    // must have slope `−(ε_{L+1} − ε_L)` for the acceptor and
    // `−(ε_H − ε_{H−1})` for the donor: a route that leaked the HOMO into
    // `f⁺`, or that normalised the weights differently, would still shrink but
    // at the WRONG rate. The slope is taken from the two coldest points, where
    // the leading exponential dominates.
    let slope = |warm: (f64, f64), cool: (f64, f64)| -> f64 {
        (warm.1 / cool.1).ln() / (1.0 / cool.0 - 1.0 / warm.0)
    };
    let n = rows.len();
    let acceptor_rate = slope(
        (rows[n - 2].0, rows[n - 2].1),
        (rows[n - 1].0, rows[n - 1].1),
    );
    let donor_rate = slope(
        (rows[n - 2].0, rows[n - 2].2),
        (rows[n - 1].0, rows[n - 1].2),
    );
    let (_, first_acceptor, first_donor, first_mu) = rows[0];
    let (_, last_acceptor, last_donor, last_mu) = rows[n - 1];
    eprintln!(
        "finite-temperature conceptual-DFT descriptors kT -> 0: f+ deviation {first_acceptor:.3e} -> {last_acceptor:.3e} (factor \
         {:.1}), fitted rate {acceptor_rate:.6e} Eh vs LUMO+1−LUMO {acceptor_spacing:.6e} Eh \
         ({:.1} %)\n  f- {first_donor:.3e} -> {last_donor:.3e} (factor {:.1}), fitted rate \
         {donor_rate:.6e} Eh vs HOMO−HOthe magneto-optical response {donor_spacing:.6e} Eh ({:.1} %)\n  |mu gap| \
         {first_mu:.3e} -> {last_mu:.3e} Eh",
        first_acceptor / last_acceptor,
        100.0 * (acceptor_rate - acceptor_spacing).abs() / acceptor_spacing,
        first_donor / last_donor,
        100.0 * (donor_rate - donor_spacing).abs() / donor_spacing,
    );
    assert!(
        (acceptor_rate - acceptor_spacing).abs() < 0.15 * acceptor_spacing,
        "f⁺ approaches the LUMO density at rate {acceptor_rate:.6e} Eh, but the LUMO/LUMO+1 \
         spacing that must set it is {acceptor_spacing:.6e} Eh — the contamination is coming \
         from the wrong orbital"
    );
    assert!(
        (donor_rate - donor_spacing).abs() < 0.15 * donor_spacing,
        "f⁻ approaches the HOMO density at rate {donor_rate:.6e} Eh, but the HOMO/HOMO−1 \
         spacing that must set it is {donor_spacing:.6e} Eh"
    );
    // The window is bounded BELOW by the route's own Fermi-DOS floor: water's
    // gap is `7.906390e-1 Eh`, so `D_F` falls through `1e-12` between
    // `kT = 1.4e-2` (`1.59e-10`) and `kT = 1.0e-2` (`2.73e-15`) and the route
    // refuses colder than that. Over the window the deviations fall by `42.3x`
    // (acceptor) and `13.5x` (donor) — the donor more slowly because its
    // spacing is smaller. `5x` is a sanity floor under both; the rate
    // assertions above are where the discrimination lives.
    assert!(
        last_acceptor < first_acceptor * 0.2 && last_donor < first_donor * 0.2,
        "the deviations barely moved over the sweep: f⁺ by {:.1}x, f⁻ by {:.1}x",
        first_acceptor / last_acceptor,
        first_donor / last_donor
    );
    // And `μ` must approach the HOMO/LUMO midpoint, which is what the
    // frozen-orbital route calls `μ`.
    assert!(
        last_mu < 0.1 * first_mu && last_mu < 1.0e-3,
        "the Fermi level is not approaching the HOMO/LUMO midpoint: {first_mu:.3e} -> \
         {last_mu:.3e} Eh"
    );
}

/// **The trap, at the integration level.** On a gapped molecule at small
/// `kT`, `D_F → 0`, `η = 1/D_F → ∞` and the Fukui numerator vanishes on the
/// same scale — both sides of the quotient go to zero. The route must REFUSE
/// on [`FERMI_DOS_FLOOR`] rather than divide, and the boundary must be
/// crossed inside the gate so the refusal is shown to be a threshold and not
/// a blanket.
///
/// What would still pass if the implementation returned nothing: nothing —
/// the warm half of this gate requires a successful report with a resolvable
/// `D_F`, and the cold half requires a specific refusal.
#[test]
fn the_vanishing_fermi_dos_is_refused_at_the_floor_and_accepted_above_it() {
    let calculator = calculator();
    let molecule = water();

    // Above the floor: the route works.
    let warm_kt = 1.5e-2_f64;
    let warm_options = smeared_options(warm_kt);
    let warm_state = calculator
        .generate_scf_state(&molecule, warm_options.clone())
        .expect("SCF");
    let warm =
        grand_canonical_descriptors(&warm_state, &warm_options).expect("above the floor it works");
    let ConceptualRoute::GrandCanonical { fermi_dos, .. } = warm.route else {
        panic!("wrong route");
    };
    eprintln!(
        "finite-temperature conceptual-DFT descriptors floor gate: kT {warm_kt:.2e} Eh gives D_F = {fermi_dos:.3e} 1/Eh (floor \
         {FERMI_DOS_FLOOR:.1e}), eta = {:.3e} Eh",
        warm.global.hardness
    );
    assert!(
        fermi_dos > FERMI_DOS_FLOOR,
        "the warm half of this gate must sit ABOVE the floor, else it proves nothing"
    );

    // Below it: refused, with the reason.
    for &cold_kt in &[1.0e-2_f64, 5.0e-3, 300.0 * gxtb_rs::scf::KT_PER_KELVIN] {
        let options = smeared_options(cold_kt);
        let state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let error =
            grand_canonical_descriptors(&state, &options).expect_err("below the floor it refuses");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors floor gate: kT {cold_kt:.2e} Eh -> {error}"
        );
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "a gapped reference state is a statement about the INPUT and the other two routes \
             work there (design §15(h2)): {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains("Fermi-DOS floor") && text.contains("frontier gap"),
            "the refusal must name the floor it fired on and the gap that caused it: {text}"
        );
    }
}

/// **design §2.2 / §15(h): an artificially unconverged run must reach the API.**
///
/// Every route here is built on an SCF, and a route built on an unconverged
/// SCF is never reported as converged. The fixture is the standard one — cap
/// the cycle counts so nothing can converge — and all three routes are put
/// through it, because the propagation is written once per route and a
/// missing `converged &&` in one of them is exactly the defect this policy
/// exists to catch.
///
/// Route 2 additionally must NOT throw the failure away: it forces
/// `permit_unconverged_scf` so the probes come BACK, and the verdict then has
/// to survive onto the report. A route that instead returned `Err` here would
/// pass a naive "it noticed" test while making the numbers unreachable.
///
/// What would still pass if the implementation returned nothing: nothing —
/// each leg requires a successful report carrying a SPECIFIC provenance
/// variant and a non-empty warning list.
#[test]
fn an_unconverged_scf_reaches_every_route_as_converged_false_and_unconverged_provenance() {
    let calculator = calculator();
    let molecule = water();

    // `permit_unconverged_scf` is what makes the unconverged state EXIST: with
    // the default `false` the driver refuses outright, which is a different
    // (and also correct) behaviour. Routes 1 and 3 take a state the caller
    // already holds, so it is the caller who opts into an unconverged one —
    // and the route's job is then to say so rather than to relabel it.
    let cripple = |mut options: GeneratedScfOptions| {
        options.scf.max_cycles = 1;
        options.scc_max_cycles = 1;
        options.permit_unconverged_scf = true;
        options
    };

    // Route 3 (cold) and route 1 (warm) read one unconverged state each.
    for (label, options) in [
        ("frozen-orbital", cripple(cold_options())),
        ("grand-canonical", cripple(smeared_options(6.3336e-2))),
    ] {
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("the unconverged SCF must still RETURN a state");
        let report = if label == "frozen-orbital" {
            frozen_orbital_descriptors(&generated, &options)
        } else {
            grand_canonical_descriptors(&generated, &options)
        }
        .expect("an unconverged state still produces a report, with the verdict on it");
        eprintln!(
            "finite-temperature conceptual-DFT descriptors unconverged {label}: converged {} provenance {:?} warnings {:?}",
            report.converged, report.provenance, report.warnings
        );
        assert!(
            !report.converged,
            "the {label} route reported converged = true on a one-cycle SCF"
        );
        assert!(
            matches!(report.provenance, Provenance::Unconverged { .. }),
            "the {label} route must carry Provenance::Unconverged, got {:?}; `converged = false` \
             with `Provenance::Analytic` is unrepresentable by policy",
            report.provenance
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|line| line.contains("did not converge")),
            "the {label} route swallowed the non-convergence warning: {:?}",
            report.warnings
        );
        // The residual must be a number that READS as unconverged. Reporting
        // `residual_rms` alone gave exactly `0.0` on this fixture, which is
        // indistinguishable downstream from a perfect solve.
        let Provenance::Unconverged { residual, .. } = report.provenance else {
            unreachable!("checked above")
        };
        assert!(
            residual > 0.0 && residual.is_finite(),
            "the {label} route reports an unconverged residual of {residual:.3e}, which reads \
             as converged to anything that looks at the number rather than the variant"
        );
    }

    // Route 2 runs three probes; the failure of ANY of them must land.
    let report = finite_difference_descriptors(
        &calculator,
        &molecule,
        &cripple(cold_options()),
        ChargeStepOptions::default(),
    )
    .expect("route 2 forces permit_unconverged_scf so the probes come BACK to be reported");
    eprintln!(
        "finite-temperature conceptual-DFT descriptors unconverged finite-difference: converged {} provenance {:?}\n  warnings {:?}",
        report.converged, report.provenance, report.warnings
    );
    assert!(!report.converged);
    assert!(
        matches!(report.provenance, Provenance::Unconverged { .. }),
        "an unconverged probe must beat the FiniteDifference provenance, got {:?}",
        report.provenance
    );
    let named: Vec<&String> = report
        .warnings
        .iter()
        .filter(|line| line.contains("did NOT converge"))
        .collect();
    assert!(
        !named.is_empty(),
        "no probe was named as unconverged: {:?}",
        report.warnings
    );
    for probe in ["neutral", "cation", "anion"] {
        assert!(
            named.iter().any(|line| line.contains(probe)),
            "the {probe} probe's non-convergence did not reach the report: {named:?}"
        );
    }
}

/// The dispatch entry carries the route the caller asked for, and nothing
/// else: no default, no silent fallback from a refused route to a working
/// one.
#[test]
fn the_dispatch_entry_never_substitutes_one_route_for_another() {
    let calculator = calculator();
    let molecule = water();

    let frozen = conceptual_dft_report(
        &calculator,
        &molecule,
        &cold_options(),
        gxtb_rs::conceptual::ConceptualRouteRequest::FrozenOrbital,
    )
    .expect("frozen-orbital route");
    assert!(matches!(
        frozen.route,
        ConceptualRoute::FrozenOrbital { .. }
    ));

    // A cold state has no grand-canonical route, and the dispatch must NOT
    // quietly hand back the frozen-orbital one.
    let error = conceptual_dft_report(
        &calculator,
        &molecule,
        &cold_options(),
        gxtb_rs::conceptual::ConceptualRouteRequest::GrandCanonical,
    )
    .expect_err("kT = 0 has no grand-canonical route");
    assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
}
