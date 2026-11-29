// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the commensurate-flux magnetic supercell: finite `B` under PBC by COMMENSURATE FLUX
//! (`magnetic::commensurate`, design §8.8) and the quantum Hall staircase it
//! hands to `dfpt::hall` (design §8.9).
//!
//! The five gates design §8.8 makes binding, in its own order:
//!
//! 1. `p = 0` reproduces the zero-field band structure BIT FOR BIT — the
//!    magnetic builder reduces to the production Bloch fold.
//! 2. The spectrum is periodic in the flux: `p/q` and `p/q + 1` agree.
//! 3. The Chern numbers are integers and satisfy the TKNN sum rule
//!    `Σ_n C_n = 0` over the full band manifold.
//! 4. The synthetic square-lattice tight-binding instrument reproduces the
//!    Hofstadter butterfly and the `σ_xy` staircase — the gate that separates
//!    an implementation bug from a g-xTB model limitation.
//! 5. An INCOMMENSURATE `B` is refused, and the refusal names the nearest
//!    admissible fields and the `q` each would cost.
//!
//! Plus the gauge tie design §8.8 asks for by writing the pair phase in the
//! SYMMETRIC gauge while the runnable construction is the LANDAU one:
//! `max |θ_symmetric − (θ_Landau − Δχ)| mod 2π`, measured, so the two are one
//! Hamiltonian rather than two conventions.

use faer::c64;
use faer::mat::Mat;

use gxtb_rs::dfpt::hall::{OccupiedManifold, chern_number};
use gxtb_rs::error::GxtbError;
use gxtb_rs::magnetic::commensurate::{
    CommensurateFlux, FLUX_QUANTUM_AU, MagneticBands, MagneticCell, MagneticManifold,
    MagneticSupercell, field_from_flux, general_three_dimensional_field, magnetic_bands,
    nearest_admissible, periodic_magnetic_scf, quantize_flux,
};
use gxtb_rs::magnetic::synthetic_tb::{
    PeierlsLattice, band_energies, checkerboard_lattice, cluster_density, flux_triangle,
    harper_energy, orbital_magnetization_tb, star_product_magnetizability,
};
use gxtb_rs::periodic::complex::generalized_hermitian_eigen;

/// The §8.6 §8.6 step-1 fixture: a gapped two-sublattice checkerboard.
///
/// A SINGLE square-lattice band is the wrong instrument — theory §16.4: it is
/// undefined at `∂²E/∂φ²|₀` at partial filling (de Haas–van Alphen
/// oscillations) and vacuous at full filling, where `E = Tr H = 0`. The
/// checkerboard is the gapped two-site model the Hofstadter gate of §8.6 was
/// certified on, and reusing it means the two sides of gate 4 read ONE model
/// description.
fn checkerboard() -> PeierlsLattice {
    // The parameters of the §8.6 §8.6 step-1 certificate, verbatim:
    // `delta = 1.2 > 2s = 0.6` is what makes it an INDIRECT insulator
    // (the indirect gap is `2*delta - 4*s = 1.2`).
    checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("checkerboard")
}

/// The near-isotropic ("square") limit of the same two-site model with the
/// sublattice at a HALF-INTEGER `x` offset — the textbook Hofstadter square
/// lattice, whose ELEMENTARY plaquette is half the unit cell.
///
/// That factor of two is not a detail: the flux the spectrum is periodic in
/// is the flux through the elementary plaquette, so this model has period
/// `2` in the flux per UNIT CELL. The gates below measure both periods
/// rather than assuming either.
fn square_offset_half(delta: f64) -> PeierlsLattice {
    checkerboard_lattice(1.0, 1.0, delta, 0.5).expect("square-like lattice")
}

/// The same model with the sublattice COLLAPSED onto the cell origin
/// (`offset = 0`), so the elementary plaquette IS the unit cell and the
/// spectrum is periodic in the flux per cell with period `1` — the literal
/// statement of design §8.8 gate 2.
fn square_offset_zero(delta: f64) -> PeierlsLattice {
    checkerboard_lattice(1.0, 1.0, delta, 0.0).expect("collapsed square lattice")
}

/// The certified checkerboard with the sublattice collapsed — a GAPPED model
/// whose elementary plaquette is the unit cell.
fn collapsed_checkerboard() -> PeierlsLattice {
    checkerboard_lattice(1.0, 0.3, 1.2, 0.0).expect("collapsed checkerboard")
}

fn cell_of(lattice: &PeierlsLattice) -> MagneticCell {
    MagneticCell::from_peierls_lattice(lattice, (0, 1)).expect("magnetic cell")
}

/// A flux `p/q` on a cell of the given area, with no rounding: the fraction is
/// declared, and the field it corresponds to is derived.
fn flux(p: i64, q: usize, area: f64) -> CommensurateFlux {
    let value = p as f64 / q as f64;
    let field = field_from_flux(value, area);
    quantize_flux(field, area, q.max(1), 1.0e-12).expect("declared flux is admissible")
}

// ---------------------------------------------------------------------------
// Gate 1: p = 0 reduces to the production fold, BIT FOR BIT
// ---------------------------------------------------------------------------

#[test]
fn zero_flux_reproduces_the_zero_field_bands_bit_for_bit() {
    let lattice = checkerboard();
    let cell = cell_of(&lattice);
    let supercell = MagneticSupercell::new(&cell, CommensurateFlux::zero(cell.cell_area()));
    assert_eq!(supercell.dimension(), lattice.site_count());

    // The production fold of the SAME blocks, through
    // `periodic::complex::bloch_matrix`'s arithmetic: translation-major,
    // `phase * value`, accumulated in that order.
    let (translations, hamiltonian, overlap) = lattice.integer_blocks();
    let vectors = *lattice.lattice().vectors();
    let cartesian = |cell: [i64; 3]| -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for axis in 0..3 {
            for component in 0..3 {
                out[component] += cell[axis] as f64 * vectors[axis][component];
            }
        }
        out
    };
    let reference_fold = |k: [f64; 3]| -> (Mat<c64>, Mat<c64>) {
        let n = lattice.site_count();
        let mut h = Mat::<c64>::zeros(n, n);
        let mut s = Mat::<c64>::zeros(n, n);
        for (index, translation) in translations.iter().enumerate() {
            let t = cartesian(*translation);
            let angle = k[0] * t[0] + k[1] * t[1] + k[2] * t[2];
            let phase = c64::new(angle.cos(), angle.sin());
            for row in 0..n {
                for col in 0..n {
                    let hv = hamiltonian[index][(row, col)];
                    let sv = overlap[index][(row, col)];
                    if hv == c64::new(0.0, 0.0) && sv == c64::new(0.0, 0.0) {
                        continue;
                    }
                    h[(row, col)] += hv * c64::new(1.0, 0.0) * phase;
                    s[(row, col)] += sv * c64::new(1.0, 0.0) * phase;
                }
            }
        }
        (h, s)
    };

    let reciprocal = *lattice.lattice().reciprocal();
    let mut worst_matrix = 0.0f64;
    let mut identical = true;
    let mut worst_energy = 0.0f64;
    for i in 0..5 {
        for j in 0..5 {
            let fractional = [i as f64 / 5.0, j as f64 / 5.0, 0.0];
            let mut k = [0.0f64; 3];
            for (axis, row) in reciprocal.iter().enumerate() {
                for component in 0..3 {
                    k[component] += fractional[axis] * row[component];
                }
            }
            let (magnetic_h, magnetic_s) =
                supercell.bloch_cartesian(k).expect("magnetic Bloch fold");
            let (reference_h, reference_s) = reference_fold(k);
            for row in 0..magnetic_h.nrows() {
                for col in 0..magnetic_h.ncols() {
                    for (a, b) in [
                        (magnetic_h[(row, col)], reference_h[(row, col)]),
                        (magnetic_s[(row, col)], reference_s[(row, col)]),
                    ] {
                        if a.re.to_bits() != b.re.to_bits() || a.im.to_bits() != b.im.to_bits() {
                            identical = false;
                        }
                        worst_matrix = worst_matrix.max((a - b).re.hypot((a - b).im));
                    }
                }
            }
            let magnetic_eigen = supercell
                .solve_at(fractional)
                .expect("magnetic eigenproblem");
            let reference_eigen =
                generalized_hermitian_eigen(&reference_h, &reference_s).expect("reference eigen");
            for (a, b) in magnetic_eigen
                .values
                .iter()
                .zip(reference_eigen.values.iter())
            {
                if a.to_bits() != b.to_bits() {
                    identical = false;
                }
                worst_energy = worst_energy.max((a - b).abs());
            }
        }
    }
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 1 [checkerboard, p = 0, q = 1, 25 k points]: bitwise identical to the \
         production fold: {identical}; worst |dH| / |dS| {worst_matrix:.3e}; worst |dE| \
         {worst_energy:.3e} Eh"
    );
    assert!(
        identical,
        "the magnetic builder does NOT reduce to the production Bloch fold bit for bit at \
         p = 0 (worst matrix deviation {worst_matrix:.3e}, worst band deviation \
         {worst_energy:.3e})"
    );
}

// ---------------------------------------------------------------------------
// Gate 2: the spectrum is periodic in the flux
// ---------------------------------------------------------------------------

/// `max |E(p/q) − E(p/q + n)|` over a `q`-sweep of a given lattice.
fn flux_period_defect(lattice: &PeierlsLattice, q: usize, shift: i64) -> (f64, f64) {
    let cell = cell_of(lattice);
    let area = cell.cell_area();
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for p in 1..q as i64 {
        let low = MagneticSupercell::new(&cell, flux(p, q, area));
        // `p/q + n = (p + n q)/q` — the SAME q, a different p.
        let high = MagneticSupercell::new(&cell, flux(p + shift * q as i64, q, area));
        let low_bands = magnetic_bands(&low, [4, 4, 1]).expect("bands at p/q");
        let high_bands = magnetic_bands(&high, [4, 4, 1]).expect("bands at p/q + n");
        assert_eq!(low_bands.spectrum.len(), high_bands.spectrum.len());
        for (a, b) in low_bands.spectrum.iter().zip(high_bands.spectrum.iter()) {
            worst = worst.max((a - b).abs());
            scale = scale.max(a.abs());
        }
    }
    (worst, scale)
}

/// design §8.8 gate 2, on a model whose ELEMENTARY plaquette is the unit cell.
///
/// The periodicity is in the flux through the elementary plaquette — the
/// smallest closed loop of the hopping graph — which is the unit cell only
/// when no sublattice sits inside it. `offset = 0` is that model, and there
/// the literal statement "`p/q` and `p/q + 1` agree" is exact. The
/// half-integer-offset model is the subject of the companion gate below, and
/// the two together are what make this a statement about the CONSTRUCTION
/// rather than about one fixture.
#[test]
fn the_spectrum_is_periodic_in_the_flux_quantum() {
    for (name, lattice) in [
        ("collapsed checkerboard", collapsed_checkerboard()),
        ("collapsed square", square_offset_zero(0.0)),
    ] {
        let (worst, scale) = flux_period_defect(&lattice, 5, 1);
        eprintln!(
            "the commensurate-flux magnetic supercell GATE 2 [{name}, q = 5, p = 1..4]: worst |E(p/q) - E(p/q + 1)| \
             {worst:.3e} Eh on a spectrum of scale {scale:.3e} Eh"
        );
        assert!(
            worst <= 1.0e-10 * scale.max(1.0),
            "the magnetic spectrum of the {name} is not periodic in the flux quantum: worst \
             deviation {worst:.3e} on a scale of {scale:.3e}. A whole flux quantum through \
             the elementary plaquette is a gauge transformation, so this is exact physics, \
             not a tolerance"
        );
    }
}

/// The SAME construction on a model whose sublattice sits at a half-integer
/// `x` offset: the elementary plaquette is then HALF the unit cell, so the
/// spectrum has period `2` in the flux per unit cell and period `1` is
/// MEASURABLY violated.
///
/// This is the companion of the gate above and is what makes it non-vacuous.
/// A builder that had simply dropped the sublattice's contribution to the
/// Peierls phase would pass the `offset = 0` gate and fail here; a builder
/// that was periodic with period `1` on THIS model would be wrong physics.
#[test]
fn a_half_cell_plaquette_has_flux_period_two_not_one() {
    for (name, lattice) in [
        ("checkerboard", checkerboard()),
        ("square, offset 1/2", square_offset_half(0.0)),
    ] {
        let (period_one, scale) = flux_period_defect(&lattice, 5, 1);
        let (period_two, _) = flux_period_defect(&lattice, 5, 2);
        eprintln!(
            "the commensurate-flux magnetic supercell GATE 2 (half-cell plaquette) [{name}, q = 5]: \
             worst |E(phi) - E(phi + 1)| {period_one:.3e}, \
             worst |E(phi) - E(phi + 2)| {period_two:.3e}, spectrum scale {scale:.3e} Eh"
        );
        assert!(
            period_two <= 1.0e-10 * scale.max(1.0),
            "the {name} spectrum is not periodic with period 2 in the flux per unit cell \
             (worst {period_two:.3e}), although its elementary plaquette is half the cell"
        );
        assert!(
            period_one > 1.0e-3 * scale.max(1.0),
            "the {name} spectrum came out periodic with period 1 ({period_one:.3e}) although \
             its elementary plaquette is HALF the unit cell: the sublattice offset is not \
             reaching the Peierls phase"
        );
    }
}

// ---------------------------------------------------------------------------
// The gauge tie: the Landau construction IS design §8.8's symmetric pair phase
// ---------------------------------------------------------------------------

#[test]
fn the_landau_gauge_is_the_symmetric_pair_phase_up_to_a_diagonal_unitary() {
    let lattice = checkerboard();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let mut worst = 0.0f64;
    for (p, q) in [(1i64, 3usize), (1, 4), (2, 5), (3, 7)] {
        let supercell = MagneticSupercell::new(&cell, flux(p, q, area));
        let defect = supercell
            .symmetric_gauge_defect()
            .expect("symmetric-gauge defect");
        eprintln!(
            "the commensurate-flux magnetic supercell GAUGE TIE [checkerboard, p/q = {p}/{q}]: \
             max |theta_symmetric - (theta_Landau - d chi)| mod 2pi = {defect:.3e} rad"
        );
        worst = worst.max(defect);
    }
    assert!(
        worst <= 1.0e-12,
        "the Landau-gauge Peierls phase this module builds is NOT the design §8.8 symmetric \
         pair phase transformed by the diagonal gauge chi = B u v/2: worst residual \
         {worst:.3e} rad. The two would then be different Hamiltonians, not one in two \
         gauges"
    );
}

// ---------------------------------------------------------------------------
// Gate 5: an incommensurate field is REFUSED, by name
// ---------------------------------------------------------------------------

#[test]
fn nearest_flux_candidates_match_exhaustive_reduced_fractions() -> gxtb_rs::Result<()> {
    let area = 2.7;
    let example = nearest_admissible(0.02, area, 4, 3)?;
    assert_eq!(
        example
            .iter()
            .map(|entry| (entry.numerator, entry.denominator))
            .collect::<Vec<_>>(),
        [(0, 1), (1, 4), (1, 3)]
    );
    for magnitude in [0.0_f64, 0.02, 0.125, 0.375, 0.5, 0.869, 1.5, 3.71] {
        for direction in [1.0, -1.0] {
            let target = direction * magnitude;
            let sign = if target < 0.0 { -1 } else { 1 };
            for max_denominator in 1..=8 {
                let mut reference = Vec::new();
                for q in 1..=max_denominator {
                    // Up to seven candidates are checked. In this range
                    // there are more than seven nearer integers than any
                    // fraction that this bound could omit.
                    for p in 0..=12 * q {
                        if (2..=q).any(|d| p % d == 0 && q % d == 0) {
                            continue;
                        }
                        reference.push(((p as f64 / q as f64 - magnitude).abs(), q, p));
                    }
                }
                reference
                    .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                for count in 0..=7 {
                    let actual = nearest_admissible(target, area, max_denominator, count)?;
                    assert_eq!(actual.len(), count);
                    for (entry, &(error, q, p)) in actual.iter().zip(&reference[..count]) {
                        assert_eq!((entry.numerator, entry.denominator), (sign * p as i64, q));
                        assert_eq!(entry.flux_error, error);
                        assert_eq!(entry.field_au, field_from_flux(entry.flux_quanta, area));
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn magnetic_gap_distinguishes_absent_data_overlap_and_insulation() {
    let sample = |energies: Vec<Vec<f64>>| MagneticBands {
        flux: CommensurateFlux::zero(1.0),
        kpoints: vec![[0.0; 3]; energies.len()],
        energies,
        zeeman_shift: 0.0,
        spectrum: Vec::new(),
    };
    assert_eq!(sample(vec![]).indirect_gap(0), None);
    assert_eq!(sample(vec![vec![-0.25]]).indirect_gap(0), None);
    assert_eq!(sample(vec![vec![f64::NAN, 1.0]]).indirect_gap(0), None);
    assert_eq!(sample(vec![vec![0.0, 1.0]]).indirect_gap(usize::MAX), None);
    assert_eq!(
        sample(vec![vec![-0.50, -0.25], vec![0.125, 0.50]]).indirect_gap(0),
        Some(-0.375)
    );
    assert_eq!(
        sample(vec![vec![-0.50, 0.25], vec![-0.125, 0.50]]).indirect_gap(0),
        Some(0.375)
    );
}

#[test]
fn an_incommensurate_field_is_refused_and_names_the_nearest_admissible_ones() {
    let area = 1.0f64;
    // 1/3 of a quantum, off by 1e-3 of a quantum — design §8.8 gate 5's own
    // example of a request that "must not be accepted".
    let requested = field_from_flux(1.0 / 3.0 + 1.0e-3, area);
    let error = quantize_flux(requested, area, 64, 1.0e-9)
        .expect_err("an incommensurate flux must be refused");
    let message = error.to_string();
    eprintln!("the commensurate-flux magnetic supercell GATE 5 refusal:\n{message}");
    assert!(
        message.contains("INCOMMENSURATE"),
        "the refusal must say what is wrong: {message}"
    );
    assert!(
        message.contains("nearest ADMISSIBLE"),
        "the refusal must NAME the nearest admissible fields: {message}"
    );
    // The nearest admissible fraction at q <= 64 must actually appear, with
    // its q and its field.
    let candidates = nearest_admissible(1.0 / 3.0 + 1.0e-3, area, 64, 4).expect("candidates");
    let best = candidates[0];
    assert!(
        message.contains(&format!("p/q = {}/{}", best.numerator, best.denominator)),
        "the refusal must name the nearest fraction {}/{}: {message}",
        best.numerator,
        best.denominator
    );
    assert!(
        message.contains(&format!("q = {} cells", best.denominator)),
        "the refusal must say what the nearest fraction COSTS: {message}"
    );
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 5 [area 1 bohr^2, request phi = 1/3 + 1e-3]: nearest admissible \
         {}/{} (q = {}), B = {:.6e} a.u. = {:.6e} T, off by {:.3e} quanta; the three next \
         are {:?}",
        best.numerator,
        best.denominator,
        best.denominator,
        best.field_au,
        best.field_tesla,
        best.flux_error,
        candidates[1..]
            .iter()
            .map(|entry| (entry.numerator, entry.denominator, entry.flux_error))
            .collect::<Vec<_>>()
    );

    // And the commensurate request at the SAME q budget is accepted.
    let exact = field_from_flux(1.0 / 3.0, area);
    let accepted = quantize_flux(exact, area, 64, 1.0e-12).expect("1/3 is admissible");
    assert_eq!((accepted.numerator, accepted.denominator), (1, 3));
}

/// A request whose flux needs a `q` ABOVE the budget is refused with the `q`
/// it would have cost named, not silently rounded to a cheaper fraction.
#[test]
fn a_flux_beyond_the_supercell_budget_is_refused_with_the_cost_named() {
    let area = 1.0f64;
    let requested = field_from_flux(7.0 / 97.0, area);
    let error = quantize_flux(requested, area, 32, 1.0e-12)
        .expect_err("7/97 needs q = 97, above a budget of 32");
    let message = error.to_string();
    assert!(
        message.contains("Raise the budget above q = 32"),
        "the refusal must say the budget is what blocked it: {message}"
    );
    let accepted = quantize_flux(requested, area, 128, 1.0e-12).expect("q = 128 reaches 7/97");
    assert_eq!((accepted.numerator, accepted.denominator), (7, 97));
    eprintln!(
        "the commensurate-flux magnetic supercell BUDGET [phi = 7/97]: refused at q_max = 32, accepted at q_max = 128 with \
         q = {} cells and B = {:.6e} a.u.",
        accepted.denominator, accepted.field_au
    );
}

/// The flux quantum is the one the rest of the magnetic track uses.
#[test]
fn the_flux_quantum_is_two_pi_c() {
    let c = 137.035_999_177_f64;
    eprintln!(
        "the commensurate-flux magnetic supercell UNITS: Phi_0 = {FLUX_QUANTUM_AU:.9} a.u. (2 pi c = {:.9}), relative \
         deviation {:.3e}",
        std::f64::consts::TAU * c,
        (FLUX_QUANTUM_AU - std::f64::consts::TAU * c).abs() / FLUX_QUANTUM_AU
    );
    assert!(
        (FLUX_QUANTUM_AU - std::f64::consts::TAU * c).abs() / FLUX_QUANTUM_AU < 1.0e-8,
        "the flux quantum must be 2 pi c in the crate's Gaussian atomic units"
    );
}

// ---------------------------------------------------------------------------
// Gate 4: the Hofstadter butterfly, against the certified Harper reference
// ---------------------------------------------------------------------------

/// The magnetic supercell's own spectrum reproduces
/// [`harper_energy`]'s occupied trace at every `p/q` — the two routes share
/// ONE lattice description and nothing else.
#[test]
fn the_magnetic_supercell_reproduces_the_certified_harper_energy() {
    let lattice = checkerboard();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let mesh = 12usize;
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (p, q) in [(0i64, 1usize), (1, 2), (1, 3), (1, 4), (2, 5), (3, 8)] {
        let supercell = MagneticSupercell::new(&cell, flux(p, q, area));
        let bands = magnetic_bands(&supercell, [mesh, mesh, 1]).expect("magnetic bands");
        // Occupied = the lower band of each primitive cell, i.e. `q` bands of
        // the magnetic supercell.
        let occupied = q;
        let mut energy = 0.0f64;
        for energies in &bands.energies {
            for value in energies.iter().take(occupied) {
                energy += *value;
            }
        }
        let per_site = energy / (bands.energies.len() as f64 * supercell.dimension() as f64);
        let reference =
            harper_energy(&lattice, p, q, 1, [mesh * q, mesh, 1]).expect("Harper reference energy");
        let deviation = (per_site - reference.energy_per_site).abs();
        eprintln!(
            "the commensurate-flux magnetic supercell GATE 4 (Harper) [checkerboard, p/q = {p}/{q}]: magnetic supercell \
             E/site {per_site:.12}, harper_energy {:.12}, |d| {deviation:.3e}; indirect gap \
             {:.6} / {:.6}",
            reference.energy_per_site,
            bands.indirect_gap(occupied - 1).unwrap_or(f64::NAN),
            reference.principal_gap
        );
        worst = worst.max(deviation);
        scale = scale.max(per_site.abs());
    }
    assert!(
        worst <= 1.0e-10 * scale.max(1.0),
        "the magnetic supercell disagrees with the certified Harper reference by {worst:.3e} \
         on a scale of {scale:.3e}"
    );
}

/// The Hofstadter BUTTERFLY of the textbook square lattice, measured rather
/// than eyeballed.
///
/// The fixture is the `offset = 1/2` two-site model, which IS the square
/// lattice of spacing `1/2` along `x`: its elementary plaquette is half the
/// unit cell, so the textbook flux per plaquette is `phi_plaquette = phi/2`
/// and the butterfly repeats with period `2` in `phi`. Three textbook
/// properties are asserted:
///
/// * the `phi = 0` envelope is the square lattice's `[-4t, 4t]`;
/// * the spectrum is symmetric under `phi -> 2 - phi` (time reversal followed
///   by one flux quantum through the elementary plaquette);
/// * the spectrum SPLITS — at `phi_plaquette = 1/3` the band edge has moved
///   in from the zero-flux one, which is what makes the gate non-vacuous.
#[test]
fn the_butterfly_has_the_textbook_envelope_and_flux_symmetry() {
    let lattice = square_offset_half(0.0);
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let mesh = 8usize;
    // `phi` in HALVES, so `phi = numerator/(2 q)` covers the full period.
    let mut columns: Vec<(i64, usize, f64, f64)> = Vec::new();
    for q in 2..=9usize {
        for p in 1..(2 * q) as i64 {
            if gcd(p.unsigned_abs(), q as u64) != 1 {
                continue;
            }
            let supercell = MagneticSupercell::new(&cell, flux(p, q, area));
            let bands = magnetic_bands(&supercell, [mesh, mesh, 1]).expect("magnetic bands");
            let low = *bands.spectrum.first().expect("spectrum");
            let high = *bands.spectrum.last().expect("spectrum");
            columns.push((p, q, low, high));
        }
    }
    let zero = MagneticSupercell::new(&cell, CommensurateFlux::zero(area));
    let zero_bands = magnetic_bands(&zero, [64, 64, 1]).expect("zero-field bands");
    let zero_low = *zero_bands.spectrum.first().expect("spectrum");
    let zero_high = *zero_bands.spectrum.last().expect("spectrum");
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 4 (butterfly) [square, offset 1/2, delta = 0]: phi = 0 envelope \
         [{zero_low:.6}, {zero_high:.6}] (textbook [-4t, 4t] = [-4, 4])"
    );
    assert!(
        (zero_low + 4.0).abs() <= 1.0e-2 && (zero_high - 4.0).abs() <= 1.0e-2,
        "the zero-flux envelope is [{zero_low:.6}, {zero_high:.6}], not the square lattice's \
         [-4, 4]"
    );

    // `E(phi) = E(2 - phi)`: time reversal plus one quantum through the
    // ELEMENTARY plaquette. `phi = p/q`, `2 - phi = (2q - p)/q`.
    let mut worst_symmetry = 0.0f64;
    let mut pairs = 0usize;
    for &(p, q, low, high) in &columns {
        if let Some((_, _, mirror_low, mirror_high)) = columns
            .iter()
            .find(|(mp, mq, _, _)| *mq == q && *mp == 2 * q as i64 - p)
        {
            worst_symmetry = worst_symmetry
                .max((low - mirror_low).abs())
                .max((high - mirror_high).abs());
            pairs += 1;
        }
    }
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 4 (butterfly): {} columns for q = 2..9 over phi in (0, 2); \
         {pairs} mirror pairs; worst |E(phi) - E(2 - phi)| over the envelopes = \
         {worst_symmetry:.3e}; a sample of the envelope (phi, E_min, E_max): {:?}",
        columns.len(),
        columns
            .iter()
            .take(8)
            .map(|(p, q, low, high)| (
                format!("{p}/{q}"),
                (*low * 1e4).round() / 1e4,
                (*high * 1e4).round() / 1e4
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        pairs > 0,
        "no mirror pairs were found: the sweep is vacuous"
    );
    assert!(
        worst_symmetry <= 1.0e-9,
        "the butterfly is not symmetric under phi -> 2 - phi (worst {worst_symmetry:.3e}); \
         that symmetry is time reversal plus one elementary flux quantum and is exact"
    );
    // Non-vacuity: at `phi_plaquette = 1/3` (i.e. `phi = 2/3`) the spectrum
    // must have moved in from the zero-flux band edge.
    let split = columns
        .iter()
        .find(|(p, q, _, _)| *p == 2 && *q == 3)
        .expect("2/3 column");
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 4 (butterfly): at phi = 2/3 (phi_plaquette = 1/3) the band edge is \
         {:.6} against the zero-flux {zero_low:.6}",
        split.2
    );
    assert!(
        split.2 > zero_low + 1.0e-3,
        "the phi = 2/3 spectrum starts at {:.6}, no higher than the zero-flux band edge \
         {zero_low:.6}: the Peierls phase is not doing anything",
        split.2
    );
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

// ---------------------------------------------------------------------------
// Gate 3 + design §8.9: the Chern integers and the sigma_xy staircase
// ---------------------------------------------------------------------------

/// The QUANTUM HALL STAIRCASE — what it was asked to see.
///
/// `sigma_xy` against the FILLING of the magnetic supercell at
/// `phi_plaquette = 1/3` on the textbook square lattice, with the plateaus at
/// integer multiples of `e^2/h`. The manifold at each filling goes through
/// `dfpt::hall::chern_number`, which is the SAME plaquette algebra the
/// crystal and the synthetic Dirac model use: design §8.9 built the trait for
/// exactly this, and nothing in it was touched.
///
/// Three things are measured at every step: the integer, `|C - round(C)|`
/// (which the Fukui-Hatsugai-Suzuki construction makes exact arithmetic, not
/// a discretization), and the INDIRECT gap above the filled manifold. A
/// filling whose gap has closed is not a quantized plateau and is REFUSED by
/// the link floor rather than reported as an integer, and that refusal is
/// asserted to coincide with the closed gap rather than being explained away.
#[test]
fn the_hall_conductance_is_a_staircase_of_integers_with_a_closing_sum_rule() {
    // `phi = 2/3` per unit cell is `phi_plaquette = 1/3` on this model.
    let lattice = square_offset_half(0.0);
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let q = 3usize;
    let supercell = MagneticSupercell::new(&cell, flux(2, q, area));
    let dimension = supercell.dimension();
    let mesh = (16usize, 16usize);
    let bands = magnetic_bands(&supercell, [24, 24, 1]).expect("magnetic bands");

    eprintln!(
        "the commensurate-flux magnetic supercell GATE 3 / design §8.9 STAIRCASE [square lattice, phi_plaquette = 1/3, \
         {}x{} mesh, magnetic cell {dimension} bands]:",
        mesh.0, mesh.1
    );
    let quantum = gxtb_rs::dfpt::hall::CONDUCTANCE_QUANTUM_E2_OVER_H;
    let mut plateaus: Vec<(usize, i64)> = Vec::new();
    let mut gapless: Vec<usize> = Vec::new();
    for filled in 1..dimension {
        let gap = bands.indirect_gap(filled - 1).unwrap_or(f64::NAN);
        let manifold = MagneticManifold::new(&supercell, filled).expect("manifold");
        match chern_number(&manifold, (0, 1), 0.0, mesh) {
            Ok(value) => {
                eprintln!(
                    "    filling {filled}/{dimension}: indirect gap {gap:+.6}, C = {:+}, \
                     sigma_xy = {:+} e^2/h = {:+.6e} S   (raw {:.12}, |C - round| {:.3e}, \
                     worst plaquette {:.3} pi, worst link deficit {:.3e})",
                    value.integer,
                    value.integer,
                    value.integer as f64 * quantum,
                    value.value,
                    value.deviation,
                    value.worst_plaquette_phase_over_pi,
                    value.worst_link_deficit
                );
                assert!(
                    value.deviation <= 1.0e-9,
                    "the lattice sum did not close on an integer at filling {filled}: \
                     C = {:.12} (deviation {:.3e})",
                    value.value,
                    value.deviation
                );
                plateaus.push((filled, value.integer));
            }
            Err(error) => {
                eprintln!(
                    "    filling {filled}/{dimension}: indirect gap {gap:+.6} - REFUSED: \
                     {error}"
                );
                gapless.push(filled);
                assert!(
                    !(gap > 1.0e-6),
                    "the Chern number at filling {filled} was refused although the manifold \
                     is gapped by {gap:+.6}: that is a plaquette-algebra failure, not a \
                     gap closing"
                );
            }
        }
    }
    // The TKNN sum rule, MEASURED: the FULL manifold has C = 0 exactly.
    let full = MagneticManifold::new(&supercell, dimension).expect("full manifold");
    let total = chern_number(&full, (0, 1), 0.0, mesh).expect("full-manifold Chern number");
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 3 sum rule: the FULL {dimension}-band manifold has C = {} \
         (raw {:.3e}, |C - round| {:.3e}) - that is Sum_n C_n = 0",
        total.integer, total.value, total.deviation
    );
    assert_eq!(
        total.integer, 0,
        "the TKNN sum rule fails: a complete set of bands must have C = 0, got {}",
        total.integer
    );
    assert!(
        total.value.abs() <= 1.0e-9,
        "the full manifold integrates to {:.3e}, not EXACTLY zero",
        total.value
    );
    // The staircase must actually be a staircase.
    let nonzero = plateaus.iter().filter(|(_, c)| *c != 0).count();
    eprintln!(
        "the commensurate-flux magnetic supercell STAIRCASE summary: plateaus (filling, C) = {plateaus:?}; gapless fillings \
         {gapless:?}; {nonzero} of {} plateaus carry a non-zero quantized sigma_xy",
        plateaus.len()
    );
    assert!(
        nonzero >= 2,
        "the phi_plaquette = 1/3 staircase has fewer than two quantized plateaus \
         ({plateaus:?}): the flux is not breaking time reversal, which is a bug, not a \
         discovery"
    );
    // The electronic Wilson phase is -2π/3 at phi_plaquette = 1/3.
    // With the crate's oriented Berry links the bands carry C = -1, 2, -1.
    // The cumulative numbers after the first two gaps are -1 and +1.
    // This fixture's magnetic cell is
    // TWICE the minimal one (the unit cell holds two plaquettes), so each
    // textbook band appears as two sub-bands and the cumulative values land at
    // fillings 2 and 4. The Berry connection is A = -Im ln U.
    let gapped: Vec<(usize, i64)> = plateaus
        .iter()
        .copied()
        .filter(|(filling, _)| bands.indirect_gap(filling - 1).unwrap_or(f64::NAN) > 1.0e-6)
        .collect();
    eprintln!(
        "the commensurate-flux magnetic supercell STAIRCASE textbook check: the GAPPED plateaus are {gapped:?}; the \
         electronic Hofstadter bands at phi_plaquette = 1/3 carry C = -1, 2, -1"
    );
    assert_eq!(
        gapped,
        vec![(2usize, -1i64), (4usize, 1i64)],
        "the phi_plaquette = 1/3 staircase is not the textbook one"
    );
    let reversed = MagneticSupercell::new(&cell, flux(-2, q, area));
    for (filling, value) in gapped {
        let manifold = MagneticManifold::new(&reversed, filling).expect("reversed manifold");
        let response = chern_number(&manifold, (0, 1), 0.0, mesh).expect("reversed Chern number");
        assert_eq!(response.integer, -value);
    }
}

/// A time-reversal-symmetric crystal (zero flux) has `C = 0` — a nonzero one
/// there is a bug, not a discovery (design §8.9 gate 5).
#[test]
fn zero_flux_has_no_chern_number() {
    let lattice = square_offset_half(0.6);
    let cell = cell_of(&lattice);
    let supercell = MagneticSupercell::new(&cell, CommensurateFlux::zero(cell.cell_area()));
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    let value = chern_number(&manifold, (0, 1), 0.0, (12, 12)).expect("Chern number");
    eprintln!(
        "the commensurate-flux magnetic supercell / design §8.9 gate 5 [square-like, phi = 0]: C = {} (raw {:.3e}, worst \
         plaquette {:.3} pi, worst link deficit {:.3e})",
        value.integer, value.value, value.worst_plaquette_phase_over_pi, value.worst_link_deficit
    );
    assert_eq!(
        value.integer, 0,
        "a real, time-reversal-symmetric Hamiltonian must have C = 0; got {}",
        value.integer
    );
    assert!(
        value.value.abs() <= 1.0e-9,
        "C = {:.3e}, not zero",
        value.value
    );
}

/// The Chern integers do not move with the mesh (design §8.9 gate 2, applied to
/// the magnetic manifold).
#[test]
fn the_magnetic_chern_number_does_not_move_with_the_mesh() {
    let lattice = square_offset_half(0.0);
    let cell = cell_of(&lattice);
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, cell.cell_area()));
    // Filling 2 of 6, not 1: the magnetic cell of this fixture is TWICE the
    // minimal one at `phi_plaquette = 1/3`, so each textbook Hofstadter band
    // appears as two sub-bands with no gap between them. The lowest SINGLE
    // sub-band is therefore not an isolated manifold and its Chern number is
    // not defined; the first isolated manifold is the pair.
    let manifold = MagneticManifold::new(&supercell, 2).expect("manifold");
    let mut integers = Vec::new();
    for divisions in [8usize, 12, 20, 32] {
        let value =
            chern_number(&manifold, (0, 1), 0.0, (divisions, divisions)).expect("Chern number");
        integers.push((
            divisions,
            value.integer,
            value.deviation,
            value.worst_plaquette_phase_over_pi,
        ));
    }
    eprintln!(
        "the commensurate-flux magnetic supercell mesh independence [phi_plaquette = 1/3, lowest ISOLATED manifold, 2 of 6 bands]: {:?} \
         (divisions, C, |C - round|, worst plaquette / pi)",
        integers
    );
    let first = integers[0].1;
    for (divisions, integer, _, _) in &integers {
        assert_eq!(
            *integer, first,
            "the Chern number moved from {first} to {integer} at {divisions} divisions"
        );
    }
}

/// The manifold trait is implemented over the MAGNETIC supercell without the
/// plaquette algebra being touched: the same `chern_number` the crystal and
/// the synthetic Dirac model go through.
#[test]
fn the_magnetic_manifold_refuses_an_empty_or_full_occupation() {
    let lattice = checkerboard();
    let cell = cell_of(&lattice);
    let supercell = MagneticSupercell::new(&cell, flux(1, 3, cell.cell_area()));
    let dimension = supercell.dimension();
    assert!(MagneticManifold::new(&supercell, 0).is_err());
    // The FULL manifold is allowed: it is the TKNN sum rule's own measurement.
    assert!(MagneticManifold::new(&supercell, dimension).is_ok());
    assert!(MagneticManifold::new(&supercell, dimension + 1).is_err());
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    assert_eq!(manifold.occupied_bands(), 1);
    assert_eq!(
        manifold
            .occupied([0.0, 0.0, 0.0])
            .expect("coefficients")
            .nrows(),
        dimension
    );
}

// ---------------------------------------------------------------------------
// What does NOT land, reached and named
// ---------------------------------------------------------------------------

/// A self-consistent finite-`B` periodic SCF is a TYPED deferral naming its
/// own stage and its blocker, not a silently non-self-consistent answer
/// dressed up as one.
#[test]
fn a_self_consistent_finite_field_periodic_scf_is_refused_by_name() {
    let error = periodic_magnetic_scf().expect_err("it must refuse");
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            eprintln!(
                "the self-consistent periodic magnetic SCF deferral: {feature} (stage {stage})"
            );
            assert_eq!(
                stage,
                "the self-consistent periodic magnetic SCF (design §8.8 follow-on)"
            );
            assert!(
                feature.contains("ZERO-FIELD"),
                "the deferral must say what the shipped bands ARE: {feature}"
            );
            assert!(
                feature.contains("the primitive-cell Fock"),
                "the deferral must name its blocker: {feature}"
            );
        }
        other => panic!("expected a typed deferral, got {other}"),
    }
}

/// A general three-dimensional `B` is the general three-dimensional magnetic field scope boundary the design notes
/// §8.8 draws, named rather than approximated by a projection.
#[test]
fn a_general_three_dimensional_field_is_refused_by_name() {
    let error =
        general_three_dimensional_field([1.0e-3, 2.0e-3, 3.0e-3]).expect_err("it must refuse");
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            eprintln!(
                "a general three-dimensional magnetic field deferral: {feature} (stage {stage})"
            );
            assert_eq!(
                stage,
                "a general three-dimensional magnetic field (design §8.8 scope)"
            );
            assert!(
                feature.contains("two independent plaquettes") || feature.contains("q1 x q2"),
                "the deferral must say WHAT a general 3D field needs: {feature}"
            );
        }
        other => panic!("expected a typed deferral, got {other}"),
    }
}

/// A converged finite ELECTRIC field under PBC — design §8.9's a finite electric field under PBC —
/// is a typed deferral at the SCF entry point a caller reaches, with the
/// functional that is missing named.
#[test]
fn a_finite_electric_field_under_pbc_is_refused_at_stage_field_pbc_1() {
    use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

    let Ok(store) = ParameterStore::from_path("data/parameters") else {
        // No parameter tree relative to this CWD; the refusal below is an
        // input check that never reaches the store, but the calculator still
        // has to be built.
        return;
    };
    let calculator = GxtbCalculator::new(store);
    let a = 6.0_f64;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.4],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(
        gxtb_rs::periodic::Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
            .expect("cell"),
    );
    let mut options = GeneratedScfOptions::default();
    options.electric_field = Some([1.0e-3, 0.0, 0.0]);
    let error = calculator
        .generate_scf_state(&molecule, options)
        .expect_err("a finite field under PBC must be refused");
    match error {
        GxtbError::NotImplemented { feature, stage } => {
            eprintln!("a finite electric field under PBC deferral: {feature} (stage {stage})");
            assert!(
                stage.starts_with("a finite electric field under PBC"),
                "the deferral must name its stage: {stage}"
            );
            assert!(
                feature.contains("electric-enthalpy"),
                "the deferral must name the functional that is missing: {feature}"
            );
            assert!(
                feature.contains("LINEAR response in F is built"),
                "the deferral must say what IS built, so a caller is not sent away from \
                 eps_inf and Z*: {feature}"
            );
        }
        other => panic!("expected a typed deferral, got {other}"),
    }
}

/// The loop is half a unit cell at every column, including the seam.
#[test]
fn sublattice_wilson_loops_measure_the_same_flux_at_the_wrap() {
    use gxtb_rs::periodic::Lattice;
    let lattice = Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]).unwrap();
    let id = Mat::<c64>::identity(2, 2);
    let intracell = Mat::from_fn(2, 2, |i, j| c64::new(if i != j { 1.0 } else { 0.0 }, 0.0));
    let cell = MagneticCell::new(
        lattice,
        vec![[0.; 3], [0., 0.5, 0.]],
        vec![[0; 3], [1, 0, 0], [-1, 0, 0]],
        vec![intracell, id.clone(), id.clone()],
        vec![id, Mat::zeros(2, 2), Mat::zeros(2, 2)],
        (0, 1),
    )
    .unwrap();
    let magnetic = MagneticSupercell::new(&cell, flux(1, 3, cell.cell_area()));
    let (h, _s) = magnetic.bloch([0.; 3]).unwrap();
    for x in 0..3 {
        let y = (x + 1) % 3;
        let loop_phase = h[(2 * y, 2 * x)]
            * h[(2 * y + 1, 2 * y)]
            * h[(2 * x + 1, 2 * y + 1)]
            * h[(2 * x, 2 * x + 1)];
        assert!((loop_phase.im.atan2(loop_phase.re) + std::f64::consts::PI / 3.0).abs() < 1e-13);
    }
    assert!(magnetic.symmetric_gauge_defect().unwrap() < 2e-14);
    let expected = [
        -2.618033988749895,
        -2.0_f64.sqrt(),
        -0.381966011250105,
        0.381966011250105,
        2.0_f64.sqrt(),
        2.618033988749895,
    ];
    for (actual, want) in magnetic
        .solve_at([0.; 3])
        .unwrap()
        .values
        .iter()
        .zip(expected)
    {
        assert!((actual - want).abs() < 1e-12);
    }
}

#[test]
fn signed_magnetic_flux_matches_the_electronic_london_moment() -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;

    let triangle = flux_triangle(30.0, 0.8, 1.1)?;
    let cell = MagneticCell::from_peierls_lattice(&triangle, (0, 1))?;
    let model = triangle.zero_field_model()?;
    let gamma = model.fold([0.0; 3]);
    let density = cluster_density(&model, 1)?;
    let positions = triangle.site_positions();
    let levels = band_energies(&model, [0.0; 3])?;
    let mu = 0.5 * (levels[0] + levels[1]);
    let modern = orbital_magnetization_tb(&model, [1, 1, 1], 1, mu, None)?;
    let star = star_product_magnetizability(&model, &positions, [1, 1, 1], 1, mu, 128, 1.0, true)?;
    let mut london_moment = 0.0;
    for (i, bra) in positions.iter().enumerate() {
        for (j, ket) in positions.iter().enumerate() {
            let angle_per_field = (bra[0] * ket[1] - bra[1] * ket[0]) / (2.0 * SPEED_OF_LIGHT_AU);
            london_moment -=
                (density[(j, i)] * gamma.hamiltonian[(i, j)] * c64::new(0.0, angle_per_field)).re;
        }
    }
    assert!(london_moment.abs() > 1e-3);
    assert!((modern.magnetization[2] * model.cell_volume() - london_moment).abs() < 1e-12);
    assert!((star.magnetization_z * model.cell_volume() - london_moment).abs() < 1e-12);

    let mut finite = [0.0; 4];
    for (estimate, q) in finite.iter_mut().zip([1, 2, 4, 8]) {
        let field = field_from_flux(1.0 / q as f64, cell.cell_area());
        let energy = |sign: f64| -> gxtb_rs::Result<f64> {
            let flux = quantize_flux(sign * field, cell.cell_area(), q, 1e-13)?;
            let spectrum = MagneticSupercell::new(&cell, flux).solve_at([0.0; 3])?;
            Ok(spectrum.values[..q].iter().sum::<f64>() / q as f64)
        };
        *estimate = -(energy(1.0)? - energy(-1.0)?) / (2.0 * field);
    }
    let extrapolated = (4.0 * finite[3] - finite[2]) / 3.0;
    println!(
        "electron London moment {london_moment:.13e}, signed-flux values {finite:?}, extrapolated {extrapolated:.13e}"
    );
    assert!((extrapolated - london_moment).abs() < 1e-10);
    Ok(())
}

#[test]
fn skew_cell_wilson_loop_follows_the_physical_normal_field() {
    use gxtb_rs::periodic::Lattice;
    let a = [0., 1., 0.];
    let b = [0.5, 0., 1.];
    let lattice = Lattice::new([[1., 0., 0.], a, b]).unwrap();
    let id = Mat::<c64>::identity(1, 1);
    let cell = MagneticCell::new(
        lattice,
        vec![[0.; 3]],
        vec![[0; 3]],
        vec![id.clone()],
        vec![id],
        (0, 1),
    )
    .unwrap();
    let magnetic = MagneticSupercell::new(&cell, flux(1, 3, cell.cell_area()));
    let corners = [[0.0; 3], a, [0.5, 1.0, 1.0], b];
    let phase = (0..4)
        .map(|i| magnetic.peierls_angle(corners[(i + 1) % 4], corners[i]))
        .sum::<f64>();
    assert!((phase - std::f64::consts::PI / 3.0).abs() < 1e-13);
    assert!(magnetic.bloch([0.; 3]).is_err());
}

#[test]
fn magnetic_matrices_and_extreme_signed_flux_are_validated() {
    use gxtb_rs::magnetic::commensurate::FluxRequest;
    use gxtb_rs::periodic::Lattice;
    if usize::BITS >= 64 {
        let request = FluxRequest::Fraction {
            numerator: i64::MIN,
            denominator: 1usize.checked_shl(63).unwrap(),
        };
        let f = request.resolve(1.0, 4, 1e-12).unwrap();
        assert_eq!((f.numerator, f.denominator), (-1, 1));
    }
    let lattice = Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]).unwrap();
    for invalid in [c64::new(f64::NAN, 0.0), c64::new(0.0, f64::INFINITY)] {
        let h = Mat::from_fn(1, 1, |_, _| invalid);
        let id = Mat::<c64>::identity(1, 1);
        for (a, b) in [(h.clone(), id.clone()), (id, h)] {
            assert!(
                MagneticCell::new(
                    lattice.clone(),
                    vec![[0.; 3]],
                    vec![[0; 3]],
                    vec![a],
                    vec![b],
                    (0, 1)
                )
                .is_err()
            );
        }
    }
}
