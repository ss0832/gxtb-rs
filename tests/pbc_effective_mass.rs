// This file is part of gxtb-rs.
//! design §18.2 (band-derived quantities) — band group velocities and the effective mass tensor.
//!
//! The gates the design notes name, each of which can fail on its own:
//!
//! 1. the group velocity against a RICHARDSON-ARBITRATED central difference of
//!    `ε_n(k)`, the ratio required to land in `[3.5, 4.5]` or the comparison is
//!    REJECTED rather than passed loosely;
//! 2. the effective mass against the same for the SECOND difference;
//! 3. the "free-electron limit on a large empty box" — see below, this one
//!    does NOT say what the design notes expected it to say, and the test measures what is
//!    actually there rather than forcing a number;
//! 4. `Σ_k ∂ε/∂k` over a filled band vanishing by time reversal;
//!
//! and two more this module needs because of how it is built:
//!
//! 5. CONTAINMENT — the `|D| = 1` path reproducing
//!    `KDerivative::band_energy_hessian`, the already-gated band-by-band
//!    object, so the one degenerate-perturbation code path is anchored to it;
//! 6. NON-VACUITY at a genuine degeneracy — a multiplet where the band-by-band
//!    route REFUSES and this one delivers, cross-gated against a finite
//!    difference of the multiplet's ENERGY SUM, which is analytic across a
//!    degeneracy even though the individual bands are not.
//!
//! Gate 6 is the one that matters. Gate 5 is a containment, and a containment
//! gate is blind to every term that vanishes on its own fixture (development record §6) —
//! here, to everything that only exists when `|D| > 1`.
//!
//! # On the design notes's free-electron gate
//!
//! Band-derived quantities asks for "the free-electron limit on a large empty box". That
//! gate is not reachable in this crate and the reason is the BASIS, not the
//! implementation: g-xTB carries a minimal atomic basis, so a large box does
//! not approach an empty lattice — it approaches ISOLATED ATOMS. The overlap
//! between neighbouring cells decays, the band goes FLAT, and the effective
//! mass diverges. `m* → 1` is a plane-wave statement.
//!
//! What replaces it here is a pair of statements that a minimal basis CAN be
//! held to, and both are asserted:
//!
//! * a CUBIC cell must give an ISOTROPIC mass tensor for a non-degenerate band
//!   at `Γ` — the only `O_h`-invariant symmetric rank-2 tensor is a multiple
//!   of the identity, so this is exact, not approximate; and
//! * the empty-box limit must run the OTHER way — the mass must GROW as the
//!   cell is emptied. That is a falsifiable directional statement, and it is
//!   measured.

use gxtb_rs::dfpt::dk_sternheimer::{BlochImages, EIGENVECTOR_GAUGE_FLOOR, KDerivative};
use gxtb_rs::dfpt::effective_mass::{MASS_DEGENERACY_TOLERANCE, effective_mass_at};
use gxtb_rs::dfpt::field::primitive_ao_positions;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// The band derivatives are read off the CONVERGED Fock, and every gate below
/// compares an analytic derivative against a finite difference of the SAME
/// Fock's eigenvalues, so both sides see one Hamiltonian and the SCF tolerance
/// does not enter the comparison. It is tightened anyway, because a gate that
/// builds TWO supercells (the empty-box direction) does compare across them.
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// A DIMERIZED hydrogen chain along `x` with vacuum in `y`/`z`: two atoms per
/// cell at `0` and `intra`, cell length `intra + inter`.
///
/// The dimerization is not cosmetic. An evenly spaced chain carries ONE
/// electron per cell, which `BlochGroundState::occupied_bands` refuses by name
/// (half filling is metallic and the closed-shell integer-filling response is
/// not defined there), and an even chain with two atoms per cell is the same
/// metal folded, with its two bands touching at the zone boundary. Dimerizing
/// opens a gap, gives two electrons per cell and leaves every band simple at a
/// general `k` — which is what these gates need.
fn hydrogen_chain(intra: f64, inter: f64) -> Molecule {
    let a = intra + inter;
    let vacuum = 16.0_f64;
    let atoms: Vec<Atom> = [0.0f64, intra]
        .iter()
        .map(|&x| Atom {
            atomic_number: 1,
            position: [x, 0.0, 0.0],
        })
        .collect();
    Molecule::new(atoms, 0).expect("hydrogen chain").with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// Six hydrogens at `±d` along each Cartesian axis, in a CUBIC cell: an
/// octahedron with the full `O_h` point group, six electrons, closed shell.
///
/// The degeneracy this fixture supplies is a REPRESENTATION statement and does
/// not depend on what the basis contains: the six sites carry
/// `A_1g ⊕ E_g ⊕ T_1u`, so there is a two-fold and a three-fold degenerate
/// multiplet at `Γ` however many functions sit on each hydrogen.
fn hydrogen_octahedron(side: f64, d: f64) -> Molecule {
    let mut atoms = Vec::with_capacity(6);
    for axis in 0..3 {
        for sign in [1.0f64, -1.0] {
            let mut position = [0.0f64; 3];
            position[axis] = sign * d;
            atoms.push(Atom {
                atomic_number: 1,
                position,
            });
        }
    }
    Molecule::new(atoms, 0)
        .expect("hydrogen octahedron")
        .with_cell(
            Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("cubic"),
        )
}

/// The converged BvK state's minimum-image family, plus the occupied count.
fn images_of(primitive: &Molecule, replication: [usize; 3]) -> (BlochImages, usize) {
    let calc = calculator();
    let supercell = gxtb_rs::phonon::supercell::build_supercell(primitive, replication)
        .expect("supercell")
        .molecule;
    let state = calc
        .generate_scf_state(&supercell, options())
        .expect("supercell SCF");
    let ground = BlochGroundState::from_supercell_state(&state, &supercell, replication)
        .expect("Bloch ground state");
    let ao_position =
        primitive_ao_positions(&state, &supercell, ground.nao_primitive).expect("AO centres");
    let occupied = ground.occupied_bands().expect("occupied bands");
    (
        BlochImages::of(&ground, &ao_position).expect("minimum-image family"),
        occupied,
    )
}

/// `ε_n` at a fractional `k`, through the same minimum-image family the
/// analytic route differentiates — so the gate compares DERIVATIVES rather
/// than two different Hamiltonians.
fn band_energy(images: &BlochImages, k: [f64; 3], band: usize) -> f64 {
    images.solve_at(k).expect("eigen").values[band]
}

/// The SUM of a band range's energies — analytic across a degeneracy even
/// where the individual members are not.
fn band_energy_sum(images: &BlochImages, k: [f64; 3], bands: (usize, usize)) -> f64 {
    let values = images.solve_at(k).expect("eigen").values;
    (bands.0..=bands.1).map(|b| values[b]).sum()
}

/// The Cartesian reciprocal row `b_axis` and its unit vector.
///
/// A fractional step along a reciprocal axis moves Cartesian `k` along this
/// row, which is NOT a Cartesian axis in a general cell. Every finite
/// difference below therefore measures a DIRECTIONAL derivative along `b̂` and
/// is compared against the analytic tensor contracted with the same `b̂`.
fn reciprocal_direction(images: &BlochImages, axis: usize) -> ([f64; 3], f64) {
    let mut fractional = [0.0f64; 3];
    fractional[axis] = 1.0;
    let row = images.cartesian_k(fractional);
    let length = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
    let mut unit = [0.0f64; 3];
    for component in 0..3 {
        unit[component] = row[component] / length;
    }
    (unit, length)
}

/// A Richardson ladder on a difference: the extrapolated value and the ratio
/// `|D_h − D_{h/2}| / |D_{h/2} − D_{h/4}|`, which MUST land in `[3.5, 4.5]`
/// for the reference to arbitrate anything.
fn richardson(mut difference: impl FnMut(f64) -> f64, h: f64) -> (f64, f64) {
    let coarse = difference(h);
    let medium = difference(0.5 * h);
    let fine = difference(0.25 * h);
    let ratio = (coarse - medium).abs() / (medium - fine).abs();
    ((4.0 * fine - medium) / 3.0, ratio)
}

/// `k + h ê_axis` in fractional coordinates.
fn stepped(k: [f64; 3], axis: usize, h: f64) -> [f64; 3] {
    let mut out = k;
    out[axis] += h;
    out
}

#[test]
#[ignore = "expensive: a [6,1,1] hydrogen-chain supercell SCF plus 6 off-grid Bloch solves"]
fn the_group_velocity_matches_a_richardson_arbitrated_central_difference() {
    let (images, occupied) = images_of(&hydrogen_chain(1.45, 2.9), [6, 1, 1]);
    // An off-symmetry k, where the band is simple and the velocity is not zero
    // by symmetry — the same gate at Γ would pass on 0 = 0.
    let k0 = [0.19, 0.0, 0.0];
    let band = occupied - 1;
    let report = effective_mass_at(&images, k0, MASS_DEGENERACY_TOLERANCE).expect("mass report");
    let multiplet = report.multiplet_of(band).expect("multiplet");
    assert_eq!(
        multiplet.degeneracy, 1,
        "this gate needs a SIMPLE band; bands [{}, {}] came back {}-fold",
        multiplet.bands.0, multiplet.bands.1, multiplet.degeneracy
    );
    let (unit, length) = reciprocal_direction(&images, 0);
    let analytic: f64 = (0..3).map(|a| multiplet.velocity[0][a] * unit[a]).sum();

    let (reference, ratio) = richardson(
        |h| {
            let plus = band_energy(&images, stepped(k0, 0, h), band);
            let minus = band_energy(&images, stepped(k0, 0, -h), band);
            (plus - minus) / (2.0 * h * length)
        },
        0.01,
    );
    let difference = (analytic - reference).abs();
    eprintln!(
        "band-derived quantities VELOCITY [H chain, k = {k0:?}, band {band}]: analytic v.b1 {analytic:.10}, \
         Richardson {reference:.10}, |difference| {difference:.3e} Eh*bohr; step ratio \
         {ratio:.4}; worst Im(dE/dk) {:.3e}",
        report.worst_gradient_imaginary
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "the band-energy central difference is NOT in its O(h^2) regime (ratio {ratio:.4}); \
         the comparison is rejected rather than passed loosely"
    );
    assert!(
        analytic.abs() > 1.0e-3,
        "the gate fixture has a velocity of {analytic:.3e}; it would pass on 0 = 0"
    );
    assert!(
        report.worst_gradient_imaginary <= 1.0e-12,
        "dE/dk carries an imaginary part {:.3e} on a Hermitian pencil",
        report.worst_gradient_imaginary
    );
    assert!(
        difference <= 1.0e-6 * analytic.abs().max(1.0),
        "the analytic group velocity misses its Richardson-arbitrated difference by \
         {difference:.3e}"
    );
}

#[test]
#[ignore = "expensive: a [6,1,1] hydrogen-chain supercell SCF plus 7 off-grid Bloch solves"]
fn the_effective_mass_matches_a_richardson_arbitrated_second_difference() {
    let (images, occupied) = images_of(&hydrogen_chain(1.45, 2.9), [6, 1, 1]);
    let k0 = [0.19, 0.0, 0.0];
    let band = occupied - 1;
    let report = effective_mass_at(&images, k0, MASS_DEGENERACY_TOLERANCE).expect("mass report");
    let multiplet = report.multiplet_of(band).expect("multiplet");
    let tensor = multiplet.curvature.expect("a simple band has a 3x3 tensor");
    let (unit, length) = reciprocal_direction(&images, 0);
    let analytic: f64 = (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| unit[a] * unit[b] * tensor[a][b])
        .sum();

    let (reference, ratio) = richardson(
        |h| {
            let plus = band_energy(&images, stepped(k0, 0, h), band);
            let centre = band_energy(&images, k0, band);
            let minus = band_energy(&images, stepped(k0, 0, -h), band);
            (plus - 2.0 * centre + minus) / (h * length).powi(2)
        },
        0.04,
    );
    let difference = (analytic - reference).abs();
    eprintln!(
        "band-derived quantities MASS [H chain, k = {k0:?}, band {band}]: analytic b1.d2E/dk2.b1 {analytic:.10} \
         (m* = {:.6} m_e), Richardson {reference:.10}, |difference| {difference:.3e}; step \
         ratio {ratio:.4}; worst Hermiticity defect {:.3e}",
        1.0 / analytic,
        report.worst_hermiticity_defect
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "the band-energy SECOND difference is NOT in its O(h^2) regime (ratio {ratio:.4}); \
         the comparison is rejected rather than passed loosely"
    );
    assert!(
        analytic.abs() > 1.0e-3,
        "the gate fixture has a curvature of {analytic:.3e}; it would pass on 0 = 0"
    );
    assert!(
        report.worst_hermiticity_defect <= 1.0e-12,
        "the mass matrices are Hermitian by construction; the measured defect is {:.3e}",
        report.worst_hermiticity_defect
    );
    assert!(
        difference <= 1.0e-5 * analytic.abs().max(1.0),
        "the analytic curvature misses its Richardson-arbitrated second difference by \
         {difference:.3e}"
    );
}

#[test]
#[ignore = "expensive: a [4,1,1] two-atom-chain supercell SCF plus 3 x 3 band-by-band Hessians"]
fn the_simple_band_path_reproduces_the_band_by_band_hessian() {
    let (images, _) = images_of(&hydrogen_chain(1.45, 2.9), [4, 1, 1]);
    let k0 = [0.23, 0.11, 0.07];
    let derivative = KDerivative::at(&images, k0).expect("d/dk state");
    let report = effective_mass_at(&images, k0, MASS_DEGENERACY_TOLERANCE).expect("mass report");

    let mut worst_curvature = 0.0f64;
    let mut worst_velocity = 0.0f64;
    let mut scale = 0.0f64;
    let mut simple = 0usize;
    for multiplet in &report.multiplets {
        if multiplet.degeneracy != 1 {
            continue;
        }
        simple += 1;
        let band = multiplet.bands.0;
        let tensor = multiplet.curvature.expect("a simple band has a 3x3 tensor");
        for alpha in 0..3 {
            let (value, _) = derivative
                .band_energy_gradient(band, alpha)
                .expect("band velocity");
            worst_velocity = worst_velocity.max((value - multiplet.velocity[0][alpha]).abs());
            for beta in 0..3 {
                let expected = derivative
                    .band_energy_hessian(&images, band, alpha, beta)
                    .expect("band-by-band Hessian");
                worst_curvature = worst_curvature.max((expected - tensor[alpha][beta]).abs());
                scale = scale.max(expected.abs());
            }
        }
    }
    eprintln!(
        "band-derived quantities CONTAINMENT [H2 chain, k = {k0:?}]: {simple} simple bands; worst \
         |d2E/dk2(multiplet) - d2E/dk2(band-by-band)| {worst_curvature:.3e} on a scale of \
         {scale:.3e}; worst velocity difference {worst_velocity:.3e}"
    );
    assert!(
        simple >= 2,
        "the containment fixture produced {simple} simple bands; it cannot contain anything"
    );
    assert!(
        scale > 1.0e-3,
        "the reference curvatures are all at {scale:.3e}; the containment would be vacuous"
    );
    assert!(
        worst_velocity <= 1.0e-14,
        "the multiplet velocity disagrees with band_energy_gradient by {worst_velocity:.3e}"
    );
    // The two routes are ALGEBRAICALLY the same expression (module docs), so
    // the only difference admitted is the order the same sums are accumulated
    // in. That is round-off, not method.
    assert!(
        worst_curvature <= 1.0e-9 * scale.max(1.0),
        "the |D| = 1 degenerate-perturbation path disagrees with band_energy_hessian by \
         {worst_curvature:.3e} on a scale of {scale:.3e}; the two are the SAME algebra and \
         may differ only by summation order"
    );
}

#[test]
#[ignore = "expensive: a [3,3,3] octahedral-cell supercell SCF (162 atoms) plus a ladder"]
fn a_genuine_degeneracy_is_refused_band_by_band_and_delivered_by_the_multiplet() {
    let (images, _) = images_of(&hydrogen_octahedron(7.0, 1.5), [3, 3, 3]);
    let k0 = [0.0, 0.0, 0.0];
    let report = effective_mass_at(&images, k0, MASS_DEGENERACY_TOLERANCE).expect("mass report");
    let degenerate = report
        .multiplets
        .iter()
        .find(|m| m.degeneracy > 1 && m.linear_splitting[0] <= 1.0e-8)
        .expect(
            "an O_h octahedron at Gamma carries E_g and T_1u multiplets; none was found, so \
             either the grouping or the fixture is wrong",
        );
    let bands = degenerate.bands;
    eprintln!(
        "band-derived quantities DEGENERACY [H6 octahedron in a 7 bohr cubic cell, Gamma]: bands \
         [{}, {}], {}-fold, spread {:.3e} Eh, first-order splitting [{:.3e}, {:.3e}, {:.3e}], \
         commutator defect {:.3e}",
        bands.0,
        bands.1,
        degenerate.degeneracy,
        degenerate.energy_spread,
        degenerate.linear_splitting[0],
        degenerate.linear_splitting[1],
        degenerate.linear_splitting[2],
        degenerate.commutator_defect
    );

    // (a) The band-by-band route REFUSES inside this block. That is what makes
    //     this gate non-vacuous rather than a second way of computing
    //     something already available.
    let derivative = KDerivative::at(&images, k0).expect("d/dk state");
    let refusal = derivative.band_energy_hessian(&images, bands.0, 0, 0);
    assert!(
        refusal.is_err(),
        "band_energy_hessian did NOT refuse inside a {}-fold multiplet whose spread is \
         {:.3e} Eh (gauge floor {EIGENVECTOR_GAUGE_FLOOR:.1e}); this gate is vacuous unless \
         it does",
        degenerate.degeneracy,
        degenerate.energy_spread
    );

    // (b) The multiplet route delivers, and its TRACE is cross-gated against a
    //     Richardson-arbitrated second difference of the multiplet ENERGY SUM,
    //     which is analytic across the degeneracy even though the individual
    //     band energies are not. The trace is basis-independent inside the
    //     multiplet, which is exactly why it is the quantity compared.
    let axial = degenerate.axial_curvature[0]
        .as_ref()
        .expect("the multiplet does not split at first order along the first reciprocal axis");
    let trace: f64 = axial.iter().sum();
    let (unit, length) = reciprocal_direction(&images, 0);
    assert!(
        (unit[0].abs() - 1.0).abs() <= 1.0e-12,
        "this gate contracts M^xx, so the first reciprocal row must BE the x axis; it is \
         [{:.6}, {:.6}, {:.6}]",
        unit[0],
        unit[1],
        unit[2]
    );
    let (reference, ratio) = richardson(
        |h| {
            let plus = band_energy_sum(&images, stepped(k0, 0, h), bands);
            let centre = band_energy_sum(&images, k0, bands);
            let minus = band_energy_sum(&images, stepped(k0, 0, -h), bands);
            (plus - 2.0 * centre + minus) / (h * length).powi(2)
        },
        0.04,
    );
    let difference = (trace - reference).abs();
    eprintln!(
        "band-derived quantities DEGENERATE MASS [bands {bands:?}, axis x]: eigenvalues {axial:?}, trace \
         {trace:.10}; Richardson second difference of the multiplet ENERGY SUM \
         {reference:.10}; |difference| {difference:.3e}; step ratio {ratio:.4}"
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "the multiplet energy-sum second difference is NOT in its O(h^2) regime (ratio \
         {ratio:.4}); the comparison is rejected rather than passed loosely"
    );
    assert!(
        trace.abs() > 1.0e-4,
        "the degenerate fixture has a trace curvature of {trace:.3e}; it would pass on 0 = 0"
    );
    assert!(
        difference <= 1.0e-5 * trace.abs().max(1.0),
        "the multiplet mass trace misses the second difference of the multiplet energy sum by \
         {difference:.3e}"
    );
}

#[test]
#[ignore = "expensive: a [3,3,3] octahedral-cell supercell SCF (162 atoms)"]
fn a_cubic_cell_gives_an_isotropic_mass_tensor_at_gamma() {
    let (images, _) = images_of(&hydrogen_octahedron(7.0, 1.5), [3, 3, 3]);
    let report = effective_mass_at(&images, [0.0, 0.0, 0.0], MASS_DEGENERACY_TOLERANCE)
        .expect("mass report");
    let simple = report
        .multiplets
        .iter()
        .find(|m| m.degeneracy == 1)
        .expect("the A_1g band at Gamma is non-degenerate");
    let tensor = simple.curvature.expect("a simple band has a 3x3 tensor");
    let (values, _) = simple.principal.expect("principal masses");
    let anisotropy = values[2] - values[0];
    let scale = values.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    let mut off_diagonal = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            if alpha != beta {
                off_diagonal = off_diagonal.max(tensor[alpha][beta].abs());
            }
        }
    }
    eprintln!(
        "band-derived quantities CUBIC ISOTROPY [H6 octahedron, Gamma, bands {:?}]: principal inverse masses \
         [{:.10}, {:.10}, {:.10}] (anisotropy {anisotropy:.3e} on a scale of {scale:.3e}), \
         worst off-diagonal {off_diagonal:.3e}, m* = {:.6} m_e",
        simple.bands,
        values[0],
        values[1],
        values[2],
        1.0 / values[0]
    );
    assert!(
        scale > 1.0e-4,
        "the fixture's curvature is {scale:.3e}; an isotropy gate on a flat band is vacuous"
    );
    // O_h has no invariant symmetric rank-2 tensor other than a multiple of
    // the identity. This is an IDENTITY of the point group, asserted, never
    // symmetrized into being.
    assert!(
        anisotropy <= 1.0e-10 * scale,
        "a cubic cell must give an isotropic mass tensor for a non-degenerate band at Gamma; \
         the principal spread is {anisotropy:.3e} on a scale of {scale:.3e}"
    );
    assert!(
        off_diagonal <= 1.0e-10 * scale,
        "the cubic mass tensor carries an off-diagonal element {off_diagonal:.3e}"
    );
}

#[test]
#[ignore = "expensive: two [6,1,1] hydrogen-chain supercell SCFs at different spacings"]
fn emptying_the_cell_makes_the_band_heavier_not_free() {
    // Band-derived quantities asks for the free-electron limit. In a MINIMAL atomic basis
    // the empty-cell limit is the ISOLATED-ATOM limit, so the band flattens
    // and the mass DIVERGES. The direction is what is asserted, because the
    // direction is what the basis actually determines.
    let mut curvature = Vec::new();
    for spacing in [2.9f64, 4.4] {
        let (images, occupied) = images_of(&hydrogen_chain(1.45, spacing), [6, 1, 1]);
        let k0 = [0.19, 0.0, 0.0];
        let band = occupied - 1;
        let report =
            effective_mass_at(&images, k0, MASS_DEGENERACY_TOLERANCE).expect("mass report");
        let multiplet = report.multiplet_of(band).expect("multiplet");
        let tensor = multiplet.curvature.expect("a simple band has a 3x3 tensor");
        curvature.push((spacing, tensor[0][0]));
    }
    eprintln!(
        "band-derived quantities EMPTY-CELL DIRECTION [H chain]: d2E/dk2_xx = {:.8} at {:.1} bohr and {:.8} at \
         {:.1} bohr; m*_xx = {:.4} -> {:.4} m_e. A minimal basis does NOT approach a free \
         electron (m* = 1) as the cell empties: it approaches isolated atoms, and the band \
         flattens",
        curvature[0].1,
        curvature[0].0,
        curvature[1].1,
        curvature[1].0,
        1.0 / curvature[0].1,
        1.0 / curvature[1].1
    );
    assert!(
        curvature[1].1.abs() < curvature[0].1.abs(),
        "stretching the chain from {:.1} to {:.1} bohr did NOT flatten the band: \
         |d2E/dk2| went {:.6e} -> {:.6e}",
        curvature[0].0,
        curvature[1].0,
        curvature[0].1.abs(),
        curvature[1].1.abs()
    );
}

#[test]
#[ignore = "expensive: a [6,1,1] hydrogen-chain supercell SCF over a 12-point k mesh"]
fn a_filled_band_carries_no_net_velocity_by_time_reversal() {
    let (images, occupied) = images_of(&hydrogen_chain(1.45, 2.9), [6, 1, 1]);
    let divisions = 12usize;
    let mut total = [0.0f64; 3];
    for index in 0..divisions {
        let k = [index as f64 / divisions as f64, 0.0, 0.0];
        let report = effective_mass_at(&images, k, MASS_DEGENERACY_TOLERANCE).expect("mass");
        for band in 0..occupied {
            let multiplet = report.multiplet_of(band).expect("multiplet");
            let slot = band - multiplet.bands.0;
            for axis in 0..3 {
                total[axis] += multiplet.velocity[slot][axis];
            }
        }
    }
    let worst = total.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    eprintln!(
        "band-derived quantities TIME REVERSAL [H chain, {occupied} filled bands over {divisions} k points]: \
         sum of dE/dk = [{:.3e}, {:.3e}, {:.3e}]",
        total[0], total[1], total[2]
    );
    assert!(
        worst <= 1.0e-10,
        "a filled band must carry no net velocity (time reversal pairs k with -k); the sum is \
         {worst:.3e} Eh*bohr"
    );
}

#[test]
#[ignore = "expensive: a [2,1,1] dimerized-chain supercell SCF"]
fn a_non_positive_degeneracy_tolerance_is_refused() {
    let (images, _) = images_of(&hydrogen_chain(1.45, 2.9), [2, 1, 1]);
    for tolerance in [0.0, -1.0e-6, f64::NAN] {
        let error = effective_mass_at(&images, [0.1, 0.0, 0.0], tolerance)
            .expect_err("a non-positive tolerance must be refused");
        let text = error.to_string();
        assert!(
            text.contains("finite and positive"),
            "the refusal for tolerance {tolerance} does not name the condition: {text}"
        );
    }
}

#[test]
fn band_multiplets_refuse_unordered_or_nonfinite_spectra() {
    use gxtb_rs::dfpt::effective_mass::band_multiplets;
    for energies in [[3.0, 0.0], [0.0, f64::NAN], [0.0, f64::INFINITY]] {
        assert!(matches!(band_multiplets(&energies, 0.01), Err(gxtb_rs::GxtbError::InvalidInput(_))));
    }
    let tolerance = 2.0_f64.powi(-4);
    assert_eq!(band_multiplets(&[0.0, 0.0, tolerance.next_down()], tolerance).unwrap(), vec![(0, 2)]);
    assert_eq!(band_multiplets(&[0.0, tolerance], tolerance).unwrap(), vec![(0, 1)]);
    assert_eq!(band_multiplets(&[0.0, tolerance.next_up()], tolerance).unwrap(), vec![(0, 0), (1, 1)]);
    assert_eq!(band_multiplets(&[0.0, 3.0], tolerance).unwrap(), vec![(0, 0), (1, 1)]);
}
