// This file is part of gxtb-rs.
//! Wannier charge centres — hybrid Wannier charge centres and their flow.
//!
//! The gates:
//!
//! 1. **Two independent routes to the same integer.** The winding of the WCC
//!    flow against the Fukui–Hatsugai–Suzuki plaquette sum of
//!    `dfpt::hall::chern_number`. These are not two spellings of one
//!    algorithm: one is a discrete winding of a one-dimensional flow of
//!    eigenphases, the other a lattice field-strength sum over plaquettes.
//!    The plaquette algebra is NOT touched.
//! 2. **GAUGE INVARIANCE.** A Wannier charge centre is a property of the
//!    occupied SUBSPACE, so mixing the occupied bands at every `k` by an
//!    arbitrary unitary must leave the SET of centres alone. The test
//!    implements a wrapper manifold that does exactly that, which is the only
//!    way to reach the property from outside.
//! 3. **The eigenphase sum IS the determinant phase**, an identity measured
//!    at every flow point rather than assumed.
//! 4. **A trivial manifold does not wind**, and its flow is FLAT — the
//!    non-vacuous partner to gate 1, since a gate that only ever sees
//!    `C = ±1` cannot tell a winding from a constant.
//! 5. **The centre is in the right PLACE.** Everything above tests the
//!    WINDING; none of it would notice a centre offset by a constant. On a
//!    real H₂ crystal the σ-bonding Wannier function must sit at the BOND
//!    MIDPOINT, which is a number the fixture fixes and the code cannot know.
//! 6. Refusals, by name.

use gxtb_rs::dfpt::hall::{OccupiedManifold, chern_number};
use gxtb_rs::dfpt::wannier::wannier_charge_centres;
use gxtb_rs::magnetic::commensurate::{
    CommensurateFlux, MagneticCell, MagneticManifold, MagneticSupercell, field_from_flux,
    quantize_flux,
};
use gxtb_rs::magnetic::synthetic_tb::{PeierlsLattice, checkerboard_lattice};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

use faer::c64;
use faer::mat::Mat;

/// The certified square lattice (a checkerboard with the sublattice at the
/// cell origin, so its elementary plaquette IS the unit cell).
fn square_lattice() -> PeierlsLattice {
    checkerboard_lattice(1.0, 1.0, 0.0, 0.0).expect("square lattice")
}

/// The certified GAPPED checkerboard (`2δ − 4s = 1.2`), the same one the
/// Harper reference gate uses.
///
/// The collapsed square lattice above is NOT usable at zero flux: its two
/// sublattices sit on the same site with no staggering, so the two bands CROSS
/// and a single filled band is not an isolated manifold — which
/// `chern_number` refuses by name (`|det M| = 0` at the crossing), correctly.
fn gapped_checkerboard() -> PeierlsLattice {
    checkerboard_lattice(1.0, 0.3, 1.2, 0.5).expect("gapped checkerboard")
}

fn cell_of(lattice: &PeierlsLattice) -> MagneticCell {
    MagneticCell::from_peierls_lattice(lattice, (0, 1)).expect("magnetic cell")
}

fn flux(p: i64, q: usize, area: f64) -> CommensurateFlux {
    let value = p as f64 / q as f64;
    let field = field_from_flux(value, area);
    quantize_flux(field, area, q.max(1), 1.0e-12).expect("declared flux is admissible")
}

/// A manifold that reproduces another one exactly EXCEPT that it mixes the
/// occupied block at every `k` by a `k`-dependent unitary.
///
/// A Wannier charge centre is a property of the occupied SUBSPACE, not of the
/// basis a diagonalizer happened to return for it, so every centre must come
/// back unchanged. Nothing outside the manifold can impose this — the gauge
/// has to be injected HERE.
struct GaugeTwisted<'a> {
    inner: &'a dyn OccupiedManifold,
}

impl GaugeTwisted<'_> {
    /// A deterministic unitary built from the fractional `k`: the exponential
    /// of a Hermitian matrix whose entries are fixed trigonometric functions
    /// of `k`, so the twist is reproducible, smooth in nothing in particular,
    /// and certainly not the identity.
    fn twist(&self, fractional: [f64; 3], bands: usize) -> Mat<c64> {
        // Build a Hermitian generator, then exponentiate it through its own
        // eigendecomposition would need a solver; a Givens-rotation product
        // is unitary by construction and needs none.
        let mut out = Mat::<c64>::zeros(bands, bands);
        for index in 0..bands {
            let angle = 2.7 * fractional[0] + 1.3 * fractional[1] + 0.9 * index as f64;
            out[(index, index)] = c64::new(angle.cos(), angle.sin());
        }
        for first in 0..bands {
            for second in (first + 1)..bands {
                let theta = 0.4 + 1.7 * fractional[0] + 0.6 * (first + second) as f64;
                let (c, s) = (theta.cos(), theta.sin());
                // Left-multiply by the Givens rotation in the (first, second)
                // plane: still unitary.
                for col in 0..bands {
                    let a = out[(first, col)];
                    let b = out[(second, col)];
                    out[(first, col)] = a * c64::new(c, 0.0) - b * c64::new(s, 0.0);
                    out[(second, col)] = a * c64::new(s, 0.0) + b * c64::new(c, 0.0);
                }
            }
        }
        out
    }
}

impl OccupiedManifold for GaugeTwisted<'_> {
    fn occupied(&self, fractional: [f64; 3]) -> gxtb_rs::Result<Mat<c64>> {
        let block = self.inner.occupied(fractional)?;
        let bands = block.ncols();
        let twist = self.twist(fractional, bands);
        let mut out = Mat::<c64>::zeros(block.nrows(), bands);
        for row in 0..block.nrows() {
            for col in 0..bands {
                let mut acc = c64::new(0.0, 0.0);
                for inner in 0..bands {
                    acc += block[(row, inner)] * twist[(inner, col)];
                }
                out[(row, col)] = acc;
            }
        }
        Ok(out)
    }

    fn link(&self, k_cartesian: [f64; 3], b_cartesian: [f64; 3]) -> gxtb_rs::Result<Mat<c64>> {
        self.inner.link(k_cartesian, b_cartesian)
    }

    fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
        self.inner.cartesian_k(fractional)
    }

    fn reciprocal(&self) -> [[f64; 3]; 3] {
        self.inner.reciprocal()
    }

    fn occupied_bands(&self) -> usize {
        self.inner.occupied_bands()
    }
}

#[test]
fn the_wannier_winding_and_the_plaquette_sum_give_the_same_integer() {
    // `phi = 2/3` per cell is `phi_plaquette = 1/3` on this model: the
    // Hofstadter fixture design §8.9's staircase is certified on.
    let lattice = square_lattice();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, area));
    let dimension = supercell.dimension();

    let mut agreements = 0usize;
    for filled in 1..dimension {
        let manifold = MagneticManifold::new(&supercell, filled).expect("manifold");
        let plaquette = match chern_number(&manifold, (0, 1), 0.0, (16, 16)) {
            Ok(value) => value,
            Err(_) => continue, // a filling with no isolated manifold
        };
        let flow = match wannier_charge_centres(&manifold, 0, 1, 0.0, 24, 48) {
            Ok(value) => value,
            Err(error) => panic!(
                "the WCC flow refused a filling the plaquette sum accepted (C = {}): {error}",
                plaquette.integer
            ),
        };
        eprintln!(
            "Wannier charge centres CROSS-ROUTE [square lattice, phi_plaquette = 1/3, filling \
             {filled}/{dimension}]: plaquette C = {:+} (|C - round| {:.3e}), WCC winding C \
             = {:+}; worst phase step {:.4} of a quantum, worst unitarity defect {:.3e}, \
             worst |sum - arg det|/2pi {:.3e}",
            plaquette.integer,
            plaquette.deviation,
            flow.chern_winding,
            flow.worst_phase_step,
            flow.worst_unitarity_defect,
            flow.worst_sum_defect,
        );
        assert_eq!(
            flow.chern_winding, plaquette.integer,
            "the WCC winding and the Fukui-Hatsugai-Suzuki plaquette sum disagree at filling \
             {filled}: {} vs {}. These are two genuinely different algorithms, so a \
             disagreement is a defect in one of them, not a tolerance",
            flow.chern_winding, plaquette.integer
        );
        // The identity that the eigenphase sum IS the determinant phase.
        assert!(
            flow.worst_sum_defect <= 1.0e-10,
            "the sum of the eigenphases is not the determinant phase: {:.3e}",
            flow.worst_sum_defect
        );
        assert!(
            flow.worst_phase_step <= 0.4,
            "the flow mesh does not resolve the winding: the largest branch-corrected step \
             is {:.4} of a quantum",
            flow.worst_phase_step
        );
        agreements += 1;
    }
    assert!(
        agreements >= 2,
        "only {agreements} fillings were compared; the cross-route gate needs at least two"
    );
}

#[test]
fn a_nonzero_winding_is_present_so_the_cross_route_gate_is_not_vacuous() {
    // A gate that only ever sees C = 0 cannot tell a winding from a constant.
    let lattice = square_lattice();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, area));
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    let flow = wannier_charge_centres(&manifold, 0, 1, 0.0, 24, 48).expect("flow");
    let first = flow.centres[0][0];
    let swing = flow
        .centres
        .iter()
        .map(|row| (row[0] - first).abs())
        .fold(0.0f64, f64::max);
    eprintln!(
        "Wannier charge centres NON-VACUITY [square lattice, phi_plaquette = 1/3, lowest band]: winding C = \
         {:+}, centre at the first flow point {first:.9}, largest excursion {swing:.6} of a \
         lattice vector",
        flow.chern_winding
    );
    assert_ne!(
        flow.chern_winding, 0,
        "this fixture is supposed to WIND; a zero winding makes every other gate here \
         vacuous"
    );
    assert!(
        swing > 0.1,
        "the single charge centre barely moves ({swing:.6}); a flow that does not flow \
         cannot test a winding"
    );
}

#[test]
fn a_zero_flux_manifold_does_not_wind() {
    // The NON-VACUOUS partner to the winding fixture: at zero field a real
    // Hamiltonian is time-reversal symmetric and C must be zero on BOTH
    // routes. It uses the GAPPED checkerboard, because the collapsed square
    // lattice has its two bands crossing at zero flux and a single filled
    // band there is not an isolated manifold at all.
    let lattice = gapped_checkerboard();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(0, 1, area));
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    let flow = wannier_charge_centres(&manifold, 0, 1, 0.0, 24, 48).expect("flow");
    let plaquette = chern_number(&manifold, (0, 1), 0.0, (16, 16)).expect("plaquette");
    let first = flow.centres[0][0];
    let swing = flow
        .centres
        .iter()
        .map(|row| (row[0] - first).abs())
        .fold(0.0f64, f64::max);
    eprintln!(
        "Wannier charge centres TRIVIAL [gapped checkerboard, zero flux]: WCC winding C = {:+} (raw forward \
         winding {:+.9}), plaquette C = {:+}, centre at the first flow point \
         {first:.12}, largest excursion {swing:.6} of a lattice vector, worst unitarity \
         defect {:.3e}",
        flow.chern_winding,
        flow.total_phase_winding,
        plaquette.integer,
        flow.worst_unitarity_defect
    );
    assert_eq!(flow.chern_winding, 0, "a zero-flux manifold must not wind");
    assert_eq!(plaquette.integer, 0, "and neither route may say otherwise");
    // A trivial flow may still MOVE -- nothing forces a hybrid Wannier centre
    // to be constant in a general gapped crystal. What it may not do is
    // traverse the quantum, which is what winding means, and the raw forward
    // winding above is the number that says it did not.
    assert!(
        flow.total_phase_winding.abs() <= 1.0e-6,
        "the unrounded winding of a trivial manifold is {:.3e}, not zero: a non-winding \
         flow must return to its starting phase on the SAME branch",
        flow.total_phase_winding
    );
    assert!(
        swing < 0.5,
        "the charge centre of a trivial manifold traversed {swing:.6} of a lattice vector; \
         past half a quantum the branch tracking is what is being tested, not the physics"
    );
}

#[test]
fn the_charge_centres_do_not_depend_on_the_gauge() {
    let lattice = square_lattice();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, area));
    let manifold = MagneticManifold::new(&supercell, 2).expect("manifold");
    let plain = wannier_charge_centres(&manifold, 0, 1, 0.0, 24, 32).expect("plain flow");
    let twisted_manifold = GaugeTwisted { inner: &manifold };
    let twisted =
        wannier_charge_centres(&twisted_manifold, 0, 1, 0.0, 24, 32).expect("twisted flow");

    let mut worst = 0.0f64;
    for (a, b) in plain.centres.iter().zip(twisted.centres.iter()) {
        assert_eq!(
            a.len(),
            b.len(),
            "the two runs returned different band counts"
        );
        for (x, y) in a.iter().zip(b.iter()) {
            // Centres live on a circle; compare on the circle.
            let delta = (x - y).abs();
            worst = worst.max(delta.min(1.0 - delta));
        }
    }
    eprintln!(
        "Wannier charge centres GAUGE INVARIANCE [square lattice, 2 filled bands]: worst |x_plain - \
         x_twisted| on the circle {worst:.3e}; winding {:+} vs {:+}; unitarity defect \
         {:.3e} vs {:.3e}",
        plain.chern_winding,
        twisted.chern_winding,
        plain.worst_unitarity_defect,
        twisted.worst_unitarity_defect
    );
    assert_eq!(
        plain.chern_winding, twisted.chern_winding,
        "a gauge twist changed the winding, which is a topological invariant of the SUBSPACE"
    );
    assert!(
        plain.centres.iter().any(|row| row.len() > 1),
        "the gauge gate needs a multi-band manifold; a 1x1 unitary is a phase and could not \
         mix anything"
    );
    assert!(
        worst <= 1.0e-10,
        "a k-dependent unitary mixing of the occupied bands moved the charge centres by \
         {worst:.3e}. A Wannier charge centre is a property of the SUBSPACE, so this is a \
         defect in the construction, not a tolerance"
    );
}

#[test]
fn the_winding_does_not_depend_on_the_mesh() {
    let lattice = square_lattice();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, area));
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    let mut windings = Vec::new();
    for (loops, flows) in [(12usize, 24usize), (20, 36), (32, 60)] {
        let flow = wannier_charge_centres(&manifold, 0, 1, 0.0, loops, flows).expect("flow");
        eprintln!(
            "Wannier charge centres MESH [{loops} loop divisions x {flows} flow points]: winding {:+}, worst \
             phase step {:.4}, worst unitarity defect {:.3e}",
            flow.chern_winding, flow.worst_phase_step, flow.worst_unitarity_defect
        );
        windings.push(flow.chern_winding);
    }
    assert!(
        windings.windows(2).all(|w| w[0] == w[1]),
        "the winding moved with the mesh: {windings:?}. Unlike the plaquette sum this \
         construction is not exact on a finite mesh, so a moving integer means the flow is \
         under-resolved rather than that the physics changed"
    );
}

#[test]
fn the_unphysical_requests_are_refused_by_name() {
    let lattice = square_lattice();
    let cell = cell_of(&lattice);
    let area = cell.cell_area();
    let supercell = MagneticSupercell::new(&cell, flux(2, 3, area));
    let manifold = MagneticManifold::new(&supercell, 1).expect("manifold");
    let cases: [(usize, usize, f64, usize, usize, &str); 5] = [
        (0, 0, 0.0, 12, 24, "two DISTINCT reciprocal axes"),
        (3, 1, 0.0, 12, 24, "two DISTINCT reciprocal axes"),
        (0, 1, 0.0, 1, 24, "at least 2 divisions"),
        (0, 1, 0.0, 12, 2, "at least 3 points"),
        (0, 1, f64::NAN, 12, 24, "must be finite"),
    ];
    for (loop_axis, flow_axis, offset, loops, flows, needle) in cases {
        let error = wannier_charge_centres(&manifold, loop_axis, flow_axis, offset, loops, flows)
            .expect_err("an unphysical request must be refused");
        let text = error.to_string();
        assert!(
            text.contains(needle),
            "the refusal does not name {needle:?}: {text}"
        );
    }
}

#[test]
fn the_charge_centre_of_a_sigma_bond_sits_at_the_bond_midpoint() {
    // Every other gate here tests a WINDING, and a winding is blind to a
    // constant offset: a construction that put every centre half a cell away
    // would pass all of them. This one fixes the POSITION, on a real crystal,
    // against a number the fixture determines and the code has no way to know.
    //
    // One H2 molecule per cell, well separated from its images: the occupied
    // manifold is the single sigma bonding orbital, whose Wannier function is
    // centred on the bond.
    let bond = 1.4_f64;
    let a = 13.0_f64;
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [bond, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));

    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    let replication = [2usize, 2, 2];
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, replication)
        .expect("supercell")
        .molecule;
    let state = calc
        .generate_scf_state(&supercell, options)
        .expect("supercell SCF");
    let ground = gxtb_rs::dfpt::ground_state::BlochGroundState::from_supercell_state(
        &state,
        &supercell,
        replication,
    )
    .expect("Bloch ground state");
    let ao_position =
        gxtb_rs::dfpt::field::primitive_ao_positions(&state, &supercell, ground.nao_primitive)
            .expect("AO centres");
    let occupied = ground.occupied_bands().expect("occupied bands");
    let images = gxtb_rs::dfpt::dk_sternheimer::BlochImages::of(&ground, &ao_position)
        .expect("minimum-image family");
    let manifold = gxtb_rs::dfpt::hall::CrystalManifold::new(&images, &ao_position, occupied)
        .expect("crystal manifold");
    let flow = wannier_charge_centres(&manifold, 0, 1, 0.0, 12, 12).expect("flow");

    // The bond midpoint in fractional coordinates along the loop axis. The
    // centre lives on a circle, so `x` and `1 - x` are the same place.
    let midpoint = 0.5 * bond / a;
    let mut worst_from_midpoint = 0.0f64;
    let mut worst_drift = 0.0f64;
    let first = flow.centres[0][0];
    for row in &flow.centres {
        assert_eq!(row.len(), 1, "this fixture has ONE occupied band");
        let delta = (row[0] - midpoint).abs();
        worst_from_midpoint = worst_from_midpoint.max(delta.min(1.0 - delta));
        let drift = (row[0] - first).abs();
        worst_drift = worst_drift.max(drift.min(1.0 - drift));
    }
    eprintln!(
        "Wannier charge centres BOND MIDPOINT [H2, bond {bond} bohr, cell {a} bohr, BvK {replication:?}]: \
         centre {first:.9} (equivalently {:.9}), bond midpoint {midpoint:.9}; worst \
         |centre - midpoint| on the circle {worst_from_midpoint:.3e}; worst drift across \
         the flow {worst_drift:.3e}; winding {:+}; worst |W^H W - I| {:.3e}",
        1.0 - first,
        flow.chern_winding,
        flow.worst_unitarity_defect
    );
    assert_eq!(
        flow.chern_winding, 0,
        "an isolated H2 molecular crystal is topologically trivial"
    );
    // The centre of a sigma bond is the bond centre by symmetry -- the two
    // hydrogens are equivalent -- so this is an IDENTITY of the fixture's
    // inversion symmetry about the bond midpoint, not a fitted number.
    assert!(
        worst_from_midpoint <= 1.0e-9,
        "the sigma-bond Wannier centre sits {worst_from_midpoint:.3e} of a lattice vector \
         from the bond midpoint. The two hydrogens are equivalent, so inversion about the \
         midpoint is an exact symmetry of this crystal and the centre has nowhere else to be"
    );
    assert!(
        worst_drift <= 1.0e-9,
        "the centre of an isolated molecular crystal drifted {worst_drift:.3e} across the \
         flow; with no inter-cell dispersion there is nothing for it to disperse with"
    );
}

/// A four-band loop with a prescribed holonomy in a complex AO basis.
struct PrescribedWilsonLoop {
    phases: [f64; 4],
    conjugate: bool,
}

impl OccupiedManifold for PrescribedWilsonLoop {
    fn occupied(&self, _fractional: [f64; 3]) -> gxtb_rs::Result<Mat<c64>> {
        Ok(Mat::identity(4, 4))
    }

    fn link(&self, k: [f64; 3], _b: [f64; 3]) -> gxtb_rs::Result<Mat<c64>> {
        if k[0] != 0.0 {
            return Ok(Mat::identity(4, 4));
        }
        let basis = |row: usize, col: usize| {
            let angle = std::f64::consts::FRAC_PI_2 * (row * col) as f64
                + if self.conjugate { 0.37 * row as f64 } else { 0.0 };
            c64::new(angle.cos(), angle.sin()) * 0.5
        };
        Ok(Mat::from_fn(4, 4, |row, col| {
            self.phases.iter().enumerate().map(|(mode, angle)| {
                basis(row, mode) * c64::new(angle.cos(), angle.sin()) * basis(col, mode).conj()
            }).sum()
        }))
    }

    fn cartesian_k(&self, fractional: [f64; 3]) -> [f64; 3] {
        fractional
    }

    fn reciprocal(&self) -> [[f64; 3]; 3] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    fn occupied_bands(&self) -> usize {
        4
    }
}

#[test]
fn wilson_spectrum_preserves_close_circular_phases_under_occupied_gauge_rotation() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let circular_distance = |a: f64, b: f64| {
        let delta = a - b;
        (delta - delta.round()).abs()
    };
    let mut max_centre_error = 0.0_f64;
    let mut max_phase_error = 0.0_f64;
    for angles in [
        [1e-6, -2e-6, PI - 3e-6, -PI + 4e-6],
        [1e-4, -2e-4, PI - 3e-4, -PI + 4e-4],
        [FRAC_PI_2 - 2.0e-10, FRAC_PI_2 + 1.5e-10,
         -FRAC_PI_2 - 2.0e-10, -FRAC_PI_2 + 1.5e-10],
        [0.0, 0.0, PI, PI],
    ] {
        let exact = angles.map(|a| (-a / TAU).rem_euclid(1.0));
        let phase = -angles.into_iter().sum::<f64>() / TAU;
        for (phases, conjugate) in [(angles, false), ([angles[2], angles[0], angles[3], angles[1]], true)] {
            let wilson = PrescribedWilsonLoop { phases, conjugate };
            let rotated = GaugeTwisted { inner: &wilson };
            let plain_report = wannier_charge_centres(&wilson, 0, 1, 0.13, 8, 5).unwrap();
            let rotated_report = wannier_charge_centres(&rotated, 0, 1, 0.13, 8, 5).unwrap();
            for result in [plain_report, rotated_report] {
                assert_eq!(result.chern_winding, 0);
                assert_eq!((result.loop_axis, result.flow_axis, result.offset), (0, 1, 0.13));
                assert_eq!((result.loop_divisions, result.flow_divisions, result.bands), (8, 5, 4));
                assert_eq!(result.centres.len(), 5);
                assert!(result.warnings.is_empty());
                assert!(result.spread(0).is_some_and(|width| (0.0..=1.0).contains(&width)));
                assert!(result.worst_unitarity_defect < 1.0e-13);
                for (found, &det_phase) in result.centres.iter().zip(&result.total_phase) {
                    assert_eq!(found.len(), 4);
                    assert!(found.iter().all(|&centre| (0.0..1.0).contains(&centre)));
                    let mut best = f64::INFINITY;
                    // Search all circular matchings, including identical roots.
                    for a in 0..4 {
                        for b in (0..4).filter(|&b| b != a) {
                            for c in (0..4).filter(|&c| c != a && c != b) {
                                let d = 6 - a - b - c;
                                let maximum = [a, b, c, d].into_iter().zip(exact)
                                    .map(|(i, target)| circular_distance(found[i], target))
                                    .fold(0.0, f64::max);
                                best = best.min(maximum);
                            }
                        }
                    }
                    max_centre_error = max_centre_error.max(best);
                    max_phase_error = max_phase_error.max(circular_distance(det_phase, phase));
                    max_phase_error = max_phase_error.max(circular_distance(
                        found.iter().sum(), det_phase,
                    ));
                }
            }
        }
    }
    println!("circular centre error {max_centre_error:.3e}, loop phase error {max_phase_error:.3e}");
    assert!(max_centre_error < 2.0e-14);
    assert!(max_phase_error < 8.0e-14);
}
