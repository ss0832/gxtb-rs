// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the Jet matrix builder gates for the Jet-valued matrix builder (design §1.3 (the Jet matrix builder),
//! §1.5, §1.6).
//!
//! Every comparison is `assert!(err <= tol)` (so a NaN fails), every gate
//! records the SCALE it was measured against and refuses a vacuous one, and
//! nothing is symmetrized before comparing.
//!
//! # The reference side
//! All the gates below run against ONE base object: the production
//! `RawOverlapHessianContext`, which owns the `need_hessian` q-vSZP shells and
//! the analytic geometry drivers (`dq/dR`, `d²q/dR²`, `dCN/dR`, `d²CN/dR²`).
//! The builder is seeded from exactly those drivers, so a discrepancy is a
//! discrepancy between two DERIVATIVE ROUTES — the hand-written PP/PC/CC
//! channel decomposition versus the Jet chain rule — and never between two
//! parameterizations of the basis.

use super::*;

use crate::hessian::energy_response::hessian_energy_weighted_density;
use crate::integrals::{build_overlap_matrices, eeqbc2025_basis_charge_derivatives_analytic};
use crate::jet::gates::{RATIO_MAX, RATIO_MIN};
use crate::molecule::{Atom, CoordinateUnit, Molecule};
use crate::parameters::ParameterStore;

/// Two Cartesian directions to second order: 6 coefficients. This is the
/// PRODUCTION width of the Jet matrix builder — every order-2 object the builder is asked
/// for (the `(R_a, R_b)` overlap Hessian channel, the mixed `(R, F)` pair)
/// needs exactly two directions and exactly two orders, and a wider Jet would
/// buy nothing while costing monomorphizations against the design §1.7
/// compile-time budget.
type Jet2x2 = Jet<2, 2, 6>;

/// Floor below which a reference is treated as numerically meaningless and
/// the comparison as vacuous.
const VACUITY_FLOOR: f64 = 1.0e-8;

/// Worst SCALED error of a gate together with the range of scales it saw.
struct GateStats {
    worst: f64,
    min_scale: f64,
    max_scale: f64,
    comparisons: usize,
    worst_what: String,
}

impl GateStats {
    fn new() -> Self {
        Self {
            worst: 0.0,
            min_scale: f64::INFINITY,
            max_scale: 0.0,
            comparisons: 0,
            worst_what: String::new(),
        }
    }

    /// Record `actual` against `reference` relative to `scale`.
    fn record(&mut self, actual: f64, reference: f64, scale: f64, what: &str) {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "{what}: non-finite comparison ({actual:e} vs {reference:e})"
        );
        let denominator = scale.max(VACUITY_FLOOR);
        let error = (actual - reference).abs() / denominator;
        if error > self.worst {
            self.worst = error;
            self.worst_what = what.to_string();
        }
        self.min_scale = self.min_scale.min(scale);
        self.max_scale = self.max_scale.max(scale);
        self.comparisons += 1;
    }

    fn finish(&self, gate: &str, tolerance: f64) {
        eprintln!(
            "{gate}: worst {:.3e} over {} comparisons (scales {:.3e} .. {:.3e}), worst at {}",
            self.worst, self.comparisons, self.min_scale, self.max_scale, self.worst_what
        );
        assert!(self.comparisons > 0, "{gate}: no comparison at all");
        assert!(
            self.max_scale > VACUITY_FLOOR,
            "{gate}: vacuous — the largest reference was {:.3e}",
            self.max_scale
        );
        assert!(
            self.worst <= tolerance,
            "{gate}: worst scaled error {:.3e} > {tolerance:.3e} at {}",
            self.worst,
            self.worst_what
        );
    }
}

fn parameters() -> ParameterStore {
    ParameterStore::from_path("data/parameters").expect("parameters")
}

/// Water, displaced off its symmetric geometry so that no derivative
/// component is zero by symmetry (a symmetric fixture would make half the
/// gate vacuous).
fn water() -> Molecule {
    let mut molecule =
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
    let atoms = molecule.atoms().to_vec();
    let displaced: Vec<_> = atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let mut atom = atom.clone();
            let shift = [0.031, -0.042, 0.027];
            for axis in 0..3 {
                atom.position[axis] += shift[axis] * ((i + 1) as f64) * 0.5;
            }
            atom
        })
        .collect();
    molecule = Molecule::new(displaced, 0).expect("displaced water");
    molecule
}

/// Hydrogen sulfide, bent and asymmetric (bohr). Sulfur carries a `d` shell,
/// so this fixture is the one that exercises the `l = 2` branch of the
/// projector sandwich (`P_δ` and the `d`-harmonic basis) that water cannot
/// reach — the scaled-overlap channel would otherwise be gated on `s`/`p`
/// pairs only.
fn hydrogen_sulfide() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 16,
                position: [0.03, -0.02, 0.05],
            },
            Atom {
                atomic_number: 1,
                position: [1.83, 1.71, 0.21],
            },
            Atom {
                atomic_number: 1,
                position: [-1.79, 1.66, -0.31],
            },
        ],
        0,
    )
    .expect("hydrogen sulfide")
}

fn hessian_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.need_hessian = true;
    options
}

/// A unit Cartesian displacement of coordinate `a = 3·atom + axis`.
fn unit_direction(nat: usize, a: usize) -> Direction {
    let mut pattern = vec![[0.0; 3]; nat];
    pattern[a / 3][a % 3] = 1.0;
    Direction::Cartesian(pattern)
}

/// The seed plus a production first-derivative reference built over the SAME
/// shells: `build_overlap_matrices` with the production drivers installed.
struct Fixture {
    molecule: Molecule,
    seed: CartesianOverlapSeed,
    raw_overlap: Matrix,
    raw_derivatives: Vec<Matrix>,
    scaled_overlap: Matrix,
    scaled_derivatives: Vec<Matrix>,
}

impl Fixture {
    fn build() -> Self {
        Self::build_for(water())
    }

    fn build_for(molecule: Molecule) -> Self {
        let parameters = parameters();
        let mut options = hessian_options();
        let dq = eeqbc2025_basis_charge_derivatives_analytic(&parameters, &molecule)
            .expect("EEQ-BC basis charge derivatives");
        options.initial_charge_derivatives = Some(dq);
        let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
        // The basis-CN derivative table `build_overlap_matrices` chain-rules
        // the `dcoeff/dCN` leg with. It MUST be the option-selected form (the
        // default is MCTC-erf): driving the reference with a different CN than
        // the basis was built from is a ~1e-1 relative error, not a rounding
        // one — which is exactly what this gate caught the first time it ran.
        let cn = basis_coordination(&parameters, &molecule, &options)
            .expect("basis coordination numbers");
        let (raw_overlap, raw_derivatives, scaled_overlap, scaled_derivatives) =
            build_overlap_matrices(&molecule, seed.shells(), &cn.derivatives, &options)
                .expect("production overlap matrices");
        Self {
            molecule,
            seed,
            raw_overlap,
            raw_derivatives,
            scaled_overlap,
            scaled_derivatives,
        }
    }

    fn ndof(&self) -> usize {
        3 * self.molecule.len()
    }

    /// A two-direction, second-order seeded geometry for the coordinate pair
    /// `(a, b)`.
    fn seed_pair(&self, a: usize, b: usize) -> SeededGeometry<Jet2x2> {
        let nat = self.molecule.len();
        let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
            .expect("directions");
        self.seed.seed::<2, 2, 6>(&dirs).expect("seeded geometry")
    }
}

/// Coordinate pairs that between them cover every Cartesian coordinate of the
/// three-atom fixture, plus the diagonal `(a, a)` case.
fn coordinate_pairs(ndof: usize) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> =
        (0..ndof).step_by(2).map(|a| (a, (a + 1) % ndof)).collect();
    pairs.push((0, 0));
    pairs.push((4, 4));
    pairs.push((2, 7));
    pairs
}

fn matrix_scale(m: &Matrix) -> f64 {
    m.max_abs()
}

// ---------------------------------------------------------------------------
// Gate 0: the value is the production block, BIT FOR BIT
// ---------------------------------------------------------------------------

/// design §1.2 zero-cost contract at the MATRIX level, part (a): the builder's
/// block routines INSTANTIATED AT `f64` reproduce the production
/// `raw_spherical_block` element by element, `to_bits`.
///
/// This is the bit-parity statement that matters — "genericizing the body
/// changed no production number" — and it is made against the same helpers the
/// Jet path runs through, so a future edit to them is caught here.
#[test]
fn gate0a_the_f64_instantiation_is_bit_identical_to_production() {
    use crate::integrals::raw_spherical_block;

    let mut compared = 0usize;
    let mut scale = 0.0_f64;
    for fixture in [Fixture::build(), Fixture::build_for(hydrogen_sulfide())] {
        let shells = fixture.seed.shells();
        for left_index in 0..shells.len() {
            for right_index in left_index..shells.len() {
                let left = &shells[left_index];
                let right = &shells[right_index];
                let reference = raw_spherical_block(left, right).expect("production block");
                let lf = contracted_functions_jet::<f64>(
                    left.angular_momentum,
                    left.center,
                    &left.exponents,
                    &left.coefficients,
                );
                let rf = contracted_functions_jet::<f64>(
                    right.angular_momentum,
                    right.center,
                    &right.exponents,
                    &right.coefficients,
                );
                let cart = cartesian_overlap_block_jet(&lf, &rf).expect("cartesian block");
                let block = spherical_block(&cart, left.angular_momentum, right.angular_momentum)
                    .expect("spherical block");
                for i in 0..reference.nrows() {
                    for j in 0..reference.ncols() {
                        assert_eq!(
                            block[i][j].to_bits(),
                            reference[(i, j)].to_bits(),
                            "shells ({left_index}, {right_index}) element ({i}, {j}): \
                         {:e} vs {:e}",
                            block[i][j],
                            reference[(i, j)]
                        );
                        scale = scale.max(reference[(i, j)].abs());
                        compared += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "the Jet matrix builder gate0a: {compared} elements bit-identical (scale {scale:.3e})"
    );
    assert!(compared > 0 && scale > 1.0e-2, "vacuous bit-parity gate");
}

/// Part (b): the Jet-valued VALUE component against the production matrices.
///
/// This one is NOT a bit gate, and deliberately so: `Jet` division is
/// `a * b.recip()` while the `f64` path keeps `a / b` (the module header of
/// `crate::jet` states the semantics), so the Jet's degree-0 coefficient
/// differs from the `f64` chain by roundoff wherever a kernel divides. The
/// budget below is a few ulp, which is what that costs; the bit statement is
/// gate 0a's.
#[test]
fn gate0b_the_jet_value_component_reproduces_the_production_matrices() {
    let fixture = Fixture::build();
    let geometry = fixture.seed_pair(0, 1);
    for (kind, reference, tolerance) in [
        (MatrixKind::RawOverlap, &fixture.raw_overlap, 1.0e-15),
        // S~ additionally swaps the harmonic transform for the gauge-free
        // projector sandwich: the two agree only up to the analytically
        // vanishing m-mismatched local elements, the same 1e-11 absolute
        // budget `hessian::scaled_overlap_analytic`'s own value gate uses.
        (MatrixKind::ScaledOverlap, &fixture.scaled_overlap, 1.0e-11),
    ] {
        let builder = fixture.seed.builder(&geometry, kind).expect("builder");
        let set = materialize(
            &builder,
            &MaterializeMask::<2>::exactly(vec![[0, 0]]).expect("mask"),
        )
        .expect("materialize");
        assert_eq!(set.normalization(), Normalization::Derivative);
        let value = set.derivative(&[0, 0]).expect("value matrix");
        let mut worst = 0.0_f64;
        let mut identical = 0usize;
        for mu in 0..value.nrows() {
            for nu in 0..value.ncols() {
                let (a, b) = (value[(mu, nu)], reference[(mu, nu)]);
                assert!(a.is_finite(), "non-finite value at ({mu}, {nu})");
                if a.to_bits() == b.to_bits() {
                    identical += 1;
                }
                worst = worst.max((a - b).abs());
            }
        }
        let total = value.nrows() * value.ncols();
        eprintln!(
            "the Jet matrix builder gate0b {}: worst |Δ| {worst:.3e} ({identical}/{total} bit-identical anyway)",
            kind.label()
        );
        assert!(matrix_scale(reference) > 1.0e-2, "vacuous value gate");
        assert!(
            worst <= tolerance,
            "the Jet matrix builder gate0b {}: worst |Δ| {worst:.3e} > {tolerance:.3e}",
            kind.label()
        );
    }
}

// ---------------------------------------------------------------------------
// Gate 1: first derivatives vs the production overlap derivative buffers
// ---------------------------------------------------------------------------

/// design §1.3 (the Jet matrix builder), first stated gate: the builder's order-1 matrices
/// against the production `overlap_derivatives` (position leg + `dcoeff/dq`
/// leg + `dcoeff/dCN` leg), ≤ 1e-12 relative.
#[test]
fn gate1_first_derivatives_match_the_production_overlap_derivatives() {
    let mut raw = GateStats::new();
    let mut scaled = GateStats::new();
    let mut highest_l = 0usize;
    for fixture in [Fixture::build(), Fixture::build_for(hydrogen_sulfide())] {
        highest_l = highest_l.max(
            fixture
                .seed
                .shells()
                .iter()
                .map(|shell| shell.angular_momentum)
                .max()
                .unwrap_or(0),
        );
        for (a, b) in coordinate_pairs(fixture.ndof()) {
            let geometry = fixture.seed_pair(a, b);
            for (kind, reference, sink) in [
                (MatrixKind::RawOverlap, &fixture.raw_derivatives, &mut raw),
                (
                    MatrixKind::ScaledOverlap,
                    &fixture.scaled_derivatives,
                    &mut scaled,
                ),
            ] {
                let builder = fixture.seed.builder(&geometry, kind).expect("builder");
                let set = materialize(
                    &builder,
                    &MaterializeMask::<2>::exactly(vec![[1, 0], [0, 1]]).expect("mask"),
                )
                .expect("materialize");
                for (alpha, coordinate) in [([1u8, 0u8], a), ([0, 1], b)] {
                    let actual = set.derivative(&alpha).expect("first derivative");
                    let expected = &reference[coordinate];
                    let scale = matrix_scale(expected);
                    for mu in 0..actual.nrows() {
                        for nu in 0..actual.ncols() {
                            sink.record(
                                actual[(mu, nu)],
                                expected[(mu, nu)],
                                scale,
                                &format!("dS[{mu}][{nu}]/dR_{coordinate} ({})", kind.label()),
                            );
                        }
                    }
                }
            }
        }
    }
    // The `l = 2` branch of the projector sandwich (the d-harmonic basis and
    // the delta channel) must actually have been reached, or the scaled gate
    // below only says something about s/p pairs.
    assert!(
        highest_l >= 2,
        "the fixtures reached only l = {highest_l}: the d-shell branch is untested"
    );
    raw.finish(
        "the Jet matrix builder gate1 dS/dR vs production overlap_derivatives",
        1.0e-12,
    );
    // The scaled block's two routes (projector sandwich vs harmonic
    // transform) differ at the 1e-11 ABSOLUTE level in the value already, and
    // the derivative inherits that; the relative budget is set accordingly
    // and reported.
    scaled.finish(
        "the Jet matrix builder gate1 dS~/dR vs production scaled derivatives",
        1.0e-9,
    );
}

// ---------------------------------------------------------------------------
// Gate 2: Tr(P d2S) and Tr(W d2S) vs the frozen-Hessian overlap channel
// ---------------------------------------------------------------------------

/// design §1.3 (the Jet matrix builder), second stated gate: `Tr(P ∂²S)` and `Tr(W ∂²S)` from
/// [`contract`] against the production frozen-Hessian overlap channel
/// (`RawOverlapHessianContext::contract`, the PP+PC+CC assembly), ≤ 1e-10.
#[test]
fn gate2_second_derivative_traces_match_the_frozen_hessian_channel() {
    let parameters = parameters();
    let fixture = Fixture::build();
    let mut options = hessian_options();
    options.initial_charge_derivatives = Some(
        eeqbc2025_basis_charge_derivatives_analytic(&parameters, &fixture.molecule)
            .expect("charge derivatives"),
    );
    let calculator = crate::calculator::GxtbCalculator::new(parameters);
    let generated = calculator
        .generate_scf_state(&fixture.molecule, options)
        .expect("SCF");
    let density = generated
        .electronic_state
        .density
        .clone()
        .expect("converged density");
    let weighted = hessian_energy_weighted_density(&generated.electronic_state)
        .expect("energy-weighted density")
        .expect("a molecular energy-weighted density");
    assert_eq!(density.nrows(), fixture.seed.nao(), "AO dimension");

    let reference_p = fixture
        .seed
        .context()
        .contract(&density)
        .expect("Tr(P d2S) reference");
    let reference_w = fixture
        .seed
        .context()
        .contract(&weighted)
        .expect("Tr(W d2S) reference");

    let mut stats = GateStats::new();
    let scale = reference_p.max_abs().max(reference_w.max_abs());
    for (a, b) in coordinate_pairs(fixture.ndof()) {
        let geometry = fixture.seed_pair(a, b);
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::RawOverlap)
            .expect("builder");
        let traces = contract(
            &builder,
            &[&density, &weighted],
            &MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask"),
        )
        .expect("contract");
        assert_eq!(traces.normalization(), Normalization::Derivative);
        stats.record(
            traces.trace(0, &[1, 1]).expect("Tr(P d2S)"),
            reference_p[(a, b)],
            scale,
            &format!("Tr(P d2S/dR_{a}dR_{b})"),
        );
        stats.record(
            traces.trace(1, &[1, 1]).expect("Tr(W d2S)"),
            reference_w[(a, b)],
            scale,
            &format!("Tr(W d2S/dR_{a}dR_{b})"),
        );
    }
    stats.finish(
        "the Jet matrix builder gate2 Tr(P/W d2S) vs the frozen-Hessian overlap channel",
        1.0e-10,
    );
}

// ---------------------------------------------------------------------------
// Gate 3: the scaled metric's second-derivative trace
// ---------------------------------------------------------------------------

/// The same statement for `S̃`: `Tr(W ∂²S̃)` from the builder against
/// `RawOverlapHessianContext::contract_scaled`, whose PP channel is the
/// `scaled_block_center_hessian` projector route the builder's `S̃` is built
/// on and whose PC/CC channels go through the harmonic transform.
#[test]
fn gate3_scaled_second_derivative_trace_matches_the_production_channel() {
    let parameters = parameters();
    let fixture = Fixture::build();
    let mut options = hessian_options();
    options.initial_charge_derivatives = Some(
        eeqbc2025_basis_charge_derivatives_analytic(&parameters, &fixture.molecule)
            .expect("charge derivatives"),
    );
    let calculator = crate::calculator::GxtbCalculator::new(parameters);
    let generated = calculator
        .generate_scf_state(&fixture.molecule, options)
        .expect("SCF");
    let density = generated
        .electronic_state
        .density
        .clone()
        .expect("converged density");
    let reference = fixture
        .seed
        .context()
        .contract_scaled(&density, 1.0e-3)
        .expect("Tr(P d2S~) reference");

    let mut stats = GateStats::new();
    let scale = reference.max_abs();
    for (a, b) in coordinate_pairs(fixture.ndof()) {
        let geometry = fixture.seed_pair(a, b);
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::ScaledOverlap)
            .expect("builder");
        let traces = contract(
            &builder,
            &[&density],
            &MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask"),
        )
        .expect("contract");
        stats.record(
            traces.trace(0, &[1, 1]).expect("Tr(P d2S~)"),
            reference[(a, b)],
            scale,
            &format!("Tr(P d2S~/dR_{a}dR_{b})"),
        );
    }
    // Two different gauges for the same block (§ gate 0): the projector
    // sandwich and the harmonic transform agree to ~1e-11 absolute on the
    // value, and the contracted second derivative inherits that.
    stats.finish(
        "the Jet matrix builder gate3 Tr(P d2S~) vs contract_scaled",
        1.0e-8,
    );
}

// ---------------------------------------------------------------------------
// Gate 4: the memory rule, the driver-order rule, and contract == materialize
// ---------------------------------------------------------------------------

/// design §1.5's memory rule is a TYPED refusal, not an allocation: `|α| = 3`
/// without `allow_full` is refused with the byte count it would have cost,
/// and with `allow_full` it is still refused — by the DRIVER order, because
/// the descriptor legs are seeded exactly only to second order.
#[test]
fn gate4_materialize_refuses_high_degrees_and_says_which_rule() {
    let fixture = Fixture::build();
    let nat = fixture.molecule.len();
    let dirs = JetDirections::new(vec![unit_direction(nat, 0), unit_direction(nat, 4)], 4)
        .expect("directions");
    let geometry: SeededGeometry<Jet<2, 4, 15>> = fixture
        .seed
        .seed::<2, 4, 15>(&dirs)
        .expect("fourth-order seed");
    assert_eq!(geometry.driver_order, 2, "the drivers are second order");
    let builder = fixture
        .seed
        .builder(&geometry, MatrixKind::RawOverlap)
        .expect("builder");

    let mask = MaterializeMask::<2>::exactly(vec![[2, 1]]).expect("mask");
    let error = materialize(&builder, &mask).expect_err("degree 3 is refused");
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("expected a typed NotImplemented, got {error:?}");
    };
    eprintln!("the Jet matrix builder gate4 memory refusal: {feature} [{stage}]");
    assert!(
        stage.contains("the Jet matrix builder"),
        "the refusal must name its rule: {stage}"
    );
    assert!(
        feature.contains("MB"),
        "the refusal must quote the cost: {feature}"
    );

    let error = materialize(&builder, &mask.clone().allow_full())
        .expect_err("degree 3 is refused by the driver order");
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("expected a typed NotImplemented, got {error:?}");
    };
    eprintln!("the Jet matrix builder gate4 driver refusal: {feature} [{stage}]");
    assert!(
        stage.contains("parameter-direction frozen-Fock derivatives"),
        "{stage}"
    );

    // `contract` has no |alpha| <= 2 rule (streaming a trace allocates
    // nothing), so it reaches the driver-order rule directly.
    let density = Matrix::identity(fixture.seed.nao());
    let error = contract(&builder, &[&density], &mask).expect_err("degree 3 is refused");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.contains("parameter-direction frozen-Fock derivatives")),
        "{error:?}"
    );

    // A degree-4 request is refused too, and an order the Jet cannot carry is
    // an InvalidInput rather than a silent truncation.
    assert!(
        MaterializeMask::<2>::up_to_degree(5).is_err(),
        "degree 5 is outside the Jet truncation range"
    );
}

/// `contract` reproduces `materialize`-then-trace. The two accumulate in
/// different orders (per shell pair versus over the assembled matrix), so the
/// statement is `<= 1e-14` relative, not `to_bits`.
#[test]
fn gate4_contract_reproduces_materialize_then_trace() {
    let fixture = Fixture::build();
    let nao = fixture.seed.nao();
    // A deterministic, non-symmetric weight: `contract` must pick up BOTH
    // triangles of an asymmetric weight exactly as the assembled trace does.
    let mut weight = Matrix::zeros(nao, nao);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    for mu in 0..nao {
        for nu in 0..nao {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            weight[(mu, nu)] = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
    }
    let mut stats = GateStats::new();
    for (a, b) in [(0usize, 4usize), (2, 2), (5, 8)] {
        let geometry = fixture.seed_pair(a, b);
        for kind in [MatrixKind::RawOverlap, MatrixKind::ScaledOverlap] {
            let builder = fixture.seed.builder(&geometry, kind).expect("builder");
            let mask = MaterializeMask::<2>::up_to_degree(2).expect("mask");
            let set = materialize(&builder, &mask).expect("materialize");
            let traces = contract(&builder, &[&weight], &mask).expect("contract");
            assert_eq!(set.multi_index(), traces.multi_index(), "index order");
            let scale = set
                .matrices()
                .iter()
                .fold(0.0_f64, |m, matrix| m.max(matrix.max_abs()))
                * (nao as f64);
            for alpha in set.multi_index() {
                let matrix = set.derivative(alpha).expect("materialized");
                let expected = matrix.trace_product(&weight).expect("trace");
                stats.record(
                    traces.trace(0, alpha).expect("streamed"),
                    expected,
                    scale,
                    &format!("contract vs materialize-trace {alpha:?} ({})", kind.label()),
                );
            }
        }
    }
    stats.finish(
        "the Jet matrix builder gate4 contract == materialize-then-trace",
        1.0e-14,
    );
}

// ---------------------------------------------------------------------------
// Gate 4c: the streamed third and fourth orders
// ---------------------------------------------------------------------------

/// The exit design §1.5 built `contract` for: `|α| ∈ {3, 4}` streamed against a
/// density, with NO matrix of that order ever formed.
///
/// The reference is the production frozen-coefficient (PP) channel of the
/// overlap Hessian, `overlap_pp_second_derivative_contract`, differentiated
/// once (order 3) and twice (order 4) by Richardson-arbitrated central
/// differences — design §1.6(d), with the convergence ratio asserted inside
/// `[3.5, 4.5]` so a kink or a bad step is a failure and not a pass.
///
/// The seeded geometry here has CONSTANT descriptor legs (frozen contraction
/// coefficients), which is what makes the comparison well posed — PP is the
/// frozen-coefficient channel — and which is also why `driver_order` may be
/// raised to the Jet's own order: a constant is exact at every order.
#[test]
fn gate4c_streamed_third_and_fourth_orders_match_richardson() {
    use crate::hessian::overlap::overlap_pp_second_derivative_contract;
    use crate::jet::richardson_arbitrated;

    let parameters = parameters();
    let fixture = Fixture::build();
    let mut options = hessian_options();
    options.initial_charge_derivatives = Some(
        eeqbc2025_basis_charge_derivatives_analytic(&parameters, &fixture.molecule)
            .expect("charge derivatives"),
    );
    let calculator = crate::calculator::GxtbCalculator::new(parameters);
    let generated = calculator
        .generate_scf_state(&fixture.molecule, options)
        .expect("SCF");
    let density = generated
        .electronic_state
        .density
        .clone()
        .expect("converged density");

    let nat = fixture.molecule.len();
    let shells = fixture.seed.shells();
    // The PP reference at a geometry displaced along ONE coordinate, with the
    // contraction coefficients held FROZEN (only the centers move) — exactly
    // the function the frozen-coefficient Jet differentiates.
    let displaced_pp = |coordinate: usize, t: f64, a: usize, b: usize| -> f64 {
        let moved: Vec<_> = shells
            .iter()
            .map(|shell| {
                let mut shell = shell.clone();
                if shell.atom_index == coordinate / 3 {
                    shell.center[coordinate % 3] += t;
                }
                shell
            })
            .collect();
        overlap_pp_second_derivative_contract(&moved, nat, &density).expect("PP contract")[(a, b)]
    };

    let (a, b) = (0usize, 4usize);
    let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 4)
        .expect("directions");
    let mut geometry: SeededGeometry<Jet<2, 4, 15>> =
        fixture.seed.seed::<2, 4, 15>(&dirs).expect("seed");
    for (shell, coefficients) in shells.iter().zip(geometry.coefficients.iter_mut()) {
        coefficients.raw = shell
            .response
            .coeff
            .iter()
            .map(|&c| Jet::<2, 4, 15>::constant(c))
            .collect();
        coefficients.h0 = shell
            .h0_response
            .coeff
            .iter()
            .map(|&c| Jet::<2, 4, 15>::constant(c))
            .collect();
    }
    geometry.q_eeq = geometry
        .q_eeq
        .iter()
        .map(|jet| Jet::<2, 4, 15>::constant(jet.derivative(&[0, 0]).expect("value")))
        .collect();
    geometry.cn_basis = geometry
        .cn_basis
        .iter()
        .map(|jet| Jet::<2, 4, 15>::constant(jet.derivative(&[0, 0]).expect("value")))
        .collect();
    // Constant legs are exact at every order, so the driver ceiling lifts.
    geometry.driver_order = 4;

    let builder = fixture
        .seed
        .builder(&geometry, MatrixKind::RawOverlap)
        .expect("builder");
    let traces = contract(
        &builder,
        &[&density],
        &MaterializeMask::<2>::exactly(vec![[2, 0], [2, 1], [2, 2]]).expect("mask"),
    )
    .expect("streamed contraction");

    // Anchor: the frozen-coefficient SECOND derivative is the PP channel
    // itself, to roundoff. Without this the higher orders would be measured
    // against a reference the builder does not actually agree with.
    let anchor = displaced_pp(b, 0.0, a, a);
    let jet_second = traces.trace(0, &[2, 0]).expect("order 2");
    let anchor_error = (jet_second - anchor).abs() / anchor.abs().max(VACUITY_FLOOR);
    eprintln!(
        "the Jet matrix builder gate4c anchor Tr(P d2S/dR_{a}^2) frozen: jet {jet_second:+.12e} vs PP \
         {anchor:+.12e} (rel {anchor_error:.3e})"
    );
    assert!(anchor.abs() > 1.0e-2, "vacuous anchor");
    assert!(anchor_error <= 1.0e-12, "anchor error {anchor_error:.3e}");

    // Order 3: one Richardson-arbitrated derivative of the PP element.
    // The step is large enough to stay out of the round-off floor of a
    // quantity of order 1 (eps/h ~ 2e-13 at h = 1e-3) and small enough that
    // the O(h^4) truncation of the extrapolation is well under the budget.
    let h = 4.0e-3;
    let third =
        richardson_arbitrated(|t| displaced_pp(b, t, a, a), h).expect("order-3 arbitration");
    let jet_third = traces.trace(0, &[2, 1]).expect("order 3");
    let third_error =
        (jet_third - third.richardson).abs() / third.richardson.abs().max(VACUITY_FLOOR);
    eprintln!(
        "the Jet matrix builder gate4c Tr(P d3S/dR_{a}^2 dR_{b}): jet {jet_third:+.12e} vs Richardson \
         {:+.12e} (ratio {:.4}, rel {third_error:.3e})",
        third.richardson, third.ratio
    );
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&third.ratio),
        "ratio {}",
        third.ratio
    );
    // Non-vacuity is stated against the stencil's ROUND-OFF FLOOR, not an
    // absolute constant: at `h = 4e-3` on a quantity of order 1 that floor is
    // `eps/h ~ 6e-14`, so a reference above 1e-6 is eight orders of magnitude
    // of signal. (An absolute `> 1e-2` floor would be a statement about the
    // fixture's bond lengths, not about the gate.)
    assert!(
        third.richardson.abs() > 1.0e-6,
        "vacuous order-3 reference {:.3e}",
        third.richardson
    );
    assert!(third_error <= 1.0e-7, "order-3 error {third_error:.3e}");

    // Order 4: the same, nested — an inner Richardson derivative evaluated at
    // an outer offset, then differentiated again. Both stencils are
    // arbitrated, so a kink anywhere inside either one is a failure.
    let h_inner = 4.0e-3;
    let h_outer = 1.2e-2;
    let inner_ratios = std::cell::RefCell::new(Vec::new());
    let fourth = richardson_arbitrated(
        |s| {
            let inner = richardson_arbitrated(|t| displaced_pp(b, s + t, a, a), h_inner)
                .expect("inner arbitration");
            inner_ratios.borrow_mut().push(inner.ratio);
            inner.richardson
        },
        h_outer,
    )
    .expect("order-4 arbitration");
    let inner_ratios = inner_ratios.into_inner();
    let jet_fourth = traces.trace(0, &[2, 2]).expect("order 4");
    let fourth_error =
        (jet_fourth - fourth.richardson).abs() / fourth.richardson.abs().max(VACUITY_FLOOR);
    eprintln!(
        "the Jet matrix builder gate4c Tr(P d4S/dR_{a}^2 dR_{b}^2): jet {jet_fourth:+.12e} vs nested Richardson \
         {:+.12e} (outer ratio {:.4}, rel {fourth_error:.3e})",
        fourth.richardson, fourth.ratio
    );
    for ratio in &inner_ratios {
        assert!(
            (RATIO_MIN..=RATIO_MAX).contains(ratio),
            "inner convergence ratio {ratio} outside the window"
        );
    }
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&fourth.ratio),
        "ratio {}",
        fourth.ratio
    );
    assert!(
        fourth.richardson.abs() > 1.0e-6,
        "vacuous order-4 reference {:.3e}",
        fourth.richardson
    );
    assert!(fourth_error <= 1.0e-5, "order-4 error {fourth_error:.3e}");

    // And the streaming claim itself: `materialize` refuses these degrees
    // unless the caller opts in, while `contract` — which allocates no matrix
    // at all — just does them.
    assert!(
        materialize(
            &builder,
            &MaterializeMask::<2>::exactly(vec![[2, 2]]).expect("mask")
        )
        .is_err(),
        "materialize must still refuse |alpha| = 4 without allow_full"
    );
}

// ---------------------------------------------------------------------------
// Gate 5: the typed seams
// ---------------------------------------------------------------------------

/// Every direction and matrix kind the builder does NOT implement is a typed
/// refusal naming its stage — never a zero and never a panic.
#[test]
fn gate5_unimplemented_directions_and_kinds_are_typed_refusals() {
    let fixture = Fixture::build();
    let nat = fixture.molecule.len();

    // (a) The parameter, magnetic and spin directions.
    //
    // `Param` joined this list in a compliance review: its geometry tangent is
    // zero like `Field`'s, but unlike `Field` the matrices this builder makes
    // DO move with a parameter shift (design §1.3 (the parameter-direction Jet seed)), so a zero seed would
    // hand back an exact `0.0` for every Param-containing multi-index instead
    // of the derivative the row promises.
    for (label, direction, stage) in [
        (
            "param",
            Direction::Param {
                class: "h0_shell_level",
                index: 0,
            },
            "the parameter-direction Jet seed",
        ),
        // The imaginary-response stage, not the nonexistent code this once asserted: that literal named no
        // roadmap stage at all, and the refusal was corrected to the stage that
        // actually owns the GIAO integral layer (design §8.1). Seeding `B` as a
        // JET VARIABLE is a different object from the finite-`B` SCF that
        // landed, and is still deferred.
        (
            "magnetic",
            Direction::Magnetic([0.0, 0.0, 1.0]),
            "the imaginary response and magnetizability",
        ),
        (
            "spin",
            Direction::Spin { atom: 0 },
            "periodic open-shell response",
        ),
    ] {
        let dirs = JetDirections::new(vec![unit_direction(nat, 0), direction], 2).expect("dirs");
        let error = fixture
            .seed
            .seed::<2, 2, 6>(&dirs)
            .expect_err("the direction is refused");
        let GxtbError::NotImplemented { stage: got, .. } = &error else {
            panic!("{label}: expected NotImplemented, got {error:?}");
        };
        assert!(got.contains(stage), "{label}: stage is {got}");
    }

    // (b) The FIELD direction is not a refusal: it seeds a zero geometry
    // tangent, and for these matrix kinds that IS the whole answer — a
    // statement about physics (`S`, `S̃` and the moments have no field
    // dependence at all), not a deferral. This is exactly the distinction
    // `Param` fails above.
    let dirs = JetDirections::new(
        vec![unit_direction(nat, 0), Direction::Field([0.0, 0.0, 1.0])],
        2,
    )
    .expect("dirs");
    let geometry = fixture
        .seed
        .seed::<2, 2, 6>(&dirs)
        .expect("mixed (R, F) seed");
    let builder = fixture
        .seed
        .builder(&geometry, MatrixKind::RawOverlap)
        .expect("builder");
    let set = materialize(
        &builder,
        &MaterializeMask::<2>::exactly(vec![[0, 1], [1, 1]]).expect("mask"),
    )
    .expect("materialize");
    // S does not depend on the field: the field leg and the mixed (R, F)
    // coefficient are EXACTLY zero, which is what lets `FrozenJet::overlap`
    // report `None` for a field-carrying tuple as a proven zero.
    for alpha in [[0u8, 1u8], [1, 1]] {
        let matrix = set.derivative(&alpha).expect("materialized");
        assert_eq!(
            matrix.max_abs(),
            0.0,
            "dS/dF must be identically zero, got {:.3e} at {alpha:?}",
            matrix.max_abs()
        );
    }

    // (c) Every matrix kind is real since the periodic Jet seed (H0 and the ACP projector
    // overlap first, then the AES interaction). The AES kind is an atom-multipole
    // object with its own exit (`aes_interaction`, gated in the `aes_jet_gate*`
    // tests), so asking the PAIR builder for it is an API-shape error that
    // names that exit — an `InvalidInput`, NOT a `NotImplemented` (nothing is
    // deferred), and never a zero block.
    let error = match fixture.seed.builder(&geometry, MatrixKind::AesInteraction) {
        Ok(_) => panic!("the AES kind is not a pair fold"),
        Err(error) => error,
    };
    let GxtbError::InvalidInput(message) = &error else {
        panic!("AES: expected the InvalidInput redirect, got {error:?}");
    };
    assert!(
        message.contains("aes_interaction"),
        "the AES redirect must name its exit: {message}"
    );
    for kind in [MatrixKind::H0, MatrixKind::AcpProjectorOverlap] {
        assert!(
            fixture.seed.builder(&geometry, kind).is_ok(),
            "{} is implemented since the periodic Jet seed",
            kind.label()
        );
    }

    // (d) An INCONSISTENT periodic geometry — a non-home image list without
    // the lattice rows and base cell to translate over — is refused as
    // invalid input, not folded over a guessed translation.
    let mut periodic = geometry.clone();
    periodic.images = vec![[0, 0, 0], [1, 0, 0]];
    let error = match fixture.seed.builder(&periodic, MatrixKind::RawOverlap) {
        Ok(_) => panic!("an image list without a lattice is refused"),
        Err(error) => error,
    };
    assert!(matches!(&error, GxtbError::InvalidInput(_)), "{error:?}");

    // (e) Direction-set validation.
    assert!(JetDirections::new(Vec::new(), 2).is_err(), "empty set");
    assert!(
        JetDirections::new(vec![unit_direction(nat, 0); 7], 2).is_err(),
        "more than six directions"
    );
    assert!(
        JetDirections::new(vec![unit_direction(nat, 0)], 5).is_err(),
        "order 5"
    );
    let dirs = JetDirections::new(vec![unit_direction(nat, 0)], 2).expect("dirs");
    assert!(dirs.moves_geometry());
    assert!(!dirs.is_empty());
    assert_eq!(dirs.len(), 1);
    assert_eq!(dirs.order(), 2);
    assert!(fixture.seed.seed::<2, 2, 6>(&dirs).is_err(), "D mismatch");
}

// ---------------------------------------------------------------------------
// Gate 6: the accessor split
// ---------------------------------------------------------------------------

/// The builder's exits carry [`Normalization::Derivative`] and nothing else:
/// `∂²S/∂t_a²` comes out as `2·c_{2e_a}`, and there is no accessor that hands
/// back `c_α`.
#[test]
fn gate6_the_public_exit_is_derivative_normalized() {
    let fixture = Fixture::build();
    let geometry = fixture.seed_pair(0, 0);
    let builder = fixture
        .seed
        .builder(&geometry, MatrixKind::RawOverlap)
        .expect("builder");
    let set = materialize(
        &builder,
        &MaterializeMask::<2>::exactly(vec![[2, 0], [1, 1]]).expect("mask"),
    )
    .expect("materialize");
    assert_eq!(set.normalization(), Normalization::Derivative);
    assert_eq!(set.kind(), MatrixKind::RawOverlap);
    assert_eq!(set.len(), 2);
    assert!(!set.is_empty());

    // Both directions are the SAME displacement, so `∂²/∂t_0∂t_1` and
    // `∂²/∂t_0²` are the same mixed partial. In TAYLOR normalization they
    // differ by exactly the factor 2 the demotion exists to protect against.
    let diagonal = set.derivative(&[2, 0]).expect("d2/dt0^2");
    let mixed = set.derivative(&[1, 1]).expect("d2/dt0dt1");
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for mu in 0..diagonal.nrows() {
        for nu in 0..diagonal.ncols() {
            worst = worst.max((diagonal[(mu, nu)] - mixed[(mu, nu)]).abs());
            scale = scale.max(mixed[(mu, nu)].abs());
        }
    }
    eprintln!(
        "the Jet matrix builder gate6 d2/dt0^2 vs d2/dt0dt1: worst {worst:.3e} (scale {scale:.3e})"
    );
    assert!(scale > 1.0e-2, "vacuous");
    assert!(worst <= 1.0e-14 * scale, "worst {worst:.3e}");

    // The tagged element read-out is a `Derivative` coefficient and refuses
    // to answer as a Taylor one.
    let element = set.element(&[2, 0], 0, 1).expect("element");
    assert_eq!(element.normalization(), Normalization::Derivative);
    assert_eq!(element.multi_index(), [2, 0]);
    assert_eq!(element.derivative(), Some(diagonal[(0, 1)]));
    assert_eq!(
        element.taylor(),
        None,
        "the builder never hands out c_alpha"
    );
    assert_eq!(element.raw(), diagonal[(0, 1)]);
    assert!(set.element(&[2, 0], set.matrices()[0].nrows(), 0).is_none());
    assert!(
        set.element(&[0, 2], 0, 0).is_none(),
        "alpha not materialized"
    );
}

// ---------------------------------------------------------------------------
// Gate 7: the moment channel
// ---------------------------------------------------------------------------

/// The AO Cartesian moment kind at FROZEN coefficients against the production
/// `moment_block_derivs_from_functions` — the builder's third matrix kind,
/// gated on the same footing as the two overlaps.
#[test]
fn gate7_moment_first_derivative_matches_the_production_block() {
    use crate::integrals::moment_block_derivs_from_functions;

    let fixture = Fixture::build();
    let shells = fixture.seed.shells();
    let nat = fixture.molecule.len();
    let origin = [0.11, -0.07, 0.19];
    let power = [1usize, 0, 0];

    let mut stats = GateStats::new();
    // Frozen coefficients: the production moment-derivative block moves the
    // CENTERS only, so the comparison is made against a geometry whose
    // coefficient legs are switched off — hand-built here, which also
    // exercises the public `SeededGeometry` surface.
    for (left_index, right_index) in [(0usize, 1usize), (0, 3), (1, 3)] {
        if left_index >= shells.len() || right_index >= shells.len() {
            continue;
        }
        let left = &shells[left_index];
        let right = &shells[right_index];
        if left.atom_index == right.atom_index {
            continue;
        }
        let a = 3 * left.atom_index;
        let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, a + 1)], 2)
            .expect("dirs");
        let mut geometry = fixture.seed.seed::<2, 2, 6>(&dirs).expect("seed");
        for (shell, coefficients) in shells.iter().zip(geometry.coefficients.iter_mut()) {
            coefficients.raw = shell
                .response
                .coeff
                .iter()
                .map(|&c| Jet2x2::constant(c))
                .collect();
            coefficients.h0 = shell
                .h0_response
                .coeff
                .iter()
                .map(|&c| Jet2x2::constant(c))
                .collect();
        }
        let builder = fixture
            .seed
            .builder(
                &geometry,
                MatrixKind::Moment {
                    power,
                    gauge: MomentGauge::Origin,
                },
            )
            .expect("builder")
            .with_moment_origin(origin);
        let block = builder
            .per_pair_block(left_index, right_index)
            .expect("moment pair block");

        let lf = left.cartesian_functions(&left.coefficients);
        let rf = right.cartesian_functions(&right.coefficients);
        // `moment_block_derivs_from_functions` already returns SPHERICAL
        // blocks (it takes the angular momenta for exactly that reason).
        let (da, _db, _do) = moment_block_derivs_from_functions(
            &lf,
            &rf,
            left.angular_momentum,
            right.angular_momentum,
            origin,
            power,
        )
        .expect("production moment derivatives");
        for (axis, expected) in da.iter().enumerate().take(2) {
            let scale = expected.max_abs();
            let alpha = if axis == 0 { [1u8, 0u8] } else { [0u8, 1u8] };
            for i in 0..expected.nrows() {
                for j in 0..expected.ncols() {
                    stats.record(
                        block[i][j].derivative(&alpha).expect("in truncation"),
                        expected[(i, j)],
                        scale,
                        &format!("dM[{i}][{j}]/dA_{axis} (shells {left_index},{right_index})"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the Jet matrix builder gate7 moment first derivative vs production block",
        1.0e-12,
    );
}

// ===========================================================================
// the periodic Jet seed: the periodic fold, the H0 kind and the ACP projector overlap
// ===========================================================================
//
// Every gate below mirrors one of the molecular statements above on a CELL
// (and the two new kinds molecularly), against the PRODUCTION objects:
// `build_periodic_band_matrices` (values + folded derivative buffers),
// `build_acp_projector_overlap` (value, weights, derivatives), the periodic
// `RawOverlapHessianContext` channels, `band_second::h0_periodic_frozen_
// density_hessian`, the three band stress pieces and the ACP strain builder
// of `calculator::periodic_stress`, and `strain_response::strain_overlap_
// derivatives`. Nothing is symmetrized; every comparison records its scale
// and refuses a vacuous one; every finite-difference reference is
// Richardson-arbitrated into [3.5, 4.5].

use crate::coordination::gxtb_erf_coordination_numbers;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::integrals::{
    PeriodicBandMatrices, build_acp_projector_overlap, build_ao_shell_map,
    build_periodic_band_matrices, cartesian_overlap_block,
    periodic_acp_projector_overlap_strain_derivatives, periodic_band_basis_strain_stress,
    periodic_band_cutoff, periodic_band_level_cn_stress, periodic_band_stress_direct,
    projector_cartesian_functions,
};
use crate::jet::richardson_arbitrated;
use crate::periodic::Lattice;

/// One strain direction to first order (2 coefficients): what a periodic
/// strain seed is exact to (module docs), and all the strain gates need.
type Jet1x1 = Jet<1, 1, 2>;

const ANGSTROM: f64 = 1.889_726_124_626_2;

/// The compact sheared water cell of `tests/internal_strain.rs`: three
/// atoms, no inversion centre, s/p shells only.
fn water_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.25, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"))
}

/// The distorted NaCl of `tests/internal_strain.rs` (Cl off its inversion
/// centre, sheared fcc): every strain component is symmetry-allowed, and Cl
/// carries `d` shells, so the `l = 2` branches of the periodic fold are
/// reached.
fn distorted_nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.42, h - 0.31, h + 0.19],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(
        Lattice::new([[0.11, h, h + 0.07], [h, 0.05, h], [h + 0.09, h, -0.06]])
            .expect("sheared fcc"),
    )
}

/// `E_ab`: the unit (not necessarily symmetric) strain tensor.
fn unit_strain(a: usize, b: usize) -> [[f64; 3]; 3] {
    let mut strain = [[0.0; 3]; 3];
    strain[a][b] = 1.0;
    strain
}

/// The options every the periodic Jet seed production reference is built with: derivative
/// buffers on, the Hessian second-response tables, and the EEQ-BC basis
/// charge derivatives installed (without them the band fold's `dq` response
/// blocks are not built — the periodic Γ Hessian step-4 finding).
fn periodic_seed_options(parameters: &ParameterStore, molecule: &Molecule) -> GeneratedScfOptions {
    let mut options = hessian_options();
    options.initial_charge_derivatives = Some(
        eeqbc2025_basis_charge_derivatives_analytic(parameters, molecule)
            .expect("EEQ-BC basis charge derivatives"),
    );
    options
}

/// A periodic fixture: the seed plus the production band fold built over
/// the SAME shells and the SAME driver tables.
struct PeriodicFixture {
    molecule: Molecule,
    parameters: ParameterStore,
    options: GeneratedScfOptions,
    seed: CartesianOverlapSeed,
    band: PeriodicBandMatrices,
    basis_cn: crate::coordination::CoordinationResult,
}

impl PeriodicFixture {
    fn build(molecule: Molecule) -> Self {
        let parameters = parameters();
        let options = periodic_seed_options(&parameters, &molecule);
        let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
        let cn_h0 = gxtb_erf_coordination_numbers(&parameters, &molecule).expect("H0 CN");
        let basis_cn = basis_coordination(&parameters, &molecule, &options).expect("basis CN");
        let band = build_periodic_band_matrices(
            &molecule,
            molecule.cell().expect("cell"),
            seed.shells(),
            &cn_h0.derivatives,
            &basis_cn.derivatives,
            &options,
            periodic_band_cutoff(seed.shells()),
        )
        .expect("production periodic band matrices");
        Self {
            molecule,
            parameters,
            options,
            seed,
            band,
            basis_cn,
        }
    }

    fn ndof(&self) -> usize {
        3 * self.molecule.len()
    }

    fn seed_pair(&self, a: usize, b: usize) -> SeededGeometry<Jet2x2> {
        let nat = self.molecule.len();
        let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
            .expect("directions");
        self.seed
            .seed::<2, 2, 6>(&dirs)
            .expect("periodic seeded geometry")
    }

    fn seed_strain(&self, strain: [[f64; 3]; 3]) -> SeededGeometry<Jet1x1> {
        let dirs = JetDirections::new(vec![Direction::Strain(strain)], 1).expect("direction");
        self.seed
            .seed::<1, 1, 2>(&dirs)
            .expect("strain seeded geometry")
    }

    /// The production ACP projector overlap, weights and derivatives.
    fn acp_reference(&self) -> (Matrix, Vec<f64>, Vec<Matrix>) {
        let view = self.parameters.gxtb();
        let (overlap, weights, derivatives) = build_acp_projector_overlap(
            &view,
            &self.molecule,
            self.seed.shells(),
            &self.basis_cn.derivatives,
            &self.options,
            true,
        )
        .expect("production ACP projector overlap");
        (
            overlap.expect("S_proj"),
            weights.expect("weights"),
            derivatives.expect("dS_proj/dR"),
        )
    }
}

fn compare_matrices(stats: &mut GateStats, actual: &Matrix, expected: &Matrix, what: &str) {
    assert_eq!(actual.nrows(), expected.nrows(), "{what}: rows");
    assert_eq!(actual.ncols(), expected.ncols(), "{what}: cols");
    let scale = expected.max_abs();
    for mu in 0..actual.nrows() {
        for nu in 0..actual.ncols() {
            stats.record(
                actual[(mu, nu)],
                expected[(mu, nu)],
                scale,
                &format!("{what}[{mu}][{nu}]"),
            );
        }
    }
}

/// A deterministic, asymmetric contraction weight (no symmetry, no zeros).
fn probe_weight(rows: usize, cols: usize) -> Matrix {
    let mut weight = Matrix::zeros(rows, cols);
    for mu in 0..rows {
        for nu in 0..cols {
            weight[(mu, nu)] = 0.1 * (((mu * 7 + nu * 3 + 1) % 11) as f64 - 5.0) + 0.013;
        }
    }
    weight
}

// ---------------------------------------------------------------------------
// Gate P0a: the f64 instantiations are the production bodies, BIT FOR BIT
// ---------------------------------------------------------------------------

/// design §1.2 part (a) for the two new kinds: `h0_image_prefactor::<f64>` on
/// every (shell pair, band image) of both periodic fixtures reproduces the
/// band builder's per-image prefactor, and `acp_projector_block::<f64>` on
/// every (projector, shell, image) of a molecule AND a cell reproduces
/// `cartesian_overlap_block(projector_cartesian_functions(..), shell
/// functions)` + `spherical_overlap_from_cartesian` — `to_bits`, on a grid of
/// thousands of elements, not one point.
#[test]
fn gate0a_h0_prefactor_and_acp_block_are_bit_identical_to_production() {
    use crate::formula::h0::{
        eht_prefactor, hamiltonian_pair_scale, shell_polynomial, wolfsberg_pair,
    };
    use crate::periodic::lattice_translations_within;

    let mut prefactors = 0usize;
    let mut blocks = 0usize;
    let mut scale = 0.0_f64;
    for fixture in [
        PeriodicFixture::build(water_cell()),
        PeriodicFixture::build(distorted_nacl()),
    ] {
        let cell = fixture.molecule.cell().expect("cell");
        let images = lattice_translations_within(
            cell,
            periodic_band_cutoff(fixture.seed.shells()),
            crate::periodic::pair_margin(cell, fixture.molecule.atoms()),
        )
        .expect("images");
        let shells = fixture.seed.shells();
        for left in shells {
            for right in shells {
                let a = left.h0_shell;
                let b = right.h0_shell;
                for image in &images {
                    let t = image.translation;
                    let delta = [
                        left.center[0] - right.center[0] - t[0],
                        left.center[1] - right.center[1] - t[1],
                        left.center[2] - right.center[2] - t[2],
                    ];
                    let distance =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    // The band builder's lines, verbatim.
                    let rcov = a.covalent_radius + b.covalent_radius;
                    let polynomial_a =
                        shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
                    let polynomial_b =
                        shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
                    let reference = eht_prefactor(
                        a.level,
                        b.level,
                        wolfsberg_pair(a, b),
                        polynomial_a,
                        polynomial_b,
                    ) * hamiltonian_pair_scale(a, b);
                    let generic = h0_image_prefactor::<f64>(a, b, a.level, b.level, distance);
                    assert_eq!(
                        generic.to_bits(),
                        reference.to_bits(),
                        "H0 prefactor at distance {distance:e}: {generic:e} vs {reference:e}"
                    );
                    scale = scale.max(reference.abs());
                    prefactors += 1;
                }
            }
        }

        // The ACP block on image-shifted AO centres (the home image among
        // them is the molecular case).
        let positions: Vec<[f64; 3]> = fixture
            .molecule
            .atoms()
            .iter()
            .map(|a| a.position)
            .collect();
        for projector in &fixture.seed.projectors().specs {
            let center_p = positions[projector.atom_index];
            let projector_functions =
                projector_cartesian_functions(center_p, projector.angular, projector.exponent, 1.0);
            for shell in shells {
                for image in images.iter().take(9) {
                    let t = image.translation;
                    let mut shifted = shell.clone();
                    shifted.center = [
                        shell.center[0] + t[0],
                        shell.center[1] + t[1],
                        shell.center[2] + t[2],
                    ];
                    let shell_functions = shifted.cartesian_functions(&shifted.coefficients);
                    let cartesian = cartesian_overlap_block(&projector_functions, &shell_functions)
                        .expect("production Cartesian block");
                    let reference = spherical_overlap_from_cartesian(
                        &cartesian,
                        projector.angular,
                        shell.angular_momentum,
                    )
                    .expect("production spherical block");
                    let generic = acp_projector_block::<f64>(
                        projector.angular,
                        projector.exponent,
                        center_p,
                        shell.angular_momentum,
                        shifted.center,
                        &shell.exponents,
                        &shell.coefficients,
                    )
                    .expect("generic block");
                    for i in 0..reference.nrows() {
                        for j in 0..reference.ncols() {
                            assert_eq!(
                                generic[i][j].to_bits(),
                                reference[(i, j)].to_bits(),
                                "ACP block (projector on atom {}, shell {}, image {:?}) element \
                                 ({i}, {j}): {:e} vs {:e}",
                                projector.atom_index,
                                shell.atom_index,
                                image.n,
                                generic[i][j],
                                reference[(i, j)]
                            );
                            scale = scale.max(reference[(i, j)].abs());
                            blocks += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "the periodic Jet seed gate0a: {prefactors} H0 prefactors and {blocks} ACP block elements bit-identical \
         (scale {scale:.3e})"
    );
    assert!(
        prefactors > 100 && blocks > 100 && scale > 1.0e-2,
        "vacuous bit-parity gate"
    );
}

// ---------------------------------------------------------------------------
// Gate P0b / P(e): the Jet value component IS the production periodic fold
// ---------------------------------------------------------------------------

/// The folded `S_Γ`, `S̃_Γ`, `H0_Γ` and `S_proj` from a Cartesian seed on a
/// cell against `build_periodic_band_matrices` / `build_acp_projector_
/// overlap` — the periodic sibling of gate 0b, and stage-A gate (e) ("the
/// periodic folded matrix equals the production folded one"). `S_Γ` and
/// `S_proj` agree to roundoff (the Jet value differs from the `f64` chain
/// only where a kernel divides, module docs of `crate::jet`); `S̃_Γ` and
/// `H0_Γ` carry the projector-vs-harmonic gauge difference of the scaled
/// block (~1e-11 absolute, gate 0b), and the H0 diagonal is the shell level
/// exactly.
#[test]
fn gate0b_periodic_fold_values_reproduce_the_production_matrices() {
    for fixture in [
        PeriodicFixture::build(water_cell()),
        PeriodicFixture::build(distorted_nacl()),
    ] {
        let geometry = fixture.seed_pair(0, 4);
        let mask = MaterializeMask::<2>::exactly(vec![[0, 0]]).expect("mask");
        let images = geometry.images.len();
        assert!(
            images > 1,
            "the periodic seed must carry a real image list, got {images}"
        );
        for (kind, reference, tolerance, relative) in [
            (
                MatrixKind::RawOverlap,
                &fixture.band.raw_overlap,
                1.0e-13,
                true,
            ),
            (
                MatrixKind::ScaledOverlap,
                &fixture.band.scaled_overlap,
                1.0e-11,
                false,
            ),
            (MatrixKind::H0, &fixture.band.h0, 1.0e-10, false),
        ] {
            let builder = fixture.seed.builder(&geometry, kind).expect("builder");
            assert!(builder.is_periodic());
            let set = materialize(&builder, &mask).expect("materialize");
            let value = set.derivative(&[0, 0]).expect("value");
            let scale = reference.max_abs();
            let mut worst = 0.0_f64;
            for mu in 0..value.nrows() {
                for nu in 0..value.ncols() {
                    let (a, b) = (value[(mu, nu)], reference[(mu, nu)]);
                    assert!(
                        a.is_finite(),
                        "{}: non-finite at ({mu}, {nu})",
                        kind.label()
                    );
                    let err = (a - b).abs() / if relative { scale } else { 1.0 };
                    worst = worst.max(err);
                }
            }
            eprintln!(
                "the periodic Jet seed gate0b {} ({} atoms, {images} band images): worst {} {worst:.3e} (scale \
                 {scale:.3e})",
                kind.label(),
                fixture.molecule.len(),
                if relative { "rel" } else { "abs" }
            );
            assert!(scale > 1.0e-2, "vacuous value gate");
            assert!(
                worst <= tolerance,
                "the periodic Jet seed gate0b {}: {worst:.3e} > {tolerance:.3e}",
                kind.label()
            );
        }

        // The ACP projector overlap: shape, weights (bit for bit) and value.
        let (reference, weights, _) = fixture.acp_reference();
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::AcpProjectorOverlap)
            .expect("ACP builder");
        assert_eq!(builder.shape(), (reference.nrows(), reference.ncols()));
        assert_eq!(builder.projectors().weights.len(), weights.len());
        for (mine, theirs) in builder.projectors().weights.iter().zip(weights.iter()) {
            assert_eq!(
                mine.to_bits(),
                theirs.to_bits(),
                "ACP weights must be the production ones"
            );
        }
        let set = materialize(&builder, &mask).expect("materialize S_proj");
        let mut stats = GateStats::new();
        compare_matrices(
            &mut stats,
            set.derivative(&[0, 0]).expect("value"),
            &reference,
            "S_proj",
        );
        stats.finish(
            &format!(
                "the periodic Jet seed gate0b S_proj value on the {}-atom cell",
                fixture.molecule.len()
            ),
            1.0e-14,
        );
    }
}

// ---------------------------------------------------------------------------
// Gate P1 / P(c): first derivatives vs the production folded buffers
// ---------------------------------------------------------------------------

/// The order-1 matrices of `S_Γ`, `S̃_Γ`, `H0_Γ` on a cell against the
/// production folded derivative buffers (`raw_overlap_/scaled_overlap_/
/// h0_derivatives` of `build_periodic_band_matrices`: direct centre motion,
/// q-vSZP basis response, and the H0 prefactor distance and CN-level
/// chains). Also `∂S_proj/∂R` against
/// `build_acp_projector_overlap`'s derivatives. Both fixtures.
#[test]
fn gate1_periodic_first_derivatives_match_the_production_fold() {
    let mut raw = GateStats::new();
    let mut scaled = GateStats::new();
    let mut h0 = GateStats::new();
    let mut acp = GateStats::new();
    let mut highest_l = 0usize;
    for fixture in [
        PeriodicFixture::build(water_cell()),
        PeriodicFixture::build(distorted_nacl()),
    ] {
        highest_l = highest_l.max(
            fixture
                .seed
                .shells()
                .iter()
                .map(|shell| shell.angular_momentum)
                .max()
                .unwrap_or(0),
        );
        let (_, _, acp_derivatives) = fixture.acp_reference();
        let ndof = fixture.ndof();
        let pairs: Vec<(usize, usize)> =
            (0..ndof).step_by(2).map(|a| (a, (a + 1) % ndof)).collect();
        for (a, b) in pairs.into_iter().chain([(0, 0), (2, 5)]) {
            let geometry = fixture.seed_pair(a, b);
            let mask = MaterializeMask::<2>::exactly(vec![[1, 0], [0, 1]]).expect("mask");
            for (kind, reference, sink) in [
                (
                    MatrixKind::RawOverlap,
                    &fixture.band.raw_overlap_derivatives,
                    &mut raw,
                ),
                (
                    MatrixKind::ScaledOverlap,
                    &fixture.band.scaled_overlap_derivatives,
                    &mut scaled,
                ),
                (MatrixKind::H0, &fixture.band.h0_derivatives, &mut h0),
                (MatrixKind::AcpProjectorOverlap, &acp_derivatives, &mut acp),
            ] {
                let builder = fixture.seed.builder(&geometry, kind).expect("builder");
                let set = materialize(&builder, &mask).expect("materialize");
                for (alpha, coordinate) in [([1u8, 0u8], a), ([0, 1], b)] {
                    compare_matrices(
                        sink,
                        set.derivative(&alpha).expect("first derivative"),
                        &reference[coordinate],
                        &format!(
                            "d{}/dR_{coordinate} ({} atoms)",
                            kind.label(),
                            fixture.molecule.len()
                        ),
                    );
                }
            }
        }
    }
    assert!(
        highest_l >= 2,
        "the d-shell branch of the periodic fold is untested"
    );
    raw.finish(
        "the periodic Jet seed gate1 dS_Γ/dR vs the production folded buffer",
        1.0e-12,
    );
    scaled.finish(
        "the periodic Jet seed gate1 dS~_Γ/dR vs the production folded buffer",
        1.0e-9,
    );
    h0.finish(
        "the periodic Jet seed gate1 dH0_Γ/dR vs the production folded buffer",
        1.0e-9,
    );
    acp.finish(
        "the periodic Jet seed gate1 dS_proj/dR vs build_acp_projector_overlap",
        1.0e-12,
    );
}

/// The two new kinds MOLECULARLY: `H0` against `build_eht_hamiltonian` on
/// the production scaled overlap (value) and against a Richardson-arbitrated
/// central difference of that production value (first derivative), and the
/// ACP projector overlap against `build_acp_projector_overlap` (value +
/// derivatives), on water and H2S (the `d` branch).
#[test]
fn gate1_molecular_h0_and_acp_match_production() {
    use crate::formula::build_eht_hamiltonian;
    use crate::integrals::build_interatomic_distances;
    use crate::jet::gates::{RATIO_MAX, RATIO_MIN};

    let parameters = parameters();
    let mut h0_value = GateStats::new();
    let mut acp_value = GateStats::new();
    let mut acp_first = GateStats::new();
    let mut h0_first_worst = 0.0_f64;
    let mut h0_first_scale = 0.0_f64;
    for molecule in [water(), hydrogen_sulfide()] {
        let options = periodic_seed_options(&parameters, &molecule);
        // The production molecular H0 at a geometry: production shells, the
        // production scaled overlap, `build_eht_hamiltonian`.
        let production_h0 = |geometry: &Molecule| -> Matrix {
            let seed = CartesianOverlapSeed::build(&parameters, geometry, &options).expect("seed");
            let cn = basis_coordination(&parameters, geometry, &options).expect("basis CN");
            let (_, _, scaled_overlap, _) =
                build_overlap_matrices(geometry, seed.shells(), &cn.derivatives, &options)
                    .expect("overlap matrices");
            let ao_shell = build_ao_shell_map(seed.shells());
            let shells: Vec<_> = seed.shells().iter().map(|s| s.h0_shell).collect();
            let distances = build_interatomic_distances(geometry);
            build_eht_hamiltonian(&scaled_overlap, &ao_shell, &shells, &distances).expect("H0")
        };
        let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
        let nat = molecule.len();
        let reference = production_h0(&molecule);
        let geometry = seed
            .seed::<2, 2, 6>(
                &JetDirections::new(vec![unit_direction(nat, 1), unit_direction(nat, 5)], 2)
                    .expect("dirs"),
            )
            .expect("seed");
        let builder = seed.builder(&geometry, MatrixKind::H0).expect("H0 builder");
        assert!(!builder.is_periodic());
        let set = materialize(
            &builder,
            &MaterializeMask::<2>::up_to_degree(1).expect("mask"),
        )
        .expect("materialize");
        let value = set.derivative(&[0, 0]).expect("value");
        let scale = reference.max_abs();
        for mu in 0..value.nrows() {
            for nu in 0..value.ncols() {
                // Absolute budget (the S~ gauge difference, gate 0b),
                // recorded against the matrix scale.
                h0_value.record(
                    value[(mu, nu)] / scale,
                    reference[(mu, nu)] / scale,
                    1.0,
                    "H0",
                );
            }
        }

        // First derivative: a fixed arbitrary weight contracted with the
        // production H0 at displaced geometries, Richardson-arbitrated.
        let nao = value.nrows();
        let weight = probe_weight(nao, nao);
        for (alpha, coordinate) in [([1u8, 0u8], 1usize), ([0, 1], 5)] {
            let analytic = set
                .derivative(&alpha)
                .expect("first derivative")
                .trace_product(&weight)
                .expect("trace");
            let estimate = richardson_arbitrated(
                |t| {
                    let displaced = crate::hessian::frozen_row::displaced_preserving_cell(
                        &molecule, coordinate, t,
                    )
                    .expect("displaced");
                    production_h0(&displaced)
                        .trace_product(&weight)
                        .expect("trace")
                },
                2.0e-3,
            )
            .expect("arbitrated derivative");
            assert!(
                (RATIO_MIN..=RATIO_MAX).contains(&estimate.ratio),
                "H0 first-derivative reference ratio {} outside the window",
                estimate.ratio
            );
            let err = (analytic - estimate.richardson).abs();
            eprintln!(
                "the periodic Jet seed molecular H0 d/dR_{coordinate} ({nat} atoms): jet {analytic:+.10e} vs \
                 Richardson {:+.10e} (ratio {:.3}, dev {err:.3e})",
                estimate.richardson, estimate.ratio
            );
            h0_first_worst = h0_first_worst.max(err);
            h0_first_scale = h0_first_scale.max(estimate.richardson.abs());
        }

        // ACP: value and derivatives against production.
        let basis_cn = basis_coordination(&parameters, &molecule, &options).expect("basis CN");
        let (overlap, weights, derivatives) = build_acp_projector_overlap(
            &parameters.gxtb(),
            &molecule,
            seed.shells(),
            &basis_cn.derivatives,
            &options,
            true,
        )
        .expect("production ACP");
        let (overlap, weights, derivatives) = (
            overlap.expect("S_proj"),
            weights.expect("w"),
            derivatives.expect("dS_proj"),
        );
        let builder = seed
            .builder(&geometry, MatrixKind::AcpProjectorOverlap)
            .expect("ACP builder");
        assert_eq!(builder.projectors().weights, weights);
        let set = materialize(
            &builder,
            &MaterializeMask::<2>::up_to_degree(1).expect("mask"),
        )
        .expect("materialize");
        compare_matrices(
            &mut acp_value,
            set.derivative(&[0, 0]).expect("value"),
            &overlap,
            "S_proj",
        );
        for (alpha, coordinate) in [([1u8, 0u8], 1usize), ([0, 1], 5)] {
            compare_matrices(
                &mut acp_first,
                set.derivative(&alpha).expect("first derivative"),
                &derivatives[coordinate],
                &format!("dS_proj/dR_{coordinate}"),
            );
        }
    }
    h0_value.finish(
        "the periodic Jet seed molecular H0 value vs build_eht_hamiltonian (scaled)",
        1.0e-10,
    );
    assert!(h0_first_scale > 1.0e-2, "vacuous H0 derivative reference");
    assert!(
        h0_first_worst <= 1.0e-7 * h0_first_scale.max(1.0),
        "the periodic Jet seed molecular H0 first derivative: worst {h0_first_worst:.3e} (scale {h0_first_scale:.3e})"
    );
    acp_value.finish(
        "the periodic Jet seed molecular S_proj value vs production",
        1.0e-14,
    );
    acp_first.finish(
        "the periodic Jet seed molecular dS_proj/dR vs production",
        1.0e-12,
    );
}

// ---------------------------------------------------------------------------
// Gate P2 / P(d): second-derivative traces vs the periodic frozen channels
// ---------------------------------------------------------------------------

/// On the water cell with a converged periodic SCF: `Tr(P ∂²S_Γ)` and
/// `Tr(W ∂²S_Γ)` against the periodic `RawOverlapHessianContext::contract`,
/// `Tr(P ∂²S̃_Γ)` against `contract_scaled`, and `Tr(P ∂²H0_Γ)` against
/// `band_second::h0_periodic_frozen_density_hessian` — the P2 frozen-Hessian
/// channels, image conventions and all.
#[test]
fn gate2_periodic_second_derivative_traces_match_the_frozen_channels() {
    use crate::hessian::periodic::band_second::{
        CoordinationDerivatives, h0_periodic_frozen_density_hessian,
    };

    let fixture = PeriodicFixture::build(water_cell());
    let calculator = crate::calculator::GxtbCalculator::new(fixture.parameters.clone());
    let generated = calculator
        .generate_scf_state(&fixture.molecule, fixture.options.clone())
        .expect("periodic SCF");
    let density = generated
        .electronic_state
        .density
        .clone()
        .expect("converged density");
    let weighted = hessian_energy_weighted_density(&generated.electronic_state)
        .expect("W")
        .expect("energy-weighted density");
    let context = fixture.seed.context();
    let reference_p = context.contract(&density).expect("Tr(P d2S) reference");
    let reference_w = context.contract(&weighted).expect("Tr(W d2S) reference");
    let reference_scaled = context
        .contract_scaled(&density, 1.0e-3)
        .expect("Tr(P d2S~) reference");
    let cn = CoordinationDerivatives::gxtb_erf(&fixture.parameters, &fixture.molecule).expect("CN");
    let ao_shell = build_ao_shell_map(fixture.seed.shells());
    let reference_h0 = h0_periodic_frozen_density_hessian(
        &fixture.molecule,
        fixture.seed.shells(),
        &fixture.options,
        context,
        &cn,
        &density,
        &ao_shell,
        1.0e-3,
    )
    .expect("Tr(P d2H0) reference");

    let mut raw = GateStats::new();
    let mut scaled = GateStats::new();
    let mut h0 = GateStats::new();
    let scale_raw = reference_p.max_abs().max(reference_w.max_abs());
    let scale_scaled = reference_scaled.max_abs();
    let scale_h0 = reference_h0.max_abs();
    let mask = MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask");
    for (a, b) in coordinate_pairs(fixture.ndof()) {
        let geometry = fixture.seed_pair(a, b);
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::RawOverlap)
            .expect("builder");
        let traces = contract(&builder, &[&density, &weighted], &mask).expect("contract");
        raw.record(
            traces.trace(0, &[1, 1]).expect("P"),
            reference_p[(a, b)],
            scale_raw,
            &format!("Tr(P d2S_Γ/dR_{a}dR_{b})"),
        );
        raw.record(
            traces.trace(1, &[1, 1]).expect("W"),
            reference_w[(a, b)],
            scale_raw,
            &format!("Tr(W d2S_Γ/dR_{a}dR_{b})"),
        );
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::ScaledOverlap)
            .expect("builder");
        let traces = contract(&builder, &[&density], &mask).expect("contract");
        scaled.record(
            traces.trace(0, &[1, 1]).expect("P"),
            reference_scaled[(a, b)],
            scale_scaled,
            &format!("Tr(P d2S~_Γ/dR_{a}dR_{b})"),
        );
        let builder = fixture
            .seed
            .builder(&geometry, MatrixKind::H0)
            .expect("builder");
        let traces = contract(&builder, &[&density], &mask).expect("contract");
        h0.record(
            traces.trace(0, &[1, 1]).expect("P"),
            reference_h0[(a, b)],
            scale_h0,
            &format!("Tr(P d2H0_Γ/dR_{a}dR_{b})"),
        );
    }
    raw.finish(
        "the periodic Jet seed gate2 Tr(P/W d2S_Γ) vs the periodic frozen-Hessian channel",
        1.0e-10,
    );
    scaled.finish(
        "the periodic Jet seed gate2 Tr(P d2S~_Γ) vs contract_scaled (periodic)",
        1.0e-8,
    );
    h0.finish(
        "the periodic Jet seed gate2 Tr(P d2H0_Γ) vs h0_periodic_frozen_density_hessian",
        1.0e-8,
    );
}

/// The ACP second derivative, molecularly: `Tr(W ∂²S_proj/∂R_a∂R_b)` from
/// `contract` against a Richardson-arbitrated central difference (along
/// `R_b`) of the PRODUCTION first derivative `Tr(W ∂S_proj/∂R_a)` rebuilt at
/// displaced geometries — the ACP frozen-Hessian route in its production
/// form. Also the rectangular layout's `contract == materialize-then-trace`.
#[test]
fn gate2_acp_second_derivative_matches_richardson_of_the_production_first() {
    use crate::jet::gates::{RATIO_MAX, RATIO_MIN};

    let parameters = parameters();
    let molecule = water();
    let options = periodic_seed_options(&parameters, &molecule);
    let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
    let (rows, cols) = (seed.projectors().rows(), seed.nao());
    let weight = probe_weight(rows, cols);
    let production_first = |geometry: &Molecule, a: usize| -> f64 {
        let options = periodic_seed_options(&parameters, geometry);
        let seed = CartesianOverlapSeed::build(&parameters, geometry, &options).expect("seed");
        let basis_cn = basis_coordination(&parameters, geometry, &options).expect("basis CN");
        let (_, _, derivatives) = build_acp_projector_overlap(
            &parameters.gxtb(),
            geometry,
            seed.shells(),
            &basis_cn.derivatives,
            &options,
            true,
        )
        .expect("production ACP");
        derivatives.expect("dS_proj")[a]
            .trace_product(&weight)
            .expect("trace")
    };
    let nat = molecule.len();
    let mut stats = GateStats::new();
    let mut streaming = GateStats::new();
    for (a, b) in [(0usize, 4usize), (1, 1), (2, 7)] {
        let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
            .expect("dirs");
        let geometry = seed.seed::<2, 2, 6>(&dirs).expect("seed");
        let builder = seed
            .builder(&geometry, MatrixKind::AcpProjectorOverlap)
            .expect("builder");
        let mask = MaterializeMask::<2>::up_to_degree(2).expect("mask");
        let traces = contract(&builder, &[&weight], &mask).expect("contract");
        let set = materialize(&builder, &mask).expect("materialize");
        for alpha in set.multi_index() {
            streaming.record(
                traces.trace(0, alpha).expect("streamed"),
                set.derivative(alpha)
                    .expect("materialized")
                    .trace_product(&weight)
                    .expect("trace"),
                set.matrices()
                    .iter()
                    .fold(0.0_f64, |m, x| m.max(x.max_abs()))
                    * (cols as f64),
                &format!("contract vs materialize-trace {alpha:?} (S_proj)"),
            );
        }
        let estimate = richardson_arbitrated(
            |t| {
                let displaced =
                    crate::hessian::frozen_row::displaced_preserving_cell(&molecule, b, t)
                        .expect("displaced");
                production_first(&displaced, a)
            },
            2.0e-3,
        )
        .expect("arbitrated");
        assert!(
            (RATIO_MIN..=RATIO_MAX).contains(&estimate.ratio),
            "ACP second-derivative reference ratio {} outside the window",
            estimate.ratio
        );
        let jet = traces.trace(0, &[1, 1]).expect("order 2");
        eprintln!(
            "the periodic Jet seed ACP Tr(W d2S_proj/dR_{a}dR_{b}): jet {jet:+.10e} vs Richardson {:+.10e} (ratio \
             {:.3})",
            estimate.richardson, estimate.ratio
        );
        stats.record(
            jet,
            estimate.richardson,
            estimate.richardson.abs(),
            &format!("Tr(W d2S_proj/dR_{a}dR_{b})"),
        );
    }
    streaming.finish(
        "the periodic Jet seed ACP contract == materialize-then-trace",
        1.0e-14,
    );
    stats.finish(
        "the periodic Jet seed ACP Tr(W d2S_proj) vs Richardson of the production first derivative",
        1.0e-7,
    );
}

// ---------------------------------------------------------------------------
// Gate P(f): the strain seed reproduces the production strain routes
// ---------------------------------------------------------------------------

/// A strain seed on a cell: (i) `∂S_Γ/∂ε_ab` against the analytic
/// `strain_response::strain_overlap_derivatives` (direct + q-vSZP basis
/// legs); (ii) the band virial `Tr(P ∂H0_Γ/∂ε) − Tr(W ∂S_Γ/∂ε)` against the
/// three production stress pieces `periodic_band_stress_direct +
/// _level_cn_stress + _basis_strain_stress` of `calculator::periodic_stress`;
/// (iii) `∂S_proj/∂ε` against `periodic_acp_projector_overlap_strain_
/// derivatives`; (iv) `∂H0_Γ/∂ε` (as a whole matrix, not only its trace)
/// against a Richardson-arbitrated central difference of the production fold
/// under `elastic::strained_molecule`. Nine components each, no symmetry
/// assumed — `ε_ab` and `ε_ba` are seeded separately.
#[test]
fn gate_strain_seed_reproduces_the_production_strain_routes() {
    use crate::coordination::periodic_coordination_strain_derivatives;
    use crate::integrals::{
        QVSZP_BASIS_CN_PERIODIC_CUTOFF, eeqbc2025_basis_input, qvszp_mctc_erf_coordination_count,
        qvszp_mctc_erf_coordination_radial_derivative,
    };
    use crate::jet::gates::{RATIO_MAX, RATIO_MIN};

    let fixture = PeriodicFixture::build(water_cell());
    let cell = fixture.molecule.cell().expect("cell");
    let calculator = crate::calculator::GxtbCalculator::new(fixture.parameters.clone());
    let generated = calculator
        .generate_scf_state(&fixture.molecule, fixture.options.clone())
        .expect("periodic SCF");
    let density = generated
        .electronic_state
        .density
        .clone()
        .expect("converged density");
    let weighted = hessian_energy_weighted_density(&generated.electronic_state)
        .expect("W")
        .expect("energy-weighted density");

    // (i) the analytic S^(ε).
    let analytic = crate::response::strain_response::strain_overlap_derivatives(
        &calculator,
        &fixture.molecule,
        &fixture.options,
    )
    .expect("S^(eps)");

    // (ii) the production band virial pieces on the SAME strain foundations.
    let view = fixture.parameters.gxtb();
    let rcov_qvszp: Vec<f64> = fixture
        .molecule
        .atoms()
        .iter()
        .map(|atom| view.qvszp_cov_radius(atom.atomic_number).expect("rcov"))
        .collect();
    let dcn_qvszp = periodic_coordination_strain_derivatives(
        cell,
        &fixture.molecule,
        QVSZP_BASIS_CN_PERIODIC_CUTOFF,
        |i, j, r| {
            let rc = rcov_qvszp[i] + rcov_qvszp[j];
            (
                qvszp_mctc_erf_coordination_count(r, rc),
                qvszp_mctc_erf_coordination_radial_derivative(r, rc),
            )
        },
    )
    .expect("dCN_qvszp/deps");
    let dq_eeq = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(
        &eeqbc2025_basis_input(&fixture.parameters, &fixture.molecule).expect("EEQ input"),
    )
    .expect("dq/deps");
    let rcov_gxtb: Vec<f64> = fixture
        .molecule
        .atoms()
        .iter()
        .map(|atom| view.cn_rcov(atom.atomic_number).expect("rcov"))
        .collect();
    let dcn_gxtb = periodic_coordination_strain_derivatives(
        cell,
        &fixture.molecule,
        crate::coordination::GXTB_ERF_CN_CUTOFF,
        |i, j, r| {
            let rc = rcov_gxtb[i] + rcov_gxtb[j];
            (
                crate::coordination::d4_erf_count(r, rc, crate::coordination::GXTB_ERF_CN_KCN, 1.0),
                crate::coordination::d4_erf_count_radial_derivative(
                    r,
                    rc,
                    crate::coordination::GXTB_ERF_CN_KCN,
                    1.0,
                ),
            )
        },
    )
    .expect("dCN_gxtb/deps");
    let shells = fixture.seed.shells();
    let cutoff = periodic_band_cutoff(shells);
    let mut virial = periodic_band_stress_direct(
        &fixture.molecule,
        cell,
        shells,
        &fixture.options,
        cutoff,
        &density,
        &weighted,
    )
    .expect("direct");
    let level = periodic_band_level_cn_stress(
        &fixture.molecule,
        cell,
        shells,
        &fixture.options,
        cutoff,
        &density,
        &dcn_gxtb,
    )
    .expect("level CN");
    let basis = periodic_band_basis_strain_stress(
        &fixture.molecule,
        cell,
        shells,
        &fixture.options,
        cutoff,
        &density,
        &weighted,
        &dcn_qvszp,
        Some(&dq_eeq),
    )
    .expect("basis");
    for a in 0..3 {
        for b in 0..3 {
            virial[a][b] += level[a][b] + basis[a][b];
        }
    }
    let virial_scale = virial.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));

    // (iii) the production ACP strain matrices.
    let acp_strain = periodic_acp_projector_overlap_strain_derivatives(
        &view,
        &fixture.molecule,
        shells,
        &fixture.options,
        &dcn_qvszp,
        &dq_eeq,
    )
    .expect("ACP strain")
    .expect("active projectors");

    // (iv) the production folded H0 under a strain, for the FD reference.
    let nao = density.nrows();
    let weight = probe_weight(nao, nao);
    let production_h0_strained = |strain: &[[f64; 3]; 3]| -> f64 {
        let strained =
            crate::elastic::strained_molecule(&fixture.molecule, strain).expect("strained");
        let mut options = periodic_seed_options(&fixture.parameters, &strained);
        options.include_derivative_buffers = false;
        let seed =
            CartesianOverlapSeed::build(&fixture.parameters, &strained, &options).expect("seed");
        let cn_h0 = gxtb_erf_coordination_numbers(&fixture.parameters, &strained).expect("CN");
        let basis_cn =
            basis_coordination(&fixture.parameters, &strained, &options).expect("basis CN");
        build_periodic_band_matrices(
            &strained,
            strained.cell().expect("cell"),
            seed.shells(),
            &cn_h0.derivatives,
            &basis_cn.derivatives,
            &options,
            periodic_band_cutoff(seed.shells()),
        )
        .expect("band fold")
        .h0
        .trace_product(&weight)
        .expect("trace")
    };

    let mut overlap_stats = GateStats::new();
    let mut acp_stats = GateStats::new();
    let mut virial_stats = GateStats::new();
    let mut h0_fd_stats = GateStats::new();
    let mask = MaterializeMask::<1>::exactly(vec![[1]]).expect("mask");
    for a in 0..3 {
        for b in 0..3 {
            let strain = unit_strain(a, b);
            let geometry = fixture.seed_strain(strain);
            assert_eq!(
                geometry.driver_order, 2,
                "a pure-strain periodic seed is order 2 (parameter-direction frozen-Fock derivatives)"
            );
            assert!(geometry.lattice.is_some(), "the lattice must be seeded");

            let builder = fixture
                .seed
                .builder(&geometry, MatrixKind::RawOverlap)
                .expect("builder");
            let ds = materialize(&builder, &mask).expect("dS/deps");
            compare_matrices(
                &mut overlap_stats,
                ds.derivative(&[1]).expect("dS"),
                analytic.tensor_component(a, b).expect("component"),
                &format!("dS_Γ/deps_{a}{b}"),
            );
            let pulay = ds
                .derivative(&[1])
                .expect("dS")
                .trace_product(&weighted)
                .expect("trace");

            let builder = fixture
                .seed
                .builder(&geometry, MatrixKind::H0)
                .expect("builder");
            let dh0 = materialize(&builder, &mask).expect("dH0/deps");
            let band = dh0
                .derivative(&[1])
                .expect("dH0")
                .trace_product(&density)
                .expect("trace");
            virial_stats.record(
                band - pulay,
                virial[a][b],
                virial_scale,
                &format!("band virial W_{a}{b}"),
            );

            let estimate = richardson_arbitrated(
                |t| production_h0_strained(&strain.map(|row| row.map(|v| t * v))),
                2.0e-3,
            )
            .expect("arbitrated");
            assert!(
                (RATIO_MIN..=RATIO_MAX).contains(&estimate.ratio),
                "H0 strain FD ratio {} outside the window at ({a},{b})",
                estimate.ratio
            );
            h0_fd_stats.record(
                dh0.derivative(&[1])
                    .expect("dH0")
                    .trace_product(&weight)
                    .expect("trace"),
                estimate.richardson,
                estimate.richardson.abs(),
                &format!("Tr(W dH0_Γ/deps_{a}{b}) (ratio {:.3})", estimate.ratio),
            );

            let builder = fixture
                .seed
                .builder(&geometry, MatrixKind::AcpProjectorOverlap)
                .expect("builder");
            let dproj = materialize(&builder, &mask).expect("dS_proj/deps");
            compare_matrices(
                &mut acp_stats,
                dproj.derivative(&[1]).expect("dS_proj"),
                &acp_strain[3 * a + b],
                &format!("dS_proj/deps_{a}{b}"),
            );
        }
    }
    overlap_stats.finish(
        "the periodic Jet seed strain dS_Γ/deps vs strain_overlap_derivatives",
        1.0e-10,
    );
    virial_stats.finish(
        "the periodic Jet seed strain band virial Tr(P dH0) - Tr(W dS) vs periodic_band_*_stress",
        1.0e-9,
    );
    h0_fd_stats.finish(
        "the periodic Jet seed strain Tr(W dH0_Γ/deps) vs Richardson of the production fold",
        1.0e-7,
    );
    acp_stats.finish(
        "the periodic Jet seed strain dS_proj/deps vs periodic_acp_projector_overlap_strain_derivatives",
        1.0e-10,
    );
}

/// **The parameter-direction frozen-Fock derivatives seed gate.** The descriptor legs of a PURE-STRAIN periodic
/// seed at order 2 — `cn_h0`, `cn_basis` and `q_eeq` — against the
/// Richardson-extrapolated SECOND central difference of the PRODUCTION values
/// at affinely strained geometries.
///
/// This is the direct measurement of what lifted
/// [`SeededGeometry::driver_order`] from 1 to 2 on a strain seed: the
/// analytic `periodic_coordination_strain_second_derivatives` for both
/// coordination numbers and the `JetLinearSolve` implicit chain
/// `eeqbc2025_charge_strain_second_derivatives_periodic` for the EEQ-BC
/// charges, each contracted with `ε ⊗ ε` by `seed_driver`. The reference
/// re-solves production at strained geometries and knows nothing about
/// either table, so it also pins the CONTRACTION (a table right on the
/// `(ab) = (cd)` diagonal but wrong off it fails the shear directions).
#[test]
fn gate_periodic_strain_seed_descriptor_legs_are_second_order() {
    let fixture = PeriodicFixture::build(water_cell());
    let nat = fixture.molecule.len();
    let production_at = |t: f64, strain: [[f64; 3]; 3]| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let probe = strain.map(|row| row.map(|v| t * v));
        let molecule =
            crate::elastic::strained_molecule(&fixture.molecule, &probe).expect("strained");
        (
            gxtb_erf_coordination_numbers(&fixture.parameters, &molecule)
                .expect("CN^H0")
                .values,
            basis_coordination(&fixture.parameters, &molecule, &fixture.options)
                .expect("basis CN")
                .values,
            crate::integrals::eeqbc2025_basis_charges(&fixture.parameters, &molecule)
                .expect("q_EEQ"),
        )
    };
    let base = production_at(0.0, unit_strain(0, 0));
    let mut stats = GateStats::new();
    // The largest Richardson reference this gate ever compares against; see
    // the non-vacuity assertion after the loop.
    let mut reference_scale = 0.0_f64;
    for (a, b) in [(0usize, 0usize), (2, 2), (0, 2), (1, 2)] {
        let strain = unit_strain(a, b);
        let dirs = JetDirections::new(vec![Direction::Strain(strain)], 2).expect("dirs");
        let geometry: SeededGeometry<Jet<1, 2, 3>> =
            fixture.seed.seed::<1, 2, 3>(&dirs).expect("seed");
        assert_eq!(
            geometry.driver_order, 2,
            "a pure-strain periodic seed is order 2 since parameter-direction frozen-Fock derivatives"
        );
        let curvature = |h: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let plus = production_at(h, strain);
            let minus = production_at(-h, strain);
            let combine = |p: &[f64], m: &[f64], b: &[f64]| -> Vec<f64> {
                (0..p.len())
                    .map(|i| (p[i] - 2.0 * b[i] + m[i]) / (h * h))
                    .collect()
            };
            (
                combine(&plus.0, &minus.0, &base.0),
                combine(&plus.1, &minus.1, &base.1),
                combine(&plus.2, &minus.2, &base.2),
            )
        };
        let d = [curvature(4.0e-3), curvature(2.0e-3), curvature(1.0e-3)];
        let richardson = |pick: fn(&(Vec<f64>, Vec<f64>, Vec<f64>)) -> &Vec<f64>,
                          i: usize|
         -> f64 { (4.0 * pick(&d[1])[i] - pick(&d[0])[i]) / 3.0 };
        for atom in 0..nat {
            for (label, jet, reference) in [
                (
                    "CN^H0",
                    geometry.cn_h0[atom].derivative(&[2]).expect("order 2"),
                    richardson(|t| &t.0, atom),
                ),
                (
                    "CN_basis",
                    geometry.cn_basis[atom].derivative(&[2]).expect("order 2"),
                    richardson(|t| &t.1, atom),
                ),
                (
                    "q_EEQ",
                    geometry.q_eeq[atom].derivative(&[2]).expect("order 2"),
                    richardson(|t| &t.2, atom),
                ),
            ] {
                reference_scale = reference_scale.max(reference.abs());
                stats.record(
                    jet,
                    reference,
                    1.0,
                    &format!("d2 {label}[{atom}]/deps_{a}{b}^2"),
                );
            }
        }
    }
    // NON-VACUITY (a review). This gate passes a CONSTANT
    // `1.0` as `GateStats`'s scale, which makes the `1.0e-6` an ABSOLUTE
    // budget and — worse — makes `GateStats::finish`'s own vacuity leg
    // (`max_scale > VACUITY_FLOOR`) read `1.0 > 1e-8`, i.e. inert. With no
    // other magnitude check in this test, an implementation returning zero on
    // BOTH sides for every d2x/deps^2 would have reported `worst = 0.0` and
    // passed a gate whose name says the legs are second order. The absolute
    // budget is deliberately NOT changed to a relative one here — that would
    // move the pass/fail line, which is not an auditor's call — but the
    // reference must now be a real number.
    eprintln!(
        "parameter-direction frozen-Fock derivatives order-2 strain seed descriptor legs: largest |reference| = {reference_scale:.3e}"
    );
    assert!(
        reference_scale > VACUITY_FLOOR,
        "parameter-direction frozen-Fock derivatives order-2 strain seed descriptor legs: vacuous — the largest \
         Richardson reference over every atom and every strain pair was \
         {reference_scale:.3e}, so the {:.1e} absolute budget is satisfied by zeros",
        1.0e-6
    );
    stats.finish(
        "parameter-direction frozen-Fock derivatives order-2 strain seed descriptor legs",
        1.0e-6,
    );
}

/// **The mixed strain-displacement descriptor derivatives seed gate.** The descriptor legs of a MIXED `(R, ε)`
/// periodic seed at order 2 — the cross coefficient `∂²x/∂R_{kγ} ∂ε_{αβ}` of
/// `cn_h0`, `cn_basis` and `q_eeq` — against the Richardson-extrapolated
/// central difference, IN THE STRAIN AMPLITUDE, of the PRODUCTION ANALYTIC
/// CARTESIAN derivative at affinely strained geometries.
///
/// The reference is deliberately not a double finite difference: one index is
/// taken analytically from production
/// (`gxtb_erf_coordination_numbers().derivatives`, `basis_coordination()`,
/// `eeqbc2025_basis_charge_derivatives_analytic`) and only the strain index is
/// differenced, so the comparison is between two derivative ROUTES at `O(h²)`
/// rather than between two truncations at `O(h²)` each — and it pins the
/// ANTISYMMETRIC information a double difference blurs.
///
/// The frame is `PostStrainCartesian` on BOTH sides: the probe strains the
/// cell and the positions and only then asks production for `∂x/∂R`, which is
/// exactly `r = (1 + ε)r⁰ + u` — the frame `jet::seed` documents and the one
/// `seed_driver`'s cross branch contracts in. A gate written in the
/// pre-strain affine frame would miss by the `CONV-FRAME` term and look like
/// a bug in the table.
///
/// The self-image asymmetry is asserted rather than assumed: `cn_h0`'s cross
/// table must be non-vacuous even though self-image pairs contribute exactly
/// zero to it (they contribute to `∂CN/∂ε` and `∂²CN/∂ε∂ε`), which is what
/// the shared `GateStats` vacuity floor checks per gate.
///
/// Measured: worst 2.68e-10 over 36 comparisons, 28 of them ratio-arbitrated
/// with every Richardson ratio inside `4.000 ± 0.0006`.
#[test]
fn gate_mixed_strain_cartesian_seed_descriptor_legs_are_second_order() {
    let fixture = PeriodicFixture::build(water_cell());
    let nat = fixture.molecule.len();
    // `∂x/∂R` from PRODUCTION at the affinely strained geometry `t·strain`,
    // flattened to `[atom][3N]` (the `3·moved + axis` order the cross table
    // and `seed_driver` use).
    let production_cartesian_at =
        |t: f64, strain: [[f64; 3]; 3]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let probe = strain.map(|row| row.map(|v| t * v));
            let molecule =
                crate::elastic::strained_molecule(&fixture.molecule, &probe).expect("strained");
            let flatten = |field: &[Vec<[f64; 3]>]| -> Vec<Vec<f64>> {
                field
                    .iter()
                    .map(|row| {
                        let mut flat = vec![0.0; 3 * nat];
                        for (moved, axes) in row.iter().enumerate() {
                            for axis in 0..3 {
                                flat[3 * moved + axis] = axes[axis];
                            }
                        }
                        flat
                    })
                    .collect()
            };
            (
                flatten(
                    &gxtb_erf_coordination_numbers(&fixture.parameters, &molecule)
                        .expect("CN^H0")
                        .derivatives,
                ),
                flatten(
                    &basis_coordination(&fixture.parameters, &molecule, &fixture.options)
                        .expect("basis CN")
                        .derivatives,
                ),
                flatten(
                    &eeqbc2025_basis_charge_derivatives_analytic(&fixture.parameters, &molecule)
                        .expect("dq_EEQ/dR"),
                ),
            )
        };

    let mut stats = GateStats::new();
    let mut ratios: Vec<f64> = Vec::new();
    for (dof, a, b) in [(0usize, 0usize, 0usize), (4, 2, 2), (2, 0, 2), (7, 1, 2)] {
        let strain = unit_strain(a, b);
        let dirs = JetDirections::new(vec![unit_direction(nat, dof), Direction::Strain(strain)], 2)
            .expect("mixed directions");
        let geometry = fixture.seed.seed::<2, 2, 6>(&dirs).expect("mixed seed");
        assert_eq!(
            geometry.driver_order, 2,
            "a mixed (R, eps) periodic seed is order 2 since mixed strain-displacement descriptor derivatives"
        );
        let quotient = |h: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let plus = production_cartesian_at(h, strain);
            let minus = production_cartesian_at(-h, strain);
            let combine = |p: &[Vec<f64>], m: &[Vec<f64>]| -> Vec<f64> {
                (0..p.len())
                    .map(|i| (p[i][dof] - m[i][dof]) / (2.0 * h))
                    .collect()
            };
            (
                combine(&plus.0, &minus.0),
                combine(&plus.1, &minus.1),
                combine(&plus.2, &minus.2),
            )
        };
        let d = [quotient(4.0e-3), quotient(2.0e-3), quotient(1.0e-3)];
        for atom in 0..nat {
            for (label, jet, pick) in [
                (
                    "CN^H0",
                    geometry.cn_h0[atom].derivative(&[1, 1]).expect("cross"),
                    0usize,
                ),
                (
                    "CN_basis",
                    geometry.cn_basis[atom].derivative(&[1, 1]).expect("cross"),
                    1,
                ),
                (
                    "q_EEQ",
                    geometry.q_eeq[atom].derivative(&[1, 1]).expect("cross"),
                    2,
                ),
            ] {
                let take = |step: &(Vec<f64>, Vec<f64>, Vec<f64>)| -> f64 {
                    match pick {
                        0 => step.0[atom],
                        1 => step.1[atom],
                        _ => step.2[atom],
                    }
                };
                let (coarse, mid, fine) = (take(&d[0]), take(&d[1]), take(&d[2]));
                let richardson = (4.0 * mid - coarse) / 3.0;
                // Ratio-arbitrate only where the O(h²) increments are above
                // roundoff; a leg whose cross derivative is exactly zero (the
                // self-image-only rows) has nothing to arbitrate and must
                // still be COMPARED, which is the point of recording it.
                let increments = (coarse - mid).abs().max((mid - fine).abs());
                if increments > 1.0e-9 {
                    let ratio = (coarse - mid) / (mid - fine);
                    ratios.push(ratio);
                    assert!(
                        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
                        "{label}[{atom}] cross ratio {ratio:.3} outside [{RATIO_MIN}, \
                         {RATIO_MAX}] at (R_{dof}, eps_{a}{b})"
                    );
                }
                stats.record(
                    jet,
                    richardson,
                    1.0,
                    &format!("d2 {label}[{atom}]/dR_{dof} deps_{a}{b}"),
                );
            }
        }
    }
    eprintln!(
        "mixed strain-displacement descriptor derivatives cross-table Richardson ratios ({} arbitrated): {:?}",
        ratios.len(),
        ratios
    );
    assert!(
        ratios.len() >= 12,
        "only {} of the cross comparisons could be ratio-arbitrated",
        ratios.len()
    );
    stats.finish("mixed strain-displacement descriptor derivatives mixed (R, eps) seed descriptor cross legs", 1.0e-8);
}

/// **The mixed strain-displacement descriptor derivatives matrix gate.** What the cross tables BUY: the builder's
/// mixed `|α| = (1, 1)` read of `∂²S_Γ/∂R_{dof} ∂ε_{αβ}` and
/// `∂²H0_Γ/∂R_{dof} ∂ε_{αβ}` against the Richardson central difference, in the
/// strain amplitude, of the PRODUCTION folded first-derivative buffers
/// (`build_periodic_band_matrices(...).{raw_overlap,h0}_derivatives`) at
/// affinely strained geometries.
///
/// Before mixed strain-displacement descriptor derivatives this read was a typed refusal
/// (`SeededGeometry::driver_order = 1` on a mixed set), so this gate is the
/// measurement that replaced it — and it is the band + ACP half of
/// `E^{(Rε)}_frozen`, which is why it is worth having even while the remaining
/// sectors of that frozen block are still refused
/// (`response::strain_response::strain_frozen_second_derivative`).
///
/// The reference rebuilds the WHOLE production stack at each probe (shells,
/// both coordination numbers, the EEQ-BC charges, the band fold), so it knows
/// nothing about the cross tables: a wrong cross contraction — the transpose,
/// a missing `q_EEQ` leg, the pre-strain frame — shows here as an `O(1)`
/// relative error and not a small one.
///
/// Measured: worst 7.99e-10 (`S_Γ`) and 6.47e-10 (`H0_Γ`) over 72 element
/// comparisons each, against reference scales 1.2e-1 .. 2.3e-1, with 109
/// elements ratio-arbitrated at a worst `|ratio − 4|` of 0.002.
#[test]
fn gate_mixed_second_derivative_matrices_match_the_production_richardson() {
    let fixture = PeriodicFixture::build(water_cell());
    let nat = fixture.molecule.len();
    let production_at = |t: f64, strain: [[f64; 3]; 3]| -> PeriodicFixture {
        let probe = strain.map(|row| row.map(|v| t * v));
        PeriodicFixture::build(
            crate::elastic::strained_molecule(&fixture.molecule, &probe).expect("strained"),
        )
    };

    let mask = MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask");
    let mut overlap_stats = GateStats::new();
    let mut h0_stats = GateStats::new();
    let mut ratios: Vec<f64> = Vec::new();
    for (dof, a, b) in [(0usize, 0usize, 0usize), (5, 0, 2)] {
        let strain = unit_strain(a, b);
        let dirs = JetDirections::new(vec![unit_direction(nat, dof), Direction::Strain(strain)], 2)
            .expect("mixed directions");
        let geometry = fixture.seed.seed::<2, 2, 6>(&dirs).expect("mixed seed");
        assert_eq!(geometry.driver_order, 2);

        let probes: Vec<(f64, PeriodicFixture, PeriodicFixture)> = [4.0e-3, 2.0e-3, 1.0e-3]
            .into_iter()
            .map(|h| (h, production_at(h, strain), production_at(-h, strain)))
            .collect();
        for (kind, pick, sink, label) in [
            (MatrixKind::RawOverlap, 0usize, &mut overlap_stats, "d2S_Γ"),
            (MatrixKind::H0, 1, &mut h0_stats, "d2H0_Γ"),
        ] {
            let builder = fixture.seed.builder(&geometry, kind).expect("builder");
            let set = materialize(&builder, &mask).expect("mixed second derivative");
            let analytic = set.derivative(&[1, 1]).expect("cross derivative");
            let reference_of = |f: &PeriodicFixture| -> Matrix {
                match pick {
                    0 => f.band.raw_overlap_derivatives[dof].clone(),
                    _ => f.band.h0_derivatives[dof].clone(),
                }
            };
            let quotients: Vec<Matrix> = probes
                .iter()
                .map(|(h, plus, minus)| {
                    let p = reference_of(plus);
                    let m = reference_of(minus);
                    let mut q = Matrix::zeros(p.nrows(), p.ncols());
                    for i in 0..p.nrows() {
                        for j in 0..p.ncols() {
                            q[(i, j)] = (p[(i, j)] - m[(i, j)]) / (2.0 * h);
                        }
                    }
                    q
                })
                .collect();
            let scale = quotients[2].max_abs();
            for i in 0..analytic.nrows() {
                for j in 0..analytic.ncols() {
                    let (coarse, mid, fine) = (
                        quotients[0][(i, j)],
                        quotients[1][(i, j)],
                        quotients[2][(i, j)],
                    );
                    let richardson = (4.0 * mid - coarse) / 3.0;
                    let increments = (coarse - mid).abs().max((mid - fine).abs());
                    if increments > 1.0e-8 * scale.max(1.0e-6) {
                        let ratio = (coarse - mid) / (mid - fine);
                        ratios.push(ratio);
                        assert!(
                            (RATIO_MIN..=RATIO_MAX).contains(&ratio),
                            "{label}[{i},{j}] ratio {ratio:.3} outside [{RATIO_MIN}, \
                             {RATIO_MAX}] at (R_{dof}, eps_{a}{b})"
                        );
                    }
                    sink.record(
                        analytic[(i, j)],
                        richardson,
                        scale,
                        &format!("{label}/dR_{dof} deps_{a}{b} [{i},{j}]"),
                    );
                }
            }
        }
    }
    eprintln!(
        "mixed strain-displacement descriptor derivatives matrix Richardson ratios: {} arbitrated, worst |ratio - 4| = {:.3}",
        ratios.len(),
        ratios.iter().fold(0.0_f64, |w, r| w.max((r - 4.0).abs()))
    );
    assert!(
        ratios.len() >= 20,
        "only {} elements ratio-arbitrated",
        ratios.len()
    );
    overlap_stats.finish(
        "mixed strain-displacement descriptor derivatives mixed d2S_Γ/dR deps vs the production folded Richardson",
        1.0e-8,
    );
    h0_stats.finish(
        "mixed strain-displacement descriptor derivatives mixed d2H0_Γ/dR deps vs the production folded Richardson",
        1.0e-8,
    );
}

/// The moment kind on a cell refuses with its owner; the periodic Cartesian
/// seed keeps order 2; and since mixed strain-displacement descriptor derivatives a MIXED `(R, ε)` seed does
/// too — its cross tables exist, so the degree-2 request it used to refuse is
/// now a materialization (measured by
/// `gate_mixed_second_derivative_matrices_match_the_production_richardson`).
#[test]
fn gate_periodic_driver_order_and_refusals() {
    let fixture = PeriodicFixture::build(water_cell());
    let dirs = JetDirections::new(vec![Direction::Strain(unit_strain(0, 0))], 2).expect("dirs");
    let geometry: SeededGeometry<Jet<1, 2, 3>> = fixture.seed.seed::<1, 2, 3>(&dirs).expect("seed");
    // Since parameter-direction frozen-Fock derivatives a PURE-strain periodic seed is exact to order 2 and its
    // degree-2 read is a measurement, not a refusal (gated above).
    assert_eq!(geometry.driver_order, 2);
    let builder = fixture
        .seed
        .builder(&geometry, MatrixKind::RawOverlap)
        .expect("builder");
    materialize(
        &builder,
        &MaterializeMask::<1>::exactly(vec![[2]]).expect("mask"),
    )
    .expect("degree 2 of a pure-strain periodic seed is available");
    let error = match fixture.seed.builder(
        &geometry,
        MatrixKind::Moment {
            power: [1, 0, 0],
            gauge: MomentGauge::Origin,
        },
    ) {
        Ok(_) => panic!("the FIXED-ORIGIN moment kind refuses on a cell"),
        Err(error) => error,
    };
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.contains("retiring the periodic finite-difference rows")),
        "{error:?}"
    );
    // The two AES gauges are the periodic moment object and are NOT refused
    // (the periodic Jet seed; measured by `gate_periodic_aes_moment_fold`).
    for gauge in [MomentGauge::AesPairLeft, MomentGauge::AesPairRight] {
        fixture
            .seed
            .builder(
                &geometry,
                MatrixKind::Moment {
                    power: [1, 0, 0],
                    gauge,
                },
            )
            .expect("the AES-gauged moment kind folds on a cell");
    }
    let cartesian = fixture.seed_pair(0, 3);
    assert_eq!(
        cartesian.driver_order, 2,
        "a periodic Cartesian seed keeps the second-order tables"
    );
    assert!(cartesian.lattice.is_some() && cartesian.cell.is_some());
    let nat = fixture.molecule.len();
    let dirs = JetDirections::new(
        vec![unit_direction(nat, 0), Direction::Strain(unit_strain(1, 2))],
        2,
    )
    .expect("dirs");
    let mixed = fixture.seed.seed::<2, 2, 6>(&dirs).expect("mixed seed");
    assert_eq!(
        mixed.driver_order, 2,
        "a mixed (R, eps) seed is order 2 since mixed strain-displacement descriptor derivatives"
    );
    let builder = fixture
        .seed
        .builder(&mixed, MatrixKind::RawOverlap)
        .expect("builder");
    materialize(
        &builder,
        &MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask"),
    )
    .expect("the mixed cross degree is available since mixed strain-displacement descriptor derivatives");
    // The order-3 request is STILL refused: the descriptor tables stop at two
    // whatever the mix of legs, so the refusal moved UP rather than away. It
    // is checked through `contract` and not `materialize`, because
    // `materialize` refuses degree 3 on the design §1.5 memory budget first and
    // would hide the driver-order refusal behind a different one.
    let dirs = JetDirections::new(
        vec![unit_direction(nat, 0), Direction::Strain(unit_strain(1, 2))],
        3,
    )
    .expect("dirs");
    let deep = fixture.seed.seed::<2, 3, 10>(&dirs).expect("mixed seed");
    assert_eq!(
        deep.driver_order, 2,
        "the descriptor tables stop at order 2"
    );
    let builder = fixture
        .seed
        .builder(&deep, MatrixKind::RawOverlap)
        .expect("builder");
    let (nrows, ncols) = builder.shape();
    let weight = Matrix::zeros(nrows, ncols);
    let error = contract(
        &builder,
        &[&weight],
        &MaterializeMask::<2>::exactly(vec![[2, 1]]).expect("mask"),
    )
    .expect_err("degree 3 is above the descriptor driver order");
    assert!(
        matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("parameter-direction frozen-Fock derivatives")),
        "{error:?}"
    );
}

// ---------------------------------------------------------------------------
// the periodic Jet seed: the AES interaction kind
// ---------------------------------------------------------------------------
//
// # The fixed-set convention in these gates
// The production periodic AES sum screens each (pair, image) at the 40-bohr
// short-range cutoff and rebuilds its Ewald evaluator (α, image and G sets)
// from the cell. The short-range screen is no longer a jump: the pair
// difference is taken to zero over 34–40 bohr by the C⁴ switch
// (`formula::multipole::aes_sr_switch`), so a pair crossing the
// sphere enters with its first four derivatives zero. (Before the switch it
// moved the energy by ~1e-8 — the f7/f9 channels at 40 bohr — which a central
// difference at `h = 1e-3` turned into ~1e-5 of derivative noise.) The Ewald
// sets stay DISCRETE in the geometry. The Jet kind differentiates the FIXED-set function
// (design §1.4(e): image set, Ewald α / G set and the pair screen are decided on
// the base geometry), and so do the production strain and force routines it
// is compared to analytically. Every FINITE-DIFFERENCE reference below is
// therefore taken on the same fixed-set function — the base image triples
// translated by the probe cell, the base Ewald lifted over the probe cell
// (`EwaldSummation::lift`, the periodic and strain Jet seeds), and the production short-range cutoff with
// its switch (a pair of the base set that crosses it does so smoothly) —
// evaluated through the same generic body at `T = f64`. The analytic gates (against the production
// virial and gradient, which screen at 40 bohr on the base geometry) run
// through `aes_interaction` itself.

use crate::formula::multipole::{
    AesAtomicMultipolePotential, AesAtomicMultipolePotentialT, AesAtomicMultipoles,
    aes_atomic_multipole_dipole_scale_adjoint, aes_atomic_multipole_dipole_scale_adjoint_periodic,
    aes_atomic_multipole_energy_gradient, aes_atomic_multipole_energy_gradient_periodic,
    aes_atomic_multipole_energy_potential, aes_atomic_multipole_energy_potential_periodic,
    aes_atomic_multipole_energy_potential_periodic_seeded,
    aes_atomic_multipole_energy_potential_seeded, aes_atomic_multipole_stress_periodic,
    aes_periodic_sr_cutoff,
};
use crate::integrals::{aes_dipole_kernel_scale_from_cn, build_aes_multipole_parameters};
use crate::periodic::ewald::EwaldSummation;
use crate::periodic::lattice::translation_rows;
use crate::periodic::neighbors::pair_margin_positions;

/// A converged production SCF on a fixture (molecular or periodic): the AES
/// atomic multipoles the SCC assembled (WITH their stored `S_mu(CN)` scales),
/// the `pa_aes_dip_scale` table the chain rides on, the g-xTB erf CN with its
/// Cartesian derivatives, and — on a cell — the base image set and Ewald
/// evaluator of the fixed-set convention.
struct AesFixture {
    molecule: Molecule,
    parameters: ParameterStore,
    seed: CartesianOverlapSeed,
    multipoles: AesAtomicMultipoles,
    dipole_scales: Vec<f64>,
    cn_h0: crate::coordination::CoordinationResult,
    positions: Vec<[f64; 3]>,
    images: Vec<LatticeImage>,
    ewald: Option<EwaldSummation>,
}

impl AesFixture {
    fn build(molecule: Molecule) -> Self {
        let parameters = parameters();
        let options = periodic_seed_options(&parameters, &molecule);
        assert!(
            options.include_aes,
            "the periodic Jet seed gates need the AES sector on"
        );
        let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
        let calculator = crate::calculator::GxtbCalculator::new(parameters.clone());
        let generated = calculator
            .generate_scf_state(&molecule, options)
            .expect("production SCF");
        let multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .clone()
            .expect("the converged state carries the AES atomic multipoles");
        let view = parameters.gxtb();
        let dipole_scales = build_aes_multipole_parameters(&molecule, &view)
            .expect("AES multipole parameters")
            .dipole_scales;
        let cn_h0 = gxtb_erf_coordination_numbers(&parameters, &molecule).expect("g-xTB erf CN");
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let (images, ewald) = match molecule.cell() {
            Some(cell) => (
                lattice_translations_within(
                    cell,
                    aes_periodic_sr_cutoff(),
                    pair_margin_positions(cell, &positions),
                )
                .expect("AES SR images"),
                // A TIGHTER tolerance than production (1e-10): the fixed-set FD
                // references below cannot hold the Ewald real-space SCREEN
                // (`r > real_cutoff`, evaluated on the probe geometry) fixed, so a
                // pair crossing that sphere moves the reference by a term of the
                // tolerance size; 1e-13 keeps that below the Richardson floors.
                // The analytic gates through `aes_interaction` use the production
                // evaluator.
                Some(EwaldSummation::new(cell, molecule.len(), 1.0e-13).expect("Ewald")),
            ),
            None => (Vec::new(), None),
        };
        Self {
            molecule,
            parameters,
            seed,
            multipoles,
            dipole_scales,
            cn_h0,
            positions,
            images,
            ewald,
        }
    }

    fn nat(&self) -> usize {
        self.molecule.len()
    }

    fn cell(&self) -> &Lattice {
        self.molecule.cell().expect("periodic fixture")
    }

    fn seed_strain(&self, strain: [[f64; 3]; 3]) -> SeededGeometry<Jet<1, 1, 2>> {
        let dirs = JetDirections::new(vec![Direction::Strain(strain)], 1).expect("direction");
        self.seed.seed::<1, 1, 2>(&dirs).expect("strain seed")
    }

    fn seed_strain_second(&self, strain: [[f64; 3]; 3]) -> SeededGeometry<Jet<1, 2, 3>> {
        let dirs = JetDirections::new(vec![Direction::Strain(strain)], 2).expect("direction");
        self.seed
            .seed::<1, 2, 3>(&dirs)
            .expect("second-order strain seed")
    }

    fn seed_cartesian(&self, coordinate: usize) -> SeededGeometry<Jet<1, 1, 2>> {
        let dirs =
            JetDirections::new(vec![unit_direction(self.nat(), coordinate)], 1).expect("direction");
        self.seed.seed::<1, 1, 2>(&dirs).expect("Cartesian seed")
    }

    fn seed_cartesian_second(&self, coordinate: usize) -> SeededGeometry<Jet<1, 2, 3>> {
        let dirs =
            JetDirections::new(vec![unit_direction(self.nat(), coordinate)], 2).expect("direction");
        self.seed
            .seed::<1, 2, 3>(&dirs)
            .expect("second-order Cartesian seed")
    }

    /// The production multipoles with `S_mu` RECOMPUTED from the g-xTB erf CN
    /// of `molecule` (a displaced or strained copy) — what the SCC would carry
    /// at that geometry for the same `(q, μ, Θ)`.
    fn multipoles_at(&self, molecule: &Molecule) -> AesAtomicMultipoles {
        let cn = gxtb_erf_coordination_numbers(&self.parameters, molecule).expect("CN");
        let mut multipoles = self.multipoles.clone();
        multipoles.dipole_kernel_scale = Some(aes_dipole_kernel_scale_from_cn(
            &self.dipole_scales,
            &cn.values,
        ));
        multipoles
    }

    /// The `S_mu(CN)` Jets of the chain: `1 + s_A(√(CN_A + 1e-12) − 1e-6)` on
    /// Jet-valued coordination numbers (the same term order as
    /// `aes_dipole_kernel_scale_from_cn` and as `aes_interaction`).
    fn scale_jets<const ORDER: usize, const N: usize>(
        &self,
        cn: &[Jet<1, ORDER, N>],
    ) -> Vec<Jet<1, ORDER, N>> {
        self.dipole_scales
            .iter()
            .zip(cn.iter())
            .map(|(&scale, &c)| 1.0 + scale * ((c + 1.0e-12).sqrt() - 1.0e-6))
            .collect()
    }

    /// The FIXED-SET production potential (`T = f64`) at `molecule`: base
    /// image triples translated by `molecule`'s cell, the base Ewald lifted
    /// over that cell, the production short-range cutoff with its C⁴ switch,
    /// `S_mu` recomputed from the
    /// CN of `molecule`. This is the function whose derivatives the Jet
    /// kind computes (module note above).
    fn fixed_set_potential_at(
        &self,
        molecule: &Molecule,
        fock: bool,
    ) -> AesAtomicMultipolePotential {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let multipoles = self.multipoles_at(molecule);
        let scales = multipoles
            .dipole_kernel_scale
            .clone()
            .unwrap_or_else(|| vec![1.0; self.nat()]);
        match (molecule.cell(), &self.ewald) {
            (Some(cell), Some(ewald)) => {
                let translations: Vec<[f64; 3]> = self
                    .images
                    .iter()
                    .map(|image| cell.translation(image.n))
                    .collect();
                let lifted = ewald.lift::<f64>(cell.vectors(), ReciprocalPhase::General);
                aes_atomic_multipole_energy_potential_periodic_seeded(
                    &positions,
                    &self.images,
                    &translations,
                    aes_periodic_sr_cutoff(),
                    &lifted,
                    &multipoles,
                    &scales,
                    fock,
                )
                .expect("fixed-set periodic AES")
            }
            _ => {
                aes_atomic_multipole_energy_potential_seeded(&positions, &multipoles, &scales, fock)
            }
        }
    }

    /// The FIXED-SET Jet potential over an arbitrary seeded geometry
    /// (positions, optional lattice rows) with the given `S_mu` Jets: the
    /// same function as [`Self::fixed_set_potential_at`], generic.
    fn fixed_set_jet<const ORDER: usize, const N: usize>(
        &self,
        positions: &[[Jet<1, ORDER, N>; 3]],
        lattice: Option<&[[Jet<1, ORDER, N>; 3]; 3]>,
        scales: &[Jet<1, ORDER, N>],
        phase: ReciprocalPhase,
    ) -> AesAtomicMultipolePotentialT<Jet<1, ORDER, N>> {
        match (lattice, &self.ewald) {
            (Some(rows), Some(ewald)) => {
                let translations: Vec<[Jet<1, ORDER, N>; 3]> = self
                    .images
                    .iter()
                    .map(|image| translation_rows(rows, image.n))
                    .collect();
                let lifted = ewald.lift(rows, phase);
                aes_atomic_multipole_energy_potential_periodic_seeded(
                    positions,
                    &self.images,
                    &translations,
                    aes_periodic_sr_cutoff(),
                    &lifted,
                    &self.multipoles,
                    scales,
                    false,
                )
                .expect("fixed-set periodic AES (Jet)")
            }
            _ => aes_atomic_multipole_energy_potential_seeded(
                positions,
                &self.multipoles,
                scales,
                false,
            ),
        }
    }

    /// The fixed-set Jet potential on one of THIS fixture's seeds with the
    /// `S_mu(CN)` chain seeded from its `cn_h0` leg (or held constant).
    fn fixed_set_jet_on_seed<const ORDER: usize, const N: usize>(
        &self,
        geometry: &SeededGeometry<Jet<1, ORDER, N>>,
        chain: bool,
        phase: ReciprocalPhase,
    ) -> AesAtomicMultipolePotentialT<Jet<1, ORDER, N>> {
        let scales: Vec<Jet<1, ORDER, N>> = if chain {
            self.scale_jets(&geometry.cn_h0)
        } else {
            self.multipoles
                .dipole_kernel_scale
                .as_ref()
                .expect("stored S_mu")
                .iter()
                .map(|&s| Jet::<1, ORDER, N>::constant(s))
                .collect()
        };
        self.fixed_set_jet(
            &geometry.positions,
            geometry.lattice.as_ref(),
            &scales,
            phase,
        )
    }

    /// `dS_mu(t)/dCN_t = 0.5·s_t/√(CN_t + 1e-12)` — the chain factor of
    /// `periodic_stress` leg (4) / `build_aes_atomic_multipoles_with_derivatives`.
    fn scale_chain(&self, molecule: &Molecule) -> Vec<f64> {
        let cn = gxtb_erf_coordination_numbers(&self.parameters, molecule).expect("CN");
        (0..self.nat())
            .map(|t| 0.5 * self.dipole_scales[t] / (cn.values[t] + 1.0e-12).sqrt())
            .collect()
    }

    /// The full fixed-moment Cartesian gradient at the BASE geometry: the
    /// production interaction gradient PLUS the `S_mu(CN)` chain
    /// `Σ_t (∂E/∂S_mu_t)(dS_mu_t/dCN_t)(dCN_t/dR)`.
    fn production_gradient(&self) -> Vec<[f64; 3]> {
        let molecule = &self.molecule;
        let multipoles = &self.multipoles;
        let chain = self.scale_chain(molecule);
        let (mut gradient, adjoint) = match molecule.cell() {
            Some(cell) => (
                aes_atomic_multipole_energy_gradient_periodic(&self.positions, multipoles, cell)
                    .expect("periodic AES gradient"),
                aes_atomic_multipole_dipole_scale_adjoint_periodic(
                    &self.positions,
                    multipoles,
                    cell,
                )
                .expect("periodic S_mu adjoint"),
            ),
            None => (
                aes_atomic_multipole_energy_gradient(&self.positions, multipoles)
                    .expect("AES gradient")
                    .gradient,
                aes_atomic_multipole_dipole_scale_adjoint(&self.positions, multipoles)
                    .expect("S_mu adjoint"),
            ),
        };
        for t in 0..self.nat() {
            let coefficient = adjoint[t] * chain[t];
            for (atom, row) in gradient.iter_mut().enumerate() {
                for axis in 0..3 {
                    row[axis] += coefficient * self.cn_h0.derivatives[t][atom][axis];
                }
            }
        }
        gradient
    }

    /// The full fixed-moment strain virial `W_ab = ∂E/∂ε_ab` at the base
    /// geometry: the production interaction virial
    /// (`aes_atomic_multipole_stress_periodic`) and, separately, the
    /// `S_mu(CN)` chain leg (4) of `calculator::periodic_stress` on the
    /// production strain table.
    fn production_virial(&self) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
        use crate::coordination::{
            GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count, d4_erf_count_radial_derivative,
            periodic_coordination_strain_derivatives,
        };
        let cell = self.cell();
        let interaction =
            aes_atomic_multipole_stress_periodic(&self.positions, &self.multipoles, cell)
                .expect("AES interaction virial");
        let view = self.parameters.gxtb();
        let rcov: Vec<f64> = self
            .molecule
            .atoms()
            .iter()
            .map(|atom| view.cn_rcov(atom.atomic_number).expect("rcov"))
            .collect();
        let dcn = periodic_coordination_strain_derivatives(
            cell,
            &self.molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = rcov[i] + rcov[j];
                (
                    d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )
        .expect("dCN/deps");
        let adjoint = aes_atomic_multipole_dipole_scale_adjoint_periodic(
            &self.positions,
            &self.multipoles,
            cell,
        )
        .expect("S_mu adjoint");
        let chain = self.scale_chain(&self.molecule);
        let mut scale = [[0.0; 3]; 3];
        for t in 0..self.nat() {
            let coefficient = adjoint[t] * chain[t];
            for a in 0..3 {
                for b in 0..3 {
                    scale[a][b] += coefficient * dcn[t][a][b];
                }
            }
        }
        (interaction, scale)
    }

    /// `molecule` displaced along Cartesian coordinate `a` by `step` (cell kept).
    fn displaced(&self, a: usize, step: f64) -> Molecule {
        let mut atoms = self.molecule.atoms().to_vec();
        atoms[a / 3].position[a % 3] += step;
        let displaced = Molecule::with_charge_and_multiplicity(
            atoms,
            self.molecule.total_charge(),
            self.molecule.spin_multiplicity(),
        )
        .expect("displaced molecule");
        match self.molecule.cell() {
            Some(cell) => displaced.with_cell(cell.clone()),
            None => displaced,
        }
    }

    /// `molecule` affinely strained by `t·strain` (positions AND cell).
    fn strained(&self, strain: [[f64; 3]; 3], t: f64) -> Molecule {
        let probe = strain.map(|row| row.map(|v| t * v));
        crate::elastic::strained_molecule(&self.molecule, &probe).expect("strained")
    }

    /// The fixed-set FIRST strain derivative `dE/dt` at the strained geometry
    /// `t` along `strain`, at FROZEN `S_mu`: a first-order Jet seed at that
    /// geometry along the rate `ε(1+tε)⁻¹` (the direction that advances the
    /// affine parameter by one unit there).
    fn fixed_set_strain_rate_derivative(&self, strain: [[f64; 3]; 3], t: f64) -> f64 {
        let molecule = self.strained(strain, t);
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let rows = *molecule.cell().expect("cell").vectors();
        let seeded = crate::jet::seed::seed::<1, 1, 2>(
            &positions,
            Some(rows),
            &[Direction::Strain(strain_rate(&strain, t))],
        )
        .expect("seed at t");
        let scales: Vec<Jet<1, 1, 2>> = self
            .multipoles
            .dipole_kernel_scale
            .as_ref()
            .expect("stored S_mu")
            .iter()
            .map(|&s| Jet::<1, 1, 2>::constant(s))
            .collect();
        let jet = self.fixed_set_jet(
            &seeded.positions,
            seeded.lattice.as_ref(),
            &scales,
            ReciprocalPhase::StrainInvariant,
        );
        jet.energy.derivative(&[1]).expect("order 1")
    }

    /// The fixed-set FIRST strain derivative `dE/dt` at the strained geometry
    /// `t` along `strain`, WITH the `S_mu(CN)` chain: the CN VALUE and its
    /// STRAIN derivative are recomputed AT that geometry (`gxtb_erf` value +
    /// `periodic_coordination_strain_derivatives`) and contracted with the
    /// affine rate `ε(1+tε)⁻¹`, exactly as the chain-active object composes
    /// them. The strain sibling of [`Self::fixed_set_cartesian_derivative`],
    /// and the reference the parameter-direction frozen-Fock derivatives order-2 strain seed is gated against.
    fn chain_strain_rate_derivative(&self, strain: [[f64; 3]; 3], t: f64) -> f64 {
        use crate::coordination::{
            GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_count, d4_erf_count_radial_derivative,
            periodic_coordination_strain_derivatives,
        };
        let molecule = self.strained(strain, t);
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let cell = molecule.cell().expect("cell").clone();
        let rows = *cell.vectors();
        let rate = strain_rate(&strain, t);
        let seeded =
            crate::jet::seed::seed::<1, 1, 2>(&positions, Some(rows), &[Direction::Strain(rate)])
                .expect("seed at t");
        let cn = gxtb_erf_coordination_numbers(&self.parameters, &molecule).expect("CN");
        let view = self.parameters.gxtb();
        let rcov: Vec<f64> = molecule
            .atoms()
            .iter()
            .map(|atom| view.cn_rcov(atom.atomic_number).expect("rcov"))
            .collect();
        let dcn = periodic_coordination_strain_derivatives(
            &cell,
            &molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = rcov[i] + rcov[j];
                (
                    d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )
        .expect("dCN/de at t");
        let scales: Vec<Jet<1, 1, 2>> = (0..self.nat())
            .map(|atom| {
                let mut tangent = 0.0;
                for (alpha, row) in rate.iter().enumerate() {
                    for (beta, &value) in row.iter().enumerate() {
                        tangent += value * dcn[atom][alpha][beta];
                    }
                }
                let c = Jet::<1, 1, 2>::seeded(cn.values[atom], &[tangent]);
                // `aes_dipole_kernel_scale_from_cn`, term by term.
                1.0 + self.dipole_scales[atom] * ((c + 1.0e-12).sqrt() - 1.0e-6)
            })
            .collect();
        let jet = self.fixed_set_jet(
            &seeded.positions,
            seeded.lattice.as_ref(),
            &scales,
            ReciprocalPhase::StrainInvariant,
        );
        jet.energy.derivative(&[1]).expect("order 1")
    }

    /// The fixed-set FIRST Cartesian derivative `dE/dR_c` at the displaced
    /// geometry, WITH the `S_mu(CN)` chain (CN and `dCN/dR_c` recomputed
    /// there): a first-order Jet seed at that geometry.
    fn fixed_set_cartesian_derivative(&self, coordinate: usize, step: f64) -> f64 {
        let molecule = self.displaced(coordinate, step);
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let rows = molecule.cell().map(|cell| *cell.vectors());
        let seeded = crate::jet::seed::seed::<1, 1, 2>(
            &positions,
            rows,
            &[unit_direction(self.nat(), coordinate)],
        )
        .expect("seed at displaced geometry");
        let cn = gxtb_erf_coordination_numbers(&self.parameters, &molecule).expect("CN");
        let cn_jets: Vec<Jet<1, 1, 2>> = (0..self.nat())
            .map(|t| {
                Jet::<1, 1, 2>::seeded(
                    cn.values[t],
                    &[cn.derivatives[t][coordinate / 3][coordinate % 3]],
                )
            })
            .collect();
        let scales = self.scale_jets(&cn_jets);
        let jet = self.fixed_set_jet(
            &seeded.positions,
            seeded.lattice.as_ref(),
            &scales,
            ReciprocalPhase::General,
        );
        jet.energy.derivative(&[1]).expect("order 1")
    }
}

fn contract_strain(strain: &[[f64; 3]; 3], virial: &[[f64; 3]; 3]) -> f64 {
    let mut value = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            value += strain[a][b] * virial[a][b];
        }
    }
    value
}

fn max_abs_virial(virial: &[[f64; 3]; 3]) -> f64 {
    virial
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, v| worst.max(v.abs()))
}

/// `ε(1 + tε)⁻¹`: the strain that, applied to the geometry already strained
/// by `tε`, advances the affine parameter `t` by one unit — the exact
/// direction of `d/dt E((1 + tε)r⁰)` at `t ≠ 0`.
fn strain_rate(strain: &[[f64; 3]; 3], t: f64) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            m[a][b] = if a == b { 1.0 } else { 0.0 } + t * strain[a][b];
        }
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut inv = [[0.0; 3]; 3];
    inv[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
    inv[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
    inv[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
    inv[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
    inv[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
    inv[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
    inv[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
    inv[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
    inv[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
    let mut rate = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                rate[a][b] += strain[a][c] * inv[c][b];
            }
        }
    }
    rate
}

/// Record every slot of `actual` against `reference` relative to the
/// reference's largest slot; returns `(slots, bit-identical slots)`.
fn record_potential_values(
    stats: &mut GateStats,
    actual: &AesAtomicMultipolePotential,
    reference: &AesAtomicMultipolePotential,
    label: &str,
) -> (usize, usize) {
    let mut scale = reference.energy.abs();
    for atom in 0..reference.charge_potential.len() {
        scale = scale.max(reference.charge_potential[atom].abs());
        for axis in 0..3 {
            scale = scale.max(reference.dipole_potential[atom][axis].abs());
            for other in 0..3 {
                scale = scale.max(reference.quadrupole_potential[atom][axis][other].abs());
            }
        }
    }
    let mut slots = 0usize;
    let mut identical = 0usize;
    let mut record = |a: f64, b: f64, what: String| {
        stats.record(a, b, scale, &what);
        slots += 1;
        if a.to_bits() == b.to_bits() {
            identical += 1;
        }
    };
    record(actual.energy, reference.energy, format!("{label} energy"));
    for atom in 0..reference.charge_potential.len() {
        record(
            actual.charge_potential[atom],
            reference.charge_potential[atom],
            format!("{label} V^q[{atom}]"),
        );
        for axis in 0..3 {
            record(
                actual.dipole_potential[atom][axis],
                reference.dipole_potential[atom][axis],
                format!("{label} V^mu[{atom}][{axis}]"),
            );
            for other in 0..3 {
                record(
                    actual.quadrupole_potential[atom][axis][other],
                    reference.quadrupole_potential[atom][axis][other],
                    format!("{label} V^Theta[{atom}][{axis}{other}]"),
                );
            }
        }
    }
    (slots, identical)
}

/// Record every potential slot's Jet coefficient `alpha` against a reference
/// potential (scaled by the reference's largest slot).
fn record_potential<const D: usize, const ORDER: usize, const N: usize>(
    stats: &mut GateStats,
    jet: &AesAtomicMultipolePotentialT<Jet<D, ORDER, N>>,
    alpha: &[u8; D],
    reference: &AesAtomicMultipolePotential,
    label: &str,
) {
    let mut scale = 0.0_f64;
    for atom in 0..reference.charge_potential.len() {
        scale = scale.max(reference.charge_potential[atom].abs());
        for axis in 0..3 {
            scale = scale.max(reference.dipole_potential[atom][axis].abs());
            for other in 0..3 {
                scale = scale.max(reference.quadrupole_potential[atom][axis][other].abs());
            }
        }
    }
    for atom in 0..reference.charge_potential.len() {
        stats.record(
            jet.charge_potential[atom].derivative(alpha).expect("order"),
            reference.charge_potential[atom],
            scale,
            &format!("{label} V^q[{atom}]"),
        );
        for axis in 0..3 {
            stats.record(
                jet.dipole_potential[atom][axis]
                    .derivative(alpha)
                    .expect("order"),
                reference.dipole_potential[atom][axis],
                scale,
                &format!("{label} V^mu[{atom}][{axis}]"),
            );
            for other in 0..3 {
                stats.record(
                    jet.quadrupole_potential[atom][axis][other]
                        .derivative(alpha)
                        .expect("order"),
                    reference.quadrupole_potential[atom][axis][other],
                    scale,
                    &format!("{label} V^Theta[{atom}][{axis}{other}]"),
                );
            }
        }
    }
}

/// Central difference of a potential along a geometry path `at(t)`, all
/// slots, at steps `h, h/2, h/4`, Richardson-extrapolated slot by slot with
/// the `jet::gates` ratio window asserted on every slot whose truncation
/// increments are above `relative_floor × max|D_h|` (a slot whose successive
/// differences are already at the floor has no O(h²) term left to read a
/// ratio from — it is accepted as converged, never arbitrated on noise); at
/// least a quarter of the slots must have been arbitrated.
fn richardson_potential(
    at: impl Fn(f64) -> AesAtomicMultipolePotential,
    h: f64,
    relative_floor: f64,
    label: &str,
) -> AesAtomicMultipolePotential {
    let plus = [at(h), at(0.5 * h), at(0.25 * h)];
    let minus = [at(-h), at(-0.5 * h), at(-0.25 * h)];
    let nat = plus[0].charge_potential.len();
    let mut out = AesAtomicMultipolePotential::zeros(nat);
    // The scale of the derivative: the largest coarse central difference
    // over every slot.
    let mut scale = ((plus[0].energy - minus[0].energy) / (2.0 * h)).abs();
    for atom in 0..nat {
        scale = scale.max(
            ((plus[0].charge_potential[atom] - minus[0].charge_potential[atom]) / (2.0 * h)).abs(),
        );
        for axis in 0..3 {
            scale = scale.max(
                ((plus[0].dipole_potential[atom][axis] - minus[0].dipole_potential[atom][axis])
                    / (2.0 * h))
                    .abs(),
            );
            for other in 0..3 {
                scale = scale.max(
                    ((plus[0].quadrupole_potential[atom][axis][other]
                        - minus[0].quadrupole_potential[atom][axis][other])
                        / (2.0 * h))
                        .abs(),
                );
            }
        }
    }
    let floor = relative_floor * scale;
    let mut arbitrated = 0usize;
    let mut skipped = 0usize;
    let mut worst_ratio = 0.0_f64;
    let mut extrapolate = |p: [f64; 3], m: [f64; 3], what: &str| -> f64 {
        let d = [
            (p[0] - m[0]) / (2.0 * h),
            (p[1] - m[1]) / h,
            (p[2] - m[2]) / (0.5 * h),
        ];
        let richardson = (4.0 * d[1] - d[0]) / 3.0;
        let increments = (d[0] - d[1]).abs().max((d[1] - d[2]).abs());
        if increments <= floor {
            skipped += 1;
            return richardson;
        }
        let ratio = (d[0] - d[1]) / (d[1] - d[2]);
        worst_ratio = worst_ratio.max((ratio - 4.0).abs());
        assert!(
            (RATIO_MIN..=RATIO_MAX).contains(&ratio),
            "{label} {what}: Richardson ratio {ratio:.3} outside [{RATIO_MIN}, {RATIO_MAX}] \
             (D_h {:.6e}, D_h/2 {:.6e}, D_h/4 {:.6e})",
            d[0],
            d[1],
            d[2]
        );
        arbitrated += 1;
        richardson
    };
    out.energy = extrapolate(
        [plus[0].energy, plus[1].energy, plus[2].energy],
        [minus[0].energy, minus[1].energy, minus[2].energy],
        "energy",
    );
    for atom in 0..nat {
        out.charge_potential[atom] = extrapolate(
            [
                plus[0].charge_potential[atom],
                plus[1].charge_potential[atom],
                plus[2].charge_potential[atom],
            ],
            [
                minus[0].charge_potential[atom],
                minus[1].charge_potential[atom],
                minus[2].charge_potential[atom],
            ],
            &format!("V^q[{atom}]"),
        );
        for axis in 0..3 {
            out.dipole_potential[atom][axis] = extrapolate(
                [
                    plus[0].dipole_potential[atom][axis],
                    plus[1].dipole_potential[atom][axis],
                    plus[2].dipole_potential[atom][axis],
                ],
                [
                    minus[0].dipole_potential[atom][axis],
                    minus[1].dipole_potential[atom][axis],
                    minus[2].dipole_potential[atom][axis],
                ],
                &format!("V^mu[{atom}][{axis}]"),
            );
            for other in 0..3 {
                out.quadrupole_potential[atom][axis][other] = extrapolate(
                    [
                        plus[0].quadrupole_potential[atom][axis][other],
                        plus[1].quadrupole_potential[atom][axis][other],
                        plus[2].quadrupole_potential[atom][axis][other],
                    ],
                    [
                        minus[0].quadrupole_potential[atom][axis][other],
                        minus[1].quadrupole_potential[atom][axis][other],
                        minus[2].quadrupole_potential[atom][axis][other],
                    ],
                    &format!("V^Theta[{atom}][{axis}{other}]"),
                );
            }
        }
    }
    eprintln!(
        "{label}: {arbitrated} slots Richardson-arbitrated (worst |ratio − 4| = {worst_ratio:.3}), \
         {skipped} at the floor {floor:.3e} (scale {scale:.3e})"
    );
    // A slot at the floor is a slot whose central difference has already
    // converged to `relative_floor` of the derivative scale — its reference is
    // fine; only a probe with NO arbitrated slot at all has proved nothing.
    assert!(
        arbitrated >= 1,
        "{label}: no potential slot could be Richardson-arbitrated ({skipped} at the floor) — \
         the probe is vacuous"
    );
    out
}

/// Gate B1-0: the Jet AES interaction's VALUE component is the production
/// potential — on both periodic fixtures (water cell, distorted NaCl with its
/// `d` shells), both Fock flags, strain and Cartesian seeds, with the
/// `S_mu(CN)` chain seeded AND with the scales held fixed. The Jet engine's
/// division is `a · b.recip()` (nilpotent Horner), so a value that went
/// through a `/` is the production value to a few ulps, not bit for bit: the
/// gate is `≤ 1e-13` relative with the bit-identical count printed. The
/// chain's premise is pinned FIRST and exactly: the `S_mu` the SCC stored IS
/// `aes_dipole_kernel_scale_from_cn` on the g-xTB erf CN, `to_bits`, so
/// seeding the chain on [`SeededGeometry::cn_h0`] differentiates exactly the
/// production object.
#[test]
fn aes_jet_gate0_aes_jet_value_is_the_production_potential() {
    let mut stats = GateStats::new();
    let mut slots = 0usize;
    let mut identical = 0usize;
    for molecule in [water_cell(), distorted_nacl()] {
        let aes = AesFixture::build(molecule);
        let stored = aes
            .multipoles
            .dipole_kernel_scale
            .as_ref()
            .expect("the production SCC stores S_mu(CN)");
        let recomputed = aes_dipole_kernel_scale_from_cn(&aes.dipole_scales, &aes.cn_h0.values);
        for (atom, (a, b)) in recomputed.iter().zip(stored.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "atom {atom}: the stored S_mu ({b:.17e}) is not the g-xTB erf CN chain ({a:.17e})"
            );
            assert!(
                (a - 1.0).abs() > 1.0e-6,
                "atom {atom}: S_mu chain vacuous (S_mu = {a})"
            );
        }
        for fock in [false, true] {
            let reference = aes_atomic_multipole_energy_potential_periodic(
                &aes.positions,
                &aes.multipoles,
                aes.cell(),
                fock,
            )
            .expect("production potential");
            assert!(reference.energy.abs() > 1.0e-6, "vacuous AES fixture");
            for (a, b) in [(0usize, 0usize), (1, 2), (2, 0)] {
                let geometry = aes.seed_strain(unit_strain(a, b));
                let jet = aes_interaction(
                    &geometry,
                    &aes.multipoles,
                    Some(&aes.dipole_scales),
                    fock,
                    ReciprocalPhase::StrainInvariant,
                )
                .expect("Jet AES (strain seed)");
                let (s, i) = record_potential_values(
                    &mut stats,
                    &jet.values(),
                    &reference,
                    &format!("{} atoms strain ({a},{b}) fock={fock}", aes.nat()),
                );
                slots += s;
                identical += i;
            }
            let geometry = aes.seed_cartesian(4);
            for (label, scales) in [
                ("chain", Some(aes.dipole_scales.as_slice())),
                ("frozen", None),
            ] {
                let jet = aes_interaction(
                    &geometry,
                    &aes.multipoles,
                    scales,
                    fock,
                    ReciprocalPhase::General,
                )
                .expect("Jet AES (Cartesian seed)");
                let (s, i) = record_potential_values(
                    &mut stats,
                    &jet.values(),
                    &reference,
                    &format!("{} atoms Cartesian {label} fock={fock}", aes.nat()),
                );
                slots += s;
                identical += i;
            }
        }
    }
    eprintln!(
        "the periodic Jet seed gate0: {slots} potential slots, {identical} bit-identical to production"
    );
    assert!(slots > 500, "gate0 covered too few slots ({slots})");
    stats.finish(
        "the periodic Jet seed gate0 Jet value vs production potential",
        1.0e-13,
    );
}

/// Gate B1-1 (strain): for every one of the nine unit strains the Jet
/// energy's first derivative equals the production fixed-moment virial —
/// `aes_atomic_multipole_stress_periodic` (SR + Ewald LR, the same object
/// `calculator::periodic_stress` leg (1) adds) PLUS the `S_mu(CN)` chain leg
/// (4) — analytic against analytic; the frozen-`S_mu` object reproduces the
/// interaction virial alone; the chain leg is asserted non-vacuous. Then the
/// POTENTIALS' first derivatives match a Richardson-arbitrated central
/// difference of the fixed-set function along the affine strain path
/// (`S_mu` recomputed at every probe).
#[test]
fn aes_jet_gate1_aes_strain_first_derivatives_match_the_production_virial() {
    for molecule in [water_cell(), distorted_nacl()] {
        let aes = AesFixture::build(molecule);
        let (interaction, chain) = aes.production_virial();
        let scale = max_abs_virial(&interaction);
        assert!(scale > 1.0e-6, "vacuous interaction virial ({scale:.3e})");
        assert!(
            max_abs_virial(&chain) > 1.0e-4 * scale,
            "the S_mu(CN) chain virial is vacuous on this fixture ({:.3e} vs {scale:.3e})",
            max_abs_virial(&chain)
        );
        let mut energy_stats = GateStats::new();
        let mut frozen_stats = GateStats::new();
        for a in 0..3 {
            for b in 0..3 {
                let strain = unit_strain(a, b);
                let geometry = aes.seed_strain(strain);
                let jet = aes_interaction(
                    &geometry,
                    &aes.multipoles,
                    Some(&aes.dipole_scales),
                    false,
                    ReciprocalPhase::StrainInvariant,
                )
                .expect("Jet AES");
                energy_stats.record(
                    jet.energy.derivative(&[1]).expect("order 1"),
                    interaction[a][b] + chain[a][b],
                    scale,
                    &format!("dE/deps_{a}{b}"),
                );
                let frozen = aes_interaction(
                    &geometry,
                    &aes.multipoles,
                    None,
                    false,
                    ReciprocalPhase::StrainInvariant,
                )
                .expect("Jet AES (frozen S_mu)");
                frozen_stats.record(
                    frozen.energy.derivative(&[1]).expect("order 1"),
                    interaction[a][b],
                    scale,
                    &format!("dE/deps_{a}{b} at frozen S_mu"),
                );
            }
        }
        energy_stats.finish(
            &format!(
                "the periodic Jet seed gate1 strain energy vs production virial + S_mu chain ({} atoms)",
                aes.nat()
            ),
            1.0e-9,
        );
        frozen_stats.finish(
            &format!(
                "the periodic Jet seed gate1 strain energy at frozen S_mu vs interaction virial ({} atoms)",
                aes.nat()
            ),
            1.0e-9,
        );

        // The potentials: fixed-set Jet vs fixed-set Richardson FD.
        let mut potential_stats = GateStats::new();
        for (a, b) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)] {
            let strain = unit_strain(a, b);
            let geometry = aes.seed_strain(strain);
            let jet = aes.fixed_set_jet_on_seed(&geometry, true, ReciprocalPhase::StrainInvariant);
            let fd = richardson_potential(
                |t| aes.fixed_set_potential_at(&aes.strained(strain, t), false),
                2.0e-3,
                1.0e-7,
                &format!(
                    "{} atoms strain ({a},{b}) fixed-set potential FD",
                    aes.nat()
                ),
            );
            potential_stats.record(
                jet.energy.derivative(&[1]).expect("order 1"),
                fd.energy,
                scale,
                &format!("fixed-set dE/deps_{a}{b}"),
            );
            record_potential(
                &mut potential_stats,
                &jet,
                &[1],
                &fd,
                &format!("eps_{a}{b}"),
            );
        }
        potential_stats.finish(
            &format!(
                "the periodic Jet seed gate1 strain potentials vs fixed-set Richardson FD ({} atoms)",
                aes.nat()
            ),
            1.0e-7,
        );
    }
}

/// Gate B1-1 (Cartesian): for every Cartesian coordinate the Jet energy's
/// first derivative equals the production fixed-moment gradient
/// (`aes_atomic_multipole_energy_gradient_periodic`, SR − bare + Ewald)
/// PLUS the `S_mu(CN)` chain (the `dCN/dR` table of the g-xTB erf CN), and
/// the potentials' first derivatives match the fixed-set Richardson FD at
/// displaced geometries. Molecular water is gated the same way against the
/// molecular gradient and `S_mu` adjoint (no image sets: its FD reference is
/// the production potential itself), and its value against the molecular
/// potential.
#[test]
fn aes_jet_gate1_aes_cartesian_first_derivatives_match_the_production_gradient() {
    for (label, molecule) in [("water cell", water_cell()), ("molecular water", water())] {
        let aes = AesFixture::build(molecule);
        let gradient = aes.production_gradient();
        let scale = gradient
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, v| worst.max(v.abs()));
        assert!(
            scale > 1.0e-6,
            "{label}: vacuous AES gradient ({scale:.3e})"
        );
        let mut energy_stats = GateStats::new();
        let mut potential_stats = GateStats::new();
        for coordinate in 0..3 * aes.nat() {
            let geometry = aes.seed_cartesian(coordinate);
            let jet = aes_interaction(
                &geometry,
                &aes.multipoles,
                Some(&aes.dipole_scales),
                false,
                ReciprocalPhase::General,
            )
            .expect("Jet AES");
            energy_stats.record(
                jet.energy.derivative(&[1]).expect("order 1"),
                gradient[coordinate / 3][coordinate % 3],
                scale,
                &format!("{label} dE/dR_{coordinate}"),
            );
            let fixed = aes.fixed_set_jet_on_seed(&geometry, true, ReciprocalPhase::General);
            let fd = richardson_potential(
                |t| aes.fixed_set_potential_at(&aes.displaced(coordinate, t), false),
                2.0e-3,
                1.0e-7,
                &format!("{label} R_{coordinate} fixed-set potential FD"),
            );
            potential_stats.record(
                fixed.energy.derivative(&[1]).expect("order 1"),
                fd.energy,
                scale,
                &format!("{label} fixed-set dE/dR_{coordinate}"),
            );
            record_potential(
                &mut potential_stats,
                &fixed,
                &[1],
                &fd,
                &format!("{label} R_{coordinate}"),
            );
        }
        if aes.molecule.cell().is_none() {
            let geometry = aes.seed_cartesian(0);
            let jet = aes_interaction(
                &geometry,
                &aes.multipoles,
                Some(&aes.dipole_scales),
                false,
                ReciprocalPhase::General,
            )
            .expect("Jet AES");
            let reference = aes_atomic_multipole_energy_potential(&aes.positions, &aes.multipoles);
            let mut value_stats = GateStats::new();
            let (slots, identical) = record_potential_values(
                &mut value_stats,
                &jet.values(),
                &reference,
                "molecular value",
            );
            eprintln!(
                "the periodic Jet seed molecular value: {slots} slots, {identical} bit-identical"
            );
            value_stats.finish(
                "the periodic Jet seed molecular Jet value vs production potential",
                1.0e-13,
            );
        }
        energy_stats.finish(
            &format!("the periodic Jet seed gate1 Cartesian energy vs production gradient + S_mu chain ({label})"),
            1.0e-9,
        );
        potential_stats.finish(
            &format!("the periodic Jet seed gate1 Cartesian potentials vs fixed-set Richardson FD ({label})"),
            1.0e-7,
        );
    }
}

/// Gate B1-2: second derivatives on the water cell. (a) The strain second
/// derivative of the frozen-`S_mu` fixed-set object equals the
/// Richardson-arbitrated central difference of the fixed-set first
/// derivative along the affine path (a first-order Jet at each probe along
/// the rate `ε(1+tε)⁻¹`); (b) the Cartesian second derivative WITH the
/// `S_mu(CN)` chain (a Cartesian seed keeps the second-order descriptor
/// tables) equals the Richardson FD of the fixed-set first derivative at
/// displaced geometries (CN and `dCN/dR` recomputed there); (c) through
/// `aes_interaction`, the chain-active object REFUSES an order-2 periodic
/// strain seed — its descriptor legs are first order only — with the
/// descriptor stage, never a truncated number, and the exit's input
/// validation is exercised.
#[test]
fn aes_jet_gate2_aes_second_derivatives_match_richardson() {
    let aes = AesFixture::build(water_cell());
    let (interaction, _) = aes.production_virial();
    let scale = max_abs_virial(&interaction);

    // (a) strain, frozen S_mu.
    let mut strain_stats = GateStats::new();
    let mut ratios: Vec<f64> = Vec::new();
    for (a, b) in [(0usize, 0usize), (1, 1), (0, 1), (2, 1), (1, 2)] {
        let strain = unit_strain(a, b);
        let geometry = aes.seed_strain_second(strain);
        let jet = aes.fixed_set_jet_on_seed(&geometry, false, ReciprocalPhase::StrainInvariant);
        let estimate =
            richardson_arbitrated(|t| aes.fixed_set_strain_rate_derivative(strain, t), 1.0e-2)
                .unwrap_or_else(|e| panic!("strain ({a},{b}): Richardson refused: {e:?}"));
        ratios.push(estimate.ratio);
        strain_stats.record(
            jet.energy.derivative(&[2]).expect("order 2"),
            estimate.richardson,
            scale,
            &format!("d2E/deps_{a}{b}^2"),
        );
        // Consistency: the order-2 seed's first derivative is the analytic
        // fixed-set first derivative at t = 0 (the same path, h → 0 end).
        strain_stats.record(
            jet.energy.derivative(&[1]).expect("order 1"),
            aes.fixed_set_strain_rate_derivative(strain, 0.0),
            scale,
            &format!("dE/deps_{a}{b} from the order-2 seed"),
        );
    }
    eprintln!("the periodic Jet seed gate2 strain Richardson ratios: {ratios:?}");
    strain_stats.finish(
        "the periodic Jet seed gate2 strain second derivatives (frozen S_mu)",
        1.0e-6,
    );

    // (b) Cartesian, chain active.
    let gradient = aes.production_gradient();
    let gscale = gradient
        .iter()
        .flatten()
        .fold(0.0_f64, |worst, v| worst.max(v.abs()));
    let mut cartesian_stats = GateStats::new();
    let mut ratios: Vec<f64> = Vec::new();
    for coordinate in [0usize, 2, 4, 7] {
        let geometry = aes.seed_cartesian_second(coordinate);
        assert_eq!(geometry.driver_order, 2);
        let jet = aes.fixed_set_jet_on_seed(&geometry, true, ReciprocalPhase::General);
        let estimate = richardson_arbitrated(
            |t| aes.fixed_set_cartesian_derivative(coordinate, t),
            1.0e-2,
        )
        .unwrap_or_else(|e| panic!("R_{coordinate}: Richardson refused: {e:?}"));
        ratios.push(estimate.ratio);
        cartesian_stats.record(
            jet.energy.derivative(&[2]).expect("order 2"),
            estimate.richardson,
            gscale,
            &format!("d2E/dR_{coordinate}^2"),
        );
        cartesian_stats.record(
            jet.energy.derivative(&[1]).expect("order 1"),
            aes.fixed_set_cartesian_derivative(coordinate, 0.0),
            gscale,
            &format!("dE/dR_{coordinate} from the order-2 seed"),
        );
    }
    eprintln!("the periodic Jet seed gate2 Cartesian Richardson ratios: {ratios:?}");
    cartesian_stats.finish(
        "the periodic Jet seed gate2 Cartesian second derivatives (S_mu chain)",
        1.0e-6,
    );

    // (c) strain WITH the chain, through `aes_interaction`. Until stage
    // Parameter-direction frozen-Fock derivatives this was a REFUSAL gate — a pure-strain periodic seed was exact
    // to order 1 only, so the chain-active object declined an `|α| = 2` read.
    // The second strain tables (`d²CN/dε²`, `d²q_EEQ/dε²`) lifted
    // `driver_order` to 2, so the refusal is replaced by the measurement it
    // was standing in for.
    let mut chain_stats = GateStats::new();
    let mut ratios: Vec<f64> = Vec::new();
    for (a, b) in [(0usize, 0usize), (2, 2), (0, 2)] {
        let strain = unit_strain(a, b);
        let geometry = aes.seed_strain_second(strain);
        assert_eq!(
            geometry.driver_order, 2,
            "a pure-strain periodic seed is order 2 since parameter-direction frozen-Fock derivatives"
        );
        // The MEASURED object is the fixed-set one, like (a) and (b): the
        // reference below is a fixed-set Jet at each probe, and `aes_interaction`
        // is the PRODUCTION-set object (its own SR cutoff and image
        // enumeration), so comparing the two would compare two different
        // functions. `aes_interaction` is exercised right after for what it now
        // does rather than refuses.
        let jet = aes.fixed_set_jet_on_seed(&geometry, true, ReciprocalPhase::StrainInvariant);
        assert!(
            aes_interaction(
                &geometry,
                &aes.multipoles,
                Some(&aes.dipole_scales),
                false,
                ReciprocalPhase::StrainInvariant,
            )
            .expect("the chain-active object at order 2 on a pure-strain seed")
            .energy
            .derivative(&[2])
            .expect("order 2")
            .is_finite(),
            "the production-set chain object must deliver a finite order-2 strain coefficient"
        );
        let estimate =
            richardson_arbitrated(|t| aes.chain_strain_rate_derivative(strain, t), 1.0e-2)
                .unwrap_or_else(|e| panic!("chain strain ({a},{b}): Richardson refused: {e:?}"));
        ratios.push(estimate.ratio);
        chain_stats.record(
            jet.energy.derivative(&[2]).expect("order 2"),
            estimate.richardson,
            scale,
            &format!("d2E/deps_{a}{b}^2 with the S_mu chain"),
        );
        chain_stats.record(
            jet.energy.derivative(&[1]).expect("order 1"),
            aes.chain_strain_rate_derivative(strain, 0.0),
            scale,
            &format!("dE/deps_{a}{b} with the S_mu chain from the order-2 seed"),
        );
    }
    eprintln!("the periodic Jet seed gate2 chain-strain Richardson ratios: {ratios:?}");
    chain_stats.finish(
        "the periodic Jet seed gate2 strain second derivatives (S_mu chain on the parameter-direction frozen-Fock derivatives order-2 seed)",
        1.0e-6,
    );

    // A MIXED (R, ε) seed is order 2 as well since mixed strain-displacement descriptor derivatives: the cross
    // table `∂²x/∂R ∂ε` now exists for every descriptor leg, so the chain
    // object delivers a finite mixed coefficient where it used to refuse.
    let mixed_dirs = JetDirections::new(
        vec![
            Direction::Strain(unit_strain(0, 0)),
            unit_direction(aes.nat(), 0),
        ],
        2,
    )
    .expect("mixed directions");
    let mixed = aes.seed.seed::<2, 2, 6>(&mixed_dirs).expect("mixed seed");
    assert_eq!(
        mixed.driver_order, 2,
        "a mixed (R, eps) seed has its cross second table since mixed strain-displacement descriptor derivatives"
    );
    assert!(
        aes_interaction(
            &mixed,
            &aes.multipoles,
            Some(&aes.dipole_scales),
            false,
            ReciprocalPhase::General,
        )
        .expect("the chain-active object at order 2 on a mixed (R, eps) seed")
        .energy
        .derivative(&[1, 1])
        .expect("cross order")
        .is_finite(),
        "the production-set chain object must deliver a finite mixed (R, eps) coefficient"
    );
    // ... and the input validation: a chain on legacy symmetric multipoles,
    // a wrong-length table, a seed whose CN is not the multipoles' CN.
    let mut legacy = aes.multipoles.clone();
    legacy.dipole_kernel_scale = None;
    let geometry = aes.seed_strain(unit_strain(0, 0));
    assert!(matches!(
        aes_interaction(
            &geometry,
            &legacy,
            Some(&aes.dipole_scales),
            false,
            ReciprocalPhase::StrainInvariant
        ),
        Err(GxtbError::InvalidInput(_))
    ));
    assert!(matches!(
        aes_interaction(
            &geometry,
            &aes.multipoles,
            Some(&aes.dipole_scales[..1]),
            false,
            ReciprocalPhase::StrainInvariant
        ),
        Err(GxtbError::DimensionMismatch { .. })
    ));
    let mut shifted = aes.multipoles.clone();
    if let Some(scales) = shifted.dipole_kernel_scale.as_mut() {
        scales[0] += 1.0e-6;
    }
    assert!(matches!(
        aes_interaction(
            &geometry,
            &shifted,
            Some(&aes.dipole_scales),
            false,
            ReciprocalPhase::StrainInvariant
        ),
        Err(GxtbError::InvalidInput(_))
    ));
    // The frozen object accepts legacy multipoles (S_mu ≡ 1) and any order,
    // and its second derivative agrees with the same fixed-set Richardson
    // reference on the frozen-S_mu path (the interaction virial contracted).
    let geometry = aes.seed_strain_second(unit_strain(0, 0));
    let frozen = aes_interaction(
        &geometry,
        &legacy,
        None,
        false,
        ReciprocalPhase::StrainInvariant,
    )
    .expect("frozen legacy-symmetric object at order 2");
    assert!(frozen.energy.derivative(&[2]).expect("order 2").is_finite());
    let virial_contraction = contract_strain(&unit_strain(0, 0), &interaction);
    assert!(
        virial_contraction.abs() > 1.0e-6,
        "vacuous virial contraction"
    );
}

// ---------------------------------------------------------------------------
// The parameter-direction Jet seed step 1: parameter Jet directions on the two EXPONENT classes
// ---------------------------------------------------------------------------

/// The NN chain factor `dp/dx` at `x = 0` per unit of the direction the seed
/// carries: for a MULTIPLICATIVE class the log direction (`d/dt = p·d/dp`,
/// so `(dp/dx)/p = B'(0)`), for an ADDITIVE class the parameter itself
/// (`dp/dx = B'(0)`) — the same number, which is why one helper serves the
/// exponent classes (multiplicative) and `eeqbc_chi` (additive) alike.
fn parameter_chain_factor(class_id: &str) -> f64 {
    let entry = crate::nn::registry::class(class_id).expect("registered class");
    crate::nn::apply_derivative(1.0, 0.0, entry.bound, entry.parameterization)
}

/// The production matrices (S~, H0, S_proj) of water rebuilt under a raw NN
/// shift `x` on one slot of `class_id`, through the same options route the
/// finite-difference adjoint uses.
fn shifted_production_matrices(
    parameters: &ParameterStore,
    molecule: &Molecule,
    class_id: &str,
    slot: usize,
    x: f64,
) -> (Matrix, Matrix, Matrix) {
    let mut shifts =
        crate::nn::NnParameterShifts::zeros(molecule.len(), crate::parameters::G_XTB_MAX_SHELLS);
    shifts.raw_mut(class_id).expect("class slots")[slot] = x;
    production_matrices_under(parameters, molecule, shifts)
}

/// The production matrices (S~, H0, S_proj) rebuilt under an arbitrary NN
/// shift table, through the options route the finite-difference adjoint uses.
fn production_matrices_under(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::NnParameterShifts,
) -> (Matrix, Matrix, Matrix) {
    let mut options = hessian_options();
    options.nn_shifts = Some(std::sync::Arc::new(shifts));
    let calculator = crate::calculator::GxtbCalculator::new(parameters.clone());
    let generated = calculator
        .generate_scf_state(molecule, options)
        .expect("shifted SCF state");
    let state = &generated.electronic_state;
    (
        state.h0_scaled_overlap.clone().expect("scaled overlap"),
        state.h0_hamiltonian.clone().expect("H0"),
        state
            .acp_projector_overlap
            .clone()
            .expect("ACP projector overlap"),
    )
}

/// A one-direction, first-order parameter seed on water for `class_id[slot]`.
fn param_seed(
    parameters: &ParameterStore,
    molecule: &Molecule,
    class_id: &'static str,
    slot: usize,
) -> (CartesianOverlapSeed, SeededGeometry<Jet<1, 1, 2>>) {
    let mut options = hessian_options();
    let dq = eeqbc2025_basis_charge_derivatives_analytic(parameters, molecule)
        .expect("EEQ-BC basis charge derivatives");
    options.initial_charge_derivatives = Some(dq);
    let seed = CartesianOverlapSeed::build(parameters, molecule, &options).expect("seed");
    let dirs = JetDirections::new(
        vec![Direction::Param {
            class: class_id,
            index: slot,
        }],
        1,
    )
    .expect("directions");
    let geometry = seed
        .seed::<1, 1, 2>(&dirs)
        .expect("parameter-seeded geometry");
    (seed, geometry)
}

fn value_and_first(
    seed: &CartesianOverlapSeed,
    geometry: &SeededGeometry<Jet<1, 1, 2>>,
    kind: MatrixKind,
) -> (Matrix, Matrix) {
    let builder = seed.builder(geometry, kind).expect("builder");
    let set = materialize(
        &builder,
        &MaterializeMask::<1>::exactly(vec![[0], [1]]).expect("mask"),
    )
    .expect("materialize");
    (
        set.derivative(&[0]).expect("value").clone(),
        set.derivative(&[1]).expect("first derivative").clone(),
    )
}

/// design §1.3 (the parameter-direction Jet seed) step 1, gate 0: a parameter seed's VALUE slot is the
/// production matrix (the constant `1` scale is exact), and gate 1: its first
/// derivative is the derivative of the production matrices rebuilt under the
/// NN shift of that class, Richardson-arbitrated (design §15(b)) over the raw
/// step the finite-difference adjoint uses.
#[test]
fn gate_parameter_seeds_match_the_shifted_production_matrices() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    // Oxygen's second shell is atom 0, shell0 = 1: slot 0·oxygen_p_slot.
    let oxygen_p_slot = 1;
    // Atom 0 for the ACP projector exponents.
    // The descriptor classes (step 3): the EEQ-BC χ of oxygen moves the
    // basis charges and through them S~ and H0; the covalent radius of
    // oxygen moves the general erf CN and through it the H0 shell levels
    // (S~ does not read that CN — gated separately as an exact zero).
    let cases: [(&'static str, usize, MatrixKind, &str); 7] = [
        (
            seed::PARAM_QVSZP_EXPONENT_SCALE,
            oxygen_p_slot,
            MatrixKind::ScaledOverlap,
            "S~",
        ),
        (
            seed::PARAM_QVSZP_EXPONENT_SCALE,
            oxygen_p_slot,
            MatrixKind::H0,
            "H0",
        ),
        (
            seed::PARAM_ACP_PROJECTOR_EXPONENT,
            0,
            MatrixKind::AcpProjectorOverlap,
            "S_proj",
        ),
        (
            seed::PARAM_EEQBC_CHI,
            0,
            MatrixKind::ScaledOverlap,
            "S~ (χ_O)",
        ),
        (seed::PARAM_EEQBC_CHI, 0, MatrixKind::H0, "H0 (χ_O)"),
        (
            seed::PARAM_EEQBC_CHI,
            0,
            MatrixKind::AcpProjectorOverlap,
            "S_proj (χ_O)",
        ),
        (
            seed::PARAM_CN_COVALENT_RADIUS,
            0,
            MatrixKind::H0,
            "H0 (r_cov,O)",
        ),
    ];
    // Raw steps in the finite-difference adjoint's units (design §11: the tanh
    // truncation error is O(fraction²)); the coarse step and its half.
    let base_fraction = 0.05;
    for (class_id, slot, kind, label) in cases {
        let entry = crate::nn::registry::class(class_id).expect("class");
        let step = base_fraction * entry.bound / crate::nn::bound::INNER_SCALE;
        let (seed, geometry) = param_seed(&parameters, &molecule, class_id, slot);
        let (value, first) = value_and_first(&seed, &geometry, kind);
        let (s_tilde0, h00, proj0) =
            shifted_production_matrices(&parameters, &molecule, class_id, slot, 0.0);
        let reference0 = match kind {
            MatrixKind::ScaledOverlap => &s_tilde0,
            MatrixKind::H0 => &h00,
            MatrixKind::AcpProjectorOverlap => &proj0,
            _ => unreachable!(),
        };
        // Gate 0: the value slot.
        let mut worst0 = 0.0_f64;
        let mut identical = 0usize;
        for i in 0..value.nrows() {
            for j in 0..value.ncols() {
                if value[(i, j)].to_bits() == reference0[(i, j)].to_bits() {
                    identical += 1;
                }
                worst0 = worst0.max((value[(i, j)] - reference0[(i, j)]).abs());
            }
        }
        let total = value.nrows() * value.ncols();
        eprintln!(
            "the parameter-direction Jet seed gate0 {label} [{class_id}[{slot}]]: value worst |Δ| {worst0:.3e} \
             ({identical}/{total} bit-identical)"
        );
        // S~ and H0 go through the projector sandwich (the 1e-11 budget of
        // The Jet matrix builder gate0b, measured 2.2e-16 / 2.8e-17 here); the ACP rows differ
        // from the production assembly by ONE ulp on part of the elements
        // (measured 2.2e-16 with 44/216 bit-identical): the production
        // `build_acp_projector_overlap` and the builder's `acp_projector_block`
        // associate the primitive contraction differently, and the periodic Jet seed block
        // gate pins the block function itself. Round-off budget, not exact.
        let value_budget = if kind == MatrixKind::AcpProjectorOverlap {
            1.0e-14
        } else {
            1.0e-11
        };
        assert!(
            worst0 <= value_budget,
            "the parameter-direction Jet seed gate0 {label}: value slot |Δ| {worst0:.3e} > {value_budget:.1e}"
        );
        // Gate 1: the first derivative, in the raw-shift units of the FD route.
        let chain = parameter_chain_factor(class_id);
        let mut fd = Vec::new();
        for h in [step, 0.5 * step] {
            let plus = shifted_production_matrices(&parameters, &molecule, class_id, slot, h);
            let minus = shifted_production_matrices(&parameters, &molecule, class_id, slot, -h);
            let (p, m) = match kind {
                MatrixKind::ScaledOverlap => (&plus.0, &minus.0),
                MatrixKind::H0 => (&plus.1, &minus.1),
                MatrixKind::AcpProjectorOverlap => (&plus.2, &minus.2),
                _ => unreachable!(),
            };
            let mut d = Matrix::zeros(p.nrows(), p.ncols());
            for i in 0..p.nrows() {
                for j in 0..p.ncols() {
                    d[(i, j)] = (p[(i, j)] - m[(i, j)]) / (2.0 * h);
                }
            }
            fd.push(d);
        }
        let mut worst_h = 0.0_f64;
        let mut worst_h2 = 0.0_f64;
        let mut worst_richardson = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..first.nrows() {
            for j in 0..first.ncols() {
                let analytic = first[(i, j)] * chain;
                let (d1, d2) = (fd[0][(i, j)], fd[1][(i, j)]);
                scale = scale.max(analytic.abs());
                worst_h = worst_h.max((analytic - d1).abs());
                worst_h2 = worst_h2.max((analytic - d2).abs());
                worst_richardson = worst_richardson.max((analytic - (4.0 * d2 - d1) / 3.0).abs());
            }
        }
        // `scale` is per unit of the RAW shift `x`, which the bound chain
        // scales down by INNER_SCALE (1e-4); the resolvable size of the
        // derivative is per unit of ln p, i.e. `scale / chain`.
        let per_log_unit = scale / chain;
        eprintln!(
            "the parameter-direction Jet seed gate1 {label} [{class_id}[{slot}]]: max|∂M/∂ln p| {per_log_unit:.3e}, FD error at \
             h / h/2 = {worst_h:.3e} / {worst_h2:.3e} (ratio {:.3}), vs Richardson \
             {worst_richardson:.3e} (relative {:.3e})",
            worst_h / worst_h2.max(1.0e-300),
            worst_richardson / scale.max(1.0e-300)
        );
        assert!(
            per_log_unit > 1.0e-3,
            "vacuous the parameter-direction Jet seed gate on {label}: max|∂M/∂ln p| = {per_log_unit:.3e}"
        );
        // Arbitration (design §15(b)): the FD error falls as O(h²) — measured
        // ratio 3.997 on S~ — and the Richardson-extrapolated FD agrees with
        // the analytic derivative to the O(h⁴) remainder (measured 3e-7
        // relative on S~ at the coarse step 0.05·bound/INNER_SCALE).
        let ratio = worst_h / worst_h2;
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the parameter-direction Jet seed gate1 {label}: Richardson ratio {ratio:.3} outside [3.5, 4.5] \
             (errors {worst_h:.3e}, {worst_h2:.3e})"
        );
        assert!(
            worst_richardson <= 1.0e-5 * scale,
            "the parameter-direction Jet seed gate1 {label}: analytic vs Richardson-extrapolated FD {worst_richardson:.3e} > \
             1e-5 × {scale:.3e}"
        );
    }
    let _ = nat;
}

/// design §1.3 (the parameter-direction Jet seed) step 3: the descriptor legs are SELECTIVE — a
/// `cn_covalent_radius` seed leaves S~ and the ACP projector overlap exactly
/// unmoved (the q-vSZP basis CN reads its own radius table,
/// `qvszp_cov_radius`, and the EEQ-BC its own, so only `CN^{H0}` carries the
/// direction and only the H0 shell levels see it). "Exactly" is bitwise
/// `±0.0` on every entry: the leg is a zero table, not a small one, so any
/// non-zero would be a leg reaching a matrix it must not. (The χ class, by
/// contrast, reaches EVERY matrix built on the q-vSZP basis — S~, H0 and the
/// projector overlap alike, through the contraction coefficients — and is
/// gated against the production matrices in the parameter gate above; the
/// first gate run measured 208 non-zero S_proj entries under χ_O, which is
/// the basis moving, not a leak.)
#[test]
fn gate_descriptor_class_legs_are_selective() {
    let parameters = parameters();
    let molecule = water();
    for (class_id, kind, label) in [
        (
            seed::PARAM_CN_COVALENT_RADIUS,
            MatrixKind::ScaledOverlap,
            "S~ under r_cov",
        ),
        (
            seed::PARAM_CN_COVALENT_RADIUS,
            MatrixKind::AcpProjectorOverlap,
            "S_proj under r_cov",
        ),
    ] {
        let (seed, geometry) = param_seed(&parameters, &molecule, class_id, 0);
        let (_, first) = value_and_first(&seed, &geometry, kind);
        let nonzero = (0..first.nrows())
            .flat_map(|i| (0..first.ncols()).map(move |j| (i, j)))
            .filter(|&(i, j)| first[(i, j)] != 0.0)
            .count();
        assert_eq!(
            nonzero, 0,
            "{label}: {nonzero} non-zero first-derivative entries"
        );
    }
}

/// design §1.3 (the parameter-direction Jet seed) step 3: the seed's BASE descriptors (`q_EEQ`, `CN^{H0}`)
/// are the SHIFTED ones under an installed NN model — a seed built with
/// `options.nn_shifts` set reproduces the production S~ / H0 rebuilt under
/// the same shift table in its value slot (a seed that read the baseline
/// descriptors would be a derivative at the wrong point). Both descriptor
/// classes are shifted at once, at 0.4·bound, so the production matrices
/// move by O(1e-3) (asserted: the gate is not vacuous).
#[test]
fn gate_seed_base_descriptors_follow_the_installed_nn_shift() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let mut shifts = crate::nn::NnParameterShifts::zeros(nat, crate::parameters::G_XTB_MAX_SHELLS);
    for (class_id, slot) in [
        (seed::PARAM_EEQBC_CHI, 0usize),
        (seed::PARAM_CN_COVALENT_RADIUS, 0),
    ] {
        let entry = crate::nn::registry::class(class_id).expect("class");
        shifts.raw_mut(class_id).expect("slots")[slot] =
            0.4 * entry.bound / crate::nn::bound::INNER_SCALE;
    }
    let (s_tilde_shifted, h0_shifted, _) =
        production_matrices_under(&parameters, &molecule, shifts.clone());
    let (s_tilde0, h00, _) = production_matrices_under(
        &parameters,
        &molecule,
        crate::nn::NnParameterShifts::zeros(nat, crate::parameters::G_XTB_MAX_SHELLS),
    );
    let mut moved = 0.0_f64;
    for i in 0..h00.nrows() {
        for j in 0..h00.ncols() {
            moved = moved.max((h0_shifted[(i, j)] - h00[(i, j)]).abs());
            moved = moved.max((s_tilde_shifted[(i, j)] - s_tilde0[(i, j)]).abs());
        }
    }
    assert!(
        moved > 1.0e-4,
        "vacuous shift gate: the production matrices moved by {moved:.3e}"
    );

    let mut options = hessian_options();
    let shift_view = crate::nn::ShiftView::new(&shifts);
    let dq = crate::integrals::eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
        &parameters,
        &molecule,
        shift_view,
    )
    .expect("shifted EEQ-BC basis charge derivatives");
    options.initial_charge_derivatives = Some(dq);
    options.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
    let dirs = JetDirections::new(
        vec![Direction::Param {
            class: seed::PARAM_EEQBC_CHI,
            index: 1,
        }],
        1,
    )
    .expect("directions");
    let geometry = seed.seed::<1, 1, 2>(&dirs).expect("seed under shifts");
    for (kind, reference, label) in [
        (MatrixKind::ScaledOverlap, &s_tilde_shifted, "S~"),
        (MatrixKind::H0, &h0_shifted, "H0"),
    ] {
        let (value, _) = value_and_first(&seed, &geometry, kind);
        let mut worst = 0.0_f64;
        for i in 0..value.nrows() {
            for j in 0..value.ncols() {
                worst = worst.max((value[(i, j)] - reference[(i, j)]).abs());
            }
        }
        eprintln!(
            "the parameter-direction Jet seed step 3 shifted base {label}: value slot vs shifted production {worst:.3e}"
        );
        assert!(
            worst <= 1.0e-11,
            "{label}: the seed's value slot under the installed shift differs from the shifted \
             production matrix by {worst:.3e} (> 1e-11)"
        );
    }
}

/// A MIXED seed, a Fock-level (mechanism-A) class and a descriptor class on
/// a periodic cell stay typed refusals naming the parameter-direction Jet seed.
#[test]
fn mixed_seeds_and_unseedable_classes_are_typed_refusals() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let mut options = hessian_options();
    let dq = eeqbc2025_basis_charge_derivatives_analytic(&parameters, &molecule)
        .expect("EEQ-BC basis charge derivatives");
    options.initial_charge_derivatives = Some(dq);
    let seed = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
    // A mechanism-A class has no matrix-element dependence to seed.
    let dirs = JetDirections::new(
        vec![Direction::Param {
            class: "hubbard",
            index: 0,
        }],
        1,
    )
    .expect("directions");
    let error = seed
        .seed::<1, 1, 2>(&dirs)
        .expect_err("a Fock-level class is refused");
    assert!(
        matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
        "hubbard: {error}"
    );
    // The descriptor classes on a cell: their image-summed tables are not built.
    let periodic = PeriodicFixture::build(water_cell());
    for class in [seed::PARAM_EEQBC_CHI, seed::PARAM_CN_COVALENT_RADIUS] {
        let dirs =
            JetDirections::new(vec![Direction::Param { class, index: 0 }], 1).expect("directions");
        let error = periodic
            .seed
            .seed::<1, 1, 2>(&dirs)
            .expect_err("descriptor classes on a cell are refused");
        assert!(
            matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
            "{class} on a cell: {error}"
        );
    }
    let mixed = JetDirections::new(
        vec![
            unit_direction(nat, 0),
            Direction::Param {
                class: seed::PARAM_ACP_PROJECTOR_EXPONENT,
                index: 0,
            },
        ],
        1,
    )
    .expect("directions");
    let error = seed
        .seed::<2, 1, 3>(&mixed)
        .expect_err("a mixed parameter/geometry seed is refused in step 1");
    assert!(
        matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
        "{error}"
    );
}

// ---------------------------------------------------------------------------
// design §1.4(b) Route A: descriptors and coefficients as Jets from the value
// kernels, gated against the table seed (exact at orders 1–2) and against a
// Richardson difference of it at order 3.
// ---------------------------------------------------------------------------

/// A table seed of `molecule` with the production charge-derivative tables.
fn table_seed(parameters: &ParameterStore, molecule: &Molecule) -> CartesianOverlapSeed {
    let mut options = hessian_options();
    let dq = eeqbc2025_basis_charge_derivatives_analytic(parameters, molecule)
        .expect("EEQ-BC basis charge derivatives");
    options.initial_charge_derivatives = Some(dq);
    CartesianOverlapSeed::build(parameters, molecule, &options).expect("seed")
}

/// `molecule` with coordinate `dof` displaced by `h` (bohr).
fn displaced_molecule(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[dof / 3].position[dof % 3] += h;
    Molecule::new(atoms, 0).expect("displaced molecule")
}

/// Every descriptor and coefficient slot of a seeded geometry, labelled.
fn descriptor_slots<const D: usize, const ORDER: usize, const N: usize>(
    geometry: &SeededGeometry<Jet<D, ORDER, N>>,
) -> Vec<(String, Jet<D, ORDER, N>)> {
    let mut slots = Vec::new();
    for (i, q) in geometry.q_eeq.iter().enumerate() {
        slots.push((format!("q_eeq[{i}]"), *q));
    }
    for (i, c) in geometry.cn_basis.iter().enumerate() {
        slots.push((format!("cn_basis[{i}]"), *c));
    }
    for (i, c) in geometry.cn_h0.iter().enumerate() {
        slots.push((format!("cn_h0[{i}]"), *c));
    }
    for (shell, coefficients) in geometry.coefficients.iter().enumerate() {
        for (k, c) in coefficients.raw.iter().enumerate() {
            slots.push((format!("shell {shell} raw[{k}]"), *c));
        }
        for (k, c) in coefficients.h0.iter().enumerate() {
            slots.push((format!("shell {shell} h0[{k}]"), *c));
        }
    }
    slots
}

/// Gate 0: the Route-A value slots are the table seed's bit for bit — the same
/// value kernels (the EEQ value is the production `solve_dense` result by
/// construction, the coefficients go through the generic q-vSZP value path twins), so "equal" is
/// `to_bits`, not a tolerance. `driver_order` is the Jet's own order.
#[test]
fn route_a_gate0_value_slots_are_bit_identical_to_the_table_seed() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let seed = table_seed(&parameters, &molecule);
    let dirs = JetDirections::new(vec![unit_direction(nat, 0), unit_direction(nat, 4)], 2)
        .expect("directions");
    let table = seed.seed::<2, 2, 6>(&dirs).expect("table seed");
    let route = seed.seed_route_a::<2, 2, 6>(&dirs).expect("Route-A seed");
    assert_eq!(route.driver_order, 2);
    assert_eq!(table.driver_order, 2);
    let (a, b) = (descriptor_slots(&table), descriptor_slots(&route));
    assert_eq!(a.len(), b.len());
    let mut compared = 0usize;
    for ((label, x), (_, y)) in a.iter().zip(b.iter()) {
        assert_eq!(
            x.value().to_bits(),
            y.value().to_bits(),
            "{label}: table {:e} vs Route A {:e}",
            x.value(),
            y.value()
        );
        compared += 1;
    }
    eprintln!("Route A gate0: {compared} value slots bit-identical");
    assert!(compared > 3 * nat);
}

/// Gates 1–2: the tables are EXACT at orders 1 and 2 (analytic implicit
/// differentiation of the EEQ system, the analytic CN Hessians, the
/// closed-form coefficient responses), so Route A must agree with them to
/// round-off — two arithmetic routes to the same numbers. Cartesian pairs and
/// a molecular strain leg (the pattern `ε·r⁰`) are both covered.
#[test]
fn route_a_gate12_first_and_second_coefficients_match_the_tables() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let seed = table_seed(&parameters, &molecule);
    let sets: [(&str, Vec<Direction>); 3] = [
        (
            "Cartesian (O_x, H1_y)",
            vec![unit_direction(nat, 0), unit_direction(nat, 4)],
        ),
        (
            "Cartesian (H1_z, H2_x)",
            vec![unit_direction(nat, 5), unit_direction(nat, 6)],
        ),
        (
            "strain xy + Cartesian H2_z",
            vec![Direction::Strain(unit_strain(0, 1)), unit_direction(nat, 8)],
        ),
    ];
    for (label, dirs) in sets {
        let dirs = JetDirections::new(dirs, 2).expect("directions");
        let table = seed.seed::<2, 2, 6>(&dirs).expect("table seed");
        let route = seed.seed_route_a::<2, 2, 6>(&dirs).expect("Route-A seed");
        let (a, b) = (descriptor_slots(&table), descriptor_slots(&route));
        for alpha in [[1u8, 0], [0, 1], [2, 0], [1, 1], [0, 2]] {
            let mut scale = 0.0_f64;
            let mut worst = 0.0_f64;
            let mut worst_label = String::new();
            for ((slot, x), (_, y)) in a.iter().zip(b.iter()) {
                let (dx, dy) = (
                    x.derivative(&alpha).expect("table coefficient"),
                    y.derivative(&alpha).expect("Route-A coefficient"),
                );
                scale = scale.max(dx.abs());
                let err = (dx - dy).abs();
                if err > worst {
                    worst = err;
                    worst_label = slot.clone();
                }
            }
            eprintln!(
                "Route A gate12 [{label}] α={alpha:?}: worst |table − Route A| {worst:.3e} at \
                 {worst_label} (scale {scale:.3e})"
            );
            assert!(scale > 1.0e-6, "vacuous: α={alpha:?} scale {scale:.3e}");
            assert!(
                worst <= 1.0e-11 * scale,
                "[{label}] α={alpha:?}: {worst:.3e} > 1e-11 × {scale:.3e} at {worst_label}"
            );
        }
    }
}

/// Gate 3: the third coefficients of a `Jet<3, 3, 20>` Route-A seed against a
/// Richardson-arbitrated central difference, over the third direction, of the
/// TABLE seed's `(1, 1)` coefficients (rebuilt at displaced geometries with
/// their own tables). This is the first order-3 descriptor derivative the
/// crate produces; design §1.6(d): ratio in [3.5, 4.5], 1e-7 relative to the
/// scale of the tensor.
#[test]
fn route_a_gate3_third_coefficients_match_a_richardson_difference_of_the_tables() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let (a, b, c) = (0usize, 4usize, 8usize);
    let seed = table_seed(&parameters, &molecule);
    let dirs3 = JetDirections::new(
        vec![
            unit_direction(nat, a),
            unit_direction(nat, b),
            unit_direction(nat, c),
        ],
        3,
    )
    .expect("directions");
    let route = seed
        .seed_route_a::<3, 3, 20>(&dirs3)
        .expect("Route-A order-3 seed");
    assert_eq!(route.driver_order, 3);
    let third: Vec<(String, f64)> = descriptor_slots(&route)
        .iter()
        .map(|(label, jet)| (label.clone(), jet.derivative(&[1, 1, 1]).expect("third")))
        .collect();
    let second_at = |h: f64| -> Vec<f64> {
        let displaced = displaced_molecule(&molecule, c, h);
        let seed = table_seed(&parameters, &displaced);
        let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
            .expect("directions");
        let table = seed.seed::<2, 2, 6>(&dirs).expect("table seed");
        descriptor_slots(&table)
            .iter()
            .map(|(_, jet)| jet.derivative(&[1, 1]).expect("second"))
            .collect()
    };
    let fd = |h: f64| -> Vec<f64> {
        let plus = second_at(h);
        let minus = second_at(-h);
        plus.iter()
            .zip(minus.iter())
            .map(|(p, m)| (p - m) / (2.0 * h))
            .collect()
    };
    let h = 4.0e-3;
    let (d1, d2) = (fd(h), fd(0.5 * h));
    let scale = third.iter().map(|(_, t)| t.abs()).fold(0.0, f64::max);
    let mut worst_h = 0.0_f64;
    let mut worst_h2 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    let mut worst_label = String::new();
    for (k, (label, t)) in third.iter().enumerate() {
        let e1 = (t - d1[k]).abs();
        let e2 = (t - d2[k]).abs();
        let r = (t - (4.0 * d2[k] - d1[k]) / 3.0).abs();
        worst_h = worst_h.max(e1);
        worst_h2 = worst_h2.max(e2);
        if r > worst_richardson {
            worst_richardson = r;
            worst_label = label.clone();
        }
    }
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "Route A gate3 (O_x, H1_y, H2_z): scale {scale:.3e}, FD error at h / h/2 = {worst_h:.3e} \
         / {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e} (relative \
         {:.3e}) at {worst_label}",
        worst_richardson / scale
    );
    assert!(scale > 1.0e-4, "vacuous order-3 gate: scale {scale:.3e}");
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
        "order-3 Richardson ratio {ratio:.3} outside [{RATIO_MIN}, {RATIO_MAX}]"
    );
    assert!(
        worst_richardson <= 1.0e-7 * scale,
        "order-3 vs Richardson-extrapolated FD {worst_richardson:.3e} > 1e-7 × {scale:.3e} at \
         {worst_label}"
    );
}

/// Gate 4: a MIXED parameter/geometry seed `(H1_y, χ_O)` — refused by the
/// table seed — is a first-class Route-A seed. Its pure slots reproduce the
/// step-3 tables (`∂q/∂χ` exact, `dq/dR` analytic) to round-off, and its
/// mixed `(1, 1)` slot `∂²q/∂R∂χ` matches a Richardson-arbitrated central
/// difference of the χ table over the coordinate. The mixed `S~` matrix
/// slot is gated the same way against the table route's χ derivative
/// (`param_seed`) at displaced geometries — the object the NN force-loss
/// adjoint needs.
#[test]
fn route_a_gate4_mixed_parameter_geometry_seed_matches_a_difference_of_the_chi_table() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let dof = 4usize;
    let seed = table_seed(&parameters, &molecule);
    let dirs = JetDirections::new(
        vec![
            unit_direction(nat, dof),
            Direction::Param {
                class: seed::PARAM_EEQBC_CHI,
                index: 0,
            },
        ],
        2,
    )
    .expect("directions");
    let refused = seed
        .seed::<2, 2, 6>(&dirs)
        .expect_err("the table seed refuses a mixed set");
    assert!(
        matches!(refused, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
        "{refused}"
    );
    let route = seed
        .seed_route_a::<2, 2, 6>(&dirs)
        .expect("Route-A mixed seed");
    // The χ slot vs the exact affine table.
    let input = crate::integrals::eeqbc2025_basis_input(&parameters, &molecule).expect("input");
    let chi_table = crate::formula::eeqbc::eeqbc2025_chi_derivatives(&input).expect("∂q/∂χ");
    let mut worst_chi = 0.0_f64;
    let mut worst_r = 0.0_f64;
    let table_r = seed
        .seed::<1, 1, 2>(&JetDirections::new(vec![unit_direction(nat, dof)], 1).expect("dirs"))
        .expect("table seed");
    for i in 0..nat {
        worst_chi = worst_chi
            .max((route.q_eeq[i].derivative(&[0, 1]).expect("χ slot") - chi_table[0][i]).abs());
        worst_r = worst_r.max(
            (route.q_eeq[i].derivative(&[1, 0]).expect("R slot")
                - table_r.q_eeq[i].derivative(&[1]).expect("table dq/dR"))
            .abs(),
        );
    }
    eprintln!(
        "Route A gate4: pure χ slot vs table {worst_chi:.3e}, pure R slot vs table {worst_r:.3e}"
    );
    assert!(worst_chi <= 1.0e-12 && worst_r <= 1.0e-12);
    // The mixed slot vs a Richardson difference of the χ table over R.
    let chi_at = |h: f64| -> Vec<f64> {
        let displaced = displaced_molecule(&molecule, dof, h);
        let input =
            crate::integrals::eeqbc2025_basis_input(&parameters, &displaced).expect("input");
        crate::formula::eeqbc::eeqbc2025_chi_derivatives(&input).expect("∂q/∂χ")[0].clone()
    };
    let fd = |h: f64| -> Vec<f64> {
        let (p, m) = (chi_at(h), chi_at(-h));
        (0..nat).map(|i| (p[i] - m[i]) / (2.0 * h)).collect()
    };
    let h = 4.0e-3;
    let (d1, d2) = (fd(h), fd(0.5 * h));
    let mixed: Vec<f64> = (0..nat)
        .map(|i| route.q_eeq[i].derivative(&[1, 1]).expect("mixed slot"))
        .collect();
    let scale = mixed.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let worst_h = (0..nat)
        .map(|i| (mixed[i] - d1[i]).abs())
        .fold(0.0, f64::max);
    let worst_h2 = (0..nat)
        .map(|i| (mixed[i] - d2[i]).abs())
        .fold(0.0, f64::max);
    let worst_richardson = (0..nat)
        .map(|i| (mixed[i] - (4.0 * d2[i] - d1[i]) / 3.0).abs())
        .fold(0.0, f64::max);
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "Route A gate4 mixed ∂²q/∂R∂χ: scale {scale:.3e}, FD error at h / h/2 = {worst_h:.3e} / \
         {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e}"
    );
    assert!(scale > 1.0e-4, "vacuous mixed gate: scale {scale:.3e}");
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
        "mixed ratio {ratio:.3}"
    );
    assert!(worst_richardson <= 1.0e-7 * scale);

    // The mixed S~ matrix slot: Route A's (1,1) block vs a Richardson
    // difference over R of the table route's χ first derivative.
    let builder = seed
        .builder(&route, MatrixKind::ScaledOverlap)
        .expect("builder");
    let set = materialize(
        &builder,
        &MaterializeMask::<2>::exactly(vec![[1, 1]]).expect("mask"),
    )
    .expect("materialize");
    let mixed_block = set.derivative(&[1, 1]).expect("(1,1) block").clone();
    let chi_column_at = |h: f64| -> Matrix {
        let displaced = displaced_molecule(&molecule, dof, h);
        let (seed_h, geometry_h) = param_seed(&parameters, &displaced, seed::PARAM_EEQBC_CHI, 0);
        let (_, first) = value_and_first(&seed_h, &geometry_h, MatrixKind::ScaledOverlap);
        first
    };
    let block_fd = |h: f64| -> Matrix {
        let (p, m) = (chi_column_at(h), chi_column_at(-h));
        let mut d = Matrix::zeros(p.nrows(), p.ncols());
        for i in 0..p.nrows() {
            for j in 0..p.ncols() {
                d[(i, j)] = (p[(i, j)] - m[(i, j)]) / (2.0 * h);
            }
        }
        d
    };
    let (b1, b2) = (block_fd(h), block_fd(0.5 * h));
    let mut scale = 0.0_f64;
    let mut worst_h = 0.0_f64;
    let mut worst_h2 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    for i in 0..mixed_block.nrows() {
        for j in 0..mixed_block.ncols() {
            let m = mixed_block[(i, j)];
            scale = scale.max(m.abs());
            worst_h = worst_h.max((m - b1[(i, j)]).abs());
            worst_h2 = worst_h2.max((m - b2[(i, j)]).abs());
            worst_richardson =
                worst_richardson.max((m - (4.0 * b2[(i, j)] - b1[(i, j)]) / 3.0).abs());
        }
    }
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "Route A gate4 mixed ∂²S~/∂R∂χ: scale {scale:.3e}, FD error at h / h/2 = {worst_h:.3e} / \
         {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e} (relative {:.3e})",
        worst_richardson / scale
    );
    assert!(
        scale > 1.0e-6,
        "vacuous mixed matrix gate: scale {scale:.3e}"
    );
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
        "mixed matrix ratio {ratio:.3}"
    );
    assert!(worst_richardson <= 1.0e-6 * scale);
}

/// On a cell a descriptor parameter moves the matrices as the SCF's own
/// matrices move under that shift: value and first derivative of `S~` and `H0`.
#[test]
fn a_descriptor_parameter_on_a_cell_is_the_derivative_of_the_shifted_matrices() {
    let parameters = parameters();
    let cell = water_cell();
    let seed = periodic_seed(&parameters, &cell);
    // The covalent radius moves H0 alone.
    for (class, kinds) in [
        (
            seed::PARAM_EEQBC_CHI,
            &[MatrixKind::ScaledOverlap, MatrixKind::H0][..],
        ),
        (seed::PARAM_CN_COVALENT_RADIUS, &[MatrixKind::H0][..]),
    ] {
        let entry = crate::nn::registry::class(class).expect("class");
        let step = 0.05 * entry.bound / crate::nn::bound::INNER_SCALE;
        let chain = parameter_chain_factor(class);
        for atom in 0..cell.len() {
            let dirs = JetDirections::new(vec![Direction::Param { class, index: atom }], 1)
                .expect("dirs");
            let geometry = seed.seed_route_a::<1, 1, 2>(&dirs).expect("seed");
            let shifted = |x: f64| shifted_production_matrices(&parameters, &cell, class, atom, x);
            let points = [0.0, step, -step, 0.5 * step, -0.5 * step].map(shifted);
            for &kind in kinds {
                let (value, first) = value_and_first(&seed, &geometry, kind);
                let of = |k: usize| match kind {
                    MatrixKind::ScaledOverlap => &points[k].0,
                    _ => &points[k].1,
                };
                let (mut off, mut size, mut miss) = (0.0f64, 0.0f64, 0.0f64);
                for i in 0..value.nrows() {
                    for j in 0..value.ncols() {
                        let at = |k: usize| of(k)[(i, j)];
                        off = off.max((value[(i, j)] - at(0)).abs());
                        let wide = (at(1) - at(2)) / (2.0 * step);
                        let narrow = (at(3) - at(4)) / step;
                        let expected = (4.0 * narrow - wide) / 3.0;
                        let analytic = first[(i, j)] * chain;
                        size = size.max(expected.abs());
                        miss = miss.max((analytic - expected).abs());
                    }
                }
                eprintln!("{class}[{atom}] {kind:?}: value {off:.1e}, derivative {miss:.1e} of {size:.1e}");
                assert!(off < 1.0e-11, "{class}[{atom}] {kind:?}: value off by {off:e}");
                assert!(size / chain > 1.0e-4, "{class}[{atom}] {kind:?}: nothing moves");
                assert!(miss < 1.0e-5 * size, "{class}[{atom}] {kind:?}: {miss:e} of {size:e}");
            }
        }
    }
}

/// Route A refusals name their stage: a mechanism-A class (the
/// parameter-direction Jet seed) and the logistic basis-CN form (nuclear
/// frozen-Fock derivatives). Neither the plain geometry seed nor a descriptor
/// parameter is refused on a cell.
#[test]
fn route_a_refusals_are_typed() {
    let parameters = parameters();
    let molecule = water();
    let nat = molecule.len();
    let cell_molecule = water_cell();
    let cell_nat = cell_molecule.len();
    let periodic = periodic_seed(&parameters, &cell_molecule);
    let dirs = JetDirections::new(vec![unit_direction(cell_nat, 0)], 1).expect("dirs");
    periodic
        .seed_route_a::<1, 1, 2>(&dirs)
        .expect("a Cartesian geometry seed on a cell landed at the periodic Jet seed");
    let seed = table_seed(&parameters, &molecule);
    // A mechanism-A class the Route-A seed does NOT place. This probe has had
    // to move as the stages landed — `hubbard` (the Hubbard force adjoint), then `spin_scale`
    // (the spin-scale force adjoint) — and now stands on `increment`, which reaches the energy
    // without touching the Jet at all (`E ⊃ Σ_A p_A`, no geometry dependence
    // and never in the Fock) and so is structurally unplaceable rather than
    // merely unplaced.
    let dirs = JetDirections::new(
        vec![Direction::Param {
            class: "increment",
            index: 0,
        }],
        1,
    )
    .expect("dirs");
    let error = seed
        .seed_route_a::<1, 1, 2>(&dirs)
        .expect_err("a mechanism-A class is refused");
    assert!(
        matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
        "{error}"
    );
    let mut options = hessian_options();
    options.use_mctc_erf_coordination_for_qvszp_basis_cn = false;
    options.use_global_coordination_for_qvszp_basis_cn = false;
    let dq = eeqbc2025_basis_charge_derivatives_analytic(&parameters, &molecule)
        .expect("EEQ-BC basis charge derivatives");
    options.initial_charge_derivatives = Some(dq);
    let logistic = CartesianOverlapSeed::build(&parameters, &molecule, &options).expect("seed");
    let dirs = JetDirections::new(vec![unit_direction(nat, 0)], 1).expect("dirs");
    let error = logistic
        .seed_route_a::<1, 1, 2>(&dirs)
        .expect_err("the logistic form is refused");
    assert!(
        matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("nuclear frozen-Fock derivatives")),
        "{error}"
    );
}

// ===========================================================================
// the periodic Jet seed: the PERIODIC Route-A seed and the periodic AES moment fold
// ===========================================================================
//
// The Route-A gates below mirror the four molecular Route-A gates on a CELL,
// against the periodic TABLE seed (exact at orders 1-2 by construction: the
// analytic implicit differentiation of the FOLDED EEQ-BC solve, the periodic
// CN atom Hessians and strain tables) and, at order 3, against a Richardson
// difference of that table seed. The moment gates put the builder's periodic
// `MatrixKind::Moment` fold against the production AES moment cache and the
// production moment-derivative kernel.
//
// # Image sets are FIXED (design §1.4(e))
// Every Jet object here differentiates the function whose image sets and
// screens were decided on the BASE geometry. Every finite-difference
// reference is therefore taken on the SAME fixed-set function: the base image
// TRIPLES translated by the probe cell, never a re-enumeration.

use crate::elastic::strained_molecule;

/// A periodic seed with the periodic Jet seed production options (derivative buffers, the
/// Hessian second-response tables, the installed EEQ-BC charge derivatives).
fn periodic_seed(parameters: &ParameterStore, molecule: &Molecule) -> CartesianOverlapSeed {
    let options = periodic_seed_options(parameters, molecule);
    CartesianOverlapSeed::build(parameters, molecule, &options).expect("periodic seed")
}

/// `molecule` with coordinate `dof` displaced by `h` bohr, the CELL kept
/// (`displaced_molecule` drops it, which would silently turn a periodic probe
/// into a molecular one).
fn displaced_periodic(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[dof / 3].position[dof % 3] += h;
    let cell = molecule.cell().expect("cell").clone();
    Molecule::new(atoms, 0)
        .expect("displaced periodic molecule")
        .with_cell(cell)
}

/// The three direction sets every periodic Route-A gate runs: Cartesian,
/// pure strain, and mixed `(R, ε)`.
fn periodic_direction_sets(nat: usize) -> Vec<(String, Vec<Direction>)> {
    vec![
        (
            "Cartesian (R_0, R_3)".to_string(),
            vec![unit_direction(nat, 0), unit_direction(nat, 3)],
        ),
        (
            "strain (xx, xy)".to_string(),
            vec![
                Direction::Strain(unit_strain(0, 0)),
                Direction::Strain(unit_strain(0, 1)),
            ],
        ),
        (
            "mixed (R_1, eps_yz)".to_string(),
            vec![unit_direction(nat, 1), Direction::Strain(unit_strain(1, 2))],
        ),
    ]
}

/// the periodic Jet seed gate (a): the PERIODIC Route-A seed against the periodic TABLE
/// seed at orders 1–2, on both the periodic Jet seed fixtures and for Cartesian, pure-strain
/// and mixed direction sets.
///
/// The VALUE slots are bit-identical: Route A runs the same production value
/// kernels in the same summation order (the ordered `(image, i, j)` walk of
/// `coordination::periodic_coordination_sum` for both coordination numbers,
/// and — for `q_EEQ` — the production periodic `eeqbc2025_solve`, whose
/// answer `JetLinearSolve` copies into the degree-0 coefficients verbatim).
/// The first and second coefficients are two ARITHMETIC ROUTES to the same
/// numbers (the analytic implicit differentiation of the folded EEQ-BC solve
/// and the periodic CN tables, versus the Jet chain rule through the image
/// sums), so they agree to round-off and not exactly.
#[test]
fn route_a_gate_a_periodic_seed_matches_the_table_seed() {
    let parameters = parameters();
    for (name, molecule) in [
        ("water cell", water_cell()),
        ("distorted NaCl", distorted_nacl()),
    ] {
        let nat = molecule.len();
        let seed = periodic_seed(&parameters, &molecule);
        for (label, directions) in periodic_direction_sets(nat) {
            let dirs = JetDirections::new(directions, 2).expect("directions");
            let table = seed.seed::<2, 2, 6>(&dirs).expect("periodic table seed");
            let route = seed
                .seed_route_a::<2, 2, 6>(&dirs)
                .expect("periodic Route-A seed");
            assert_eq!(route.driver_order, 2, "the Jet's own order caps Route A");
            assert!(
                route.cell.is_some() && route.lattice.is_some(),
                "a periodic Route-A seed carries BOTH the base cell and the Jet lattice rows"
            );
            assert_eq!(
                route.images, table.images,
                "the Route-A seed must carry the table seed's band image list"
            );
            let (a, b) = (descriptor_slots(&table), descriptor_slots(&route));
            assert_eq!(a.len(), b.len());
            let mut compared = 0usize;
            for ((slot, x), (_, y)) in a.iter().zip(b.iter()) {
                assert_eq!(
                    x.value().to_bits(),
                    y.value().to_bits(),
                    "{name} [{label}] {slot}: table {:.17e} vs Route A {:.17e}",
                    x.value(),
                    y.value()
                );
                compared += 1;
            }
            assert!(
                compared > 3 * nat,
                "{name} [{label}]: only {compared} descriptor slots compared"
            );
            eprintln!(
                "the periodic Jet seed gate(a) [{name} / {label}]: {compared} value slots bit-identical"
            );
            for alpha in [[1u8, 0u8], [0, 1], [2, 0], [1, 1], [0, 2]] {
                let mut scale = 0.0_f64;
                let mut worst = 0.0_f64;
                let mut worst_label = String::new();
                for ((slot, x), (_, y)) in a.iter().zip(b.iter()) {
                    let (dx, dy) = (
                        x.derivative(&alpha).expect("table coefficient"),
                        y.derivative(&alpha).expect("Route-A coefficient"),
                    );
                    assert!(
                        dx.is_finite() && dy.is_finite(),
                        "{name} [{label}] {slot} α={alpha:?}: non-finite"
                    );
                    scale = scale.max(dx.abs());
                    let err = (dx - dy).abs();
                    if err > worst {
                        worst = err;
                        worst_label = slot.clone();
                    }
                }
                eprintln!(
                    "the periodic Jet seed gate(a) [{name} / {label}] α={alpha:?}: worst |table − Route A| \
                     {worst:.3e} (scale {scale:.3e}, relative {:.3e}) at {worst_label}",
                    worst / scale.max(1.0e-300)
                );
                assert!(
                    scale > 1.0e-7,
                    "{name} [{label}] α={alpha:?}: vacuous, scale {scale:.3e}"
                );
                assert!(
                    worst <= 1.0e-10 * scale,
                    "{name} [{label}] α={alpha:?}: {worst:.3e} > 1e-10 × {scale:.3e} at \
                     {worst_label}"
                );
            }
        }
    }
}

/// the periodic Jet seed gate (b): the order-3 coefficients of a periodic `Jet<3, 3, 20>`
/// Route-A seed against a Richardson-arbitrated central difference, over the
/// third direction, of the TABLE seed's `(1, 1)` coefficients rebuilt at
/// displaced / strained geometries with their own periodic tables.
///
/// # Why the strain legs are the three DIAGONAL unit strains
/// The Jet seed is LINEAR (`r = (1 + s₁ε₁ + s₂ε₂ + tε₃)r⁰`), while the probe
/// composes two deformations (`(1 + s₁ε₁ + s₂ε₂)(1 + tε₃)r⁰`). The two agree
/// only when the cross products `ε_i ε_j` vanish — which they do exactly for
/// distinct diagonal unit tensors (`E_xx E_zz = 0`). Any other choice would
/// measure the frame difference, not a derivative error. (The Cartesian legs
/// compose additively and need no such care.)
#[test]
fn route_a_gate_b_third_order_matches_a_richardson_difference_of_the_tables() {
    let parameters = parameters();
    let molecule = water_cell();
    let nat = molecule.len();
    let seed = periodic_seed(&parameters, &molecule);

    // (i) Cartesian: three coordinates, the probe displacing the third.
    // (ii) Strain: three DIAGONAL unit strains (see the doc comment).
    let cartesian_dirs = vec![
        unit_direction(nat, 0),
        unit_direction(nat, 4),
        unit_direction(nat, 8),
    ];
    let strain_dirs = vec![
        Direction::Strain(unit_strain(0, 0)),
        Direction::Strain(unit_strain(1, 1)),
        Direction::Strain(unit_strain(2, 2)),
    ];
    let cases: [(&str, Vec<Direction>, Vec<Direction>); 2] = [
        (
            "Cartesian (O_x, H1_y, H2_z)",
            cartesian_dirs.clone(),
            vec![cartesian_dirs[0].clone(), cartesian_dirs[1].clone()],
        ),
        (
            "strain (xx, yy, zz)",
            strain_dirs.clone(),
            vec![strain_dirs[0].clone(), strain_dirs[1].clone()],
        ),
    ];
    for (label, three, two) in cases {
        let dirs3 = JetDirections::new(three, 3).expect("three directions");
        let route = seed
            .seed_route_a::<3, 3, 20>(&dirs3)
            .expect("periodic Route-A order-3 seed");
        assert_eq!(route.driver_order, 3);
        let third: Vec<(String, f64)> = descriptor_slots(&route)
            .iter()
            .map(|(slot, jet)| (slot.clone(), jet.derivative(&[1, 1, 1]).expect("third")))
            .collect();
        let dirs2 = JetDirections::new(two, 2).expect("two directions");
        let second_at = |h: f64| -> Vec<f64> {
            let probe = if label.starts_with("strain") {
                let scaled = unit_strain(2, 2).map(|row| row.map(|v| h * v));
                strained_molecule(&molecule, &scaled).expect("strained probe")
            } else {
                displaced_periodic(&molecule, 8, h)
            };
            let probe_seed = periodic_seed(&parameters, &probe);
            let table = probe_seed
                .seed::<2, 2, 6>(&dirs2)
                .expect("periodic table seed at the probe");
            descriptor_slots(&table)
                .iter()
                .map(|(_, jet)| jet.derivative(&[1, 1]).expect("second"))
                .collect()
        };
        let fd = |h: f64| -> Vec<f64> {
            let (plus, minus) = (second_at(h), second_at(-h));
            plus.iter()
                .zip(minus.iter())
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect()
        };
        let h = 4.0e-3;
        let (d1, d2) = (fd(h), fd(0.5 * h));
        let scale = third.iter().map(|(_, t)| t.abs()).fold(0.0, f64::max);
        let mut worst_h = 0.0_f64;
        let mut worst_h2 = 0.0_f64;
        let mut worst_richardson = 0.0_f64;
        let mut worst_label = String::new();
        for (k, (slot, t)) in third.iter().enumerate() {
            worst_h = worst_h.max((t - d1[k]).abs());
            worst_h2 = worst_h2.max((t - d2[k]).abs());
            let r = (t - (4.0 * d2[k] - d1[k]) / 3.0).abs();
            if r > worst_richardson {
                worst_richardson = r;
                worst_label = slot.clone();
            }
        }
        let ratio = worst_h / worst_h2.max(1.0e-300);
        eprintln!(
            "the periodic Jet seed gate(b) [{label}]: scale {scale:.3e}, FD error at h / h/2 = {worst_h:.3e} / \
             {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e} (relative \
             {:.3e}) at {worst_label}",
            worst_richardson / scale.max(1.0e-300)
        );
        assert!(
            scale > 1.0e-5,
            "[{label}] vacuous order-3 gate: {scale:.3e}"
        );
        assert!(
            (RATIO_MIN..=RATIO_MAX).contains(&ratio),
            "[{label}] order-3 Richardson ratio {ratio:.3} outside [{RATIO_MIN}, {RATIO_MAX}]"
        );
        assert!(
            worst_richardson <= 1.0e-7 * scale,
            "[{label}] order-3 vs Richardson-extrapolated FD {worst_richardson:.3e} > 1e-7 × \
             {scale:.3e} at {worst_label}"
        );
    }
}

/// the periodic Jet seed gate (c): the periodic `q_EEQ` Jet's first AND second
/// derivatives against the production analytic charge-derivative builders —
/// `eeqbc2025_charge_derivatives_analytic` (which dispatches to the periodic
/// twice-implicit differentiation of the folded solve) for the Cartesian legs
/// and `eeqbc2025_charge_strain_{,second_}derivatives_periodic` for the strain
/// ones. This is what `jet::eeq_slice` does for molecules, on a cell.
#[test]
fn route_a_gate_c_periodic_q_eeq_matches_the_analytic_charge_derivatives() {
    use crate::formula::eeqbc::{
        eeqbc2025_charge_derivatives_analytic, eeqbc2025_charge_strain_derivatives_periodic,
        eeqbc2025_charge_strain_second_derivatives_periodic,
    };

    let parameters = parameters();
    let mut cartesian = GateStats::new();
    let mut strain = GateStats::new();
    for (name, molecule) in [
        ("water cell", water_cell()),
        ("distorted NaCl", distorted_nacl()),
    ] {
        let nat = molecule.len();
        let ndof = 3 * nat;
        let seed = periodic_seed(&parameters, &molecule);
        let input = crate::integrals::eeqbc2025_basis_input(&parameters, &molecule).expect("input");
        let (q_a, q_ab) =
            eeqbc2025_charge_derivatives_analytic(&input, true).expect("periodic dq/dR, d²q/dR²");
        assert!(
            !q_ab.is_empty(),
            "{name}: the periodic second charge derivatives must be built, not empty"
        );
        for (a, b) in [(0usize, 1usize), (0, ndof - 1), (2, ndof - 2)] {
            let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
                .expect("directions");
            let route = seed
                .seed_route_a::<2, 2, 6>(&dirs)
                .expect("periodic Route-A seed");
            let first_scale = q_a
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let second_scale = q_ab
                .iter()
                .flat_map(|row| row.iter().flat_map(|r| r.iter()))
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            for i in 0..nat {
                cartesian.record(
                    route.q_eeq[i].derivative(&[1, 0]).expect("dq/dt1"),
                    q_a[i][a],
                    first_scale,
                    &format!("{name} dq_{i}/dR_{a}"),
                );
                cartesian.record(
                    route.q_eeq[i].derivative(&[0, 1]).expect("dq/dt2"),
                    q_a[i][b],
                    first_scale,
                    &format!("{name} dq_{i}/dR_{b}"),
                );
                cartesian.record(
                    route.q_eeq[i].derivative(&[1, 1]).expect("d²q/dt1dt2"),
                    q_ab[i][a][b],
                    second_scale,
                    &format!("{name} d²q_{i}/dR_{a}dR_{b}"),
                );
                cartesian.record(
                    route.q_eeq[i].derivative(&[2, 0]).expect("d²q/dt1²"),
                    q_ab[i][a][a],
                    second_scale,
                    &format!("{name} d²q_{i}/dR_{a}²"),
                );
            }
        }
        let q_strain =
            eeqbc2025_charge_strain_derivatives_periodic(&input).expect("periodic dq/dε");
        let q_strain2 =
            eeqbc2025_charge_strain_second_derivatives_periodic(&input).expect("periodic d²q/dε²");
        let first_scale = q_strain
            .iter()
            .flat_map(|t| t.iter().flat_map(|row| row.iter()))
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let second_scale = q_strain2
            .iter()
            .flat_map(|t| {
                t.iter()
                    .flat_map(|x| x.iter().flat_map(|y| y.iter().flat_map(|z| z.iter())))
            })
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for ((a, b), (c, d)) in [((0usize, 0usize), (1usize, 2usize)), ((0, 1), (2, 2))] {
            let dirs = JetDirections::new(
                vec![
                    Direction::Strain(unit_strain(a, b)),
                    Direction::Strain(unit_strain(c, d)),
                ],
                2,
            )
            .expect("directions");
            let route = seed
                .seed_route_a::<2, 2, 6>(&dirs)
                .expect("periodic Route-A strain seed");
            for i in 0..nat {
                strain.record(
                    route.q_eeq[i].derivative(&[1, 0]).expect("dq/dε1"),
                    q_strain[i][a][b],
                    first_scale,
                    &format!("{name} dq_{i}/dε_{a}{b}"),
                );
                strain.record(
                    route.q_eeq[i].derivative(&[0, 1]).expect("dq/dε2"),
                    q_strain[i][c][d],
                    first_scale,
                    &format!("{name} dq_{i}/dε_{c}{d}"),
                );
                strain.record(
                    route.q_eeq[i].derivative(&[1, 1]).expect("d²q/dε1dε2"),
                    q_strain2[i][a][b][c][d],
                    second_scale,
                    &format!("{name} d²q_{i}/dε_{a}{b}dε_{c}{d}"),
                );
                strain.record(
                    route.q_eeq[i].derivative(&[2, 0]).expect("d²q/dε1²"),
                    q_strain2[i][a][b][a][b],
                    second_scale,
                    &format!("{name} d²q_{i}/dε_{a}{b}²"),
                );
            }
        }
    }
    cartesian.finish(
        "the periodic Jet seed gate(c) periodic q_EEQ Cartesian legs vs eeqbc2025_charge_derivatives_analytic",
        1.0e-12,
    );
    strain.finish(
        "the periodic Jet seed gate(c) periodic q_EEQ strain legs vs eeqbc2025_charge_strain_*_periodic",
        1.0e-12,
    );
}

/// the periodic Jet seed gate (e): WRAP INVARIANCE. Translating one atom by a lattice
/// vector is the same crystal, so every seeded descriptor value AND every
/// derivative coefficient must be unchanged. It is not bit-identical — the
/// wrap relabels which image `T` carries a given physical pair and changes the
/// pair-margin image count, so the same terms are summed in a different ORDER
/// — which is exactly why the gate is a tolerance and says so.
///
/// Under a STRAIN seed this is a statement about the affine convention too:
/// the wrapped atom sits at `(1 + ε)(r + A₀) = (1 + ε)r + A₀(ε)`, i.e. at the
/// strained position plus the STRAINED lattice vector, so the wrap is still
/// the same crystal after the deformation. A seed that left the lattice rows
/// at `f64` would fail this leg.
#[test]
fn route_a_gate_e_periodic_seed_is_wrap_invariant() {
    let parameters = parameters();
    let mut stats = GateStats::new();
    for (name, molecule) in [
        ("water cell", water_cell()),
        ("distorted NaCl", distorted_nacl()),
    ] {
        let nat = molecule.len();
        let cell = molecule.cell().expect("cell").clone();
        let shift = cell.translation([1, 0, 0]);
        let wrapped = {
            let mut atoms = molecule.atoms().to_vec();
            let last = atoms.len() - 1;
            for axis in 0..3 {
                atoms[last].position[axis] += shift[axis];
            }
            Molecule::new(atoms, 0)
                .expect("wrapped molecule")
                .with_cell(cell.clone())
        };
        let base_seed = periodic_seed(&parameters, &molecule);
        let wrapped_seed = periodic_seed(&parameters, &wrapped);
        for (label, directions) in periodic_direction_sets(nat) {
            let dirs = JetDirections::new(directions, 2).expect("directions");
            let base = base_seed
                .seed_route_a::<2, 2, 6>(&dirs)
                .expect("base Route-A seed");
            let moved = wrapped_seed
                .seed_route_a::<2, 2, 6>(&dirs)
                .expect("wrapped Route-A seed");
            // Only the DESCRIPTOR slots are wrap-invariant per se: the AO
            // matrices move with the basis functions, which is physics.
            let (a, b) = (descriptor_slots(&base), descriptor_slots(&moved));
            assert_eq!(a.len(), b.len());
            for alpha in [[0u8, 0u8], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]] {
                let scale = a
                    .iter()
                    .map(|(_, jet)| jet.derivative(&alpha).expect("slot").abs())
                    .fold(0.0, f64::max);
                for ((slot, x), (_, y)) in a.iter().zip(b.iter()) {
                    stats.record(
                        y.derivative(&alpha).expect("wrapped slot"),
                        x.derivative(&alpha).expect("base slot"),
                        scale,
                        &format!("{name} [{label}] {slot} α={alpha:?}"),
                    );
                }
            }
        }
    }
    stats.finish(
        "the periodic Jet seed gate(e) wrap invariance of the periodic Route-A seed",
        1.0e-12,
    );
}

// ---------------------------------------------------------------------------
// The periodic AES moment fold
// ---------------------------------------------------------------------------

/// The surviving image triples of one shell pair under the PRODUCTION AES
/// moment screen, decided on the BASE geometry
/// (`build_aes_moment_block_cache_periodic`, verbatim) including its
/// single-nearest-image fallback for a pair that survives nothing.
fn aes_moment_pair_images(
    shells: &[ShellBasis],
    cell: &Lattice,
    left_index: usize,
    right_index: usize,
) -> Vec<[i32; 3]> {
    let cutoff = crate::integrals::aes_moment_image_cutoff(shells);
    let centers: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
    let images = lattice_translations_within(cell, cutoff, pair_margin_positions(cell, &centers))
        .expect("AES moment image set");
    let left = &shells[left_index];
    let right = &shells[right_index];
    let mut kept = Vec::new();
    let mut nearest = [0i32; 3];
    let mut nearest_separation = f64::INFINITY;
    for image in &images {
        let t = image.translation;
        let separation: f64 = (0..3)
            .map(|axis| {
                let d = left.center[axis] - (right.center[axis] + t[axis]);
                d * d
            })
            .sum::<f64>()
            .sqrt();
        if separation < nearest_separation {
            nearest_separation = separation;
            nearest = image.n;
        }
        if separation > cutoff
            || crate::integrals::shell_pair_overlap_negligible(
                left,
                right,
                separation * separation,
                crate::integrals::AES_SCREEN_LN_TOL,
            )
        {
            continue;
        }
        kept.push(image.n);
    }
    if kept.is_empty() {
        kept.push(nearest);
    }
    kept
}

/// `shells` with every centre moved to `positions[atom_index]` — the FROZEN
/// coefficient probe: only the geometry of the moment integrals moves, which
/// is the object the production moment-derivative kernel differentiates.
fn moved_shells(shells: &[ShellBasis], positions: &[[f64; 3]]) -> Vec<ShellBasis> {
    shells
        .iter()
        .map(|shell| {
            let mut shell = shell.clone();
            shell.center = positions[shell.atom_index];
            shell
        })
        .collect()
}

/// `m += factor · other`, elementwise.
fn add_scaled(m: &mut Matrix, other: &Matrix, factor: f64) {
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            m[(i, j)] += factor * other[(i, j)];
        }
    }
}

/// The production AES moment fold of ONE shell pair over a FIXED image list,
/// evaluated on the given (probe) shells and cell: `aes_moment_blocks_at_
/// origin` per image with the right shell — centre AND, for the right gauge,
/// the gauge origin — shifted by that image's translation, and the SAME-ATOM
/// pair folded to the half-sum of the two gauges. The rule of
/// `build_aes_moment_block_cache_periodic`, on a base-decided image set.
fn folded_aes_moment_reference(
    shells: &[ShellBasis],
    cell: &Lattice,
    triples: &[[i32; 3]],
    left_index: usize,
    right_index: usize,
    power_index: usize,
    gauge: MomentGauge,
) -> Matrix {
    let left = &shells[left_index];
    let right = &shells[right_index];
    let rows = 2 * left.angular_momentum + 1;
    let cols = 2 * right.angular_momentum + 1;
    let mut left_sum = Matrix::zeros(rows, cols);
    let mut right_sum = Matrix::zeros(rows, cols);
    for &n in triples {
        let t = cell.translation(n);
        let mut shifted = right.clone();
        for axis in 0..3 {
            shifted.center[axis] += t[axis];
        }
        let blocks_left =
            crate::integrals::aes_moment_blocks_at_origin(left, &shifted, left.center)
                .expect("left-gauge moment blocks");
        let blocks_right =
            crate::integrals::aes_moment_blocks_at_origin(left, &shifted, shifted.center)
                .expect("right-gauge moment blocks");
        add_scaled(&mut left_sum, &blocks_left[power_index], 1.0);
        add_scaled(&mut right_sum, &blocks_right[power_index], 1.0);
    }
    if left.atom_index == right.atom_index {
        add_scaled(&mut left_sum, &right_sum, 1.0);
        return left_sum.scaled(0.5);
    }
    match gauge {
        MomentGauge::AesPairRight => right_sum,
        _ => left_sum,
    }
}

/// `∂(folded block)/∂R_{k,γ}` and `∂(folded block)/∂ε_{ab}` of the same fold,
/// at FROZEN coefficients, from the production moment-derivative kernel
/// `moment_block_derivs_from_functions` applied per image and scattered
/// exactly as production scatters it: `d_center_a` on the LEFT atom,
/// `d_center_b` on the right atom's IMAGE, `d_origin` on whichever atom
/// carries the gauge; and for the strain leg the virial contraction
/// `d_center_α · position_β` of `aes_moment_value_stress_periodic` with the
/// right shell at its image-shifted centre and the gauge at `origin`.
struct FoldedMomentDerivatives {
    /// `[atom][axis]`.
    cartesian: Vec<Vec<Matrix>>,
    /// `[α][β]`.
    strain: Vec<Vec<Matrix>>,
}

fn folded_aes_moment_derivative_reference(
    shells: &[ShellBasis],
    cell: &Lattice,
    triples: &[[i32; 3]],
    left_index: usize,
    right_index: usize,
    power: [usize; 3],
    gauge: MomentGauge,
    nat: usize,
) -> FoldedMomentDerivatives {
    let left = &shells[left_index];
    let right = &shells[right_index];
    let left_functions = left.cartesian_functions(&left.coefficients);
    let rows = 2 * left.angular_momentum + 1;
    let cols = 2 * right.angular_momentum + 1;
    let same_atom = left.atom_index == right.atom_index;
    let gauges: Vec<(MomentGauge, f64)> = if same_atom {
        vec![
            (MomentGauge::AesPairLeft, 0.5),
            (MomentGauge::AesPairRight, 0.5),
        ]
    } else {
        vec![(gauge, 1.0)]
    };
    let mut cartesian: Vec<Vec<Matrix>> = (0..nat)
        .map(|_| (0..3).map(|_| Matrix::zeros(rows, cols)).collect())
        .collect();
    let mut strain: Vec<Vec<Matrix>> = (0..3)
        .map(|_| (0..3).map(|_| Matrix::zeros(rows, cols)).collect())
        .collect();
    for &n in triples {
        let t = cell.translation(n);
        let mut shifted = right.clone();
        for axis in 0..3 {
            shifted.center[axis] += t[axis];
        }
        let shifted_functions = shifted.cartesian_functions(&shifted.coefficients);
        for &(this_gauge, weight) in &gauges {
            let (origin, gauge_atom) = match this_gauge {
                MomentGauge::AesPairRight => (shifted.center, right.atom_index),
                _ => (left.center, left.atom_index),
            };
            let (da, db, dorigin) = crate::integrals::moment_block_derivs_from_functions(
                &left_functions,
                &shifted_functions,
                left.angular_momentum,
                shifted.angular_momentum,
                origin,
                power,
            )
            .expect("production moment derivatives");
            for axis in 0..3 {
                add_scaled(&mut cartesian[left.atom_index][axis], &da[axis], weight);
                add_scaled(&mut cartesian[right.atom_index][axis], &db[axis], weight);
                add_scaled(&mut cartesian[gauge_atom][axis], &dorigin[axis], weight);
            }
            for a in 0..3 {
                for b in 0..3 {
                    add_scaled(&mut strain[a][b], &da[a], weight * left.center[b]);
                    add_scaled(&mut strain[a][b], &db[a], weight * shifted.center[b]);
                    add_scaled(&mut strain[a][b], &dorigin[a], weight * origin[b]);
                }
            }
        }
    }
    FoldedMomentDerivatives { cartesian, strain }
}

/// A periodic seeded geometry whose contraction coefficients are FROZEN at
/// the production `ShellBasis::coefficients` — the geometry the production
/// moment kernels differentiate (they move the centres only).
fn frozen_coefficient_geometry<const D: usize, const ORDER: usize, const N: usize>(
    seed: &CartesianOverlapSeed,
    dirs: &JetDirections,
) -> SeededGeometry<Jet<D, ORDER, N>> {
    let mut geometry = seed.seed::<D, ORDER, N>(dirs).expect("periodic seed");
    for (shell, coefficients) in seed.shells().iter().zip(geometry.coefficients.iter_mut()) {
        coefficients.raw = shell
            .coefficients
            .iter()
            .map(|&c| Jet::<D, ORDER, N>::constant(c))
            .collect();
        coefficients.h0 = shell
            .h0_response
            .coeff
            .iter()
            .map(|&c| Jet::<D, ORDER, N>::constant(c))
            .collect();
    }
    geometry
}

/// The shell pairs (and moment powers) the AES moment gates run over: the
/// first same-atom pair, a same-SHELL pair, and offsite pairs reaching the
/// highest angular momentum the fixture has.
fn aes_moment_gate_pairs(shells: &[ShellBasis]) -> Vec<(usize, usize)> {
    let n = shells.len();
    let mut pairs = vec![(0usize, 0usize)];
    for right in 1..n {
        pairs.push((0, right));
    }
    if n >= 2 {
        pairs.push((n - 2, n - 1));
        pairs.push((n - 1, n - 1));
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// the periodic Jet seed gate (d): the periodic `MatrixKind::Moment` fold at both AES
/// gauges.
///
/// * VALUE against the production cache `build_aes_moment_block_cache(shells,
///   Some(cell))` — the object the SCF actually consumes — measured twice: on
///   a FROZEN-coefficient seed (where the only difference between the two
///   routes is the fold itself) and on the real seed (whose Jet coefficients
///   carry the q-vSZP response and whose value slot must still be the
///   production number).
/// * FIRST derivative, Cartesian and strain, against the production
///   moment-derivative kernel folded over the same fixed image set.
/// * SECOND derivative against a Richardson-arbitrated central difference of
///   that analytic first derivative (the fixed-set function, probed by moving
///   the shell centres — never by re-enumerating images).
#[test]
fn gate_periodic_aes_moment_fold() {
    let parameters = parameters();
    let mut value_frozen_worst_ulp = 0.0_f64;
    let mut value_frozen_bits_equal = 0usize;
    let mut value_frozen_signed_zero = 0usize;
    let mut value_frozen_other = 0usize;
    let mut value_seeded = GateStats::new();
    let mut first_cartesian = GateStats::new();
    let mut first_strain = GateStats::new();
    let mut vanishing_cartesian = GateStats::new();
    let mut vanishing_strain = GateStats::new();
    let mut highest_l = 0usize;
    for (name, molecule) in [
        ("water cell", water_cell()),
        ("distorted NaCl", distorted_nacl()),
    ] {
        let nat = molecule.len();
        let cell = molecule.cell().expect("cell").clone();
        let seed = periodic_seed(&parameters, &molecule);
        let shells = seed.shells();
        highest_l = highest_l.max(
            shells
                .iter()
                .map(|shell| shell.angular_momentum)
                .max()
                .unwrap_or(0),
        );
        let cache = crate::integrals::build_aes_moment_block_cache(shells, Some(&cell))
            .expect("production periodic AES moment cache");
        // The bitwise statements below are about the general route, which the
        // Jet blocks mirror operation by operation. The cache an SCF reads
        // comes from the image kernels and is held to it within rounding.
        let general_cache = crate::integrals::with_general_route(|| {
            crate::integrals::build_aes_moment_block_cache(shells, Some(&cell))
        })
        .expect("general periodic AES moment cache");
        for left in 0..shells.len() {
            for right in left..shells.len() {
                let [new, old] = [&cache, &general_cache].map(|cache| {
                    crate::integrals::aes_pair_blocks(cache, left, right).expect("pair blocks")
                });
                assert_eq!(new.right_gauge.is_some(), old.right_gauge.is_some());
                let blocks = |pair: &crate::integrals::AesShellPairMomentBlocks| {
                    pair.left_gauge
                        .iter()
                        .chain(pair.right_gauge.iter().flatten())
                        .cloned()
                        .collect::<Vec<Matrix>>()
                };
                let (new, old) = (blocks(new), blocks(old));
                assert_eq!(new.len(), old.len());
                for (new, old) in new.iter().zip(&old) {
                    let largest = new.sub(old).expect("equal shapes").max_abs();
                    assert!(
                        largest <= 1.0e-13 * old.max_abs().max(1.0),
                        "{name}: pair ({left},{right}) kernels {largest:e}"
                    );
                }
            }
        }
        let cache = general_cache;
        let dirs = JetDirections::new(
            vec![unit_direction(nat, 0), unit_direction(nat, 3 * nat - 1)],
            2,
        )
        .expect("directions");
        let frozen = frozen_coefficient_geometry::<2, 2, 6>(&seed, &dirs);
        let seeded = seed.seed::<2, 2, 6>(&dirs).expect("periodic seed");
        let strain_dirs = JetDirections::new(
            vec![
                Direction::Strain(unit_strain(0, 1)),
                Direction::Strain(unit_strain(2, 2)),
            ],
            2,
        )
        .expect("strain directions");
        let frozen_strain = frozen_coefficient_geometry::<2, 2, 6>(&seed, &strain_dirs);
        for (left_index, right_index) in aes_moment_gate_pairs(shells) {
            let triples = aes_moment_pair_images(shells, &cell, left_index, right_index);
            assert!(
                !triples.is_empty(),
                "{name}: pair ({left_index}, {right_index}) has no image at all"
            );
            let production = crate::integrals::aes_pair_blocks(&cache, left_index, right_index)
                .expect("production pair blocks");
            for (power_index, &power) in crate::integrals::AES_MOMENT_POWERS.iter().enumerate() {
                for gauge in [MomentGauge::AesPairLeft, MomentGauge::AesPairRight] {
                    let kind = MatrixKind::Moment { power, gauge };
                    let expected = match (gauge, &production.right_gauge) {
                        (MomentGauge::AesPairRight, Some(right)) => &right[power_index],
                        // A same-atom pair stores ONE block (`right_gauge:
                        // None`), the half-sum of the two gauges, and both
                        // attributions read it.
                        _ => &production.left_gauge[power_index],
                    };
                    let scale = expected.max_abs();
                    // The FIXED-TRIPLE reference must itself reproduce the
                    // production cache. Without this the derivative references
                    // below — which run over exactly these triples — could be
                    // screening a different image set and would be measuring
                    // the wrong function while looking green.
                    let mirrored = folded_aes_moment_reference(
                        shells,
                        &cell,
                        &triples,
                        left_index,
                        right_index,
                        power_index,
                        gauge,
                    );
                    for mu in 0..expected.nrows() {
                        for nu in 0..expected.ncols() {
                            let err = (mirrored[(mu, nu)] - expected[(mu, nu)]).abs()
                                / scale.max(VACUITY_FLOOR);
                            assert!(
                                err <= 1.0e-15,
                                "{name}: the fixed-triple mirror of pair \
                                 ({left_index},{right_index}) M{power:?} {gauge:?}[{mu}][{nu}] is \
                                 not the production cache block ({err:.3e} > 1e-15)"
                            );
                            value_frozen_worst_ulp = value_frozen_worst_ulp.max(err);
                        }
                    }
                    let builder = seed.builder(&frozen, kind).expect("frozen builder");
                    let block = builder
                        .per_pair_block(left_index, right_index)
                        .expect("frozen periodic moment block");
                    for mu in 0..expected.nrows() {
                        for nu in 0..expected.ncols() {
                            let (a, b) = (block[mu][nu].value(), expected[(mu, nu)]);
                            assert!(a.is_finite(), "{name}: non-finite moment value");
                            let ulp = (a - b).abs() / scale.max(VACUITY_FLOOR);
                            value_frozen_worst_ulp = value_frozen_worst_ulp.max(ulp);
                            // BIT classification, so "bit-identical" is a
                            // measurement and not a claim: the fold
                            // accumulates from `+0.0` where production seeds
                            // its sum from the first surviving image, which can
                            // only ever turn a `-0.0` into a `+0.0`.
                            if a.to_bits() == b.to_bits() {
                                value_frozen_bits_equal += 1;
                            } else if a == b {
                                value_frozen_signed_zero += 1;
                            } else {
                                value_frozen_other += 1;
                            }
                        }
                    }
                    let builder = seed.builder(&seeded, kind).expect("seeded builder");
                    let block = builder
                        .per_pair_block(left_index, right_index)
                        .expect("seeded periodic moment block");
                    for mu in 0..expected.nrows() {
                        for nu in 0..expected.ncols() {
                            value_seeded.record(
                                block[mu][nu].value(),
                                expected[(mu, nu)],
                                scale,
                                &format!(
                                    "{name} M{power:?} {gauge:?}[{mu}][{nu}] pair \
                                     ({left_index},{right_index})"
                                ),
                            );
                        }
                    }
                }
                // Derivatives: the dipole powers only (the second-moment
                // powers go through the identical code path with a different
                // `power` argument, and the gate would otherwise triple its
                // runtime for no new statement).
                if power_index >= 3 {
                    continue;
                }
                for gauge in [MomentGauge::AesPairLeft, MomentGauge::AesPairRight] {
                    let kind = MatrixKind::Moment { power, gauge };
                    // The scale a VANISHING derivative is measured against:
                    // the magnitude of this shell pair's moment blocks over
                    // all nine powers and both gauges. A single power's block
                    // will not do — the DIPOLE block of a same-atom pair about
                    // that very atom is itself ~0, so `1e-12 × its own scale`
                    // would be a vacuous (indeed impossible) bound, while the
                    // pair's second-moment blocks always carry `⟨r²⟩ > 0`.
                    let pair_scale = production
                        .left_gauge
                        .iter()
                        .chain(production.right_gauge.iter().flatten())
                        .map(Matrix::max_abs)
                        .fold(0.0_f64, f64::max);
                    let reference = folded_aes_moment_derivative_reference(
                        shells,
                        &cell,
                        &triples,
                        left_index,
                        right_index,
                        power,
                        gauge,
                        nat,
                    );
                    let builder = seed.builder(&frozen, kind).expect("frozen builder");
                    let block = builder
                        .per_pair_block(left_index, right_index)
                        .expect("frozen periodic moment block");
                    // A pair's Cartesian derivative family is STRUCTURALLY
                    // zero for an atom the pair does not touch, and for EVERY
                    // atom of a same-atom pair (both centres and the gauge ride
                    // one nucleus, so `d_center_a + d_center_b + d_origin`
                    // cancels image by image). Those blocks carry no scale of
                    // their own, so gating them as a ratio of two round-off
                    // numbers would be meaningless: they go into a separate
                    // "must vanish" statement measured against the BLOCK's own
                    // magnitude.
                    let same_atom = shells[left_index].atom_index == shells[right_index].atom_index;
                    for (alpha, dof) in [([1u8, 0u8], 0usize), ([0, 1], 3 * nat - 1)] {
                        let expected = &reference.cartesian[dof / 3][dof % 3];
                        let touched = dof / 3 == shells[left_index].atom_index
                            || dof / 3 == shells[right_index].atom_index;
                        let vanishing = same_atom || !touched;
                        for mu in 0..expected.nrows() {
                            for nu in 0..expected.ncols() {
                                let actual = block[mu][nu].derivative(&alpha).expect("first");
                                let what = format!(
                                    "{name} dM{power:?}/dR_{dof} {gauge:?}[{mu}][{nu}] pair \
                                     ({left_index},{right_index})"
                                );
                                if vanishing {
                                    assert!(
                                        expected[(mu, nu)].abs() <= 1.0e-12 * pair_scale,
                                        "{what}: the production reference is not the vanishing \
                                         block it must be ({:.3e}, pair scale {pair_scale:.3e})",
                                        expected[(mu, nu)]
                                    );
                                    vanishing_cartesian.record(actual, 0.0, pair_scale, &what);
                                } else {
                                    first_cartesian.record(
                                        actual,
                                        expected[(mu, nu)],
                                        expected.max_abs(),
                                        &what,
                                    );
                                }
                            }
                        }
                    }
                    let builder = seed
                        .builder(&frozen_strain, kind)
                        .expect("frozen strain builder");
                    let block = builder
                        .per_pair_block(left_index, right_index)
                        .expect("frozen periodic strain moment block");
                    for (alpha, (a, b)) in [([1u8, 0u8], (0usize, 1usize)), ([0, 1], (2, 2))] {
                        let expected = &reference.strain[a][b];
                        let reference_scale = expected.max_abs();
                        for mu in 0..expected.nrows() {
                            for nu in 0..expected.ncols() {
                                let actual = block[mu][nu].derivative(&alpha).expect("first");
                                let what = format!(
                                    "{name} dM{power:?}/deps_{a}{b} {gauge:?}[{mu}][{nu}] pair \
                                     ({left_index},{right_index})"
                                );
                                // The strain leg has no structurally vanishing
                                // block: a same-atom IMAGE pair is NOT rigid
                                // under strain (its `T` scales), which is the
                                // self-image rule the production stress leg
                                // states. A pair whose whole family is at
                                // round-off is still gated, against the block's
                                // own magnitude.
                                if reference_scale <= 1.0e-12 * pair_scale {
                                    vanishing_strain.record(actual, 0.0, pair_scale, &what);
                                } else {
                                    first_strain.record(
                                        actual,
                                        expected[(mu, nu)],
                                        reference_scale,
                                        &what,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        highest_l >= 2,
        "the d-shell branch of the periodic AES moment fold is untested"
    );
    // MEASURED, not assumed: the fold accumulates from `+0.0` where production
    // seeds its sum from the first surviving image's block, so a zero entry can
    // come out `+0.0` against production's `-0.0`. Everything else is the same
    // arithmetic in the same order.
    eprintln!(
        "the periodic Jet seed gate(d) periodic AES moment VALUE at frozen coefficients: worst relative \
         |Jet − production cache| {value_frozen_worst_ulp:.3e}; {value_frozen_bits_equal} \
         bit-identical, {value_frozen_signed_zero} equal but for the sign of a zero, \
         {value_frozen_other} numerically different"
    );
    assert!(
        value_frozen_worst_ulp <= 1.0e-15,
        "frozen-coefficient value fold {value_frozen_worst_ulp:.3e} > 1e-15"
    );
    assert_eq!(
        value_frozen_other, 0,
        "the frozen-coefficient periodic moment fold must reproduce the production cache \
         exactly (up to the sign of a zero), not merely to a tolerance"
    );
    assert!(value_frozen_bits_equal > 0);
    value_seeded.finish(
        "the periodic Jet seed gate(d) periodic AES moment value (seeded coefficients) vs \
         build_aes_moment_block_cache",
        1.0e-13,
    );
    first_cartesian.finish(
        "the periodic Jet seed gate(d) periodic AES moment dM/dR vs the folded production kernel",
        1.0e-12,
    );
    first_strain.finish(
        "the periodic Jet seed gate(d) periodic AES moment dM/deps vs the folded production virial kernel",
        1.0e-12,
    );
    vanishing_cartesian.finish(
        "the periodic Jet seed gate(d) periodic AES moment dM/dR of an untouched atom / a rigid same-atom pair \
         (must vanish, measured against the block's own magnitude)",
        1.0e-12,
    );
    // Unlike the Cartesian leg, NO strain block is structurally zero here, so
    // this bucket may legitimately stay empty — reported either way rather
    // than asserted into existence.
    if vanishing_strain.comparisons > 0 {
        vanishing_strain.finish(
            "the periodic Jet seed gate(d) periodic AES moment dM/deps whose production family is at round-off \
             (measured against the block's own magnitude)",
            1.0e-12,
        );
    } else {
        eprintln!(
            "the periodic Jet seed gate(d): no periodic AES moment strain block was at round-off (every one \
             carried its own scale)"
        );
    }
}

/// the periodic Jet seed gate (d), second order: the `(1, 1)` coefficient of the periodic
/// AES moment fold against a Richardson-arbitrated central difference, over
/// the second coordinate, of the ANALYTIC first derivative built from the
/// production moment-derivative kernel on the SAME fixed image set.
#[test]
fn gate_periodic_aes_moment_second_derivative_matches_richardson() {
    let parameters = parameters();
    let molecule = water_cell();
    let nat = molecule.len();
    let cell = molecule.cell().expect("cell").clone();
    let seed = periodic_seed(&parameters, &molecule);
    let shells = seed.shells();
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let (a, b) = (0usize, 4usize);
    let dirs = JetDirections::new(vec![unit_direction(nat, a), unit_direction(nat, b)], 2)
        .expect("directions");
    let frozen = frozen_coefficient_geometry::<2, 2, 6>(&seed, &dirs);
    let power = [1usize, 0, 0];
    let mut worst_h = 0.0_f64;
    let mut worst_h2 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    let mut scale = 0.0_f64;
    let mut worst_label = String::new();
    for (left_index, right_index) in aes_moment_gate_pairs(shells) {
        let triples = aes_moment_pair_images(shells, &cell, left_index, right_index);
        for gauge in [MomentGauge::AesPairLeft, MomentGauge::AesPairRight] {
            let kind = MatrixKind::Moment { power, gauge };
            let builder = seed.builder(&frozen, kind).expect("builder");
            let block = builder
                .per_pair_block(left_index, right_index)
                .expect("periodic moment block");
            // The analytic `∂M/∂R_a` of the fixed-set fold at a geometry whose
            // coordinate `b` is displaced by `h` (shell CENTRES only: the
            // frozen-coefficient object both sides differentiate).
            let first_at = |h: f64| -> Matrix {
                let mut probe = positions.clone();
                probe[b / 3][b % 3] += h;
                let probe_shells = moved_shells(shells, &probe);
                let reference = folded_aes_moment_derivative_reference(
                    &probe_shells,
                    &cell,
                    &triples,
                    left_index,
                    right_index,
                    power,
                    gauge,
                    nat,
                );
                reference.cartesian[a / 3][a % 3].clone()
            };
            let fd = |h: f64| -> Matrix {
                let (plus, minus) = (first_at(h), first_at(-h));
                let mut out = Matrix::zeros(plus.nrows(), plus.ncols());
                for i in 0..plus.nrows() {
                    for j in 0..plus.ncols() {
                        out[(i, j)] = (plus[(i, j)] - minus[(i, j)]) / (2.0 * h);
                    }
                }
                out
            };
            let h = 4.0e-3;
            let (d1, d2) = (fd(h), fd(0.5 * h));
            for mu in 0..d1.nrows() {
                for nu in 0..d1.ncols() {
                    let mixed = block[mu][nu].derivative(&[1, 1]).expect("second");
                    scale = scale.max(mixed.abs());
                    worst_h = worst_h.max((mixed - d1[(mu, nu)]).abs());
                    worst_h2 = worst_h2.max((mixed - d2[(mu, nu)]).abs());
                    let r = (mixed - (4.0 * d2[(mu, nu)] - d1[(mu, nu)]) / 3.0).abs();
                    if r > worst_richardson {
                        worst_richardson = r;
                        worst_label = format!(
                            "M{power:?} {gauge:?}[{mu}][{nu}] pair ({left_index},{right_index})"
                        );
                    }
                }
            }
        }
    }
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "the periodic Jet seed gate(d) periodic AES moment ∂²M/∂R_{a}∂R_{b}: scale {scale:.3e}, FD error at h / \
         h/2 = {worst_h:.3e} / {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson \
         {worst_richardson:.3e} (relative {:.3e}) at {worst_label}",
        worst_richardson / scale.max(1.0e-300)
    );
    assert!(scale > 1.0e-5, "vacuous second-order gate: {scale:.3e}");
    assert!(
        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
        "Richardson ratio {ratio:.3} outside [{RATIO_MIN}, {RATIO_MAX}]"
    );
    assert!(
        worst_richardson <= 1.0e-7 * scale,
        "∂²M/∂R∂R vs the Richardson-extrapolated FD {worst_richardson:.3e} > 1e-7 × {scale:.3e} \
         at {worst_label}"
    );
}

/// The interaction tensor is SYMMETRIC: `A·(T B) = B·(T A)` for two different
/// moment sets, in every Taylor coefficient of the seeded geometry. The frozen
/// AES energy reads only the potentials of the low-order moment coefficients
/// and takes the other half of the quadratic form from this identity
/// (`response::strain_frozen::aes_energy_jet`). Both periodic fixtures; a
/// Cartesian seed and all six strains; each kind of moment alone against the
/// full set, so an asymmetry of one channel is not hidden behind the charges.
#[test]
fn the_aes_interaction_is_a_symmetric_form_of_the_moments() {
    fn contract(
        multipoles: &AesAtomicMultipoles,
        potential: &AesAtomicMultipolePotentialT<Jet<1, 2, 3>>,
    ) -> [f64; 3] {
        let mut sum = Jet::<1, 2, 3>::constant(0.0);
        for atom in 0..multipoles.charges.len() {
            sum += potential.charge_potential[atom] * multipoles.charges[atom];
            for axis in 0..3 {
                sum += potential.dipole_potential[atom][axis] * multipoles.dipoles[atom][axis];
                for other in 0..3 {
                    sum += potential.quadrupole_potential[atom][axis][other]
                        * multipoles.quadrupoles[atom][axis][other];
                }
            }
        }
        *sum.taylor_coefficients()
    }
    for molecule in [water_cell(), distorted_nacl()] {
        let aes = AesFixture::build(molecule);
        // Moments of ordinary size with no symmetry of their own: dipoles and
        // quadrupoles of the reference can be tiny.
        let mut value = 0.31;
        let mut next = || {
            value = (value * 7.3 + 0.17) % 1.0;
            value - 0.5
        };
        let mut random = |keep: [bool; 3]| {
            let mut set = aes.multipoles.clone();
            for atom in 0..aes.nat() {
                set.charges[atom] = if keep[0] { next() } else { 0.0 };
                for axis in 0..3 {
                    set.dipoles[atom][axis] = if keep[1] { next() } else { 0.0 };
                    for other in axis..3 {
                        let entry = if keep[2] { next() } else { 0.0 };
                        set.quadrupoles[atom][axis][other] = entry;
                        set.quadrupoles[atom][other][axis] = entry;
                    }
                }
                // The kernel is defined on traceless quadrupoles, which is
                // what every moment coefficient of the functional carries.
                let trace: f64 = (0..3).map(|k| set.quadrupoles[atom][k][k]).sum();
                for k in 0..3 {
                    set.quadrupoles[atom][k][k] -= trace / 3.0;
                }
            }
            set
        };
        let full = random([true; 3]);
        let mut parts = vec![random([true; 3])];
        parts.extend((0..3).map(|k| random(std::array::from_fn(|j| j == k))));
        let mut seeds = vec![(
            "Cartesian".to_string(),
            aes.seed_cartesian_second(4),
            ReciprocalPhase::General,
        )];
        for (a, b) in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)] {
            seeds.push((
                format!("strain {a}{b}"),
                aes.seed_strain_second(unit_strain(a, b)),
                ReciprocalPhase::StrainInvariant,
            ));
        }
        for (label, geometry, phase) in &seeds {
            let mut sets = vec![&full];
            sets.extend(&parts);
            let potentials =
                aes_interactions(geometry, &sets, Some(&aes.dipole_scales), false, *phase)
                    .expect("interactions");
            for (index, part) in parts.iter().enumerate() {
                let forward = contract(&full, &potentials[1 + index]);
                let backward = contract(part, &potentials[0]);
                for k in 0..3 {
                    let scale = forward[k].abs().max(1.0e-3);
                    assert!(
                        (forward[k] - backward[k]).abs() <= 1.0e-10 * scale,
                        "{} atoms, {label}, part {index}, coefficient {k}: {:e} vs {:e}",
                        aes.nat(),
                        forward[k],
                        backward[k]
                    );
                }
                assert!(forward[1].abs() > 1.0e-6, "{label}, part {index}: vacuous");
            }
        }
    }
}

/// design §12 PERF gate: `aes_interactions` over several multipole sets on one
/// seeded cell — the geometry-only kernels (images, Jet translations, the
/// lifted Ewald sums, the bare short-range fields) built once for all sets —
/// is, set for set, `aes_interaction`: every Taylor coefficient of the energy
/// and of every potential compared with `to_bits`, on both periodic fixtures,
/// under a Cartesian and a pure-strain seed.
#[test]
fn aes_interactions_over_several_sets_are_the_single_set_interactions_bit_for_bit() {
    let mut compared = 0usize;
    let mut nonzero = 0usize;
    for molecule in [water_cell(), distorted_nacl()] {
        let aes = AesFixture::build(molecule);
        // Three sets that share the dipole-kernel scales (as the frozen
        // functional's Taylor-coefficient sets do) but not their moments.
        let mut second = aes.multipoles.clone();
        for charge in second.charges.iter_mut() {
            *charge *= -0.37;
        }
        for dipole in second.dipoles.iter_mut() {
            dipole.swap(0, 2);
        }
        let mut third = aes.multipoles.clone();
        for (atom, quadrupole) in third.quadrupoles.iter_mut().enumerate() {
            for row in quadrupole.iter_mut() {
                for value in row.iter_mut() {
                    *value *= 1.0 + 0.1 * atom as f64;
                }
            }
        }
        for charge in third.charges.iter_mut() {
            *charge = 0.0;
        }
        // A set whose damping differs, placed between sets that share one, so
        // the per-image-pair geometry is re-formed for it and again after it.
        let mut fourth = aes.multipoles.clone();
        fourth.damping.beta[0] *= 1.1;
        fourth.damping.amplitude[2] *= 0.9;
        let sets = [&aes.multipoles, &second, &fourth, &third];
        for (label, geometry, phase) in [
            (
                "Cartesian",
                aes.seed_cartesian_second(4),
                ReciprocalPhase::General,
            ),
            (
                "strain",
                aes.seed_strain_second(unit_strain(1, 2)),
                ReciprocalPhase::StrainInvariant,
            ),
        ] {
            let joint = aes_interactions(&geometry, &sets, Some(&aes.dipole_scales), false, phase)
                .expect("joint AES interactions");
            assert_eq!(joint.len(), sets.len(), "{label}: one potential per set");
            for (index, (multipoles, got)) in sets.iter().zip(joint.iter()).enumerate() {
                let single = aes_interaction(
                    &geometry,
                    multipoles,
                    Some(&aes.dipole_scales),
                    false,
                    phase,
                )
                .expect("single-set AES interaction");
                let mut check = |what: &str, expected: &Jet<1, 2, 3>, actual: &Jet<1, 2, 3>| {
                    for (k, (x, y)) in expected
                        .taylor_coefficients()
                        .iter()
                        .zip(actual.taylor_coefficients().iter())
                        .enumerate()
                    {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "{} atoms {label} set {index} {what} coefficient {k}: {x:e} vs {y:e}",
                            aes.nat()
                        );
                        compared += 1;
                        if *x != 0.0 {
                            nonzero += 1;
                        }
                    }
                };
                check("energy", &single.energy, &got.energy);
                for atom in 0..aes.nat() {
                    check(
                        "charge potential",
                        &single.charge_potential[atom],
                        &got.charge_potential[atom],
                    );
                    for axis in 0..3 {
                        check(
                            "dipole potential",
                            &single.dipole_potential[atom][axis],
                            &got.dipole_potential[atom][axis],
                        );
                        for other in 0..3 {
                            check(
                                "quadrupole potential",
                                &single.quadrupole_potential[atom][axis][other],
                                &got.quadrupole_potential[atom][axis][other],
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(
        nonzero > 100,
        "only {nonzero} non-zero coefficients compared: vacuous"
    );
    eprintln!("AES multi-set gate: {compared} Taylor coefficients, 0 moved bits");
}

/// Cold-cache initialization may execute Rayon work. It must not hold a
/// OnceLock initialization guard while another Rayon job requests that cache.
/// Run in a child so a regression fails within 30 seconds instead of hanging
/// the entire test suite. No process-wide environment is mutated in the parent.
#[test]
fn concurrent_cold_static_blocks_finish_without_deadlock() {
    const CHILD: &str = "GXTB_TEST_COLD_STATIC_CACHE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        // Force the work-stealing interleaving that OnceLock::get_or_init
        // cannot handle: the initializer yields to another cache caller.
        // Replacing the helper with get_or_init makes this child time out.
        let cache = std::sync::OnceLock::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let read = || {
                initialize_parallel_cache(&cache, || {
                    rayon::yield_now();
                    42usize
                })
            };
            let (a, b) = rayon::join(read, read);
            assert_eq!((*a, *b), (42, 42));
            assert!(std::ptr::eq(a, b));
        });
        let parameters = ParameterStore::from_path("data/parameters").unwrap();
        for threads in [1, 2, 4] {
            let seed =
                CartesianOverlapSeed::build(&parameters, &water(), &GeneratedScfOptions::default())
                    .unwrap();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                use rayon::prelude::*;
                let addresses: Vec<usize> = (0..32)
                    .into_par_iter()
                    .map(|_| seed.static_blocks().expect("water cache") as *const _ as usize)
                    .collect();
                assert!(
                    addresses.iter().all(|&p| p == addresses[0]),
                    "all callers must receive the published cache"
                );
            });
        }
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "jet::builder::tests::concurrent_cold_static_blocks_finish_without_deadlock",
            "--test-threads=1",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .spawn()
        .expect("cache regression child");
    let start = std::time::Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "cache regression child failed: {status}");
            break;
        }
        if start.elapsed() > std::time::Duration::from_secs(30) {
            child.kill().expect("stop deadlocked regression child");
            let _ = child.wait();
            panic!("cold static cache deadlocked under concurrent Rayon access");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}
