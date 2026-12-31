// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the closed-shell periodic Raman tensor (theory §30.10).

use super::test_support::*;
use super::*;
use crate::dfpt::field::dielectric_response;
use crate::molecule::Atom;
use crate::periodic::Lattice;

fn water_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 8,
            position: [0.0, 0.0, -0.143225],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 1.489554, 1.136548],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, -1.489554, 1.136548],
        },
    ]
}

/// `α^cell` of `primitive` on `replication` (closed shell): the FD
/// reference of every discretization ladder, at 100× tighter SCF and solver
/// tolerances than the tensor's own run. At the tensor's tolerances `α^cell`
/// carries ~1.6e-9 of noise (measured, `lih_chain_ladder_diagnosis`), i.e.
/// ~1e-6 in the smallest central difference, which is the size of the `h²`
/// signal on a weak component (the LiH chain `[4,1,1]` `(0,1)` ratios read
/// 4.669 / 3.344 there and 3.993 / 3.997 at these tolerances).
fn alpha_cell(primitive: &Molecule, replication: [usize; 3]) -> [[f64; 3]; 3] {
    let mut options = scf_only();
    options.scf.energy_tolerance *= 1.0e-2;
    options.scf.density_tolerance *= 1.0e-2;
    options.scf.residual_tolerance *= 1.0e-2;
    options.scf.max_cycles = 2000;
    let mut config = tight_solver();
    config.tolerance *= 1.0e-2;
    let (mut generated, supercell) = state(primitive, replication, &options);
    let response = dielectric_response(
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("α^cell");
    response.require_converged().expect("converged α^cell");
    response.polarizability
}

/// The shared geometry of a closed-shell stack (the test-side copy of what
/// the engine builds).
fn geometry_of<'a>(
    stack: &'a FieldStack,
    ao_atom: &'a [usize],
    primitive_atoms: usize,
) -> StackGeometry<'a> {
    StackGeometry {
        weight: stack.weight(),
        sign: stack.sign,
        cells: stack.cells,
        nao_primitive: stack.nao_primitive,
        primitive_atoms,
        cell_translations: &stack.cell_translations,
        kpoints_cartesian: &stack.kpoints_cartesian,
        ao_position: &stack.ao_position,
        ao_atom,
        reciprocal: *stack.working.reciprocal(),
        torus: stack.torus,
        cell_shift: stack.shifted.then_some(stack.cell_shift.as_slice()),
    }
}

use super::super::field::FieldStack;

/// What the discretization gate measured on one grid.
struct DiscretizationRecord {
    /// `max |Δ|` over the probed coordinates (theory (30.13)).
    residue: f64,
    /// `max |FD − (tensor − Δ)|`.
    residual: f64,
    /// `max |FD − tensor|`.
    gap: f64,
    /// `max |tensor|` over the probed coordinates.
    scale: f64,
    /// The production companion (30.6*).
    metric_residue: f64,
}

/// THE [R12] GATE (theory §30.6): the displacement difference of the grid
/// `α^cell` equals `(30.10) − Δ` to Richardson accuracy, with `Δ` built from
/// the displacement responses and a `k` difference of the frame-invariant
/// `G`. Steps inside the crossing- AND tie-free window.
fn discretization_gate(
    primitive: &Molecule,
    replication: [usize; 3],
    coordinates: &[(usize, usize)],
    label: &str,
    with_fd: bool,
) -> DiscretizationRecord {
    let calc = calculator();
    let options = tight_options();
    let config = tight_solver();
    let (mut generated, supercell) = state(primitive, replication, &options);
    let started = std::time::Instant::now();
    let tensor = restricted_periodic_raman_tensor(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("periodic Raman tensor");
    eprintln!(
        "[{label}] tensor in {:.1?}: max |dα/du| {:.6e}, metric residue {:.3e}, interchange \
         residue {:.3e}, ASR {:.3e}, asymmetry {:.3e}, multiplier anti-Herm {:.3e}, Im {:.3e}, \
         identity {:.3e}, interpolant {:.3e}",
        started.elapsed(),
        tensor.max_abs(),
        tensor.metric_grid_residue,
        tensor.interchange_residue,
        tensor.sum_rule_residual,
        tensor.asymmetry,
        tensor.multiplier_antihermiticity,
        tensor.imaginary_residue,
        tensor.operator_identity_defect,
        tensor.interpolant_defect
    );
    // Where the tensor's time went (a no-op unless RUST_GXTB_PROFILE is set).
    crate::profiler::print_profile_report();
    tensor.require_analytic().expect("analytic");
    let scale_all = tensor.max_abs();
    assert!(scale_all > 1.0e-2, "vacuous: max |dα/du| {scale_all:.3e}");
    assert!(
        tensor.sum_rule_residual <= 1.0e-8 * scale_all,
        "the acoustic sum rule is exact on any grid (theory §30.10 gate 3): {:.3e}",
        tensor.sum_rule_residual
    );
    assert!(
        tensor.asymmetry <= 1.0e-8 * scale_all,
        "(a, b) asymmetry {:.3e}",
        tensor.asymmetry
    );
    assert!(
        tensor.operator_identity_defect <= 1.0e-10,
        "M − Mᴴ ≠ i∂𝔰: {:.3e}",
        tensor.operator_identity_defect
    );
    assert!(
        tensor.multiplier_antihermiticity <= 1.0e-8,
        "ε^(ab) not Hermitian: {:.3e}",
        tensor.multiplier_antihermiticity
    );
    assert!(
        tensor.imaginary_residue <= 1.0e-10,
        "Im {:.3e}",
        tensor.imaginary_residue
    );

    // Δ from the displacement responses.
    let legs = solve_legs(
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("legs");
    let columns =
        DisplacementColumns::build(&calc, &generated, &supercell, &options).expect("columns");
    let stack = &legs.stack;
    let primitive_atoms = supercell.len() / stack.cells;
    let ao_atom = primitive_ao_atoms(&generated, stack.nao_primitive).expect("AO atoms");
    let geometry = geometry_of(stack, &ao_atom, primitive_atoms);
    let mut record = DiscretizationRecord {
        residue: 0.0,
        residual: 0.0,
        gap: 0.0,
        scale: 0.0,
        metric_residue: tensor.metric_grid_residue,
    };
    for &(atom, axis) in coordinates {
        let coordinate = 3 * atom + axis;
        let (fock_cells, overlap_cells) =
            displacement_cells(&geometry, &columns.fock, &columns.overlap, atom, axis)
                .expect("displacement blocks");
        let leg = displacement_leg_closed(
            stack,
            &mut generated,
            &options,
            &config,
            &fock_cells,
            &overlap_cells,
        );
        let (delta, defect) = grid_residue_channel(
            &stack.images,
            &stack.derivatives,
            stack.occupied,
            &legs.families,
            stack.sign,
            stack.weight(),
            2.0,
            &leg,
        );
        assert!(defect <= 1.0e-8, "U^(u) interpolant defect {defect:.3e}");
        if !with_fd {
            // The coarse arm of the refinement gate: Δ and the tensor only
            // (the identity on this grid is gate 1's own measurement).
            let residue = delta.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
            let scale = tensor.dalpha_du[coordinate]
                .iter()
                .flatten()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            eprintln!("[{label}] u({atom},{axis}): |Δ| {residue:.3e}, scale {scale:.3e} (no FD)");
            record.residue = record.residue.max(residue);
            record.scale = record.scale.max(scale);
            continue;
        }
        let window = crossing_margin(primitive, replication, atom).min(tie_margin(
            primitive,
            replication,
            atom,
        ));
        let Some(steps) = steps(window, FD_STEP_CAP, FD_STEP_FLOOR) else {
            panic!(
                "[{label}] ({atom}, {axis}): no crossing/tie-free window ({window:.3e} bohr) — \
                 choose another fixture"
            );
        };
        let analytic = tensor.dalpha_du[coordinate];
        let scale = analytic
            .iter()
            .flatten()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let fd = richardson3x3(
            steps,
            |s| alpha_cell(&displaced(primitive, atom, axis, s), replication),
            1.0e-7 * scale.max(1.0),
            label,
        );
        let mut residual = 0.0f64;
        let mut gap = 0.0f64;
        let mut residue = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                residual = residual.max((fd[a][b] - (analytic[a][b] - delta[a][b])).abs());
                gap = gap.max((fd[a][b] - analytic[a][b]).abs());
                residue = residue.max(delta[a][b].abs());
                eprintln!(
                    "[{label}] u({atom},{axis}) α_{a}{b}: FD {:+.10e} analytic {:+.10e} Δ \
                     {:+.4e} FD−(analytic−Δ) {:+.2e}",
                    fd[a][b],
                    analytic[a][b],
                    delta[a][b],
                    fd[a][b] - (analytic[a][b] - delta[a][b])
                );
            }
        }
        eprintln!(
            "[{label}] u({atom},{axis}): window {window:.3e} (steps {steps:?}), |FD − tensor| \
             {gap:.3e}, |Δ| {residue:.3e}, |FD − (tensor − Δ)| {residual:.3e}, scale {scale:.3e}, \
             U^(u) interpolant defect {defect:.3e}"
        );
        record.residue = record.residue.max(residue);
        record.residual = record.residual.max(residual);
        record.gap = record.gap.max(gap);
        record.scale = record.scale.max(scale);
    }
    record
}

/// GATE 1 (theory §30.6, [R12]) on distorted NaCl `[2,2,2]`: the grid
/// derivative of `α^cell` is (30.10) − Δ; Δ is NOT vacuous there, so the
/// identity is tested where it matters.
#[test]
fn the_grid_derivative_of_alpha_cell_is_the_tensor_minus_the_grid_residue() {
    let record = discretization_gate(
        &distorted_nacl(),
        [2, 2, 2],
        &[(1, 0), (0, 2)],
        "periodic Raman gate 1 NaCl [2,2,2]",
        true,
    );
    eprintln!(
        "periodic Raman gate 1 NaCl [2,2,2]: |Δ| {:.3e}, |FD − tensor| {:.3e}, |FD − (tensor − Δ)| {:.3e}, \
         scale {:.3e}, metric residue {:.3e}",
        record.residue, record.gap, record.residual, record.scale, record.metric_residue
    );
    assert!(
        record.residual <= 1.0e-5 * record.scale,
        "the grid derivative of α^cell is NOT (30.10) − Δ: {:.3e} on {:.3e}",
        record.residual,
        record.scale
    );
    assert!(
        record.residue >= 10.0 * record.residual,
        "Δ ({:.3e}) is not resolved above the FD residual ({:.3e}): the identity is untested",
        record.residue,
        record.residual
    );
}

/// GATE 1, refinement arm (theory §30.6 point 3): on `[3,3,3]` the same
/// identity holds and Δ is SMALLER than on `[2,2,2]` (gate 1's number is
/// re-measured here so the comparison is within one run).
///
/// `#[ignore]`: design §12 (the heavy-gate backlog) entry 8. The `[2,2,2]` tensor measured 934 s
/// (AES 415 s over 144 calls, the frozen-kernel Jet 352 s over 9 calls,
/// pairs 81 s, columns 53 s, legs 32 s); `[3,3,3]` extrapolates to ≈2.5–3 h
/// per tensor and ≈4 h for this gate with its FD arm. It is kept as written
/// (not weakened) and runs when the heavy-gate backlog entry closes.
#[test]
#[ignore]
fn the_grid_residue_shrinks_under_refinement() {
    // The coarse arm re-measures Δ and the metric residue on [2,2,2] in this
    // run (its FD identity is gate 1's); the fine arm is the full gate.
    let coarse = discretization_gate(
        &distorted_nacl(),
        [2, 2, 2],
        &[(1, 0)],
        "periodic Raman refinement NaCl [2,2,2]",
        false,
    );
    let fine = discretization_gate(
        &distorted_nacl(),
        [3, 3, 3],
        &[(1, 0)],
        "periodic Raman refinement NaCl [3,3,3]",
        true,
    );
    eprintln!(
        "periodic Raman refinement: |Δ| {:.3e} -> {:.3e}; metric residue {:.3e} -> {:.3e}; |FD − (tensor \
         − Δ)| {:.3e} / {:.3e}",
        coarse.residue,
        fine.residue,
        coarse.metric_residue,
        fine.metric_residue,
        coarse.residual,
        fine.residual
    );
    assert!(
        fine.residual <= 1.0e-5 * fine.scale,
        "[3,3,3] identity: {:.3e}",
        fine.residual
    );
    assert!(
        fine.residue < coarse.residue,
        "Δ does not shrink under refinement: {:.3e} -> {:.3e}",
        coarse.residue,
        fine.residue
    );
    assert!(
        fine.metric_residue < coarse.metric_residue,
        "the metric residue does not shrink under refinement: {:.3e} -> {:.3e}",
        coarse.metric_residue,
        fine.metric_residue
    );
}

/// design §12 (the heavy-gate backlog) probe for the `[4,4,4]` step of the refinement ladder: build
/// the supercell state with its derivative buffers and the displacement
/// columns, printing the sizes and times of each stage. Run it inside a
/// memory-capped scope (`MemoryMax`) under `/usr/bin/time -v`: the peak
/// resident set and the stage it reached are the measured record.
#[test]
#[ignore]
fn memory_probe_nacl_444() {
    let calc = calculator();
    let options = tight_options();
    let replication = [4, 4, 4];
    let started = std::time::Instant::now();
    let supercell = crate::phonon::supercell::build_supercell(&distorted_nacl(), replication)
        .expect("supercell");
    let atoms = supercell.molecule.len();
    eprintln!(
        "[periodic Raman the heavy-gate backlog probe NaCl [4,4,4]] {atoms} atoms; generating the state with derivative buffers"
    );
    let (generated, supercell) = state(&distorted_nacl(), replication, &options);
    let nao = generated.overlap.nrows();
    let family_bytes = 3 * atoms * nao * nao * 8;
    eprintln!(
        "[periodic Raman the heavy-gate backlog probe NaCl [4,4,4]] state in {:.1?}: nao {nao}, one 3N derivative family \
         {:.2} GiB",
        started.elapsed(),
        family_bytes as f64 / (1u64 << 30) as f64
    );
    let columns =
        DisplacementColumns::build(&calc, &generated, &supercell, &options).expect("columns");
    eprintln!(
        "[periodic Raman the heavy-gate backlog probe NaCl [4,4,4]] displacement columns ({} Fock, {} overlap) in {:.1?}",
        columns.fock.len(),
        columns.overlap.len(),
        started.elapsed()
    );
}

/// The grid residue along ONE periodic direction: the LiH chain (vacuum in
/// `y`, `z`, so only the chain axis is sampled) on `[N,1,1]`. Δ (and its
/// production companion) decay with `N`; the identity holds at the ends of
/// the ladder.
#[test]
fn the_grid_residue_decays_along_a_chain() {
    let chain = lithium_hydride_chain();
    let mut residues = Vec::new();
    for n in [2usize, 3, 4, 6] {
        let record = discretization_gate(
            &chain,
            [n, 1, 1],
            &[(1, 0)],
            &format!("periodic Raman LiH chain [{n},1,1]"),
            true,
        );
        assert!(
            record.residual <= 1.0e-5 * record.scale,
            "[{n},1,1] identity: {:.3e}",
            record.residual
        );
        residues.push((n, record.residue, record.metric_residue));
    }
    eprintln!("periodic Raman LiH chain ladder (N, |Δ|, metric residue): {residues:?}");
    for pair in residues.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "Δ does not decay along the chain: {residues:?}"
        );
    }
}

/// GATE 7 (unit identity): at the GROUND density the AES displacement
/// derivative is the Born charges' AES term,
/// `Tr(P ∂_uD^{AES}_a)/N_cells = −aes_field_frozen_derivative[κγ][a]` (the AES
/// dipoles are linear in `P`), and the term is not vacuous.
#[test]
fn the_aes_term_at_the_ground_density_is_the_born_charge_aes_term() {
    let calc = calculator();
    let options = tight_options();
    let replication = [2, 1, 1];
    let (generated, supercell) = state(&distorted_nacl(), replication, &options);
    let cells: usize = replication.iter().product();
    let primitive_atoms = supercell.len() / cells;
    let aes = AesFieldGeometry::build(&calc, &supercell, &options, &generated)
        .expect("AES geometry")
        .expect("the AES channel is active by default");
    let born = super::super::field::aes_field_frozen_derivative(&generated, primitive_atoms, cells, None)
        .expect("Born AES term");
    let density = generated.electronic_state.density.clone().expect("P");
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for atom in 0..primitive_atoms {
        for axis in 0..3 {
            let derivative = aes
                .displacement_derivative(&generated, &supercell, primitive_atoms, cells, atom, axis)
                .expect("∂D/∂u");
            for a in 0..3 {
                let value = density.trace_product(&derivative[a]).expect("trace") / cells as f64;
                let reference = -born[3 * atom + axis][a];
                worst = worst.max((value - reference).abs());
                scale = scale.max(reference.abs());
            }
        }
    }
    eprintln!("periodic Raman AES unit gate: worst {worst:.3e} on scale {scale:.3e}");
    assert!(scale > 1.0e-4, "vacuous AES term: {scale:.3e}");
    assert!(
        worst <= 1.0e-10 * scale.max(1.0),
        "AES term vs Born: {worst:.3e}"
    );
}

/// GATE 2 (theory §30.8): water in growing cubic boxes. The cell tensor
/// against the molecular analytic Raman tensor seen through the image
/// lattice: the Lorentz field IN TENSOR FORM plus the permanent-dipole term
/// `L(∂β·μ₀ + β·∂μ₀)`, both analytic, leaving `O(V^{-5/3})`.
#[test]
fn the_big_box_limit_is_the_lorentz_corrected_molecular_raman_tensor() {
    let calc = calculator();
    let isolated = Molecule::new(water_atoms(), 0).expect("water");
    let options = scf_only();
    let molecular = crate::response::raman::analytic_raman_tensor(&calc, &isolated, &options)
        .expect("molecular Raman");
    let alpha = crate::response::static_polarizability(&calc, &isolated, &options)
        .expect("molecular α")
        .tensor;
    let beta = crate::response::hyperpolarizability::analytic_hyperpolarizability(
        &calc, &isolated, &options,
    )
    .expect("molecular β")
    .tensor;
    let coordinates: Vec<usize> = (0..3 * isolated.len()).collect();
    let dbeta = crate::response::hyper_raman::analytic_hyper_raman_derivatives(
        &calc,
        &isolated,
        &options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        &coordinates,
    )
    .expect("molecular ∂β/∂R")
    .dbeta_dr;
    let apt = crate::response::apt::analytic_apt(&calc, &isolated, &options).expect("APT");
    let reference = MolecularReference {
        dalpha: molecular.dalpha_dr,
        alpha,
        beta,
        dbeta,
        mu: permanent_dipole(&isolated),
        apt,
    };
    big_box_gate("periodic Raman big box water", &reference, |side| {
        Molecule::new(water_atoms(), 0).expect("water").with_cell(
            Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("box"),
        )
    });
}

/// GATE 4: a lattice-vector shift of one atom's AOs leaves the tensor
/// unchanged; the crystal-only covariant piece is reported and must be far
/// larger than the residual.
#[test]
fn the_tensor_is_independent_of_the_periodic_representative() {
    let calc = calculator();
    let options = tight_options();
    let replication = [3, 1, 1];
    let (mut generated, supercell) = state(&distorted_nacl(), replication, &options);
    let config = tight_solver();
    let reference = restricted_periodic_raman_tensor(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("tensor");
    let cells: usize = replication.iter().product();
    let nao_primitive = generated.scc_potential.overlap.nrows() / cells;
    let atoms = primitive_ao_atoms(&generated, nao_primitive).expect("AO atoms");
    let shift = RepresentativeShift {
        cell_shift: atoms
            .iter()
            .map(|&atom| if atom == 1 { 1 } else { 0 })
            .collect(),
    };
    let shifted = restricted_periodic_raman_tensor(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        Some(&shift),
    )
    .expect("tensor, shifted representative");
    let scale = reference.max_abs();
    let worst = worst_gap(&reference.dalpha_du, &shifted.dalpha_du);
    let covariant = max_abs_raman(&reference.covariant);
    eprintln!(
        "periodic Raman representative gate (NaCl {replication:?}): |dα/du| {scale:.6e}, covariant piece \
         {covariant:.6e}, shift residual {worst:.3e}, metric residue {:.3e} vs {:.3e}",
        reference.metric_grid_residue, shifted.metric_grid_residue
    );
    assert!(scale > 1.0e-2, "vacuous: {scale:.3e}");
    assert!(
        worst <= 1.0e-8 * scale,
        "the tensor moved by {worst:.3e} under a shift"
    );
    assert!(
        covariant > 1.0e4 * worst.max(1.0e-14),
        "the covariant piece ({covariant:.3e}) is not resolved above the residual ({worst:.3e})"
    );
}

/// GATE 6 (non-vacuity): on a dispersive cell the crystal-only pieces —
/// the `i𝔰^{(u)}U^{k_a}` part of (30.6) and the covariant right-hand side of
/// the pair solves — are both large against the gate residuals.
#[test]
fn the_crystal_only_pieces_are_not_vacuous() {
    let calc = calculator();
    let options = tight_options();
    let replication = [3, 1, 1];
    let config = tight_solver();
    let (mut generated, supercell) = state(&distorted_nacl(), replication, &options);
    let full = restricted_periodic_raman_tensor_inner(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
        true,
    )
    .expect("tensor");
    let naive = restricted_periodic_raman_tensor_inner(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
        false,
    )
    .expect("tensor without the covariant pieces");
    let scale = full.max_abs();
    let explicit = max_abs_raman(&full.covariant);
    let total = worst_gap(&full.dalpha_du, &naive.dalpha_du);
    eprintln!(
        "periodic Raman non-vacuity (NaCl {replication:?}): |dα/du| {scale:.6e}; explicit covariant piece \
         {explicit:.3e}; every covariant piece dropped moves the tensor by {total:.3e}"
    );
    assert!(
        explicit > 1.0e-3 * scale,
        "explicit covariant piece vacuous: {explicit:.3e}"
    );
    assert!(
        total > explicit * 1.0e-3 && total > 1.0e-3 * scale,
        "the covariant pieces together are vacuous: {total:.3e}"
    );
}

/// The AES field channel's displacement derivative through the
/// multi-potential entry (one moment-block build for the three dipole
/// potentials, `ad73db0`) is the single-potential route BIT FOR BIT: every
/// entry of all three matrices at every coordinate of distorted NaCl
/// `[2,1,1]` (two cells, so the per-cell accumulation order is exercised).
#[test]
fn the_multi_potential_aes_derivative_is_the_single_potential_route_bit_for_bit() {
    let calc = calculator();
    let options = tight_options();
    let replication = [2, 1, 1];
    let (generated, supercell) = state(&distorted_nacl(), replication, &options);
    let cells: usize = replication.iter().product();
    let primitive_atoms = supercell.len() / cells;
    let nat = supercell.len();
    let aes = AesFieldGeometry::build(&calc, &supercell, &options, &generated)
        .expect("AES geometry")
        .expect("the AES channel is active by default");
    let (mut compared, mut largest) = (0usize, 0.0f64);
    for atom in 0..primitive_atoms {
        for axis in 0..3 {
            let fast = aes
                .displacement_derivative(&generated, &supercell, primitive_atoms, cells, atom, axis)
                .expect("the multi-potential derivative");
            for (a, matrix) in fast.iter().enumerate() {
                let mut dipole = [0.0f64; 3];
                dipole[a] = -1.0;
                let potential = crate::formula::AesAtomicMultipolePotential {
                    energy: 0.0,
                    charge_potential: vec![0.0; nat],
                    dipole_potential: vec![dipole; nat],
                    quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
                };
                let mut reference = Matrix::zeros(matrix.nrows(), matrix.ncols());
                for cell in 0..cells {
                    let coordinate = 3 * (cell * primitive_atoms + atom) + axis;
                    let column =
                        crate::integrals::aes_fock_from_potential_geometry_derivative_periodic(
                            &aes.view,
                            &supercell,
                            &generated.scc_potential.shells,
                            &aes.items,
                            &aes.options_local,
                            &aes.basis_cn_derivatives,
                            &potential,
                            coordinate,
                        )
                        .expect("the single-potential derivative");
                    reference.add_assign(&column).expect("add");
                }
                for (x, y) in matrix.data().iter().zip(reference.data()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "atom {atom} axis {axis} field {a}: {x:e} vs {y:e}"
                    );
                    largest = largest.max(x.abs());
                    compared += 1;
                }
            }
        }
    }
    eprintln!(
        "periodic Raman AES multi-potential switch: {compared} entries to_bits-equal to the \
         single-potential route (largest |entry| {largest:.3e})"
    );
    assert!(
        largest > 1.0e-6,
        "vacuous: the largest entry is {largest:.3e}"
    );
}

/// The chain gate's first complete run refused the LiH chain `[4,1,1]`
/// ladder of `u(1, x)`: component `(0,1)` gave the Richardson ratio 4.669
/// (coarse −3.93e-6, fine −8.43e-7, steps 6e-3 / 3e-3 / 1.5e-3). Noise or an
/// `h⁴` share? `α^cell` at four steps (one more than the gate) at the gate's
/// tolerances and at 100× tighter SCF and solver tolerances: the central
/// differences, both Richardson ratios per component, and the `α^cell`
/// difference between the two tolerance sets (the noise the gate's ladder
/// actually carries). `#[ignore]`, run on demand.
#[test]
#[ignore]
fn lih_chain_ladder_diagnosis() {
    let chain = lithium_hydride_chain();
    let replication = [4, 1, 1];
    let (atom, axis) = (1usize, 0usize);
    let steps = [6.0e-3, 3.0e-3, 1.5e-3, 7.5e-4];
    let alpha = |step: f64, tighter: bool| -> Option<[[f64; 3]; 3]> {
        let mut options = scf_only();
        let mut config = tight_solver();
        if tighter {
            options.scf.energy_tolerance *= 1.0e-2;
            options.scf.density_tolerance *= 1.0e-2;
            options.scf.residual_tolerance *= 1.0e-2;
            options.scf.max_cycles = 2000;
            config.tolerance *= 1.0e-2;
        }
        let primitive = displaced(&chain, atom, axis, step);
        let supercell = crate::phonon::supercell::build_supercell(&primitive, replication)
            .expect("supercell")
            .molecule;
        let mut generated = match calculator().generate_scf_state(&supercell, options.clone()) {
            Ok(generated) => generated,
            Err(error) => {
                eprintln!(
                    "[periodic Raman chain diagnosis] step {step:+.2e} (tighter {tighter}): SCF refused: {error}"
                );
                return None;
            }
        };
        match dielectric_response(
            &mut generated,
            &supercell,
            replication,
            &options,
            &config,
            None,
        ) {
            Ok(response) if response.require_converged().is_ok() => Some(response.polarizability),
            Ok(_) => {
                eprintln!(
                    "[periodic Raman chain diagnosis] step {step:+.2e} (tighter {tighter}): not converged"
                );
                None
            }
            Err(error) => {
                eprintln!(
                    "[periodic Raman chain diagnosis] step {step:+.2e} (tighter {tighter}): refused: {error}"
                );
                None
            }
        }
    };
    let mut values: Vec<Vec<(f64, [[f64; 3]; 3])>> = Vec::new();
    for tighter in [false, true] {
        let mut set = Vec::new();
        for &h in &steps {
            for step in [h, -h] {
                if let Some(a) = alpha(step, tighter) {
                    set.push((step, a));
                }
            }
        }
        if let Some(a) = alpha(0.0, tighter) {
            set.push((0.0, a));
        }
        values.push(set);
    }
    let find = |set: &[(f64, [[f64; 3]; 3])], step: f64| {
        set.iter().find(|(s, _)| *s == step).map(|(_, a)| *a)
    };
    for (index, label) in ["gate tolerances", "100x tighter"].iter().enumerate() {
        let set = &values[index];
        for (a, b) in [(0usize, 1usize), (0, 0), (1, 1), (0, 2)] {
            let central: Vec<f64> = steps
                .iter()
                .filter_map(|&h| {
                    let plus = find(set, h)?;
                    let minus = find(set, -h)?;
                    Some((plus[a][b] - minus[a][b]) / (2.0 * h))
                })
                .collect();
            if central.len() == steps.len() {
                let d: Vec<f64> = central.windows(2).map(|w| w[0] - w[1]).collect();
                eprintln!(
                    "[periodic Raman chain diagnosis] {label} ({a},{b}): central {:?}; differences \
                     {:.3e} {:.3e} {:.3e}; ratios (6e-3,3e-3,1.5e-3) {:.4}, (3e-3,1.5e-3,7.5e-4) {:.4}",
                    central
                        .iter()
                        .map(|c| format!("{c:+.10e}"))
                        .collect::<Vec<_>>(),
                    d[0],
                    d[1],
                    d[2],
                    d[0] / d[1],
                    d[1] / d[2]
                );
            }
        }
    }
    // The noise: the same alpha^cell at the two tolerance sets.
    let mut worst = 0.0f64;
    for (step, a) in &values[0] {
        if let Some(b) = find(&values[1], *step) {
            for (row_a, row_b) in a.iter().zip(b.iter()) {
                for (x, y) in row_a.iter().zip(row_b.iter()) {
                    worst = worst.max((x - y).abs());
                }
            }
        }
    }
    eprintln!(
        "[periodic Raman chain diagnosis] max |alpha^cell(gate tolerances) - alpha^cell(100x tighter)| over \
         the {} shared steps: {worst:.3e}",
        values[0].len().min(values[1].len())
    );
}
