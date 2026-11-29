// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Elastic-constant gates (v0.4.0  `--elastic`).
//!
//! Two layers, per the part-level physics-gate policy:
//!  - PART gates on the building blocks, on the cheap low-symmetry water
//!    cell: the Voigt strain probes must reproduce the FD stress as the
//!    energy derivative they claim to be (this is the gate that fails by a
//!    factor 2 on an engineering-vs-tensor shear mix-up), and a pure
//!    rotation applied through the same strain machinery must leave the
//!    energy invariant and rotate the stress covariantly.
//!  - FULL gates on NaCl (fcc primitive, the pbc_hessian fixture): FD
//!    symmetry `C_ij = C_ji`, the cubic equalities + forbidden blocks, the
//!    bulk modulus against an independent E(V) fit, and relaxed-ion ==
//!    clamped-ion (every rocksalt atom sits on an inversion center, so the
//!    internal strain vanishes and agreement IS the relaxation-plumbing
//!    gate). The Cauchy relation C12 vs C44 and the Zener ratio are printed
//!    as diagnostics only: Cauchy holds only for central two-body forces,
//!    and cubic crystals are not elastically isotropic (NaCl experiment:
//!    Zener A ≈ 0.7) — neither is a correctness statement about this code.
//!
//! Γ-only caveat (same as the phonon/Hessian gates): the 2-atom cell
//! carries a real BZ-sampling error, so the VALUES are not compared against
//! experiment — every gate below is an internal-consistency or symmetry
//! statement that holds at any sampling.

use gxtb_rs::elastic::{
    EH_PER_BOHR3_TO_GPA, ElasticOptions, elastic_constants, strained_molecule, stress_to_voigt,
    voigt_strain,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, ParameterStore, periodic_numerical_stress, periodic_stress,
};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// NaCl fcc primitive (the pbc_hessian fixture): every atom on an inversion
/// center, cubic symmetry, softmin exchange smooth through the Oh ties.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// The compact sheared water cell of the periodic force/stress gates: low
/// symmetry (no strain component is symmetry-forbidden), strongly
/// overlapping images, cheap.
fn compact_water_cell() -> Molecule {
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
                position: [-1.43, 0.0, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"))
}

fn energy_only_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

fn total_energy(calculator: &GxtbCalculator, molecule: &Molecule) -> f64 {
    calculator
        .calculate_with_generated_scf(molecule, energy_only_options())
        .expect("energy")
        .energy
        .total()
}

/// PART gate: each of the 6 Voigt strain probes, applied by THIS module's
/// `voigt_strain` + `strained_molecule`, must reproduce the library's FD
/// stress as the central energy derivative `(E(+h)-E(-h))/(2h) = V·σ_voigt`
/// — i.e. my probes and `periodic_numerical_stress` are the SAME derivative
/// of the SAME energy in the same convention.
///
/// This pins the whole strain convention chain the elastic tensor rests on:
/// the affine cell+position transform, the engineering-shear ½ placement
/// (a γ-vs-γ/2 mistake fails by a factor 2 ≈ 3e-4 Eh on the shear probes,
/// 60x the gate), and the Voigt index mapping (a swapped shear index moves
/// the mismatch to a different component). Also the non-vacuity gate: the
/// probes must actually move the stress projection.
///
/// The reference is deliberately the FD stress, NOT the analytic one: this
/// gate pins the strain-convention chain, so its reference must be the raw
/// energy derivative, independent of the analytic assembly's completeness.
/// (History: this diagnostic surfaced a real upstream gap — at full default
/// physics the analytic stress was missing the AES moment basis-response
/// strain leg, σ_xx^FD = 9.008e-5 vs σ_xx^analytic = 1.0400e-4 Eh/bohr³,
/// deviation 1.39e-5 ∝ Σ_bonds d⊗d over the two 1.81-bohr O–H bonds. Fixed
/// by wiring `aes_moment_basis_strain_stress_periodic` into
/// `periodic_analytic_stress`; the FD-vs-analytic print below remains as a
/// tripwire and now sits at the FD floor.)
#[test]
fn voigt_strain_probes_reproduce_fd_stress() {
    let calculator = calculator();
    let crystal = compact_water_cell();
    let volume = crystal.cell().expect("cell").volume();
    let h = 1.0e-3;
    let fd_stress = periodic_numerical_stress(&calculator, &crystal, &energy_only_options(), h)
        .expect("FD stress");
    let voigt = stress_to_voigt(&fd_stress);

    let mut max_dev = 0.0_f64;
    let mut max_projection = 0.0_f64;
    for component in 0..6 {
        let plus = strained_molecule(&crystal, &voigt_strain(component, h).expect("strain"))
            .expect("plus probe");
        let minus = strained_molecule(&crystal, &voigt_strain(component, -h).expect("strain"))
            .expect("minus probe");
        let derivative =
            (total_energy(&calculator, &plus) - total_energy(&calculator, &minus)) / (2.0 * h);
        let expected = volume * voigt[component];
        max_dev = max_dev.max((derivative - expected).abs());
        max_projection = max_projection.max(expected.abs());
        eprintln!(
            "ELASTIC-PART strain probe {component}: dE/dh = {derivative:.8e}, V*sigma_fd = \
             {expected:.8e} Eh"
        );
    }
    // Diagonal probes share the FD reference's exact stencil (same strain,
    // same energies up to independent cold SCFs — measured dev 0 to the
    // printed digits); shear probes differ only in stencil width
    // (engineering h here vs 2h there), an O(h^2) truncation difference —
    // measured max dev 3.4e-6 Eh. Gate 1e-5: a factor-2 shear-convention
    // error sits at ~3e-4 Eh (30x), an index swap at the full projection.
    assert!(
        max_dev < 1.0e-5,
        "Voigt strain probes vs FD stress: max |dE/dh - V*sigma_fd| = {max_dev:.3e} Eh"
    );
    assert!(
        max_projection > 1.0e-2,
        "strain-probe gate vacuous: max |V*sigma_fd| = {max_projection:.3e} Eh"
    );

    // Upstream-gap diagnostic (NOT a gate — see the doc comment).
    let analytic = periodic_stress(&calculator, &crystal, &energy_only_options(), 1.0e-4)
        .expect("analytic stress");
    let mut gap = 0.0_f64;
    for (fd_row, an_row) in fd_stress.iter().zip(analytic.iter()) {
        for (fd, an) in fd_row.iter().zip(an_row.iter()) {
            gap = gap.max((fd - an).abs());
        }
    }
    eprintln!(
        "ELASTIC-PART diagnostic: max |sigma_fd - sigma_analytic| = {gap:.3e} Eh/bohr^3 \
         (was 1.39e-5 before the AES moment basis-response strain leg was wired \
        ; now the FD floor — treat growth here as an analytic-stress \
         regression)"
    );
}

/// PART gate: a finite rigid rotation `R` pushed through the SAME strain
/// machinery (deformation `1+ε = R`) must leave the energy invariant and
/// transform the analytic stress covariantly, `σ(R·crystal) = R σ Rᵀ`. Any
/// leakage of the cell orientation into the energy, or a transposed
/// transform in `strained_molecule`, breaks this at the size of σ itself
/// (~1e-4 Eh/bohr³), not at the noise floor.
#[test]
fn rigid_rotation_is_energy_invariant_and_stress_covariant() {
    let calculator = calculator();
    let crystal = compact_water_cell();

    // Rodrigues rotation, theta = 0.15 rad about the (1,2,3) axis — generic
    // enough that every tensor component mixes.
    let theta = 0.15_f64;
    let norm = (14.0_f64).sqrt();
    let (x, y, z) = (1.0 / norm, 2.0 / norm, 3.0 / norm);
    let (sin, cos) = theta.sin_cos();
    let k = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    let mut rotation = [[0.0; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut k2 = 0.0;
            for gamma in 0..3 {
                k2 += k[alpha][gamma] * k[gamma][beta];
            }
            rotation[alpha][beta] =
                if alpha == beta { 1.0 } else { 0.0 } + sin * k[alpha][beta] + (1.0 - cos) * k2;
        }
    }
    let mut deformation = rotation;
    for (alpha, row) in deformation.iter_mut().enumerate() {
        row[alpha] -= 1.0;
    }
    let rotated = strained_molecule(&crystal, &deformation).expect("rotated crystal");

    let base_energy = total_energy(&calculator, &crystal);
    let rotated_energy = total_energy(&calculator, &rotated);
    eprintln!(
        "ELASTIC-PART rotation: |dE| = {:.3e} Eh",
        (rotated_energy - base_energy).abs()
    );
    // Rotational invariance of the assembled periodic energy: measured
    // |dE| = 0 (the rotated SCF is bit-identical on this fixture).
    // Orientation leakage would show at the strain-energy scale (>1e-5 Eh
    // for this cell); 1e-8 also absorbs future SCF-plateau jitter.
    assert!(
        (rotated_energy - base_energy).abs() < 1.0e-8,
        "energy not invariant under rigid rotation: dE = {:.3e} Eh",
        rotated_energy - base_energy
    );

    let stress = periodic_stress(&calculator, &crystal, &energy_only_options(), 1.0e-4)
        .expect("base stress");
    let stress_rotated = periodic_stress(&calculator, &rotated, &energy_only_options(), 1.0e-4)
        .expect("rotated stress");
    let mut max_dev = 0.0_f64;
    let mut max_component = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut expected = 0.0;
            for gamma in 0..3 {
                for delta in 0..3 {
                    expected +=
                        rotation[alpha][gamma] * stress[gamma][delta] * rotation[beta][delta];
                }
            }
            max_dev = max_dev.max((stress_rotated[alpha][beta] - expected).abs());
            max_component = max_component.max(expected.abs());
        }
    }
    eprintln!("ELASTIC-PART rotation: max |sigma_rot - R sigma R^T| = {max_dev:.3e} Eh/bohr^3");
    // Measured 2.8e-13 Eh/bohr^3 (pure round-off — the analytic tensor is
    // exactly covariant here); a transform error costs O(|sigma|) ~ 1e-4.
    assert!(
        max_dev < 1.0e-7,
        "stress not rotation-covariant: max dev = {max_dev:.3e} Eh/bohr^3 \
         (max |R sigma R^T| = {max_component:.3e})"
    );
    assert!(
        max_component > 1.0e-5,
        "rotation gate vacuous: max |R sigma R^T| = {max_component:.3e} Eh/bohr^3"
    );
}

/// FULL gate suite on NaCl: clamped-ion 6x6, its symmetries, the bulk
/// modulus against an independent E(V) fit, relaxed-ion == clamped-ion,
/// and the Cauchy/Zener diagnostics. One test so the 6x6 (12 stress SCFs)
/// is computed once and every gate reads the same tensor.
#[test]
fn nacl_elastic_constant_gates() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();

    let clamped = elastic_constants(&calculator, &crystal, &scf, &ElasticOptions::default())
        .expect("clamped-ion elastic constants");

    // Γ-only VALUES for the record: C11 = 2.086e-3, C12 =
    // 4.235e-3, C44 = -3.970e-4 Eh/bohr^3 (61.4 / 124.6 / -11.7 GPa).
    // C12 > C11 and C44 < 0 are the ~0.1 Eh BZ-sampling error of the
    // 2-atom Γ cell (see the phonon/Hessian gate docs), not a machinery
    // bug — which is exactly why every gate below is a symmetry or
    // consistency statement, never a comparison with experiment.
    eprintln!("ELASTIC NaCl clamped-ion C (Eh/bohr^3):");
    for row in clamped.voigt.iter() {
        eprintln!(
            "  {:12.5e} {:12.5e} {:12.5e} {:12.5e} {:12.5e} {:12.5e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }
    let gpa = clamped.voigt_gpa();
    eprintln!(
        "ELASTIC NaCl clamped-ion: C11 = {:.4} GPa, C12 = {:.4} GPa, C44 = {:.4} GPa, \
         B_V = {:.4} GPa",
        gpa[0][0],
        gpa[0][1],
        gpa[3][3],
        clamped.bulk_modulus_gpa()
    );

    // Gate 1 — FD symmetry C_ij = C_ji. On this cubic fixture the O(h^2)
    // truncation asymmetry (quartic strain tensor) is symmetry-protected,
    // so the floor is pure SCF reproducibility between symmetry-equivalent
    // probes: measured 7.5e-13 Eh/bohr^3. Gate 1e-8 (2.9e-4 GPa, >4 orders
    // of margin) — any real asymmetry (a sign/index slip in a probe) lands
    // at the C scale, 1e-4..1e-3.
    let symmetry = clamped.symmetry_deviation();
    eprintln!("ELASTIC NaCl: max |C_ij - C_ji| = {symmetry:.3e} Eh/bohr^3");
    assert!(
        symmetry < 1.0e-8,
        "FD elastic tensor not symmetric: max |C_ij - C_ji| = {symmetry:.3e} Eh/bohr^3"
    );

    // Gate 2 — cubic equalities and forbidden blocks. Same reproducibility
    // floor as gate 1 (the probes are symmetry-related): measured 5.3e-13
    // Eh/bohr^3 worst forbidden entry, equalities to ~1e-12. Gate 1e-8 —
    // a symmetry-breaking bug in the strain builder or the stress assembly
    // shows at the C scale (C11 = 2.1e-3, C44 = -4.0e-4 here).
    let c = &clamped.voigt;
    let cubic_tolerance = 1.0e-8;
    for (a, b, label) in [
        (c[0][0], c[1][1], "C11 vs C22"),
        (c[1][1], c[2][2], "C22 vs C33"),
        (c[0][1], c[0][2], "C12 vs C13"),
        (c[0][2], c[1][2], "metallic DFPT vs C23"),
        (c[3][3], c[4][4], "C44 vs C55"),
        (c[4][4], c[5][5], "C55 vs C66"),
    ] {
        assert!(
            (a - b).abs() < cubic_tolerance,
            "cubic equality {label} violated: {a:.6e} vs {b:.6e} Eh/bohr^3"
        );
    }
    let mut max_forbidden = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            // Cubic symmetry allows only the diagonal, and the i,j<3
            // off-diagonal (C12-type) couplings; everything else must
            // vanish: normal-shear couplings C14..C36 and shear-shear
            // off-diagonals C45, C46, C56.
            let allowed = i == j || (i < 3 && j < 3);
            if !allowed {
                max_forbidden = max_forbidden.max(c[i][j].abs());
            }
        }
    }
    eprintln!("ELASTIC NaCl: max forbidden component = {max_forbidden:.3e} Eh/bohr^3");
    assert!(
        max_forbidden < cubic_tolerance,
        "symmetry-forbidden elastic component too large: {max_forbidden:.3e} Eh/bohr^3"
    );

    // Non-vacuity: C11 must be a real crystal stiffness, not noise.
    assert!(
        c[0][0] > 5.0e-4,
        "C11 vacuously small: {:.3e} Eh/bohr^3",
        c[0][0]
    );

    // Gate 3 — bulk modulus cross-check against an independent E(V) fit:
    // 5 isotropic strains e in {-2d,-d,0,d,2d}, parabola through E(e).
    // Along the path eps(e) = e*I the base-strain increment de corresponds
    // to a strain increment de/(1+e) of the CURRENT configuration, so
    // dE/de = V(e)·tr(sigma(e))/(1+e) = V0 (1+e)^2 tr(sigma(e)) and
    // d^2E/de^2|_0 = V0 (2 tr(sigma0) + 9B). Hence
    // B_fit = 2c2/(9V0) - (2/9) tr(sigma0) — the trace correction removes
    // the finite residual stress of the non-equilibrium reference cell
    // (tr(sigma0)/3 = -8.7e-4 Eh/bohr^3 here, a 25x-the-gate effect if
    // dropped or mis-weighted).
    let volume = crystal.cell().expect("cell").volume();
    let delta = 2.0e-3;
    let mut sum_y = 0.0;
    let mut sum_x2y = 0.0;
    for step in -2i32..=2 {
        let e = f64::from(step) * delta;
        let strain = [[e, 0.0, 0.0], [0.0, e, 0.0], [0.0, 0.0, e]];
        let scaled = strained_molecule(&crystal, &strain).expect("isotropic probe");
        let energy = total_energy(&calculator, &scaled);
        sum_y += energy;
        sum_x2y += e * e * energy;
    }
    // Least squares on the symmetric grid: S0=5, S2=10 d^2, S4=34 d^4.
    let s0 = 5.0;
    let s2 = 10.0 * delta * delta;
    let s4 = 34.0 * delta.powi(4);
    let c2 = (s0 * sum_x2y - s2 * sum_y) / (s0 * s4 - s2 * s2);
    let trace = clamped.base_stress[0][0] + clamped.base_stress[1][1] + clamped.base_stress[2][2];
    let bulk_from_fit = 2.0 * c2 / (9.0 * volume) - 2.0 * trace / 9.0;
    eprintln!(
        "ELASTIC NaCl: B_V = {:.6e} Eh/bohr^3 ({:.3} GPa), B_fit = {:.6e} Eh/bohr^3 \
         ({:.3} GPa), tr(sigma0)/3 = {:.3e} Eh/bohr^3",
        clamped.bulk_modulus,
        clamped.bulk_modulus_gpa(),
        bulk_from_fit,
        bulk_from_fit * EH_PER_BOHR3_TO_GPA,
        trace / 3.0
    );
    // Measured |diff| = 2.2e-5 Eh/bohr^3 (0.64 GPa, 0.6% of B). The
    // residual was dominated by the (since-fixed) analytic-stress
    // short-bond strain gap — the AES moment basis-response leg — plus
    // O(step^2) truncation of both stencils. Gate 5e-5 (~1.5 GPa): still 12x
    // below a dropped/mis-weighted trace correction (5.8e-4) and 20x below a
    // Voigt-averaging slip (~30% of B ~ 1e-3).
    assert!(
        (clamped.bulk_modulus - bulk_from_fit).abs() < 5.0e-5,
        "bulk modulus vs E(V) fit: {:.6e} vs {bulk_from_fit:.6e} Eh/bohr^3",
        clamped.bulk_modulus
    );

    // Gate 4 — relaxed-ion plumbing: every rocksalt atom is an inversion
    // center, so internal strain vanishes and relaxed MUST equal clamped.
    // The relaxations converge at iteration 0 on the (identical) input
    // positions, so any deviation beyond the stress noise floor means the
    // relaxed path wired a different geometry into the stress. Measured
    // max |dC| = 1.8e-21 Eh/bohr^3 (bit-identical geometries through the
    // optimizer round-trip); gate 5e-6 leaves room for SCF-plateau jitter
    // while a mis-wired geometry shows at the C scale, 1e-4+.
    let relaxed = elastic_constants(
        &calculator,
        &crystal,
        &scf,
        &ElasticOptions {
            relax_ions: true,
            ..ElasticOptions::default()
        },
    )
    .expect("relaxed-ion elastic constants");
    assert!(relaxed.relaxed_ions);
    let mut max_relax_dev = 0.0_f64;
    for (row_r, row_c) in relaxed.voigt.iter().zip(clamped.voigt.iter()) {
        for (r, c) in row_r.iter().zip(row_c.iter()) {
            max_relax_dev = max_relax_dev.max((r - c).abs());
        }
    }
    eprintln!("ELASTIC NaCl: max |C_relaxed - C_clamped| = {max_relax_dev:.3e} Eh/bohr^3");
    assert!(
        max_relax_dev < 5.0e-6,
        "relaxed-ion must equal clamped-ion on rocksalt (inversion centers): max dev = \
         {max_relax_dev:.3e} Eh/bohr^3"
    );

    // Diagnostics, NOT gates (test module docs say why).
    eprintln!(
        "ELASTIC NaCl diagnostic: Cauchy C12 - C44 = {:.3e} Eh/bohr^3 ({:.3} GPa); \
         Zener 2*C44/(C11-C12) = {:?}",
        clamped.cauchy_violation(),
        clamped.cauchy_violation() * EH_PER_BOHR3_TO_GPA,
        clamped.zener_ratio()
    );
}

/// The helium crystal of the `--elastic` CLI golden and the Python
/// `helium_cell` fixture: one atom in an orthorhombic 3.0 × 3.1 × 3.2 Å cell.
/// Far from its equilibrium volume, so it carries a large DIAGONAL stress.
fn helium_cell() -> Molecule {
    Molecule::new(
        vec![Atom {
            atomic_number: 2,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("He")
    .with_cell(
        Lattice::new([
            [3.0 * ANGSTROM, 0.0, 0.0],
            [0.0, 3.1 * ANGSTROM, 0.0],
            [0.0, 0.0, 3.2 * ANGSTROM],
        ])
        .expect("orthorhombic cell"),
    )
}

/// Strain response wiring: the two `--elastic` routes, and the CLOSED FORM that relates
/// them at a cell that carries stress.
///
/// The production route ([`gxtb_rs::elastic::analytic_elastic_constants`]) is
/// the energy second derivative `C_IJ = (1/V₀) ∂²E/∂v_I∂v_J` of the single-shot
/// affine deformation. The cross gate ([`elastic_constants`], `--elastic-fd`)
/// differences the RAW stress, `B_IJ = ∂σ_I/∂v_J`, where the stress of the
/// strained cell is `σ(ε) = G·(1+ε)ᵀ/V(ε)` with `G = ∂E/∂F`. Differentiating
/// that at `ε = 0` gives, with `ε^J` the unit Voigt probe of `J`,
///
/// ```text
///   B_IJ = C_IJ + [σ·ε^J]_I − σ_I · tr ε^J
/// ```
///
/// (`[·]_I` the Voigt read-out, off-diagonal pairs averaged exactly as
/// `stress_to_voigt` does): the transposed-deformation leg and the `1/V(ε)`
/// leg. At zero stress the routes coincide; at a stressed cell they differ at
/// the SIZE OF THE STRESS, which is why the `--elastic` CLI golden moved when
/// the default route changed (He cell: `C12` −3.49e-4 → −2.95e-5, `C44`
/// 1.69e-4 → 5.30e-5, while `C11` stays at −2.396e-3 — exactly the pattern
/// this identity predicts, since the two legs cancel on a normal diagonal).
///
/// This gate asserts that identity on the PRODUCTION entry points with no
/// frame transform of either side — the reference is the FD route's own raw
/// output, Richardson-extrapolated over `h = 1e-3, 5e-4` — on the He cell
/// (diagonal stress) and on the sheared water cell (a general stress, so the
/// off-diagonal `σ` enters `[σ·ε^J]`). Non-vacuity: the stress term must be
/// resolvably larger than the residual, or the fixture would no longer tell
/// the two routes apart. It also checks the analytic report's reference stress
/// (the frozen first derivative) against the production `periodic_stress`
/// the FD route differences, and the interchange symmetry of the analytic
/// tensor.
#[test]
fn the_fd_route_is_the_analytic_tensor_plus_the_closed_form_stress_terms() {
    use gxtb_rs::elastic::analytic_elastic_constants;
    use gxtb_rs::response::perturbation::Provenance;

    let calculator = calculator();
    // The tight triple of the strain response gates: plateau noise δσ enters the FD
    // route as δσ/2h.
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    for (label, crystal) in [
        ("He cell", helium_cell()),
        ("water cell", compact_water_cell()),
    ] {
        let analytic =
            analytic_elastic_constants(&calculator, &crystal, &options, &ElasticOptions::default())
                .expect("analytic route");
        assert!(analytic.converged, "{label}: {:?}", analytic.warnings);
        assert_eq!(analytic.provenance, Provenance::Analytic);
        assert_eq!(analytic.constants.strain_step, 0.0);
        assert!(analytic.relaxation.is_none());
        assert_eq!(analytic.clamped, analytic.constants.voigt);
        assert!(
            analytic.interchange_asymmetry <= 1.0e-8,
            "{label}: C_IJ ≠ C_JI on the unsymmetrised assembly: {:.3e}",
            analytic.interchange_asymmetry
        );
        let fd = [1.0e-3, 5.0e-4].map(|h| {
            elastic_constants(
                &calculator,
                &crystal,
                &options,
                &ElasticOptions {
                    strain_step: h,
                    ..ElasticOptions::default()
                },
            )
            .expect("finite-difference route")
        });
        let sigma = fd[0].base_stress;
        let mut stress_deviation = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                stress_deviation = stress_deviation
                    .max((analytic.constants.base_stress[a][b] - sigma[a][b]).abs());
            }
        }
        let base = stress_to_voigt(&sigma);
        let mut worst = 0.0_f64;
        let mut worst_single = 0.0_f64;
        let mut worst_raw = 0.0_f64;
        let mut stress_term = 0.0_f64;
        for j in 0..6 {
            let probe = voigt_strain(j, 1.0).expect("unit probe");
            let trace = probe[0][0] + probe[1][1] + probe[2][2];
            let mut product = [[0.0_f64; 3]; 3];
            for (a, row) in product.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    for g in 0..3 {
                        *value += sigma[a][g] * probe[g][b];
                    }
                }
            }
            let term = stress_to_voigt(&product);
            for i in 0..6 {
                let shift = term[i] - base[i] * trace;
                let predicted = analytic.constants.voigt[i][j] + shift;
                let richardson = (4.0 * fd[1].voigt[i][j] - fd[0].voigt[i][j]) / 3.0;
                worst = worst.max((richardson - predicted).abs());
                worst_single = worst_single.max((fd[1].voigt[i][j] - predicted).abs());
                worst_raw = worst_raw.max((richardson - analytic.constants.voigt[i][j]).abs());
                stress_term = stress_term.max(shift.abs());
            }
        }
        eprintln!(
            "strain response bridge ({label}): max |B_FD − (C_analytic + stress terms)| = {worst:.3e} \
             Richardson (h = 1e-3, 5e-4), {worst_single:.3e} at h = 5e-4; without the stress \
             terms {worst_raw:.3e}; max |stress term| {stress_term:.3e}; reference stress \
             analytic vs periodic_stress {stress_deviation:.3e}; interchange asymmetry {:.3e} \
             Eh/bohr^3",
            analytic.interchange_asymmetry
        );
        assert!(
            stress_deviation <= 1.0e-7,
            "{label}: the analytic report's reference stress is not the production stress: \
             {stress_deviation:.3e}"
        );
        assert!(
            stress_term >= 100.0 * worst.max(1.0e-12),
            "{label}: the stress term {stress_term:.3e} is not resolvably above the residual \
             {worst:.3e} — the fixture no longer separates the two routes"
        );
        assert!(
            worst <= 1.0e-5,
            "{label}: the FD route is not the analytic tensor plus the closed-form stress terms: \
             {worst:.3e} Eh/bohr^3 (design §7 ≤ 1e-5)"
        );
    }
}
