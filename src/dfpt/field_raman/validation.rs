// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The 15-system validation of the periodic Raman tensor
//!: every property of v0.4.0 is computed on 15 systems and
//! searched for BUG signatures before it counts as done).
//!
//! Every system runs at the smallest `k` torus its physics allows (`[1,1,1]`,
//! a Γ-only torus of the primitive cell or of a box). The checks are
//! implementation invariants, not literature numbers:
//!
//! * the solves converged, every number is finite, the provenance is
//!   `Analytic`;
//! * the acoustic sum rule `Σ_κ ∂α/∂u_κγ = 0` (exact on any grid);
//! * `∂α_ab = ∂α_ba`;
//! * the engine's own identities (operator identity, multiplier
//!   anti-Hermiticity, imaginary residue);
//! * COVARIANCE under every symmetry of the structure found among the 48
//!   signed-permutation point operations about every atom site and every
//!   pair midpoint, `T_{σ(κ)} = (R⊗R⊗R) T_κ` — which contains the
//!   centrosymmetric selection rule (an atom on an inversion centre has
//!   `T_κ = 0`; an inversion pair has `T_{σ(κ)} = −T_κ`, so the `g` modes
//!   carry the Raman activity and the `u` modes none: a mode both IR- and
//!   Raman-active would show up here as a failed inversion covariance);
//! * the closed-shell limit of the open-shell engine on two closed shells.
//!
//! The table printed at the end is the record; the assertions are the
//! invariants that must hold on any grid.

use super::test_support::{calculator, state, tight_options, tight_solver};
use super::*;
use crate::molecule::{Atom, Molecule};
use crate::periodic::Lattice;
use crate::response::perturbation::Provenance;

const BOHR: f64 = 1.889_726_124_626_1;

type CMat = faer::Mat<faer::c64>;

fn atom(atomic_number: u32, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number: atomic_number as _,
        position,
    }
}

fn fcc(a_angstrom: f64, atoms: &[(u32, [f64; 3])]) -> Molecule {
    let a = a_angstrom * BOHR;
    let h = a / 2.0;
    Molecule::new(
        atoms
            .iter()
            .map(|(z, fractional_cubic)| {
                atom(
                    *z,
                    [
                        fractional_cubic[0] * a,
                        fractional_cubic[1] * a,
                        fractional_cubic[2] * a,
                    ],
                )
            })
            .collect(),
        0,
    )
    .expect("fcc cell")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn simple_cubic(a_angstrom: f64, atoms: &[(u32, [f64; 3])]) -> Molecule {
    let a = a_angstrom * BOHR;
    Molecule::new(
        atoms
            .iter()
            .map(|(z, f)| atom(*z, [f[0] * a, f[1] * a, f[2] * a]))
            .collect(),
        0,
    )
    .expect("cubic cell")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"))
}

/// A molecule (bohr) in a cubic box of side `side` bohr.
fn boxed(atoms: Vec<Atom>, charge: i32, multiplicity: u8, side: f64) -> Molecule {
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity)
        .expect("boxed molecule")
        .with_cell(
            Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("box"),
        )
}

struct System {
    name: &'static str,
    cell: Molecule,
    closed_shell_limit: bool,
    replication: [usize; 3],
    /// Follow an INTERNAL instability of the reference inside its own class
    /// (`stability::stabilize`) and re-converge from the stabilized density
    /// before the tensor (the MgO Γ-only torus, measured `λ_min = −0.353` Eh).
    stabilize_reference: bool,
}

fn systems() -> Vec<System> {
    let q = 0.25;
    vec![
        System {
            name: "NaCl rock salt",
            cell: fcc(5.64, &[(11, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])]),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "LiF rock salt",
            cell: fcc(4.03, &[(3, [0.0, 0.0, 0.0]), (9, [0.5, 0.5, 0.5])]),
            closed_shell_limit: true,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            // The Γ-only torus: the RHF reference is an INTERNAL saddle
            // (measured λ_min = −0.3526 Eh, triply degenerate, O 2s → the
            // 0.62 Eh virtual set; the external channels are stable and the
            // aufbau order is right, HOMO −0.156 < LUMO +0.082), so the
            // instability is followed inside the restricted class.
            name: "MgO rock salt (stabilized)",
            cell: fcc(4.21, &[(12, [0.0, 0.0, 0.0]), (8, [0.5, 0.5, 0.5])]),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: true,
        },
        System {
            // The same crystal on [2,2,2], where the ionic reference IS a
            // minimum (λ_min = +0.214 Eh in all three channels, measured):
            // the physical row, and the selection rule must hold on it.
            name: "MgO rock salt",
            cell: fcc(4.21, &[(12, [0.0, 0.0, 0.0]), (8, [0.5, 0.5, 0.5])]),
            closed_shell_limit: false,
            replication: [2, 2, 2],
            stabilize_reference: false,
        },
        System {
            name: "KBr rock salt",
            cell: fcc(6.60, &[(19, [0.0, 0.0, 0.0]), (35, [0.5, 0.5, 0.5])]),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "CsCl (B2)",
            cell: simple_cubic(4.12, &[(55, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])]),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "CaF2 fluorite",
            cell: fcc(
                5.46,
                &[(20, [0.0, 0.0, 0.0]), (9, [q, q, q]), (9, [-q, -q, -q])],
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "Si diamond",
            cell: fcc(5.43, &[(14, [0.0, 0.0, 0.0]), (14, [q, q, q])]),
            closed_shell_limit: true,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "ZnS zincblende",
            cell: fcc(5.41, &[(30, [0.0, 0.0, 0.0]), (16, [q, q, q])]),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "distorted NaCl",
            cell: super::test_support::distorted_nacl(),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            // The Im check with teeth: a NON-vanishing tensor at complex k
            // (the Γ tori are real by construction, and MgO [2,2,2]
            // vanishes by symmetry), under the unchanged 1e-10 relative bar.
            name: "distorted NaCl",
            cell: super::test_support::distorted_nacl(),
            closed_shell_limit: false,
            replication: [2, 2, 2],
            stabilize_reference: false,
        },
        System {
            name: "LiH chain",
            cell: super::test_support::lithium_hydride_chain(),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "H2O in a box",
            cell: boxed(
                vec![
                    atom(8, [0.0, 0.0, 0.0]),
                    atom(1, [1.4335, 0.0, 0.9530]),
                    atom(1, [-1.4335, 0.0, 0.9530]),
                ],
                0,
                1,
                12.0,
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "NH2 radical in a box",
            cell: boxed(
                vec![
                    atom(7, [0.0, 0.0, 0.0]),
                    atom(1, [1.4952, 0.0, 1.1165]),
                    atom(1, [-1.4952, 0.0, 1.1165]),
                ],
                0,
                2,
                12.0,
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "CH3 radical in a box",
            cell: boxed(
                vec![
                    atom(6, [0.0, 0.0, 0.0]),
                    atom(1, [2.0409, 0.0, 0.0]),
                    atom(1, [-1.0205, 1.7675, 0.0]),
                    atom(1, [-1.0205, -1.7675, 0.0]),
                ],
                0,
                2,
                12.0,
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "O2 triplet in a box",
            cell: boxed(
                vec![atom(8, [0.0, 0.0, -1.1405]), atom(8, [0.0, 0.0, 1.1405])],
                0,
                3,
                12.0,
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
        System {
            name: "H2O+ doublet in a box",
            cell: boxed(
                vec![
                    atom(8, [0.0, 0.0, 0.0]),
                    atom(1, [1.4787, 0.0, 0.9097]),
                    atom(1, [-1.4787, 0.0, 0.9097]),
                ],
                1,
                2,
                12.0,
            ),
            closed_shell_limit: false,
            replication: [1, 1, 1],
            stabilize_reference: false,
        },
    ]
}

/// The 48 signed permutation matrices (the full cubic point group `O_h`).
fn cubic_operations() -> Vec<[[f64; 3]; 3]> {
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut out = Vec::with_capacity(48);
    for p in permutations {
        for signs in 0..8u32 {
            let mut r = [[0.0f64; 3]; 3];
            for row in 0..3 {
                r[row][p[row]] = if signs & (1 << row) != 0 { -1.0 } else { 1.0 };
            }
            out.push(r);
        }
    }
    out
}

fn apply(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}

fn inverse3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, d) = ((i + 1) % 3, (i + 2) % 3);
            out[i][j] = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) / det;
        }
    }
    out
}

/// Fractional coordinates of a Cartesian vector, `inverse` the inverse of the
/// row matrix of lattice vectors: `v = Σ_i f_i a_i ⇒ f = v · A⁻¹`.
fn fractional(inverse: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| v[0] * inverse[0][i] + v[1] * inverse[1][i] + v[2] * inverse[2][i])
}

fn is_integer_vector(f: [f64; 3]) -> bool {
    f.iter().all(|x| (x - x.round()).abs() < 1.0e-6)
}

/// Every (R, permutation) among the 48 signed permutations about each atom
/// site and each pair midpoint that maps the periodic structure onto itself.
fn symmetry_operations(cell: &Molecule) -> Vec<([[f64; 3]; 3], Vec<usize>)> {
    let lattice = *cell.cell().expect("a cell").vectors();
    let inverse = inverse3(lattice);
    let atoms = cell.atoms();
    let mut centres: Vec<[f64; 3]> = atoms.iter().map(|a| a.position).collect();
    for i in 0..atoms.len() {
        for j in (i + 1)..atoms.len() {
            centres.push(std::array::from_fn(|k| {
                0.5 * (atoms[i].position[k] + atoms[j].position[k])
            }));
        }
    }
    let mut out: Vec<([[f64; 3]; 3], Vec<usize>)> = Vec::new();
    for r in cubic_operations() {
        // The lattice itself must be invariant.
        let lattice_ok =
            (0..3).all(|i| is_integer_vector(fractional(&inverse, apply(&r, lattice[i]))));
        if !lattice_ok {
            continue;
        }
        for centre in &centres {
            let mut permutation = Vec::with_capacity(atoms.len());
            let mut ok = true;
            for a in atoms {
                let shifted: [f64; 3] = std::array::from_fn(|k| a.position[k] - centre[k]);
                let rotated = apply(&r, shifted);
                let image: [f64; 3] = std::array::from_fn(|k| rotated[k] + centre[k]);
                let target = atoms.iter().position(|b| {
                    b.atomic_number == a.atomic_number && {
                        let d: [f64; 3] = std::array::from_fn(|k| image[k] - b.position[k]);
                        is_integer_vector(fractional(&inverse, d))
                    }
                });
                match target {
                    Some(t) => permutation.push(t),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && !out.iter().any(|(rr, pp)| *rr == r && *pp == permutation) {
                out.push((r, permutation));
            }
        }
    }
    out
}

/// `max |T_{σ(κ)} − (R⊗R⊗R) T_κ|` over the operations; `T[3κ+γ][a][b]`.
fn covariance_defect(tensor: &[[[f64; 3]; 3]], operations: &[([[f64; 3]; 3], Vec<usize>)]) -> f64 {
    let atoms = tensor.len() / 3;
    let mut worst = 0.0f64;
    for (r, permutation) in operations {
        for kappa in 0..atoms {
            let image = permutation[kappa];
            for gamma in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        let mut rotated = 0.0;
                        for g2 in 0..3 {
                            for a2 in 0..3 {
                                for b2 in 0..3 {
                                    rotated += r[gamma][g2]
                                        * r[a][a2]
                                        * r[b][b2]
                                        * tensor[3 * kappa + g2][a2][b2];
                                }
                            }
                        }
                        worst = worst.max((tensor[3 * image + gamma][a][b] - rotated).abs());
                    }
                }
            }
        }
    }
    worst
}

/// Is atom `κ` on an inversion centre (an operation `R = −1` fixing it)?
fn inversion_sites(operations: &[([[f64; 3]; 3], Vec<usize>)], atoms: usize) -> Vec<usize> {
    let minus_one = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let mut out = Vec::new();
    for kappa in 0..atoms {
        if operations
            .iter()
            .any(|(r, p)| *r == minus_one && p[kappa] == kappa)
        {
            out.push(kappa);
        }
    }
    out
}

/// The MgO diagnosis of the first validation run (the response solver's
/// curvature certificate: "the REFERENCE STATE IS NOT A MINIMUM", band
/// 0 → 11, `λ_min ≤ −0.34` Eh): the stability analysis of the exact Γ-only
/// cell and of its `[2,2,2]` supercell, the orbital energies and
/// occupations, the Mulliken charges, and `stabilize` on the Γ-only cell.
/// `#[ignore]`, run on demand.
#[test]
#[ignore]
fn mgo_reference_diagnosis() {
    use crate::response::stability::{
        StabilityOptions, StabilizeOptions, stability_from_state, stabilize,
    };
    let calc = calculator();
    let options = tight_options();
    let cell = fcc(4.21, &[(12, [0.0, 0.0, 0.0]), (8, [0.5, 0.5, 0.5])]);
    for replication in [[1usize, 1, 1], [2, 2, 2]] {
        let (mut generated, supercell) = state(&cell, replication, &options);
        let fock = generated.electronic_state.fock.clone().expect("Fock");
        let eigen = crate::scf::generalized_symmetric_eigen(&fock, &generated.overlap)
            .expect("the Fock spectrum");
        let electrons = generated.electronic_state.electron_count.unwrap_or(0);
        let occupied = electrons / 2;
        let shown = eigen.values.len().min(occupied + 8);
        eprintln!(
            "[periodic Raman MgO diagnosis {replication:?}] {} atoms, {electrons} electrons ({occupied} \
             doubly occupied); Fock spectrum (lowest {shown}) {:?}; HOMO {:.6}, LUMO {:.6}; \
             atomic charges {:?}",
            supercell.len(),
            &eigen.values[..shown],
            eigen.values[occupied.saturating_sub(1)],
            eigen.values[occupied.min(eigen.values.len() - 1)],
            generated.electronic_state.atomic_charges.as_ref().map(|q| q
                .iter()
                .take(4)
                .copied()
                .collect::<Vec<_>>())
        );
        match stability_from_state(&mut generated, &options, &StabilityOptions::default()) {
            Ok(analysis) => {
                for report in &analysis.reports {
                    eprintln!(
                        "[periodic Raman MgO diagnosis {replication:?}] stability {:?}: eigenvalues {:?}, \
                         converged {}, dominant {:?}",
                        report.channel, report.eigenvalues, report.converged, report.dominant
                    );
                }
                eprintln!(
                    "[periodic Raman MgO diagnosis {replication:?}] stable: {}",
                    analysis.stable
                );
            }
            Err(error) => eprintln!(
                "[periodic Raman MgO diagnosis {replication:?}] stability refused: {error}"
            ),
        }
    }
    let mut options_local = options.clone();
    options_local.include_derivative_buffers = false;
    match stabilize(&calc, &cell, &options_local, &StabilizeOptions::default()) {
        Ok((report, stabilized_state)) => {
            eprintln!(
                "[periodic Raman MgO diagnosis] stabilize: initial lowest {:?}, final lowest {:?}, \
                 descents {}, stabilized {}, final atomic charges {:?}",
                report
                    .initial
                    .reports
                    .iter()
                    .map(|r| r.lowest)
                    .collect::<Vec<_>>(),
                report
                    .final_analysis
                    .reports
                    .iter()
                    .map(|r| r.lowest)
                    .collect::<Vec<_>>(),
                report.descents.len(),
                report.stabilized,
                stabilized_state.electronic_state.atomic_charges
            );
            for step in &report.descents {
                eprintln!("[periodic Raman MgO diagnosis] descent step: {step:?}");
            }
        }
        Err(error) => eprintln!("[periodic Raman MgO diagnosis] stabilize refused: {error}"),
    }
}

/// The second CsCl step: the first non-finite object is the kernel
/// geometry (the frozen-kernel Jet), so which registry CHANNEL, which seed
/// multi-index, which density (a field leg, the ground density), and whether
/// the frozen slot (the Hessian's `F_R`) is affected too. `#[ignore]`.
#[test]
#[ignore]
fn cscl_kernel_jet_diagnosis() {
    let calc = calculator();
    let config = tight_solver();
    let replication = [1, 1, 1];
    let options = tight_options();
    let cell = simple_cubic(4.12, &[(55, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])]);
    let (mut generated, supercell) = state(&cell, replication, &options);
    let legs = solve_legs(
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("legs");
    let mut imaginary = legs.real_space_imaginary;
    let densities = leg_densities(&legs, &mut imaginary).expect("densities");
    let ground = generated.electronic_state.density.clone().expect("P");
    let nat = supercell.len();
    let engine = FrozenKernelJet::new(&calc, &supercell, &options, &generated, &ground);
    let zero = vec![[0.0f64; 3]; nat];
    for (label, x) in [("leg x", &densities[0]), ("ground P", &ground)] {
        for atom in 0..nat {
            for axis in 0..3 {
                let dir = pattern(nat, nat, atom, axis);
                let geometry = match engine.fock_p_directions(&dir, &zero, x) {
                    Ok(geometry) => geometry,
                    Err(error) => {
                        eprintln!(
                            "[periodic Raman CsCl Jet] {label} ({atom},{axis}): refused: {error}"
                        );
                        continue;
                    }
                };
                let mut bad: Vec<String> = Vec::new();
                for channel in &geometry.channels {
                    for (m, derivative) in channel.derivatives.iter().enumerate() {
                        let count = derivative.data().iter().filter(|v| !v.is_finite()).count();
                        if count > 0 {
                            bad.push(format!(
                                "{} {:?}: {count} non-finite of {}",
                                channel.id,
                                geometry.multi_index[m],
                                derivative.data().len()
                            ));
                        }
                    }
                }
                let frozen_bad = geometry
                    .total_frozen
                    .as_ref()
                    .map(|slots| slots.iter().any(|m| !finite_m(m)))
                    .unwrap_or(false);
                eprintln!(
                    "[periodic Raman CsCl Jet] {label} ({atom},{axis}): {} ; frozen slot {}",
                    if bad.is_empty() {
                        "all channels finite".to_string()
                    } else {
                        bad.join("; ")
                    },
                    if frozen_bad { "NON-FINITE" } else { "finite" }
                );
            }
        }
    }
}

/// The Jet reciprocal evaluated on the RELATIVE perturbation,
/// `1/f = (1/f0) Σ_k (−δ/f0)^k` with `δ = f − f0` (nilpotent, so the sum
/// stops at `ORDER`): the same Taylor polynomial as the derivative-table
/// reciprocal, without forming `1/f0^{k+1}` on its own. The CsCl
/// diagnosis's candidate fix, gated here against Richardson before it is
/// proposed for `jet/elementary.rs`.
fn relative_recip<const D: usize, const ORDER: usize, const N: usize>(
    f: crate::jet::Jet<D, ORDER, N>,
) -> crate::jet::Jet<D, ORDER, N> {
    use crate::jet::Jet;
    let inv = 1.0 / f.value();
    let minus_relative = (f - f.value()) * (-inv);
    let mut series = Jet::<D, ORDER, N>::constant(1.0);
    for _ in 0..ORDER {
        series = minus_relative * series + 1.0;
    }
    series * inv
}

/// The third CsCl step: the kernel-geometry channel `dispersion.d4_scf` is
/// non-finite in every block that involves Cs. Evaluate the D4 SCF pairwise
/// reference weights of every atom against every partner element as
/// `Jet<2,2,6>` in `(CN, q)` — the kernel geometry's Jet order — and print
/// the reference CNs, the Gaussian exponents, the norm, the reciprocal's
/// derivative table and the non-finite Taylor coefficients; then the same
/// weights with the reciprocal on the relative perturbation
/// ([`relative_recip`]) against a Richardson difference of the production
/// `f64` weights, at the CsCl configuration and at a generic point.
/// `#[ignore]`.
#[test]
#[ignore]
fn cscl_d4_weight_diagnosis() {
    use crate::formula::d4srev::{d4_weight_cn, d4srev_pairwise_reference_weight_values};
    use crate::jet::Jet;
    type G = Jet<2, 2, 6>;
    let calc = calculator();
    let options = tight_options();
    let cell = simple_cubic(4.12, &[(55, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])]);
    let (generated, supercell) = state(&cell, [1, 1, 1], &options);
    let bundle = generated.scc_potential.d4srev().expect("a D4 bundle");
    let tables = bundle
        .reference_tables
        .as_ref()
        .expect("D4 reference tables");
    let cn = match bundle.scf_coordination_cache.clone() {
        Some(cn) => cn,
        None => {
            crate::coordination::d4_erf_coordination_numbers(
                calc.parameters(),
                &supercell,
                7.5,
                40.0,
            )
            .expect("the D4 SCF CN")
            .values
        }
    };
    let q = generated
        .electronic_state
        .atomic_charges
        .clone()
        .expect("charges");
    let numbers = supercell.atomic_numbers();
    let mut partners = numbers.clone();
    partners.sort_unstable();
    partners.dedup();

    // The prototype: the production op sequence with `1/norm` on the
    // relative perturbation (no fallback needed while the norm is normal).
    let prototype =
        |cn: G, q: G, table: &crate::formula::d4srev::D4ElementReferenceTable, partner: u8| {
            let factor = partner
                .checked_sub(1)
                .and_then(|index| table.pair_weight_factors.get(index as usize).copied())
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(6.0);
            let mut expw = vec![G::constant(0.0); table.states.len()];
            let mut norm = G::constant(0.0);
            for (idx, state) in table.states.iter().enumerate() {
                for igw in 1..=state.gaussian_count.max(1) {
                    let weight = d4_weight_cn(cn, state.cn, igw as f64 * factor);
                    expw[idx] += weight;
                    norm += weight;
                }
            }
            let inv_norm = relative_recip(norm);
            table
                .states
                .iter()
                .enumerate()
                .map(|(idx, state)| {
                    expw[idx]
                        * inv_norm
                        * crate::formula::d4srev::d4_zeta_tanh(
                            q,
                            state.charge,
                            state.weight.a0,
                            state.weight.a1,
                            state.weight.x0,
                            state.weight.k,
                        )
                })
                .collect::<Vec<G>>()
        };

    // Richardson on the production f64 weights: first and second
    // derivatives in (CN, q) at steps h and h/2.
    let richardson = |table: &crate::formula::d4srev::D4ElementReferenceTable,
                      partner: u8,
                      cn0: f64,
                      q0: f64,
                      state: usize,
                      alpha: [u8; 2]|
     -> f64 {
        let f = |c: f64, x: f64| {
            d4srev_pairwise_reference_weight_values::<f64>(c, x, table, partner, true)[state]
        };
        let estimate = |h: f64| match alpha {
            [1, 0] => (f(cn0 + h, q0) - f(cn0 - h, q0)) / (2.0 * h),
            [0, 1] => (f(cn0, q0 + h) - f(cn0, q0 - h)) / (2.0 * h),
            [2, 0] => (f(cn0 + h, q0) - 2.0 * f(cn0, q0) + f(cn0 - h, q0)) / (h * h),
            [0, 2] => (f(cn0, q0 + h) - 2.0 * f(cn0, q0) + f(cn0, q0 - h)) / (h * h),
            _ => {
                (f(cn0 + h, q0 + h) - f(cn0 + h, q0 - h) - f(cn0 - h, q0 + h) + f(cn0 - h, q0 - h))
                    / (4.0 * h * h)
            }
        };
        let h = 2.0e-3;
        (4.0 * estimate(h / 2.0) - estimate(h)) / 3.0
    };

    let mut points: Vec<(String, f64, f64, u8, u8)> = Vec::new();
    for (i, &z) in numbers.iter().enumerate() {
        for &partner in &partners {
            points.push((format!("CsCl atom {i}"), cn[i], q[i], z, partner));
        }
    }
    // The generic point: oxygen at a molecular CN and charge.
    points.push(("generic O".to_string(), 1.7, -0.4, 8, 1));
    points.push(("generic O".to_string(), 1.7, -0.4, 8, 8));

    for (label, cn0, q0, z, partner) in points {
        let table = tables
            .iter()
            .find(|table| table.atomic_number == z)
            .expect("the element's reference table");
        let factor = partner
            .checked_sub(1)
            .and_then(|index| table.pair_weight_factors.get(index as usize).copied())
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(6.0);
        let mut exponents: Vec<(f64, usize, f64)> = Vec::new();
        for state in &table.states {
            for igw in 1..=state.gaussian_count.max(1) {
                exponents.push((
                    state.cn,
                    igw,
                    igw as f64 * factor * (cn0 - state.cn).powi(2),
                ));
            }
        }
        let norm: f64 = exponents.iter().map(|(_, _, e)| (-e).exp()).sum();
        let min_exponent = exponents.iter().map(|e| e.2).fold(f64::INFINITY, f64::min);
        let inv = 1.0 / norm;
        let table_entries = [inv, -inv * inv, 2.0 * inv * inv * inv];
        let seeded_cn = G::variable(cn0, 0);
        let seeded_q = G::variable(q0, 1);
        let mut norm_jet = G::constant(0.0);
        for state in &table.states {
            for igw in 1..=state.gaussian_count.max(1) {
                norm_jet += d4_weight_cn(seeded_cn, state.cn, igw as f64 * factor);
            }
        }
        let production_recip = 1.0 / norm_jet;
        let relative = relative_recip(norm_jet);
        let production =
            d4srev_pairwise_reference_weight_values(seeded_cn, seeded_q, table, partner, true);
        let bad: usize = production
            .iter()
            .map(|w| {
                w.taylor_coefficients()
                    .iter()
                    .filter(|c| !c.is_finite())
                    .count()
            })
            .sum();
        eprintln!(
            "[periodic Raman CsCl D4] {label} Z={z} partner Z={partner}: CN {cn0:.6}, q {q0:.6}, width \
             factor {factor}; reference CNs {:?}; min exponent {min_exponent:.3}, norm {norm:.3e} \
             (guard sqrt(MIN_POSITIVE) = {:.3e}); recip table [1/n, -1/n^2, 2/n^3] = \
             {}; production 1/norm Taylor {}; relative 1/norm Taylor \
             {}; production weights: {bad} non-finite Taylor coefficient(s) of {}",
            table.states.iter().map(|s| s.cn).collect::<Vec<_>>(),
            f64::MIN_POSITIVE.sqrt(),
            exponential_list(&table_entries),
            exponential_list(production_recip.taylor_coefficients()),
            exponential_list(relative.taylor_coefficients()),
            production.len() * 6
        );
        let fixed = prototype(seeded_cn, seeded_q, table, partner);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for (state, jet) in fixed.iter().enumerate() {
            let value_gap = (jet.value() - production[state].value()).abs();
            worst = worst.max(value_gap);
            for alpha in [[1u8, 0], [0, 1], [2, 0], [1, 1], [0, 2]] {
                let reference = richardson(table, partner, cn0, q0, state, alpha);
                let analytic = jet.derivative(&alpha).expect("in the Jet");
                scale = scale.max(reference.abs());
                worst = worst.max((analytic - reference).abs());
                assert!(
                    analytic.is_finite(),
                    "{label}: the relative reciprocal left a non-finite"
                );
            }
        }
        eprintln!(
            "[periodic Raman CsCl D4] {label} Z={z} partner Z={partner}: relative-reciprocal weights vs \
             Richardson of the production f64 weights: worst {worst:.3e} on {scale:.3e}"
        );
    }
}

/// `[a, b, …]` in `{:.3e}` notation (Debug has no exponent form).
fn exponential_list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| format!("{v:.3e}")).collect();
    format!("[{}]", items.join(", "))
}

fn finite_c(m: &CMat) -> bool {
    (0..m.nrows())
        .all(|i| (0..m.ncols()).all(|j| m[(i, j)].re.is_finite() && m[(i, j)].im.is_finite()))
}

fn finite_m(m: &Matrix) -> bool {
    m.data().iter().all(|v| v.is_finite())
}

/// The CsCl diagnosis of the first validation run ("the periodic Raman
/// tensor is not finite"): the restricted chain step by step, reporting the
/// FIRST non-finite object — the columns, the legs, the per-k contexts (the
/// PT connection `U^{k_a}`, the energies), the leg derivatives `∂_aU^b`, the
/// densities, the pair solves, the kernel geometry, the AES term, the frozen
/// contractions. `#[ignore]`, run on demand.
#[test]
#[ignore]
fn cscl_non_finite_diagnosis() {
    let calc = calculator();
    let config = tight_solver();
    let replication = [1, 1, 1];
    let options = tight_options();
    let cell = simple_cubic(4.12, &[(55, [0.0, 0.0, 0.0]), (17, [0.5, 0.5, 0.5])]);
    let (mut generated, supercell) = state(&cell, replication, &options);
    let say = |step: &str, ok: bool| {
        eprintln!(
            "[periodic Raman CsCl diagnosis] {step}: {}",
            if ok { "finite" } else { "NON-FINITE" }
        )
    };
    let columns =
        DisplacementColumns::build(&calc, &generated, &supercell, &options).expect("columns");
    say(
        "displacement columns",
        columns
            .fock
            .iter()
            .chain(columns.overlap.iter())
            .all(finite_m),
    );
    let legs = solve_legs(
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    )
    .expect("legs");
    let leg_blocks: Vec<Vec<CMat>> = legs
        .amplitudes
        .iter()
        .map(super::super::field_beta::amplitude_blocks)
        .collect::<Result<_>>()
        .expect("blocks");
    say("field legs U^b", leg_blocks.iter().flatten().all(finite_c));
    let data = k_stack_data(&legs).expect("k stack data");
    for (k, context) in data.contexts.iter().enumerate() {
        let energies_ok = context.energies.iter().all(|e| e.is_finite());
        let rotation_ok = context.rotation.iter().all(finite_c);
        eprintln!(
            "[periodic Raman CsCl diagnosis] k {k}: energies {} ({} occupied, {} virtual), PT connection {}",
            if energies_ok { "finite" } else { "NON-FINITE" },
            context.occupied.len(),
            context.virtuals.len(),
            if rotation_ok { "finite" } else { "NON-FINITE" }
        );
        if !rotation_ok || !energies_ok {
            let mut shown = 0;
            for (a, rotation) in context.rotation.iter().enumerate() {
                for i in 0..rotation.nrows() {
                    for j in 0..rotation.ncols() {
                        let z = rotation[(i, j)];
                        if !(z.re.is_finite() && z.im.is_finite()) && shown < 12 {
                            eprintln!(
                                "  rotation[{a}][{i},{j}] = {z:?}; eps_i {:.12}, eps_j {:.12}",
                                context.energies[i], context.energies[j]
                            );
                            shown += 1;
                        }
                    }
                }
            }
            let mut sorted = context.energies.clone();
            sorted.sort_by(|x, y| x.total_cmp(y));
            eprintln!("  energies: {sorted:?}");
        }
    }
    say(
        "leg amplitudes per k",
        data.amplitudes.iter().flatten().all(finite_c),
    );
    say(
        "leg derivatives d_aU^b",
        data.derivatives
            .iter()
            .all(|d| d.iter().flatten().all(finite_c)),
    );
    let mut imaginary = legs.real_space_imaginary;
    let densities = leg_densities(&legs, &mut imaginary).expect("densities");
    say("leg densities", densities.iter().all(finite_m));
    let pairs = solve_pair_responses(
        &legs,
        &data,
        &densities,
        &mut generated,
        &options,
        &config,
        true,
        true,
        &mut imaginary,
    );
    match &pairs {
        Ok(pairs) => {
            say("pair vo", pairs.vo.iter().flatten().all(finite_c));
            say("pair oo", pairs.oo.iter().flatten().all(finite_c));
            say(
                "pair second-order Fock",
                pairs
                    .fock_oo
                    .as_ref()
                    .map(|f| f.iter().flatten().all(finite_c))
                    .unwrap_or(true),
            );
        }
        Err(error) => eprintln!("[periodic Raman CsCl diagnosis] pair solves refused: {error}"),
    }
    let density = generated.electronic_state.density.clone().expect("P");
    let primitive_atoms = supercell.len();
    let kernel_geometry = kernel_geometry_closed(
        &calc,
        &supercell,
        &options,
        &generated,
        &density,
        &densities,
        primitive_atoms,
        1,
    );
    match &kernel_geometry {
        Ok(kg) => say(
            "kernel geometry",
            kg.iter().all(|t| t.iter().flatten().all(|v| v.is_finite())),
        ),
        Err(error) => eprintln!("[periodic Raman CsCl diagnosis] kernel geometry refused: {error}"),
    }
    if let Some(aes) =
        AesFieldGeometry::build(&calc, &supercell, &options, &generated).expect("AES")
    {
        for atom in 0..primitive_atoms {
            for axis in 0..3 {
                let derivative = aes
                    .displacement_derivative(&generated, &supercell, primitive_atoms, 1, atom, axis)
                    .expect("AES derivative");
                say(
                    &format!("AES derivative ({atom},{axis})"),
                    derivative.iter().all(finite_m),
                );
            }
        }
    }
    let result = periodic_raman_tensor(
        &calc,
        &mut generated,
        &supercell,
        replication,
        &options,
        &config,
        None,
    );
    match result {
        Ok(tensor) => eprintln!(
            "[periodic Raman CsCl diagnosis] tensor: max {:.3e}, ASR {:.3e}",
            tensor.max_abs(),
            tensor.sum_rule_residual
        ),
        Err(error) => eprintln!("[periodic Raman CsCl diagnosis] refused: {error}"),
    }
}

/// The 15-system validation of periodic Raman. `#[ignore]`: ~15 small tensors
/// plus two closed-shell-limit pairs; run with `--ignored`.
#[test]
#[ignore]
fn fifteen_system_validation_of_the_periodic_raman_tensor() {
    let calc = calculator();
    let config = tight_solver();
    let mut rows: Vec<String> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for system in systems() {
        let replication = system.replication;
        let started = std::time::Instant::now();
        let mut options = tight_options();
        let mut reference_note = String::from("-");
        if system.stabilize_reference {
            use crate::response::stability::{
                StabilizeOptions, options_for_stabilized_reference, stabilize,
            };
            let mut plain = options.clone();
            plain.include_derivative_buffers = false;
            let molecule = crate::phonon::supercell::build_supercell(&system.cell, replication)
                .expect("supercell")
                .molecule;
            let (report, stabilized) =
                stabilize(&calc, &molecule, &plain, &StabilizeOptions::default())
                    .expect("stabilize inside the requested reference class");
            let before: Vec<f64> = report.initial.reports.iter().map(|r| r.lowest).collect();
            let after: Vec<f64> = report
                .final_analysis
                .reports
                .iter()
                .map(|r| r.lowest)
                .collect();
            let drop = match (report.descents.first(), report.descents.last()) {
                (Some(first), Some(last)) => first.energy_before - last.energy_after,
                _ => 0.0,
            };
            reference_note = format!(
                "followed {} internal descent(s): lowest eigenvalues {before:.4?} -> {after:.4?}, \
                 energy drop {drop:.6e} Eh, stabilized {}",
                report.descents.len(),
                report.stabilized
            );
            if !report.stabilized {
                failures.push(format!("{}: not stabilized: {reference_note}", system.name));
            }
            // The re-convergence onto the stabilized basin, with the
            // derivative buffers the tensor needs (never a class change).
            if let Some(stabilized_options) =
                options_for_stabilized_reference(&molecule, &options, &report, &stabilized)
                    .expect("the stabilized reference keeps the requested class")
            {
                options = stabilized_options;
            }
        }
        let (mut generated, supercell) = state(&system.cell, replication, &options);
        if system.stabilize_reference {
            use crate::response::stability::{StabilityOptions, stability_from_state};
            let analysis =
                stability_from_state(&mut generated, &options, &StabilityOptions::default())
                    .expect("stability of the re-converged reference");
            let lowest: Vec<f64> = analysis.reports.iter().map(|r| r.lowest).collect();
            reference_note =
                format!("{reference_note}; re-converged with buffers: lowest {lowest:.4?}");
            if !analysis.stable {
                failures.push(format!(
                    "{}: the re-converged reference is not stable: {lowest:?}",
                    system.name
                ));
            }
        }
        let open = generated.electronic_state.alpha_density.is_some();
        let tensor = periodic_raman_tensor(
            &calc,
            &mut generated,
            &supercell,
            replication,
            &options,
            &config,
            None,
        );
        let tensor = match tensor {
            Ok(tensor) => tensor,
            Err(error) => {
                let message = error.to_string();
                if message.contains("REFERENCE STATE IS NOT A MINIMUM") {
                    // The response solver's curvature certificate found the
                    // SCF reference to be an ELECTRONIC saddle (theory §2.2 /
                    // design §17). Refusing is the design, but a system that
                    // reaches it here was not given its internal-stability
                    // follow, so it is a validation failure, not a row.
                    failures.push(format!(
                        "{}: the reference is an electronic saddle that was not followed: {message}",
                        system.name
                    ));
                    rows.push(format!(
                        "| {} {:?} | REFUSED — the reference is not a minimum: {} |",
                        system.name,
                        replication,
                        message.chars().take(260).collect::<String>()
                    ));
                } else {
                    failures.push(format!(
                        "{}: the tensor was refused: {message}",
                        system.name
                    ));
                    rows.push(format!("| {} | REFUSED: {message} |", system.name));
                }
                continue;
            }
        };
        if system.stabilize_reference {
            // Which curvature is negative: the ELECTRONIC one was followed
            // above; the NUCLEAR one is read off the Γ modes of the same
            // stabilized reference (an imaginary mode is named, not refused).
            match periodic_raman_report(&calc, &system.cell, &options, replication, &config, true) {
                Ok(report) => {
                    let lowest = report
                        .modes
                        .as_ref()
                        .map(|modes| {
                            modes
                                .iter()
                                .filter(|mode| !mode.rigid_body)
                                .map(|mode| mode.frequency_cm)
                                .fold(f64::INFINITY, f64::min)
                        })
                        .unwrap_or(f64::NAN);
                    let imaginary: Vec<&String> = report
                        .warnings
                        .iter()
                        .filter(|line| line.contains("IMAGINARY"))
                        .collect();
                    reference_note = format!(
                        "{reference_note}; Gamma modes on it: lowest genuine {lowest:.2} cm^-1 \
                         (negative = imaginary), {} imaginary-mode warning(s): {:?}",
                        imaginary.len(),
                        imaginary
                    );
                }
                Err(error) => failures.push(format!(
                    "{}: the mode report on the stabilized reference failed: {error}",
                    system.name
                )),
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        let scale = tensor.max_abs();
        let finite = tensor
            .dalpha_du
            .iter()
            .flatten()
            .flatten()
            .all(|value| value.is_finite());
        // The tensor is per PRIMITIVE atom (the q = 0 pattern), so the
        // symmetry is the primitive cell's.
        let operations = symmetry_operations(&system.cell);
        let covariance = covariance_defect(&tensor.dalpha_du, &operations);
        let sites = inversion_sites(&operations, system.cell.len());
        let site_values: f64 = sites
            .iter()
            .map(|&kappa| {
                (0..3)
                    .map(|gamma| {
                        tensor.dalpha_du[3 * kappa + gamma]
                            .iter()
                            .flatten()
                            .fold(0.0f64, |m, v| m.max(v.abs()))
                    })
                    .fold(0.0f64, f64::max)
            })
            .fold(0.0f64, f64::max);
        let floor = 1.0e-8 * scale.max(1.0);
        // The reference's own symmetry, read on α^cell: a cubic lattice with
        // an anisotropic α^cell carries a symmetry-BROKEN electronic state,
        // whose tensor need not be covariant under the lattice's operations.
        let trace = (tensor.polarizability[0][0]
            + tensor.polarizability[1][1]
            + tensor.polarizability[2][2])
            / 3.0;
        let mut anisotropy = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                let isotropic = if i == j { trace } else { 0.0 };
                anisotropy = anisotropy.max((tensor.polarizability[i][j] - isotropic).abs());
            }
        }
        let anisotropy = anisotropy / trace.abs().max(f64::MIN_POSITIVE);
        let symmetry_broken_reference = system.stabilize_reference && anisotropy > 1.0e-6;
        if symmetry_broken_reference {
            reference_note = format!(
                "{reference_note}; the stabilized reference BREAKS the lattice symmetry (alpha^cell \
                 anisotropy {anisotropy:.3e}), so covariance is reported, not required"
            );
        }
        let checks = [
            ("converged", tensor.converged),
            ("finite", finite),
            (
                "analytic",
                matches!(tensor.provenance, Provenance::Analytic),
            ),
            ("ASR", tensor.sum_rule_residual <= floor),
            ("symmetric ab", tensor.asymmetry <= floor),
            ("identity", tensor.operator_identity_defect <= 1.0e-10),
            ("multiplier", tensor.multiplier_antihermiticity <= 1.0e-8),
            // The table's convention for a vanishing tensor (as for ASR and
            // ab): 1e-10 relative, absolute below a unit scale.
            ("Im", tensor.imaginary_absolute <= 1.0e-10 * scale.max(1.0)),
            (
                "covariance",
                symmetry_broken_reference || covariance <= 1.0e-6 * scale.max(1.0),
            ),
        ];
        let mut limit = String::from("-");
        if system.closed_shell_limit {
            let mut forced_options = tight_options();
            forced_options.force_unrestricted = true;
            let (mut forced, supercell) = state(&system.cell, replication, &forced_options);
            let split = super::super::field_raman_unrestricted::unrestricted_periodic_raman_tensor(
                &calc,
                &mut forced,
                &supercell,
                replication,
                &forced_options,
                &config,
                None,
            )
            .expect("per-spin tensor on the split closed shell");
            let mut gap = 0.0f64;
            for (x, y) in split.dalpha_du.iter().zip(tensor.dalpha_du.iter()) {
                for a in 0..3 {
                    for b in 0..3 {
                        gap = gap.max((x[a][b] - y[a][b]).abs());
                    }
                }
            }
            limit = format!("{gap:.2e}");
            if gap > 1.0e-7 * scale.max(1.0) {
                failures.push(format!("{}: closed-shell limit {gap:.3e}", system.name));
            }
        }
        let failed: Vec<&str> = checks
            .iter()
            .filter(|(_, ok)| !ok)
            .map(|(name, _)| *name)
            .collect();
        if !failed.is_empty() {
            failures.push(format!("{}: {:?}", system.name, failed));
        }
        rows.push(format!(
            "| {} {:?} | {} | {} | {:.3e} | {:.2e} | {:.2e} | {} ops | {:.2e} | {} site(s) {:.2e} \
             | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {} | {} | {:.0} s | {:.2e} | {} | {} |",
            system.name,
            replication,
            if open { "open" } else { "closed" },
            supercell.len(),
            scale,
            tensor.sum_rule_residual,
            tensor.asymmetry,
            operations.len(),
            covariance,
            sites.len(),
            site_values,
            tensor.metric_grid_residue,
            tensor.interchange_residue,
            tensor.imaginary_residue,
            tensor.imaginary_absolute,
            limit,
            if tensor.converged { "yes" } else { "NO" },
            seconds,
            anisotropy,
            reference_note,
            if failed.is_empty() {
                "pass".to_string()
            } else {
                format!("FAIL {failed:?}")
            }
        ));
    }
    eprintln!(
        "periodic Raman 15-system validation (Gamma tori):\n| system | shell | atoms | max |dα/du| \
         | ASR | |T_ab − T_ba| | symmetry | covariance defect | inversion sites, max |T| | \
         metric residue | interchange residue | Im (relative to max |dα/du|) | Im (absolute) | \
         closed-shell limit | converged | time | alpha^cell anisotropy | reference | verdict |"
    );
    for row in &rows {
        eprintln!("{row}");
    }
    assert!(
        failures.is_empty(),
        "periodic Raman validation failures: {failures:#?}"
    );
}
