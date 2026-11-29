// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static first hyperpolarizability `β` (the anharmonic track).
//!
//! Since analytic production β the PRODUCTION `β` (`static_hyperpolarizability`) is the
//! symmetric `2n+1` assembly on three field solves wherever it applies, with
//! the displaced-field difference of the analytic polarizability kept as the
//! fallback and as the cross gate. These are the gates:
//!
//! - the two ROUTES against each other, with the FD step swept — the
//!   production-value change of analytic production β, measured rather than asserted away.
//! - full index symmetry — `β` is a third derivative of a smooth energy, so it
//!   is symmetric under every permutation of `κλμ` (Kleinman symmetry in the
//!   static limit). Neither route imposes it: the difference route
//!   differences along `κ` and reads `λμ` off a tensor, and the symmetric
//!   assembly is written non-symmetrically (slot 0 is the `g` contraction
//!   slot).
//! - a third difference of the ENERGY — an independent path with a completely
//!   different error budget.
//! - `β = 0` for a centrosymmetric molecule — exact by symmetry, and the check
//!   that no spurious odd-order response leaked in.
//!
//! # the 2n+1/2n+2 assembly
//!
//! The refusal set is now the PERIODIC CELL alone. Open shell (per-spin
//! `2n+1` on the unrestricted third-order kernel), implicit solvation (ALPB
//! and CPCM-X), a finite applied field and `--nn` parameter shifts each get
//! the same honest gate ([`analytic_versus_field_difference`]): analytic
//! against the field-difference route on a real fixture over a THREE-step
//! sweep `2h → h → h/2`, with both step-halving ratios ARBITRATED into the
//! design §15(b) window `[3.5, 4.5]` and the end-to-end `×4 step ⇒ ×16` into its
//! square, plus a non-vacuity assert that the configuration moves `β` by much
//! more than the cross gate's own truncation.
//!
//! One NEGATIVE result is gated as well: on an ORBITALLY DEGENERATE open shell
//! (`NO`, `²Π`) the difference route is not a valid reference at all, because
//! the displaced SCFs land on different symmetry-broken solution branches. See
//! `the_field_difference_route_is_not_a_reference_on_a_degenerate_open_shell`.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::NnParameterShifts;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::observables::BETA;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::{
    BetaRoute, DEFAULT_FIELD_STEP, Hyperpolarizability, analytic_beta_applies,
    analytic_hyperpolarizability, field_difference_hyperpolarizability, static_hyperpolarizability,
    static_polarizability,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"))
}

#[test]
fn optical_kerr_rejects_an_internal_pole_before_field_assembly() {
    use gxtb_rs::response::dynamic_hyperpolarizability::{
        DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
    };
    use gxtb_rs::response::dynamic_polarizability::{
        DynamicPolarizabilityOptions, rpa_field_spectrum,
    };

    let molecule = Molecule::new(
        vec![
            Atom { atomic_number: 2, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [0.0, 0.0, 1.7] },
        ],
        1,
    )
    .unwrap();
    let calc = calculator();
    let scf = GeneratedScfOptions::default();
    let mut state = calc.generate_scf_state(&molecule, scf.clone()).unwrap();
    let pole = rpa_field_spectrum(&mut state, &scf, 1, &DynamicPolarizabilityOptions::default())
        .unwrap()
        .omegas[0];
    let options = DynamicGammaOptions {
        near_resonance_window: pole / 16.0,
        ..DynamicGammaOptions::default()
    };
    let safe = GammaFrequencies::optical_kerr(pole / 4.0);
    let result = dynamic_gamma_from_state(&mut state, &scf, &safe, &options).unwrap();
    assert_eq!(result.solve_count, 18);
    assert!(result.max_abs() > 1.0e-6);
    assert!((result.resonance_margin.unwrap() - pole / 2.0).abs() < 1.0e-12);
    let unsafe_pair = GammaFrequencies::optical_kerr(9.0 * pole / 16.0);
    assert!(unsafe_pair.leg_frequencies().iter().all(|w| w.abs() < pole - options.near_resonance_window));
    let refusal = dynamic_gamma_from_state(&mut state, &scf, &unsafe_pair, &options).unwrap_err();
    assert!(matches!(refusal, gxtb_rs::GxtbError::InvalidInput(_)));
    assert!(refusal.to_string().contains("second-order pair"));
    assert!(refusal.to_string().contains("AT or ABOVE"));
    println!(
        "HeH+ lowest RPA excitation {pole:.9} Eh, rejected pair {:.9} Eh, safe solves {}",
        2.0 * unsafe_pair.input[0], result.solve_count
    );
}

#[test]
fn disconnected_fragments_are_additive_through_fourth_order() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::response::assembly_2np1::{
        AssemblyOptions, SecondOrderPairObjects, SolveStatus, ThirdOrderFrozen, restricted_system,
        second_order_multiplier, third_derivative,
    };
    use gxtb_rs::response::assembly_2np2::{
        FourthOrderFrozen, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects, fourth_derivative,
    };
    use gxtb_rs::response::perturbation::PerturbationId;
    use gxtb_rs::response::second_order::FirstOrderLeg;

    type Fragment = (f64, [f64; 3], [f64; 3]);
    let a = (0.4, [0.2, -0.1, 0.05], [1.0, 0.3, -0.2]);
    let b = (0.7, [-0.15, 0.12, 0.08], [0.1, -0.4, 0.9]);
    let calc = calculator();
    let assemble = |fragments: &[Fragment]| {
        let n = fragments.len() * 2;
        let mut fock = Matrix::zeros(n, n);
        for (fragment, &(gap, _, _)) in fragments.iter().enumerate() {
            // A constant offset separates occupied eigenvectors without
            // changing any derivative of a fragment's energy.
            let offset = -0.03 * fragment as f64;
            fock[(2 * fragment, 2 * fragment)] = offset;
            fock[(2 * fragment + 1, 2 * fragment + 1)] = offset + gap;
        }
        let seed = Molecule::new(
            (0..n).map(|i| Atom {
                atomic_number: 1, position: [0.0, 0.0, 1.5 * i as f64],
            }).collect(), 0,
        ).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.electronic_kt = Some(0.0);
        let mut state = calc.generate_scf_state(&seed, options).unwrap();
        // This assembly fixture supplies a prescribed orthonormal
        // one-electron Hamiltonian, rather than retaining the seed's SCF.
        state.electronic_state.fock = Some(fock);
        state.electronic_state.overlap = Some(Matrix::identity(n));
        let (prop, _) = restricted_system(&state).unwrap();
        let eps = &prop.orbital_energies;
        let occupied = prop.occupied_indices();
        let virtuals = prop.virtual_indices();
        let zero = Matrix::zeros(n, n);
        let mut no_kernel = |_: &Matrix| Ok(zero.clone());
        let mut no_third = |_: &Matrix, _: &Matrix| Ok(zero.clone());
        let mut no_fourth = |_: &Matrix, _: &Matrix, _: &Matrix| Ok(zero.clone());
        let mut legs = Vec::new();
        for axis in 0..3 {
            let mut perturbation = zero.clone();
            for (fragment, &(_, shifts, couplings)) in fragments.iter().enumerate() {
                let o = 2 * fragment;
                let v = o + 1;
                perturbation[(v, v)] = shifts[axis];
                perturbation[(v, o)] = couplings[axis];
                perturbation[(o, v)] = couplings[axis];
            }
            let field = prop.fock_to_mo(&perturbation).unwrap();
            let mut rotation = zero.clone();
            for &i in &occupied {
                for &v in &virtuals {
                    rotation[(v, i)] = -field[(v, i)] / (eps[v] - eps[i]);
                }
            }
            let density = prop.amplitudes_to_ao_density(&rotation).unwrap();
            legs.push(FirstOrderLeg::new(
                &prop, PerturbationId::ElectricField { axis }, rotation,
                field, zero.clone(), density,
            ).unwrap());
        }
        let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        let pair_index = |i: usize, j: usize| {
            pairs.iter().position(|pair| *pair == (i.min(j), i.max(j))).unwrap()
        };
        let status = SolveStatus::clean();
        let mut uu = Vec::new();
        let mut variations = Vec::new();
        for (i, j) in pairs {
            let (left, right) = (&legs[i], &legs[j]);
            let cross = left.rotation.transpose().mul(&right.rotation).unwrap();
            let mut rotation = cross.scaled(-0.5);
            rotation.add_scaled_assign(&cross.transpose(), -0.5).unwrap();
            let mut drive = left.fock_mo.mul(&right.rotation).unwrap();
            drive.add_assign(&right.fock_mo.mul(&left.rotation).unwrap()).unwrap();
            drive.add_scaled_assign(&left.rotation.mul(&right.multiplier_mo).unwrap(), -1.0).unwrap();
            drive.add_scaled_assign(&right.rotation.mul(&left.multiplier_mo).unwrap(), -1.0).unwrap();
            for &o in &occupied {
                for &v in &virtuals {
                    rotation[(v, o)] = -drive[(v, o)] / (eps[v] - eps[o]);
                }
            }
            let quadratic = UuBlock::new(&prop, left, right, &mut no_kernel).unwrap();
            let coeff = &prop.orbital_coefficients;
            let mut linear = rotation.scaled(2.0);
            linear.add_scaled_assign(&rotation.transpose(), 2.0).unwrap();
            let mut density = coeff.mul(&linear).unwrap().mul(&coeff.transpose()).unwrap();
            density.add_assign(&quadratic.density).unwrap();
            let multiplier_mo = second_order_multiplier(&prop, left, right, &rotation, &zero).unwrap();
            let objects = SecondOrderPairObjects {
                rotation, density, fock_ao: zero.clone(), overlap_ao: None, multiplier_mo, status,
            };
            variations.push(VariationObjects::new(&prop, &objects, &mut no_kernel).unwrap());
            uu.push(quadratic);
        }
        let frozen3 = ThirdOrderFrozen::field_triple().unwrap();
        let frozen4 = FourthOrderFrozen::field_quadruple().unwrap();
        let assembly = AssemblyOptions::default();
        let mut beta = [[[0.0; 3]; 3]; 3];
        let mut gamma = [[[[0.0; 3]; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    beta[i][j][k] = -third_derivative(
                        &prop, [&legs[i], &legs[j], &legs[k]], &frozen3, &mut no_third, status, &assembly,
                    ).unwrap();
                    for l in 0..3 {
                        let axes = [i, j, k, l];
                        gamma[i][j][k][l] = -fourth_derivative(
                            &prop, axes.map(|axis| &legs[axis]),
                            SLOT_PAIRS.map(|((p, q), _)| &uu[pair_index(axes[p], axes[q])]),
                            PAIRINGS.map(|[(p, q), _]| &variations[pair_index(axes[p], axes[q])]),
                            &frozen4, &mut no_third, &mut no_fourth, status, &assembly,
                        ).unwrap();
                    }
                }
            }
        }
        (beta, gamma)
    };
    let single_a = assemble(&[a]);
    let single_b = assemble(&[b]);
    let mut error = 0.0_f64;
    for fragments in [[a, b], [b, a]] {
        let (beta, gamma) = assemble(&fragments);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    let exact_beta: f64 = fragments.iter().map(|&(gap, a, b)| {
                        -4.0 * (a[i] * b[j] * b[k] + a[j] * b[i] * b[k] + a[k] * b[i] * b[j])
                            / (gap * gap)
                    }).sum();
                    assert!((beta[i][j][k] - exact_beta).abs() < 1.0e-10);
                    assert!((beta[i][j][k] - single_a.0[i][j][k] - single_b.0[i][j][k]).abs() < 1.0e-10);
                    error = error.max((beta[i][j][k] - exact_beta).abs());
                    for l in 0..3 {
                        let axes = [i, j, k, l];
                        let exact_gamma: f64 = fragments.iter().map(|&(gap, a, b)| {
                            let mixed: f64 = (0..16_u8).filter(|mask| mask.count_ones() == 2)
                                .map(|mask| {
                                    axes.iter().enumerate().map(|(slot, &axis)| {
                                        if mask & (1 << slot) == 0 { b[axis] } else { a[axis] }
                                    }).product::<f64>()
                                }).sum();
                            (8.0 * mixed - 48.0 * axes.map(|axis| b[axis]).iter().product::<f64>())
                                / gap.powi(3)
                        }).sum();
                        assert!((gamma[i][j][k][l] - exact_gamma).abs() < 1.0e-9);
                        assert!((gamma[i][j][k][l] - single_a.1[i][j][k][l] - single_b.1[i][j][k][l]).abs() < 1.0e-9);
                        error = error.max((gamma[i][j][k][l] - exact_gamma).abs());
                    }
                }
            }
        }
        assert!(beta[0][1][2].abs() > 0.1);
        assert!(gamma[0][0][1][2].abs() > 0.1);
        println!(
            "disconnected fragment order, beta_xyz {:.9e}, gamma_xxyz {:.9e}, max component error {error:.3e}",
            beta[0][1][2], gamma[0][0][1][2]
        );
    }
}

fn water() -> Molecule {
    Molecule::new(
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
        ],
        0,
    )
    .expect("water")
}

/// A second polar fixture with a heavier centre — the analytic production β route comparison
/// must not be a one-molecule statement.
fn hydrogen_sulfide() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 16,
                position: [0.02, 0.0, -0.19],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.83, 1.62],
            },
            Atom {
                atomic_number: 1,
                position: [-0.05, -1.80, 1.66],
            },
        ],
        0,
    )
    .expect("H2S")
}

fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// THE analytic production β PRODUCTION-VALUE CHANGE, measured and ARBITRATED.
///
/// `static_hyperpolarizability` used to be six displaced SCF+CPHF points
/// differenced; it is now the symmetric `2n+1` assembly on three solves. This
/// gate runs BOTH routes on two molecules and shows their difference IS the
/// finite-difference route's own `O(h²)` truncation, through the design §15(b)
/// Richardson arbitration in [`analytic_versus_field_difference`] (a three-step
/// sweep `2h → h → h/2` with both consecutive ratios inside `[3.5, 4.5]` and
/// the end-to-end `×4 step ⇒ ×16` inside `[12.25, 20.25]`).
///
/// design §13's `β` row additionally caps the closed-shell cross-check at `1e-4`
/// RELATIVE, which is asserted here rather than in the shared helper because it
/// is a statement about these production fixtures (measured: `1.2e-5` on water,
/// `3.7e-5` on H₂S).
#[test]
fn the_analytic_route_and_the_field_difference_route_agree() {
    let calc = calculator();
    for (label, molecule) in [("water", water()), ("H2S", hydrogen_sulfide())] {
        let options = tight_options();
        let (analytic, deviation_at_h) =
            analytic_versus_field_difference(label, &calc, &molecule, &options);
        assert_eq!(analytic.solve_count, BETA.solve_count(molecule.len()));
        let scale = analytic.max_abs();
        assert!(scale > 1.0, "{label}: |β|max = {scale:.3e} (vacuous)");
        assert!(
            deviation_at_h / scale <= 1.0e-4,
            "{label}: the two routes differ by {:.3e} relative, beyond the design §13 β-row \
             cross-check bound of 1e-4",
            deviation_at_h / scale
        );
        // The production entry point takes the analytic route on this fixture.
        let production = static_hyperpolarizability(&calc, &molecule, &options, DEFAULT_FIELD_STEP)
            .expect("production β");
        assert_eq!(production.route, BetaRoute::Analytic2np1);
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    assert_eq!(
                        production.tensor[k][l][m].to_bits(),
                        analytic.tensor[k][l][m].to_bits(),
                        "{label}: the routed entry point is not bit-identical to the \
                         analytic route it selected"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the 2n+1/2n+2 assembly: the four configurations analytic production β refused now COMPUTE analytically
// ---------------------------------------------------------------------------

/// Slightly distorted planar CH₃ radical (bohr), doublet — the fixture the
/// UCPHF gates use. Its SOMO is the non-degenerate `a₂″` level, so the
/// displaced-field SCFs the difference route needs stay on one solution
/// branch (contrast [`nitric_oxide`]).
fn methyl_radical() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.02, -0.01, 0.06],
            },
            Atom {
                atomic_number: 1,
                position: [2.05, 0.11, -0.04],
            },
            Atom {
                atomic_number: 1,
                position: [-1.00, 1.76, 0.02],
            },
            Atom {
                atomic_number: 1,
                position: [-1.06, -1.73, -0.01],
            },
        ],
        0,
        2,
    )
    .expect("CH3 radical")
}

/// NO (bohr), doublet — a polar open-shell diatomic with a large `β` along the
/// bond, and a `²Π` ground state whose `π*` pair the SCF breaks by hand. Used
/// ONLY by [`the_field_difference_route_is_not_a_reference_on_a_degenerate_open_shell`].
fn nitric_oxide() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 2.175],
            },
        ],
        0,
        2,
    )
    .expect("NO")
}

/// Bent NH₂ radical (bohr), doublet — a polar three-atom open shell, so the
/// open-shell gate is not two diatomics.
fn amino_radical() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.512, -1.203],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.512, -1.203],
            },
        ],
        0,
        2,
    )
    .expect("NH2 radical")
}

/// The design §15(b) Richardson arbitration window for an `O(h²)` stencil: a
/// step halving must divide the residual by a factor in `[3.5, 4.5]`.
///
/// A bare "it got smaller" assert cannot fail when the attribution stops being
/// true — a ratio of 2 would pass it while saying the residual is `O(h)`, i.e.
/// NOT the central difference's truncation. The window is what turns the
/// sentence "the deviation IS the difference route's own truncation" into a
/// gate.
const RICHARDSON_WINDOW: std::ops::RangeInclusive<f64> = 3.5..=4.5;

/// THE HONEST GATE SHAPE, once (design §15(b), §15(e)).
///
/// The ANALYTIC tensor against the field-difference route over a THREE-step
/// sweep `2h → h → h/2`, reporting the deviation, its size relative to
/// `|β|max`, both consecutive step-halving ratios and the end-to-end one. The
/// arbitration is asserted, not merely printed:
///
/// - each consecutive ratio must sit in [`RICHARDSON_WINDOW`] (`≈4`);
/// - the end-to-end `×4 on the step ⇒ ×16` must sit in the SQUARE of that
///   window, `[12.25, 20.25]` — the half of the `O(h²)` claim that a
///   two-point sweep cannot see at all.
///
/// Returns the analytic tensor AND the difference route's own truncation at
/// `h` (`max|β_analytic − β_FD|`), which is the yardstick the callers' "this
/// configuration actually moved β" asserts are read against: a configuration
/// whose effect on `β` is not comfortably larger than that number could not be
/// distinguished from a route that ignored it.
fn analytic_versus_field_difference(
    label: &str,
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> (Hyperpolarizability, f64) {
    let analytic = analytic_hyperpolarizability(calc, molecule, options).expect("analytic β");
    assert_eq!(analytic.route, BetaRoute::Analytic2np1, "{label}");
    assert_eq!(analytic.provenance, Provenance::Analytic, "{label}");
    assert!(analytic.converged, "{label}: every field solve converged");
    assert_eq!(analytic.solve_count, 3, "{label}");
    assert_eq!(
        analytic.field_step, 0.0,
        "{label}: the analytic route takes no step"
    );
    let scale = analytic.max_abs();
    assert!(
        scale > 1.0e-2,
        "{label}: |β|max = {scale:.3e} (vacuous gate)"
    );
    // Reported BEFORE the cross gate: full index symmetry is reference-free
    // and is what says whether an eventual disagreement is the analytic
    // tensor's problem or the difference route's.
    eprintln!(
        "the 2n+1/2n+2 assembly β {label}: analytic Kleinman asymmetry {:.3e} (relative), worst CPHF residual \
         {:.3e}",
        analytic.permutation_asymmetry(),
        analytic.max_cg_residual
    );

    let steps = [
        2.0 * DEFAULT_FIELD_STEP,
        DEFAULT_FIELD_STEP,
        0.5 * DEFAULT_FIELD_STEP,
    ];
    let mut deviation = [0.0f64; 3];
    let mut fd_at_h = [[[0.0f64; 3]; 3]; 3];
    for (index, step) in steps.into_iter().enumerate() {
        let fd = field_difference_hyperpolarizability(calc, molecule, options, step).expect("FD β");
        assert_eq!(fd.route, BetaRoute::FieldDifference, "{label}");
        assert_eq!(
            fd.provenance,
            Provenance::FiniteDifference { step },
            "{label}"
        );
        assert_eq!(fd.solve_count, 36, "{label}");
        let mut worst = 0.0f64;
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    worst = worst.max((analytic.tensor[k][l][m] - fd.tensor[k][l][m]).abs());
                }
            }
        }
        deviation[index] = worst;
        if index == 1 {
            fd_at_h = fd.tensor;
        }
    }
    let floor = f64::MIN_POSITIVE;
    let first = deviation[0] / deviation[1].max(floor);
    let second = deviation[1] / deviation[2].max(floor);
    let end_to_end = deviation[0] / deviation[2].max(floor);
    eprintln!(
        "the 2n+1/2n+2 assembly β {label}: |β|max = {scale:.6e}\n  \
         analytic (2n+1, 3 solves)  β_zzz {:+.9e}  β_zxx {:+.9e}  β_z {:+.6e}\n  \
         FD (6 SCF + 18 CPHF, h={:.1e}) β_zzz {:+.9e}  β_zxx {:+.9e}\n  \
         max|Δ|: 2h {:.3e} (rel {:.3e}), h {:.3e} (rel {:.3e}), h/2 {:.3e} (rel {:.3e})\n  \
         step-halving ratios {first:.2}, {second:.2} (design §15(b) window \
         [{:.1}, {:.1}]); ×4 step ⇒ {end_to_end:.2} (window [{:.2}, {:.2}])",
        analytic.tensor[2][2][2],
        analytic.tensor[2][0][0],
        analytic.vector_z(),
        steps[1],
        fd_at_h[2][2][2],
        fd_at_h[2][0][0],
        deviation[0],
        deviation[0] / scale,
        deviation[1],
        deviation[1] / scale,
        deviation[2],
        deviation[2] / scale,
        RICHARDSON_WINDOW.start(),
        RICHARDSON_WINDOW.end(),
        RICHARDSON_WINDOW.start() * RICHARDSON_WINDOW.start(),
        RICHARDSON_WINDOW.end() * RICHARDSON_WINDOW.end(),
    );
    assert!(
        deviation[1] / scale <= 1.0e-3,
        "{label}: the two routes differ by {:.3e} relative — beyond the FD route's own \
         truncation",
        deviation[1] / scale
    );
    for (name, ratio) in [("2h → h", first), ("h → h/2", second)] {
        assert!(
            RICHARDSON_WINDOW.contains(&ratio),
            "{label}: the {name} step-halving ratio is {ratio:.3}, outside the design §15(b) \
             arbitration window [{:.1}, {:.1}] — the analytic/FD deviation is NOT the \
             difference route's own O(h²) truncation",
            RICHARDSON_WINDOW.start(),
            RICHARDSON_WINDOW.end()
        );
    }
    let (low, high) = (
        RICHARDSON_WINDOW.start() * RICHARDSON_WINDOW.start(),
        RICHARDSON_WINDOW.end() * RICHARDSON_WINDOW.end(),
    );
    assert!(
        (low..=high).contains(&end_to_end),
        "{label}: quadrupling the step changed the deviation by ×{end_to_end:.2}, outside \
         [{low:.2}, {high:.2}]; an O(h²) residual must move by ×16"
    );
    (analytic, deviation[1])
}

/// **The 2n+1/2n+2 assembly GATE (ii) + (iii).** OPEN SHELL: the fully-analytic UHF `2n+1`
/// assembly against the UHF field-difference route on two open-shell
/// fixtures, and KLEINMAN SYMMETRY as a hard assert.
///
/// The symmetry assert is not decoration: the assembly is written
/// NON-symmetrically (slot 0 is the contraction slot of `Σ_σ ⟨P^{a,σ}, g_σ⟩`
/// and every `Σ` is per slot, per spin), so all 27 components come from
/// genuinely different arithmetic and full index symmetry is a real check on
/// the per-spin term list.
#[test]
fn open_shell_beta_is_analytic_and_matches_the_field_difference() {
    let calc = calculator();
    for (label, molecule) in [("NH2", amino_radical()), ("CH3", methyl_radical())] {
        let options = tight_options();
        let (analytic, _truncation) =
            analytic_versus_field_difference(label, &calc, &molecule, &options);
        // The routed production entry point takes the analytic route too, and
        // bit-identically.
        let production = static_hyperpolarizability(&calc, &molecule, &options, DEFAULT_FIELD_STEP)
            .expect("production β");
        assert_eq!(production.route, BetaRoute::Analytic2np1, "{label}");
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    assert_eq!(
                        production.tensor[k][l][m].to_bits(),
                        analytic.tensor[k][l][m].to_bits(),
                        "{label}: the routed entry point is not bit-identical"
                    );
                }
            }
        }
        // GATE (iii): Kleinman symmetry, HARD.
        let asymmetry = analytic.permutation_asymmetry();
        eprintln!(
            "the 2n+1/2n+2 assembly open-shell Kleinman asymmetry {label}: {asymmetry:.3e} (relative)"
        );
        assert!(
            asymmetry < 1.0e-8,
            "{label}: the open-shell β tensor is not index symmetric ({asymmetry:.3e} \
             relative); the per-spin 2n+1 term list is wrong"
        );
    }
}

/// **The 2n+1/2n+2 assembly FINDING, gated.** On an ORBITALLY DEGENERATE open shell the
/// field-difference route is NOT a valid reference for `β`, and the analytic
/// route is the only one of the two that answers the question asked.
///
/// NO is `²Π`: the two `π*` levels are degenerate and the UHF solution picks
/// one, so `α_xx ≠ α_yy` at `F = 0` already. Displacing the field re-converges
/// the SCF, and at `F_z = +h` it lands on the OTHER member of the pair — the
/// `xx` and `yy` responses SWAP. A central difference across a solution BRANCH
/// SWITCH is a derivative of the switch, not of the energy surface, and it
/// produces `β_zxx ≈ −4.2e2` against the analytic `−3.2`, moving by ×17 rather
/// than ×4 when the step is halved.
///
/// The three things this test asserts are what make that diagnosis, rather
/// than a tolerance, the conclusion:
///
/// 1. the displaced SCFs really are different solutions (`α_xx` and `α_yy`
///    swap between `+h` and `−h`) — the cause, measured directly;
/// 2. along `z`, where no swap happens, the two routes agree to the difference
///    route's own `O(h²)` truncation with a step-halving ratio ≈ 4 — so the
///    analytic route is not simply wrong everywhere;
/// 3. the analytic tensor is exactly index symmetric (`~1e-16`), which is
///    reference-free and which the difference route's tensor is NOT.
#[test]
fn the_field_difference_route_is_not_a_reference_on_a_degenerate_open_shell() {
    let calc = calculator();
    let molecule = nitric_oxide();
    let options = tight_options();

    // (1) THE CAUSE: the displaced SCFs are different solution branches.
    let alpha_at = |field: [f64; 3]| {
        let mut shifted = options.clone();
        shifted.electric_field = Some(field);
        static_polarizability(&calc, &molecule, &shifted).expect("α")
    };
    let base = alpha_at([0.0; 3]);
    let plus = alpha_at([0.0, 0.0, DEFAULT_FIELD_STEP]);
    let minus = alpha_at([0.0, 0.0, -DEFAULT_FIELD_STEP]);
    eprintln!(
        "the 2n+1/2n+2 assembly NO ²Π branch switch: α_xx/α_yy at F_z = 0 {:+.6e}/{:+.6e}, at +h \
         {:+.6e}/{:+.6e}, at −h {:+.6e}/{:+.6e}",
        base.tensor[0][0],
        base.tensor[1][1],
        plus.tensor[0][0],
        plus.tensor[1][1],
        minus.tensor[0][0],
        minus.tensor[1][1]
    );
    let split = (base.tensor[0][0] - base.tensor[1][1]).abs();
    assert!(
        split > 1.0,
        "NO: the π* pair is not split at F = 0 ({split:.3e}); this fixture no longer \
         demonstrates the branch switch"
    );
    // At +h the LARGER transverse response has moved from x to y; at −h it has
    // not. That is the switch, stated as an ordering flip.
    assert!(
        (plus.tensor[0][0] < plus.tensor[1][1]) != (minus.tensor[0][0] < minus.tensor[1][1]),
        "NO: the transverse ordering did not flip between ±h; the branch switch this test \
         documents is gone"
    );

    // (2) Along z the two routes agree to O(h²) truncation, ratio ≈ 4.
    let analytic = analytic_hyperpolarizability(&calc, &molecule, &options).expect("analytic β");
    assert_eq!(analytic.route, BetaRoute::Analytic2np1);
    let mut zzz_deviation = [0.0f64; 2];
    for (index, step) in [DEFAULT_FIELD_STEP, 0.5 * DEFAULT_FIELD_STEP]
        .into_iter()
        .enumerate()
    {
        let fd =
            field_difference_hyperpolarizability(&calc, &molecule, &options, step).expect("FD β");
        zzz_deviation[index] = (analytic.tensor[2][2][2] - fd.tensor[2][2][2]).abs();
        if index == 0 {
            eprintln!(
                "the 2n+1/2n+2 assembly NO: analytic β_zzz {:+.9e} vs FD {:+.9e} (rel {:.3e}); analytic β_zxx \
                 {:+.9e} vs FD {:+.9e} — the transverse component is the branch switch, not β",
                analytic.tensor[2][2][2],
                fd.tensor[2][2][2],
                zzz_deviation[0] / analytic.tensor[2][2][2].abs(),
                analytic.tensor[2][0][0],
                fd.tensor[2][0][0]
            );
        }
    }
    let ratio = zzz_deviation[0] / zzz_deviation[1].max(f64::MIN_POSITIVE);
    eprintln!(
        "the 2n+1/2n+2 assembly NO β_zzz step-halving ratio {ratio:.2} (design §15(b) window [{:.1}, {:.1}])",
        RICHARDSON_WINDOW.start(),
        RICHARDSON_WINDOW.end()
    );
    assert!(
        zzz_deviation[0] / analytic.tensor[2][2][2].abs() < 1.0e-3,
        "NO: even along z the routes disagree by {:.3e} relative",
        zzz_deviation[0] / analytic.tensor[2][2][2].abs()
    );
    assert!(
        RICHARDSON_WINDOW.contains(&ratio),
        "NO: the β_zzz step-halving ratio {ratio:.3} is outside the design §15(b) arbitration \
         window — even the non-degenerate axis has stopped being O(h²) truncation"
    );

    // (3) Reference-free: the analytic tensor is index symmetric, the FD one
    //     is not — which is the whole argument in one number.
    let fd = field_difference_hyperpolarizability(&calc, &molecule, &options, DEFAULT_FIELD_STEP)
        .expect("FD β");
    eprintln!(
        "the 2n+1/2n+2 assembly NO Kleinman asymmetry: analytic {:.3e}, field-difference {:.3e}",
        analytic.permutation_asymmetry(),
        fd.permutation_asymmetry()
    );
    assert!(
        analytic.permutation_asymmetry() < 1.0e-8,
        "the analytic open-shell tensor must stay index symmetric"
    );
    assert!(
        fd.permutation_asymmetry() > 1.0e-2,
        "the difference route's tensor is expected to break index symmetry here; if it no \
         longer does, this fixture stopped demonstrating the branch switch"
    );
}

/// **The 2n+1/2n+2 assembly GATE.** IMPLICIT SOLVATION, both models.
///
/// `G_solv = ½qᵀKq + const` with a GEOMETRY-only `K`, so `∂³E/∂q³` has no
/// solvation channel and the third-order kernel is untouched; the only thing
/// solvation must do is sit in the CPHF kernel of the three first-order
/// solves, which `cpscf_analytic_kernel_apply` does through
/// `SolvationState::charge_potential` (one arm, both models). This gate is
/// what shows both halves of that statement at once: if the kernel arm were
/// missing the analytic tensor would disagree with the re-converged FD route
/// by far more than truncation, and if `∂³E/∂q³` needed a solvation channel
/// the same thing would happen.
///
/// A NON-VACUITY assert first: solvation must actually MOVE `β`, otherwise
/// the agreement would be a statement about the gas phase.
#[test]
fn solvated_beta_is_analytic_for_alpb_and_cpcm() {
    let calc = calculator();
    let molecule = water();
    let gas =
        analytic_hyperpolarizability(&calc, &molecule, &tight_options()).expect("gas-phase β");
    for (label, request) in [
        (
            "ALPB/water",
            SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("ALPB water"),
        ),
        (
            "CPCM-X/water",
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("CPCM water"),
        ),
    ] {
        let mut options = tight_options();
        options.solvation = Some(request);
        let (analytic, truncation) =
            analytic_versus_field_difference(label, &calc, &molecule, &options);
        let mut shift = 0.0f64;
        for k in 0..3 {
            for l in 0..3 {
                for m in 0..3 {
                    shift = shift.max((analytic.tensor[k][l][m] - gas.tensor[k][l][m]).abs());
                }
            }
        }
        eprintln!(
            "the 2n+1/2n+2 assembly solvation {label}: max|β_solv − β_gas| = {shift:.3e} (rel {:.3e} of \
             |β|max), i.e. {:.0}× the difference route's own truncation ({truncation:.3e})",
            shift / analytic.max_abs(),
            shift / truncation.max(f64::MIN_POSITIVE)
        );
        assert!(
            shift > 20.0 * truncation,
            "{label}: solvation moved β by {shift:.3e}, which is not comfortably above the \
             cross gate's own truncation {truncation:.3e} — the agreement above would not \
             distinguish a route that ignored solvation"
        );
    }
}

/// **The 2n+1/2n+2 assembly GATE.** A FINITE APPLIED FIELD.
///
/// The reference state is converged AT the field; the perturbation operator is
/// unchanged (`field_coupling_fock` is linear in `F` and independent of `P`,
/// so it does not move with the base field), the kernel is unchanged
/// (`dF/dP = 0` for the field channel) and the `(F,F,F)` frozen objects are
/// the same proven zeros. So `β` is simply the third derivative at that field.
///
/// The field is large enough that `β(F₀)` genuinely differs from `β(0)` —
/// asserted, so the gate cannot pass by being a zero-field calculation in
/// disguise.
#[test]
fn beta_at_a_finite_applied_field_is_analytic() {
    let calc = calculator();
    let molecule = water();
    let zero_field =
        analytic_hyperpolarizability(&calc, &molecule, &tight_options()).expect("β at F = 0");
    let mut options = tight_options();
    options.electric_field = Some([0.0, 0.0, 5.0e-3]);
    let (analytic, truncation) =
        analytic_versus_field_difference("F_z = 5e-3", &calc, &molecule, &options);
    let mut shift = 0.0f64;
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                shift = shift.max((analytic.tensor[k][l][m] - zero_field.tensor[k][l][m]).abs());
            }
        }
    }
    eprintln!(
        "the 2n+1/2n+2 assembly finite field: max|β(F₀) − β(0)| = {shift:.3e} (rel {:.3e}), i.e. {:.0}× the \
         cross gate's own truncation ({truncation:.3e}); β(0)_zzz {:+.9e} → β(F₀)_zzz {:+.9e}",
        shift / analytic.max_abs(),
        shift / truncation.max(f64::MIN_POSITIVE),
        zero_field.tensor[2][2][2],
        analytic.tensor[2][2][2]
    );
    assert!(
        shift > 20.0 * truncation,
        "the applied field moved β by {shift:.3e}, not comfortably above the cross gate's \
         own truncation {truncation:.3e}"
    );
}

/// **The 2n+1/2n+2 assembly GATE.** NN PARAMETER SHIFTS (`--nn`), with `Δp ≠ 0`.
///
/// # `∂Δp/∂F ≡ 0`, structurally
///
/// `NnModel::forward` reads exactly two things off the molecule: the atomic
/// NUMBERS (the element embedding) and the atomic POSITIONS (the neighbour
/// graph and its radial/spherical basis). It never sees the charge, the
/// multiplicity, the density or the field, and `install_shifts` runs once per
/// GEOMETRY. So `Δp = Δp(Z, R)` and the field derivative of the shifts is
/// identically zero — there is no `∂Δp/∂F` chain to add, and the analytic
/// route needs nothing beyond reading the SHIFTED parameters, which it does
/// because they are baked into the converged state and the SCC potential that
/// `restricted_g_matrix` and the CPHF kernel both read.
///
/// The shifts here are installed DIRECTLY rather than predicted, so the gate
/// does not depend on a trained checkpoint: `hubbard_derivs` is the
/// third-order hardness derivative `Γ`, i.e. exactly the parameter the
/// third-order kernel `∂³E/∂q³` is built from — the one class where a stale
/// read would show up in `β` and nowhere else.
#[test]
fn beta_under_nn_parameter_shifts_is_analytic() {
    let calc = calculator();
    let molecule = water();
    let baseline =
        analytic_hyperpolarizability(&calc, &molecule, &tight_options()).expect("baseline β");

    let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
    // `hubbard_derivs` is Γ, the third-order hardness derivative — the one
    // class a stale read would show up in β and nowhere else. `h0_selfenergy`
    // and `shell_hubbard` are added so the shifted state is far enough from
    // baseline that the "Δp moved β" assert below is not competing with the
    // difference route's own truncation.
    shifts
        .set("hubbard_derivs", vec![3.0, -3.0, 2.5])
        .expect("hubbard_derivs raw outputs");
    shifts
        .set("hubbard", vec![3.0, -2.5, 3.0])
        .expect("hubbard raw outputs");
    shifts
        .set(
            "h0_selfenergy",
            vec![
                3.0, -3.0, 2.5, 0.0, -3.0, 3.0, 2.0, 0.0, 3.0, -2.5, -3.0, 0.0,
            ],
        )
        .expect("h0_selfenergy raw outputs");
    shifts
        .set(
            "shell_hubbard",
            vec![
                3.0, -3.0, 2.0, 0.0, 3.0, -2.5, 3.0, 0.0, -3.0, 2.5, 2.0, 0.0,
            ],
        )
        .expect("shell_hubbard raw outputs");
    assert!(shifts.max_abs() > 0.0, "Δp must be nonzero");

    let mut options = tight_options();
    options.nn_shifts = Some(std::sync::Arc::new(shifts));
    let (analytic, truncation) =
        analytic_versus_field_difference("--nn (Δp ≠ 0)", &calc, &molecule, &options);
    let mut shift = 0.0f64;
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                shift = shift.max((analytic.tensor[k][l][m] - baseline.tensor[k][l][m]).abs());
            }
        }
    }
    eprintln!(
        "the 2n+1/2n+2 assembly --nn: max|β(Δp) − β(0)| = {shift:.3e} (rel {:.3e}), i.e. {:.0}× the cross \
         gate's own truncation ({truncation:.3e}); β(0)_zzz {:+.9e} → β(Δp)_zzz {:+.9e}",
        shift / analytic.max_abs(),
        shift / truncation.max(f64::MIN_POSITIVE),
        baseline.tensor[2][2][2],
        analytic.tensor[2][2][2]
    );
    // THE DISCRIMINATOR. An analytic route that read BASELINE parameters while
    // the difference route re-converged with the SHIFTED ones would land
    // `shift` away from it — many times the truncation — and that deviation
    // would be step-INDEPENDENT, so the ratio-≈4 assert inside the helper
    // would fail too. Both only pass because the shifted parameters reach the
    // third-order kernel and the CPHF kernel as well as the SCF.
    assert!(
        shift > 20.0 * truncation,
        "the NN shifts moved β by only {shift:.3e}, not comfortably above the cross gate's \
         own truncation {truncation:.3e} — the gate could not tell a stale parameter read \
         from agreement"
    );
}

/// The REFUSAL SET after the 2n+1/2n+2 assembly is ONE row: a periodic cell.
///
/// Everything analytic production β refused — open shell, a finite applied field, `--nn`
/// shifts, implicit solvation, and every combination of them — is admitted by
/// [`analytic_beta_applies`] and takes the analytic route.
#[test]
fn the_analytic_refusal_set_is_the_periodic_cell_alone() {
    let mut open_shell_solvated_at_field = tight_options();
    open_shell_solvated_at_field.electric_field = Some([0.0, 0.0, 2.0e-3]);
    open_shell_solvated_at_field.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("water"));
    let mut shifts = NnParameterShifts::zeros(2, 4);
    shifts.set("hubbard_derivs", vec![0.3, -0.2]).expect("Δp");
    open_shell_solvated_at_field.nn_shifts = Some(std::sync::Arc::new(shifts));
    analytic_beta_applies(&nitric_oxide(), &open_shell_solvated_at_field)
        .expect("open shell + solvation + finite field + --nn must all be admitted");

    let crystal = water().with_cell(
        Lattice::new([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).expect("cell"),
    );
    let error = analytic_beta_applies(&crystal, &tight_options())
        .expect_err("a periodic cell stays refused");
    let message = error.to_string();
    eprintln!("the 2n+1/2n+2 assembly β refusal set: {message}");
    assert!(
        message.contains("the periodic electric-field response"),
        "the refusal must name its stage: {message}"
    );
    assert!(message.contains("d/dk"), "{message}");
}

/// The whole open-shell path also runs end to end through the ROUTED entry
/// point on a solvated radical in a finite field with `--nn` shifts — every
/// newly admitted configuration AT ONCE, which is the combination no single
/// gate above covers.
#[test]
fn the_newly_admitted_configurations_compose() {
    let calc = calculator();
    let molecule = amino_radical();
    let mut options = tight_options();
    options.electric_field = Some([0.0, 0.0, 2.0e-3]);
    options.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("water"));
    let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
    shifts
        .set("hubbard_derivs", vec![0.5, -0.3, 0.4])
        .expect("Δp");
    options.nn_shifts = Some(std::sync::Arc::new(shifts));
    let beta = static_hyperpolarizability(&calc, &molecule, &options, DEFAULT_FIELD_STEP)
        .expect("open shell + solvation + field + --nn");
    assert_eq!(beta.route, BetaRoute::Analytic2np1);
    assert_eq!(beta.provenance, Provenance::Analytic);
    let asymmetry = beta.permutation_asymmetry();
    eprintln!(
        "the 2n+1/2n+2 assembly composed configuration: |β|max = {:.6e}, β_z = {:+.6e}, Kleinman asymmetry \
         {asymmetry:.3e}",
        beta.max_abs(),
        beta.vector_z()
    );
    assert!(beta.max_abs() > 1.0e-2, "vacuous");
    assert!(asymmetry < 1.0e-8, "Kleinman asymmetry {asymmetry:.3e}");
}

/// FULL INDEX SYMMETRY — reference-free, and not automatic for either route.
#[test]
fn the_hyperpolarizability_is_fully_index_symmetric() {
    let calc = calculator();
    let beta = static_hyperpolarizability(&calc, &water(), &tight_options(), DEFAULT_FIELD_STEP)
        .expect("beta");

    let scale = beta.max_abs();
    assert!(
        scale > 1.0,
        "beta is vacuously small (max |beta| = {scale:.3e} a.u.); nothing is being tested"
    );
    let asymmetry = beta.permutation_asymmetry();
    eprintln!(
        "BETA route {:?}, max |beta| = {scale:.4e} a.u., permutation asymmetry = \
         {asymmetry:.3e} (relative), beta_z = {:.4e}",
        beta.route,
        beta.vector_z()
    );
    // Route-aware: the symmetric 2n+1 assembly is exact up to the CG
    // tolerance (design §2.2 default 1e-10), so the loose 5e-3 the
    // finite-difference route needed would be vacuous for it.
    let bound = match beta.route {
        BetaRoute::Analytic2np1
        | BetaRoute::AnalyticThermalEquilibrium
        | BetaRoute::AnalyticPostScfTaylor => 1.0e-8,
        BetaRoute::FieldDifference => 5.0e-3,
    };
    assert!(
        asymmetry < bound,
        "beta permutation asymmetry {asymmetry:.3e} exceeds {bound:.1e} for route {:?} \
         (relative to max |beta| = {scale:.3e})",
        beta.route
    );
}

/// `β_zzz` against a five-point THIRD DIFFERENCE OF THE ENERGY in the field.
///
/// Independent of the polarizability route entirely: the CPHF could be wrong in
/// a way that is smooth in the field and the symmetry check would not notice.
#[test]
fn beta_zzz_matches_a_third_energy_difference_in_the_field() {
    let calc = calculator();
    let molecule = water();
    let options = tight_options();
    let beta =
        static_hyperpolarizability(&calc, &molecule, &options, DEFAULT_FIELD_STEP).expect("beta");

    let energy_at = |field_z: f64| -> f64 {
        let mut shifted = options.clone();
        shifted.electric_field = Some([0.0, 0.0, field_z]);
        calc.calculate_with_generated_scf(&molecule, shifted)
            .expect("energy")
            .energy
            .total()
    };

    // Larger than the beta step: a third difference of the energy has a much
    // worse conditioning, and at 2e-3 the cancellation would swamp the signal.
    let h = 0.01;
    let third = (-0.5 * energy_at(-2.0 * h) + energy_at(-h) - energy_at(h)
        + 0.5 * energy_at(2.0 * h))
        / (h * h * h);
    let reference = -third;
    let relative = (beta.tensor[2][2][2] - reference).abs() / reference.abs().max(1.0);
    eprintln!(
        "BETA_ZZZ alpha-FD {:.6e} vs energy-FD {reference:.6e} a.u. (relative {relative:.3e})",
        beta.tensor[2][2][2]
    );
    assert!(
        reference.abs() > 1.0,
        "the energy third difference is vacuously small ({reference:.3e})"
    );
    assert!(
        relative < 5.0e-2,
        "beta_zzz vs a third energy difference: relative deviation {relative:.3e}"
    );
}

/// A CENTROSYMMETRIC molecule has `β = 0` exactly, by symmetry.
///
/// Any non-zero component is spurious — a leaked even-order term, an asymmetric
/// stencil, or an SCF that did not converge to the symmetric solution. The
/// bound is read against the polar molecule's `|β|`, so it says "smaller than
/// the signal by three orders", not "small in absolute terms".
#[test]
fn a_centrosymmetric_molecule_has_no_hyperpolarizability() {
    let calc = calculator();
    // Linear, centrosymmetric CO2-like geometry: O=C=O along z.
    let carbon_dioxide = Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 2.196],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -2.196],
            },
        ],
        0,
    )
    .expect("CO2");

    let beta =
        static_hyperpolarizability(&calc, &carbon_dioxide, &tight_options(), DEFAULT_FIELD_STEP)
            .expect("beta");
    let polar = static_hyperpolarizability(&calc, &water(), &tight_options(), DEFAULT_FIELD_STEP)
        .expect("water beta");

    eprintln!(
        "BETA centrosymmetric max |beta| = {:.4e} a.u. (polar reference {:.4e})",
        beta.max_abs(),
        polar.max_abs()
    );
    assert!(
        beta.max_abs() < 1.0e-3 * polar.max_abs(),
        "a centrosymmetric molecule must have beta = 0: got max |beta| = {:.3e} against a \
         polar-molecule scale of {:.3e}",
        beta.max_abs(),
        polar.max_abs()
    );
}

/// A periodic cell must be refused with a TYPED DEFERRAL naming periodic third-order response
///.
///
/// It used to be an `InvalidInput("… molecular-only …")`, on the doc's claim
/// that the field-difference route produced the observable instead. It does
/// not: that route differences `static_polarizability`, which is
/// molecular-only for the same reason, so `BetaRoute::FieldDifference` was
/// unreachable from every surface and `--beta-step` was inert. With no working
/// alternative anywhere in the crate, design §15(h2) makes this a
/// `NotImplemented` — and the same typed value must come out of BOTH the
/// entry point and the `analytic_beta_applies` predicate.
#[test]
fn a_periodic_cell_is_refused() {
    use gxtb_rs::GxtbError;
    let calc = calculator();
    let crystal = water().with_cell(
        Lattice::new([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]]).expect("cell"),
    );
    let error = static_hyperpolarizability(&calc, &crystal, &tight_options(), DEFAULT_FIELD_STEP)
        .expect_err("a periodic cell must be refused");
    eprintln!("H5 periodic beta refusal: {error}");
    let GxtbError::NotImplemented { feature, stage } = &error else {
        panic!("expected a typed deferral, got {error:?}");
    };
    assert!(feature.contains("periodic"), "feature is {feature}");
    assert!(
        stage.starts_with("periodic third-order response"),
        "stage is {stage}"
    );

    // The predicate must agree, value for value: a caller that asks it first
    // and the entry point that refuses must name the same stage.
    let predicate = gxtb_rs::response::analytic_beta_applies(&crystal, &tight_options())
        .expect_err("the predicate must refuse a cell too");
    let GxtbError::NotImplemented {
        feature: predicate_feature,
        stage: predicate_stage,
    } = &predicate
    else {
        panic!("expected a typed deferral from the predicate, got {predicate:?}");
    };
    assert_eq!(predicate_feature, feature);
    assert_eq!(predicate_stage, stage);

    assert!(
        static_hyperpolarizability(&calc, &water(), &tight_options(), 0.0).is_err(),
        "a zero field step must be refused"
    );
}
