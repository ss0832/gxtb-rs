// This file is part of gxtb-rs.
//! The electronic `g`-tensor (the g-tensor) on the public surface.
//!
//! 1. A closed shell is refused by name (there is no spin to define `g`
//!    on), as is an unrestricted singlet.
//! 2. NH `³Σ⁻` along `z`: the parallel shift `Δg_zz` is a structural zero
//!    (`L_z` cannot excite a `Σ` state at first order — MEASURED, not
//!    imposed), the two perpendicular shifts agree, the off-diagonals vanish,
//!    and the whole tensor is EXACTLY linear in `ζ`.
//! 3. COVARIANCE under a rigid rotation (`Δg' = R Δg Rᵀ`) and INVARIANCE
//!    under a translation (GIAO on the `B` leg, on-site `L` on the `λ` leg).
//!
//! The oracle — the finite-`B` derivative of `⟨H_SO⟩` on the London UHF
//! state against the analytic contraction — lives inside
//! `spin::g_tensor` (it reads crate-internal objects).

use std::collections::BTreeMap;

use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::magnetic::MagneticModel;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::spin::{GTensor, ZetaModel, g_tensor};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn table(entries: &[(usize, f64)]) -> ZetaModel {
    let mut values = BTreeMap::new();
    for &(z, zeta) in entries {
        for l in 1..=3usize {
            values.insert((z, l), zeta);
        }
    }
    ZetaModel::Supplied {
        values,
        provenance: "the g-tensor gate: a hand-entered worked example, not a fitted table"
            .to_string(),
    }
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options
}

#[test]
fn a_higher_spin_degeneracy_names_the_required_multistate_hamiltonian() {
    let mut state = nh_triplet([0.0; 3], [0.0, 0.0, 1.0]);
    let occupied = state
        .electronic_state
        .alpha_electron_count
        .expect("alpha count");
    let uhf = state.unrestricted_scf.as_mut().expect("UHF");
    uhf.orbital_energies_alpha[occupied] = uhf.orbital_energies_alpha[occupied - 1];
    let error = g_tensor(
        &state,
        &options(),
        &table(&[(7, 0.001)]),
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect_err("a spin-1/2 projection is not a higher-spin Hamiltonian");
    assert!(
        error.to_string().contains("multistate spin Hamiltonian"),
        "{error}"
    );
}

#[test]
fn five_pi_radicals_have_finite_degenerate_tensors_and_rotation_invariant_principals() {
    let calc = calculator();
    for (label, z1, z2, distance) in [
        ("OH", 8, 1, 1.83),
        ("NO", 7, 8, 2.175),
        ("SH", 16, 1, 2.54),
        ("ClO", 17, 8, 2.96),
        ("BrO", 35, 8, 3.25),
    ] {
        let run = |axis: [f64; 3]| {
            let molecule = Molecule::with_charge_and_multiplicity(
                vec![
                    Atom {
                        atomic_number: z1,
                        position: [0.0; 3],
                    },
                    Atom {
                        atomic_number: z2,
                        position: axis.map(|x| x * distance),
                    },
                ],
                0,
                2,
            )
            .expect("doublet");
            let state = calc.generate_scf_state(&molecule, options()).expect("SCF");
            g_tensor(
                &state,
                &options(),
                &table(&[(z1 as usize, 0.001), (z2 as usize, 0.001)]),
                MagneticModel::LondonPhasePlusTmag,
                &ResponseSolverConfig::default(),
            )
            .expect(label)
        };
        let original = run([0.0, 0.0, 1.0]);
        let rotated = run([1.0, 0.0, 0.0]);
        println!(
            "[degenerate five-species] {label}: method={} principal={:?} gap={:?}",
            original.method, original.principal, original.manifold_gap
        );
        assert_eq!(original.method, "degenerate-active-space-kramers");
        for i in 0..3 {
            assert!(original.principal[i].is_finite() && original.principal[i] < 20.0);
            assert!(
                (original.principal[i] - rotated.principal[i]).abs() < 2.0e-5,
                "{label}: {:?} vs {:?}",
                original.principal,
                rotated.principal
            );
        }
    }
}

/// NH `³Σ⁻`: nitrogen at `origin`, hydrogen `1.95` bohr along `axis`.
fn nh_triplet(origin: [f64; 3], axis: [f64; 3]) -> GeneratedScfState {
    let atoms = vec![
        Atom {
            atomic_number: 7,
            position: origin,
        },
        Atom {
            atomic_number: 1,
            position: [
                origin[0] + 1.95 * axis[0],
                origin[1] + 1.95 * axis[1],
                origin[2] + 1.95 * axis[2],
            ],
        },
    ];
    let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 3).expect("NH triplet");
    calculator()
        .generate_scf_state(&molecule, options())
        .expect("UHF")
}

fn tensor_of(state: &GeneratedScfState, zeta: f64) -> GTensor {
    g_tensor(
        state,
        &options(),
        &table(&[(7, zeta), (1, 0.0)]),
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect("the g-tensor")
}

fn print(label: &str, t: &GTensor) {
    println!(
        "[the g-tensor {label}] S = {}, Delta g iso {:+.6e}, principal {:?}, asymmetry {:.3e}, converged {}",
        t.spin, t.delta_g_isotropic, t.principal, t.asymmetry, t.converged
    );
    for row in &t.delta_g {
        println!(
            "[the g-tensor {label}]   {:+.9e} {:+.9e} {:+.9e}",
            row[0], row[1], row[2]
        );
    }
}

/// GATE 1: no spin, no `g`.
#[test]
fn a_closed_shell_is_refused_by_name() {
    let water = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.221_664_87],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.430_913_9, -0.886_659_5],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.430_913_9, -0.886_659_5],
            },
        ],
        0,
    )
    .expect("water");
    let state = calculator()
        .generate_scf_state(&water, options())
        .expect("RHF");
    let error = g_tensor(
        &state,
        &options(),
        &table(&[(8, 1.0e-3), (1, 0.0)]),
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect_err("a closed shell has no spin");
    assert!(error.to_string().contains("SPIN-POLARIZED"), "{error}");
}

/// GATE 2: the `³Σ⁻` structure of the shift, and exact linearity in `ζ`.
#[test]
fn the_sigma_triplet_has_no_parallel_shift_and_degenerate_perpendicular_ones() {
    let state = nh_triplet([0.0; 3], [0.0, 0.0, 1.0]);
    let t = tensor_of(&state, 2.0e-3);
    print("NH z", &t);
    assert!(t.converged);
    assert_eq!(t.spin, 1.0);
    let perpendicular = t.delta_g[0][0];
    assert!(
        perpendicular.abs() > 1.0e-6,
        "vacuous: no perpendicular shift ({perpendicular:+.3e})"
    );
    assert!(
        (t.delta_g[1][1] - perpendicular).abs() <= 1.0e-10 * perpendicular.abs(),
        "the two perpendicular shifts differ: {:+.9e} vs {perpendicular:+.9e}",
        t.delta_g[1][1]
    );
    assert!(
        t.delta_g[2][2].abs() <= 1.0e-8 * perpendicular.abs(),
        "the parallel shift of a Sigma state is not a structural zero: {:+.3e}",
        t.delta_g[2][2]
    );
    for (l, k) in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)] {
        assert!(
            t.delta_g[l][k].abs() <= 1.0e-8 * perpendicular.abs(),
            "Delta g[{l}][{k}] = {:+.3e} is not a zero",
            t.delta_g[l][k]
        );
    }
    assert!((t.g[0][0] - t.delta_g[0][0] - t.g[2][2]).abs() <= 1.0e-12);
    assert!(
        (t.principal[0] - t.g[2][2]).abs() <= 1.0e-10
            || (t.principal[2] - t.g[2][2]).abs() <= 1.0e-10
    );
    // Exact linearity in zeta: the analytic tensor is one contraction.
    let doubled = tensor_of(&state, 4.0e-3);
    for l in 0..3 {
        for k in 0..3 {
            assert!(
                (doubled.delta_g[l][k] - 2.0 * t.delta_g[l][k]).abs()
                    <= 1.0e-12 * perpendicular.abs(),
                "Delta g is not linear in zeta at [{l}][{k}]"
            );
        }
    }
}

/// GATE 3: covariance under a rotation, invariance under a translation.
#[test]
fn the_g_shift_is_covariant_under_rotation_and_invariant_under_translation() {
    let upright = tensor_of(&nh_triplet([0.0; 3], [0.0, 0.0, 1.0]), 2.0e-3);
    let along_x = tensor_of(&nh_triplet([0.0; 3], [1.0, 0.0, 0.0]), 2.0e-3);
    let shifted = tensor_of(&nh_triplet([3.0, -2.0, 1.0], [0.0, 0.0, 1.0]), 2.0e-3);
    print("NH z", &upright);
    print("NH x", &along_x);
    print("NH z shifted", &shifted);
    let scale = upright.delta_g[0][0].abs();
    assert!(scale > 1.0e-6);
    // z → x is the rotation R = (x → z, y → y, z → −x)... any proper rotation
    // taking e_z to e_x; the tensor is axial so the choice does not matter.
    let r = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    let mut worst = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            let mut expected = 0.0;
            for c in 0..3 {
                for e in 0..3 {
                    expected += r[a][c] * upright.delta_g[c][e] * r[b][e];
                }
            }
            worst = worst.max((along_x.delta_g[a][b] - expected).abs());
        }
    }
    println!(
        "[the g-tensor covariance] worst |Delta g_x - R Delta g_z R^T| = {worst:.3e} (scale {scale:.3e})"
    );
    assert!(worst <= 1.0e-8 * scale, "not covariant: {worst:.3e}");
    assert!(
        along_x.delta_g[0][0].abs() <= 1.0e-8 * scale,
        "the parallel shift moved off zero"
    );
    let mut worst = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            worst = worst.max((shifted.delta_g[a][b] - upright.delta_g[a][b]).abs());
        }
    }
    println!("[the g-tensor translation] worst |Delta g_shifted - Delta g| = {worst:.3e}");
    assert!(
        worst <= 1.0e-8 * scale,
        "not translation invariant: {worst:.3e}"
    );
}
