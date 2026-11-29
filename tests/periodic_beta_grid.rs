// This file is part of gxtb-rs.
//! DIAGNOSTIC (`#[ignore]`d): the periodic `β` interchange residue (theory
//! (23.15), `PeriodicHyperpolarizability::interchange_residue`) as a function
//! of the BvK `k` grid, on the public surface.
//!
//! What it showed (distorted NaCl): the symmetric 2n+1 tensor
//! and the Hellmann–Feynman tensor agree on every DIAGONAL component
//! (`β_xxx` to 6e-6 on `[3,1,1]`, bit for bit on `[3,3,3]`) and differ on the
//! MIXED ones by exactly the residue — the imaginary part of the grid sum of
//! the total `k` derivatives of `Tr[U^{cᴴ}U^a]`, a quadrature residue of the
//! grid that the real-part diagnostic `covariant_imaginary` (1e-15 throughout)
//! cannot see. The identity itself is the always-on gate 4 of
//! `dfpt::field_beta`; this probe prints the residue beside the tensor on a
//! ladder of replications so the grid convergence of `β^cell` can be read.
//!
//! Prints one block per replication; asserts nothing beyond non-vacuity.

use gxtb_rs::dfpt::field_beta::{
    periodic_hyperpolarizability, periodic_hyperpolarizability_hellmann_feynman,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Rock salt with Cl off its inversion centre (the `field_beta` fixture).
fn distorted_nacl() -> Molecule {
    let h = 5.6 * 1.889_726_124_626_1 / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.55, h - 0.21, h + 0.13],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn max_abs(t: &[[[f64; 3]; 3]; 3]) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

#[test]
#[ignore = "diagnostic of the standing periodic-beta interchange defect over the k grid; \
            ~8 s per replication at [3,1,1], growing with the cell; run with --ignored"]
fn the_periodic_beta_route_gap_as_a_function_of_the_k_grid() {
    let primitive = distorted_nacl();
    let config = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..ResponseSolverConfig::default()
    };
    let replications: Vec<[usize; 3]> = std::env::var("GXTB_BETA_GRID")
        .ok()
        .map(|s| {
            s.split(';')
                .map(|r| {
                    let v: Vec<usize> =
                        r.split(',').map(|x| x.trim().parse().expect("n")).collect();
                    [v[0], v[1], v[2]]
                })
                .collect()
        })
        .unwrap_or_else(|| vec![[3, 1, 1], [2, 2, 2], [3, 3, 1], [3, 3, 3]]);
    for replication in replications {
        let calc = calculator();
        let supercell = build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        let mut generated = match calc.generate_scf_state(&supercell.molecule, options.clone()) {
            Ok(state) => state,
            Err(error) => {
                println!("[beta grid {replication:?}] SKIPPED: supercell SCF refused: {error}");
                continue;
            }
        };
        let started = std::time::Instant::now();
        let symmetric = periodic_hyperpolarizability(
            &mut generated,
            &supercell.molecule,
            replication,
            &options,
            &config,
            None,
        )
        .expect("symmetric route");
        let hf = periodic_hyperpolarizability_hellmann_feynman(
            &mut generated,
            &supercell.molecule,
            replication,
            &options,
            &config,
            None,
        )
        .expect("HF route");
        let scale = max_abs(&symmetric.tensor);
        let mut gap = 0.0f64;
        let mut cov_gap = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    gap = gap.max((symmetric.tensor[a][b][c] - hf.tensor[a][b][c]).abs());
                    cov_gap =
                        cov_gap.max((symmetric.covariant[a][b][c] - hf.covariant[a][b][c]).abs());
                }
            }
        }
        println!(
            "[beta grid {replication:?}] |beta| {scale:.6e}; symmetric vs HF {gap:.3e} ({:.3e} \
             rel); interchange residue (23.15) {:.3e} ({:.3e} rel); covariant legs: symmetric \
             {:.3e} HF {:.3e} (gap {cov_gap:.3e}); symmetric Kleinman {:.3e} ({:.3e} rel); HF \
             Kleinman {:.3e} ({:.3e} rel); Im residue: symmetric {:.3e} HF {:.3e}; beta_xxx \
             sym {:+.6e} HF {:+.6e}; {:.1} s",
            gap / scale,
            symmetric.interchange_residue,
            symmetric.interchange_residue / scale,
            max_abs(&symmetric.covariant),
            max_abs(&hf.covariant),
            symmetric.kleinman_asymmetry,
            symmetric.kleinman_asymmetry / scale,
            hf.kleinman_asymmetry,
            hf.kleinman_asymmetry / scale,
            symmetric.covariant_imaginary,
            hf.covariant_imaginary,
            symmetric.tensor[0][0][0],
            hf.tensor[0][0][0],
            started.elapsed().as_secs_f64()
        );
        // Split the gap by whether every index of the component lies in a
        // SAMPLED direction (replication > 1): in a direction with one k point
        // the grid sum of a total k derivative is the derivative itself, so
        // the interchange identity has nothing to stand on there.
        let sampled = |axis: usize| replication[axis] > 1;
        let (mut gap_sampled, mut gap_unsampled) = (0.0f64, 0.0f64);
        let axes = ["x", "y", "z"];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let d = (symmetric.tensor[a][b][c] - hf.tensor[a][b][c]).abs();
                    if sampled(a) && sampled(b) && sampled(c) {
                        gap_sampled = gap_sampled.max(d);
                    } else {
                        gap_unsampled = gap_unsampled.max(d);
                    }
                    println!(
                        "    beta_{}{}{}: sym {:+.6e} HF {:+.6e} diff {:+.3e} (cov sym {:+.3e} HF \
                         {:+.3e})",
                        axes[a],
                        axes[b],
                        axes[c],
                        symmetric.tensor[a][b][c],
                        hf.tensor[a][b][c],
                        symmetric.tensor[a][b][c] - hf.tensor[a][b][c],
                        symmetric.covariant[a][b][c],
                        hf.covariant[a][b][c]
                    );
                }
            }
        }
        println!(
            "[beta grid {replication:?}] gap over components with every index SAMPLED {:.3e} \
             ({:.3e} rel); with an UNSAMPLED index {:.3e} ({:.3e} rel)",
            gap_sampled,
            gap_sampled / scale,
            gap_unsampled,
            gap_unsampled / scale
        );
        assert!(scale > 1.0e-2, "vacuous: |beta| {scale:.3e}");
    }
}
