// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! COST PROBE and FEASIBILITY probe (not a gate) for analytic fourth-order elastic constants: what ONE
//! strain PAIR of the frozen-kernel Jet costs, and whether it produces the
//! three objects the `2n+2` engine needs at all.
//!
//! The fourth-order elastic constants were refused at analytic fourth-order elastic constants for a
//! stated reason: the quartic engine needs, per strain pair,
//! `F^{(ε_I ε_J)}_frozen`, `S^{(ε_I ε_J)}` and the density-differentiated
//! `F^{(ε_I)}_P[X]`, and the frozen-kernel Jet built exactly those three for
//! CARTESIAN patterns only. `fock_p_seeded_directions` now takes a
//! [`Direction`], so the question is no longer about the signature. This probe
//! answers the two that remain, by measurement rather than by reading:
//!
//! 1. Does a STRAIN pair actually fill `total_frozen`'s `[1,1]` slot,
//!    `overlap_ab` and `total`, with resolvable magnitudes?
//! 2. What does one pair cost? The third-order note prices a strain TRIPLE at
//!    903.7 s on this fixture, and a full `C⁽⁴⁾` is 1296 entries, so the
//!    per-pair number is what decides whether a gated SUBSET entry point is
//!    the deliverable (it is) and what the full tensor would cost (design §12
//!    The heavy-gate backlog).

use super::*;
use crate::elastic::voigt_strain_in;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use crate::response::strain_frame::StrainBasis;
use std::time::Instant;

/// The two-atom rock-salt cell every strain route in this crate is priced on.
fn nacl() -> Molecule {
    let h = 5.6 * 1.889_726_124_626_1 / 2.0;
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

fn magnitude(m: &Matrix) -> f64 {
    m.data().iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

#[test]
#[ignore = "cost/feasibility probe; run explicitly"]
fn one_strain_pair_of_the_frozen_kernel_jet() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let cell = nacl();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let started = Instant::now();
    let generated = calculator
        .generate_scf_state(&cell, options.clone())
        .expect("SCF");
    let setup_seconds = started.elapsed().as_secs_f64();
    let density = generated.electronic_state.density.clone().expect("density");
    let nao = density.nrows();
    // A symmetric density direction; the engine refuses a non-symmetric one.
    let mut x = Matrix::zeros(nao, nao);
    for i in 0..nao {
        x[(i, i)] = 1.0;
    }
    let engine = FrozenKernelJet::new(&calculator, &cell, &options, &generated, &density);

    // The CONV-VOIGT amplitude registry, so a shear here means what it means
    // everywhere else in the crate.
    let strain = |column: usize| -> Direction {
        Direction::Strain(voigt_strain_in(StrainBasis::Engineering, column, 1.0).expect("voigt"))
    };

    for (label, a, b) in [("xx,xx", 0usize, 0usize), ("xx,yy", 0, 1), ("xx,yz", 0, 3)] {
        let started = Instant::now();
        match engine.fock_p_seeded_directions(&strain(a), &strain(b), &x) {
            Ok(pair) => {
                let elapsed = started.elapsed().as_secs_f64();
                let frozen_11 = pair.total_frozen.as_ref().and_then(|slots| {
                    pair.multi_index
                        .iter()
                        .position(|m| *m == [1, 1])
                        .and_then(|index| slots.get(index))
                        .map(magnitude)
                });
                let overlap = pair.overlap_ab.as_ref().map(magnitude);
                let fock_p: Vec<String> = pair
                    .multi_index
                    .iter()
                    .zip(pair.total.iter())
                    .map(|(m, matrix)| format!("{m:?}={:.3e}", magnitude(matrix)))
                    .collect();
                eprintln!(
                    "analytic fourth-order elastic constants strain pair [{label}]: {elapsed:.2} s (SCF setup {setup_seconds:.2} s); \
                     F^(eps_I eps_J)_frozen [1,1] {:?}, S^(eps_I eps_J) {:?}, \
                     F^(eps)_P[X] slots {}",
                    frozen_11.map(|v| format!("{v:.6e}")),
                    overlap.map(|v| format!("{v:.6e}")),
                    fock_p.join(" ")
                );
                if let Some(reason) = &pair.frozen_refusal {
                    eprintln!(
                        "analytic fourth-order elastic constants strain pair [{label}]: frozen slot REFUSED: {reason}"
                    );
                }
            }
            Err(error) => eprintln!(
                "analytic fourth-order elastic constants strain pair [{label}]: REFUSED after {:.2} s: {error}",
                started.elapsed().as_secs_f64()
            ),
        }
    }
}
