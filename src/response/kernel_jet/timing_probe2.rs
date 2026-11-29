// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! TEMPORARY timing probe of the periodic engine and functional (removed
//! before hand-off).

use super::*;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use crate::response::strain_frozen::FrozenContext;
use std::time::Instant;

#[test]
#[ignore = "timing probe"]
fn periodic_functional_timing_probe() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let h = 5.6 * 1.889_726_124_626_1 / 2.0;
    let cell = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.55, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
    for aes in [false, true] {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.include_aes = aes;
        let generated = calculator
            .generate_scf_state(&cell, options.clone())
            .expect("SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let nao = density.nrows();
        let mut x = Matrix::zeros(nao, nao);
        for i in 0..nao {
            x[(i, i)] = 1.0;
        }
        let engine = FrozenKernelJet::new(&calculator, &cell, &options, &generated, &density);
        let unit = |dof: usize| {
            let mut p = vec![[0.0; 3]; 2];
            p[dof / 3][dof % 3] = 1.0;
            p
        };
        let t = Instant::now();
        let _ = engine
            .fock_p_directions(&unit(0), &unit(3), &x)
            .expect("pair");
        eprintln!(
            "TIMING aes={aes} fock_p_directions (first, with context) {:.2} s",
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let _ = engine
            .fock_p_directions(&unit(1), &unit(4), &x)
            .expect("pair");
        eprintln!(
            "TIMING aes={aes} fock_p_directions {:.2} s",
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let _ = engine
            .frozen_triple(&unit(0), &unit(3), &unit(4))
            .expect("triple");
        eprintln!(
            "TIMING aes={aes} frozen_triple {:.2} s",
            t.elapsed().as_secs_f64()
        );
        let context =
            FrozenContext::gather(&calculator, &cell, &options, &generated, &density).expect("ctx");
        let cart = |dof: usize| Direction::Cartesian(unit(dof));
        let t = Instant::now();
        let g3 = context
            .seed()
            .seed_route_a::<3, 3, 20>(
                &JetDirections::new(vec![cart(0), cart(3), Direction::Field([0.0; 3])], 3)
                    .expect("d"),
            )
            .expect("seed");
        let d3 = context.density_jet::<3, 3, 20>(&[(2, &x)]).expect("dens");
        let _ = context.on_seed_with_density(&g3, &d3).expect("f3");
        eprintln!(
            "TIMING aes={aes} functional Jet<3,3,20> {:.2} s",
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let g4 = context
            .seed()
            .seed_route_a::<4, 4, 70>(
                &JetDirections::new(
                    vec![cart(0), cart(3), cart(4), Direction::Field([0.0; 3])],
                    4,
                )
                .expect("d"),
            )
            .expect("seed");
        let d4 = context.density_jet::<4, 4, 70>(&[(3, &x)]).expect("dens");
        let _ = context.on_seed_with_density(&g4, &d4).expect("f4");
        eprintln!(
            "TIMING aes={aes} functional Jet<4,4,70> {:.2} s",
            t.elapsed().as_secs_f64()
        );
        if !aes {
            let t = Instant::now();
            let g5 = context
                .seed()
                .seed_route_a::<5, 4, 126>(
                    &JetDirections::new(
                        vec![
                            cart(0),
                            cart(3),
                            Direction::Field([0.0; 3]),
                            Direction::Field([0.0; 3]),
                            Direction::Field([0.0; 3]),
                        ],
                        4,
                    )
                    .expect("d"),
                )
                .expect("seed");
            let d5 = context
                .density_jet::<5, 4, 126>(&[(2, &x), (3, &x), (4, &x)])
                .expect("dens");
            let _ = context.on_seed_with_density(&g5, &d5).expect("f5");
            eprintln!(
                "TIMING aes={aes} functional Jet<5,4,126> {:.2} s",
                t.elapsed().as_secs_f64()
            );
        }
    }
}
