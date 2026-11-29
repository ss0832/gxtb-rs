// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! TEMPORARY timing probe of the periodic engine (removed before hand-off).

use super::*;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::periodic::Lattice;
use std::time::Instant;

#[test]
#[ignore = "timing probe"]
fn periodic_engine_timing_probe() {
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
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let t = Instant::now();
    let generated = calculator
        .generate_scf_state(&cell, options.clone())
        .expect("SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    eprintln!("TIMING scf {:.2} s", t.elapsed().as_secs_f64());
    let nao = density.nrows();
    let engine = FrozenKernelJet::new(&calculator, &cell, &options, &generated, &density);
    let t = Instant::now();
    let _ = engine.seed().expect("seed");
    eprintln!("TIMING context+seed {:.2} s", t.elapsed().as_secs_f64());
    let mut x = Matrix::zeros(nao, nao);
    for i in 0..nao {
        x[(i, i)] = 1.0;
    }
    let seed = engine.seed().expect("seed");
    let t = Instant::now();
    let dirs = JetDirections::new(
        vec![
            Direction::Cartesian(vec![[1.0, 0.0, 0.0], [0.0; 3]]),
            Direction::Cartesian(vec![[0.0; 3], [1.0, 0.0, 0.0]]),
            Direction::Cartesian(vec![[0.0; 3]; 2]),
        ],
        2,
    )
    .expect("dirs");
    let geometry = seed.seed::<3, 3, 20>(&dirs).expect("geometry");
    eprintln!("TIMING table seed {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let s_index = Pair::index_of(&[0, 0, 1]).expect("s");
    let e = Engine::<3, 3, 20>::build(
        &engine,
        geometry,
        &[true, true, false],
        &[(0, &density), (s_index, &x)],
        3,
    )
    .expect("build");
    eprintln!("TIMING engine build {:.2} s", t.elapsed().as_secs_f64());
    let potential = e.potential;
    let t = Instant::now();
    let eta = e.shell_hardness().expect("eta");
    let gamma = e
        .gamma2(potential.gamma2.as_ref().expect("g2"), &eta)
        .expect("gamma2");
    eprintln!("TIMING gamma2 {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.second_order(&gamma, 1.0);
    eprintln!("TIMING second order map {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    if let Some(tau) = potential.tau3.as_ref() {
        let _ = e.tau3(tau, &eta).expect("tau3");
    }
    eprintln!("TIMING tau3 {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.first_order_onsite(1.0);
    eprintln!("TIMING first onsite {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.d4_scf(1.0).expect("d4");
    eprintln!("TIMING d4 {:.2} s", t.elapsed().as_secs_f64());
    {
        use crate::formula::AesAtomicMultipoles;
        let aes_parameters = potential.aes_multipole_parameters.as_ref().expect("aes");
        let multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .clone()
            .expect("m");
        let scales: Vec<Jet<3, 3, 20>> = aes_parameters
            .dipole_kernel_scale
            .iter()
            .map(|&v| Jet::<3, 3, 20>::constant(v))
            .collect();
        let rows = e.geometry.lattice.as_ref().expect("rows");
        let cellb = e.geometry.cell.as_ref().expect("cell");
        let t = Instant::now();
        let _ = aes_atomic_multipole_energy_potential_periodic_jet(
            &e.positions,
            rows,
            cellb,
            &multipoles,
            &scales,
            false,
            ReciprocalPhase::General,
        )
        .expect("jet call");
        eprintln!(
            "TIMING one Jet<3,3,20> periodic AES call {:.3} s",
            t.elapsed().as_secs_f64()
        );
        let base: Vec<[f64; 3]> = e
            .positions
            .iter()
            .map(|r| [r[0].value(), r[1].value(), r[2].value()])
            .collect();
        let rows_f: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| rows[i][j].value()));
        let scales_f: Vec<f64> = aes_parameters.dipole_kernel_scale.clone();
        let t = Instant::now();
        let _ = aes_atomic_multipole_energy_potential_periodic_jet(
            &base,
            &rows_f,
            cellb,
            &multipoles,
            &scales_f,
            false,
            ReciprocalPhase::General,
        )
        .expect("f64 call");
        eprintln!(
            "TIMING one f64 periodic AES call {:.3} s",
            t.elapsed().as_secs_f64()
        );
        let _: Option<AesAtomicMultipoles> = None;
        let t = Instant::now();
        let builder = e
            .seed
            .builder::<3, 3, 20>(
                &e.geometry,
                MatrixKind::Moment {
                    power: AES_MOMENT_POWERS[0],
                    gauge: MomentGauge::AesPairLeft,
                },
            )
            .expect("builder");
        for l in 0..e.nshell {
            for r in l..e.nshell {
                let t_pair = Instant::now();
                let _ = builder
                    .aes_moment_pair_blocks(l, r, &AES_MOMENT_POWERS)
                    .expect("blocks");
                eprintln!(
                    "TIMING   pair ({l},{r}) l=({},{}) {:.3} s",
                    e.potential.shells[l].angular_momentum,
                    e.potential.shells[r].angular_momentum,
                    t_pair.elapsed().as_secs_f64()
                );
            }
        }
        eprintln!(
            "TIMING AES multi-power blocks serial {:.3} s",
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let builder = e
            .seed
            .builder::<3, 3, 20>(&e.geometry, MatrixKind::H0)
            .expect("h0");
        let alphas: Vec<[u8; 3]> = e
            .overlap_taylor
            .iter()
            .map(|(p, _)| Jet::<3, 3, 20>::MULTI_INDEX[*p])
            .collect();
        let _ = materialize(
            &builder,
            &MaterializeMask::<3>::exactly(alphas)
                .expect("mask")
                .allow_full(),
        )
        .expect("h0 set");
        eprintln!("TIMING H0 materialize {:.3} s", t.elapsed().as_secs_f64());
    }
    let t = Instant::now();
    let _ = e.aes(1.0).expect("aes");
    eprintln!("TIMING aes {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.exchange_over(&e.density_taylor).expect("exchange");
    eprintln!("TIMING exchange {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.operator_frozen().expect("operators");
    eprintln!("TIMING operators {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = e.evaluate().expect("evaluate");
    eprintln!("TIMING full evaluate {:.2} s", t.elapsed().as_secs_f64());
}
