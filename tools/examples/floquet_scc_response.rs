// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Generate water's nonlinear SCC Floquet audit for both complex-density conventions.
#[path = "floquet_model/nonlinear_response.rs"]
mod nonlinear_response;

use gxtb_rs::floquet::{
    FloquetOptions,
    scc::{DensityKernel, SccOptions, periodic_scc},
};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
use nonlinear_response::DensityExpansion;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mol = Molecule::from_xyz_file(root.join("data/water.xyz"), CoordinateUnit::Angstrom)?;
    let calc = GxtbCalculator::new(ParameterStore::from_path(root.join("data/parameters"))?);
    let mut scf = GeneratedScfOptions::default();
    scf.scf.electronic_kt = Some(0.);
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let state = calc.generate_scf_state(&mol, scf.clone())?;
    let rays = [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 1., 0.],
        [1., -1., 0.],
        [1., 0., 1.],
        [1., 0., -1.],
        [0., 1., 1.],
        [0., 1., -1.],
        [1., 2., 3.],
        [-2., 1., 3.],
        [3., -2., 1.],
        [1., 1., 1.],
    ];
    println!("kernel,ray,px,py,pz,field,order,axis,normalized,oracle,residual,charge_error");
    for kernel in [DensityKernel::FullComplex, DensityKernel::RealSymmetric] {
        let oracle = DensityExpansion::new(
            &calc,
            &mol,
            &scf,
            &state,
            kernel == DensityKernel::FullComplex,
            0.003,
        )?;
        for (ray, vector) in rays.iter().enumerate() {
            let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
            let p = vector.map(|v| v / norm);
            let exact = oracle.moments(0.12, p)?;
            for field in [0.016_f64, 0.008, 0.004, 0.002] {
                let opts = SccOptions {
                    kernel,
                    drive: FloquetOptions {
                        omega: 0.12,
                        field,
                        polarization: p,
                        cutoff: 5,
                        harmonic_order: 3,
                        phase: 0.,
                        ramp_steps: 2,
                    },
                    samples: 25,
                    max_iterations: 120,
                    tolerance: 2e-12,
                    mixing: 0.5,
                    rt_steps: 0,
                };
                let r = periodic_scc(&calc, &mol, &scf, &state, &opts)?;
                for k in 1..=3 {
                    for j in 0..3 {
                        println!(
                            "{},{ray},{},{},{},{field},{k},{j},{:.16e},{:.16e},{:.12e},{:.12e}",
                            kernel.name(),
                            p[0],
                            p[1],
                            p[2],
                            r.harmonics_real[k][j] / field.powi(k as i32),
                            exact[k - 1][j],
                            r.equation_residual,
                            r.max_charge_error
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
