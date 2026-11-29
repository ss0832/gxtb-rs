// This file is part of gxtb-rs.
// This harness includes the production optimizer and exercises only the
// subset its audit needs; the rest of the module is intentionally unused.
#![allow(dead_code)]

pub use gxtb_rs::{error, molecule, periodic};
#[path="../src/optimizer.rs"]
mod optimizer;
// SPDX-License-Identifier: GPL-3.0-or-later


use gxtb_rs::calculator::periodic_optimizer::PeriodicScfEvaluator;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
use std::cell::RefCell;

fn main() -> gxtb_rs::error::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args
        .get(1)
        .map_or(Ok(2), |s| s.parse())
        .expect("positive grid");
    assert!(n > 0);
    let cell_mode = args.get(2).is_some_and(|s| s == "cell");
    let h = 4.027 * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
    let reference = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 9,
                position: [h; 3],
            },
        ],
        0,
    )?
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?);
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let mut scf = GeneratedScfOptions::default();
    scf.kpoint_grid = Some([n; 3]);
    scf.scf.energy_tolerance = 1.0e-12;
    scf.scf.density_tolerance = 1.0e-10;
    let engine = RefCell::new(PeriodicScfEvaluator::new(&calculator, &scf));
    let evaluate = |m: &Molecule, stress: bool| -> gxtb_rs::error::Result<_> {
        let torus = supercell(m, [n; 3])?;
        let (energy, all_gradients, tensor) = engine.borrow_mut().evaluate(&torus, stress)?;
        let cells = (n * n * n) as f64;
        let mut gradient = vec![[0.0; 3]; m.len()];
        for (i, g) in all_gradients.iter().enumerate() {
            for a in 0..3 {
                gradient[i % m.len()][a] += g[a] / cells;
            }
        }
        Ok((energy / cells, gradient, tensor))
    };
    let (e0, _, _) = evaluate(&reference, false)?;
    engine.borrow_mut().accept_latest();
    // Independent cold guesses at +/- displacement isolate curvature from
    // optimizer history. All translated copies move together.
    let mut cold = PeriodicScfEvaluator::new(&calculator, &scf);
    cold.set_warm_start(false);
    let delta = 0.01;
    let mut energies = [0.0; 2];
    let mut derivatives = [0.0; 2];
    for (i, sign) in [-1.0, 1.0].iter().enumerate() {
        let mut atoms = reference.atoms().to_vec();
        atoms[0].position[0] += sign * delta;
        let trial = Molecule::new(atoms, 0)?.with_cell(reference.cell().unwrap().clone());
        let (e, g, _) = cold.evaluate(&supercell(&trial, [n; 3])?, false)?;
        energies[i] = e / (n * n * n) as f64;
        derivatives[i] = g.iter().step_by(2).map(|g| g[0]).sum::<f64>() / (n * n * n) as f64;
    }
    println!(
        "grid={n} E_reference={e0:.14} curvature_energy={:.9e} curvature_gradient={:.9e} Eh/bohr^2",
        (energies[0] + energies[1] - 2.0 * e0) / (delta * delta),
        (derivatives[1] - derivatives[0]) / (2.0 * delta)
    );
    let scale = 1.01;
    let rows = reference
        .cell()
        .unwrap()
        .vectors()
        .map(|r| r.map(|x| x * scale));
    let mut atoms = reference.atoms().to_vec();
    for atom in &mut atoms {
        atom.position = atom.position.map(|x| x * scale);
    }
    atoms[0].position[0] += 0.02 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let perturbed = Molecule::new(atoms, 0)?.with_cell(Lattice::new(rows)?);
    let mut controls = optimizer::PeriodicOptimizationOptions::default();
    controls.lbfgs.max_iterations = 60;
    controls.lbfgs.max_line_search = 32;
    controls.lbfgs.max_step_norm = Some(if cell_mode { 0.2 } else { 1.0 });
    let observer = |step: &optimizer::LbfgsIteration, _m: &Molecule, _g: &[[f64; 3]]| {
        engine.borrow_mut().accept_latest();
        println!(
            "iteration={} E={:.14} SCF_cycles={}",
            step.iteration,
            step.energy,
            engine.borrow().last_scf_cycles
        );
        Ok(())
    };
    let result = if cell_mode {
        optimizer::optimize_periodic_variable_cell_with_observer(
            &perturbed,
            &controls,
            |m| evaluate(m, true),
            observer,
        )?
    } else {
        optimizer::optimize_periodic_fixed_cell_with_observer(
            &perturbed,
            &controls,
            |m| {
                let (e, g, _) = evaluate(m, false)?;
                Ok((e, g))
            },
            observer,
        )?
    };
    println!(
        "result grid={n} mode={} converged={} iterations={} E={:.14} max_force={:.9e} max_stress={:.9e}",
        if cell_mode { "cell" } else { "fixed" },
        result.converged,
        result.iterations,
        result.energy,
        result.max_force,
        result.max_stress
    );
    let rows = result.molecule.cell().unwrap().vectors();
    let b = gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    println!(
        "{}\nLattice=\"{}\" Properties=species:S:1:pos:R:3",
        result.molecule.len(),
        rows.iter()
            .flatten()
            .map(|x| format!("{:.12}", x / b))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for atom in result.molecule.atoms() {
        println!(
            "{} {:.12} {:.12} {:.12}",
            if atom.atomic_number == 3 { "Li" } else { "F" },
            atom.position[0] / b,
            atom.position[1] / b,
            atom.position[2] / b
        );
    }
    Ok(())
}

