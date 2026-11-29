// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! COST PROBE (not a gate) for batch 4: what ONE Voigt column of the
//! electrostriction tensor and ONE piezoelectric tensor cost, before any
//! full tensor or any second-order strain stencil is committed to.
//!
//! The electron-phonon batch taught the lesson this probe exists for: the
//! per-`q` work there turned out to be 0.05 % of the run while the build was
//! everything, which inverted the prediction. Both objects here are strain
//! probes over re-converged SCF states, so the arithmetic is
//! `cost = (probes) × (one SCF + one response)` — but the coefficient is what
//! decides whether a second-order stencil (`∂e/∂ε`) is affordable at all, and
//! a coefficient is measured, not guessed.
//!
//! What is derived from the numbers, and recorded in design §12 (the heavy-gate backlog):
//!
//! * `M` costs `1 + 6·(probed columns)` `ε∞` solves (three step sizes, two
//!   signs), so the full tensor is `37`.
//! * `∂e/∂ε` over ONE Voigt pair `(I, J)` costs FOUR piezoelectric tensors
//!   (the four corners of a mixed second difference) or TWO plus a shared
//!   centre for an equal pair — and each of those is itself `2·(columns)`
//!   Berry evaluations.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::dfpt::electrostriction::{ElectrostrictionOptions, electrostriction};
use gxtb_rs::elastic::piezo::{PiezoOptions, piezoelectric_tensor};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// The polar LiH chain both routes already gate on: periodic along `x` with
/// `a = 8 bohr` and 16 bohr of vacuum, two atoms.
fn lithium_hydride_chain() -> Molecule {
    let a = 8.0_f64;
    let vacuum = 16.0_f64;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// ONE Voigt column of `M`, timed, and the full-tensor cost derived from it.
#[test]
#[ignore = "cost probe; run explicitly"]
fn one_electrostriction_column_costs_this_much() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    for columns in [
        [true, false, false, false, false, false],
        [true, true, false, false, false, false],
    ] {
        let probed = columns.iter().filter(|flag| **flag).count();
        let options = ElectrostrictionOptions {
            replication: [3, 1, 1],
            strain_step: 2.0e-2,
            columns,
            ..ElectrostrictionOptions::default()
        };
        let start = std::time::Instant::now();
        match electrostriction(&calculator, &molecule, &scf(), &options) {
            Ok(tensor) => {
                let elapsed = start.elapsed().as_secs_f64();
                let solves = 1 + 6 * probed;
                eprintln!(
                    "electrostriction [{probed} column(s)]: {elapsed:.2} s for {solves} eps_inf \
                     solves ({:.2} s each); max |M| {:.6e}, converged {}, provenance {:?}",
                    elapsed / solves as f64,
                    tensor.max_abs,
                    tensor.converged,
                    tensor.provenance
                );
            }
            Err(error) => eprintln!(
                "electrostriction [{probed} column(s)]: REFUSED after {:.2} s: {error}",
                start.elapsed().as_secs_f64()
            ),
        }
    }
}

/// WHICH SIDE the `∂e/∂v` Richardson rejection belongs to.
///
/// The first run of `tests/piezo_higher.rs` rejected every arbitrated
/// component with a NEGATIVE ratio (−0.45, −16.5, −17.3, −117.6). A negative
/// ratio is not a kink and not a bad step: it is successive central
/// differences that do not fall monotonically, i.e. NOISE in the quantity
/// being differenced. The quantity here is the piezoelectric tensor, which is
/// itself a central difference of Berry phases with its own `inner_step`, so
/// there are two candidate sides — the OUTER step (too small for the `h²`
/// signal to clear the noise) and the INNER one (its own noise divided by
/// `2·inner`). This probe separates them by sweeping both, printing the raw
/// `D_h, D_{h/2}, D_{h/4}` of one component so the reader can see the
/// wobble rather than take the classification on trust.
#[test]
#[ignore = "diagnostic probe; run explicitly"]
fn which_side_the_piezo_strain_rejection_belongs_to() {
    use gxtb_rs::elastic::piezo_higher::{PiezoHigherOptions, piezo_strain_derivative};

    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    for inner_step in [1.0e-3_f64, 4.0e-3, 1.0e-2] {
        for outer_step in [8.0e-3_f64, 1.6e-2, 3.2e-2, 6.4e-2] {
            let options = PiezoHigherOptions {
                replication: [3, 1, 1],
                inner_step,
                outer_step,
                columns: [true, false, false, false, false, false],
                directions: [true, false, false, false, false, false],
                ..PiezoHigherOptions::default()
            };
            let start = std::time::Instant::now();
            match piezo_strain_derivative(&calculator, &molecule, &scf(), &options, None) {
                Ok(report) => {
                    let entry = report.differences[0][0][0];
                    let (census_a, census_c, census_u) = report.status_census();
                    match entry {
                        Some(record) => eprintln!(
                            "inner {inner_step:.1e} outer {outer_step:.1e} ({:.1} s): D_h \
                             {:.9e}  D_h/2 {:.9e}  D_h/4 {:.9e}  ratio {:?}  status {:?}  \
                             value {:.9e}  [census {census_a}/{census_c}/{census_u}]",
                            start.elapsed().as_secs_f64(),
                            record.d_h,
                            record.d_h2,
                            record.d_h4,
                            record.ratio.map(|r| format!("{r:+.4}")),
                            record.status,
                            record.value
                        ),
                        None => eprintln!(
                            "inner {inner_step:.1e} outer {outer_step:.1e}: component not probed"
                        ),
                    }
                }
                Err(error) => {
                    eprintln!("inner {inner_step:.1e} outer {outer_step:.1e}: REFUSED: {error}")
                }
            }
        }
    }
}

/// Is the `∂e/∂v` noise floor an SCF-convergence artefact, or structural?
///
/// The step sweep localized the Richardson rejection to a floor of about
/// `5e-8` in `e/bohr²` that the outer difference divides by `2h`. If that
/// floor is the SCF's own convergence window, tightening the thresholds
/// moves it; if it is structural (the composed affine strain, the branch
/// tracking, the AES leg), tightening does nothing. This probe decides by
/// measurement instead of by argument, on the component whose ratio is worst.
#[test]
#[ignore = "diagnostic probe; run explicitly"]
fn whether_the_piezo_strain_noise_floor_is_the_scf() {
    use gxtb_rs::elastic::piezo_higher::{PiezoHigherOptions, piezo_strain_derivative};

    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    for (energy, density, residual) in [
        (1.0e-11_f64, 1.0e-9_f64, 1.0e-9_f64),
        (1.0e-13, 1.0e-11, 1.0e-11),
        (1.0e-14, 1.0e-12, 1.0e-12),
    ] {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = energy;
        options.scf.density_tolerance = density;
        options.scf.residual_tolerance = residual;
        let higher = PiezoHigherOptions {
            replication: [3, 1, 1],
            inner_step: 1.0e-3,
            outer_step: 6.4e-2,
            columns: [true, true, false, false, false, false],
            directions: [true, false, false, false, false, false],
            ..PiezoHigherOptions::default()
        };
        let start = std::time::Instant::now();
        match piezo_strain_derivative(&calculator, &molecule, &options, &higher, None) {
            Ok(report) => {
                for column in [0usize, 1] {
                    match report.differences[0][column][0] {
                        Some(record) => eprintln!(
                            "scf (E {energy:.0e}, P {density:.0e}) col {column} ({:.1} s): D_h \
                             {:.9e}  D_h/2 {:.9e}  D_h/4 {:.9e}  spread {:.3e}  ratio {:?}  \
                             {:?}",
                            start.elapsed().as_secs_f64(),
                            record.d_h,
                            record.d_h2,
                            record.d_h4,
                            record.spread,
                            record.ratio.map(|r| format!("{r:+.4}")),
                            record.status
                        ),
                        None => eprintln!("scf (E {energy:.0e}) col {column}: not probed"),
                    }
                }
            }
            Err(error) => eprintln!("scf (E {energy:.0e}): REFUSED: {error}"),
        }
    }
}

/// A polar cell with NO VACUUM: does the `∂e/∂v` floor follow the vacuum?
///
/// On the LiH chain the only component that reached its `h²` regime was the
/// one whose INNER strain runs along the PERIODIC axis (`e_x,xx`, ratio
/// `+3.77`); the columns whose inner strain stretches the 16 bohr of VACUUM
/// (`e_x,yy`, `e_x,zz`) carried a `c/h`-shaped contamination — a
/// contamination that grows as the step shrinks, which is a DISCONTINUITY at
/// the origin and not noise, and which tightening the SCF by 1000x does not
/// touch. The natural suspect is the discrete real-space image list, which
/// changes membership as a cell is deformed and does so most readily where a
/// lattice vector is long. This fixture removes the vacuum to test that.
fn polar_tetragonal() -> Molecule {
    let a = 6.0_f64;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.6, 1.6, 0.0],
            },
        ],
        0,
    )
    .expect("polar LiH")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"))
}

#[test]
#[ignore = "diagnostic probe; run explicitly"]
fn whether_the_piezo_strain_floor_follows_the_vacuum() {
    use gxtb_rs::elastic::piezo_higher::{PiezoHigherOptions, piezo_strain_derivative};

    let calculator = calculator();
    let molecule = polar_tetragonal();
    let start = std::time::Instant::now();
    match piezoelectric_tensor(
        &calculator,
        &molecule,
        &scf(),
        &PiezoOptions {
            replication: [3, 3, 1],
            strain_step: 1.0e-3,
            columns: [true, true, true, false, false, false],
            ..PiezoOptions::default()
        },
    ) {
        Ok(tensor) => eprintln!(
            "polar tetragonal: ONE piezo tensor at [3,3,1] took {:.2} s; max |e| {:.6e}, \
             determined {:?}, route_deviation {:.3e}",
            start.elapsed().as_secs_f64(),
            tensor.max_abs_clamped(),
            tensor.determined,
            tensor.route_deviation
        ),
        Err(error) => {
            eprintln!("polar tetragonal: piezo REFUSED: {error}");
            return;
        }
    }
    for outer_step in [3.2e-2_f64, 6.4e-2] {
        let higher = PiezoHigherOptions {
            replication: [3, 3, 1],
            inner_step: 1.0e-3,
            outer_step,
            columns: [true, true, false, false, false, false],
            directions: [true, true, false, false, false, false],
            ..PiezoHigherOptions::default()
        };
        let start = std::time::Instant::now();
        match piezo_strain_derivative(&calculator, &molecule, &scf(), &higher, None) {
            Ok(report) => {
                let (a, c, u) = report.status_census();
                eprintln!(
                    "polar tetragonal outer {outer_step:.1e} ({:.1} s): census {a}/{c}/{u}, \
                     max |d e/d v| {:.6e}, Maxwell {:.3e}, two-assembly {:.3e}",
                    start.elapsed().as_secs_f64(),
                    report.max_abs,
                    report.maxwell_residual,
                    report.route_deviation
                );
                for alpha in 0..2 {
                    for column in 0..2 {
                        for direction in 0..2 {
                            if let Some(record) = report.differences[alpha][column][direction] {
                                eprintln!(
                                    "  d e[{alpha}][{column}]/d v[{direction}]: D_h {:.9e} \
                                     D_h/2 {:.9e} D_h/4 {:.9e} ratio {:?} {:?}",
                                    record.d_h,
                                    record.d_h2,
                                    record.d_h4,
                                    record.ratio.map(|r| format!("{r:+.4}")),
                                    record.status
                                );
                            }
                        }
                    }
                }
            }
            Err(error) => eprintln!("polar tetragonal outer {outer_step:.1e}: REFUSED: {error}"),
        }
    }
}

/// ONE piezoelectric tensor, clamped and relaxed, timed — the unit cost of
/// every corner of a `∂e/∂ε` stencil.
#[test]
#[ignore = "cost probe; run explicitly"]
fn one_piezoelectric_tensor_costs_this_much() {
    let calculator = calculator();
    let molecule = lithium_hydride_chain();
    for relax_ions in [false, true] {
        let options = PiezoOptions {
            replication: [3, 1, 1],
            strain_step: 1.0e-3,
            columns: [true, true, true, false, false, false],
            relax_ions,
            ..PiezoOptions::default()
        };
        let start = std::time::Instant::now();
        match piezoelectric_tensor(&calculator, &molecule, &scf(), &options) {
            Ok(tensor) => {
                let elapsed = start.elapsed().as_secs_f64();
                eprintln!(
                    "piezo [relax_ions {relax_ions}]: {elapsed:.2} s; max |e_clamped| {:.6e}, \
                     route_deviation {:.3e}, converged {}",
                    tensor
                        .clamped
                        .iter()
                        .flatten()
                        .fold(0.0f64, |worst, value| worst.max(value.abs())),
                    tensor.route_deviation,
                    tensor.converged
                );
            }
            Err(error) => eprintln!(
                "piezo [relax_ions {relax_ions}]: REFUSED after {:.2} s: {error}",
                start.elapsed().as_secs_f64()
            ),
        }
    }
}
