// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Diagnostic bisect for the full-default-physics analytic-vs-FD periodic
//! stress gap on the compact sheared water cell (v0.4.0, see tests/elastic.rs
//! diagnostic). Runs analytic + 12-SCF FD stress under a series of
//! configs that toggle ONE default-on coupling each, printing the deviation
//! tensor so the missing strain leg can be attributed to a sector.
//!
//! Usage: cargo run --release --example stress_bisect -- [config ...]
//! Configs: full norep nofeedback nod4 noaes noacp noaniso noexch
//!          no1st no2nd no3rd no4th no2ref
//! (default when no args: full norep)

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    CalculationOptions, GeneratedScfOptions, GxtbCalculator, ParameterStore,
    periodic_analytic_stress, periodic_numerical_stress,
};

fn compact_water_cell() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.0, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"))
}

fn agcl_cell() -> Molecule {
    const ANGSTROM: f64 = 1.889_726_124_626_2;
    let h = 5.55 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 47,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.4, h + 0.25, h - 0.3],
            },
        ],
        0,
    )
    .expect("AgCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn run_config(full_name: &str) {
    // "agcl_<config>" runs <config> on the displaced-AgCl fixture; "<config>"
    // and "ohfull" keep their existing fixtures. "fd5_" prefix (after the
    // fixture prefix) switches the FD strain step to 5e-5 for truncation sweeps.
    let (agcl, rest) = match full_name.strip_prefix("agcl_") {
        Some(rest) => (true, rest),
        None => (false, full_name),
    };
    let (fd_step, name) = match rest.strip_prefix("fd5_") {
        Some(rest) => (5.0e-5, rest),
        None => (1.0e-4, rest),
    };
    let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
    let mut calc_options = CalculationOptions::default();
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    // Sector-subset configs mirror the periodic_stress.rs in-module gates but
    // PRINT the measured deviation (the gates' 2e-5 tolerance is above the
    // 1.39e-5 full-physics gap, so passing them excludes nothing).
    let band_only = |options: &mut GeneratedScfOptions, calc: &mut CalculationOptions| {
        calc.include_repulsion = false;
        options.include_first_order_charge = false;
        options.include_second_order_charge = false;
        options.include_second_order_reference = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_mfx_bocorr = false;
        options.include_ofx = false;
        options.include_d4 = false;
        options.include_acp = false;
        options.include_h0_anisotropy = false;
    };
    match name {
        "full" | "ohfull" => {}
        "norep" => calc_options.include_repulsion = false,
        "bandonly" => band_only(&mut options, &mut calc_options),
        "band_exch" => {
            band_only(&mut options, &mut calc_options);
            options.include_mfx = true;
            options.include_mfx_bocorr = true;
        }
        "band_exch_ofx" => {
            band_only(&mut options, &mut calc_options);
            options.include_mfx = true;
            options.include_mfx_bocorr = true;
            options.include_ofx = true;
        }
        "band_rep" => {
            band_only(&mut options, &mut calc_options);
            calc_options.include_repulsion = true;
        }
        "band_aes" => {
            band_only(&mut options, &mut calc_options);
            options.include_aes = true;
        }
        "band_acp" => {
            band_only(&mut options, &mut calc_options);
            options.include_acp = true;
        }
        "band_d4" => {
            band_only(&mut options, &mut calc_options);
            options.include_d4 = true;
        }
        "band_aniso" => {
            band_only(&mut options, &mut calc_options);
            options.include_h0_anisotropy = true;
        }
        "band_1st" => {
            band_only(&mut options, &mut calc_options);
            options.include_first_order_charge = true;
        }
        "band_2nd" => {
            band_only(&mut options, &mut calc_options);
            options.include_second_order_charge = true;
        }
        "band_2nd_ref" => {
            band_only(&mut options, &mut calc_options);
            options.include_second_order_charge = true;
            options.include_second_order_reference = true;
        }
        "band_3rd" => {
            band_only(&mut options, &mut calc_options);
            options.include_second_order_charge = true;
            options.include_third_order_charge = true;
        }
        "band_4th" => {
            band_only(&mut options, &mut calc_options);
            options.include_second_order_charge = true;
            options.include_fourth_order_charge = true;
        }
        "nofeedback" => options.include_repulsion_scc_feedback = false,
        "nod4" => options.include_d4 = false,
        "noaes" => options.include_aes = false,
        "noacp" => options.include_acp = false,
        "noaniso" => options.include_h0_anisotropy = false,
        "noexch" => {
            options.include_mfx = false;
            options.include_mfx_bocorr = false;
            options.include_ofx = false;
        }
        "no1st" => options.include_first_order_charge = false,
        "no2nd" => {
            options.include_second_order_charge = false;
            options.include_second_order_reference = false;
        }
        "no3rd" => options.include_third_order_charge = false,
        "no4th" => options.include_fourth_order_charge = false,
        "no2ref" => options.include_second_order_reference = false,
        other => {
            eprintln!("unknown config '{other}', skipping");
            return;
        }
    }
    let open_shell = name == "ohfull";
    let calculator = GxtbCalculator::with_options(parameters, calc_options);
    let molecule = if agcl {
        agcl_cell()
    } else if open_shell {
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ];
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.2, 7.1, 0.0], [-0.1, 0.15, 6.9]]).unwrap();
        Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(cell)
    } else {
        compact_water_cell()
    };

    let analytic =
        periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
    let fd = periodic_numerical_stress(&calculator, &molecule, &options, fd_step).expect("fd");

    let mut max_dev = 0.0_f64;
    let mut dev = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            dev[a][b] = fd[a][b] - analytic[a][b];
            max_dev = max_dev.max(dev[a][b].abs());
        }
    }
    println!("== config {full_name}: max |fd - analytic| = {max_dev:.4e} Eh/bohr^3");
    println!(
        "   analytic diag = [{:+.6e} {:+.6e} {:+.6e}]",
        analytic[0][0], analytic[1][1], analytic[2][2]
    );
    println!(
        "   fd       diag = [{:+.6e} {:+.6e} {:+.6e}]",
        fd[0][0], fd[1][1], fd[2][2]
    );
    for (a, row) in dev.iter().enumerate() {
        println!(
            "   dev[{a}] = [{:+.4e} {:+.4e} {:+.4e}]",
            row[0], row[1], row[2]
        );
    }
    // d (x) d fingerprint of the two O-H bonds (1.43, 0, +-1.11):
    // xx/zz = (1.43/1.11)^2 = 1.6597 with xz/xy/yz cancelling.
    if dev[2][2].abs() > 1e-12 {
        println!(
            "   dev xx/zz ratio = {:+.4} (d(x)d fingerprint would be 1.6597)",
            dev[0][0] / dev[2][2]
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let configs: Vec<&str> = if args.is_empty() {
        vec!["full", "norep"]
    } else {
        args.iter().map(|s| s.as_str()).collect()
    };
    for config in configs {
        run_config(config);
    }
}
