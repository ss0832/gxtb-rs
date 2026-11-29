// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Machine-readable values from the same report entry point as --anharm.
use gxtb_rs::{Molecule,ParameterStore,GxtbCalculator,GeneratedScfOptions};
use gxtb_rs::anharmonic::{AnharmonicOptions,anharmonic_report};
fn main()->gxtb_rs::Result<()> {
    let input=std::env::args().nth(1).expect("XYZ path");
    let molecule=Molecule::from_xyz_file(input,gxtb_rs::molecule::CoordinateUnit::Angstrom)?;
    let calc=GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let report=anharmonic_report(&calc,&molecule,&GeneratedScfOptions::default(),&AnharmonicOptions::default())?;
    let cubic:Vec<f64>=report.force_field.cubic.iter().flatten().flatten().copied().collect();
    let quartic:Vec<f64>=report.force_field.quartic.as_ref().unwrap().iter().flatten().copied().collect();
    println!("RESULT {{\"harmonic_cm\":{:?},\"cubic\":{:?},\"quartic\":{:?},\"fundamental_cm\":{:?},\"zero_point_cm\":{:.17e}}}",
        report.vpt2.harmonic_cm,cubic,quartic,report.vpt2.fundamental_cm,report.vpt2.zero_point_cm);
    Ok(())
}
