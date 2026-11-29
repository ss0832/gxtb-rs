// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent local derivative audit around the reported ALPB fixture.
use gxtb_rs::{Atom, Molecule, GxtbCalculator, GeneratedScfOptions, ParameterStore};
use gxtb_rs::anharmonic::{AnharmonicOptions,cubic_force_constants,harmonic_reference};
use gxtb_rs::solvation::SolvationRequest;

#[test]
fn alpb_local_cubic_agrees_with_force_and_energy_step_sweeps() {
    let calculator=GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule=Molecule::new(vec![Atom{atomic_number:8,position:[0.0,0.0,-0.143225]},
        Atom{atomic_number:1,position:[0.0,1.489554,1.136548]},
        Atom{atomic_number:1,position:[0.0,-1.489554,1.136548]}],0).unwrap();
    let mut options=GeneratedScfOptions::default();
    options.scf.energy_tolerance=1.0e-13;
    options.scf.density_tolerance=1.0e-11;
    options.scf.residual_tolerance=1.0e-11;
    options.solvation=Some(SolvationRequest::from_solvent_name("data/parameters","water").unwrap());
    let field=cubic_force_constants(&calculator,&molecule,&options,&AnharmonicOptions{include_quartic:false,..Default::default()}).unwrap();
    let reference=harmonic_reference(&calculator,&molecule,&options,100.0).unwrap();
    let mode=1;
    let direction:Vec<[f64;3]>=(0..molecule.atoms().len()).map(|a|std::array::from_fn(|axis|
        reference.modes[mode][3*a+axis]*reference.inverse_sqrt_mass[3*a+axis])).collect();
    let evaluate=|amount:f64| {
        let mut atoms=molecule.atoms().to_vec();
        for (atom,pattern) in atoms.iter_mut().zip(&direction) {for axis in 0..3 {atom.position[axis]+=amount*pattern[axis];}}
        let moved=Molecule::new(atoms,0).unwrap();
        let result=calculator.calculate_with_generated_scf(&moved,options.clone()).unwrap();
        let gradient:f64=result.gradient.iter().zip(&direction).map(|(g,v)|(0..3).map(|axis|g[axis]*v[axis]).sum::<f64>()).sum();
        (result.energy.total(),gradient)
    };
    let target=field.cubic[mode][mode][mode];
    let (_,g0)=evaluate(0.0);
    let mut fine_force_error=f64::INFINITY;
    let mut fine_energy_error=f64::INFINITY;
    for h in [0.08,0.04,0.02,0.01,0.005,0.0025] {
        let (em,gm)=evaluate(-h);let (ep,gp)=evaluate(h);
        let (emm,_)=evaluate(-2.0*h);let (epp,_)=evaluate(2.0*h);
        let force=(gp-2.0*g0+gm)/(h*h);
        let energy=(-0.5*emm+em-ep+0.5*epp)/(h*h*h);
        fine_force_error=(force-target).abs()/target.abs();
        fine_energy_error=(energy-target).abs()/target.abs();
        eprintln!("ALPB local mode={mode} h={h:e} analytic={target:e} force={force:e} energy={energy:e} relative={fine_force_error:e}/{fine_energy_error:e}");
    }
    assert!(fine_force_error<1.0e-3,"local force derivative error {fine_force_error:e}");
    assert!(fine_energy_error<1.0e-3,"local energy derivative error {fine_energy_error:e}");
}
