// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Tight finite-temperature ROKS stationarity on a reported failing fixture.
use gxtb_rs::{Atom,Molecule,GxtbCalculator,GeneratedScfOptions,ParameterStore};
use gxtb_rs::integrals::{restricted_open_shell_gradient,RoksDriver};

#[test]
fn fractional_twisted_ethylene_reaches_the_requested_gradient_tolerance() {
    let calc=GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let a=gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let atoms=[(6,[0.0,0.0,0.0]),(6,[0.0,0.0,1.4*a]),
        (1,[0.92*a,0.0,-0.56*a]),(1,[-0.92*a,0.0,-0.56*a]),
        (1,[0.0,0.92*a,1.96*a]),(1,[0.0,-0.92*a,1.96*a])];
    let molecule=Molecule::with_charge_and_multiplicity(atoms.iter().map(|&(atomic_number,position)|Atom{atomic_number,position}).collect(),0,3).unwrap();
    let mut options=GeneratedScfOptions::default();options.scf.energy_tolerance=1.0e-12;
    options.scf.density_tolerance=1.0e-10;options.scf.electronic_kt=Some(0.02);
    let (state,gradient)=restricted_open_shell_gradient(&calc,&molecule,&options,1.0e-10,RoksDriver::Both).unwrap();
    assert!(state.converged && state.gradient_max<=1.0e-10);
    assert!(state.entropy_term<0.0);
    eprintln!("fractional triplet ethylene: cycles={} orbital gradient={:e} energy={:e}",state.cycles,state.gradient_max,gradient.energy_total);
    for (atom,axis) in [(0,2),(2,0)] {
        let mut energies=Vec::new();
        for step in [-0.01,-0.005,-0.0025,0.0025,0.005,0.01] {
        let mut displaced=molecule.atoms().to_vec();displaced[atom].position[axis]+=step;
        let moved=Molecule::with_charge_and_multiplicity(displaced,0,3).unwrap();
        let (state,moved_gradient) = restricted_open_shell_gradient(&calc,&moved,&options,1.0e-10,RoksDriver::Both)
            .unwrap_or_else(|error| {
                let (_,reference)=gxtb_rs::integrals::restricted_open_shell_reference(&calc,&moved,&options,1.0e-10,RoksDriver::Both).unwrap();
                eprintln!("late history: {:?}; occupation change={:e}",reference.history.iter().rev().take(8).collect::<Vec<_>>(),reference.occupation_change);
                let c=&reference.coefficients;
                let fa=c.transpose().mul(&reference.alpha_fock).unwrap().mul(c).unwrap();
                let fb=c.transpose().mul(&reference.beta_fock).unwrap().mul(c).unwrap();
                let mut pairs=Vec::new();
                for p in 0..c.ncols(){for q in p+1..c.ncols(){
                    let da=reference.alpha_occupations[q]-reference.alpha_occupations[p];
                    let db=reference.beta_occupations[q]-reference.beta_occupations[p];
                    let g=2.0*(fa[(p,q)]*da+fb[(p,q)]*db);
                    pairs.push((g.abs(),p,q,da,db,fa[(p,q)],fb[(p,q)]));
                }}
                pairs.sort_by(|a,b|b.0.total_cmp(&a.0));
                eprintln!("largest rotations: {:?}",&pairs[..pairs.len().min(5)]);
                panic!("atom {atom} axis {axis} step {step}: {error}");
            });
        assert!(state.converged && state.gradient_max<=1.0e-10);
        energies.push(moved_gradient.energy_total);
        eprintln!("fractional displaced ethylene: atom={atom} axis={axis} step={step}, cycles={} gradient={:e}",state.cycles,state.gradient_max);
        }
        let coarse=(energies[5]-energies[0])/0.02;
        let fine=(energies[4]-energies[1])/0.01;
        let finer=(energies[3]-energies[2])/0.005;
        let richardson=(4.0*fine-coarse)/3.0;
        let ratio=(coarse-fine)/(fine-finer);
        let analytic=gradient.gradient[atom][axis];
        eprintln!("fractional ROKS free-energy derivative: atom={atom} axis={axis} analytic={analytic:e} Richardson={richardson:e} ratio={ratio}");
        assert!((analytic-richardson).abs()<=1.0e-6*analytic.abs().max(1.0e-2));
        assert!((3.5..=4.5).contains(&ratio));
    }
}
