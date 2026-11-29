// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Actual ionic transport distinguishes roundoff from thermal activation.
use gxtb_rs::dfpt::{dk_sternheimer,boltzmann};
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::periodic::{Lattice,supercell};
use gxtb_rs::{Atom,GeneratedScfOptions,GxtbCalculator,Molecule,ParameterStore};

#[test]
fn five_ionic_crystals_do_not_assign_ratios_to_stationary_mesh_noise() {
    let calculator=GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name,z1,z2,a) in [("LiF",3,9,4.027),("NaF",11,9,4.635),("NaCl",11,17,5.64),("KF",19,9,5.347),("KCl",19,17,6.291)] {
        let h=a*gxtb_rs::molecule::BOHR_PER_ANGSTROM/2.0;
        let primitive=Molecule::new(vec![Atom{atomic_number:z1,position:[0.0;3]},Atom{atomic_number:z2,position:[h;3]}],0).unwrap()
            .with_cell(Lattice::new([[0.0,h,h],[h,0.0,h],[h,h,0.0]]).unwrap());
        let molecule=supercell(&primitive,[2;3]).unwrap();
        let mut options=GeneratedScfOptions::default();
        options.include_derivative_buffers=true;
        let state=calculator.generate_scf_state(&molecule,options).unwrap();
        assert!(state.scf.converged && state.scc_converged,"{name}: SCF");
        let ground=BlochGroundState::from_supercell_state(&state,&molecule,[2;3]).unwrap();
        let centres=gxtb_rs::dfpt::field::primitive_ao_positions(&state,&molecule,ground.nao_primitive).unwrap();
        let images=dk_sternheimer::BlochImages::of_unaliased_metric(&ground,&centres,&state,&molecule).unwrap();
        let channels=[boltzmann::TransportChannel{images:&images,degeneracy:ground.f_max(),electrons_per_cell:ground.electrons_per_cell as f64}];
        let mut request=boltzmann::TransportRequest{mesh:[2;3],temperature_kelvin:300.0,chemical_potential:None,doping_per_cell:0.0,degeneracy_tolerance:None};
        let result=boltzmann::boltzmann_transport(&channels,&request).unwrap();
        eprintln!("{name}: stationary sigma {:?}, arithmetic bound {:?}, resolved {}",result.sigma_over_tau,result.sigma_roundoff_bound,result.conducting_directions);
        assert_eq!(result.conducting_directions,0,"{name}: stationary mesh noise");
        assert!(result.seebeck.iter().flatten().all(|v|v.is_nan()));
        assert!(result.kappa_over_tau.iter().flatten().all(|v|v.is_nan()));
        assert_eq!(result.lorenz_average(),None);
        assert!(result.sigma_over_tau.iter().flatten().all(|v|v.is_finite()));
        // A refined mesh contains points with physical band dispersion.
        request.mesh=[5;3];
        request.temperature_kelvin=1000.0;
        let refined=boltzmann::boltzmann_transport(&channels,&request).unwrap();
        eprintln!("{name}: refined sigma {:?}, bound {:?}, resolved {}, Lorenz {:?}",refined.sigma_over_tau,refined.sigma_roundoff_bound,refined.conducting_directions,refined.lorenz_average());
        assert_eq!(refined.conducting_directions,3,"{name}: activated transport must remain available");
        assert!(refined.seebeck.iter().flatten().all(|v|v.is_finite()));
        assert!(refined.kappa_over_tau.iter().flatten().all(|v|v.is_finite()));
        assert!(refined.lorenz_average().unwrap().is_finite());
    }
}
