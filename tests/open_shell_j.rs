// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::magnetic::shielding::{SPIN_DIPOLE_CONTACT_WEIGHT, nuclear_field_gradient_matrices};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::{perturbation::Provenance, solver_config::ResponseSolverConfig};
use gxtb_rs::spin::coupling::{
    FERMI_CONTACT_PREFACTOR, SPIN_DIPOLE_PREFACTOR, fermi_contact_ao_operator_from_state,
    fermi_contact_couplings_with_config, spin_spin_couplings_with_config,
};
use gxtb_rs::spin::noncollinear::{
    NoncollinearExchangeRoute, NoncollinearScfInput, SpinBlockDensity, SpinBlockOperator,
    SpinorOccupation, extract_core_hamiltonian, run_noncollinear_scf_with_field,
};
use gxtb_rs::{GeneratedScfOptions, GeneratedScfState, GxtbCalculator};

fn methyl_radical() -> Molecule {
    let atoms = [
        (6, [0.02, -0.01, 0.06]),
        (1, [2.05, 0.11, -0.04]),
        (1, [-1.00, 1.76, 0.02]),
        (1, [-1.06, -1.73, -0.01]),
    ]
    .into_iter()
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    })
    .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("doublet CH3")
}

fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options
}

#[test]
fn methyl_radical_coupling_resolves_longitudinal_and_transverse_spin() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let options = tight_options();
    let solver = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let molecule = methyl_radical();
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("methyl radical SCF");
    let result =
        spin_spin_couplings_with_config(calculator.parameters(), &mut state, &options, &solver)
            .expect("four-channel J");
    let contact =
        fermi_contact_couplings_with_config(calculator.parameters(), &mut state, &options, &solver)
            .expect("longitudinal FC");
    assert!(result.converged, "{:?}", result.warnings);
    assert!(matches!(result.provenance, Provenance::Analytic));
    assert_eq!(result.pairs.len(), 12);
    let grid = result.dso_grid.as_ref().expect("DSO quadrature");
    assert_eq!(grid.levels.len(), 3);
    let electron_error = grid.levels[2].electron_count_error;
    assert!(
        electron_error < 1.0e-8,
        "Becke electron-count error {electron_error:e}"
    );
    println!(
        "CH3 final DSO level electron-count error {electron_error:.3e}, \
         isotropic grid change {:.3e} a.u.",
        grid.max_change_au
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|line| line.contains("spin direction along Cartesian z"))
    );
    let trace = |tensor: [[f64; 3]; 3]| (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let mut max_channel = [0.0_f64; 5];
    let mut max_exchange_error = [0.0_f64; 5];
    let mut fc_anisotropy = 0.0_f64;
    let mut cross_isotropic = 0.0_f64;
    for pair in &result.pairs {
        let (n, m) = pair.atoms;
        let forward = pair.tensors.expect("four-channel tensors");
        let reverse = result
            .pairs
            .iter()
            .find(|p| p.atoms == (m, n))
            .and_then(|p| p.tensors)
            .expect("reversed pair");
        let by_channel =
            |t: gxtb_rs::spin::coupling::CouplingTensors| [t.fc, t.fc_sd_cross, t.sd, t.pso, t.dso];
        for (channel, (a, b)) in by_channel(forward)
            .iter()
            .zip(by_channel(reverse))
            .enumerate()
        {
            for alpha in 0..3 {
                for beta in 0..3 {
                    assert!(a[alpha][beta].is_finite());
                    max_channel[channel] = max_channel[channel].max(a[alpha][beta].abs());
                    max_exchange_error[channel] =
                        max_exchange_error[channel].max((a[alpha][beta] - b[beta][alpha]).abs());
                }
            }
        }
        let fc_z = contact
            .pairs
            .iter()
            .find(|p| p.atoms == (n, m))
            .and_then(|p| p.fc.value())
            .expect("longitudinal FC pair");
        assert!((forward.fc[2][2] - fc_z).abs() < 1.0e-17);
        assert_eq!(forward.fc[0][0], forward.fc[1][1]);
        fc_anisotropy = fc_anisotropy.max((forward.fc[0][0] - forward.fc[2][2]).abs());
        cross_isotropic = cross_isotropic.max(trace(forward.fc_sd_cross).abs());
        assert!((pair.reduced_total_au().unwrap() - trace(forward.total())).abs() < 1.0e-19);
        assert!((pair.j_hz.unwrap() - trace(pair.j_tensor_hz().unwrap())).abs() < 1.0e-8);
    }
    println!(
        "CH3 channel scales (a.u.) {max_channel:?}, nuclear exchange transpose defects \
         {max_exchange_error:?}, FC anisotropy {fc_anisotropy:.6e}, \
         FC–SD isotropic part {cross_isotropic:.6e}"
    );
    assert!(fc_anisotropy > 1.0e-11);
    assert!(cross_isotropic > 1.0e-12);
    for (error, scale) in max_exchange_error.into_iter().zip(max_channel) {
        assert!(scale > 1.0e-13);
        assert!(
            error < 1.0e-8 * scale,
            "exchange error {error:e} at scale {scale:e}"
        );
    }
}

#[test]
fn a_zero_net_spin_broken_symmetry_reference_needs_a_local_constraint() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 4.0],
            },
        ],
        0,
    )
    .expect("stretched H2");
    let mut options = tight_options();
    options.force_unrestricted = true;
    let mut alpha = Matrix::zeros(2, 2);
    let mut beta = Matrix::zeros(2, 2);
    alpha[(0, 0)] = 1.0;
    beta[(1, 1)] = 1.0;
    options.initial_spin_density = Some((alpha, beta));
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("broken-symmetry SCF");
    let scf = state.unrestricted_scf.as_ref().expect("UHF");
    assert!(
        scf.alpha_density.sub(&scf.beta_density).unwrap().max_abs() > 0.5,
        "the SCF seed did not produce localized spin"
    );
    let error = spin_spin_couplings_with_config(
        calculator.parameters(),
        &mut state,
        &options,
        &ResponseSolverConfig::default(),
    )
    .expect_err("local spin directions are required at zero net spin");
    assert!(
        matches!(error, gxtb_rs::GxtbError::NotImplemented { ref feature, .. }
            if feature.contains("orientation of its local moments")),
        "{error:?}"
    );
}

/// Spin field from one component of a nuclear moment. Build the spin
/// dipole from the Coulomb Hessian and its point contact correction.
fn nuclear_spin_operator(
    state: &GeneratedScfState,
    molecule: &Molecule,
    atom: usize,
    component: usize,
) -> [Matrix; 3] {
    let potential = &state.scc_potential;
    let position = molecule.atoms()[atom].position;
    let mut gradient =
        nuclear_field_gradient_matrices(potential, position).expect("Coulomb Hessian");
    let contact = fermi_contact_ao_operator_from_state(state, atom).expect("contact");
    gradient[component][component]
        .add_scaled_assign(
            &contact,
            SPIN_DIPOLE_CONTACT_WEIGHT / FERMI_CONTACT_PREFACTOR,
        )
        .expect("point-contact correction");
    let mut field = gradient.map(|row| row[component].scaled(0.5 * SPIN_DIPOLE_PREFACTOR));
    field[component]
        .add_scaled_assign(&contact, 0.5)
        .expect("FC + SD");
    field
}

fn compare_finite_nuclear_moments(component: usize) {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let options = tight_options();
    let molecule = methyl_radical();
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("methyl radical SCF");
    let solver = ResponseSolverConfig {
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let analytic =
        spin_spin_couplings_with_config(calculator.parameters(), &mut state, &options, &solver)
            .expect("J");
    let (probe, source, reference) = analytic
        .pairs
        .iter()
        .map(|pair| {
            let t = pair.tensors.expect("full tensor");
            (
                pair.atoms.0,
                pair.atoms.1,
                t.fc[component][component]
                    + t.fc_sd_cross[component][component]
                    + t.sd[component][component],
            )
        })
        .max_by(|a, b| a.2.abs().total_cmp(&b.2.abs()))
        .expect("atom pairs");
    assert!(reference.abs() > 1.0e-10);

    let probe_operator = nuclear_spin_operator(&state, &molecule, probe, component);
    let mut source_operator = nuclear_spin_operator(&state, &molecule, source, component);
    let overlap = state.electronic_state.overlap.clone().expect("SCF overlap");
    let scf = state
        .unrestricted_scf
        .as_ref()
        .expect("unrestricted reference");
    let magnetization = scf
        .alpha_density
        .sub(&scf.beta_density)
        .expect("spin density");
    let spin = magnetization.trace_product(&overlap).expect("total spin");
    assert!((spin - 1.0).abs() < 1.0e-9);
    // The energy derivative along a rigid spin rotation is the expectation
    // of the transverse source in the unperturbed magnetization. A uniform
    // counterfield makes this torque zero at first order, without using an
    // orbital-response matrix. The longitudinal regulator gap stabilizes
    // the same SCF orientation through each finite moment.
    for block in &mut source_operator[..2] {
        let torque = magnetization.trace_product(block).expect("spin torque");
        block
            .add_scaled_assign(&overlap, -torque / spin)
            .expect("counterfield");
    }
    let force_scale = source_operator
        .iter()
        .map(Matrix::max_abs)
        .fold(0.0, f64::max);
    let route = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;
    let initial = SpinBlockDensity::from_collinear(&scf.alpha_density, &scf.beta_density)
        .expect("spinor seed");
    let input = NoncollinearScfInput {
        h_core: extract_core_hamiltonian(&mut state, route).expect("core"),
        overlap: overlap.clone(),
        occupation: SpinorOccupation::Aufbau { electrons: 7 },
        initial,
        route,
    };
    let mut scf_config = options.scf.clone();
    scf_config.diis_size = 1;
    scf_config.level_shift = 0.0;
    scf_config.max_cycles = 3000;
    scf_config.damping = 0.55;
    scf_config.adaptive_damping = false;
    scf_config.energy_tolerance = 1.0e-14;
    scf_config.density_tolerance = 1.0e-12;
    scf_config.residual_tolerance = 1.0e-11;
    let mut moment_expectation = |gap: f64, step: f64| {
        let mut field = SpinBlockOperator::zeros(overlap.nrows());
        field.aa.re = overlap.scaled(-0.5 * gap);
        field
            .aa
            .re
            .add_scaled_assign(&source_operator[2], step)
            .unwrap();
        field.bb.re = field.aa.re.scaled(-1.0);
        field.ba.re = source_operator[0].scaled(step);
        field.ba.im = source_operator[1].scaled(step);
        field.ab.re = field.ba.re.transpose();
        field.ab.im = field.ba.im.transpose().scaled(-1.0);
        let finite =
            run_noncollinear_scf_with_field(&input, &mut state.scc_potential, &scf_config, &field)
                .expect("finite nuclear moment SCF");
        assert!(
            finite.converged,
            "h={step:e}, gap={gap:e}: {:?}",
            finite.warnings
        );
        let alpha = finite.density.aa.re.trace_product(&overlap).unwrap();
        assert!((alpha - 4.0).abs() < 1.0e-3, "alpha count {alpha}");
        let spin_z = finite.density.aa.re.sub(&finite.density.bb.re).unwrap();
        spin_z.trace_product(&probe_operator[2]).unwrap()
            + 2.0
                * finite
                    .density
                    .ba
                    .re
                    .trace_product(&probe_operator[0])
                    .unwrap()
            + 2.0
                * finite
                    .density
                    .ba
                    .im
                    .trace_product(&probe_operator[1])
                    .unwrap()
    };

    let gaps = [0.08, 0.04, 0.02, 0.01];
    let fields = [1.6e-3, 8.0e-4, 4.0e-4, 2.0e-4];
    let mut extrapolated = gaps.map(|gap| {
        let values = fields.map(|field| {
            let step = field / force_scale;
            (moment_expectation(gap, step) - moment_expectation(gap, -step)) / (2.0 * step)
        });
        let center = (4.0 * values[3] - values[2]) / 3.0;
        let ratio = (values[0] - values[1]) / (values[1] - values[2]);
        println!("nuclear moment SCF gap {gap:.3e}, amplitudes {fields:?} Eh, K {values:?}, ratio {ratio:.4}");
        assert!((3.2..=4.8).contains(&ratio), "central-difference ratio {ratio:e}");
        center
    });
    for order in 1..gaps.len() {
        let order_scale = 2.0_f64.powi(order as i32);
        for i in 0..gaps.len() - order {
            extrapolated[i] =
                (order_scale * extrapolated[i + 1] - extrapolated[i]) / (order_scale - 1.0);
        }
    }
    let relative = ((extrapolated[0] - reference) / reference).abs();
    println!(
        "CH3 spin K[{probe},{source}][{component},{component}] analytic {reference:.9e}, \
         finite moment and zero-gap extrapolation {:.9e}, relative error {relative:.3e}",
        extrapolated[0]
    );
    assert!(relative < 1.0e-5);
}

#[test]
fn spin_coupling_matches_finite_nuclear_moments_in_noncollinear_scf() {
    compare_finite_nuclear_moments(0);
}

#[test]
fn longitudinal_spin_coupling_matches_finite_nuclear_moments_in_noncollinear_scf() {
    compare_finite_nuclear_moments(2);
}
