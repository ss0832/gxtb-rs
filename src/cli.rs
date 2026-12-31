// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The command-line interface, as a LIBRARY module.
//!
//! This used to be `main.rs`. It moved into the library so the pip-installed
//! package can expose the identical CLI as a console script: the native binary
//! and the Python entry point both call [`run_cli`], so there is one argument
//! parser and one help text rather than two copies drifting apart.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

mod commands;
mod companions;
mod floquet;
mod generalized_ks;
mod usage;
mod vibronic_absorption;
mod hall;
mod virtual_orbitals;
mod molecular_curie;
mod restricted_open;

use usage::print_usage;

use crate::{
    CoordinateUnit, ElectronicState, GeneratedScfOptions, GxtbCalculator, Molecule,
};

/// Run the CLI on the given arguments (WITHOUT `argv[0]`) and return the process
/// exit code. The single entry point behind both the native binary and the pip
/// console script.
pub fn run_cli(args: Vec<String>) -> i32 {
    // design §12 (the thread-pool policy): size the global rayon pool to the PHYSICAL cores before
    // any parallel work starts, unless `RAYON_NUM_THREADS` says otherwise.
    // This changes wall time and peak residency and nothing else --
    // `tests/thread_determinism.rs` gates the molecular and periodic pipelines
    // as bit-identical over pool sizes {1, 2, 3, 7, 16}.
    crate::threads::configure_global_thread_pool();
    match run(args) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("error: {err}");
            1
        }
    }
}

/// `FLAG N1 N2 N3` — three positive BvK replication factors, consuming the
/// three arguments after `args[*cursor]`.
///
/// `what` completes the sentence "…requires three positive integers (n1 n2
/// A comma-separated list of NAMED Voigt columns (`xx,yy,zz,yz,xz,xy`) as a
/// six-element mask, with the flag named in every error.
///
/// Named and not a `0/1` mask on purpose: `1,1,1,0,0,0` reads the same
/// whether the convention is Voigt or Cartesian, so a caller who gets the
/// order wrong gets a plausible tensor instead of a refusal. One parser, so
/// the six flags that take a column set cannot disagree about the order.
fn parse_voigt_mask(value: &str, flag: &str) -> crate::Result<[bool; 6]> {
    const VOIGT: [&str; 6] = ["xx", "yy", "zz", "yz", "xz", "xy"];
    let mut mask = [false; 6];
    for field in value.split(',') {
        let field = field.trim().to_ascii_lowercase();
        let Some(index) = VOIGT.iter().position(|name| *name == field) else {
            return Err(crate::GxtbError::InvalidInput(format!(
                "invalid {flag} entry '{field}'; the Voigt columns are {VOIGT:?}"
            )));
        };
        mask[index] = true;
    }
    if !mask.iter().any(|selected| *selected) {
        return Err(crate::GxtbError::InvalidInput(format!(
            "{flag} selected no column; drop the flag to probe all six"
        )));
    }
    Ok(mask)
}

/// A comma-separated list of floats, with the flag named in every error.
fn parse_float_list(value: &str, flag: &str) -> crate::Result<Vec<f64>> {
    let mut out = Vec::new();
    for part in value.split(',') {
        let text = part.trim();
        if text.is_empty() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} has an empty entry in '{value}'"
            )));
        }
        out.push(text.parse::<f64>().map_err(|_| {
            crate::GxtbError::InvalidInput(format!("invalid {flag} entry '{text}'"))
        })?);
    }
    if out.is_empty() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "{flag} needs at least one value"
        )));
    }
    Ok(out)
}

/// n3): {what}". Shared by the periodic electric-field response flags, whose
/// argument shape is identical to `--phonons` / `--gruneisen`.
fn parse_replication(
    args: &[String],
    cursor: &mut usize,
    flag: &str,
    what: &str,
) -> crate::Result<[usize; 3]> {
    let mut grid = [0usize; 3];
    for slot in grid.iter_mut() {
        *cursor += 1;
        let Some(value) = args.get(*cursor) else {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} requires three positive integers (n1 n2 n3): {what}"
            )));
        };
        *slot = value.parse().map_err(|_| {
            crate::GxtbError::InvalidInput(format!("invalid {flag} value '{value}'"))
        })?;
        if *slot == 0 {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} replication must be positive in every direction"
            )));
        }
    }
    Ok(grid)
}

fn run(args: Vec<String>) -> crate::Result<()> {
    if args.first().is_some_and(|arg| arg == "--response-diagnostic") {
        return commands::response_diagnostic(&args[1..]);
    }
    let Some(args) = commands::prepare(args)? else {
        return Ok(());
    };
    if args.iter().any(|arg| arg == "--help-all") {
        print_usage();
        return Ok(());
    }
    if args.iter().any(|arg| arg == "-V" || arg == "--version") {
        // From the Cargo manifest, so the binary cannot report a version that
        // disagrees with the package it was built from.
        println!("gxtb-rs {}", crate::VERSION);
        return Ok(());
    }

    let mut params: Option<PathBuf> = None;
    let mut unit = CoordinateUnit::Angstrom;
    let mut xyz = None;
    let mut charge_override: Option<i32> = None;
    let mut multiplicity_override: Option<u8> = None;
    let mut use_generated_scf = true;
    let mut scf_verbose = false;
    let mut param_overrides: Vec<(String, usize, f64)> = Vec::new();
    let mut electric_field: Option<[f64; 3]> = None;
    let mut magnetic_field: Option<[f64; 3]> = None;
    let mut multipole_rank = 4usize;
    // The UHF loop on a multiplicity-1 closed-shell molecule (broken-symmetry
    // M_s = 0). Restricted stays the default, so no existing run moves a bit.
    let mut force_unrestricted = false;
    let mut keep_degenerate_state = false;
    let mut saddle_check: Option<crate::response::saddle_reference::SaddleCheck> = None;
    let mut descend_saddle = false;
    // Whether `--multipole-rank` was GIVEN, as opposed to left at its default.
    // The rank alone cannot say: the default is a real rank the report always
    // uses, so a run that never asked is indistinguishable from one that asked
    // for 4. The paths that print no multipole lines at all (`--dc`, which
    // prints the DC report instead of the standard one, and `--static-state`,
    // which never reaches the multipole block) need the distinction to refuse
    // an explicit request rather than silently ignore it.
    let mut multipole_rank_explicit = false;
    let mut magnetic_full_phase = false;
    let mut magnetic_no_tmag = false;
    let mut run_opt = false;
    let mut opt_output: Option<PathBuf> = None;
    let mut opt_traj: Option<PathBuf> = None;
    let mut run_hessian = false;
    let mut hessian_numerical = false;
    let mut hessian_save: Option<PathBuf> = None;
    let mut td_states: Option<usize> = None;
    let mut td_triplets = false;
    let mut td_full_rpa = false;
    let mut td_tolerance: Option<f64> = None;
    let mut td_gradient_state: Option<usize> = None;
    let mut td_hessian_state: Option<usize> = None;
    let mut td_spectrum: Option<PathBuf> = None;
    let mut td_broadening_ev = 0.4_f64;
    let mut run_td_ecd = false;
    let mut ecd_spectrum_file: Option<PathBuf> = None;
    let mut run_vcd = false;
    let mut vcd_spectrum_file: Option<PathBuf> = None;
    let mut vcd_origin: Option<[f64; 3]> = None;
    let mut cd_fwhm: Option<f64> = None;
    let mut cd_profile: Option<crate::magnetic::CdLineShape> = None;
    let mut cd_points = 2001usize;
    let mut cd_range: Option<[f64; 2]> = None;
    let mut roks = restricted_open::Request::default();
    let mut gks = generalized_ks::Request::default();
    let mut mrsf_states: Option<usize> = None;
    let mut mrsf_state: Option<String> = None;
    let mut mrsf_hessian: Option<String> = None;
    let mut mrsf_kernel: Option<String> = None;
    let mut mrsf_coupling: Option<String> = None;
    let mut run_polarizability = false;
    let mut run_ir = false;
    let mut run_raman = false;
    let mut diffuse: Option<crate::response::diffuse::DiffuseOptions> = None;
    let mut diffuse_memory: Option<u64> = None;
    let mut excitation_shifts: Option<PathBuf> = None;
    let mut shift_derivatives: Option<PathBuf> = None;
    let mut vib_step: Option<f64> = None;
    let mut vib_broadening_cm = 10.0_f64;
    let mut ir_spectrum: Option<PathBuf> = None;
    let mut raman_spectrum: Option<PathBuf> = None;
    let mut apt_save: Option<PathBuf> = None;
    let mut dalphadr_save: Option<PathBuf> = None;
    let mut print_orbitals = false;
    let mut orbitals_save: Option<PathBuf> = None;
    let mut response_save: Option<PathBuf> = None;
    let mut molden_save: Option<PathBuf> = None;
    let mut run_phonons: Option<[usize; 3]> = None;
    let mut phonons_band: Option<Vec<[f64; 3]>> = None;
    let mut phonons_band_points: Option<usize> = None;
    let mut phonons_band_save: Option<PathBuf> = None;
    let mut nac_mode: Option<NacMode> = None;
    let mut nac_epsilon: Option<f64> = None;
    let mut phonons_save: Option<PathBuf> = None;
    let mut phonons_vectors_save: Option<PathBuf> = None;
    let mut run_gruneisen: Option<[usize; 3]> = None;
    let mut gruneisen_bulk_modulus_gpa: Option<f64> = None;
    // ---- the design §18 derived periodic properties -------------------------
    let mut phonon_thermo: Option<[usize; 3]> = None;
    let mut phonon_thermo_exclude_imaginary = false;
    let mut run_elastic_moduli = false;
    let mut run_eos = false;
    let mut quartic_fc: Option<[usize; 3]> = None;
    let mut quartic_fc_save: Option<PathBuf> = None;
    let mut quartic_fc_step: Option<f64> = None;
    let mut quartic_fc_route: Option<String> = None;
    // `--mixed-derivatives SPEC` (v0.6.0): mixed analytic third/fourth
    // derivatives over pattern, strain and field slots, `response::slot_spec`.
    let mut mixed_derivatives_spec: Option<String> = None;
    let mut static_dielectric: Option<[usize; 3]> = None;
    let mut static_dielectric_epsilon: Option<f64> = None;
    // ---- the periodic electric-field response family (design §6) -----------
    // Each takes the BvK replication its response is solved on: the k grid
    // these observables converge in is THIS number, not the SCF's `--kpoints`.
    let mut dielectric_tensor: Option<[usize; 3]> = None;
    let mut dielectric_tensor_save: Option<PathBuf> = None;
    let mut quantum_metric: Option<[usize; 3]> = None;
    let mut quantum_metric_save: Option<PathBuf> = None;
    let mut periodic_beta: Option<[usize; 3]> = None;
    let mut periodic_raman: Option<[usize; 3]> = None;
    let mut periodic_raman_modes = false;
    let mut dielectric_q: Option<[usize; 3]> = None;
    let mut dielectric_q_point: Option<[f64; 3]> = None;
    let mut born_charges: Option<[usize; 3]> = None;
    let mut born_charges_source: Option<crate::dfpt::report::BornChargeSource> = None;
    let mut born_charges_save: Option<PathBuf> = None;
    let mut berry_polarization: Option<[usize; 3]> = None;
    let mut berry_polarization_save: Option<PathBuf> = None;
    // ---- design §8.8 + §8.9: the quantum Hall conductance -------------------
    let mut quantum_hall: Option<[usize; 3]> = None;
    let mut quantum_hall_field: Option<f64> = None;
    let mut quantum_hall_flux: Option<(i64, usize)> = None;
    let mut quantum_hall_spin: Option<crate::dfpt::ground_state::ReferenceChannel> = None;
    let mut quantum_hall_plane: Option<(usize, usize)> = None;
    let mut quantum_hall_max_q: Option<usize> = None;
    let mut quantum_hall_mesh: Option<usize> = None;
    let mut quantum_hall_save: Option<PathBuf> = None;
    let mut effective_mass: Option<[usize; 3]> = None;
    let mut effective_mass_k: Option<[f64; 3]> = None;
    let mut effective_mass_tolerance: Option<f64> = None;
    let mut effective_mass_spin: Option<crate::dfpt::ground_state::ReferenceChannel> = None;
    let mut effective_mass_save: Option<PathBuf> = None;
    let mut transport: Option<[usize; 3]> = None;
    let mut transport_mesh: Option<[usize; 3]> = None;
    let mut transport_temperature: Option<Vec<f64>> = None;
    let mut transport_doping: Option<f64> = None;
    let mut transport_mu: Option<f64> = None;
    let mut transport_save: Option<PathBuf> = None;
    let mut berry_dipole: Option<[usize; 3]> = None;
    let mut berry_dipole_mesh: Option<[usize; 3]> = None;
    let mut berry_dipole_temperature: Option<f64> = None;
    let mut berry_dipole_doping: Option<f64> = None;
    let mut berry_dipole_mu: Option<f64> = None;
    let mut berry_dipole_unshifted = false;
    let mut wannier_flow: Option<[usize; 3]> = None;
    let mut hall = hall::HallRequest::default();
    let mut wannier_flow_axes: Option<(usize, usize)> = None;
    let mut wannier_flow_loop: Option<usize> = None;
    let mut wannier_flow_points: Option<usize> = None;
    let mut wannier_flow_offset: Option<f64> = None;
    let mut wannier_flow_spin: Option<crate::dfpt::ground_state::ReferenceChannel> = None;
    let mut wannier_flow_save: Option<PathBuf> = None;
    // ---- the piezoelectric response: the piezoelectric tensor -----------------------------
    let mut piezo: Option<[usize; 3]> = None;
    let mut piezo_step: Option<f64> = None;
    let mut piezo_relax_ions = false;
    let mut piezo_strain_charge = false;
    let mut piezo_columns: Option<[bool; 6]> = None;
    let mut piezo_save: Option<PathBuf> = None;
    let mut run_hyperfine = false;
    let mut run_magnetizability = false;
    let mut run_magnetizability_gradient = false;
    let mut run_hypermagnetizability = false;
    // ---- design §9: the collinear spin response -----------------------------
    let mut run_cotton_mouton = false;
    let mut cotton_mouton_temperature: Option<f64> = None;
    let mut cotton_mouton_iterations = None;
    let mut run_g_tensor = false;
    let mut run_magnetoelectric = false;
    let mut moke_omegas: Option<Vec<f64>> = None;
    let mut spinor_alpha_omegas: Option<Vec<f64>> = None;
    let mut heisenberg_sites: Option<(Vec<usize>, Vec<usize>)> = None;
    let mut heisenberg_unpaired: Option<(u32, u32)> = None;
    let mut optical_activity_omegas: Option<Vec<f64>> = None;
    let mut optical_activity_origin: Option<[f64; 3]> = None;
    let mut roa_omega: Option<f64> = None;
    let mut run_mcd = false;
    // Pair-midpoint London RPA length-gauge ECD.
    let mut run_td_ecd_giao = false;
    let mut ecd_full_phase = false;
    let mut ecd_tda = false;
    // design §9.3 magnon DFPT: the transverse (spin-flip) susceptibility
    // chi+-(q = 0) of a molecular reference (the molecular magnon steps).
    let mut run_magnon = false;
    // Spin-orbit coupling in the spinor Fock (spin-orbit coupling in the spinor Fock). `zeta` is a
    // REQUIRED input with no default: a table with a provenance, or the one
    // model offered, selected by name.
    let mut run_spin_orbit = false;
    let mut soc_zeta: Option<PathBuf> = None;
    let mut soc_model: Option<String> = None;
    // The commensurate lab-frame spin spiral (design §9.3 (the commensurate lab-frame spin spiral)), its
    // Dzyaloshinskii-Moriya odd part (the Dzyaloshinskii-Moriya interaction) and the magnetic anisotropy
    // (magnetic anisotropy). The spiral builds its own Gamma-point Born-von-Karman
    // supercell from the primitive cell of the input.
    let mut spin_spiral: Option<[f64; 3]> = None;
    let mut spiral_factors: Option<[usize; 3]> = None;
    let mut spiral_cone_degrees: f64 = 90.0;
    let mut run_dmi = false;
    let mut anisotropy_axes: Option<Vec<[f64; 3]>> = None;
    // ---- design §9: the collinear spin response -----------------------------
    let mut run_spin_susceptibility = false;
    // design §9.1's deferred UNIFORM susceptibility, a different object from the
    // atom-resolved local one above: one number, and reachable on a Γ cell,
    // which is why it is NOT in the periodic refusal list further down.
    let mut run_pauli_susceptibility = false;
    let mut run_spin_couplings = false;
    // The analytic coordinate derivative of the molecular moment, dM^(n)/dR.
    let mut multipole_gradient: Option<usize> = None;
    let mut multipole_gradient_convention = crate::multipole::MultipoleConvention::Cartesian;
    let mut run_nmr_shielding = false;
    let mut nmr_spectrum: Option<PathBuf> = None;
    // Lorentzian FWHM in ppm. 0.01 ppm is a few hertz on a 500 MHz spectrometer
    // for a proton, i.e. a narrow but not delta-like line.
    let mut nmr_broadening_ppm = 0.01_f64;
    let mut nmr_range: Option<[f64; 2]> = None;
    let mut nmr_points: Option<usize> = None;
    let mut nmr_element: Option<u8> = None;
    let mut nmr_reference: Vec<(u8, f64)> = Vec::new();
    let mut run_j_couplings = false;
    // ---- design §17 STAB: wavefunction stability analysis (report-only by
    // default; --stab-follow descends along the INTERNAL channels, never
    // changing the reference class) ------------------------------------------
    let mut run_stability = false;
    let mut run_stability_follow = false;
    let mut stability_follow_external = false;
    let mut stability_max_descents: Option<usize> = None;
    // ---- design §10 (dynamic polarizability): alpha(omega) --------------------------------------
    let mut alpha_omegas: Option<Vec<f64>> = None;
    let mut alpha_damping: Option<f64> = None;
    let mut lanczos = LanczosRequest::default();
    // Opt-in time-odd exchange for --alpha-omega, --beta and --gamma
    // (`response::time_odd_exchange`); the default keeps (A-B) = Delta.
    let mut time_odd_exchange = false;
    let mut scf_max_cycles: Option<usize> = None;
    let mut scf_mixer: Option<crate::accel::MixerKind> = None;
    let mut scf_energy_tol: Option<f64> = None;
    let mut scf_density_tol: Option<f64> = None;
    let mut scf_residual_tol: Option<f64> = None;
    let mut term_scales: std::collections::BTreeMap<String, f64> =
        std::collections::BTreeMap::new();
    let mut run_stress = false;
    let mut run_cell_opt = false;
    // design §11c periodic relaxation tolerances (Eh/bohr, Eh/bohr³).
    let mut cell_opt_max_force = 1.0e-4_f64;
    let mut opt_max_iterations: Option<usize> = None;
    let mut cell_opt_max_stress = 1.0e-5_f64;
    let mut run_elastic = false;
    let mut run_toec = false;
    let mut cubic_fc: Option<[usize; 3]> = None;
    let mut cubic_fc_save: Option<PathBuf> = None;
    let mut cubic_fc_step: Option<f64> = None;
    let mut cubic_fc_route: Option<String> = None;
    let mut run_foec = false;
    let mut electrostriction: Option<[usize; 3]> = None;
    let mut electrostriction_route: Option<String> = None;
    let mut electrostriction_step: Option<f64> = None;
    let mut electrostriction_columns: Option<[bool; 6]> = None;
    let mut electrostriction_rotation: Option<String> = None;
    let mut piezo_higher: Option<[usize; 3]> = None;
    let mut piezo_higher_route: Option<String> = None;
    let mut piezo_higher_inner_step: Option<f64> = None;
    let mut piezo_higher_outer_step: Option<f64> = None;
    let mut piezo_higher_columns: Option<[bool; 6]> = None;
    let mut piezo_higher_directions: Option<[bool; 6]> = None;
    let mut piezo_higher_relax_ions = false;
    let mut elph: Option<[usize; 3]> = None;
    let mut elph_q_mesh: Option<[usize; 3]> = None;
    let mut elph_smearing: Option<f64> = None;
    let mut elph_phonon_smearing: Option<f64> = None;
    let mut elph_mu_star: Option<f64> = None;
    let mut elph_ladder: Option<Vec<f64>> = None;
    let mut elph_points: Option<usize> = None;
    let mut elph_acoustic_cutoff: Option<f64> = None;
    let mut elph_save: Option<PathBuf> = None;
    let mut crystal_ir: Option<[usize; 3]> = None;
    let mut crystal_ir_epsilon: Option<f64> = None;
    let mut crystal_ir_damping: Option<f64> = None;
    let mut crystal_ir_save: Option<PathBuf> = None;
    let mut crystal_ir_points: Option<usize> = None;
    let mut crystal_ir_stop: Option<f64> = None;
    let mut crystal_ir_born: Option<String> = None;
    let mut qha: Option<[usize; 3]> = None;
    let mut qha_scales: Option<Vec<f64>> = None;
    let mut qha_temperatures: Option<Vec<f64>> = None;
    let mut qha_form: Option<String> = None;
    let mut run_christoffel = false;
    let mut christoffel_grid: Option<usize> = None;
    let mut christoffel_fd = false;
    let mut christoffel_directions: Vec<([f64; 3], String)> = Vec::new();
    let mut christoffel_strain: Option<[f64; 6]> = None;
    let mut toec_step: Option<f64> = None;
    let mut toec_route: Option<String> = None;
    let mut foec_route: Option<String> = None;
    let mut toec_save: Option<PathBuf> = None;
    let mut foec_save: Option<PathBuf> = None;
    let mut elastic_relax_ions = false;
    let mut elastic_strain_step: Option<f64> = None;
    // `--elastic-fd`: take the finite-difference-of-stress CROSS GATE instead
    // of the analytic 2n+1 route `--elastic` defaults to (design §7 (strain response),
    // §15(a)). Explicit rather than implicit, so a run that wants the
    // reference says so and a run that cannot have the analytic route learns
    // why on stdout.
    let mut elastic_fd = false;
    let mut elastic_response_iterations: Option<usize> = None;
    let mut kpoint_grid: Option<[usize; 3]> = None;
    // `--pbc T T F`: per-axis periodicity, reconciled against the file's own
    // `pbc=` inside `Molecule::from_xyz_file_with_pbc` (a disagreement is a
    // typed error, not a precedence rule).
    let mut pbc_override: Option<[bool; 3]> = None;
    let mut electronic_kt: Option<f64> = None;
    let mut primitive_cell: Option<crate::periodic::Lattice> = None;
    let mut band_path_spec: Option<String> = None;
    let mut band_points_per_segment: Option<usize> = None;
    let mut bands_save: Option<PathBuf> = None;
    let mut alpb_solvent: Option<String> = None;
    let mut cpcmx_spec: Option<String> = None;
    let mut cpcmx_mode: Option<String> = None;
    let mut alpb_params: Option<PathBuf> = None;
    let mut run_beta = false;
    let mut run_hyper_raman = false;
    let mut beta_step = crate::response::DEFAULT_FIELD_STEP;
    // The FIRST hyperpolarizability at a set of frequency ARGUMENTS: SHG, the
    // electro-optic (Pockels) effect, optical rectification, sum- and
    // difference-frequency generation and the static tensor are ONE object
    // at six sets of arguments (theory 24 one order down), so `--beta` stays
    // the one driver and `--beta-process` picks the arguments, exactly as
    // `--gamma-process` does one order up.
    let mut beta_process: Option<String> = None;
    let mut beta_omegas: Option<Vec<f64>> = None;
    let mut beta_damping: Option<f64> = None;
    // The second hyperpolarizability at a set of frequency ARGUMENTS. There
    // is one driver flag and one process name because THG, the optical Kerr
    // effect and the static tensor are the SAME object at different
    // arguments (theory 24.4) - giving each its own driver would hide that.
    let mut run_gamma = false;
    let mut gamma_process: Option<String> = None;
    let mut gamma_omega: Option<f64> = None;
    let mut gamma_damping: Option<f64> = None;
    let mut run_anharmonic = false;
    let mut anharm_step = crate::anharmonic::DEFAULT_MODE_STEP;
    let mut anharm_richardson = false;
    let mut anharm_route = crate::anharmonic::AnharmonicRoute::Analytic;
    // Anharmonic IR/Raman intensities beyond the double-harmonic
    // approximation, and the vibronic (Franck-Condon) band.
    let mut anharm_intensities = false;
    let mut anharm_intensities_raman = false;
    let mut anharm_intensities_mu3 = false;
    let mut opt_excited: Option<usize> = None;
    let mut fc_spectrum: Option<PathBuf> = None;
    let mut absorption = vibronic_absorption::VibronicAbsorptionArgs::default();
    let mut fc_max_quanta: usize = 4;
    let mut fc_max_total: usize = 6;
    let mut fc_broadening_cm: f64 = 100.0;
    // X-ray absorption fine structure. Every one of `s02`, the mean free
    // path, the scattering table and the save path is a REQUIRED input with
    // no defaultable value, and all of them are validated in ONE block
    // before any driver runs.
    let mut floquet_request = floquet::Request::default();
    let mut ionic_virtuals = virtual_orbitals::Request::default();
    let mut molecular_curie = molecular_curie::Request::default();
    let mut run_nexafs = false;
    let mut nexafs_modifier = false;
    let mut nexafs_options = crate::nexafs::NexafsOptions::default();
    let mut nexafs_save: Option<PathBuf> = None;
    let mut run_exafs = false;
    let mut run_xanes = false;
    let mut exafs_absorber: Option<usize> = None;
    let mut exafs_s02: Option<f64> = None;
    let mut exafs_mfp: Option<f64> = None;
    let mut exafs_scattering: Option<PathBuf> = None;
    let mut exafs_save: Option<PathBuf> = None;
    let mut exafs_rpath: f64 = 6.0;
    let mut exafs_krange: (f64, f64, f64) = (3.0, 12.0, 0.05);
    let mut exafs_kweight: u32 = 2;
    let mut exafs_window: f64 = 1.0;
    let mut exafs_temperature: f64 = 300.0;
    let mut exafs_sigma2: Option<Vec<f64>> = None;
    let mut exafs_qgrid: Option<[usize; 3]> = None;
    // Directional / block selective 3rd-4th derivatives on normal modes
    // (1-based mode indices) or atom blocks (1-based atom indices).
    let mut cubic_along: Option<Vec<[usize; 3]>> = None;
    let mut quartic_along: Option<Vec<[usize; 4]>> = None;
    let mut cubic_block_atoms: Option<Vec<usize>> = None;
    let mut quartic_block_atoms: Option<Vec<usize>> = None;
    // The FULL molecular Cartesian third-order tensor, and explicit
    // Cartesian fourth-order quadruples (the two Cartesian-coordinate entry
    // points of response::{cubic_force, quartic_force}).
    let mut run_cubic_tensor = false;
    let mut cubic_tensor_save: Option<PathBuf> = None;
    // The FULL molecular Cartesian fourth-order tensor (0.4.1).
    let mut run_quartic_tensor = false;
    let mut quartic_tensor_save: Option<PathBuf> = None;
    let mut quartic_cartesian: Option<Vec<[usize; 4]>> = None;
    // Arbitrary direction vectors for the --cubic-along/--quartic-along
    // triples: multi-frame XYZ, one displacement pattern per frame.
    let mut pattern_file: Option<PathBuf> = None;
    let mut reduce_kpoints = false;
    let mut nn_model_path: Option<PathBuf> = None;
    let mut nn_model_loaded: Option<crate::nn::NnModel> = None;
    // The setup's network pass, kept with its reverse cache for the consistent
    // gradient of the SAME geometry (one forward pass per run, not two).
    let mut nn_prepared: Option<crate::nn::PreparedForward> = None;
    let mut run_dc = false;
    let mut dc_central_angstrom: Option<f64> = None;
    let mut dc_buffer_angstrom: Option<f64> = None;
    let mut dc_smooth: Option<String> = None;
    let mut dc_preset: Option<String> = None;
    let mut run_dos = false;
    let mut dos_broadening_ev: f64 = 0.1;
    let mut dos_points: usize = 2001;
    let mut dos_save: Option<PathBuf> = None;
    // Every long flag as GIVEN, in order. Two cross-flag rules below need the
    // REQUEST and not only what it parsed into, and neither can be answered
    // from the parsed state: a flag left at its default is indistinguishable
    // from one that was never given, and a flag whose only consumer sits in a
    // branch the run does not take leaves no trace at all. `--static-state`
    // and `--dc` are exactly those two branches, so each carries a small list
    // of what it CAN honour and refuses the rest by name. A flag added to the
    // parser later is therefore refused on those paths until someone
    // classifies it, which is the safe default — the unsafe one is the silence
    // this whole block exists to remove.
    let mut given: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            given.push(args[i].clone());
        }
        match args[i].as_str() {
            "--multipole-rank" => {
                i += 1;
                multipole_rank = args.get(i).and_then(|s| s.parse().ok()).ok_or_else(|| {
                    crate::GxtbError::InvalidInput("--multipole-rank requires an integer".into())
                })?;
                if multipole_rank > crate::multipole::MAX_MULTIPOLE_RANK {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--multipole-rank supports 0..={}",
                        crate::multipole::MAX_MULTIPOLE_RANK
                    )));
                }
                multipole_rank_explicit = true;
            }
            "--multipole-gradient" => {
                i += 1;
                let Some(order) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--multipole-gradient requires the RANK n of the moment to \
                         differentiate (1 = the atomic polar tensor)"
                            .to_string(),
                    ));
                };
                if order == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--multipole-gradient 0 is the derivative of the total charge, which \
                         is zero by particle conservation and is not computed"
                            .to_string(),
                    ));
                }
                if order > crate::multipole::MAX_MULTIPOLE_RANK {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--multipole-gradient supports 1..={}",
                        crate::multipole::MAX_MULTIPOLE_RANK
                    )));
                }
                multipole_gradient = Some(order);
            }
            "--multipole-gradient-convention" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--multipole-gradient-convention requires cartesian, detraced or \
                         buckingham"
                            .to_string(),
                    ));
                };
                multipole_gradient_convention = match value.as_str() {
                    "cartesian" => crate::multipole::MultipoleConvention::Cartesian,
                    "detraced" => crate::multipole::MultipoleConvention::Detraced,
                    "buckingham" => crate::multipole::MultipoleConvention::Buckingham,
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--multipole-gradient-convention '{other}' is not cartesian, \
                             detraced or buckingham"
                        )));
                    }
                };
            }
            "--params" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--params requires a path".to_string(),
                    ));
                };
                params = Some(PathBuf::from(value));
            }
            "--charge" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--charge requires an integer".to_string(),
                    ));
                };
                charge_override = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid charge '{value}'"))
                })?);
            }
            "--multiplicity" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--multiplicity requires an integer".to_string(),
                    ));
                };
                let multiplicity: u8 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid multiplicity '{value}'"))
                })?;
                if multiplicity == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "multiplicity must be at least 1".to_string(),
                    ));
                }
                multiplicity_override = Some(multiplicity);
            }
            "--uhf" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--uhf requires an integer".to_string(),
                    ));
                };
                let unpaired: u8 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --uhf value '{value}'"))
                })?;
                multiplicity_override = Some(unpaired.checked_add(1).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!("invalid --uhf value '{value}'"))
                })?);
            }
            "--bohr" => unit = CoordinateUnit::Bohr,
            "--angstrom" => unit = CoordinateUnit::Angstrom,
            "--static-state" => use_generated_scf = false,
            "--scf-verbose" => scf_verbose = true,
            "--mixer" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mixer requires one of: hybrid, legacy, cdiis, adiis, gdm, soscf, \
                         adiis-cdiis-soscf, adiis-gdm"
                            .to_string(),
                    ));
                };
                scf_mixer = Some(crate::accel::MixerKind::parse(value).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!(
                        "unknown --mixer '{value}' (expected hybrid, legacy, cdiis, adiis, gdm, soscf, \
                         adiis-cdiis-soscf or adiis-gdm)"
                    ))
                })?);
            }
            "--orbitals" => print_orbitals = true,
            "--phonons-band" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-band requires a path spec 'q1,q2,q3:q4,q5,q6:...' \
                         (fractional q vertices separated by ':')"
                            .to_string(),
                    ));
                };
                phonons_band = Some(parse_band_path(value)?);
            }
            "--phonons-band-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-band-points requires a positive integer".to_string(),
                    ));
                };
                let parsed: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --phonons-band-points value '{value}'"
                    ))
                })?;
                if parsed == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-band-points must be positive".to_string(),
                    ));
                }
                phonons_band_points = Some(parsed);
            }
            "--phonons-band-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-band-save requires a path".to_string(),
                    ));
                };
                phonons_band_save = Some(PathBuf::from(value));
            }
            "--nac" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nac requires a mode: report, replace:FILE or approx-mulliken"
                            .to_string(),
                    ));
                };
                nac_mode = Some(match value.as_str() {
                    "report" => NacMode::Report,
                    "approx-mulliken" => NacMode::ApproxMulliken,
                    other => match other.strip_prefix("replace:") {
                        Some(file) if !file.is_empty() => NacMode::Replace(PathBuf::from(file)),
                        _ => {
                            return Err(crate::GxtbError::InvalidInput(format!(
                                "invalid --nac mode '{other}' (report, replace:FILE or \
                                 approx-mulliken)"
                            )));
                        }
                    },
                });
            }
            "--nac-epsilon" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nac-epsilon requires a positive dielectric constant".to_string(),
                    ));
                };
                let parsed: f64 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --nac-epsilon value '{value}'"))
                })?;
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nac-epsilon must be positive and finite, got {parsed}"
                    )));
                }
                nac_epsilon = Some(parsed);
            }
            "--phonons" => {
                let mut grid = [0usize; 3];
                for slot in grid.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--phonons requires three positive integers (n1 n2 n3): the \
                             BvK supercell whose commensurate q grid is computed"
                                .to_string(),
                        ));
                    };
                    *slot = value.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!("invalid --phonons value '{value}'"))
                    })?;
                    if *slot == 0 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--phonons replication must be positive".to_string(),
                        ));
                    }
                }
                run_phonons = Some(grid);
            }
            "--phonons-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-save requires a path".to_string(),
                    ));
                };
                phonons_save = Some(PathBuf::from(value));
            }
            "--phonons-vectors-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--phonons-vectors-save requires a path".to_string(),
                    ));
                };
                phonons_vectors_save = Some(PathBuf::from(value));
            }
            "--gruneisen" => {
                let mut grid = [0usize; 3];
                for slot in grid.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--gruneisen requires three positive integers (n1 n2 n3): the \
                             BvK supercell whose commensurate q grid the mode Gruneisen \
                             parameters are computed on"
                                .to_string(),
                        ));
                    };
                    *slot = value.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --gruneisen value '{value}'"
                        ))
                    })?;
                    if *slot == 0 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--gruneisen replication must be positive".to_string(),
                        ));
                    }
                }
                run_gruneisen = Some(grid);
            }
            "--gruneisen-bulk-modulus" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--gruneisen-bulk-modulus requires a value in GPa".to_string(),
                    ));
                };
                let parsed: f64 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --gruneisen-bulk-modulus value '{value}'"
                    ))
                })?;
                // NaN-safe: the negated form rejects NaN too.
                if !(parsed > 0.0 && parsed.is_finite()) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--gruneisen-bulk-modulus must be a positive finite pressure in \
                         GPa, got {value}"
                    )));
                }
                gruneisen_bulk_modulus_gpa = Some(parsed);
            }
            "--phonon-thermo" => {
                phonon_thermo = Some(parse_replication(
                    &args,
                    &mut i,
                    "--phonon-thermo",
                    "the BvK torus whose commensurate q grid the harmonic \
                     thermodynamic sums run over",
                )?);
            }
            "--electrostriction" => {
                electrostriction = Some(parse_replication(
                    &args,
                    &mut i,
                    "--electrostriction",
                    "the BvK torus every eps_inf is solved on",
                )?);
            }
            "--electrostriction-route" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--electrostriction-route requires strain-differences or analytic"
                            .to_string(),
                    ));
                };
                electrostriction_route = Some(value.clone());
            }
            "--electrostriction-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--electrostriction-step requires the COARSEST Voigt amplitude (the arbitration also evaluates h/2 and h/4)"
                            .to_string(),
                    ));
                };
                electrostriction_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --electrostriction-step '{value}'"
                    ))
                })?);
            }
            "--electrostriction-columns" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--electrostriction-columns requires a comma-separated list from xx,yy,zz,yz,xz,xy"
                            .to_string(),
                    ));
                };
                electrostriction_columns =
                    Some(parse_voigt_mask(value, "--electrostriction-columns")?);
            }
            "--electrostriction-rotation-probe" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--electrostriction-rotation-probe requires a SHEAR column (yz, xz or xy): it applies the ANTISYMMETRIC deformation of that index pair and compares the response with the commutator it must equal"
                            .to_string(),
                    ));
                };
                electrostriction_rotation = Some(value.clone());
            }
            "--piezo-higher" => {
                piezo_higher = Some(parse_replication(
                    &args,
                    &mut i,
                    "--piezo-higher",
                    "the BvK torus every Berry string of every corner runs on",
                )?);
            }
            "--piezo-higher-route" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-higher-route requires strain-differences or analytic".to_string(),
                    ));
                };
                piezo_higher_route = Some(value.clone());
            }
            "--piezo-higher-inner-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-higher-inner-step requires the strain step INSIDE each piezoelectric tensor"
                            .to_string(),
                    ));
                };
                piezo_higher_inner_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --piezo-higher-inner-step '{value}'"
                    ))
                })?);
            }
            "--piezo-higher-outer-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-higher-outer-step requires the COARSEST outer Voigt amplitude; it must be at least 4x the inner step"
                            .to_string(),
                    ));
                };
                piezo_higher_outer_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --piezo-higher-outer-step '{value}'"
                    ))
                })?);
            }
            "--piezo-higher-columns" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-higher-columns requires a comma-separated list from xx,yy,zz,yz,xz,xy (the I columns of e)"
                            .to_string(),
                    ));
                };
                piezo_higher_columns = Some(parse_voigt_mask(value, "--piezo-higher-columns")?);
            }
            "--piezo-higher-directions" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-higher-directions requires a comma-separated list from xx,yy,zz,yz,xz,xy (the J directions differentiated along)"
                            .to_string(),
                    ));
                };
                piezo_higher_directions =
                    Some(parse_voigt_mask(value, "--piezo-higher-directions")?);
            }
            "--piezo-higher-relax-ions" => {
                piezo_higher_relax_ions = true;
            }
            "--elph" => {
                elph = Some(parse_replication(
                    &args,
                    &mut i,
                    "--elph",
                    "the BvK torus the electron-phonon vertex and its commensurate q grid live on",
                )?);
            }
            "--elph-q-mesh" => {
                elph_q_mesh = Some(parse_replication(
                    &args,
                    &mut i,
                    "--elph-q-mesh",
                    "the q mesh; each factor must DIVIDE the --elph replication",
                )?);
            }
            "--elph-smearing" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-smearing requires sigma_F in Hartree (the ELECTRONIC width of the Fermi-surface double delta; an INPUT, never modelled)"
                            .to_string(),
                    ));
                };
                elph_smearing = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --elph-smearing '{value}'"))
                })?);
            }
            "--elph-phonon-smearing" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-phonon-smearing requires sigma_ph in Hartree (the PHONON width of delta(w - w_qv); a SEPARATE input on a separate energy scale)"
                            .to_string(),
                    ));
                };
                elph_phonon_smearing = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --elph-phonon-smearing '{value}'"
                    ))
                })?);
            }
            "--elph-mu-star" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-mu-star requires the Coulomb pseudopotential mu* (an INPUT of the Allen-Dynes FIT FORMULA; it is never modelled)"
                            .to_string(),
                    ));
                };
                elph_mu_star = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --elph-mu-star '{value}'"))
                })?);
            }
            "--elph-smearing-ladder" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-smearing-ladder requires comma-separated sigma_F values in Hartree"
                            .to_string(),
                    ));
                };
                elph_ladder = Some(parse_float_list(value, "--elph-smearing-ladder")?);
            }
            "--elph-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-points requires a grid point count for alpha^2 F".to_string(),
                    ));
                };
                elph_points = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --elph-points '{value}'"))
                })?);
            }
            "--elph-acoustic-cutoff" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-acoustic-cutoff requires a frequency in cm^-1 below which a branch is EXCLUDED and named"
                            .to_string(),
                    ));
                };
                elph_acoustic_cutoff = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --elph-acoustic-cutoff '{value}'"
                    ))
                })?);
            }
            "--elph-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elph-save requires a path".to_string(),
                    ));
                };
                elph_save = Some(PathBuf::from(value));
            }
            "--crystal-ir" => {
                crystal_ir = Some(parse_replication(
                    &args,
                    &mut i,
                    "--crystal-ir",
                    "the BvK torus the Gamma spectrum and the Born charges are computed on",
                )?);
            }
            "--crystal-ir-epsilon" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-epsilon requires the high-frequency dielectric constant"
                            .to_string(),
                    ));
                };
                crystal_ir_epsilon = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --crystal-ir-epsilon '{value}'"
                    ))
                })?);
            }
            "--crystal-ir-damping" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-damping requires gamma in cm^-1 (an INPUT; it is never \
                         modelled)"
                            .to_string(),
                    ));
                };
                crystal_ir_damping = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --crystal-ir-damping '{value}'"
                    ))
                })?);
            }
            "--crystal-ir-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-save requires a path".to_string(),
                    ));
                };
                crystal_ir_save = Some(PathBuf::from(value));
            }
            "--crystal-ir-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-points requires a positive grid point count".to_string(),
                    ));
                };
                crystal_ir_points = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --crystal-ir-points '{value}'"))
                })?);
            }
            "--crystal-ir-stop" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-stop requires an upper frequency in cm^-1".to_string(),
                    ));
                };
                crystal_ir_stop = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --crystal-ir-stop '{value}'"))
                })?);
            }
            "--crystal-ir-born" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--crystal-ir-born requires 'model' or 'dfpt'".to_string(),
                    ));
                };
                // Validated at PARSE time so an unknown spelling costs no SCF.
                let _ = crate::phonon::dielectric::BornSource::parse(value)?;
                crystal_ir_born = Some(value.clone());
            }
            "--qha" => {
                qha = Some(parse_replication(
                    &args,
                    &mut i,
                    "--qha",
                    "the BvK torus the phonon spectrum is computed on at every sampled volume",
                )?);
            }
            "--qha-scales" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--qha-scales requires at least five comma-separated linear scale \
                         factors, e.g. 0.97,0.985,1.0,1.015,1.03"
                            .to_string(),
                    ));
                };
                qha_scales = Some(parse_float_list(value, "--qha-scales")?);
            }
            "--qha-temperatures" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--qha-temperatures requires comma-separated temperatures in K".to_string(),
                    ));
                };
                qha_temperatures = Some(parse_float_list(value, "--qha-temperatures")?);
            }
            "--qha-form" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--qha-form requires birch-murnaghan or vinet".to_string(),
                    ));
                };
                match value.as_str() {
                    "birch-murnaghan" | "vinet" => qha_form = Some(value.clone()),
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --qha-form '{other}' (expected birch-murnaghan or vinet)"
                        )));
                    }
                }
            }
            "--phonon-thermo-exclude-imaginary" => {
                phonon_thermo_exclude_imaginary = true;
            }
            "--elastic-moduli" => {
                run_elastic_moduli = true;
            }
            "--eos" => {
                run_eos = true;
            }
            "--quartic-fc" => {
                quartic_fc = Some(parse_replication(
                    &args,
                    &mut i,
                    "--quartic-fc",
                    "the BvK torus the fourth-order force constants are \
                     differentiated on",
                )?);
            }
            "--quartic-fc-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-fc-save requires a path".to_string(),
                    ));
                };
                quartic_fc_save = Some(PathBuf::from(value));
            }
            "--quartic-fc-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-fc-step requires a displacement in bohr".to_string(),
                    ));
                };
                let parsed: f64 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --quartic-fc-step value '{value}'"
                    ))
                })?;
                if !(parsed > 0.0 && parsed < 0.1) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--quartic-fc-step must satisfy 0 < h < 0.1 bohr, got {value}"
                    )));
                }
                quartic_fc_step = Some(parsed);
            }
            "--mixed-derivatives" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mixed-derivatives requires a slot list such as \
                         \"c0,c0,e1;c3,c3,e0,e1\" (c = Cartesian coordinate, e = engineering \
                         Voigt strain, f = field axis)"
                            .to_string(),
                    ));
                };
                mixed_derivatives_spec = Some(value.clone());
            }
            "--quartic-fc-route" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-fc-route requires analytic or hessian-differences".to_string(),
                    ));
                };
                match value.as_str() {
                    "analytic" | "hessian-differences" => quartic_fc_route = Some(value.clone()),
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --quartic-fc-route '{other}' (expected analytic or \
                             hessian-differences)"
                        )));
                    }
                }
            }
            "--static-dielectric" => {
                static_dielectric = Some(parse_replication(
                    &args,
                    &mut i,
                    "--static-dielectric",
                    "the BvK torus the Gamma spectrum and the Born charges are \
                     computed on",
                )?);
            }
            "--static-dielectric-epsilon" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--static-dielectric-epsilon requires the high-frequency \
                         dielectric constant"
                            .to_string(),
                    ));
                };
                let parsed: f64 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --static-dielectric-epsilon value '{value}'"
                    ))
                })?;
                if !(parsed > 0.0 && parsed.is_finite()) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--static-dielectric-epsilon must be positive and finite, got {value}"
                    )));
                }
                static_dielectric_epsilon = Some(parsed);
            }
            "--dielectric-tensor" => {
                dielectric_tensor = Some(parse_replication(
                    &args,
                    &mut i,
                    "--dielectric-tensor",
                    "the BvK torus the d/dk field response is solved on (eps_inf \
                     converges to its dense-k limit in THIS number)",
                )?);
            }
            "--periodic-beta" => {
                periodic_beta = Some(parse_replication(
                    &args,
                    &mut i,
                    "--periodic-beta",
                    "the BvK torus the three field legs are solved on (beta^cell converges \
                     to its dense-k limit in THIS number; the printed interchange residue says \
                     how far it is)",
                )?);
            }
            "--periodic-raman" => {
                periodic_raman = Some(parse_replication(
                    &args,
                    &mut i,
                    "--periodic-raman",
                    "the BvK torus the field legs and the six pair solves are solved on \
                     (dalpha^cell/du converges to its dense-k limit in THIS number; the printed \
                     grid residue says how far it is)",
                )?);
            }
            "--periodic-raman-modes" => {
                periodic_raman_modes = true;
            }
            "--dielectric-q" => {
                dielectric_q = Some(parse_replication(
                    &args,
                    &mut i,
                    "--dielectric-q",
                    "the BvK torus the (k+q, k) solve runs on; the q of --dielectric-q-point \
                     must be commensurate with it (q_i * N_i an integer)",
                )?);
            }
            "--dielectric-q-point" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dielectric-q-point requires Q1,Q2,Q3 (fractional, primitive \
                         reciprocal units; for example 0.5,0,0)"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').map(|s| s.trim()).collect();
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--dielectric-q-point '{value}' must have three comma-separated \
                         components"
                    )));
                }
                let mut q = [0.0f64; 3];
                for (axis, part) in parts.iter().enumerate() {
                    q[axis] = part.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --dielectric-q-point component '{part}'"
                        ))
                    })?;
                    if !q[axis].is_finite() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--dielectric-q-point component '{part}' is not finite"
                        )));
                    }
                }
                dielectric_q_point = Some(q);
            }
            "--dielectric-tensor-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dielectric-tensor-save requires a path".to_string(),
                    ));
                };
                dielectric_tensor_save = Some(PathBuf::from(value));
            }
            "--quantum-metric" => {
                quantum_metric = Some(parse_replication(
                    &args,
                    &mut i,
                    "--quantum-metric",
                    "the k grid the metric of the occupied bands is averaged over",
                )?);
            }
            "--quantum-metric-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-metric-save requires a path".to_string(),
                    ));
                };
                quantum_metric_save = Some(PathBuf::from(value));
            }
            "--born-charges" => {
                born_charges = Some(parse_replication(
                    &args,
                    &mut i,
                    "--born-charges",
                    "the BvK torus the Born effective charges are computed on",
                )?);
            }
            "--born-charges-source" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--born-charges-source requires 'model' or 'dfpt'".to_string(),
                    ));
                };
                born_charges_source = Some(crate::dfpt::report::BornChargeSource::parse(value)?);
            }
            "--born-charges-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--born-charges-save requires a path".to_string(),
                    ));
                };
                born_charges_save = Some(PathBuf::from(value));
            }
            "--berry-polarization" => {
                berry_polarization = Some(parse_replication(
                    &args,
                    &mut i,
                    "--berry-polarization",
                    "the BvK torus the Wilson loop runs on (a direction with fewer than \
                     three divisions carries NO string)",
                )?);
            }
            "--berry-polarization-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--berry-polarization-save requires a path".to_string(),
                    ));
                };
                berry_polarization_save = Some(PathBuf::from(value));
            }
            "--quantum-hall" => {
                quantum_hall = Some(parse_replication(
                    &args,
                    &mut i,
                    "--quantum-hall",
                    "the BvK torus the ZERO-FIELD state is converged on before the \
                     Peierls phase is applied (the magnetic supercell is a further q \
                     cells on top of it)",
                )?);
            }
            "--effective-mass" => {
                effective_mass = Some(parse_replication(
                    &args,
                    &mut i,
                    "--effective-mass",
                    "the BvK torus whose converged Fock the bands are Fourier-interpolated \
                     from; the interpolant's resolution is set by THIS grid, never by how \
                     densely k is sampled",
                )?);
            }
            "--wannier-flow" => {
                wannier_flow = Some(parse_replication(
                    &args,
                    &mut i,
                    "--wannier-flow",
                    "the BvK torus the occupied manifold is taken from",
                )?);
            }
            "--wannier-flow-axes" => {
                let mut axes = [0usize; 2];
                for slot in axes.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--wannier-flow-axes requires TWO lattice-axis indices in \
                             1, 2, 3: the axis the Wilson LOOP runs along, then the axis \
                             the FLOW is parameterized by"
                                .to_string(),
                        ));
                    };
                    let Ok(parsed) = value.trim().parse::<usize>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --wannier-flow-axes axis '{value}' (1, 2 or 3)"
                        )));
                    };
                    if !(1..=3).contains(&parsed) {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--wannier-flow-axes indices are 1, 2 or 3, got {parsed}"
                        )));
                    }
                    *slot = parsed - 1;
                }
                if axes[0] == axes[1] {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-axes needs two DISTINCT lattice axes".to_string(),
                    ));
                }
                wannier_flow_axes = Some((axes[0], axes[1]));
            }
            "--wannier-flow-loop" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-loop requires the number of Wilson-loop divisions \
                         (at least 2)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<usize>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --wannier-flow-loop value '{value}'"
                    )));
                };
                if parsed < 2 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--wannier-flow-loop must be at least 2 (one point is not a loop), \
                         got {parsed}"
                    )));
                }
                wannier_flow_loop = Some(parsed);
            }
            "--wannier-flow-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-points requires the number of flow points across \
                         the Brillouin zone (at least 3)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<usize>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --wannier-flow-points value '{value}'"
                    )));
                };
                if parsed < 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--wannier-flow-points must be at least 3 (two cannot resolve a \
                         winding), got {parsed}"
                    )));
                }
                wannier_flow_points = Some(parsed);
            }
            "--wannier-flow-offset" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-offset requires the fractional coordinate of the \
                         THIRD axis (the plane the flow lives in)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --wannier-flow-offset value '{value}'"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--wannier-flow-offset must be finite, got {parsed}"
                    )));
                }
                wannier_flow_offset = Some(parsed);
            }
            "--wannier-flow-spin" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-spin requires 'alpha' or 'beta' (the two channels \
                         of a collinear open shell have different occupied subspaces and \
                         therefore different charge centres)"
                            .to_string(),
                    ));
                };
                wannier_flow_spin = Some(match value.as_str() {
                    "alpha" => crate::dfpt::ground_state::ReferenceChannel::Alpha,
                    "beta" => crate::dfpt::ground_state::ReferenceChannel::Beta,
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "unknown --wannier-flow-spin channel '{other}': use 'alpha' or \
                             'beta'"
                        )));
                    }
                });
            }
            "--wannier-flow-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--wannier-flow-save requires a path".to_string(),
                    ));
                };
                wannier_flow_save = Some(PathBuf::from(value));
            }
            "--transport" => {
                transport = Some(parse_replication(
                    &args,
                    &mut i,
                    "--transport",
                    "the BvK torus whose converged Fock the band velocities are read from \
                     (the transport k mesh is a separate, and usually much finer, grid \
                     over the SAME interpolant)",
                )?);
            }
            "--transport-mesh" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-mesh requires the Gamma-centered transport k mesh, as \
                         M or M1,M2,M3"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 1 && parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--transport-mesh takes ONE division count or THREE \
                         comma-separated ones, got '{value}'"
                    )));
                }
                let mut divisions = [0usize; 3];
                for axis in 0..3 {
                    let text = parts[if parts.len() == 1 { 0 } else { axis }];
                    let Ok(parsed) = text.trim().parse::<usize>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --transport-mesh division '{text}'"
                        )));
                    };
                    if parsed == 0 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--transport-mesh divisions must be positive".to_string(),
                        ));
                    }
                    divisions[axis] = parsed;
                }
                transport_mesh = Some(divisions);
            }
            "--transport-temperature" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-temperature requires one or more temperatures in \
                         kelvin, comma separated (the transport tensors are functions OF \
                         temperature, so there is no default)"
                            .to_string(),
                    ));
                };
                let mut ladder = Vec::new();
                for text in value.split(',') {
                    let Ok(parsed) = text.trim().parse::<f64>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --transport-temperature value '{text}'"
                        )));
                    };
                    if !(parsed.is_finite() && parsed > 0.0) {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--transport-temperature values must be finite and positive, \
                             got {parsed}"
                        )));
                    }
                    ladder.push(parsed);
                }
                if ladder.is_empty() {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-temperature needs at least one temperature".to_string(),
                    ));
                }
                transport_temperature = Some(ladder);
            }
            "--transport-doping" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-doping requires the electrons ADDED per primitive cell \
                         (negative removes them)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --transport-doping value '{value}'"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--transport-doping must be finite, got {parsed}"
                    )));
                }
                transport_doping = Some(parsed);
            }
            "--transport-mu" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-mu requires the chemical potential in Eh (it REPLACES \
                         the carrier-count solve)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --transport-mu value '{value}'"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--transport-mu must be finite, got {parsed}"
                    )));
                }
                transport_mu = Some(parsed);
            }
            "--transport-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--transport-save requires a path".to_string(),
                    ));
                };
                transport_save = Some(PathBuf::from(value));
            }
            "--berry-dipole" => {
                berry_dipole = Some(parse_replication(
                    &args,
                    &mut i,
                    "--berry-dipole",
                    "the BvK torus whose converged Fock the bands are interpolated from (the \
                     dipole k mesh is a separate, usually finer, grid over the SAME \
                     interpolant)",
                )?);
            }
            "--berry-dipole-mesh" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--berry-dipole-mesh requires the dipole k mesh, as M or M1,M2,M3"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 1 && parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--berry-dipole-mesh takes ONE division count or THREE comma-separated \
                         ones, got '{value}'"
                    )));
                }
                let mut divisions = [0usize; 3];
                for axis in 0..3 {
                    let text = parts[if parts.len() == 1 { 0 } else { axis }];
                    let Ok(parsed) = text.trim().parse::<usize>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --berry-dipole-mesh value '{value}'"
                        )));
                    };
                    if parsed < 3 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--berry-dipole-mesh needs at least 3 divisions along every axis \
                             (a plaquette needs a neighbour on each side)"
                                .to_string(),
                        ));
                    }
                    divisions[axis] = parsed;
                }
                berry_dipole_mesh = Some(divisions);
            }
            "--berry-dipole-temperature" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--berry-dipole-temperature requires the temperature in kelvin (the \
                         dipole is a Fermi-surface integral whose window IS the temperature, \
                         so there is no default)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --berry-dipole-temperature value '{value}'"
                    )));
                };
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--berry-dipole-temperature must be finite and positive, got {value}"
                    )));
                }
                berry_dipole_temperature = Some(parsed);
            }
            "--berry-dipole-doping" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--berry-dipole-doping requires the electrons ADDED per primitive \
                         cell (negative removes them)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --berry-dipole-doping value '{value}'"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--berry-dipole-doping must be finite, got {value}"
                    )));
                }
                berry_dipole_doping = Some(parsed);
            }
            "--berry-dipole-mu" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--berry-dipole-mu requires the chemical potential in Eh (it REPLACES \
                         the carrier-count solve)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --berry-dipole-mu value '{value}'"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--berry-dipole-mu must be finite, got {value}"
                    )));
                }
                berry_dipole_mu = Some(parsed);
            }
            "--berry-dipole-unshifted" => {
                berry_dipole_unshifted = true;
            }
            "--effective-mass-k" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--effective-mass-k requires the FRACTIONAL k point as K1,K2,K3 \
                         (primitive reciprocal units), e.g. 0,0,0 for Gamma"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--effective-mass-k takes THREE comma-separated fractional \
                         coordinates, got '{value}'"
                    )));
                }
                let mut point = [0.0f64; 3];
                for (slot, text) in point.iter_mut().zip(parts.iter()) {
                    let Ok(parsed) = text.trim().parse::<f64>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --effective-mass-k coordinate '{text}'"
                        )));
                    };
                    if !parsed.is_finite() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--effective-mass-k coordinates must be finite, got '{text}'"
                        )));
                    }
                    *slot = parsed;
                }
                effective_mass_k = Some(point);
            }
            "--effective-mass-tolerance" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--effective-mass-tolerance requires the energy window (Eh) that \
                         groups bands into one degenerate multiplet"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --effective-mass-tolerance value '{value}'"
                    )));
                };
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--effective-mass-tolerance must be finite and positive, got {parsed}"
                    )));
                }
                effective_mass_tolerance = Some(parsed);
            }
            "--effective-mass-spin" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--effective-mass-spin requires 'alpha' or 'beta' (the two channels \
                         of a collinear open shell have different Fock blocks and therefore \
                         different bands, velocities and masses)"
                            .to_string(),
                    ));
                };
                effective_mass_spin = Some(match value.as_str() {
                    "alpha" => crate::dfpt::ground_state::ReferenceChannel::Alpha,
                    "beta" => crate::dfpt::ground_state::ReferenceChannel::Beta,
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "unknown --effective-mass-spin channel '{other}': use 'alpha' \
                             or 'beta'"
                        )));
                    }
                });
            }
            "--effective-mass-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--effective-mass-save requires a path".to_string(),
                    ));
                };
                effective_mass_save = Some(PathBuf::from(value));
            }
            "--quantum-hall-field" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-field requires the magnetic field normal to the \
                         flux plane, in ATOMIC UNITS (suffix 'T' for tesla)"
                            .to_string(),
                    ));
                };
                let (number, scale) = match value.strip_suffix('T') {
                    Some(rest) => (rest, 1.0 / crate::magnetic::field::TESLA_PER_ATOMIC_UNIT),
                    None => (value.as_str(), 1.0),
                };
                let Ok(parsed) = number.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --quantum-hall-field value '{value}' (a number in atomic \
                         units, or a number followed by 'T' for tesla)"
                    )));
                };
                if !parsed.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--quantum-hall-field must be finite, got {value}"
                    )));
                }
                quantum_hall_field = Some(parsed * scale);
            }
            "--quantum-hall-flux" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-flux requires the flux per cell as an EXACT \
                         fraction of the flux quantum, written P/Q (e.g. 1/3)"
                            .to_string(),
                    ));
                };
                let Some((left, right)) = value.split_once('/') else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --quantum-hall-flux value '{value}': write it as P/Q \
                         (e.g. 1/3), because the admissible set IS the set of fractions"
                    )));
                };
                let (Ok(p), Ok(q)) = (left.trim().parse::<i64>(), right.trim().parse::<usize>())
                else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --quantum-hall-flux value '{value}': P must be an integer \
                         and Q a positive integer"
                    )));
                };
                if q == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-flux needs a positive denominator".to_string(),
                    ));
                }
                quantum_hall_flux = Some((p, q));
            }
            "--quantum-hall-spin" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-spin requires 'alpha' or 'beta' (the two channels \
                         of a collinear open shell have different Fock blocks and \
                         therefore different magnetic spectra)"
                            .to_string(),
                    ));
                };
                quantum_hall_spin = Some(match value.as_str() {
                    "alpha" => crate::dfpt::ground_state::ReferenceChannel::Alpha,
                    "beta" => crate::dfpt::ground_state::ReferenceChannel::Beta,
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "unknown --quantum-hall-spin channel '{other}': use 'alpha' or \
                             'beta'"
                        )));
                    }
                });
            }
            "--quantum-hall-plane" => {
                let mut axes = [0usize; 2];
                for slot in axes.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--quantum-hall-plane requires TWO lattice-axis indices in \
                             1..3 (the plane the flux threads)"
                                .to_string(),
                        ));
                    };
                    let Ok(parsed) = value.trim().parse::<usize>() else {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --quantum-hall-plane axis '{value}' (1, 2 or 3)"
                        )));
                    };
                    if parsed == 0 || parsed > 3 {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--quantum-hall-plane axes are 1, 2 or 3, got {parsed}"
                        )));
                    }
                    *slot = parsed - 1;
                }
                if axes[0] == axes[1] {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-plane needs two DISTINCT lattice axes".to_string(),
                    ));
                }
                quantum_hall_plane = Some((axes[0], axes[1]));
            }
            "--quantum-hall-max-q" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-max-q requires the magnetic-supercell budget \
                         (the largest flux denominator q that will be accepted)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<usize>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --quantum-hall-max-q value '{value}'"
                    )));
                };
                if parsed == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-max-q must be at least 1".to_string(),
                    ));
                }
                quantum_hall_max_q = Some(parsed);
            }
            "--quantum-hall-mesh" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-mesh requires the number of k divisions along \
                         each plane axis (at least 3)"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<usize>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --quantum-hall-mesh value '{value}'"
                    )));
                };
                if parsed < 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--quantum-hall-mesh must be at least 3 (two points cannot \
                         resolve a winding), got {parsed}"
                    )));
                }
                quantum_hall_mesh = Some(parsed);
            }
            "--quantum-hall-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quantum-hall-save requires a path".to_string(),
                    ));
                };
                quantum_hall_save = Some(PathBuf::from(value));
            }
            "--piezo" => {
                piezo = Some(parse_replication(
                    &args,
                    &mut i,
                    "--piezo",
                    "the BvK torus the Berry strings run on (a direction with fewer \
                     than three divisions carries NO string, and the polarization \
                     components that depend on it stay undetermined)",
                )?);
            }
            "--piezo-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-step requires a float (dimensionless Voigt strain \
                         amplitude)"
                            .to_string(),
                    ));
                };
                piezo_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --piezo-step '{value}'"))
                })?);
            }
            "--piezo-relax-ions" => piezo_relax_ions = true,
            "--piezo-strain-charge" => piezo_strain_charge = true,
            "--piezo-columns" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-columns requires a comma-separated list of Voigt \
                         columns from xx,yy,zz,yz,xz,xy"
                            .to_string(),
                    ));
                };
                piezo_columns = Some(parse_voigt_mask(value, "--piezo-columns")?);
            }
            "--piezo-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--piezo-save requires a path".to_string(),
                    ));
                };
                piezo_save = Some(PathBuf::from(value));
            }
            "--hyperfine" => {
                run_hyperfine = true;
            }
            "--magnetizability" => {
                run_magnetizability = true;
            }
            "--magnetizability-gradient" => {
                run_magnetizability_gradient = true;
            }
            "--hypermagnetizability" => {
                run_hypermagnetizability = true;
            }
            "--cotton-mouton" => {
                run_cotton_mouton = true;
            }
            "--cotton-mouton-response-iterations" => {
                i += 1;
                cotton_mouton_iterations = Some(args.get(i).and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0).ok_or_else(|| crate::GxtbError::InvalidInput(
                        "--cotton-mouton-response-iterations needs a positive integer".into()
                    ))?);
            }
            "--cotton-mouton-temperature" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cotton-mouton-temperature requires the temperature in kelvin the \
                         Langevin term of the molar Cotton-Mouton constant is taken at"
                            .to_string(),
                    ));
                };
                let Ok(parsed) = value.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "invalid --cotton-mouton-temperature value '{value}'"
                    )));
                };
                if !(parsed.is_finite() && parsed > 0.0) {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--cotton-mouton-temperature must be finite and positive, got {value}"
                    )));
                }
                cotton_mouton_temperature = Some(parsed);
            }
            "--g-tensor" => {
                run_g_tensor = true;
            }
            "--magnetoelectric" => {
                run_magnetoelectric = true;
            }
            "--optical-activity" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--optical-activity requires a comma-separated list of frequencies in Eh \
                         (for example '0.02,0.04')"
                            .to_string(),
                    ));
                };
                let mut omegas = Vec::new();
                for field in value.split(',') {
                    let field = field.trim();
                    if field.is_empty() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--optical-activity '{value}' has an empty frequency field"
                        )));
                    }
                    omegas.push(field.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --optical-activity frequency '{field}' (Eh)"
                        ))
                    })?);
                }
                optical_activity_omegas = Some(omegas);
            }
            "--optical-activity-origin" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--optical-activity-origin requires X,Y,Z in bohr".to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').map(|s| s.trim()).collect();
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--optical-activity-origin '{value}' must have three comma-separated \
                         components (bohr)"
                    )));
                }
                let mut origin = [0.0f64; 3];
                for (axis, part) in parts.iter().enumerate() {
                    origin[axis] = part.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --optical-activity-origin component '{part}'"
                        ))
                    })?;
                }
                optical_activity_origin = Some(origin);
            }
            "--roa" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--roa requires the laser frequency W in hartree".to_string(),
                    ));
                };
                let omega = value.trim().parse::<f64>().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --roa laser frequency '{value}' (Eh)"
                    ))
                })?;
                roa_omega = Some(omega);
            }
            "--moke" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--moke requires a comma-separated list of frequencies in Eh (for \
                         example '0.02,0.04')"
                            .to_string(),
                    ));
                };
                let mut omegas = Vec::new();
                for field in value.split(',') {
                    let field = field.trim();
                    if field.is_empty() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--moke '{value}' has an empty frequency field"
                        )));
                    }
                    omegas.push(field.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --moke frequency '{field}' (Eh)"
                        ))
                    })?);
                }
                moke_omegas = Some(omegas);
            }
            "--spinor-alpha" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--spinor-alpha requires a comma-separated list of frequencies in Eh (for \
                         example '0.02,-0.02')"
                            .to_string(),
                    ));
                };
                let mut omegas = Vec::new();
                for field in value.split(',') {
                    let field = field.trim();
                    if field.is_empty() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--spinor-alpha '{value}' has an empty frequency field"
                        )));
                    }
                    omegas.push(field.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --spinor-alpha frequency '{field}' (Eh)"
                        ))
                    })?);
                }
                spinor_alpha_omegas = Some(omegas);
            }
            "--heisenberg" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--heisenberg requires the two spin sites as 1-based atom lists \
                         'A:B' (for example '1,2:5-7')"
                            .to_string(),
                    ));
                };
                heisenberg_sites = Some(parse_heisenberg_sites(value)?);
            }
            "--heisenberg-unpaired" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--heisenberg-unpaired requires the unpaired-electron counts of the \
                         two sites 'NA,NB' (for example '1,1')"
                            .to_string(),
                    ));
                };
                let counts: Vec<&str> = value.split(',').map(str::trim).collect();
                let parsed: Vec<u32> = counts
                    .iter()
                    .map(|field| field.parse::<u32>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --heisenberg-unpaired '{value}': expected two \
                             non-negative integers 'NA,NB'"
                        ))
                    })?;
                let [n_a, n_b] = parsed[..] else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--heisenberg-unpaired '{value}' must name exactly two counts 'NA,NB'"
                    )));
                };
                heisenberg_unpaired = Some((n_a, n_b));
            }
            "--mcd" => {
                run_mcd = true;
            }
            "--td-ecd-giao" => {
                run_td_ecd_giao = true;
            }
            "--td-ecd-giao-full-phase" => {
                run_td_ecd_giao = true;
                ecd_full_phase = true;
            }
            "--td-ecd-giao-tda" => {
                run_td_ecd_giao = true;
                ecd_tda = true;
            }
            "--spin-spiral" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--spin-spiral requires F1,F2,F3: the spiral wavevector as fractions of \
                         the primitive reciprocal lattice"
                            .to_string(),
                    ));
                };
                let fields: Vec<&str> = value.split(',').map(str::trim).collect();
                if fields.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--spin-spiral {value:?}: expected three comma-separated fractions"
                    )));
                }
                let mut fraction = [0.0_f64; 3];
                for (component, field) in fields.iter().enumerate() {
                    fraction[component] = field.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "--spin-spiral: {field:?} is not a number"
                        ))
                    })?;
                }
                spin_spiral = Some(fraction);
            }
            "--spiral-factors" => {
                let mut factors = [0usize; 3];
                for slot in &mut factors {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--spiral-factors requires three positive integers N1 N2 N3"
                                .to_string(),
                        ));
                    };
                    *slot = value.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "--spiral-factors: {value:?} is not a positive integer"
                        ))
                    })?;
                }
                spiral_factors = Some(factors);
            }
            "--spiral-cone" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--spiral-cone requires the cone half-angle in degrees".to_string(),
                    ));
                };
                spiral_cone_degrees = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "--spiral-cone: {value:?} is not an angle in degrees"
                    ))
                })?;
            }
            "--dmi" => {
                run_dmi = true;
            }
            "--anisotropy" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--anisotropy requires the moment directions as x,y,z;x,y,z;..."
                            .to_string(),
                    ));
                };
                anisotropy_axes = Some(parse_axes(value)?);
            }
            "--spin-orbit" => {
                run_spin_orbit = true;
            }
            "--soc-zeta" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--soc-zeta requires a path to a zeta table (rows `Z l zeta_Eh`, plus a \
                         `# provenance:` line)"
                            .to_string(),
                    ));
                };
                soc_zeta = Some(PathBuf::from(value));
            }
            "--soc-model" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--soc-model requires a model name (unscreened-hydrogenic)".to_string(),
                    ));
                };
                soc_model = Some(value.to_string());
            }
            "--magnon" => {
                run_magnon = true;
            }
            "--spin-susceptibility" => {
                run_spin_susceptibility = true;
            }
            "--pauli-susceptibility" => {
                run_pauli_susceptibility = true;
            }
            "--spin-couplings" => {
                run_spin_couplings = true;
            }
            "--nmr-shielding" => {
                run_nmr_shielding = true;
            }
            "--nmr-spectrum" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nmr-spectrum requires an output path".to_string(),
                    ));
                };
                run_nmr_shielding = true;
                nmr_spectrum = Some(PathBuf::from(value));
            }
            "--nmr-broadening" | "--nmr-fwhm" => {
                i += 1;
                let Some(value) = args.get(i).and_then(|v| v.parse::<f64>().ok()) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nmr-broadening requires a Lorentzian FWHM in ppm".to_string(),
                    ));
                };
                if !(value > 0.0) || !value.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nmr-broadening must be a positive finite FWHM in ppm, got {value}"
                    )));
                }
                nmr_broadening_ppm = value;
            }
            "--nmr-range" => {
                i += 1;
                let x: Vec<f64> = args
                    .get(i)
                    .ok_or_else(|| {
                        crate::GxtbError::InvalidInput(
                            "--nmr-range requires LOW,HIGH in ppm".into(),
                        )
                    })?
                    .split(',')
                    .map(|v| {
                        v.parse().map_err(|_| {
                            crate::GxtbError::InvalidInput("invalid --nmr-range LOW,HIGH".into())
                        })
                    })
                    .collect::<crate::Result<_>>()?;
                if x.len() != 2 || !x[0].is_finite() || !x[1].is_finite() || x[1] <= x[0] {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nmr-range needs finite LOW < HIGH".into(),
                    ));
                }
                nmr_range = Some([x[0], x[1]]);
            }
            "--nmr-points" => {
                i += 1;
                let n = args
                    .get(i)
                    .and_then(|v| v.parse::<usize>().ok())
                    .ok_or_else(|| {
                        crate::GxtbError::InvalidInput("--nmr-points requires an integer".into())
                    })?;
                nmr_points = Some(n);
            }
            "--nmr-element" => {
                i += 1;
                let symbol = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(
                        "--nmr-element requires an element symbol".into(),
                    )
                })?;
                nmr_element = Some(crate::molecule::atomic_number(symbol).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!("invalid --nmr-element {symbol}"))
                })?);
            }
            "--nmr-reference" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nmr-reference requires SYMBOL=SIGMA_PPM (for example H=31.7)"
                            .to_string(),
                    ));
                };
                let Some((symbol, sigma)) = value.split_once('=') else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nmr-reference '{value}' is not SYMBOL=SIGMA_PPM"
                    )));
                };
                let Some(z) = crate::molecule::atomic_number(symbol.trim()) else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nmr-reference: '{symbol}' is not an element symbol"
                    )));
                };
                let Ok(sigma) = sigma.trim().parse::<f64>() else {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nmr-reference: '{sigma}' is not a shielding in ppm"
                    )));
                };
                if !sigma.is_finite() {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nmr-reference: the reference shielding must be finite".to_string(),
                    ));
                }
                nmr_reference.retain(|(other, _)| *other != z);
                nmr_reference.push((z, sigma));
            }
            "--j-couplings" => {
                run_j_couplings = true;
            }
            "--unrestricted" => {
                force_unrestricted = true;
            }
            "--keep-degenerate-state" => {
                keep_degenerate_state = true;
            }
            "--saddle-check" => {
                i += 1;
                let value = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput("--saddle-check requires transition-metals, all or off".into())
                })?;
                saddle_check = Some(crate::response::saddle_reference::SaddleCheck::parse(value).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!(
                        "--saddle-check {value}: expected transition-metals, all or off"
                    ))
                })?);
            }
            "--descend-saddle" => {
                descend_saddle = true;
            }
            "--stab" => {
                run_stability = true;
            }
            "--stab-max-descents" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--stab-max-descents requires a positive integer".to_string(),
                    ));
                };
                let n: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --stab-max-descents value '{value}' (a positive integer)"
                    ))
                })?;
                if n == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--stab-max-descents must be at least 1".to_string(),
                    ));
                }
                stability_max_descents = Some(n);
            }
            "--stab-follow" => {
                run_stability = true;
                run_stability_follow = true;
            }
            "--stab-follow-external" => {
                run_stability = true;
                run_stability_follow = true;
                stability_follow_external = true;
            }
            "--alpha-omega" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--alpha-omega requires a comma-separated list of frequencies \
                         in Eh (for example '0,0.05,0.0774')"
                            .to_string(),
                    ));
                };
                let mut omegas = Vec::new();
                for field in value.split(',') {
                    let field = field.trim();
                    if field.is_empty() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--alpha-omega '{value}' has an empty frequency field"
                        )));
                    }
                    omegas.push(field.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --alpha-omega frequency '{field}' (Eh)"
                        ))
                    })?);
                }
                alpha_omegas = Some(omegas);
            }
            "--time-odd-exchange" => time_odd_exchange = true,
            flag @ ("--lanczos-spectrum"
            | "--lanczos-range"
            | "--lanczos-width"
            | "--lanczos-vectors"
            | "--lanczos-tolerance") => {
                lanczos.parse(flag, &args, &mut i)?;
            }
            "--alpha-damping" => {
                i += 1;
                let width = args.get(i).and_then(|value| value.parse::<f64>().ok());
                alpha_damping = Some(width.filter(|w| w.is_finite() && *w > 0.0).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(
                        "--alpha-damping requires a finite positive width in Hartree".into(),
                    )
                })?);
            }
            "--molden" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--molden requires a path".to_string(),
                    ));
                };
                molden_save = Some(PathBuf::from(value));
            }
            "--response-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--response-save requires a path prefix".to_string(),
                    ));
                };
                response_save = Some(PathBuf::from(value));
            }
            "--orbitals-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--orbitals-save requires a path".to_string(),
                    ));
                };
                orbitals_save = Some(PathBuf::from(value));
            }
            "--scf-max-cycles" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--scf-max-cycles requires a positive integer".to_string(),
                    ));
                };
                scf_max_cycles = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --scf-max-cycles '{value}'"))
                })?);
            }
            "--scf-energy-tol" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--scf-energy-tol requires a float".to_string(),
                    ));
                };
                scf_energy_tol = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --scf-energy-tol '{value}'"))
                })?);
            }
            "--scf-density-tol" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--scf-density-tol requires a float".to_string(),
                    ));
                };
                scf_density_tol = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --scf-density-tol '{value}'"))
                })?);
            }
            "--scf-residual-tol" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--scf-residual-tol requires a float".to_string(),
                    ));
                };
                scf_residual_tol = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --scf-residual-tol '{value}'"))
                })?);
            }
            "--opt" => run_opt = true,
            "--stress" => run_stress = true,
            "--cell-opt" => run_cell_opt = true,
            "--elastic" => run_elastic = true,
            "--elastic-fd" => elastic_fd = true,
            "--elastic-response-iterations" => {
                i += 1;
                elastic_response_iterations = Some(args.get(i)
                    .and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0)
                    .ok_or_else(|| crate::GxtbError::InvalidInput("--elastic-response-iterations requires a positive integer".into()))?);
            }
            "--elastic-relax-ions" => elastic_relax_ions = true,
            "--elastic-strain-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--elastic-strain-step requires a float (dimensionless strain)".to_string(),
                    ));
                };
                elastic_strain_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --elastic-strain-step '{value}'"
                    ))
                })?);
            }
            "--cubic-fc" => {
                let mut grid = [0usize; 3];
                for slot in grid.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--cubic-fc requires three positive integers (n1 n2 n3): the \
                             BvK supercell the cubic force constants live on"
                                .to_string(),
                        ));
                    };
                    *slot = value.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --cubic-fc value '{value}'"
                        ))
                    })?;
                    if *slot == 0 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--cubic-fc replication must be positive".to_string(),
                        ));
                    }
                }
                cubic_fc = Some(grid);
            }
            "--cubic-fc-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-fc-save requires a path".to_string(),
                    ));
                };
                cubic_fc_save = Some(PathBuf::from(value));
            }
            "--cubic-fc-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-fc-step requires a displacement in bohr".to_string(),
                    ));
                };
                cubic_fc_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --cubic-fc-step '{value}'"))
                })?);
            }
            "--cubic-fc-route" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-fc-route requires analytic or hessian-differences".to_string(),
                    ));
                };
                match value.as_str() {
                    "analytic" | "hessian-differences" => cubic_fc_route = Some(value.clone()),
                    other => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "invalid --cubic-fc-route '{other}' (expected analytic or \
                             hessian-differences)"
                        )));
                    }
                }
            }
            "--toec" => run_toec = true,
            "--foec" => run_foec = true,
            "--christoffel" => run_christoffel = true,
            "--christoffel-fd" => christoffel_fd = true,
            "--christoffel-grid" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--christoffel-grid requires a polar sample count (>= 4)".to_string(),
                    ));
                };
                christoffel_grid = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --christoffel-grid '{value}'"))
                })?);
            }
            "--christoffel-direction" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--christoffel-direction requires three comma-separated components, \
                         e.g. 1,1,0"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--christoffel-direction needs three comma-separated components, got \
                         '{value}'"
                    )));
                }
                let mut axis = [0.0f64; 3];
                for (slot, text) in axis.iter_mut().zip(parts.iter()) {
                    *slot = text.trim().parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --christoffel-direction component '{text}'"
                        ))
                    })?;
                }
                christoffel_directions.push((axis, format!("[{value}]")));
            }
            "--christoffel-strain" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--christoffel-strain requires six comma-separated Voigt amplitudes"
                            .to_string(),
                    ));
                };
                let parts: Vec<&str> = value.split(',').collect();
                if parts.len() != 6 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--christoffel-strain needs six comma-separated Voigt amplitudes, got \
                         '{value}'"
                    )));
                }
                let mut strain = [0.0f64; 6];
                for (slot, text) in strain.iter_mut().zip(parts.iter()) {
                    *slot = text.trim().parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --christoffel-strain component '{text}'"
                        ))
                    })?;
                }
                christoffel_strain = Some(strain);
            }
            "--toec-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--toec-step requires a float (dimensionless strain)".to_string(),
                    ));
                };
                toec_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --toec-step '{value}'"))
                })?);
            }
            // Two arms, each opening with its own string literal on its own
            // line: `tests/cli_matrix.rs::parser_flags` scrapes exactly that
            // shape, and a merged `"--a" | "--b" =>` arm would make both
            // flags invisible to the help/parser agreement test.
            "--toec-route" => {
                i += 1;
                toec_route = Some(high_order_route_value(args.get(i), "--toec-route")?);
            }
            "--foec-route" => {
                i += 1;
                foec_route = Some(high_order_route_value(args.get(i), "--foec-route")?);
            }
            "--toec-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--toec-save requires a path".to_string(),
                    ));
                };
                toec_save = Some(PathBuf::from(value));
            }
            "--foec-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--foec-save requires a path".to_string(),
                    ));
                };
                foec_save = Some(PathBuf::from(value));
            }
            "--kpoints" => {
                let mut grid = [0usize; 3];
                for slot in grid.iter_mut() {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--kpoints requires three positive integers (n1 n2 n3)".to_string(),
                        ));
                    };
                    *slot = value.parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!("invalid --kpoints value '{value}'"))
                    })?;
                    if *slot == 0 {
                        return Err(crate::GxtbError::InvalidInput(
                            "--kpoints entries must be at least 1".to_string(),
                        ));
                    }
                }
                kpoint_grid = Some(grid);
            }
            "--pbc" => {
                let mut flags: Vec<&str> = Vec::with_capacity(3);
                for _ in 0..3 {
                    i += 1;
                    let Some(value) = args.get(i) else {
                        return Err(crate::GxtbError::InvalidInput(
                            "--pbc requires three flags, one per lattice vector (e.g. \
                             --pbc T T F for a slab periodic along a1 and a2)"
                                .to_string(),
                        ));
                    };
                    flags.push(value.as_str());
                }
                pbc_override = Some(
                    crate::molecule::Periodicity::parse_flags(&flags)
                        .map_err(|err| crate::GxtbError::InvalidInput(format!("--pbc: {err}")))?,
                );
            }
            "--etemp" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--etemp requires an electronic temperature in KELVIN".to_string(),
                    ));
                };
                let kelvin: f64 = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --etemp value '{value}'"))
                })?;
                if !kelvin.is_finite() || kelvin < 0.0 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--etemp must be a non-negative temperature in Kelvin, got '{value}'"
                    )));
                }
                // The CLI speaks KELVIN; the library field is HARTREE. Doing the
                // conversion here keeps exactly one unit boundary in the program.
                electronic_kt = Some(kelvin * crate::KT_PER_KELVIN);
            }
            "--nn" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--nn requires a GXNN checkpoint path".to_string(),
                    ));
                };
                nn_model_path = Some(PathBuf::from(value));
            }
            "--dc" => run_dc = true,
            "--dc-cent" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dc-cent requires a central-region radius in ANGSTROM".to_string(),
                    ));
                };
                dc_central_angstrom = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --dc-cent '{value}'"))
                })?);
            }
            "--dc-buf" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dc-buf requires a buffer width in ANGSTROM".to_string(),
                    ));
                };
                dc_buffer_angstrom = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --dc-buf '{value}'"))
                })?);
            }
            "--dc-smooth" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dc-smooth requires 'becke:K' or 'erf:SIGMA'".to_string(),
                    ));
                };
                dc_smooth = Some(value.clone());
            }
            "--dc-preset" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dc-preset requires 'conservative' or 'delocalized'".to_string(),
                    ));
                };
                dc_preset = Some(value.clone());
            }
            "--bands" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--bands requires a k path, e.g. 'G:0.5,0,0:M=0.5,0.5,0:G'".to_string(),
                    ));
                };
                band_path_spec = Some(value.clone());
            }
            "--bands-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--bands-points requires an integer (points per path segment)".to_string(),
                    ));
                };
                band_points_per_segment = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --bands-points value '{value}'"
                    ))
                })?);
            }
            "--bands-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--bands-save requires a path".to_string(),
                    ));
                };
                bands_save = Some(PathBuf::from(value));
            }
            "--cpcmx" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cpcmx requires a solvent name or eps:VALUE".to_string(),
                    ));
                };
                cpcmx_spec = Some(value.clone());
            }
            "--cpcmx-mode" => {
                i += 1;
                cpcmx_mode = Some(
                    args.get(i)
                        .ok_or_else(|| {
                            crate::GxtbError::InvalidInput(
                                "--cpcmx-mode requires scf, post-scf, or electrostatic".into(),
                            )
                        })?
                        .clone(),
                );
            }
            "--alpb" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--alpb requires a solvent name (see --help for the list)".to_string(),
                    ));
                };
                alpb_solvent = Some(value.clone());
            }
            "--alpb-params" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--alpb-params requires a path to a solvent parameter TSV".to_string(),
                    ));
                };
                alpb_params = Some(PathBuf::from(value));
            }
            "--beta" => run_beta = true,
            "--hyper-raman" => run_hyper_raman = true,
            "--beta-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--beta-step requires a field step in atomic units".to_string(),
                    ));
                };
                beta_step = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --beta-step value '{value}'"))
                })?;
                run_beta = true;
            }
            "--beta-process" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--beta-process requires one of static, shg, eope, or, sfg, dfg"
                            .to_string(),
                    ));
                };
                beta_process = Some(value.to_string());
            }
            "--beta-omega" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--beta-omega requires a frequency in Eh, or two comma-separated \
                         frequencies for sfg / dfg"
                            .to_string(),
                    ));
                };
                let mut omegas = Vec::new();
                for field in value.split(',') {
                    let field = field.trim();
                    if field.is_empty() {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--beta-omega '{value}' has an empty frequency field"
                        )));
                    }
                    omegas.push(field.parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --beta-omega frequency '{field}' (Eh)"
                        ))
                    })?);
                }
                beta_omegas = Some(omegas);
            }
            "--beta-damping" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--beta-damping requires a damping Gamma in Eh".to_string(),
                    ));
                };
                beta_damping = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --beta-damping value '{value}' (Eh)"
                    ))
                })?);
            }
            "--gamma" => run_gamma = true,
            "--gamma-process" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--gamma-process requires one of static, thg, kerr, dc-kerr".to_string(),
                    ));
                };
                gamma_process = Some(value.to_string());
            }
            "--gamma-omega" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--gamma-omega requires a frequency in Eh".to_string(),
                    ));
                };
                gamma_omega = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --gamma-omega frequency '{value}' (Eh)"
                    ))
                })?);
            }
            "--gamma-damping" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--gamma-damping requires a damping Gamma in Eh".to_string(),
                    ));
                };
                gamma_damping = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --gamma-damping value '{value}' (Eh)"
                    ))
                })?);
            }
            "--anharm" => run_anharmonic = true,
            "--anharm-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--anharm-step requires a normal-mode displacement (amu^0.5 bohr)"
                            .to_string(),
                    ));
                };
                anharm_step = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --anharm-step value '{value}'"))
                })?;
                run_anharmonic = true;
            }
            "--anharm-richardson" => {
                anharm_richardson = true;
                run_anharmonic = true;
            }
            "--floquet" | "--floquet-polarization" | "--floquet-cutoff" | "--floquet-harmonics"
            | "--floquet-phase" | "--floquet-ramp-steps" => {
                floquet_request.parse(&args, &mut i)?;
            }
            "--ionic-parent-excitations" | "--ionic-attachment-excitations"
            | "--ionic-parent-gradient" | "--ionic-attachment-gradient"
            | "--ionic-parent-hessian" | "--ionic-attachment-hessian"
            | "--extended-ground-gradient" | "--extended-tda-gradient" | "--extended-rpa-gradient"
            | "--extended-ground-hessian" | "--extended-tda-hessian" | "--extended-rpa-hessian"
            | "--ionic-spin-orbit-excitations" | "--ionic-two-component-excitations"
            | "--ionic-mcd-curie" | "--ionic-mcd-temperature"
            | "--extended-tda" | "--extended-rpa"
            | "--ionic-virtuals" | "--ionic-shells" | "--ionic-exponent" | "--ionic-ratio"
            | "--ionic-max-l" | "--ionic-multiplicity" | "--ionic-metric-cutoff"
            | "--ionic-memory-limit" => {
                ionic_virtuals.parse(&args, &mut i)?;
            }
            "--molecular-mcd-curie" | "--mcd-guide-charge" | "--mcd-active-orbitals"
            | "--mcd-frozen-orbitals" | "--mcd-temperature" => {
                molecular_curie.parse(&args, &mut i)?;
            }
            "--nexafs" => run_nexafs = true,
            "--nexafs-cell" => {
                nexafs_modifier = true;
                nexafs_options.replication = parse_replication(
                    &args,
                    &mut i,
                    "--nexafs-cell",
                    "neutral core-hole supercell and folded k mesh",
                )?;
            }
            "--nexafs-absorber"
            | "--nexafs-element"
            | "--nexafs-polarization"
            | "--nexafs-range"
            | "--nexafs-step"
            | "--nexafs-width"
            | "--nexafs-save" => {
                let flag = &args[i];
                i += 1;
                let value = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!("{flag} requires a value"))
                })?;
                let bad = || crate::GxtbError::InvalidInput(format!("invalid {flag} value '{value}'"));
                nexafs_modifier = true;
                match flag.as_str() {
                    "--nexafs-absorber" => {
                        nexafs_options.absorber = Some(
                            value
                                .parse::<usize>()
                                .ok()
                                .and_then(|v| v.checked_sub(1))
                                .ok_or_else(bad)?,
                        )
                    }
                    "--nexafs-element" => {
                        nexafs_options.element = Some(match value.as_str() {
                            "C" => 6,
                            "N" => 7,
                            "O" => 8,
                            _ => return Err(bad()),
                        })
                    }
                    "--nexafs-polarization" | "--nexafs-range" => {
                        let fields = value
                            .split(',')
                            .map(str::parse::<f64>)
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .map_err(|_| bad())?;
                        if flag == "--nexafs-range" {
                            nexafs_options.energy_range_ev =
                                Some(fields.try_into().map_err(|_| bad())?);
                        } else {
                            nexafs_options.polarization = Some(fields.try_into().map_err(|_| bad())?);
                        }
                    }
                    "--nexafs-step" => nexafs_options.step_ev = value.parse().map_err(|_| bad())?,
                    "--nexafs-width" => nexafs_options.fwhm_ev = value.parse().map_err(|_| bad())?,
                    "--nexafs-save" => nexafs_save = Some(PathBuf::from(value)),
                    _ => unreachable!(),
                }
            }
            "--exafs" => run_exafs = true,
            "--xanes" => run_xanes = true,
            "--exafs-absorber" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-absorber requires a 1-based atom index".to_string(),
                    ));
                };
                let parsed: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-absorber '{value}'"))
                })?;
                if parsed == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-absorber atom indices are 1-based".to_string(),
                    ));
                }
                exafs_absorber = Some(parsed);
            }
            "--exafs-s02" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-s02 requires the amplitude reduction factor".to_string(),
                    ));
                };
                exafs_s02 = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-s02 '{value}'"))
                })?);
            }
            "--exafs-mfp" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-mfp requires the photoelectron mean free path in Angstrom"
                            .to_string(),
                    ));
                };
                exafs_mfp = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-mfp '{value}'"))
                })?);
            }
            "--exafs-scattering" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-scattering requires the path of a |F(k)|/phi(k) table".to_string(),
                    ));
                };
                exafs_scattering = Some(PathBuf::from(value));
            }
            "--exafs-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-save requires an output path".to_string(),
                    ));
                };
                exafs_save = Some(PathBuf::from(value));
            }
            "--exafs-rpath" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-rpath requires the half-path cutoff in Angstrom".to_string(),
                    ));
                };
                exafs_rpath = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-rpath '{value}'"))
                })?;
            }
            "--exafs-krange" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-krange requires KMIN,KMAX,KSTEP in Angstrom^-1".to_string(),
                    ));
                };
                let fields: Vec<&str> = value.split(',').collect();
                if fields.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--exafs-krange takes KMIN,KMAX,KSTEP; got '{value}'"
                    )));
                }
                let mut parsed = [0.0_f64; 3];
                for (slot, field) in parsed.iter_mut().zip(fields) {
                    *slot = field.trim().parse().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --exafs-krange component '{field}'"
                        ))
                    })?;
                }
                exafs_krange = (parsed[0], parsed[1], parsed[2]);
            }
            "--exafs-kweight" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-kweight requires a non-negative integer".to_string(),
                    ));
                };
                exafs_kweight = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-kweight '{value}'"))
                })?;
            }
            "--exafs-window" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-window requires the Hanning taper in Angstrom^-1".to_string(),
                    ));
                };
                exafs_window = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-window '{value}'"))
                })?;
            }
            "--exafs-temperature" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-temperature requires a temperature in Kelvin".to_string(),
                    ));
                };
                exafs_temperature = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --exafs-temperature '{value}'"))
                })?;
            }
            "--exafs-sigma2" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--exafs-sigma2 requires a comma-separated list of sigma^2 in \
                         Angstrom^2, one per individual path or coordination shell"
                            .to_string(),
                    ));
                };
                let mut parsed = Vec::new();
                for field in value.split(',') {
                    parsed.push(field.trim().parse::<f64>().map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --exafs-sigma2 component '{field}'"
                        ))
                    })?);
                }
                exafs_sigma2 = Some(parsed);
            }
            "--exafs-qgrid" => {
                let mut grid = [0usize; 3];
                for slot in &mut grid {
                    i += 1;
                    *slot = args
                        .get(i)
                        .and_then(|value| value.parse().ok())
                        .filter(|&count| count > 0)
                        .ok_or_else(|| {
                            crate::GxtbError::InvalidInput(
                                "--exafs-qgrid requires three positive integers (n1 n2 n3): the \
                                 q grid of the phonons behind a crystal's sigma^2"
                                    .to_string(),
                            )
                        })?;
                }
                exafs_qgrid = Some(grid);
            }
            "--anharm-intensities" => anharm_intensities = true,
            "--anharm-intensities-raman" => {
                anharm_intensities_raman = true;
                anharm_intensities = true;
            }
            "--anharm-intensities-mu3" => {
                anharm_intensities_mu3 = true;
                anharm_intensities = true;
            }
            "--opt-excited" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--opt-excited requires a 1-based excited-state index".to_string(),
                    ));
                };
                let parsed: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --opt-excited '{value}'"))
                })?;
                if parsed == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--opt-excited state indices are 1-based".to_string(),
                    ));
                }
                opt_excited = Some(parsed);
            }
            "--fc-spectrum" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--fc-spectrum requires an output path".to_string(),
                    ));
                };
                fc_spectrum = Some(PathBuf::from(value));
            }
            "--fc-max-quanta" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--fc-max-quanta requires a positive integer".to_string(),
                    ));
                };
                fc_max_quanta = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --fc-max-quanta '{value}'"))
                })?;
            }
            "--fc-max-total" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--fc-max-total requires a positive integer".to_string(),
                    ));
                };
                fc_max_total = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --fc-max-total '{value}'"))
                })?;
            }
            "--fc-broadening" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--fc-broadening requires a width in cm^-1".to_string(),
                    ));
                };
                fc_broadening_cm = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --fc-broadening '{value}'"))
                })?;
            }
            "--anharm-route" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--anharm-route requires analytic or mode-differenced".to_string(),
                    ));
                };
                anharm_route = crate::anharmonic::AnharmonicRoute::parse(value)?;
                run_anharmonic = true;
            }
            "--cubic-along" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-along requires mode triples 'I,J,K:...' (1-based normal-mode \
                         indices)"
                            .to_string(),
                    ));
                };
                let parsed = parse_index_groups(value, 3).map_err(|err| {
                    crate::GxtbError::InvalidInput(format!("--cubic-along: {err}"))
                })?;
                cubic_along = Some(
                    parsed
                        .into_iter()
                        .map(|group| [group[0], group[1], group[2]])
                        .collect(),
                );
            }
            "--quartic-along" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-along requires mode quadruples 'I,J,K,L:...' (1-based \
                         normal-mode indices)"
                            .to_string(),
                    ));
                };
                let parsed = parse_index_groups(value, 4).map_err(|err| {
                    crate::GxtbError::InvalidInput(format!("--quartic-along: {err}"))
                })?;
                quartic_along = Some(
                    parsed
                        .into_iter()
                        .map(|group| [group[0], group[1], group[2], group[3]])
                        .collect(),
                );
            }
            "--cubic-block" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-block requires an atom list 'A,B,...' (1-based)".to_string(),
                    ));
                };
                cubic_block_atoms = Some(parse_atom_list(value).map_err(|err| {
                    crate::GxtbError::InvalidInput(format!("--cubic-block: {err}"))
                })?);
            }
            "--quartic-block" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-block requires an atom list 'A,B,...' (1-based)".to_string(),
                    ));
                };
                quartic_block_atoms = Some(parse_atom_list(value).map_err(|err| {
                    crate::GxtbError::InvalidInput(format!("--quartic-block: {err}"))
                })?);
            }
            "--cubic-tensor" => run_cubic_tensor = true,
            "--cubic-tensor-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cubic-tensor-save requires a path".to_string(),
                    ));
                };
                cubic_tensor_save = Some(PathBuf::from(value));
            }
            "--quartic-tensor" => run_quartic_tensor = true,
            "--quartic-tensor-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-tensor-save requires a path".to_string(),
                    ));
                };
                quartic_tensor_save = Some(PathBuf::from(value));
            }
            "--quartic-cartesian" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--quartic-cartesian requires coordinate quadruples 'A,B,C,D:...' \
                         (1-based Cartesian coordinates, 3*atom + axis counted from 1)"
                            .to_string(),
                    ));
                };
                let parsed = parse_index_groups(value, 4).map_err(|err| {
                    crate::GxtbError::InvalidInput(format!("--quartic-cartesian: {err}"))
                })?;
                quartic_cartesian = Some(
                    parsed
                        .into_iter()
                        .map(|group| [group[0], group[1], group[2], group[3]])
                        .collect(),
                );
            }
            "--patterns" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--patterns requires a multi-frame XYZ path (one displacement pattern \
                         per frame)"
                            .to_string(),
                    ));
                };
                pattern_file = Some(PathBuf::from(value));
            }
            "--kpoints-symmetry" => reduce_kpoints = true,
            "--dos" => run_dos = true,
            "--dos-broadening" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dos-broadening requires a Gaussian width in eV".to_string(),
                    ));
                };
                dos_broadening_ev = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --dos-broadening value '{value}'"
                    ))
                })?;
                run_dos = true;
            }
            "--dos-points" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dos-points requires an integer".to_string(),
                    ));
                };
                dos_points = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --dos-points value '{value}'"))
                })?;
                run_dos = true;
            }
            "--dos-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dos-save requires a path".to_string(),
                    ));
                };
                dos_save = Some(PathBuf::from(value));
                run_dos = true;
            }
            "--opt-max-iterations" => {
                i += 1;
                let value = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(
                        "--opt-max-iterations requires a positive integer".to_string(),
                    )
                })?;
                let count = value.parse::<usize>().map_err(|_| {
                    crate::GxtbError::InvalidInput(
                        "--opt-max-iterations requires a positive integer".to_string(),
                    )
                })?;
                if count == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--opt-max-iterations must be greater than zero".to_string(),
                    ));
                }
                opt_max_iterations = Some(count);
            }
            "--cell-opt-fmax" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cell-opt-fmax requires a value in Eh/bohr".to_string(),
                    ));
                };
                cell_opt_max_force = value.parse::<f64>().map_err(|error| {
                    crate::GxtbError::InvalidInput(format!(
                        "--cell-opt-fmax expects a number in Eh/bohr: {error}"
                    ))
                })?;
            }
            "--cell-opt-smax" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--cell-opt-smax requires a value in Eh/bohr^3".to_string(),
                    ));
                };
                cell_opt_max_stress = value.parse::<f64>().map_err(|error| {
                    crate::GxtbError::InvalidInput(format!(
                        "--cell-opt-smax expects a number in Eh/bohr^3: {error}"
                    ))
                })?;
            }
            "--opt-output" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--opt-output requires a path".to_string(),
                    ));
                };
                opt_output = Some(PathBuf::from(value));
            }
            "--opt-traj" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--opt-traj requires a path".to_string(),
                    ));
                };
                opt_traj = Some(PathBuf::from(value));
            }
            "--hessian" => run_hessian = true,
            "--hessian-analytic" => {
                run_hessian = true;
                hessian_numerical = false;
            }
            "--hessian-numerical" => {
                run_hessian = true;
                hessian_numerical = true;
            }
            "--hessian-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--hessian-save requires a path".to_string(),
                    ));
                };
                hessian_save = Some(PathBuf::from(value));
            }
            "--td" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td requires the number of excited states".to_string(),
                    ));
                };
                let n: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --td '{value}'"))
                })?;
                if n == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td requires at least one state".to_string(),
                    ));
                }
                td_states = Some(n);
            }
            // Two arms rather than one `"--td-triplet" | "--td-triplets"`
            // alternation: the cli_matrix `parser_flags` scraper only reads
            // single-pattern arms, and an unscraped spelling would fail the
            // help/parser agreement test in either direction.
            "--td-triplet" => td_triplets = true,
            "--td-triplets" => td_triplets = true,
            "--td-ecd" => run_td_ecd = true,
            "--vcd" => run_vcd = true,
            "--ecd-spectrum" | "--vcd-spectrum" => {
                let flag = args[i].clone();
                i += 1;
                let value = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!("{flag} requires an output path"))
                })?;
                if flag == "--ecd-spectrum" {
                    ecd_spectrum_file = Some(PathBuf::from(value));
                    run_td_ecd = true;
                } else {
                    vcd_spectrum_file = Some(PathBuf::from(value));
                    run_vcd = true;
                }
            }
            "--cd-fwhm" | "--cd-points" | "--cd-profile" | "--cd-range" | "--vcd-origin" => {
                let flag = args[i].clone();
                i += 1;
                let value = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!("{flag} requires a value"))
                })?;
                let invalid = || crate::GxtbError::InvalidInput(format!("invalid {flag}: {value}"));
                match flag.as_str() {
                    "--cd-fwhm" => cd_fwhm = Some(value.parse().map_err(|_| invalid())?),
                    "--cd-points" => cd_points = value.parse().map_err(|_| invalid())?,
                    "--cd-profile" => {
                        cd_profile = Some(crate::magnetic::CdLineShape::parse(value)?)
                    }
                    "--cd-range" => {
                        let x: Vec<f64> = value
                            .split(',')
                            .map(|v| v.parse().map_err(|_| invalid()))
                            .collect::<crate::Result<_>>()?;
                        if x.len() != 2 {
                            return Err(invalid());
                        }
                        cd_range = Some([x[0], x[1]]);
                    }
                    _ => {
                        let x: Vec<f64> = value
                            .split(',')
                            .map(|v| v.parse().map_err(|_| invalid()))
                            .collect::<crate::Result<_>>()?;
                        if x.len() != 3 || x.iter().any(|v| !v.is_finite()) {
                            return Err(invalid());
                        }
                        vcd_origin = Some([x[0], x[1], x[2]]);
                    }
                }
            }
            "--td-full" => td_full_rpa = true,
            "--roks" => roks.enabled = true,
            "--roks-hessian" => roks.hessian = true,
            "--roks-stress" => roks.stress = true,
            "--gks" => gks.order = Some(gks.order.unwrap_or(0)),
            "--gks-gradient" => gks.order = Some(gks.order.unwrap_or(0).max(1)),
            "--gks-hessian" => gks.order = Some(2),
            "--gks-stress" => {
                gks.stress = true;
                gks.order = Some(gks.order.unwrap_or(0));
            }
            "--gks-follow-instabilities" => gks.follow_instabilities = true,
            "--gks-spin-weights" => gks.spin_weights = true,
            "--gks-soc" => gks.spin_orbit = true,
            "--gks-orbital-magnetization" => {
                gks.orbital_magnetization = true;
                gks.order = Some(gks.order.unwrap_or(0));
            }
            "--gks-orbital-mu" => {
                i += 1;
                let value = args.get(i).and_then(|value| value.parse::<f64>().ok())
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| crate::GxtbError::InvalidInput(
                        "--gks-orbital-mu requires a finite chemical potential in Hartree".into()
                    ))?;
                gks.orbital_chemical_potential = Some(value);
            }
            "--gks-spin" => {
                i += 1;
                gks.add_rotation(args.get(i).map(String::as_str))?;
            }
            "--mrsf" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf requires the number of states per channel".to_string(),
                    ));
                };
                let n: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --mrsf '{value}'"))
                })?;
                if n == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf requires at least one state per channel".to_string(),
                    ));
                }
                mrsf_states = Some(n);
            }
            "--mrsf-state" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf-state requires a state label S<k> or T<k>".to_string(),
                    ));
                };
                crate::response::mrsf::tda::parse_mrsf_state(value)?;
                mrsf_state = Some(value.to_string());
            }
            "--mrsf-hessian" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf-hessian requires a state label S<k> or T<k>".to_string(),
                    ));
                };
                crate::response::mrsf::tda::parse_mrsf_state(value)?;
                mrsf_hessian = Some(value.to_string());
            }
            "--mrsf-kernel" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf-kernel requires covariant or exchange".to_string(),
                    ));
                };
                crate::response::mrsf::tda::parse_mrsf_kernel(value)?;
                mrsf_kernel = Some(value.to_string());
            }
            "--mrsf-coupling" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--mrsf-coupling requires mrsf or ci".to_string(),
                    ));
                };
                crate::response::mrsf::tda::parse_mrsf_coupling(value)?;
                mrsf_coupling = Some(value.to_string());
            }
            "--td-tol" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-tol requires a residual threshold".to_string(),
                    ));
                };
                td_tolerance = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --td-tol '{value}'"))
                })?);
            }
            "--td-state" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-state requires a 1-based excited-state index".to_string(),
                    ));
                };
                let index: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --td-state '{value}'"))
                })?;
                if index == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-state is 1-based (S1 = 1)".to_string(),
                    ));
                }
                td_gradient_state = Some(index - 1);
            }
            "--td-hessian" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-hessian requires a 1-based excited-state index".to_string(),
                    ));
                };
                let index: usize = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --td-hessian '{value}'"))
                })?;
                if index == 0 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-hessian is 1-based (S1 = 1)".to_string(),
                    ));
                }
                td_hessian_state = Some(index - 1);
            }
            "--td-spectrum" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-spectrum requires an output path".to_string(),
                    ));
                };
                td_spectrum = Some(PathBuf::from(value));
            }
            "--td-broadening" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-broadening requires a Gaussian sigma in eV".to_string(),
                    ));
                };
                td_broadening_ev = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --td-broadening '{value}'"))
                })?;
            }
            "--polarizability" => run_polarizability = true,
            "--ir" => run_ir = true,
            "--raman" => run_raman = true,
            "--diffuse" => diffuse = Some(Default::default()),
            "--diffuse-memory-limit" => {
                i += 1;
                let value = args.get(i).map_or("", |s| s.as_str());
                diffuse_memory = Some(
                    value
                        .parse::<u64>()
                        .ok()
                        .and_then(|mebibytes| mebibytes.checked_mul(1 << 20))
                        .ok_or_else(|| {
                            crate::GxtbError::InvalidInput(format!(
                                "--diffuse-memory-limit requires a number of MiB, got '{value}'"
                            ))
                        })?,
                );
            }
            "--excitation-shifts" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(
                        "--excitation-shifts requires the path of a TOML file".to_string(),
                    )
                })?;
                excitation_shifts = Some(PathBuf::from(path));
            }
            "--shift-derivatives-save" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(
                        "--shift-derivatives-save requires an output path".to_string(),
                    )
                })?;
                shift_derivatives = Some(PathBuf::from(path));
            }
            "--vib-step" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--vib-step requires a displacement in bohr".to_string(),
                    ));
                };
                vib_step = Some(value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --vib-step '{value}'"))
                })?);
            }
            "--vib-broadening" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--vib-broadening requires a Gaussian sigma in cm^-1".to_string(),
                    ));
                };
                vib_broadening_cm = value.parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!("invalid --vib-broadening '{value}'"))
                })?;
            }
            "--ir-spectrum" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--ir-spectrum requires an output path".to_string(),
                    ));
                };
                ir_spectrum = Some(PathBuf::from(value));
            }
            "--raman-spectrum" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--raman-spectrum requires an output path".to_string(),
                    ));
                };
                raman_spectrum = Some(PathBuf::from(value));
            }
            "--apt-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--apt-save requires an output path".to_string(),
                    ));
                };
                apt_save = Some(PathBuf::from(value));
            }
            "--dalphadr-save" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--dalphadr-save requires an output path".to_string(),
                    ));
                };
                dalphadr_save = Some(PathBuf::from(value));
            }
            "--scale-term" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--scale-term requires name=factor".to_string(),
                    ));
                };
                let (name, factor) = value.split_once('=').ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --scale-term '{value}' (expected name=factor)"
                    ))
                })?;
                let factor: f64 = factor.trim().parse().map_err(|_| {
                    crate::GxtbError::InvalidInput(format!(
                        "invalid --scale-term factor in '{value}'"
                    ))
                })?;
                term_scales.insert(name.trim().to_string(), factor);
            }
            "--set-param" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--set-param requires name[index]=value".to_string(),
                    ));
                };
                param_overrides.push(crate::parse_param_override(value)?);
            }
            "--efield" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--efield requires Ex,Ey,Ez (a.u.)".to_string(),
                    ));
                };
                let parts: Vec<f64> = value
                    .split(',')
                    .map(|token| token.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --efield '{value}' (expected Ex,Ey,Ez in a.u.)"
                        ))
                    })?;
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--efield needs exactly three comma-separated values".to_string(),
                    ));
                }
                electric_field = Some([parts[0], parts[1], parts[2]]);
            }
            "--bfield" => {
                i += 1;
                let Some(value) = args.get(i) else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--bfield requires Bx,By,Bz (a.u.; 1 a.u. = 1715.3 T)".to_string(),
                    ));
                };
                let parts: Vec<f64> = value
                    .split(',')
                    .map(|token| token.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        crate::GxtbError::InvalidInput(format!(
                            "invalid --bfield '{value}' (expected Bx,By,Bz in a.u.)"
                        ))
                    })?;
                if parts.len() != 3 {
                    return Err(crate::GxtbError::InvalidInput(
                        "--bfield needs exactly three comma-separated values".to_string(),
                    ));
                }
                magnetic_field = Some([parts[0], parts[1], parts[2]]);
            }
            "--bfield-full-phase" => magnetic_full_phase = true,
            "--bfield-no-tmag" => magnetic_no_tmag = true,
            _ if absorption.parse(&args, &mut i)? => {}
            _ if hall.parse(&args, &mut i)? => {}
            other if other.starts_with('-') => {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "unknown option {other}"
                )));
            }
            path => {
                // Exactly one positional argument is the input geometry. A
                // second one is either a typo or a COMMAND word that arrived
                // after an option, where `cli::commands::prepare` (which only
                // inspects the first argument) no longer sees it: the shape
                // `gxtb-rs --params P hessian water.xyz` used to drop the
                // command silently and run a bare single point.
                if let Some(previous) = xyz.replace(PathBuf::from(path)) {
                    let first = previous.to_string_lossy().to_string();
                    return Err(crate::GxtbError::InvalidInput(
                        if crate::cli::commands::is_command_name(&first) {
                            format!(
                                "the command `{first}` must be the FIRST argument: \
                                 gxtb-rs {first} {path} [options]"
                            )
                        } else {
                            format!(
                                "two input geometries given ({first} and {path}); \
                                 gxtb-rs takes exactly one"
                            )
                        },
                    ));
                }
            }
        }
        i += 1;
    }

    if time_odd_exchange
        && alpha_omegas.is_none()
        && lanczos.path.is_none()
        && !run_beta
        && !run_gamma
        && td_states.is_none()
    {
        return Err(crate::GxtbError::InvalidInput(
            "--time-odd-exchange configures the excitations and the frequency-dependent \
             response; add --td, --alpha-omega, --lanczos-spectrum, --beta or --gamma, \
             otherwise nothing would consume it"
                .into(),
        ));
    }
    lanczos.validate()?;
    if quantum_metric.is_none() && quantum_metric_save.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--quantum-metric-save writes the metric at every k point; add --quantum-metric N1 \
             N2 N3"
                .to_string(),
        ));
    }
    if alpha_damping.is_some() && alpha_omegas.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--alpha-damping requires --alpha-omega".into(),
        ));
    }
    roks.validate(nn_model_path.is_some())?;
    gks.validate()?;
    if gks.order.is_some() && nn_model_path.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "molecular noncollinear spinor g-xTB does not use an NN model".into(),
        ));
    }
    // Output paths select the legacy geometry optimization only when no
    // cell relaxation was requested. Explicit --opt retains its meaning.
    if !run_cell_opt && (opt_output.is_some() || opt_traj.is_some()) {
        run_opt = true;
    }
    absorption.validate()?;
    hall.validate()?;
    if absorption.path.is_some() && absorption.path == fc_spectrum {
        return Err(crate::GxtbError::InvalidInput(
            "--fc-spectrum and --vibronic-absorption require separate output files".into(),
        ));
    }
    if run_opt && roks.enabled && kpoint_grid.is_some_and(|grid| grid != [1, 1, 1]) {
        return Err(crate::GxtbError::InvalidInput(
            "--roks --opt descends the Gamma-point ROKS surface of the input cell; with a k mesh \
             use the ASE calculator (roks=True, kpts=...), whose forces and stress are per \
             primitive cell"
                .to_string(),
        ));
    }
    if stability_max_descents.is_some() && !run_stability_follow {
        return Err(crate::GxtbError::InvalidInput(
            "--stab-max-descents configures --stab-follow; add --stab-follow".to_string(),
        ));
    }
    for (flag, requested) in [
        ("--mrsf-state", mrsf_state.is_some()),
        ("--mrsf-hessian", mrsf_hessian.is_some()),
        ("--mrsf-kernel", mrsf_kernel.is_some()),
        ("--mrsf-coupling", mrsf_coupling.is_some()),
    ] {
        if requested && mrsf_states.is_none() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} configures MRSF; add --mrsf N (the states per channel)"
            )));
        }
    }
    if (td_full_rpa || td_triplets) && td_states.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--td-full/--td-triplet require --td N".into(),
        ));
    }
    if band_path_spec.is_none() && (band_points_per_segment.is_some() || bands_save.is_some()) {
        return Err(crate::GxtbError::InvalidInput("--bands-save and --bands-points require a path supplied with --bands".into()));
    }
    if band_points_per_segment.is_some_and(|n| n < 2) {
        return Err(crate::GxtbError::InvalidInput("--bands-points needs at least two samples per segment, including endpoints".into()));
    }
    let Some(xyz) = xyz else {
        print_usage();
        return Err(crate::GxtbError::InvalidInput(
            "missing XYZ input".to_string(),
        ));
    };

    if run_hypermagnetizability && magnetic_field.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--hypermagnetizability requires a zero-magnetic-field reference; omit --bfield".into(),
        ));
    }

    let params = crate::parameters::ParameterSource::resolve(params.as_deref())?;
    let mut parameters = params.load()?;
    for (name, index, value) in &param_overrides {
        parameters.set_float_at(name, *index, *value)?;
    }
    if elastic_response_iterations.is_some() && !(run_elastic || run_elastic_moduli || run_christoffel) {
        return Err(crate::GxtbError::InvalidInput("--elastic-response-iterations requires --elastic, --elastic-moduli or --christoffel".into()));
    }
    if let Some((option, requests)) = companions::without_its_request(&given) {
        let requests = match requests {
            [one] => one.to_string(),
            [first @ .., last] => format!("{} or {last}", first.join(", ")),
            [] => unreachable!("every option configures a request"),
        };
        return Err(crate::GxtbError::InvalidInput(format!(
            "{option} requires {requests}"
        )));
    }
    let mut elastic_solver = crate::response::ResponseSolverConfig::default();
    if let Some(n) = elastic_response_iterations {
        elastic_solver.max_iterations = n;
    }
    if ionic_virtuals.enabled() && (roks.enabled || run_stability_follow) {
        return Err(crate::GxtbError::InvalidInput(
            "augmented orbital calculations require a collinear ground-state SCF reference".into()
        ));
    }
    ionic_virtuals.validate()?;
    if ionic_virtuals.modified && !ionic_virtuals.enabled() {
        return Err(crate::GxtbError::InvalidInput(
            "ionic basis settings require --ionic-virtuals, an ionic spectrum option, --extended-tda or --extended-rpa".into(),
        ));
    }
    let floquet_options = floquet_request.options()?;
    let molecular_curie = molecular_curie.options()?;
    if nexafs_modifier && !run_nexafs {
        return Err(crate::GxtbError::InvalidInput("NEXAFS modifiers require --nexafs".into()));
    }
    let mut molecule =
        Molecule::from_xyz_file_with_pbc(&xyz, unit, pbc_override).map_err(|err| match err {
            crate::GxtbError::Io(io) => crate::GxtbError::InvalidInput(format!(
                "cannot read the input geometry {}: {io}",
                xyz.display()
            )),
            other => other,
        })?;
    // `--mixed-derivatives`: the slot text is checked before any SCF.
    if let Some(spec) = &mixed_derivatives_spec {
        crate::response::slot_spec::parse_request(spec, molecule.len(), None)?;
    }
    // Reduced periodicity (slab / chain): the features that treat every
    // lattice vector as a cell degree of freedom are refused up front, before
    // any SCF is paid for. `--stress` is NOT in this list: it is the exact
    // affine-strain derivative of the computed energy (see --help).
    if let Some(cell) = molecule.cell() {
        for (flag, requested) in [
            ("--cell-opt", run_cell_opt),
            ("--elastic", run_elastic),
            ("--toec", run_toec),
            ("--foec", run_foec),
            ("--gruneisen", run_gruneisen.is_some()),
            ("--phonon-thermo", phonon_thermo.is_some()),
            ("--elastic-moduli", run_elastic_moduli),
            ("--christoffel", run_christoffel),
            ("--qha", qha.is_some()),
            ("--crystal-ir", crystal_ir.is_some()),
            ("--elph", elph.is_some()),
            ("--electrostriction", electrostriction.is_some()),
            ("--piezo-higher", piezo_higher.is_some()),
            ("--eos", run_eos),
            ("--quartic-fc", quartic_fc.is_some()),
            ("--static-dielectric", static_dielectric.is_some()),
            // The periodic electric-field response family: every one of them
            // normalizes by 1/V over a 3D cell (eps_inf = 1 + 4*pi*alpha/V,
            // the polarization quantum a/V), which a slab or a chain does not
            // have — the vacuum direction would set the scale.
            ("--dielectric-tensor", dielectric_tensor.is_some()),
            ("--quantum-metric", quantum_metric.is_some()),
            ("--periodic-beta", periodic_beta.is_some()),
            ("--periodic-raman", periodic_raman.is_some()),
            ("--dielectric-q", dielectric_q.is_some()),
            ("--born-charges", born_charges.is_some()),
            ("--berry-polarization", berry_polarization.is_some()),
            // design §8.8: the flux per cell is taken through a plane of the
            // 3D lattice, and a slab's vacuum direction would set the area.
            ("--quantum-hall", quantum_hall.is_some()),
            // Wannier charge centres: the flow runs over a PLANE of the 3D reciprocal
            // lattice and its winding is a Chern number of that plane, so a
            // slab's vacuum direction would make the plane meaningless.
            ("--wannier-flow", wannier_flow.is_some()),
            ("--hall-conductivity", hall.geometry.is_some()),
            // Electronic Boltzmann transport: the transport integral normalizes by the PRIMITIVE
            // CELL VOLUME and sums over a 3D Brillouin zone, so a slab's
            // vacuum direction would set the scale of every tensor.
            ("--transport", transport.is_some()),
            // Band-derived quantities: the band derivatives are taken over the 3D reciprocal
            // lattice, so the same argument applies.
            ("--effective-mass", effective_mass.is_some()),
            // The piezoelectric response: `e` is a polarization PER UNIT CELL VOLUME and its
            // Berry leg is a reduced phase over the full lattice, so a slab
            // or a chain would have the vacuum direction set the scale.
            ("--piezo", piezo.is_some()),
        ] {
            if requested {
                crate::periodic::reduced::require_bulk(cell, flag)?;
            }
        }
        // The phonon NON-ANALYTIC correction is the one place outside the SCF
        // where reduced-dimensional electrostatics enters as a DIFFERENT
        // limit, not merely a gated approximation: `phonon::dd_split` builds
        // the 3D dipole-dipole tensor `4*pi/V * (q.Z)(q.Z)/(q.eps.q)`, whose
        // `q -> 0` value is direction-dependent but FINITE, while a slab's
        // non-analytic term vanishes linearly in `|q|` and a chain's is
        // different again. The stack gate cannot cover it (it bounds an
        // ENERGY, and this is a `q -> 0` limit of a force-constant matrix),
        // so it is refused rather than reported. The analytic part of a
        // slab's dynamical matrix is fine: it comes from the masked
        // real-space force constants, so `--phonons` WITHOUT `--nac` is
        // allowed, on the same gated footing as the energy.
        if !cell.is_bulk() && (nac_mode.is_some() || nac_epsilon.is_some()) {
            return Err(crate::GxtbError::NotImplemented {
                feature: format!(
                    "the phonon non-analytic (LO-TO) correction for a {} (pbc {}) — drop --nac \
                     and keep --phonons, whose force constants are the masked real-space ones \
                     and ARE this system's. --nac builds the 3D dipole-dipole tensor \
                     4*pi/V (q.Z)^2/(q.eps.q), i.e. the STACK's non-analytic term: its q -> 0 \
                     value is finite and direction-dependent, while a slab's vanishes linearly \
                     in |q| and a chain's has yet another form, so the 3D expression is the \
                     WRONG LIMIT rather than an approximation a thicker vacuum converges away",
                    cell.periodicity().kind_label(),
                    cell.periodicity()
                ),
                stage: "the Ewald structure-factor route (design §12 Ewald: reduced-dimensional electrostatics — the 2D/1D \
                        non-analytic term of the dynamical matrix)"
                    .to_string(),
            });
        }
    }
    if charge_override.is_some() || multiplicity_override.is_some() {
        // Rebuilding with the overridden charge/multiplicity must PRESERVE the
        // periodic cell — otherwise a periodic input combined with --charge or
        // --multiplicity silently drops the lattice, which makes --kpoints /
        // --stress / --cell-opt wrongly report "requires a periodic input" and,
        // worse, makes a plain periodic single point return the MOLECULAR
        // (isolated) energy with no error.
        let cell = molecule.cell().cloned();
        let mut rebuilt = Molecule::with_charge_and_multiplicity(
            molecule.atoms().to_vec(),
            charge_override.unwrap_or_else(|| molecule.total_charge()),
            multiplicity_override.unwrap_or_else(|| molecule.spin_multiplicity()),
        )?;
        if let Some(cell) = cell {
            rebuilt = rebuilt.with_cell(cell);
        }
        molecule = rebuilt;
    }
    // Cross-flag validation for the periodic electric-field response family,
    // BEFORE the first SCF. The crate has a recorded defect where `--foec
    // --toec-save X` ran 244 stress evaluations and was refused afterwards; a
    // refusal that costs an hour is a bug report, not a guard, and these three
    // are supercell SCF + response solves.
    if dielectric_tensor.is_none() && dielectric_tensor_save.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--dielectric-tensor-save writes the first-principles eps_inf table; add \
             --dielectric-tensor N1 N2 N3"
                .to_string(),
        ));
    }
    if periodic_raman.is_none() && periodic_raman_modes {
        return Err(crate::GxtbError::InvalidInput(
            "--periodic-raman-modes projects the periodic Raman tensor on the Gamma modes; add \
             --periodic-raman N1 N2 N3"
                .to_string(),
        ));
    }
    if optical_activity_omegas.is_none() && roa_omega.is_none() && optical_activity_origin.is_some()
    {
        return Err(crate::GxtbError::InvalidInput(
            "--optical-activity-origin configures --optical-activity / --roa but neither was \
             requested; add one"
                .to_string(),
        ));
    }
    if dielectric_q.is_some() && dielectric_q_point.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--dielectric-q N1 N2 N3 needs --dielectric-q-point Q1,Q2,Q3 (fractional q, \
             commensurate with N1 N2 N3)"
                .to_string(),
        ));
    }
    if dielectric_q.is_none() && dielectric_q_point.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--dielectric-q-point configures --dielectric-q N1 N2 N3 but --dielectric-q was not \
             requested; add it"
                .to_string(),
        ));
    }
    if born_charges.is_none() && (born_charges_save.is_some() || born_charges_source.is_some()) {
        return Err(crate::GxtbError::InvalidInput(
            "--born-charges-save/--born-charges-source configure --born-charges N1 N2 N3; \
             add it"
                .to_string(),
        ));
    }
    if berry_polarization.is_none() && berry_polarization_save.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--berry-polarization-save writes the Berry-phase polarization table; add \
             --berry-polarization N1 N2 N3"
                .to_string(),
        ));
    }
    // design §8.8: the quantum Hall driver needs a FIELD, and every modifier of
    // it needs the driver. The field has no default on purpose — a magnetic
    // field nobody asked for is exactly the "silent snap" §8.8 forbids, one
    // level up.
    if quantum_hall.is_some() && quantum_hall_field.is_none() && quantum_hall_flux.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--quantum-hall needs the field it is taken at: add --quantum-hall-flux P/Q \
             (the EXACT fraction of the flux quantum, e.g. 1/3) or --quantum-hall-field <B> \
             (atomic units, or a number followed by 'T' for tesla). There is no default \
             field, because a flux nobody asked for is the silent snap design section 8.8 \
             forbids"
                .to_string(),
        ));
    }
    if quantum_hall_field.is_some() && quantum_hall_flux.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--quantum-hall-field and --quantum-hall-flux both name the field; give one. \
             The fraction is exact by construction, the field is a request checked against \
             the admissible set"
                .to_string(),
        ));
    }
    // Electronic Boltzmann transport: the temperature has no default on purpose. The transport
    // tensors are functions OF temperature, so inventing one would be
    // reporting an answer at a condition the caller never named.
    if transport.is_some() && transport_temperature.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--transport needs the temperature it is taken at: add \
             --transport-temperature T1[,T2,...] in kelvin. There is no default, because \
             every tensor it reports is a function OF temperature"
                .to_string(),
        ));
    }
    if transport_mu.is_some() && transport_doping.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--transport-mu and --transport-doping both fix the carrier count; give one. \
             The chemical potential IS the carrier count, so honouring both would mean \
             solving one equation twice with two answers"
                .to_string(),
        ));
    }
    for (name, present) in [
        ("--wannier-flow-axes", wannier_flow_axes.is_some()),
        ("--wannier-flow-loop", wannier_flow_loop.is_some()),
        ("--wannier-flow-points", wannier_flow_points.is_some()),
        ("--wannier-flow-offset", wannier_flow_offset.is_some()),
        ("--wannier-flow-spin", wannier_flow_spin.is_some()),
        ("--wannier-flow-save", wannier_flow_save.is_some()),
    ] {
        if wannier_flow.is_none() && present {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{name} configures the Wannier charge centre flow; add \
                 --wannier-flow N1 N2 N3"
            )));
        }
    }
    for (name, present) in [
        ("--transport-mesh", transport_mesh.is_some()),
        ("--transport-temperature", transport_temperature.is_some()),
        ("--transport-doping", transport_doping.is_some()),
        ("--transport-mu", transport_mu.is_some()),
        ("--transport-save", transport_save.is_some()),
    ] {
        if transport.is_none() && present {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{name} configures electronic Boltzmann transport; add \
                 --transport N1 N2 N3"
            )));
        }
    }
    for (name, present) in [
        ("--berry-dipole-mesh", berry_dipole_mesh.is_some()),
        (
            "--berry-dipole-temperature",
            berry_dipole_temperature.is_some(),
        ),
        ("--berry-dipole-doping", berry_dipole_doping.is_some()),
        ("--berry-dipole-mu", berry_dipole_mu.is_some()),
        ("--berry-dipole-unshifted", berry_dipole_unshifted),
    ] {
        if berry_dipole.is_none() && present {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{name} configures the Berry curvature dipole; add --berry-dipole N1 N2 N3"
            )));
        }
    }
    if berry_dipole.is_some() && berry_dipole_temperature.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--berry-dipole needs the temperature it is taken at: add \
             --berry-dipole-temperature T (kelvin). There is no default, because the dipole \
             is a Fermi-surface integral whose window IS the temperature"
                .to_string(),
        ));
    }
    if berry_dipole_mu.is_some() && berry_dipole_doping.is_some() {
        return Err(crate::GxtbError::InvalidInput(
            "--berry-dipole-mu and --berry-dipole-doping both fix the carrier count; give \
             one. The chemical potential IS the carrier count"
                .to_string(),
        ));
    }
    for (name, present) in [
        ("--effective-mass-k", effective_mass_k.is_some()),
        (
            "--effective-mass-tolerance",
            effective_mass_tolerance.is_some(),
        ),
        ("--effective-mass-spin", effective_mass_spin.is_some()),
        ("--effective-mass-save", effective_mass_save.is_some()),
    ] {
        if effective_mass.is_none() && present {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{name} configures the effective mass tensor; add \
                 --effective-mass N1 N2 N3"
            )));
        }
    }
    for (name, present) in [
        ("--quantum-hall-field", quantum_hall_field.is_some()),
        ("--quantum-hall-flux", quantum_hall_flux.is_some()),
        ("--quantum-hall-spin", quantum_hall_spin.is_some()),
        ("--quantum-hall-plane", quantum_hall_plane.is_some()),
        ("--quantum-hall-max-q", quantum_hall_max_q.is_some()),
        ("--quantum-hall-mesh", quantum_hall_mesh.is_some()),
        ("--quantum-hall-save", quantum_hall_save.is_some()),
    ] {
        if quantum_hall.is_none() && present {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{name} configures the quantum Hall conductance; add \
                 --quantum-hall N1 N2 N3"
            )));
        }
    }
    // The piezoelectric response. The same rule as the three rows above, for the same measured
    // reason: the piezoelectric stencil is 12 Berry supercell SCFs (plus the
    // Hessian and Lambda under --piezo-relax-ions, and 13 stress evaluations
    // under --piezo-strain-charge), so every flag that would be silently
    // ignored — and the molecular input the route cannot strain at all — is
    // refused HERE, before the first SCF.
    if piezo.is_none()
        && (piezo_save.is_some()
            || piezo_step.is_some()
            || piezo_columns.is_some()
            || piezo_relax_ions
            || piezo_strain_charge)
    {
        return Err(crate::GxtbError::InvalidInput(
            "--piezo-save/--piezo-step/--piezo-columns/--piezo-relax-ions/\
             --piezo-strain-charge configure --piezo N1 N2 N3; add it"
                .to_string(),
        ));
    }
    if piezo.is_some() && molecule.cell().is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--piezo requires a periodic input (Lattice=\"...\" in the extended-XYZ \
             comment line): the piezoelectric tensor is the STRAIN derivative of the \
             crystal polarization, and a molecule has no cell to strain"
                .to_string(),
        ));
    }
    // design §8 magnetic follow-up (ECD rotatory strengths): a rotatory strength is a
    // property OF a TD state, so `--td-ecd` alone has nothing to be the
    // rotatory strength of. Refused BEFORE the SCF, like the other cross-flag
    // checks here, so the user is told in milliseconds rather than after a
    // converged ground state.
    if run_td_ecd && td_states.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--td-ecd requires --td N: the rotatory strength R_n is a property of a \
             converged TD excited state, so there is nothing to report without one"
                .to_string(),
        ));
    }
    if run_vcd && (magnetic_field.is_some() || electric_field.is_some() || hessian_numerical) {
        return Err(crate::GxtbError::InvalidInput(
            "--vcd requires an analytic, zero-field reference".into(),
        ));
    }
    if run_vcd || ecd_spectrum_file.is_some() {
        let range = cd_range.unwrap_or([0.0, 1.0]);
        crate::magnetic::CdBroadening {
            start: range[0],
            stop: range[1],
            points: cd_points,
            fwhm: cd_fwhm.unwrap_or(1.0),
            profile: cd_profile.unwrap_or(crate::magnetic::CdLineShape::Gaussian),
        }
        .validate()?;
    }
    let mcd_request = run_mcd.then(|| {
        let defaults = crate::TdOptions::default();
        crate::TdOptions {
            n_states: td_states.unwrap_or(defaults.n_states),
            method: if td_full_rpa { crate::TdMethod::Rpa } else { crate::TdMethod::Tda },
            spin: if td_triplets { crate::TdSpin::Triplet } else { crate::TdSpin::Singlet },
            tolerance: td_tolerance.unwrap_or(defaults.tolerance),
            ..defaults
        }
    });
    if let Some(request) = &mcd_request {
        crate::magnetic::mcd::validate_mcd_request(&molecule, request)?;
    }
    let giao_ecd_request = run_td_ecd_giao.then(|| {
        let defaults = crate::TdOptions::default();
        crate::TdOptions {
            n_states: td_states.unwrap_or(defaults.n_states),
            method: if ecd_tda { crate::TdMethod::Tda } else { crate::TdMethod::Rpa },
            spin: if td_triplets { crate::TdSpin::Triplet } else { crate::TdSpin::Singlet },
            tolerance: td_tolerance.unwrap_or(defaults.tolerance),
            ..defaults
        }
    });
    if let Some(request) = &giao_ecd_request {
        use crate::magnetic::field::LondonPhaseModel;
        crate::magnetic::ecd::validate_giao_request(&molecule, request)?;
        if ecd_full_phase {
            crate::magnetic::ecd::validate_giao_phase(&molecule, LondonPhaseModel::FullOperator)?;
        }
    }
    // Spin-orbit coupling, validated HERE, ahead of the SCF: the zeta source
    // is an INPUT, a broken table or a contradictory request must cost
    // nothing, and the provenance the table carries is read before anything
    // is computed from it.
    // The spiral: a periodic object with an explicit torus, refused with
    // a k grid (it builds its own Gamma-point supercell) and BEFORE the SCF.
    for (flag, requested) in [
        ("--spiral-factors", spiral_factors.is_some()),
        ("--spiral-cone", (spiral_cone_degrees - 90.0).abs() > 0.0),
    ] {
        if requested && spin_spiral.is_none() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} configures --spin-spiral but --spin-spiral was not requested, so \
                 nothing would consume it"
            )));
        }
    }
    let mut spiral_primitive: Option<crate::periodic::Lattice> = None;
    if let Some(fraction) = spin_spiral {
        let Some(primitive) = molecule.cell().cloned() else {
            return Err(crate::GxtbError::InvalidInput(
                "--spin-spiral needs a periodic input (a cell): a spin spiral is a PERIODIC \
                 object, and the fractions name a wavevector of the primitive reciprocal \
                 lattice"
                    .to_string(),
            ));
        };
        if kpoint_grid.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--spin-spiral builds its own Gamma-point Born-von-Karman supercell from the \
                 primitive cell; drop --kpoints (the torus size is --spiral-factors)"
                    .to_string(),
            ));
        }
        let Some(factors) = spiral_factors else {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--spin-spiral {fraction:?} needs --spiral-factors N1 N2 N3: the \
                 Born-von-Karman torus the spiral lives on has no default size, and q_s must \
                 be commensurate with it"
            )));
        };
        if factors.contains(&0) {
            return Err(crate::GxtbError::InvalidInput(
                "--spiral-factors must all be positive".to_string(),
            ));
        }
        if !spiral_cone_degrees.is_finite() {
            return Err(crate::GxtbError::InvalidInput(
                "--spiral-cone must be a finite angle in degrees".to_string(),
            ));
        }
        spiral_primitive = Some(primitive);
        molecule = crate::periodic::supercell(&molecule, factors)?;
        println!(
            "spin spiral: the input is replicated {}x{}x{} into its Born-von-Karman torus \
             ({} atoms); every report of this run refers to the torus",
            factors[0],
            factors[1],
            factors[2],
            molecule.len()
        );
    }
    if run_dmi && spin_spiral.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--dmi needs --spin-spiral F1,F2,F3 (and --spiral-factors): the \
             Dzyaloshinskii-Moriya energy is the ODD-in-q_s part of the spiral energy, so \
             there is nothing to take it from without a spiral"
                .to_string(),
        ));
    }
    if cotton_mouton_iterations.is_some() && !run_cotton_mouton {
        return Err(crate::GxtbError::InvalidInput("--cotton-mouton-response-iterations requires --cotton-mouton".into()));
    }
    if cotton_mouton_temperature.is_some() && !run_cotton_mouton {
        return Err(crate::GxtbError::InvalidInput(
            "--cotton-mouton-temperature configures --cotton-mouton but --cotton-mouton was \
             not requested, so nothing would consume it"
                .to_string(),
        ));
    }
    if heisenberg_unpaired.is_some() && heisenberg_sites.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--heisenberg-unpaired configures --heisenberg but --heisenberg was not \
             requested, so nothing would consume it"
                .to_string(),
        ));
    }
    let wants_zeta = run_spin_orbit
        || run_dmi
        || anisotropy_axes.is_some()
        || run_g_tensor
        || run_magnetoelectric
        || moke_omegas.is_some()
        || spinor_alpha_omegas.is_some()
        || gks.spin_orbit
        || molecular_curie.is_some();
    for (flag, requested) in [
        ("--soc-zeta", soc_zeta.is_some()),
        ("--soc-model", soc_model.is_some()),
    ] {
        if requested && !wants_zeta {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} configures --spin-orbit, --dmi, --anisotropy, --g-tensor, \
                 --magnetoelectric, --moke, --spinor-alpha, --gks-soc or --molecular-mcd-curie but none of them was requested, so \
                 nothing would consume it"
            )));
        }
    }
    let soc_zeta_model: Option<crate::spin::ZetaModel> = if wants_zeta {
        let drivers: Vec<&str> = [
            ("--spin-orbit", run_spin_orbit),
            ("--dmi", run_dmi),
            ("--anisotropy", anisotropy_axes.is_some()),
            ("--g-tensor", run_g_tensor),
            ("--magnetoelectric", run_magnetoelectric),
            ("--moke", moke_omegas.is_some()),
            ("--spinor-alpha", spinor_alpha_omegas.is_some()),
            ("--gks-soc", gks.spin_orbit),
            ("--molecular-mcd-curie", molecular_curie.is_some()),
        ]
        .into_iter()
        .filter_map(|(flag, on)| on.then_some(flag))
        .collect();
        match (&soc_zeta, &soc_model) {
            (Some(_), Some(_)) => {
                return Err(crate::GxtbError::InvalidInput(
                    "--soc-zeta and --soc-model are two zeta sources; give one".to_string(),
                ));
            }
            (None, None) => {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{} needs a zeta source: zeta is a REQUIRED input with no default \
                     (g-xTB carries no spin-orbit constant and this project does not recite a \
                     table). Give --soc-zeta PATH (rows `Z l zeta_Eh` with a `# provenance:` \
                     line) or --soc-model unscreened-hydrogenic, selected by name",
                    drivers.join(" / ")
                )));
            }
            (Some(path), None) => {
                let text = std::fs::read_to_string(path).map_err(|error| {
                    crate::GxtbError::InvalidInput(format!(
                        "--soc-zeta {}: {error}",
                        path.display()
                    ))
                })?;
                Some(crate::spin::parse_zeta_table(&text)?)
            }
            (None, Some(name)) => Some(crate::spin::zeta_model_by_name(name)?),
        }
    } else {
        None
    };
    // design §9.3 magnon DFPT the commensurate-q magnon step (the commensurate-q spin-flip pattern on
    // the Gamma Born-von-Karman supercell state) is not landed: a periodic
    // cell is refused BEFORE the SCF with the stage, not after a converged
    // supercell state.
    if run_magnon && molecule.cell().is_some() {
        return Err(crate::GxtbError::NotImplemented {
            feature: "the magnon (transverse spin-flip) susceptibility chi+-(q) of a PERIODIC \
                      reference: the molecular q = 0 operator, its Goldstone gate and chi+- are \
                      implemented (spin::magnon, --magnon on a molecule); the commensurate-q \
                      pattern e^{iq.T} over the Born-von-Karman supercell (the commensurate-q magnon step) and the \
                      rotating frame at arbitrary q_s (design §12 (the primitive-cell Fock)) are not"
                .to_string(),
            stage: "noncollinear g-xTB (design §9.3 magnon DFPT, the commensurate lab-frame spin spiral: commensurate q on the BvK torus; the commensurate-q magnon step of the \
                    magnetic wave)"
                .to_string(),
        });
    }
    // design §9 and §10 dynamic polarizability: the molecular-only response routes. `--hyperfine`
    // has its own fronted refusal further down (it is a post-SCF report). The
    // routes listed here each cost a full response stencil, so they are refused
    // up front. The responses to a uniform magnetic field (`--magnetizability`,
    // `--hypermagnetizability`, `--nmr-shielding`) have a periodic form.
    if molecule.cell().is_some() {
        for (flag, requested) in [
            ("--spin-susceptibility", run_spin_susceptibility),
            ("--spin-couplings", run_spin_couplings),
            ("--alpha-omega", alpha_omegas.is_some()),
            ("--lanczos-spectrum", lanczos.path.is_some()),
            ("--gamma", run_gamma),
            ("--vcd", run_vcd),
            ("--cotton-mouton", run_cotton_mouton),
            ("--j-couplings", run_j_couplings),
        ] {
            if requested {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} is molecular only: the collinear spin response and the \
                     position-operator field RHS (-F.r) are both ill-defined under PBC \
                     (the periodic spin response is design section 9 chi+-(q), and the \
                     periodic dielectric response is --dielectric-tensor)"
                )));
            }
        }
    }
    // `--static-state` x everything else, validated HERE — OUTSIDE the
    // `use_generated_scf` branch below, which is the only place it could be:
    // the flag's whole effect is to skip that branch, and every cross-flag rule
    // the CLI has is inside it.
    //
    // `--static-state` selects one NON-self-consistent pass at the neutral
    // reference state (`ElectronicState::neutral` + `calculate`). It is not a
    // cheaper SCF: `neutral` carries zero atomic charges and NOTHING ELSE — no
    // density, no orbitals — so every electronic term of the report comes out
    // exactly zero and the total IS the classical repulsion. Measured on
    // h2.xyz: `eht_h0 = acp = first_order_charge = ... = external_field = 0`,
    // `total = repulsion = 0.106851859408`.
    //
    // Everything the generated-SCF branch owns was therefore INERT rather than
    // refused, and so was rather more than that. Every one of these exited 0
    // with the identical report of a bare `--static-state` run, the request
    // silently gone:
    //
    //   --static-state --gamma / --polarizability / --td 2 / --hessian / --ir
    //   --static-state --opt          (no optimization, no h2.opt.xyz)
    //   --static-state --etemp 500    (no smearing, no Mermin free energy)
    //   --static-state --alpb water   (gas-phase energy under a solvent flag)
    //   --static-state --bfield ...   (the zero-field Hamiltonian)
    //   --static-state --exafs        (which ALONE refuses for a missing absorber)
    //   --static-state --efield ...   (external_field stays 0.000000000000)
    //   --static-state --charge 1     (report prints `charge = 1` ABOVE the
    //                                  neutral total, to every digit; --charge
    //                                  -1 and --uhf 1 the same)
    //   --static-state h2box.xyz      (prints `periodic = true` and then the
    //                                  MOLECULAR total, bit-identical to
    //                                  h2.xyz: the cell is dropped)
    //
    // Five rules, because there are five reasons — `--xanes` (which owns a
    // better refusal), a periodic input, a state that is not the neutral
    // singlet, the properties, the SCC knobs — and a CATCH-ALL after them so
    // that completeness does not depend on this list staying in step with the
    // parser. None of it is a roadmap gap — the properties exist and the knobs
    // work, on the SCF path this flag declines — so all of it is `InvalidInput`:
    // the request contradicts itself.
    run_ir |= ir_spectrum.is_some() || apt_save.is_some();
    run_raman |= raman_spectrum.is_some() || dalphadr_save.is_some();
    match (&mut diffuse, diffuse_memory) {
        (Some(_), _) if !(run_raman || run_polarizability || td_states.is_some()) => {
            return Err(crate::GxtbError::InvalidInput(
                "--diffuse changes --polarizability, --raman and --td; give one of them"
                    .to_string(),
            ));
        }
        (Some(options), limit) => options.memory_limit_bytes = limit,
        (None, Some(_)) => {
            return Err(crate::GxtbError::InvalidInput(
                "--diffuse-memory-limit requires --diffuse".to_string(),
            ));
        }
        (None, None) => {}
    }
    if diffuse.is_some() && td_states.is_some() {
        for (flag, requested) in [
            ("--td-hessian", td_hessian_state.is_some()),
            ("--td-ecd", run_td_ecd),
            ("--td-ecd-giao", run_td_ecd_giao),
            ("--opt-excited", opt_excited.is_some()),
            ("--fc-spectrum", fc_spectrum.is_some()),
            ("--vibronic-absorption", absorption.path.is_some()),
        ] {
            if requested {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--td with --diffuse gives excitation energies, strengths and gradients; it \
                     does not take {flag}"
                )));
            }
        }
        if td_gradient_state.is_some() && excitation_shifts.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--td-state with --diffuse does not take --excitation-shifts".to_string(),
            ));
        }
    } else {
        for (flag, requested) in [
            ("--excitation-shifts", excitation_shifts.is_some()),
            ("--shift-derivatives-save", shift_derivatives.is_some()),
        ] {
            if requested {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} requires --td N --diffuse"
                )));
            }
        }
    }
    let excitation_shifts = excitation_shifts
        .map(|path| read_excitation_shifts(&path))
        .transpose()?;
    if !use_generated_scf {
        if run_xanes {
            // `--xanes` refuses on every path it reaches; `--static-state`
            // simply never reached it. Raise the crate's OWN typed refusal —
            // the missing core basis is what a user asking for XANES needs to
            // read, not a sentence about which SCF this run declined.
            return Err(crate::xafs::xanes_refusal());
        }
        if molecule.cell().is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--static-state cannot be combined with a PERIODIC input: the non-self-\
                 consistent pass evaluates the molecular assembly at the neutral reference \
                 state, with no lattice sum and no Brillouin-zone sampling. It did not refuse \
                 and it did not go periodic either — it printed `periodic = true` above the \
                 ISOLATED total (measured: the 7 A H2 cell reported 0.106851859408 Eh, \
                 bit-identical to the same two atoms with no Lattice= at all). Drop \
                 --static-state for the periodic single point, or drop the Lattice= line"
                    .to_string(),
            ));
        }
        // The reference state itself. Keyed on the resulting STATE and not on
        // which flags were typed, because `--charge 0` on a neutral molecule
        // asks for exactly what this path does: it is the state that has to be
        // the neutral singlet, not the command line that has to stay silent
        // about it. `--charge 1`, `--charge -1` and `--uhf 1` are the requests
        // that were taken, echoed in the report header, and then had nothing to
        // act on — `ElectronicState::neutral` carries zero atomic charges and
        // no density at all. The reference CLASS needs no test of its own
        // here: the neutral pass is the restricted closed shell by
        // construction, and `--unrestricted` (the forced-unrestricted class)
        // is not in `STATIC_STATE_HONOURS`, so the catch-all below refuses it.
        if molecule.total_charge() != 0 || molecule.spin_multiplicity() != 1 {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--static-state cannot evaluate the charge {} multiplicity {} state it was \
                 asked for: the pass is evaluated at the NEUTRAL reference state, which \
                 carries zero atomic charges and no density, so neither the charge nor the \
                 spin state has anything to act on. Neither was applied and neither was \
                 refused — `--static-state --charge 1` and `--static-state --charge -1` both \
                 printed the neutral total to every digit under a header that repeated the \
                 charge back, and `--uhf 1` on the CH3 radical printed the closed-shell \
                 number under `multiplicity = 2`. Drop --static-state to run the state you \
                 asked for",
                molecule.total_charge(),
                molecule.spin_multiplicity()
            )));
        }
        for (flag, requested) in [
            ("--opt", run_opt),
            ("--cell-opt", run_cell_opt),
            ("--stress", run_stress),
            ("--hessian", run_hessian),
            ("--ir", run_ir),
            ("--raman", run_raman),
            ("--anharm", run_anharmonic),
            ("--anharm-intensities", anharm_intensities),
            ("--polarizability", run_polarizability),
            ("--alpha-omega", alpha_omegas.is_some()),
            ("--lanczos-spectrum", lanczos.path.is_some()),
            ("--beta", run_beta),
            ("--gamma", run_gamma),
            ("--td", td_states.is_some()),
            ("--td-state", td_gradient_state.is_some()),
            ("--td-hessian", td_hessian_state.is_some()),
            ("--td-spectrum", td_spectrum.is_some()),
            ("--opt-excited", opt_excited.is_some()),
            ("--fc-spectrum", fc_spectrum.is_some()),
            ("--vibronic-absorption", absorption.path.is_some()),
            ("--hall-conductivity", hall.geometry.is_some()),
            ("--floquet", floquet_options.is_some()),
            ("--ionic-virtuals", ionic_virtuals.enabled()),
            ("--nexafs", run_nexafs),
            ("--exafs", run_exafs),
            ("--elastic", run_elastic),
            ("--elastic-moduli", run_elastic_moduli),
            ("--eos", run_eos),
            ("--toec", run_toec),
            ("--foec", run_foec),
            ("--cubic-fc", cubic_fc.is_some()),
            ("--quartic-fc", quartic_fc.is_some()),
            ("--cubic-along", cubic_along.is_some()),
            ("--quartic-along", quartic_along.is_some()),
            ("--cubic-block", cubic_block_atoms.is_some()),
            ("--quartic-block", quartic_block_atoms.is_some()),
            ("--cubic-tensor", run_cubic_tensor),
            ("--quartic-tensor", run_quartic_tensor),
            ("--quartic-cartesian", quartic_cartesian.is_some()),
            ("--phonons", run_phonons.is_some()),
            ("--gruneisen", run_gruneisen.is_some()),
            ("--phonon-thermo", phonon_thermo.is_some()),
            ("--static-dielectric", static_dielectric.is_some()),
            ("--dielectric-tensor", dielectric_tensor.is_some()),
            ("--quantum-metric", quantum_metric.is_some()),
            ("--born-charges", born_charges.is_some()),
            ("--berry-polarization", berry_polarization.is_some()),
            ("--piezo", piezo.is_some()),
            ("--hyperfine", run_hyperfine),
            ("--magnetizability", run_magnetizability),
            ("--magnetizability-gradient", run_magnetizability_gradient),
            ("--hypermagnetizability", run_hypermagnetizability),
            ("--vcd", run_vcd),
            ("--nmr-shielding", run_nmr_shielding),
            ("--mcd", run_mcd),
            ("--td-ecd-giao", run_td_ecd_giao),
            ("--j-couplings", run_j_couplings),
            ("--spin-susceptibility", run_spin_susceptibility),
            ("--spin-couplings", run_spin_couplings),
            ("--magnon", run_magnon),
            ("--stab", run_stability),
            ("--orbitals", print_orbitals),
            ("--orbitals-save", orbitals_save.is_some()),
            ("--molden", molden_save.is_some()),
            ("--response-save", response_save.is_some()),
            ("--bands", band_path_spec.is_some()),
            ("--dos", run_dos),
            ("--multipole-rank", multipole_rank_explicit),
        ] {
            if requested {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--static-state cannot be combined with {flag}: --static-state evaluates \
                     ONE non-self-consistent pass at the NEUTRAL reference state, so the run \
                     produces no converged density, no orbital analysis and no SCF state for \
                     {flag} to be a property of. It was not refused before this guard and it \
                     was not computed either — the flag was silently ignored and the run \
                     printed the plain static-state report. Drop --static-state to get \
                     {flag}, or drop {flag} to get the static-state energy"
                )));
            }
        }
        for (flag, requested) in [
            ("--scf-verbose", scf_verbose),
            ("--scf-max-cycles", scf_max_cycles.is_some()),
            ("--scf-energy-tol", scf_energy_tol.is_some()),
            ("--scf-density-tol", scf_density_tol.is_some()),
            ("--scf-residual-tol", scf_residual_tol.is_some()),
            ("--mixer", scf_mixer.is_some()),
            ("--etemp", electronic_kt.is_some()),
            ("--alpb", alpb_solvent.is_some()),
            ("--alpb-params", alpb_params.is_some()),
            ("--cpcmx", cpcmx_spec.is_some()),
            ("--cpcmx-mode", cpcmx_mode.is_some()),
            ("--kpoints", kpoint_grid.is_some()),
            ("--kpoints-symmetry", reduce_kpoints),
            ("--nn", nn_model_path.is_some()),
            ("--dc", run_dc),
            ("--dc-cent", dc_central_angstrom.is_some()),
            ("--dc-buf", dc_buffer_angstrom.is_some()),
            ("--dc-smooth", dc_smooth.is_some()),
            ("--dc-preset", dc_preset.is_some()),
            ("--efield", electric_field.is_some()),
            ("--bfield", magnetic_field.is_some()),
            ("--bfield-full-phase", magnetic_full_phase),
            ("--bfield-no-tmag", magnetic_no_tmag),
        ] {
            if requested {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--static-state cannot be combined with {flag}: {flag} configures the \
                     self-consistent solve — its convergence, its reference occupations, its \
                     solvent, its k-point sampling, its Hamiltonian or its solver — and \
                     --static-state runs no such solve. It evaluates ONE pass at the NEUTRAL \
                     reference state, so {flag} had no consumer and was silently ignored \
                     rather than applied. Drop --static-state to make {flag} take effect"
                )));
            }
        }
        // The catch-all, and the reason the rules above are allowed to be
        // readable rather than exhaustive. Everything the static path can still
        // honour reaches it through the PARAMETER STORE or the geometry, both
        // of which are built before the branch: `--params` and `--set-param`
        // feed `ParameterStore`, `--scale-term` feeds `CalculationOptions`
        // (measured: `--static-state --scale-term repulsion=0.5` halves the
        // total, which on this path IS the whole energy), and `--bohr` /
        // `--angstrom` reinterpret the coordinates. Every other flag consumes
        // something only the generated-SCF branch builds.
        //
        // Listing what WORKS rather than what does not is what makes this
        // complete: a flag the parser grows later is refused here until it is
        // classified, instead of joining the silence.
        const STATIC_STATE_HONOURS: &[&str] = &[
            "--static-state",
            "--params",
            "--set-param",
            "--scale-term",
            "--bohr",
            "--angstrom",
            // Honoured only when they name the NEUTRAL SINGLET, which the
            // state check above decides; anything else is refused there.
            "--charge",
            "--multiplicity",
            "--uhf",
        ];
        if let Some(flag) = given
            .iter()
            .find(|flag| !STATIC_STATE_HONOURS.contains(&flag.as_str()))
        {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--static-state cannot be combined with {flag}: the non-self-consistent pass \
                 at the neutral reference state consumes only what is built BEFORE the SCF — \
                 the parameter store (--params, --set-param), the term scales (--scale-term), \
                 the coordinates (--bohr, --angstrom) and a neutral-singlet charge/spin \
                 request (--charge, --multiplicity, --uhf) — and {flag} configures or reads \
                 something the generated-SCF branch builds, which this flag exists to skip. \
                 Nothing downstream would have seen it, so it is refused here rather than \
                 dropped in silence"
            )));
        }
    }
    if cpcmx_mode.as_deref() == Some("post-scf") {
        let read: Vec<&str> =
            CONDUCTOR_PROPERTIES.iter().copied().filter(|flag| given.iter().any(|g| g == flag)).collect();
        if !read.is_empty() {
            println!("{}", crate::solvation::restoring_strength::conductor_note(&read.join(", ")));
        }
    }
    let calculator = {
        let mut calc_options = crate::CalculationOptions::default();
        calc_options.electric_field = electric_field;
        calc_options.term_scales = term_scales;
        GxtbCalculator::with_options(parameters, calc_options)
    };
    let mut orbital_analysis: Option<crate::OrbitalAnalysis> = None;
    let mut stress_output: Option<[[f64; 3]; 3]> = None;
    let mut nn_stress_point: Option<crate::nn::ConsistentPoint> = None;
    // Slab / chain only: the post-SCF stack-electrostatics report (what the
    // 3D Ewald sum over the padded cell adds, and the gate it passed).
    let mut stack_report: Option<String> = None;
    // Multipole display lines, computed where the SCF state exists but
    // printed after the `dipole_au` line below (Gaussian-style grouping).
    let mut multipole_lines: Vec<String> = Vec::new();
    let mut multipole_origin = [0.0_f64; 3];
    let result = if use_generated_scf {
        let mut options = GeneratedScfOptions::default();
        // `--dc` answers with `report_dc` and RETURNS ahead of every property
        // driver; the flags it can honour and the typed refusals of the rest
        // are ONE allow-list, `DC_HONOURS`, in the pre-driver block (which also
        // classifies the refused flags by reason and wires `--stress`).
        options.scf.verbose = scf_verbose;
        // First-class SCC convergence controls (defaults = the official-
        // compliant GeneratedScfOptions values; each flag overrides one knob).
        if let Some(value) = scf_max_cycles {
            options.scf.max_cycles = value;
        }
        if let Some(value) = scf_energy_tol {
            options.scf.energy_tolerance = value;
        }
        if let Some(value) = scf_density_tol {
            options.scf.density_tolerance = value;
        }
        if let Some(value) = scf_residual_tol {
            options.scf.residual_tolerance = value;
        }
        if let Some(value) = scf_mixer {
            options.scf.mixer = Some(value);
        }
        options.force_unrestricted = force_unrestricted;
        options.settle_degenerate_shell = !keep_degenerate_state;
        if let Some(check) = saddle_check {
            options.saddle_check = check;
        }
        options.descend_saddle = descend_saddle;
        if keep_degenerate_state {
            // Say so: on a molecule with no degenerate shell the flag changes
            // nothing, and a silent flag reads as one that was not taken.
            println!(
                "degenerate shell     = kept as the SCF leaves it (--keep-degenerate-state; \
                 no settling to the lowest state)"
            );
        }
        if (run_hessian || run_ir || run_raman || run_vcd) && !hessian_numerical {
            crate::hessian::apply_periodic_hessian_reference_mixer(&molecule, &mut options);
        }
        if giao_ecd_request.is_some() {
            crate::magnetic::ecd::apply_london_ecd_reference_mixer(&molecule, &mut options);
        }
        options.electric_field = electric_field;
        if magnetic_full_phase {
            validate_full_phase_single_point_flags(&given, magnetic_field)?;
        }
        // A finite `B` selects a different HAMILTONIAN, not just an extra
        // term, so it travels as a request with its own controls.
        options.magnetic_field = magnetic_field.map(|field| {
            let mut request = crate::magnetic::MagneticFieldRequest::new(field);
            if magnetic_full_phase {
                request.options.phase_model = crate::magnetic::LondonPhaseModel::FullOperator;
                request.options.scf.apply_convergence_controls(
                    scf_max_cycles, scf_energy_tol, scf_density_tol, scf_residual_tol,
                );
            }
            if magnetic_no_tmag {
                request.options.model = crate::magnetic::MagneticModel::LondonPhaseInheritance;
            }
            request
        });
        // Diagnostic env-var toggles to isolate the SCF over-relaxation driver.
        let diag = |name: &str| crate::diagnostics::env_flag(name);
        if diag("DIAG_NO_OFX") {
            options.include_ofx = false;
        }
        if diag("DIAG_NO_BOCORR") {
            options.include_mfx_bocorr = false;
        }
        if diag("DIAG_NO_AES") {
            options.include_aes = false;
        }
        if diag("DIAG_NO_D4") {
            options.include_d4 = false;
        }
        if diag("DIAG_NO_ACP") {
            options.include_acp = false;
        }
        if diag("DIAG_NO_MFX") {
            options.include_mfx = false;
        }
        if diag("DIAG_NO_OFX") {
            options.include_ofx = false;
        }
        if diag("DIAG_NO_H0ANISO") {
            options.include_h0_anisotropy = false;
        }
        if diag("DIAG_NO_2ND") {
            options.include_second_order_charge = false;
        }
        if diag("DIAG_ACP_PIECES") {
            // design §12 (the scaling survey): keep the ACP projector derivative in its generated
            // (rank-2) form instead of expanding it to `3N` matrices. Gated
            // bit-identical by `tests/acp_derivative_pieces.rs`; exposed as a
            // DIAG so the memory it saves can be MEASURED on the real CLI path
            // before anyone argues about making it the default.
            options.acp_projector_derivative_pieces = true;
        }
        if diag("DIAG_NO_GRADIENT") {
            // Energy and charges only. Omit the derivative buffers and
            // report that a Cartesian gradient was not evaluated.
            options.include_derivative_buffers = false;
        }
        if diag("DIAG_ITERATE_QVSZP_BASIS") {
            options.iterate_qvszp_basis_charges = true;
        }
        if diag("DIAG_QVSZP_BASIS_CN_MCTC") {
            options.use_mctc_erf_coordination_for_qvszp_basis_cn = true;
        }
        if diag("DIAG_QVSZP_BASIS_CN_GLOBAL") {
            options.use_mctc_erf_coordination_for_qvszp_basis_cn = false;
            options.use_global_coordination_for_qvszp_basis_cn = true;
        }
        if diag("DIAG_QVSZP_BASIS_CN_FILTERED") {
            options.use_mctc_erf_coordination_for_qvszp_basis_cn = false;
            options.use_global_coordination_for_qvszp_basis_cn = false;
        }
        if diag("DIAG_NO_DIIS") {
            options.scf.diis_size = 0;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_DERIVATIVE_STEP") {
            options.derivative_step = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_DERIVATIVE_STEP must be a float: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_DAMPING") {
            let damping = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!("DIAG_SCF_DAMPING must be a float: {err}"))
            })?;
            options.scf.damping = damping;
            options.scf.damping_min = damping;
            options.scf.damping_max = damping;
            options.scf.adaptive_damping = false;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_MAX_CYCLES") {
            options.scf.max_cycles = value.parse::<usize>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_MAX_CYCLES must be a positive integer: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_ENERGY_TOL") {
            options.scf.energy_tolerance = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_ENERGY_TOL must be a float: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_DENSITY_TOL") {
            options.scf.density_tolerance = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_DENSITY_TOL must be a float: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_RESIDUAL_TOL") {
            options.scf.residual_tolerance = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_RESIDUAL_TOL must be a float: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_LEVEL_SHIFT") {
            options.scf.level_shift = value.parse::<f64>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_LEVEL_SHIFT must be a float: {err}"
                ))
            })?;
        }
        if let Some(value) = crate::diagnostics::env_value("DIAG_SCF_DIIS_START") {
            options.scf.diis_start_cycle = value.parse::<usize>().map_err(|err| {
                crate::GxtbError::InvalidInput(format!(
                    "DIAG_SCF_DIIS_START must be a positive integer: {err}"
                ))
            })?;
        }
        if diag("DIAG_NO_FIRST_ONSITE") {
            options.include_first_order_onsite_charge = false;
        }
        if diag("DIAG_FIRST_SWITCH_DERIV_OFF") {
            options.include_first_order_onsite_switch_derivative = false;
        }
        if diag("DIAG_FIRST_POPSIGN") {
            options.use_population_sign_for_first_order_onsite_potential_ao_mapping = true;
        }
        if diag("DIAG_FIRST_QSIGN") {
            options.use_population_sign_for_first_order_onsite_potential_ao_mapping = false;
        }
        if diag("DIAG_2ND_POPSIGN") {
            options.use_population_sign_for_second_order_charge_potential_ao_mapping = true;
        }
        if diag("DIAG_SECOND_REFERENCE") {
            options.include_second_order_reference = true;
        }
        if diag("DIAG_NO_SECOND_REFERENCE") {
            options.include_second_order_reference = false;
        }
        if diag("DIAG_CHARGE_POPSIGN") {
            options.use_population_sign_for_charge_potential_ao_mapping = true;
        }
        if diag("DIAG_NO_GRADIENT") && diag("DIAG_SCF_STEP_FROM") {
            let generated = calculator.generate_scf_state(&molecule, options)?;
            println!("gxtb-rs diagnostic SCF report");
            println!("unit.energy = Eh");
            println!("atoms = {}", molecule.len());
            println!("charge = {}", molecule.total_charge());
            println!("multiplicity = {}", molecule.spin_multiplicity());
            println!("electronic = {:.12}", generated.scf.energy_electronic);
            println!("scc_cycles = {}", generated.scc_cycles);
            println!("scc_converged = {}", generated.scc_converged);
            if let Some(q) = &generated.electronic_state.atomic_charges {
                println!("charges = {:?}", q);
            }
            if diag("DIAG_DUMP_BASIS_QEFF") {
                println!("basis_q_input = {:?}", generated.basis_q_input);
                println!("basis_cn_input = {:?}", generated.basis_cn_input);
                println!("basis_qeff = {:?}", generated.basis_qeff);
            }
            crate::profiler::print_profile_report();
            return Ok(());
        }
        // A property that builds its OWN Born-von-Karman torus from the cell
        // (its N1 N2 N3) samples the Brillouin zone through that torus: its Γ
        // point IS its k grid. With --kpoints the cell below becomes the
        // k-supercell first, so the property replicated a replica and ran the
        // result through the k-split diagonalization, whose block-circulant
        // layout assumes the torus of the ORIGINAL primitive cell — a
        // different, silently wrong calculation (0.4.1). Refused by name; the
        // property's own grid is the knob.
        if kpoint_grid.is_some_and(|grid| grid != [1, 1, 1]) {
            for (flag, requested) in [
                ("--phonons", run_phonons.is_some()),
                ("--exafs-qgrid", exafs_qgrid.is_some()),
                ("--gruneisen", run_gruneisen.is_some()),
                ("--phonon-thermo", phonon_thermo.is_some()),
                ("--qha", qha.is_some()),
                ("--cubic-fc", cubic_fc.is_some()),
                ("--quartic-fc", quartic_fc.is_some()),
                ("--elph", elph.is_some()),
                ("--static-dielectric", static_dielectric.is_some()),
                ("--crystal-ir", crystal_ir.is_some()),
                ("--dielectric-tensor", dielectric_tensor.is_some()),
                ("--quantum-metric", quantum_metric.is_some()),
                ("--dielectric-q", dielectric_q.is_some()),
                ("--born-charges", born_charges.is_some()),
                ("--berry-polarization", berry_polarization.is_some()),
                ("--piezo", piezo.is_some()),
                ("--piezo-higher", piezo_higher.is_some()),
                ("--electrostriction", electrostriction.is_some()),
                ("--periodic-beta", periodic_beta.is_some()),
                ("--periodic-raman", periodic_raman.is_some()),
                ("--effective-mass", effective_mass.is_some()),
                ("--wannier-flow", wannier_flow.is_some()),
                ("--hall-conductivity", hall.geometry.is_some()),
                ("--quantum-hall", quantum_hall.is_some()),
                ("--transport", transport.is_some()),
                ("--berry-dipole", berry_dipole.is_some()),
            ] {
                if requested {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "{flag} builds its own Born-von-Karman torus from the cell (its N1 N2 N3), \
                         whose Gamma point IS its k sampling; with --kpoints the cell would be \
                         replicated twice and the result run through the k-split engine built for \
                         the torus of the ORIGINAL cell. Drop --kpoints and set the grid of {flag}"
                    )));
                }
            }
        }
        let periodic_roks_input =
            (roks.enabled && molecule.cell().is_some()).then(|| molecule.clone());
        let periodic_gks_input =
            (gks.order.is_some() && molecule.cell().is_some()).then(|| molecule.clone());
        if gks.orbital_magnetization && periodic_gks_input.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--gks-orbital-magnetization needs a periodic cell".into(),
            ));
        }
        if let Some(grid) = kpoint_grid {
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--kpoints requires a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line)"
                        .to_string(),
                ));
            }
            // The k-SCF is the BvK supercell engine (periodic/THEORY.md §6):
            // run the production Fock assembly on the explicit N1×N2×N3
            // supercell with only the diagonalization k-split over the
            // Γ-centered grid. Reported energies are per SUPERCELL.
            // Captured BEFORE the supercell replaces it: a k path must be
            // expressed in the PRIMITIVE reciprocal lattice. Using the
            // supercell's would shrink the Brillouin zone by the grid factor
            // and silently plot a fraction of the requested path.
            primitive_cell = molecule.cell().cloned();
            if grid != [1, 1, 1] && periodic_gks_input.is_none() {
                molecule = crate::periodic::supercell(&molecule, grid)?;
            }
            options.kpoint_grid = Some(grid);
            options.reduce_kpoints_by_time_reversal = reduce_kpoints;
            if periodic_gks_input.is_none() && periodic_roks_input.is_none() {
                println!(
                "kpoints: Γ-centered {}x{}x{} (BvK supercell engine; energies are per \
                 supercell = {} primitive cells)",
                grid[0],
                grid[1],
                grid[2],
                grid.iter().product::<usize>()
                );
            }
        }
        // `--bands`/`--dos` validation, HERE — before the optimizer, the cell
        // relaxation, the Hessian and the SCF, all of which used to run in
        // full before the band report was reached and refused. `--dos-save
        // d.dat --opt-traj t.xyz cell.xyz` paid a complete periodic geometry
        // optimization and then said no; a refusal that costs a relaxation is
        // a bug report, not a guard (the same reasoning that moved the elastic
        // family's guards forward, below).
        //
        // Both conditions are reachable WITHOUT --dos itself: `--dos-broadening`,
        // `--dos-points` and `--dos-save` all imply it, exactly as
        // `--ir-spectrum` implies --ir.
        if band_path_spec.is_some() || run_dos {
            // The molecular case used to reach the band report and be told to
            // "add --kpoints N1 N2 N3" — advice that cannot be followed,
            // because --kpoints answers "requires a periodic input" for the
            // same missing cell and sends the reader straight back.
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--bands/--dos require a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line): a band path and a density of states \
                     are both integrals over a Brillouin zone, which a molecule does \
                     not have"
                        .to_string(),
                ));
            }
            // Fronted copy of `periodic::band_report::bands_and_dos`'s own
            // refusal, same wording, so there is one message rather than two
            // that can drift.
            if kpoint_grid.is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--bands/--dos need a k-point sampling: add --kpoints N1 N2 N3. At Γ \
                     alone there is one k point, so there is no band dispersion to plot \
                     and no Brillouin zone to integrate"
                        .to_string(),
                ));
            }
        }
        if alpb_solvent.is_some() && alpb_params.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--alpb and --alpb-params are alternatives: name a shipped solvent OR supply \
                 your own parameter file, not both"
                    .to_string(),
            ));
        }
        if cpcmx_spec.is_some() && (alpb_solvent.is_some() || alpb_params.is_some()) {
            return Err(crate::GxtbError::InvalidInput(
                "--cpcmx and --alpb select different solvation models; pick one".to_string(),
            ));
        }
        if cpcmx_mode.is_some() && cpcmx_spec.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--cpcmx-mode requires --cpcmx".into(),
            ));
        }
        let solvation_request = match (&alpb_solvent, &alpb_params, &cpcmx_spec) {
            (Some(name), None, None) => Some(
                crate::solvation::SolvationRequest::from_solvent_name(&params, name)?,
            ),
            (None, Some(path), None) => Some(
                crate::solvation::SolvationRequest::from_parameter_file(&params, path)?,
            ),
            (None, None, Some(spec)) => {
                let request = crate::solvation::SolvationRequest::cpcmx_from_spec(
                    &params,
                    spec,
                    cpcmx_mode.as_deref(),
                )?;
                println!("cpcmx: {} [EXPERIMENTAL]", request.label);
                // The provenance transfer is printed on EVERY run, not only
                // in the docs: a user who takes the number without reading
                // docs/solvation.md is exactly the person this note is for.
                println!(
                    "cpcmx: PROVISIONAL PARAMETERS -- no CPCM-X constant was fitted to g-xTB. \
                     The COSMO-RS constants, the solvent sigma-surfaces and the SMD/CDS \
                     surface tensions are CPCM-X's own sets, transferred as shipped (gtb, \
                     the default: a TURBOMOLE-COSMO fit on a P-gTB density; xtb: the \
                     GFN2-xTB fit). Refit with param_fit -- see docs/solvation.md."
                );
                match request.cpcmx.as_ref().map(|options| options.mode) {
                    Some(crate::solvation::cpcmx::CpcmxMode::SelfConsistent) => println!(
                        "cpcmx: SELF-CONSISTENT mode -- conductor electrostatics + COSMO-RS \
                         restoration IN the SCF (a variational variant of CPCM-X, not the \
                         reference method) + SMD/CDS, ring, standard-state and shift terms; \
                         molecular energy, analytic gradient and analytic Hessian. \
                         --cpcmx-mode post-scf selects the reference method."
                    ),
                    Some(crate::solvation::cpcmx::CpcmxMode::PostScf) => println!(
                        "cpcmx: POST-SCF mode (the reference method) -- conductor SCF, then \
                         COSMO-RS restoration + SMD/CDS, ring, standard-state and shift terms \
                         with the electronic charge response carried through the analytic \
                         gradient and Hessian."
                    ),
                    None => println!(
                        "cpcmx: ELECTROSTATIC core only (CPCM on a smooth Gaussian cavity); \
                         the energy printed below contains no restoring or CDS term."
                    ),
                }
                Some(request)
            }
            _ => None,
        };
        if let Some(request) = solvation_request {
            // Refused HERE as well as inside the SCF, so the user is told before
            // an expensive run rather than after it.
            if molecule.cell().is_some() {
                return Err(crate::GxtbError::InvalidInput(
                    "--alpb is molecular-only: the Born radii and the solvent-accessible \
                     surface are cluster constructions, so a periodic cell would get a \
                     plausible but meaningless solvation free energy"
                        .to_string(),
                ));
            }
            println!(
                "alpb: {} (eps = {:.4}) — [EXPERIMENTAL with g-xTB] the functional form is \
                 Ehlert et al. JCTC 2021, 17, 4250, but these parameters were fitted for GFN2 \
                 Mulliken charges; read absolute solvation free energies as indicative",
                request.label, request.model.dielectric_constant
            );
            options.solvation = Some(request);
        }
        if let Some(kt) = electronic_kt.or_else(|| floquet_options.as_ref().map(|_| 0.0)) {
            options.scf.electronic_kt = Some(kt);
            println!(
                "etemp: {:.1} K (kt = {kt:.6e} Eh) — reported total is the internal energy E; \
                 the variational quantity at finite temperature is the Mermin free energy \
                 A = E - T*S_el, printed below it",
                kt / crate::KT_PER_KELVIN
            );
        }
        if let Some(primitive) = periodic_gks_input {
            const GKS_CONTROLS: &[&str] = &[
                "--gks",
                "--gks-gradient",
                "--gks-hessian",
                "--gks-spin",
                "--gks-spin-weights",
                "--gks-stress",
                "--gks-follow-instabilities",
                "--gks-orbital-magnetization",
                "--gks-orbital-mu",
                "--gks-soc",
                "--soc-zeta",
                "--soc-model",
                "--params",
                "--set-param",
                "--scale-term",
                "--charge",
                "--multiplicity",
                "--uhf",
                "--bohr",
                "--angstrom",
                "--kpoints",
                "--pbc",
                "--etemp",
                "--scf-max-cycles",
                "--scf-energy-tol",
                "--scf-density-tol",
                "--scf-residual-tol",
                "--scf-verbose",
                "--mixer",
                "--unrestricted",
            ];
            if let Some(flag) = given.iter().find(|flag| !GKS_CONTROLS.contains(&flag.as_str())) {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "periodic GKS cannot combine with {flag}: that option does not consume the periodic spinor state"
                )));
            }
            gks.report_periodic(&calculator, &primitive, options, soc_zeta_model.as_ref())?;
            crate::profiler::print_profile_report();
            return Ok(());
        }
        // The k-point SCF below runs restricted or unrestricted, and nothing
        // there reads the restricted open-shell torus: its report is a run of its own.
        if let Some(primitive) = periodic_roks_input
            .as_ref()
            .filter(|_| kpoint_grid.is_some_and(|grid| grid != [1, 1, 1]))
        {
            const ROKS_CONTROLS: &[&str] = &[
                "--roks",
                "--roks-hessian",
                "--roks-stress",
                "--params",
                "--set-param",
                "--scale-term",
                "--charge",
                "--multiplicity",
                "--uhf",
                "--bohr",
                "--angstrom",
                "--kpoints",
                "--pbc",
                "--etemp",
                "--scf-max-cycles",
                "--scf-energy-tol",
                "--scf-density-tol",
                "--scf-residual-tol",
                "--scf-verbose",
                "--mixer",
                "--unrestricted",
            ];
            if let Some(flag) = given
                .iter()
                .find(|flag| !ROKS_CONTROLS.contains(&flag.as_str()))
            {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--roks on a k mesh cannot combine with {flag}: that option does not consume \
                     the restricted open-shell Bloch state"
                )));
            }
            roks.report(&calculator, &molecule, Some(primitive), &options, None)?;
            crate::profiler::print_profile_report();
            return Ok(());
        }
        if let Some(path) = &nn_model_path {
            // Refused here as well as inside the driver, so the user is told
            // before an expensive run rather than after it — and so the reason
            // names the specific combination rather than a generic failure.
            for (flag, engaged, reason) in [
                (
                    "--hessian-analytic",
                    run_hessian
                        && !hessian_numerical
                        && molecule.cell().is_some()
                        && (run_ir || run_raman),
                    "with --ir or --raman under a cell: these intensities are molecular \
                     (--crystal-ir is the infrared response of a cell)",
                ),
                (
                    "--dc",
                    run_dc,
                    "the interaction between per-atom shifts and subsystem partitioning is not \
                     validated",
                ),
                (
                    "--magnetizability-gradient",
                    run_magnetizability_gradient,
                    "the shifts of the network change with the geometry, and this derivative \
                     holds them fixed",
                ),
                (
                    "--mrsf-state / --mrsf-hessian",
                    mrsf_state.is_some() || mrsf_hessian.is_some(),
                    "the shifts of the network change with the geometry, and the MRSF \
                     derivatives at fixed shifts would leave that part out",
                ),
                (
                    "--molden",
                    molden_save.is_some(),
                    "the exported basis rebuild does not thread the NN parameter shifts \
                     yet, so the written wavefunction would refer to a different basis \
                     than the SCF used",
                ),
                (
                    "--td-state",
                    td_gradient_state.is_some(),
                    "the excited-state total gradient does not carry the \
                     (dE/dDp)(dDp/dR) chain, so its ground-state part would disagree \
                     with the consistent forces the same run reports",
                ),
                (
                    "--td-hessian",
                    td_hessian_state.is_some(),
                    "the excited-state Hessian is not the ground-state Hessian the \
                     same run reports, and its excited-state frequencies need the \
                     excited-state PES, not the ground-state one",
                ),
            ] {
                if engaged {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--nn cannot be combined with {flag}: {reason}"
                    )));
                }
            }
            let model = crate::nn::load_model(path)?;
            let prepared = crate::nn::prepare_forward(&model, &molecule)?;
            let shifts = prepared.shifts().clone();
            // Shifts that follow the structure: a route that moves the atoms or
            // the cell predicts again at every one of them, a derivative
            // carries the network's own, and one that does not carry it is
            // refused.
            options.nn_shifts = Some(std::sync::Arc::new(
                crate::nn::NnParameterShifts::following(
                    std::sync::Arc::new(model.clone()),
                    &molecule,
                )?,
            ));
            nn_prepared = Some(prepared);
            nn_model_loaded = Some(model);
            let model = nn_model_loaded.as_ref().expect("just stored");
            println!(
                "nn: {} — [EXPERIMENTAL] MACE, {} layers, lmax {}, correlation {}, {} channels, \
                 cutoff {:.2} A; max |raw shift| {:.3e}",
                path.display(),
                model.architecture.layers,
                model.architecture.lmax,
                model.architecture.correlation,
                model.architecture.channels,
                model.architecture.cutoff / crate::nn::model::ANGSTROM_TO_BOHR,
                shifts.max_abs()
            );
            let elements: Vec<u8> = molecule.atoms().iter().map(|a| a.atomic_number).collect();
            if let Some(warning) = crate::nn::coverage_warning(model, &elements) {
                println!("nn: warning — {warning}");
            }
            let environment = ["--alpb", "--cpcmx", "--efield"]
                .iter()
                .any(|flag| given.iter().any(|seen| seen == flag));
            for line in crate::nn::unverified::warnings_of_flags(&given, environment) {
                println!("{line}");
            }
            if model.has_global_heads() {
                if model.global_heads_active(&molecule) {
                    println!(
                        "nn: global heads active (h0_kshell, tb3_kshell from Q, M and the \
                         pooled features; not size-consistent by construction)"
                    );
                } else {
                    println!(
                        "nn: global heads INACTIVE for this structure ({}): h0_kshell and \
                         tb3_kshell stay at baseline g-xTB",
                        if molecule.cell().is_some() {
                            "periodic cell: a unit-cell sum is not supercell-invariant"
                        } else {
                            "an element outside the checkpoint's coverage"
                        }
                    );
                }
            }
            if model.has_density_head() {
                println!(
                    "nn: density head active: a correction of at most {:.0} kcal/mol per atom \
                     that reads the atomic charges and spin moments of the SCF",
                    crate::nn::density::DENSITY_BOUND * 627.50947428
                );
            }
            println!(
                "nn: forces are CONSISTENT with the NN energy — the (dE/dDp)(dDp/dR) chain \
                 is assembled from the parameter slopes of the same converged state and the \
                 network's position VJP (no extra SCF)."
            );
        }
        // DIVIDE-AND-CONQUER x everything else, validated HERE — ahead of every
        // other cross-flag family, so a `--dc` request is answered about --dc
        // rather than about the partner's own missing configuration. (Measured
        // before this block existed: `--dc --exafs` refused with "add
        // --exafs-absorber", which sends a user to supply four more flags and
        // only then learn that DC has no EXAFS route at all.)
        //
        // `--dc` is a SOLVER, not a property: it replaces the one global
        // eigenproblem with per-subsystem ones sharing a chemical potential,
        // and `report_dc` below returns instead of falling through to the
        // standard report. Everything downstream of that return was therefore
        // SILENTLY DROPPED, and everything upstream of it ran with no DC solver
        // installed. Both halves measured on h2.xyz before this block:
        //
        //   --dc --gamma    exit 0 in 0.036 s, no gamma printed at all
        //   --dc --ir       an ordinary full-system analytic-Hessian IR table
        //                   printed ABOVE the DC report, under a DC banner
        //   --dc --opt      105 L-BFGS steps on the ordinary gradient, an
        //                   h2.opt.xyz written from it, DC evaluated afterwards
        //   --dc --stress   1.09 s vs 0.53 s for --dc alone: the stress was
        //                   computed in full and then thrown away unprinted
        //
        // A silently dropped request is the one outcome that must not remain,
        // so each row below is a typed refusal naming the reason. `--stress` is
        // the one partner that is SUPPORTED rather than refused: `dc_stress_report`
        // is a gated library entry point (tests/dc_periodic.rs, single-subsystem
        // identity at 7.5e-14) that the Python surface already exposes, and it is
        // wired to `--dc --stress` at the `run_dc` site below.
        if run_dc {
            if run_stress && molecule.cell().is_none() {
                // Kept ahead of the DC wiring so the message is the one every
                // other route gives for a molecular --stress, rather than
                // `periodic_dc_report`'s "needs a CELL" further in.
                return Err(crate::GxtbError::InvalidInput(
                    "--stress requires a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line)"
                        .to_string(),
                ));
            }
            // No full-system molecular orbitals exist under DC. The only
            // spectrum the solver can report is `dc::scf::DcStep::pooled_orbital_energies`
            // — every subsystem's eigenvalues pooled and sorted, which has MORE
            // entries than the molecule has orbitals, includes buffer levels the
            // central-region weights largely discard, and has no meaningful
            // aufbau reading. There are no full-system MO COEFFICIENTS at all:
            // forming them is the cubic step DC exists to remove.
            for (flag, requested) in [
                ("--orbitals", print_orbitals),
                ("--orbitals-save", orbitals_save.is_some()),
                ("--molden", molden_save.is_some()),
                ("--response-save", response_save.is_some()),
                ("--polarizability", run_polarizability),
                ("--alpha-omega", alpha_omegas.is_some()),
                ("--lanczos-spectrum", lanczos.path.is_some()),
                ("--beta", run_beta),
                ("--gamma", run_gamma),
                ("--td", td_states.is_some()),
                ("--td-state", td_gradient_state.is_some()),
                ("--td-hessian", td_hessian_state.is_some()),
                ("--td-spectrum", td_spectrum.is_some()),
                ("--opt-excited", opt_excited.is_some()),
                ("--fc-spectrum", fc_spectrum.is_some()),
                ("--vibronic-absorption", absorption.path.is_some()),
                ("--hall-conductivity", hall.geometry.is_some()),
                ("--magnetizability", run_magnetizability),
                ("--magnetizability-gradient", run_magnetizability_gradient),
                ("--hypermagnetizability", run_hypermagnetizability),
                ("--vcd", run_vcd),
                ("--mcd", run_mcd),
                ("--td-ecd-giao", run_td_ecd_giao),
                ("--hyperfine", run_hyperfine),
                ("--nmr-shielding", run_nmr_shielding),
                ("--j-couplings", run_j_couplings),
                ("--spin-susceptibility", run_spin_susceptibility),
                ("--spin-couplings", run_spin_couplings),
                ("--magnon", run_magnon),
                ("--stab", run_stability),
                ("--bands", band_path_spec.is_some()),
                ("--dos", run_dos),
            ] {
                if requested {
                    return Err(crate::GxtbError::NotImplemented {
                        feature: format!(
                            "--dc with {flag}: DC-g-xTB never forms the full-system molecular \
                             orbitals {flag} is a property of. The subsystem eigenproblems \
                             share one chemical potential but their eigenvalues pool into a \
                             DENSITY OF STATES (more entries than the molecule has orbitals, \
                             buffer levels included, no aufbau reading meaningful), and the \
                             full-system MO coefficients an occ-virt response propagator, a \
                             Davidson subspace, an MO table or a Molden basis dump would need \
                             are exactly the cubic step DC exists to remove. Drop --dc for \
                             this property, or read the DC energy and density from --dc \
                             alone. The DC x response-surface combination"
                        ),
                        stage: "divide-and-conquer response combinations (DC-g-xTB x the response / orbital surfaces: a \
                                subsystem-local response is its own method, not a wiring gap)"
                            .to_string(),
                    });
                }
            }
            // The derivative and re-entrant routes. `report_dc` already states
            // that the DC gradient is the ORDINARY assembly evaluated at the DC
            // density and energy-weighted density, and that the Yang-Lee energy
            // is not variational, so that gradient carries a residual no
            // implementation care removes and nothing gates. Differentiating it
            // again is not a wiring gap. Worse in practice, every driver below
            // re-enters the calculator on trial geometries, displacements or
            // strains through `options`, which carries NO DC solver — which is
            // how `--dc --opt` and `--dc --ir` measured above.
            for (flag, requested) in [
                ("--opt", run_opt),
                ("--cell-opt", run_cell_opt),
                ("--hessian", run_hessian),
                ("--ir", run_ir),
                ("--raman", run_raman),
                ("--anharm", run_anharmonic),
                ("--anharm-intensities", anharm_intensities),
            ("--floquet", floquet_options.is_some()),
            ("--ionic-virtuals", ionic_virtuals.enabled()),
            ("--nexafs", run_nexafs),
                ("--exafs", run_exafs),
                ("--elastic", run_elastic),
                ("--elastic-moduli", run_elastic_moduli),
                ("--eos", run_eos),
                ("--toec", run_toec),
                ("--foec", run_foec),
                ("--cubic-fc", cubic_fc.is_some()),
                ("--quartic-fc", quartic_fc.is_some()),
                ("--cubic-along", cubic_along.is_some()),
                ("--quartic-along", quartic_along.is_some()),
                ("--cubic-block", cubic_block_atoms.is_some()),
                ("--quartic-block", quartic_block_atoms.is_some()),
                ("--cubic-tensor", run_cubic_tensor),
                ("--quartic-tensor", run_quartic_tensor),
                ("--quartic-cartesian", quartic_cartesian.is_some()),
                ("--phonons", run_phonons.is_some()),
                ("--gruneisen", run_gruneisen.is_some()),
                ("--phonon-thermo", phonon_thermo.is_some()),
                ("--static-dielectric", static_dielectric.is_some()),
                ("--dielectric-tensor", dielectric_tensor.is_some()),
                ("--quantum-metric", quantum_metric.is_some()),
                ("--born-charges", born_charges.is_some()),
                ("--berry-polarization", berry_polarization.is_some()),
                ("--piezo", piezo.is_some()),
            ] {
                if requested {
                    return Err(crate::GxtbError::NotImplemented {
                        feature: format!(
                            "--dc with {flag}: {flag} re-enters the calculator on displaced, \
                             strained or trial geometries through options that carry NO DC \
                             solver, so what it reported under a DC banner was the ORDINARY \
                             full-system number (measured: --dc --ir printed a full-system \
                             analytic-Hessian IR table, and --dc --opt took 105 L-BFGS steps \
                             on the ordinary gradient). Installing the solver on those legs \
                             would not be enough either: the DC gradient is the ordinary \
                             assembly evaluated at the DC density and energy-weighted density, \
                             and because the Yang-Lee DC energy is NOT variational it carries \
                             a residual that nothing removes and no gate bounds — so a second \
                             derivative of it has no accuracy statement to make. --dc --stress \
                             is the one combination that IS supported, through the gated \
                             dc_stress_report path. The DC x derivative-surface combination"
                        ),
                        stage: "divide-and-conquer response combinations (DC-g-xTB x the derivative surfaces: the Yang-Lee \
                                residual on the DC gradient is ungated, so the higher \
                                derivatives above it are a method question before a wiring one)"
                            .to_string(),
                    });
                }
            }
            if multipole_rank_explicit {
                return Err(crate::GxtbError::InvalidInput(
                    "--multipole-rank formats the standard energy report's molecular \
                     multipole lines, and --dc prints the DC report INSTEAD of that report \
                     — so nothing would consume it. Drop --dc to get the multipoles, or \
                     drop --multipole-rank"
                        .to_string(),
                ));
            }
            // The catch-all, for the same reason `--static-state` has one: the
            // two tables above are the flags worth giving a physical reason to,
            // not an exhaustive list, and exhaustiveness is what stops a
            // request going quiet. Everything named here reaches the DC solve —
            // the parameter store and geometry group, the SCC controls that
            // `dc_report` is handed through `options`, the DC knobs themselves,
            // `--stress` (wired to `dc_stress_report` below), and the four
            // flags that carry BETTER refusals of their own further in
            // (`--nn`, `--kpoints`, `--bfield*` and `--xanes`, each of which
            // names something more specific than "--dc does not do this").
            const DC_HONOURS: &[&str] = &[
                "--dc",
                "--unrestricted",
                "--dc-cent",
                "--dc-buf",
                "--dc-smooth",
                "--dc-preset",
                "--params",
                "--set-param",
                "--scale-term",
                "--bohr",
                "--angstrom",
                "--charge",
                "--multiplicity",
                "--uhf",
                "--pbc",
                "--efield",
                "--scf-verbose",
                "--scf-max-cycles",
                "--scf-energy-tol",
                "--scf-density-tol",
                "--scf-residual-tol",
                "--mixer",
                "--etemp",
                "--alpb",
                "--alpb-params",
                "--cpcmx",
                "--cpcmx-mode",
                "--stress",
                "--nn",
                "--kpoints",
                "--bfield",
                "--bfield-full-phase",
                "--bfield-no-tmag",
                "--xanes",
            ];
            if let Some(flag) = given
                .iter()
                .find(|flag| !DC_HONOURS.contains(&flag.as_str()))
            {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--dc cannot be combined with {flag}: --dc prints the DC report INSTEAD \
                     of the standard energy report and returns there, so {flag} — whether it \
                     names a driver, an export path or a knob on one — has no consumer on \
                     this path and would be silently ignored. --dc honours the parameter and \
                     geometry flags, the SCC controls (--scf-*, --mixer, --etemp), the \
                     solvation flags, its own --dc-* knobs and --stress; everything else is \
                     refused by name"
                )));
            }
        }
        // The vibronic / excited-state-optimization family, validated HERE —
        // BEFORE the ground-state optimizer and the excited driver below,
        // which is where the flags are consumed. (Checked further down, with
        // the other cross-flag rules, the excited optimization would have
        // RUN before its own "you forgot --td" refusal fired: the CLI smoke
        // test found exactly that, 214 optimizer steps followed by an error.)
        if molecule.cell().is_some() {
            for (flag, requested) in [
                ("--anharm-intensities", anharm_intensities),
                ("--fc-spectrum", fc_spectrum.is_some()),
                ("--vibronic-absorption", absorption.path.is_some()),
            ] {
                if requested {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "{flag} is molecular-only: the anharmonic intensities differentiate \
                         the molecular property surfaces, and the vibronic band is built from \
                         the normal modes of an isolated molecule"
                    )));
                }
            }
        }
        if absorption.path.is_some() && opt_excited.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--vibronic-absorption requires --opt-excited K".into(),
            ));
        }
        if absorption.needs_computed_origin() && !run_opt {
            return Err(crate::GxtbError::InvalidInput(
                "--vibronic-absorption needs --opt or a supplied --vibronic-origin CM".into(),
            ));
        }
        if fc_spectrum.is_some() && opt_excited.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--fc-spectrum needs the excited state whose band it is: add --opt-excited K \
                 (the Duschinsky transform is between the OPTIMIZED ground and excited \
                 geometries, so both minima have to be located first)"
                    .to_string(),
            ));
        }
        for (flag, value) in [
            ("--fc-max-quanta", fc_max_quanta),
            ("--fc-max-total", fc_max_total),
        ] {
            if value == 0 {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} must be positive: a zero truncation would report the 0-0 line as \
                     the whole band"
                )));
            }
        }
        if !(fc_broadening_cm > 0.0) || !fc_broadening_cm.is_finite() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--fc-broadening must be positive and finite, got {fc_broadening_cm}"
            )));
        }
        if (fc_spectrum.is_some() || opt_excited.is_some()) && td_states.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--opt-excited / --fc-spectrum need a TD spectrum to select a root from: add \
                 --td N with N greater than the requested root, so a crossing with a higher \
                 state is visible to the tracker"
                    .to_string(),
            ));
        }
        // The first hyperpolarizability at FINITE frequency, validated HERE for
        // the same reason the --gamma block below is: a named process costs
        // six or nine response solves plus a Davidson root, so an incomplete
        // or contradictory request must cost NOTHING.
        for (flag, requested) in [
            ("--beta-process", beta_process.is_some()),
            ("--beta-omega", beta_omegas.is_some()),
            ("--beta-damping", beta_damping.is_some()),
        ] {
            if requested && !run_beta {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} configures the first hyperpolarizability but --beta was not \
                     requested, so nothing would consume it"
                )));
            }
        }
        // `None` is the static tensor, which `--beta` prints through the static
        // route (open shells, --nn, solvation and a finite field included);
        // `Some` is a finite-frequency process, reported after the SCF from
        // the converged state.
        let beta_request = if run_beta {
            prepare_beta(
                beta_process.as_deref(),
                beta_omegas.as_deref(),
                beta_damping,
                time_odd_exchange,
            )?
        } else {
            None
        };
        // The second hyperpolarizability, validated HERE - ahead of the
        // geometry optimizer and every driver. `--gamma` costs nine response
        // solves at the static arguments and fifteen plus a Davidson root at
        // a finite frequency, so an incomplete or contradictory request must
        // cost NOTHING: the same rule the EXAFS block below keeps.
        for (flag, requested) in [
            ("--gamma-process", gamma_process.is_some()),
            ("--gamma-omega", gamma_omega.is_some()),
            ("--gamma-damping", gamma_damping.is_some()),
        ] {
            if requested && !run_gamma {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} configures the second hyperpolarizability but --gamma was not \
                     requested, so nothing would consume it"
                )));
            }
        }
        let gamma_request = if run_gamma {
            Some(prepare_gamma(
                gamma_process.as_deref(),
                gamma_omega,
                gamma_damping,
                time_odd_exchange,
            )?)
        } else {
            None
        };
        // X-ray absorption fine structure, validated HERE — ahead of the
        // geometry optimizer, the property drivers and the analytic Hessian
        // the Debye-Waller route needs. This family has the most
        // interdependent flags on the command line (an absorber, two
        // physical inputs with no defensible default, a scattering table
        // with a provenance line, a k window that has to be wider than its
        // own taper), which is exactly the shape of the batch-2 bug where a
        // refusal fired after 214 optimizer steps.
        if run_xanes {
            // Not a curve under a flag: the typed refusal, naming the basis
            // that does not exist.
            return Err(crate::xafs::xanes_refusal());
        }
        for (flag, requested) in [
            ("--exafs-absorber", exafs_absorber.is_some()),
            ("--exafs-s02", exafs_s02.is_some()),
            ("--exafs-mfp", exafs_mfp.is_some()),
            ("--exafs-scattering", exafs_scattering.is_some()),
            ("--exafs-save", exafs_save.is_some()),
            ("--exafs-sigma2", exafs_sigma2.is_some()),
            ("--exafs-qgrid", exafs_qgrid.is_some()),
        ] {
            if requested && !run_exafs {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "{flag} configures the EXAFS spectrum but --exafs was not requested, so \
                     nothing would consume it"
                )));
            }
        }
        let exafs_request = if run_exafs {
            let (exafs_options, exafs_tables) = prepare_exafs(
                &molecule,
                exafs_absorber,
                exafs_s02,
                exafs_mfp,
                exafs_scattering.as_deref(),
                exafs_rpath,
                exafs_krange,
                exafs_kweight,
                exafs_window,
                exafs_temperature,
                exafs_sigma2.clone(),
                exafs_qgrid,
            )?;
            let save = exafs_save
                .clone()
                .unwrap_or_else(|| xyz.with_extension("exafs.dat"));
            Some((exafs_options, exafs_tables, exafs_qgrid, save))
        } else {
            None
        };
        // `--stab-follow`: the descent runs FIRST, so that every property
        // below — the optimizer included — is computed on the stabilized
        // reference: its densities become the SCF warm start, which every
        // later SCF inherits through `options`. Only the INTERNAL channels are
        // followed (RHF -> RHF, UHF -> UHF: the stability of the CP equations
        // of the class that was requested); an external instability such as
        // RHF -> UHF is reported and the class is never switched. Before
        // the stabilized state was discarded and the properties came
        // from the pre-descent reference.
        let mut stabilization: Option<(crate::response::stability::StabilizeReport, f64)> = None;
        if run_stability_follow {
            let mut stabilize_options = crate::response::stability::StabilizeOptions::default();
            if let Some(n) = stability_max_descents {
                stabilize_options.max_descents = n;
            }
            stabilize_options.follow_external = stability_follow_external;
            let (report, stabilized) = crate::response::stability::stabilize(
                &calculator,
                &molecule,
                &options,
                &stabilize_options,
            )?;
            for line in &report.warnings {
                println!("{line}");
            }
            let energy = crate::response::stability::reference_electronic_energy(&stabilized)?;
            if let Some(follow) = crate::response::stability::options_for_stabilized_reference(
                &molecule,
                &options,
                &report,
                &stabilized,
            )? {
                options = follow;
                println!(
                    "stability: {} descent(s) taken before any property, inside the {} \
                     reference; E_el {:.10} Eh -> {energy:.10} Eh. Every property below is \
                     computed on the stabilized reference",
                    report.descents.len(),
                    options.reference_class_for(&molecule).label(),
                    report
                        .descents
                        .first()
                        .map_or(f64::NAN, |step| step.energy_before),
                );
            }
            stabilization = Some((report, energy));
        }
        let mut ground_optimization_converged = true;
        if run_opt {
            if opt_traj.is_none() {
                opt_traj = Some(xyz.with_extension("traj.xyz"));
            }
            // Built-in L-BFGS geometry optimization on the analytic gradient
            // (the minimal path when ASE is not available on the Python side).
            let opt_options = crate::LbfgsOptions {
                max_iterations: opt_max_iterations.unwrap_or(240),
                initial_step: 1.0,
                max_step_norm: Some(1.0),
                max_line_search: 32,
                ..crate::LbfgsOptions::default()
            };
            let mut optimize_scf = options.clone();
            optimize_scf.include_derivative_buffers = true;
            if nn_model_loaded.is_some() {
                // The installed shifts belong to the INPUT geometry; the
                // consistent path below re-predicts them per trial geometry,
                // so a stale table here would be silently wrong.
                optimize_scf.nn_shifts = None;
            }
            let mut trajectory = opt_traj
                .as_ref()
                .map(TrajectoryWriter::create)
                .transpose()?;
            let periodic_scf = std::cell::RefCell::new(
                crate::calculator::periodic_optimizer::PeriodicScfEvaluator::new(
                    &calculator,
                    &optimize_scf,
                ),
            );
            let evaluator = |trial: &Molecule| match nn_model_loaded.as_ref() {
                // Under a model, each trial geometry gets freshly predicted
                // shifts AND the (dE/dDp)(dDp/dR) force chain — optimizing
                // on fixed-shift forces would descend a surface that is not
                // the reported energy. Cost: 2 x shift slots extra SCF
                // solves per optimization step.
                Some(model) if roks.enabled => {
                    let (_, gradient, _, _) = crate::nn::consistent_roks_calculate(
                        &calculator,
                        model,
                        trial,
                        optimize_scf.clone(),
                        1.0e-9,
                    )?;
                    Ok((gradient.energy_total, gradient.gradient))
                }
                Some(model) => {
                    let (result, _state, _shifts, _largest) = crate::nn::consistent_calculate(
                        &calculator,
                        model,
                        trial,
                        optimize_scf.clone(),
                    )?;
                    Ok((result.energy.free_energy(), result.gradient.clone()))
                }
                // RO-g-xTB: the ROKS energy and its analytic gradient
                // (MRSF the ROKS gradient), so the optimizer descends the surface
                // `--roks` reports.
                None if gks.order.is_some() => {
                    gks.surface(&calculator, trial, &optimize_scf, soc_zeta_model.as_ref())
                }
                None if roks.enabled => {
                    let (_, gradient) = crate::integrals::restricted_open_shell_gradient(
                        &calculator,
                        trial,
                        &optimize_scf,
                        1.0e-9,
                        crate::integrals::RoksDriver::Both,
                    )?;
                    Ok((gradient.energy_total, gradient.gradient))
                }
                None => {
                    if trial.cell().is_some() {
                        let (energy, gradient, _) =
                            periodic_scf.borrow_mut().evaluate(trial, false)?;
                        return Ok((energy, gradient));
                    }
                    let result =
                        calculator.calculate_with_generated_scf(trial, optimize_scf.clone())?;
                    Ok((result.energy.free_energy(), result.gradient.clone()))
                }
            };
            let observer =
                |iteration: &crate::LbfgsIteration, trial: &Molecule, gradient: &[[f64; 3]]| {
                    periodic_scf.borrow_mut().accept_latest();
                    if let Some(writer) = &mut trajectory {
                        writer.write_frame(iteration, trial, gradient)?;
                    }
                    Ok(())
                };
            let optimized = if molecule.cell().is_some() {
                let periodic_options = crate::PeriodicOptimizationOptions {
                    lbfgs: opt_options,
                    max_force: cell_opt_max_force,
                    electronic_kt: options.resolved_electronic_kt(),
                    ..crate::PeriodicOptimizationOptions::default()
                };
                let result = crate::optimize_periodic_fixed_cell_with_observer(
                    &molecule,
                    &periodic_options,
                    evaluator,
                    observer,
                )?;
                crate::GeometryOptimizationResult {
                    molecule: result.molecule,
                    energy: result.energy,
                    gradient: result.gradient,
                    iterations: result.iterations,
                    converged: result.converged,
                    history: result.history,
                }
            } else {
                crate::optimize_molecule_with_observer(
                    &molecule,
                    &opt_options,
                    evaluator,
                    observer,
                )?
            };
            if let Some(writer) = &mut trajectory {
                writer.flush()?;
            }
            println!(
                "optimization: converged={} iterations={} energy={:.12}",
                optimized.converged, optimized.iterations, optimized.energy
            );
            ground_optimization_converged = optimized.converged;
            println!(
                "optimization termination: {}; max_force={:.6e} Eh/bohr",
                optimization_termination(
                    optimized.converged,
                    optimized.iterations,
                    opt_max_iterations.unwrap_or(240),
                    &optimized.history
                ),
                crate::max_gradient_norm(&optimized.gradient)
            );
            let opt_path = opt_output
                .clone()
                .unwrap_or_else(|| xyz.with_extension("opt.xyz"));
            write_optimized_xyz(
                &opt_path,
                &optimized.molecule,
                optimized.energy,
                optimized.converged,
                optimized.iterations,
                &optimized.gradient,
            )?;
            println!("optimized geometry written to {}", opt_path.display());
            if let Some(path) = &opt_traj {
                println!("optimization trajectory written to {}", path.display());
            }
            molecule = optimized.molecule;
            // The shifts installed in `options` belong to the INPUT geometry;
            // everything downstream that clones `options` for its own SCF
            // (--response-save, --beta, --td) would silently run the OPTIMIZED
            // geometry with the stale table. Re-predict on the final geometry.
            if let Some(model) = &nn_model_loaded {
                let prepared = crate::nn::prepare_forward(model, &molecule)?;
                options.nn_shifts = Some(prepared.shifts().clone());
                nn_prepared = Some(prepared);
            }
        }
        // EXCITED-STATE optimization, and the vibronic band that needs both
        // minima. Placed right after the ground-state optimizer so that
        // `--opt --opt-excited K` starts the excited search from the ground
        // minimum, which is what an adiabatic energy is defined against.
        let mut excited_optimum: Option<(
            crate::response::excited_optimize::ExcitedStateOptimizationResult,
            usize,
        )> = None;
        if let Some(root_1based) = opt_excited {
            let ground_minimum = if run_opt && ground_optimization_converged {
                let (result, state) =
                    calculator.calculate_with_generated_state(&molecule, options.clone())?;
                if !state.scc_converged || !state.scf.converged {
                    ground_optimization_converged = false;
                    println!("  WARNING [vibronic] the SCF at the optimized ground geometry did not converge");
                    None
                } else {
                    Some(result.energy.free_energy())
                }
            } else {
                None
            };
            if absorption.needs_computed_origin() && ground_minimum.is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--vibronic-absorption needs converged ground-state optimization and SCF, or a supplied --vibronic-origin CM".into(),
                ));
            }
            let td = crate::TdOptions {
                n_states: td_states.unwrap_or(1),
                method: if td_full_rpa {
                    crate::TdMethod::Rpa
                } else {
                    crate::TdMethod::Tda
                },
                spin: if td_triplets {
                    crate::TdSpin::Triplet
                } else {
                    crate::TdSpin::Singlet
                },
                tolerance: td_tolerance.unwrap_or(crate::TdOptions::default().tolerance),
                include_antisym_exchange: time_odd_exchange,
                ..crate::TdOptions::default()
            };
            let excited_options =
                crate::response::excited_optimize::ExcitedStateOptimizationOptions {
                    state_index: root_1based - 1,
                    td,
                    lbfgs: crate::LbfgsOptions {
                        max_iterations: 240,
                        initial_step: 0.05,
                        max_line_search: 32,
                        ..crate::LbfgsOptions::default()
                    },
                    ground_state_minimum: ground_minimum,
                    ..crate::response::excited_optimize::ExcitedStateOptimizationOptions::default()
                };
            let mut trajectory = opt_traj
                .as_ref()
                .map(|path| TrajectoryWriter::create(path.with_extension("excited.xyz")))
                .transpose()?;
            let result = crate::response::excited_optimize::optimize_excited_state_with_observer(
                &calculator,
                &molecule,
                &options,
                &excited_options,
                |iteration, trial, gradient| {
                    if let Some(writer) = &mut trajectory {
                        writer.write_frame(iteration, trial, gradient)?;
                    }
                    Ok(())
                },
            )?;
            if let Some(writer) = &mut trajectory {
                writer.flush()?;
            }
            for line in &result.messages {
                println!("{line}");
            }
            println!(
                "  mode  step  E(excited)/Eh        omega/Eh     |g|rms       root  \
                 overlap(prev/init)"
            );
            for step in &result.history {
                println!(
                    "  opt   {:>4}  {:>18.10}  {:>10.6}  {:>10.3e}  {:>4}  {:.4}/{:.4}{}",
                    step.iteration.iteration,
                    step.iteration.energy,
                    step.excitation_energy,
                    step.iteration.gradient_rms,
                    step.followed_root,
                    step.overlap_previous,
                    step.overlap_initial,
                    if step.crossed { "  CROSSED" } else { "" }
                );
            }
            let path = opt_output
                .clone()
                .map(|p| p.with_extension("excited.xyz"))
                .unwrap_or_else(|| xyz.with_extension("opt-excited.xyz"));
            write_optimized_xyz(
                &path,
                &result.molecule,
                result.total_energy,
                result.converged,
                result.iterations,
                &result.gradient,
            )?;
            println!("optimized EXCITED geometry written to {}", path.display());
            excited_optimum = Some((result, root_1based - 1));
        }
        if fc_spectrum.is_some() || absorption.path.is_some() {
            // A typed refusal, not an `expect`: the guard above already
            // covers this, and a panic is not an outcome a caller can
            // handle — the smoke test caught the panic before the guard was
            // moved, which is exactly why it is not an assertion now.
            let (excited, ground_root) = excited_optimum.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput(
                    "--fc-spectrum needs the excited state whose band it is: add \
                     --opt-excited K"
                        .to_string(),
                )
            })?;
            let td = crate::TdOptions {
                n_states: td_states.unwrap_or(1),
                method: if td_full_rpa {
                    crate::TdMethod::Rpa
                } else {
                    crate::TdMethod::Tda
                },
                spin: if td_triplets {
                    crate::TdSpin::Triplet
                } else {
                    crate::TdSpin::Singlet
                },
                tolerance: td_tolerance.unwrap_or(crate::TdOptions::default().tolerance),
                include_antisym_exchange: time_odd_exchange,
                ..crate::TdOptions::default()
            };
            report_franck_condon(
                &calculator,
                &molecule,
                excited,
                &options,
                &td,
                *ground_root,
                ground_optimization_converged,
                fc_max_quanta,
                fc_max_total,
                fc_broadening_cm,
                fc_spectrum.as_deref(),
                &absorption,
            )?;
        }
        if anharm_intensities {
            report_anharmonic_intensities(
                &calculator,
                &molecule,
                &options,
                anharm_step,
                anharm_richardson,
                anharm_route,
                anharm_intensities_raman,
                anharm_intensities_mu3,
            )?;
        }
        if run_cell_opt {
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--cell-opt requires a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line)"
                        .to_string(),
                ));
            }
            // Joint atom/cell relaxation uses the periodic force/stress
            // evaluator and separate physical convergence thresholds.
            // design §11c: the variable-cell mode converges on the PHYSICAL
            // criteria (max force, max stress), not on the RMS of a DOF vector
            // that mixes positions with scaled strains.
            let opt_options = crate::PeriodicOptimizationOptions {
                lbfgs: crate::LbfgsOptions {
                    max_iterations: opt_max_iterations.unwrap_or(120),
                    initial_step: 1.0,
                    max_step_norm: Some(0.2),
                    max_line_search: 32,
                    ..crate::LbfgsOptions::default()
                },
                max_force: cell_opt_max_force,
                max_stress: cell_opt_max_stress,
                cell_factor: None,
                electronic_kt: options.resolved_electronic_kt(),
            };
            let mut optimize_scf = options.clone();
            // Predicted again at every trial cell.
            optimize_scf.nn_shifts = None;
            let periodic_scf = std::cell::RefCell::new(
                crate::calculator::periodic_optimizer::PeriodicScfEvaluator::new(
                    &calculator,
                    &optimize_scf,
                ),
            );
            let mut cell_trajectory = opt_traj
                .as_ref()
                .map(TrajectoryWriter::create)
                .transpose()?;
            let optimized = crate::optimizer::optimize_periodic_variable_cell_with_observer(
                &molecule,
                &opt_options,
                |trial| match nn_model_loaded.as_ref() {
                    Some(model) => {
                        let point = crate::nn::consistent_periodic_calculate(
                            &calculator,
                            model,
                            trial,
                            optimize_scf.clone(),
                        )?;
                        let stress = point.stress.ok_or_else(|| {
                            crate::GxtbError::InvalidInput("no NN-xTB stress".to_string())
                        })?;
                        Ok((
                            point.result.energy.free_energy(),
                            point.result.gradient,
                            stress,
                        ))
                    }
                    None => periodic_scf.borrow_mut().evaluate(trial, true),
                },
                |iteration, trial, gradient| {
                    periodic_scf.borrow_mut().accept_latest();
                    if let Some(writer) = &mut cell_trajectory {
                        writer.write_frame(iteration, trial, gradient)?;
                    }
                    Ok(())
                },
            )?;
            if let Some(writer) = &mut cell_trajectory {
                writer.flush()?;
            }
            println!(
                "cell optimization: converged={} iterations={} energy={:.12} \
                 max_force={:.6e} Eh/bohr (tol {:.1e}) max_stress={:.6e} Eh/bohr^3 (tol {:.1e})",
                optimized.converged,
                optimized.iterations,
                optimized.energy,
                optimized.max_force,
                opt_options.max_force,
                optimized.max_stress,
                opt_options.max_stress
            );
            let opt_path = opt_output
                .clone()
                .unwrap_or_else(|| xyz.with_extension("cellopt.xyz"));
            println!(
                "cell optimization termination: {}",
                optimization_termination(
                    optimized.converged,
                    optimized.iterations,
                    opt_options.lbfgs.max_iterations,
                    &optimized.history
                )
            );
            write_optimized_xyz(
                &opt_path,
                &optimized.molecule,
                optimized.energy,
                optimized.converged,
                optimized.iterations,
                &optimized.gradient,
            )?;
            println!(
                "optimized cell + geometry written to {}",
                opt_path.display()
            );
            molecule = optimized.molecule;
            // As after --opt: the installed shifts belong to the input cell.
            if let Some(model) = &nn_model_loaded {
                let prepared = crate::nn::prepare_forward(model, &molecule)?;
                options.nn_shifts = Some(prepared.shifts().clone());
                nn_prepared = Some(prepared);
            }
        }
        // Validated above, on the command line; the geometry checks run
        // again inside, on whatever geometry the relaxations left behind,
        // and still before the Hessian.
        if ionic_virtuals.enabled() {
            ionic_virtuals.report(&calculator, &molecule, &options)?;
        }
        if let Some(curie) = &molecular_curie {
            let zeta = soc_zeta_model.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput("molecular Faraday C requires a spin-orbit model".into())
            })?;
            let report = crate::magnetic::molecular_faraday_curie(
                &calculator, &molecule, &options, zeta, curie,
            )?;
            print!("{}", report.export_text());
        }
        if run_nexafs {
            let result =
                crate::nexafs::nexafs_spectrum(&calculator, &molecule, &options, &nexafs_options)?;
            let output = result.export_text();
            print!("{output}");
            if let Some(path) = &nexafs_save {
                std::fs::write(path, output)?;
            }
        }
        if let Some((exafs_options, exafs_tables, exafs_qgrid, exafs_path)) = &exafs_request {
            report_exafs(
                &calculator,
                &molecule,
                &options,
                exafs_options,
                exafs_tables,
                *exafs_qgrid,
                exafs_path,
            )?;
        }
        // `!run_dc`: under --dc the stress is the DC stress, taken at the DC
        // site below through `dc_stress_report` so that it shares the run's OWN
        // partition and resolved electronic temperature. Running the ordinary
        // path here as well used to cost a full second strain evaluation whose
        // result was then discarded unprinted by the `return` below (measured:
        // `--dc --stress` 1.09 s against 0.53 s for `--dc` alone).
        if run_stress && !run_dc {
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--stress requires a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line)"
                        .to_string(),
                ));
            }
            let mut stress_scf = options.clone();
            stress_scf.include_derivative_buffers = false;
            // Under a model the stress differentiates the NN energy, shifts
            // and all; otherwise the analytic stress (single SCF) for closed
            // shells and the FD fallback for open shells — see
            // `periodic_stress`.
            let consistent_point =
                options.include_derivative_buffers && molecule.spin_multiplicity() == 1;
            stress_output = Some(match nn_model_loaded.as_ref() {
                // The single point below needs the forces of the same
                // calculation, so it takes this one.
                Some(model) if consistent_point => {
                    stress_scf.nn_shifts = None;
                    let point = crate::nn::consistent_periodic_calculate(
                        &calculator,
                        model,
                        &molecule,
                        stress_scf,
                    )?;
                    let stress = point.stress.ok_or_else(|| {
                        crate::GxtbError::InvalidInput("no NN-xTB stress".to_string())
                    })?;
                    nn_stress_point = Some(point);
                    stress
                }
                Some(model) => crate::nn::consistent_periodic_stress(
                    &calculator,
                    model,
                    &molecule,
                    &stress_scf,
                    1.0e-4,
                )?,
                None => crate::periodic_stress(&calculator, &molecule, &stress_scf, 1.0e-4)?,
            });
        }
        // Cross-flag validation for the elastic / higher-order / cubic-FC
        // family, placed BEFORE the first consumer below — the band path's
        // rule, and the reason it matters here is measurable: `--foec
        // --toec-save X` used to run the full 244-evaluation FOEC tensor and
        // refuse afterwards, and `--cubic-fc` without a save path refused
        // only after its SCF. A refusal that costs an hour is a bug report,
        // not a guard.
        if !run_toec
            && !run_foec
            && (toec_step.is_some()
                || toec_save.is_some()
                || toec_route.is_some()
                || foec_route.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--toec-step/--toec-save configure --toec/--foec; add one of them".to_string(),
            ));
        }
        // The ANALYTIC route differences nothing, so a step it would ignore is
        // refused rather than silently dropped — the `--cubic-fc-step` rule.
        if toec_step.is_some()
            && (toec_route.as_deref() == Some("analytic")
                || foec_route.as_deref() == Some("analytic"))
        {
            return Err(crate::GxtbError::InvalidInput(
                "--toec-step is the strain amplitude of the stress-differences route; \
                 --toec-route/--foec-route analytic differentiates nothing"
                    .to_string(),
            ));
        }
        // The Christoffel configuration flags configure a driver that has to
        // be asked for; refusing costs nothing and a typo costs an SCF.
        if !run_christoffel
            && (christoffel_grid.is_some()
                || christoffel_fd
                || !christoffel_directions.is_empty()
                || christoffel_strain.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--christoffel-grid/--christoffel-fd/--christoffel-direction/\
                 --christoffel-strain configure --christoffel; add it"
                    .to_string(),
            ));
        }
        if crystal_ir.is_none()
            && (crystal_ir_epsilon.is_some()
                || crystal_ir_damping.is_some()
                || crystal_ir_save.is_some()
                || crystal_ir_points.is_some()
                || crystal_ir_stop.is_some()
                || crystal_ir_born.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--crystal-ir-epsilon/--crystal-ir-damping/--crystal-ir-save/\
                 --crystal-ir-points/--crystal-ir-stop/--crystal-ir-born configure \
                 --crystal-ir N1 N2 N3; add it"
                    .to_string(),
            ));
        }
        // eps_inf and gamma are INPUTS with no defensible default: eps_inf is a
        // first-principles quantity the caller must supply or compute
        // (--dielectric-tensor), and gamma stands for physics the harmonic
        // spectrum does not contain. Refused rather than guessed.
        if crystal_ir.is_some() && crystal_ir_epsilon.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--crystal-ir needs --crystal-ir-epsilon X: eps_infinity is an INPUT here \
                 (compute one with --dielectric-tensor), and a default would be a number \
                 nobody chose"
                    .to_string(),
            ));
        }
        if crystal_ir.is_some() && crystal_ir_damping.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--crystal-ir needs --crystal-ir-damping X (cm^-1): gamma stands for \
                 anharmonic decay, isotope and defect scattering and instrumental width, \
                 none of which a harmonic spectrum knows about. It is an INPUT and is never \
                 modelled, so there is no default"
                    .to_string(),
            ));
        }
        if elph.is_none()
            && (elph_q_mesh.is_some()
                || elph_smearing.is_some()
                || elph_phonon_smearing.is_some()
                || elph_mu_star.is_some()
                || elph_ladder.is_some()
                || elph_points.is_some()
                || elph_acoustic_cutoff.is_some()
                || elph_save.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--elph-q-mesh/--elph-smearing/--elph-phonon-smearing/--elph-mu-star/\
                 --elph-smearing-ladder/--elph-points/--elph-acoustic-cutoff/--elph-save \
                 configure --elph N1 N2 N3; add it"
                    .to_string(),
            ));
        }
        // sigma_F, sigma_ph and mu* are INPUTS with no defensible default.
        // The two smearings live on DIFFERENT energy scales (electronic and
        // phonon), so one value could never serve for both, and mu* is a
        // parameter of a fit formula that was never fitted here. Refused
        // rather than guessed.
        if elph.is_some() && elph_smearing.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--elph needs --elph-smearing X (Hartree): sigma_F is the ELECTRONIC width of \
                 the Fermi-surface double delta, which is where this calculation is usually \
                 wrong. It is an INPUT, and a default would be a number nobody chose"
                    .to_string(),
            ));
        }
        if elph.is_some() && elph_phonon_smearing.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--elph needs --elph-phonon-smearing X (Hartree): sigma_ph is the width of \
                 delta(w - w_qv) and lives on the PHONON scale, orders of magnitude below the \
                 electronic one. Reusing --elph-smearing for it would convolve the spectrum \
                 with a Gaussian far wider than itself, so the two are separate INPUTS"
                    .to_string(),
            ));
        }
        if elph.is_some() && elph_mu_star.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--elph needs --elph-mu-star X: mu* is an INPUT of the Allen-Dynes FIT FORMULA \
                 and is never modelled here. Pass the value you intend to quote beside the T_c"
                    .to_string(),
            ));
        }
        if electrostriction.is_none()
            && (electrostriction_route.is_some()
                || electrostriction_step.is_some()
                || electrostriction_columns.is_some()
                || electrostriction_rotation.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--electrostriction-route/--electrostriction-step/--electrostriction-columns/--electrostriction-rotation-probe configure --electrostriction N1 N2 N3; add it"
                    .to_string(),
            ));
        }
        if piezo_higher.is_none()
            && (piezo_higher_route.is_some()
                || piezo_higher_inner_step.is_some()
                || piezo_higher_outer_step.is_some()
                || piezo_higher_columns.is_some()
                || piezo_higher_directions.is_some()
                || piezo_higher_relax_ions)
        {
            return Err(crate::GxtbError::InvalidInput(
                "--piezo-higher-route/--piezo-higher-inner-step/--piezo-higher-outer-step/--piezo-higher-columns/--piezo-higher-directions/--piezo-higher-relax-ions configure --piezo-higher N1 N2 N3; add it"
                    .to_string(),
            ));
        }
        if qha.is_none()
            && (qha_scales.is_some() || qha_temperatures.is_some() || qha_form.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--qha-scales/--qha-temperatures/--qha-form configure --qha N1 N2 N3; add it"
                    .to_string(),
            ));
        }
        // RELAXED ION is OUT OF SCOPE at third and fourth order, on BOTH
        // routes: the analytic one would need the internal-strain relaxation
        // differentiated a third time, the stencil one a full relaxation at
        // every one of its 73 (244) probe points. Neither exists. A caller who
        // asked for `--elastic-relax-ions` and nothing else that owns it
        // plainly meant the higher-order tensors to be relaxed-ion, and today
        // they would silently get the clamped-ion one — so they are told by
        // name instead. With `--elastic` (or `--elastic-moduli`) present the
        // flag has an owner and nothing is refused: the combined run is
        // legitimate and the TOEC part is clamped-ion, as its report says.
        if elastic_relax_ions && (run_toec || run_foec) && !run_elastic && !run_elastic_moduli {
            return Err(crate::GxtbError::NotImplemented {
                feature: "a RELAXED-ION third- or fourth-order elastic tensor \
                          (--elastic-relax-ions with --toec/--foec and no --elastic): both \
                          higher-order routes are clamped-ion. The analytic route would have \
                          to differentiate the internal-strain relaxation a third time, and \
                          the stress-difference route would have to relax the positions at \
                          each of its 73 (244) strain probes. Drop --elastic-relax-ions for \
                          the clamped-ion tensor, or add --elastic if the flag was meant for \
                          the SECOND-order tensor"
                    .to_string(),
                stage: "relaxed-ion higher-order elastic constants (design §7: the relaxed-ion correction above second order)"
                    .to_string(),
            });
        }
        if !run_toec && toec_route.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--toec-route selects the third-order route; add --toec".to_string(),
            ));
        }
        if !run_foec && foec_route.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--foec-route selects the fourth-order route; add --foec".to_string(),
            ));
        }
        if !run_toec && toec_save.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--toec-save writes the third-order tensor; add --toec (--foec has \
                 --foec-save)"
                    .to_string(),
            ));
        }
        if !run_foec && foec_save.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--foec-save writes the fourth-order tensor; add --foec".to_string(),
            ));
        }
        if cubic_fc.is_none()
            && (cubic_fc_save.is_some() || cubic_fc_step.is_some() || cubic_fc_route.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-fc-save/--cubic-fc-step/--cubic-fc-route configure --cubic-fc N1 N2 N3"
                    .to_string(),
            ));
        }
        // Pattern tables configure the directional triples, nothing else.
        if pattern_file.is_some() && cubic_along.is_none() && quartic_along.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--patterns configures --cubic-along/--quartic-along triples; add one of them"
                    .to_string(),
            ));
        }
        // The molecular contract of the Cartesian third/fourth-order family,
        // checked BEFORE the save-path rule below so a periodic input is
        // told the real reason rather than asked for a path it would never
        // use. (The library entry points serve closed-shell cells through
        // the BvK supercell; the CLI keeps this family molecular, and the
        // periodic route is --cubic-fc / --quartic-fc.)
        if molecule.cell().is_some() {
            for (flag, requested) in [
                ("--cubic-tensor", run_cubic_tensor),
                ("--quartic-tensor", run_quartic_tensor),
                ("--quartic-cartesian", quartic_cartesian.is_some()),
            ] {
                if requested {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "{flag} is molecular-only: the full Cartesian 3rd/4th-order tensors \
                         address plain molecular coordinates (the periodic route is \
                         --cubic-fc / --quartic-fc)"
                    )));
                }
            }
        }
        // The molecular full Cartesian tensor is (3N)^3 doubles; it is
        // WRITTEN, never printed, so the save path is mandatory — the same
        // rule --cubic-fc keeps for the periodic one, in both directions.
        if run_cubic_tensor && cubic_tensor_save.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-tensor produces the full (3N)^3 tensor: pass --cubic-tensor-save PATH"
                    .to_string(),
            ));
        }
        if !run_cubic_tensor && cubic_tensor_save.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-tensor-save configures --cubic-tensor; add it".to_string(),
            ));
        }
        // The same rule for the (3N)^4 fourth-order tensor.
        if run_quartic_tensor && quartic_tensor_save.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--quartic-tensor produces the full (3N)^4 tensor: pass --quartic-tensor-save \
                 PATH"
                    .to_string(),
            ));
        }
        if !run_quartic_tensor && quartic_tensor_save.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--quartic-tensor-save configures --quartic-tensor; add it".to_string(),
            ));
        }
        // The mandatory companion, checked here rather than inside the run
        // block it used to sit in.
        if cubic_fc.is_some() && cubic_fc_save.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-fc produces a large tensor: pass --cubic-fc-save PATH".to_string(),
            ));
        }
        // The analytic route has no displacement: a step it would ignore is
        // refused rather than silently dropped.
        if cubic_fc_step.is_some() && cubic_fc_route.as_deref() != Some("hessian-differences") {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-fc-step is the displacement of --cubic-fc-route hessian-differences; the \
                 default analytic route differentiates nothing"
                    .to_string(),
            ));
        }
        // The same rule for the quartic tensor (the periodic frozen-kernel Jet made its analytic route
        // the default): a step it would ignore is refused before any work.
        if quartic_fc.is_some()
            && quartic_fc_step.is_some()
            && quartic_fc_route.as_deref() != Some("hessian-differences")
        {
            return Err(crate::GxtbError::InvalidInput(
                "--quartic-fc-step is the displacement of --quartic-fc-route hessian-differences; \
                 the default analytic route differentiates nothing"
                    .to_string(),
            ));
        }
        if (cubic_fc.is_some() || run_toec || run_foec) && molecule.cell().is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--cubic-fc/--toec/--foec require a periodic input (a cell); the \
                 molecular anharmonic route is --anharm"
                    .to_string(),
            ));
        }
        if run_elastic {
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--elastic requires a periodic input (Lattice=\"...\" in the \
                     extended-XYZ comment line)"
                        .to_string(),
                ));
            }
            let mut elastic_options = crate::elastic::ElasticOptions {
                solver: elastic_solver.clone(),
                relax_ions: elastic_relax_ions,
                ..Default::default()
            };
            if let Some(step) = elastic_strain_step {
                elastic_options.strain_step = step;
            }
            // Route choice (design §7 (strain response) / §15(a)): the ANALYTIC 2n+1 tensor
            // by default, the finite-difference cross gate when the run asks
            // for it (`--elastic-fd`) or when the configuration is outside the
            // analytic route's scope. The reason is printed rather than
            // swallowed — a silent route change is how a user ends up
            // comparing two different quantities.
            let route_blocker = if elastic_fd {
                Some("--elastic-fd selected the finite-difference cross gate".to_string())
            } else {
                crate::elastic::analytic_route_blocker(&molecule, &options)
            };
            let analytic = match route_blocker {
                None => Some(crate::elastic::analytic_elastic_constants(
                    &calculator,
                    &molecule,
                    &options,
                    &elastic_options,
                )?),
                Some(reason) => {
                    if !elastic_fd {
                        println!(
                            "elastic: the analytic (2n+1) route is unavailable: {reason}. \
                             Falling back to the finite-difference stress route (--elastic-fd \
                             selects it explicitly)"
                        );
                    }
                    None
                }
            };
            // Buffer toggling (off for stress probes, on for relaxed-ion
            // forces) happens inside the library.
            let constants = match &analytic {
                Some(report) => report.constants.clone(),
                None => crate::elastic::elastic_constants(
                    &calculator,
                    &molecule,
                    &options,
                    &elastic_options,
                )?,
            };
            let spec = if constants.relaxed_ions {
                "relaxed-ion"
            } else {
                "clamped-ion"
            };
            println!();
            // The `elastic constants ({spec}) / Eh*bohr^-3` PREFIX is shared by
            // both routes on purpose: it is the anchor downstream readers split
            // on (`python/tests/test_api_wiring.py` does), and which route ran
            // is stated right after it.
            if analytic.is_some() {
                println!(
                    "elastic constants ({spec}) / Eh*bohr^-3 — ANALYTIC 2n+1 route: Voigt order \
                     xx yy zz yz xz xy (engineering shear), C_IJ = (1/V) d^2E/deps_I deps_J from \
                     the six strain CPHF solves, no finite difference in the value \
                     (--elastic-fd runs the stress-difference cross gate)"
                );
            } else {
                println!(
                    "elastic constants ({spec}) / Eh*bohr^-3 — Voigt order xx yy zz yz xz xy \
                     (engineering shear), C_ij = dsigma_i/deps_j, central FD of the analytic \
                     stress at strain step {:.1e}",
                    constants.strain_step
                );
            }
            for row in &constants.voigt {
                println!(
                    "  {:>13.5e} {:>13.5e} {:>13.5e} {:>13.5e} {:>13.5e} {:>13.5e}",
                    row[0], row[1], row[2], row[3], row[4], row[5]
                );
            }
            println!("elastic constants ({spec}) / GPa:");
            for row in &constants.voigt_gpa() {
                println!(
                    "  {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
                    row[0], row[1], row[2], row[3], row[4], row[5]
                );
            }
            println!(
                "bulk modulus (Voigt) = {:.6e} Eh*bohr^-3 ({:.3} GPa)",
                constants.bulk_modulus,
                constants.bulk_modulus_gpa()
            );
            if let Some(report) = &analytic {
                // design §15(c): the interchange identity of the six strain
                // solves is MEASURED on the unsymmetrised assembly, never
                // imposed — a symmetrised tensor would hide a wrong solve.
                println!(
                    "interchange asymmetry max |C_IJ - C_JI| = {:.3e} Eh*bohr^-3 (measured on \
                     the unsymmetrised 2n+1 assembly)",
                    report.interchange_asymmetry
                );
                if let Some(relaxation) = &report.relaxation {
                    let mut correction = 0.0_f64;
                    for row in &relaxation.correction {
                        for value in row {
                            correction = correction.max(value.abs());
                        }
                    }
                    println!(
                        "internal strain: max |Lambda| = {:.3e} Eh/bohr, acoustic sum rule \
                         residual {:.3e}, max |(1/V) Lambda^T Phi^+ Lambda| = {correction:.3e} \
                         Eh*bohr^-3; Hessian modes kept {} (3N-3 = {}), Phi acoustic residual \
                         {:.3e} Eh*bohr^-2",
                        relaxation.internal_strain.max_abs(),
                        relaxation.internal_strain.acoustic_residual(),
                        relaxation.modes_kept,
                        3 * molecule.len() - 3,
                        relaxation.acoustic_residual
                    );
                }
                // design §2.2: the verdict travels with the numbers.
                for line in &report.warnings {
                    println!("{line}");
                }
                if !report.converged {
                    println!(
                        "WARNING [cpscf] at least one strain response solve behind these \
                         constants did not converge; every value above inherits that verdict"
                    );
                }
            }
            // Diagnostics, not gates: Cauchy holds only for central two-body
            // force fields, and cubic crystals are not elastically isotropic.
            println!(
                "diagnostic: Cauchy C12 - C44 = {:.3} GPa (central two-body only); \
                 Zener 2*C44/(C11-C12) = {}",
                constants.cauchy_violation() * crate::elastic::EH_PER_BOHR3_TO_GPA,
                match constants.zener_ratio() {
                    Some(ratio) => format!("{ratio:.3}"),
                    None => "undefined (C11 = C12)".to_string(),
                }
            );
        }
        if let Some(replication) = cubic_fc {
            if molecule.cell().is_none() {
                return Err(crate::GxtbError::InvalidInput(
                    "--cubic-fc requires a periodic input (a cell); the molecular \
                     route is --anharm"
                        .to_string(),
                ));
            }
            let save = cubic_fc_save.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput(
                    "--cubic-fc produces a large tensor: pass --cubic-fc-save PATH".to_string(),
                )
            })?;
            let route = match cubic_fc_route.as_deref() {
                Some("hessian-differences") => {
                    crate::phonon::cubic::CubicRoute::HessianDifferences {
                        step: cubic_fc_step.unwrap_or(crate::phonon::cubic::DEFAULT_CUBIC_STEP),
                    }
                }
                _ => crate::phonon::cubic::CubicRoute::Analytic,
            };
            let report = crate::phonon::cubic::periodic_cubic_force_constant_report(
                &calculator,
                &molecule,
                replication,
                &options,
                route,
                &crate::response::cubic_force::AnalyticCubicOptions::default(),
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            // design §2.2: the verdict travels with the numbers. Until now the
            // CLI printed only the module's threshold messages, so a stalled
            // CPHF inside any of the 2*3N_p displaced Hessians left no trace
            // on a tensor a three-phonon solver would then consume.
            // `messages` already carries every warning line (the report
            // forwards the solver's own), in order.
            if !report.constants.converged {
                println!(
                    "WARNING [cpscf] at least one response solve behind these cubic force \
                     constants did not converge; every constant below inherits that verdict"
                );
            }
            if let Some(parent) = save.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut writer = BufWriter::new(std::fs::File::create(save)?);
            report.constants.write_text(&mut writer, 1.0e-10)?;
            writer.flush()?;
            println!("cubic-fc: tensor written to {}", save.display());
        }
        if run_toec || run_foec {
            report_higher_order_elastic(
                &calculator,
                &molecule,
                &options,
                run_toec,
                run_foec,
                toec_step,
                toec_route.as_deref(),
                foec_route.as_deref(),
                toec_save.as_deref(),
                foec_save.as_deref(),
            )?;
        }
        // Spectrum/tensor outputs imply their computation.
        if let Some(diffuse) = &diffuse {
            // Refuse before the Hessian rather than after it.
            if nn_model_loaded.is_some() {
                if run_raman {
                    return Err(crate::GxtbError::InvalidInput(
                        "--raman with --diffuse does not take --nn: the derivative leaves out how \
                         the network shifts move with the structure"
                            .to_string(),
                    ));
                }
                println!("note: --diffuse with --nn takes the ground state of the network model");
            }
            crate::response::diffuse::applies(&molecule, &options, &diffuse.parameters)?;
        }
        if (run_ir || run_raman) && molecule.cell().is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--ir/--raman are molecular-only: IR intensities and Raman activities \
                 need the molecular dipole / polarizability, which are ill-defined \
                 under PBC. The periodic Raman tensor and its Gamma-mode activities are \
                 --periodic-raman N1 N2 N3 [--periodic-raman-modes]"
                    .to_string(),
            ));
        }
        // Selective 3rd/4th derivatives address normal modes (directional) or
        // atom blocks (block): both need the molecular normal-mode picture or
        // plain coordinates, so a cell is refused up front like --anharm.
        // (The library entry points serve cells; the CLI keeps the molecular
        // contract of this family.)
        if molecule.cell().is_some() {
            for (flag, requested) in [
                ("--cubic-along", cubic_along.is_some()),
                ("--quartic-along", quartic_along.is_some()),
                ("--cubic-block", cubic_block_atoms.is_some()),
                ("--quartic-block", quartic_block_atoms.is_some()),
            ] {
                if requested {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "{flag} is molecular-only: directional and block 3rd/4th derivatives \
                         address molecular normal modes / coordinates (the periodic route is \
                         --cubic-fc / --quartic-fc)"
                    )));
                }
            }
        }
        // Fronted copy of the library's own refusal (hyperfine::refuse_periodic,
        // same wording) so a periodic input fails HERE, before the periodic SCF
        // it would otherwise pay for first.
        if run_hyperfine && molecule.cell().is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "hyperfine couplings are molecular only (the AO point evaluation carries \
                 no periodic images)"
                    .to_string(),
            ));
        }
        // Band-path cross-flag validation, BEFORE any SCF is paid for.
        if phonons_band.is_some() && run_phonons.is_none() {
            return Err(crate::GxtbError::InvalidInput(
                "--phonons-band needs --phonons N1 N2 N3: the commensurate grid whose \
                 force constants it interpolates between"
                    .to_string(),
            ));
        }
        if phonons_band.is_none() && (nac_mode.is_some() || nac_epsilon.is_some()) {
            return Err(crate::GxtbError::InvalidInput(
                "--nac/--nac-epsilon configure the --phonons-band interpolation; add \
                 --phonons-band"
                    .to_string(),
            ));
        }
        if phonons_band.is_none() && (phonons_band_points.is_some() || phonons_band_save.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "--phonons-band-points/--phonons-band-save configure the \
                 --phonons-band path; add --phonons-band"
                    .to_string(),
            ));
        }
        // ε∞ comes from the FILE in replace mode; a --nac-epsilon alongside
        // it would be silently ignored — refuse the contradiction instead.
        if matches!(nac_mode, Some(NacMode::Replace(_))) && nac_epsilon.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--nac-epsilon has no effect with --nac replace:FILE (the file's \
                 epsilon line is used); drop one of the two"
                    .to_string(),
            ));
        }
        let phonons_band_request = phonons_band.take().map(|path| PhononBandRequest {
            path,
            points_per_segment: phonons_band_points.unwrap_or(20),
            save: phonons_band_save.clone(),
            mode: nac_mode.take().unwrap_or(NacMode::Report),
            epsilon: nac_epsilon,
        });
        // the periodic Γ Hessian work: the analytic Hessian is periodic for closed AND open shells
        // (the Γ UCPHF route), so there is no CLI-level cell guard here — any
        // refusal the library still makes carries its own reason.
        if run_vcd && (molecule.cell().is_some() || options.nn_shifts.is_some()) {
            return Err(crate::GxtbError::InvalidInput(
                "VCD is molecular and requires a non-NN reference".into(),
            ));
        }
        if run_hessian || run_ir || run_raman || run_vcd {
            let method = if hessian_numerical {
                crate::HessianMethod::Numerical
            } else {
                crate::HessianMethod::Analytic
            };
            // design §12 (response caching and streaming (ii)): build the Hessian through the CACHING entry point
            // and hand the `U^(R)` columns it filled straight to the APT below,
            // so an `--ir` / `--raman` run solves each geometry-response column
            // ONCE. `harmonic_analysis`, which this replaces, drops both the
            // cache and the design §2.2 convergence verdict (its own doc comment
            // says a production caller must not). The numerical engine has no
            // such columns and leaves the cache `None`.
            let mut geometry_cache = None;
            let hessian_report = match method {
                // NN-xTB: the Hessian of the DEPLOYED energy E(R, Δp(R)) — the
                // network's exact nuclear Jacobian and Hessian carried through
                // the SCF-relaxed parameter chain (nn::hessian). The fixed-shift
                // Hessian would describe a surface the run does not report.
                crate::HessianMethod::Analytic
                    if nn_model_loaded.as_ref().is_some_and(|model| {
                        model.has_density_head()
                            || molecule.cell().is_some()
                            || !matches!(
                                options.reference_class_for(&molecule),
                                crate::integrals::ReferenceClass::Restricted
                            )
                    }) =>
                {
                    let model = nn_model_loaded.as_ref().expect("checked");
                    let mut base = options.clone();
                    base.nn_shifts = None;
                    let started = std::time::Instant::now();
                    let report = crate::nn::consistent_hessian(
                        &calculator,
                        model,
                        &molecule,
                        &base,
                        &crate::response::ResponseSolverConfig::default(),
                    )?;
                    println!(
                        "nn: analytic NN-xTB Hessian (full 3N x 3N, network chain included): \
                         {:.1} s, antisymmetry before symmetrization {:.2e} Eh/bohr^2",
                        started.elapsed().as_secs_f64(),
                        report.antisymmetry
                    );
                    report
                }
                crate::HessianMethod::Analytic if nn_model_loaded.is_some() => {
                    let model = nn_model_loaded.as_ref().expect("checked");
                    let mut base = options.clone();
                    base.nn_shifts = None;
                    let started = std::time::Instant::now();
                    let nn = crate::nn::consistent_analytic_hessian(
                        &calculator,
                        model,
                        &molecule,
                        &base,
                        &crate::response::ResponseSolverConfig::default(),
                    )?;
                    println!(
                        "nn: analytic NN-xTB Hessian (full 3N x 3N, network chain included): {} \
                         parameter slots on the path, {} frozen pair evaluations, {:.1} s, \
                         antisymmetry before symmetrization {:.2e} Eh/bohr^2",
                        nn.path_slots,
                        nn.pair_evaluations,
                        started.elapsed().as_secs_f64(),
                        nn.antisymmetry
                    );
                    nn.into_hessian_report()
                }
                crate::HessianMethod::Analytic => crate::hessian::analytic_hessian_report_caching(
                    &calculator,
                    &molecule,
                    &options,
                    &mut geometry_cache,
                )?,
                crate::HessianMethod::Numerical => crate::numerical_hessian_report(
                    &calculator,
                    &molecule,
                    &options,
                    &crate::HessianOptions {
                        method,
                        ..Default::default()
                    },
                )?,
            };
            let frequencies_cm = crate::hessian::harmonic_modes_in_electric_field(
                &hessian_report.cartesian,
                &molecule,
                crate::hessian::RigidBodyTreatment::Project,
                None,
                options.electric_field,
            )?
            .frequencies_cm;
            // The label comes from the PROVENANCE, not from the flag. Under
            // PBC the analytic engine's frozen part sums the cell-preserving
            // FdRow blocks (design §15(e), the periodic finite-difference rows; the periodic AES F_R AES
            // `F_R` rows closed), so `--hessian` without
            // `--hessian-numerical` can and does produce a Hessian whose
            // provenance is `FiniteDifference` — and labelling that
            // "analytic" because the user did not pass the numerical flag is
            // the report describing the REQUEST instead of the result.
            // Measured on a periodic LiH cell with AES live.
            let label = match hessian_report.provenance {
                crate::response::perturbation::Provenance::Analytic => "analytic",
                crate::response::perturbation::Provenance::FiniteDifference { .. } => {
                    if hessian_numerical {
                        "numerical"
                    } else {
                        "analytic, with finite-difference rows"
                    }
                }
                crate::response::perturbation::Provenance::Unconverged { .. } => "UNCONVERGED",
            };
            println!("harmonic frequencies / cm^-1 ({label} Hessian):");
            // And the warnings the report carries reach the user. The type's
            // own doc says the analytic engine forwards these to the warning
            // sink so "nothing is swallowed by this type" -- on this surface
            // they were swallowed anyway, because nothing printed them. The
            // `WARNING [provenance]` line that names the FD rows is exactly the
            // line a reader needs in order to know which rows are differences.
            for line in &hessian_report.warnings {
                println!("{line}");
            }
            for chunk in frequencies_cm.chunks(6) {
                let row: Vec<String> = chunk.iter().map(|f| format!("{f:>10.2}")).collect();
                println!("  {}", row.join(" "));
            }
            if let Some(path) = &hessian_save {
                let h = &hessian_report.cartesian;
                let n = h.nrows();
                let mut out = String::with_capacity(n * n * 20);
                // The saved file carries the PROVENANCE, not the flag, for the
                // same reason the printed label does: a file outlives the
                // terminal it was produced in, so a reader who has only the
                // file must still be able to tell which rows are differences.
                out.push_str(&format!(
                    "# g-xTB Cartesian Hessian d2E/dRi dRj, {label}, Eh/bohr^2, {n}x{n}\n\
                     # provenance: {:?}\n\
                     # row/col order: atom0_x, atom0_y, atom0_z, atom1_x, ...  (numpy: np.loadtxt)\n",
                    hessian_report.provenance
                ));
                for r in 0..n {
                    let row: Vec<String> = (0..n).map(|c| format!("{:.12e}", h[(r, c)])).collect();
                    out.push_str(&row.join(" "));
                    out.push('\n');
                }
                std::fs::write(path, out).map_err(|e| {
                    crate::GxtbError::InvalidInput(format!(
                        "failed to write --hessian-save {}: {e}",
                        path.display()
                    ))
                })?;
                println!(
                    "Cartesian Hessian ({n}x{n}, Eh/bohr^2) written to {}",
                    path.display()
                );
            }
            if run_vcd {
                let vcd = crate::magnetic::vcd::vcd_from_hessian_report(
                    &calculator,
                    &molecule,
                    &options,
                    &crate::magnetic::VcdOptions { origin: vcd_origin },
                    hessian_report.clone(),
                    geometry_cache.as_mut(),
                )?;
                println!(
                    "VCD harmonic fundamentals: common origin {:?} bohr; converged {}; max residual {:.3e}",
                    vcd.origin, vcd.converged, vcd.max_residual
                );
                for warning in &vcd.warnings {
                    println!("{warning}");
                }
                println!("  mode  frequency/cm^-1  IR/km/mol  R/10^-44-esu^2-cm^2");
                for (k, mode) in vcd.modes.iter().enumerate() {
                    if mode.rigid_body {
                        continue;
                    }
                    let strength = mode
                        .rotatory_strength_cgs_1e44
                        .map(|r| format!("{r:+.12e}"))
                        .unwrap_or_else(|| "unavailable (imaginary mode)".into());
                    println!(
                        "  {}  {:.8}  {:.8e}  {strength}",
                        k + 1,
                        mode.frequency_cm,
                        mode.ir_intensity_km_mol
                    );
                }
                if let Some(path) = &vcd_spectrum_file {
                    let upper = vcd
                        .modes
                        .iter()
                        .map(|m| m.frequency_cm)
                        .fold(4000.0_f64, f64::max)
                        + 100.0;
                    let range = cd_range.unwrap_or([0.0, upper]);
                    let broadening = crate::magnetic::CdBroadening {
                        start: range[0],
                        stop: range[1],
                        points: cd_points,
                        fwhm: cd_fwhm.unwrap_or(10.0),
                        profile: cd_profile.unwrap_or(crate::magnetic::CdLineShape::Lorentzian),
                    };
                    let curve = crate::magnetic::broaden_vcd(&vcd, &broadening)?;
                    write_continuous_cd(path, &curve, None)?;
                    println!("continuous VCD spectrum written to {}", path.display());
                }
            }
            if run_ir || run_raman {
                let mut vib_options = crate::VibrationalOptions {
                    ir: run_ir,
                    raman: run_raman,
                    diffuse: diffuse.clone().filter(|_| run_raman),
                    ..Default::default()
                };
                vib_options.hessian.method = method;
                if let Some(step) = vib_step {
                    vib_options.step_bohr = step;
                }
                let solver = crate::response::ResponseSolverConfig::default();
                let vib = match nn_model_loaded.as_ref() {
                    // The property derivatives of the NN-xTB density, the
                    // shifts predicted again at every displaced geometry.
                    Some(model) => crate::nn::consistent_vibrational_analysis_from_report(
                        &calculator,
                        model,
                        &molecule,
                        &options,
                        &vib_options,
                        &solver,
                        hessian_report,
                    )?,
                    None => {
                        crate::vibrational::vibrational_analysis_from_hessian_report_with_cache(
                            &calculator,
                            &molecule,
                            &options,
                            &vib_options,
                            hessian_report,
                            geometry_cache.as_mut(),
                            &solver,
                        )?
                    }
                };
                print_vibrational_table(&vib);
                if let Some(source) = vib.apt_provenance {
                    println!("APT (dmu/dR) provenance: {source:?}");
                }
                if let Some(source) = vib.dalpha_dr_provenance {
                    if diffuse.is_some() {
                        println!("Raman (dalpha/dR) with diffuse functions");
                    }
                    println!("Raman (dalpha/dR) provenance: {source:?}");
                }
                if let Some(path) = &ir_spectrum {
                    write_vibrational_spectrum(path, &vib, vib_broadening_cm, SpectrumKind::Ir)?;
                    println!("broadened IR spectrum written to {}", path.display());
                }
                if let Some(path) = &raman_spectrum {
                    write_vibrational_spectrum(path, &vib, vib_broadening_cm, SpectrumKind::Raman)?;
                    println!("broadened Raman spectrum written to {}", path.display());
                }
                if let Some(path) = &apt_save {
                    write_apt(path, &vib)?;
                    println!("APT (dmu/dR, 3N x 3, a.u.) written to {}", path.display());
                }
                if let Some(path) = &dalphadr_save {
                    write_dalpha_dr(path, &vib)?;
                    println!(
                        "dalpha/dR (3N x 9 row-major, a.u.) written to {}",
                        path.display()
                    );
                }
            }
        }
        // Every other `--dc` combination was refused in the pre-driver block
        // above, so exactly two shapes reach here: the DC energy report, and —
        // with `--stress` — the DC stress, which carries the energy report
        // inside it. The `return` is what made the refusals necessary: nothing
        // below this point runs, so anything left unrefused would be dropped in
        // silence.
        if run_dc {
            if run_stress {
                report_dc_stress(
                    &calculator,
                    &molecule,
                    &options,
                    dc_preset.as_deref(),
                    dc_central_angstrom,
                    dc_buffer_angstrom,
                    dc_smooth.as_deref(),
                    electronic_kt,
                )?;
            } else {
                report_dc(
                    &calculator,
                    &molecule,
                    &options,
                    dc_preset.as_deref(),
                    dc_central_angstrom,
                    dc_buffer_angstrom,
                    dc_smooth.as_deref(),
                    electronic_kt,
                )?;
            }
            return Ok(());
        }
        if magnetic_full_phase {
            let mut state_options = options.clone();
            state_options.include_derivative_buffers = false;
            let mut generated =
                calculator.generate_scf_state(&molecule, state_options)?;
            let run = generated.magnetic_field.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput(
                    "operator-valued London SCF returned no magnetic state".into(),
                )
            })?;
            print_magnetic_field_state(run);
            if run_polarizability {
                let alpha = crate::static_polarizability_from_state(&mut generated, &options)?;
                print_static_polarizability(&alpha);
            }
            return Ok(());
        }
        // One library call, returning BOTH the result and the converged state —
        // the latter feeds the orbital report and the response properties (TD
        // excitations / static polarizability). This used to inline
        // `generate_scf_state` + `calculate` under a comment claiming it was
        // "identical to calculate_with_generated_scf"; it had drifted, and the
        // electronic entropy the library computes never reached this report.
        let reads_families = multipole_gradient.is_some() || run_magnetizability_gradient;
        let (result, mut generated) = match nn_model_loaded.as_ref() {
            // Under a model the gradient is corrected by the (dE/dDp)(dDp/dR)
            // chain, so what the report prints integrates the energy it prints.
            Some(_) if !options.include_derivative_buffers && !reads_families => {
                calculator.calculate_with_generated_state(&molecule, options.clone())?
            }
            Some(model) => {
                let mut base_options = options.clone();
                base_options.nn_shifts = None;
                // As the plain branch below: the multipole gradient reads the
                // `3N` families from THIS state, so it keeps the materialized
                // route; everything else streams when it can.
                let (result, state, _, largest) = if let Some(point) = nn_stress_point.take() {
                    (point.result, point.state, point.shifts, point.chain_max)
                } else if reads_families {
                    crate::nn::consistent_calculate_materialized(
                        &calculator,
                        model,
                        &molecule,
                        base_options,
                    )?
                } else {
                    crate::nn::consistent_calculate_prepared(
                        &calculator,
                        model,
                        &molecule,
                        base_options,
                        nn_prepared.take(),
                    )?
                };
                println!("nn: max |dDp/dR force correction| = {largest:.3e} Eh/bohr");
                (result, state)
            }
            None => {
                // design §12 (response caching and streaming (iv)), decision: an eligible molecular
                // gradient takes the streamed route. The state it returns has
                // no `3N` derivative families, which every report below reads
                // only through its own SCF — except the multipole and the
                // magnetizability gradient, which read them from THIS state
                // and keep the materialized route. Only this call's copy of the options is streamed: the
                // reports that run their own SCF take `options` unchanged.
                let mut single_point = options.clone();
                if !reads_families
                    && crate::calculator::streams_by_default(&molecule, &options)
                {
                    single_point.derivative_streaming = true;
                }
                calculator.calculate_with_generated_state(&molecule, single_point)?
            }
        };
        if let Some(request) = &floquet_options {
            // An unrestricted reference solves one frozen Sambe problem per
            // spin channel; a restricted singlet keeps the restricted model.
            if generated.unrestricted_scf.is_some() {
                let model = crate::floquet::UnrestrictedFloquetModel::from_state(
                    &calculator, &molecule, &options, &generated,
                )?;
                floquet::print_unrestricted_spectrum(&model.solve(request)?);
            } else {
                let model = crate::floquet::FrozenFloquetModel::from_state(
                    &calculator, &molecule, &options, &generated,
                )?;
                floquet::print_spectrum(&model.solve(request)?);
            }
        }
        if let Some((report, stabilized_energy)) = &stabilization
            && !report.descents.is_empty()
            && !run_opt
        {
            let reconverged = crate::response::stability::reference_electronic_energy(&generated)?;
            if (reconverged - stabilized_energy).abs() > 1.0e-6 {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--stab-follow: the SCF warm-started from the stabilized densities converged \
                     to E_el = {reconverged:.10} Eh, not the stabilized {stabilized_energy:.10} Eh; \
                     the properties would belong to another reference, so none is reported"
                )));
            }
        }
        // `orbital_analysis()` fills AUFBAU whatever the electronic
        // temperature, and an aufbau occupation column on a Fermi-smeared SCF
        // carries the right electron count (to ~1e-14) while describing a
        // different density -- which is why no count check ever caught it.
        // `orbital_report_for_run` refills with the run's OWN kt and judges the
        // column against the run's OWN SCF density tolerance. It is never an
        // error here: a loosely converged energy run must still print its
        // energy. A mismatch is a WARNING line, and
        // the exporters below refuse to write it.
        report_spin_squared(&generated.electronic_state)?;
        if molecule.cell().is_none() {
            let (origin, lines) = molecular_multipole_lines(&generated, multipole_rank)?;
            multipole_origin = origin;
            multipole_lines = lines;
            if crate::solvation::cpcmx_post::requested(&options) {
                multipole_lines.push(
                    "multipole_density = conductor SCF (dipole_au alone includes the response of \
                     the post-SCF free energy)"
                        .into(),
                );
            }
        }
        let orbital_report = crate::output::orbitals::orbital_report_for_run(
            &generated.electronic_state,
            options.resolved_electronic_kt(),
            options.scf.density_tolerance,
        )?;
        for line in &orbital_report.warnings {
            println!("WARNING [orbitals] {line}");
        }
        if let Some(cell) = molecule.cell()
            && !cell.is_bulk()
        {
            // The same estimate the SCF gated on (periodic/reduced.rs), so the
            // report shows the interaction energy the vacuum is converging.
            let positions: Vec<[f64; 3]> =
                molecule.atoms().iter().map(|atom| atom.position).collect();
            let multipoles = generated.electronic_state.aes_atomic_multipoles.as_ref();
            stack_report = Some(
                crate::periodic::reduced::stack_electrostatics_for_state(
                    cell,
                    &positions,
                    &generated.atomic_charges,
                    multipoles,
                )?
                .summary(),
            );
        }
        orbital_analysis = Some(orbital_report.analysis.clone());
        if let Some(path) = &orbitals_save {
            crate::output::orbitals::write_orbital_report_json(
                path,
                &molecule,
                generated.electronic_state.h0_shells.as_deref(),
                &orbital_report,
            )?;
            println!(
                "orbitals: energies/occupations/coefficients written to {}",
                path.display()
            );
        }
        if let Some(order) = multipole_gradient {
            report_multipole_gradient(
                &calculator,
                &molecule,
                &options,
                &generated,
                order,
                multipole_gradient_convention,
            )?;
        }
        if let Some(replication) = run_phonons {
            report_phonons(
                &calculator,
                &molecule,
                &options,
                replication,
                phonons_save.as_deref(),
                phonons_vectors_save.as_deref(),
                phonons_band_request.as_ref(),
            )?;
        }
        if let Some(replication) = run_gruneisen {
            report_gruneisen(
                &calculator,
                &molecule,
                &options,
                replication,
                gruneisen_bulk_modulus_gpa,
            )?;
        }
        if let Some(replication) = phonon_thermo {
            report_phonon_thermo(
                &calculator,
                &molecule,
                &options,
                replication,
                phonon_thermo_exclude_imaginary,
            )?;
        }
        if run_elastic_moduli {
            let mut moduli_options = crate::elastic::ElasticOptions {
                solver: elastic_solver.clone(),
                relax_ions: elastic_relax_ions,
                // `--elastic-fd` owns the route for the whole elastic family:
                // before this was wired, `--elastic --elastic-moduli` printed
                // the ANALYTIC tensor and then a Born verdict taken from the
                // FINITE-DIFFERENCE one, with nothing saying they were two
                // different objects.
                finite_difference: elastic_fd,
                ..Default::default()
            };
            if let Some(step) = elastic_strain_step {
                moduli_options.strain_step = step;
            }
            report_elastic_moduli(&calculator, &molecule, &options, &moduli_options)?;
        }
        if run_christoffel {
            let mut elastic_options = crate::elastic::ElasticOptions {
                solver: elastic_solver.clone(),
                relax_ions: elastic_relax_ions,
                ..Default::default()
            };
            if let Some(step) = elastic_strain_step {
                elastic_options.strain_step = step;
            }
            let report = crate::elastic::christoffel::christoffel_report(
                &calculator,
                &molecule,
                &options,
                &elastic_options,
                &crate::elastic::christoffel::ChristoffelOptions {
                    polar_samples: christoffel_grid
                        .unwrap_or(crate::elastic::christoffel::DEFAULT_POLAR_SAMPLES),
                    finite_difference: christoffel_fd,
                    directions: christoffel_directions.clone(),
                    strain: christoffel_strain,
                },
            )?;
            for line in &report.messages {
                println!("{line}");
            }
        }
        if let Some(replication) = crystal_ir {
            let born_source = match crystal_ir_born.as_deref() {
                Some(name) => crate::phonon::dielectric::BornSource::parse(name)?,
                None => crate::phonon::dielectric::BornSource::Model,
            };
            let report = crate::phonon::crystal_ir::crystal_ir_report(
                &calculator,
                &molecule,
                &options,
                &crate::phonon::crystal_ir::CrystalIrOptions {
                    replication,
                    epsilon_infinity: crystal_ir_epsilon
                        .expect("validated above: --crystal-ir-epsilon is required"),
                    born_source,
                    damping_cm: crystal_ir_damping
                        .expect("validated above: --crystal-ir-damping is required"),
                    declaration: crate::phonon::crystal_ir::SpectrumDeclaration::Transverse,
                    points: crystal_ir_points.unwrap_or(1000),
                    stop_cm: crystal_ir_stop,
                },
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            if let Some(path) = &crystal_ir_save {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, crate::phonon::crystal_ir::spectrum_text(&report))?;
                println!(
                    "crystal-ir: epsilon(omega) and reflectivity written to {}",
                    path.display()
                );
            }
        }
        if let Some(replication) = elph {
            let fermi_smearing =
                elph_smearing.expect("validated above: --elph-smearing is required");
            let ladder = elph_ladder.clone().unwrap_or_else(|| {
                // A ladder is REQUIRED for the result to mean anything, so one
                // is supplied when the caller gave none -- but it brackets the
                // requested width rather than replacing it, and every rung is
                // printed with its own lambda.
                vec![2.0 * fermi_smearing, fermi_smearing, 0.5 * fermi_smearing]
            });
            let report = crate::dfpt::elph::electron_phonon_report_for(
                &calculator,
                &molecule,
                &options,
                &crate::dfpt::elph::ElectronPhononOptions {
                    replication,
                    q_mesh: elph_q_mesh.unwrap_or(replication),
                    fermi_smearing,
                    phonon_smearing: elph_phonon_smearing
                        .expect("validated above: --elph-phonon-smearing is required"),
                    smearing_ladder: ladder,
                    mu_star: elph_mu_star.expect("validated above: --elph-mu-star is required"),
                    frequency_points: elph_points.unwrap_or(512),
                    acoustic_cutoff_cm: elph_acoustic_cutoff.unwrap_or(10.0),
                    solver: crate::response::ResponseSolverConfig::default(),
                },
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            if let Some(path) = &elph_save {
                match crate::dfpt::elph::spectrum_text(&report) {
                    Some(text) => {
                        if let Some(parent) = path.parent()
                            && !parent.as_os_str().is_empty()
                        {
                            std::fs::create_dir_all(parent)?;
                        }
                        std::fs::write(path, text)?;
                        println!("elph: alpha^2 F written to {}", path.display());
                    }
                    None => println!(
                        "elph: NOTHING written to {} -- there is no alpha^2 F to write (see the \
                         refusal above); an empty or partial file would look like a result",
                        path.display()
                    ),
                }
            }
        }
        // The electrostriction tensor is computed FIRST when both are asked
        // for, so `--piezo-higher` can carry it as d e / d F (H.2) rather
        // than leaving the caller to relate two printed tensors by hand.
        let mut electrostriction_tensor = None;
        if let Some(replication) = electrostriction {
            let mut electro_options = crate::dfpt::electrostriction::ElectrostrictionOptions {
                replication,
                ..crate::dfpt::electrostriction::ElectrostrictionOptions::default()
            };
            if let Some(name) = electrostriction_route.as_deref() {
                electro_options.route =
                    crate::dfpt::electrostriction::ElectrostrictionRoute::parse(name)?;
            }
            if let Some(step) = electrostriction_step {
                electro_options.strain_step = step;
            }
            if let Some(columns) = electrostriction_columns {
                electro_options.columns = columns;
            }
            if let Some(name) = electrostriction_rotation.as_deref() {
                let mask = parse_voigt_mask(name, "--electrostriction-rotation-probe")?;
                let selected: Vec<usize> = (0..6).filter(|index| mask[*index]).collect();
                let [index] = selected[..] else {
                    return Err(crate::GxtbError::InvalidInput(
                        "--electrostriction-rotation-probe takes exactly ONE shear column"
                            .to_string(),
                    ));
                };
                if index < 3 {
                    return Err(crate::GxtbError::InvalidInput(format!(
                        "--electrostriction-rotation-probe needs a SHEAR column (yz, xz or xy), got '{name}': the rotation identity applies the ANTISYMMETRIC deformation of an index PAIR, and a normal column has no such pair"
                    )));
                }
                electro_options.rotation_probe = Some(index);
            }
            let report = crate::dfpt::electrostriction::electrostriction(
                &calculator,
                &molecule,
                &options,
                &electro_options,
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            electrostriction_tensor = Some(report);
        }
        if let Some(replication) = piezo_higher {
            let mut higher = crate::elastic::piezo_higher::PiezoHigherOptions {
                replication,
                relax_ions: piezo_higher_relax_ions,
                ..crate::elastic::piezo_higher::PiezoHigherOptions::default()
            };
            if let Some(name) = piezo_higher_route.as_deref() {
                higher.route = crate::elastic::piezo_higher::HighOrderPiezoRoute::parse(name)?;
            }
            if let Some(step) = piezo_higher_inner_step {
                higher.inner_step = step;
            }
            if let Some(step) = piezo_higher_outer_step {
                higher.outer_step = step;
            }
            if let Some(columns) = piezo_higher_columns {
                higher.columns = columns;
            }
            if let Some(directions) = piezo_higher_directions {
                higher.directions = directions;
            }
            let report = crate::elastic::piezo_higher::piezo_strain_derivative(
                &calculator,
                &molecule,
                &options,
                &higher,
                electrostriction_tensor.as_ref(),
            )?;
            for line in &report.messages {
                println!("{line}");
            }
        }
        if let Some(replication) = qha {
            let mut qha_options = crate::phonon::qha::QhaOptions {
                replication,
                ..crate::phonon::qha::QhaOptions::default()
            };
            if let Some(scales) = qha_scales.clone() {
                qha_options.scales = scales;
            }
            if let Some(temperatures) = qha_temperatures.clone() {
                qha_options.temperatures = temperatures;
            }
            if qha_form.as_deref() == Some("birch-murnaghan") {
                qha_options.form = crate::elastic::eos::EosForm::BirchMurnaghan3;
            }
            let report = crate::phonon::qha::quasi_harmonic_report(
                &calculator,
                &molecule,
                &options,
                &qha_options,
            )?;
            for line in &report.messages {
                println!("{line}");
            }
        }
        if run_eos {
            report_equation_of_state(&calculator, &molecule, &options)?;
        }
        if let Some(spec) = &mixed_derivatives_spec {
            let request = crate::response::slot_spec::parse_request(spec, molecule.len(), None)?;
            let result = crate::response::slot_spec::mixed_derivatives(
                &calculator,
                &molecule,
                &options,
                &crate::response::cubic_force::AnalyticCubicOptions::default(),
                &crate::response::quartic_force::AnalyticQuarticOptions::default(),
                &request,
            )?;
            println!();
            println!(
                "mixed analytic derivatives (slots: c = Cartesian coordinate in bohr, e = \
                 engineering Voigt strain, f = field in au; values in Eh per unit of each slot)"
            );
            for (tuple, value) in result.tuples.iter().zip(&result.values) {
                let label: Vec<String> = tuple
                    .iter()
                    .map(|slot| crate::response::slot_spec::slot_token(*slot, 'c'))
                    .collect();
                println!("  [{}]  {value:+.10e}", label.join(" "));
            }
            println!(
                "  leg solves {}, pair solves {}, converged {}, max residual {:.3e}, provenance {:?}",
                result.leg_solves,
                result.pair_solves,
                result.converged,
                result.max_residual,
                result.provenance
            );
            for warning in &result.warnings {
                println!("  {warning}");
            }
        }
        if let Some(replication) = quartic_fc {
            let route = match quartic_fc_route.as_deref() {
                Some("hessian-differences") => {
                    crate::phonon::quartic::QuarticRoute::HessianDifferences {
                        step: quartic_fc_step
                            .unwrap_or(crate::phonon::quartic::DEFAULT_QUARTIC_STEP),
                    }
                }
                _ => crate::phonon::quartic::QuarticRoute::Analytic,
            };
            report_quartic_fc(
                &calculator,
                &molecule,
                &options,
                replication,
                route,
                quartic_fc_save.as_deref(),
            )?;
        }
        if let Some(replication) = static_dielectric {
            report_static_dielectric(
                &calculator,
                &molecule,
                &options,
                replication,
                static_dielectric_epsilon,
            )?;
        }
        if let Some(replication) = dielectric_tensor {
            report_dielectric_tensor(
                &calculator,
                &molecule,
                &options,
                replication,
                dielectric_tensor_save.as_deref(),
            )?;
        }
        if let Some(replication) = quantum_metric {
            let report = crate::dfpt::quantum_metric::quantum_metric_report(
                &calculator,
                &molecule,
                &options,
                replication,
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            if let Some(path) = &quantum_metric_save {
                write_quantum_metric(path, &report)?;
            }
        }
        if let Some(replication) = periodic_beta {
            report_periodic_beta(&calculator, &molecule, &options, replication)?;
        }
        if let Some(replication) = periodic_raman {
            report_periodic_raman(
                &calculator,
                &molecule,
                &options,
                replication,
                periodic_raman_modes,
            )?;
        }
        if let (Some(replication), Some(q)) = (dielectric_q, dielectric_q_point) {
            report_dielectric_at_q(&calculator, &molecule, &options, replication, q)?;
        }
        if let Some(replication) = born_charges {
            report_born_charges(
                &calculator,
                &molecule,
                &options,
                replication,
                born_charges_source.unwrap_or(crate::dfpt::report::BornChargeSource::Model),
                born_charges_save.as_deref(),
            )?;
        }
        if let Some(replication) = berry_polarization {
            report_berry_polarization(
                &calculator,
                &molecule,
                &options,
                replication,
                berry_polarization_save.as_deref(),
            )?;
        }
        hall.evaluate(&calculator, &molecule, &options)?;
        if let Some(replication) = wannier_flow {
            let axes = wannier_flow_axes.unwrap_or((0, 1));
            report_wannier_flow(
                &calculator,
                &molecule,
                &options,
                replication,
                axes.0,
                axes.1,
                wannier_flow_offset.unwrap_or(0.0),
                wannier_flow_loop.unwrap_or(24),
                wannier_flow_points.unwrap_or(48),
                wannier_flow_spin,
                wannier_flow_save.as_deref(),
            )?;
        }
        if let Some(replication) = transport {
            report_transport(
                &calculator,
                &molecule,
                &options,
                replication,
                transport_mesh.unwrap_or([12, 12, 12]),
                transport_temperature.as_deref().unwrap_or(&[]),
                transport_doping.unwrap_or(0.0),
                transport_mu,
                transport_save.as_deref(),
            )?;
        }
        if let Some(replication) = berry_dipole {
            let Some(temperature) = berry_dipole_temperature else {
                return Err(crate::GxtbError::InvalidInput(
                    "--berry-dipole needs the temperature it is taken at".to_string(),
                ));
            };
            report_berry_dipole(
                &calculator,
                &molecule,
                &options,
                replication,
                &crate::dfpt::berry_dipole::BerryDipoleRequest {
                    mesh: berry_dipole_mesh.unwrap_or([12, 12, 12]),
                    temperature_kelvin: temperature,
                    chemical_potential: berry_dipole_mu,
                    doping_per_cell: berry_dipole_doping.unwrap_or(0.0),
                    shifted: !berry_dipole_unshifted,
                },
            )?;
        }
        if let Some(replication) = effective_mass {
            report_effective_mass(
                &calculator,
                &molecule,
                &options,
                replication,
                effective_mass_k.unwrap_or([0.0, 0.0, 0.0]),
                effective_mass_tolerance
                    .unwrap_or(crate::dfpt::effective_mass::MASS_DEGENERACY_TOLERANCE),
                effective_mass_spin,
                effective_mass_save.as_deref(),
            )?;
        }
        if let Some(replication) = quantum_hall {
            report_quantum_hall(
                &calculator,
                &molecule,
                &options,
                replication,
                match (quantum_hall_flux, quantum_hall_field) {
                    (Some((p, q)), _) => crate::magnetic::commensurate::FluxRequest::Fraction {
                        numerator: p,
                        denominator: q,
                    },
                    (None, field) => {
                        crate::magnetic::commensurate::FluxRequest::FieldAu(field.unwrap_or(0.0))
                    }
                },
                quantum_hall_plane.unwrap_or((0, 1)),
                quantum_hall_max_q
                    .unwrap_or(crate::magnetic::commensurate::DEFAULT_MAX_DENOMINATOR),
                quantum_hall_mesh.unwrap_or(12),
                quantum_hall_spin,
                quantum_hall_save.as_deref(),
            )?;
        }
        if let Some(replication) = piezo {
            report_piezoelectric(
                &calculator,
                &molecule,
                &options,
                replication,
                piezo_step,
                piezo_columns,
                piezo_relax_ions,
                piezo_strain_charge,
                piezo_save.as_deref(),
            )?;
        }
        // The finite-`B` SCF rides on `generate_scf_state`, so by the time we
        // are here it has already run and is attached to the state.
        //
        // The energy and the gradient printed ABOVE are the finite-`B` ones:
        // `calculate_with_generated_state` routes a magnetic request to
        // `magnetic::magnetic_field_gradient` (restricted) or
        // `magnetic::magnetic_field_unrestricted_gradient` (collinear UHF), so
        // they are `E(B)` and `dE(B)/dR`. This block is the FIELD's own
        // report — the SCF's electronic footing, the phase model, the measured
        // Hermiticity defect and the N2 diagnostic — none of which has a place
        // on the ordinary energy line.
        if let Some(run) = &generated.magnetic_field {
            print_magnetic_field_state(run);
        }
        if run_hyperfine {
            let result = crate::magnetic::hyperfine_couplings_from_state(&generated)?;
            // What the block IS, stated where a reader meets the numbers
            // (the design notes 11c legibility): the isotropic Fermi-contact coupling per
            // nucleus, which isotope and nuclear g-factor each number refers
            // to, and the known bias of the point evaluation on this basis
            // (magnetic::hyperfine module docs). The computed VALUES are the
            // library's own; only their labelling lives here.
            println!(
                "hyperfine couplings [experimental]: isotropic Fermi-contact A_iso per nucleus \
                 (MHz) = (8pi/3) g_e mu_B g_N mu_N rho_spin(R_N) / (2<Sz>), from the UHF spin \
                 density rho_spin = rho_alpha - rho_beta evaluated AT the nucleus; \
                 2<Sz> = N_alpha - N_beta = {}",
                result.two_s_z
            );
            println!(
                "  isotope and nuclear g-factor g_N = mu/(I mu_N) per element from the \
                 magnetic::hyperfine::default_isotope table (the most abundant magnetic \
                 isotope; 13C/17O/29Si/33S where the abundant isotope has I = 0); an element \
                 without an entry is a typed skip, never a zero"
            );
            println!(
                "  known bias (not corrected): the valence-only q-vSZP basis has no cusp and \
                 its tight s primitives OVERSHOOT the contact density (H atom: 2162 MHz here \
                 vs 1420.4 MHz exact, ~1.5x); no core polarization, no relativistic terms"
            );
            for atom in &result.atoms {
                let symbol = crate::molecule::element_symbol(atom.atomic_number).unwrap_or("X");
                match (atom.isotope, atom.a_iso_mhz) {
                    (Some(isotope), Some(a_iso)) => println!(
                        "  {:>4} {symbol:<2} ({:>5}, g_N = {:+.6}): rho_spin(R_N) = {:+.6e} a.u., \
                         A_iso = {a_iso:+12.3} MHz",
                        atom.atom_index, isotope.label, isotope.g_factor, atom.spin_density
                    ),
                    _ => println!(
                        "  {:>4} {symbol:<2}: rho_spin(R_N) = {:+.6e} a.u., A_iso \
                         skipped (no tabulated magnetic isotope)",
                        atom.atom_index, atom.spin_density
                    ),
                }
            }
            match &result.dipolar {
                crate::magnetic::DipolarPart::Computed { tensors } => {
                    println!(
                        "  dipolar part A_dip: COMPUTED (NMR integral families) - the traceless spin-dipole \
                         tensor per nucleus, MHz, same isotope and g_N as A_iso above, from the \
                         McMurchie-Davidson field-gradient integrals: xx yy zz xy xz yz"
                    );
                    for tensor in tensors {
                        let symbol =
                            crate::molecule::element_symbol(tensor.atomic_number).unwrap_or("X");
                        match (
                            crate::magnetic::default_isotope(tensor.atomic_number),
                            tensor.a_dip_mhz,
                        ) {
                            (Some(isotope), Some(a)) => println!(
                                "  {:>4} {symbol:<2} ({:>5}, g_N = {:+.6}): {:+10.3} {:+10.3} \
                                 {:+10.3} {:+10.3} {:+10.3} {:+10.3}",
                                tensor.atom_index,
                                isotope.label,
                                isotope.g_factor,
                                a[0][0],
                                a[1][1],
                                a[2][2],
                                a[0][1],
                                a[0][2],
                                a[1][2]
                            ),
                            _ => println!(
                                "  {:>4} {symbol:<2}: A_dip skipped (no tabulated magnetic isotope)",
                                tensor.atom_index
                            ),
                        }
                    }
                }
                crate::magnetic::DipolarPart::Deferred { reason } => {
                    println!("  dipolar part A_dip: DEFERRED - {reason}");
                }
            }
        }
        if let Some(path) = &molden_save {
            // From the CONVERGED state, not from a basis reconstructed out of
            // the options: the q-vSZP contraction is a function of the
            // converged charges, so a reconstruction that lands on the EEQ-BC
            // first guess (or ignores an NN shift) writes a wavefunction that
            // was never computed -- and every self-consistency check stays
            // green. The export re-contracts what it wrote and compares the
            // overlap against the production one; the deviation is printed so
            // the proof is visible rather than merely performed.
            let export = crate::output::molden::write_molden_wavefunction_from_state(
                path,
                calculator.parameters(),
                &molecule,
                &options,
                &generated,
                orbital_analysis
                    .as_ref()
                    .expect("assigned unconditionally above"),
            )?;
            // The deviation itself is parallel-reduction noise (~1e-16) and
            // printing it every time would put an unstable number into the
            // golden output. What matters is that the export was VERIFIED --
            // it refuses rather than writing an unverified basis -- so name
            // the basis and print the number only when it is large enough to
            // be worth a reader's attention.
            println!(
                "molden: wavefunction written to {} ({})",
                path.display(),
                export.basis_source.label()
            );
            if let Some(deviation) = export.overlap_max_deviation
                && deviation > 1.0e-12
            {
                println!(
                    "  max |S_written - S_scf| = {deviation:.3e} (verified against the \
                     production overlap)"
                );
            }
        }
        if let Some(prefix) = &response_save {
            let report = crate::response::derivatives::response_derivatives(
                &calculator,
                &molecule,
                &options,
                Some(prefix.as_path()),
            )?;
            for line in &report.messages {
                println!("{line}");
            }
        }
        if run_beta && beta_request.is_none() {
            report_hyperpolarizability(&calculator, &molecule, &options, beta_step)?;
        }
        if run_hyper_raman {
            report_hyper_raman(&calculator, &molecule, &options)?;
        }
        if run_anharmonic {
            report_anharmonic(
                &calculator,
                &molecule,
                &options,
                anharm_step,
                anharm_richardson,
                anharm_route,
            )?;
        }
        if let Some(triples) = &cubic_along {
            report_cubic_along(
                &calculator,
                &molecule,
                &options,
                triples,
                pattern_file.as_deref(),
                unit,
            )?;
        }
        if let Some(quadruples) = &quartic_along {
            report_quartic_along(
                &calculator,
                &molecule,
                &options,
                quadruples,
                pattern_file.as_deref(),
                unit,
            )?;
        }
        if let Some(atoms) = &cubic_block_atoms {
            report_cubic_block(&calculator, &molecule, &options, atoms)?;
        }
        if let Some(atoms) = &quartic_block_atoms {
            report_quartic_block(&calculator, &molecule, &options, atoms)?;
        }
        if run_cubic_tensor {
            let save = cubic_tensor_save.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput(
                    "--cubic-tensor produces the full (3N)^3 tensor: pass \
                     --cubic-tensor-save PATH"
                        .to_string(),
                )
            })?;
            report_cubic_tensor(&calculator, &molecule, &options, save)?;
        }
        if run_quartic_tensor {
            let save = quartic_tensor_save.as_ref().ok_or_else(|| {
                crate::GxtbError::InvalidInput(
                    "--quartic-tensor produces the full (3N)^4 tensor: pass \
                     --quartic-tensor-save PATH"
                        .to_string(),
                )
            })?;
            report_quartic_tensor(&calculator, &molecule, &options, save)?;
        }
        if let Some(quadruples) = &quartic_cartesian {
            report_quartic_cartesian(&calculator, &molecule, &options, quadruples)?;
        }
        if band_path_spec.is_some() || run_dos {
            report_bands_and_dos(
                &generated,
                &molecule,
                primitive_cell.as_ref(),
                kpoint_grid,
                band_path_spec.as_deref(),
                band_points_per_segment.unwrap_or(crate::periodic::band_report::DEFAULT_BAND_PATH_POINTS),
                bands_save.as_deref(),
                run_dos,
                dos_broadening_ev,
                dos_points,
                dos_save.as_deref(),
            )?;
        }
        if let Some(n_states) = td_states {
            // Periodic (Γ-BvK) TD, its gradient and its Hessian run in the
            // velocity gauge; the length-gauge spectrum is molecular-only —
            // the position operator is ill-defined under PBC.
            if molecule.cell().is_some() {
                if td_spectrum.is_some() {
                    return Err(crate::GxtbError::InvalidInput(
                        "--td-spectrum uses the length-gauge oscillator strength, which is \
                         zero under PBC (position operator ill-defined); use the printed \
                         velocity-gauge f_vel instead"
                            .to_string(),
                    ));
                }
                if run_td_ecd {
                    // The library's own typed, stage-named refusal, fronted
                    // here so the message arrives before the TD solve rather
                    // than after it.
                    return Err(crate::magnetic::ecd::periodic_refusal());
                }
                println!(
                    "note: periodic TD — length-gauge transition dipoles/f are zero (position \
                     operator ill-defined under PBC); the velocity-gauge f_vel column is the \
                     meaningful oscillator strength"
                );
                // What a periodic TD list IS. The solve diagonalizes the
                // Born-von-Karman cell's own occupied-virtual space, so with a
                // k-mesh every (k, k+q) pair whose q lies on that mesh folds
                // into ONE diagonalization: the list mixes momentum transfers
                // instead of resolving them, and a state's crystal momentum is
                // not a column of this table. Saying so is the difference
                // between a supercell spectrum and an exciton dispersion.
                match kpoint_grid {
                    Some([n1, n2, n3]) => println!(
                        "note: periodic TD — these are the BORN-VON-KARMAN supercell states at \
                            the supercell Gamma point. The {n1}x{n2}x{n3} k-mesh folds every \
                            (k, k+q) pair with q on that mesh into this single diagonalization, so \
                            the list MIXES momentum transfers rather than resolving them; a per-q \
                            exciton dispersion needs the (k+q, k) band pair built explicitly"
                    ),
                    None => println!(
                        "note: periodic TD — without --kpoints this is the GAMMA-ONLY cell, so \
                            every excitation is a vertical q = 0 one of that cell and the exciton \
                            binding a larger supercell would show is absent"
                    ),
                }
            }
            let td = crate::TdOptions {
                n_states,
                method: if td_full_rpa {
                    crate::TdMethod::Rpa
                } else {
                    crate::TdMethod::Tda
                },
                spin: if td_triplets {
                    crate::TdSpin::Triplet
                } else {
                    crate::TdSpin::Singlet
                },
                tolerance: td_tolerance.unwrap_or(crate::TdOptions::default().tolerance),
                include_antisym_exchange: time_odd_exchange,
                ..crate::TdOptions::default()
            };
            // The other outputs of `--td` were refused with `--diffuse`.
            if let Some(diffuse) = &diffuse {
                let (result, gradient) = match td_gradient_state {
                    Some(state_index) => {
                        let (result, gradient) =
                            crate::response::diffuse::diffuse_excited_gradient(
                                &calculator, &molecule, &options, diffuse, &td, state_index,
                            )?;
                        (result, Some((state_index, gradient)))
                    }
                    None => (
                        crate::response::diffuse::diffuse_excitations_from_state(
                            &mut generated,
                            diffuse,
                            &td,
                            excitation_shifts.as_ref(),
                        )?,
                        None,
                    ),
                };
                print_diffuse_excitations(&result, time_odd_exchange, excitation_shifts.is_some());
                if let Some((state_index, gradient)) = &gradient {
                    print_excited_gradient(*state_index, gradient);
                }
                if let Some(path) = &shift_derivatives {
                    write_shift_derivatives(path, &result)?;
                    println!("shift derivatives written to {}", path.display());
                }
                if let Some(path) = &td_spectrum {
                    let sticks: Vec<[f64; 3]> = result
                        .states
                        .iter()
                        .map(|s| [s.omega_ev(), s.wavelength_nm(), s.oscillator_strength])
                        .collect();
                    write_td_spectrum(path, &sticks, td_broadening_ev, None)?;
                    println!("broadened spectrum written to {}", path.display());
                }
            } else {
                let (td_result, excited_gradient) = if let Some(state_index) = td_gradient_state {
                    let (td_result, gradient) = crate::excited_state_gradient(
                        &calculator,
                        &molecule,
                        &options,
                        &td,
                        state_index,
                    )?;
                    (td_result, Some((state_index, gradient)))
                } else {
                    (
                        crate::excitations_from_state(&mut generated, &options, &td)?,
                        None,
                    )
                };
                print_td_result(&td_result);
                if time_odd_exchange {
                    println!(
                        "  time-odd exchange included: A and B hold the exchange in its own index \
                         order"
                    );
                }
                if let Some((state_index, gradient)) = &excited_gradient {
                    print_excited_gradient(*state_index, gradient);
                }
                if let Some(state_index) = td_hessian_state {
                    // The Hessian solves its own SCF + TD inside
                    // `excited_state_hessian` (it needs derivative buffers the
                    // shared `generated` state does not carry), like `--td-state`
                    // does for the gradient.
                    let hessian = crate::response::excited_hessian::excited_state_hessian(
                        &calculator,
                        &molecule,
                        &options,
                        &td,
                        state_index,
                        &crate::response::ResponseSolverConfig::default(),
                    )?;
                    print_excited_hessian(
                        state_index, &td_result, &hessian, &molecule, options.electric_field,
                    )?;
                }
                // ECD: the rotatory-strength moments must be contracted against
                // the amplitudes of the state they were SOLVED from — an
                // independent SCF would be numerically identical but its orbital
                // PHASES are arbitrary, and a flipped MO phase flips the sign of
                // every amplitude it touches. The `--td-state` route solves its TD
                // inside `excited_state_gradient`, on its own SCF state, so the
                // ECD is solved once more here on `generated` rather than borrowing
                // amplitudes across two references.
                let ecd_spectrum = if run_td_ecd {
                    let ecd_options = crate::magnetic::ecd::EcdOptions::default();
                    Some(if excited_gradient.is_some() {
                        crate::magnetic::ecd::td_ecd_from_state(
                            &mut generated,
                            &options,
                            &td,
                            &ecd_options,
                        )?
                        .1
                    } else {
                        crate::magnetic::ecd::rotatory_strengths(
                            &generated,
                            &td_result,
                            td.tolerance,
                            &ecd_options,
                        )?
                    })
                } else {
                    None
                };
                if let Some(spectrum) = &ecd_spectrum {
                    print_td_ecd(spectrum);
                }
                if let (Some(path), Some(spectrum)) = (&ecd_spectrum_file, &ecd_spectrum) {
                    let low = spectrum
                        .states
                        .iter()
                        .map(|s| s.omega_ev)
                        .fold(f64::INFINITY, f64::min);
                    let high = spectrum
                        .states
                        .iter()
                        .map(|s| s.omega_ev)
                        .fold(0.0_f64, f64::max);
                    let width = cd_fwhm.unwrap_or(0.4);
                    let range = cd_range.unwrap_or([(low - 8.0 * width).max(0.0), high + 8.0 * width]);
                    let options = crate::magnetic::CdBroadening {
                        start: range[0],
                        stop: range[1],
                        points: cd_points,
                        fwhm: width,
                        profile: cd_profile.unwrap_or(crate::magnetic::CdLineShape::Gaussian),
                    };
                    let length = crate::magnetic::broaden_ecd(
                        spectrum,
                        crate::magnetic::EcdGauge::Length,
                        &options,
                    )?;
                    let velocity = crate::magnetic::broaden_ecd(
                        spectrum,
                        crate::magnetic::EcdGauge::Velocity,
                        &options,
                    )?;
                    write_continuous_cd(path, &length, Some(&velocity))?;
                    println!("continuous ECD spectrum written to {}", path.display());
                }
                if let Some(path) = &td_spectrum {
                    let sticks: Vec<[f64; 3]> = td_result
                        .states
                        .iter()
                        .map(|s| [s.omega_ev(), s.wavelength_nm(), s.oscillator_strength])
                        .collect();
                    write_td_spectrum(path, &sticks, td_broadening_ev, ecd_spectrum.as_ref())?;
                    println!("broadened spectrum written to {}", path.display());
                }
            }
        } else if td_gradient_state.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--td-state requires --td N".to_string(),
            ));
        } else if td_hessian_state.is_some() {
            return Err(crate::GxtbError::InvalidInput(
                "--td-hessian requires --td N".to_string(),
            ));
        }
        if run_polarizability {
            if molecule.cell().is_some() {
                // NOT "a planned upgrade": the periodic electric-field response landed and ships the
                // periodic dielectric response. What is refused here is the
                // MOLECULAR object — the position-operator RHS — which stays
                // ill-defined under PBC however much machinery is added around
                // it. So the refusal names the periodic observable that does
                // exist rather than describing a shipped capability as future
                // work, which is how a user concludes a feature is missing.
                return Err(crate::GxtbError::InvalidInput(
                    "--polarizability uses the position-operator RHS (−F·r), which is \
                     ill-defined under PBC and stays so. The periodic dielectric response \
                     IS available: --dielectric-tensor (the full ε∞ tensor) or \
                     --static-dielectric, both built on the d/dk covariant derivative \
                     rather than on r"
                        .to_string(),
                ));
            }
            if let Some(diffuse) = &diffuse {
                print_diffuse_polarizability(
                    &crate::response::diffuse::diffuse_polarizability_from_state(
                        &mut generated,
                        diffuse,
                    )?,
                );
            } else {
                let alpha = crate::static_polarizability_from_state(&mut generated, &options)?;
                print_static_polarizability(&alpha);
            }
        }
        if let Some(omegas) = &alpha_omegas {
            report_dynamic_polarizability(
                &mut generated,
                &options,
                omegas,
                alpha_damping,
                time_odd_exchange,
            )?;
        }
        lanczos.report(&mut generated, &options, time_odd_exchange)?;
        if let Some((frequencies, beta_options)) = &beta_request {
            report_dynamic_beta(&mut generated, &options, frequencies, beta_options)?;
        }
        if let Some((frequencies, gamma_options)) = &gamma_request {
            report_gamma(
                &mut generated,
                &options,
                frequencies,
                gamma_options,
            )?;
        }
        if run_magnetizability {
            // design §8.2 (the imaginary response and magnetizability): the imaginary CPSCF on the pair-midpoint
            // (Peierls) Hamiltonian, with the declared T^mag extension - the
            // same Hamiltonian `--bfield` converges, so the two reports are
            // statements about one model.
            let mut chi = crate::magnetic::magnetizability(
                &generated,
                &options,
                crate::magnetic::MagneticModel::LondonPhasePlusTmag,
                crate::magnetic::ExchangeAntisym::TracePairing,
            )?;
            crate::magnetic::add_restoring_magnetizability(
                &calculator,
                &molecule,
                &options,
                &mut chi,
            )?;
            let iso = (chi.chi[0][0] + chi.chi[1][1] + chi.chi[2][2]) / 3.0;
            println!(
                "magnetizability chi (a.u.; gauge origin {:+.4} {:+.4} {:+.4} bohr) [experimental]:",
                chi.gauge_origin[0], chi.gauge_origin[1], chi.gauge_origin[2]
            );
            match chi.reference {
                crate::magnetic::MagnetizabilityReference::Restricted => {
                    println!("  reference: closed shell (one imaginary CPSCF, f = 2)");
                }
                crate::magnetic::MagnetizabilityReference::Unrestricted {
                    alpha_electrons,
                    beta_electrons,
                } => {
                    println!(
                        "  reference: collinear open shell (N_alpha = {alpha_electrons}, N_beta = \
                         {beta_electrons}; the imaginary CPSCF solved per spin, spin-Zeeman \
                         excluded)"
                    );
                }
            }
            for row in 0..3 {
                println!(
                    "  {:+.6e} {:+.6e} {:+.6e}",
                    chi.chi[row][0], chi.chi[row][1], chi.chi[row][2]
                );
            }
            println!(
                "  isotropic: {iso:+.6e} a.u. = {:+.6e} cm^3/mol",
                iso * crate::magnetic::CM3_PER_MOL_PER_AU
            );
            println!(
                "  symmetry residual |chi_ab - chi_ba|: {:.3e} (measured, never symmetrized)",
                chi.symmetry_residual()
            );
            for line in &chi.warnings {
                println!("{line}");
            }
            if !chi.converged {
                println!(
                    "WARNING [cpscf] the magnetizability response did not converge; the tensor \
                     above is reported with converged = false"
                );
            }
        }
        if run_magnetizability_gradient {
            report_magnetizability_gradient(&calculator, &generated, &molecule)?;
        }
        if run_spin_susceptibility {
            report_spin_susceptibility(&mut generated, &options, &molecule)?;
        }
        if run_hypermagnetizability {
            let result = crate::magnetic::hypermagnetizability(
                &mut generated,
                &options,
                crate::magnetic::MagneticModel::LondonPhasePlusTmag,
            )?;
            println!(
                "pure magnetic hypermagnetizability X(B,B,B,B) = -d^4E/dB^4 / Gaussian a.u. [experimental]:"
            );
            println!(
                "  route: {}; reference: {:?}",
                result.route, result.reference
            );
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        for d in 0..3 {
                            println!("  X[{a},{b},{c},{d}] = {:+.12e}", result.tensor[a][b][c][d]);
                        }
                    }
                }
            }
            println!(
                "  isotropic average: {:+.12e}; max abs: {:.12e}",
                result.isotropic_average, result.max_abs
            );
            println!(
                "  directional reconstruction residual: {:.3e}; max CPSCF residual: {:.3e}; solves: {}; converged: {}",
                result.reconstruction_residual,
                result.max_cg_residual,
                result.solve_count,
                result.converged
            );
            for warning in &result.warnings {
                println!("{warning}");
            }
        }
        if run_pauli_susceptibility {
            report_pauli_susceptibility(&mut generated, &options)?;
        }
        if run_cotton_mouton {
            report_cotton_mouton(&mut generated, &options, cotton_mouton_temperature, cotton_mouton_iterations)?;
        }
        if run_magnon {
            report_magnon(&mut generated, &molecule)?;
        }
        roks.report(
            &calculator,
            &molecule,
            periodic_roks_input.as_ref(),
            &options,
            nn_model_loaded.as_ref(),
        )?;
        gks.report(&calculator, &molecule, &options, soc_zeta_model.as_ref())?;
        if let Some(n_states) = mrsf_states {
            report_mrsf(
                &calculator,
                &molecule,
                &options,
                &MrsfFlags {
                    n_states,
                    kernel: mrsf_kernel.as_deref(),
                    coupling: mrsf_coupling.as_deref(),
                    state: mrsf_state.as_deref(),
                    hessian: mrsf_hessian.as_deref(),
                },
            )?;
        }
        if run_spin_orbit {
            if let Some(model) = &soc_zeta_model {
                report_spin_orbit(&mut generated, model)?;
            }
        }
        if run_g_tensor {
            if let Some(model) = &soc_zeta_model {
                report_g_tensor(&generated, &options, model)?;
            }
        }
        if run_magnetoelectric {
            if let Some(model) = &soc_zeta_model {
                report_magnetoelectric(&mut generated, &options, model)?;
            }
        }
        if let Some(omegas) = &moke_omegas {
            if let Some(model) = &soc_zeta_model {
                report_magneto_optical(&mut generated, &options, model, omegas)?;
            }
        }
        if let Some(omegas) = &spinor_alpha_omegas {
            if let Some(model) = &soc_zeta_model {
                report_spinor_polarizability(&mut generated, &options, model, omegas)?;
            }
        }
        if let Some(omegas) = &optical_activity_omegas {
            report_optical_activity(
                &mut generated,
                &options,
                omegas,
                optical_activity_origin.unwrap_or([0.0, 0.0, 0.0]),
            )?;
        }
        if let Some(request) = &mcd_request {
            report_mcd(&mut generated, request)?;
        }
        if let Some(request) = &giao_ecd_request {
            use crate::magnetic::field::LondonPhaseModel;
            let phase = if ecd_full_phase {
                LondonPhaseModel::FullOperator
            } else {
                LondonPhaseModel::PairMidpoint
            };
            report_giao_ecd(&mut generated, request, phase)?;
        }
        if let Some(omega) = roa_omega {
            report_roa(
                &calculator,
                &molecule,
                &options,
                omega,
                optical_activity_origin.unwrap_or([0.0, 0.0, 0.0]),
            )?;
        }
        if let Some((site_a, site_b)) = &heisenberg_sites {
            report_broken_symmetry_exchange(
                &calculator,
                &molecule,
                &options,
                site_a,
                site_b,
                heisenberg_unpaired,
            )?;
        }
        if let (Some(fraction), Some(primitive), Some(factors)) =
            (spin_spiral, spiral_primitive.as_ref(), spiral_factors)
        {
            report_spin_spiral(
                &mut generated,
                primitive,
                fraction,
                factors,
                spiral_cone_degrees,
                soc_zeta_model.as_ref(),
                run_dmi,
            )?;
        }
        if let (Some(axes), Some(model)) = (anisotropy_axes.as_ref(), soc_zeta_model.as_ref()) {
            report_anisotropy(&mut generated, model, axes)?;
        }
        if run_spin_couplings {
            report_spin_couplings(&calculator, &mut generated, &options, &molecule)?;
        }
        if run_nmr_shielding {
            let result = report_nmr_shieldings(&calculator, &generated, &options, &molecule)?;
            if let Some(path) = &nmr_spectrum {
                write_nmr_spectrum(
                    path,
                    &result,
                    &molecule,
                    nmr_broadening_ppm,
                    &nmr_reference,
                    nmr_range,
                    nmr_points,
                    nmr_element,
                )?;
                println!("NMR spectrum written to {}", path.display());
            }
        }
        if run_j_couplings {
            report_j_couplings(&calculator, &mut generated, &options, &molecule)?;
        }
        if run_stability {
            report_stability(
                &mut generated,
                &options,
                stabilization.as_ref().map(|(report, _)| report),
                run_opt,
            )?;
        }
        result
    } else {
        let state = ElectronicState::neutral(&molecule);
        calculator.calculate(&molecule, &state)?
    };

    println!("gxtb-rs explicit energy report");
    println!("unit.energy = Eh");
    println!("unit.gradient = Eh/bohr");
    println!("atoms = {}", molecule.len());
    println!("charge = {}", molecule.total_charge());
    println!("multiplicity = {}", molecule.spin_multiplicity());
    if let Some(cell) = molecule.cell() {
        println!("periodic = true (Γ-point BvK unless --kpoints)");
        let vectors = cell.vectors();
        for (index, row) in vectors.iter().enumerate() {
            println!(
                "cell.a{} = {:>16.10} {:>16.10} {:>16.10} bohr",
                index + 1,
                row[0],
                row[1],
                row[2]
            );
        }
        println!("cell.volume = {:.10} bohr^3", cell.volume());
        match &stack_report {
            // The slab/chain report starts with its own `periodicity =` line.
            Some(report) => println!("{report}"),
            None => println!(
                "periodicity = {} ({}: {} periodic axes)",
                cell.periodicity(),
                cell.periodicity().kind_label(),
                cell.periodicity().dimension()
            ),
        }
    }
    println!("increment = {:.12}", result.energy.increment);
    println!("repulsion = {:.12}", result.energy.repulsion);
    println!("eht_h0 = {:.12}", result.energy.eht_h0);
    println!("acp = {:.12}", result.energy.acp);
    println!(
        "first_order_charge = {:.12}",
        result.energy.first_order_charge
    );
    println!(
        "second_order_charge = {:.12}",
        result.energy.second_order_charge
    );
    println!("aes_multipole = {:.12}", result.energy.aes_multipole);
    println!("spin = {:.12}", result.energy.spin);
    println!(
        "third_order_charge = {:.12}",
        result.energy.third_order_charge
    );
    println!(
        "fourth_order_charge = {:.12}",
        result.energy.fourth_order_charge
    );
    println!("fock_mfx = {:.12}", result.energy.fock_mfx);
    println!("onsite_ofx = {:.12}", result.energy.onsite_ofx);
    println!("onsite_vsh = {:.12}", result.energy.onsite_vsh);
    println!("d4srev = {:.12}", result.energy.d4srev);
    println!("dispersion = {:.12}", result.energy.dispersion);
    println!("external_field = {:.12}", result.energy.external_field);
    if result.energy.magnetic_orbital != 0.0 {
        println!("magnetic_orbital = {:.12}", result.energy.magnetic_orbital);
    }
    // The finite-`B` OPEN-SHELL Zeeman coupling `g_e mu_B B.S`, printed only
    // when there is one, so every other run's output is byte-identical to
    // before the slot existed. It is NOT optional to print when it is
    // non-zero: `total` includes it, and a per-term list that does not sum to
    // the total it sits under is a report that cannot be checked. (Measured on
    // the CH3 radical at |B| = 1.23 a.u.: the printed terms were short by
    // exactly 4.503606801e-3 Eh before this line existed.)
    if result.energy.spin_zeeman != 0.0 {
        println!("spin_zeeman = {:.12}", result.energy.spin_zeeman);
    }
    // Printed only when a solvent was requested, so gas-phase output is
    // byte-identical to before the feature existed. The kcal/mol restatement is
    // there because solvation free energies are quoted in kcal/mol everywhere
    // in the literature, and a reader comparing to one should not have to
    // convert by hand.
    if result.energy.nn_density != 0.0 {
        println!("nn_density = {:.12}", result.energy.nn_density);
    }
    if result.energy.solvation != 0.0 {
        println!(
            "solvation = {:.12}   ({:.3} kcal/mol)",
            result.energy.solvation,
            result.energy.solvation * 627.50947428
        );
    }
    println!("total = {:.12}", result.energy.total());
    // Printed only when it differs from `total`, so the default (kt = 0) output
    // is byte-identical to before and a reader never has to wonder which of two
    // identical numbers to quote.
    if result.energy.electronic_entropy != 0.0 {
        println!(
            "electronic_entropy = {:.12}",
            result.energy.electronic_entropy
        );
        println!("free_energy = {:.12}", result.energy.free_energy());
    }
    println!();
    const AU_TO_DEBYE: f64 = 2.541_746_473;
    match result.dipole {
        Some(dipole) => {
            let dipole_norm =
                (dipole[0] * dipole[0] + dipole[1] * dipole[1] + dipole[2] * dipole[2]).sqrt();
            if !multipole_lines.is_empty() {
                println!(
                    "molecular multipoles (primitive Cartesian, origin = centre of mass at \
                     {:.6} {:.6} {:.6} bohr):",
                    multipole_origin[0], multipole_origin[1], multipole_origin[2]
                );
            }
            println!(
                "dipole_au = {:>14.6} {:>14.6} {:>14.6}  |mu| = {:.6} au ({:.6} D)",
                dipole[0],
                dipole[1],
                dipole[2],
                dipole_norm,
                dipole_norm * AU_TO_DEBYE
            );
            if molecule.total_charge() != 0 {
                println!(
                    "dipole_au_origin = 0 0 0 bohr (model charge and AES atomic dipoles; a translation d adds total_charge*d)"
                );
            }
        }
        // A cell has no `Σ q_A r_A`: the position operator is `i ∂/∂k` on the
        // BvK torus, and the home-cell sum changes when a basis atom is
        // written one lattice vector away — the same crystal, a different
        // number (measured: 8.460008 vs 4.884388 a.u. on NaCl at a = 5.6 Å,
        // with the energy and the stress identical to every printed digit).
        // The line names the objects that DO exist rather than going silent.
        None if molecule.cell().is_none() => {
            println!("dipole_au = (not available: see the warning above)");
        }
        None => {
            println!(
                "dipole_au = (not a property of a cell: Sum q_A r_A is the position operator, \
                 which under PBC is i d/dk. The macroscopic polarization is \
                 --berry-polarization, modulo its quantum; the per-atom response is \
                 --born-charges. A slab's vacuum-axis dipole and the tin-foil term it feeds \
                 are in the stack report under --scf-verbose)"
            );
        }
    }
    for line in &multipole_lines {
        println!("{line}");
    }
    println!();
    if let Some(gradient) = result.cartesian_gradient() {
        println!("gradient");
        for (idx, grad) in gradient.iter().enumerate() {
            println!(
                "{:>4} {:>18.10e} {:>18.10e} {:>18.10e}",
                idx + 1,
                grad[0],
                grad[1],
                grad[2]
            );
        }
    } else {
        println!("gradient = unavailable (derivative buffers omitted)");
    }

    if let Some(stress) = stress_output {
        // Atomic pressure unit: 1 Eh/bohr³ = 2.9421026e13 Pa.
        const EH_PER_BOHR3_TO_GPA: f64 = 29_421.026_486;
        println!();
        println!(
            "stress tensor / Eh*bohr^-3 (sigma_ab = (1/V) dE/deps_ab, {})",
            if nn_model_loaded.is_some() {
                "of the NN-xTB energy, shifts included"
            } else {
                "analytic single-SCF; FD fallback for partial open-shell exchange"
            }
        );
        for row in &stress {
            println!("  {:>18.10e} {:>18.10e} {:>18.10e}", row[0], row[1], row[2]);
        }
        let trace = stress[0][0] + stress[1][1] + stress[2][2];
        println!(
            "pressure = {:.6} GPa (p = -tr(sigma)/3)",
            -trace / 3.0 * EH_PER_BOHR3_TO_GPA
        );
        // A vacuum axis is not a cell degree of freedom, so the components
        // along it are NOT a lattice property and the 1/V normalization
        // divides by a volume that is mostly vacuum. The number printed is
        // still the exact affine-strain derivative of the computed energy
        // (that is what --stress is defined as), but saying so here is the
        // difference between a caveat in --help and a caveat where the
        // number is read. See periodic/THEORY.md §13.4.
        if let Some(cell) = molecule.cell().filter(|cell| !cell.is_bulk()) {
            let periodicity = cell.periodicity();
            let vacuum = periodicity
                .vacuum_axes()
                .iter()
                .map(|axis| format!("a{}", axis + 1))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "note: this is a {} (pbc {periodicity}), so this tensor is NOT a lattice \
                 property in full. Components along {vacuum} (non-periodic) are the affine \
                 virial there, and V = {:.1} bohr^3 includes the vacuum, which scales EVERY \
                 component: read the periodic block only, and renormalize it per area (slab) / \
                 per length (chain) yourself",
                periodicity.kind_label(),
                cell.volume()
            );
        }
    }

    if let Some(analysis) = &orbital_analysis {
        const EH_TO_EV: f64 = 27.211_386_245_988;
        println!();
        let print_channel = |label: &str, set: &crate::OrbitalSet| {
            if let Some(energy) = set.homo_energy() {
                println!("homo{label} = {energy:.8} Eh ({:.4} eV)", energy * EH_TO_EV);
            }
            if let Some(energy) = set.lumo_energy() {
                println!("lumo{label} = {energy:.8} Eh ({:.4} eV)", energy * EH_TO_EV);
            }
            if let Some(gap) = set.homo_lumo_gap() {
                println!(
                    "homo_lumo_gap{label} = {gap:.8} Eh ({:.4} eV)",
                    gap * EH_TO_EV
                );
            }
        };
        if let Some(set) = &analysis.restricted {
            print_channel("", set);
        }
        if let Some(set) = &analysis.alpha {
            print_channel("_alpha", set);
        }
        if let Some(set) = &analysis.beta {
            print_channel("_beta", set);
        }
        if analysis.restricted.is_none()
            && let Some(gap) = analysis.homo_lumo_gap()
        {
            println!(
                "homo_lumo_gap = {gap:.8} Eh ({:.4} eV)  (min lumo - max homo over spins)",
                gap * EH_TO_EV
            );
        }
        if print_orbitals {
            let print_table = |label: &str, set: &crate::OrbitalSet| {
                println!();
                println!("orbital energies{label} (Eh; occ)");
                for (index, (energy, occupation)) in
                    set.energies.iter().zip(&set.occupations).enumerate()
                {
                    println!("{:>5} {:>16.8} {:>5.2}", index + 1, energy, occupation);
                }
            };
            if let Some(set) = &analysis.restricted {
                print_table("", set);
            }
            if let Some(set) = &analysis.alpha {
                print_table(" (alpha)", set);
            }
            if let Some(set) = &analysis.beta {
                print_table(" (beta)", set);
            }
        }
    }

    crate::profiler::print_profile_report();

    Ok(())
}

fn optimization_termination(
    converged: bool,
    iterations: usize,
    limit: usize,
    history: &[crate::LbfgsIteration],
) -> &'static str {
    if converged {
        "force/stress convergence criteria satisfied"
    } else if history
        .last()
        .is_some_and(|point| point.step_norm <= 1.0e-10)
    {
        "line search or displacement stagnation; convergence criteria not satisfied"
    } else if iterations >= limit {
        "iteration limit reached; convergence criteria not satisfied"
    } else {
        "convergence criteria not satisfied"
    }
}

struct TrajectoryWriter {
    writer: BufWriter<std::fs::File>,
}

impl TrajectoryWriter {
    fn create(path: impl AsRef<Path>) -> crate::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            writer: BufWriter::new(std::fs::File::create(path)?),
        })
    }

    fn write_frame(
        &mut self,
        iteration: &crate::LbfgsIteration,
        molecule: &Molecule,
        gradient: &[[f64; 3]],
    ) -> crate::Result<()> {
        self.writer.write_all(
            xyz_frame(
                molecule,
                &format!(
                    "iteration={} energy={:.12} gradient_rms={:.12e} max_grad_component={:.12e} max_grad_norm={:.12e} step_norm={:.12e} unit=angstrom",
                    iteration.iteration,
                    iteration.energy,
                    iteration.gradient_rms,
                    crate::max_gradient_component(gradient),
                    crate::max_gradient_norm(gradient),
                    iteration.step_norm,
                ),
            )
            .as_bytes(),
        )?;
        // Persist each accepted point so interrupted calculations retain
        // their energy/force history instead of an empty buffered trajectory.
        self.writer.flush()?;
        Ok(())
    }

    fn flush(&mut self) -> crate::Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

fn write_optimized_xyz(
    path: impl AsRef<Path>,
    molecule: &Molecule,
    energy: f64,
    converged: bool,
    iterations: usize,
    gradient: &[[f64; 3]],
) -> crate::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        xyz_frame(
            molecule,
            &format!(
                "optimized by gxtb-rs (L-BFGS) converged={} iterations={} energy={:.12} max_grad_component={:.12e} max_grad_norm={:.12e} unit=angstrom",
                converged,
                iterations,
                energy,
                crate::max_gradient_component(gradient),
                crate::max_gradient_norm(gradient),
            ),
        ),
    )?;
    Ok(())
}

fn xyz_frame(molecule: &Molecule, comment: &str) -> String {
    // Periodic cells round-trip through the extended-XYZ comment (ASE row
    // vectors in Å, same convention the reader parses).
    let comment = match molecule.cell() {
        Some(cell) => {
            let v = cell.vectors();
            let mut lattice = String::from("Lattice=\"");
            for (index, row) in v.iter().enumerate() {
                for (axis, value) in row.iter().enumerate() {
                    if index + axis > 0 {
                        lattice.push(' ');
                    }
                    lattice.push_str(&format!(
                        "{:.10}",
                        value / crate::molecule::BOHR_PER_ANGSTROM
                    ));
                }
            }
            lattice.push_str(&format!("\" pbc=\"{}\" ", cell.periodicity()));
            lattice.push_str(comment);
            lattice
        }
        None => comment.to_string(),
    };
    let mut text = format!("{}\n{}\n", molecule.len(), comment);
    for atom in molecule.atoms() {
        text.push_str(&format!(
            "{:<2} {:>16.10} {:>16.10} {:>16.10}\n",
            crate::molecule::element_symbol(atom.atomic_number).unwrap_or("X"),
            atom.position[0] / crate::molecule::BOHR_PER_ANGSTROM,
            atom.position[1] / crate::molecule::BOHR_PER_ANGSTROM,
            atom.position[2] / crate::molecule::BOHR_PER_ANGSTROM,
        ));
    }
    text
}

fn print_td_result(result: &crate::TdResult) {
    let method = match result.method {
        crate::TdMethod::Tda => "TDA",
        crate::TdMethod::Rpa => "RPA",
    };
    let spin = if result.unrestricted {
        "UHF (M_s-conserving)"
    } else {
        match result.spin {
            crate::TdSpin::Singlet => "singlet",
            crate::TdSpin::Triplet => "triplet",
        }
    };
    println!(
        "TD-g-xTB {method} {spin} excitations ({} states, {} kernel applications, \
         residual {:.1e}):",
        result.states.len(),
        result.matvec_count,
        result.max_residual
    );
    println!(
        "{:>6} {:>12} {:>9} {:>9} {:>10} {:>10}  dominant",
        "state", "E/Eh", "E/eV", "nm", "f(len)", "f(vel)"
    );
    for (k, state) in result.states.iter().enumerate() {
        let dominant: Vec<String> = state
            .dominant
            .iter()
            .take(3)
            .map(|t| {
                let channel = match t.channel {
                    crate::SpinChannel::Restricted => "",
                    crate::SpinChannel::Alpha => "a",
                    crate::SpinChannel::Beta => "b",
                };
                format!("{}->{}{} ({:+.2})", t.from, t.to, channel, t.amplitude)
            })
            .collect();
        println!(
            "{:>6} {:>12.6} {:>9.3} {:>9.1} {:>10.5} {:>10.5}  {}",
            k + 1,
            state.omega,
            state.omega_ev(),
            state.wavelength_nm(),
            state.oscillator_strength,
            state.oscillator_strength_velocity,
            dominant.join(", ")
        );
    }
}

fn print_excited_gradient(
    state_index: usize,
    gradient: &crate::ExcitedStateGradient,
) {
    let omega = gradient.excitation_energy;
    println!(
        "excited-state analytic gradient (state {}, omega = {:.6} Eh, Z residual {:.1e}):",
        state_index + 1,
        omega,
        gradient.z_residual
    );
    println!("  d(omega)/dR / Eh*bohr^-1:");
    for (atom, row) in gradient.excitation_gradient.iter().enumerate() {
        println!(
            "    {atom:>3} {:>14.8} {:>14.8} {:>14.8}",
            row[0], row[1], row[2]
        );
    }
    println!("  total excited-state gradient (ground + d(omega)/dR) / Eh*bohr^-1:");
    for (atom, row) in gradient.total_gradient.iter().enumerate() {
        println!(
            "    {atom:>3} {:>14.8} {:>14.8} {:>14.8}",
            row[0], row[1], row[2]
        );
    }
}

/// The excited-state Hessian table (`--td-hessian`): `d²ω` and the
/// excited-state PES Hessian with its Eckart-projected frequencies.
fn print_excited_hessian(
    state_index: usize,
    td_result: &crate::TdResult,
    hessian: &crate::response::excited_hessian::ExcitedStateHessian,
    molecule: &Molecule,
    electric_field: Option<[f64; 3]>,
) -> crate::Result<()> {
    let omega = td_result.states[state_index].omega;
    println!(
        "excited-state analytic Hessian (state {}, omega = {:.6} Eh) [experimental]:",
        state_index + 1,
        omega,
    );
    println!(
        "  permutation asymmetry |H_ab - H_ba| / max |H| = {:.3e} (measured, never symmetrized)",
        hessian.permutation_asymmetry
    );
    println!(
        "  Brillouin residual max |F^b_vo| = {:.3e}, amplitude orthogonality max |X^T X^b| = {:.3e}",
        hessian.brillouin_residual, hessian.amplitude_orthogonality
    );
    let frequencies =
        crate::response::excited_hessian::excited_state_frequencies_in_field(
            hessian, molecule, electric_field,
        )?;
    println!("  excited-state harmonic frequencies / cm^-1 (projected modes):");
    println!(
        "    {}",
        frequencies
            .projected_cm
            .iter()
            .map(|f| format!("{f:12.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  max response residual {:.3e}, converged {}",
        hessian.max_residual, hessian.converged
    );
    for line in &hessian.warnings {
        println!("{line}");
    }
    if !hessian.converged {
        println!(
            "WARNING [cpscf] an excited-state Hessian response solve did not converge; every \
             number above inherits that verdict"
        );
    }
    Ok(())
}

/// The ECD table (`--td-ecd`): one row per TD state, `R` in the unit other
/// programs print (10^-40 esu^2 cm^2) beside the length-gauge `f`.
fn print_td_ecd(spectrum: &crate::magnetic::EcdSpectrum) {
    for line in &spectrum.messages {
        println!("{line}");
    }
    println!(
        "ECD rotatory strengths (gauge origin ({:.4}, {:.4}, {:.4}) bohr; TD residual {:.1e}, \
         converged {}):",
        spectrum.origin[0],
        spectrum.origin[1],
        spectrum.origin[2],
        spectrum.max_residual,
        spectrum.converged
    );
    println!(
        "{:>6} {:>9} {:>9} {:>14} {:>14} {:>10} {:>10}",
        "state", "E/eV", "nm", "R(len)/1e-40", "R(vel)/1e-40", "f(len)", "vel/len"
    );
    for (k, state) in spectrum.states.iter().enumerate() {
        let ratio = match state.gauge_ratio {
            Some(value) => format!("{value:+.3}"),
            None => "-".to_string(),
        };
        println!(
            "{:>6} {:>9.3} {:>9.1} {:>14.5} {:>14.5} {:>10.5} {:>10}",
            k + 1,
            state.omega_ev,
            state.wavelength_nm,
            state.rotatory_length_cgs,
            state.rotatory_velocity_cgs,
            state.oscillator_strength,
            ratio
        );
    }
    println!(
        "  sum_n R_n(length) = {:+.6e} a.u. ({:+.5} in 1e-40 cgs), max|R_n| = {:.6e} a.u.; \
         units: 1 a.u. of R (m = -L/2c) = {:.4} x 1e-40 esu^2 cm^2",
        spectrum.sum_rotatory_length,
        spectrum.sum_rotatory_length * crate::magnetic::ROTATORY_AU_TO_CGS_1E40,
        spectrum.max_abs_rotatory_length,
        crate::magnetic::ROTATORY_AU_TO_CGS_1E40
    );
    println!(
        "  [experimental] the length/velocity ratio is a BASIS diagnostic (the two gauges \
         agree only in a complete basis), never a gate"
    );
}

fn write_continuous_cd(
    path: &Path,
    curve: &crate::magnetic::ContinuousCdSpectrum,
    velocity: Option<&crate::magnetic::ContinuousCdSpectrum>,
) -> crate::Result<()> {
    let mut text = format!(
        "# Circular dichroism: unit-area {} profile, FWHM={} {}\n# Delta_epsilon(x)=C*x*sum_n R_n*g(x-x_n); R in 10^-40 esu^2 cm^2\n# Signed strengths; no clipping or curve rescaling; finite grid truncates tails\n# converged={:?}\n",
        curve.broadening.profile.name(),
        curve.broadening.fwhm,
        curve.axis.unit(),
        curve.converged
    );
    for warning in &curve.warnings {
        text.push_str(&format!("# {warning}\n"));
    }
    text.push_str(&format!(
        "# {},rotatory_density_1e40_per_axis,delta_epsilon_L_mol_cm",
        curve.axis.unit()
    ));
    if velocity.is_some() {
        text.push_str(",rotatory_density_velocity,delta_epsilon_velocity_L_mol_cm");
    }
    text.push('\n');
    for i in 0..curve.grid.len() {
        text.push_str(&format!(
            "{:.12e},{:.12e},{:.12e}",
            curve.grid[i], curve.rotatory_density[i], curve.delta_epsilon[i]
        ));
        if let Some(v) = velocity {
            text.push_str(&format!(
                ",{:.12e},{:.12e}",
                v.rotatory_density[i], v.delta_epsilon[i]
            ));
        }
        text.push('\n');
    }
    std::fs::write(path, text).map_err(|e| {
        crate::GxtbError::InvalidInput(format!("cannot write CD spectrum {}: {e}", path.display()))
    })
}

/// Stick spectrum + Gaussian-broadened UV-Vis data (two-column grid), a.u.
/// oscillator strengths against energies in eV.
///
/// With an ECD spectrum (`--td-ecd`) two more stick columns and two more grid
/// columns are written. **Broadening convention, stated once**: every curve is
/// the SAME unit-height Gaussian sum the `f` column has always used,
///
/// ```text
///   I(E) = Σ_n A_n · exp( −(E − E_n)² / (2σ²) ),   σ = --td-broadening (eV)
/// ```
///
/// with `A_n = f_n` for the absorption column and `A_n = R_n` in 10⁻⁴⁰ esu²cm²
/// for the two ECD columns. It is therefore an `R`-WEIGHTED GAUSSIAN, NOT the
/// molar `Δε` in L mol⁻¹ cm⁻¹: that quantity is
/// `Δε(Ẽ) = (1/(2.296e-39 √π Δ)) Σ_n Ẽ_n R_n exp(−((Ẽ−Ẽ_n)/Δ)²)` on a cm⁻¹
/// abscissa with a 1/e half-width, and silently printing this column under
/// that name would be off by both a prefactor and an abscissa.
/// `sticks` holds the energy (eV), the wavelength (nm) and the length-gauge
/// oscillator strength of each state, lowest first.
fn write_td_spectrum(
    path: &Path,
    sticks: &[[f64; 3]],
    sigma_ev: f64,
    ecd: Option<&crate::magnetic::EcdSpectrum>,
) -> crate::Result<()> {
    let sigma = sigma_ev.max(1.0e-3);
    let mut out = String::new();
    out.push_str(&format!(
        "# TD-g-xTB spectrum ({} states); Gaussian broadening sigma = {sigma} eV\n",
        sticks.len()
    ));
    if ecd.is_some() {
        out.push_str(
            "# ECD columns: R in 10^-40 esu^2 cm^2; the curve is the SAME unit-height\n\
             # Gaussian sum as f (sum_n R_n exp(-(E-E_n)^2/(2 sigma^2))), NOT the molar\n\
             # Delta-epsilon in L/mol/cm (that needs the 1/(2.296e-39 sqrt(pi) Delta)\n\
             # prefactor, an E_n weight and a cm^-1 abscissa)\n",
        );
        out.push_str("# sticks: state  E/eV  nm  f(length)  R_length  R_velocity\n");
    } else {
        out.push_str("# sticks: state  E/eV  nm  f(length)\n");
    }
    for (k, [energy, wavelength, strength]) in sticks.iter().enumerate() {
        out.push_str(&format!(
            "# stick {} {energy:.6} {wavelength:.2} {strength:.6}",
            k + 1
        ));
        match ecd.and_then(|spectrum| spectrum.states.get(k)) {
            Some(ecd_state) => out.push_str(&format!(
                " {:.6e} {:.6e}\n",
                ecd_state.rotatory_length_cgs, ecd_state.rotatory_velocity_cgs
            )),
            None => out.push('\n'),
        }
    }
    let e_min = sticks.first().map_or(0.0, |stick| stick[0]);
    let e_max = sticks.last().map_or(1.0, |stick| stick[0]);
    let start = (e_min - 3.0 * sigma).max(0.0);
    let stop = e_max + 3.0 * sigma;
    let points = 400usize;
    if ecd.is_some() {
        out.push_str(
            "# grid: E/eV  intensity (sum_n f_n * exp(-(E-E_n)^2 / (2 sigma^2)))  \
             ecd_length  ecd_velocity\n",
        );
    } else {
        out.push_str("# grid: E/eV  intensity (sum_n f_n * exp(-(E-E_n)^2 / (2 sigma^2)))\n");
    }
    for p in 0..=points {
        let energy = start + (stop - start) * p as f64 / points as f64;
        let weight = |center: f64| {
            let delta = energy - center;
            (-delta * delta / (2.0 * sigma * sigma)).exp()
        };
        let intensity: f64 = sticks
            .iter()
            .map(|[center, _, strength]| strength * weight(*center))
            .sum();
        out.push_str(&format!("{energy:.4} {intensity:.6e}"));
        match ecd {
            Some(spectrum) => {
                let mut ecd_length = 0.0;
                let mut ecd_velocity = 0.0;
                for state in &spectrum.states {
                    let w = weight(state.omega_ev);
                    ecd_length += state.rotatory_length_cgs * w;
                    ecd_velocity += state.rotatory_velocity_cgs * w;
                }
                out.push_str(&format!(" {ecd_length:.6e} {ecd_velocity:.6e}\n"));
            }
            None => out.push('\n'),
        }
    }
    std::fs::write(path, out).map_err(|e| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write --td-spectrum {}: {e}",
            path.display()
        ))
    })
}

fn print_vibrational_table(vib: &crate::VibrationalAnalysis) {
    let has_ir = vib.apt.is_some();
    let has_raman = vib.dalpha_dr.is_some();
    let mut header = String::from("  mode   freq/cm^-1");
    if has_ir {
        header.push_str("   IR km/mol");
    }
    if has_raman {
        header.push_str("   Raman A^4/amu   depol");
    }
    println!(
        "vibrational modes (all 3N; rows marked (rigid-body) are the PROJECTED \
         translations/rotations, exactly zero by construction):"
    );
    println!("{header}");
    for (index, mode) in vib.modes.iter().enumerate() {
        let mut row = format!("  {:>4} {:>12.2}", index + 1, mode.frequency_cm);
        if let Some(ir) = mode.ir_intensity_km_mol {
            row.push_str(&format!(" {ir:>11.3}"));
        }
        if let Some(activity) = mode.raman_activity_a4_amu {
            row.push_str(&format!(" {activity:>15.4}"));
        }
        if let Some(depol) = mode.raman_depolarization {
            row.push_str(&format!(" {depol:>7.3}"));
        }
        // Flagged, not inferred: after the Eckart projection the rigid-body
        // rows are EXACT zeros carrying `VibrationalMode::rigid_body`, so the
        // label comes from the projection instead of from a magnitude test
        // that would mislabel a genuine soft mode.
        if mode.rigid_body {
            row.push_str("   (rigid-body)");
        }
        println!("{row}");
    }
}

#[derive(Clone, Copy)]
enum SpectrumKind {
    Ir,
    Raman,
}

/// Stick + Gaussian-broadened vibrational spectrum data file (cm^-1 axis;
/// IR intensity in km/mol or Raman activity in A^4/amu).
fn write_vibrational_spectrum(
    path: &Path,
    vib: &crate::VibrationalAnalysis,
    sigma_cm: f64,
    kind: SpectrumKind,
) -> crate::Result<()> {
    let sigma = sigma_cm.max(1.0e-2);
    let (label, unit) = match kind {
        SpectrumKind::Ir => ("IR", "km/mol"),
        SpectrumKind::Raman => ("Raman", "A^4/amu"),
    };
    // Genuine vibrations only. The rigid-body rows are identified by the
    // Eckart projection's own flag, not by a magnitude cut: a 30 cm^-1
    // threshold silently dropped a SOFT REAL mode (a torsion, a floppy ring
    // pucker) while the projected translations/rotations it was meant to catch
    // are exactly 0.0 anyway. Imaginary modes (negative frequency) stay out of
    // a spectrum because they are not oscillations.
    let sticks: Vec<(f64, f64)> = vib
        .modes
        .iter()
        .filter(|mode| !mode.rigid_body && mode.frequency_cm > 0.0)
        .filter_map(|mode| {
            let value = match kind {
                SpectrumKind::Ir => mode.ir_intensity_km_mol,
                SpectrumKind::Raman => mode.raman_activity_a4_amu,
            };
            value.map(|v| (mode.frequency_cm, v))
        })
        .collect();
    if sticks.is_empty() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "{label} spectrum requested but no {label} intensities were computed"
        )));
    }
    let mut out = String::new();
    out.push_str(&format!(
        "# g-xTB {label} spectrum ({} modes); Gaussian broadening sigma = {sigma} cm^-1\n\
         # sticks: mode  freq/cm^-1  {label} ({unit})\n",
        sticks.len()
    ));
    for (k, (freq, value)) in sticks.iter().enumerate() {
        out.push_str(&format!("# stick {} {:.2} {:.6}\n", k + 1, freq, value));
    }
    let f_max = sticks.iter().map(|s| s.0).fold(0.0_f64, f64::max);
    let start = 0.0;
    let stop = f_max + 5.0 * sigma;
    let points = 1000usize;
    out.push_str(&format!(
        "# grid: freq/cm^-1  intensity (sum_k I_k * exp(-(f-f_k)^2 / (2 sigma^2))), {unit}\n"
    ));
    for p in 0..=points {
        let freq = start + (stop - start) * p as f64 / points as f64;
        let intensity: f64 = sticks
            .iter()
            .map(|(f_k, value)| {
                let delta = freq - f_k;
                value * (-delta * delta / (2.0 * sigma * sigma)).exp()
            })
            .sum();
        out.push_str(&format!("{freq:.2} {intensity:.6e}\n"));
    }
    std::fs::write(path, out).map_err(|e| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write {label} spectrum {}: {e}",
            path.display()
        ))
    })
}

/// Raw APT tensor: 3N rows (atom-major x,y,z), 3 columns (dipole component),
/// atomic units (e). numpy: `np.loadtxt(path)` -> (3N, 3).
fn write_apt(path: &Path, vib: &crate::VibrationalAnalysis) -> crate::Result<()> {
    let apt = vib
        .apt
        .as_ref()
        .ok_or_else(|| crate::GxtbError::InvalidInput("--apt-save requires --ir".to_string()))?;
    let mut out = String::from(
        "# g-xTB APT dmu/dR (atomic units, e); rows: atom0_x, atom0_y, atom0_z, atom1_x, ...;\n\
         # columns: mu_x mu_y mu_z  (numpy: np.loadtxt -> (3N, 3))\n",
    );
    for row in apt.iter() {
        out.push_str(&format!(
            "{:.12e} {:.12e} {:.12e}\n",
            row[0], row[1], row[2]
        ));
    }
    std::fs::write(path, out).map_err(|e| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write --apt-save {}: {e}",
            path.display()
        ))
    })
}

/// Raw dalpha/dR tensor: 3N rows, 9 columns (row-major alpha_xx ... alpha_zz),
/// atomic units (bohr^2). numpy: `np.loadtxt(path).reshape(-1, 3, 3)`.
fn write_dalpha_dr(path: &Path, vib: &crate::VibrationalAnalysis) -> crate::Result<()> {
    let dalpha = vib.dalpha_dr.as_ref().ok_or_else(|| {
        crate::GxtbError::InvalidInput("--dalphadr-save requires --raman".to_string())
    })?;
    let mut out = String::from(
        "# g-xTB dalpha/dR (atomic units, bohr^2); rows: atom0_x, atom0_y, atom0_z, ...;\n\
         # columns: axx axy axz ayx ayy ayz azx azy azz  (numpy: np.loadtxt(...).reshape(-1, 3, 3))\n",
    );
    for tensor in dalpha.iter() {
        let mut fields = Vec::with_capacity(9);
        for row in tensor.iter() {
            for value in row.iter() {
                fields.push(format!("{value:.12e}"));
            }
        }
        out.push_str(&fields.join(" "));
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|e| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write --dalphadr-save {}: {e}",
            path.display()
        ))
    })
}

fn report_spin_squared(state: &ElectronicState) -> crate::Result<()> {
    // The library value (`spin::broken_symmetry::spin_squared`, theory §28.4)
    // — the same expression this function evaluated inline before stage
    // Broken-symmetry exchange coupling, so the printed number and the broken-symmetry mapping read one
    // implementation.
    let Some(s2) = crate::spin::spin_squared(state)? else {
        return Ok(());
    };
    println!("<S**2> = {s2:.10}");
    if state.electronic_kt.is_some_and(|kt| kt > 0.0) {
        println!("spin_squared.convention = independent-particle thermal ensemble");
    }
    Ok(())
}

/// Properties that `--cpcmx-mode post-scf` reads from the conductor density.
/// Energies, geometry derivatives, electric responses, `--magnetizability`
/// and `--nmr-shielding` include the response of the free energy.
const CONDUCTOR_PROPERTIES: &[&str] = &[
    "--orbitals",
    "--orbitals-save",
    "--molden",
    "--response-save",
    "--td",
    "--td-ecd",
    "--td-ecd-giao",
    "--td-state",
    "--td-hessian",
    "--opt-excited",
    "--fc-spectrum",
    "--mcd",
    "--molecular-mcd-curie",
    "--nexafs",
    "--exafs",
    "--xanes",
    "--hyperfine",
    "--magnetizability-gradient",
    "--hypermagnetizability",
    "--cotton-mouton",
    "--g-tensor",
    "--magnetoelectric",
    "--optical-activity",
    "--roa",
    "--moke",
    "--magnon",
    "--spin-orbit",
    "--spin-susceptibility",
    "--pauli-susceptibility",
    "--spin-couplings",
    "--j-couplings",
    "--multipole-gradient",
    "--ionic-attachment-excitations",
    "--ionic-parent-excitations",
];

fn molecular_multipole_lines(
    generated: &crate::GeneratedScfState,
    max_rank: usize,
) -> crate::Result<([f64; 3], Vec<String>)> {
    // Gaussian-style single-line moments printed beside the `dipole_au`
    // line by the caller: every independent Cartesian component in
    // diagonal-first order with the Frobenius norm over the FULL tensor
    // (primitive, e·bohr^rank). The origin is the CENTRE OF MASS, not the
    // coordinate origin: every rank above the first nonvanishing moment is
    // origin dependent, so referring the block to the coordinate origin makes
    // the printed octupole of a symmetric molecule a function of where the
    // user put it in the file. The block starts at rank 1 so that all of its
    // rows share one origin; the separate `dipole_au` line above it is the
    // model's own cumulative (AES) dipole and keeps its own meaning. Higher
    // ranks stay computable through the library/API without being printed.
    let origin = crate::multipole::center_of_mass(&generated.scc_potential.molecule)?;
    let mut lines: Vec<String> = Vec::new();
    // ONE shell-pair pass for every printed rank. Per-rank calls each ran two
    // passes (their own rank and a redundant rank-0 one), so four ranks cost
    // eight; the pass is the fixed cost and the powers are nearly free
    // (measured 2231 ms per pass against 80.5 ms per power), which made this
    // 11.98 s where one pass over all 35 powers is 5.05 s.
    let moments = crate::multipole::molecular_multipole_series(
        generated,
        max_rank,
        crate::multipole::MultipoleConvention::Cartesian,
        origin,
    )?;
    for (index, rank) in (1..=max_rank).enumerate() {
        let moment = &moments[index];
        let name = match rank {
            1 => "dipole_com",
            2 => "quadrupole",
            3 => "octupole",
            4 => "hexadecapole",
            _ => "multipole",
        };
        let norm_letter = match rank {
            1 => "mu",
            2 => "Q",
            3 => "O",
            4 => "H",
            _ => "M",
        };
        let at = |axes: &[usize]| -> f64 {
            let mut flat = 0usize;
            for &axis in axes {
                flat = flat * 3 + axis;
            }
            moment.tensor.data()[flat]
        };
        // Independent components: nondecreasing axis tuples, diagonals
        // first (Gaussian order: XX YY ZZ XY XZ YZ, ...).
        let mut combos: Vec<Vec<usize>> = Vec::new();
        fn enumerate(
            prefix: &mut Vec<usize>,
            rank: usize,
            start: usize,
            out: &mut Vec<Vec<usize>>,
        ) {
            if prefix.len() == rank {
                out.push(prefix.clone());
                return;
            }
            for axis in start..3 {
                prefix.push(axis);
                enumerate(prefix, rank, axis, out);
                prefix.pop();
            }
        }
        enumerate(&mut Vec::new(), rank, 0, &mut combos);
        combos.sort_by_key(|axes| {
            let distinct = {
                let mut sorted = axes.clone();
                sorted.sort_unstable();
                sorted.dedup();
                sorted.len()
            };
            (distinct, axes.clone())
        });
        let mut line = format!("{name}_au =");
        for axes in &combos {
            let label: String = axes.iter().map(|&axis| ['X', 'Y', 'Z'][axis]).collect();
            // Display hygiene: anything below half a micro-unit prints as
            // 0.000000 either way, so snap the sign rather than printing
            // -0.000000 for a -1e-17 rounding leftover.
            let value = at(axes);
            let value = if value.abs() < 5.0e-13 { 0.0 } else { value };
            line += &format!(" {label}={:>14.6}", value);
        }
        let norm = moment
            .tensor
            .data()
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        line += &format!("  |{norm_letter}| = {norm:.6} au");
        lines.push(line);
    }
    Ok((origin, lines))
}

/// `--phonons N1 N2 N3`: frequencies at every commensurate q of the BvK grid,
/// plus the `--phonons-band` interpolated path when requested.
///
/// A thin wrapper over [`crate::phonon::band::phonon_grid_report`]: the
/// thresholds and warnings live there so Python and ASE receive the same ones
/// (design §11c). The eV conversion and the band/DOS narration that used to sit
/// beside this function moved with them, to
/// [`crate::periodic::band_report`].
fn report_phonons(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    save: Option<&Path>,
    vectors_save: Option<&Path>,
    band: Option<&PhononBandRequest>,
) -> crate::Result<()> {
    let (report, fc) =
        crate::phonon::band::phonon_grid_report(calculator, molecule, options, replication)?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &report.table)?;
        println!("phonons: table written to {}", path.display());
    }
    if let Some(path) = vectors_save {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &report.vectors_table)?;
        println!(
            "phonons: polarization vectors written to {} (mass-weighted, normalized; overall \
             phase arbitrary, degenerate multiplets defined only up to the span)",
            path.display()
        );
    }
    if let Some(band) = band {
        report_phonon_band(calculator, molecule, options, &fc, band)?;
    }
    Ok(())
}

/// `--toec` / `--foec`: higher-order elastic constants (finite-difference higher-order elastic constants),
/// strain second/third differences of the analytic stress. Engineering-strain
/// convention — NOT Brugger constants; `elastic::third_order` module docs
/// carry the warning this report repeats.
/// The value of `--toec-route` / `--foec-route`, validated at PARSE time so an
/// unknown spelling is refused before anything runs (and so the two flags
/// cannot drift apart).
fn high_order_route_value(value: Option<&String>, flag: &str) -> crate::Result<String> {
    let Some(value) = value else {
        return Err(crate::GxtbError::InvalidInput(format!(
            "{flag} requires analytic or stress-differences"
        )));
    };
    match value.as_str() {
        "analytic" | "stress-differences" => Ok(value.clone()),
        other => Err(crate::GxtbError::InvalidInput(format!(
            "invalid {flag} '{other}' (expected analytic or stress-differences)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn report_higher_order_elastic(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    run_toec: bool,
    run_foec: bool,
    step: Option<f64>,
    toec_route: Option<&str>,
    foec_route: Option<&str>,
    toec_save: Option<&Path>,
    foec_save: Option<&Path>,
) -> crate::Result<()> {
    use crate::elastic::third_order::HighOrderElasticRoute;
    if molecule.cell().is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--toec/--foec require a periodic input (a cell)".to_string(),
        ));
    }
    // The step configures the DIFFERENCE route only; an analytic run that
    // silently ignored it would hand the caller a number their flag did not
    // describe (the `--cubic-fc-step` rule, design §11c).
    // The parser already rejected any spelling other than these two.
    let route_of = |selected: Option<&str>| -> HighOrderElasticRoute {
        match selected {
            Some("analytic") => HighOrderElasticRoute::Analytic,
            _ => HighOrderElasticRoute::StressDifferences {
                step: step.unwrap_or(crate::elastic::third_order::DEFAULT_HIGH_ORDER_STRAIN_STEP),
            },
        }
    };
    let mut third_options = crate::elastic::third_order::ThirdOrderElasticOptions::default();
    let write_table = |path: &Path, table: &str| -> crate::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, table)?;
        Ok(())
    };
    if run_toec {
        third_options.route = route_of(toec_route);
        let report = crate::elastic::third_order::third_order_elastic_report(
            calculator,
            molecule,
            options,
            &third_options,
        )?;
        for line in &report.messages {
            println!("{line}");
        }
        if let Some(path) = toec_save {
            write_table(path, &report.table)?;
            println!("toec: full tensor written to {}", path.display());
        }
    }
    if run_foec {
        third_options.route = route_of(foec_route);
        let report = crate::elastic::third_order::fourth_order_elastic_report(
            calculator,
            molecule,
            options,
            &third_options,
        )?;
        for line in &report.messages {
            println!("{line}");
        }
        if let Some(path) = foec_save {
            write_table(path, &report.table)?;
            println!("foec: full tensor written to {}", path.display());
        }
    }
    Ok(())
}

/// `--nac` mode (the phonon work): what the band path does about the polar
/// non-analytic Γ term. The enum itself is
/// [`crate::phonon::band::BornChargeSource`] — the library owns it, because the
/// choice changes a NUMBER (whether `D^NA(q̂)` is added at Γ) and every surface
/// must make it the same way (design §11c).
use crate::phonon::band::BornChargeSource as NacMode;

/// Parsed `--phonons-band` request: the library's
/// [`crate::phonon::band::PhononBandOptions`] plus the CLI-only save path.
struct PhononBandRequest {
    /// Fractional q vertices of the path.
    path: Vec<[f64; 3]>,
    points_per_segment: usize,
    save: Option<PathBuf>,
    mode: NacMode,
    /// Scalar ε∞ for the non-file modes (`None` = 1.0 with a warning).
    epsilon: Option<f64>,
}

/// Parse `--phonons-band "q1,q2,q3:q4,q5,q6:..."` into fractional vertices.
/// Thin wrapper over [`crate::phonon::band::parse_band_path`], which Python
/// and ASE call directly.
fn parse_band_path(spec: &str) -> crate::Result<Vec<[f64; 3]>> {
    crate::phonon::band::parse_band_path(spec)
}

/// Parse `I,J,K:...` groups of 1-based indices into 0-based groups of `rank`.
fn parse_index_groups(spec: &str, rank: usize) -> Result<Vec<Vec<usize>>, String> {
    let mut groups = Vec::new();
    for group in spec.split(':') {
        let fields: Vec<&str> = group.split(',').collect();
        if fields.len() != rank {
            return Err(format!(
                "expected {rank} comma-separated 1-based indices per group, got '{group}'"
            ));
        }
        let mut indices = Vec::with_capacity(rank);
        for field in fields {
            let value: usize = field
                .trim()
                .parse()
                .map_err(|_| format!("invalid index '{field}' (1-based integer)"))?;
            if value == 0 {
                return Err("indices are 1-based".to_string());
            }
            indices.push(value - 1);
        }
        groups.push(indices);
    }
    if groups.is_empty() {
        return Err("no index group supplied".to_string());
    }
    Ok(groups)
}

/// Parse an atom list `A,B,...` (1-based) into 0-based atom indices.
fn parse_atom_list(spec: &str) -> Result<Vec<usize>, String> {
    let mut atoms = Vec::new();
    for field in spec.split(',') {
        let value: usize = field
            .trim()
            .parse()
            .map_err(|_| format!("invalid atom '{field}' (1-based integer)"))?;
        if value == 0 {
            return Err("atom indices are 1-based".to_string());
        }
        atoms.push(value - 1);
    }
    if atoms.is_empty() {
        return Err("no atom supplied".to_string());
    }
    atoms.sort_unstable();
    atoms.dedup();
    Ok(atoms)
}

/// The `--phonons-band` walk: split the (post-ASR) force constants with the
/// Gonze–Lee dipole–dipole kernel and interpolate along the path — the plan's
/// the Gonze-Lee split reading rule made real: naive interpolation of polar force constants is
/// silently wrong near Γ, so the ONLY interpolation route is the split one.
fn report_phonon_band(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    fc: &crate::phonon::dynmat::ForceConstants,
    band: &PhononBandRequest,
) -> crate::Result<()> {
    let library_options = crate::phonon::band::PhononBandOptions {
        path: band.path.clone(),
        points_per_segment: band.points_per_segment,
        source: band.mode.clone(),
        epsilon: band.epsilon,
    };
    let report = crate::phonon::band::phonon_band_report(
        calculator,
        molecule,
        options,
        fc,
        &library_options,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(save) = &band.save {
        if let Some(parent) = save.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(save, &report.table)?;
        println!("phonons band: table written to {}", save.display());
    }
    Ok(())
}

/// `--gruneisen N1 N2 N3`: mode Grüneisen parameters γ_qν = −(V/ω)dω/dV on
/// the commensurate q grid (three analytic supercell Hessians at uniform
/// dilation −e/0/+e with eigenvector-overlap mode tracking), plus the QHA
/// linear thermal expansion α(T) when a bulk modulus is supplied.
fn report_gruneisen(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    bulk_modulus_gpa: Option<f64>,
) -> crate::Result<()> {
    let report = crate::phonon::gruneisen::gruneisen_report(
        calculator,
        molecule,
        options,
        replication,
        bulk_modulus_gpa,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--dielectric-tensor N1 N2 N3`: the FIRST-PRINCIPLES high-frequency
/// dielectric tensor `ε∞` by the `d/dk`-DFPT route (design §6).
///
/// **Unrelated to `--nac-epsilon`.** The phonon band path's non-analytic
/// correction takes `ε∞` as an INPUT from the caller and does not consume this
/// tensor; nothing here feeds it there, and doing so would be a separate
/// decision.
/// `--dielectric-q N1 N2 N3 --dielectric-q-point Q1,Q2,Q3`: the finite-q
/// dielectric function (`dfpt::report::dielectric_at_q_report`).
fn report_dielectric_at_q(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    q_fractional: [f64; 3],
) -> crate::Result<()> {
    let report = crate::dfpt::report::dielectric_at_q_report(
        calculator,
        molecule,
        options,
        replication,
        q_fractional,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--periodic-raman N1 N2 N3 [--periodic-raman-modes]`: the periodic Raman
/// tensor `∂α^cell/∂u` (`dfpt::field_raman::periodic_raman_report`), every
/// line of the report printed.
fn report_periodic_raman(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    with_modes: bool,
) -> crate::Result<()> {
    let report = crate::dfpt::field_raman::periodic_raman_report(
        calculator,
        molecule,
        options,
        replication,
        &crate::response::ResponseSolverConfig::default(),
        with_modes,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--periodic-beta N1 N2 N3`: the periodic first hyperpolarizability
/// (`dfpt::report::periodic_beta_report`), every line of the report printed.
fn report_periodic_beta(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
) -> crate::Result<()> {
    let report = crate::dfpt::report::periodic_beta_report(
        calculator,
        molecule,
        options,
        replication,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--quantum-metric-save PATH`: one row per `k` point.
fn write_quantum_metric(
    path: &Path,
    report: &crate::dfpt::quantum_metric::QuantumMetricReport,
) -> crate::Result<()> {
    let mut out = format!(
        "# quantum metric and Berry curvature of the occupied bands (bohr^2, summed over the \
         spins), k grid {:?}\n# k1 k2 k3 (fractional)  g_xx g_yy g_zz g_yz g_xz g_xy  curvature_x \
         curvature_y curvature_z  direct_gap (Eh)\n",
        report.replication
    );
    for point in &report.result.points {
        let g = &point.metric;
        let values = point
            .k
            .into_iter()
            .chain([g[0][0], g[1][1], g[2][2], g[1][2], g[0][2], g[0][1]])
            .chain(point.curvature)
            .chain([point.gap]);
        for value in values {
            out.push_str(&format!("{value:.12e} "));
        }
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|error| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write the quantum metric {}: {error}",
            path.display()
        ))
    })?;
    println!("quantum metric per k point written to {}", path.display());
    Ok(())
}

/// `--lanczos-spectrum PATH` and its controls.
#[derive(Default)]
struct LanczosRequest {
    path: Option<PathBuf>,
    range: Option<[f64; 3]>,
    width: Option<f64>,
    vectors: Option<usize>,
    tolerance: Option<f64>,
}

impl LanczosRequest {
    fn parse(&mut self, flag: &str, args: &[String], i: &mut usize) -> crate::Result<()> {
        let mut next = || {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| crate::GxtbError::InvalidInput(format!("{flag} requires a value")))
        };
        let positive = |text: String| {
            text.parse::<f64>()
                .ok()
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!(
                        "{flag} needs a positive number, got '{text}'"
                    ))
                })
        };
        match flag {
            "--lanczos-spectrum" => self.path = Some(PathBuf::from(next()?)),
            "--lanczos-range" => {
                let text = [next()?, next()?, next()?];
                let values: Vec<f64> = text.iter().filter_map(|t| t.parse().ok()).collect();
                self.range = match values[..] {
                    [from, to, step]
                        if from >= 0.0 && to >= from && to.is_finite() && step > 0.0 =>
                    {
                        Some([from, to, step])
                    }
                    _ => {
                        return Err(crate::GxtbError::InvalidInput(format!(
                            "--lanczos-range needs FROM TO STEP in Hartree with 0 <= FROM <= TO \
                             and a positive STEP, got {text:?}"
                        )));
                    }
                };
            }
            "--lanczos-width" => self.width = Some(positive(next()?)?),
            "--lanczos-tolerance" => self.tolerance = Some(positive(next()?)?),
            "--lanczos-vectors" => {
                let text = next()?;
                self.vectors = Some(text.parse().ok().filter(|&n| n > 0).ok_or_else(|| {
                    crate::GxtbError::InvalidInput(format!(
                        "{flag} needs a positive integer, got '{text}'"
                    ))
                })?);
            }
            _ => unreachable!("the caller names the flags of this group"),
        }
        Ok(())
    }

    fn validate(&self) -> crate::Result<()> {
        if self.path.is_none()
            && (self.range.is_some()
                || self.width.is_some()
                || self.vectors.is_some()
                || self.tolerance.is_some())
        {
            return Err(crate::GxtbError::InvalidInput(
                "the --lanczos-* controls need --lanczos-spectrum PATH".to_string(),
            ));
        }
        Ok(())
    }

    fn report(
        &self,
        generated: &mut crate::integrals::GeneratedScfState,
        options: &crate::GeneratedScfOptions,
        time_odd_exchange: bool,
    ) -> crate::Result<()> {
        use crate::response::lanczos_spectrum::{LanczosSpectrumOptions, lanczos_spectrum};
        let Some(path) = &self.path else {
            return Ok(());
        };
        let [from, to, step] = self.range.unwrap_or([0.0, 1.5, 0.005]);
        let width = self.width.unwrap_or(0.01);
        let count = ((to - from) / step + 1.0e-9).floor() as usize + 1;
        let frequencies: Vec<(f64, f64)> = (0..count)
            .map(|k| (from + k as f64 * step, width))
            .collect();
        let defaults = LanczosSpectrumOptions::default();
        let spectrum = lanczos_spectrum(
            generated,
            options,
            &frequencies,
            &LanczosSpectrumOptions {
                vectors: self.vectors.unwrap_or(defaults.vectors),
                tolerance: self.tolerance.unwrap_or(defaults.tolerance),
                time_odd_exchange,
            },
        )?;
        let trace = |tensor: [[f64; 3]; 3]| (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
        println!(
            "Lanczos spectrum: {} vectors in a space of {}, relative residual {:.2e}, converged {}",
            spectrum.vectors, spectrum.dimension, spectrum.residual, spectrum.converged
        );
        println!(
            "  static polarizability {:.6} bohr^3; sum of the oscillator strengths {:.6} (of this \
             basis; it is not the number of electrons)",
            trace(spectrum.moment(-1)),
            trace(spectrum.moment(0))
        );
        let mut out = format!(
            "# coupled dipole response at omega + i*{width} Eh, orientational averages\n# omega \
             (Eh)  omega (eV)  Re alpha (bohr^3)  Im alpha (bohr^3)  cross section (bohr^2)  \
             relative residual\n"
        );
        for &(omega, width) in &frequencies {
            let [real, imaginary] = spectrum.polarizability(omega, width)?;
            out.push_str(&format!(
                "{omega:.8e} {:.8e} {:.12e} {:.12e} {:.12e} {:.3e}\n",
                omega * crate::response::HARTREE_TO_EV,
                trace(real),
                trace(imaginary),
                spectrum.cross_section(omega, width)?,
                spectrum.residual_at(omega, width)
            ));
        }
        std::fs::write(path, out).map_err(|error| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the spectrum {}: {error}",
                path.display()
            ))
        })?;
        println!("  spectrum written to {}", path.display());
        Ok(())
    }
}

fn report_dielectric_tensor(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    save: Option<&Path>,
) -> crate::Result<()> {
    let report = crate::dfpt::report::dielectric_tensor_report(
        calculator,
        molecule,
        options,
        replication,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB first-principles dielectric tensor eps_inf (dimensionless) and the\n\
             # cell polarizability alpha^cell (bohr^3), d/dk-DFPT (design section 6).\n\
             # NOT --nac-epsilon: the phonon band path takes eps_inf as an INPUT and\n\
             # does not consume this tensor.\n\
             # rows: 3 rows of eps_inf, then 3 rows of alpha^cell (numpy: np.loadtxt -> (6, 3))\n",
        );
        out.push_str(&format!(
            "# replication {replication:?}  volume {:.10e} bohr^3  converged {}  \
             provenance {:?}\n",
            report.response.volume, report.converged, report.provenance
        ));
        for tensor in [
            &report.response.epsilon_infinity,
            &report.response.polarizability,
        ] {
            for row in tensor {
                out.push_str(&format!(
                    "{:.16e} {:.16e} {:.16e}\n",
                    row[0], row[1], row[2]
                ));
            }
        }
        std::fs::write(path, out).map_err(|e| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the dielectric tensor {}: {e}",
                path.display()
            ))
        })?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--born-charges N1 N2 N3 [--born-charges-source model|dfpt]`: Born
/// effective charges of the primitive cell.
///
/// `model` (the DEFAULT) is `Z_model` — the static Mulliken charges plus the
/// supercell-CPHF charge-flow term, which is the object `--nac` consumes.
/// `dfpt` selects the FIRST-PRINCIPLES `d/dk` response of design §6. They are
/// different objects, not two estimates of one number, and the printed header
/// and the saved file both name the route.
///
/// # Where the narration comes from
///
/// The `dfpt` branch prints [`crate::dfpt::report::BornChargesDfptReport`]'s
/// `messages` verbatim, so its thresholds live in the library (design §11c).
/// The `model` branch cannot: [`crate::phonon::nac::ModelBornCharges`] is the
/// `born-charges` row's library type and carries no
/// [`crate::features::ReportLog`], so its table and its ONE threshold (the
/// charge-conservation residual, at the `1e-5 e/bohr` the wurtzite-ZnO
/// fixture in `tests/phonon_structures_polar.rs` gates it at) are printed
/// here. Giving that type a report log is the right fix and belongs to that
/// row, not to this one.
fn report_born_charges(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    source: crate::dfpt::report::BornChargeSource,
    save: Option<&Path>,
) -> crate::Result<()> {
    use crate::dfpt::report::BornChargeSource;
    let (tensors, header, converged, provenance) = match source {
        BornChargeSource::Dfpt => {
            let report = crate::dfpt::report::born_charges_dfpt_report(
                calculator,
                molecule,
                options,
                replication,
                &crate::response::ResponseSolverConfig::default(),
            )?;
            for line in &report.messages {
                println!("{line}");
            }
            (
                report.charges.tensors.clone(),
                "Z* (first principles, d/dk-DFPT, design section 6)",
                report.converged,
                report.provenance,
            )
        }
        BornChargeSource::Model => {
            let model =
                crate::phonon::nac::model_born_charges(calculator, molecule, replication, options)?;
            println!();
            println!(
                "Model Born effective charges Z_model (source 'model') on a {}x{}x{} BvK torus",
                replication[0], replication[1], replication[2]
            );
            println!(
                "  static Mulliken + the supercell-CPHF charge flow. This is what --nac \
                 consumes; --born-charges-source dfpt gives the first-principles Z*."
            );
            println!(
                "  acoustic sum rule removed {:.3e} e, charge conservation residual \
                 {:.3e} e/bohr",
                model.born.asr_removed(),
                model.charge_conservation_residual
            );
            // All NINE components: Z* is not symmetric in general
            // (`∂μ_α/∂u_β ≠ ∂μ_β/∂u_α`), and Z_model's convention term is
            // measurably off-diagonal — folding them into a symmetric part
            // would delete exactly what a polar crystal is interesting for.
            println!("  atom  {}", crate::dfpt::report::TENSOR_HEADER);
            for (atom, tensor) in model.born.tensors().iter().enumerate() {
                let mut line = String::new();
                for row in tensor {
                    for value in row {
                        line.push_str(&format!("{value:11.6} "));
                    }
                }
                println!("  {atom:>4}  {}", line.trim_end());
            }
            if !(model.charge_conservation_residual < 1.0e-5) {
                println!(
                    "WARNING [born] the charge-conservation residual is {:.3e} e/bohr: \
                     displacing a whole image family IS a rigid translation and cannot \
                     move charge, so this bounds the CPHF error",
                    model.charge_conservation_residual
                );
            }
            (
                model.born.tensors().to_vec(),
                "Z_model (static Mulliken + supercell-CPHF charge flow)",
                true,
                crate::response::perturbation::Provenance::Analytic,
            )
        }
    };
    if let Some(path) = save {
        let mut out = format!(
            "# g-xTB Born effective charges, source '{}': {header}\n\
             # units: electrons. rows: 3 per atom (alpha = x, y, z of the polarization),\n\
             # columns: beta = x, y, z of the displacement (numpy: np.loadtxt -> (3*nat, 3))\n",
            source.as_str()
        );
        out.push_str(&format!(
            "# replication {replication:?}  atoms {}  converged {converged}  \
             provenance {provenance:?}\n",
            tensors.len()
        ));
        for tensor in &tensors {
            for row in tensor {
                out.push_str(&format!(
                    "{:.16e} {:.16e} {:.16e}\n",
                    row[0], row[1], row[2]
                ));
            }
        }
        std::fs::write(path, out).map_err(|e| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the Born charges {}: {e}",
                path.display()
            ))
        })?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--berry-polarization N1 N2 N3`: the Berry-phase (Wilson-loop)
/// macroscopic polarization.
///
/// `P` is defined only MODULO the polarization quantum `a_α/V`: the absolute
/// value is meaningful only as a DIFFERENCE along an adiabatic path, reduced
/// to the nearest quantum. The report prints the quantum, which directions
/// carried a string and which Cartesian components are determined, beside the
/// total — and offers no "reduce to the first branch" convenience.
fn report_berry_polarization(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    save: Option<&Path>,
) -> crate::Result<()> {
    let report =
        crate::dfpt::report::berry_polarization_report(calculator, molecule, options, replication)?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let polarization = &report.polarization;
        let mut out = String::from(
            "# g-xTB Berry-phase macroscopic polarization (atomic units, e/bohr^2).\n\
             # P IS DEFINED ONLY MODULO THE QUANTUM a_alpha/V: the absolute value is\n\
             # meaningful only as a DIFFERENCE along an adiabatic path, reduced to the\n\
             # nearest quantum. Read the 'sampled' and 'determined' lines before using it.\n\
             # rows: electronic, ionic, atomic_dipole, total, then the three quanta\n\
             # a_1/V, a_2/V, a_3/V (numpy: np.loadtxt -> (7, 3))\n",
        );
        out.push_str(&format!(
            "# replication {replication:?}  volume {:.10e} bohr^3  converged {}  \
             provenance {:?}\n",
            report.volume, report.converged, report.provenance
        ));
        out.push_str(&format!(
            "# phase {:?} rad  string_length {:?}  sampled {:?}  determined {:?}\n",
            polarization.phase,
            polarization.string_length,
            polarization.sampled,
            polarization.determined
        ));
        for vector in [
            polarization.electronic,
            polarization.ionic,
            polarization.atomic_dipole,
            polarization.total,
            polarization.quantum[0],
            polarization.quantum[1],
            polarization.quantum[2],
        ] {
            out.push_str(&format!(
                "{:.16e} {:.16e} {:.16e}\n",
                vector[0], vector[1], vector[2]
            ));
        }
        std::fs::write(path, out).map_err(|e| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the Berry polarization {}: {e}",
                path.display()
            ))
        })?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--wannier-flow N1 N2 N3`: hybrid Wannier charge centres and their flow
/// (Wannier charge centres).
///
/// The judgement lives in the library (`dfpt::report::wannier_flow_report`
/// builds a `ReportLog`), so this function prints and writes and decides
/// nothing the Python and ASE surfaces would not also receive.
#[allow(clippy::too_many_arguments)]
fn report_wannier_flow(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    loop_axis: usize,
    flow_axis: usize,
    offset: f64,
    loop_divisions: usize,
    flow_divisions: usize,
    spin: Option<crate::dfpt::ground_state::ReferenceChannel>,
    save: Option<&Path>,
) -> crate::Result<()> {
    let report = crate::dfpt::report::wannier_flow_report(
        calculator,
        molecule,
        options,
        replication,
        loop_axis,
        flow_axis,
        offset,
        loop_divisions,
        flow_divisions,
        spin,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB hybrid Wannier charge centre flow (Wannier charge centres).\n\
             # Centres are in [0, 1), in units of the lattice vector along the LOOP axis,\n\
             # in the same sign convention dfpt::berry uses for the polarization.\n\
             # The Chern number is MINUS the forward winding of the total phase: that sign\n\
             # is lattice Stokes, not a convention choice (see dfpt::wannier).\n\
             # columns: k_flow  total_phase  x_1 x_2 ... x_nbands\n",
        );
        out.push_str(&format!(
            "# BvK {:?}  loop_axis {}  flow_axis {}  offset {:.16e}\n\
             # loop_divisions {}  flow_points {}  bands {}  channel {}  open_shell {}\n\
             # chern_winding {}  raw_forward_winding {:.16e}  plaquette_chern {}\n\
             # worst_phase_step {:.16e}  worst_unitarity_defect {:.16e}  \
             worst_sum_defect {:.16e}\n",
            report.replication,
            report.loop_axis,
            report.flow_axis,
            report.offset,
            report.loop_divisions,
            report.flow_divisions,
            report.bands,
            report.channel,
            report.open_shell,
            report.chern_winding,
            report.total_phase_winding,
            report
                .plaquette_chern
                .map(|v| v.to_string())
                .unwrap_or_else(|| "refused".to_string()),
            report.worst_phase_step,
            report.worst_unitarity_defect,
            report.worst_sum_defect,
        ));
        for (index, row) in report.centres.iter().enumerate() {
            out.push_str(&format!(
                "{:.16e} {:.16e}",
                index as f64 / report.flow_divisions as f64,
                report.total_phase[index]
            ));
            for value in row {
                out.push_str(&format!(" {value:.16e}"));
            }
            out.push('\n');
        }
        std::fs::write(path, out)?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--transport N1 N2 N3`: electronic Boltzmann transport in CRTA
/// (electronic Boltzmann transport).
///
/// The judgement lives in the library (`dfpt::report::transport_report`
/// builds a `ReportLog`), so this function prints and writes and decides
/// nothing the Python and ASE surfaces would not also receive.
#[allow(clippy::too_many_arguments)]
/// `--berry-dipole`: the Berry curvature dipole (the Berry curvature dipole), through
/// the same report the Python surface prints.
fn report_berry_dipole(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    request: &crate::dfpt::berry_dipole::BerryDipoleRequest,
) -> crate::Result<()> {
    let report = crate::dfpt::berry_dipole::berry_dipole_report(
        calculator,
        molecule,
        options,
        replication,
        request,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

fn report_transport(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    mesh: [usize; 3],
    temperatures: &[f64],
    doping: f64,
    chemical_potential: Option<f64>,
    save: Option<&Path>,
) -> crate::Result<()> {
    let report = crate::dfpt::report::transport_report(
        calculator,
        molecule,
        options,
        replication,
        mesh,
        temperatures,
        doping,
        chemical_potential,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB electronic Boltzmann transport, CRTA (electronic Boltzmann transport).\n\
             # NOT the phonon Boltzmann solver, which design section 18.1 quasi-harmonic expansion and thermal transport puts out of\n\
             # scope by name.\n\
             # sigma and kappa_e are DIVIDED BY the relaxation time: CRTA makes tau an\n\
             # input and no ground-state calculation determines one. The Seebeck\n\
             # coefficient and the Lorenz number are tau-FREE.\n\
             # columns: T_K kT_Eh mu_Eh carriers_per_cell\n\
             #          sigma_xx sigma_yy sigma_zz (a.u./tau)\n\
             #          S_xx S_yy S_zz (microvolt/K; nan when conductivity is unresolved)\n\
             #          L_avg ((k_B/e)^2; nan when conductivity is unresolved)\n\
             #          conducting_directions onsager_defect range_defect\n\
             #          dos_at_mu degenerate_fraction\n",
        );
        out.push_str(&format!(
            "# BvK {:?}  transport mesh {:?}  volume {:.16e} bohr^3  open_shell {}\n\
             # electrons_per_cell {}  doping_per_cell {:.16e}\n",
            report.replication,
            report.mesh,
            report.volume,
            report.open_shell,
            report.electrons_per_cell,
            report.doping_per_cell,
        ));
        for row in &report.rows {
            out.push_str(&format!(
                "# T_K {:.16e} sigma_roundoff_bound {:?}\n",
                row.temperature_kelvin, row.sigma_roundoff_bound
            ));
            out.push_str(&format!(
                "{:.16e} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e} \
                 {:.16e} {} {} {:.16e} {:.16e} {:.16e} {:.16e}\n",
                row.temperature_kelvin,
                row.kt,
                row.chemical_potential,
                row.carriers_per_cell,
                row.sigma_over_tau[0][0],
                row.sigma_over_tau[1][1],
                row.sigma_over_tau[2][2],
                row.seebeck_microvolt_per_kelvin[0][0],
                row.seebeck_microvolt_per_kelvin[1][1],
                row.seebeck_microvolt_per_kelvin[2][2],
                row.lorenz_average
                    .map(|v| format!("{v:.16e}"))
                    .unwrap_or_else(|| "nan".to_string()),
                row.conducting_directions,
                row.onsager_defect,
                row.range_defect,
                row.dos_at_mu,
                row.degenerate_fraction,
            ));
        }
        std::fs::write(path, out)?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--effective-mass N1 N2 N3`: band group velocities and the effective mass
/// tensor at one `k` (design section 18.2 band-derived quantities).
///
/// The judgement lives in the library (`dfpt::report::effective_mass_report`
/// builds a `ReportLog`), so this function prints and writes and decides
/// nothing the Python and ASE surfaces would not also receive.
#[allow(clippy::too_many_arguments)]
fn report_effective_mass(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    k_fractional: [f64; 3],
    tolerance: f64,
    spin: Option<crate::dfpt::ground_state::ReferenceChannel>,
    save: Option<&Path>,
) -> crate::Result<()> {
    let report = crate::dfpt::report::effective_mass_report(
        calculator,
        molecule,
        options,
        replication,
        k_fractional,
        tolerance,
        spin,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB band velocities and effective masses (design section 18.2 band-derived quantities).\n\
             # Atomic units: hbar = m_e = 1, so d2E/dk2 IS an inverse mass and\n\
             # m* = 1/curvature in electron masses.\n\
             # A multiplet with degeneracy > 1 has no per-band 3x3 mass tensor; its mass is\n\
             # the eigenvalues of M^aa DIAGONALIZED WITHIN the multiplet, one column per\n\
             # Cartesian axis, and 'nan' where the multiplet splits at FIRST order (the\n\
             # dispersion is linear there and has no second-order mass).\n\
             # columns: first_band last_band degeneracy energy_Eh spread_Eh occupied\n\
             #          mean_vx mean_vy mean_vz  mxx myy mzz  commutator_defect  splitting_x splitting_y splitting_z\n",
        );
        out.push_str(&format!(
            "# k_fractional {:.16e} {:.16e} {:.16e}  k_cartesian {:.16e} {:.16e} {:.16e}\n\
             # BvK {:?}  channel {}  occupied_bands {}  tolerance {:.16e}\n\
             # worst_Im_dEdk {:.16e}  worst_mass_hermiticity_defect {:.16e}\n",
            report.k_fractional[0],
            report.k_fractional[1],
            report.k_fractional[2],
            report.k_cartesian[0],
            report.k_cartesian[1],
            report.k_cartesian[2],
            report.replication,
            report.channel,
            report.occupied_bands,
            report.degeneracy_tolerance,
            report.worst_gradient_imaginary,
            report.worst_hermiticity_defect,
        ));
        for row in &report.rows {
            let mass = |axis: usize| -> String {
                match &row.axial_mass[axis] {
                    Some(values) => values
                        .iter()
                        .map(|v| format!("{v:.16e}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    None => "nan".to_string(),
                }
            };
            let mean_velocity: [f64; 3] = std::array::from_fn(|axis| {
                row.velocity.iter().map(|v| v[axis]).sum::<f64>() / row.degeneracy as f64
            });
            out.push_str(&format!(
                "{} {} {} {:.16e} {:.16e} {} {:.16e} {:.16e} {:.16e} {} {} {} {:.16e} {:.16e} {:.16e} {:.16e}\n",
                row.bands.0,
                row.bands.1,
                row.degeneracy,
                row.energy,
                row.energy_spread,
                row.occupied,
                mean_velocity[0],
                mean_velocity[1],
                mean_velocity[2],
                mass(0),
                mass(1),
                mass(2),
                row.commutator_defect,
                row.linear_splitting[0],
                row.linear_splitting[1],
                row.linear_splitting[2],
            ));
        }
        std::fs::write(path, out)?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--quantum-hall N1 N2 N3`: the quantized Hall conductance of the magnetic
/// supercell at a commensurate flux (design §8.8 + §8.9).
///
/// The judgement lives in the library (`dfpt::report::quantum_hall_report`
/// builds a `ReportLog`), so this function prints and writes and decides
/// nothing the Python and ASE surfaces would not also receive.
#[allow(clippy::too_many_arguments)]
fn report_quantum_hall(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    request: crate::magnetic::commensurate::FluxRequest,
    plane: (usize, usize),
    max_denominator: usize,
    mesh: usize,
    spin: Option<crate::dfpt::ground_state::ReferenceChannel>,
    save: Option<&Path>,
) -> crate::Result<()> {
    let report = crate::dfpt::report::quantum_hall_report(
        calculator,
        molecule,
        options,
        replication,
        request,
        plane,
        max_denominator,
        (mesh, mesh),
        spin,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB quantum Hall conductance (design section 8.8 the commensurate-flux magnetic supercell +\n\
             # section 8.9 the Hall conductance).\n\
             # The bands are the PEIERLS spectrum of the converged ZERO-FIELD Hamiltonian;\n\
             # the density is NOT re-converged in the field (the self-consistent periodic magnetic SCF).\n\
             # columns: filling  indirect_gap_Eh  chern  sigma_xy_S  |C-round(C)|\n\
             #          worst_plaquette_phase_over_pi  worst_link_deficit\n\
             # A filling with no isolated manifold writes 'nan' in the Chern column.\n",
        );
        out.push_str(&format!(
            "# p/q {}/{}  flux {:.16e} Phi_0  B {:.16e} a.u. ({:.16e} T)  requested \
             {:.16e} a.u.\n",
            report.flux.numerator,
            report.flux.denominator,
            report.flux.flux_quanta,
            report.flux.field_au,
            report.flux.field_tesla,
            report.flux.requested_field_au
        ));
        out.push_str(&format!(
            "# plane (a{}, a{})  area {:.16e} bohr^2  bands {}  mesh {}x{}  open_shell {}  \
             full_manifold_chern {}  channel {}\n",
            report.plane.0 + 1,
            report.plane.1 + 1,
            report.flux.cell_area_bohr2,
            report.dimension,
            report.mesh.0,
            report.mesh.1,
            report.open_shell,
            report.full_manifold_chern,
            report.channel
        ));
        for plateau in &report.plateaus {
            match (plateau.chern, plateau.sheet_conductance_si) {
                (Some(chern), Some(conductance)) => out.push_str(&format!(
                    "{} {:.16e} {} {:.16e} {:.16e} {:.16e} {:.16e}\n",
                    plateau.filling,
                    plateau.indirect_gap,
                    chern,
                    conductance,
                    plateau.deviation,
                    plateau.worst_plaquette_phase_over_pi,
                    plateau.worst_link_deficit
                )),
                _ => out.push_str(&format!(
                    "{} {:.16e} nan nan nan nan nan\n",
                    plateau.filling, plateau.indirect_gap
                )),
            }
        }
        std::fs::write(path, out).map_err(|e| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the quantum Hall table {}: {e}",
                path.display()
            ))
        })?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--piezo N1 N2 N3`: the PROPER piezoelectric tensor (the piezoelectric response).
///
/// The judgement lives in the library (`elastic::piezo` builds a `ReportLog`
/// whose `messages` are these lines and whose `warnings` are the subset that
/// crossed a threshold), so this function prints and writes; it decides
/// nothing the Python and ASE surfaces would not also receive.
#[allow(clippy::too_many_arguments)]
fn report_piezoelectric(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    strain_step: Option<f64>,
    columns: Option<[bool; 6]>,
    relax_ions: bool,
    strain_charge: bool,
    save: Option<&Path>,
) -> crate::Result<()> {
    let mut piezo_options = crate::elastic::piezo::PiezoOptions {
        replication,
        columns: columns.unwrap_or([true; 6]),
        relax_ions,
        strain_charge,
        ..crate::elastic::piezo::PiezoOptions::default()
    };
    if let Some(step) = strain_step {
        piezo_options.strain_step = step;
    }
    let tensor =
        crate::elastic::piezo::piezoelectric_tensor(calculator, molecule, options, &piezo_options)?;
    for line in &tensor.messages {
        println!("{line}");
    }
    // design §2.2: the verdict travels with the numbers. Every warning is
    // already inside `messages` (`ReportLog::warn` writes to both), so this
    // block adds the one statement the log cannot make about itself.
    if !tensor.converged {
        println!(
            "WARNING [cpscf] at least one ingredient behind this piezoelectric tensor \
             did not converge; every number above inherits that verdict"
        );
    }
    if let Some(path) = save {
        let mut out = String::from(
            "# g-xTB piezoelectric tensor (the piezoelectric response, theory section 19).\n\
             # Voigt columns I = xx yy zz yz xz xy (ENGINEERING shear amplitude),\n\
             # polarization rows alpha = x y z. Each block is 3 rows x 6 columns\n\
             # (numpy: np.loadtxt -> (n_blocks*3, 6); the block order is the\n\
             # '# block' comments below).\n\
             # READ column_determined: a Wilson-loop string needs at least three BvK\n\
             # divisions along its lattice direction, and an entry that is not\n\
             # determined is left at ZERO -- indistinguishable from a symmetry zero\n\
             # unless you read the mask.\n",
        );
        out.push_str(&format!(
            "# replication {replication:?}  volume {:.10e} bohr^3  strain_step {:.6e}  \
             basis {:?}  frame {:?}\n",
            tensor.volume, tensor.strain_step, tensor.basis, tensor.frame
        ));
        out.push_str(&format!(
            "# converged {}  provenance {:?}  route_deviation {:.6e} e/bohr^2  \
             ionic_phase_drift {:.6e}\n",
            tensor.converged, tensor.provenance, tensor.route_deviation, tensor.ionic_phase_drift
        ));
        out.push_str(&format!("# determined (rows) {:?}\n", tensor.determined));
        for (alpha, row) in tensor.column_determined.iter().enumerate() {
            out.push_str(&format!("# column_determined row {alpha} {row:?}\n"));
        }
        for line in &tensor.warnings {
            out.push_str(&format!("# {line}\n"));
        }
        let mut blocks: Vec<(String, [[f64; 6]; 3])> = vec![
            ("clamped e / e*bohr^-2".to_string(), tensor.clamped),
            ("clamped e / C*m^-2".to_string(), tensor.clamped_c_per_m2()),
            ("phase leg / e*bohr^-2".to_string(), tensor.phase_leg),
            ("AES leg / e*bohr^-2".to_string(), tensor.aes_leg),
            ("improper / e*bohr^-2".to_string(), tensor.improper),
            ("convective / e*bohr^-2".to_string(), tensor.convective),
        ];
        if let Some(relaxed) = &tensor.relaxed {
            blocks.push(("relaxed-ion e / e*bohr^-2".to_string(), relaxed.tensor));
            if let Some(c_per_m2) = tensor.relaxed_c_per_m2() {
                blocks.push(("relaxed-ion e / C*m^-2".to_string(), c_per_m2));
            }
            blocks.push((
                "relaxed-ion correction / e*bohr^-2".to_string(),
                relaxed.correction,
            ));
        }
        if let Some(d) = tensor.strain_charge {
            blocks.push((
                format!(
                    "strain-charge d ({}) / e*bohr*Eh^-1",
                    tensor.strain_charge_kind.unwrap_or("unlabelled")
                ),
                d,
            ));
            if let Some(pc_per_n) = tensor.strain_charge_pc_per_n() {
                blocks.push((
                    format!(
                        "strain-charge d ({}) / pC*N^-1",
                        tensor.strain_charge_kind.unwrap_or("unlabelled")
                    ),
                    pc_per_n,
                ));
            }
        }
        for (title, rows) in &blocks {
            out.push_str(&format!("# block {title}\n"));
            for row in rows {
                out.push_str(&format!(
                    "{:.16e} {:.16e} {:.16e} {:.16e} {:.16e} {:.16e}\n",
                    row[0], row[1], row[2], row[3], row[4], row[5]
                ));
            }
        }
        std::fs::write(path, out).map_err(|e| {
            crate::GxtbError::InvalidInput(format!(
                "failed to write the piezoelectric tensor {}: {e}",
                path.display()
            ))
        })?;
        println!("  wrote {}", path.display());
    }
    Ok(())
}

/// `--beta-process NAME [--beta-omega W1[,W2]]`: the frequency ARGUMENTS of
/// the first hyperpolarizability, resolved BEFORE the SCF.
///
/// `None` is the static tensor — `--beta` itself, on the static route, which
/// is the only route that takes an open shell, a solvent or an NN model. A
/// named process is `Some` and is reported after the SCF through
/// [`crate::response::dynamic_beta::dynamic_beta_from_state`].
///
/// # Errors
/// [`crate::GxtbError::InvalidInput`] for an unknown process, a missing,
/// superfluous or wrongly counted frequency, or one that is not a finite
/// magnitude; the sum rule is asserted by
/// [`crate::response::dynamic_beta::BetaFrequencies::validate`].
fn prepare_beta(
    process: Option<&str>,
    omegas: Option<&[f64]>,
    damping: Option<f64>,
    time_odd_exchange: bool,
) -> crate::Result<
    Option<(
        crate::response::dynamic_beta::BetaFrequencies,
        crate::response::dynamic_beta::DynamicBetaOptions,
    )>,
> {
    use crate::response::dynamic_beta::{BetaFrequencies, DynamicBetaOptions};
    let options = DynamicBetaOptions {
        damping,
        time_odd_exchange,
        ..DynamicBetaOptions::default()
    };
    options.validate()?;
    if let Some(values) = omegas {
        for value in values {
            if !value.is_finite() {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--beta-omega must be finite frequencies in Eh, got {value}"
                )));
            }
            if *value < 0.0 {
                return Err(crate::GxtbError::InvalidInput(format!(
                    "--beta-omega is a MAGNITUDE ({value} given): --beta-process fixes the \
                     signs of the two input frequencies (shg is (w, w), eope is (w, 0), or is \
                     (w, -w), sfg is (w1, w2), dfg is (w1, -w2)), so a negative value here \
                     would contradict the process rather than select a conjugate"
                )));
            }
        }
    }
    let process = process.unwrap_or("static");
    let count = omegas.map_or(0, <[f64]>::len);
    // One frequency for the one-frequency processes, two for sfg / dfg and
    // none for the static tensor: a request whose two halves disagree is
    // refused rather than answered by picking which half the caller meant.
    let one = |name: &str| -> crate::Result<f64> {
        match omegas {
            Some([w]) => Ok(*w),
            Some(_) if count > 1 => Err(crate::GxtbError::InvalidInput(format!(
                "--beta-process {name} takes ONE frequency (--beta-omega W), {count} were \
                 given; two frequencies belong to sfg / dfg"
            ))),
            _ => Err(crate::GxtbError::InvalidInput(format!(
                "--beta-process {name} needs --beta-omega W (Eh): it is a frequency-dependent \
                 process, and the static tensor is --beta-process static"
            ))),
        }
    };
    let two = |name: &str| -> crate::Result<(f64, f64)> {
        match omegas {
            Some([w1, w2]) => Ok((*w1, *w2)),
            _ => Err(crate::GxtbError::InvalidInput(format!(
                "--beta-process {name} needs --beta-omega W1,W2 (Eh), two frequencies; {count} \
                 were given"
            ))),
        }
    };
    let frequencies = match process {
        "static" => {
            if omegas.is_some_and(|values| values.iter().any(|w| *w != 0.0)) {
                return Err(crate::GxtbError::InvalidInput(
                    "--beta-process static takes no frequency: drop --beta-omega, or name the \
                     process the frequency belongs to (shg, eope, or, sfg, dfg)"
                        .to_string(),
                ));
            }
            // The static tensor goes through the static route, which takes
            // open shells, solvents and NN models. A damped or time-odd
            // request needs the dynamic driver, at the static arguments.
            return Ok((damping.is_some() || time_odd_exchange)
                .then(|| (BetaFrequencies::static_limit(), options)));
        }
        "shg" => BetaFrequencies::second_harmonic(one("shg")?),
        "eope" => BetaFrequencies::electro_optic(one("eope")?),
        "or" => BetaFrequencies::optical_rectification(one("or")?),
        "sfg" => {
            let (w1, w2) = two("sfg")?;
            BetaFrequencies::sum_frequency(w1, w2)
        }
        "dfg" => {
            let (w1, w2) = two("dfg")?;
            BetaFrequencies::difference_frequency(w1, w2)
        }
        other => {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--beta-process '{other}' is not a process: use static (beta(0; 0, 0)), shg \
                 (beta(-2w; w, w)), eope (the electro-optic Pockels effect beta(-w; w, 0)), or \
                 (optical rectification beta(0; w, -w)), sfg (beta(-(w1+w2); w1, w2)) or dfg \
                 (beta(-(w1-w2); w1, -w2))"
            )));
        }
    };
    // The sum rule, asserted on the ARGUMENTS before anything is solved.
    frequencies.validate()?;
    Ok(Some((frequencies, options)))
}

/// `--beta --beta-process NAME --beta-omega W[,W2]`: the first
/// hyperpolarizability at a set of frequency arguments, printed in the
/// standard `beta(-w_sigma; w1, w2)` notation so that SHG, the electro-optic
/// effect, optical rectification, SFG, DFG and the static tensor are visibly
/// one object at six sets of arguments (design §13 row `β(ω)`; theory §24 one
/// order down).
fn report_dynamic_beta(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    frequencies: &crate::response::dynamic_beta::BetaFrequencies,
    beta_options: &crate::response::dynamic_beta::DynamicBetaOptions,
) -> crate::Result<()> {
    let beta = crate::response::dynamic_beta::dynamic_beta_from_state(
        generated,
        options,
        frequencies,
        beta_options,
    )?;
    let legs = beta.frequencies.leg_frequencies();
    let ensemble = generated.electronic_state.electronic_kt.is_some_and(|kt| kt > 0.0);
    println!();
    println!(
        "{} / a.u. [experimental]: the first hyperpolarizability at these arguments ({})",
        beta.frequencies.label(),
        beta.frequencies.process()
    );
    if beta_options.time_odd_exchange {
        println!("  time-odd exchange included ((A-B) = Delta + K^-)");
    }
    if crate::solvation::cpcmx_post::requested(options)
        && beta.frequencies.is_static()
        && beta.damping.is_none()
    {
        println!("  route = AnalyticPostScfTaylor, omega_sigma = {:.8} Eh", beta.omega_sigma);
    } else if crate::solvation::cpcmx_post::requested(options) {
        println!("  route = PostScfQuasiEnergy, omega_sigma = {:.8} Eh", beta.omega_sigma);
        println!(
            "  incident frequencies (Eh): {:?}, width per field = {:.8} Eh",
            beta.frequencies.input,
            beta.damping.unwrap_or(0.0)
        );
    } else if let Some(width) = beta.damping {
        println!("  route = DampedDensityResponse, omega_sigma = {:.8} Eh", beta.omega_sigma);
        println!("  incident frequencies (Eh): {:?}, width per field = {width:.8} Eh", beta.frequencies.input);
    } else if ensemble && beta.frequencies.is_static() {
        println!("  route = AnalyticThermalEquilibrium, fixed electronic temperature and particle counts");
    } else if ensemble {
        println!("  route = UndampedEnsembleDensityResponse, omega_sigma = {:.8} Eh", beta.omega_sigma);
        println!("  incident frequencies (Eh): {:?}", beta.frequencies.input);
    } else {
        println!(
            "  omega_sigma = {:.8} Eh = {:.4} eV, the sum of the two inputs by construction; the \
             three first-order legs oscillate at {:+.6} {:+.6} {:+.6} Eh and there is NO \
             second-order pair (2n+1)",
            beta.omega_sigma,
            beta.omega_sigma * crate::response::HARTREE_TO_EV,
            legs[0],
            legs[1],
            legs[2]
        );
    }
    if let (Some(omega_1), Some(margin)) = (beta.lowest_excitation, beta.resonance_margin) {
        if ensemble {
            println!("  lowest ensemble excitation omega_1 = {omega_1:.8} Eh. The closest nonzero real leg is {margin:.6} Eh away");
        } else {
            println!(
                "  lowest RPA excitation omega_1 = {:.8} Eh = {:.4} eV; the WORST leg frequency \
                 sits {:.6} Eh from it (every leg was tested before any response solve)",
                omega_1,
                omega_1 * crate::response::HARTREE_TO_EV,
                margin
            );
        }
    }
    report_beta_cartesian_tensor(&beta.tensor);
    if let (Some(imaginary), Some(width)) = (&beta.tensor_imaginary, beta.damping) {
        const AXES: [&str; 3] = ["x", "y", "z"];
        println!("  imaginary beta tensor (damping per incident field = {width:.8} Eh):");
        for (a, plane) in imaginary.iter().enumerate() {
            println!("    a = {}:", AXES[a]);
            for row in plane {
                println!("      {:>16.6} {:>16.6} {:>16.6}", row[0], row[1], row[2]);
            }
        }
        if let Some(value) = beta.vector_z_imaginary() {
            println!("  vector_z_imaginary = {value:.6e} a.u.");
        }
    }
    println!(
        "  max |beta| = {:.6e}, beta_z = {:.6e}, {} response solves, worst relative solver \
         residual {:.3e}",
        beta.max_abs(),
        beta.vector_z(),
        beta.solve_count,
        beta.max_cg_residual
    );
    // Three permutation numbers meaning three different things, printed with
    // the difference spelled out rather than averaged into one word — the
    // `--gamma` report's rule one order down.
    if beta.damping.is_some() {
        println!("  complex input permutation residual {:.3e}, output permutation residual {:.3e}, full index dispersion {:.3e}",
            beta.intrinsic_asymmetry, beta.overall_permutation_residual, beta.kleinman_dispersion);
    } else if ensemble {
        println!("  real ensemble input permutation residual {:.3e}, output permutation residual {:.3e}, full index dispersion {:.3e}",
            beta.intrinsic_asymmetry, beta.overall_permutation_residual, beta.kleinman_dispersion);
    } else {
        println!(
            "  input-leg permutation residual {:.3e} over {} compared entries (the two INPUT legs \
             swapped with their frequencies - imposed by the assembly, so a GATE)",
            beta.intrinsic_asymmetry, beta.intrinsic_comparisons
        );
        println!(
            "  output-leg permutation residual {:.3e} over {} compared entries - the lossless \
             overall permutation symmetry, MEASURED and not gated; a count of ZERO means the \
             symmetry does not exist at these arguments (an output-leg swap needs -omega_sigma to \
             equal an input, which shg, eope and or never give)",
            beta.overall_permutation_residual, beta.overall_comparisons
        );
        println!(
            "  Kleinman (full 6-permutation) residual {:.3e} - at finite frequency a DISPERSION \
             measure, not an error; it vanishes as the arguments go static",
            beta.kleinman_dispersion
        );
    }
    println!("  provenance: {:?}", beta.provenance);
    for line in &beta.warnings {
        println!("{line}");
    }
    if !beta.converged {
        println!(
            "WARNING [cpscf] a response solve behind beta(w) did not converge; the tensor \
             above is reported with converged = false"
        );
    }
    Ok(())
}

/// `--gamma-process NAME [--gamma-omega W] [--gamma-damping G]` resolved into
/// the arguments of `gamma(-w_sigma; w1, w2, w3)` and the solver controls.
///
/// Every check here is ahead of the SCF and of every driver, and none of them
/// needs the molecule: a contradictory request (a frequency on the static
/// process, a process with no frequency, a misspelled process) is a typo that
/// must cost nothing.
///
/// # Errors
/// [`crate::GxtbError::InvalidInput`] for an unknown process, a missing or
/// superfluous frequency, or a frequency that is not a finite magnitude; the
/// sum rule and the pairing identities are asserted by
/// [`crate::response::dynamic_hyperpolarizability::GammaFrequencies::validate`].
fn prepare_gamma(
    process: Option<&str>,
    omega: Option<f64>,
    damping: Option<f64>,
    time_odd_exchange: bool,
) -> crate::Result<(
    crate::response::dynamic_hyperpolarizability::GammaFrequencies,
    crate::response::dynamic_hyperpolarizability::DynamicGammaOptions,
)> {
    use crate::response::dynamic_hyperpolarizability::{DynamicGammaOptions, GammaFrequencies};
    let process = process.unwrap_or("static");
    if let Some(value) = omega {
        if !value.is_finite() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--gamma-omega must be a finite frequency in Eh, got {value}"
            )));
        }
        if value < 0.0 {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--gamma-omega is a MAGNITUDE ({value} given): --gamma-process fixes the signs \
                 of the three input frequencies (thg is (w, w, w), kerr is (w, w, -w), dc-kerr \
                 is (w, 0, 0)), so a negative value here would contradict the process rather \
                 than select a conjugate"
            )));
        }
    }
    // A named process needs its frequency, and the static one must NOT be
    // given one: `--gamma-process static --gamma-omega 0.05` is a request
    // whose two halves disagree, and answering it would mean picking which
    // half the caller meant.
    let dynamic = |name: &str| -> crate::Result<f64> {
        omega.ok_or_else(|| {
            crate::GxtbError::InvalidInput(format!(
                "--gamma-process {name} needs --gamma-omega W (Eh): it is a frequency-dependent \
                 process, and the static tensor is --gamma-process static"
            ))
        })
    };
    let frequencies = match process {
        "static" => {
            if omega.is_some_and(|value| value != 0.0) {
                return Err(crate::GxtbError::InvalidInput(
                    "--gamma-process static takes no frequency: drop --gamma-omega, or name the \
                     process the frequency belongs to (thg, kerr, dc-kerr)"
                        .to_string(),
                ));
            }
            GammaFrequencies::static_limit()
        }
        "thg" => GammaFrequencies::third_harmonic(dynamic("thg")?),
        "kerr" => GammaFrequencies::optical_kerr(dynamic("kerr")?),
        "dc-kerr" => GammaFrequencies::dc_kerr(dynamic("dc-kerr")?),
        other => {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--gamma-process '{other}' is not a process: use static (gamma(0; 0, 0, 0)), \
                 thg (gamma(-3w; w, w, w)), kerr (the optical Kerr effect gamma(-w; w, w, -w)) \
                 or dc-kerr (the electro-optical gamma(-w; w, 0, 0))"
            )));
        }
    };
    // The sum rule and the three pairing-frequency equalities, asserted on
    // the ARGUMENTS before anything is solved (theory 24.3).
    frequencies.validate()?;
    let options = DynamicGammaOptions {
        damping,
        time_odd_exchange,
        ..DynamicGammaOptions::default()
    };
    options.validate()?;
    Ok((frequencies, options))
}

/// `--gamma [--gamma-process NAME --gamma-omega W]`: the second
/// hyperpolarizability, printed in the standard
/// `gamma(-w_sigma; w1, w2, w3)` notation so that THG, the optical Kerr
/// effect and the static tensor are visibly one object at three sets of
/// arguments (design §13 row `gamma`, §10 dynamic polarizability; theory §24).
fn report_gamma(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    frequencies: &crate::response::dynamic_hyperpolarizability::GammaFrequencies,
    gamma_options: &crate::response::dynamic_hyperpolarizability::DynamicGammaOptions,
) -> crate::Result<()> {
    let gamma = crate::response::dynamic_hyperpolarizability::dynamic_gamma_from_state(
        generated,
        options,
        frequencies,
        gamma_options,
    )?;
    let legs = gamma.frequencies.leg_frequencies();
    let pairs = gamma.frequencies.pair_frequencies();
    let ensemble = generated.electronic_state.electronic_kt.is_some_and(|kt| kt > 0.0);
    println!(
        "{} / a.u. [experimental]: the second hyperpolarizability at these arguments",
        gamma.frequencies.label()
    );
    if gamma_options.time_odd_exchange {
        println!("  time-odd exchange included ((A-B) = Delta + K^-)");
    }
    if crate::solvation::cpcmx_post::requested(options)
        && gamma.frequencies.is_static()
        && gamma.damping.is_none()
    {
        println!("  route = AnalyticPostScfTaylor, omega_sigma = {:.8} Eh", gamma.omega_sigma);
    } else if crate::solvation::cpcmx_post::requested(options) {
        println!("  route = PostScfQuasiEnergy, omega_sigma = {:.8} Eh", gamma.omega_sigma);
        println!(
            "  incident frequencies (Eh): {:?}, width per field = {:.8} Eh",
            gamma.frequencies.input,
            gamma.damping.unwrap_or(0.0)
        );
    } else if let Some(width) = gamma.damping {
        println!("  route = DampedDensityResponse, omega_sigma = {:.8} Eh", gamma.omega_sigma);
        println!("  incident frequencies (Eh): {:?}, width per field = {width:.8} Eh", gamma.frequencies.input);
    } else if ensemble && gamma.frequencies.is_static() {
        println!("  route = AnalyticThermalEquilibrium, fixed electronic temperature and particle counts");
    } else if ensemble {
        println!("  route = UndampedEnsembleDensityResponse, omega_sigma = {:.8} Eh", gamma.omega_sigma);
        println!("  incident frequencies (Eh): {:?}", gamma.frequencies.input);
    } else {
        println!(
            "  omega_sigma = {:.8} Eh = {:.4} eV, the sum of the three inputs BY CONSTRUCTION and \
             re-checked in floating point; what is genuinely ASSERTED is the three \
             PAIRING-frequency equalities that follow from it (theory section 24.3) - without them \
             a pairing would not be one frequency-consistent object",
            gamma.omega_sigma,
            gamma.omega_sigma * crate::response::HARTREE_TO_EV
        );
        println!(
            "  first-order legs oscillate at {:+.6} {:+.6} {:+.6} {:+.6} Eh; the six second-order \
             pairs at {:+.6} {:+.6} {:+.6} {:+.6} {:+.6} {:+.6} Eh",
            legs[0],
            legs[1],
            legs[2],
            legs[3],
            pairs[0],
            pairs[1],
            pairs[2],
            pairs[3],
            pairs[4],
            pairs[5]
        );
    }
    if let (Some(omega_1), Some(margin)) = (gamma.lowest_excitation, gamma.resonance_margin) {
        if ensemble {
            println!("  lowest ensemble excitation omega_1 = {omega_1:.8} Eh. The closest nonzero real leg or pair is {margin:.6} Eh away");
        } else {
            println!(
                "  lowest RPA excitation omega_1 = {:.8} Eh = {:.4} eV; the WORST object frequency \
                 sits {:.6} Eh from it (every object was tested before any response solve)",
                omega_1,
                omega_1 * crate::response::HARTREE_TO_EV,
                margin
            );
        }
    }
    println!("  tensor gamma[a][b][c][d], one 3x3 block (rows = c, columns = d) per (a, b):");
    const AXES: [&str; 3] = ["x", "y", "z"];
    for (a, cube) in gamma.tensor.iter().enumerate() {
        for (b, plane) in cube.iter().enumerate() {
            println!("    ({}, {}):", AXES[a], AXES[b]);
            for row in plane {
                println!("      {:>16.6} {:>16.6} {:>16.6}", row[0], row[1], row[2]);
            }
        }
    }
    if let (Some(imaginary), Some(width)) = (&gamma.tensor_imaginary, gamma.damping) {
        println!("  imaginary gamma tensor (damping per incident field = {width:.8} Eh):");
        for (a, cube) in imaginary.iter().enumerate() {
            for (b, plane) in cube.iter().enumerate() {
                println!("    ({}, {}):", AXES[a], AXES[b]);
                for row in plane {
                    println!("      {:>16.6} {:>16.6} {:>16.6}", row[0], row[1], row[2]);
                }
            }
        }
        if let Some(value) = gamma.isotropic_average_imaginary() {
            println!("  isotropic_average_imaginary = {value:.6e} a.u.");
        }
    }
    println!(
        "  max |gamma| = {:.6e}, isotropic average = {:.6e} a.u., {} response solves, worst \
         relative solver residual {:.3e}",
        gamma.max_abs(),
        gamma.isotropic_average(),
        gamma.solve_count,
        gamma.max_cg_residual
    );
    // THREE permutation numbers, meaning three different things, printed
    // with the difference spelled out rather than averaged into one word
    // (theory 24.6): a gate, an open measurement, and a dispersion measure.
    if gamma.damping.is_some() {
        println!("  complex input permutation residual {:.3e}, output permutation residual {:.3e}, full index dispersion {:.3e}",
            gamma.intrinsic_asymmetry, gamma.overall_permutation_residual, gamma.kleinman_dispersion);
    } else if ensemble {
        println!("  real ensemble input permutation residual {:.3e}, output permutation residual {:.3e}, full index dispersion {:.3e}",
            gamma.intrinsic_asymmetry, gamma.overall_permutation_residual, gamma.kleinman_dispersion);
    } else {
        println!(
            "  input-leg permutation residual {:.3e} (the three INPUT legs permuted WITH their \
             frequencies - the assembly imposes this structurally, so it is a GATE)",
            gamma.intrinsic_asymmetry
        );
        println!(
            "  output-leg permutation residual {:.3e} - the LOSSLESS overall permutation \
             symmetry, which is just as true of the exact response but is NOT imposed by the \
             2n+2 assembly, so it is MEASURED rather than gated. It is testable only when an \
             input leg carries the output's signed frequency, which of the four processes only \
             the optical Kerr effect does; there it grows as w^2 and is an OPEN QUESTION \
             recorded in theory 24.6, not a passing gate. An exact zero here means the \
             arguments give nothing to compare, not that the identity was checked",
            gamma.overall_permutation_residual
        );
        println!(
            "  Kleinman (full 24-permutation) residual {:.3e} - at finite frequency this is a \
             DISPERSION measure, not an error: it is the amount by which the tensor depends on \
             WHICH leg carries which frequency, and it vanishes as the arguments go static",
            gamma.kleinman_dispersion
        );
    }
    println!("  provenance: {:?}", gamma.provenance);
    for line in &gamma.warnings {
        println!("{line}");
    }
    if !gamma.converged {
        println!(
            "WARNING [cpscf] a response solve behind gamma did not converge; the tensor above \
             is reported with converged = false"
        );
    }
    Ok(())
}

/// `--alpha-omega w1[,w2,...]`: the frequency-dependent polarizability
/// (design §10 (dynamic polarizability)). Frequencies are HARTREE.
fn report_dynamic_polarizability(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    omegas: &[f64],
    damping: Option<f64>,
    time_odd_exchange: bool,
) -> crate::Result<()> {
    use crate::response::dynamic_polarizability::{
        DynamicPolarizabilityOptions, dynamic_polarizability_with_damping,
        dynamic_polarizability_with_options,
    };
    let config = crate::response::ResponseSolverConfig::default();
    let dynamic = DynamicPolarizabilityOptions {
        time_odd_exchange,
        ..DynamicPolarizabilityOptions::default()
    };
    let results = match damping {
        Some(width) => dynamic_polarizability_with_damping(
            generated, options, &config, omegas, &dynamic, width,
        ),
        None => dynamic_polarizability_with_options(generated, options, &config, omegas, &dynamic),
    }?;
    if time_odd_exchange {
        println!("alpha(w): time-odd exchange included ((A-B) = Delta + K^-)");
    }
    let ensemble = damping.is_some() || generated.electronic_state.electronic_kt.is_some_and(|kt| kt > 0.0);
    // `omega_1` is a property of the REFERENCE, not of a frequency, so it is
    // printed once: repeating it per omega would invite a reader to think the
    // gate moved between them.
    let post_scf = crate::solvation::cpcmx_post::requested(options);
    if let Some(first) = results.first() && post_scf {
        println!(
            "alpha(w): post-SCF CPCM-X, conductor response plus the restoring quasi-energy term; lowest conductor RPA excitation = {:.8} Eh",
            first.lowest_excitation
        );
    }
    let iterated_basis = crate::response::polarizability::has_iterated_basis(generated, options);
    if iterated_basis && !results.is_empty() {
        println!("alpha(0): static response of the iterated q-vSZP basis");
    }
    if let Some(first) = results.first() && !ensemble && !post_scf && !iterated_basis {
        println!(
            "alpha(omega): lowest RPA excitation omega_1 = {:.8} Eh = {:.4} eV \
             (every requested frequency was validated against it before any solve)",
            first.lowest_excitation,
            first.lowest_excitation * crate::response::HARTREE_TO_EV
        );
    }
    if let Some(first) = results.first() && ensemble {
        if first.lowest_excitation.is_finite() {
            println!("alpha(omega): lowest ensemble excitation = {:.8} Eh", first.lowest_excitation);
        } else {
            println!("alpha(omega): the ensemble has no active transition poles");
        }
    }
    for alpha in &results {
        println!(
            "dynamic dipole polarizability at omega = {:.8} Eh = {:.4} eV / a.u. \
             (rows = x, y, z):",
            alpha.omega,
            alpha.omega * crate::response::HARTREE_TO_EV
        );
        for row in &alpha.tensor {
            println!("  {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
        }
        if ensemble || post_scf {
            println!("  response regime = {}", alpha.regime.label());
        }
        if let (Some(width), Some(imaginary)) = (alpha.damping, &alpha.tensor_imaginary) {
            println!("  imaginary dipole polarizability / a.u. (damping {width:.8} Eh):");
            for row in imaginary {
                println!("  {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
            }
        }
        println!(
            "  isotropic alpha(omega) = {:.6} a.u.  (residual {:.3e}, {} operator \
             applications)",
            alpha.isotropic(),
            alpha.max_cg_residual,
            alpha.iterations
        );
        for line in &alpha.warnings {
            println!("{line}");
        }
    }
    Ok(())
}

/// The spinor SCF settings the spiral, DMI and anisotropy reports run with:
/// damping-only (the spinor SCF declines DIIS and a level shift by name), the
/// 0.4 damping the commensurate lab-frame spin spiral gates converge with, and a long budget.
fn spiral_scf_options() -> crate::scf::ScfOptions {
    let mut options = crate::spin::SpinOrbitScfOptions::default().scf;
    options.damping = 0.4;
    options.max_cycles = 5000;
    options
}

/// `q_s` in Cartesian bohr⁻¹ from its fractions of the PRIMITIVE reciprocal
/// lattice (`b_i` with `a_i·b_j = 2π δ_ij`).
fn spiral_wavevector(primitive: &crate::periodic::Lattice, fraction: [f64; 3]) -> [f64; 3] {
    let b = primitive.reciprocal();
    let mut q = [0.0_f64; 3];
    for (j, f) in fraction.iter().enumerate() {
        for (component, value) in q.iter_mut().enumerate() {
            *value += f * b[j][component];
        }
    }
    q
}

/// `--spin-spiral F1,F2,F3 --spiral-factors N1 N2 N3 [--spiral-cone DEG] [--dmi]`:
/// `E(q_s)` of the commensurate lab-frame spiral on the Born–von-Kármán
/// torus the run was built on (design §9.3 (the commensurate lab-frame spin spiral), the symmetry-projected spinor
/// SCF), and with `--dmi` its odd-in-`q_s` spin–orbit part (the Dzyaloshinskii-Moriya interaction).
#[allow(clippy::too_many_arguments)]
fn report_spin_spiral(
    generated: &mut crate::GeneratedScfState,
    primitive: &crate::periodic::Lattice,
    fraction: [f64; 3],
    factors: [usize; 3],
    cone_degrees: f64,
    soc: Option<&crate::spin::ZetaModel>,
    run_dmi: bool,
) -> crate::Result<()> {
    let q_s = spiral_wavevector(primitive, fraction);
    let request = crate::spin::LabFrameSpiral {
        spiral: crate::spin::SpinSpiral { q_s },
        cone_angle: cone_degrees.to_radians(),
        primitive: primitive.clone(),
        factors,
        global_rotation: crate::spin::SpinRotation::identity(),
        route: crate::spin::NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder,
    };
    let options = spiral_scf_options();
    let energy = crate::spin::projected_lab_frame_spiral_energy(generated, &request, &options)?;
    println!();
    println!(
        "spin spiral [experimental] (design §9.3 (the commensurate lab-frame spin spiral), the symmetry-projected spinor SCF): q_s = \
         {:.6} {:.6} {:.6} bohr^-1 = {:?} of the primitive reciprocal lattice, cone angle {:.2} \
         deg, {} cells",
        q_s[0], q_s[1], q_s[2], fraction, cone_degrees, energy.cells
    );
    println!(
        "  E(q_s) = {:.10} Eh on the torus = {:.10} Eh/cell ({} cycles, converged {}); max |m_A| \
         = {:.6}, generalized-translation residual {:.3e}, max |P^ab| = {:.3e}, collinear \
         branch {}",
        energy.energy,
        energy.energy_per_cell,
        energy.cycles,
        energy.converged,
        energy.moment_magnitude,
        energy.spiral_residual,
        energy.transverse_density_max_abs,
        energy.collinear_branch
    );
    for (atom, m) in energy.atom_magnetization.iter().enumerate() {
        println!(
            "    atom {atom:>3}: m = {:+.6} {:+.6} {:+.6}",
            m[0], m[1], m[2]
        );
    }
    for line in &energy.warnings {
        println!("{line}");
    }
    if run_dmi {
        let model = soc.ok_or_else(|| {
            crate::GxtbError::InvalidInput("--dmi needs a zeta source".to_string())
        })?;
        let dmi = crate::spin::dzyaloshinskii_moriya(generated, &request, model, &options)?;
        println!();
        println!(
            "Dzyaloshinskii-Moriya energy [experimental] (the Dzyaloshinskii-Moriya interaction): the ODD-in-q_s part of \
             the spin-orbit energy, per cell"
        );
        println!(
            "  zeta provenance: {}",
            dmi.operator.parameters.provenance()
        );
        println!(
            "  reference (no H_SO, projected): E0(+q) = {:.10}, E0(-q) = {:.10} Eh/cell, odd part \
             {:+.3e} (a structural zero)",
            dmi.reference_plus.energy_per_cell,
            dmi.reference_minus.energy_per_cell,
            dmi.reference_odd_part
        );
        println!(
            "  first order <H_SO> on the spiral states: E1(+q) = {:+.6e}, E1(-q) = {:+.6e} \
             Eh/cell -> E_DM = {:+.6e} Eh/cell (exactly linear in zeta), even part {:+.6e}",
            dmi.first_order_plus,
            dmi.first_order_minus,
            dmi.d_first_order,
            dmi.symmetric_first_order
        );
        println!(
            "  self-consistent (H_SO in the unconstrained spinor Fock): E(+q) = {:.10}, E(-q) = \
             {:.10} Eh/cell -> odd part {:+.6e}; in the spiral sector: {} (residuals {:.3e} / \
             {:.3e})",
            dmi.self_consistent_plus.energy_per_cell,
            dmi.self_consistent_minus.energy_per_cell,
            dmi.d_self_consistent,
            dmi.self_consistent_in_sector,
            dmi.self_consistent_plus.spiral_residual,
            dmi.self_consistent_minus.spiral_residual
        );
        for line in &dmi.warnings {
            println!("{line}");
        }
    }
    Ok(())
}

/// `--anisotropy AXES` with a zeta source: the magnetic anisotropy energy
/// over the requested moment directions (magnetic anisotropy), force theorem and
/// self-consistent, printed side by side.
fn report_anisotropy(
    generated: &mut crate::GeneratedScfState,
    model: &crate::spin::ZetaModel,
    axes: &[[f64; 3]],
) -> crate::Result<()> {
    let report = crate::spin::magnetic_anisotropy(
        generated,
        model,
        axes,
        &crate::spin::SpinOrbitScfOptions::default(),
    )?;
    println!();
    println!(
        "magnetic anisotropy [experimental] (magnetic anisotropy): the unconstrained self-consistent \
         spinor SCF (the deliverable where the moment deviation is small) beside the force \
         theorem (one spinor diagonalization per axis with H_SO on the rotated collinear \
         reference, the non-self-consistent second order); energies relative to the first \
         axis"
    );
    println!(
        "  zeta provenance: {}",
        report.operator.parameters.provenance()
    );
    println!(
        "  zero-zeta reference E_el = {:.10} Eh; reference band-energy spread over the axes \
         {:.3e} Eh (a structural zero by SU(2) covariance)",
        report.reference_energy, report.reference_band_spread
    );
    println!(
        "  {:>24} {:>16} {:>16} {:>16} {:>16} {:>10}",
        "axis", "FT shift", "FT anisotropy", "SC shift", "SC anisotropy", "moment dev"
    );
    for (entry, (ft, sc)) in report.axes.iter().zip(
        report
            .force_theorem_anisotropy
            .iter()
            .zip(&report.self_consistent_anisotropy),
    ) {
        let deviation = match entry.moment_deviation {
            Some(value) => format!("{value:.3e}"),
            None => "no moment".to_string(),
        };
        println!(
            "  {:>+7.4} {:>+7.4} {:>+7.4} {:>+16.6e} {:>+16.6e} {:>+16.6e} {:>+16.6e} {:>10}",
            entry.axis[0],
            entry.axis[1],
            entry.axis[2],
            entry.force_theorem_shift,
            ft,
            entry.self_consistent_shift,
            sc,
            deviation
        );
    }
    for line in &report.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--anisotropy "x,y,z;x,y,z;..."`: semicolon-separated directions.
fn parse_axes(text: &str) -> crate::Result<Vec<[f64; 3]>> {
    let mut axes = Vec::new();
    for (index, triple) in text.split(';').enumerate() {
        let fields: Vec<&str> = triple.split(',').map(str::trim).collect();
        if fields.len() != 3 {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--anisotropy direction {} is {triple:?}: expected x,y,z",
                index + 1
            )));
        }
        let mut axis = [0.0_f64; 3];
        for (component, field) in fields.iter().enumerate() {
            axis[component] = field.parse().map_err(|_| {
                crate::GxtbError::InvalidInput(format!(
                    "--anisotropy direction {}: {field:?} is not a number",
                    index + 1
                ))
            })?;
        }
        axes.push(axis);
    }
    Ok(axes)
}

/// `--spin-orbit (--soc-zeta PATH | --soc-model NAME)`: `H_SO` in the spinor
/// Fock (spin-orbit coupling in the spinor Fock, design §8.7 / §9.3), reported as the difference of two
/// spinor SCFs on one code path, with the `ζ` provenance printed first.
fn report_spin_orbit(
    generated: &mut crate::GeneratedScfState,
    model: &crate::spin::ZetaModel,
) -> crate::Result<()> {
    let report = crate::spin::spin_orbit_scf(
        generated,
        model,
        &crate::spin::SpinOrbitScfOptions::default(),
    )?;
    println!();
    println!(
        "spin-orbit coupling [experimental]: H_SO = sum_A sum_l zeta(Z_A, l) L.S in the spinor \
         Fock (spin-orbit coupling in the spinor Fock), {} shell(s) with l >= 1 on the AO x spin basis",
        report.operator.shells.len()
    );
    println!(
        "  zeta provenance: {}",
        report.operator.parameters.provenance()
    );
    println!(
        "  zeta limitation: {}",
        report.operator.parameters.limitation()
    );
    for shell in &report.operator.shells {
        println!(
            "    atom {:>3} (Z = {:>3}) l = {}  zeta = {:.6e} Eh",
            shell.atom, shell.atomic_number, shell.l, shell.zeta
        );
    }
    println!(
        "  H_SO Hermiticity residual {:.3e} (measured, never symmetrized), max |H_SO| = {:.6e} Eh",
        report.operator.hermiticity_residual, report.operator.max_abs
    );
    println!(
        "  spinor SCF without H_SO: E_el = {:.10} Eh ({} cycles, converged {}); with H_SO: \
         E_el = {:.10} Eh ({} cycles, converged {})",
        report.reference.energy_electronic,
        report.reference.cycles,
        report.reference.converged,
        report.result.energy_electronic,
        report.result.cycles,
        report.result.converged
    );
    println!(
        "  spin-orbit energy E_el(zeta) - E_el(0) = {:+.6e} Eh = {:+.4} meV; first order <H_SO>_0 \
         = {:+.3e} Eh (exactly zero for a real collinear reference: L_z is imaginary against a \
         real density), relaxation {:+.6e} Eh; <H_SO> at the converged spinor density {:+.6e} Eh",
        report.energy_shift,
        report.energy_shift * crate::response::HARTREE_TO_EV * 1.0e3,
        report.first_order,
        report.relaxation,
        report.expectation
    );
    let levels = &report.result.orbital_energies;
    let reference = &report.reference.orbital_energies;
    let shown = levels.len().min(reference.len()).min(16);
    println!(
        "  lowest {shown} spinor levels (Eh): with H_SO against the zero-zeta reference, and \
         their difference"
    );
    for k in 0..shown {
        println!(
            "    {k:>3}  {:>14.8}  {:>14.8}  {:>+12.3e}",
            levels[k],
            reference[k],
            levels[k] - reference[k]
        );
    }
    for line in &report.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--spin-susceptibility`: `chi_spin(A,A') = d m_A / d h_A'` (design §9.1),
/// atom-resolved, with the sum rule as a MEASURED number.
/// `--magnon`: the transverse (spin-flip) susceptibility `chi+-(q = 0)` of a
/// molecular reference (design §9.3, the molecular magnon steps), printed the way
/// `--spin-susceptibility` prints its longitudinal counterpart, with every
/// identity the library measures beside the numbers.
fn report_magnon(
    generated: &mut crate::GeneratedScfState,
    molecule: &Molecule,
) -> crate::Result<()> {
    let chi = crate::spin::magnon::magnon_susceptibility(
        generated,
        crate::spin::noncollinear::MagnonPerturbation { q: [0.0; 3] },
    )?;
    let atoms = chi.atom_resolved(molecule.len())?;
    let reference = if generated.unrestricted_scf.is_some() {
        "uhf (per-spin spin-flip pairs)"
    } else {
        "rhf (the triplet spin-flip response at P/2, P/2)"
    };
    println!(
        "magnon susceptibility chi+-(q = 0) / a.u. [experimental] (atom-resolved, real part; \
         reference {reference}, {} shells): the response of m+ = m_x + i m_y on shell l to a \
         transverse field on shell l' (E = -h.m_x), from the spin-flip operator D + K \
         (transverse W plus spin-flip exchange; the charge legs are silent), solved DEFLATED \
         against the Goldstone mode",
        chi.re.nrows()
    );
    print!("      ");
    for column in 0..atoms.ncols() {
        print!("{column:>13}");
    }
    println!();
    for row in 0..atoms.nrows() {
        let symbol =
            crate::molecule::element_symbol(molecule.atoms()[row].atomic_number).unwrap_or("X");
        print!("  {row:>2} {symbol:<2}");
        for column in 0..atoms.ncols() {
            print!("{:>13.6}", atoms[(row, column)]);
        }
        println!();
    }
    println!(
        "  Goldstone (D+K)[U_rot] = {:.3e} (gate 1e-8: a uniform rotation must cost nothing; \
         the number that says the kernel is the covariant one)",
        chi.goldstone_residual
    );
    println!(
        "  Hermiticity max |chi(l,l') - conj chi(l',l)| = {:.3e} (asserted, never symmetrized); \
         uniform-field sum rule max_l |sum_l' chi(l,l')| = {:.3e} (the uniform field IS the \
         Goldstone vector); scale max |chi| = {:.6}",
        chi.hermiticity_residual,
        chi.sum_rule_residual(),
        chi.max_abs()
    );
    println!("  {}", chi.goldstone_note);
    println!(
        "  converged {} reference_converged {} reference_rms_residual {:.12e} reference_cycles {} \
         response_converged {} response_relative_residual {:.12e} response_applications {}",
        chi.converged, chi.reference_converged, chi.reference_residual, chi.reference_cycles,
        chi.response_converged, chi.solver_residual, chi.iterations,
    );
    println!("  provenance {:?}", chi.provenance);
    for line in &chi.warnings {
        println!("{line}");
    }
    Ok(())
}

fn report_spin_susceptibility(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    molecule: &Molecule,
) -> crate::Result<()> {
    let chi = crate::spin::collinear::local_spin_susceptibility(generated, options)?;
    let atoms = chi.atom_resolved(molecule.len())?;
    let reference = match chi.reference {
        crate::spin::collinear::SpinReference::ClosedShell => "rhf-triplet",
        crate::spin::collinear::SpinReference::Unrestricted => "uhf",
    };
    println!(
        "local spin susceptibility chi(A,A') / a.u. (atom-resolved; reference {reference}, \
         {} shells):",
        chi.chi.nrows()
    );
    print!("      ");
    for column in 0..atoms.ncols() {
        print!("{column:>13}");
    }
    println!();
    for row in 0..atoms.nrows() {
        let symbol =
            crate::molecule::element_symbol(molecule.atoms()[row].atomic_number).unwrap_or("X");
        print!("  {row:>2} {symbol:<2}");
        for column in 0..atoms.ncols() {
            print!("{:>13.6}", atoms[(row, column)]);
        }
        println!();
    }
    // Both identities are MEASURED, never imposed: summing the local
    // perturbations rebuilds the UNIFORM spin field, whose occupied-virtual
    // block vanishes exactly, and chi is a mixed second derivative built
    // asymmetrically (row from the density response, column from the solve).
    println!(
        "  sum rule max_A |sum_A' chi(A,A')| = {:.3e} a.u. (scale max |chi| = {:.6})",
        chi.sum_rule_residual(),
        chi.max_abs()
    );
    println!(
        "  symmetry max |chi(A,A') - chi(A',A)| = {:.3e} a.u. (a Maxwell relation, \
         asserted not imposed)",
        chi.symmetry_residual()
    );
    println!("  provenance {:?}", chi.provenance);
    for line in &chi.warnings {
        println!("{line}");
    }
    if !chi.converged {
        println!(
            "WARNING [cpscf] a spin response solve behind this susceptibility did not \
             converge; every number above inherits that verdict"
        );
    }
    Ok(())
}

/// `--magnetizability-gradient`: `dχ/dR` of the static magnetizability.
fn report_magnetizability_gradient(
    calculator: &GxtbCalculator,
    generated: &crate::integrals::GeneratedScfState,
    molecule: &Molecule,
) -> crate::error::Result<()> {
    let result = crate::magnetic::magnetizability_geometry_gradient(
        calculator,
        generated,
        crate::magnetic::MagneticModel::LondonPhasePlusTmag,
    )?;
    println!("magnetizability derivative dchi/dR (a.u. per bohr) [experimental]:");
    println!("  atom axis        xx            yy            zz            xy            xz            yz");
    for (coordinate, tensor) in result.derivative.iter().enumerate() {
        let atom = coordinate / 3;
        print!(
            "  {:>4}{:<3} {}",
            atom + 1,
            crate::molecule::element_symbol(molecule.atoms()[atom].atomic_number).unwrap_or("?"),
            ["x", "y", "z"][coordinate % 3]
        );
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            print!(" {:+.6e}", tensor[a][b]);
        }
        println!();
    }
    println!(
        "  sum over the atoms: {:.3e}; response residual {:.3e}",
        result.translation_residual, result.max_cg_residual
    );
    for line in &result.warnings {
        println!("{line}");
    }
    if !result.converged {
        println!("WARNING [cpscf] the magnetizability derivative did not converge");
    }
    Ok(())
}

/// `--cotton-mouton`: the Cotton–Mouton hypermagnetizability `η(B,B,F,F)`
/// (design §13, theory §33, the Cotton-Mouton hypermagnetizability), with the identities that certify it
/// printed beside the numbers rather than asserted out of sight.
fn report_cotton_mouton(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    temperature: Option<f64>,
    iterations: Option<usize>,
) -> crate::Result<()> {
    // With a temperature the scalar is built on top of the tensor in ONE
    // pass (the constant computes eta itself); without one the tensor alone.
    let mut config = crate::response::ResponseSolverConfig::default();
    if let Some(n) = iterations { config.max_iterations = n; }
    let (cm, constant) = match temperature {
        Some(kelvin) => {
            let constant = crate::magnetic::cotton_mouton_constant(
                generated,
                options,
                crate::magnetic::MagneticModel::LondonPhasePlusTmag,
                &config,
                kelvin,
            )?;
            (constant.hypermagnetizability.clone(), Some(constant))
        }
        None => (
            crate::magnetic::cotton_mouton_hypermagnetizability(
                generated,
                options,
                crate::magnetic::MagneticModel::LondonPhasePlusTmag,
                &config,
            )?,
            None,
        ),
    };
    println!(
        "Cotton-Mouton hypermagnetizability eta(B,B,F,F) = -d^4E/dB_a dB_b dF_c dF_d / a.u. \
         (London phase + T^mag; analytic 2n+2 assembly, theory 33):"
    );
    let axis = ["x", "y", "z"];
    for a in 0..3 {
        for b in a..3 {
            println!(
                "  eta[B_{}][B_{}] (rows F_c, columns F_d):",
                axis[a], axis[b]
            );
            for c in 0..3 {
                print!("    {}", axis[c]);
                for d in 0..3 {
                    print!("{:>16.8e}", cm.eta[a][b][c][d]);
                }
                println!();
            }
        }
    }
    println!(
        "  anisotropy delta_eta = (1/15) sum_ab (3 eta_abab - eta_aabb) = {:.10e} a.u.",
        cm.anisotropy
    );
    // Every one of these is a measurement of the assembly, not a property
    // imposed on it: the pairing identity contracts different objects on its
    // two sides, the index symmetries are not symmetric row by row, and the
    // charge chain's exact two-point form rests on the affinity reported.
    println!(
        "  pairing identity rho^(cd)(x^(ab)) = rho^(ab)(x^(cd)): {:.3e} relative (MEASURED)",
        cm.pairing_asymmetry
    );
    println!(
        "  index symmetry: B_a<->B_b {:.3e}, F_c<->F_d {:.3e} relative (MEASURED, not imposed)",
        cm.index_symmetry_magnetic, cm.index_symmetry_field
    );
    println!(
        "  exchange charge-chain affinity in the shell charges: {:.3e} (the chain terms are \
         exact two-point identities on it)",
        cm.charge_chain_nonlinearity
    );
    println!("  largest response residual = {:.3e}", cm.max_residual);
    for line in &cm.warnings {
        println!("{line}");
    }
    if !cm.converged {
        println!(
            "WARNING [cpscf] a response solve behind this hypermagnetizability did not \
             converge; every number above inherits that verdict"
        );
    }
    if let Some(constant) = constant {
        println!(
            "Cotton-Mouton constant at {} K (Buckingham-Pople): _mC = (2 pi N_A / 27)[delta_eta + \
             (2/(15 kT)) Delta(alpha chi)], Delta(alpha chi) = 1/2 sum_ab (3 alpha_ab chi_ab - \
             alpha_aa chi_bb)",
            constant.temperature_kelvin
        );
        println!(
            "  delta_eta (temperature independent) = {:+.10e} a.u.",
            constant.delta_eta
        );
        println!(
            "  Delta(alpha chi) = {:+.10e} a.u., Langevin term (2/(15 kT)) Delta(alpha chi) = \
             {:+.10e} a.u. (kT = {:.6e} Eh)",
            constant.delta_alpha_chi, constant.langevin, constant.kt
        );
        println!(
            "  bracket delta_eta + Langevin = {:+.10e} a.u.; _mC = {:+.10e} cm^3 G^-2 mol^-1 \
             (1 a.u. of eta = {:.6e} cm^3 G^-2)",
            constant.bracket,
            constant.molar_constant_cgs,
            crate::magnetic::ETA_AU_TO_CM3_PER_GAUSS2
        );
        let axis = ["x", "y", "z"];
        for (label, tensor) in [
            ("alpha", &constant.polarizability),
            ("chi", &constant.magnetizability),
        ] {
            for a in 0..3 {
                println!(
                    "  {label}[{}][.] = {:+.10e} {:+.10e} {:+.10e}",
                    axis[a], tensor[a][0], tensor[a][1], tensor[a][2]
                );
            }
        }
        println!("  molar constant converged = {}, largest response residual = {:.3e}", constant.converged, constant.max_residual);
        for line in &constant.warnings {
            if !cm.warnings.contains(line) {
                println!("{line}");
            }
        }
        if !constant.converged {
            println!(
                "WARNING [cpscf] a response solve behind this Cotton-Mouton constant did not \
                 converge; the scalar inherits that verdict"
            );
        }
    }
    Ok(())
}

/// `--g-tensor`: the electronic `g`-tensor (the g-tensor), the coupled
/// orbital-Zeeman / spin-orbit cross term on a collinear open shell.
fn report_g_tensor(
    generated: &crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    model: &crate::spin::ZetaModel,
) -> crate::Result<()> {
    let tensor = crate::spin::g_tensor(
        generated,
        options,
        model,
        crate::magnetic::MagneticModel::LondonPhasePlusTmag,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!();
    println!(
        "g-tensor [experimental]: method={}, S={}, N_alpha={}, N_beta={}",
        tensor.method, tensor.spin, tensor.alpha_electrons, tensor.beta_electrons
    );
    if tensor.method == "collinear-response" {
        println!(
            "  Delta g_lk = E^(B_l, lambda_k)/(mu_B S), mu_B = 1/(2c): first-order orbital-Zeeman/SOC response"
        );
    } else {
        println!(
            "  SOC active-space diagonalization and lowest Kramers-pair Zeeman projection; symmetric positive g, effective pseudospin columns; manifold dimension={}, gap={:?} Eh",
            tensor.manifold_dimension, tensor.manifold_gap
        );
    }
    println!(
        "  zeta provenance: {}",
        tensor.operator.parameters.provenance()
    );
    println!(
        "  zeta limitation: {}",
        tensor.operator.parameters.limitation()
    );
    let axis = ["x", "y", "z"];
    println!("  Delta g (rows: field l; columns: spin axis k), dimensionless:");
    for l in 0..3 {
        println!(
            "    {} {:+.10e} {:+.10e} {:+.10e}",
            axis[l], tensor.delta_g[l][0], tensor.delta_g[l][1], tensor.delta_g[l][2]
        );
    }
    println!("  g = g_e 1 + Delta g:");
    for l in 0..3 {
        println!(
            "    {} {:+.10} {:+.10} {:+.10}",
            axis[l], tensor.g[l][0], tensor.g[l][1], tensor.g[l][2]
        );
    }
    println!(
        "  isotropic Delta g = {:+.6e} ({:+.3} ppt), principal g values {:.8} {:.8} {:.8}, \
         antisymmetry of Delta g {:.3e} relative (MEASURED, not imposed)",
        tensor.delta_g_isotropic,
        tensor.delta_g_isotropic * 1.0e3,
        tensor.principal[0],
        tensor.principal[1],
        tensor.principal[2],
        tensor.asymmetry
    );
    for line in &tensor.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--magnetoelectric`: the linear magnetoelectric response (the magnetoelectric response),
/// `α^{ME}_{ab,k} = −E^{(F_a, B_b, λ_k)}` on the collinear open-shell
/// reference, first order in `ζ` (`spin::magnetoelectric`).
fn report_magnetoelectric(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    model: &crate::spin::ZetaModel,
) -> crate::Result<()> {
    let me = crate::spin::magnetoelectric_response(
        generated,
        options,
        model,
        crate::magnetic::MagneticModel::LondonPhasePlusTmag,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!();
    println!(
        "magnetoelectric response [experimental] (the magnetoelectric response): alpha^ME_ab,k = d mu_a / d B_b = \
         -E^(F_a, B_b, lambda_k), the electric dipole a magnetic field induces on the collinear \
         open-shell reference to first order in the spin-orbit coupling (S = {}, N_alpha = {}, \
         N_beta = {}); atomic units (e a0 per a.u. of B); the relativistic mass and diamagnetic \
         gauge corrections and every nuclear contribution are NOT included",
        me.spin, me.alpha_electrons, me.beta_electrons
    );
    println!("  zeta provenance: {}", me.operator.parameters.provenance());
    println!("  zeta limitation: {}", me.operator.parameters.limitation());
    let axis = ["x", "y", "z"];
    for k in 0..3 {
        println!(
            "  spin axis k = {} (rows: field a; columns: magnetic field b):",
            axis[k]
        );
        for a in 0..3 {
            println!(
                "    {} {:+.10e} {:+.10e} {:+.10e}",
                axis[a], me.tensor[a][0][k], me.tensor[a][1][k], me.tensor[a][2][k]
            );
        }
    }
    println!(
        "  max |alpha^ME| = {:.6e}; the mixed pairs behind it: multiplier form gap {:.3e}, \
         energy-weighted closed-form gap {:.3e} (MEASURED)",
        me.scale, me.multiplier_form_gap, me.energy_weighted_gap
    );
    for line in &me.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--optical-activity`: the optical-activity tensor `G′(ω)` (optical activity,
/// `magnetic::optical_activity`) at every requested frequency.
fn report_optical_activity(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    omegas: &[f64],
    origin: [f64; 3],
) -> crate::Result<()> {
    let oa = crate::magnetic::optical_activity(
        generated,
        options,
        omegas,
        origin,
        &crate::response::dynamic_polarizability::DynamicPolarizabilityOptions::default(),
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!();
    println!(
        "optical-activity tensor [experimental] (optical activity): G'_ab(omega) = -2 omega sum_n \
         Im(<0|mu_a|n><n|m_b|0>)/(omega_n^2 - omega^2), mu = -r, m = -L/2c, L about the gauge \
         origin O = ({:.6}, {:.6}, {:.6}) bohr; atomic units, rows a = electric, columns b = \
         magnetic. From the paired Casida response (no eigenstates), length gauge (origin \
         dependent in a finite basis). Lowest RPA excitation omega_1 = {:.8} Eh. \
         Raman optical activity has a separate --roa entry.",
        oa.origin[0], oa.origin[1], oa.origin[2], oa.lowest_excitation
    );
    let axis = ["x", "y", "z"];
    for at in &oa.at {
        println!(
            "  omega = {:.8} Eh = {:.4} eV: isotropic G' = {:+.10e}, G'/omega = {:+.10e}; converged {} \
             (worst residual {:.3e})",
            at.omega,
            at.omega * crate::response::HARTREE_TO_EV,
            at.isotropic,
            at.isotropic_over_omega,
            at.converged,
            at.max_residual
        );
        for a in 0..3 {
            println!(
                "    {} {:+.10e} {:+.10e} {:+.10e}",
                axis[a], at.g_prime[a][0], at.g_prime[a][1], at.g_prime[a][2]
            );
            let [x, y, z] = at.alpha_length[a];
            println!("    alpha_length[{}] {x:+.10e} {y:+.10e} {z:+.10e}", axis[a]);
            for b in 0..3 {
                let [x, y, z] = at.dipole_quadrupole[a][b];
                println!(
                    "    dipole_quadrupole[{},{}] {x:+.10e} {y:+.10e} {z:+.10e}",
                    axis[a], axis[b]
                );
            }
        }
    }
    for line in &oa.warnings {
        println!("{line}");
    }
    Ok(())
}

/// The projected harmonic frequencies of an analytic nuclear Hessian (from
/// its symmetric part; the asymmetry is printed by the caller) and the
/// matrix itself as computed.
fn print_nuclear_hessian(
    matrix: &crate::matrix::Matrix,
    molecule: &crate::Molecule,
) -> crate::Result<()> {
    let n = matrix.nrows();
    let mut symmetric = crate::matrix::Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            symmetric[(a, b)] = 0.5 * (matrix[(a, b)] + matrix[(b, a)]);
        }
    }
    let modes = crate::hessian::harmonic_modes(
        &symmetric,
        molecule,
        crate::hessian::RigidBodyTreatment::Project,
    )?;
    let projected: Vec<String> = modes
        .frequencies_cm
        .iter()
        .zip(&modes.rigid_body)
        .filter(|(_, rigid)| !**rigid)
        .map(|(frequency, _)| format!("{frequency:12.2}"))
        .collect();
    println!(
        "  harmonic frequencies / cm^-1 (projected modes of the symmetric part; imaginary as \
         negative):"
    );
    println!("    {}", projected.join(" "));
    println!("  Hessian (Eh/bohr^2; row = the Hellmann-Feynman index, as computed):");
    for a in 0..n {
        let row: Vec<String> = (0..n)
            .map(|b| format!("{:>15.8}", matrix[(a, b)]))
            .collect();
        println!("  {}", row.join(""));
    }
    Ok(())
}

/// The `--mrsf*` flags as parsed.
struct MrsfFlags<'a> {
    /// `--mrsf N`: the roots per channel.
    n_states: usize,
    kernel: Option<&'a str>,
    coupling: Option<&'a str>,
    /// `--mrsf-state L`: the state whose analytic gradient is printed.
    state: Option<&'a str>,
    /// `--mrsf-hessian L`: the state whose analytic Hessian is printed.
    hessian: Option<&'a str>,
}

/// `--mrsf N`: MRSF-TDA on the ROKS triplet (theory §31; MRSF-TDA, MRSF transition dipoles), the
/// analytic gradient of one state with `--mrsf-state` and its analytic
/// Hessian with `--mrsf-hessian`.
fn report_mrsf(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::Molecule,
    options: &crate::GeneratedScfOptions,
    flags: &MrsfFlags<'_>,
) -> crate::Result<()> {
    use crate::response::mrsf::tda::{MrsfChannel, MrsfRequest};
    let mut request = MrsfRequest {
        n_states: flags.n_states,
        ..MrsfRequest::default()
    };
    if let Some(kernel) = flags.kernel {
        request.kernel = crate::response::mrsf::tda::parse_mrsf_kernel(kernel)?;
    }
    if let Some(coupling) = flags.coupling {
        request.coupling = crate::response::mrsf::tda::parse_mrsf_coupling(coupling)?;
    }
    let report = crate::response::mrsf::tda::mrsf_states(calculator, molecule, options, &request)?;
    let label = |channel: MrsfChannel, root: usize| {
        format!(
            "{}{}",
            match channel {
                MrsfChannel::Singlet => "S",
                MrsfChannel::Triplet => "T",
            },
            root
        )
    };
    println!();
    println!(
        "MRSF-TDA [experimental] (theory §31, kernel {:?}, coupling {:?}): ROKS triplet \
         E_el = {:.10} Eh; converged {}",
        request.kernel, request.coupling, report.reference.energy_electronic, report.converged
    );
    println!(
        "  state   omega (Eh)      omega (eV)   E_el (Eh)          <S^2>   f(S0->)    omega \
         without antisym. exchange (Eh)"
    );
    for state in &report.states {
        println!(
            "  {:5} {:>+14.8} {:>+12.5} {:>18.10} {:>7.4} {:>10} {:>+14.8}",
            label(state.channel, state.root),
            state.omega,
            state.omega * crate::response::HARTREE_TO_EV,
            state.energy_electronic,
            state.spin_squared,
            state
                .oscillator_strength
                .map_or_else(|| "-".to_string(), |f| format!("{f:.6}")),
            state.omega_without_antisymmetric_exchange
        );
    }
    if let Some((residual, scale)) = report.goldstone {
        println!(
            "  Goldstone identity (theory §31.6): max |A+ X_G - rhs| = {residual:.3e} on a \
             {scale:.3e} right-hand side"
        );
    }
    for message in &report.messages {
        println!("{message}");
    }
    if let Some(label_text) = flags.state {
        let (channel, root) = crate::response::mrsf::tda::parse_mrsf_state(label_text)?;
        let mut gradient_request = crate::response::mrsf::gradient::MrsfGradientRequest {
            channel,
            root,
            ..Default::default()
        };
        gradient_request.base.kernel = request.kernel;
        gradient_request.base.coupling = request.coupling;
        let result = crate::response::mrsf::gradient::mrsf_gradient(
            calculator,
            molecule,
            options,
            &gradient_request,
        )?;
        println!(
            "MRSF analytic gradient of {} (theory §31.9): E = {:.10} Eh (omega {:+.8} Eh), \
             Z-vector {} iterations (residual {:.3e}), gap to the nearest root {:.3e} Eh",
            label(channel, root),
            result.energy_total,
            result.omega,
            result.z_iterations,
            result.z_residual,
            result.gap
        );
        for (atom, g) in result.gradient.iter().enumerate() {
            println!(
                "  {:4} {:>16.10} {:>16.10} {:>16.10}",
                atom + 1,
                g[0],
                g[1],
                g[2]
            );
        }
    }
    if let Some(label_text) = flags.hessian {
        let (channel, root) = crate::response::mrsf::tda::parse_mrsf_state(label_text)?;
        let mut hessian_request = crate::response::mrsf::gradient::MrsfGradientRequest {
            channel,
            root,
            ..Default::default()
        };
        hessian_request.base.kernel = request.kernel;
        hessian_request.base.coupling = request.coupling;
        let hessian = crate::response::mrsf::hessian::mrsf_hessian(
            calculator,
            molecule,
            options,
            &hessian_request,
        )?;
        println!(
            "MRSF analytic Hessian of {} (theory §31.10) [experimental]: E = {:.10} Eh (omega \
             {:+.8} Eh), gap to the nearest root of its channel {:.3e} Eh",
            label(channel, root),
            hessian.energy_total,
            hessian.omega,
            hessian.gap
        );
        println!(
            "  permutation asymmetry max |H_ab - H_ba| = {:.3e} Eh/bohr^2 (measured, never \
             symmetrized); amplitude-response residual {:.3e}",
            hessian.asymmetry, hessian.amplitude_residual
        );
        println!(
            "  internal routes: omega^[a] against the MRSF gradient {:.3e}, the ROKS Hessian by \
             its two routes {:.3e}, the Jet frame against K_SF {:.3e}",
            hessian.omega_gradient_mismatch,
            hessian.reference_route_mismatch,
            hessian.kernel_frame_mismatch
        );
        print_nuclear_hessian(&hessian.matrix, molecule)?;
        for line in &hessian.warnings {
            println!("{line}");
        }
    }
    Ok(())
}

fn validate_full_phase_single_point_flags(
    given: &[String],
    field: Option<[f64; 3]>,
) -> crate::Result<()> {
    if field.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--bfield-full-phase requires --bfield".into(),
        ));
    }
    const ENERGY_CONTROLS: &[&str] = &[
        "--params",
        "--keep-degenerate-state",
        "--saddle-check",
        "--descend-saddle",
        "--angstrom",
        "--bohr",
        "--charge",
        "--multiplicity",
        "--uhf",
        "--unrestricted",
        "--pbc",
        "--scf-max-cycles",
        "--scf-energy-tol",
        "--scf-density-tol",
        "--scf-residual-tol",
        "--scf-verbose",
        "--mixer",
        "--efield",
        "--bfield",
        "--bfield-full-phase",
        "--bfield-no-tmag",
        "--polarizability",
    ];
    if let Some(flag) = given.iter().find(|f| !ENERGY_CONTROLS.contains(&f.as_str())) {
        return Err(crate::GxtbError::NotImplemented {
            feature: format!(
                "{flag} with the operator-valued London phase. Its single-point results are the finite-field SCF energy and optional static dipole polarizability. Finite-field analytic nuclear derivatives use the pair-midpoint phase"
            ),
            stage: "the operator-valued London single point".into(),
        });
    }
    Ok(())
}

fn print_diffuse_polarizability(alpha: &crate::response::diffuse::DiffusePolarizability) {
    println!("static dipole polarizability with diffuse functions / a.u. (rows = x, y, z):");
    for row in &alpha.tensor {
        println!("  {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
    }
    println!("isotropic polarizability = {:.6} a.u.", alpha.isotropic());
    println!(
        "added functions: {} ({} dropped as linearly dependent); {} solver steps, largest \
         relative residual {:.1e}",
        alpha.added_functions, alpha.dropped_functions, alpha.iterations, alpha.max_residual
    );
    if !alpha.converged {
        println!("WARNING: the response did not reach the requested tolerance");
    }
}

fn read_excitation_shifts(
    path: &Path,
) -> crate::Result<crate::response::diffuse::ExcitationShifts> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        crate::GxtbError::InvalidInput(format!(
            "cannot read the excitation shifts in {}: {error}",
            path.display()
        ))
    })?;
    toml::from_str(&text).map_err(|error| {
        crate::GxtbError::InvalidInput(format!(
            "the excitation shifts in {} are not valid: {error}",
            path.display()
        ))
    })
}

fn write_shift_derivatives(
    path: &Path,
    result: &crate::response::diffuse::DiffuseExcitations,
) -> crate::Result<()> {
    use crate::response::diffuse::{DiffuseShellLabel, ExcitationShifts};
    #[derive(serde::Serialize)]
    struct State<'a> {
        omega: f64,
        shift_derivatives: &'a ExcitationShifts,
    }
    #[derive(serde::Serialize)]
    struct Document<'a> {
        parent_shells: &'a [DiffuseShellLabel],
        added_shells: &'a [DiffuseShellLabel],
        states: Vec<State<'a>>,
    }
    let document = toml::to_string(&Document {
        parent_shells: &result.parent_shells,
        added_shells: &result.added_shells,
        states: result
            .states
            .iter()
            .map(|state| State {
                omega: state.omega,
                shift_derivatives: &state.shift_derivatives,
            })
            .collect(),
    })
    .map_err(|error| crate::GxtbError::InvalidInput(error.to_string()))?;
    std::fs::write(path, document).map_err(|error| {
        crate::GxtbError::InvalidInput(format!("cannot write {}: {error}", path.display()))
    })
}

fn print_diffuse_excitations(
    result: &crate::response::diffuse::DiffuseExcitations,
    time_odd_exchange: bool,
    shifted: bool,
) {
    let method = match result.method {
        crate::TdMethod::Tda => "TDA",
        crate::TdMethod::Rpa => "RPA",
    };
    let spin = match result.spin {
        crate::TdSpin::Singlet => "singlet",
        crate::TdSpin::Triplet => "triplet",
    };
    println!(
        "{method} {spin} excitations with diffuse functions ({} states, {} solver steps, \
         residual {:.1e}):",
        result.states.len(),
        result.iterations,
        result.max_residual
    );
    println!(
        "{:>6} {:>12} {:>9} {:>9} {:>10} {:>8}  dominant (d: added orbital)",
        "state", "E/Eh", "E/eV", "nm", "f(len)", "added"
    );
    for (k, state) in result.states.iter().enumerate() {
        let dominant: Vec<String> = state
            .dominant
            .iter()
            .take(3)
            .map(|t| {
                let to = match t.to {
                    crate::response::diffuse::DiffuseOrbital::Parent(index) => index.to_string(),
                    crate::response::diffuse::DiffuseOrbital::Added(index) => format!("d{index}"),
                };
                format!("{}->{to} ({:+.2})", t.from, t.amplitude)
            })
            .collect();
        println!(
            "{:>6} {:>12.6} {:>9.3} {:>9.1} {:>10.5} {:>8.3}  {}",
            k + 1,
            state.omega,
            state.omega_ev(),
            state.wavelength_nm(),
            state.oscillator_strength,
            state.added_fraction,
            dominant.join(", ")
        );
    }
    println!(
        "  added functions: {} ({} dropped as linearly dependent)",
        result.added_functions, result.dropped_functions
    );
    if time_odd_exchange {
        println!("  time-odd exchange included between the parent functions");
    }
    if shifted {
        println!("  excitation shifts applied; the ground state does not change");
    }
}

fn print_static_polarizability(alpha: &crate::response::Polarizability) {
    println!("static dipole polarizability / a.u. (rows = x, y, z):");
    for row in &alpha.tensor {
        println!("  {:>12.6} {:>12.6} {:>12.6}", row[0], row[1], row[2]);
    }
    println!("isotropic polarizability = {:.6} a.u.", alpha.isotropic());
    for line in &alpha.warnings {
        if line.starts_with("MODEL [CPCM-X post-SCF]") {
            println!("{line}");
        }
    }
}

fn print_magnetic_field_state(run: &crate::magnetic::MagneticFieldScf) {
    let [bx, by, bz] = run.field;
    // The DERIVED constant, not a rounded copy of it: `1715.3` differs from
    // `2.350517570e5 / c` by 2.6e-5 relative, so a hard-coded literal made
    // this line and the Python `field_tesla` key disagree with the crate.
    let tesla = crate::magnetic::TESLA_PER_ATOMIC_UNIT;
    println!();
    println!(
        "magnetic field B = ({bx:.6}, {by:.6}, {bz:.6}) a.u. = ({:.4e}, {:.4e}, \
         {:.4e}) T",
        bx * tesla,
        by * tesla,
        bz * tesla
    );
    println!(
        "  Hamiltonian: {:?} phase, {:?}",
        run.phase_model, run.model
    );
    println!(
        "  SCF: {} cycles, residual {:.3e}, |dE| {:.3e}, converged {}",
        run.cycles, run.residual, run.energy_delta, run.converged
    );
    // A MEASURED number, not an imposed one: H(B) is asserted
    // Hermitian, never symmetrised (design §8.1 N3).
    println!(
        "  Hermiticity defect (asserted, never symmetrized): {:.3e}",
        run.hermiticity_defect
    );
    println!("  E(B) total: {:.12} Eh", run.breakdown.total);
    if let Some(zero) = run.breakdown.zero_field_total {
        println!("  E(0) total: {zero:.12} Eh");
    }
    match run.breakdown.magnetic {
        Some(value) => println!("  E(B) - E(0): {value:.12e} Eh"),
        None => println!(
            "  E(B) - E(0): not computed (the zero-field reference is a second SCF \
             and was not requested)"
        ),
    }
    println!(
        "  T^mag (DECLARED model extension): {:.12e} Eh",
        run.breakdown.tmag
    );
    if run.breakdown.spin_zeeman != 0.0 {
        println!("  spin Zeeman: {:.12e} Eh", run.breakdown.spin_zeeman);
    }
    let [px, py, pz] = run.peierls_defect;
    println!("  N2 full-minus-Peierls defect of dS/dB: ({px:.3e}, {py:.3e}, {pz:.3e})");
    if !run.converged {
        println!(
            "WARNING [cpscf] the finite-B SCF did not converge; every number above \
             inherits that verdict"
        );
    }
}

fn report_giao_ecd(
    state: &mut crate::GeneratedScfState,
    request: &crate::TdOptions,
    phase: crate::magnetic::field::LondonPhaseModel,
) -> crate::Result<()> {
    let spectrum = crate::magnetic::td_ecd_giao_from_state_with_phase(state, request, phase)?;
    println!(
        "\nLondon length-gauge ECD ({} {} {})\n# converged {} max_residual {:.12e} space_dim {}",
        spectrum.phase_model,
        spectrum.reference,
        match spectrum.method {
            crate::TdMethod::Rpa => "RPA",
            crate::TdMethod::Tda => "TDA",
        },
        spectrum.converged, spectrum.max_residual, spectrum.excitation_space_dim,
    );
    println!("# omega_Eh omega_eV oscillator_strength R_e2_bohr2 R_1e-40_esu2_cm2 dx dy dz gx gy gz");
    for line in &spectrum.states {
        let [dx, dy, dz] = line.electric_dipole;
        let [gx, gy, gz] = line.magnetic_vertex;
        println!(
            "{:.15e} {:.15e} {:.15e} {:.15e} {:.15e} {dx:.15e} {dy:.15e} {dz:.15e} {gx:.15e} {gy:.15e} {gz:.15e}",
            line.omega, line.omega_ev, line.oscillator_strength,
            line.rotatory_length_giao, line.rotatory_length_giao_cgs,
        );
    }
    // Degenerate levels of a crystal that a wave vector splits.
    for line in spectrum.states.iter().filter(|line| line.rotatory_derivative != 0.0) {
        println!(
            "# line-shape derivative at {:.12e} Eh: {:.12e} (e bohr)^2 Eh",
            line.omega, line.rotatory_derivative,
        );
    }
    for warning in &spectrum.warnings {
        println!("{warning}");
    }
    Ok(())
}

fn report_mcd(
    state: &mut crate::GeneratedScfState,
    request: &crate::TdOptions,
) -> crate::Result<()> {
    let spectrum = crate::magnetic::faraday_terms_from_state(state, request)?;
    println!(
        "\nMagnetic circular dichroism [experimental]. Isotropic dipole-strength coefficients \
         with field in Gaussian atomic units, -A f' + B f. Converged {} (residual {:.3e})",
        spectrum.converged, spectrum.max_residual,
    );
    println!("  {:>17} {:>10} {:>18} {:>18} {:>18}", "omega/Eh", "degeneracy", "Faraday A", "Faraday B", "Faraday C");
    for band in &spectrum.states {
        let a = band.faraday_a.map_or_else(|| "absent".to_string(), |value| format!("{value:+.12e}"));
        println!(
            "  {:>17.12e} {:>10} {:>18} {:+18.12e} {:+18.12e}",
            band.omega, band.degeneracy, a, band.faraday_b, band.faraday_c,
        );
    }
    for warning in &spectrum.warnings {
        println!("{warning}");
    }
    Ok(())
}

fn report_roa(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::Molecule,
    options: &crate::GeneratedScfOptions,
    omega: f64,
    origin: [f64; 3],
) -> crate::Result<()> {
    let roa = crate::magnetic::raman_optical_activity(
        calculator,
        molecule,
        options,
        omega,
        origin,
        &crate::response::dynamic_polarizability::DynamicPolarizabilityOptions::default(),
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!();
    println!(
        "Raman optical activity [experimental] (Raman optical activity, theory 27): laser omega = {:.8} Eh = \
         {:.4} eV, gauge origin O = ({:.6}, {:.6}, {:.6}) bohr, lowest RPA excitation omega_1 = \
         {:.8} Eh. dalpha/dR, dG'/dR, dA/dR from the (R, F(omega)) second order with its odd \
         sector, length gauge (r at the coordinate origin and the traceless quadrupole and L \
         about O; origin dependent in a finite basis), projected on the analytic Hessian's modes. Invariants of the \
         mass-weighted normal-coordinate derivatives in atomic units; CIDs Delta = (I_R - \
         I_L)/(I_R + I_L) dimensionless (Barron). Converged {} (worst residual {:.3e}; Hessian \
         converged {})",
        roa.omega,
        roa.omega * crate::response::HARTREE_TO_EV,
        roa.origin[0],
        roa.origin[1],
        roa.origin[2],
        roa.lowest_excitation,
        roa.converged,
        roa.max_residual,
        roa.hessian_converged
    );
    println!(
        "  {:>10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "cm-1", "45a2+7b2", "beta(G)2", "beta(A)2", "D(180)", "D(0)", "Dx(90)", "Dz(90)"
    );
    for mode in &roa.modes {
        if mode.rigid_body {
            continue;
        }
        println!(
            "  {:>10.2} {:>12.4e} {:>+12.4e} {:>+12.4e} {:>+12.4e} {:>+12.4e} {:>+12.4e} {:>+12.4e}",
            mode.frequency_cm,
            mode.raman_activity,
            mode.beta_g_squared,
            mode.beta_a_squared,
            mode.cid_backward,
            mode.cid_forward,
            mode.cid_polarized_90,
            mode.cid_depolarized_90
        );
    }
    for line in &roa.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--heisenberg A:B`: two 1-based atom lists, each a comma-separated list of
/// indices and inclusive ranges (`1,2:5-7`), returned 0-based.
fn parse_heisenberg_sites(value: &str) -> crate::Result<(Vec<usize>, Vec<usize>)> {
    let invalid = |why: &str| {
        crate::GxtbError::InvalidInput(format!(
            "invalid --heisenberg '{value}': {why} (expected 1-based atom lists 'A:B', for \
             example '1,2:5-7')"
        ))
    };
    let Some((a, b)) = value.split_once(':') else {
        return Err(invalid("no ':' between the two sites"));
    };
    let site = |text: &str| -> crate::Result<Vec<usize>> {
        let mut atoms = Vec::new();
        for field in text.split(',').map(str::trim) {
            let (first, last) = match field.split_once('-') {
                Some((first, last)) => (first.trim(), last.trim()),
                None => (field, field),
            };
            let first: usize = first
                .parse()
                .map_err(|_| invalid("an atom is not an integer"))?;
            let last: usize = last
                .parse()
                .map_err(|_| invalid("an atom is not an integer"))?;
            if first == 0 || last < first {
                return Err(invalid("atoms are 1-based and ranges ascending"));
            }
            atoms.extend((first..=last).map(|atom| atom - 1));
        }
        Ok(atoms)
    };
    Ok((site(a)?, site(b)?))
}

/// `--heisenberg`: the broken-symmetry exchange coupling (broken-symmetry exchange coupling,
/// `spin::broken_symmetry`).
fn report_broken_symmetry_exchange(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    site_a: &[usize],
    site_b: &[usize],
    unpaired: Option<(u32, u32)>,
) -> crate::Result<()> {
    let result = crate::spin::broken_symmetry_exchange(
        calculator,
        molecule,
        options,
        &crate::spin::BrokenSymmetryRequest {
            site_a: site_a.to_vec(),
            site_b: site_b.to_vec(),
            unpaired,
        },
    )?;
    let atoms = |site: &[usize]| {
        site.iter()
            .map(|atom| (atom + 1).to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let cm = crate::spin::BROKEN_SYMMETRY_HARTREE_TO_CM;
    let flipped = if result.flipped_site == 0 { "A" } else { "B" };
    println!(
        "broken-symmetry exchange (broken-symmetry exchange coupling, {}):",
        result.convention
    );
    println!(
        "  sites: A = atoms {} (n_A = {}), B = atoms {} (n_B = {}); counts from the {}",
        atoms(&result.site_a),
        result.unpaired.0,
        atoms(&result.site_b),
        result.unpaired.1,
        result.unpaired_source
    );
    for (label, det) in [
        ("high spin      ", &result.high_spin),
        ("broken symmetry", &result.broken_symmetry),
    ] {
        println!(
            "  {label}: 2S+1 = {}, E = {:.12} Eh, <S**2> = {:.6}, site spin A {:+.4} B {:+.4}",
            det.multiplicity, det.energy, det.spin_squared, det.site_spin[0], det.site_spin[1]
        );
    }
    println!(
        "  flipped site = {flipped}; the BS SCF kept the flip (localized) = {}",
        result.localized
    );
    println!(
        "  J_Yamaguchi = {:+.6e} Eh = {:+.3} cm^-1",
        result.j_yamaguchi,
        result.j_yamaguchi * cm
    );
    println!(
        "  J_Noodleman = {:+.6e} Eh = {:+.3} cm^-1 (weak overlap; a localized BS only)",
        result.j_noodleman,
        result.j_noodleman * cm
    );
    println!(
        "  J_Bencini   = {:+.6e} Eh = {:+.3} cm^-1 (strong overlap)",
        result.j_bencini,
        result.j_bencini * cm
    );
    for line in &result.warnings {
        println!("  {line}");
    }
    Ok(())
}

/// `--moke`: the magneto-optical response (the magneto-optical response), the `a↔b`-odd part
/// of `∂α_ab(ω)/∂λ_k` on the collinear open-shell reference
/// (`spin::magneto_optical`), at every requested frequency.
fn report_magneto_optical(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    model: &crate::spin::ZetaModel,
    omegas: &[f64],
) -> crate::Result<()> {
    let mo = crate::spin::magneto_optical_response(
        generated,
        options,
        model,
        omegas,
        &crate::response::dynamic_polarizability::DynamicPolarizabilityOptions::default(),
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!();
    println!(
        "magneto-optical response [experimental] (the magneto-optical response): alpha^MO_ab,k(omega) = the \
         a<->b-odd part of d alpha_ab(omega)/d lambda_k, 1/2 [alpha_ab - alpha_ba] = i alpha^MO \
         at first order in the spin-orbit coupling, on the collinear open-shell reference \
         (S = {}, N_alpha = {}, N_beta = {}); atomic units. Lowest UHF-RPA excitation omega_1 = \
         {:.8} Eh (every frequency was validated against it before any solve). ORACLE-GATED \
         (the spinor dynamic polarizability): the Richardson zeta-difference of the antisymmetric alpha(omega) of the \
         spin-orbit spinor state (--spinor-alpha, same TD-convention functional) reproduces it \
         to 5.2e-10 on 2.665e-3 on the water cation; the structural gates hold",
        mo.spin, mo.alpha_electrons, mo.beta_electrons, mo.lowest_excitation
    );
    println!("  zeta provenance: {}", mo.operator.parameters.provenance());
    println!("  zeta limitation: {}", mo.operator.parameters.limitation());
    let axis = ["x", "y", "z"];
    for at in &mo.at {
        println!(
            "  omega = {:.8} Eh = {:.4} eV: max |alpha^MO| = {:.6e}, a<->b antisymmetry defect \
             {:.3e} (MEASURED)",
            at.omega,
            at.omega * crate::response::HARTREE_TO_EV,
            at.scale,
            at.antisymmetry_defect
        );
        for k in 0..3 {
            println!(
                "    spin axis k = {}: Faraday/Kerr pseudo-vector v_c = 1/2 eps_abc alpha^MO_ab = \
                 ({:+.6e}, {:+.6e}, {:+.6e})",
                axis[k], at.vector[0][k], at.vector[1][k], at.vector[2][k]
            );
            for a in 0..3 {
                println!(
                    "      {} {:+.10e} {:+.10e} {:+.10e}",
                    axis[a], at.tensor[a][0][k], at.tensor[a][1][k], at.tensor[a][2][k]
                );
            }
        }
    }
    for line in &mo.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--spinor-alpha`: the dynamic polarizability of the spin–orbit spinor
/// state (the spinor dynamic polarizability, `response::spinor_polarizability`): the spinor SCF of
/// the TD-convention functional with `H_SO` in its Fock, then `α_ab(ω)` of
/// its `2N` spinors, whose antisymmetric part is the Faraday / Kerr tensor at
/// finite `ζ`.
fn report_spinor_polarizability(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    model: &crate::spin::ZetaModel,
    omegas: &[f64],
) -> crate::Result<()> {
    let (reference, alpha) =
        crate::response::spinor_polarizability::spin_orbit_dynamic_polarizability(
            generated,
            options,
            model,
            omegas,
            &crate::response::dynamic_polarizability::DynamicPolarizabilityOptions::default(),
            &crate::response::ResponseSolverConfig::default(),
            &crate::spin::SpinOrbitScfOptions::default(),
        )?;
    println!();
    println!(
        "spinor dynamic polarizability [experimental] (the spinor dynamic polarizability): alpha_ab(omega) of the \
         spin-orbit spinor state (the spinor SCF of E_TD[P] = E[Pi_s P] + H_SO, {} cycles, \
         converged = {}, E_el = {:.10} Eh), atomic units; the antisymmetric part \
         alpha^A = (alpha - alpha^T)/2 = i Im alpha^A is the Faraday/Kerr tensor at finite zeta",
        reference.cycles, reference.converged, reference.energy_electronic
    );
    println!(
        "  net magnetization ({:+.6}, {:+.6}, {:+.6}); precession roots below every other root: \
         {}; Rayleigh-Ritz precession frequency {:.6e} Eh; smallest orbital gap {:.6} Eh",
        alpha.magnetization[0],
        alpha.magnetization[1],
        alpha.magnetization[2],
        alpha.precession_roots,
        alpha.precession_frequency,
        alpha.min_gap
    );
    println!(
        "  inertia certificate at max|omega| + window = {:.6} Eh: lowest eigenvalues of \
         Lambda - omega Delta_m {:?} (exactly {} negative required)",
        alpha.guard_frequency, alpha.guard_eigenvalues, alpha.precession_roots
    );
    if alpha.precession_guard_frequency.is_finite() {
        println!(
            "  precession certificate at min|omega| - window = {:.6} Eh: {:?} (the precession \
             root lies below it, so every nonzero frequency is a window above that pole)",
            alpha.precession_guard_frequency, alpha.precession_guard_eigenvalues
        );
    }
    println!("  all frequencies converged = {}", alpha.converged);
    let axis = ["x", "y", "z"];
    for at in &alpha.at {
        println!(
            "  omega = {:+.8} Eh = {:+.4} eV: converged = {}, response converged = {}, \
             residual {:.3e}, {} applications, Hermiticity defect {:.3e} (MEASURED)",
            at.omega,
            at.omega * crate::response::HARTREE_TO_EV,
            reference.converged && at.converged,
            at.converged,
            at.max_residual,
            at.iterations,
            at.hermiticity_defect
        );
        println!("    Re alpha_ab:");
        for a in 0..3 {
            println!(
                "      {} {:+.10e} {:+.10e} {:+.10e}",
                axis[a], at.real[a][0], at.real[a][1], at.real[a][2]
            );
        }
        println!("    Im alpha_ab:");
        for a in 0..3 {
            println!(
                "      {} {:+.10e} {:+.10e} {:+.10e}",
                axis[a], at.imaginary[a][0], at.imaginary[a][1], at.imaginary[a][2]
            );
        }
        println!("    Im alpha^A_ab (Faraday/Kerr):");
        for a in 0..3 {
            println!(
                "      {} {:+.10e} {:+.10e} {:+.10e}",
                axis[a], at.antisymmetric[a][0], at.antisymmetric[a][1], at.antisymmetric[a][2]
            );
        }
    }
    for line in &alpha.warnings {
        println!("{line}");
    }
    Ok(())
}

/// `--pauli-susceptibility`: the UNIFORM (Pauli) spin susceptibility
/// `chi = dM/dh` at finite electronic temperature (design §9.1's deferred item,
/// in design §19.3's `B^spin_z`, q = 0, Fermi-smeared cell).
///
/// This is a DIFFERENT object from `--spin-susceptibility`, which reports the
/// atom-resolved LOCAL `chi(A,A')`. The difference is the particle
/// constraint, and it is the whole physics: holding `N_alpha` and `N_beta`
/// separately -- which is what the unrestricted SCF converges under -- lets
/// the two Fermi levels absorb the Zeeman shift completely and `chi` is
/// exactly zero. The Pauli question holds only the TOTAL `N`, with one shared
/// level, so electrons flow between the channels.
///
/// The bare (kernel-free) value is printed beside the coupled one so the
/// kernel's share is a MEASUREMENT rather than a claim. `delta_mu` is printed
/// for the same reason: it is zero by the alpha/beta antisymmetry of the
/// perturbation on a restricted reference, and printing it is what makes that
/// an observation instead of an assumption.
fn report_pauli_susceptibility(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
) -> crate::Result<()> {
    let chi = crate::response::pauli::pauli_spin_susceptibility(
        generated,
        options,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    println!(
        "uniform (Pauli) spin susceptibility chi = dM/dh = {:.8} electrons/Eh  \
         (kT = {:.6} Eh, {} diagonal unknowns)",
        chi.chi, chi.kt, chi.diagonal_unknowns
    );
    if chi.diagonal_unknowns == 0 {
        // Not a failure and not an approximation: a gapped or integer-filled
        // reference has no occupation response, and the uniform Zeeman
        // operator has no occupied-virtual block, so zero is the exact answer.
        println!(
            "  the reference has no diagonal (occupation) unknowns, so chi is EXACTLY zero: \
             the uniform Zeeman operator has no occupied-virtual block and integer \
             occupations do not respond"
        );
    } else {
        println!(
            "  independent-particle (kernel off) {:.8} electrons/Eh; the coupled kernel \
             changes it by {:.8} ({:+.2} %)",
            chi.independent_particle,
            chi.chi - chi.independent_particle,
            if chi.independent_particle.abs() > 0.0 {
                100.0 * (chi.chi - chi.independent_particle) / chi.independent_particle
            } else {
                f64::NAN
            }
        );
        println!(
            "  Fermi-level DOS D_alpha {:.8}, D_beta {:.8} / Eh",
            chi.fermi_dos_alpha, chi.fermi_dos_beta
        );
        println!(
            "  shared Fermi-level shift delta_mu = {:.3e} (MEASURED zero by the alpha/beta \
             antisymmetry, not imposed)",
            chi.delta_mu
        );
        println!(
            "  delta_N_alpha {:+.8}, delta_N_beta {:+.8} (electrons per unit h; they must \
             cancel, since only the TOTAL N is held)",
            chi.delta_n_alpha, chi.delta_n_beta
        );
        println!(
            "  coupled solve: {} iterations, relative residual {:.3e}",
            chi.iterations, chi.residual
        );
    }
    println!("  provenance {:?}", chi.provenance);
    for line in &chi.warnings {
        println!("{line}");
    }
    if !chi.converged {
        println!(
            "WARNING [cpscf] the coupled spin solve behind this susceptibility did not \
             converge; every number above inherits that verdict"
        );
    }
    Ok(())
}

/// `--spin-couplings`: the FERMI-CONTACT channel of the indirect nuclear
/// spin-spin coupling (design §9.2). This is NOT `J`.
fn report_spin_couplings(
    calculator: &crate::GxtbCalculator,
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    molecule: &Molecule,
) -> crate::Result<()> {
    let reference = match crate::spin::coupling::coupling_reference(generated) {
        crate::spin::collinear::SpinReference::ClosedShell => "rhf-triplet",
        crate::spin::collinear::SpinReference::Unrestricted => "uhf",
    };
    let couplings = crate::spin::coupling::fermi_contact_couplings(
        calculator.parameters(),
        generated,
        options,
    )?;
    println!("nuclear spin-spin coupling, FERMI-CONTACT CHANNEL ONLY (reference {reference}):");
    // Naming what is missing is not decoration: this report carries ONE of the
    // four channels, so J does not exist for any pair here and a number printed
    // under the name `J` would be the failure the typed absence exists to
    // prevent.
    println!(
        "  SD / PSO / DSO are NOT in this report (--j-couplings computes all four on a closed \
         shell), so j_hz is undefined for every pair; the column below is K^FC (a.u.) and the \
         Fermi-contact channel alone in Hz"
    );
    println!(
        "  {:>4} {:>4}  {:>10} {:>10}  {:>16}  {:>16}",
        "N", "N'", "isotope", "isotope", "K^FC / a.u.", "J^FC / Hz"
    );
    for pair in &couplings.pairs {
        let (n, m) = pair.atoms;
        let first =
            crate::molecule::element_symbol(molecule.atoms()[n].atomic_number).unwrap_or("X");
        let second =
            crate::molecule::element_symbol(molecule.atoms()[m].atomic_number).unwrap_or("X");
        let label = |isotope: Option<crate::magnetic::Isotope>, symbol: &str| match isotope {
            Some(isotope) => isotope.label.to_string(),
            None => format!("{symbol}(none)"),
        };
        let k = match pair.fc.value() {
            Some(value) => format!("{value:+16.8e}"),
            None => format!("{:>16}", "deferred"),
        };
        let j = match pair.fermi_contact_only_j_hz() {
            Some(value) => format!("{value:+16.6}"),
            // A typed skip, never a zero: an element with no tabulated
            // magnetic isotope has no unit chain to put K on.
            None => format!("{:>16}", "no isotope"),
        };
        println!(
            "  {n:>4} {m:>4}  {:>10} {:>10}  {k}  {j}",
            label(pair.isotopes.0, first),
            label(pair.isotopes.1, second)
        );
    }
    match couplings.fermi_contact_symmetry_residual() {
        Some(residual) => println!(
            "  symmetry max |K^FC_NN' - K^FC_N'N| = {residual:.3e} a.u. (scale max |K^FC| \
             = {:.3e}) -- a Maxwell relation, asserted not imposed",
            couplings.fermi_contact_scale().unwrap_or(f64::NAN)
        ),
        // `None` rather than `0.0`: nothing was comparable, which is a
        // different statement from "the residual is clean".
        None => println!(
            "  symmetry residual: not evaluated (fewer than two ordered pairs carry a \
             computed Fermi-contact value)"
        ),
    }
    println!("  provenance {:?}", couplings.provenance);
    for line in &couplings.warnings {
        println!("{line}");
    }
    if !couplings.converged {
        println!(
            "WARNING [cpscf] a Fermi-contact response solve did not converge; every \
             coupling above inherits that verdict"
        );
    }
    Ok(())
}

/// `--nmr-shielding` supplies the molecular orbital shielding tensors.
/// Stick + LORENTZIAN-broadened NMR spectrum data file.
///
/// # What the axis is, and what it is not
///
/// Without `--nmr-reference` the axis is the ABSOLUTE SHIELDING `sigma` in
/// ppm, which is what the calculation produces. It is NOT a chemical shift: a
/// shift needs a reference compound computed at the same level, and inventing
/// a literature TMS number here would silently mix two levels of theory. With
/// `--nmr-reference EL=SIGMA_PPM` the axis becomes `delta = sigma_ref - sigma`
/// for that element, and a reference given for ANY element is then required for
/// EVERY element present -- a file whose axis is `delta` for carbon and `sigma`
/// for hydrogen plots two different quantities against one abscissa.
///
/// # Why Lorentzian
///
/// An NMR line is the Fourier transform of an exponentially decaying free
/// induction decay, so its shape is Lorentzian. `write_vibrational_spectrum`
/// broadens with a Gaussian because a vibrational band's width is
/// inhomogeneous; reusing that here would mislabel what is plotted. The width
/// is a FULL WIDTH AT HALF MAXIMUM, not a standard deviation, because that is
/// what an NMR line width means.
///
/// # Intensity
///
/// ONE UNIT-AREA LINE PER NUCLEUS. Natural abundance, relaxation and the
/// nuclear Overhauser effect are not modelled, so the curve is a density of
/// computed nuclei and not an experimental intensity. The header says so.
///
/// One column per element on a common axis, so the file needs no element
/// choice from the caller and makes none on its own.
fn write_nmr_spectrum(
    path: &Path,
    result: &crate::magnetic::shielding::ShieldingResult,
    molecule: &Molecule,
    fwhm_ppm: f64,
    references: &[(u8, f64)],
    range: Option<[f64; 2]>,
    points: Option<usize>,
    element: Option<u8>,
) -> crate::Result<()> {
    if result.atoms.is_empty() {
        return Err(crate::GxtbError::InvalidInput(
            "--nmr-spectrum: the shielding result carries no nuclei".to_string(),
        ));
    }
    // Elements present, in first-appearance order so the columns are stable.
    let mut elements: Vec<u8> = Vec::new();
    for atom in &result.atoms {
        if element.is_some_and(|z| z != atom.atomic_number) {
            continue;
        }
        if !elements.contains(&atom.atomic_number) {
            elements.push(atom.atomic_number);
        }
    }
    if elements.is_empty() {
        return Err(crate::GxtbError::InvalidInput(
            "--nmr-element is absent from the shielding result".into(),
        ));
    }
    // All-or-nothing referencing (see the doc comment).
    let missing: Vec<u8> = if references.is_empty() {
        Vec::new()
    } else {
        elements
            .iter()
            .copied()
            .filter(|z| !references.iter().any(|(other, _)| other == z))
            .collect()
    };
    if !missing.is_empty() {
        let names: Vec<&str> = missing
            .iter()
            .map(|z| crate::molecule::element_symbol(*z).unwrap_or("X"))
            .collect();
        return Err(crate::GxtbError::InvalidInput(format!(
            "--nmr-reference was given for some elements but not for {}: a spectrum whose axis \
             is a chemical shift for one element and an absolute shielding for another plots \
             two different quantities against one abscissa. Give a reference for every element \
             present, or none",
            names.join(", ")
        )));
    }
    let referenced = !references.is_empty();
    let position = |atom: &crate::magnetic::shielding::AtomShielding| -> f64 {
        let sigma = atom.isotropic_ppm();
        match references.iter().find(|(z, _)| *z == atom.atomic_number) {
            Some((_, reference)) => reference - sigma,
            None => sigma,
        }
    };

    let mut out = String::new();
    out.push_str(&format!(
        "# g-xTB NMR spectrum ({} nuclei, {} element(s)) [experimental]\n\
         # axis = {}\n\
         # line shape = Lorentzian, FWHM = {fwhm_ppm} ppm (an NMR line is the Fourier \
         transform of an exponentially decaying FID)\n\
         # intensity = one UNIT-AREA line per nucleus; natural abundance, relaxation and the \
         nuclear Overhauser effect are NOT modelled, so this is a density of computed nuclei, \
         not an experimental intensity\n\
         # gauge origin = {:+.6} {:+.6} {:+.6} bohr; model = {:?}; converged = {}\n",
        result
            .atoms
            .iter()
            .filter(|a| elements.contains(&a.atomic_number))
            .count(),
        elements.len(),
        if referenced {
            "chemical shift delta = sigma_ref - sigma (ppm), from --nmr-reference"
        } else {
            "ABSOLUTE SHIELDING sigma (ppm) -- NOT a chemical shift; pass --nmr-reference \
             EL=SIGMA_PPM to convert"
        },
        result.gauge_origin[0],
        result.gauge_origin[1],
        result.gauge_origin[2],
        result.model,
        result.converged
    ));
    for line in &result.warnings {
        out.push_str(&format!("# {line}\n"));
    }
    out.push_str("# sticks: atom element ppm\n");
    for atom in &result.atoms {
        if !elements.contains(&atom.atomic_number) {
            continue;
        }
        let symbol = crate::molecule::element_symbol(atom.atomic_number).unwrap_or("X");
        out.push_str(&format!(
            "# stick {} {symbol} {:.6}\n",
            atom.atom_index,
            position(atom)
        ));
    }
    let _ = molecule;

    // A common axis spanning every element, padded by five widths so the tails
    // are on the grid.
    let sticks: Vec<_> = result
        .atoms
        .iter()
        .filter(|a| elements.contains(&a.atomic_number))
        .map(|a| (position(a), a.atomic_number))
        .collect();
    let curve = crate::magnetic::broaden_nmr(
        &sticks,
        &crate::magnetic::NmrSpectrumOptions {
            fwhm_ppm,
            start: range.map(|r| r[0]),
            stop: range.map(|r| r[1]),
            points,
        },
    )?;
    out.push_str(&format!(
        "# grid spacing = {:.12e} ppm; {} points; at least 32 intervals per FWHM\n",
        curve.spacing_ppm,
        curve.grid_ppm.len()
    ));
    let header: Vec<String> = elements
        .iter()
        .map(|z| {
            crate::molecule::element_symbol(*z)
                .unwrap_or("X")
                .to_string()
        })
        .collect();
    out.push_str(&format!("# grid: ppm  {}\n", header.join("  ")));
    for p in 0..curve.grid_ppm.len() {
        out.push_str(&format!("{:.12e}", curve.grid_ppm[p]));
        for column in &curve.intensity {
            out.push_str(&format!(" {:.12e}", column[p]));
        }
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|e| {
        crate::GxtbError::InvalidInput(format!(
            "failed to write --nmr-spectrum {}: {e}",
            path.display()
        ))
    })
}

/// `--multipole-gradient`: the analytic `dM^(n)/dR` block.
///
/// # The origin
///
/// The CENTRE OF MASS, like the printed multipole block and for the same
/// reason: every rank above the first nonvanishing moment is origin dependent,
/// so a derivative referred to the coordinate origin is a function of where the
/// user happened to put the molecule in the file. The printed line names it.
///
/// # The sum rule is checked against its VALUE, not against zero
///
/// A rigid translation by `d` sends `M^(n)` to `sum_k C(n,k) sym[d^(x)k (x)
/// M^(n-k)]`, so `sum_A dM^(n)/dR_{A,alpha}` equals `n sym[e_alpha (x)
/// M^(n-1)]` -- zero only for the rank-1 moment of a NEUTRAL system. This
/// builds that reference from the rank `n-1` moment in the SAME convention and
/// reports the residual against it, so the diagnostic stays a diagnostic at
/// every rank instead of flagging correct higher moments as broken.
fn report_multipole_gradient(
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    generated: &crate::GeneratedScfState,
    order: usize,
    convention: crate::multipole::MultipoleConvention,
) -> crate::Result<()> {
    let origin = crate::multipole::center_of_mass(molecule)?;
    let gradient = crate::multipole::molecular_multipole_gradient(
        calculator, molecule, options, order, convention, origin,
    )?;
    println!(
        "multipole_gradient: rank = {order}, convention = {:?}, origin = centre of mass \
         ({:+.6} {:+.6} {:+.6} bohr)",
        gradient.convention, origin[0], origin[1], origin[2]
    );
    println!(
        "multipole_gradient: converged = {}, provenance = {:?}",
        gradient.converged, gradient.provenance
    );
    for line in &gradient.warnings {
        println!("WARNING [multipole-gradient] {line}");
    }
    // The analytic translational reference: n*sym[e_alpha (x) M^(n-1)], whose
    // component (i1..in) is sum_k delta_{i_k,alpha} M^(n-1)(indices without k).
    let lower = crate::multipole::molecular_multipole(generated, order - 1, convention, origin)?;
    let mut reference: Vec<crate::multipole::CartesianTensor> = Vec::with_capacity(3);
    let size = 3usize.pow(order as u32);
    for alpha in 0..3 {
        let mut data = vec![0.0_f64; size];
        for (flat, slot) in data.iter_mut().enumerate() {
            // Decode the flat index into its `order` Cartesian indices.
            let mut indices = vec![0usize; order];
            let mut rest = flat;
            for position in (0..order).rev() {
                indices[position] = rest % 3;
                rest /= 3;
            }
            let mut total = 0.0_f64;
            for k in 0..order {
                if indices[k] != alpha {
                    continue;
                }
                let remaining: Vec<usize> = indices
                    .iter()
                    .enumerate()
                    .filter(|(position, _)| *position != k)
                    .map(|(_, value)| *value)
                    .collect();
                total += lower.tensor.component(&remaining)?;
            }
            *slot = total;
        }
        reference.push(crate::multipole::CartesianTensor::from_vec(order, data)?);
    }
    let reference: [crate::multipole::CartesianTensor; 3] = reference
        .try_into()
        .map_err(|_| crate::GxtbError::InvalidInput("three axes".to_string()))?;
    let residual = gradient.translational_residual(&reference)?;
    println!(
        "multipole_gradient: translational sum-rule residual = {residual:.3e} \
         (against n*sym[e_a x M^(n-1)], not against zero)"
    );
    for atom in 0..molecule.len() {
        for (axis, letter) in ["x", "y", "z"].iter().enumerate() {
            let tensor = &gradient.derivatives[3 * atom + axis];
            let mut line = format!("dM{order}/dR[{atom},{letter}]_au =");
            for value in tensor.data() {
                line.push_str(&format!(" {value:+.8}"));
            }
            println!("{line}");
        }
    }
    Ok(())
}

fn report_nmr_shieldings(
    calculator: &GxtbCalculator,
    generated: &crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    molecule: &Molecule,
) -> crate::Result<crate::magnetic::shielding::ShieldingResult> {
    let mut result = crate::magnetic::nmr_shieldings(
        generated,
        options,
        crate::magnetic::MagneticModel::LondonPhasePlusTmag,
    )?;
    crate::magnetic::add_restoring_shieldings(
        calculator,
        molecule,
        options,
        &crate::response::ResponseSolverConfig::default(),
        &mut result,
    )?;
    println!(
        "NMR shielding sigma (ppm; sigma_ab = d2E/dB_a dm_b; gauge origin {:+.4} {:+.4} {:+.4} \
         bohr) [experimental]:",
        result.gauge_origin[0], result.gauge_origin[1], result.gauge_origin[2]
    );
    println!(
        "  {:>4} {:>3}  {:>12} {:>12}  {:>12} {:>12} {:>12}",
        "atom", "el", "iso", "aniso", "dia(iso)", "cross(iso)", "para(iso)"
    );
    let iso = |t: &[[f64; 3]; 3]| (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    for atom in &result.atoms {
        let symbol =
            crate::molecule::element_symbol(molecule.atoms()[atom.atom_index].atomic_number)
                .unwrap_or("X");
        let (dia, cross, para) = match &atom.breakdown {
            Some(b) => (
                format!("{:+12.4}", iso(&b.diamagnetic_ppm)),
                format!("{:+12.4}", iso(&b.giao_cross_ppm)),
                format!("{:+12.4}", iso(&b.paramagnetic_ppm)),
            ),
            None => (
                format!("{:>12}", "n/a"),
                format!("{:>12}", "n/a"),
                format!("{:>12}", "n/a"),
            ),
        };
        println!(
            "  {:>4} {:>3}  {:+12.4} {:+12.4}  {dia} {cross} {para}",
            atom.atom_index,
            symbol,
            atom.isotropic_ppm(),
            atom.anisotropy_ppm()
        );
        for row in 0..3 {
            println!(
                "        [{:+12.4} {:+12.4} {:+12.4}]",
                atom.sigma_ppm[row][0], atom.sigma_ppm[row][1], atom.sigma_ppm[row][2]
            );
        }
    }
    println!("  provenance {:?}", result.provenance);
    for line in &result.warnings {
        println!("{line}");
    }
    if !result.converged {
        println!(
            "WARNING [cpscf] the shielding field response did not converge; every tensor above \
             inherits that verdict"
        );
    }
    Ok(result)
}

/// `--j-couplings`: the full four-channel isotropic `J` (design §9.2).
fn report_j_couplings(
    calculator: &crate::GxtbCalculator,
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    molecule: &Molecule,
) -> crate::Result<()> {
    let couplings =
        crate::spin::coupling::spin_spin_couplings(calculator.parameters(), generated, options)?;
    println!(
        "indirect nuclear spin-spin coupling J (FC + SD + PSO + DSO reported SEPARATELY; reduced \
         K in a.u., J in HERTZ) [experimental]:"
    );
    println!(
        "  {:>4} {:>4}  {:>7} {:>7}  {:>14} {:>14} {:>14} {:>14}  {:>14}  {:>12} {:>12}",
        "N", "N'", "iso", "iso", "K^FC", "K^SD", "K^PSO", "K^DSO", "K total", "J / Hz", "dJ / Hz"
    );
    let value = |channel: crate::spin::coupling::ChannelValue| match channel.value() {
        Some(v) => format!("{v:+14.6e}"),
        None => format!("{:>14}", "deferred"),
    };
    for pair in &couplings.pairs {
        let (n, m) = pair.atoms;
        let label = |isotope: Option<crate::magnetic::Isotope>, index: usize| match isotope {
            Some(isotope) => isotope.label.to_string(),
            None => format!(
                "{}(none)",
                crate::molecule::element_symbol(molecule.atoms()[index].atomic_number)
                    .unwrap_or("X")
            ),
        };
        let total = match pair.reduced_total_au() {
            Some(v) => format!("{v:+14.6e}"),
            None => format!("{:>14}", "incomplete"),
        };
        let j = match pair.j_hz {
            Some(v) => format!("{v:+12.4}"),
            None => format!("{:>12}", "no isotope"),
        };
        // The ANISOTROPY dJ = J_33 - (J_11 + J_22)/2 of the symmetric part of
        // the full tensor (FC + the FC-SD cross term + SD + PSO + DSO). A
        // typed absence rather than a zero when there is no tensor or no
        // tabulated isotope.
        let anisotropy = match pair.j_anisotropy_hz() {
            Some(v) => format!("{v:+12.4}"),
            None => format!("{:>12}", "n/a"),
        };
        println!(
            "  {n:>4} {m:>4}  {:>7} {:>7}  {} {} {} {}  {total}  {j} {anisotropy}",
            label(pair.isotopes.0, n),
            label(pair.isotopes.1, m),
            value(pair.fc),
            value(pair.sd),
            value(pair.pso),
            value(pair.dso)
        );
    }
    println!("  Cartesian tensors in row-major order (K in a.u., J in Hz):");
    let format_tensor = |tensor: [[f64; 3]; 3]| {
        tensor
            .iter()
            .flatten()
            .map(|component| format!("{component:+.12e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    for pair in &couplings.pairs {
        let Some(tensors) = pair.tensors else { continue };
        let (n, m) = pair.atoms;
        for (label, tensor) in [
            ("fc", tensors.fc),
            ("fc_sd_cross", tensors.fc_sd_cross),
            ("sd", tensors.sd),
            ("pso", tensors.pso),
            ("dso", tensors.dso),
            ("total", tensors.total()),
        ] {
            println!("  K[{n},{m}] {label} {}", format_tensor(tensor));
        }
        if let Some(tensor) = pair.j_tensor_hz() {
            println!("  J[{n},{m}] {}", format_tensor(tensor));
        }
    }
    let cross_scale = couplings
        .pairs
        .iter()
        .filter_map(|pair| pair.tensors)
        .map(|t| {
            t.fc_sd_cross
                .iter()
                .flat_map(|row| row.iter())
                .fold(0.0_f64, |best, v| best.max(v.abs()))
        })
        .fold(0.0_f64, f64::max);
    let antisymmetry = couplings
        .pairs
        .iter()
        .filter_map(|pair| pair.tensors)
        .map(|t| t.antisymmetry())
        .fold(0.0_f64, f64::max);
    if couplings.pairs.iter().any(|pair| pair.tensors.is_some()) {
        println!(
            "  tensor: max |K^(FC-SD cross)| = {cross_scale:.3e} a.u., \
             max |K_ab - K_ba| = {antisymmetry:.3e} a.u."
        );
    }
    println!(
        "  symmetry max |J_NN' - J_N'N| = {:.3e} Hz -- a Maxwell relation, asserted not imposed",
        couplings.symmetry_residual()
    );
    if let Some(grid) = &couplings.dso_grid {
        for level in &grid.levels {
            println!(
                "  DSO quadrature grid radial {} x polar {} ({} points): electron-count error \
                 {:.2e}, max |K^DSO| {:.6e} a.u.",
                level.level.radial,
                level.level.polar,
                level.points,
                level.electron_count_error,
                level.max_abs_au
            );
        }
        println!(
            "  DSO grid convergence: change from the previous level {:.3e} a.u. on a scale of \
             {:.3e} a.u.",
            grid.max_change_au, grid.scale_au
        );
    }
    println!("  provenance {:?}", couplings.provenance);
    for line in &couplings.warnings {
        println!("{line}");
    }
    if !couplings.converged {
        println!(
            "WARNING [cpscf] a J response solve did not converge; every coupling above inherits \
             that verdict"
        );
    }
    Ok(())
}

/// `--stab` / `--stab-follow`: wavefunction stability analysis (design §17).
/// `--stab` reports the verdict per channel; `--stab-follow` additionally
/// descends unstable INTERNAL channels into their basins (rotated guess +
/// re-SCF, energy drop enforced) and reports the trajectory; an external
/// channel is followed into the spinor SCF only with
/// `--stab-follow-external`. Following is opt-in: without either flag the SCF
/// path is untouched.
fn report_stability(
    generated: &mut crate::GeneratedScfState,
    options: &crate::GeneratedScfOptions,
    followed: Option<&crate::response::stability::StabilizeReport>,
    geometry_moved: bool,
) -> crate::Result<()> {
    use crate::response::stability::{StabilityOptions, stability_from_state};
    println!("wavefunction stability (design §17 STAB) [experimental]:");
    if let Some(report) = followed {
        println!(
            "  follow (run before every property): {} descent(s), stabilized = {}",
            report.descents.len(),
            report.stabilized
        );
        for step in &report.descents {
            println!(
                "  descent: {} λ = {:+.6e} Eh, θ = {:+.3} rad, E {before:.8} -> {after:.8} Eh \
                 (Δ = {drop:+.3e})",
                step.channel.id(),
                step.eigenvalue,
                step.theta,
                before = step.energy_before,
                after = step.energy_after,
                drop = step.energy_after - step.energy_before,
            );
        }
        if let Some(solution) = &report.generalized {
            println!(
                "  spinor solution reached from {} (λ = {:+.6e} Eh): E {:.8} -> {:.8} Eh \
                 (Δ = {:+.3e}), <S²> = {:.4}, max|Im P| = {:.3e}, {} cycle(s), converged = {}",
                solution.channel.id(),
                solution.eigenvalue,
                solution.energy_before,
                solution.energy_after,
                solution.energy_change(),
                solution.spin_squared,
                solution.imaginary_density_max_abs,
                solution.spinor.cycles,
                solution.spinor.converged,
            );
            println!("    atom      m_x        m_y        m_z     (μ_B)");
            for (atom, moment) in solution.atomic_moments.iter().enumerate() {
                println!(
                    "    {:>4} {:>10.5} {:>10.5} {:>10.5}",
                    atom + 1,
                    moment[0],
                    moment[1],
                    moment[2]
                );
            }
            println!(
                "    This solution stands beside the collinear reference. The properties of \
                 this run belong to the collinear one"
            );
        }
        if !report.converged {
            println!(
                "WARNING [stability] a step of the descent did not converge; the verdict \
                 inherits that"
            );
        }
    }
    // The analysis of the reference the properties above were computed on.
    // Without --opt that is the descent's own final analysis (not repeated);
    // after --opt the geometry moved, so the optimized reference is analysed.
    let analysis = match followed {
        Some(report) if !geometry_moved => report.final_analysis.clone(),
        _ => stability_from_state(generated, options, &StabilityOptions::default())?,
    };
    println!("  the reference every property above was computed on:");
    print_stability_analysis(&analysis);
    if !analysis.stable {
        println!(
            "NOTE [stability] the reference is not stable in every channel; properties computed \
             from it inherit a saddle-point reference"
        );
    }
    Ok(())
}

/// One stability analysis, channel by channel: verdict, lowest eigenvalue,
/// dominant excitation. Never a bare boolean (design §17.3).
fn print_stability_analysis(analysis: &crate::response::stability::StabilityAnalysis) {
    println!(
        "  reference: {}, stable = {}, converged = {}",
        if analysis.unrestricted {
            "unrestricted"
        } else {
            "restricted"
        },
        analysis.stable,
        analysis.converged
    );
    for report in &analysis.reports {
        let dominant = match report.dominant.first() {
            Some(entry) => {
                let flips = report.channel
                    == crate::response::stability::StabilityChannel::ExternalGeneralized;
                let (from, to) = match entry.channel {
                    crate::response::SpinChannel::Restricted => ("MO", ""),
                    crate::response::SpinChannel::Alpha => ("α MO", if flips { "β MO " } else { "" }),
                    crate::response::SpinChannel::Beta => ("β MO", if flips { "α MO " } else { "" }),
                };
                format!(
                    ", dominant {from} {} -> {to}{} ({:+.3})",
                    entry.from, entry.to, entry.amplitude
                )
            }
            None => String::new(),
        };
        println!(
            "  {:>22}: {:>9} λ_min = {:+.6e} Eh (resolution {:.1e}){dominant}",
            report.channel.id(),
            match report.verdict {
                crate::response::stability::StabilityVerdict::Stable => "STABLE",
                crate::response::stability::StabilityVerdict::Unstable { .. } => "UNSTABLE",
                crate::response::stability::StabilityVerdict::Indefinite { .. } => "INDEFINITE",
            },
            report.lowest,
            report.resolution,
        );
    }
    println!("  provenance {:?}", analysis.provenance());
    for line in &analysis.warnings {
        println!("{line}");
    }
}

fn report_bands_and_dos(
    generated: &crate::GeneratedScfState,
    molecule: &crate::molecule::Molecule,
    primitive_cell: Option<&crate::periodic::Lattice>,
    kpoint_grid: Option<[usize; 3]>,
    band_path_spec: Option<&str>,
    points_per_segment: usize,
    bands_save: Option<&Path>,
    run_dos: bool,
    dos_broadening_ev: f64,
    dos_points: usize,
    dos_save: Option<&Path>,
) -> crate::Result<()> {
    let options = crate::periodic::band_report::BandsDosOptions {
        band_path: band_path_spec,
        points_per_segment,
        bands_save,
        dos: run_dos,
        dos_broadening_ev,
        dos_points,
        dos_save,
    };
    let report = crate::periodic::band_report::bands_and_dos(
        generated,
        molecule,
        primitive_cell,
        kpoint_grid,
        &options,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// Cubic force constants + VPT2 fundamentals (EXPERIMENTAL).
///
/// Costs `2·N_modes` analytic Hessians (`4·N_modes` with Richardson), each one
/// SCF — so it is `O(N_modes)` SCFs, not `O(N_modes²)`.
fn report_anharmonic(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::GeneratedScfOptions,
    mode_step: f64,
    richardson: bool,
    route: crate::anharmonic::AnharmonicRoute,
) -> crate::Result<()> {
    use crate::anharmonic::{AnharmonicOptions, anharmonic_report};

    let anharmonic_options = AnharmonicOptions {
        mode_step,
        richardson,
        route,
        ..AnharmonicOptions::default()
    };
    let report = anharmonic_report(calculator, molecule, options, &anharmonic_options)?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--anharm-intensities`: IR (and optionally Raman) intensities beyond the
/// double-harmonic approximation, with the two anharmonicities named.
#[allow(clippy::too_many_arguments)]
fn report_anharmonic_intensities(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    mode_step: f64,
    richardson: bool,
    route: crate::anharmonic::AnharmonicRoute,
    raman: bool,
    third_dipole_derivative: bool,
) -> crate::Result<()> {
    use crate::anharmonic::intensities::{
        AnharmonicIntensityOptions, TransitionKind, anharmonic_intensities,
    };
    let anharmonic = crate::anharmonic::AnharmonicOptions {
        mode_step,
        richardson,
        route,
        ..crate::anharmonic::AnharmonicOptions::default()
    };
    let report = anharmonic_intensities(
        calculator,
        molecule,
        options,
        &anharmonic,
        &AnharmonicIntensityOptions {
            ir: true,
            raman,
            third_dipole_derivative,
            ..AnharmonicIntensityOptions::default()
        },
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    println!();
    println!(
        "  band        nu/cm^-1   harmonic/cm^-1   IR/(km/mol)   IR double-harmonic{}",
        if raman {
            "   Raman/(A^4/amu)   Raman DH   rho"
        } else {
            ""
        }
    );
    let kind_order = |kind: TransitionKind| match kind {
        TransitionKind::Fundamental(_) => 0,
        TransitionKind::Overtone(_) => 1,
        TransitionKind::Combination(_, _) => 2,
    };
    let mut bands: Vec<_> = report.bands.iter().collect();
    bands.sort_by(|a, b| {
        kind_order(a.kind).cmp(&kind_order(b.kind)).then(
            a.wavenumber_cm
                .partial_cmp(&b.wavenumber_cm)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    for band in bands {
        let mut line = format!(
            "  {:<10}  {:>9.2}   {:>14.2}   {:>11.5}   {:>18.5}",
            band.kind.label(),
            band.wavenumber_cm,
            band.harmonic_cm,
            band.ir_km_mol.unwrap_or(0.0),
            band.ir_double_harmonic_km_mol.unwrap_or(0.0)
        );
        if raman {
            line.push_str(&format!(
                "   {:>15.6e}   {:>8.3e}   {:>5.3}",
                band.raman_a4_amu.unwrap_or(0.0),
                band.raman_double_harmonic_a4_amu.unwrap_or(0.0),
                band.raman_depolarization.unwrap_or(0.0)
            ));
        }
        println!("{line}");
    }
    if !report.converged {
        println!("  WARNING [cpscf] a response solve behind these intensities did not converge");
    }
    Ok(())
}

/// `--fc-spectrum PATH`: the Duschinsky transform between the ground
/// and followed excited geometries and the vibronic band it generates.
#[allow(clippy::too_many_arguments)]
fn report_franck_condon(
    calculator: &crate::GxtbCalculator,
    ground: &Molecule,
    excited: &crate::response::excited_optimize::ExcitedStateOptimizationResult,
    options: &crate::GeneratedScfOptions,
    td: &crate::TdOptions,
    ground_root: usize,
    ground_optimization_converged: bool,
    max_quanta_per_mode: usize,
    max_total_quanta: usize,
    broadening_cm: f64,
    path: Option<&Path>,
    absorption: &vibronic_absorption::VibronicAbsorptionArgs,
) -> crate::Result<()> {
    use crate::vibronic::{FranckCondonOptions, duschinsky_transform_with_reference_in_field, franck_condon_spectrum};
    println!();
    println!(
        "franck-condon: analytic Hessians of the ground and followed excited surfaces, \
         each at its respective geometry"
    );
    let adiabatic_gap = excited.adiabatic_excitation_energy;
    if absorption.needs_computed_origin() && adiabatic_gap.is_none() {
        return Err(crate::GxtbError::InvalidInput(
            "--vibronic-absorption needs converged ground- and excited-state energies from optimization, or a supplied --vibronic-origin CM".into(),
        ));
    }
    let ground_hessian = crate::hessian::analytic_hessian_report(calculator, ground, options)?;
    let excited_report = crate::response::excited_hessian::excited_state_hessian(
        calculator,
        &excited.molecule,
        options,
        td,
        excited.final_root,
        &crate::response::ResponseSolverConfig::default(),
    )?;
    if !excited_report.converged {
        println!(
            "  WARNING [cpscf] a response solve behind the excited-state Hessian did not \
             converge; the excited normal modes, and therefore the whole band, inherit that \
             verdict"
        );
    }
    println!(
        "  excited-state Hessian: omega = {:.6} Eh, permutation asymmetry {:.3e} (MEASURED \
         on the unsymmetrized assembly)",
        excited_report.omega, excited_report.permutation_asymmetry
    );
    let (transform, zpe_difference_cm, reference) = duschinsky_transform_with_reference_in_field(
        ground,
        &ground_hessian.cartesian,
        &excited.molecule,
        &excited_report.total_hessian,
        crate::anharmonic::AnharmonicOptions::default().minimum_frequency_cm,
        options.electric_field,
    )?;
    let hessians_converged = ground_hessian.converged && excited_report.converged;
    let calculation_converged =
        ground_optimization_converged && excited.converged && hessians_converged;
    let adiabatic_gap = adiabatic_gap.filter(|_| calculation_converged);
    let absolute_origin_cm =
        adiabatic_gap.map(|gap| gap * crate::anharmonic::vpt2::HARTREE_TO_CM + zpe_difference_cm);
    let max_residual = ground_hessian.max_cg_residual.max(excited_report.max_residual);
    let mut warnings = [&ground_hessian.warnings[..], &excited_report.warnings, &excited.warnings].concat();
    if !ground_optimization_converged {
        warnings.push("WARNING [vibronic] the ground-state optimization or its final SCF did not converge".into());
    }
    if !excited.converged {
        warnings.push("WARNING [vibronic] the excited-state optimization or its electronic response did not converge".into());
    }
    absorption.write(
        calculator, ground, options, td, ground_root, &reference, &transform,
        excited.initial_transition_dipole, absolute_origin_cm,
        max_quanta_per_mode, max_total_quanta, broadening_cm,
        calculation_converged,
        max_residual,
        warnings.clone(),
    )?;
    let Some(path) = path else { return Ok(()) };
    let origin_cm = absolute_origin_cm.unwrap_or(0.0);
    let fc_options = FranckCondonOptions {
        max_quanta_per_mode,
        max_total_quanta,
        origin_cm,
        broadening_cm,
        ..FranckCondonOptions::default()
    };
    let spectrum = franck_condon_spectrum(&transform, &fc_options)?;
    for line in &spectrum.messages {
        println!("{line}");
    }
    let origin_description = if let Some(gap) = adiabatic_gap {
        format!("absolute 0-0 origin = {origin_cm:.2} cm^-1 (adiabatic electronic gap {gap:.6} Eh, zero-point difference {zpe_difference_cm:.2} cm^-1)")
    } else {
        "relative wavenumbers from the 0-0 line; an absolute origin requires converged ground- and excited-state optimizations and Hessians".to_string()
    };
    println!("  {origin_description}");
    println!("  strongest lines (wavenumber/cm^-1, FC factor, assignment):");
    for line in spectrum.lines.iter().take(12) {
        let quanta: Vec<String> = line
            .quanta
            .iter()
            .enumerate()
            .filter(|(_, q)| **q > 0)
            .map(|(mode, q)| format!("{q}_{mode}"))
            .collect();
        println!(
            "    {:>10.2}  {:>12.6e}  [{}]",
            line.wavenumber_cm,
            line.franck_condon,
            if quanta.is_empty() {
                "0-0".to_string()
            } else {
                quanta.join(" ")
            }
        );
    }
    let mut text = format!(
        "# {origin_description}\n# converged {calculation_converged}; max_hessian_response_residual {max_residual:.12e}\n"
    );
    for warning in &warnings {
        text.push_str(&format!("# {}\n", warning.trim()));
    }
    text.push_str(&spectrum.export_text(broadening_cm, &fc_options)?);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, text)?;
    println!("franck-condon spectrum written to {}", path.display());
    Ok(())
}

/// Everything about an EXAFS request that depends on the GEOMETRY rather
/// than on the flags, refused before anything expensive runs.
///
/// Split out from [`prepare_exafs`] because `--opt` moves the geometry
/// between the two: the flags are checked once, on the command line, and
/// these checks run again on whatever geometry the spectrum is finally
/// taken of — still ahead of the SCF and the Hessian, never after them.
/// Returns the number of merged paths.
fn validate_exafs_geometry(
    molecule: &Molecule,
    exafs: &crate::xafs::ExafsOptions,
    tables: &crate::xafs::ScatteringData,
) -> crate::Result<usize> {
    if exafs.absorber >= molecule.len() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-absorber {} is outside this structure, which has {} atom(s)",
            exafs.absorber + 1,
            molecule.len()
        )));
    }
    let paths = crate::xafs::enumerate_single_scattering_paths(
        molecule,
        exafs.absorber,
        exafs.path_cutoff_angstrom,
        exafs.path_merge_tolerance_angstrom,
    )?;
    if paths.is_empty() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs: no scatterer within --exafs-rpath {} A of absorber {}; chi(k) would be \
             identically zero, which is a statement about the cutoff and not about the \
             structure",
            exafs.path_cutoff_angstrom,
            exafs.absorber + 1
        )));
    }
    // By element, by name, before the Hessian: a table that is missing for
    // one shell is a missing INPUT, and the caller has to go and get it.
    for path in &paths {
        tables.table(path.element)?;
    }
    if let Some(supplied) = &exafs.sigma_squared_angstrom2
        && supplied.len() != paths.len()
        && supplied.len() != paths.iter().map(|path| path.degeneracy as usize).sum::<usize>()
    {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-sigma2 takes one sigma^2 per individual path or coordination shell; this structure has {} merged \
             path(s) within {} A of absorber {} and {} value(s) were given. Run --exafs \
             without --exafs-sigma2 once to see the path list the order refers to",
            paths.len(),
            exafs.path_cutoff_angstrom,
            exafs.absorber + 1,
            supplied.len()
        )));
    }
    Ok(paths.len())
}

/// Turn the EXAFS command line into a validated request, refusing every
/// incomplete combination BEFORE any driver runs.
///
/// `S₀²`, the mean free path and the scattering table have no default that
/// could pass for a physical choice, so each missing one is named here
/// rather than filled in.
#[allow(clippy::too_many_arguments)]
fn prepare_exafs(
    molecule: &Molecule,
    absorber: Option<usize>,
    s02: Option<f64>,
    mean_free_path: Option<f64>,
    scattering: Option<&Path>,
    path_cutoff: f64,
    k_range: (f64, f64, f64),
    k_weight: u32,
    window_taper: f64,
    temperature: f64,
    sigma_squared: Option<Vec<f64>>,
    qgrid: Option<[usize; 3]>,
) -> crate::Result<(crate::xafs::ExafsOptions, crate::xafs::ScatteringData)> {
    let absorber = absorber.ok_or_else(|| {
        crate::GxtbError::InvalidInput(
            "--exafs needs the absorbing atom: add --exafs-absorber N (1-based). There is no \
             sensible default — the spectrum is a property of ONE site, and picking atom 1 \
             for the caller would answer a question nobody asked"
                .to_string(),
        )
    })?;
    let s02 = s02.ok_or_else(|| {
        crate::GxtbError::InvalidInput(
            "--exafs needs --exafs-s02: the amplitude reduction factor S0^2 is a many-body \
             (intrinsic loss) factor that this ground-state model does NOT compute. It is a \
             REQUIRED INPUT, and defaulting it to a habitual 0.9 would put an unattributed \
             fitted number in the amplitude of every shell"
                .to_string(),
        )
    })?;
    let mean_free_path = mean_free_path.ok_or_else(|| {
        crate::GxtbError::InvalidInput(
            "--exafs needs --exafs-mfp: the photoelectron mean free path is an INELASTIC \
             loss length, not a ground-state property, so this model does not compute it. It \
             is a REQUIRED INPUT"
                .to_string(),
        )
    })?;
    let scattering = scattering.ok_or_else(|| {
        crate::GxtbError::InvalidInput(
            "--exafs needs --exafs-scattering FILE: the scattering amplitudes |F(k)| and \
             phases phi(k) come from a RELATIVISTIC ATOMIC calculation that g-xTB does not \
             perform, and the file must carry a '# provenance:' line saying where its \
             numbers came from. Shipping a built-in table whose origin is 'a table I found' \
             is exactly what this refusal exists to prevent"
                .to_string(),
        )
    })?;
    // The two required physical inputs are range-checked HERE and not left
    // to the library: `exafs_spectrum` does refuse them, but the CLI reaches
    // it only after the analytic Hessian, and a refusal that arrives after
    // the expensive part is the failure this whole block exists to prevent.
    // The smoke test caught exactly that — `--exafs-s02 0` printed the
    // banner, paid for a Hessian, and only then said 0 is not a value.
    for (flag, value) in [("--exafs-s02", s02), ("--exafs-mfp", mean_free_path)] {
        if !(value > 0.0) || !value.is_finite() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "{flag} must be positive and finite, got {value}. S0^2 and the mean free \
                 path are INPUTS this model does not compute, and neither has a default \
                 that could pass for a physical choice"
            )));
        }
    }
    if !(path_cutoff > 0.0) || !path_cutoff.is_finite() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-rpath must be positive and finite, got {path_cutoff}"
        )));
    }
    let (k_min, k_max, k_step) = k_range;
    if !(k_step > 0.0) || !k_step.is_finite() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-krange needs a positive, finite KSTEP, got {k_step}"
        )));
    }
    if !(k_max > k_min) || k_min < 0.0 || !k_min.is_finite() || !k_max.is_finite() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-krange needs 0 <= KMIN < KMAX, got [{k_min}, {k_max}]"
        )));
    }
    if !(window_taper >= 0.0) || !window_taper.is_finite() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-window must be non-negative and finite, got {window_taper}"
        )));
    }
    if 2.0 * window_taper > k_max - k_min {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-window {window_taper} A^-1 is wider than half the k window \
             [{k_min}, {k_max}]: the Hanning window would never reach 1 and the transform's \
             amplitude would be set by the taper rather than by the data"
        )));
    }
    if !(temperature >= 0.0) || !temperature.is_finite() {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--exafs-temperature must be non-negative and finite, got {temperature} K"
        )));
    }
    // Before the file is opened: where the caller's sigma^2 comes from.
    crate::xafs::check_phonon_grid(molecule.cell().is_some(), sigma_squared.is_some(), qgrid)?;
    let tables = crate::xafs::ScatteringData::from_path(scattering)?;
    let exafs = crate::xafs::ExafsOptions {
        absorber: absorber - 1,
        s02,
        mean_free_path_angstrom: mean_free_path,
        path_cutoff_angstrom: path_cutoff,
        k_min,
        k_max,
        k_step,
        k_weight,
        window_taper,
        temperature_kelvin: temperature,
        sigma_squared_angstrom2: sigma_squared,
        ..crate::xafs::ExafsOptions::default()
    };
    validate_exafs_geometry(molecule, &exafs, &tables)?;
    Ok((exafs, tables))
}

/// Run and report the EXAFS spectrum, writing the house-style file.
fn report_exafs(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    exafs: &crate::xafs::ExafsOptions,
    tables: &crate::xafs::ScatteringData,
    qgrid: Option<[usize; 3]>,
    path: &Path,
) -> crate::Result<()> {
    println!();
    println!(
        "exafs: chi(k) from a SINGLE-SCATTERING path expansion. XANES is NOT available under \
         any flag: g-xTB is valence-only, it has no core shells, so the initial state of a \
         core-level transition does not exist in this model (--xanes says so and refuses). \
         There is no absolute energy axis here either — no E0 — so the abscissa is k, never \
         the photon energy."
    );
    println!(
        "  S0^2 = {:.6} and the mean free path = {:.4} A are INPUTS supplied on the command \
         line; neither is computed by this model.",
        exafs.s02, exafs.mean_free_path_angstrom
    );
    // The Hessian is paid for only when sigma^2 has to be computed — and
    // only after `validate_exafs_geometry` has cleared this geometry.
    validate_exafs_geometry(molecule, exafs, tables)?;
    let phonons = match qgrid {
        Some(grid) => {
            println!(
                "  sigma^2: from this crate's OWN phonons at {:.2} K on the {grid:?} q grid — the \
                 mean-square RELATIVE displacement of each atom pair along its bond, summed over \
                 the Brillouin zone. It is NOT a fitted parameter; converge it in the grid.",
                exafs.temperature_kelvin
            );
            let (report, _) =
                crate::phonon::band::phonon_grid_report(calculator, molecule, options, grid)?;
            for line in &report.messages {
                println!("{line}");
            }
            Some(report)
        }
        None => None,
    };
    let hessian = if phonons.is_some() {
        None
    } else if exafs.sigma_squared_angstrom2.is_some() {
        println!(
            "  sigma^2: SUPPLIED on the command line (--exafs-sigma2); no Hessian is \
             computed and none of these sigma^2 is this crate's own number."
        );
        None
    } else {
        println!(
            "  sigma^2: from this crate's OWN analytic Hessian at {:.2} K — the \
             mean-square RELATIVE displacement projected on each bond direction, summed \
             over the Eckart-projected genuine modes. It is NOT a fitted parameter, and \
             that connection is the part a standalone EXAFS code cannot make.",
            exafs.temperature_kelvin
        );
        let report = crate::hessian::analytic_hessian_report(calculator, molecule, options)?;
        println!(
            "  Debye-Waller Hessian: converged={}, max relative CG residual {:.6e}, provenance {:?}",
            report.converged, report.max_cg_residual, report.provenance
        );
        Some(report.cartesian)
    };
    let vibrations = match (&phonons, &hessian) {
        (Some(report), _) => Some(crate::xafs::Vibrations::Phonons(report)),
        (None, Some(hessian)) => Some(crate::xafs::Vibrations::Hessian(hessian)),
        (None, None) => None,
    };
    let spectrum = crate::xafs::exafs_spectrum_from(molecule, vibrations, tables, exafs)?;
    for line in &spectrum.messages {
        println!("{line}");
    }
    println!("  scattering provenance (every table that entered):");
    for line in &spectrum.scattering_provenance {
        println!("    {line}");
    }
    println!(
        "  paths (half-path R/A, element Z, degeneracy, sigma^2/A^2) — sigma^2 source: {}",
        spectrum.debye_waller_source.label()
    );
    for path_entry in &spectrum.paths {
        println!(
            "    {:>8.4}  Z={:<3} N={:>5.1}  {:>12.6e}",
            path_entry.distance_angstrom,
            path_entry.element,
            path_entry.degeneracy,
            path_entry.sigma_squared_angstrom2.unwrap_or(f64::NAN)
        );
    }
    let peak = spectrum
        .r
        .iter()
        .zip(&spectrum.chi_r_magnitude)
        .max_by(|a, b| a.1.total_cmp(b.1));
    if let Some((r, magnitude)) = peak {
        println!(
            "  |chi~(R)| peaks at R = {r:.4} A with {magnitude:.6e}. That R is the transform \
             coordinate, NOT a bond length: the scattering phase shifts the peak below the \
             true half-path distance, and this implementation does not correct for it."
        );
    }
    let text = spectrum.export_text(exafs)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, text)?;
    println!("exafs spectrum written to {}", path.display());
    Ok(())
}

/// Normal-mode displacement patterns (bohr per unit normal coordinate) for
/// the directional CLI flags, from the analytic Hessian.
fn mode_patterns(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
) -> crate::Result<crate::anharmonic::HarmonicReference> {
    crate::anharmonic::harmonic_reference(
        calculator,
        molecule,
        options,
        crate::anharmonic::AnharmonicOptions::default().minimum_frequency_cm,
    )
}

/// Resolve the directional patterns: `--patterns FILE` (multi-frame XYZ,
/// one displacement pattern per frame, in the input's own units) wins over
/// the normal modes. Returns the patterns and the unit note for the report.
fn resolve_patterns(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    pattern_file: Option<&Path>,
    unit: CoordinateUnit,
    what: &str,
    order: usize,
) -> crate::Result<(Vec<Vec<[f64; 3]>>, String)> {
    if let Some(path) = pattern_file {
        let patterns = read_pattern_frames(path, molecule.len())
            .map_err(|err| crate::GxtbError::InvalidInput(format!("--patterns ({what}): {err}")))?;
        let units_note = match unit {
            CoordinateUnit::Angstrom => {
                format!("Eh per unit pattern-variable^{order} (file in Angstrom)")
            }
            CoordinateUnit::Bohr => {
                format!("Eh per unit pattern-variable^{order} (file in bohr)")
            }
        };
        return Ok((patterns, units_note));
    }
    let reference = mode_patterns(calculator, molecule, options)?;
    let patterns: Vec<Vec<[f64; 3]>> = reference
        .modes
        .iter()
        .map(|mode| {
            let nat = molecule.len();
            (0..nat)
                .map(|atom| {
                    [
                        mode[3 * atom] * reference.inverse_sqrt_mass[3 * atom],
                        mode[3 * atom + 1] * reference.inverse_sqrt_mass[3 * atom + 1],
                        mode[3 * atom + 2] * reference.inverse_sqrt_mass[3 * atom + 2],
                    ]
                })
                .collect()
        })
        .collect();
    Ok((
        patterns,
        format!("Eh per unit normal-coordinate^{order} (bohr per unit)"),
    ))
}

/// Read displacement patterns from a multi-frame XYZ file: each frame is a
/// count line, a comment line, and one `symbol x y z` row per atom.
/// Positions are displacements in the file's own units (no conversion — the
/// pattern variable is defined by the file); element symbols are ignored.
/// Frames must all carry the same atom count as the input molecule.
fn read_pattern_frames(path: &Path, natoms: usize) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    // Blank lines are frame separators, not content.
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let mut patterns = Vec::new();
    let mut cursor = 0usize;
    let mut frame = 0usize;
    while cursor < lines.len() {
        frame += 1;
        let count: usize = lines[cursor].parse().map_err(|_| {
            format!(
                "frame {frame}: expected an atom count, got '{}'",
                lines[cursor]
            )
        })?;
        if count != natoms {
            return Err(format!(
                "frame {frame} has {count} atoms but the input molecule has {natoms}"
            ));
        }
        cursor += 2; // count + comment
        let mut pattern = Vec::with_capacity(count);
        for row in 0..count {
            let line = lines
                .get(cursor + row)
                .ok_or_else(|| format!("frame {frame} ends after {} of {count} atom rows", row))?;
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 4 {
                return Err(format!(
                    "frame {frame} row {}: expected 'symbol x y z', got '{line}'",
                    row + 1
                ));
            };
            let tail = &fields[fields.len() - 3..];
            let mut displacement = [0.0f64; 3];
            for (axis, field) in tail.iter().enumerate() {
                let value: f64 = field.parse().map_err(|_| {
                    format!("frame {frame} row {}: '{field}' is not a number", row + 1)
                })?;
                displacement[axis] = value;
            }
            if !displacement.iter().all(|value: &f64| value.is_finite()) {
                return Err(format!(
                    "frame {frame} row {}: non-finite displacement",
                    row + 1
                ));
            }
            pattern.push(displacement);
        }
        cursor += count;
        patterns.push(pattern);
    }
    if patterns.is_empty() {
        return Err("no pattern frame found".to_string());
    }
    Ok(patterns)
}

/// `--cubic-along I,J,K:...`: Φ on the named patterns (Eh per unit
/// pattern-variable^3, 1-based indices in the flag). Patterns are normal
/// modes unless `--patterns FILE` supplies displacement tables.
fn report_cubic_along(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    triples: &[[usize; 3]],
    pattern_file: Option<&Path>,
    unit: CoordinateUnit,
) -> crate::Result<()> {
    let (patterns, units_note) = resolve_patterns(
        calculator,
        molecule,
        options,
        pattern_file,
        unit,
        "cubic",
        3,
    )?;
    let npatterns = patterns.len();
    for triple in triples {
        if triple.iter().any(|&m| m >= npatterns) {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--cubic-along triple {triple:?} names a pattern outside 1..={npatterns}"
            )));
        }
    }
    let result = crate::response::cubic_force::analytic_cubic_force_constants_along(
        calculator,
        molecule,
        options,
        &crate::response::cubic_force::AnalyticCubicOptions::default(),
        &patterns,
        triples,
    )?;
    println!("cubic force constants along patterns ({units_note}):");
    if options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        println!("  route: CPCM-X nuclear Taylor polarization");
    }
    for (triple, value) in result.triples.iter().zip(result.values.iter()) {
        println!(
            "  ({}, {}, {}) = {:+.6e}",
            triple[0] + 1,
            triple[1] + 1,
            triple[2] + 1,
            value
        );
    }
    println!(
        "  max |Phi| = {:.3e}, permutation asymmetry = {:.3e}, evaluations = {}",
        result.max_abs(),
        result.permutation_asymmetry,
        result.evaluations
    );
    if !result.converged {
        println!("  WARNING [cpscf] a leg solve did not converge");
    }
    println!("  max relative solver residual: {:.3e}", result.max_residual);
    println!("  provenance: {:?}", result.provenance);
    Ok(())
}

/// `--quartic-along I,J,K,L:...`: Φ on the named patterns (Eh per unit
/// pattern-variable^4).
fn report_quartic_along(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    quadruples: &[[usize; 4]],
    pattern_file: Option<&Path>,
    unit: CoordinateUnit,
) -> crate::Result<()> {
    let (patterns, units_note) = resolve_patterns(
        calculator,
        molecule,
        options,
        pattern_file,
        unit,
        "quartic",
        4,
    )?;
    let npatterns = patterns.len();
    for quadruple in quadruples {
        if quadruple.iter().any(|&m| m >= npatterns) {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--quartic-along quadruple {quadruple:?} names a pattern outside 1..={npatterns}"
            )));
        }
    }
    let result = crate::response::quartic_force::analytic_quartic_force_constants_along(
        calculator,
        molecule,
        options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        &patterns,
        quadruples,
    )?;
    println!("quartic force constants along patterns ({units_note}):");
    if options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        println!("  route: CPCM-X nuclear Taylor polarization");
    }
    for (quadruple, value) in result.quadruples.iter().zip(result.values.iter()) {
        println!(
            "  ({}, {}, {}, {}) = {:+.6e}",
            quadruple[0] + 1,
            quadruple[1] + 1,
            quadruple[2] + 1,
            quadruple[3] + 1,
            value
        );
    }
    println!(
        "  max |Phi| = {:.3e}, leg solves = {}, pair solves = {}",
        result.max_abs(),
        result.leg_solves,
        result.pair_solves
    );
    if !result.converged {
        println!("  WARNING [cpscf] a leg or pair solve did not converge");
    }
    println!("  max relative solver residual: {:.3e}", result.max_residual);
    println!("  provenance: {:?}", result.provenance);
    Ok(())
}

/// `--cubic-block A,B,...`: the cubic sub-tensor over the atoms' coordinates
/// (Eh/bohr³, 1-based atom indices in the flag).
fn report_cubic_block(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    atoms: &[usize],
) -> crate::Result<()> {
    for &atom in atoms {
        if atom >= molecule.len() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--cubic-block atom {} is outside 1..={}",
                atom + 1,
                molecule.len()
            )));
        }
    }
    let mut coordinates = Vec::new();
    for &atom in atoms {
        coordinates.extend([3 * atom, 3 * atom + 1, 3 * atom + 2]);
    }
    let result = crate::response::cubic_force::analytic_cubic_force_constants_block(
        calculator,
        molecule,
        options,
        &crate::response::cubic_force::AnalyticCubicOptions::default(),
        &coordinates,
    )?;
    println!("cubic force constants on atom block {atoms:?} (Eh/bohr^3):");
    if options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        println!("  route: CPCM-X nuclear Taylor polarization");
    }
    for (triple, value) in result.triples.iter().zip(result.values.iter()) {
        println!(
            "  ({}, {}, {}) = {:+.6e}",
            triple[0], triple[1], triple[2], value
        );
    }
    println!(
        "  max |Phi| = {:.3e}, evaluations = {}",
        result.max_abs(),
        result.evaluations
    );
    if !result.converged {
        println!("  WARNING [cpscf] a leg solve did not converge");
    }
    println!("  max relative solver residual: {:.3e}", result.max_residual);
    println!("  provenance: {:?}", result.provenance);
    Ok(())
}

/// `--quartic-block A,B,...`: quartic quadruples within the atoms'
/// coordinates (Eh/bohr⁴). Refused above 9 coordinates (273 quadruples is
/// the sensible ceiling; wider selections belong to `--quartic-along`).
fn report_quartic_block(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    atoms: &[usize],
) -> crate::Result<()> {
    for &atom in atoms {
        if atom >= molecule.len() {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--quartic-block atom {} is outside 1..={}",
                atom + 1,
                molecule.len()
            )));
        }
    }
    let mut coordinates = Vec::new();
    for &atom in atoms {
        coordinates.extend([3 * atom, 3 * atom + 1, 3 * atom + 2]);
    }
    if coordinates.len() > 9 {
        return Err(crate::GxtbError::InvalidInput(format!(
            "--quartic-block covers {} coordinates ({} atoms): above the 9-coordinate ceiling; \
             select modes with --quartic-along instead",
            coordinates.len(),
            atoms.len()
        )));
    }
    let result = crate::response::quartic_force::analytic_quartic_force_constants_block(
        calculator,
        molecule,
        options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        &coordinates,
    )?;
    println!("quartic force constants on atom block {atoms:?} (Eh/bohr^4):");
    if options.solvation.as_ref().is_some_and(|request| request.cpcmx.is_some()) {
        println!("  route: CPCM-X nuclear Taylor polarization");
    }
    for (quadruple, value) in result.quadruples.iter().zip(result.values.iter()) {
        println!(
            "  ({}, {}, {}, {}) = {:+.6e}",
            quadruple[0], quadruple[1], quadruple[2], quadruple[3], value
        );
    }
    println!("  max |Phi| = {:.3e}", result.max_abs());
    if !result.converged {
        println!("  WARNING [cpscf] a leg or pair solve did not converge");
    }
    println!("  max relative solver residual: {:.3e}", result.max_residual);
    println!("  provenance: {:?}", result.provenance);
    Ok(())
}

/// `--cubic-tensor --cubic-tensor-save PATH`: the FULL molecular Cartesian
/// third-order tensor `Φ_abc` (Eh/bohr³) through the narrated report, written
/// rather than printed — `(3N)³` doubles is 8 MB at ten atoms.
fn report_cubic_tensor(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    save: &Path,
) -> crate::Result<()> {
    // The SAME report the Python and ASE surfaces wrap, so the three print
    // the same diagnostics in the same words.
    let report = crate::response::cubic_force::analytic_cubic_force_constants_report(
        calculator,
        molecule,
        options,
        &crate::response::cubic_force::AnalyticCubicOptions {
            // Measured rather than assumed: the asymmetry IS the tensor's
            // error bar, and a full-tensor run can afford a few samples.
            permutation_samples: 4,
            ..crate::response::cubic_force::AnalyticCubicOptions::default()
        },
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(parent) = save.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(std::fs::File::create(save)?);
    report.constants.write_text(&mut writer, 1.0e-12)?;
    writer.flush()?;
    println!("cubic-tensor: tensor written to {}", save.display());
    Ok(())
}

/// `--quartic-tensor --quartic-tensor-save PATH`: the FULL molecular
/// Cartesian fourth-order tensor `Φ_abcd` (Eh/bohr⁴) through the narrated
/// report, written rather than printed.
fn report_quartic_tensor(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    save: &Path,
) -> crate::Result<()> {
    let n = 3 * molecule.len();
    let quadruples = n * (n + 1) * (n + 2) * (n + 3) / 24;
    println!(
        "quartic-tensor: {quadruples} unordered quadruple(s) of {n} coordinates, each ~30 \
         frozen-functional evaluations of orders 3-4 (plus 4 re-assembled to measure the \
         permutation asymmetry)"
    );
    // The SAME report the Python and ASE surfaces wrap.
    let report = crate::response::quartic_force::analytic_quartic_force_constants_tensor_report(
        calculator,
        molecule,
        options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        2,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    if let Some(parent) = save.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(std::fs::File::create(save)?);
    report.tensor.write_text(&mut writer, 1.0e-12)?;
    writer.flush()?;
    println!("quartic-tensor: tensor written to {}", save.display());
    Ok(())
}

/// `--quartic-cartesian A,B,C,D:...`: `Φ_abcd` on explicit CARTESIAN
/// coordinate quadruples (Eh/bohr⁴, 1-based `3*atom + axis` in the flag) —
/// the Cartesian entry point of the `2n+2` engine, which `--quartic-block`
/// reaches only through whole atoms.
fn report_quartic_cartesian(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    quadruples: &[[usize; 4]],
) -> crate::Result<()> {
    let ndof = 3 * molecule.len();
    for quadruple in quadruples {
        if quadruple.iter().any(|&c| c >= ndof) {
            return Err(crate::GxtbError::InvalidInput(format!(
                "--quartic-cartesian quadruple {:?} names a coordinate outside 1..={ndof}",
                quadruple.map(|c| c + 1)
            )));
        }
    }
    let report = crate::response::quartic_force::analytic_quartic_force_constants_report(
        calculator,
        molecule,
        options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        None,
        quadruples,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    println!("quartic force constants on Cartesian coordinates (Eh/bohr^4):");
    for (quadruple, value) in report
        .constants
        .quadruples
        .iter()
        .zip(report.constants.values.iter())
    {
        println!(
            "  ({}, {}, {}, {}) = {:+.6e}",
            quadruple[0] + 1,
            quadruple[1] + 1,
            quadruple[2] + 1,
            quadruple[3] + 1,
            value
        );
    }
    Ok(())
}

/// `dbeta_{abg}/dR` (a.u. per bohr) for every Cartesian coordinate.
///
/// The mixed `2n+2` engine on one nuclear slot and three field slots. Every
/// one of the 27 field-index orders is assembled in its OWN order, so the
/// Kleinman asymmetry printed below is measured, not hidden.
fn report_hyper_raman(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::GeneratedScfOptions,
) -> crate::Result<()> {
    let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
    let report = crate::response::hyper_raman::hyper_raman_report(
        calculator,
        molecule,
        options,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
        &coordinates,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

fn report_beta_cartesian_tensor(tensor: &[[[f64; 3]; 3]; 3]) {
    const AXES: [&str; 3] = ["x", "y", "z"];
    println!("  tensor beta[a][b][c] / a.u. (one block per a, rows b, columns c):");
    for (axis, plane) in tensor.iter().enumerate() {
        println!("    a = {}:", AXES[axis]);
        for row in plane {
            println!("      {:>16.6} {:>16.6} {:>16.6}", row[0], row[1], row[2]);
        }
    }
}

/// Static first hyperpolarizability (EXPERIMENTAL).
fn report_hyperpolarizability(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::GeneratedScfOptions,
    field_step: f64,
) -> crate::Result<()> {
    let beta =
        crate::response::static_hyperpolarizability(calculator, molecule, options, field_step)?;
    const AXES: [&str; 3] = ["x", "y", "z"];
    println!();
    // The route is REPORTED, not implied: since analytic production β the analytic 2n+1 form is
    // the default wherever it applies, and the two routes have different error
    // budgets (machine precision on a converged response versus O(h^2)
    // truncation), so a printed field step would be incorrect on the analytic path.
    println!(
        "beta: static first hyperpolarizability (a.u.), {}",
        match beta.route {
            crate::response::BetaRoute::Analytic2np1 =>
                "analytic 2n+1 (3 CPHF solves, no finite differences)".to_string(),
            crate::response::BetaRoute::AnalyticThermalEquilibrium =>
                "analytic fixed-particle-number thermal equilibrium response".to_string(),
            crate::response::BetaRoute::AnalyticPostScfTaylor =>
                "analytic conductor and post-SCF restoration Taylor response".to_string(),
            crate::response::BetaRoute::FieldDifference => format!(
                "central difference of the ANALYTIC polarizability at field step {} a.u.",
                beta.field_step
            ),
        }
    );
    if matches!(
        beta.route,
        crate::response::BetaRoute::AnalyticThermalEquilibrium
            | crate::response::BetaRoute::AnalyticPostScfTaylor
    ) {
        println!(
            "  route = {:?}, provenance: {:?}, {} response solves",
            beta.route, beta.provenance, beta.solve_count
        );
        report_beta_cartesian_tensor(&beta.tensor);
    }
    println!(
        "  max |beta| = {:.6e}, beta_z = {:.6e}, permutation asymmetry = {:.3e} (relative; \
         beta is exactly index-symmetric, so this IS the error bar of the field-difference \
         route; on the analytic route it is machine noise)",
        beta.max_abs(),
        beta.vector_z(),
        beta.permutation_asymmetry()
    );
    println!("  worst CPHF residual = {:.3e}", beta.max_cg_residual);
    for kappa in 0..3 {
        for lambda in 0..3 {
            for mu in lambda..3 {
                let value = beta.tensor[kappa][lambda][mu];
                if value.abs() > 1.0e-6 * beta.max_abs().max(1.0) {
                    println!(
                        "  beta_{}{}{} = {value:.6e}",
                        AXES[kappa], AXES[lambda], AXES[mu]
                    );
                }
            }
        }
    }
    Ok(())
}

/// Report a DC-g-xTB run.
///
/// DC reports a FREE energy, not a total energy, and the two are printed
/// separately: `A = E − T·S_el` is the quantity the method is stationary in,
/// and labelling it "total energy" would invite comparison with a molecular
/// `total()` that means something else.
#[allow(clippy::too_many_arguments)]
fn report_dc(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::GeneratedScfOptions,
    preset: Option<&str>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<&str>,
    electronic_kt: Option<f64>,
) -> crate::Result<()> {
    let report = crate::dc::dc_report(
        calculator,
        molecule,
        options,
        preset,
        central_angstrom,
        buffer_angstrom,
        smooth,
        electronic_kt,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--dc --stress`: the DC energy report followed by the DC stress tensor.
///
/// ONE library call rather than a DC run plus a separate stress, because
/// [`crate::dc::dc_stress_report`] takes the stress on the run's OWN partition
/// and resolved electronic temperature ([`crate::dc::DcCalculation::scf_options`]).
/// A CLI that ran the two itself would be free to hand the stress a different
/// partition than the energy it prints beside it.
///
/// The messages already carry the two caveats that decide whether the tensor
/// may be used: it is EXACT only in the single-subsystem limit (gated
/// bit-for-bit against the production Γ stress in `tests/dc_periodic.rs`), and
/// on a real partition it carries the same ungated Yang–Lee residual the DC
/// gradient does.
#[allow(clippy::too_many_arguments)]
fn report_dc_stress(
    calculator: &crate::GxtbCalculator,
    molecule: &crate::molecule::Molecule,
    options: &crate::GeneratedScfOptions,
    preset: Option<&str>,
    central_angstrom: Option<f64>,
    buffer_angstrom: Option<f64>,
    smooth: Option<&str>,
    electronic_kt: Option<f64>,
) -> crate::Result<()> {
    // The same step the ordinary `--stress` path uses, so the two tensors are
    // comparable in the single-subsystem limit where they must agree. It is
    // consumed only by the finite-difference fallback; the production
    // unified-exchange path is the analytic single-SCF tensor.
    const FD_STRAIN_STEP: f64 = 1.0e-4;
    let report = crate::dc::dc_stress_report(
        calculator,
        molecule,
        options,
        preset,
        central_angstrom,
        buffer_angstrom,
        smooth,
        electronic_kt,
        FD_STRAIN_STEP,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The band-path parser: accepted shapes and every refusal branch —
    /// including the NaN case, which `f64::parse` ACCEPTS ("NaN" parses to a
    /// NaN), so the explicit finiteness refusal is load-bearing.
    #[test]
    fn band_path_parsing_accepts_and_refuses() {
        let path = parse_band_path("0,0,0:0.5,0,0:0.5,0.5,0").expect("valid path");
        assert_eq!(path.len(), 3);
        assert!((path[1][0] - 0.5).abs() < 1.0e-15);
        assert!(parse_band_path("0,0,0").is_err(), "single vertex");
        assert!(parse_band_path("0,0:1,1,1").is_err(), "two components");
        assert!(parse_band_path("0,0,x:1,1,1").is_err(), "non-numeric");
        assert!(
            parse_band_path("0,0,0:0,0,0").is_err(),
            "zero-length segment"
        );
        assert!(parse_band_path("0,0,NaN:1,1,1").is_err(), "non-finite");
    }

    /// Pattern-table, index-group and atom-list parsing for the directional
    /// CLI flags: shapes, 1-based to 0-based conversion, and every refusal.
    #[test]
    fn pattern_table_parsing_accepts_and_refuses() {
        assert_eq!(
            parse_index_groups("1,1,2:2,3,3", 3).expect("valid triples"),
            vec![vec![0, 0, 1], vec![1, 2, 2]]
        );
        assert_eq!(
            parse_index_groups("1,2,3,4", 4).expect("valid quadruple"),
            vec![vec![0, 1, 2, 3]]
        );
        assert!(parse_index_groups("1,2:3,4,5", 3).is_err(), "ragged groups");
        assert!(parse_index_groups("0,1,1", 3).is_err(), "0-based index");
        assert!(parse_index_groups("1,x,1", 3).is_err(), "non-numeric");
        assert!(parse_index_groups("", 3).is_err(), "empty spec");
        assert_eq!(parse_atom_list("1,3").expect("valid atoms"), vec![0, 2]);
        assert_eq!(parse_atom_list("2,1,2").expect("dedup"), vec![0, 1]);
        assert!(parse_atom_list("0").is_err(), "0-based atom");
        assert!(parse_atom_list("").is_err(), "empty list");

        // Multi-frame XYZ: two one-atom patterns, symbols ignored.
        let dir = std::env::temp_dir().join(format!("gxtb_patterns_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch");
        let path = dir.join("patterns.xyz");
        std::fs::write(
            &path,
            "1\nfirst\nH 0.1 0.0 0.0\n\n1\nsecond\nH 0.0 0.0 0.2\n",
        )
        .expect("write patterns");
        let patterns = read_pattern_frames(&path, 1).expect("two frames");
        assert_eq!(patterns.len(), 2);
        assert!((patterns[0][0][0] - 0.1).abs() < 1.0e-15);
        assert!((patterns[1][0][2] - 0.2).abs() < 1.0e-15);
        // Wrong atom count, truncated frame, non-numeric entry.
        std::fs::write(&path, "2\nc\nH 0 0 0\nH 0 0 0\n").expect("rewrite");
        assert!(
            read_pattern_frames(&path, 1).is_err(),
            "atom-count mismatch"
        );
        std::fs::write(&path, "1\nc\nH 0 0\n").expect("rewrite");
        assert!(read_pattern_frames(&path, 1).is_err(), "truncated row");
        std::fs::write(&path, "1\nc\nH 0 0 x\n").expect("rewrite");
        assert!(read_pattern_frames(&path, 1).is_err(), "non-numeric");
        std::fs::write(&path, "1\nc\nH 0 0 nan\n").expect("rewrite");
        assert!(read_pattern_frames(&path, 1).is_err(), "non-finite");
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// The (Z*, ε) file parser: a round trip (the ±Z pair is ASR-exact, so
    /// the projection must leave it untouched) and the refusal branches.
    #[test]
    fn born_file_parsing_round_trips_and_refuses() {
        let path =
            std::env::temp_dir().join(format!("gxtb_born_parse_test_{}.txt", std::process::id()));
        std::fs::write(
            &path,
            "# comment line\nepsilon 2.25\nborn 1.1 0 0 0 1.1 0 0 0 1.1\n\
             born -1.1 0 0 0 -1.1 0 0 0 -1.1\n",
        )
        .expect("write born file");
        let (born, dielectric, _) =
            crate::phonon::band::parse_born_charge_file(&path, 2).expect("parse");
        assert!((dielectric[0][0] - 2.25).abs() < 1.0e-15);
        assert!((dielectric[0][1]).abs() < 1.0e-15);
        assert!((born.tensors()[0][0][0] - 1.1).abs() < 1.0e-12);
        assert!(born.asr_removed() < 1.0e-15, "±Z pair needed no projection");
        assert!(
            crate::phonon::band::parse_born_charge_file(&path, 3).is_err(),
            "atom-count mismatch accepted"
        );

        std::fs::write(&path, "born 1 0 0 0 1 0 0 0 1\n").expect("rewrite");
        assert!(
            crate::phonon::band::parse_born_charge_file(&path, 1).is_err(),
            "missing epsilon accepted"
        );
        std::fs::write(&path, "epsilon 1\nnonsense 3\n").expect("rewrite");
        assert!(
            crate::phonon::band::parse_born_charge_file(&path, 0).is_err(),
            "unknown keyword accepted"
        );
        let _ = std::fs::remove_file(&path);
    }
}

/// `--phonon-thermo N1 N2 N3`: the harmonic thermodynamic functions and the
/// phonon DOS on that BvK torus (design §18.2, route phonon thermodynamics).
///
/// The Γ acoustic branches are removed by projection onto the rigid
/// translations, never by a frequency cut. An imaginary mode is REFUSED
/// unless `--phonon-thermo-exclude-imaginary` is given, in which case every
/// excluded frequency is named in a warning.
fn report_phonon_thermo(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    exclude_imaginary: bool,
) -> crate::Result<()> {
    use crate::phonon::thermo::{DosOptions, ImaginaryModePolicy, ThermoOptions};
    let thermo_options = ThermoOptions {
        imaginary: if exclude_imaginary {
            ImaginaryModePolicy::Exclude
        } else {
            ImaginaryModePolicy::Refuse
        },
        ..ThermoOptions::default()
    };
    let report = crate::phonon::thermo::phonon_thermodynamics_report(
        calculator,
        molecule,
        options,
        replication,
        &thermo_options,
        Some(DosOptions::default()),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--elastic-moduli`: the Born stability verdict and, when it passes, the
/// Voigt/Reuss/Hill averages, the anisotropy measures and the sound
/// velocities (design §18.2, route derived elastic quantities).
///
/// The moduli are WITHHELD for a mechanically unstable cell rather than
/// printed: the Reuss average would still return a finite number, and it
/// would have no referent.
fn report_elastic_moduli(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    elastic_options: &crate::elastic::ElasticOptions,
) -> crate::Result<()> {
    let report = crate::elastic::moduli::elastic_moduli_report(
        calculator,
        molecule,
        options,
        elastic_options,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--eos`: an isotropic `E(V)` scan fitted to Birch–Murnaghan and Vinet
/// (design §18.2, route the equation of state).
///
/// The spread between the two forms is the error bar on `B₀`, and the report
/// says so — neither fit's own residual is one.
fn report_equation_of_state(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
) -> crate::Result<()> {
    let report = crate::elastic::eos::equation_of_state(
        calculator,
        molecule,
        options,
        &crate::elastic::eos::EosOptions::default(),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}

/// `--quartic-fc N1 N2 N3 --quartic-fc-save PATH`: the periodic fourth-order
/// force constants, the four-phonon transport material (design §18.2 (quasi-harmonic expansion and thermal transport)).
///
/// EXPENSIVE on either route: the default analytic `2n+2` tensor on the BvK
/// supercell (the periodic frozen-kernel Jet), or second differences of the analytic supercell Hessian
/// (`--quartic-fc-route hessian-differences`, the cross gate). The save path
/// is required for the same reason `--cubic-fc` requires one: the tensor is
/// the point, and a run that computes it and then discards it has spent an
/// hour on a summary line.
fn report_quartic_fc(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    route: crate::phonon::quartic::QuarticRoute,
    save: Option<&std::path::Path>,
) -> crate::Result<()> {
    let Some(path) = save else {
        return Err(crate::GxtbError::InvalidInput(
            "--quartic-fc needs --quartic-fc-save PATH: the tensor is the deliverable, and \
             this run costs the analytic 2n+2 tensor on the supercell (or 1 + 2n + 2n(n-1) \
             analytic supercell Hessians on the hessian-differences route)"
                .to_string(),
        ));
    };
    let report = crate::phonon::quartic::periodic_quartic_force_constant_report(
        calculator,
        molecule,
        replication,
        options,
        route,
        &crate::response::quartic_force::AnalyticQuarticOptions::default(),
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    let save = || -> crate::Result<()> {
        let mut writer = BufWriter::new(std::fs::File::create(path)?);
        report.constants.write_text(&mut writer, 1.0e-10)?;
        writer.flush()?;
        Ok(())
    };
    save().map_err(|error| crate::GxtbError::InvalidInput(format!("{}: {error}", path.display())))?;
    println!("quartic force constants written to {}", path.display());
    Ok(())
}

/// `--static-dielectric N1 N2 N3 --static-dielectric-epsilon X`: `ε⁰` from the
/// Γ spectrum and the model Born charges (design §18.2, route static dielectric response and crystal IR).
///
/// `ε∞` is an INPUT. The first-principles tensor is `--dielectric-tensor`;
/// the two are not wired together, because which `ε∞` to screen with is the
/// caller's decision and silently substituting one would change the number
/// without saying so.
fn report_static_dielectric(
    calculator: &crate::GxtbCalculator,
    molecule: &Molecule,
    options: &crate::GeneratedScfOptions,
    replication: [usize; 3],
    epsilon_infinity: Option<f64>,
) -> crate::Result<()> {
    let Some(epsilon_scalar) = epsilon_infinity else {
        return Err(crate::GxtbError::InvalidInput(
            "--static-dielectric needs --static-dielectric-epsilon X: eps_0 = eps_inf + the \
             ionic term, and the electronic part is an input here (--dielectric-tensor \
             computes it from first principles, but nothing feeds it to this flag)"
                .to_string(),
        ));
    };
    // ONE driver for every surface (design §11c; a review found this
    // body and the Python binding's had already diverged — one supported
    // `dfpt` Born charges, the other did not, and both discarded the phonon
    // grid's warnings). The library owns the decisions; this prints.
    let report = crate::phonon::dielectric::static_dielectric_report(
        calculator,
        molecule,
        options,
        replication,
        epsilon_scalar,
        crate::phonon::dielectric::BornSource::Model,
    )?;
    for line in &report.messages {
        println!("{line}");
    }
    Ok(())
}
