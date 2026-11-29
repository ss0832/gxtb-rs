// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the finite-q dielectric response: the longitudinal dielectric function `ε(q)` of a periodic
//! cell at a FINITE, commensurate `q` — the electric-field response of the design notes
//! §3 the q-phased DFPT kernel on the `(k+q, k)` layout, closing the deferral that
//! `dfpt::field` carried as `dielectric_response_at_q` (theory §25).
//!
//! # The object
//!
//! An external electrostatic potential `φ_ext(r) = e^{iq·r}` (unit amplitude,
//! hartree per unit charge) enters the g-xTB energy through the shell
//! charges, `E' = Σ_s q_s φ(R_{A(s)})`: the perturbation is the q-MODULATED
//! SHELL POTENTIAL `v_s = e^{iq·τ_{A(s)}}` on the primitive shells, and its AO
//! operator is the column-phased map of `CONV-COLPHASE`
//! (`PhasedHomeRow::shell_potential_map`, the same map the q-phased kernel
//! uses for its own induced potential):
//!
//! ```text
//!   δF(T)_{μν} = −½ ( v_{s(μ)} + e^{iq·T} v_{s(ν)} ) S(T)_{μν} .
//! ```
//!
//! The first-order density on the `(k+q, k)` layout is solved with the
//! q-phased kernel of Route B ([`RouteBKernel`]) exactly as a phonon
//! perturbation at the same `q` is; its Mulliken dual population (design §3
//! the phase sign of the dual population) gives the induced shell charges `δq_s = −δpop_s`, the per-atom
//! charges `δQ_A`, and the plane-wave component of the induced charge density
//! per primitive-cell volume,
//!
//! ```text
//!   χ(q) := δρ(q)/φ_ext(q) = (1/V) Σ_{A ∈ cell} δQ_A e^{−iq·τ_A}          (bohr⁻³)
//! ```
//!
//! — the density response of the MODEL to the external plane wave, with the
//! model's own induced potential (the q-phased charge kernel, head included
//! as the supercell Ewald sum carries it) inside the solve. It is
//! NORMALIZATION-GATED against a second solver and a second kernel: at the
//! commensurate `q = b₁/2` the plane wave is real, `cos(q·R)`, and the same
//! response solved on the supercell at Γ with the production CPHF and the
//! production Γ kernel reproduces every induced shell charge to 2e-14.
//!
//! For a bare test charge the inverse dielectric matrix has head
//! (ε⁻¹)₀₀ = 1 + v₀ χ₀₀, with v₀ = 4π/|q|². The macroscopic longitudinal
//! dielectric function is its reciprocal. The full self-consistent response
//! to the external wave includes microscopic charge rearrangements.
//! The effective longitudinal response to the total test-charge potential
//! is χ₀₀/(ε⁻¹)₀₀. It equals the irreducible polarizability in the scalar
//! Coulomb limit. With local fields it differs from the microscopic P₀₀.
//! The damped shell Hamiltonian supplies its own induced potential, also
//! returned projected on the driving wave. Its head can differ from v₀.
//!
//! # Scope
//!
//! Restricted and collinear references on the full BvK grid, including
//! Fermi-smoothed occupations. Collinear references use two coupled
//! supercell responses to the real and imaginary parts of the same
//! commensurate wave. Their thermal response holds each spin population
//! fixed. `q` is
//! commensurate with the torus (Route B; an incommensurate `q` is Route A,
//! incommensurate q, and is refused by the kernel by name), `q` off the Γ lattice
//! (`q = 0` is [`super::field::dielectric_response`]).

use faer::c64;

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::{Molecule, dot};
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::Provenance;
use crate::response::solver::ResponseReport;

use super::ground_state::BlochGroundState;
use super::kernel_q::{CHARGE_MAP_SIGN, RouteBKernel};
use super::perturbation_supercell::PhononPerturbation;
use super::phased::PhasedHomeRow;
use super::solve_q::QResponseSolver;

mod unrestricted;

/// The finite-`q` dielectric response of one primitive cell (module docs).
#[derive(Clone, Debug)]
pub struct DielectricAtQ {
    /// Fractional `q` (primitive reciprocal units).
    pub q_fractional: [f64; 3],
    /// Cartesian `q` (bohr⁻¹).
    pub q_cartesian: [f64; 3],
    /// `|q|`.
    pub q_norm: f64,
    /// The BvK replication the response was solved on.
    pub replication: [usize; 3],
    /// Primitive cell volume (bohr³).
    pub volume: f64,
    /// `χ(q)`: the plane-wave component of the induced charge density per
    /// unit external potential (bohr⁻³), complex in general.
    pub chi: c64,
    /// Macroscopic test-charge dielectric function, 1/(ε⁻¹)₀₀.
    pub epsilon: c64,
    /// Head of the inverse test-charge dielectric matrix, 1 + v₀ χ₀₀.
    pub epsilon_inverse: c64,
    /// Same inverse test-charge head, retained for existing callers.
    pub test_charge_epsilon_inverse: c64,
    /// Longitudinal charge response per total macroscopic test-charge potential.
    pub polarizability_total: c64,
    /// Plane-wave projection of the model's induced shell potential, normalized
    /// by the squared norm of the external shell potential.
    pub model_induced_potential: c64,
    /// The induced q-phased shell potentials `δv_s = [H_q δq]_s` per unit
    /// external potential (hartree).
    pub induced_shell_potentials: Vec<c64>,
    /// The kernel's own plane-wave head per shell (a unit q-modulated charge
    /// on every shell, projected back on the plane wave), against
    /// `coulomb_head = 4π N_s/(V|q|²)`, the bare point-charge head of the same
    /// charges: MEASURED, so the reader knows what the kernel carries at `q`.
    pub kernel_head: c64,
    pub coulomb_head: f64,
    /// The induced Mulliken charges of the primitive shells (charge
    /// convention, `δq = −δpop`) per unit external potential.
    pub induced_shell_charges: Vec<c64>,
    /// The induced charges per primitive atom.
    pub induced_charges: Vec<c64>,
    /// `|Im ε| / |ε|` — a structural zero on a centrosymmetric cell.
    pub imaginary_fraction: f64,
    /// The solve converged (design §2.2).
    pub converged: bool,
    /// Worst relative residual of the solve.
    pub residual: f64,
    /// Operator applications.
    pub iterations: usize,
    /// `WARNING [cpscf]` lines, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`] only when the solve converged.
    pub provenance: Provenance,
}

impl DielectricAtQ {
    /// Refuse to be consumed when the solve did not converge (design §2.2).
    pub fn require_converged(&self) -> Result<()> {
        self.provenance
            .require_analytic("the finite-q dielectric response")
    }
}

fn test_charge_head(chi: c64, coulomb: f64) -> Result<(c64, c64)> {
    let inverse = c64::new(1.0, 0.0) + chi * coulomb;
    let epsilon = c64::new(1.0, 0.0) / inverse;
    if !inverse.re.is_finite()
        || !inverse.im.is_finite()
        || !epsilon.re.is_finite()
        || !epsilon.im.is_finite()
    {
        return Err(GxtbError::InvalidInput(format!(
            "singular or non-finite longitudinal dielectric head: {inverse:?}"
        )));
    }
    Ok((inverse, epsilon))
}

/// `ε(q)` of a converged BvK supercell state at commensurate fractional
/// `q_fractional`. The collinear route solves both spins together and
/// projects the supercell response onto the requested Fourier sector.
///
/// # Errors
/// A molecule (no cell), `q` on the Γ lattice (that is the `d/dk` route), a
/// non-finite `q`, and everything [`RouteBKernel::build`] and
/// [`QResponseSolver`] refuse, including an incommensurate `q` or a reduced
/// `k` grid. Collinear open shells require integer occupations and
/// primitive-cell translational symmetry. An unconverged solve carries
/// `converged = false` and the `Unconverged` provenance.
pub fn dielectric_response_at_q(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    q_fractional: [f64; 3],
    config: &ResponseSolverConfig,
) -> Result<DielectricAtQ> {
    config.validate()?;
    let cells = replication
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .filter(|&cells| cells > 0)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "invalid Born-von Karman replication {replication:?}"
            ))
        })?;
    if q_fractional.iter().any(|component| !component.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-q dielectric response needs a finite fractional q, got {q_fractional:?}"
        )));
    }
    if q_fractional
        .iter()
        .all(|component| (component - component.round()).abs() <= 1.0e-12)
    {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-q dielectric response at q = {q_fractional:?} is the q = 0 limit: use \
             the d/dk route (`dielectric_response`, --dielectric-tensor) there — the plane wave \
             degenerates into a uniform potential, which a periodic cell does not see"
        )));
    }
    let nat_primitive = molecule.len() / cells;
    if nat_primitive * cells != molecule.len() {
        return Err(GxtbError::InvalidInput(format!(
            "the finite-q dielectric response: {} atoms are not a {replication:?} replication",
            molecule.len()
        )));
    }
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the finite-q dielectric response needs periodic input (a cell)".to_string(),
        )
    })?;
    crate::periodic::reduced::require_bulk(cell, "the finite-q dielectric response")?;
    let volume = cell.volume() / cells as f64;
    if !(volume > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the primitive cell volume is not positive".to_string(),
        ));
    }
    if generated.unrestricted_scf.is_some() {
        return unrestricted::dielectric_at_q(
            generated,
            molecule,
            replication,
            options,
            q_fractional,
            config,
        );
    }

    let ground = BlochGroundState::from_supercell_state(generated, molecule, replication)?;
    let kernel = RouteBKernel::build(
        generated,
        molecule,
        replication,
        options,
        &ground,
        q_fractional,
    )?;
    let solver = QResponseSolver::new(&ground, &kernel, q_fractional)?;
    let q_cartesian = kernel.layout().q_cartesian();
    let q_norm = dot(q_cartesian, q_cartesian).sqrt();
    if !(q_norm > 0.0) {
        return Err(GxtbError::InvalidInput(
            "the finite-q dielectric response: |q| vanished after the Cartesian map".to_string(),
        ));
    }

    // The perturbation: the unit plane wave as a q-modulated shell potential
    // on the primitive shells, v_s = e^{iq·τ_{A(s)}}.
    let nshell = kernel.nshell();
    let ao_shell = kernel.ao_shell();
    let shell_atoms = &generated.scc_potential.shell_atoms;
    if shell_atoms.len() < nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "finite-q dielectric response: shell → atom map".to_string(),
            expected: format!("at least {nshell} shells"),
            actual: format!("{}", shell_atoms.len()),
        });
    }
    let atoms = molecule.atoms();
    let mut potential = Vec::with_capacity(nshell);
    for s in 0..nshell {
        let atom = shell_atoms[s];
        if atom >= nat_primitive {
            return Err(GxtbError::InvalidInput(format!(
                "finite-q dielectric response: primitive shell {s} sits on atom {atom}, \
                 outside the {nat_primitive}-atom home cell (the supercell is not cell-major)"
            )));
        }
        let phase = dot(q_cartesian, atoms[atom].position);
        potential.push(c64::new(phase.cos(), phase.sin()));
    }
    let layout = kernel.layout();
    let fock = PhasedHomeRow::shell_potential_map(
        layout,
        kernel.overlap_blocks(),
        ao_shell,
        &potential,
        CHARGE_MAP_SIGN,
    )?;
    let overlap = PhasedHomeRow::zeros(layout);
    let perturbation = PhononPerturbation::from_phased_home_row(
        q_fractional,
        &fock,
        &overlap,
        layout.translations(),
        "plane-wave shell potential e^{iq.r} [finite-q dielectric response]",
    )?;

    // The solve, and the induced charges from its density.
    let response = solver.solve(&perturbation, config)?;
    let b = PhasedHomeRow::from_bloch_stack(layout, &response.density, kernel.kpoints())?;
    let population = b.dual_population(kernel.overlap_blocks(), ao_shell, nshell)?;
    let induced_shell_charges: Vec<c64> = population.iter().map(|p| -*p).collect();
    let mut report = ResponseReport::default();
    report.absorb(&response.solution);
    finish_dielectric_at_q(
        molecule,
        replication,
        q_fractional,
        q_cartesian,
        induced_shell_charges,
        &shell_atoms[..nshell],
        &potential,
        |charges| kernel.charge_potential(charges),
        report,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_dielectric_at_q(
    molecule: &Molecule,
    replication: [usize; 3],
    q_fractional: [f64; 3],
    q_cartesian: [f64; 3],
    induced_shell_charges: Vec<c64>,
    shell_atoms: &[usize],
    potential: &[c64],
    charge_potential: impl Fn(&[c64]) -> Result<Vec<c64>>,
    report: ResponseReport,
) -> Result<DielectricAtQ> {
    let cells: usize = replication.iter().product();
    let nat_primitive = molecule.len() / cells;
    let volume = molecule.cell().expect("periodic input validated").volume() / cells as f64;
    let q_norm = dot(q_cartesian, q_cartesian).sqrt();
    let atoms = molecule.atoms();
    let nshell = shell_atoms.len();
    let mut induced_charges = vec![c64::new(0.0, 0.0); nat_primitive];
    for (s, &charge) in induced_shell_charges.iter().enumerate() {
        induced_charges[shell_atoms[s]] += charge;
    }
    let mut rho = c64::new(0.0, 0.0);
    for (atom, &charge) in induced_charges.iter().enumerate() {
        let phase = -dot(q_cartesian, atoms[atom].position);
        rho += charge * c64::new(phase.cos(), phase.sin());
    }
    let chi = rho / c64::new(volume, 0.0);
    let coulomb = 4.0 * std::f64::consts::PI / (q_norm * q_norm);
    let (epsilon_inverse, epsilon) = test_charge_head(chi, coulomb)?;
    let induced_shell_potentials = charge_potential(&induced_shell_charges)?;
    // The kernel's own plane-wave head: the potential a unit q-modulated
    // charge on EVERY shell produces, projected back on the plane wave, per
    // shell — against the bare point-charge head 4π N_s/(V|q|²) of the same
    // charges. Equal heads mean the kernel carries the macroscopic Coulomb
    // term; a much smaller one means it does not (or is damped there).
    let head_response = charge_potential(potential)?;
    let mut kernel_head = c64::new(0.0, 0.0);
    for (s, &dv) in head_response.iter().enumerate() {
        kernel_head += potential[s].conj() * dv;
    }
    let kernel_head = kernel_head / c64::new(nshell as f64, 0.0);
    let coulomb_head = coulomb * nshell as f64 / volume;
    let model_induced_potential = potential
        .iter()
        .zip(&induced_shell_potentials)
        .map(|(u, du)| u.conj() * du)
        .sum::<c64>()
        / nshell as f64;
    let imaginary_fraction = epsilon.im.abs() / epsilon.norm().max(f64::MIN_POSITIVE);
    let provenance = report.provenance();
    Ok(DielectricAtQ {
        q_fractional,
        q_cartesian,
        q_norm,
        replication,
        volume,
        chi,
        epsilon,
        epsilon_inverse,
        test_charge_epsilon_inverse: epsilon_inverse,
        polarizability_total: chi * epsilon,
        model_induced_potential,
        induced_shell_potentials,
        kernel_head,
        coulomb_head,
        induced_shell_charges,
        induced_charges,
        imaginary_fraction,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings,
        provenance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Ideal rock salt (centrosymmetric: ε(q) real).
    fn nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    fn state(
        primitive: &Molecule,
        replication: [usize; 3],
    ) -> (GeneratedScfState, Molecule, GeneratedScfOptions) {
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        let generated = calculator()
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        (generated, supercell.molecule, options)
    }

    fn tight() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    /// Refusals: q on the Γ lattice, a molecule.
    #[test]
    fn the_gamma_lattice_and_a_molecule_are_refused_by_name() {
        let (mut generated, supercell, options) = state(&nacl(), [2, 1, 1]);
        let error = dielectric_response_at_q(
            &mut generated,
            &supercell,
            [2, 1, 1],
            &options,
            [0.0, 0.0, 0.0],
            &tight(),
        )
        .expect_err("q = 0 is the d/dk route");
        assert!(error.to_string().contains("q = 0 limit"), "{error}");
        let error = dielectric_response_at_q(
            &mut generated,
            &supercell,
            [2, 1, 1],
            &options,
            [1.0, 0.0, 0.0],
            &tight(),
        )
        .expect_err("q = b1 is the Γ lattice");
        assert!(error.to_string().contains("q = 0 limit"), "{error}");
    }

    /// GATE 0 (normalization): at the commensurate `q = b₁/2` the plane wave
    /// is REAL on the `[2,1,1]` supercell, `cos(q·R)`, so the same response
    /// can be solved on the supercell at Γ with the production molecular-style
    /// CPHF and the production Γ kernel (the supercell Ewald, head and all).
    /// The finite-q induced shell charges, unfolded to the supercell as
    /// `Re(δq_s e^{iq·T_L})`, must match the Γ solve's Mulliken charges shell
    /// by shell — two solvers, two kernels (the q-phased fold and the
    /// supercell Γ one), one number.
    #[test]
    fn the_half_zone_response_matches_the_supercell_gamma_solve() {
        use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
        use crate::response::kernel::project_occ_virt;
        use crate::response::solver::{self, Amplitude, Density, ResponseSystem};

        let replication = [2, 1, 1];
        let (mut generated, supercell, options) = state(&nacl(), replication);
        let q = [0.5, 0.0, 0.0];
        let at_q = dielectric_response_at_q(
            &mut generated,
            &supercell,
            replication,
            &options,
            q,
            &tight(),
        )
        .expect("ε(q)");
        at_q.require_converged().expect("converged");

        // The supercell Γ solve of the REAL perturbation cos(q·R) on every
        // supercell shell, through the production restricted CPHF.
        let state_ref = &generated.electronic_state;
        let overlap = state_ref.overlap.clone().expect("overlap");
        let fock = state_ref.fock.clone().expect("Fock");
        let electrons = state_ref.electron_count.expect("electrons");
        let ao_shell_super = generated.scc_potential.ao_shell.clone();
        let shell_atoms_super = generated.scc_potential.shell_atoms.clone();
        let nshell_super = shell_atoms_super.len();
        let qc = at_q.q_cartesian;
        let atoms = supercell.atoms();
        let v_super: Vec<f64> = (0..nshell_super)
            .map(|s| dot(qc, atoms[shell_atoms_super[s]].position).cos())
            .collect();
        let nao = overlap.nrows();
        let mut perturbation = crate::matrix::Matrix::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..nao {
                perturbation[(mu, nu)] = CHARGE_MAP_SIGN
                    * 0.5
                    * (v_super[ao_shell_super[mu]] + v_super[ao_shell_super[nu]])
                    * overlap[(mu, nu)];
            }
        }
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let response_system = ResponseSystem::molecular_restricted(&propagator).expect("system");
        let rhs = project_occ_virt(&propagator, &perturbation)
            .expect("projection")
            .scaled(-1.0);
        let solution = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(cpscf_analytic_kernel_apply(
                    state,
                    potential,
                    &options,
                    dp.single()?,
                )?))
            };
            solver::solve(
                &response_system,
                &mut kernel,
                &Amplitude::from_ov_matrices(&response_system, &[&rhs]).expect("rhs"),
                "cos(q.R) shell potential on the supercell at Gamma",
                &tight(),
            )
            .expect("Γ solve")
        };
        assert!(solution.converged, "the Γ solve did not converge");
        let u = solution
            .amplitudes
            .to_ov_matrices(&response_system)
            .expect("amplitudes")
            .remove(0);
        let dp = propagator.amplitudes_to_ao_density(&u).expect("density");
        // Mulliken shell charges of the response: δq_s = −Σ_{μ∈s} (δP S)_{μμ}.
        let mut gamma_charges = vec![0.0f64; nshell_super];
        for mu in 0..nao {
            let mut acc = 0.0;
            for nu in 0..nao {
                acc += dp[(mu, nu)] * overlap[(nu, mu)];
            }
            gamma_charges[ao_shell_super[mu]] -= acc;
        }

        // The finite-q charges unfolded onto the supercell: Re(δq_s e^{iq·T_L}).
        let nshell = at_q.induced_shell_charges.len();
        let cells: usize = replication.iter().product();
        assert_eq!(nshell * cells, nshell_super);
        let translations = crate::phonon::supercell::build_supercell(&nacl(), replication)
            .expect("supercell")
            .translations;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for cell in 0..cells {
            let phase = dot(qc, translations[cell]);
            let factor = c64::new(phase.cos(), phase.sin());
            for s in 0..nshell {
                let unfolded = (at_q.induced_shell_charges[s] * factor).re;
                let reference = gamma_charges[cell * nshell + s];
                worst = worst.max((unfolded - reference).abs());
                scale = scale.max(reference.abs());
                eprintln!(
                    "[ε(q) Γ gate] cell {cell} shell {s}: finite-q {unfolded:+.10e} vs Γ \
                     {reference:+.10e}"
                );
            }
        }
        eprintln!(
            "[ε(q) Γ gate] worst {worst:.3e} on {scale:.3e} ({:.3e} relative); χ = {:+.6e}",
            worst / scale,
            at_q.chi.re
        );
        assert!(scale > 1.0e-3, "vacuous: {scale:.3e}");
        assert!(
            worst <= 1.0e-8 * scale,
            "the finite-q induced charges do not match the supercell Γ solve: {worst:.3e} on \
             {scale:.3e}"
        );
    }

    #[test]
    fn finite_q_inverse_head_uses_the_reducible_response() {
        let one = c64::new(1.0, 0.0);
        let p = c64::new(-3.0, 0.0);
        let chi = p / (one - p);
        let (inverse, epsilon) = test_charge_head(chi, 1.0).unwrap();
        assert_eq!(chi.re, -0.75);
        assert_eq!(inverse.re, 0.25);
        assert_eq!(epsilon.re, 4.0);
        assert_eq!(chi * epsilon, p);
        let (inverse_vacuum, epsilon_vacuum) = test_charge_head(c64::new(0.0, 0.0), 1.0).unwrap();
        assert_eq!((inverse_vacuum, epsilon_vacuum), (one, one));
        // Two coupled Fourier components. With v = diag(1,2) and
        // P = [[-1,1/2],[1/2,-1]], I-vP = [[2,-1/2],[-1,3]].
        // Its inverse acting on a unit external head has column (6,2)/11.
        let chi00 = (-6.0 + 0.5 * 2.0) / 11.0;
        let (head, macro_eps) = test_charge_head(c64::new(chi00, 0.0), 1.0).unwrap();
        assert!((head.re - 6.0 / 11.0).abs() < 1e-14);
        assert!((macro_eps.re - 11.0 / 6.0).abs() < 1e-14);
    }

    #[test]
    fn projected_charge_reconstructs_the_inverse_head_across_the_rocksalt_ladder() {
        let primitive = nacl();
        let mut rows = Vec::new();
        for replication in [[2usize, 1, 1], [3, 1, 1], [4, 1, 1], [2, 2, 2], [3, 3, 1]] {
            let (mut generated, supercell, options) = state(&primitive, replication);
            let q = [1.0 / replication[0] as f64, 0.0, 0.0];
            let at_q = dielectric_response_at_q(
                &mut generated,
                &supercell,
                replication,
                &options,
                q,
                &tight(),
            )
            .expect("ε(q)");
            at_q.require_converged().expect("converged");
            let at_minus_q = dielectric_response_at_q(
                &mut generated,
                &supercell,
                replication,
                &options,
                [-q[0], 0.0, 0.0],
                &tight(),
            )
            .expect("ε(−q)");
            // The d/dk reference on the same torus. Its Hermiticity screen is
            // a property of THAT route (measured: 7.4e-9 against a 1e-9 bar on
            // NaCl [4,1,1]); where it refuses, the ladder point keeps ε(q) and
            // says so rather than losing the whole ladder.
            let along = match super::super::field::dielectric_response(
                &mut generated,
                &supercell,
                replication,
                &options,
                &tight(),
                None,
            ) {
                Ok(dk) => {
                    // q̂·ε∞·q̂ along the Cartesian direction of b₁.
                    let qc = at_q.q_cartesian;
                    let mut along = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            along += qc[a] * dk.epsilon_infinity[a][b] * qc[b];
                        }
                    }
                    Some(along / (at_q.q_norm * at_q.q_norm))
                }
                Err(error) => {
                    eprintln!("[ε(q) {replication:?}] d/dk reference refused: {error}");
                    None
                }
            };
            let along = along.unwrap_or(f64::NAN);
            let time_reversal = (at_minus_q.epsilon - at_q.epsilon.conj()).norm();
            eprintln!(
                "[ε(q) {replication:?} q = {:.4}] ε(q) = {:+.8e} {:+.3e}i (Im fraction {:.2e}); \
                 ε⁻¹ = {:+.8e}; χ = {:+.6e} {:+.3e}i bohr⁻³; d/dk q̂·ε∞·q̂ = {:.8e}; ε(−q) − ε(q)* \
                 {:.2e}; residual {:.2e}, {} applications",
                q[0],
                at_q.epsilon.re,
                at_q.epsilon.im,
                at_q.imaginary_fraction,
                at_q.epsilon_inverse.re,
                at_q.chi.re,
                at_q.chi.im,
                along,
                time_reversal,
                at_q.residual,
                at_q.iterations
            );
            eprintln!(
                "[ε(q) {replication:?} heads] ε_L = 1/(1 + vχ) = {:+.6e}; test-charge 1 + vχ = \
                 {:+.6e}; d/dk {:.6e}",
                at_q.epsilon.re, at_q.test_charge_epsilon_inverse.re, along
            );
            eprintln!(
                "[ε(q) {replication:?} kernel head] {:+.6e} {:+.3e}i vs Coulomb head {:+.6e} \
                 (ratio {:.4})",
                at_q.kernel_head.re,
                at_q.kernel_head.im,
                at_q.coulomb_head,
                at_q.kernel_head.re / at_q.coulomb_head
            );
            assert!(
                at_q.imaginary_fraction <= 1.0e-8,
                "ε(q) is not real on rock salt"
            );
            assert!(
                time_reversal <= 1.0e-10 * at_q.epsilon.norm(),
                "ε(−q) ≠ conj ε(q)"
            );
            let projected: c64 = primitive
                .atoms()
                .iter()
                .zip(&at_q.induced_charges)
                .map(|(atom, charge)| {
                    let phase = -dot(at_q.q_cartesian, atom.position);
                    charge * c64::new(phase.cos(), phase.sin())
                })
                .sum();
            let inverse = c64::new(1.0, 0.0)
                + projected * (4.0 * std::f64::consts::PI / (at_q.volume * at_q.q_norm.powi(2)));
            assert!((inverse * at_q.epsilon - c64::new(1.0, 0.0)).norm() < 1e-10);
            assert!((inverse - at_q.epsilon_inverse).norm() < 1e-10);
            assert!(at_q.chi.re < 0.0);
            rows.push((q[0], at_q.epsilon.re, along));
        }
        eprintln!("Finite-q test-charge response and independent d/dk tensor: {rows:?}");
    }
}
