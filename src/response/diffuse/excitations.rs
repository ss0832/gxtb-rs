// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Excitations of a closed shell into the parent virtual orbitals and the
//! added functions.
//!
//! The static operator of the diffuse response is `G = 4(A + B)`. Its
//! one-electron part `h` stands in both `A + B` and `A − B`; the interaction
//! of the induced densities stands in `A + B` alone:
//!
//! ```text
//!   A + B = h + K,     A − B = h + 2K_a,     A = h + ½K + K_a.
//! ```
//!
//! `K` is `K^S`, the g-xTB kernel with the Coulomb interaction of the induced
//! moments, or for triplets the spin and exchange kernel of g-xTB, where no
//! moment is induced. `K_a` is the exchange of the antisymmetric transition
//! density between the parent functions
//! ([`TdOptions::include_antisym_exchange`]). The sum over all RPA states
//! gives the static diffuse polarizability.
//!
//! [`ExcitationShifts`] adds terms that are linear in given numbers of each
//! shell. The derivative of an excitation energy with respect to them is an
//! expectation value of the state.

use super::integrals::Shell;
use super::nuclear::{Root, root_gradient};
use super::space::{Amplitude, Space, required_bytes};
use super::{DiffuseOptions, applies, checked_state, derivative_applies, invalid};
use crate::hessian::cpscf::PreparedCpscfKernel;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::response::gradient::ExcitedStateGradient;
use crate::response::kernel::{AntisymmetricExchange, apply_triplet_kernel};
use crate::response::rpa::product_driver;
use crate::response::tda::all_symmetry_tda_roots;
use crate::response::{
    HARTREE_TO_EV, NM_PER_HARTREE, TIME_ODD_EXCHANGE_WARNING, TdMethod, TdOptions, TdSpin,
    TdaEngineOptions,
};
use crate::{GxtbCalculator, Molecule, Result};

/// Sent with every result of this module.
pub const DIFFUSE_EXCITATION_WARNING: &str = "WARNING [excitations] RESULT LIKELY WRONG: the \
    parameters of the diffuse functions were fitted to static polarizabilities and not to \
    excitations, and the energies and strengths have not been compared with reference data";

/// Numbers per shell that change the excitations and not the ground state.
///
/// A level shift `w` of the parent shells acts through the metric, as
/// `W_mn = ½(w_m + w_n) S_mn`. The added functions are almost linearly
/// dependent, and Mulliken populations of such functions have no bound, so
/// their shift is `W = S⊥^½ diag(w) S⊥^½`: the populations of the added shells
/// lie between zero and one, and no level moves by more than the largest
/// `|w|`. For an excitation with the hole density `P_h` and the particle
/// density `P_p` the terms are `tr(P_p W^p) − tr(P_h W^h)`.
/// The interaction terms add `Σ_l η_l q_l q_l'` to the integral between two
/// transition densities with the Mulliken populations `q` of the shells.
///
/// Zero everywhere is the unshifted model. An empty list stands for zeros.
///
/// In TOML the lists are the keys of the document, and a missing one is empty.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExcitationShifts {
    /// Level of the particle by parent shell (Eh).
    pub particle: Vec<f64>,
    /// Level of the hole by parent shell (Eh).
    pub hole: Vec<f64>,
    /// Level of the particle by added shell (Eh).
    pub added: Vec<f64>,
    /// `η` of singlets by parent shell (Eh).
    pub singlet: Vec<f64>,
    /// `η` of triplets by parent shell (Eh).
    pub triplet: Vec<f64>,
}

impl ExcitationShifts {
    fn lists(&self) -> [(&'static str, &[f64], bool); 5] {
        [
            ("particle", &self.particle, false),
            ("hole", &self.hole, false),
            ("added", &self.added, true),
            ("singlet", &self.singlet, false),
            ("triplet", &self.triplet, false),
        ]
    }

    /// # Errors
    /// A list that is neither empty nor one number per shell, or a number
    /// that is not finite.
    fn validate(&self, parent: usize, added: usize) -> Result<()> {
        for (name, values, on_added) in self.lists() {
            let (kind, expected) = if on_added {
                ("added", added)
            } else {
                ("parent", parent)
            };
            if !values.is_empty() && values.len() != expected {
                return Err(invalid(format!(
                    "the excitation shifts '{name}' have {} numbers for {expected} {kind} shells",
                    values.len()
                )));
            }
            if let Some(value) = values.iter().find(|value| !value.is_finite()) {
                return Err(invalid(format!(
                    "the excitation shifts '{name}' contain {value}"
                )));
            }
        }
        Ok(())
    }
}

/// The atom and angular momentum of a shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct DiffuseShellLabel {
    pub atom: usize,
    pub angular_momentum: usize,
}

/// Where the electron of a transition goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffuseOrbital {
    /// Virtual orbital of the ground state (global index, LUMO = number of
    /// occupied orbitals).
    Parent(usize),
    /// Orbital of the added space, numbered by its one-electron energy.
    Added(usize),
}

/// One single-orbital contribution to an excited state.
#[derive(Clone, Copy, Debug)]
pub struct DiffuseTransition {
    /// Occupied orbital (0-based).
    pub from: usize,
    /// The orbital that receives the electron.
    pub to: DiffuseOrbital,
    /// Amplitude `X` (TDA) or `X + Y` (RPA).
    pub amplitude: f64,
}

/// One excited state.
#[derive(Clone, Debug)]
pub struct DiffuseExcitedState {
    /// Vertical excitation energy (Eh).
    pub omega: f64,
    /// Length-gauge transition dipole (a.u.), zero for triplets.
    pub transition_dipole: [f64; 3],
    /// Length-gauge oscillator strength.
    pub oscillator_strength: f64,
    /// Fraction of the excitation in the added functions, `⟨X+Y|X−Y⟩` over
    /// them.
    pub added_fraction: f64,
    /// Contributions of at least 0.1 in magnitude, largest first, six at most.
    pub dominant: Vec<DiffuseTransition>,
    /// Derivatives of `omega` with respect to the [`ExcitationShifts`], every
    /// list filled. The lists of the other spin are zero.
    pub shift_derivatives: ExcitationShifts,
}

impl DiffuseExcitedState {
    /// Excitation energy in eV.
    pub fn omega_ev(&self) -> f64 {
        self.omega * HARTREE_TO_EV
    }

    /// Wavelength in nm.
    pub fn wavelength_nm(&self) -> f64 {
        NM_PER_HARTREE / self.omega
    }
}

/// Excited states with diffuse functions.
#[derive(Clone, Debug)]
pub struct DiffuseExcitations {
    pub method: TdMethod,
    pub spin: TdSpin,
    /// Lowest first.
    pub states: Vec<DiffuseExcitedState>,
    /// Number of occupied and of parent virtual orbitals.
    pub n_occupied: usize,
    pub n_virtual: usize,
    /// The shells in the order of the [`ExcitationShifts`] lists.
    pub parent_shells: Vec<DiffuseShellLabel>,
    pub added_shells: Vec<DiffuseShellLabel>,
    /// Added functions, and combinations of them that were dropped.
    pub added_functions: usize,
    pub dropped_functions: usize,
    pub iterations: usize,
    pub max_residual: f64,
}

/// Excitation energies and strengths of `molecule` with diffuse functions.
///
/// The ground state is that of `scf_options`: g-xTB, or NN-xTB with the
/// weights of a given model.
///
/// # Errors
/// As [`super::diffuse_polarizability`], shifts that do not fit the shells, no
/// requested state, or an excitation that is not positive.
pub fn diffuse_excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &DiffuseOptions,
    td: &TdOptions,
    shifts: Option<&ExcitationShifts>,
) -> Result<DiffuseExcitations> {
    applies(molecule, scf_options, &options.parameters)?;
    let mut state = calculator.generate_scf_state(molecule, scf_options.clone())?;
    diffuse_excitations_from_state(&mut state, options, td, shifts)
}

/// [`diffuse_excitations`] on a converged state.
///
/// # Errors
/// As [`diffuse_excitations`].
pub fn diffuse_excitations_from_state(
    state: &mut GeneratedScfState,
    options: &DiffuseOptions,
    td: &TdOptions,
    shifts: Option<&ExcitationShifts>,
) -> Result<DiffuseExcitations> {
    let scf = checked_state(state, options)?;
    announce(td, &scf)?;
    let space = Space::new(state, options, false)?;
    let (result, _, _) = solve(state, &scf, &space, options, td, shifts, false)?;
    Ok(result)
}

/// The warnings of every calculation of this module.
fn announce(td: &TdOptions, scf: &GeneratedScfOptions) -> Result<()> {
    if td.n_states == 0 {
        return Err(invalid("the diffuse excitations need at least one state"));
    }
    crate::diagnostics::warning_sink::emit(DIFFUSE_EXCITATION_WARNING);
    if td.include_antisym_exchange {
        crate::diagnostics::warning_sink::emit(TIME_ODD_EXCHANGE_WARNING);
    }
    if scf.nn_shifts.is_some() {
        crate::diagnostics::warning_sink::emit(super::NETWORK_WARNING);
    }
    Ok(())
}

/// Every state closer than this to the differentiated one (Eh) counts as
/// degenerate with it.
const DEGENERATE: f64 = 1.0e-5;

/// The excitations of [`diffuse_excitations`] and the gradient of the state
/// with the index `state_index`, zero for the lowest.
///
/// # Errors
/// As [`diffuse_excitations`]; a ground state of a network model; an index
/// beyond the requested states; and a state that is degenerate with another
/// one, because the energies of such states have no derivative.
pub fn diffuse_excited_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &DiffuseOptions,
    td: &TdOptions,
    state_index: usize,
) -> Result<(DiffuseExcitations, ExcitedStateGradient)> {
    derivative_applies(molecule, scf_options, &options.parameters)?;
    if state_index >= td.n_states {
        return Err(invalid(format!(
            "the gradient of state {} needs as many states, and {} were requested",
            state_index + 1,
            td.n_states
        )));
    }
    let mut scf_options = scf_options.clone();
    scf_options.include_derivative_buffers = true;
    let mut state = calculator.generate_scf_state(molecule, scf_options)?;
    let scf = checked_state(&state, options)?;
    announce(td, &scf)?;
    let ground = calculator.calculate(molecule, &state.electronic_state)?;
    let space = Space::new(&state, options, true)?;
    // The state above the selected one shows whether that one is degenerate.
    let dimension =
        (space.virtual_energies.len() + space.added_energies.len()) * space.occupied_energies.len();
    let mut wider = td.clone();
    wider.n_states = td.n_states.max(state_index + 2).min(dimension.max(1));
    let (mut result, mut roots, exchange) =
        solve(&mut state, &scf, &space, options, &wider, None, true)?;
    if state_index >= roots.len() {
        return Err(invalid(format!(
            "state {} is not among the {} states that exist",
            state_index + 1,
            roots.len()
        )));
    }
    let omega = roots[state_index].omega;
    for (other, root) in roots.iter().enumerate() {
        if other != state_index && (root.omega - omega).abs() < DEGENERATE {
            return Err(invalid(format!(
                "states {} and {} are {:.1e} Eh apart: the energies of degenerate states have \
                 no derivative",
                state_index + 1,
                other + 1,
                (root.omega - omega).abs()
            )));
        }
    }
    result.states.truncate(td.n_states);
    let root = roots.swap_remove(state_index);
    let (gradient, z_residual, converged) = root_gradient(
        (calculator, options),
        (&space, &mut state, &scf),
        (td.method, td.spin),
        &root,
        exchange,
    )?;
    let excitation_gradient: Vec<[f64; 3]> = gradient
        .chunks_exact(3)
        .map(|atom| [atom[0], atom[1], atom[2]])
        .collect();
    let total_gradient = ground
        .gradient
        .iter()
        .zip(&excitation_gradient)
        .map(|(g, w)| std::array::from_fn(|axis| g[axis] + w[axis]))
        .collect();
    let ground_energy = ground.energy.free_energy();
    let gradient = ExcitedStateGradient {
        excitation_gradient,
        total_gradient,
        z_residual,
        converged,
        ground_energy,
        excitation_energy: omega,
        total_energy: ground_energy + omega,
        warnings: Vec::new(),
    };
    Ok((result, gradient))
}

type Solved = (DiffuseExcitations, Vec<Root>, Option<AntisymmetricExchange>);

/// The states, their amplitudes and the exchange of antisymmetric densities.
fn solve(
    state: &mut GeneratedScfState,
    scf: &GeneratedScfOptions,
    space: &Space,
    options: &DiffuseOptions,
    td: &TdOptions,
    shifts: Option<&ExcitationShifts>,
    nuclear: bool,
) -> Result<Solved> {
    let engine = TdaEngineOptions::from_options(td);
    admit(space, &engine, options, nuclear)?;
    let shell_of = state.scc_potential.ao_shell.clone();
    let parent_shells = state.scc_potential.shells.len();
    let zero = ExcitationShifts::default();
    let shifts = shifts.unwrap_or(&zero);
    shifts.validate(parent_shells, space.added_shells.len())?;
    let exchange = if td.include_antisym_exchange {
        AntisymmetricExchange::new(&state.electronic_state, &state.scc_potential, scf)?
    } else {
        None
    };
    let kernel = PreparedCpscfKernel::new(&state.electronic_state, &mut state.scc_potential, scf)?;
    let added_frame = space.added_frame()?;
    let problem = Problem {
        space,
        electronic: &state.electronic_state,
        kernel: &kernel,
        exchange,
        spin: td.spin,
        shell_of,
        parent_shells,
        terms: ShiftTerms::new(
            space,
            &added_frame,
            &kernel.potential().ao_shell,
            shifts,
            td.spin,
        )?,
        added_frame,
    };
    let (roots, iterations, max_residual) = problem.roots(td.method, &engine)?;
    let result = problem.summary(td.method, &roots, iterations, max_residual)?;
    Ok((result, roots, problem.exchange))
}

/// The vectors of the eigensolver, or its dense matrices, in addition to the
/// matrices of the response.
fn admit(
    space: &Space,
    engine: &TdaEngineOptions,
    options: &DiffuseOptions,
    nuclear: bool,
) -> Result<()> {
    let (n, no) = (space.atom_of.len(), space.occupied_energies.len());
    let dimension = ((space.virtual_energies.len() + space.added_energies.len()) as u128)
        .checked_mul(no as u128);
    let states = engine.n_states as u128;
    let vectors = dimension.map(|dimension| {
        (engine.max_subspace as u128 + states + engine.block_buffer as u128).min(dimension)
    });
    // Three vectors for each member of the subspace, and as many square
    // matrices of its size as the complete diagonalization holds.
    let extra = dimension.zip(vectors).and_then(|(dimension, vectors)| {
        dimension
            .checked_mul(3)?
            .checked_add(vectors.checked_mul(6)?)?
            .checked_mul(vectors)?
            .checked_mul(8)
    });
    let total = required_bytes(n, space.added(), no, nuclear)
        .map(u128::from)
        .zip(extra)
        .and_then(|(matrices, vectors)| matrices.checked_add(vectors))
        .and_then(|bytes| u64::try_from(bytes).ok());
    crate::memory::admit("the diffuse excitations", total, options.memory_limit_bytes)
}

/// The one-electron matrices of the shifts.
struct ShiftTerms {
    /// `VᵀW^pV`, `UᵀW^aU` and `C_oᵀW^hC_o`; `None` when the list is empty.
    particle: Option<Matrix>,
    added: Option<Matrix>,
    hole: Option<Matrix>,
    /// `η` of the requested spin by parent shell, empty without them.
    interaction: Vec<f64>,
}

impl ShiftTerms {
    fn new(
        space: &Space,
        added_frame: &Matrix,
        shell_of: &[usize],
        shifts: &ExcitationShifts,
        spin: TdSpin,
    ) -> Result<Self> {
        let metric = &space.parent_matrices[0];
        let level = |values: &[f64], columns: &Matrix| {
            if values.is_empty() {
                return Ok(None);
            }
            let weighted = half_weighted(metric, |row| values[shell_of[row]]);
            columns.transpose().mul(&weighted.mul(columns)?).map(Some)
        };
        let added = if shifts.added.is_empty() {
            None
        } else {
            let mut weighted = added_frame.clone();
            for (row, &shell) in space.added_shell_of().iter().enumerate() {
                for column in 0..weighted.ncols() {
                    weighted[(row, column)] *= shifts.added[shell];
                }
            }
            Some(added_frame.transpose().mul(&weighted)?)
        };
        Ok(Self {
            particle: level(&shifts.particle, &space.virtuals)?,
            hole: level(&shifts.hole, &space.occupied)?,
            added,
            interaction: match spin {
                TdSpin::Singlet => shifts.singlet.clone(),
                TdSpin::Triplet => shifts.triplet.clone(),
            },
        })
    }
}

fn labels(shells: &[Shell]) -> Vec<DiffuseShellLabel> {
    shells
        .iter()
        .map(|shell| DiffuseShellLabel {
            atom: shell.atom,
            angular_momentum: (shell.functions().len() - 1) / 2,
        })
        .collect()
}

/// `½(w_i + w_j) M_ij`.
fn half_weighted(matrix: &Matrix, weight: impl Fn(usize) -> f64) -> Matrix {
    let mut out = matrix.clone();
    for row in 0..out.nrows() {
        for column in 0..out.ncols() {
            out[(row, column)] *= 0.5 * (weight(row) + weight(column));
        }
    }
    out
}

struct Problem<'a> {
    space: &'a Space,
    electronic: &'a crate::calculator::ElectronicState,
    kernel: &'a PreparedCpscfKernel<'a>,
    exchange: Option<AntisymmetricExchange>,
    spin: TdSpin,
    /// Shell of each parent function.
    shell_of: Vec<usize>,
    parent_shells: usize,
    /// `S⊥^½ U`.
    added_frame: Matrix,
    terms: ShiftTerms,
}

impl Problem<'_> {
    fn occupied(&self) -> usize {
        self.space.occupied_energies.len()
    }

    fn unflatten(&self, flat: &[f64]) -> Amplitude {
        let no = self.occupied();
        let (x, z) = flat.split_at(self.space.virtual_energies.len() * no);
        let block = |values: &[f64]| {
            let mut out = Matrix::zeros(values.len() / no, no);
            out.data_mut().copy_from_slice(values);
            out
        };
        Amplitude {
            x: block(x),
            z: block(z),
        }
    }

    fn flatten(&self, amplitude: &Amplitude) -> Vec<f64> {
        [amplitude.x.data(), amplitude.z.data()].concat()
    }

    fn gaps(&self) -> Vec<f64> {
        let space = self.space;
        space
            .virtual_energies
            .iter()
            .chain(&space.added_energies)
            .flat_map(|particle| {
                space
                    .occupied_energies
                    .iter()
                    .map(move |hole| particle - hole)
            })
            .collect()
    }

    /// `h v`.
    fn one_electron(&self, v: &Amplitude) -> Result<Amplitude> {
        let mut out = self.space.one_electron(v)?.scaled(0.25);
        if let Some(particle) = &self.terms.particle {
            out.x.add_assign(&particle.mul(&v.x)?)?;
        }
        if let Some(added) = &self.terms.added {
            out.z.add_assign(&added.mul(&v.z)?)?;
        }
        if let Some(hole) = &self.terms.hole {
            out.x.add_scaled_assign(&v.x.mul(hole)?, -1.0)?;
            out.z.add_scaled_assign(&v.z.mul(hole)?, -1.0)?;
        }
        Ok(out)
    }

    /// `K v`.
    fn interaction(&self, v: &Amplitude) -> Result<Amplitude> {
        let space = self.space;
        let (psi, y) = space.expand(v)?;
        let (mut upper, lower) = match self.spin {
            TdSpin::Singlet => space.interaction(self.kernel, &psi, &y)?,
            // The induced charges and dipoles of the two spins cancel.
            TdSpin::Triplet => {
                let density = space.density(&psi)?;
                let fock =
                    apply_triplet_kernel(self.electronic, self.kernel.potential(), &density)?
                        .scaled(0.5);
                (
                    fock.mul(&space.occupied)?,
                    Matrix::zeros(space.added(), self.occupied()),
                )
            }
        };
        if !self.terms.interaction.is_empty() {
            let populations = self.transition_populations(&psi)?;
            let potential: Vec<f64> = populations
                .iter()
                .zip(&self.terms.interaction)
                .map(|(q, eta)| 4.0 * eta * q)
                .collect();
            let fock = half_weighted(&space.parent_matrices[0], |row| {
                potential[self.shell_of[row]]
            });
            upper.add_assign(&fock.mul(&space.occupied)?)?;
        }
        Ok(space.project(&upper, &lower)?.scaled(0.25))
    }

    /// Mulliken populations of the parent shells in the symmetric part of
    /// `Ψ C_oᵀ`.
    fn transition_populations(&self, psi: &Matrix) -> Result<Vec<f64>> {
        let density = psi.mul(&self.space.occupied.transpose())?;
        let metric = &self.space.parent_matrices[0];
        let mut out = vec![0.0; self.parent_shells];
        for (row, &shell) in self.shell_of.iter().enumerate() {
            for column in 0..self.shell_of.len() {
                let pair = 0.5 * metric[(row, column)] * density[(row, column)];
                out[shell] += pair;
                out[self.shell_of[column]] += pair;
            }
        }
        Ok(out)
    }

    /// `K_a v`.
    fn antisymmetric(&self, v: &Amplitude) -> Result<Option<Amplitude>> {
        let Some(exchange) = &self.exchange else {
            return Ok(None);
        };
        let space = self.space;
        let density = space.virtuals.mul(&v.x)?.mul(&space.occupied.transpose())?;
        let image = exchange
            .apply(self.kernel.potential(), &density)?
            .mul(&space.occupied)?;
        let mut out = space.project(&image, &Matrix::zeros(space.added(), self.occupied()))?;
        out.z.fill(0.0);
        Ok(Some(out.scaled(0.25)))
    }

    /// `h v + interaction·K v + antisymmetric·K_a v`.
    fn apply(&self, flat: &[f64], interaction: f64, antisymmetric: f64) -> Result<Vec<f64>> {
        let v = self.unflatten(flat);
        let mut out = self.one_electron(&v)?;
        if interaction != 0.0 {
            out.add_scaled(&self.interaction(&v)?, interaction)?;
        }
        if antisymmetric != 0.0
            && let Some(image) = self.antisymmetric(&v)?
        {
            out.add_scaled(&image, antisymmetric)?;
        }
        Ok(self.flatten(&out))
    }

    /// The roots with the steps and the largest residual of the solver.
    fn roots(
        &self,
        method: TdMethod,
        engine: &TdaEngineOptions,
    ) -> Result<(Vec<Root>, usize, f64)> {
        let gaps = self.gaps();
        match method {
            TdMethod::Tda => {
                let solution = all_symmetry_tda_roots(
                    "diffuse TDA",
                    &gaps,
                    |v: &[f64]| self.apply(v, 0.5, 1.0),
                    engine,
                )?;
                let roots = solution
                    .eigenvalues
                    .into_iter()
                    .zip(&solution.eigenvectors)
                    .map(|(omega, x)| Root {
                        omega,
                        sum: self.unflatten(x),
                        difference: self.unflatten(x),
                    })
                    .collect();
                Ok((roots, solution.iterations, solution.max_residual))
            }
            TdMethod::Rpa => {
                let solution = product_driver(
                    &gaps,
                    |v: &[f64]| self.apply(v, 1.0, 0.0),
                    |v: &[f64]| self.apply(v, 0.0, 2.0),
                    engine,
                )?;
                let roots = solution
                    .roots
                    .iter()
                    .map(|root| Root {
                        omega: root.omega,
                        sum: self.unflatten(&root.xpy),
                        difference: self.unflatten(&root.xmy),
                    })
                    .collect();
                Ok((roots, solution.iterations, solution.max_residual))
            }
        }
    }

    fn summary(
        &self,
        method: TdMethod,
        roots: &[Root],
        iterations: usize,
        max_residual: f64,
    ) -> Result<DiffuseExcitations> {
        let states = roots
            .iter()
            .map(|root| self.state(root))
            .collect::<Result<_>>()?;
        Ok(DiffuseExcitations {
            method,
            spin: self.spin,
            states,
            n_occupied: self.occupied(),
            n_virtual: self.space.virtual_energies.len(),
            parent_shells: labels(&self.space.parent),
            added_shells: labels(&self.space.added_shells),
            added_functions: self.space.added(),
            dropped_functions: self.space.dropped(),
            iterations,
            max_residual,
        })
    }

    fn state(&self, root: &Root) -> Result<DiffuseExcitedState> {
        let Root {
            omega,
            sum: plus,
            difference: minus,
        } = root;
        let omega = *omega;
        if !(omega > 0.0) {
            return Err(invalid(format!(
                "a diffuse excitation has the energy {omega:.6e} Eh: the ground state is not the \
                 lowest state of this model"
            )));
        }
        let space = self.space;
        let (no, parent) = (self.occupied(), space.virtual_energies.len());
        let transition_dipole = match self.spin {
            // The field sources are four times the dipole integrals.
            TdSpin::Singlet => std::array::from_fn(|axis| {
                std::f64::consts::SQRT_2 * 0.25 * space.source(axis).dot(plus)
            }),
            TdSpin::Triplet => [0.0; 3],
        };
        let mut dominant: Vec<DiffuseTransition> = self
            .flatten(plus)
            .iter()
            .enumerate()
            .filter(|(_, amplitude)| amplitude.abs() >= 0.1)
            .map(|(index, &amplitude)| {
                let (particle, from) = (index / no, index % no);
                let to = if particle < parent {
                    DiffuseOrbital::Parent(no + particle)
                } else {
                    DiffuseOrbital::Added(particle - parent)
                };
                DiffuseTransition {
                    from,
                    to,
                    amplitude,
                }
            })
            .collect();
        dominant.sort_by(|a, b| b.amplitude.abs().total_cmp(&a.amplitude.abs()));
        dominant.truncate(6);
        let added_fraction = plus
            .z
            .data()
            .iter()
            .zip(minus.z.data())
            .map(|(p, m)| p * m)
            .sum();
        Ok(DiffuseExcitedState {
            omega,
            transition_dipole,
            oscillator_strength: 2.0 / 3.0
                * omega
                * transition_dipole.iter().map(|d| d * d).sum::<f64>(),
            added_fraction,
            dominant,
            shift_derivatives: self.shift_derivatives(plus, minus)?,
        })
    }

    /// The normalised state is stationary, so only the explicit dependence of
    /// `½(pᵀ(A+B)p + mᵀ(A−B)m)` counts, which is `xᵀAx` for TDA.
    fn shift_derivatives(&self, plus: &Amplitude, minus: &Amplitude) -> Result<ExcitationShifts> {
        let space = self.space;
        let mut out = ExcitationShifts {
            particle: vec![0.0; self.parent_shells],
            hole: vec![0.0; self.parent_shells],
            added: vec![0.0; space.added_shells.len()],
            singlet: vec![0.0; self.parent_shells],
            triplet: vec![0.0; self.parent_shells],
        };
        let metric = &space.parent_matrices[0];
        // `Σ_l w_l` of `tr(P W)` for `P = scale·half·halfᵀ`.
        let gather = |target: &mut [f64], half: &Matrix, scale: f64| -> Result<()> {
            let image = metric.mul(half)?;
            for (row, &shell) in self.shell_of.iter().enumerate() {
                for column in 0..half.ncols() {
                    target[shell] += scale * half[(row, column)] * image[(row, column)];
                }
            }
            Ok(())
        };
        let added_shell_of = space.added_shell_of();
        for amplitude in [plus, minus] {
            gather(&mut out.particle, &space.virtuals.mul(&amplitude.x)?, 0.5)?;
            let added = self.added_frame.mul(&amplitude.z)?;
            for (row, &shell) in added_shell_of.iter().enumerate() {
                for column in 0..added.ncols() {
                    out.added[shell] += 0.5 * added[(row, column)].powi(2);
                }
            }
            // The hole density is `C_o vᵀv C_oᵀ`; both blocks add to it.
            for block in [&amplitude.x, &amplitude.z] {
                let half = space.occupied.mul(&block.transpose())?;
                gather(&mut out.hole, &half, -0.5)?;
            }
        }
        // `½ pᵀK p`, with `K = 4 Σ_l η_l q_l q_l`. `A` holds `½K` as well.
        let populations = self.transition_populations(&space.virtuals.mul(&plus.x)?)?;
        let target = match self.spin {
            TdSpin::Singlet => &mut out.singlet,
            TdSpin::Triplet => &mut out.triplet,
        };
        for (value, q) in target.iter_mut().zip(populations) {
            *value = 2.0 * q * q;
        }
        Ok(out)
    }
}
