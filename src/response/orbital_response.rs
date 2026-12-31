// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Orbital-energy response (design §16.2): the orbital-energy response `∂ε_n/∂R`, the
//! frontier-gap gradient, and the read-outs of the stored occ–virt
//! amplitudes `U^x`.
//!
//! Property-list items 77 (`∂ε_n/∂R`), 69 (its HOMO/LUMO difference), 78 (the
//! amplitudes `U^R` themselves, which the `dP/dR` route builds and discards)
//! and 79 (the directionally projected response with its SVD).
//!
//! # The identity
//!
//! With `C` normalized as `CᵀSC = I`, `ε_n = C_nᵀ F C_n`, and the eigenvector
//! derivative drops out against `(F − ε_n S)C_n = 0`:
//!
//! ```text
//! ∂ε_n/∂R_a = [Cᵀ (F^{(a)} + K[dP/dR_a]) C]_nn − ε_n [Cᵀ S^{(a)} C]_nn
//! ```
//!
//! `F^{(a)}` is the FROZEN Fock derivative (the density held fixed) and
//! `K[dP/dR_a]` the self-consistent kernel acting on the RELAXED density
//! derivative, so the bracket is the TOTAL derivative of the converged Fock.
//! This is the molecular form of the identity design §6 already gates in `k`
//! space (`∂ε_n/∂k_α = C_nᴴ(H_α − ε_n S_α)C_n`,
//! [`crate::dfpt::dk_sternheimer::KDerivative::band_energy_gradient`]); there
//! the Hamiltonian has no density dependence, so there is no kernel term, and
//! that is the only structural difference.
//!
//! # Falsifiability of the kernel leg
//!
//! Everything a structural test can see about this route survives deleting
//! `K[dP/dR]`: the shapes, the degeneracy partition, the frontier identity
//! `∂gap = ∂ε_LUMO − ∂ε_HOMO`, and the amplitudes' SVD are all statements
//! about a consistently restricted problem. Only the VALUE moves. So the
//! kernel term's MO diagonal is projected separately and returned as
//! [`OrbitalEnergyGradients::kernel_gradients`], and
//! [`OrbitalEnergyGradients::frozen_density_gradients`] is the seam a gate
//! uses to show the frozen answer MISSING the relaxed finite difference the
//! full one matches. The audit found that claim asserted in
//! prose with nothing measuring it; the leg is now a number.
//!
//! # Degeneracy
//!
//! `∂ε_n/∂R` is NOT defined orbital by orbital inside a degenerate block: the
//! individual eigenvectors are not differentiable there, only the projector
//! onto the block is. Returning one number per index and letting the caller
//! assume it means something is exactly the failure mode this module refuses
//! to have. So [`OrbitalEnergyGradients`] carries
//! [`OrbitalEnergyGradients::degenerate_blocks`], warns when any block has
//! more than one member, and supplies the quantities that ARE defined there:
//! the block SUM (the trace of the block operator) and the block's own
//! first-order splittings
//! ([`OrbitalEnergyGradients::degenerate_block_derivatives`], the eigenvalues
//! of the perturbation restricted to the block — degenerate first-order
//! perturbation theory). The per-index numbers are still returned, because
//! outside a block they are exact; the report says which indices are inside one.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cphf_geometry_rhs, cpscf_analytic_kernel_apply,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::{PerturbationId, Provenance};
use crate::response::solver::{
    Amplitude, Density, ResponseReport, ResponseSystem, solve as solve_response,
};
use crate::response::solver_config::ResponseSolverConfig;

/// Largest `|ε_m − ε_n|` (Eh) at which two orbitals are treated as one
/// degenerate block.
///
/// The same floor [`crate::dfpt::dk_sternheimer::EIGENVECTOR_GAUGE_FLOOR`]
/// uses, and for the same reason: below it the individual eigenvectors are not
/// differentiable, so a per-index derivative is a statement about a gauge
/// rather than about the spectrum.
pub const ORBITAL_DEGENERACY_TOLERANCE: f64 = 1.0e-6;

/// Items 77 and 78: the orbital-energy gradients `∂ε_n/∂R`, the occ–virt
/// amplitudes `U^R` they were built from, and the degeneracy verdict.
#[derive(Clone, Debug)]
pub struct OrbitalEnergyGradients {
    /// The converged orbital energies (Eh, ascending) the gradients belong to.
    pub orbital_energies: Vec<f64>,
    /// Item 77: `gradients[orbital][3·atom + axis] = ∂ε_orbital/∂R_{atom,axis}`
    /// in Eh/bohr. Exact for every orbital NOT listed in
    /// [`Self::degenerate_blocks`].
    pub gradients: Vec<Vec<f64>>,
    /// The SELF-CONSISTENT LEG of [`Self::gradients`] on its own:
    /// `kernel_gradients[orbital][coordinate] = [Cᵀ K[dP/dR_a] C]_nn` in
    /// Eh/bohr.
    ///
    /// This is the half of the identity a FROZEN-DENSITY implementation omits,
    /// and it is returned rather than merely used because a test cannot
    /// otherwise tell the two implementations apart: every structural gate in
    /// the crate (shapes, degeneracy handling, the frontier identity) is
    /// satisfied without it. `gradients − kernel_gradients` is exactly what
    /// the frozen route would produce — see
    /// [`Self::frozen_density_gradients`], the falsifier seam — so the size of
    /// this array IS the separation between the two, measurable in one solve
    /// instead of two.
    pub kernel_gradients: Vec<Vec<f64>>,
    /// Item 78: the occ–virt response amplitudes `U^{R_a}`, one `norb × norb`
    /// matrix per coordinate `a = 3·atom + axis`, with the block filled at
    /// `U[(virtual, occupied)]` — the solver's native layout, the same one
    /// `--response-save` exports for `U^F`.
    ///
    /// These are `3N · norb²` numbers; the `dP/dR` family the same route
    /// produces is the same size, so this is not a new order of memory, but it
    /// is not free either.
    pub amplitudes: Vec<Matrix>,
    /// Indices of the occupied MOs, ascending.
    pub occupied: Vec<usize>,
    /// Indices of the virtual MOs, ascending.
    pub virtuals: Vec<usize>,
    /// Groups of orbital indices closer than
    /// [`ORBITAL_DEGENERACY_TOLERANCE`]. Singletons are included, so this is a
    /// partition of `0..norb`; [`Self::has_degeneracy`] is the question a
    /// caller usually asks.
    pub degenerate_blocks: Vec<Vec<usize>>,
    /// `degenerate_block_derivatives[block][coordinate]` — the first-order
    /// energy derivatives of block `block` at coordinate `coordinate`, as the
    /// ASCENDING eigenvalues of the perturbation restricted to that block.
    /// For a singleton block this is the same number as [`Self::gradients`].
    pub degenerate_block_derivatives: Vec<Vec<Vec<f64>>>,
    /// `true` when every response solve converged.
    pub converged: bool,
    /// [`Provenance::Analytic`] when it did, [`Provenance::Unconverged`]
    /// otherwise — via [`Provenance::from_convergence`], so `converged =
    /// false` with `Provenance::Analytic` is unrepresentable (design §2.2).
    pub provenance: Provenance,
    /// The `WARNING [cpscf]` lines of the solves plus the degeneracy notice.
    pub warnings: Vec<String>,
}

impl OrbitalEnergyGradients {
    /// Number of MOs.
    pub fn orbital_count(&self) -> usize {
        self.orbital_energies.len()
    }

    /// Number of coordinates `3N`.
    pub fn coordinate_count(&self) -> usize {
        self.gradients.first().map(Vec::len).unwrap_or(0)
    }

    /// `true` when at least one block holds more than one orbital, i.e. at
    /// least one entry of [`Self::gradients`] is gauge-dependent.
    pub fn has_degeneracy(&self) -> bool {
        self.degenerate_blocks.iter().any(|block| block.len() > 1)
    }

    /// FALSIFIER SEAM: `∂ε_n/∂R` with the self-consistent leg REMOVED.
    ///
    /// **These numbers are WRONG on purpose.** They are what an implementation
    /// that froze the density and kept only `F^{(a)}` would return:
    ///
    /// ```text
    /// ∂ε_n/∂R_a |frozen = [Cᵀ F^{(a)} C]_nn − ε_n [Cᵀ S^{(a)} C]_nn
    ///                   = gradients − kernel_gradients
    /// ```
    ///
    /// It exists because the audit found the file's central
    /// claim — that a frozen route "cannot pass" the gate — asserted in PROSE
    /// with nothing measuring it. Removing a leg that nothing measures is a
    /// change no test can see. With this, a gate can show the frozen answer
    /// MISSING the same finite-difference reference the full one matches, by a
    /// factor it prints; the same design as
    /// [`crate::hessian::metallic`]'s occupation-response switch, and for the
    /// same reason: the structural identities survive the omission (they are
    /// statements about a consistent restricted problem), so only the VALUE
    /// can tell the two apart.
    ///
    /// The subtraction is exact rather than a second solve: the kernel leg is
    /// an additive term in the MO-diagonal identity, so the frozen answer is
    /// the difference of two numbers this route already has.
    pub fn frozen_density_gradients(&self) -> Vec<Vec<f64>> {
        self.gradients
            .iter()
            .zip(self.kernel_gradients.iter())
            .map(|(total, kernel)| {
                total
                    .iter()
                    .zip(kernel.iter())
                    .map(|(all, leg)| all - leg)
                    .collect()
            })
            .collect()
    }

    /// The block containing `orbital`, or `None` if the index is out of range.
    pub fn block_of(&self, orbital: usize) -> Option<&[usize]> {
        self.degenerate_blocks
            .iter()
            .find(|block| block.contains(&orbital))
            .map(Vec::as_slice)
    }

    /// `Σ_{n ∈ block} ∂ε_n/∂R_coordinate` — the trace of the block operator,
    /// which IS gauge-independent even inside a degenerate block.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] on an out-of-range index.
    pub fn block_sum(&self, block: &[usize], coordinate: usize) -> Result<f64> {
        let mut total = 0.0;
        for &orbital in block {
            let row = self.gradients.get(orbital).ok_or_else(|| {
                GxtbError::InvalidInput(format!("orbital {orbital} out of range"))
            })?;
            total += *row.get(coordinate).ok_or_else(|| {
                GxtbError::InvalidInput(format!("coordinate {coordinate} out of range"))
            })?;
        }
        Ok(total)
    }

    /// Item 69: the frontier-gap gradient `∂(ε_LUMO − ε_HOMO)/∂R`.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when the state has no occupied or no
    /// virtual orbital.
    pub fn frontier_gap_gradient(&self) -> Result<FrontierGapGradient> {
        let homo = *self.occupied.last().ok_or_else(|| {
            GxtbError::InvalidInput("frontier gap gradient: no occupied orbital".to_string())
        })?;
        let lumo = *self.virtuals.first().ok_or_else(|| {
            GxtbError::InvalidInput("frontier gap gradient: no virtual orbital".to_string())
        })?;
        let homo_gradient = self.gradients[homo].clone();
        let lumo_gradient = self.gradients[lumo].clone();
        let gradient = lumo_gradient
            .iter()
            .zip(homo_gradient.iter())
            .map(|(lumo, homo)| lumo - homo)
            .collect();
        let homo_degenerate = self.block_of(homo).map(<[usize]>::len).unwrap_or(1) > 1;
        let lumo_degenerate = self.block_of(lumo).map(<[usize]>::len).unwrap_or(1) > 1;
        let mut warnings = self.warnings.clone();
        if homo_degenerate || lumo_degenerate {
            warnings.push(format!(
                "the frontier gap gradient is NOT defined: HOMO ({homo}) degenerate = \
                 {homo_degenerate}, LUMO ({lumo}) degenerate = {lumo_degenerate} at \
                 {ORBITAL_DEGENERACY_TOLERANCE:.0e} Eh; the returned numbers belong to one \
                 arbitrary member of the block"
            ));
        }
        Ok(FrontierGapGradient {
            homo,
            lumo,
            gap: self.orbital_energies[lumo] - self.orbital_energies[homo],
            gradient,
            homo_gradient,
            lumo_gradient,
            frontier_degenerate: homo_degenerate || lumo_degenerate,
            converged: self.converged,
            provenance: self.provenance,
            warnings,
        })
    }
}

/// Item 69: the gradient of the HOMO–LUMO gap.
#[derive(Clone, Debug)]
pub struct FrontierGapGradient {
    /// HOMO index.
    pub homo: usize,
    /// LUMO index.
    pub lumo: usize,
    /// `ε_LUMO − ε_HOMO` (Eh).
    pub gap: f64,
    /// `∂(ε_LUMO − ε_HOMO)/∂R_{atom,axis}` at `3·atom + axis` (Eh/bohr).
    pub gradient: Vec<f64>,
    /// `∂ε_HOMO/∂R`.
    pub homo_gradient: Vec<f64>,
    /// `∂ε_LUMO/∂R`.
    pub lumo_gradient: Vec<f64>,
    /// `true` when HOMO or LUMO sits in a degenerate block, in which case the
    /// numbers above are gauge-dependent and a warning says so.
    pub frontier_degenerate: bool,
    /// `true` when every response solve converged.
    pub converged: bool,
    /// See [`OrbitalEnergyGradients::provenance`].
    pub provenance: Provenance,
    /// The solver warnings plus the degeneracy notice.
    pub warnings: Vec<String>,
}

/// Items 77 + 78: solve the geometry CPSCF and return `∂ε_n/∂R` together with
/// the amplitudes `U^R` it was built from.
///
/// Closed shell, zero external field, no NN shifts, molecular — the
/// restrictions of the underlying `dP/dR` route, refused by name rather than
/// silently approximated.
///
/// ```no_run
/// use gxtb_rs::response::orbital_response::orbital_energy_gradients;
/// use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, CoordinateUnit, ParameterStore};
///
/// let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
/// let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)?;
/// let response = orbital_energy_gradients(&calculator, &molecule, &GeneratedScfOptions::default())?;
/// let gap = response.frontier_gap_gradient()?;
/// assert_eq!(gap.gradient.len(), 3 * molecule.len());
/// # Ok::<(), gxtb_rs::GxtbError>(())
/// ```
///
/// # Errors
/// [`GxtbError::InvalidInput`] for an open-shell, finite-field, NN or periodic
/// run, or when the derivative buffers are absent.
pub fn orbital_energy_gradients(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<OrbitalEnergyGradients> {
    orbital_energy_gradients_with_config(
        calculator,
        molecule,
        scf_options,
        &ResponseSolverConfig::default(),
    )
}

/// [`orbital_energy_gradients`] with explicit solver controls — the route the
/// artificial non-convergence gate of design §2.2 takes (`max_iterations = 1`).
pub fn orbital_energy_gradients_with_config(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<OrbitalEnergyGradients> {
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    refuse_unsupported(&generated)?;

    let (
        gradients,
        kernel_gradients,
        amplitudes,
        occupied,
        virtuals,
        energies,
        blocks,
        block_derivatives,
        report,
    ) = solve_orbital_energy_gradients(
        calculator,
        molecule,
        &options,
        &mut generated,
        solver_config,
    )?;

    let mut warnings = report.warnings.clone();
    let degenerate: Vec<&Vec<usize>> = blocks.iter().filter(|block| block.len() > 1).collect();
    if !degenerate.is_empty() {
        warnings.push(format!(
            "orbital-energy gradients: {} degenerate block(s) at {:.0e} Eh ({:?}); the per-index \
             derivative is gauge-dependent inside a block — read the block sum or the block \
             splittings instead",
            degenerate.len(),
            ORBITAL_DEGENERACY_TOLERANCE,
            degenerate
        ));
    }
    Ok(OrbitalEnergyGradients {
        orbital_energies: energies,
        gradients,
        kernel_gradients,
        amplitudes,
        occupied,
        virtuals,
        degenerate_blocks: blocks,
        degenerate_block_derivatives: block_derivatives,
        converged: report.converged,
        provenance: report.provenance(),
        warnings,
    })
}

/// Item 69 as a one-call entry point.
///
/// # Errors
/// As [`orbital_energy_gradients`], plus the frontier refusals of
/// [`OrbitalEnergyGradients::frontier_gap_gradient`].
pub fn frontier_gap_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<FrontierGapGradient> {
    orbital_energy_gradients(calculator, molecule, scf_options)?.frontier_gap_gradient()
}

/// Every configuration this route does not cover is a stage-named
/// [`GxtbError::NotImplemented`] (design §15(h2): a roadmap stage owns each of
/// them, and no alternative route produces `dε/dR`), never a value.
///
/// The `kT > 0` refusal is the one that matters most: after the Fermi-`W`
/// fix the frozen leg of the geometry response is correct at a finite
/// electronic temperature, but the CPSCF leg still synthesizes integer
/// occupations, so a smeared run would return a COLD `dε_n/dR` under
/// `Provenance::Analytic`. That is exactly the silent mixture design §2.2
/// forbids (a review, H8b).
fn refuse_unsupported(generated: &GeneratedScfState) -> Result<()> {
    let state = &generated.electronic_state;
    if generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "dε/dR of a periodic state (the k-resolved geometry response and the \
                      Bloch-space orbital-energy derivative)"
                .to_string(),
            stage: "incommensurate q (design §3, Route A) / the periodic electric-field response (design §6)".to_string(),
        });
    }
    if state.electronic_kt.is_some_and(|kt| kt > 0.0) {
        return Err(GxtbError::NotImplemented {
            feature: "dε/dR at a finite electronic temperature: the occupation response \
                      (de Gironcoli) is missing from the CPSCF leg, so the result would be \
                      the cold derivative under an analytic label"
                .to_string(),
            stage: "metallic DFPT (design §3)".to_string(),
        });
    }
    if state.electric_field.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "dε/dR in a finite external field (the field channel of the frozen \
                      Fock geometry derivative)"
                .to_string(),
            stage: "orbital-energy response (design §16.2)".to_string(),
        });
    }
    if state.nn_shifts.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "dε/dR with NN parameter shifts (the ∂Δp/∂R chain through the orbital \
                      energies)"
                .to_string(),
            stage: "the remaining force-adjoint classes (design §11)".to_string(),
        });
    }
    if state.alpha_density.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "dε/dR of an open-shell state (the UCPHF geometry response per spin)"
                .to_string(),
            stage: "orbital-energy response (design §16.2, open shell)".to_string(),
        });
    }
    Ok(())
}

type OrbitalGradientParts = (
    // gradients
    Vec<Vec<f64>>,
    // kernel_gradients — the self-consistent leg on its own
    Vec<Vec<f64>>,
    Vec<Matrix>,
    Vec<usize>,
    Vec<usize>,
    Vec<f64>,
    Vec<Vec<usize>>,
    Vec<Vec<Vec<f64>>>,
    ResponseReport,
);

/// The CPSCF loop: one solve per coordinate, then the diagonal identity.
///
/// Structurally the loop of
/// [`crate::response::geometry_density::density_geometry_derivatives_for_with_report`],
/// with three additions: the amplitudes are KEPT (item 78), the total Fock
/// derivative `F^{(a)} + K[dP_a]` is projected into the MO basis for the
/// eigenvalue identity (item 77), and the kernel term `K[dP_a]` is projected
/// SEPARATELY so its MO-diagonal — the self-consistent leg of the identity —
/// leaves the routine as a number rather than only inside a sum
/// ([`OrbitalEnergyGradients::kernel_gradients`]).
fn solve_orbital_energy_gradients(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    solver_config: &ResponseSolverConfig,
) -> Result<OrbitalGradientParts> {
    let missing = |what: &str| GxtbError::InvalidInput(format!("de/dR requires {what}"));
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("the converged density"))?
        .clone();
    let fock_geometry = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
        calculator, molecule, options, generated, &density,
    )?;

    let fock = generated
        .electronic_state
        .fock
        .as_ref()
        .ok_or_else(|| missing("the converged Fock"))?;
    let overlap = generated
        .electronic_state
        .overlap
        .as_ref()
        .ok_or_else(|| missing("the overlap"))?;
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives (derivative buffers)"))?;

    // Valence electron count = round(Tr(P S)), the relaxed pipeline's rule.
    let mut trace = 0.0;
    for row in 0..density.nrows() {
        for col in 0..density.ncols() {
            trace += density[(row, col)] * overlap[(col, row)];
        }
    }
    let propagator = OccVirtResponsePropagator::from_converged_restricted(
        fock,
        overlap,
        trace.round() as usize,
    )?;
    let system = ResponseSystem::molecular_restricted(&propagator)?;
    let energies = propagator.orbital_energies.clone();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let norb = energies.len();
    let blocks = degenerate_blocks(&energies, ORBITAL_DEGENERACY_TOLERANCE);

    let state = &generated.electronic_state;
    let mut kernel =
        |dp: &Matrix| cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp);

    let ndof = fock_geometry.len();
    let mut report = ResponseReport::new();
    let mut gradients = vec![vec![0.0; ndof]; norb];
    let mut kernel_gradients = vec![vec![0.0; ndof]; norb];
    let mut amplitudes = Vec::with_capacity(ndof);
    let mut block_derivatives = vec![vec![Vec::new(); ndof]; blocks.len()];

    for (coordinate, fr_column) in fock_geometry.iter().enumerate() {
        let overlap_derivative = &overlap_derivatives[coordinate];
        let rhs = cphf_geometry_rhs(&propagator, &mut kernel, fr_column, overlap_derivative)?
            .scaled(-1.0);
        let solution = {
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                Ok(Density::restricted(kernel(dp.single()?)?))
            };
            solve_response(
                &system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&system, &[&rhs])?,
                &geometry_label(coordinate),
                solver_config,
            )?
        };
        report.absorb(&solution);
        let u = solution.amplitudes.to_ov_matrices(&system)?.remove(0);

        // The FULL derivative of the converged density (the occ-occ metric
        // term included), which is what the Fock's density dependence sees.
        let mut dp = propagator.amplitudes_to_ao_density(&u)?;
        dp.add_assign(&propagator.metric_density_response(overlap_derivative)?)?;

        // dF_total = F^{(a)}|_P + K[dP_a]. The kernel term is kept as its own
        // matrix rather than folded straight in, so its MO diagonal — the
        // self-consistent leg, the half a frozen-density route omits — can be
        // reported. It is one extra `norb³` projection per coordinate against
        // a CPSCF solve, i.e. free.
        let kernel_fock = kernel(&dp)?;
        let mut total_fock = fr_column.clone();
        total_fock.add_assign(&kernel_fock)?;
        let fock_mo = propagator.fock_to_mo(&total_fock)?;
        let kernel_mo = propagator.fock_to_mo(&kernel_fock)?;
        let overlap_mo = propagator.fock_to_mo(overlap_derivative)?;

        for orbital in 0..norb {
            gradients[orbital][coordinate] =
                fock_mo[(orbital, orbital)] - energies[orbital] * overlap_mo[(orbital, orbital)];
            // The overlap term belongs to the FROZEN half of the identity (it
            // carries no density dependence), so the self-consistent leg is
            // the kernel's MO diagonal alone.
            kernel_gradients[orbital][coordinate] = kernel_mo[(orbital, orbital)];
        }
        for (index, block) in blocks.iter().enumerate() {
            block_derivatives[index][coordinate] =
                block_first_order_splittings(block, &energies, &fock_mo, &overlap_mo)?;
        }
        amplitudes.push(u);
    }

    Ok((
        gradients,
        kernel_gradients,
        amplitudes,
        occupied,
        virtuals,
        energies,
        blocks,
        block_derivatives,
        report,
    ))
}

/// The perturbation name a warning carries (`R(atom 0, x)` …) — the same
/// label the `dP/dR` route uses, so the two are searchable together.
fn geometry_label(coordinate: usize) -> String {
    PerturbationId::NuclearDisplacement {
        atom: coordinate / 3,
        axis: coordinate % 3,
        q: [0.0; 3],
    }
    .to_string()
}

/// Partition `0..energies.len()` into blocks of adjacent orbitals closer than
/// `tolerance`. Input must be ascending (the SCF's own order).
pub fn degenerate_blocks(energies: &[f64], tolerance: f64) -> Vec<Vec<usize>> {
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for (index, &energy) in energies.iter().enumerate() {
        let merge = blocks
            .last()
            .and_then(|block| block.last())
            .is_some_and(|&previous| (energy - energies[previous]).abs() <= tolerance);
        if merge {
            if let Some(block) = blocks.last_mut() {
                block.push(index);
            }
        } else {
            blocks.push(vec![index]);
        }
    }
    blocks
}

/// The ascending first-order energy derivatives of one degenerate block: the
/// eigenvalues of `W_mn = [Cᵀ dF C]_mn − ε_block [Cᵀ S^{(a)} C]_mn` restricted
/// to the block (degenerate first-order perturbation theory). For a singleton
/// this is the diagonal element itself.
fn block_first_order_splittings(
    block: &[usize],
    energies: &[f64],
    fock_mo: &Matrix,
    overlap_mo: &Matrix,
) -> Result<Vec<f64>> {
    let size = block.len();
    if size == 1 {
        let n = block[0];
        return Ok(vec![fock_mo[(n, n)] - energies[n] * overlap_mo[(n, n)]]);
    }
    // One common energy for the block: the mean, so no member is privileged.
    let reference = block.iter().map(|&n| energies[n]).sum::<f64>() / size as f64;
    let mut operator = Matrix::zeros(size, size);
    for (row, &m) in block.iter().enumerate() {
        for (col, &n) in block.iter().enumerate() {
            operator[(row, col)] = fock_mo[(m, n)] - reference * overlap_mo[(m, n)];
        }
    }
    let eigen = crate::scf::generalized_symmetric_eigen(&operator, &Matrix::identity(size))?;
    Ok(eigen.values)
}

// ---------------------------------------------------------------------------
// Item 79: the projected response and its SVD
// ---------------------------------------------------------------------------

/// Item 79: the occ–virt response projected onto a direction in perturbation
/// space, with its singular-value decomposition.
#[derive(Clone, Debug)]
pub struct ProjectedResponse {
    /// The (normalized) direction the amplitudes were projected onto.
    pub direction: Vec<f64>,
    /// `U^d = Σ_x d_x U^x` in the solver's `norb × norb` layout, filled at
    /// `U[(virtual, occupied)]`.
    pub amplitudes: Matrix,
    /// The occupied indices the columns of [`Self::right_vectors`] belong to.
    pub occupied: Vec<usize>,
    /// The virtual indices the columns of [`Self::left_vectors`] belong to.
    pub virtuals: Vec<usize>,
    /// Singular values, descending (length `min(n_virt, n_occ)`).
    pub singular_values: Vec<f64>,
    /// Left singular vectors, `n_virt × k`, column `k` paired with
    /// `singular_values[k]`.
    pub left_vectors: Matrix,
    /// Right singular vectors, `n_occ × k`.
    pub right_vectors: Matrix,
    /// `max |U_block − Σ_k σ_k u_k v_kᵀ|` — the reconstruction identity.
    pub reconstruction_residual: f64,
    /// `max |UᵀU − I|` over the left vectors.
    pub left_orthonormality: f64,
    /// `max |VᵀV − I|` over the right vectors.
    pub right_orthonormality: f64,
}

impl ProjectedResponse {
    /// The largest singular value, or `0` when there are none.
    pub fn norm(&self) -> f64 {
        self.singular_values.first().copied().unwrap_or(0.0)
    }
}

/// Item 79: project a family of amplitudes onto `direction` and decompose the
/// result.
///
/// `amplitudes` is one `norb × norb` matrix per perturbation component (the
/// three field axes of `U^F`, or the `3N` coordinates of `U^R`), and
/// `direction` has one weight per component. The direction is normalized, so
/// the singular values are per unit displacement along it; the normalized
/// vector is returned.
///
/// A direct thin SVD supplies orthonormal left and right directions, including
/// directions associated with zero singular values. The result reports the
/// measured reconstruction and orthonormality residuals.
///
/// # Errors
/// [`GxtbError::DimensionMismatch`] when `direction` and `amplitudes` disagree
/// in length; [`GxtbError::InvalidInput`] on an empty family, an empty
/// occupied or virtual set, an occupied or virtual index outside the orbital
/// space the amplitudes carry, or a zero direction.
pub fn project_response_amplitudes(
    amplitudes: &[Matrix],
    direction: &[f64],
    occupied: &[usize],
    virtuals: &[usize],
) -> Result<ProjectedResponse> {
    if amplitudes.is_empty() {
        return Err(GxtbError::InvalidInput(
            "projected response: no amplitudes supplied".to_string(),
        ));
    }
    if amplitudes.len() != direction.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "projected response direction".to_string(),
            expected: format!("{} components", amplitudes.len()),
            actual: format!("{} components", direction.len()),
        });
    }
    if occupied.is_empty() || virtuals.is_empty() {
        return Err(GxtbError::InvalidInput(
            "projected response: the occupied or virtual set is empty".to_string(),
        ));
    }
    let norm = direction.iter().map(|d| d * d).sum::<f64>().sqrt();
    if !(norm > 0.0) {
        return Err(GxtbError::InvalidInput(
            "projected response: the direction has zero norm".to_string(),
        ));
    }
    let unit: Vec<f64> = direction.iter().map(|d| d / norm).collect();

    let norb = amplitudes[0].nrows();
    // `occupied` / `virtuals` index into the `norb × norb` amplitude matrix
    // below. They are caller-supplied, so an out-of-range entry is an INPUT
    // error and must be refused here; without this the indexing panics out of
    // a `pub fn` (a review).
    for (label, set) in [("occupied", occupied), ("virtuals", virtuals)] {
        if let Some(&index) = set.iter().find(|&&index| index >= norb) {
            return Err(GxtbError::InvalidInput(format!(
                "projected response: {label} index {index} is outside the {norb} orbitals the \
                 amplitude matrices carry"
            )));
        }
    }
    let mut projected = Matrix::zeros(norb, norb);
    for (matrix, &weight) in amplitudes.iter().zip(unit.iter()) {
        projected.add_scaled_assign(matrix, weight)?;
    }

    // The dense occ-virt block `A[a][i]`.
    let mut block = Matrix::zeros(virtuals.len(), occupied.len());
    for (row, &a) in virtuals.iter().enumerate() {
        for (col, &i) in occupied.iter().enumerate() {
            block[(row, col)] = projected[(a, i)];
        }
    }

    let (singular_values, left_vectors, right_vectors) = thin_svd(&block)?;
    let mut reconstruction = Matrix::zeros(block.nrows(), block.ncols());
    for (k, &sigma) in singular_values.iter().enumerate() {
        for row in 0..block.nrows() {
            for col in 0..block.ncols() {
                reconstruction[(row, col)] +=
                    sigma * left_vectors[(row, k)] * right_vectors[(col, k)];
            }
        }
    }
    let reconstruction_residual = block.sub(&reconstruction)?.max_abs();

    Ok(ProjectedResponse {
        direction: unit,
        amplitudes: projected,
        occupied: occupied.to_vec(),
        virtuals: virtuals.to_vec(),
        singular_values,
        left_orthonormality: orthonormality_residual(&left_vectors)?,
        right_orthonormality: orthonormality_residual(&right_vectors)?,
        left_vectors,
        right_vectors,
        reconstruction_residual,
    })
}

/// `max |MᵀM − I|`.
fn orthonormality_residual(matrix: &Matrix) -> Result<f64> {
    let gram = matrix.transpose().mul(matrix)?;
    let mut worst = 0.0_f64;
    for row in 0..gram.nrows() {
        for col in 0..gram.ncols() {
            let target = if row == col { 1.0 } else { 0.0 };
            worst = worst.max((gram[(row, col)] - target).abs());
        }
    }
    Ok(worst)
}

/// Direct thin SVD with orthonormal bases on both sides, including both
/// null spaces. Singular values are ordered from largest to smallest.
/// See [Golub and Reinsch (1970)](https://doi.org/10.1007/BF02163027)
/// for the decomposition and its orthogonality conditions. The implementation
/// uses the direct thin SVD supplied by the locked version of faer.
fn thin_svd(matrix: &Matrix) -> Result<(Vec<f64>, Matrix, Matrix)> {
    let (m, n) = (matrix.nrows(), matrix.ncols());
    if m == 0 || n == 0 {
        return Err(GxtbError::InvalidInput(
            "thin SVD: empty matrix".to_string(),
        ));
    }
    let a = faer::MatRef::from_row_major_slice(matrix.data(), m, n);
    let svd = a.thin_svd().map_err(|err| {
        GxtbError::InvalidInput(format!("Projected-response SVD failed: {err:?}"))
    })?;
    let k = m.min(n);
    let convert = |block: faer::MatRef<'_, f64>| {
        let mut out = Matrix::zeros(block.nrows(), k);
        for i in 0..block.nrows() {
            for j in 0..k {
                out[(i, j)] = block[(i, j)];
            }
        }
        out
    };
    Ok((
        (0..k).map(|i| svd.S()[i]).collect(),
        convert(svd.U()),
        convert(svd.V()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thin_svd_reproduces_a_known_decomposition() {
        // A = diag-ish 3x2 with known singular values 3 and 1 after a rotation.
        let a = Matrix::from_vec(3, 2, vec![3.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let (sigma, u, v) = thin_svd(&a).unwrap();
        assert_eq!(sigma.len(), 2);
        assert!((sigma[0] - 3.0).abs() < 1.0e-12, "sigma_0 = {}", sigma[0]);
        assert!((sigma[1] - 1.0).abs() < 1.0e-12, "sigma_1 = {}", sigma[1]);
        assert!(orthonormality_residual(&u).unwrap() < 1.0e-12);
        assert!(orthonormality_residual(&v).unwrap() < 1.0e-12);
        let mut reconstruction = Matrix::zeros(3, 2);
        for (k, &s) in sigma.iter().enumerate() {
            for row in 0..3 {
                for col in 0..2 {
                    reconstruction[(row, col)] += s * u[(row, k)] * v[(col, k)];
                }
            }
        }
        assert!(a.sub(&reconstruction).unwrap().max_abs() < 1.0e-12);
    }

    #[test]
    fn rank_deficient_response_has_orthogonal_left_and_right_null_vectors() {
        let mut amplitudes = Matrix::zeros(5, 5);
        amplitudes[(3, 0)] = 3.0;
        amplitudes[(4, 0)] = 4.0;
        let report =
            project_response_amplitudes(&[amplitudes], &[1.0], &[0, 1], &[2, 3, 4]).unwrap();
        let left_null = 3.0 * report.left_vectors[(1, 1)] + 4.0 * report.left_vectors[(2, 1)];
        println!(
            "rank-one projected response: left orthogonality {:.3e}, right orthogonality {:.3e}, null residual {:.3e}",
            report.left_orthonormality,
            report.right_orthonormality,
            left_null.abs()
        );
        assert!(
            (report.singular_values[0] - 5.0).abs() < 1e-13 && report.singular_values[1] < 1e-13
        );
        assert!(report.reconstruction_residual < 1e-13 && left_null.abs() < 1e-13);
        assert!(report.left_orthonormality < 1e-13 && report.right_orthonormality < 1e-13);
        let a = Matrix::from_vec(3, 2, vec![4.0, 0.0, 3.0, 0.0, 0.0, 0.0]).unwrap();
        for matrix in [&a, &a.transpose()] {
            let (s, u, v) = thin_svd(matrix).unwrap();
            assert!((s[0] - 5.0).abs() < 1e-13 && s[1] < 1e-13);
            assert!(orthonormality_residual(&u).unwrap() < 1e-13);
            assert!(orthonormality_residual(&v).unwrap() < 1e-13);
            let av = matrix.mul(&v).unwrap();
            let atu = matrix.transpose().mul(&u).unwrap();
            for i in 0..av.nrows() {
                assert!(av[(i, 1)].abs() < 1e-13);
            }
            for i in 0..atu.nrows() {
                assert!(atu[(i, 1)].abs() < 1e-13);
            }
        }
    }

    #[test]
    fn the_thin_svd_handles_the_wide_case_and_a_zero_block() {
        // Wide (m < n): the transposed branch.
        let a = Matrix::from_vec(2, 4, vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]).unwrap();
        let (sigma, u, v) = thin_svd(&a).unwrap();
        assert_eq!(sigma.len(), 2);
        assert_eq!((u.nrows(), u.ncols()), (2, 2));
        assert_eq!((v.nrows(), v.ncols()), (4, 2));
        let mut reconstruction = Matrix::zeros(2, 4);
        for (k, &s) in sigma.iter().enumerate() {
            for row in 0..2 {
                for col in 0..4 {
                    reconstruction[(row, col)] += s * u[(row, k)] * v[(col, k)];
                }
            }
        }
        assert!(a.sub(&reconstruction).unwrap().max_abs() < 1.0e-12);
        // Non-vacuity: the singular values are not zero.
        assert!(sigma[0] > 1.0);

        // An all-zero block must not produce NaN.
        let zero = Matrix::zeros(3, 2);
        let (sigma, u, _) = thin_svd(&zero).unwrap();
        assert!(sigma.iter().all(|s| *s == 0.0));
        assert!(u.data().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn degenerate_orbital_slopes_use_the_combined_noncommuting_direction() {
        let w_x = Matrix::from_vec(2, 2, vec![0.03, 0.04, 0.04, -0.02]).unwrap();
        let w_y = Matrix::from_vec(2, 2, vec![0.01, -0.03, -0.03, 0.02]).unwrap();
        let s_x = Matrix::from_vec(2, 2, vec![0.02, 0.01, 0.01, -0.01]).unwrap();
        let s_y = Matrix::from_vec(2, 2, vec![-0.01, 0.005, 0.005, 0.03]).unwrap();
        let combine = |x: &Matrix, y: &Matrix, u: [f64; 2]| {
            let mut c = x.scaled(u[0]);
            c.add_scaled_assign(y, u[1]).unwrap();
            c
        };
        let mut results = Vec::new();
        let mut worst_error = 0.0_f64;
        let mut difference_error = 0.0_f64;
        let identity = Matrix::identity(2);
        for u in [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]] {
            let w = combine(&w_x, &w_y, u);
            let s = combine(&s_x, &s_y, u);
            let mut f = w.clone();
            f.add_scaled_assign(&s, 0.5).unwrap();
            let mean = 0.5 * (w[(0, 0)] + w[(1, 1)]);
            let split = (0.5 * (w[(0, 0)] - w[(1, 1)])).hypot(w[(0, 1)]);
            let expected = [mean - split, mean + split];
            for angle in [0.0_f64, 37.0_f64.to_radians()] {
                let (sin, cos) = angle.sin_cos();
                let rotation = Matrix::from_vec(2, 2, vec![cos, -sin, sin, cos]).unwrap();
                let rotate = |m: &Matrix| rotation.transpose().mul(m).unwrap().mul(&rotation).unwrap();
                let slopes = block_first_order_splittings(&[0, 1], &[0.5, 0.5], &rotate(&f), &rotate(&s))
                    .unwrap();
                for (&a, b) in slopes.iter().zip(expected) {
                    worst_error = worst_error.max((a - b).abs());
                }
                assert!((slopes.iter().sum::<f64>() - 2.0 * mean).abs() < 1.0e-12);
                if angle == 0.0 {
                    results.push(slopes);
                }
            }
            let at = |h| {
                let mut geometry_fock = identity.scaled(0.5);
                let mut geometry_overlap = identity.clone();
                geometry_fock.add_scaled_assign(&f, h).unwrap();
                geometry_overlap.add_scaled_assign(&s, h).unwrap();
                crate::scf::generalized_symmetric_eigen(&geometry_fock, &geometry_overlap)
                    .unwrap().values
            };
            let centered = |h: f64| {
                let up = at(h);
                let down = at(-h);
                [(up[0] - down[1]) / (2.0 * h), (up[1] - down[0]) / (2.0 * h)]
            };
            let coarse = centered(2.0e-3);
            let fine = centered(1.0e-3);
            for axis in 0..2 {
                let richardson = (4.0 * fine[axis] - coarse[axis]) / 3.0;
                difference_error = difference_error.max((richardson - expected[axis]).abs());
            }
        }
        let error_if_sorted_separately = (0.6 * results[0][0] + 0.8 * results[1][0] - results[2][0]).abs();
        assert!(error_if_sorted_separately > 0.01);
        assert!(worst_error < 1.0e-12);
        assert!(difference_error < 1.0e-10);
        println!(
            "combined degenerate slopes {:?}, block error {worst_error:.3e}, generalized-eigenvalue difference {difference_error:.3e}, separate-sort error {error_if_sorted_separately:.3e}",
            results[2]
        );
    }

    #[test]
    fn degenerate_blocks_partition_the_spectrum() {
        let energies = [-1.0, -1.0 + 1.0e-9, -0.5, 0.2, 0.2 + 1.0e-8, 0.9];
        let blocks = degenerate_blocks(&energies, ORBITAL_DEGENERACY_TOLERANCE);
        assert_eq!(blocks, vec![vec![0, 1], vec![2], vec![3, 4], vec![5]]);
        let covered: usize = blocks.iter().map(Vec::len).sum();
        assert_eq!(covered, energies.len(), "the blocks must be a partition");
    }
}
