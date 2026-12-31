// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The dispersion-model swap interface (DFT-D5 readiness).
//!
//! A dispersion model contributes to the g-xTB energy in two places:
//!
//! 1. an SCF (charge-dependent) piece that is re-evaluated every SCF cycle and
//!    fed back into the Fock as a per-atom charge potential
//!    ([`DispersionModel::scf_contribution`]), and
//! 2. a geometry-only (neutral-charge) post-SCF piece
//!    ([`DispersionModel::post_scf`]).
//!
//! A future model (DFT-D5) implements the traits below, defines its own
//! parameter/reference bundle, and adds a [`DispersionSpec`] variant;
//! everything downstream matches on the enum. `DispersionSpec` is a concrete
//! enum — NOT `dyn DispersionModel` — because it is carried inside
//! `Clone`/`Debug`/`PartialEq` state containers (`ElectronicState`,
//! `GeneratedScfOptions`, `GeneratedSccPotential`) whose fields are compared
//! in tests; trait-object erasure would break those derives.
//!
//! Sites that need model internals beyond the trait surface (reference-table
//! internals in the Hessian/CPSCF/response modules) match the enum and access
//! the [`D4SRevBundle`] directly — acceptable for v0.4.0; each such match arm
//! documents exactly what a D5 must add.

use crate::coordination::CoordinationResult;
use crate::error::{GxtbError, Result};
use crate::formula::d4srev::{
    D4ElementReferenceTable, D4ModelUpdateOptions, D4SRevParameters, D4ThreeBodyTriple,
    D4TwoBodyPair, d4_update_model_from_references, d4_xtb_atm_energy_gradient,
    d4_xtb_atm_energy_gradient_images, d4_xtb_atm_stress_images, d4srev_pairwise_c6_matrices,
    d4srev_pairwise_scf_energy_potential, d4srev_pairwise_stress_images,
    pair_images::{D4PairImageSums, atom_tables},
};
use crate::molecule::Molecule;
use crate::periodic::LatticeImage;
use crate::profiler;

/// Periodic 2-body D4 real-space cutoff (bohr) for the SCF pairwise piece.
/// The 2-body dispersion is 1/r⁶(+1/r⁸) but the shell sum still carries a
/// ~2e-7 tail between 40 and 60 bohr for a molecular crystal, so every pair up
/// to 60 is kept as it is and those beyond fade out (`d4srev::fade`).
pub(crate) const D4_SCF_PAIR_CUTOFF: f64 = crate::formula::d4srev::fade::PAIR_FADE.end;

/// The image sums of the SCF two-body energy of one geometry; a molecule has
/// the home image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScfPairImages {
    lattice: Option<crate::periodic::Lattice>,
    sums: D4PairImageSums,
}

/// Periodic 3-body (ATM) real-space triple cutoff (bohr): edges up to 25, the
/// tblite `realspace_cutoff(disp3 = 25)` value, are kept as they are and those
/// beyond fade out (`d4srev::fade`). Shared by the periodic ATM ENERGY
/// path and its frozen-density Hessian so the two differentiate the SAME
/// triple set (the single-convention ownership work single-source discipline); `DIAG_D4_TRIPLE_CUTOFF_PBC`
/// overrides both.
pub(crate) const D4_ATM_TRIPLE_CUTOFF: f64 = crate::formula::d4srev::fade::TRIPLE_FADE.end;

/// The charge-dependent SCF contribution of a dispersion model, as consumed by
/// the SCF Fock build (energy + per-atom charge potential) and by the post-SCF
/// assembly (which additionally chains `gradient` and `cn_adjoint`).
#[derive(Clone, Debug, PartialEq)]
pub struct DispersionScfContribution {
    pub energy: f64,
    /// Per-atom `∂E/∂q_A`, broadcast to shells and mapped into the Fock.
    pub charge_potential: Vec<f64>,
    /// Per-atom `∂E/∂CN_A` at frozen charges; the assembly chains it through
    /// the model's CN derivatives.
    pub cn_adjoint: Vec<f64>,
    /// Direct nuclear gradient at frozen charges and frozen CN.
    pub gradient: Vec<[f64; 3]>,
}

/// A geometry-only dispersion energy + nuclear gradient (the post-SCF piece).
#[derive(Clone, Debug, PartialEq)]
pub struct DispersionEnergyGradient {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
}

/// The dispersion-model swap interface. A future DFT-D5 implements this (plus
/// the companion derivative traits below as needed) and adds a
/// [`DispersionSpec`] variant.
pub trait DispersionModel {
    /// Charge-dependent SCF contribution (fed back into the Fock as a charge
    /// potential every cycle). CONTRACT: any dependence of the post-SCF energy
    /// on SCF-derived quantities (converged charges) must be declared here as
    /// Fock feedback — the NN-xTB training adjoint's Hellmann–Feynman
    /// assumption relies on it (plan R2/the exact Maxwell form).
    ///
    /// `coordination_numbers` are the model's SCF coordination numbers
    /// (for D4-S-rev: the plain erf CN, steepness 7.5 / cutoff 40 bohr,
    /// cached in [`D4SRevBundle::scf_coordination_cache`]).
    fn scf_contribution(
        &self,
        molecule: &Molecule,
        atomic_charges: &[f64],
        coordination_numbers: &[f64],
    ) -> Result<DispersionScfContribution>;

    /// Geometry-only (neutral-charge) dispersion energy + gradient — for
    /// D4-S-rev the neutral ATM three-body term. `dispersion_coordination` is
    /// the coordination count the post-SCF dispersion model consumes (values +
    /// per-atom Cartesian derivatives for the internal CN chain).
    fn post_scf(
        &self,
        molecule: &Molecule,
        dispersion_coordination: &CoordinationResult,
    ) -> Result<DispersionEnergyGradient>;
}

/// Strain-virial hooks used by the periodic analytic stress
/// (`calculator::periodic_stress`). The caller supplies the image lists and
/// the CN strain derivatives (they are CN-foundation machinery, not model
/// state); the model supplies its parameters/reference data internally.
pub trait DispersionGradients {
    /// Direct virial + CN chain of the charge-dependent SCF-pairwise 2-body
    /// term at frozen charges (the charge-response leg is variational and is
    /// assembled separately from [`DispersionModel::scf_contribution`]).
    #[allow(clippy::too_many_arguments)]
    fn scf_pairwise_stress_images(
        &self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        images: &[LatticeImage],
        cutoff: f64,
        cn_strain_derivatives: &[[[f64; 3]; 3]],
    ) -> Result<[[f64; 3]; 3]>;

    /// Direct virial + CN chain of the neutral three-body (ATM) term.
    fn atm_stress_images(
        &self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        coordination_numbers: &[f64],
        cn_strain_derivatives: &[[[f64; 3]; 3]],
        images: &[LatticeImage],
        triple_cutoff: f64,
    ) -> Result<[[f64; 3]; 3]>;
}

/// Second-derivative hooks for the molecular Hessian (frozen-density blocks).
/// Implemented for [`D4SRevBundle`] in `hessian::frozen_total` next to the D4
/// assemblers it delegates to. The CPSCF charge-kernel JVP
/// (`hessian::cpscf_kernel_misc::d4_scf_charge_kernel_analytic`) and the
/// Fock-geometry channel (`hessian::fock_geometry`) additionally consume
/// reference-table internals (per-reference weight second derivatives) that do
/// not generalize; those sites match [`DispersionSpec::D4SRev`] directly and a
/// D5 must add its own arms there.
pub trait DispersionSecondDerivatives {
    /// Frozen-density Hessian of the charge-dependent pairwise 2-body term
    /// (position, charge, and CN chains). `dq_dr`/`d2q_dr` are the atomic
    /// Mulliken charge first/second derivatives; `dcn_dr`/`d2cn_dr` the
    /// model-CN first/second derivatives (for D4-S-rev: the plain erf 7.5/40
    /// count).
    ///
    /// ★ `molecule` carries the CELL: an implementation MUST image-sum when
    /// `molecule.cell()` is `Some`, or return a typed error. The parameter
    /// exists precisely so a future dispersion model cannot silently hand back
    /// a home-cell Hessian for a periodic system — the failure mode this
    /// signature is designed to make impossible (the plan's "no silent
    /// un-periodized term" invariant). `positions` stays for callers that
    /// already flattened them; it must agree with `molecule`.
    #[allow(clippy::too_many_arguments)]
    fn two_body_frozen_density_hessian(
        &self,
        molecule: &Molecule,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        dq_dr: &[Vec<f64>],
        d2q_dr: &[crate::matrix::Matrix],
        dcn_dr: &[Vec<f64>],
        d2cn_dr: &[crate::matrix::Matrix],
        pair_cutoff: f64,
    ) -> Result<crate::matrix::Matrix>;

    /// Frozen-density molecular Hessian of the neutral three-body (ATM) term
    /// (per-triple geometry Hessian + C9(CN) chain; no charge response).
    fn atm_frozen_density_hessian(
        &self,
        molecule: &Molecule,
        parameter_store: &crate::parameters::ParameterStore,
        step: f64,
    ) -> Result<crate::matrix::Matrix>;
}

/// Third-derivative hook for the cubic response (`response::third_derivative`):
/// the second charge response `d²v[dq,dq]` of the SCF contribution.
/// Implemented for [`D4SRevBundle`] in `response::third_derivative`.
pub trait DispersionThirdDerivatives {
    /// Per-atom `d²v[dq,dq]` of [`DispersionModel::scf_contribution`]'s charge
    /// potential, contracted twice with the atomic charge perturbation
    /// `dq_atom` at the base charges `base_charges` (molecular geometry).
    fn scf_charge_second_response(
        &self,
        molecule: &Molecule,
        parameter_store: &crate::parameters::ParameterStore,
        base_charges: &[f64],
        dq_atom: &[f64],
    ) -> Result<Vec<f64>>;
}

/// The concrete dispersion-model carrier threaded through `ElectronicState`,
/// `GeneratedScfOptions`, and `GeneratedSccPotential`. v0.4.0 ships only the
/// D4-S-rev variant; DFT-D5 adds a variant here.
#[derive(Clone, Debug, PartialEq)]
pub enum DispersionSpec {
    D4SRev(D4SRevBundle),
}

impl DispersionSpec {
    /// The D4-S-rev bundle, when this spec carries one. Downstream code that
    /// needs D4-specific internals goes through this (or an explicit `match`);
    /// a D5 variant returns `None` here and those sites grow their own arm.
    pub fn as_d4srev(&self) -> Option<&D4SRevBundle> {
        match self {
            DispersionSpec::D4SRev(bundle) => Some(bundle),
        }
    }

    /// Mutable access to the D4-S-rev bundle (SCF-side cache filling).
    pub fn as_d4srev_mut(&mut self) -> Option<&mut D4SRevBundle> {
        match self {
            DispersionSpec::D4SRev(bundle) => Some(bundle),
        }
    }
}

/// Everything the D4-S-rev dispersion model carries through a calculation:
/// damping/scaling parameters, reference data, and per-state cached model
/// quantities. Consolidates the formerly scattered `d4_*` `Option` fields so
/// the ~40 threading sites pass ONE bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct D4SRevBundle {
    /// The d4srev damping/scaling parameters (`s6/s8/s9/a1..a4/kcn/...`).
    /// Presence of the bundle == presence of the parameters (the old
    /// `d4_parameters: Option<_>` gate).
    pub parameters: D4SRevParameters,
    /// The `"freq"` parameter array: the imaginary-frequency grid for the
    /// Casimir–Polder integration of the reference polarizabilities.
    pub frequencies: Option<Vec<f64>>,
    /// Per-element D4 reference tables (refq = `gxtbq`) driving the SCF
    /// (charge-dependent) pairwise piece. The SCF piece weights these
    /// references with the plain erf CN using the mctc ncoord defaults
    /// (steepness 7.5, cutoff 40 bohr) — NOT the d4srev post-dispersion CN
    /// (kcn 16, cutoff 7.5): reference silane CN(Si)=3.8663/CN(H)=0.9666 is
    /// reproduced only by 7.5/40.
    pub reference_tables: Option<Vec<D4ElementReferenceTable>>,
    /// Optional separate reference tables for the post-SCF dispersion model
    /// (alpha-mode/refq analysis hooks); falls back to `reference_tables`.
    /// The post-SCF dispersion model also consumes the plain erf CN
    /// (steepness 7.5, cutoff 40 bohr, uncut) — the d4srev parameters still
    /// carry the historical `kcn 16 / ncoord_cutoff 7.5` CN definition, which
    /// remains available as the `DIAG_D4_POST_CN_MODE=legacy` study mode.
    pub dispersion_reference_tables: Option<Vec<D4ElementReferenceTable>>,
    /// Precomputed two-body pair list (synthetic-model/test path). When empty
    /// or absent, the assembly rebuilds pairs from the reference tables.
    pub two_body_pairs: Option<Vec<D4TwoBodyPair>>,
    /// Precomputed three-body triple list (synthetic-model/test path).
    pub three_body_triples: Option<Vec<D4ThreeBodyTriple>>,
    /// Cartesian derivatives of the model's SCF CN (plain erf 7.5/40),
    /// `dcn[source_atom][moved_atom][axis]`; feeds the SCF-piece CN-adjoint
    /// chain in the assembly.
    pub cn_derivatives: Option<Vec<Vec<[f64; 3]>>>,
    /// Model-update options (cutoffs, ATM damping, reference-weight modes)
    /// for `d4_update_model_from_references`; `default()` when absent.
    pub model_update_options: Option<D4ModelUpdateOptions>,
    /// Lazily-built cache of the D4 SCF coordination numbers (plain erf CN,
    /// steepness 7.5 / cutoff 40 bohr). Geometry-fixed within one SCC
    /// potential's lifetime, but historically recomputed on EVERY Fock
    /// evaluation; the cached values are bit-identical.
    pub scf_coordination_cache: Option<Vec<f64>>,
}

impl D4SRevBundle {
    /// The image sums of the SCF two-body energy at the geometry of
    /// `molecule`; [`Self::summed_scf_contribution`] takes them for any
    /// charges.
    pub(crate) fn scf_pair_images(&self, molecule: &Molecule) -> Result<ScfPairImages> {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let (images, cutoff) = match molecule.cell() {
            Some(cell) => (
                crate::periodic::lattice_translations_within(
                    cell,
                    D4_SCF_PAIR_CUTOFF,
                    crate::periodic::pair_margin(cell, molecule.atoms()),
                )?,
                D4_SCF_PAIR_CUTOFF,
            ),
            None => {
                // Every pair of the molecule: twice the largest distance from
                // the first atom bounds them all.
                let reach = positions
                    .iter()
                    .map(|r| {
                        let d: [f64; 3] = std::array::from_fn(|x| r[x] - positions[0][x]);
                        crate::molecule::dot(d, d).sqrt()
                    })
                    .fold(0.0, f64::max);
                (crate::periodic::HOME_IMAGE.to_vec(), 1.0 + 2.0 * reach)
            }
        };
        let tables = atom_tables(
            &molecule.atomic_numbers(),
            self.reference_tables_required()?,
        )?;
        Ok(ScfPairImages {
            lattice: molecule.cell().cloned(),
            sums: D4PairImageSums::new(
                &positions,
                &tables,
                self.parameters,
                &images,
                cutoff,
            )?,
        })
    }

    /// [`DispersionModel::scf_contribution`] on image sums that are at hand;
    /// sums of another geometry are replaced.
    pub(crate) fn summed_scf_contribution(
        &self,
        images: &ScfPairImages,
        molecule: &Molecule,
        atomic_charges: &[f64],
        coordination_numbers: &[f64],
    ) -> Result<DispersionScfContribution> {
        let tables = atom_tables(
            &molecule.atomic_numbers(),
            self.reference_tables_required()?,
        )?;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let rebuilt;
        let images = if molecule.cell() == images.lattice.as_ref()
            && images.sums.serves(&positions, &tables, self.parameters)
        {
            images
        } else {
            rebuilt = self.scf_pair_images(molecule)?;
            &rebuilt
        };
        let result = images.sums.energy_potential(
            &tables,
            atomic_charges,
            coordination_numbers,
            self.frequencies_required()?,
        )?;
        Ok(DispersionScfContribution {
            energy: result.energy,
            charge_potential: result.charge_potential,
            cn_adjoint: result.cn_adjoint,
            gradient: result.gradient,
        })
    }

    /// A bundle carrying only the damping/scaling parameters (every other
    /// field absent) — the base for struct-update construction.
    pub fn from_parameters(parameters: D4SRevParameters) -> Self {
        Self {
            parameters,
            frequencies: None,
            reference_tables: None,
            dispersion_reference_tables: None,
            two_body_pairs: None,
            three_body_triples: None,
            cn_derivatives: None,
            model_update_options: None,
            scf_coordination_cache: None,
        }
    }

    fn frequencies_required(&self) -> Result<&Vec<f64>> {
        self.frequencies
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 frequencies".to_string()))
    }

    fn reference_tables_required(&self) -> Result<&Vec<D4ElementReferenceTable>> {
        self.reference_tables
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 reference tables".to_string()))
    }
}

impl DispersionModel for D4SRevBundle {
    fn scf_contribution(
        &self,
        molecule: &Molecule,
        atomic_charges: &[f64],
        coordination_numbers: &[f64],
    ) -> Result<DispersionScfContribution> {
        let frequencies = self.frequencies_required()?;
        let reference_tables = self.reference_tables_required()?;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        // PBC: the Fock must carry the SAME image-summed D4 charge potential
        // as the assembly energy (`D4_SCF_PAIR_CUTOFF`), or the converged
        // density is not a stationary point of the assembled energy and the
        // analytic force inherits an uncancelled first-order density response
        // (caught by the total-force FD gate as a ~1/L⁶ dispersion-tail
        // mismatch).
        let result = match molecule.cell() {
            Some(_) => {
                return self.summed_scf_contribution(
                    &self.scf_pair_images(molecule)?,
                    molecule,
                    atomic_charges,
                    coordination_numbers,
                );
            }
            None => d4srev_pairwise_scf_energy_potential(
                &molecule.atomic_numbers(),
                &positions,
                atomic_charges,
                coordination_numbers,
                frequencies,
                reference_tables,
                self.parameters,
            )?,
        };
        Ok(DispersionScfContribution {
            energy: result.energy,
            charge_potential: result.charge_potential,
            cn_adjoint: result.cn_adjoint,
            gradient: result.gradient,
        })
    }

    fn post_scf(
        &self,
        molecule: &Molecule,
        dispersion_coordination: &CoordinationResult,
    ) -> Result<DispersionEnergyGradient> {
        let frequencies = self.frequencies_required()?;
        let reference_tables = self.reference_tables_required()?;
        let nat = molecule.len();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let neutral_charges = vec![0.0; nat];
        let dispersion_reference_tables = self
            .dispersion_reference_tables
            .as_ref()
            .unwrap_or(reference_tables);
        let neutral_update = {
            let _s = profiler::profile_scope("calculator.d4.model_update");
            d4_update_model_from_references(
                &molecule.atomic_numbers(),
                &positions,
                &neutral_charges,
                &dispersion_coordination.values,
                frequencies,
                dispersion_reference_tables,
                self.model_update_options
                    .clone()
                    .unwrap_or_default()
                    .with_srev_damping(self.parameters)
                    .with_pairwise_reference_charge_scaling(),
            )?
        };
        let result = match molecule.cell() {
            Some(cell) => {
                // Periodic xtb ATM: ordered-vertex 1/6 lattice triple sum with
                // per-atom-triple c9 from the full pairwise C6 matrices
                // (self-pairs included).
                let (c6, dc6_dcn) = {
                    let _s = profiler::profile_scope("calculator.d4.c6_matrices");
                    d4srev_pairwise_c6_matrices(
                        &molecule.atomic_numbers(),
                        &neutral_charges,
                        &dispersion_coordination.values,
                        frequencies,
                        dispersion_reference_tables,
                    )?
                };
                let r4r2: Vec<f64> = neutral_update
                    .atom_models
                    .iter()
                    .map(|model| model.r4r2)
                    .collect();
                let triple_cutoff =
                    crate::diagnostics::parse_or("DIAG_D4_TRIPLE_CUTOFF_PBC", D4_ATM_TRIPLE_CUTOFF);
                let atm_images = crate::periodic::lattice_translations_within(
                    cell,
                    triple_cutoff,
                    crate::periodic::pair_margin(cell, molecule.atoms()),
                )?;
                let _s = profiler::profile_scope("calculator.d4.atm");
                d4_xtb_atm_energy_gradient_images(
                    &positions,
                    &r4r2,
                    &c6,
                    &dc6_dcn,
                    &dispersion_coordination.derivatives,
                    self.parameters,
                    &atm_images,
                    triple_cutoff,
                )?
            }
            None => d4_xtb_atm_energy_gradient(
                &positions,
                &neutral_update,
                &dispersion_coordination.derivatives,
                self.parameters,
            )?,
        };
        Ok(DispersionEnergyGradient {
            energy: result.energy,
            gradient: result.gradient,
        })
    }
}

impl DispersionGradients for D4SRevBundle {
    fn scf_pairwise_stress_images(
        &self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        images: &[LatticeImage],
        cutoff: f64,
        cn_strain_derivatives: &[[[f64; 3]; 3]],
    ) -> Result<[[f64; 3]; 3]> {
        let frequencies = self.frequencies_required()?;
        let reference_tables = self.reference_tables_required()?;
        d4srev_pairwise_stress_images(
            atomic_numbers,
            positions,
            charges,
            coordination_numbers,
            frequencies,
            reference_tables,
            self.parameters,
            images,
            cutoff,
            cn_strain_derivatives,
        )
    }

    fn atm_stress_images(
        &self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        coordination_numbers: &[f64],
        cn_strain_derivatives: &[[[f64; 3]; 3]],
        images: &[LatticeImage],
        triple_cutoff: f64,
    ) -> Result<[[f64; 3]; 3]> {
        let frequencies = self.frequencies_required()?;
        let reference_tables = self.reference_tables_required()?;
        // NEUTRAL charges; reconstruct the C6 matrices + r4r2 radii exactly as
        // the energy path.
        let nat = atomic_numbers.len();
        let neutral = vec![0.0; nat];
        let disp_reference_tables = self
            .dispersion_reference_tables
            .as_ref()
            .unwrap_or(reference_tables);
        let (c6, dc6_dcn) = d4srev_pairwise_c6_matrices(
            atomic_numbers,
            &neutral,
            coordination_numbers,
            frequencies,
            disp_reference_tables,
        )?;
        let neutral_update = d4_update_model_from_references(
            atomic_numbers,
            positions,
            &neutral,
            coordination_numbers,
            frequencies,
            disp_reference_tables,
            self.model_update_options
                .clone()
                .unwrap_or_default()
                .with_srev_damping(self.parameters)
                .with_pairwise_reference_charge_scaling(),
        )?;
        let r4r2: Vec<f64> = neutral_update
            .atom_models
            .iter()
            .map(|model| model.r4r2)
            .collect();
        d4_xtb_atm_stress_images(
            positions,
            &r4r2,
            &c6,
            &dc6_dcn,
            cn_strain_derivatives,
            self.parameters,
            images,
            triple_cutoff,
        )
    }
}
