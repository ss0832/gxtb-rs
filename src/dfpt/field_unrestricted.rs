// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT periodic open-shell response: the PBC electric field on a COLLINEAR OPEN-SHELL
//! reference (design §6 (the periodic electric-field response), the open-shell arm of [`super::field`]).
//!
//! # What was missing, and what this adds
//!
//! `super::field::FieldStack` (crate-private) refused an open shell by name:
//! "the k stack
//! would need per-spin `KPair` blocks and the coupled per-spin kernel". Those
//! are exactly the two pieces here.
//!
//! * **Per-spin `KPair` blocks.** The `α` and `β` channels have DIFFERENT
//!   Fock blocks, so they have different Bloch spectra, different `C(k)`,
//!   different `d/dk` states and therefore different field operators
//!   `Ω^σ_α(k)`. Each channel gets its own [`super::ground_state::BlochGroundState`]
//!   (built by `from_supercell_state_for_spin`), its own
//!   [`super::dk_sternheimer::BlochImages`], its own
//!   [`super::dk_sternheimer::KDerivative`] stack and its own
//!   `super::field::FieldOperators`. The two are stacked into ONE
//!   [`crate::response::solver::ResponseSystem`] with
//!   [`SpinLayout::Unrestricted`], so the solver's Krylov loop couples them.
//!   The band filling is `f_max = 1` per channel; the metric
//!   `⟨X,Y⟩_g = Σ_σ Σ_k w_k Σ_mn g Re(…)` then sums the two channels with
//!   `g = 1` each, which is bitwise the SAME total weight the restricted
//!   route gets from one channel with `g = 2`. That is why the assembly
//!   prefactors below are the restricted ones, unchanged.
//!
//! * **The coupled per-spin kernel.** The kernel bridge is the same shape as
//!   the restricted one — k stack → real space → supercell Γ kernel → back —
//!   but the Γ kernel is
//!   `crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply` (crate-private),
//!   which takes
//!   `(δP_α, δP_β)` and returns `(K_α, K_β)`. The coupling is not optional:
//!   the spin-free channels see `δP_α + δP_β`, the exchange swap is per spin
//!   with a SHARED λ-response block, and the `W_spin` channel sees
//!   `δP_α − δP_β`. Feeding the two channels through the closed-shell kernel
//!   separately would drop every one of those couplings.
//!
//! # The reality relation, per spin
//!
//! `δP_σ(−k) = conj δP_σ(k)` holds channel by channel on a grid closed under
//! `k → −k`, so the real-space fold `b_σ(T) = Σ_k e^{−ik·T} δP_σ(k)` is real
//! in each channel separately. The residue is measured per channel and the
//! worst of the two is reported, exactly as the restricted route reports its
//! one.
//!
//! # What this module does NOT relax
//!
//! Everything else [`super::field`] refuses is still refused here and for the
//! same reasons: a finite electronic temperature (the occupation response
//! `∂f/∂ε` is a second response channel, and at `kT > 0` the two spin
//! channels share ONE chemical potential, so the deferral is open-shell metallic DFPT), a
//! time-reversal-reduced k grid (the field operator is odd under `k → −k`), a
//! solvated kernel under a tin-foil observable, and `q ≠ 0`.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::perturbation::{KCoupling, OperatorParity, Provenance};
use crate::response::solver::{
    self, AmpBlock, Amplitude, BandBlock, Density, KPair, ResponseReport, ResponseSystem,
    SolverPolicy, SpinLayout,
};

use super::dk_sternheimer::{BlochImages, KDerivative, mo_project, position_operator_blocks};
use super::field::{
    BornCharges, BoundaryCondition, DielectricResponse, FieldOperators, REAL_SPACE_ABSOLUTE_FLOOR,
    REAL_SPACE_IMAGINARY_TOLERANCE, RepresentativeShift, TinFoilCertificate, aes_field_channel,
    build_field_operators, field_sign, home_row_blocks, primitive_ao_atoms, primitive_ao_positions,
    retranslate_blocks,
};
use super::ground_state::{BlochGroundState, ReferenceChannel};

/// The two collinear channels, in the order the solver's `pairs[spin]` uses.
pub(super) const CHANNELS: [ReferenceChannel; 2] =
    [ReferenceChannel::Alpha, ReferenceChannel::Beta];

/// One spin channel of the open-shell field stack.
pub(super) struct SpinChannelStack {
    /// Which channel this is.
    pub(super) channel: ReferenceChannel,
    /// The (possibly relabelled) Bloch state of this channel.
    pub(super) working: BlochGroundState,
    /// Minimum-image family of this channel.
    pub(super) images: BlochImages,
    /// Per-k `d/dk` states.
    pub(super) derivatives: Vec<KDerivative>,
    /// Field operators `Ω^σ_α(k)` and the parallel-transport rotations.
    pub(super) operators: FieldOperators,
    /// Occupied bands per k in this channel (`f_max = 1`).
    pub(super) occupied: usize,
}

/// The k stack of a collinear open-shell electric-field response.
///
/// The mirror of `super::field::FieldStack` (crate-private), with two channels
/// and the coupled UCPHF kernel. Built once per observable, so `ε∞`, `Z*` and
/// the polarization cannot disagree about the operator, the gauge or the grid.
pub struct UnrestrictedFieldStack {
    pub(super) boundary: BoundaryCondition,
    pub(super) cells: usize,
    pub(super) nao_primitive: usize,
    pub(super) volume: f64,
    /// `s_F` (the module docs of [`super::field`]).
    pub(super) sign: f64,
    pub(super) torus_factors: [usize; 3],
    pub(super) shifted: bool,
    pub(super) cell_shift: Vec<usize>,
    /// Home-cell AO centres, shifted by the representative change if any.
    pub(super) ao_position: Vec<[f64; 3]>,
    /// Cartesian primitive translations (identical in both channels — the
    /// lattice is spin-free, and sharing the vector is what makes that
    /// structural rather than a coincidence).
    pub(super) cell_translations: Vec<[f64; 3]>,
    pub(super) kpoints_cartesian: Vec<[f64; 3]>,
    pub(super) channels: [SpinChannelStack; 2],
    /// The AES atomic-dipole channel per field axis (spin-free operator), as
    /// cell-major home-row blocks on the working layout — the open-shell `β`
    /// assembly relabels it onto each channel's image family.
    pub(super) aes_blocks: [Vec<Matrix>; 3],
    pub(super) system: ResponseSystem<c64>,
    /// The converged supercell `P_α`, `P_β` — the base densities the UCPHF
    /// exchange swap is expanded around.
    pub(super) base_alpha: Matrix,
    pub(super) base_beta: Matrix,
    /// `w_k`.
    pub(super) weight: f64,
}

impl UnrestrictedFieldStack {
    /// Build the stack from a converged OPEN-SHELL BvK supercell state.
    ///
    /// # Errors
    /// - [`GxtbError::NotImplemented`] at a finite electronic temperature
    ///   (open-shell metallic DFPT).
    /// - [`GxtbError::InvalidInput`] for a closed-shell state (use
    ///   [`super::field::dielectric_response`], or converge with
    ///   `force_unrestricted` to exercise this path), a reduced k grid, a
    ///   non-positive cell volume, or a boundary-condition disagreement.
    pub fn prepare(
        generated: &mut GeneratedScfState,
        molecule: &Molecule,
        replication: [usize; 3],
        options: &GeneratedScfOptions,
        shift: Option<&RepresentativeShift>,
    ) -> Result<Self> {
        let boundary =
            TinFoilCertificate::certify(generated, molecule, options)?.require_consistent()?;
        if generated.electronic_state.alpha_density.is_none() {
            return Err(GxtbError::InvalidInput(
                "the UNRESTRICTED PBC electric-field response needs a converged open-shell \
                 state (alpha_density / beta_density). A closed-shell state goes through \
                 `dfpt::field::dielectric_response`; to run a closed shell through THIS path \
                 (the containment gate) converge it with \
                 `GeneratedScfOptions::force_unrestricted = true`"
                    .to_string(),
            ));
        }
        if options.resolved_electronic_kt() > 0.0 {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the UNRESTRICTED PBC electric-field response at a finite electronic \
                     temperature (kt = {:.6e} Eh): a smeared filling makes the occupation \
                     response ∂f/∂ε a live leg of the perturbation, and the two spin channels \
                     share ONE chemical potential, so the level is not per-channel either",
                    options.resolved_electronic_kt()
                ),
                stage: "open-shell metallic DFPT (design §3: occupation response, de Gironcoli)"
                    .to_string(),
            });
        }
        let cells: usize = replication.iter().product();

        // Per-spin ground states. The overlap, translations, reciprocal rows
        // and k grid are spin-free and come out identical; the Fock blocks,
        // spectra and occupied counts do not.
        let mut grounds = Vec::with_capacity(2);
        for channel in CHANNELS {
            grounds.push(BlochGroundState::from_supercell_state_for_spin(
                generated,
                molecule,
                replication,
                channel,
            )?);
        }
        for (channel, ground) in CHANNELS.iter().zip(grounds.iter()) {
            if ground.kpoints().len() != cells {
                return Err(GxtbError::InvalidInput(format!(
                    "the unrestricted field response needs the FULL BvK k grid ({cells} \
                     points) in the {} channel, got {}: the field operator is odd under \
                     k → −k, so a time-reversal-reduced grid averages it against its own \
                     negative",
                    channel.label(),
                    ground.kpoints().len()
                )));
            }
        }
        let nao_primitive = grounds[0].nao_primitive;
        let volume = molecule
            .cell()
            .ok_or_else(|| GxtbError::InvalidInput("the field response needs a cell".to_string()))?
            .volume()
            / cells as f64;
        if !(volume > 0.0) {
            return Err(GxtbError::InvalidInput(
                "the primitive cell volume is not positive".to_string(),
            ));
        }

        // AO centres and the optional change of representative — spin-free.
        let mut ao_position = primitive_ao_positions(generated, molecule, nao_primitive)?;
        let torus_factors = replication;
        let torus = super::field::Torus {
            factors: torus_factors,
        };
        let cell_shift = match shift {
            None => vec![0usize; nao_primitive],
            Some(shift) => {
                if shift.cell_shift.len() != nao_primitive {
                    return Err(GxtbError::DimensionMismatch {
                        context: "representative shift".to_string(),
                        expected: format!("{nao_primitive} AO cell shifts"),
                        actual: format!("{}", shift.cell_shift.len()),
                    });
                }
                for (ao, &cell) in shift.cell_shift.iter().enumerate() {
                    if cell >= cells {
                        return Err(GxtbError::InvalidInput(format!(
                            "representative shift: AO {ao} asks for BvK cell {cell} of {cells}"
                        )));
                    }
                    let translation = grounds[0].translations()[cell];
                    for axis in 0..3 {
                        ao_position[ao][axis] += translation[axis];
                    }
                }
                shift.cell_shift.clone()
            }
        };
        let shifted = shift.is_some();

        // The AES atomic-dipole channel (spin-free operator).
        let mut aes_blocks: [Vec<Matrix>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        {
            let channel = aes_field_channel(generated, molecule)?;
            for (axis, matrix) in channel.iter().enumerate() {
                let blocks = home_row_blocks(matrix, nao_primitive, cells);
                aes_blocks[axis] = if shifted {
                    retranslate_blocks(&blocks, torus, &cell_shift, true)?
                } else {
                    blocks
                };
            }
        }

        let sign = field_sign(generated);
        let mut cell_translations: Option<Vec<[f64; 3]>> = None;
        let mut kpoints_cartesian: Option<Vec<[f64; 3]>> = None;
        let mut built: Vec<SpinChannelStack> = Vec::with_capacity(2);
        let mut pairs_per_spin: Vec<Vec<KPair<c64>>> = Vec::with_capacity(2);
        let mut weight = 0.0f64;
        for (channel, ground) in CHANNELS.iter().zip(grounds) {
            let overlap_blocks: Vec<Matrix> = if shifted {
                retranslate_blocks(ground.overlap_blocks(), torus, &cell_shift, true)?
            } else {
                ground.overlap_blocks().to_vec()
            };
            let fock_blocks: Vec<Matrix> = if shifted {
                retranslate_blocks(ground.fock_blocks(), torus, &cell_shift, true)?
            } else {
                ground.fock_blocks().to_vec()
            };
            let working = ground.with_blocks(fock_blocks, overlap_blocks)?;
            let images = BlochImages::of(&working, &ao_position)?;
            let translations = working.translations().to_vec();
            let k_cartesian: Vec<[f64; 3]> = working
                .kpoints()
                .iter()
                .map(|k| working.cartesian_q(*k))
                .collect();
            match cell_translations.as_ref() {
                None => cell_translations = Some(translations.clone()),
                Some(existing) => {
                    if existing.len() != translations.len() {
                        return Err(GxtbError::DimensionMismatch {
                            context: "unrestricted field: per-spin translations".to_string(),
                            expected: format!("{} translations", existing.len()),
                            actual: format!("{}", translations.len()),
                        });
                    }
                    for (a, b) in existing.iter().zip(translations.iter()) {
                        for axis in 0..3 {
                            if a[axis] != b[axis] {
                                return Err(GxtbError::InvalidInput(
                                    "the alpha and beta channels disagree about the lattice \
                                     translations; they are built from ONE state and must be \
                                     bit-identical"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                }
            }
            if kpoints_cartesian.is_none() {
                kpoints_cartesian = Some(k_cartesian.clone());
            }
            let occupied = working.occupied_bands()?;
            let mut derivatives = Vec::with_capacity(cells);
            for &k in working.kpoints() {
                derivatives.push(KDerivative::at(&images, k)?);
            }
            let operators = build_field_operators(
                &images,
                &translations,
                &ao_position,
                &aes_blocks,
                sign,
                occupied,
                &derivatives,
            )?;
            weight = working.kpoint_weight();
            let f_max = SpinLayout::Unrestricted.f_max();
            let mut pairs = Vec::with_capacity(cells);
            for derivative in derivatives.iter() {
                let bands = derivative.bands();
                let occupations: Vec<f64> = (0..bands)
                    .map(|band| if band < occupied { f_max } else { 0.0 })
                    .collect();
                let block = BandBlock::<c64>::new(
                    derivative.coefficients.clone(),
                    derivative.energies.clone(),
                    occupations,
                    f_max,
                )?;
                pairs.push(KPair {
                    left: block.clone(),
                    right: block,
                    weight,
                });
            }
            pairs_per_spin.push(pairs);
            built.push(SpinChannelStack {
                channel: *channel,
                working,
                images,
                derivatives,
                operators,
                occupied,
            });
        }
        let system = ResponseSystem::<c64>::new(
            pairs_per_spin,
            SpinLayout::Unrestricted,
            KCoupling::BlochDk { axis: 0 },
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )?;
        let base_alpha = generated
            .electronic_state
            .alpha_density
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the unrestricted field response needs the converged alpha density".to_string(),
                )
            })?
            .clone();
        let base_beta = generated
            .electronic_state
            .beta_density
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the unrestricted field response needs the converged beta density".to_string(),
                )
            })?
            .clone();
        let mut iter = built.into_iter();
        let alpha_stack = iter.next().expect("alpha channel");
        let beta_stack = iter.next().expect("beta channel");
        Ok(Self {
            boundary,
            cells,
            nao_primitive,
            volume,
            sign,
            torus_factors,
            shifted,
            cell_shift,
            ao_position,
            cell_translations: cell_translations.expect("translations"),
            kpoints_cartesian: kpoints_cartesian.expect("k points"),
            channels: [alpha_stack, beta_stack],
            aes_blocks,
            system,
            base_alpha,
            base_beta,
            weight,
        })
    }

    pub(super) fn torus(&self) -> super::field::Torus {
        super::field::Torus {
            factors: self.torus_factors,
        }
    }

    /// The worst `|Ω − Ωᴴ|` over both channels.
    pub(super) fn operator_hermiticity(&self) -> f64 {
        self.channels[0]
            .operators
            .hermiticity
            .max(self.channels[1].operators.hermiticity)
    }

    /// The COUPLED kernel bridge: the two k stacks → two real-space supercell
    /// densities → [`ucphf_analytic_kernel_apply`] → two images → back.
    pub(super) fn apply_kernel(
        &self,
        generated: &mut GeneratedScfState,
        options: &GeneratedScfOptions,
        density: &Density<c64>,
        imaginary_probe: &mut f64,
        what: &str,
    ) -> Result<Density<c64>> {
        let alpha_super = self.supercell_density(density, 0, imaginary_probe, what)?;
        let beta_super = self.supercell_density(density, 1, imaginary_probe, what)?;
        // DISJOINT FIELD BORROWS, exactly as the restricted bridge takes
        // them: `&generated.electronic_state` and
        // `&mut generated.scc_potential` are different fields of one struct,
        // so no clone is needed. Cloning the state here would copy the whole
        // derivative-buffer family (`∂S/∂R`, `∂H0/∂R`, `∂S̃/∂R`: `3N` matrices
        // each) on EVERY kernel application — once per CG iteration, per
        // axis, per displacement.
        let (image_alpha, image_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &self.base_alpha,
            &self.base_beta,
            &alpha_super,
            &beta_super,
        )?;
        let mut spin = Vec::with_capacity(2);
        for image in [&image_alpha, &image_beta] {
            let blocks = self.working_image_blocks(image)?;
            let mut out = Vec::with_capacity(self.kpoints_cartesian.len());
            for k in self.kpoints_cartesian.iter() {
                out.push(bloch_matrix(&blocks, &self.cell_translations, *k)?);
            }
            spin.push(out);
        }
        Ok(Density { spin })
    }

    /// A block-circulant supercell AO matrix (TRUE layout) as cell-major
    /// home-row blocks on the working layout.
    pub(super) fn working_image_blocks(&self, image: &Matrix) -> Result<Vec<Matrix>> {
        let blocks = home_row_blocks(image, self.nao_primitive, self.cells);
        if self.shifted {
            // FORWARD (`true`): TRUE supercell layout → working layout. The
            // inverse (`false`) is what `supercell_density` applies on the
            // way IN, and mixing the two would leave the kernel image on a
            // different labelling from the state it is contracted against.
            retranslate_blocks(&blocks, self.torus(), &self.cell_shift, true)
        } else {
            Ok(blocks)
        }
    }

    /// The real supercell density of ONE spin channel's k stack, with its
    /// reality residue measured (never assumed).
    pub(super) fn supercell_density(
        &self,
        density: &Density<c64>,
        spin: usize,
        imaginary_probe: &mut f64,
        what: &str,
    ) -> Result<Matrix> {
        let nao_primitive = self.nao_primitive;
        let cells = self.cells;
        let blocks = density.k_blocks(spin)?;
        if blocks.len() != self.kpoints_cartesian.len() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("unrestricted field kernel: k stack (spin {spin})"),
                expected: format!("{} k blocks", self.kpoints_cartesian.len()),
                actual: format!("{}", blocks.len()),
            });
        }
        let mut real_blocks = Vec::with_capacity(self.cell_translations.len());
        let mut scale = 0.0f64;
        let mut residual_imaginary = 0.0f64;
        for translation in self.cell_translations.iter() {
            let mut block = Matrix::zeros(nao_primitive, nao_primitive);
            let mut accumulated_imaginary = vec![0.0f64; nao_primitive * nao_primitive];
            for (index, k) in self.kpoints_cartesian.iter().enumerate() {
                let angle = -dot(*k, *translation);
                let phase = c64::new(angle.cos(), angle.sin());
                let source = &blocks[index];
                for row in 0..nao_primitive {
                    for col in 0..nao_primitive {
                        let value = phase * source[(row, col)];
                        block[(row, col)] += value.re;
                        accumulated_imaginary[row * nao_primitive + col] += value.im;
                    }
                }
            }
            for row in 0..nao_primitive {
                for col in 0..nao_primitive {
                    // `total_cmp`, not `f64::max`: a NaN image must REFUSE
                    // below, and `f64::max` returns the other argument on NaN.
                    let magnitude = block[(row, col)].abs();
                    if magnitude.total_cmp(&scale).is_gt() {
                        scale = magnitude;
                    }
                    let imaginary = accumulated_imaginary[row * nao_primitive + col].abs();
                    if imaginary.total_cmp(&residual_imaginary).is_gt() {
                        residual_imaginary = imaginary;
                    }
                }
            }
            real_blocks.push(block);
        }
        let relative = residual_imaginary / scale.max(REAL_SPACE_ABSOLUTE_FLOOR);
        if relative > *imaginary_probe {
            *imaginary_probe = relative;
        }
        if !(relative <= REAL_SPACE_IMAGINARY_TOLERANCE) {
            let label = self
                .channels
                .get(spin)
                .map(|channel| channel.channel.label())
                .unwrap_or("unknown");
            return Err(GxtbError::InvalidInput(format!(
                "the real-space {label} density image b(T) = Σ_k e^{{−ik·T}} δP_{label}(k) of \
                 {what} is not real (relative imaginary part {relative:.3e}). On a k grid \
                 closed under k → −k the reality relation δP(−k) = conj δP(k) holds CHANNEL \
                 BY CHANNEL; a violation means the grid was reduced (time-reversal folding is \
                 invalid for a field operator, which is odd under k → −k) or the response \
                 lost the relation"
            )));
        }
        let true_blocks = if self.shifted {
            retranslate_blocks(&real_blocks, self.torus(), &self.cell_shift, false)?
        } else {
            real_blocks
        };
        let torus = self.torus();
        let nao_super = nao_primitive * cells;
        let mut super_density = Matrix::zeros(nao_super, nao_super);
        for left in 0..cells {
            for right in 0..cells {
                let block = &true_blocks[torus.difference(left, right)];
                for row in 0..nao_primitive {
                    for col in 0..nao_primitive {
                        super_density[(left * nao_primitive + row, right * nao_primitive + col)] =
                            block[(row, col)];
                    }
                }
            }
        }
        Ok(super_density)
    }

    /// `Ω_α` of BOTH channels as one two-spin solver amplitude, scaled.
    pub(super) fn operator_amplitude(&self, axis: usize, scale: f64) -> Result<Amplitude<c64>> {
        let mut blocks = Vec::with_capacity(2);
        for (spin, channel) in self.channels.iter().enumerate() {
            blocks.push(spin_amplitude_blocks(
                &self.system,
                spin,
                &channel.operators.omega[axis],
                scale,
            )?);
        }
        Ok(Amplitude { blocks })
    }
}

/// The virtual–occupied blocks of ONE spin channel's band × band operator
/// stack, scaled.
pub(super) fn spin_amplitude_blocks(
    system: &ResponseSystem<c64>,
    spin: usize,
    per_k: &[Mat<c64>],
    scale: f64,
) -> Result<Vec<AmpBlock<c64>>> {
    let pairs = system.pairs.get(spin).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "unrestricted field: spin channel {spin} of {}",
            system.pairs.len()
        ))
    })?;
    if per_k.len() != pairs.len() {
        return Err(GxtbError::DimensionMismatch {
            context: format!("unrestricted field operator k stack (spin {spin})"),
            expected: format!("{} k blocks", pairs.len()),
            actual: format!("{}", per_k.len()),
        });
    }
    let mut blocks = Vec::with_capacity(pairs.len());
    for (pair, operator) in pairs.iter().zip(per_k.iter()) {
        let (nv, no) = pair.resonant_shape();
        let mut resonant = Mat::<c64>::zeros(nv, no);
        for (n_pos, &n) in pair.right.occupied().iter().enumerate() {
            for (m_pos, &m) in pair.left.virtuals().iter().enumerate() {
                resonant[(m_pos, n_pos)] = operator[(m, n)] * scale;
            }
        }
        blocks.push(AmpBlock {
            resonant,
            antiresonant: None,
        });
    }
    Ok(blocks)
}

/// The dielectric tensor `ε∞` of a collinear OPEN-SHELL periodic cell
/// (periodic open-shell response).
///
/// Structurally identical to [`super::field::dielectric_response`]: three
/// right-hand sides `−Ω_α`, three solves on the k stack, and
/// `α_{λκ} = −2⟨Ω^λ, U^κ⟩_g`, `ε∞ = 1 + 4π α/V`. The prefactor `−2` is the
/// Hermitian mirror of the resonant block and is the SAME number here,
/// because the occupation weight `g` inside the metric moved from `2` in one
/// channel to `1` in each of two.
///
/// # Errors
/// Everything [`UnrestrictedFieldStack::prepare`] refuses, plus a non-finite
/// tensor.
pub fn unrestricted_dielectric_response(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<DielectricResponse> {
    let stack = UnrestrictedFieldStack::prepare(generated, molecule, replication, options, shift)?;
    let rhs: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, -1.0))
        .collect::<Result<_>>()?;
    let operator_amplitudes: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, 1.0))
        .collect::<Result<_>>()?;

    let mut worst_imaginary = 0.0f64;
    let mut report = ResponseReport::new();
    let mut solutions = Vec::with_capacity(3);
    {
        let imaginary_probe = &mut worst_imaginary;
        let mut kernel = |density: &Density<c64>| -> Result<Density<c64>> {
            stack.apply_kernel(
                generated,
                options,
                density,
                imaginary_probe,
                "the unrestricted field response",
            )
        };
        for axis in 0..3 {
            let label = format!("F({}) [PBC d/dk, UHF]", ["x", "y", "z"][axis]);
            let solution = solver::solve(&stack.system, &mut kernel, &rhs[axis], &label, config)?;
            report.absorb(&solution);
            solutions.push(solution);
        }
    }
    report.emit();

    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for lambda in 0..3 {
        for kappa in 0..3 {
            polarizability[lambda][kappa] =
                -2.0 * metric.inner(&operator_amplitudes[lambda], &solutions[kappa].amplitudes)?;
        }
    }
    let mut epsilon_infinity = [[0.0f64; 3]; 3];
    let four_pi = 4.0 * std::f64::consts::PI;
    for a in 0..3 {
        for b in 0..3 {
            let identity = if a == b { 1.0 } else { 0.0 };
            epsilon_infinity[a][b] = identity + four_pi * polarizability[a][b] / stack.volume;
        }
    }
    for row in epsilon_infinity.iter() {
        for value in row.iter() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(
                    "the unrestricted dielectric tensor is not finite".to_string(),
                ));
            }
        }
    }
    Ok(DielectricResponse {
        polarizability,
        epsilon_infinity,
        volume: stack.volume,
        boundary: stack.boundary,
        operator_hermiticity: stack.operator_hermiticity(),
        real_space_imaginary: worst_imaginary,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings.clone(),
        provenance: report.provenance(),
    })
}

/// The PER-SPIN supercell displacement derivatives the OPEN-SHELL Born
/// charges consume.
///
/// # Why the closed-shell column set is the wrong object here
///
/// [`super::field::DisplacementColumns`] carries ONE `F_R` column set, built
/// from the TOTAL density by the closed-shell assembly. For an open-shell
/// reference that is wrong, and it is wrong in a way that is INVISIBLE at
/// `α = β`. The production per-spin Fock is
///
/// ```text
///   F^s = h_core + G[P_tot] − K_uni[P_tot] + 2 K_direct[P_s]
///         + 2 (resp[P_α] + resp[P_β]) + spin^s(m)
/// ```
///
/// and its EXPLICIT `R` derivative is spin-dependent through two channels:
///
/// 1. the per-spin direct-exchange block `2 K_direct[P_s]`, whose density
///    slot is `P_s` and not `P_tot`;
/// 2. the spin-polarization channel, whose potential is LINEAR in the shell
///    magnetization `m = Tr_sh((P_α − P_β) S)` and therefore contributes
///    `map_S(dv^s) + map_dS(v^s)` with OPPOSITE sign in the two channels.
///
/// Both vanish identically when `P_α = P_β` — `m = 0`, and the per-spin
/// direct block becomes half the total-density one, which is exactly what the
/// closed-shell assembly already carries. So a closed-shell column set passes
/// every containment gate this module has and still misses the mixed
/// `(R, E)` derivative on a genuinely open-shell cell. That is a defect with
/// precisely the signature the `Z*` oracle measured.
///
/// The columns are
/// `hessian::fock_geometry::analytic_spin_fock_geometry_derivatives`,
/// the same production object the open-shell periodic Hessian
/// (`hessian::periodic::open_shell`) and the open-shell gradient already use
/// — not a second assembly of the same quantity.
pub struct SpinDisplacementColumns {
    /// `F_R^α[(T, κ, β)]` per supercell coordinate (cell-major DOF layout).
    pub alpha: Vec<Matrix>,
    /// `F_R^β[(T, κ, β)]` per supercell coordinate.
    pub beta: Vec<Matrix>,
    /// `∂S/∂R` per supercell coordinate. The overlap has no spin slot, so one
    /// set serves both channels; the assembly ASSERTS that the two phasings
    /// of it agree rather than assuming it.
    pub overlap: Vec<Matrix>,
    /// As [`super::field::DisplacementColumns`]'.
    pub(super) atomic_dipoles: Option<Vec<[f64; 3]>>,
    /// [`Provenance::Analytic`], or the retired the periodic AES F_R FD row's step under the
    /// `DIAG_PERIODIC_AES_FR_FD` switch — the same rule
    /// [`super::field::DisplacementColumns`] applies, since the AES channel is
    /// shared.
    pub provenance: Provenance,
}

impl SpinDisplacementColumns {
    /// Build from a converged OPEN-SHELL supercell state that carries its
    /// derivative buffers (`GeneratedScfOptions::include_derivative_buffers`).
    pub fn build(
        calculator: &GxtbCalculator,
        generated: &GeneratedScfState,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Result<Self> {
        let state = &generated.electronic_state;
        let p_alpha = state
            .alpha_density
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the open-shell Born charges need the converged alpha density".to_string(),
                )
            })?
            .clone();
        let p_beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the open-shell Born charges need the converged beta density".to_string(),
                )
            })?
            .clone();
        let overlap = state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the open-shell Born charges need the overlap derivative buffers: generate \
                     the supercell state with `include_derivative_buffers = true`"
                        .to_string(),
                )
            })?
            .clone();
        let ndof = 3 * molecule.len();
        if overlap.len() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: "open-shell displacement columns".to_string(),
                expected: format!("{ndof} overlap columns"),
                actual: format!("{}", overlap.len()),
            });
        }
        let mut alpha = Vec::with_capacity(ndof);
        let mut beta = Vec::with_capacity(ndof);
        for coordinate in 0..ndof {
            let (column_alpha, column_beta) =
                crate::hessian::fock_geometry::analytic_spin_fock_geometry_derivatives(
                    calculator, molecule, options, generated, &p_alpha, &p_beta, coordinate,
                )?;
            alpha.push(column_alpha);
            beta.push(column_beta);
        }
        let provenance =
            match crate::response::cubic_force::periodic_aes_fd_rows(molecule, generated) {
                Some(step) => Provenance::FiniteDifference { step },
                None => Provenance::Analytic,
            };
        let mut total = p_alpha;
        total.add_assign(&p_beta)?;
        Ok(Self {
            alpha,
            beta,
            overlap,
            atomic_dipoles: super::field::following_atomic_dipoles(
                calculator, molecule, options, generated, &total,
            )?,
            provenance,
        })
    }

    /// The `F_R^σ` column set of one channel, indexed as `CHANNELS` is.
    fn fock(&self, spin: usize) -> Result<&[Matrix]> {
        match spin {
            0 => Ok(&self.alpha),
            1 => Ok(&self.beta),
            other => Err(GxtbError::InvalidInput(format!(
                "spin channel {other} does not exist in a collinear reference"
            ))),
        }
    }
}

/// The Born effective charges `Z*` of a collinear OPEN-SHELL periodic cell
/// (periodic open-shell response), by the `3N` displacement route.
///
/// The derivation is [`super::field::born_effective_charges_with_columns`]'s,
/// taken channel by channel: the solved response `−f⟨Ω, U⟩_g` sums the two
/// channels through the metric, and the FROZEN legs (the covariant term (b)
/// and the occupied–occupied metric term of (a)) are accumulated per channel
/// with `f = 1` each instead of once with `f = 2`.
pub fn unrestricted_born_effective_charges(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<BornCharges> {
    let columns = SpinDisplacementColumns::build(calculator, generated, molecule, options)?;
    unrestricted_born_effective_charges_with_columns(
        generated,
        molecule,
        replication,
        options,
        config,
        shift,
        &columns,
    )
}

/// [`unrestricted_born_effective_charges`] on precomputed columns.
pub fn unrestricted_born_effective_charges_with_columns(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
    columns: &SpinDisplacementColumns,
) -> Result<BornCharges> {
    let stack = UnrestrictedFieldStack::prepare(generated, molecule, replication, options, shift)?;
    let cells = stack.cells;
    let nao_primitive = stack.nao_primitive;
    let weight = stack.weight;
    // One spin channel fills each band once.
    let occupancy = SpinLayout::Unrestricted.f_max();
    if !molecule.len().is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "{} supercell atoms do not divide over {cells} cells",
            molecule.len()
        )));
    }
    let primitive_atoms = molecule.len() / cells;
    let ndof_super = 3 * molecule.len();
    if columns.alpha.len() != ndof_super
        || columns.beta.len() != ndof_super
        || columns.overlap.len() != ndof_super
    {
        return Err(GxtbError::DimensionMismatch {
            context: "unrestricted Born charges: per-spin displacement columns".to_string(),
            expected: format!("{ndof_super} columns"),
            actual: format!(
                "{} alpha Fock / {} beta Fock / {} overlap",
                columns.alpha.len(),
                columns.beta.len(),
                columns.overlap.len()
            ),
        });
    }
    let ao_atom = primitive_ao_atoms(generated, nao_primitive)?;

    let potential = &generated.scc_potential;
    let mut ionic = vec![0.0f64; primitive_atoms];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        if atom < primitive_atoms {
            ionic[atom] += *potential
                .reference_shell_populations
                .get(shell)
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!("shell {shell} has no reference population"))
                })?;
        }
    }

    // Closed-form AES frozen term on the TOTAL density (the AES channel is
    // spin-blind), shared with the closed-shell route.
    let aes_frozen = super::field::aes_field_frozen_derivative(
        generated,
        primitive_atoms,
        cells,
        columns.atomic_dipoles.as_deref(),
    )?;

    let operator_amplitudes: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, 1.0))
        .collect::<Result<_>>()?;
    let metric = stack.system.metric();

    let mut tensors = vec![[[0.0f64; 3]; 3]; primitive_atoms];
    let mut frozen = vec![[[0.0f64; 3]; 3]; primitive_atoms];
    let mut worst_imaginary = 0.0f64;
    let mut grid_residue = 0.0f64;
    let mut report = ResponseReport::new();
    for atom in 0..primitive_atoms {
        for beta in 0..3 {
            // ONE phasing per SPIN CHANNEL: the Fock column set is
            // `F_R^σ` and differs between the channels (see
            // `SpinDisplacementColumns`). The overlap column set does not, so
            // the second phasing of it is ASSERTED equal to the first rather
            // than assumed — the two go through the same arithmetic on the
            // same input and must agree to the last bit.
            let mut fock_cells_spin: Vec<Vec<Matrix>> = Vec::with_capacity(2);
            let mut overlap_cells: Vec<Matrix> = Vec::new();
            for spin in 0..2 {
                let perturbation = crate::dfpt::perturbation_supercell::phased_perturbation(
                    columns.fock(spin)?,
                    &columns.overlap,
                    stack.channels[0].working.translations(),
                    stack.channels[0].working.reciprocal(),
                    primitive_atoms,
                    nao_primitive,
                    atom,
                    beta,
                    [0.0, 0.0, 0.0],
                )?;
                let imaginary = perturbation.imaginary_magnitude();
                if imaginary != 0.0 {
                    return Err(GxtbError::InvalidInput(format!(
                        "the q = 0 displacement perturbation carries an imaginary part \
                         ({imaginary:.3e}); every phase is exactly 1 at q = 0"
                    )));
                }
                let mut fock_cells = Vec::with_capacity(cells);
                let mut overlap_spin_cells = Vec::with_capacity(cells);
                for cell in 0..cells {
                    fock_cells.push(perturbation.fock_block(cell)?.0.clone());
                    overlap_spin_cells.push(perturbation.overlap_block(cell)?.0.clone());
                }
                if stack.shifted {
                    fock_cells =
                        retranslate_blocks(&fock_cells, stack.torus(), &stack.cell_shift, true)?;
                    overlap_spin_cells = retranslate_blocks(
                        &overlap_spin_cells,
                        stack.torus(),
                        &stack.cell_shift,
                        true,
                    )?;
                }
                fock_cells_spin.push(fock_cells);
                if spin == 0 {
                    overlap_cells = overlap_spin_cells;
                } else {
                    let mut worst = 0.0f64;
                    for (first, second) in overlap_cells.iter().zip(overlap_spin_cells.iter()) {
                        for row in 0..first.nrows() {
                            for col in 0..first.ncols() {
                                worst = worst.max((first[(row, col)] - second[(row, col)]).abs());
                            }
                        }
                    }
                    if worst != 0.0 {
                        return Err(GxtbError::InvalidInput(format!(
                            "the overlap displacement columns phased in the two spin channels \
                             differ by {worst:.3e}; dS/dR has no spin slot and the two passes \
                             run the same arithmetic on the same input"
                        )));
                    }
                }
            }

            // Per-spin MO projections of the perturbation, and the per-spin
            // metric density `P^{S,u}_σ(k) = w_k C_o(−f_max 𝔰_oo)C_oᴴ`.
            let mut fock_mo: Vec<Vec<Mat<c64>>> = Vec::with_capacity(2);
            let mut overlap_mo: Vec<Vec<Mat<c64>>> = Vec::with_capacity(2);
            let mut overlap_images: Vec<Vec<Matrix>> = Vec::with_capacity(2);
            let mut metric_density: Vec<Vec<Mat<c64>>> = Vec::with_capacity(2);
            for (spin, channel) in stack.channels.iter().enumerate() {
                let images_overlap = channel.images.relabel(&overlap_cells)?;
                let occupied = channel.occupied;
                let mut fock_spin = Vec::with_capacity(cells);
                let mut overlap_spin = Vec::with_capacity(cells);
                let mut density_spin = Vec::with_capacity(cells);
                for (index, derivative) in channel.derivatives.iter().enumerate() {
                    let k = stack.kpoints_cartesian[index];
                    let f_k = bloch_matrix(&fock_cells_spin[spin], &stack.cell_translations, k)?;
                    let s_k = bloch_matrix(&overlap_cells, &stack.cell_translations, k)?;
                    let f_mo = mo_project(&derivative.coefficients, &f_k)?;
                    let s_mo = mo_project(&derivative.coefficients, &s_k)?;
                    let c = &derivative.coefficients;
                    let nao = c.nrows();
                    let mut core = Mat::<c64>::zeros(nao, occupied);
                    for mu in 0..nao {
                        for n in 0..occupied {
                            let mut acc = c64::new(0.0, 0.0);
                            for m in 0..occupied {
                                acc += c[(mu, m)] * s_mo[(m, n)];
                            }
                            core[(mu, n)] = acc * (-occupancy * weight);
                        }
                    }
                    let mut block = Mat::<c64>::zeros(nao, nao);
                    for mu in 0..nao {
                        for nu in 0..nao {
                            let mut acc = c64::new(0.0, 0.0);
                            for n in 0..occupied {
                                acc += core[(mu, n)] * c[(nu, n)].conj();
                            }
                            block[(mu, nu)] = acc;
                        }
                    }
                    density_spin.push(block);
                    fock_spin.push(f_mo);
                    overlap_spin.push(s_mo);
                }
                fock_mo.push(fock_spin);
                overlap_mo.push(overlap_spin);
                overlap_images.push(images_overlap);
                metric_density.push(density_spin);
            }
            let kernel_image = stack.apply_kernel(
                generated,
                options,
                &Density {
                    spin: metric_density,
                },
                &mut worst_imaginary,
                "the metric density response P^{S,u}",
            )?;
            let mut rhs_blocks = Vec::with_capacity(2);
            for (spin, channel) in stack.channels.iter().enumerate() {
                let kernel_blocks = kernel_image.k_blocks(spin)?;
                let mut rhs_per_k = Vec::with_capacity(cells);
                for (index, derivative) in channel.derivatives.iter().enumerate() {
                    let k_mo = mo_project(&derivative.coefficients, &kernel_blocks[index])?;
                    let bands = derivative.bands();
                    let mut block = Mat::<c64>::zeros(bands, bands);
                    for m in 0..bands {
                        for n in 0..bands {
                            block[(m, n)] = fock_mo[spin][index][(m, n)] + k_mo[(m, n)]
                                - overlap_mo[spin][index][(m, n)] * derivative.energies[n];
                        }
                    }
                    rhs_per_k.push(block);
                }
                rhs_blocks.push(spin_amplitude_blocks(
                    &stack.system,
                    spin,
                    &rhs_per_k,
                    -1.0,
                )?);
            }
            let rhs = Amplitude { blocks: rhs_blocks };
            let label = format!(
                "u(atom {atom}, {}) [PBC d/dk Z*, UHF]",
                ["x", "y", "z"][beta]
            );
            let solution = {
                let imaginary_probe = &mut worst_imaginary;
                let mut kernel = |density: &Density<c64>| -> Result<Density<c64>> {
                    stack.apply_kernel(
                        generated,
                        options,
                        density,
                        imaginary_probe,
                        "the unrestricted displacement response",
                    )
                };
                solver::solve(&stack.system, &mut kernel, &rhs, &label, config)?
            };
            report.absorb(&solution);

            for alpha in 0..3 {
                // (a), virtual–occupied: the solved response. The metric sums
                // the two channels, so the prefactor is the restricted one.
                let response =
                    -2.0 * metric.inner(&operator_amplitudes[alpha], &solution.amplitudes)?;
                let mut closed_form = 0.0f64;
                for (spin, channel) in stack.channels.iter().enumerate() {
                    let occupied = channel.occupied;
                    let mut x_blocks = position_operator_blocks(
                        &overlap_images[spin],
                        &channel.images.translations,
                        &stack.ao_position,
                        alpha,
                    )?;
                    if alpha == beta {
                        for (block, overlap) in
                            x_blocks.iter_mut().zip(channel.images.overlap.iter())
                        {
                            for row in 0..nao_primitive {
                                for col in 0..nao_primitive {
                                    let site = 0.5
                                        * ((ao_atom[row] == atom) as u8 as f64
                                            + (ao_atom[col] == atom) as u8 as f64);
                                    if site != 0.0 {
                                        block[(row, col)] += site * overlap[(row, col)];
                                    }
                                }
                            }
                        }
                    }
                    let mut frozen_sum = c64::new(0.0, 0.0);
                    let mut metric_sum = 0.0f64;
                    for (index, derivative) in channel.derivatives.iter().enumerate() {
                        let k = stack.kpoints_cartesian[index];
                        let x_k = bloch_matrix(&x_blocks, &channel.images.translations, k)?;
                        let x_mo = mo_project(&derivative.coefficients, &x_k)?;
                        let rotation = &channel.operators.rotation[alpha][index];
                        let omega = &channel.operators.omega[alpha][index];
                        let s_mo = &overlap_mo[spin][index];
                        let bands = derivative.bands();
                        let mut trace = c64::new(0.0, 0.0);
                        for v in 0..occupied {
                            trace += x_mo[(v, v)];
                            let mut covariant = c64::new(0.0, 0.0);
                            for m in 0..bands {
                                covariant += s_mo[(v, m)] * rotation[(m, v)];
                            }
                            trace += covariant * c64::new(0.0, 1.0);
                        }
                        frozen_sum += trace * (stack.sign * weight);
                        let mut oo = c64::new(0.0, 0.0);
                        for m in 0..occupied {
                            for n in 0..occupied {
                                oo += s_mo[(m, n)] * omega[(n, m)];
                            }
                        }
                        metric_sum -= oo.re * weight;
                    }
                    grid_residue = grid_residue.max(frozen_sum.im.abs());
                    closed_form += -occupancy * (frozen_sum.re + metric_sum);
                }
                let ionic_term = if alpha == beta { ionic[atom] } else { 0.0 };
                let frozen_value = ionic_term + closed_form + aes_frozen[3 * atom + beta][alpha];
                let value = frozen_value + response;
                if !value.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "an unrestricted Born charge is not finite".to_string(),
                    ));
                }
                tensors[atom][alpha][beta] = value;
                frozen[atom][alpha][beta] = frozen_value;
            }
        }
    }
    report.emit();

    // The AES frozen term is closed-form, so the columns alone decide.
    let converged_provenance = columns.provenance;
    Ok(BornCharges {
        sum_rule_residual: BornCharges::acoustic_sum_rule_residual(&tensors),
        tensors,
        frozen,
        ionic,
        grid_residue,
        converged: report.converged,
        residual: report.max_residual,
        iterations: report.iterations,
        warnings: report.warnings.clone(),
        provenance: Provenance::from_convergence_with(
            converged_provenance,
            report.converged,
            report.max_residual,
            report.iterations,
        ),
    })
}
