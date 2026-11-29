// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DFPT step 2: the phased phonon perturbation `∂F/∂u_{κβ}(q)` and
//! `∂S/∂u_{κβ}(q)` in Bloch form (the DFPT work).
//!
//! # The perturbation, and why it is built from the supercell columns
//!
//! A phonon of wavevector `q` displaces EVERY image of primitive atom κ:
//! `u_{(T,κ)} = u_κ e^{iq·T}`. By linearity its perturbation matrix is the
//! phased sum of the single-image columns,
//!
//! ```text
//!   ∂F/∂u_{κβ}(q) = Σ_T e^{iq·T} · F_R[(T, κ, β)]
//! ```
//!
//! and `F_R[(T,κ,β)] = ∂F/∂u_{(T,κ)β}|_P` is exactly what
//! `crate::hessian::fock_geometry` already builds, with a permanent
//! gate against the frozen-Fock FD oracle. Taking
//! the phased sum of THOSE columns is what makes step 2 trustworthy on day
//! one: the four-case phase rule (module docs of [`super::ground_state`], trap 2)
//! is not re-derived here, it is inherited from a builder that already
//! enumerates every (pair, image) with its own block structure. A phase
//! error would have to be an error in the supercell columns themselves, and
//! those are gated at `q = 0` by the analytic Hessian.
//!
//! **What that inheritance also carries (say it out loud).** Under PBC — the
//! only input this stage accepts — the `aes_mult` and `charge.aes` channels
//! took a cell-preserving FD row (the periodic AES F_R ledger item; measured
//! 1.6e-2 Eh/bohr² channel gap had the molecular analytic form been used
//! instead). They are analytic now (`fock_geometry`'s periodic AES route,
//! gate G3), so this stage inherits no FD row from its columns; the retired
//! row returns only under the `DIAG_PERIODIC_AES_FR_FD` A/B switch, and the
//! label follows it.
//!
//! The cost is honest: this route pays for the supercell `F_R` columns, so
//! it does not yet deliver DFPT's headline saving (primitive-cell cost at
//! any q). What it delivers is the RESPONSE machinery — Bloch solve, the
//! all-band-pair sum, the phased kernel — validated against the supercell
//! identity with a perturbation that is known-good. step 4 then swaps in a
//! primitive-cell phased builder for arbitrary q and re-runs the SAME
//! identity, so the swap is checked rather than trusted.
//!
//! # Conventions
//!
//! - `q` fractional (primitive reciprocal units), like the rest of `phonon`.
//! - Coordinate order of the supercell columns is the cell-major DOF layout
//!   of [`crate::phonon::supercell::Supercell`]: `3·(cell·nat + κ) + β`.
//! - Bloch fold `M(k) = Σ_T M(T) e^{ik·T}`, matching [`super::ground_state`].
//! - The result is COMPLEX and NOT Hermitian: `∂F(k+q, k)` connects two
//!   different k points (that is the whole point of `q ≠ 0`), so a
//!   Hermiticity assert here would be wrong. What IS asserted: at `q = 0`
//!   the phased sum collapses onto the real Γ perturbation, which is the
//!   stage-2 gate.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// One phonon perturbation `(κ, β; q)` in real-space home-row block form,
/// ready to be Bloch-folded at any k.
pub struct PhononPerturbation {
    /// Primitive atom displaced.
    pub atom: usize,
    /// Cartesian axis displaced.
    pub axis: usize,
    /// Fractional q.
    pub q_fractional: [f64; 3],
    /// `(re, im)` home-row blocks of `∂F/∂u(q)`, cell-major order.
    fock_real: Vec<Matrix>,
    fock_imag: Vec<Matrix>,
    /// `(re, im)` home-row blocks of `∂S/∂u(q)`.
    overlap_real: Vec<Matrix>,
    overlap_imag: Vec<Matrix>,
    /// Cartesian translations matching the blocks.
    translations: Vec<[f64; 3]>,
    /// A label for the solve report when the perturbation is NOT a nuclear
    /// displacement (the finite-q field leg); `None` names the displacement.
    label: Option<String>,
}

/// Phase-sum the supercell derivative columns of ONE primitive atom/axis into
/// the `q`-phased perturbation.
///
/// `fock_columns[c]` / `overlap_columns[c]` are the supercell derivative
/// matrices for DOF `c` in the cell-major layout; `translations[cell]` are the
/// Cartesian primitive translations in the same cell order (both as
/// [`crate::integrals::kpoint_realspace_blocks`] returns them). `nao_primitive`
/// is the AO count of one primitive cell.
#[allow(clippy::too_many_arguments)]
pub fn phased_perturbation(
    fock_columns: &[Matrix],
    overlap_columns: &[Matrix],
    translations: &[[f64; 3]],
    reciprocal: &[[f64; 3]; 3],
    primitive_atoms: usize,
    nao_primitive: usize,
    atom: usize,
    axis: usize,
    q_fractional: [f64; 3],
) -> Result<PhononPerturbation> {
    if atom >= primitive_atoms || axis >= 3 {
        return Err(GxtbError::InvalidInput(format!(
            "perturbation (atom {atom}, axis {axis}) is outside the primitive cell \
             ({primitive_atoms} atoms)"
        )));
    }
    if q_fractional.iter().any(|component| !component.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "phonon perturbation needs a finite fractional q, got {q_fractional:?}"
        )));
    }
    let cells = translations.len();
    let expected_dof = 3 * primitive_atoms * cells;
    if fock_columns.len() != expected_dof || overlap_columns.len() != expected_dof {
        return Err(GxtbError::DimensionMismatch {
            context: "supercell derivative columns for the phased perturbation".to_string(),
            expected: format!("{expected_dof} columns"),
            actual: format!(
                "{} Fock / {} overlap",
                fock_columns.len(),
                overlap_columns.len()
            ),
        });
    }
    let mut q_cartesian = [0.0f64; 3];
    for (index, row) in reciprocal.iter().enumerate() {
        for component in 0..3 {
            q_cartesian[component] += q_fractional[index] * row[component];
        }
    }

    let mut fock_real = vec![Matrix::zeros(nao_primitive, nao_primitive); cells];
    let mut fock_imag = fock_real.clone();
    let mut overlap_real = fock_real.clone();
    let mut overlap_imag = fock_real.clone();

    for (cell, translation) in translations.iter().enumerate() {
        // The DOF of THIS image of the displaced atom.
        let coordinate = 3 * (cell * primitive_atoms + atom) + axis;
        let phase = crate::molecule::dot(q_cartesian, *translation);
        let (sin, cos) = phase.sin_cos();
        let fock_column = &fock_columns[coordinate];
        let overlap_column = &overlap_columns[coordinate];
        // BOTH columns, BOTH extents: the home-row loop below reads
        // `column[(row, block_cell·nao + column)]` up to `nao_primitive·cells`
        // in each direction, so an undersized OVERLAP column (which used to
        // go unchecked) would panic on an index instead of returning a typed
        // error — and `overlap_derivatives` is caller-supplied.
        let expected_extent = nao_primitive * cells;
        for (label, column) in [("Fock", fock_column), ("overlap", overlap_column)] {
            if column.nrows() != expected_extent || column.ncols() != expected_extent {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("supercell {label} derivative column size"),
                    expected: format!("{expected_extent}x{expected_extent}"),
                    actual: format!("{}x{}", column.nrows(), column.ncols()),
                });
            }
        }
        // Home-row blocks of this column, accumulated with the image phase.
        for (block_cell, _) in translations.iter().enumerate() {
            let offset = block_cell * nao_primitive;
            for row in 0..nao_primitive {
                for column in 0..nao_primitive {
                    let f = fock_column[(row, offset + column)];
                    let s = overlap_column[(row, offset + column)];
                    fock_real[block_cell][(row, column)] += f * cos;
                    fock_imag[block_cell][(row, column)] += f * sin;
                    overlap_real[block_cell][(row, column)] += s * cos;
                    overlap_imag[block_cell][(row, column)] += s * sin;
                }
            }
        }
    }
    for block in fock_real
        .iter()
        .chain(fock_imag.iter())
        .chain(overlap_real.iter())
        .chain(overlap_imag.iter())
    {
        for row in 0..nao_primitive {
            for column in 0..nao_primitive {
                if !block[(row, column)].is_finite() {
                    return Err(GxtbError::InvalidInput(format!(
                        "non-finite phased perturbation entry for (atom {atom}, axis \
                         {axis}, q {q_fractional:?})"
                    )));
                }
            }
        }
    }

    Ok(PhononPerturbation {
        atom,
        axis,
        q_fractional,
        fock_real,
        fock_imag,
        overlap_real,
        overlap_imag,
        translations: translations.to_vec(),
        label: None,
    })
}

impl PhononPerturbation {
    /// A q-modulated perturbation from phased home-row blocks that are NOT a
    /// nuclear displacement — the finite-q FIELD leg (`dfpt::field_q`): the
    /// AO map of a q-modulated shell potential as `fock`, a zero `overlap`
    /// (the field moves no metric). `label` names it in the solve report.
    pub(crate) fn from_phased_home_row(
        q_fractional: [f64; 3],
        fock: &crate::dfpt::phased::PhasedHomeRow,
        overlap: &crate::dfpt::phased::PhasedHomeRow,
        translations: &[[f64; 3]],
        label: &str,
    ) -> Result<Self> {
        if fock.cells() != translations.len() || overlap.cells() != translations.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "phased perturbation from home-row blocks".to_string(),
                expected: format!("{} cell blocks", translations.len()),
                actual: format!("{} Fock / {} overlap", fock.cells(), overlap.cells()),
            });
        }
        if fock.has_non_finite() || overlap.has_non_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite phased perturbation entry for {label} (q {q_fractional:?})"
            )));
        }
        Ok(Self {
            atom: 0,
            axis: 0,
            q_fractional,
            fock_real: fock.real().to_vec(),
            fock_imag: fock.imag().to_vec(),
            overlap_real: overlap.real().to_vec(),
            overlap_imag: overlap.imag().to_vec(),
            translations: translations.to_vec(),
            label: Some(label.to_string()),
        })
    }

    /// The solve-report label: the nuclear displacement, or the caller's own
    /// name for a perturbation that is not one.
    pub fn label(&self, q_cartesian: [f64; 3]) -> String {
        match &self.label {
            Some(label) => format!("{label} (q {:?})", self.q_fractional),
            None => crate::response::perturbation::PerturbationId::NuclearDisplacement {
                atom: self.atom,
                axis: self.axis,
                q: q_cartesian,
            }
            .to_string(),
        }
    }

    /// Bloch fold at Cartesian `k`: `∂F(k) = Σ_T ∂F(T) e^{ik·T}`. NOT
    /// Hermitian — it connects `k` to `k+q`.
    pub fn fock_at(&self, k_cartesian: [f64; 3]) -> Mat<c64> {
        fold(
            &self.fock_real,
            &self.fock_imag,
            &self.translations,
            k_cartesian,
        )
    }

    /// Bloch fold of the overlap derivative at Cartesian `k`.
    pub fn overlap_at(&self, k_cartesian: [f64; 3]) -> Mat<c64> {
        fold(
            &self.overlap_real,
            &self.overlap_imag,
            &self.translations,
            k_cartesian,
        )
    }

    /// Worst imaginary entry over all real-space blocks — zero exactly at
    /// `q = 0` (every phase is 1), which is what the stage-2 gate checks.
    pub fn imaginary_magnitude(&self) -> f64 {
        let mut worst = 0.0f64;
        for block in self.fock_imag.iter().chain(self.overlap_imag.iter()) {
            for row in 0..block.nrows() {
                for column in 0..block.ncols() {
                    let value = block[(row, column)].abs();
                    if value.total_cmp(&worst).is_gt() {
                        worst = value;
                    }
                }
            }
        }
        worst
    }

    /// `(re, im)` of the Fock block at cell index `delta` — the raw object
    /// the inverse-transform identity reads.
    pub fn fock_block(&self, delta: usize) -> Result<(&Matrix, &Matrix)> {
        let real = self.fock_real.get(delta).ok_or_else(|| {
            GxtbError::InvalidInput(format!("no perturbation block at cell {delta}"))
        })?;
        let imag = self.fock_imag.get(delta).ok_or_else(|| {
            GxtbError::InvalidInput(format!("no perturbation block at cell {delta}"))
        })?;
        Ok((real, imag))
    }

    /// `(re, im)` of the OVERLAP block at cell index `delta` — what the Born
    /// charges ([`super::field`]) need in real space: the displacement
    /// derivative of the overlap image family, `∂S/∂u(T)`, goes through the
    /// same minimum-image relabelling as `S(T)` there.
    pub fn overlap_block(&self, delta: usize) -> Result<(&Matrix, &Matrix)> {
        let real = self.overlap_real.get(delta).ok_or_else(|| {
            GxtbError::InvalidInput(format!("no overlap perturbation block at cell {delta}"))
        })?;
        let imag = self.overlap_imag.get(delta).ok_or_else(|| {
            GxtbError::InvalidInput(format!("no overlap perturbation block at cell {delta}"))
        })?;
        Ok((real, imag))
    }

    /// The real part of the `Δ = 0` (home) Fock block — the object the `q = 0`
    /// collapse gate compares against the summed Γ column.
    pub fn home_fock_real(&self) -> Result<&Matrix> {
        self.fock_real
            .first()
            .ok_or_else(|| GxtbError::InvalidInput("perturbation carries no blocks".to_string()))
    }
}

fn fold(
    real: &[Matrix],
    imag: &[Matrix],
    translations: &[[f64; 3]],
    k_cartesian: [f64; 3],
) -> Mat<c64> {
    let n = real.first().map(Matrix::nrows).unwrap_or(0);
    let mut folded = Mat::<c64>::zeros(n, n);
    for ((real_block, imag_block), translation) in
        real.iter().zip(imag.iter()).zip(translations.iter())
    {
        let angle = crate::molecule::dot(k_cartesian, *translation);
        let (sin, cos) = angle.sin_cos();
        for row in 0..n {
            for column in 0..n {
                let (re, im) = (real_block[(row, column)], imag_block[(row, column)]);
                // (re + i·im)(cos + i·sin)
                folded[(row, column)] += c64::new(re * cos - im * sin, re * sin + im * cos);
            }
        }
    }
    folded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> crate::calculator::GxtbCalculator {
        crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        )
    }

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

    /// THE COMPLEX-PHASE GATE — the one the ±1 tests below structurally
    /// cannot be: on a `[2,1,1]` torus every phase is real, so a conjugation
    /// error (`e^{+iq·T}` ↔ `e^{−iq·T}`, trap 2's "half of them silently take
    /// the conjugate") is invisible there, exactly as the Nyquist
    /// phase-assignment bug was invisible at commensurate q until an off-grid
    /// probe existed.
    ///
    /// The identity used is the INVERSE transform. Phasing over a `[4,1,1]`
    /// torus and averaging back must return the individual columns:
    ///
    /// ```text
    ///   (1/N) Σ_{q ∈ grid} e^{−i q·T'} ∂F/∂u(q) = F_R[(T', κ, β)]
    /// ```
    ///
    /// It is exact (orthogonality of the grid characters), it uses q = ¼ and
    /// ¾ where the phases are `∓i`, and it is sensitive to the sign of the
    /// exponent: conjugating the forward phase maps the recovered column
    /// `T' → −T'`, which on a 4-cell torus swaps the Δ=1 and Δ=3 columns —
    /// two DIFFERENT matrices here, so the identity fails loudly. The blocks
    /// are also checked to be genuinely complex at q = ¼, or the probe would
    /// be re-testing the real case.
    ///
    /// Tolerance is floating-point accumulation over 4 phased sums of the
    /// same numbers: 1e-11 against block entries of order 1e-2 Eh/bohr.
    #[test]
    #[ignore = "runtime: a [4,1,1] supercell SCF plus its 24 F_R columns; run explicitly for the phase-convention gate"]
    fn the_phased_perturbation_inverts_on_a_complex_phase_torus() {
        let calc = calculator();
        let primitive = nacl();
        let replication = [4usize, 1, 1];
        let cells = 4usize;
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let fock_columns = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &calc,
            &supercell.molecule,
            &options,
            &generated,
            &density,
        )
        .expect("F_R columns");
        let overlap_columns = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let (_, _, translations) =
            crate::integrals::kpoint_realspace_blocks(&generated, &supercell.molecule, replication)
                .expect("blocks");
        let supercell_vectors = *supercell.molecule.cell().expect("cell").vectors();
        let mut primitive_vectors = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                primitive_vectors[axis][component] =
                    supercell_vectors[axis][component] / replication[axis] as f64;
            }
        }
        let reciprocal = *Lattice::new(primitive_vectors)
            .expect("primitive lattice")
            .reciprocal();
        let nao_primitive = generated.overlap.nrows() / cells;
        let nat = primitive.len();

        let built: Vec<PhononPerturbation> = (0..cells)
            .map(|index| {
                phased_perturbation(
                    &fock_columns,
                    &overlap_columns,
                    &translations,
                    &reciprocal,
                    nat,
                    nao_primitive,
                    0,
                    0,
                    [index as f64 / cells as f64, 0.0, 0.0],
                )
                .expect("phased perturbation")
            })
            .collect();

        // q = ¼ must be genuinely complex, or this probe degenerates into the
        // real-phase case it exists to escape.
        let quarter_imaginary = built[1].imaginary_magnitude();
        assert!(
            quarter_imaginary > 1.0e-4,
            "the q = ¼ perturbation is real ({quarter_imaginary:.3e}) — the complex \
             phase never entered, so this gate would prove nothing"
        );

        // Inverse transform back to each column, for every cell offset.
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut worst = 0.0f64;
        let mut magnitude = 0.0f64;
        for target_cell in 0..cells {
            // Reference: the home-row blocks of the column that displaces the
            // `target_cell` image of atom 0 along x.
            let column = &fock_columns[3 * (target_cell * nat)];
            for block_cell in 0..cells {
                let offset = block_cell * nao_primitive;
                for row in 0..nao_primitive {
                    for col in 0..nao_primitive {
                        let mut recovered_real = 0.0;
                        let mut recovered_imag = 0.0;
                        for (index, perturbation) in built.iter().enumerate() {
                            let angle = -two_pi * index as f64 * target_cell as f64 / cells as f64;
                            let (sin, cos) = angle.sin_cos();
                            let (real, imag) = perturbation.fock_block(block_cell).expect("block");
                            let (re, im) = (real[(row, col)], imag[(row, col)]);
                            recovered_real += (re * cos - im * sin) / cells as f64;
                            recovered_imag += (re * sin + im * cos) / cells as f64;
                        }
                        let reference = column[(row, offset + col)];
                        worst = worst
                            .max((recovered_real - reference).abs())
                            .max(recovered_imag.abs());
                        magnitude = magnitude.max(reference.abs());
                    }
                }
            }
        }
        eprintln!(
            "DFPT phase-inversion gate: worst |Δ| = {worst:.3e} (column magnitude \
             {magnitude:.3e}, q=¼ imaginary part {quarter_imaginary:.3e})"
        );
        assert!(
            magnitude > 1.0e-4,
            "the reference columns vanished ({magnitude:.3e}) — vacuous probe"
        );
        assert!(
            worst < 1.0e-11,
            "the phased perturbation does not invert back to its columns: worst \
             |Δ| = {worst:.3e} — a conjugated or misassigned phase"
        );
    }

    /// THE STAGE-2 GATE, in two halves that together pin the phase algebra:
    ///
    /// 1. **`q = 0` collapse.** Every phase is 1, so the phased sum must be
    ///    REAL (imaginary part exactly zero, not merely small) and its home
    ///    block must equal the plain sum of the supercell columns' home
    ///    blocks. That is the Γ perturbation the validated `q = 0` Hessian
    ///    uses, so a sign or ordering error in the phase-sum shows up here.
    /// 2. **`q = ½` structure.** With `e^{iq·T} = ±1` on this torus the sum
    ///    is still real, but with the OPPOSITE relative sign between the two
    ///    images — so its home block must equal the DIFFERENCE of the same
    ///    two column blocks. Two independent linear combinations of the same
    ///    inputs: a phase applied to the wrong image, or to the wrong block
    ///    row, cannot satisfy both.
    ///
    /// Tolerance is pure floating-point accumulation (the same numbers added
    /// in a different order), so 1e-12 on entries of order 1e-2 Eh/bohr.
    #[test]
    fn the_phased_perturbation_collapses_correctly_at_real_phases() {
        let calc = calculator();
        let primitive = nacl();
        let replication = [2usize, 1, 1];
        let supercell =
            crate::phonon::supercell::build_supercell(&primitive, replication).expect("supercell");
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calc
            .generate_scf_state(&supercell.molecule, options.clone())
            .expect("supercell SCF");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let fock_columns = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &calc,
            &supercell.molecule,
            &options,
            &generated,
            &density,
        )
        .expect("F_R columns");
        let overlap_columns = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();

        let (_, _, translations) =
            crate::integrals::kpoint_realspace_blocks(&generated, &supercell.molecule, replication)
                .expect("blocks");
        let supercell_vectors = *supercell.molecule.cell().expect("cell").vectors();
        let mut primitive_vectors = [[0.0f64; 3]; 3];
        for axis in 0..3 {
            for component in 0..3 {
                primitive_vectors[axis][component] =
                    supercell_vectors[axis][component] / replication[axis] as f64;
            }
        }
        let reciprocal = *Lattice::new(primitive_vectors)
            .expect("primitive lattice")
            .reciprocal();
        let nao_primitive = generated.overlap.nrows() / 2;

        let build = |q: [f64; 3]| -> PhononPerturbation {
            phased_perturbation(
                &fock_columns,
                &overlap_columns,
                &translations,
                &reciprocal,
                primitive.len(),
                nao_primitive,
                0,
                0,
                q,
            )
            .expect("phased perturbation")
        };
        let gamma = build([0.0, 0.0, 0.0]);
        let zone_boundary = build([0.5, 0.0, 0.0]);

        // Both q have real phases on this torus, so neither may carry an
        // imaginary part at all.
        assert!(
            gamma.imaginary_magnitude() < 1.0e-14,
            "the Γ perturbation is not real: {:.3e}",
            gamma.imaginary_magnitude()
        );
        assert!(
            zone_boundary.imaginary_magnitude() < 1.0e-14,
            "the q = ½ perturbation is not real on a ±1 torus: {:.3e}",
            zone_boundary.imaginary_magnitude()
        );

        // Reference combinations, built directly from the columns.
        let home_of = |coordinate: usize| -> Matrix {
            let column = &fock_columns[coordinate];
            let mut block = Matrix::zeros(nao_primitive, nao_primitive);
            for row in 0..nao_primitive {
                for col in 0..nao_primitive {
                    block[(row, col)] = column[(row, col)];
                }
            }
            block
        };
        // Cell-major DOF: atom 0 of cell 0 is coordinate 0, of cell 1 is
        // 3·(1·2 + 0) = 6.
        let cell0 = home_of(0);
        let cell1 = home_of(6);
        let mut sum_worst = 0.0f64;
        let mut difference_worst = 0.0f64;
        let mut magnitude = 0.0f64;
        let gamma_home = gamma.home_fock_real().expect("home block");
        let boundary_home = zone_boundary.home_fock_real().expect("home block");
        for row in 0..nao_primitive {
            for column in 0..nao_primitive {
                let sum = cell0[(row, column)] + cell1[(row, column)];
                let difference = cell0[(row, column)] - cell1[(row, column)];
                sum_worst = sum_worst.max((gamma_home[(row, column)] - sum).abs());
                difference_worst =
                    difference_worst.max((boundary_home[(row, column)] - difference).abs());
                magnitude = magnitude.max(sum.abs()).max(difference.abs());
            }
        }
        eprintln!(
            "DFPT perturbation gate: Γ sum deviation {sum_worst:.3e}, q=½ difference \
             deviation {difference_worst:.3e} (block magnitude {magnitude:.3e})"
        );
        assert!(
            magnitude > 1.0e-4,
            "the perturbation blocks vanished ({magnitude:.3e}) — vacuous probe"
        );
        assert!(
            sum_worst < 1.0e-12,
            "the Γ phased sum is not the plain column sum: {sum_worst:.3e}"
        );
        assert!(
            difference_worst < 1.0e-12,
            "the q = ½ phased sum is not the column difference: {difference_worst:.3e}"
        );
    }
}
