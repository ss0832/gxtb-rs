// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Per-term parameter bundles: first-order switch, H0 anisotropy inputs, AES multipole parameters.

use super::*;

/// Cutoff (bohr) for the H0-anisotropy atom-field lattice sum. ONE
/// definition shared by the value, Cartesian-derivative and strain
/// builders (they must enumerate the same images; see the strain
/// builder's enumeration-identity note).
pub(crate) const H0_ANISOTROPY_FIELD_CUTOFF: f64 = 40.0;

#[derive(Clone, Copy, Debug)]
pub struct FirstOrderSwitchParameters {
    pub kdis: f64,
    pub kx: f64,
    pub ks: f64,
}

impl PartialEq for FirstOrderSwitchParameters {
    fn eq(&self, other: &Self) -> bool {
        // A NaN marks a parameter to be read from the parameter table.
        [self.kdis, self.kx, self.ks]
            .into_iter()
            .zip([other.kdis, other.kx, other.ks])
            .all(|(left, right)| left == right || (left.is_nan() && right.is_nan()))
    }
}

impl Default for FirstOrderSwitchParameters {
    fn default() -> Self {
        Self {
            kdis: f64::NAN,
            kx: f64::NAN,
            ks: f64::NAN,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedH0AnisotropyInput {
    pub matrix: Matrix,
    pub derivatives: Vec<Matrix>,
}

impl GeneratedH0AnisotropyInput {
    pub fn new(matrix: Matrix) -> Self {
        Self {
            matrix,
            derivatives: Vec::new(),
        }
    }

    pub fn with_derivatives(matrix: Matrix, derivatives: Vec<Matrix>) -> Self {
        Self {
            matrix,
            derivatives,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedH0AnisotropyPairParameters {
    pub dipole_scales: Matrix,
    pub reference_distances: Matrix,
    pub alpha: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedAesMultipoleParameters {
    pub dipole_scales: Vec<f64>,
    pub radii: Vec<f64>,
    pub pair_radii: Vec<f64>,
    pub damping: crate::formula::MultipoleDamping,
    /// Per-atom AES dipole-leg kernel scale S_mu(A) (reference spec V132, ptrace-
    /// confirmed to 1e-11): S_mu(A) = 1 + pa_aes_dip_scale(Z_A) * (sqrt(CN_A +
    /// 1e-12) - 1e-6), CN_A = general g-xTB erf coordination number. This is the
    /// source of the reference implementation AES VDP target-asymmetry (H<-O / O<-H ~ S_mu(H)/S_mu(O)),
    /// NOT a global amplitude. Applied to the kernel's dipole leg, NOT the moment.
    pub dipole_kernel_scale: Vec<f64>,
}

/// Build the AES/g-xTB multipole parameter bundle from the reference-aligned
/// Coulomb-multipole path.  This intentionally does not use H0 multipole or
/// H0 anisotropy parameters: AES is constructed from the g-xTB multipole model
/// using `pa_aes_dip_scale` and VdW pair radii.
pub fn build_aes_multipole_parameters(
    molecule: &Molecule,
    parameters: &GxtbParameterView<'_>,
) -> Result<GeneratedAesMultipoleParameters> {
    parameters.validate_aes_integral_tables()?;
    let nat = molecule.len();
    let mut dipole_scales = Vec::with_capacity(nat);
    let mut radii = Vec::with_capacity(nat);
    let mut pair_radii = vec![0.0; nat * nat];

    // AES damping (Eq 117): R0 reference distance. The reference implementation's AES Fock is LARGE
    // at O-H (reference-derived vdp/vqp, see memory aes-fock-reference-vdp-vqp), i.e. NOT
    // heavily damped, matching the angstrom value of `aes_multipole_pair_radius`
    // used directly against R(bohr). Converting R0 to bohr over-damps the AES Fock
    // by up to ~1000x (a cancellation regression), so the angstrom value is the
    // default. DIAG_AES_R0_BOHR is kept only for A/B testing.
    let r0_scale = if crate::diagnostics::flag("DIAG_AES_R0_BOHR") {
        crate::molecule::BOHR_PER_ANGSTROM
    } else {
        1.0
    };
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        dipole_scales.push(parameters.aes_dip_scale_for_atom(z, atom_index)?);
        radii.push(0.5 * parameters.aes_multipole_pair_radius(z, z)? * r0_scale);
    }

    for i in 0..nat {
        let zi = molecule.atoms()[i].atomic_number;
        for j in 0..nat {
            let zj = molecule.atoms()[j].atomic_number;
            pair_radii[i * nat + j] = parameters.aes_multipole_pair_radius(zi, zj)? * r0_scale;
        }
    }

    Ok(GeneratedAesMultipoleParameters {
        dipole_scales,
        radii,
        pair_radii,
        damping: parameters.aes_multipole_damping()?,
        // S_mu(A) is filled by the caller (needs the general g-xTB CN); empty = legacy
        // symmetric AES. See aes_dipole_kernel_scale_from_cn + the SCF setup.
        dipole_kernel_scale: Vec::new(),
    })
}

/// V132 reference spec: per-atom AES dipole-leg kernel scale from the general g-xTB CN.
/// S_mu(A) = 1 + pa_aes_dip_scale(Z_A) * (sqrt(CN_A + 1e-12) - 1e-6).
pub fn aes_dipole_kernel_scale_from_cn(dipole_scales: &[f64], cn: &[f64]) -> Vec<f64> {
    // Per-atom AES dipole-leg kernel scale S_mu(A) = 1 + pa_aes_dip_scale(Z_A) *
    // (sqrt(CN_A + 1e-12) - 1e-6), CN_A = general g-xTB erf CN (V128/V132).
    //
    // ★ REFERENCE-VALIDATED (do NOT remove): with S_mu ON, rust's AES energy evaluated
    // on the reference implementation's converged water density (DIAG_SCF_STEP_FROM=pconv) is
    // 0.0032168059 vs the reference-derived reference 0.0032168 — a ~6e-9 match. WITHOUT it
    // the AES formula on the same density is 0.0023898 (26% too small). A V162 attempt
    // to drop S_mu (as "non-SI") was a COMPENSATING-ERROR mistake: it improved the
    // converged Mulliken charge by ~0.01 e but that was offsetting a separate
    // under-polarization, NOT fixing the AES — the clean same-density (ρ_bin) test
    // shows S_mu is reference-exact and removing it breaks the AES by 8e-4. The SI lists
    // only the 8 global damping params, but the reference implementation DOES apply this per-element
    // dipole-leg scale (the SI is incomplete here, like the MFX gamma). DIAG_AES_NO_SMU
    // disables it for A/B study ONLY (it makes the AES wrong; never default-off).
    if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
        return vec![1.0; dipole_scales.len()];
    }
    dipole_scales
        .iter()
        .zip(cn.iter())
        .map(|(&scale, &c)| 1.0 + scale * ((c + 1.0e-12).sqrt() - 1.0e-6))
        .collect()
}

/// Build the atom-pair parameters consumed by H0 anisotropy.
///
/// Pair dipole scales are arithmetic averages of `pa_h0_dip_scale`, the
/// `r0` reference distances follow the packed vdW pair-radius table, and
/// `alpha` is the scalar `pa_h0_anisotropy_alpha[0] = 1.5`.
pub fn build_h0_anisotropy_pair_parameters(
    molecule: &Molecule,
    parameters: &GxtbParameterView<'_>,
) -> Result<GeneratedH0AnisotropyPairParameters> {
    let natoms = molecule.len();
    let mut dipole_scales = Matrix::zeros(natoms, natoms);
    let mut reference_distances = Matrix::zeros(natoms, natoms);
    let alpha = parameters.h0_anisotropy_alpha()?;

    for i in 0..natoms {
        let zi = molecule.atoms()[i].atomic_number;
        for j in 0..natoms {
            let zj = molecule.atoms()[j].atomic_number;
            dipole_scales[(i, j)] = parameters.h0_anisotropy_dipole_scale_pair(zi, zj)?;
            reference_distances[(i, j)] = parameters.h0_anisotropy_reference_distance(zi, zj)?;
        }
    }

    Ok(GeneratedH0AnisotropyPairParameters {
        dipole_scales,
        reference_distances,
        alpha,
    })
}

pub(crate) fn build_h0_anisotropy_atom_fields(
    molecule: &Molecule,
    pair_parameters: &GeneratedH0AnisotropyPairParameters,
) -> Result<Vec<[f64; 3]>> {
    let atoms = molecule.atoms();
    let mut fields = vec![[0.0; 3]; atoms.len()];

    // Periodic branch (PBC Phase 6): the anisotropy field is an erf-switched
    // Gaussian-decaying pair vector — a plain image sum (self-images cancel
    // pairwise by parity but are kept for loop uniformity). 40 bohr is far
    // beyond the switch-off for every element pair.
    if let Some(cell) = molecule.cell() {
        let positions: Vec<[f64; 3]> = atoms.iter().map(|atom| atom.position).collect();
        let images = crate::periodic::lattice_translations_within(
            cell,
            H0_ANISOTROPY_FIELD_CUTOFF,
            crate::periodic::neighbors::pair_margin_positions(cell, &positions),
        )?;
        for image in &images {
            let t = image.translation;
            for center in 0..atoms.len() {
                for source in 0..atoms.len() {
                    if image.is_home() && center == source {
                        continue;
                    }
                    let base = molecule.displacement(center, source);
                    let displacement = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                    let r2: f64 = displacement.iter().map(|x| x * x).sum();
                    if r2 <= 1.0e-24 || r2.sqrt() > H0_ANISOTROPY_FIELD_CUTOFF {
                        continue;
                    }
                    let field = h0_anisotropy_dipole_field(
                        displacement,
                        pair_parameters.dipole_scales[(center, source)],
                        pair_parameters.reference_distances[(center, source)],
                        pair_parameters.alpha,
                    )
                    .value;
                    for axis in 0..3 {
                        fields[center][axis] -= field[axis];
                    }
                }
            }
        }
        return Ok(fields);
    }

    for center in 0..atoms.len() {
        for source in 0..atoms.len() {
            if center == source {
                continue;
            }
            let displacement = molecule.displacement(center, source);
            let field = h0_anisotropy_dipole_field(
                displacement,
                pair_parameters.dipole_scales[(center, source)],
                pair_parameters.reference_distances[(center, source)],
                pair_parameters.alpha,
            )
            .value;
            for axis in 0..3 {
                fields[center][axis] -= field[axis];
            }
        }
    }
    Ok(fields)
}

/// STRAIN derivatives of the periodic H0-anisotropy per-atom fields (the analytic H0-anisotropy strain):
/// `out[atom][field_axis][α][β] = ∂F_atom[field_axis]/∂ε_αβ`. The affine cell
/// strain moves every pair/image displacement `δ → (1+ε)·δ` (atom positions AND
/// lattice translations), so each pair contributes the virial contraction
/// `−(∂f_ax/∂δ_α)·δ_β` of the SAME production pair-field derivative the
/// Cartesian builder uses ([`build_h0_anisotropy_atom_field_derivatives`]).
///
/// Self-pairs (`center == source`, any image): the pair field is ODD in the
/// displacement and affine strain preserves the `±T` image parity, so the `+T`
/// and `−T` contributions cancel exactly in the field VALUE at every strained
/// geometry (which is why the value loop may keep them) — their strain
/// derivative is identically zero and they are skipped here, mirroring the
/// Cartesian derivative builder.
pub(crate) fn build_h0_anisotropy_atom_field_strain_derivatives(
    molecule: &Molecule,
    pair_parameters: &GeneratedH0AnisotropyPairParameters,
) -> Result<Vec<[[[f64; 3]; 3]; 3]>> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "H0-anisotropy field strain derivatives require a periodic cell".to_string(),
        )
    })?;
    let atoms = molecule.atoms();
    let positions: Vec<[f64; 3]> = atoms.iter().map(|atom| atom.position).collect();
    let images = crate::periodic::lattice_translations_within(
        cell,
        H0_ANISOTROPY_FIELD_CUTOFF,
        crate::periodic::neighbors::pair_margin_positions(cell, &positions),
    )?;
    let mut strain = vec![[[[0.0; 3]; 3]; 3]; atoms.len()];
    for image in &images {
        let t = image.translation;
        for center in 0..atoms.len() {
            for source in 0..atoms.len() {
                if center == source {
                    continue;
                }
                let base = molecule.displacement(center, source);
                let displacement = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r2: f64 = displacement.iter().map(|x| x * x).sum();
                if r2 <= 1.0e-24 || r2.sqrt() > H0_ANISOTROPY_FIELD_CUTOFF {
                    continue;
                }
                let field = h0_anisotropy_dipole_field(
                    displacement,
                    pair_parameters.dipole_scales[(center, source)],
                    pair_parameters.reference_distances[(center, source)],
                    pair_parameters.alpha,
                );
                // Production value loop applies `fields[center] -= f(δ)`, so the
                // strain chain carries the same minus sign.
                let target = &mut strain[center];
                for field_axis in 0..3 {
                    for alpha in 0..3 {
                        let d = field.deriv_displacement[alpha][field_axis];
                        if d == 0.0 {
                            continue;
                        }
                        for beta in 0..3 {
                            target[field_axis][alpha][beta] -= d * displacement[beta];
                        }
                    }
                }
            }
        }
    }
    Ok(strain)
}

pub(crate) fn build_h0_anisotropy_atom_field_derivatives(
    molecule: &Molecule,
    pair_parameters: &GeneratedH0AnisotropyPairParameters,
) -> Result<Vec<Vec<[f64; 3]>>> {
    let atoms = molecule.atoms();
    let component_count = 3 * atoms.len();
    let mut derivatives = vec![vec![[0.0; 3]; atoms.len()]; component_count];

    // Periodic branch (PBC Phase 7): image sums of the pair-field
    // derivative. Self-image terms (center == source, any T) carry NO
    // derivative — the displacement is the fixed lattice vector, both
    // copies move rigidly — so they are skipped entirely.
    if let Some(cell) = molecule.cell() {
        let positions: Vec<[f64; 3]> = atoms.iter().map(|atom| atom.position).collect();
        let images = crate::periodic::lattice_translations_within(
            cell,
            H0_ANISOTROPY_FIELD_CUTOFF,
            crate::periodic::neighbors::pair_margin_positions(cell, &positions),
        )?;
        for image in &images {
            let t = image.translation;
            for center in 0..atoms.len() {
                for source in 0..atoms.len() {
                    if center == source {
                        continue;
                    }
                    let base = molecule.displacement(center, source);
                    let displacement = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                    let r2: f64 = displacement.iter().map(|x| x * x).sum();
                    if r2 <= 1.0e-24 || r2.sqrt() > H0_ANISOTROPY_FIELD_CUTOFF {
                        continue;
                    }
                    let field = h0_anisotropy_dipole_field(
                        displacement,
                        pair_parameters.dipole_scales[(center, source)],
                        pair_parameters.reference_distances[(center, source)],
                        pair_parameters.alpha,
                    );
                    for moved_atom in [center, source] {
                        for moved_axis in 0..3 {
                            let component = 3 * moved_atom + moved_axis;
                            let sign = if moved_atom == center { 1.0 } else { -1.0 };
                            for field_axis in 0..3 {
                                derivatives[component][center][field_axis] -=
                                    sign * field.deriv_displacement[moved_axis][field_axis];
                            }
                        }
                    }
                }
            }
        }
        return Ok(derivatives);
    }

    for center in 0..atoms.len() {
        for source in 0..atoms.len() {
            if center == source {
                continue;
            }
            let displacement = molecule.displacement(center, source);
            let field = h0_anisotropy_dipole_field(
                displacement,
                pair_parameters.dipole_scales[(center, source)],
                pair_parameters.reference_distances[(center, source)],
                pair_parameters.alpha,
            );
            for moved_atom in [center, source] {
                for moved_axis in 0..3 {
                    let component = 3 * moved_atom + moved_axis;
                    let sign = if moved_atom == center { 1.0 } else { -1.0 };
                    for field_axis in 0..3 {
                        derivatives[component][center][field_axis] -=
                            sign * field.deriv_displacement[moved_axis][field_axis];
                    }
                }
            }
        }
    }
    Ok(derivatives)
}
