// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The AES Hessian of a cell at fixed density, by the chain rule through the
//! atomic moments.
//!
//! The AES energy `E(R, z) = ½ zᵀ K(R) z` depends on the geometry through the
//! pair kernels `K` and through the moments `z = (q, S_μ μ, Θ)`, where the
//! dipole carries its coordination-dependent scale `S_μ`. With `w = K z`,
//!
//! ```text
//!   ∂²E = ∂²_R E|_z + (∂_R w)ᵀ ∂z + ∂zᵀ (∂_R w) + ∂zᵀ K ∂z + w · ∂²z.
//! ```
//!
//! `∂z` is the first derivative that the forces use as well. `∂_R` acts on one
//! atom pair at a time ([`aes_periodic_pair_motions`]), `K` is the tensor of the
//! SCF ([`AesLatticeInteraction`]), and `w · ∂²z` is one contraction per shell
//! pair ([`moment_second_derivatives`]). The same matrix from Taylor series of
//! the whole energy, one per atom pair, is
//! [`crate::response::strain_frozen::aes_cartesian_hessian_jet`].

use crate::error::Result;
use crate::formula::multipole::{AesPairMotion, aes_periodic_pair_motions};
use crate::formula::multipole::lattice_tensors::{self, AesLatticeInteraction};
use crate::formula::{
    AesAtomicMultipolePotential, AesAtomicMultipoles, AesMultipoleDerivative,
};
use crate::hessian::moment::{AES_MOMENT_COMPONENTS, aes_component_power_weights};
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::integrals::pair_curvature::moment_second_derivatives;
use crate::integrals::{GeneratedScfOptions, ShellBasis};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

const N: usize = AES_MOMENT_COMPONENTS;
/// The elements of the packed quadrupole.
const QUADRUPOLE: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

fn pack_moments(charge: f64, dipole: [f64; 3], quadrupole: &[[f64; 3]; 3]) -> [f64; N] {
    let mut out = [0.0; N];
    out[0] = charge;
    out[1..4].copy_from_slice(&dipole);
    for (value, (a, b)) in out[4..].iter_mut().zip(QUADRUPOLE) {
        *value = 0.5 * (quadrupole[a][b] + quadrupole[b][a]);
    }
    out
}

/// The dual of [`pack_moments`]: an off-diagonal element stands for two.
fn pack_potential(charge: f64, dipole: [f64; 3], quadrupole: &[[f64; 3]; 3]) -> [f64; N] {
    let mut out = pack_moments(charge, dipole, quadrupole);
    for (value, (a, b)) in out[4..].iter_mut().zip(QUADRUPOLE) {
        if a != b {
            *value *= 2.0;
        }
    }
    out
}

/// The dipole scales with their first and second derivatives; both vanish for
/// an atom whose scale is fixed.
struct DipoleScales {
    values: Vec<f64>,
    first: Vec<Vec<f64>>,
    second: Vec<Option<Matrix>>,
}

impl DipoleScales {
    fn new(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        multipoles: &AesAtomicMultipoles,
        curvature: bool,
    ) -> Result<Self> {
        let (nat, ndof) = (molecule.len(), 3 * molecule.len());
        let mut out = Self {
            values: vec![1.0; nat],
            first: vec![vec![0.0; ndof]; nat],
            second: vec![None; nat],
        };
        let Some(values) = &multipoles.dipole_kernel_scale else {
            return Ok(out);
        };
        out.values.clone_from(values);
        if crate::diagnostics::flag("DIAG_AES_NO_SMU") {
            return Ok(out);
        }
        let shifts = options.nn_shift_view();
        let slopes = crate::integrals::build_aes_multipole_parameters(
            molecule,
            &parameters.gxtb_with_shifts(shifts),
        )?
        .dipole_scales;
        let cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters, molecule, shifts,
        )?;
        for atom in 0..nat {
            // S = 1 + k (√(CN + 10⁻¹²) − 10⁻⁶).
            let k = slopes[atom];
            if k == 0.0 {
                continue;
            }
            let root = (cn.values[atom] + 1.0e-12).sqrt();
            let (slope, bend) = (0.5 * k / root, -0.25 * k / (root * root * root));
            let first: Vec<f64> = cn.derivatives[atom].iter().flatten().copied().collect();
            out.first[atom] = first.iter().map(|value| slope * value).collect();
            if !curvature {
                continue;
            }
            let mut second = Matrix::zeros(ndof, ndof);
            crate::hessian::analytic::coordination_number_atom_hessian_with_shifts(
                molecule,
                parameters,
                shifts,
                atom,
                &mut second,
            )?;
            for a in 0..ndof {
                for b in 0..ndof {
                    second[(a, b)] = slope * second[(a, b)] + bend * first[a] * first[b];
                }
            }
            out.second[atom] = Some(second);
        }
        Ok(out)
    }
}

/// The moments `z` with their scaled dipoles, and `K`, which then carries no
/// scale of its own.
struct ScaledMoments {
    positions: Vec<[f64; 3]>,
    moments: AesAtomicMultipoles,
    interaction: AesLatticeInteraction,
}

impl ScaledMoments {
    fn new(
        molecule: &Molecule,
        cell: &crate::periodic::Lattice,
        multipoles: &AesAtomicMultipoles,
        scales: &DipoleScales,
    ) -> Result<Self> {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let mut moments = multipoles.clone();
        moments.dipole_kernel_scale = None;
        for (dipole, scale) in moments.dipoles.iter_mut().zip(&scales.values) {
            *dipole = dipole.map(|value| scale * value);
        }
        let interaction = AesLatticeInteraction::new(&positions, &moments, cell)?;
        Ok(Self { positions, moments, interaction })
    }

    /// `∂z/∂R_dof` in `out`.
    fn derivative(
        &self,
        multipoles: &AesAtomicMultipoles,
        derivative: &AesMultipoleDerivative,
        scales: &DipoleScales,
        dof: usize,
        out: &mut AesAtomicMultipoles,
    ) {
        for atom in 0..self.positions.len() {
            out.charges[atom] = derivative.charges[atom];
            for axis in 0..3 {
                out.dipoles[atom][axis] = scales.values[atom] * derivative.dipoles[atom][axis]
                    + scales.first[atom][dof] * multipoles.dipoles[atom][axis];
                for other in 0..3 {
                    out.quadrupoles[atom][axis][other] = 0.5
                        * (derivative.quadrupoles[atom][axis][other]
                            + derivative.quadrupoles[atom][other][axis]);
                }
            }
        }
    }
}

/// The derivatives of the AES potentials `V = ∂E/∂(q, μ, Θ)` by the coordinates,
/// the moments moving along.
pub(crate) struct AesPotentialDerivatives {
    scales: DipoleScales,
    scaled: ScaledMoments,
    motions: Vec<AesPairMotion>,
    /// The dipole part of `w = K z`.
    field: Vec<[f64; 3]>,
}

impl AesPotentialDerivatives {
    /// `None` where a diagnostic asks for a kernel that the tensors do not have.
    pub(crate) fn new(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        multipoles: &AesAtomicMultipoles,
    ) -> Result<Option<Self>> {
        let Some(cell) = molecule.cell() else {
            return Ok(None);
        };
        if crate::integrals::image_folds::general_route_requested()
            || !lattice_tensors::supports(multipoles)
        {
            return Ok(None);
        }
        let scales = DipoleScales::new(parameters, molecule, options, multipoles, false)?;
        let scaled = ScaledMoments::new(molecule, cell, multipoles, &scales)?;
        let field = scaled.interaction.potential(&scaled.moments)?.dipole_potential;
        let motions = aes_periodic_pair_motions(&scaled.positions, &scaled.moments, cell)?;
        Ok(Some(Self { scales, scaled, motions, field }))
    }

    /// `∂V/∂R_dof` for the moments of [`Self::new`] and their `derivative` by
    /// this coordinate. The energy of the result is not set.
    pub(crate) fn component(
        &self,
        multipoles: &AesAtomicMultipoles,
        derivative: &AesMultipoleDerivative,
        dof: usize,
    ) -> Result<AesAtomicMultipolePotential> {
        let mut moved = self.scaled.moments.clone();
        self.scaled.derivative(multipoles, derivative, &self.scales, dof, &mut moved);
        let mut out = self.scaled.interaction.potential(&moved)?;
        out.energy = 0.0;
        let (atom, axis) = (dof / 3, dof % 3);
        for motion in &self.motions {
            let sign = match motion.atoms {
                [i, _] if i == atom => 1.0,
                [_, j] if j == atom => -1.0,
                _ => continue,
            };
            for (&target, by_axis) in motion.atoms.iter().zip(&motion.potentials) {
                let (charge, dipole, quadrupole) = &by_axis[axis];
                out.charge_potential[target] += sign * charge;
                for a in 0..3 {
                    out.dipole_potential[target][a] += sign * dipole[a];
                    for b in 0..3 {
                        out.quadrupole_potential[target][a][b] += sign * quadrupole[a][b];
                    }
                }
            }
        }
        // V_μ = S w_μ.
        for (target, dipole) in out.dipole_potential.iter_mut().enumerate() {
            for (value, field) in dipole.iter_mut().zip(self.field[target]) {
                *value = self.scales.values[target] * *value + self.scales.first[target][dof] * field;
            }
        }
        Ok(out)
    }
}

/// The AES Hessian at the fixed total `density`, from its moments and their
/// first derivatives. `None` where a diagnostic asks for a kernel or an
/// integral route that this one does not have.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_periodic_hessian(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    context: &RawOverlapHessianContext,
    density: &Matrix,
    multipoles: &AesAtomicMultipoles,
    derivatives: &[AesMultipoleDerivative],
) -> Result<Option<Matrix>> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let Some(cell) = molecule.cell() else {
        return Ok(None);
    };
    if crate::integrals::image_folds::general_route_requested()
        || crate::diagnostics::flag("DIAG_AES_MOMENT_DIPSCALE")
        || derivatives.len() != ndof
        || !lattice_tensors::supports(multipoles)
    {
        return Ok(None);
    }
    let _scope = crate::profiler::profile_scope("hessian.periodic.aes");
    let scales = DipoleScales::new(parameters, molecule, options, multipoles, true)?;
    let scaled = ScaledMoments::new(molecule, cell, multipoles, &scales)?;
    let ScaledMoments { positions, moments, interaction } = &scaled;
    let potential = interaction.potential(moments)?;
    let mut first = Matrix::zeros(N * nat, ndof);
    let mut coupled = Matrix::zeros(N * nat, ndof);
    let mut set = moments.clone();
    for (dof, derivative) in derivatives.iter().enumerate() {
        scaled.derivative(multipoles, derivative, &scales, dof, &mut set);
        for atom in 0..nat {
            let packed =
                pack_moments(set.charges[atom], set.dipoles[atom], &set.quadrupoles[atom]);
            for (k, value) in packed.iter().enumerate() {
                first[(N * atom + k, dof)] = *value;
            }
        }
        let response = interaction.potential(&set)?;
        for atom in 0..nat {
            let packed = pack_potential(
                response.charge_potential[atom],
                response.dipole_potential[atom],
                &response.quadrupole_potential[atom],
            );
            for (k, value) in packed.iter().enumerate() {
                coupled[(N * atom + k, dof)] = 0.5 * value;
            }
        }
    }

    // The pair kernels: ∂²_R E, and ∂_R w next to ½ K ∂z.
    let mut hessian = Matrix::zeros(ndof, ndof);
    for motion in aes_periodic_pair_motions(positions, moments, cell)? {
        let [i, j] = motion.atoms;
        for (atom, sign) in [(i, 1.0), (j, -1.0)] {
            for (other, sign) in [(i, sign), (j, -sign)] {
                for a in 0..3 {
                    for b in 0..3 {
                        hessian[(3 * atom + a, 3 * other + b)] += sign * motion.energy[a][b];
                    }
                }
            }
            for (target, by_axis) in motion.atoms.iter().zip(&motion.potentials) {
                for (axis, (charge, dipole, quadrupole)) in by_axis.iter().enumerate() {
                    let packed = pack_potential(*charge, *dipole, quadrupole);
                    for (k, value) in packed.iter().enumerate() {
                        coupled[(N * target + k, 3 * atom + axis)] += sign * value;
                    }
                }
            }
        }
    }
    let half = first.transpose().mul(&coupled)?;
    hessian.add_assign(&half)?;
    hessian.add_assign(&half.transpose())?;

    // w · ∂²z: the scales, then the integrals.
    let mut operators = Vec::with_capacity(nat);
    for atom in 0..nat {
        let field = potential.dipole_potential[atom];
        if let Some(second) = &scales.second[atom] {
            let weight: f64 = field.iter().zip(multipoles.dipoles[atom]).map(|(w, m)| w * m).sum();
            hessian.add_scaled_assign(second, weight)?;
            let slope = &scales.first[atom];
            let moved: Vec<f64> = derivatives
                .iter()
                .map(|d| field.iter().zip(d.dipoles[atom]).map(|(w, m)| w * m).sum())
                .collect();
            for a in 0..ndof {
                for b in 0..ndof {
                    hessian[(a, b)] += moved[a] * slope[b] + slope[a] * moved[b];
                }
            }
        }
        operators.push(
            aes_component_power_weights(&pack_potential(
                potential.charge_potential[atom],
                field.map(|value| scales.values[atom] * value),
                &potential.quadrupole_potential[atom],
            ))
            .to_vec(),
        );
    }
    let shells = context.shells();
    let cutoff = crate::integrals::aes_moment_image_cutoff(shells);
    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let displacements = |left: &ShellBasis, right: &ShellBasis| {
        crate::integrals::aes_moment_displacements(left, right, &images, cutoff)
    };
    let Some(integrals) = moment_second_derivatives(
        shells,
        nat,
        density,
        &operators,
        context.drivers(),
        displacements,
    )?
    else {
        return Ok(None);
    };
    hessian.add_assign(&integrals)?;
    Ok(Some(hessian))
}
