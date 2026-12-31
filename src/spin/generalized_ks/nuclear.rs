// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Moving-metric orbital response and relaxed Cartesian Hessian.

use faer::{Mat, Side, c64};

use super::{MolecularGksHessian, MolecularGksResult, StationaryPoint, exchange, invalid, thermal};
use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::hessian::fock_geometry::{analytic_fock_geometry_terms, build_fock_geometry_shared};
use crate::hessian::frozen_total::frozen_density_hessian;
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;
use crate::response::solver::DenseField;
use crate::response::spinor_polarizability::SpinorKernel;
use crate::scf::add_shell_population_potential_to_ao;
use crate::spin::noncollinear::{
    SpinBlockOperator, SpinorOrbitals, density_blocks, noncollinear_spin_energy_and_fock,
    operator_matrix, spatial_operator,
};

pub(super) fn relax(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    reference: MolecularGksResult,
    point: StationaryPoint,
) -> Result<MolecularGksHessian> {
    relax_with_densities(calculator, molecule, reference, point).map(|(hessian, _)| hessian)
}

/// [`relax`] with the total-density response to each nuclear coordinate and,
/// for a molecule, to each field axis.
pub(super) fn relax_with_densities(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    reference: MolecularGksResult,
    point: StationaryPoint,
) -> Result<(MolecularGksHessian, [Vec<Matrix>; 2])> {
    let StationaryPoint {
        mut generated,
        spin_density,
        requested_geometry,
    } = point;
    let state = &generated.electronic_state;
    let options = &generated.scc_options;
    // Generated options carry first derivatives of the internal EEQ-BC
    // charges. The periodic analytic geometry builder distinguishes an
    // explicit charge derivative override from a request for that model.
    let geometry_options = if molecule.cell().is_some() {
        &requested_geometry
    } else {
        options
    };
    let potential = &generated.scc_potential;
    let derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| invalid("the Hessian needs analytic overlap derivatives"))?;
    let nao = potential.overlap.nrows();
    let ndof = 3 * molecule.len();
    if ndof != derivatives.len() {
        return Err(invalid(
            "the Hessian needs one overlap derivative per Cartesian coordinate",
        ));
    }
    let frozen = frozen_density_hessian(calculator, molecule, geometry_options, state, 1.0e-3)?;
    if let Some((_, names)) = frozen.finite_difference_rows() {
        return Err(invalid(format!(
            "nonanalytic frozen Hessian terms: {}",
            names.join(", ")
        )));
    }
    if let Some(term) = frozen
        .pending_terms()
        .find(|term| term.name != "MFX/BOCORR exchange (open-shell SPLIT path)")
    {
        return Err(invalid(format!(
            "missing frozen Hessian contribution: {}",
            term.name
        )));
    }
    let parameters = calculator.parameters();
    let curvature =
        RawOverlapHessianContext::build(parameters, molecule, geometry_options, 1.0e-3)?;
    let mut hessian = frozen.matrix;
    hessian.add_assign(&exchange::hessian_correction(
        parameters,
        molecule,
        &generated,
        state,
        &spin_density,
        &curvature,
    )?)?;
    let mut explicit = exchange::fock_derivatives(&generated, state, &spin_density)?;
    if let (Some(coupling), Some(spin)) = (
        potential.spin_coupling.as_ref(),
        noncollinear_spin_energy_and_fock(potential, &spin_density)?,
    ) {
        let nshell = spin.magnetization.len();
        let ao_shell = &potential.ao_shell;
        let overlap = &potential.overlap;
        let moments = derivatives
            .iter()
            .map(|overlap_derivative| {
                spin_density.shell_magnetization(overlap_derivative, ao_shell, nshell)
            })
            .collect::<Result<Vec<_>>>()?;
        let varied_potentials = moments
            .iter()
            .map(|moment| {
                (0..nshell)
                    .map(|l| {
                        let mut potential = [0.0; 3];
                        for lp in 0..nshell {
                            for (axis, entry) in potential.iter_mut().enumerate() {
                                *entry += coupling[l * nshell + lp] * moment[lp][axis];
                            }
                        }
                        potential
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut d2_overlap_weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                let [l, lp] = [ao_shell[i], ao_shell[j]];
                let spin_density_pauli = [
                    spin_density.ab.re[(i, j)] + spin_density.ba.re[(i, j)],
                    spin_density.ba.im[(i, j)] - spin_density.ab.im[(i, j)],
                    spin_density.aa.re[(i, j)] - spin_density.bb.re[(i, j)],
                ];
                d2_overlap_weight[(i, j)] = spin_density_pauli
                    .iter()
                    .enumerate()
                    .map(|(axis, value)| {
                        0.5 * (spin.potential[l][axis] + spin.potential[lp][axis]) * value
                    })
                    .sum();
            }
        }
        hessian.add_assign(&curvature.contract(&d2_overlap_weight)?)?;
        for (a, first) in derivatives.iter().enumerate() {
            add_spin_operator(&mut explicit[a], &varied_potentials[a], overlap, ao_shell)?;
            add_spin_operator(&mut explicit[a], &spin.potential, first, ao_shell)?;
            for (b, dm) in moments.iter().enumerate() {
                hessian[(a, b)] += varied_potentials[a]
                    .iter()
                    .zip(dm)
                    .map(|(v, dm)| (0..3).map(|axis| v[axis] * dm[axis]).sum::<f64>())
                    .sum::<f64>();
            }
        }
    }
    let charge = spin_density.charge_density()?;
    let shared = build_fock_geometry_shared(calculator, molecule, geometry_options, &generated)?;
    for (coordinate, target) in explicit.iter_mut().enumerate() {
        for (name, matrix) in analytic_fock_geometry_terms(
            calculator,
            molecule,
            geometry_options,
            &generated,
            &charge,
            coordinate,
            shared.as_ref(),
        )? {
            if name == "exchange.direct" || name == "exchange.vsh" {
                continue;
            }
            target.aa.re.add_assign(&matrix)?;
            target.bb.re.add_assign(&matrix)?;
        }
    }
    // A uniform field is a perturbation of the same response with a fixed
    // metric: the polarizability and the polar tensors come with the Hessian.
    let fields = if molecule.cell().is_none() { 3 } else { 0 };
    let mut explicit: Vec<_> = explicit.iter().map(operator_matrix).collect();
    for axis in 0..fields {
        let mut direction = [0.0; 3];
        direction[axis] = 1.0;
        explicit.push(spatial_operator(
            &generated.scc_potential.field_coupling_fock(direction)?,
        ));
    }
    let state = &generated.electronic_state;
    let kernel =
        SpinorKernel::covariant(&mut generated.scc_potential, options, state, &spin_density)?;
    let kernel_action = |density: &Mat<c64>| -> Result<Mat<c64>> {
        Ok(operator_matrix(&kernel.apply(
            &generated.scc_potential,
            &density_blocks(density),
        )?))
    };
    let metric = spatial_operator(&generated.overlap);
    let derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| invalid("the Hessian needs analytic overlap derivatives"))?;
    let mut metric_derivatives: Vec<_> = derivatives.iter().map(spatial_operator).collect();
    metric_derivatives.resize_with(ndof + fields, || Mat::zeros(2 * nao, 2 * nao));
    let mut response = Matrix::zeros(ndof + fields, ndof + fields);
    let mut densities = Vec::with_capacity(ndof + fields);
    let spin_rotation_symmetry = reference
        .spin_orbit
        .as_ref()
        .is_none_or(|soc| soc.max_abs == 0.0);
    let mut response_residual = 0.0_f64;
    let spin_rotation_nullity;
    let mut smallest_orbital_curvature = None;
    let mut thermal_stability_floor = None;
    if reference.spinor.thermal.is_some() {
        (
            response_residual,
            spin_rotation_nullity,
            thermal_stability_floor,
        ) = thermal::add_response(
            &mut response,
            &mut |density| densities.push(charge_part(density)),
            &reference.spinor,
            &metric,
            &metric_derivatives,
            &explicit,
            &kernel_action,
            spin_rotation_symmetry,
        )?;
    } else {
        let frame = OrbitalFrame::new(
            &reference.spinor.orbitals,
            &reference.spinor.orbital_energies,
        )?;
        let gaps = &frame.gaps;
        let tangent = TangentSolver::new(&frame, &metric, &kernel_action, spin_rotation_symmetry)?;
        spin_rotation_nullity = tangent.nullity;
        smallest_orbital_curvature = tangent.smallest;
        let fock = operator_matrix(&reference.spinor.fock);
        let density = mul(&frame.occupied, &adjoint(&frame.occupied))?;
        let fock_density = mul(&fock, &density)?;
        let density_fock = adjoint(&fock_density);
        let full_orbitals = reference.spinor.orbitals.to_complex();
        let inverse_metric = mul(&full_orbitals, &adjoint(&full_orbitals))?;
        for (b, ds) in metric_derivatives.iter().enumerate() {
            // C' = -1/2 S^-1 S' C + C_V K_vo. The Hermitian metric part
            // gives the forced normalization of occupied orbitals.
            let dc = mul(&mul(&inverse_metric, ds)?, &frame.occupied)?;
            let part = mul(&dc, &adjoint(&frame.occupied))?;
            let metric_density = Mat::from_fn(2 * nao, 2 * nao, |i, j| {
                -0.5 * (part[(i, j)] + part[(j, i)].conj())
            });
            let overlap_vo = frame.project(ds)?;
            let kmetric = frame.project(&kernel_action(&metric_density)?)?;
            let explicit_vo = frame.project(&explicit[b])?;
            let half = gaps.len();
            let source = (0..half)
                .map(|pair| {
                    let average = frame.energy_sum[pair] * 0.5;
                    -(explicit_vo[pair] + kmetric[pair] - average * overlap_vo[pair])
                })
                .collect::<Vec<_>>();
            let (rotation, residual) = tangent.solve(&source)?;
            response_residual = response_residual.max(residual);
            let mut orbital_density = frame.density(&rotation)?;
            add_complex(&mut orbital_density, &metric_density);
            let mut fock_derivative = kernel_action(&orbital_density)?;
            add_complex(&mut fock_derivative, &explicit[b]);
            // The canonical weighted density is W=PFP. Its derivative includes
            // the perturbed Fock and both perturbed occupied projectors.
            let term = mul(&orbital_density, &fock_density)?;
            let mut weighted = mul(&mul(&density, &fock_derivative)?, &density)?;
            add_complex(&mut weighted, &term);
            add_complex(&mut weighted, &mul(&density_fock, &orbital_density)?);
            for a in 0..ndof + fields {
                response[(a, b)] += frobenius(&explicit[a], &orbital_density)
                    - frobenius(&metric_derivatives[a], &weighted);
            }
            densities.push(charge_part(&orbital_density));
        }
    }
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += response[(a, b)];
        }
    }
    let field_densities = densities.split_off(ndof);
    let electric = if fields > 0 {
        Some(crate::response::apt::electric_response(
            calculator,
            molecule,
            geometry_options,
            &generated,
            &densities,
            &field_densities,
        )?)
    } else {
        None
    };
    let mut asymmetry = 0.0_f64;
    for a in 0..ndof {
        for b in 0..a {
            asymmetry = asymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
        }
    }
    if asymmetry > 1.0e-6 * hessian.max_abs().max(1.0) {
        return Err(invalid(format!(
            "spinor Hessian antisymmetry is {asymmetry:.3e} Eh/bohr^2"
        )));
    }
    hessian.symmetrize();
    Ok((
        MolecularGksHessian {
            reference,
            matrix: hessian,
            response_residual,
            spin_rotation_nullity,
            smallest_orbital_curvature,
            thermal_stability_floor,
            asymmetry,
            electric,
            provenance: Provenance::Analytic,
        },
        [densities, field_densities],
    ))
}

/// The spin trace of the real part: the total density of a spinor density.
fn charge_part(density: &Mat<c64>) -> Matrix {
    let n = density.nrows() / 2;
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = density[(i, j)].re + density[(n + i, n + j)].re;
        }
    }
    out
}

fn add_spin_operator(
    fock: &mut SpinBlockOperator,
    potentials: &[[f64; 3]],
    metric: &Matrix,
    ao_shell: &[usize],
) -> Result<()> {
    let component = |axis| {
        potentials
            .iter()
            .map(|value| value[axis])
            .collect::<Vec<f64>>()
    };
    let mut mapped = [
        Matrix::zeros(metric.nrows(), metric.ncols()),
        Matrix::zeros(metric.nrows(), metric.ncols()),
        Matrix::zeros(metric.nrows(), metric.ncols()),
    ];
    for (axis, target) in mapped.iter_mut().enumerate() {
        add_shell_population_potential_to_ao(target, metric, ao_shell, &component(axis))?;
    }
    fock.aa.re.add_assign(&mapped[2])?;
    fock.bb.re.add_scaled_assign(&mapped[2], -1.0)?;
    fock.ab.re.add_assign(&mapped[0])?;
    fock.ba.re.add_assign(&mapped[0])?;
    fock.ab.im.add_scaled_assign(&mapped[1], -1.0)?;
    fock.ba.im.add_assign(&mapped[1])?;
    Ok(())
}

pub(super) fn mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    <c64 as DenseField>::dense_mul(a, b)
}

pub(super) fn adjoint(a: &Mat<c64>) -> Mat<c64> {
    <c64 as DenseField>::dense_adjoint(a)
}

pub(super) fn add_complex(target: &mut Mat<c64>, source: &Mat<c64>) {
    for i in 0..target.nrows() {
        for j in 0..target.ncols() {
            target[(i, j)] += source[(i, j)];
        }
    }
}

pub(super) fn frobenius(x: &Mat<c64>, y: &Mat<c64>) -> f64 {
    let mut value = 0.0;
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            value += (x[(i, j)].conj() * y[(i, j)]).re;
        }
    }
    value
}

struct OrbitalFrame {
    occupied: Mat<c64>,
    virtuals: Mat<c64>,
    occupied_adjoint: Mat<c64>,
    virtuals_adjoint: Mat<c64>,
    gaps: Vec<f64>,
    energy_sum: Vec<f64>,
}

impl OrbitalFrame {
    fn new(orbitals: &SpinorOrbitals, energies: &[f64]) -> Result<Self> {
        let columns = orbitals.to_complex();
        let gather = |indices: &[usize]| {
            Mat::from_fn(columns.nrows(), indices.len(), |row, col| {
                columns[(row, indices[col])]
            })
        };
        let occupied = gather(&orbitals.occupied);
        let virtual_indices = orbitals.virtuals();
        let virtuals = gather(&virtual_indices);
        let mut gaps = Vec::with_capacity(virtuals.ncols() * occupied.ncols());
        let mut energy_sum = Vec::with_capacity(gaps.capacity());
        for &a in &virtual_indices {
            for &i in &orbitals.occupied {
                gaps.push(energies[a] - energies[i]);
                energy_sum.push(energies[a] + energies[i]);
            }
        }
        if let Some(gap) = gaps.iter().copied().reduce(f64::min) {
            if gap <= 1.0e-8 {
                return Err(invalid(format!(
                    "the occupied/virtual spinor gap is {gap:.3e} Eh"
                )));
            }
        }
        Ok(Self {
            occupied_adjoint: adjoint(&occupied),
            virtuals_adjoint: adjoint(&virtuals),
            occupied,
            virtuals,
            gaps,
            energy_sum,
        })
    }

    fn project(&self, operator: &Mat<c64>) -> Result<Vec<c64>> {
        let vo = mul(&mul(&self.virtuals_adjoint, operator)?, &self.occupied)?;
        let mut result = Vec::with_capacity(self.gaps.len());
        for a in 0..vo.nrows() {
            for i in 0..vo.ncols() {
                result.push(vo[(a, i)]);
            }
        }
        Ok(result)
    }

    fn density(&self, rotation: &[c64]) -> Result<Mat<c64>> {
        let nocc = self.occupied.ncols();
        let block = Mat::from_fn(self.virtuals.ncols(), nocc, |a, i| rotation[a * nocc + i]);
        let vo = mul(&mul(&self.virtuals, &block)?, &self.occupied_adjoint)?;
        Ok(Mat::from_fn(vo.nrows(), vo.ncols(), |i, j| {
            vo[(i, j)] + vo[(j, i)].conj()
        }))
    }
}

fn spin_rotations(frame: &OrbitalFrame, metric: &Mat<c64>) -> Result<Vec<Vec<f64>>> {
    let n = metric.nrows() / 2;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    for axis in 0..3 {
        let generator = spin_rotation_generator(axis, n);
        let mode = pack(&frame.project(&mul(metric, &generator)?)?);
        append_rotation(&mut basis, mode);
    }
    Ok(basis)
}

/// One-body generator of the global SU(2) action, -i sigma/2.
pub(super) fn spin_rotation_generator(axis: usize, n: usize) -> Mat<c64> {
    Mat::from_fn(2 * n, 2 * n, |i, j| {
        if i % n != j % n {
            return c64::new(0.0, 0.0);
        }
        let (s, t) = (i / n, j / n);
        match (axis, s, t) {
            (0, 0, 1) | (0, 1, 0) | (2, 0, 0) => c64::new(0.0, -0.5),
            (2, 1, 1) => c64::new(0.0, 0.5),
            (1, 0, 1) => c64::new(-0.5, 0.0),
            (1, 1, 0) => c64::new(0.5, 0.0),
            _ => c64::new(0.0, 0.0),
        }
    })
}

pub(super) fn append_rotation(basis: &mut Vec<Vec<f64>>, mut mode: Vec<f64>) {
    for other in basis.iter() {
        let amplitude = dot(&mode, other);
        for (entry, basis_entry) in mode.iter_mut().zip(other) {
            *entry -= amplitude * basis_entry;
        }
    }
    let length = dot(&mode, &mode).sqrt();
    if length > 1.0e-7 {
        for entry in &mut mode {
            *entry /= length;
        }
        basis.push(mode);
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn pack(vector: &[c64]) -> Vec<f64> {
    vector
        .iter()
        .flat_map(|value| [value.re, value.im])
        .collect()
}

fn unpack(vector: &[f64]) -> Vec<c64> {
    vector
        .chunks_exact(2)
        .map(|value| c64::new(value[0], value[1]))
        .collect()
}

pub(super) struct TangentSolver {
    matrix: Mat<f64>,
    vectors: Mat<f64>,
    inverse_curvatures: Vec<f64>,
    /// Zero modes beside the global spin rotations: the free orientation of a
    /// degenerate open shell (the hole of a linear radical). A perturbation
    /// that does not couple to them has a finite response.
    degenerate: Vec<usize>,
    pub(super) nullity: usize,
    pub(super) smallest: Option<f64>,
}

impl TangentSolver {
    fn new(
        frame: &OrbitalFrame,
        metric: &Mat<c64>,
        kernel: &impl Fn(&Mat<c64>) -> Result<Mat<c64>>,
        spin_rotation_symmetry: bool,
    ) -> Result<Self> {
        let half = frame.gaps.len();
        let dim = 2 * half;
        let mut matrix = Mat::zeros(dim, dim);
        if dim == 0 {
            return Ok(Self {
                matrix,
                vectors: Mat::zeros(0, 0),
                inverse_curvatures: Vec::new(),
                degenerate: Vec::new(),
                nullity: 0,
                smallest: None,
            });
        }
        for column in 0..dim {
            let mut direction = vec![c64::new(0.0, 0.0); half];
            direction[column / 2] = if column % 2 == 0 {
                c64::new(1.0, 0.0)
            } else {
                c64::new(0.0, 1.0)
            };
            let response = frame.project(&kernel(&frame.density(&direction)?)?)?;
            for (row, value) in pack(&response).into_iter().enumerate() {
                matrix[(row, column)] = value;
            }
            matrix[(column, column)] += frame.gaps[column / 2];
        }
        let rotations = if spin_rotation_symmetry {
            spin_rotations(frame, metric)?
        } else {
            Vec::new()
        };
        Self::from_matrix(matrix, &rotations, " Eh")
    }

    pub(super) fn from_matrix(
        mut matrix: Mat<f64>,
        symmetry: &[Vec<f64>],
        unit: &str,
    ) -> Result<Self> {
        let dim = matrix.nrows();
        let mut antisymmetry = 0.0_f64;
        let mut scale = 1.0_f64;
        for i in 0..dim {
            for j in 0..i {
                antisymmetry = antisymmetry.max((matrix[(i, j)] - matrix[(j, i)]).abs());
                let value = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
                matrix[(i, j)] = value;
                matrix[(j, i)] = value;
                scale = scale.max(value.abs());
            }
            scale = scale.max(matrix[(i, i)].abs());
        }
        if antisymmetry > 1.0e-8 * scale {
            return Err(invalid(format!(
                "the spinor orbital Hessian is asymmetric by {antisymmetry:.3e}{unit}"
            )));
        }
        let eigen = matrix.self_adjoint_eigen(Side::Lower).map_err(|error| {
            invalid(format!("spinor orbital Hessian diagonalization: {error:?}"))
        })?;
        let vectors = Mat::from_fn(dim, dim, |row, col| eigen.U()[(row, col)]);
        let mut inverse_curvatures = Vec::with_capacity(dim);
        let mut null = Vec::new();
        let mut covered = 0.0;
        let mut smallest = None;
        let tolerance = 5.0e-8 * scale;
        for i in 0..dim {
            let curvature = eigen.S()[i];
            if curvature.abs() <= tolerance {
                let projection: f64 = symmetry
                    .iter()
                    .map(|mode| {
                        let overlap = mode
                            .iter()
                            .enumerate()
                            .map(|(j, x)| vectors[(j, i)] * x)
                            .sum::<f64>();
                        overlap * overlap
                    })
                    .sum();
                covered += projection;
                null.push(i);
                inverse_curvatures.push(0.0);
            } else if curvature < 0.0 {
                return Err(invalid(format!(
                    "the spinor density is unstable, with orbital curvature {curvature:.3e}{unit}; \
                     ScfOptions::follow_spinor_instabilities (--gks-follow-instabilities, \
                     follow_instabilities=True) descends to a lower one"
                )));
            } else {
                inverse_curvatures.push(1.0 / curvature);
                smallest = smallest.or(Some(curvature));
            }
        }
        // The spin rotations must lie in the null space; what is left of it
        // is spatial.
        if (covered - symmetry.len() as f64).abs() > 1.0e-4 {
            return Err(invalid(format!(
                "{} orbital zero modes do not contain the {} broken global spin generators",
                null.len(),
                symmetry.len()
            )));
        }
        let nullity = symmetry.len();
        let degenerate = if null.len() > nullity {
            null
        } else {
            Vec::new()
        };
        Ok(Self {
            matrix,
            vectors,
            inverse_curvatures,
            degenerate,
            nullity,
            smallest,
        })
    }

    fn solve(&self, source: &[c64]) -> Result<(Vec<c64>, f64)> {
        let (solution, residual) = self.solve_real(&pack(source), " Eh")?;
        Ok((unpack(&solution), residual))
    }

    pub(super) fn solve_real(&self, source: &[f64], unit: &str) -> Result<(Vec<f64>, f64)> {
        let dim = source.len();
        let coupling = self
            .degenerate
            .iter()
            .map(|&col| {
                source
                    .iter()
                    .enumerate()
                    .map(|(row, x)| x * self.vectors[(row, col)])
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0_f64, f64::max);
        if coupling > 1.0e-7 {
            return Err(invalid(format!(
                "a perturbation couples by {coupling:.3e}{unit} to a zero mode of the degenerate \
                 open shell, so the state has no linear response; lift the degeneracy (geometry, \
                 --gks-soc, --etemp)"
            )));
        }
        let mut solution = vec![0.0; dim];
        for (col, &inverse) in self.inverse_curvatures.iter().enumerate() {
            let amplitude: f64 = source
                .iter()
                .enumerate()
                .map(|(row, x)| x * self.vectors[(row, col)])
                .sum();
            for (row, x) in solution.iter_mut().enumerate() {
                *x += self.vectors[(row, col)] * amplitude * inverse;
            }
        }
        let residual = (0..dim)
            .map(|row| {
                let applied: f64 = solution
                    .iter()
                    .enumerate()
                    .map(|(col, x)| self.matrix[(row, col)] * x)
                    .sum();
                (applied - source[row]).abs()
            })
            .fold(0.0_f64, f64::max);
        let scale = source
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        if residual > 1.0e-7 * scale {
            return Err(invalid(format!(
                "spinor orbital response residual {residual:.3e}{unit} exceeds tolerance"
            )));
        }
        Ok((solution, residual))
    }
}
