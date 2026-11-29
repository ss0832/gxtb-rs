// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gradient response helpers: charge/overlap/multipole/spin response contractions.

use super::*;

pub(crate) fn add_atom_charge_response_gradient(
    gradient: &mut [[f64; 3]],
    potential: &[f64],
    charge_derivatives: &[Vec<[f64; 3]>],
) -> Result<()> {
    let nat = gradient.len();
    if potential.len() != nat || charge_derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "atomic charge response gradient".to_string(),
            expected: format!("{nat} atomic potentials and derivative rows"),
            actual: format!(
                "{} atomic potentials and {} derivative rows",
                potential.len(),
                charge_derivatives.len()
            ),
        });
    }
    for (target_atom, derivatives) in charge_derivatives.iter().enumerate() {
        if derivatives.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("atomic charge derivative row {target_atom}"),
                expected: format!("{nat} moved-atom derivatives"),
                actual: format!("{} moved-atom derivatives", derivatives.len()),
            });
        }
        for moved_atom in 0..nat {
            for axis in 0..3 {
                gradient[moved_atom][axis] +=
                    potential[target_atom] * derivatives[moved_atom][axis];
            }
        }
    }
    Ok(())
}

pub(crate) fn add_shell_adjoint(target: &mut Option<Vec<f64>>, values: &[f64]) -> Result<()> {
    let Some(target) = target else {
        return Ok(());
    };
    if target.len() != values.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "shell charge adjoint accumulation".to_string(),
            expected: format!("{} shell adjoints", target.len()),
            actual: format!("{} shell adjoints", values.len()),
        });
    }
    for (lhs, rhs) in target.iter_mut().zip(values.iter()) {
        *lhs += rhs;
    }
    Ok(())
}

pub(crate) fn representative_ao_per_shell(
    ao_shell: &[usize],
    shell_count: usize,
) -> Result<Vec<usize>> {
    let mut rep = vec![usize::MAX; shell_count];
    for (ao, &shell) in ao_shell.iter().enumerate() {
        if shell >= shell_count {
            return Err(GxtbError::InvalidInput(format!(
                "AO {ao} references shell {shell}, but only {shell_count} shells are available"
            )));
        }
        if rep[shell] == usize::MAX {
            rep[shell] = ao;
        }
    }
    for (shell, &ao) in rep.iter().enumerate() {
        if ao == usize::MAX {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} has no representative AO"
            )));
        }
    }
    Ok(rep)
}

pub(crate) fn representative_ao_per_atom(ao_atom: &[usize]) -> Result<Vec<usize>> {
    let atom_count = ao_atom.iter().copied().max().map_or(0, |atom| atom + 1);
    let mut rep = vec![usize::MAX; atom_count];
    for (ao, &atom) in ao_atom.iter().enumerate() {
        if rep[atom] == usize::MAX {
            rep[atom] = ao;
        }
    }
    for (atom, &ao) in rep.iter().enumerate() {
        if ao == usize::MAX {
            return Err(GxtbError::InvalidInput(format!(
                "atom {atom} has no representative AO"
            )));
        }
    }
    Ok(rep)
}

pub(crate) fn reduce_ao_matrix_by_representatives(
    matrix: &Matrix,
    rep: &[usize],
) -> Result<Matrix> {
    let mut out = Matrix::zeros(rep.len(), rep.len());
    for i in 0..rep.len() {
        for j in 0..rep.len() {
            let row = rep[i];
            let col = rep[j];
            if row >= matrix.nrows() || col >= matrix.ncols() {
                return Err(GxtbError::DimensionMismatch {
                    context: "AO matrix representative reduction".to_string(),
                    expected: format!("matrix covering AO indices {row}, {col}"),
                    actual: format!("{}x{} matrix", matrix.nrows(), matrix.ncols()),
                });
            }
            out[(i, j)] = matrix[(row, col)];
        }
    }
    Ok(out)
}

pub(crate) fn trace_representative_derivative(
    adjoint: &Matrix,
    derivative: &Matrix,
    rep: &[usize],
) -> f64 {
    let mut value = 0.0;
    for i in 0..rep.len() {
        for j in 0..rep.len() {
            value += adjoint[(i, j)] * derivative[(rep[i], rep[j])];
        }
    }
    value
}

pub(crate) fn add_atom_adjoint_to_shells(
    target: &mut Option<Vec<f64>>,
    atom_values: &[f64],
    shell_atoms: &[usize],
) -> Result<()> {
    let Some(target) = target else {
        return Ok(());
    };
    if target.len() != shell_atoms.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "atom-to-shell charge adjoint accumulation".to_string(),
            expected: format!("{} shell atom owners", target.len()),
            actual: format!("{} shell atom owners", shell_atoms.len()),
        });
    }
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        let value = atom_values.get(atom).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {} atom adjoints were provided",
                atom_values.len()
            ))
        })?;
        target[shell] += *value;
    }
    Ok(())
}

pub(crate) fn add_mulliken_shell_overlap_response_gradient(
    gradient: &mut [[f64; 3]],
    density: &Matrix,
    overlap_derivatives: &[Matrix],
    ao_shell: &[usize],
    shell_adjoint: &[f64],
    nat: usize,
) -> Result<()> {
    if density.nrows() != density.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken shell overlap response density".to_string(),
            expected: "square density matrix".to_string(),
            actual: format!("{}x{} density", density.nrows(), density.ncols()),
        });
    }
    let nao = density.nrows();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken shell overlap response AO map".to_string(),
            expected: format!("{nao} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if overlap_derivatives.len() != 3 * nat {
        return Err(GxtbError::DimensionMismatch {
            context: "Mulliken shell overlap response derivative matrices".to_string(),
            expected: format!("{} overlap derivative matrices", 3 * nat),
            actual: format!("{} overlap derivative matrices", overlap_derivatives.len()),
        });
    }
    for atom in 0..nat {
        for axis in 0..3 {
            let component = 3 * atom + axis;
            let d_overlap = &overlap_derivatives[component];
            if d_overlap.nrows() != nao || d_overlap.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("Mulliken shell overlap response component {component}"),
                    expected: format!("{nao}x{nao} overlap derivative"),
                    actual: format!(
                        "{}x{} overlap derivative",
                        d_overlap.nrows(),
                        d_overlap.ncols()
                    ),
                });
            }
            let mut value = 0.0;
            for mu in 0..nao {
                let shell = ao_shell[mu];
                let adjoint = shell_adjoint.get(shell).ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "AO {mu} references shell {shell}, but only {} shell adjoints were provided",
                        shell_adjoint.len()
                    ))
                })?;
                for nu in 0..nao {
                    value -= *adjoint * density[(mu, nu)] * d_overlap[(mu, nu)];
                }
            }
            gradient[atom][axis] += value;
        }
    }
    Ok(())
}

pub(crate) fn add_aes_atomic_multipole_response_gradient(
    gradient: &mut [[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    potential: &crate::formula::AesAtomicMultipolePotential,
    derivatives: &[crate::formula::AesMultipoleDerivative],
    dipole_scale_adjoint: Option<&[f64]>,
) -> Result<()> {
    let nat = gradient.len();
    if derivatives.len() != 3 * nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES atomic multipole derivative blocks".to_string(),
            expected: format!("{} derivative multipole blocks", 3 * nat),
            actual: format!("{} derivative multipole blocks", derivatives.len()),
        });
    }
    if let Some(adjoint) = dipole_scale_adjoint
        && adjoint.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "AES dipole-kernel scale response adjoint".to_string(),
            expected: format!("{nat} scale adjoints"),
            actual: format!("{} scale adjoints", adjoint.len()),
        });
    }
    for atom in 0..nat {
        for axis in 0..3 {
            let component = 3 * atom + axis;
            let derivative = &derivatives[component];
            validate_aes_derivative_shape(multipoles, derivative, component)?;
            let mut value = 0.0;
            for target in 0..nat {
                value += potential.charge_potential[target] * derivative.charges[target];
                for a in 0..3 {
                    value += potential.dipole_potential[target][a] * derivative.dipoles[target][a];
                    for b in 0..3 {
                        value += potential.quadrupole_potential[target][a][b]
                            * derivative.quadrupoles[target][a][b];
                    }
                }
            }
            if let (Some(scale_adjoint), Some(scale_derivative)) =
                (dipole_scale_adjoint, &derivative.dipole_kernel_scale)
            {
                if scale_derivative.len() != nat {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!(
                            "AES dipole-kernel scale derivative component {component}"
                        ),
                        expected: format!("{nat} scale derivatives"),
                        actual: format!("{} scale derivatives", scale_derivative.len()),
                    });
                }
                for target in 0..nat {
                    value += scale_adjoint[target] * scale_derivative[target];
                }
            }
            gradient[atom][axis] += value;
        }
    }
    Ok(())
}

pub(crate) fn validate_aes_derivative_shape(
    reference: &AesAtomicMultipoles,
    derivative: &crate::formula::AesMultipoleDerivative,
    component: usize,
) -> Result<()> {
    let nat = reference.charges.len();
    if derivative.charges.len() != nat
        || derivative.dipoles.len() != nat
        || derivative.quadrupoles.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: format!("AES atomic multipole derivative component {component}"),
            expected: format!("{nat} atomic multipoles"),
            actual: format!(
                "{} charges, {} dipoles, {} quadrupoles",
                derivative.charges.len(),
                derivative.dipoles.len(),
                derivative.quadrupoles.len()
            ),
        });
    }
    Ok(())
}

pub(crate) fn add_variational_overlap_response_gradient(
    state: &ElectronicState,
    nat: usize,
    gradient: &mut [[f64; 3]],
) -> Result<()> {
    let Some(overlap_derivatives) = &state.overlap_derivatives else {
        return Ok(());
    };
    if overlap_derivatives.is_empty() {
        return Ok(());
    }
    if overlap_derivatives.len() != 3 * nat {
        return Err(GxtbError::DimensionMismatch {
            context: "variational overlap derivative blocks".to_string(),
            expected: format!("{} overlap derivative matrices", 3 * nat),
            actual: format!("{} overlap derivative matrices", overlap_derivatives.len()),
        });
    }
    // Shared with the overlap-Hessian Pulay adjoint (Phase 6a): the energy-
    // weighted density is built once here so the gradient and Hessian cannot
    // drift apart.
    let Some(weighted_density) =
        crate::hessian::energy_response::hessian_energy_weighted_density(state)?
    else {
        return Ok(());
    };
    for atom in 0..nat {
        for axis in 0..3 {
            let component = 3 * atom + axis;
            gradient[atom][axis] -=
                weighted_density.trace_product(&overlap_derivatives[component])?;
        }
    }
    Ok(())
}

pub(crate) fn add_gradient_components(
    gradient: &mut [[f64; 3]],
    nat: usize,
    components: &[f64],
    context: &str,
) -> Result<()> {
    if components.len() != 3 * nat {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{} Cartesian components", 3 * nat),
            actual: format!("{} Cartesian components", components.len()),
        });
    }
    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] += components[3 * atom + axis];
        }
    }
    Ok(())
}

pub(crate) fn debug_gradient_snapshot(
    label: &str,
    previous: &mut Option<Vec<[f64; 3]>>,
    current: &[[f64; 3]],
) {
    let Some(previous_values) = previous else {
        return;
    };
    eprintln!("GRAD_BLOCK {label}");
    for (atom, (now, before)) in current.iter().zip(previous_values.iter()).enumerate() {
        eprintln!(
            "GRAD_BLOCK_DELTA {label} {:>4} {:>18.10e} {:>18.10e} {:>18.10e}",
            atom + 1,
            now[0] - before[0],
            now[1] - before[1],
            now[2] - before[2]
        );
    }
    previous_values.clone_from(&current.to_vec());
}

#[derive(Clone, Debug)]
pub(crate) struct PairTermResult {
    pub(crate) energy: f64,
    pub(crate) gradient: Vec<[f64; 3]>,
    pub(crate) charge_potential: Vec<f64>,
}
