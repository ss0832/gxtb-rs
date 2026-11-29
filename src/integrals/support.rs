// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Small shared helpers and option validation.

use super::*;

pub(crate) fn collect_basis_qeff(nat: usize, shells: &[ShellBasis]) -> Result<Vec<f64>> {
    let mut values: Vec<Option<f64>> = vec![None; nat];
    for shell in shells {
        if shell.atom_index >= nat {
            return Err(GxtbError::InvalidInput(format!(
                "shell references atom {}, but molecule has {nat} atoms",
                shell.atom_index
            )));
        }
        match values[shell.atom_index] {
            Some(existing) if (existing - shell.response.qeff).abs() > 1.0e-10 => {
                return Err(GxtbError::InvalidInput(format!(
                    "inconsistent q-vSZP qeff for atom {} across active shells: {existing} vs {}",
                    shell.atom_index + 1,
                    shell.response.qeff
                )));
            }
            Some(_) => {}
            None => values[shell.atom_index] = Some(shell.response.qeff),
        }
    }
    values
        .into_iter()
        .enumerate()
        .map(|(atom, value)| {
            value.ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "no active q-vSZP shell found for atom {}",
                    atom + 1
                ))
            })
        })
        .collect()
}

pub(crate) fn add_vec_assign(lhs: &mut [f64], rhs: &[f64]) -> Result<()> {
    if lhs.len() != rhs.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "SCC shell potential accumulation".to_string(),
            expected: format!("{} values", lhs.len()),
            actual: format!("{} values", rhs.len()),
        });
    }
    for (lhs, rhs) in lhs.iter_mut().zip(rhs.iter()) {
        *lhs += rhs;
    }
    Ok(())
}

pub(crate) fn resolve_first_order_switch(
    view: &GxtbParameterView<'_>,
    requested: FirstOrderSwitchParameters,
) -> Result<FirstOrderSwitchParameters> {
    let values = [requested.kdis, requested.kx, requested.ks];
    if values.iter().all(|value| value.is_finite()) {
        return validate_first_order_switch(requested);
    }
    if values.iter().any(|value| value.is_finite()) {
        return Err(GxtbError::InvalidInput(
            "first-order switch parameters must be provided as kdis, kx, and ks together"
                .to_string(),
        ));
    }
    let kdis = match required_global_scalar_any(
        view,
        &[
            "first_order_switch_kdis",
            "charge_first_order_switch_kdis",
            "tb1_switch_kdis",
        ],
    ) {
        Ok(val) => val,
        Err(_) => GXTB_FIRST_ORDER_SWITCH_KDIS,
    };
    let kx = match required_global_scalar_any(
        view,
        &[
            "first_order_switch_kx",
            "charge_first_order_switch_kx",
            "tb1_switch_kx",
        ],
    ) {
        Ok(val) => val,
        Err(_) => GXTB_FIRST_ORDER_SWITCH_KX,
    };
    let ks = match required_global_scalar_any(
        view,
        &[
            "first_order_switch_ks",
            "charge_first_order_switch_ks",
            "tb1_switch_ks",
        ],
    ) {
        Ok(val) => val,
        Err(_) => GXTB_FIRST_ORDER_SWITCH_KS,
    };
    validate_first_order_switch(FirstOrderSwitchParameters { kdis, kx, ks })
}

pub(crate) fn validate_first_order_switch(
    parameters: FirstOrderSwitchParameters,
) -> Result<FirstOrderSwitchParameters> {
    required_finite_parameter("first_order_switch_kdis", parameters.kdis)?;
    required_positive_parameter("first_order_switch_kx", parameters.kx)?;
    required_finite_parameter("first_order_switch_ks", parameters.ks)?;
    Ok(parameters)
}

pub(crate) fn first_order_switch_values(
    kdis: Option<f64>,
    kx: Option<f64>,
    ks: Option<f64>,
) -> Result<(f64, f64, f64)> {
    match (kdis, kx, ks) {
        (Some(kdis), Some(kx), Some(ks)) => {
            let parameters =
                validate_first_order_switch(FirstOrderSwitchParameters { kdis, kx, ks })?;
            Ok((parameters.kdis, parameters.kx, parameters.ks))
        }
        _ => Err(GxtbError::MissingParameter(
            "first-order switch parameters kdis/kx/ks".to_string(),
        )),
    }
}

pub(crate) fn required_global_scalar_any(
    view: &GxtbParameterView<'_>,
    names: &[&str],
) -> Result<f64> {
    let mut errors = Vec::new();
    for name in names {
        match view.store().float_at(name, 0) {
            Ok(value) if value.is_finite() => return Ok(value),
            Ok(value) => {
                return Err(GxtbError::InvalidInput(format!(
                    "global parameter {name}[0] must be finite, got {value}"
                )));
            }
            Err(error) => errors.push(format!("{name}: {error}")),
        }
    }
    Err(GxtbError::MissingParameter(format!(
        "{}; tried {}",
        names[0],
        errors.join(", ")
    )))
}

pub(crate) fn required_finite_parameter(name: &str, value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "parameter {name} must be finite, got {value}"
        )))
    }
}

pub(crate) fn required_positive_parameter(name: &str, value: f64) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "parameter {name} must be positive and finite, got {value}"
        )))
    }
}

pub(crate) fn rms_delta(lhs: &[f64], rhs: &[f64]) -> Result<f64> {
    if lhs.len() != rhs.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "SCC charge RMS".to_string(),
            expected: format!("{} charge values", lhs.len()),
            actual: format!("{} charge values", rhs.len()),
        });
    }
    if lhs.is_empty() {
        return Ok(0.0);
    }
    let sum = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| {
            let delta = lhs - rhs;
            delta * delta
        })
        .sum::<f64>();
    Ok((sum / lhs.len() as f64).sqrt())
}

pub(crate) fn validate_options(molecule: &Molecule, options: &GeneratedScfOptions) -> Result<()> {
    let nat = molecule.len();
    if nat == 0 {
        return Err(GxtbError::InvalidInput("molecule has no atoms".into()));
    }
    if let Some(charges) = &options.initial_charges
        && charges.len() != nat
    {
        return Err(GxtbError::InvalidInput(format!(
            "initial charge count {} does not match atom count {}",
            charges.len(),
            nat
        )));
    }
    if let Some(qeff) = &options.basis_qeff_override
        && qeff.len() != nat
    {
        return Err(GxtbError::InvalidInput(format!(
            "q-vSZP qeff override count {} does not match atom count {}",
            qeff.len(),
            nat
        )));
    }
    if let Some(shell_cn) = &options.h0_shell_coordination_override {
        if shell_cn.len() != nat {
            return Err(GxtbError::InvalidInput(format!(
                "H0 shell-level coordination override count {} does not match atom count {}",
                shell_cn.len(),
                nat
            )));
        }
        if options.include_derivative_buffers {
            return Err(GxtbError::InvalidInput(
                "H0 shell-level coordination override cannot produce analytical derivative buffers"
                    .to_string(),
            ));
        }
    }
    if let Some(derivatives) = &options.initial_charge_derivatives
        && (derivatives.len() != nat || derivatives.iter().any(|row| row.len() != nat))
    {
        return Err(GxtbError::InvalidInput(format!(
            "charge derivative tensor must be atom x atom x 3 for {nat} atoms"
        )));
    }
    if options.max_angular_momentum > MAX_SUPPORTED_ANGULAR_MOMENTUM {
        return Err(GxtbError::InvalidInput(format!(
            "requested angular momentum l={} exceeds supported l={MAX_SUPPORTED_ANGULAR_MOMENTUM}",
            options.max_angular_momentum
        )));
    }
    if options.derivative_step <= 0.0 || !options.derivative_step.is_finite() {
        return Err(GxtbError::InvalidInput(
            "integral derivative step must be positive and finite".to_string(),
        ));
    }
    if options.scc_max_cycles == 0 {
        return Err(GxtbError::InvalidInput(
            "SCC outer loop needs at least one cycle".to_string(),
        ));
    }
    if !(0.0..=1.0).contains(&options.scc_charge_damping)
        || options.scc_charge_damping == 0.0
        || !options.scc_charge_damping.is_finite()
    {
        return Err(GxtbError::InvalidInput(
            "SCC charge damping must be finite and in the interval (0, 1]".to_string(),
        ));
    }
    if options.scc_charge_tolerance <= 0.0 || !options.scc_charge_tolerance.is_finite() {
        return Err(GxtbError::InvalidInput(
            "SCC charge tolerance must be positive and finite".to_string(),
        ));
    }
    if options.qvszp_basis_cn_pair_cutoff < 0.0 || !options.qvszp_basis_cn_pair_cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "q-vSZP basis CN pair cutoff must be finite and non-negative".to_string(),
        ));
    }
    if options.force_unrestricted && molecule.spin_multiplicity() != 1 {
        return Err(GxtbError::InvalidInput(
            "force_unrestricted is only meaningful on a multiplicity-1 molecule (higher \
             multiplicities already run unrestricted)"
                .to_string(),
        ));
    }
    Ok(())
}
