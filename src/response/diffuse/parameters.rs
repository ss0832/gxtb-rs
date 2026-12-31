// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Element parameters of the diffuse response.

use super::invalid;
use crate::Result;
use std::collections::BTreeMap;

/// One added shell: a single normalised Gaussian per component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffuseShell {
    /// Angular momentum (0, 1, 2, ...).
    pub angular_momentum: usize,
    /// Gaussian exponent (bohr⁻²).
    pub exponent: f64,
    /// Scale `λ` of the kinetic energy.
    pub kinetic_scale: f64,
}

/// Parameters of one element.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffuseElement {
    /// Added shells.
    pub shells: Vec<DiffuseShell>,
    /// Scale `κ` of the kinetic coupling between the parent functions of this
    /// element and the added space.
    pub coupling: f64,
    /// Width `a` (bohr) of the induced atomic moments.
    pub width: f64,
}

/// The parameter set.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffuseParameters {
    /// By atomic number.
    pub elements: BTreeMap<u8, DiffuseElement>,
    /// Factor on the width for the moments of the parent functions.
    pub parent_width_ratio: f64,
    /// Factor on the extra Coulomb energy among the moments of the parent
    /// functions.
    pub parent_coulomb: f64,
}

impl DiffuseParameters {
    /// The set fitted for H, C, N and O to coupled-cluster polarizabilities
    /// and their nuclear derivatives (see `docs/diffuse-response.md`).
    pub fn standard() -> Self {
        let element = |shells: &[(f64, f64)], coupling: f64, width: f64| DiffuseElement {
            shells: shells
                .iter()
                .enumerate()
                .map(|(l, &(exponent, kinetic_scale))| DiffuseShell {
                    angular_momentum: l,
                    exponent,
                    kinetic_scale,
                })
                .collect(),
            coupling,
            width,
        };
        Self {
            elements: BTreeMap::from([
                (
                    1,
                    element(
                        &[(0.100660, 0.210904), (0.106247, 0.194380)],
                        0.384306,
                        1.712374,
                    ),
                ),
                (
                    6,
                    element(
                        &[
                            (0.0880195, 0.690127),
                            (0.0227335, 0.747747),
                            (0.3048319, 0.166274),
                        ],
                        0.165700,
                        3.392060,
                    ),
                ),
                (
                    7,
                    element(
                        &[
                            (0.0940288, 0.858865),
                            (0.0912684, 0.395579),
                            (0.3985356, 0.329018),
                        ],
                        -0.012044,
                        3.783421,
                    ),
                ),
                (
                    8,
                    element(
                        &[
                            (0.0976553, 0.824280),
                            (0.0909237, 0.429185),
                            (0.6152379, 0.236998),
                        ],
                        0.060908,
                        2.997333,
                    ),
                ),
            ]),
            parent_width_ratio: 0.610714,
            parent_coulomb: 0.302438,
        }
    }

    /// The parameters of an element.
    ///
    /// # Errors
    /// An element that the set does not contain.
    pub fn element(&self, atomic_number: u8) -> Result<&DiffuseElement> {
        self.elements.get(&atomic_number).ok_or_else(|| {
            invalid(format!(
                "the diffuse response has no parameters for the element with atomic number \
                 {atomic_number}; it has them for {:?}",
                self.elements.keys().collect::<Vec<_>>()
            ))
        })
    }

    /// # Errors
    /// A value that is not finite, or an exponent, scale or width that is not
    /// positive.
    pub fn validate(&self) -> Result<()> {
        let check = |name: String, value: f64, positive: bool| {
            if value.is_finite() && (!positive || value > 0.0) {
                Ok(())
            } else {
                let need = if positive { "positive" } else { "finite" };
                Err(invalid(format!(
                    "diffuse parameter {name} must be {need}, got {value}"
                )))
            }
        };
        check("parent_width_ratio".into(), self.parent_width_ratio, true)?;
        check("parent_coulomb".into(), self.parent_coulomb, false)?;
        if self.parent_coulomb < 0.0 {
            return Err(invalid(format!(
                "diffuse parameter parent_coulomb must not be negative, got {}",
                self.parent_coulomb
            )));
        }
        for (z, element) in &self.elements {
            check(format!("coupling of element {z}"), element.coupling, false)?;
            check(format!("width of element {z}"), element.width, true)?;
            for shell in &element.shells {
                let l = shell.angular_momentum;
                if l > crate::formula::MAX_SHELL_ANGULAR_MOMENTUM {
                    return Err(invalid(format!(
                        "diffuse shell of element {z} has angular momentum {l}, above the \
                         limit of {}",
                        crate::formula::MAX_SHELL_ANGULAR_MOMENTUM
                    )));
                }
                check(
                    format!("exponent of element {z}, l {l}"),
                    shell.exponent,
                    true,
                )?;
                check(
                    format!("kinetic_scale of element {z}, l {l}"),
                    shell.kinetic_scale,
                    true,
                )?;
            }
        }
        Ok(())
    }
}

impl Default for DiffuseParameters {
    fn default() -> Self {
        Self::standard()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_standard_set_is_valid_and_names_missing_elements() {
        let set = DiffuseParameters::default();
        set.validate().expect("valid");
        for z in [1, 6, 7, 8] {
            assert_eq!(
                set.element(z).expect("element").shells.len(),
                if z == 1 { 2 } else { 3 }
            );
        }
        let error = set.element(9).expect_err("no fluorine").to_string();
        assert!(
            error.contains("atomic number 9") && error.contains("[1, 6, 7, 8]"),
            "{error}"
        );
    }

    #[test]
    fn invalid_values_are_named() {
        let refuse = |mutate: &dyn Fn(&mut DiffuseParameters), name: &str| {
            let mut set = DiffuseParameters::standard();
            mutate(&mut set);
            let error = set.validate().expect_err(name).to_string();
            assert!(error.contains(name), "{error}");
        };
        refuse(&|s| s.parent_width_ratio = 0.0, "parent_width_ratio");
        refuse(&|s| s.parent_coulomb = f64::NAN, "parent_coulomb");
        refuse(&|s| s.parent_coulomb = -0.1, "parent_coulomb");
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            refuse(
                &|s| s.elements.get_mut(&6).unwrap().width = bad,
                "width of element 6",
            );
            refuse(
                &|s| s.elements.get_mut(&6).unwrap().shells[1].exponent = bad,
                "exponent of element 6, l 1",
            );
            refuse(
                &|s| s.elements.get_mut(&6).unwrap().shells[2].kinetic_scale = bad,
                "kinetic_scale of element 6, l 2",
            );
        }
        refuse(
            &|s| s.elements.get_mut(&1).unwrap().coupling = f64::NAN,
            "coupling of element 1",
        );
        refuse(
            &|s| s.elements.get_mut(&1).unwrap().shells[0].angular_momentum = 5,
            "angular momentum 5",
        );
        // A negative coupling is allowed, the sign is part of the fit.
        let mut set = DiffuseParameters::standard();
        set.elements.get_mut(&1).unwrap().coupling = -0.3;
        set.validate().expect("negative coupling");
    }
}
