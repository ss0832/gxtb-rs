// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Which results with an NN-xTB model no test compares with an independent
//! calculation, and the warning they carry on the command line, in Python and
//! in ASE. A row goes when such a test exists; `validation/nn_xtb_tests.md`
//! lists the tests.

/// The fixed, searchable start of the warning line.
pub const PREFIX: &str = "WARNING [nn-xtb]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Where {
    /// Nowhere compared.
    Everywhere,
    /// Compared in the gas phase, not in a solvent or an electric field.
    Environment,
}

struct Row {
    /// The property as the warning names it.
    what: &'static str,
    /// Functions of `gxtb_rs` that return it.
    python: &'static [&'static str],
    /// Command-line flags that ask for it.
    flags: &'static [&'static str],
    unverified: Where,
}

const fn row(
    what: &'static str,
    python: &'static [&'static str],
    flags: &'static [&'static str],
    unverified: Where,
) -> Row {
    Row {
        what,
        python,
        flags,
        unverified,
    }
}

use Where::{Environment, Everywhere};

#[rustfmt::skip]
const ROWS: &[Row] = &[
    row("the circular dichroism", &["td_ecd", "td_ecd_giao"], &["--td-ecd", "--td-ecd-giao", "--ecd-spectrum", "--vcd", "--vcd-spectrum"], Everywhere),
    row("the frequency-dependent first hyperpolarizability", &["hyperpolarizability at a frequency"], &["--beta-process"], Everywhere),
    row("the frequency-dependent second hyperpolarizability", &["second_hyperpolarizability at a frequency"], &["--gamma-process"], Everywhere),
    row("the dielectric function at a finite wave vector", &["dielectric_at_q"], &["--dielectric-q"], Everywhere),
    row("the first hyperpolarizability of a crystal", &["periodic_hyperpolarizability"], &["--periodic-beta"], Everywhere),
    row("the infrared response of a crystal", &["crystal_ir"], &["--crystal-ir"], Everywhere),
    row("electrostriction", &["electrostriction"], &["--electrostriction"], Everywhere),
    row("the higher piezoelectric tensors", &["piezo_higher"], &["--piezo-higher"], Everywhere),
    row("the static dielectric tensor with the ions", &["static_dielectric"], &["--static-dielectric"], Everywhere),
    row("the hyperfine tensor", &["hyperfine"], &["--hyperfine"], Everywhere),
    row("the hypermagnetizability", &["hypermagnetizability"], &["--hypermagnetizability"], Everywhere),
    row("the Cotton-Mouton effect", &["cotton_mouton"], &["--cotton-mouton"], Everywhere),
    row("magnetic circular dichroism", &["mcd"], &["--mcd", "--molecular-mcd-curie"], Everywhere),
    row("the magnetoelectric response", &["magnetoelectric"], &["--magnetoelectric"], Everywhere),
    row("the optical activity", &["optical_activity"], &["--optical-activity", "--roa"], Everywhere),
    row("the spin susceptibility", &["spin_susceptibility", "pauli_susceptibility"], &["--spin-susceptibility", "--pauli-susceptibility"], Everywhere),
    row("the spin-spin coupling", &["fermi_contact_couplings", "spin_spin_couplings"], &["--spin-couplings", "--j-couplings"], Everywhere),
    row("the g tensor", &[], &["--g-tensor"], Everywhere),
    row("the magneto-optical Kerr effect", &[], &["--moke"], Everywhere),
    row("a two-component or spin-orbit calculation", &[], &["--spinor-alpha", "--spin-orbit", "--gks", "--spin-spiral", "--dmi", "--anisotropy", "--magnon", "--heisenberg"], Everywhere),
    row("a mixed-reference spin-flip calculation", &[], &["--mrsf"], Everywhere),
    row("a core-level spectrum", &[], &["--nexafs", "--exafs", "--xanes"], Everywhere),
    row("a calculation with added diffuse functions and two-electron integrals", &[], &["--ionic-parent-excitations", "--ionic-attachment-excitations", "--ionic-parent-gradient", "--ionic-attachment-gradient", "--ionic-parent-hessian", "--ionic-attachment-hessian", "--ionic-spin-orbit-excitations", "--ionic-two-component-excitations", "--extended-tda", "--extended-rpa", "--extended-ground-gradient", "--extended-ground-hessian"], Everywhere),
    row("the response to a periodic drive", &[], &["--floquet"], Everywhere),
    row("electron-phonon coupling", &[], &["--elph"], Everywhere),
    row("the non-analytic correction of the phonons, or the Raman tensor of a crystal", &[], &["--nac", "--periodic-raman"], Everywhere),
    row("a transport or band-topology property", &[], &["--transport", "--effective-mass", "--berry-dipole", "--quantum-hall", "--wannier-flow"], Everywhere),
    row("third and fourth derivatives", &["anharmonic", "anharmonic_intensities", "analytic_cubic_force_constants", "analytic_cubic_force_constants_along", "analytic_cubic_force_constants_block", "analytic_quartic_force_constants", "analytic_quartic_force_constants_tensor", "analytic_quartic_force_constants_block"], &["--anharm", "--anharm-intensities", "--cubic-along", "--cubic-block", "--cubic-tensor", "--quartic-along", "--quartic-block", "--quartic-tensor"], Environment),
    row("the hyperpolarizability", &["hyperpolarizability", "second_hyperpolarizability", "hyper_raman"], &["--beta", "--gamma", "--hyper-raman"], Environment),
    row("the frequency-dependent response", &["dynamic_polarizability", "lanczos_spectrum", "excitations", "stability", "response_derivatives"], &["--alpha-omega", "--lanczos-spectrum", "--td", "--td-triplet", "--td-triplets", "--td-spectrum", "--stab", "--response-save"], Environment),
    row("the magnetic response", &["magnetizability", "nmr_shieldings"], &["--magnetizability", "--nmr-shielding", "--nmr-spectrum"], Environment),
];

/// Functions of `gxtb_rs` with `nn_model=` whose results are compared, where
/// no row above speaks of them.
#[cfg(test)]
#[rustfmt::skip]
const COMPARED: &[&str] = &[
    "calculate", "periodic_calculate", "optimize_periodic", "roks", "hessian", "hessian_report",
    "vibrational_spectra", "frequencies", "frequencies_report", "frequencies_report_with_warnings",
    "polarizability", "elastic_constants", "third_order_elastic_constants", "phonons",
    "phonon_band", "phonon_thermodynamics", "quasi_harmonic", "elastic_moduli",
    "christoffel_velocities", "equation_of_state", "gruneisen", "born_charges",
    "piezoelectric_tensor", "berry_polarization", "dielectric_tensor", "quantum_metric",
    "cubic_force_constants", "cubic_force_constants_along", "quartic_force_constants",
    "quartic_force_constants_along", "fourth_order_elastic_constants", "electronic_structure",
    "molecular_multipole", "save_orbitals",
];

/// Flags that no row above names and that extend no other flag (`--phonons-band`
/// belongs to `--phonons`): results that are compared, results that a model
/// does not touch, and settings.
#[cfg(test)]
#[rustfmt::skip]
const OTHER_FLAGS: &[&str] = &[
    // These print their own warning (`response::diffuse`).
    "--diffuse", "--excitation-shifts", "--shift-derivatives-save",
    "--quartic-fc", "--foec", "--multipole-rank", "--multipole-gradient", "--params", "--charge", "--multiplicity",
    "--uhf", "--bohr", "--angstrom", "--static-state", "--scf-verbose", "--mixer",
    "--orbitals", "--phonons", "--gruneisen", "--phonon-thermo", "--qha", "--eos",
    "--dielectric-tensor", "--quantum-metric", "--born-charges", "--berry-polarization",
    "--piezo", "--spiral-factors", "--spiral-cone", "--soc-zeta", "--soc-model",
    "--nmr-broadening", "--nmr-fwhm", "--nmr-range", "--nmr-points", "--nmr-element",
    "--nmr-reference", "--unrestricted", "--keep-degenerate-state", "--time-odd-exchange",
    "--alpha-damping", "--molden", "--scf-max-cycles", "--scf-energy-tol",
    "--scf-density-tol", "--scf-residual-tol", "--opt", "--stress", "--cell-opt", "--elastic",
    "--cubic-fc", "--toec", "--christoffel", "--kpoints", "--pbc", "--etemp", "--nn", "--dc",
    "--bands", "--cpcmx", "--alpb", "--ionic-mcd-curie", "--ionic-mcd-temperature",
    "--ionic-virtuals", "--ionic-shells", "--ionic-exponent", "--ionic-ratio",
    "--ionic-max-l", "--ionic-multiplicity", "--ionic-metric-cutoff", "--ionic-memory-limit",
    "--fc-spectrum", "--fc-max-quanta", "--fc-max-total", "--fc-broadening",
    "--quartic-cartesian", "--patterns", "--dos", "--hessian", "--cd-fwhm", "--cd-points",
    "--cd-profile", "--cd-range", "--roks", "--polarizability", "--ir", "--raman",
    "--vib-step", "--vib-broadening", "--apt-save", "--dalphadr-save", "--scale-term",
    "--set-param", "--efield", "--bfield", "--lanczos-range", "--lanczos-width",
    "--lanczos-tolerance", "--lanczos-vectors",
];

fn lines(asked: impl Fn(&Row) -> bool, environment: bool) -> Vec<String> {
    ROWS.iter()
        .filter(|row| asked(row))
        .filter_map(|row| {
            let place = match row.unverified {
                Everywhere => "",
                Environment if environment => " in a solvent or an electric field",
                Environment => return None,
            };
            Some(format!(
                "{PREFIX} RESULT LIKELY WRONG: {}{place} with an NN-xTB model: no independent calculation has \
                 confirmed this combination, so the values are likely to be wrong; compare \
                 with g-xTB without the model",
                row.what
            ))
        })
        .collect()
}

/// The warnings for the Python function `name`. `environment` says whether a
/// solvent or an electric field is present.
#[must_use]
pub fn warnings_of_function(name: &str, environment: bool) -> Vec<String> {
    lines(|row| row.python.contains(&name), environment)
}

/// The warnings for a command line that gives `flags`.
#[must_use]
pub fn warnings_of_flags(flags: &[String], environment: bool) -> Vec<String> {
    lines(
        |row| flags.iter().any(|flag| row.flags.contains(&flag.as_str())),
        environment,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new function with `nn_model=` has to say whether its values are
    /// compared, and every name and flag above exists.
    #[test]
    fn every_function_that_takes_a_model_is_classified() {
        let source = concat!(
            include_str!("../python.rs"),
            include_str!("../python/restricted_open.rs")
        );
        let known: Vec<&str> = ROWS.iter().flat_map(|row| row.python).copied().collect();
        for name in &known {
            assert!(!COMPARED.contains(name), "{name} is on both lists");
        }
        let mut found = 0;
        for (at, _) in source.match_indices("nn_model: Option<String>") {
            let start = source[..at].rfind("fn ").expect("function") + 3;
            let name = &source[start..start + source[start..].find(['(', '<']).expect("name")];
            assert!(
                known.contains(&name) || COMPARED.contains(&name),
                "{name} takes a model and is on no list"
            );
            found += 1;
        }
        assert!(found > 60, "only {found} functions found");
        for name in known.iter().chain(COMPARED) {
            let name = name.trim_end_matches(" at a frequency");
            assert!(source.contains(&format!("fn {name}")), "no function {name}");
        }
        let cli = include_str!("../cli.rs");
        for flag in ROWS.iter().flat_map(|row| row.flags) {
            assert!(cli.contains(&format!("\"{flag}\"")), "no flag {flag}");
        }
        let listed: Vec<&str> = ROWS
            .iter()
            .flat_map(|row| row.flags)
            .chain(OTHER_FLAGS)
            .copied()
            .collect();
        // The arms of the parser: `"--flag" => {` and `"--one" | "--two"`.
        let arms: Vec<&str> = cli
            .lines()
            .filter(|line| {
                line.starts_with("            \"--") || line.starts_with("            | \"--")
            })
            .filter(|line| line.contains("=>") || line.contains('|'))
            .flat_map(|line| {
                line.split("=>")
                    .next()
                    .unwrap_or(line)
                    .split('"')
                    .skip(1)
                    .step_by(2)
            })
            // A line of a message can start the same way.
            .filter(|flag| !flag.contains(' '))
            .collect();
        assert!(arms.len() > 300, "only {} flags found", arms.len());
        for flag in arms {
            assert!(
                listed.iter().any(|known| {
                    flag == *known
                        || flag
                            .strip_prefix(known)
                            .is_some_and(|rest| rest.starts_with('-'))
                }),
                "{flag} is on no list: does a test compare its result with a model?"
            );
        }
    }

    #[test]
    fn each_kind_of_row_speaks_where_it_applies_only() {
        let count = |name: &str, environment| {
            let lines = warnings_of_function(name, environment);
            for line in &lines {
                assert!(line.starts_with(PREFIX) && line.contains("likely to be wrong"));
            }
            lines.len()
        };
        for environment in [false, true] {
            assert_eq!(count("hyperfine", environment), 1);
            assert_eq!(count("hessian", environment), 0);
            assert_eq!(count("quartic_force_constants", environment), 0);
            assert_eq!(count("anharmonic", environment), usize::from(environment));
        }
        let flags = |names: &[&str]| {
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        };
        assert!(warnings_of_flags(&flags(&["--nn", "--hessian", "--ir"]), true).is_empty());
        assert_eq!(
            warnings_of_flags(&flags(&["--nn", "--mcd", "--anharm"]), false).len(),
            1
        );
        assert_eq!(
            warnings_of_flags(&flags(&["--nn", "--mcd", "--anharm"]), true).len(),
            2
        );
    }
}
