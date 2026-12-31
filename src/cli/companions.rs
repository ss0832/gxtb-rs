// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Options that only configure another request.
//!
//! Alone they have nothing to act on, so the run says so instead of ignoring
//! them. Options that check this where they are read are not listed.

/// `(options, the requests that one of must be given)`.
const CONFIGURES: &[(&[&str], &[&str])] = &[
    (&["--elastic-fd"], &["--elastic", "--elastic-moduli"]),
    (
        &["--elastic-relax-ions"],
        // --toec and --foec refuse it with their own reason.
        &[
            "--elastic",
            "--elastic-moduli",
            "--christoffel",
            "--toec",
            "--foec",
        ],
    ),
    (
        &["--elastic-strain-step"],
        &["--elastic", "--elastic-moduli", "--christoffel"],
    ),
    (&["--phonon-thermo-exclude-imaginary"], &["--phonon-thermo"]),
    (&["--phonons-save", "--phonons-vectors-save"], &["--phonons"]),
    (&["--gruneisen-bulk-modulus"], &["--gruneisen"]),
    (
        &["--quartic-fc-save", "--quartic-fc-route", "--quartic-fc-step"],
        &["--quartic-fc"],
    ),
    (&["--static-dielectric-epsilon"], &["--static-dielectric"]),
    (&["--kpoints-symmetry"], &["--kpoints"]),
    (&["--bfield-no-tmag"], &["--bfield"]),
    (&["--cell-opt-fmax", "--cell-opt-smax"], &["--cell-opt"]),
    (
        &["--opt-max-iterations"],
        &["--opt", "--cell-opt", "--opt-output", "--opt-traj"],
    ),
    (
        &["--dc-buf", "--dc-cent", "--dc-smooth", "--dc-preset"],
        &["--dc"],
    ),
    (
        &["--fc-max-quanta", "--fc-max-total", "--fc-broadening"],
        &["--fc-spectrum"],
    ),
    (
        &[
            "--exafs-rpath",
            "--exafs-krange",
            "--exafs-kweight",
            "--exafs-window",
            "--exafs-temperature",
        ],
        &["--exafs"],
    ),
    (
        &["--hessian-save"],
        &["--hessian", "--hessian-analytic", "--hessian-numerical"],
    ),
    (
        &["--multipole-gradient-convention"],
        &["--multipole-gradient"],
    ),
    (
        &[
            "--nmr-broadening",
            "--nmr-fwhm",
            "--nmr-points",
            "--nmr-range",
            "--nmr-element",
            "--nmr-reference",
        ],
        &["--nmr-spectrum"],
    ),
    (
        &["--cd-fwhm", "--cd-profile", "--cd-points", "--cd-range"],
        &["--ecd-spectrum", "--vcd-spectrum"],
    ),
    (&["--vcd-origin"], &["--vcd", "--vcd-spectrum"]),
    (
        &["--td-tol"],
        &[
            "--td",
            "--mcd",
            "--td-ecd-giao",
            "--td-ecd-giao-tda",
            "--td-ecd-giao-full-phase",
        ],
    ),
    (&["--td-spectrum"], &["--td"]),
    (&["--td-broadening"], &["--td-spectrum"]),
    (&["--vib-step"], &["--ir", "--raman"]),
    (&["--vib-broadening"], &["--ir-spectrum", "--raman-spectrum"]),
];

/// The first option of `given` that configures a request `given` does not
/// hold, with the requests that it configures.
pub(crate) fn without_its_request(given: &[String]) -> Option<(&str, &'static [&'static str])> {
    let has = |name: &str| given.iter().any(|flag| flag == name);
    given.iter().find_map(|flag| {
        CONFIGURES
            .iter()
            .find(|(options, _)| options.contains(&flag.as_str()))
            .filter(|(_, requests)| !requests.iter().any(|request| has(request)))
            .map(|(_, requests)| (flag.as_str(), *requests))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn given(flags: &[&str]) -> Vec<String> {
        flags.iter().map(|flag| flag.to_string()).collect()
    }

    #[test]
    fn an_option_needs_one_of_the_requests_that_it_configures() {
        for (options, requests) in CONFIGURES {
            for option in *options {
                assert_eq!(
                    without_its_request(&given(&["--uhf", option])),
                    Some((*option, *requests))
                );
                for request in *requests {
                    // A request can itself configure another one, which is
                    // then the only thing that is missing.
                    let alone = given(&[request]);
                    let left = without_its_request(&alone);
                    assert_eq!(without_its_request(&given(&[option, request])), left);
                    assert_eq!(without_its_request(&given(&[request, option])), left);
                }
            }
        }
    }

    #[test]
    fn an_option_stands_in_one_row() {
        let mut seen = std::collections::BTreeSet::new();
        for option in CONFIGURES.iter().flat_map(|(options, _)| *options) {
            assert!(seen.insert(option), "{option} twice");
        }
    }

    #[test]
    fn the_request_of_one_option_does_not_serve_another() {
        assert_eq!(
            without_its_request(&given(&["--dc", "--dc-cent", "--exafs-kweight"])),
            Some(("--exafs-kweight", &["--exafs"][..]))
        );
    }
}
