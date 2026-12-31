// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Task-oriented entry points shared by the binary and Python console script.
//! The existing parser remains the authority for option validation and execution.

use crate::{GxtbError, Result};

pub(super) fn response_diagnostic(args: &[String]) -> Result<()> {
    if let [help] = args
        && (help == "--help" || help == "-h")
    {
        println!("Usage: gxtb-rs --response-diagnostic REQUEST.toml");
        println!("See docs/response-diagnostics.md for requests, units and output.");
        return Ok(());
    }
    let [path] = args else {
        return Err(GxtbError::InvalidInput(
            "--response-diagnostic requires exactly one TOML request path".into(),
        ));
    };
    let request = std::fs::read_to_string(path)?;
    let (result, warnings) = crate::diagnostics::warning_sink::capture(|| {
        crate::response::diagnostic::response_diagnostic_toml(&request)
    });
    for warning in warnings {
        eprintln!("{warning}");
    }
    let result = result?;
    let report = toml::to_string(&result).map_err(|error| {
        GxtbError::InvalidInput(format!("response diagnostic output: {error}"))
    })?;
    use std::io::Write;
    std::io::stdout().lock().write_all(report.as_bytes())?;
    Ok(())
}

struct Command {
    name: &'static str,
    description: &'static str,
    flags: &'static [&'static str],
    options: &'static str,
}

const COMMANDS: &[Command] = &[
    Command {
        name: "energy",
        description: "Single-point energy, gradient, charges and dipole",
        flags: &[],
        options: "--orbitals  --molden PATH  --response-save PREFIX\n  --multipole-rank N (default 4, maximum 8)",
    },
    Command {
        name: "optimize",
        description: "Optimize atomic coordinates",
        flags: &["--opt"],
        options: "--opt-output PATH  --opt-traj PATH (default INPUT.traj.xyz)",
    },
    Command {
        name: "hessian",
        description: "Cartesian Hessian and harmonic frequencies",
        flags: &["--hessian"],
        options: "--hessian-save PATH  --hessian-numerical",
    },
    Command {
        name: "spectra",
        description: "IR and Raman vibrational spectra",
        flags: &["--ir", "--raman"],
        options: "--ir-spectrum PATH  --raman-spectrum PATH  --vib-broadening CM",
    },
    Command {
        name: "orbitals",
        description: "Orbitals and Molden export",
        flags: &["--orbitals"],
        options: "--orbitals-save PATH  --molden PATH\n  --ionic-virtuals  --ionic-shells N  --ionic-max-l L  --ionic-multiplicity M",
    },
    Command {
        name: "response",
        description: "Molecular electric, magnetic and spin response",
        flags: &[],
        options: "--polarizability  --alpha-omega W1,W2  --beta
  --gamma [--gamma-process static|thg|kerr|dc-kerr --gamma-omega W]  --hyper-raman
  --time-odd-exchange
  --magnetizability  --spin-susceptibility  --hyperfine  --stab  --stab-follow",
    },
    Command {
        name: "anharmonic",
        description: "Anharmonic nuclear derivatives: selective 3rd/4th order",
        flags: &[],
        options: "--anharm  --anharm-step X  --anharm-richardson\n  --cubic-along I,J,K:...  --quartic-along I,J,K,L:...\n  --cubic-block A,...  --quartic-block A,...  --quartic-cartesian A,B,C,D:...\n  (the FULL tensors: the cubic and quartic commands)",
    },
    Command {
        name: "cubic",
        description: "Full analytic Cartesian 3rd derivatives d3E/dR3 (molecules)",
        flags: &["--cubic-tensor"],
        options: "--cubic-tensor-save PATH (required: 'a b c value', Eh/bohr^3)\n  (the 2n+1 engine; closed and open shell; selective forms: the anharmonic command)",
    },
    Command {
        name: "quartic",
        description: "Full analytic Cartesian 4th derivatives d4E/dR4 (molecules)",
        flags: &["--quartic-tensor"],
        options: "--quartic-tensor-save PATH (required: 'a b c d value', Eh/bohr^4)\n  (the 2n+2 engine on C(3N+3,4) quadruples: 126 for H2, 495 for water - EXPENSIVE;\n   closed and open shell; selective forms: the anharmonic command)",
    },
    Command {
        name: "excited",
        description: "Excitation energies and excited-state properties",
        flags: &[],
        options: "--td N  --td-full  --td-triplet  --time-odd-exchange  --diffuse\n  --excitation-shifts PATH  --shift-derivatives-save PATH  --td-state K  --td-hessian K\n  --td-ecd  --td-ecd-giao  --td-ecd-giao-full-phase  --td-ecd-giao-tda  --td-spectrum PATH\n  --ionic-parent-excitations N  --ionic-attachment-excitations N\n  --ionic-parent-gradient K  --ionic-attachment-gradient K\n  --ionic-parent-hessian K  --ionic-attachment-hessian K\n  --ionic-spin-orbit-excitations N  --ionic-two-component-excitations N\n  --extended-tda N  --extended-rpa N\n  --extended-ground-gradient  --extended-tda-gradient K  --extended-rpa-gradient K\n  --extended-ground-hessian  --extended-tda-hessian K  --extended-rpa-hessian K\n  --ionic-mcd-curie N  --ionic-mcd-temperature K\n  --molecular-mcd-curie N  --mcd-guide-charge Q  --mcd-active-orbitals A\n  --mcd-frozen-orbitals F  --mcd-temperature K",
    },
    Command {
        name: "roks",
        description: "RO-g-xTB: the ROKS reference, its gradient, stress and Hessian",
        flags: &["--roks"],
        options: "--roks-hessian  --roks-stress  --kpoints NX NY NZ  --opt  --opt-output PATH
  (open-shell input: --multiplicity 2, 3, ... or --uhf N; guide: docs/excited-states-and-magnetism.md)",
    },
    Command {
        name: "gks",
        description: "Molecular and periodic noncollinear spinor g-xTB and nuclear derivatives",
        flags: &["--gks"],
        options: "--gks-gradient  --gks-hessian  --gks-stress  --gks-spin X,Y,Z,ANGLE_DEGREES (one per atom)\n  --gks-spin-weights  --gks-follow-instabilities  --gks-soc [--soc-zeta PATH | --soc-model unscreened-hydrogenic]\n  --kpoints NX NY NZ  --pbc T|F T|F T|F",
    },
    Command {
        name: "mrsf",
        description: "MRSF-g-xTB spin-flip singlets and triplets",
        flags: &[],
        options: "--mrsf N (required)  --mrsf-state L  --mrsf-hessian L
  --mrsf-kernel covariant|exchange  --mrsf-coupling mrsf|ci
  (input: a singlet, closed shell by default, or the triplet with --multiplicity 3;
   both run on the M_s = 1 ROKS triplet of that electron count;
   L = S0, S1, ..., T0, ...; guide: docs/excited-states-and-magnetism.md)",
    },
    Command {
        name: "stress",
        description: "Periodic stress tensor",
        flags: &["--stress"],
        options: "--kpoints N1 N2 N3",
    },
    Command {
        name: "cell-optimize",
        description: "Optimize periodic cell and atomic coordinates",
        flags: &["--cell-opt"],
        options: "--cell-opt-fmax X  --cell-opt-smax X",
    },
    Command {
        name: "elastic",
        description: "Periodic elastic constants",
        flags: &["--elastic"],
        options: "--elastic-relax-ions  --elastic-moduli  --toec  --foec",
    },
    Command {
        name: "phonons",
        description: "Periodic phonons on a supercell grid",
        flags: &[],
        options: "--phonons N1 N2 N3 (required)  --phonons-save PATH\n  --phonons-band PATH (e.g. 0,0,0:0.5,0,0)  --phonons-band-save PATH",
    },
    Command {
        name: "periodic",
        description: "Periodic dielectric, polarization and force constants",
        flags: &[],
        options: "--dielectric-tensor N1 N2 N3  --born-charges N1 N2 N3\n  --berry-polarization N1 N2 N3  --piezo N1 N2 N3\n  --cubic-fc N1 N2 N3  --quartic-fc N1 N2 N3",
    },
];

fn overview() {
    eprintln!("Usage: gxtb-rs COMMAND INPUT.xyz [OPTIONS]\n\nCommands:");
    for command in COMMANDS {
        eprintln!("  {:16} {}", command.name, command.description);
    }
    eprintln!("\nResponse diagnostics: gxtb-rs --response-diagnostic REQUEST.toml");
    eprintln!(
        "\nHelp: gxtb-rs COMMAND --help\n      gxtb-rs --help-all\n\nCommon: --params PATH  --charge INT  --multiplicity INT  --bohr\n        --etemp K  --alpb SOLVENT  --cpcmx SOLVENT|eps:VALUE\n\nExamples:\n  gxtb-rs energy water.xyz\n  gxtb-rs optimize water.xyz --opt-output optimized.xyz\n  gxtb-rs hessian water.xyz --hessian-save hessian.dat\n\nThe existing gxtb-rs [OPTIONS] INPUT.xyz syntax is also supported.\nTraining: gxtb-rs-train --help"
    );
}

/// Whether `name` is one of the task commands [`prepare`] understands.
///
/// The option parser uses it to tell a misplaced command word apart from a
/// second input file, so that the two get different refusals.
pub(crate) fn is_command_name(name: &str) -> bool {
    COMMANDS.iter().any(|command| command.name == name)
}

pub(super) fn prepare(mut args: Vec<String>) -> Result<Option<Vec<String>>> {
    if args.is_empty() {
        overview();
        return Ok(None);
    }
    // A word is a command only when it is not also a file the user could
    // mean: an input named `energy` or `help` stays an input.
    let names_a_file = std::path::Path::new(&args[0]).exists();
    if args[0] == "help" && !names_a_file {
        args.remove(0);
        args.push("--help".into());
    }
    let command = if names_a_file {
        None
    } else {
        COMMANDS.iter().find(|command| command.name == args[0])
    };
    let help = args.iter().any(|arg| arg == "--help" || arg == "-h");
    if help {
        if let Some(command) = command {
            eprintln!(
                "Usage: gxtb-rs {} INPUT.xyz [OPTIONS]\n\n{}\n\nOptions:\n  {}\n\nCommon options:\n  --params PATH  --charge INT  --multiplicity INT  --angstrom  --bohr\n  --etemp K  --scf-max-cycles N  --scf-verbose\n  --alpb SOLVENT  --cpcmx SOLVENT|eps:VALUE\n\nComplete option reference: gxtb-rs --help-all",
                command.name, command.description, command.options
            );
        } else {
            overview();
        }
        return Ok(None);
    }
    if let Some(command) = command {
        args.remove(0);
        if command.name == "excited" && !args.iter().any(|a| matches!(
            a.as_str(), "--td" | "--ionic-parent-excitations" | "--ionic-attachment-excitations"
              | "--ionic-parent-gradient" | "--ionic-attachment-gradient"
              | "--ionic-parent-hessian" | "--ionic-attachment-hessian"
              | "--extended-ground-gradient" | "--extended-tda-gradient" | "--extended-rpa-gradient"
              | "--extended-ground-hessian" | "--extended-tda-hessian" | "--extended-rpa-hessian"
              | "--ionic-spin-orbit-excitations" | "--ionic-two-component-excitations"
              | "--ionic-mcd-curie"
              | "--molecular-mcd-curie" | "--extended-tda" | "--extended-rpa"
              | "--td-ecd-giao" | "--td-ecd-giao-full-phase" | "--td-ecd-giao-tda"
        )) {
            return Err(GxtbError::InvalidInput(
                "excited requires an excited-state or molecular Curie request (see excited --help)".into()
            ));
        }
        for required in match command.name {
            "mrsf" => &["--mrsf"][..],
            "cubic" => &["--cubic-tensor-save"][..],
            "quartic" => &["--quartic-tensor-save"][..],
            "phonons" => &["--phonons"][..],
            _ => &[],
        } {
            if !args.iter().any(|arg| arg == required) {
                return Err(GxtbError::InvalidInput(format!(
                    "{} requires {required}; use '{} --help'",
                    command.name, command.name
                )));
            }
        }
        for flag in command.flags {
            args.insert(0, (*flag).into());
        }
    }
    Ok(Some(args))
}
