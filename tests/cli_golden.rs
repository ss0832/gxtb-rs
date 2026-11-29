// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CLI golden tests — the printed output is an API (design §11c, the design
//! Surface completion / a compliance review).
//!
//! The CLI is the surface most users see first, and until now nothing pinned
//! what it prints: a refactor could silently drop a WARNING line, renumber a
//! table column or change a unit, and every Rust test would still pass. The surface-wiring backlog
//! caught exactly that class of change with a HAND-RUN 25-artifact before/after
//! text diff. This file is that diff, checked in.
//!
//! ## What is compared, and why not bytes
//!
//! Byte equality is the wrong bar and would make this a flake generator.
//! Several printed quantities are finite differences of a rayon-PARALLEL
//! stress/Fock reduction, so components that are pure cancellation (nominally
//! zero by symmetry) land on different last bits — and on different *signs* —
//! from one run to the next: an elastic Voigt row prints `-5.42101e-17` beside
//! physical entries of order `1e-3`, and a Born-charge diagonal prints
//! `(-0.0000, -0.0000, +0.0000)`. So each line is compared as
//!
//! 1. a **skeleton** — the line with every number replaced by a marker and
//!    runs of whitespace collapsed (a number's printed width moves the padding
//!    in the fixed-width tables, which says nothing about the output being
//!    right). The skeleton must match EXACTLY. That is what pins the WARNING
//!    text, the table headers, the units and the column order.
//! 2. the **numbers**, positionally, to [`RTOL`] — except those at the line's
//!    own cancellation floor ([`FLOOR_REL`] of the largest magnitude on the
//!    line), which only have to stay at the floor on both sides. This is the
//!    same convention as `assert_surface_parity` in `python/tests/conftest.py`.
//!
//! A line with NO numbers in it must match byte for byte.
//!
//! ## Running and regenerating
//!
//! The default `cargo test --release --test cli_golden` runs the eight cheap
//! cases: **22 s measured** on the 4-core WSL box, well inside the ~3 min
//! budget the delivery asks of a default gate. The multi-minute stencils are
//! `#[ignore]`d with their measured cost in the reason; run them with
//! `cargo test --release --test cli_golden -- --include-ignored`, which took
//! 1498 s at `--test-threads=2` (the `cubic-fc` case alone is ~24 min of it).
//!
//! Golden files live in `tests/cli_golden/<case>/` and are regenerated ONLY
//! with `GXTB_CLI_GOLDEN=regen` — deliberately an explicit opt-in, because a
//! golden test that rewrites itself on failure tests nothing. Regenerate on
//! purpose, then READ THE DIFF: it is the change to the user-visible output
//! that the delivery is claiming to make.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The binary under test — the one this `cargo test` just built.
const BIN: &str = env!("CARGO_BIN_EXE_gxtb-rs");
/// Where the checked-in golden files live.
const GOLDEN_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cli_golden");
/// Passed explicitly so the run does not depend on the CWD or on `GXTB_PARAMS`.
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");

/// Relative tolerance for the numbers above the per-line cancellation floor.
const RTOL: f64 = 1.0e-8;
/// The per-line cancellation floor, relative to the largest magnitude printed
/// on that line. A component below it is symmetry-zero noise: it only has to
/// STAY below it, on both sides.
const FLOOR_REL: f64 = 1.0e-10;
/// Absolute floor, below which two printed doubles are not comparable at all.
///
/// The per-line rule above is relative to the largest magnitude ON THAT LINE,
/// and its doc explains why: a `1e-17` beside `1e-3` entries is cancellation
/// noise. But that rule degenerates when the line's largest magnitude IS
/// tiny — the floor collapses with it, and the comparison ends up pinning
/// floating-point noise to eight significant figures.
///
/// That is not hypothetical. `--beta` prints `worst CPHF residual = 4.295e-16`;
/// after the response solver was touched it printed `1.584e-16`. Both are a
/// CONVERGED residual at machine precision — the solve stopped when it went
/// under tolerance, and exactly where it landed is a property of the
/// accumulation order, not of the physics. The line floor was
/// `4.295e-16 × 1e-10 = 4.3e-26`, so the golden demanded eight-figure
/// agreement on a number whose low bits are arithmetic-order artefacts, and a
/// correct solver change turned the gate red.
///
/// Below this floor the testable claim is "it stayed small", which is what the
/// floor rule enforces (BOTH sides must be under it) — not "it equals the
/// stored value", which is not a reproducible statement about a double at
/// `1e-16` on a quantity of order one. Above it nothing changes: the relative
/// rule still applies, so a residual that moves from `1e-16` to `1e-9` — a
/// real convergence regression — still fails.
///
/// Set at `1e-12`: four decades above where the double-precision floor of an
/// order-one accumulation sits (`~1e-16`), and four decades BELOW the smallest
/// residual any gate in this crate treats as meaningful (the ASR and
/// integrability residuals are gated at `1e-8`…`1e-6`).
const ABS_FLOOR: f64 = 1.0e-12;
/// The marker a number is replaced by in a line's skeleton. Not a printable
/// character, so it cannot collide with the `#` that starts a `.dat` comment
/// or with anything else the CLI prints.
const NUMBER_MARKER: char = '\u{1}';

// ---------------------------------------------------------------------------
// Fixtures. Embedded rather than read from `data/`, so a case's geometry is
// visible beside the numbers it produces and no unrelated edit to a shared
// data file can silently invalidate a golden.
// ---------------------------------------------------------------------------

const WATER_XYZ: &str = "\
3
water
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
";

/// The CH3 radical (`--uhf 1`): the smallest system with a hyperfine coupling
/// to report. Same geometry as `validation/oracle/parity_cases/ch3.xyz`.
const CH3_XYZ: &str = "\
4
 ch3 radical
C           -0.00000074060441        0.00000000000216       -0.00000000000000
H            1.07200439557888       -0.00000000000158        0.00000000000000
H           -0.53600182748797        0.92837930922550        0.00000000000000
H           -0.53600182748649       -0.92837930922609        0.00000000000000
";

/// H2 in a 3.2 A cubic box — the smallest cell with OPTICAL phonon branches
/// (a monatomic cell has only acoustic ones) and with virtual orbitals.
const H2BOX_XYZ: &str = "\
2
Lattice=\"3.2 0.0 0.0 0.0 3.2 0.0 0.0 0.0 3.2\" pbc=\"T T T\"
H 0.00 0.00 0.00
H 0.00 0.00 0.90
";

/// One He in a deliberately ANISOTROPIC box: a cubic box makes several Voigt
/// components degenerate, which would hide an index transposition in the
/// elastic output.
const HE_XYZ: &str = "\
1
Lattice=\"3.0 0.0 0.0 0.0 3.1 0.0 0.0 0.0 3.2\" pbc=\"T T T\"
He 0.10 0.00 0.00
";

/// H2O2 at a 90 degree HOOH dihedral, in BOHR (the case passes `--bohr`): the
/// smallest CHIRAL closed shell, and bit-identically the geometry
/// `tests/td_ecd.rs` and `magnetic::ecd`'s unit tests gate on — so the golden
/// pins the printed form of the same numbers those gates pin the physics of.
/// O-O = 1.475 A along z, O-H = 0.95 A at an O-O-H angle of 100 degrees.
const HOOH_XYZ: &str = "\
4
hydrogen peroxide, HOOH dihedral 90 deg, bohr
O  0.000000  0.000000  1.393673
O  0.000000  0.000000 -1.393673
H  1.767968  0.000000  1.705407
H  0.000000  1.767968 -1.705407
";

/// The POLAR LiH chain of `tests/piezoelectric.rs`, in BOHR (the case passes
/// `--bohr`): a chain along `x` with vacuum in `y` and `z`, so `P_x` is
/// determined by the `x` string alone and is non-zero. The SAME geometry the
/// Rust gate and the Python/ASE parity test use, so the three surfaces are
/// comparable on one fixture rather than three similar ones.
const LIH_CHAIN_XYZ: &str = "\
2
Lattice=\"8.0 0.0 0.0 0.0 16.0 0.0 0.0 0.0 16.0\" pbc=\"T T T\"
Li 0.00 0.00 0.00
H  3.00 0.00 0.00
";

fn fixture(name: &str) -> &'static str {
    match name {
        "water.xyz" => WATER_XYZ,
        "ch3.xyz" => CH3_XYZ,
        "h2box.xyz" => H2BOX_XYZ,
        "he.xyz" => HE_XYZ,
        "lih_chain.xyz" => LIH_CHAIN_XYZ,
        "hooh.xyz" => HOOH_XYZ,
        other => panic!("no embedded fixture named {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------------

/// One CLI invocation and everything it is expected to produce.
struct Case {
    /// Golden directory name, and the test function name.
    name: &'static str,
    /// Embedded fixtures to materialise in the working directory.
    inputs: &'static [&'static str],
    /// Arguments after `--params <dir>`. Save paths are RELATIVE, so the
    /// printed "written to …" lines are stable across machines.
    args: &'static [&'static str],
    /// Files the run writes into the working directory, compared as well.
    artifacts: &'static [&'static str],
}

/// Materialise the fixtures, run the binary, and compare stdout plus every
/// declared artifact against `tests/cli_golden/<case>/`.
fn run_case(case: &Case) {
    let work = std::env::temp_dir().join(format!(
        "gxtb-cli-golden-{}-{}",
        case.name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("create the golden working directory");
    for input in case.inputs {
        fs::write(work.join(input), fixture(input)).expect("write fixture");
    }

    let output = Command::new(BIN)
        .arg("--params")
        .arg(PARAMS)
        .args(case.args)
        .current_dir(&work)
        .output()
        .unwrap_or_else(|err| panic!("could not run {BIN}: {err}"));
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "case {:?} exited {:?}\nstderr:\n{stderr}",
        case.name,
        output.status.code()
    );
    // The CLI writes its diagnostics to STDOUT (that is what makes the
    // `messages` log and the printed text the same thing). Anything on stderr
    // is therefore new and unreviewed, not merely unpinned.
    assert!(
        stderr.is_empty(),
        "case {:?} wrote to stderr, which no case is expected to do:\n{stderr}",
        case.name
    );

    let golden_dir = PathBuf::from(GOLDEN_ROOT).join(case.name);
    compare(
        &golden_dir.join("stdout.txt"),
        &String::from_utf8_lossy(&output.stdout),
        &format!("{}/stdout", case.name),
    );
    for artifact in case.artifacts {
        let produced = work.join(artifact);
        let text = fs::read_to_string(&produced)
            .unwrap_or_else(|err| panic!("case {:?} did not write {artifact}: {err}", case.name));
        if case.name == "bands_dos" && *artifact == "bands.dat" {
            // In this H2 box the AO centres share x and mirror symmetry fixes
            // the even/odd eigenvectors along x. The two-point x mesh has
            // only constant and cos(k*a) terms. At k*a=pi/2 the eigenvalues
            // are therefore the arithmetic means of the respective endpoints.
            let rows: Vec<Vec<f64>> = text.lines().filter(|l| !l.starts_with('#'))
                .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect()).collect();
            assert_eq!(rows.len(), 3);
            for band in 4..6 {
                let midpoint = 0.5 * (rows[0][band] + rows[2][band]);
                assert!((rows[1][band] - midpoint).abs() <= 1.1e-10);
            }
        }
        compare(
            &golden_dir.join(artifact),
            &text,
            &format!("{}/{artifact}", case.name),
        );
    }
    let _ = fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

fn regenerating() -> bool {
    std::env::var("GXTB_CLI_GOLDEN").as_deref() == Ok("regen")
}

fn compare(golden: &Path, actual: &str, label: &str) {
    if regenerating() {
        if let Some(parent) = golden.parent() {
            fs::create_dir_all(parent).expect("create the golden directory");
        }
        fs::write(golden, actual).expect("write the golden file");
        println!("regenerated {label} -> {}", golden.display());
        return;
    }
    let expected = fs::read_to_string(golden).unwrap_or_else(|err| {
        panic!(
            "missing golden {} for {label}: {err}\n\
             regenerate with GXTB_CLI_GOLDEN=regen cargo test --release --test cli_golden \
             -- --include-ignored",
            golden.display()
        )
    });
    let expected_lines: Vec<&str> = expected.lines().collect();
    let actual_lines: Vec<&str> = actual.lines().collect();
    assert_eq!(
        expected_lines.len(),
        actual_lines.len(),
        "{label}: the output is {} lines, the golden has {}. A line appeared or \
         vanished — read the diff before regenerating.",
        actual_lines.len(),
        expected_lines.len()
    );
    for (index, (want, got)) in expected_lines.iter().zip(actual_lines.iter()).enumerate() {
        if want == got {
            continue;
        }
        compare_line(want, got, index + 1, label);
    }
}

fn compare_line(want: &str, got: &str, line: usize, label: &str) {
    let (want_skeleton, want_numbers) = tokenize(want);
    let (got_skeleton, mut got_numbers) = tokenize(got);
    // Each eigenvector has one arbitrary overall sign. Only the coefficients
    // inside parentheses in the TD configuration column share that phase.
    if label == "td_ecd/stdout" && want.contains("->") && want_skeleton == got_skeleton {
        let mut offset = 0;
        let mut phase = 1.0;
        for (index, part) in want.split('(').enumerate() {
            if index != 0 {
                if index == 1
                    && want_numbers[offset].is_sign_negative()
                        != got_numbers[offset].is_sign_negative()
                {
                    phase = -1.0;
                }
                got_numbers[offset] *= phase;
            }
            offset += tokenize(part).1.len();
        }
    }
    // A `MEASURED [...]` line reports this run's wall-clock stage timings
    // (the fail-fast stage audit): its text is pinned, its numbers
    // are the machine's, not the model's.
    if want.starts_with("MEASURED [") {
        assert_eq!(
            want_skeleton, got_skeleton,
            "{label} line {line}: the text of a MEASURED timing line differs.\n  golden: \
             {want}\n  actual: {got}"
        );
        return;
    }
    assert!(
        !want_numbers.is_empty() || want == got,
        "{label} line {line}: the line carries no numbers, so it must match \
         exactly.\n  golden: {want}\n  actual: {got}"
    );
    assert_eq!(
        want_skeleton, got_skeleton,
        "{label} line {line}: the non-numeric text differs (a header, a unit, a \
         WARNING or a column label changed).\n  golden: {want}\n  actual: {got}"
    );
    assert_eq!(
        want_numbers.len(),
        got_numbers.len(),
        "{label} line {line}: {} numbers printed, {} in the golden.\n  golden: \
         {want}\n  actual: {got}",
        got_numbers.len(),
        want_numbers.len()
    );
    // The floor is set by the LARGEST magnitude on this line: a `1e-17` beside
    // physical entries of `1e-3` is cancellation noise, while the same `1e-17`
    // on a line whose entries are all `1e-17` gets a floor of its own size
    // rather than inheriting a big one.
    //
    // That per-line rule used to be stated as "...is the quantity itself", and
    // `ABS_FLOOR` exists because that reading is wrong for the lines this crate
    // actually prints at `1e-16`: a CONVERGED CPHF residual is where the
    // iteration stopped, not a quantity. Below the absolute floor the testable
    // claim is "it stayed small" — and it takes BOTH sides to be under it, so a
    // residual that climbs out still fails.
    let scale = want_numbers
        .iter()
        .chain(got_numbers.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    // `max` with the absolute floor: the relative rule alone degenerates when
    // the line's own scale is itself at machine precision (see `ABS_FLOOR`).
    let floor = (scale * FLOOR_REL).max(ABS_FLOOR);
    for (column, (want_value, got_value)) in want_numbers.iter().zip(got_numbers.iter()).enumerate()
    {
        if want_value.abs() <= floor && got_value.abs() <= floor {
            continue;
        }
        let denominator = want_value.abs().max(got_value.abs());
        let deviation = (want_value - got_value).abs();
        assert!(
            deviation <= RTOL * denominator,
            "{label} line {line}, number {}: {got_value:e} vs golden {want_value:e} \
             (relative deviation {:.3e}, tolerance {RTOL:e}; line floor {floor:e})\n  \
             golden: {want}\n  actual: {got}",
            column + 1,
            deviation / denominator
        );
    }
}

/// Split a line into `(skeleton, numbers)`.
///
/// A number token is a decimal literal with an optional sign and an optional
/// exponent, and it must NOT be preceded by an alphanumeric character, `_` or
/// `^` — otherwise the `11` of the periodic electric-field response, the `1` of `cell.a1` and the `-3` of
/// `Eh*bohr^-3` would be read as printed values. Runs of whitespace collapse
/// to a single space in the skeleton, because a number's printed width (a sign
/// appearing or vanishing on a symmetry zero) shifts the padding of every
/// fixed-width table without changing what the table says.
fn tokenize(line: &str) -> (String, Vec<f64>) {
    let bytes = line.as_bytes();
    let mut skeleton = String::with_capacity(line.len());
    let mut numbers = Vec::new();
    let mut index = 0usize;
    let mut last_was_space = false;
    while index < bytes.len() {
        if let Some(end) = number_at(line, index) {
            let text = &line[index..end];
            numbers.push(
                text.parse::<f64>()
                    .unwrap_or_else(|_| panic!("scraped {text:?} is not a number")),
            );
            skeleton.push(NUMBER_MARKER);
            last_was_space = false;
            index = end;
            continue;
        }
        // `line` is UTF-8 and the scanner only ever splits at ASCII
        // boundaries, so stepping by the character length is safe.
        let ch = line[index..]
            .chars()
            .next()
            .expect("index is on a boundary");
        if ch.is_whitespace() {
            if !last_was_space {
                skeleton.push(' ');
            }
            last_was_space = true;
        } else {
            skeleton.push(ch);
            last_was_space = false;
        }
        index += ch.len_utf8();
    }
    (skeleton.trim().to_string(), numbers)
}

/// The end offset of the number starting at `start`, or `None`.
fn number_at(line: &str, start: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    if let Some(previous) = line[..start].chars().next_back() {
        // `_`/alphanumeric: the digits of an identifier (periodic third-order response, `cell.a1`).
        // `^`: an exponent written in text (`bohr^-3`, `Eh*bohr^3`).
        // `-`/`+`: a sign that was itself rejected — otherwise the `3` of
        // `bohr^-3` would come back as a printed value after the `-` was
        // refused. A genuine signed number always starts AT its sign.
        if previous.is_alphanumeric()
            || previous == '_'
            || previous == '^'
            || previous == '-'
            || previous == '+'
        {
            return None;
        }
    }
    let mut index = start;
    if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
        index += 1;
    }
    let integer_start = index;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
    }
    let integer_digits = index - integer_start;
    let mut fraction_digits = 0usize;
    if index < bytes.len() && bytes[index] == b'.' {
        let after_dot = index + 1;
        let mut scan = after_dot;
        while scan < bytes.len() && bytes[scan].is_ascii_digit() {
            scan += 1;
        }
        fraction_digits = scan - after_dot;
        // `1.` with no fraction is still a float literal; `.5` needs digits.
        if integer_digits > 0 || fraction_digits > 0 {
            index = scan;
        }
    }
    if integer_digits == 0 && fraction_digits == 0 {
        return None;
    }
    // An exponent only counts when it is complete: `1e` is not a number, and
    // `2e` would otherwise swallow the `e` of a unit.
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        let mut scan = index + 1;
        if scan < bytes.len() && (bytes[scan] == b'+' || bytes[scan] == b'-') {
            scan += 1;
        }
        let digits_start = scan;
        while scan < bytes.len() && bytes[scan].is_ascii_digit() {
            scan += 1;
        }
        if scan > digits_start {
            index = scan;
        }
    }
    // No trailing rule: a literal glued to a letter (`1.0000x the …`, `3D`)
    // is still the printed value, and refusing it would move that value into
    // the skeleton, where the comparison is EXACT — a fitted amplitude that
    // moved in its last digit would then fail as "the text changed".
    Some(index)
}

// ---------------------------------------------------------------------------
// Default cases (~50 s in total)
// ---------------------------------------------------------------------------

#[test]
fn cli_golden_beta() {
    run_case(&Case {
        name: "beta",
        inputs: &["water.xyz"],
        args: &["--beta", "water.xyz"],
        artifacts: &[],
    });
}

/// The static arguments of `gamma`, which are the ones that must reproduce
/// `response::second_hyperpolarizability` bit for bit: pinning the PRINTED
/// report is what keeps the standard-notation header, the tensor layout and
/// the two permutation residuals from drifting apart from that identity.
#[test]
fn cli_golden_gamma() {
    run_case(&Case {
        name: "gamma",
        inputs: &["water.xyz"],
        args: &["--gamma", "water.xyz"],
        artifacts: &[],
    });
}

/// The same object at THG arguments. Pinned SEPARATELY because the finite
/// frequency adds three things the static report has no line for - the leg
/// and pair frequencies, the lowest RPA excitation with the resonance margin,
/// and a Kleinman residual that is DISPERSION rather than round-off - and a
/// report that silently stopped printing them would still match the static
/// golden.
#[test]
fn cli_golden_gamma_thg() {
    run_case(&Case {
        name: "gamma_thg",
        inputs: &["water.xyz"],
        args: &[
            "--gamma",
            "--gamma-process",
            "thg",
            "--gamma-omega",
            "0.03",
            "water.xyz",
        ],
        artifacts: &[],
    });
}

#[test]
fn cli_golden_anharm() {
    run_case(&Case {
        name: "anharm",
        inputs: &["water.xyz"],
        args: &["--anharm", "water.xyz"],
        artifacts: &[],
    });
}

#[test]
fn cli_golden_dc() {
    run_case(&Case {
        name: "dc",
        inputs: &["water.xyz"],
        args: &["--dc", "water.xyz"],
        artifacts: &[],
    });
}

#[test]
fn cli_golden_molden() {
    run_case(&Case {
        name: "molden",
        inputs: &["water.xyz"],
        args: &["--orbitals", "--molden", "water.molden", "water.xyz"],
        artifacts: &["water.molden"],
    });
}

#[test]
fn cli_golden_response_save() {
    run_case(&Case {
        name: "response_save",
        inputs: &["water.xyz"],
        args: &["--response-save", "resp", "water.xyz"],
        artifacts: &["resp.uf.txt", "resp.dpdf.txt", "resp.dpdr.txt"],
    });
}

/// `--td-ecd` on the chiral H2O2 fixture: the ECD table AND the two extra
/// stick/grid columns of `--td-spectrum`.
///
/// What this pins that nothing else does: the UNITS line (`R` in 10^-40 esu^2
/// cm^2 and the derived 64604.7 conversion), the `vel/len` column being a
/// printed diagnostic rather than a gate, the `sum_n R_n` line printed BESIDE
/// the `max|R_n|` it has to be read against, the message that says a partial
/// manifold makes that sum a partial sum, and the `--td-spectrum` header
/// paragraph that distinguishes the R-weighted Gaussian from the molar
/// Delta-epsilon. A refactor that silently switched to the c-free 471.44
/// convention, or that dropped the "not molar Delta-epsilon" sentence, would
/// pass every physics gate in `tests/td_ecd.rs` and fail here.
/// The thresholds fix a resolved reference for the saved decimal grid. The
/// expected curves were checked pointwise against Gaussian sums of the
/// independently computed full-precision sticks.
#[test]
fn cli_golden_td_ecd() {
    run_case(&Case {
        name: "td_ecd",
        inputs: &["hooh.xyz"],
        args: &[
            "--bohr",
            "--etemp",
            "0",
            "--scf-energy-tol",
            "1e-12",
            "--scf-density-tol",
            "1e-11",
            "--scf-residual-tol",
            "1e-11",
            "--td",
            "4",
            "--td-tol",
            "1e-11",
            "--td-ecd",
            "--td-spectrum",
            "ecd.dat",
            "hooh.xyz",
        ],
        artifacts: &["ecd.dat"],
    });
}

#[test]
fn cli_golden_hyperfine() {
    run_case(&Case {
        name: "hyperfine",
        inputs: &["ch3.xyz"],
        args: &["--uhf", "1", "--hyperfine", "ch3.xyz"],
        artifacts: &[],
    });
}

#[test]
fn cli_golden_bands_dos() {
    run_case(&Case {
        name: "bands_dos",
        inputs: &["h2box.xyz"],
        args: &[
            "--kpoints",
            "2",
            "2",
            "2",
            "--bands",
            "G:0.5,0,0",
            "--bands-points",
            "3",
            "--dos",
            "--bands-save",
            "bands.dat",
            "--dos-save",
            "dos.dat",
            "h2box.xyz",
        ],
        artifacts: &["bands.dat", "dos.dat"],
    });
}

#[test]
fn cli_golden_elastic() {
    run_case(&Case {
        name: "elastic",
        inputs: &["he.xyz"],
        args: &["--elastic", "he.xyz"],
        artifacts: &[],
    });
}

/// The piezoelectric response. Seven Berry supercell reports (the reference plus `±h` on the
/// three NORMAL strains), **3.1 s measured** on the WSL box — cheap enough for
/// the default gate, which is why the shears are left out rather than the case
/// being `#[ignore]`d. A shear of a chain with vacuum tilts the vacuum vectors
/// and makes `P_x` undetermined on that column, so the six-column run would
/// spend twice the time to pin four more rows of zeros and their warnings.
///
/// What this pins that nothing else does: the two LEGS printed separately
/// (a route that drops the AES leg passes every symmetry gate), the
/// `improper`/`convective` pair and the measured deviation between the two
/// derivations, the `sampled`/`determined` lines, and the `WARNING [piezo]`
/// text that says an undetermined entry is zero BY OMISSION.
#[test]
fn cli_golden_piezo() {
    run_case(&Case {
        name: "piezo",
        inputs: &["lih_chain.xyz"],
        args: &[
            "--bohr",
            "--piezo",
            "3",
            "1",
            "1",
            "--piezo-columns",
            "xx,yy,zz",
            "--piezo-save",
            "piezo.txt",
            "lih_chain.xyz",
        ],
        artifacts: &["piezo.txt"],
    });
}

/// The design §9 spin response and α(ω) on water — three response stencils on a
/// three-atom closed shell, **0.05 s measured**, so all three ride in one
/// case.
///
/// It pins the statements that are easiest to lose in a refactor and hardest
/// to notice missing: `α(ω)` printing `ω₁` ONCE (it is a property of the
/// reference, not of a frequency), the spin sum rule and symmetry residual
/// printed BESIDE the scale they are meant to be read against, and the
/// spin-coupling header saying that SD/PSO/DSO are deferred so no `J` exists
/// for any pair — the line that keeps `K^FC` from being read as `J`.
#[test]
fn cli_golden_spin_alpha() {
    run_case(&Case {
        name: "spin_alpha",
        inputs: &["water.xyz"],
        args: &[
            "--alpha-omega",
            "0,0.05",
            "--spin-susceptibility",
            "--spin-couplings",
            "water.xyz",
        ],
        artifacts: &[],
    });
}

// ---------------------------------------------------------------------------
// The multi-minute stencils. Wired and goldened exactly like the cases above;
// they are simply too slow for a default run, so each states its measured
// cost. Run them with `-- --include-ignored`.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "112 s: one 1x1x1 BvK supercell Hessian plus the Gonze-Lee band interpolation"]
fn cli_golden_phonons() {
    run_case(&Case {
        name: "phonons",
        inputs: &["h2box.xyz"],
        args: &[
            "--phonons",
            "1",
            "1",
            "1",
            "--phonons-band",
            "0,0,0:0.5,0,0",
            "--phonons-band-points",
            "2",
            "--nac",
            "approx-mulliken",
            "--nac-epsilon",
            "2.0",
            "--phonons-save",
            "phonons_grid.dat",
            "--phonons-band-save",
            "phonons_band.dat",
            "h2box.xyz",
        ],
        artifacts: &["phonons_grid.dat", "phonons_band.dat"],
    });
}

#[test]
#[ignore = "289 s: three volume-scaled phonon calculations for the mode Grueneisen parameters"]
fn cli_golden_gruneisen() {
    run_case(&Case {
        name: "gruneisen",
        inputs: &["h2box.xyz"],
        args: &[
            "--gruneisen",
            "1",
            "1",
            "1",
            "--gruneisen-bulk-modulus",
            "25",
            "h2box.xyz",
        ],
        artifacts: &[],
    });
}

#[test]
#[ignore = "~24 min measured: the periodic cubic force-constant stencil is 6N displaced supercell Hessians, and is the long pole of the whole file"]
fn cli_golden_cubic_fc() {
    run_case(&Case {
        name: "cubic_fc",
        inputs: &["h2box.xyz"],
        args: &[
            "--cubic-fc",
            "1",
            "1",
            "1",
            "--cubic-fc-save",
            "cubicfc.dat",
            "h2box.xyz",
        ],
        artifacts: &["cubicfc.dat"],
    });
}

#[test]
#[ignore = "the third-order elastic stencil: 73 stress SCFs"]
fn cli_golden_toec() {
    run_case(&Case {
        name: "toec",
        inputs: &["he.xyz"],
        args: &["--toec", "--toec-save", "toec.dat", "he.xyz"],
        artifacts: &["toec.dat"],
    });
}

#[test]
#[ignore = "the fourth-order elastic stencil: 244 stress SCFs"]
fn cli_golden_foec() {
    run_case(&Case {
        name: "foec",
        inputs: &["he.xyz"],
        args: &["--foec", "--foec-save", "foec.dat", "he.xyz"],
        artifacts: &["foec.dat"],
    });
}

// ---------------------------------------------------------------------------
// The comparator itself
// ---------------------------------------------------------------------------

mod comparator {
    use super::*;

    #[test]
    fn identifiers_and_exponents_are_not_printed_values() {
        let (skeleton, numbers) = tokenize("Cauchy C12 - C44 = -15.249 GPa / Eh*bohr^-3");
        assert_eq!(numbers, vec![-15.249]);
        assert!(
            skeleton.contains("C12") && skeleton.contains("bohr^-3"),
            "identifier digits leaked into the number stream: {skeleton:?}"
        );
    }

    #[test]
    fn signed_zeros_and_widths_do_not_change_the_skeleton() {
        let (left, left_numbers) = tokenize("Z[0] diag = (-0.0000, -0.0000, +0.0000) e");
        let (right, right_numbers) = tokenize("Z[0] diag = (+0.0000,  0.0000, -0.0000) e");
        assert_eq!(left, right);
        assert_eq!(left_numbers.len(), right_numbers.len());
    }

    #[test]
    fn exponent_notation_parses() {
        let (_, numbers) =
            tokenize("   1   1.5245616301e-31  -5.8779828357e-17    3.1329273821e-4");
        assert_eq!(numbers.len(), 4);
        assert_eq!(numbers[0], 1.0);
        assert!((numbers[3] - 3.1329273821e-4).abs() < 1e-20);
    }

    /// The floor is per LINE, so a cancellation zero beside physical entries is
    /// tolerated while the same magnitude on an all-small line is not.
    ///
    /// The magnitudes here sit ABOVE [`ABS_FLOOR`] deliberately. This test is
    /// about the RELATIVE per-line rule — that an all-small line gets a small
    /// floor rather than inheriting a big one — and picking magnitudes under
    /// the absolute floor would make it test the floor instead, silently. The
    /// floor's own semantics are pinned by the two tests below.
    #[test]
    #[should_panic(expected = "relative deviation")]
    fn a_small_number_on_a_small_line_is_still_compared() {
        compare_line(
            "residual = 1.000000e-9",
            "residual = 2.000000e-9",
            1,
            "unit",
        );
    }

    /// Below [`ABS_FLOOR`] the testable claim is "it stayed small", not "it
    /// equals the stored value".
    ///
    /// This is the case that forced the absolute floor and it is not
    /// hypothetical: `--beta` printed `worst CPHF residual = 4.295e-16`, and
    /// after the response solver was touched it printed `1.584e-16`. Both are
    /// a CONVERGED residual at machine precision — the solve stopped when it
    /// went under tolerance, and exactly where it landed is a property of the
    /// accumulation order. The line's own scale is that same magnitude, so the
    /// relative rule alone demanded eight-figure agreement on arithmetic noise
    /// and turned a correct solver change red.
    #[test]
    fn numbers_under_the_absolute_floor_are_not_pinned_to_their_low_bits() {
        compare_line(
            "residual = 1.000000e-17",
            "residual = 2.000000e-17",
            1,
            "unit",
        );
    }

    /// The floor tolerates a pair only when BOTH sides are under it, which is
    /// what keeps it from hiding a real convergence regression.
    ///
    /// Without this test the floor would be indistinguishable from "stop
    /// checking residual lines": a residual that moves from machine precision
    /// to `1e-9` is exactly the failure the golden exists to catch, and it
    /// still fails.
    #[test]
    #[should_panic(expected = "relative deviation")]
    fn the_absolute_floor_needs_both_sides_under_it() {
        compare_line(
            "residual = 4.295000e-16",
            "residual = 1.000000e-9",
            1,
            "unit",
        );
    }

    #[test]
    fn a_cancellation_zero_beside_a_physical_entry_is_tolerated() {
        compare_line(
            "row  2.39616e-3  -5.42101e-17",
            "row  2.39616e-3   7.58942e-16",
            1,
            "unit",
        );
    }

    #[test]
    #[should_panic(expected = "non-numeric text differs")]
    fn a_changed_warning_fails() {
        compare_line(
            "toec: WARNING rotational-invariance residual exceeds 1e-6 Eh",
            "toec: NOTE rotational-invariance residual exceeds 1e-6 Eh",
            1,
            "unit",
        );
    }
}
