// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CLI flag-combination matrix — the SURFACE test the unit tests cannot be.
//!
//! FOUR times a feature passed every unit test and then broke where a user
//! meets it: an ASE optimisation raised on its last step because a non-property
//! key had been put into `calc.results`; `--beta` printed a different number
//! than the library because the CLI still routed through an old path;
//! `gxtb-rs --scf-density-tol 1e-3 water.xyz` printed NO ENERGY AT ALL because
//! an export-only density check stood on the energy path; and `--raman`'s help
//! described a route that had been replaced. None of the four is visible from
//! inside the library. All four are visible from the outside, in one command
//! line — and each now has a named regression below
//! ([`the_beta_the_cli_prints_is_the_beta_the_library_computes`],
//! [`a_loose_scf_density_tolerance_still_prints_the_energy`],
//! [`the_raman_help_describes_the_route_the_run_takes`]) alongside the sweep.
//!
//! `cli_golden.rs` pins WHAT a handful of chosen invocations print. This file
//! is the complementary axis: it says nothing about the numbers and everything
//! about the reachability of the surface — every flag the parser accepts, alone
//! and in every PAIR, must either produce a result or refuse in the crate's own
//! words.
//!
//! # The contract, per invocation
//!
//! 1. exit 0 with a parseable result (non-empty stdout, at least one number,
//!    and no `NaN`/`inf` token anywhere in it), **or**
//! 2. a TYPED REFUSAL: non-zero exit whose stderr is the CLI's own
//!    `error: <reason>` line and whose reason is on [`EXPECTED`], the
//!    documented list of incompatibilities.
//!
//! Anything else fails the test with the full command line and the captured
//! output: a Rust panic, a `RUST_BACKTRACE` hint, an empty stderr with a
//! non-zero exit, a timeout, or a refusal whose reason is not documented.
//!
//! [`EXPECTED`] is an asset in its own right — it is the machine-readable
//! statement of which flags cannot be combined and why. It is checked in BOTH
//! directions: an undocumented refusal fails, and so does a documented one that
//! nothing triggers any more. A stale entry is as much a bug as a missing one,
//! because it means a refusal quietly turned into something else.
//!
//! [`KNOWN_BUGS`] is the deliberately separate third bucket: combinations that
//! SHOULD work, do not, and whose defect lives outside this file's ownership.
//! Recording them keeps the matrix green without stating that they are fine, and
//! the same both-directions rule applies — fixing one fails the test until the
//! entry is deleted.
//!
//! # Why pairs and not the power set
//!
//! 90 flags is `2^90` combinations. Every cross-flag bug this crate has had
//! involved exactly two flags (`--toec-save` without `--toec`, `--bands`
//! without `--kpoints`, `--nn` with `--ir`, `--nac-epsilon` with
//! `--nac replace:FILE`), so the matrix runs every flag ALONE on each fixture
//! and every unordered PAIR once. That is 2-wise coverage: `O(N^2)` runs
//! instead of `O(2^N)`, and it is where the interactions actually live.
//!
//! # Fixtures
//!
//! The smallest systems on which each half of the CLI means anything, chosen
//! for cost as well as coverage — a pair matrix multiplies the per-run cost by
//! thousands, so the periodic cell is a 7 Å box (0.3 s) rather than the 3.2 Å
//! one of `cli_golden` (4.0 s): a *larger* cell is *cheaper* because fewer
//! lattice images fall inside the real-space cutoffs.
//!
//! # Cost and tiers
//!
//! The default tier is everything that runs in well under a second per
//! invocation. Seven DRIVER flags cost tens of seconds to minutes even on
//! these fixtures and are `#[ignore]`d into [`heavy_tier`], with their measured
//! cost in the table. A flag that merely CONFIGURES a heavy driver
//! (`--toec-save`, `--phonons-band`, `--nac`, …) stays in the default tier:
//! alone it is refused instantly, which is exactly the interaction worth
//! pinning cheaply.
//!
//! # Running
//!
//! ```text
//! cargo test --release --test cli_matrix                    # default tier
//! cargo test --release --test cli_matrix -- --ignored       # heavy tier
//! GXTB_CLI_MATRIX_REPORT=/tmp/matrix.tsv cargo test --release --test cli_matrix
//! GXTB_CLI_MATRIX_JOBS=4 cargo test --release --test cli_matrix
//!
//! # the pip console script through the SAME matrix
//! maturin develop --release
//! GXTB_CLI_MATRIX_BIN=$VIRTUAL_ENV/bin/gxtb-rs cargo test --release --test cli_matrix
//! ```
//!
//! `GXTB_CLI_MATRIX_ONLY=--elastic,--toec` runs only the invocations that hold
//! one of these flags, and `alone` stands for every flag by itself.
//! `GXTB_CLI_MATRIX_REPORT` writes every invocation and its outcome as a TSV —
//! the tool for curating [`EXPECTED`] after a deliberate CLI change. Read the
//! diff; do not paste new reasons in blind. `GXTB_CLI_MATRIX_BIN` points the
//! whole matrix at another executable, which is how the pip console script
//! (`gxtb-rs` in a venv) is put through the identical matrix: one parser, one
//! help text, one set of refusals, proven rather than assumed. Re-measured
//! from `/tmp` — a directory with no checkout and no
//! `data/parameters` under it, and with `GXTB_PARAMS` unset in the ambient
//! environment: the console script produced the same 3735 outcomes as the
//! native binary, with the same exit code, invocation for invocation (2387
//! results, 1348 documented refusals, 0 failures). It is ~4x slower in wall
//! clock and every second of that is Python interpreter startup, paid 3735
//! times.
//!
//! Both entry points use the embedded standard tables and honor explicit external overrides.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The binary under test: the one this `cargo test` just built, unless
/// `GXTB_CLI_MATRIX_BIN` points somewhere else (the pip console script).
fn binary() -> PathBuf {
    match std::env::var_os("GXTB_CLI_MATRIX_BIN") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env!("CARGO_BIN_EXE_gxtb-rs")),
    }
}

/// External reference data for parity checks against the built-in defaults.
const PARAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters");
/// A shipped solvent table, for `--alpb-params`.
const ALPB_TSV: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/parameters/solvation/alpb_water.tsv"
);

/// The parser, as source. Read at COMPILE time so the classification below
/// cannot drift from the arm list it claims to enumerate.
const CLI_SOURCE: &str = concat!(
    include_str!("../src/cli.rs"),
    "\n",
    include_str!("../src/cli/vibronic_absorption.rs"),
    "\n",
    include_str!("../src/cli/hall.rs"),
    "\n",
    include_str!("../src/cli/generalized_ks.rs"),
    "\n",
    include_str!("../src/cli/virtual_orbitals.rs"),
);

/// Per-invocation wall-clock ceiling in the default tier. A HANG DETECTOR, not
/// a performance budget: 3735 invocations are 1780 s of serial work, so the
/// mean is 0.5 s and the slowest measured is 39 s (`--anharm-richardson` on the
/// radical, two step sizes of `2 × N_modes` analytic Hessians). The margin to
/// 300 s is deliberate — the ceiling was 120 s and merely QUEUED runs reached
/// it on a loaded box, which reports "hung" for something that was waiting.
const CHEAP_TIMEOUT: Duration = Duration::from_secs(300);
/// Per-invocation ceiling in the heavy tier. `--cell-opt` is the reason it is
/// this large; see [`HEAVY_COST`].
const HEAVY_TIMEOUT: Duration = Duration::from_secs(2700);

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The four systems the matrix runs on. Embedded, so a case's geometry is
/// visible beside the behaviour it produces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fixture {
    /// H2 — the smallest molecule with a bond, a gradient and a virtual orbital.
    H2,
    /// Water — the smallest polyatomic: a dipole, a real IR spectrum, 3N > 6.
    Water,
    /// The CH3 radical — one unpaired electron, so the unrestricted branch of
    /// every property is the one that runs.
    Radical,
    /// H2 in a 7.0 x 7.1 x 7.2 Å box — a two-atom periodic cell with OPTICAL
    /// phonon branches (a monatomic cell has only acoustic ones) and no
    /// accidental Voigt degeneracy (the sides differ).
    Cell,
}

impl Fixture {
    const ALL: [Fixture; 4] = [Fixture::H2, Fixture::Water, Fixture::Radical, Fixture::Cell];

    fn file_name(self) -> &'static str {
        match self {
            Fixture::H2 => "h2.xyz",
            Fixture::Water => "water.xyz",
            Fixture::Radical => "ch3.xyz",
            Fixture::Cell => "h2box.xyz",
        }
    }

    fn text(self) -> &'static str {
        match self {
            Fixture::H2 => "2\nh2\nH 0.000000 0.000000 0.000000\nH 0.000000 0.000000 0.740000\n",
            Fixture::Water => {
                "3\nwater\nO  0.000000  0.000000  0.117300\n\
                 H  0.000000  0.757200 -0.469200\nH  0.000000 -0.757200 -0.469200\n"
            }
            Fixture::Radical => {
                "4\nch3 radical\n\
                 C  -0.00000074060441   0.00000000000216  -0.00000000000000\n\
                 H   1.07200439557888  -0.00000000000158   0.00000000000000\n\
                 H  -0.53600182748797   0.92837930922550   0.00000000000000\n\
                 H  -0.53600182748649  -0.92837930922609   0.00000000000000\n"
            }
            Fixture::Cell => {
                "2\nLattice=\"7.0 0.0 0.0 0.0 7.1 0.0 0.0 0.0 7.2\" pbc=\"T T T\"\n\
                 H 0.00 0.00 0.00\nH 0.00 0.00 0.74\n"
            }
        }
    }

    /// Arguments the fixture itself needs, before any flag under test.
    /// The radical is a doublet and has to be told so.
    fn base_args(self) -> &'static [&'static str] {
        match self {
            Fixture::Radical => &["--uhf", "1"],
            _ => &[],
        }
    }
}

// ---------------------------------------------------------------------------
// The flag classification — the data this whole file is built on
// ---------------------------------------------------------------------------

/// Where a flag can be used. Not a hint: a `Molecular` flag on [`Fixture::Cell`]
/// (and vice versa) is EXPECTED to be refused, and that refusal is one of the
/// things [`EXPECTED`] pins.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    /// Meaningful on any input.
    Any,
    /// Refused (or meaningless) with a periodic cell.
    Molecular,
    /// Refused (or meaningless) without a periodic cell.
    Periodic,
}

/// What running this flag COSTS, which is what decides its tier.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cost {
    /// Sub-second on these fixtures. Default tier.
    Cheap,
    /// Tens of seconds to minutes even on a two-atom cell: `#[ignore]`d into
    /// [`heavy_tier`]. Only DRIVERS are heavy; the flags that configure them
    /// stay cheap, because alone they are refused before any SCF.
    Heavy,
}

/// One flag the parser accepts, and everything the matrix needs to drive it.
struct Flag {
    /// Exactly as the parser matches it.
    name: &'static str,
    /// The value tokens that follow it. Empty = a boolean switch. The count is
    /// the flag's ARITY and is self-checking: get it wrong and the flag eats
    /// the input path, which the contract reports as a failure.
    values: &'static [&'static str],
    domain: Domain,
    cost: Cost,
    /// Why this classification. Reviewed by a human, not derived.
    note: &'static str,
}

/// Placeholder tokens resolved per run by [`resolve_value`] — an absolute path
/// or a fixture-dependent number that cannot be a literal in this table.
const PARAMS_DIR: &str = "<params>";
const NN_CKPT: &str = "<nn-checkpoint>";
const SOC_ZETA: &str = "<soc-zeta-tsv>";
const ALPB_FILE: &str = "<alpb-tsv>";
const UNPAIRED: &str = "<unpaired>";
const MULTIPLICITY: &str = "<multiplicity>";

/// Every flag `src/cli.rs` matches, classified. Kept in the parser's own order
/// so a reviewer can read the two side by side.
///
/// [`every_parser_flag_is_classified`] fails if the parser grows a flag that
/// is not here, or if this table names one the parser does not accept — so a
/// new flag cannot reach users without being classified first.
const FLAGS: &[Flag] = &[
    Flag {
        name: "--params",
        values: &[PARAMS_DIR],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "explicit parameter directory; outranks GXTB_PARAMS and the embedded defaults",
    },
    Flag {
        name: "--charge",
        values: &["0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "neutral: the value every fixture already is, so it changes nothing but the code path",
    },
    Flag {
        name: "--multiplicity",
        values: &[MULTIPLICITY],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the fixture's own multiplicity (2 for the radical) — a wrong one is an input error, not a combination",
    },
    Flag {
        name: "--uhf",
        values: &[UNPAIRED],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "unpaired-electron spelling of --multiplicity",
    },
    Flag {
        name: "--bohr",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "reinterprets the SAME coordinates as bohr, so the fixtures become compressed but valid systems",
    },
    Flag {
        name: "--angstrom",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the default, stated explicitly",
    },
    Flag {
        name: "--static-state",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the non-SCF path: ONE pass at the neutral reference state, no SCC. `ElectronicState::neutral` carries zero atomic charges and no density, so every electronic term comes out exactly zero and the total IS the classical repulsion. It therefore pairs with almost nothing: the flag now refuses every partner except the parameter-store and geometry group (--params, --set-param, --scale-term, --bohr, --angstrom), where before it accepted them all and ignored them. Domain::Any because the refusal on the CELL fixture is its own documented entry, not a category error the table should hide",
    },
    Flag {
        name: "--scf-verbose",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "per-cycle SCC trace on stdout",
    },
    Flag {
        name: "--mixer",
        values: &["cdiis"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "an explicitly named mixer rather than the automatic choice",
    },
    Flag {
        name: "--orbitals",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "MO table",
    },
    Flag {
        name: "--phonons-band",
        values: &["0,0,0:0.5,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonons; alone it is refused before any SCF, which is the cheap half of the pair",
    },
    Flag {
        name: "--phonons-band-points",
        values: &["3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonons-band",
    },
    Flag {
        name: "--phonons-band-save",
        values: &["band.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonons-band",
    },
    Flag {
        name: "--nac",
        values: &["report"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "report mode needs no external Born-charge file, so the flag is exercised without a second fixture",
    },
    Flag {
        name: "--nac-epsilon",
        values: &["2.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --nac",
    },
    Flag {
        name: "--phonons",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "one analytic supercell Hessian: 24 s on the 7 A cell",
    },
    Flag {
        name: "--phonons-save",
        values: &["phonons.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonons",
    },
    Flag {
        name: "--gruneisen",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "three supercell Hessians: 47 s on the 7 A cell",
    },
    Flag {
        name: "--gruneisen-bulk-modulus",
        values: &["100"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --gruneisen",
    },
    Flag {
        name: "--phonons-vectors-save",
        values: &["vectors.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonons (the polarization-vector table)",
    },
    Flag {
        name: "--phonon-thermo",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "one supercell Hessian, then closed-form BZ sums (design §18 (phonon thermodynamics)); refuses an imaginary mode by default",
    },
    Flag {
        name: "--phonon-thermo-exclude-imaginary",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --phonon-thermo",
    },
    Flag {
        name: "--crystal-ir",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "one analytic supercell Hessian plus the Born charges, then closed-form algebra \
               (design §18.2 (crystal lattice IR)); needs --crystal-ir-epsilon and --crystal-ir-damping, both \
               INPUTS with no default",
    },
    Flag {
        name: "--crystal-ir-epsilon",
        values: &["2.5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir (eps_infinity, REQUIRED)",
    },
    Flag {
        name: "--crystal-ir-damping",
        values: &["4.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir (gamma in cm^-1, REQUIRED and never modelled)",
    },
    Flag {
        name: "--crystal-ir-save",
        values: &["crystal_ir.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir (the spectrum file)",
    },
    Flag {
        name: "--crystal-ir-points",
        values: &["64"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir; 64 rather than the default 1000 keeps the paired \
               heavy run cheap",
    },
    Flag {
        name: "--crystal-ir-stop",
        values: &["800"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir (the upper frequency)",
    },
    Flag {
        name: "--crystal-ir-born",
        values: &["model"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --crystal-ir (which Born charges)",
    },
    Flag {
        name: "--elph",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "the electron-phonon vertex, alpha^2 F, lambda and the Allen-Dynes FIT T_c (design §18.4 (electron-phonon coupling)): one DFPT input build plus 3N CPHF solves per q, twice. Needs a SMEARED (metallic) ground state and the three INPUTS --elph-smearing / --elph-phonon-smearing / --elph-mu-star, none of which has a default",
    },
    Flag {
        name: "--elph-q-mesh",
        values: &["1", "1", "1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (each factor must DIVIDE the replication)",
    },
    Flag {
        name: "--elph-smearing",
        values: &["0.01"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (sigma_F in Hartree, REQUIRED, electronic scale)",
    },
    Flag {
        name: "--elph-phonon-smearing",
        values: &["5e-5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (sigma_ph in Hartree, REQUIRED, phonon scale -- a SEPARATE input from --elph-smearing)",
    },
    Flag {
        name: "--elph-mu-star",
        values: &["0.1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (mu* of the Allen-Dynes FIT FORMULA, REQUIRED)",
    },
    Flag {
        name: "--elph-smearing-ladder",
        values: &["0.02,0.01,0.005"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (the sigma_F convergence sweep)",
    },
    Flag {
        name: "--elph-points",
        values: &["64"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph; 64 rather than the default 512 keeps the paired heavy run cheap",
    },
    Flag {
        name: "--elph-acoustic-cutoff",
        values: &["10"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (cm^-1 below which a branch is EXCLUDED and named)",
    },
    Flag {
        name: "--elph-save",
        values: &["elph_a2f.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elph (the alpha^2 F spectrum file)",
    },
    Flag {
        name: "--electrostriction",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "M_ijkl = (1/4pi) d eps_inf_ij / d eps_kl (design §13 row 'piezoelectric e / electrostriction'): 1 + 6 x (probed columns) eps_inf solves, each a d/dk field response on the BvK torus. A LABELLED finite difference -- the analytic (eps, F, F) assembly is a typed refusal naming the periodic field leg",
    },
    Flag {
        name: "--electrostriction-route",
        values: &["strain-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --electrostriction; 'analytic' is a typed NotImplemented and is covered by EXPECTED rather than run here",
    },
    Flag {
        name: "--electrostriction-step",
        values: &["2e-2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --electrostriction (the COARSEST Voigt amplitude; h/2 and h/4 follow)",
    },
    Flag {
        name: "--electrostriction-columns",
        values: &["xx"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --electrostriction; ONE column rather than six keeps the paired heavy run cheap",
    },
    Flag {
        name: "--electrostriction-rotation-probe",
        values: &["yz"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --electrostriction: the antisymmetric-deformation measurement that makes M_ijkl = M_ijlk non-vacuous, since a symmetric Voigt probe cannot resolve that part at all",
    },
    Flag {
        name: "--piezo-higher",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "d e / d eps, the (F, eps, eps) third derivative: one piezoelectric tensor per corner, six corners per direction, each itself a strain difference of the reduced Berry phase",
    },
    Flag {
        name: "--piezo-higher-route",
        values: &["strain-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher; 'analytic' is a typed NotImplemented covered by EXPECTED",
    },
    Flag {
        name: "--piezo-higher-inner-step",
        values: &["1e-3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher (the step INSIDE each piezoelectric tensor)",
    },
    Flag {
        name: "--piezo-higher-outer-step",
        values: &["6.4e-2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher (the COARSEST outer amplitude; below 4x the inner step it is REFUSED, because the outer probes would sit inside the inner stencil)",
    },
    Flag {
        name: "--piezo-higher-columns",
        values: &["xx"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher (the I columns of e)",
    },
    Flag {
        name: "--piezo-higher-directions",
        values: &["xx"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher (the J directions differentiated along); ONE direction keeps the paired heavy run cheap",
    },
    Flag {
        name: "--piezo-higher-relax-ions",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --piezo-higher: the RELAXED-ION derivative, reported separately and never summed with the clamped one. Every strained corner is relaxed at fixed cell first, which is most of the cost",
    },
    Flag {
        name: "--qha",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "quasi-harmonic V(T): one analytic supercell Hessian PER SAMPLED VOLUME (five by \
               default), which is the cost (design §18.2 (quasi-harmonic expansion and thermal transport))",
    },
    Flag {
        name: "--qha-scales",
        values: &["0.98,0.99,1.0,1.01,1.02"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --qha (the volume grid); a tighter range than the default keeps the \
               paired heavy run inside its budget",
    },
    Flag {
        name: "--qha-temperatures",
        values: &["0,300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --qha; two temperatures instead of seven",
    },
    Flag {
        name: "--qha-form",
        values: &["vinet"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --qha (which equation of state is fitted to F(V,T))",
    },
    Flag {
        name: "--christoffel",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "one elastic tensor (the analytic 2n+1 route by default), then closed-form \
               algebra per direction (design §18.2 (derived elastic quantities))",
    },
    Flag {
        name: "--christoffel-fd",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --christoffel (the finite-difference cross-gate tensor)",
    },
    Flag {
        name: "--christoffel-grid",
        values: &["8"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --christoffel; 8 rather than the default 24 keeps the paired heavy \
               run cheap",
    },
    Flag {
        name: "--christoffel-direction",
        values: &["1,1,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --christoffel (an extra propagation direction)",
    },
    Flag {
        name: "--christoffel-strain",
        values: &["1e-3,0,0,0,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "applies engineering strain to the reference used by --christoffel",
    },
    Flag {
        name: "--elastic-moduli",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "the same elastic tensor as --elastic on the SAME route (analytic 2n+1 by default, the finite-difference cross gate under --elastic-fd or when the analytic route is blocked, NAMED on a `source:` line), then the Born criteria and the averages (design §18 (derived elastic quantities)); honours --elastic-relax-ions / --elastic-strain-step (the latter inert on the analytic route)",
    },
    Flag {
        name: "--eos",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "seven single points on an isotropic volume scan, two closed-form fits (design §18 (the equation of state))",
    },
    Flag {
        name: "--quartic-fc",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "the analytic 2n+2 tensor on the supercell by default (the periodic frozen-kernel Jet; 217 supercell Hessians on a two-atom primitive cell with two replicas on the hessian-differences route); requires --quartic-fc-save",
    },
    Flag {
        name: "--quartic-fc-save",
        values: &["phi4.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quartic-fc",
    },
    Flag {
        name: "--quartic-fc-step",
        values: &["1.5e-2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quartic-fc (the hessian-differences route only)",
    },
    Flag {
        name: "--quartic-fc-route",
        values: &["hessian-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quartic-fc (the cross-gate route)",
    },
    Flag {
        name: "--static-dielectric",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "one supercell Hessian plus the model Born charges (design §18 (static dielectric response and crystal IR)); requires --static-dielectric-epsilon",
    },
    Flag {
        name: "--static-dielectric-epsilon",
        values: &["2.4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --static-dielectric",
    },
    Flag {
        name: "--dielectric-tensor",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "three d/dk field response solves on top of one supercell SCF: 0.19 s on the 7 A cell (measured, RAYON_NUM_THREADS=1) — a response DRIVER that is nonetheless sub-second here, because the Gamma-only torus has one k point",
    },
    Flag {
        name: "--quantum-metric",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "the metric of the occupied bands: one supercell SCF and the d/dk operators, no \
               response solve",
    },
    Flag {
        name: "--quantum-metric-save",
        values: &["metric.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quantum-metric",
    },
    Flag {
        name: "--periodic-beta",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "the periodic first hyperpolarizability (periodic β): the three d/dk field legs of \
               --dielectric-tensor, the closed-form covariant leg and six third-kernel \
               evaluations on top of one supercell SCF; sub-second on the Gamma-only 7 A cell, \
               and the same through the per-spin assembly (open-shell periodic β) when --unrestricted \
               splits it. Refused by name on a molecule (no cell)",
    },
    Flag {
        name: "--periodic-raman",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "the periodic Raman tensor (periodic Raman): the three d/dk field legs, six pair solves \
               with the second-order Fock, the 3N_super F_R columns, the frozen-kernel Jet \
               along every displacement pattern and the periodic AES map derivative on top of \
               one supercell SCF — the Jet evaluations put it in the heavy tier even on the \
               Gamma-only cell. Refused by name on a molecule (no cell)",
    },
    Flag {
        name: "--periodic-raman-modes",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --periodic-raman (adds the Gamma modes of the folded supercell \
               Hessian); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--dielectric-q",
        values: &["2", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "the finite-q dielectric function (the finite-q dielectric response): one q-phased kernel and one \
               (k+q, k) solve on a 2x1x1 torus; ALONE it is refused BEFORE any SCF (the q point \
               is required), the pair with --dielectric-q-point computes on the cell and is \
               refused by name on a molecule and, through the kernel, on --unrestricted",
    },
    Flag {
        name: "--dielectric-q-point",
        values: &["0.5,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the fractional q of --dielectric-q; alone it configures nothing and is refused \
               BEFORE any SCF",
    },
    Flag {
        name: "--dielectric-tensor-save",
        values: &["eps_inf.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --dielectric-tensor; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--born-charges",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "the model route by default (3*nat CPHF charge-flow columns): 2.0 s on the 7 A cell, the same order as --opt on H2 and for the same reason kept in the default tier — the cross-flag interactions worth pinning are the cheap half",
    },
    Flag {
        name: "--born-charges-source",
        values: &["dfpt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --born-charges; 'dfpt' deliberately rather than the default 'model', so the pair exercises the FIRST-PRINCIPLES route (2.2 s on the 7 A cell) that the default never takes",
    },
    Flag {
        name: "--born-charges-save",
        values: &["born.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --born-charges; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--berry-polarization",
        values: &["3", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "0.29 s on the 7 A cell. THREE divisions along the first axis on purpose: a Wilson loop needs at least three k points along a direction to exist, and [1,1,1] is refused outright — so a [1,1,1] value here would pin the refusal and never the computation",
    },
    Flag {
        name: "--berry-polarization-save",
        values: &["berry.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --berry-polarization; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--quantum-hall",
        values: &["2", "2", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        // It is NOT runnable alone: --quantum-hall-field has no default on
        // purpose (design §8.8 forbids inventing a flux), so the singleton run
        // is a documented refusal and the PAIR with the field is the
        // computation. That asymmetry is the point of listing both.
        note: "the magnetic supercell at a commensurate flux plus the TKNN integer of every filling; refused ALONE, because neither --quantum-hall-flux nor --quantum-hall-field has a default (a flux nobody asked for is the silent snap design §8.8 forbids). The torus is (2,2,1) and not (1,1,1) because a one-cell in-plane torus folds every image of an in-plane bond onto T = 0, which the library refuses rather than answering with a silently zero flux",
    },
    Flag {
        name: "--quantum-hall-flux",
        values: &["1/3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        // The FRACTION, not a field: the admissible set IS the set of
        // fractions, so a fraction cannot be incommensurate and the pair
        // --quantum-hall + --quantum-hall-flux exercises the COMPUTATION
        // rather than the quantization refusal. A float field on this cell
        // would be exact only to whatever the Angstrom->bohr constant makes
        // it, and the matrix would then pin a refusal by accident.
        note: "the flux per cell as an exact fraction of the flux quantum; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--quantum-hall-field",
        values: &["1.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the alternative spelling of --quantum-hall-flux, as a field in atomic units; this VALUE is deliberately not commensurate on the 7 A cell, so the pair with --quantum-hall pins the INCOMMENSURATE refusal (the one design §8.8 gate 5 owns) while --quantum-hall-flux pins the computation",
    },
    Flag {
        name: "--quantum-hall-spin",
        values: &["alpha"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "which channel of a collinear open-shell reference the magnetic bands come from; refused alone BEFORE any SCF, and refused on a closed-shell reference (which has only one channel) only once a flux is also given, which the pair matrix does not reach",
    },
    Flag {
        name: "--quantum-hall-plane",
        values: &["1", "2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the two lattice axes the flux threads (the default); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--quantum-hall-max-q",
        values: &["16"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the magnetic-supercell budget; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--quantum-hall-mesh",
        values: &["4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "k divisions per plane axis for the plaquette sum, at the cheap end of the legal range; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--quantum-hall-save",
        values: &["hall.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quantum-hall; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--wannier-flow",
        values: &["2", "2", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        // Runnable ALONE: every modifier has a default that names a geometric
        // choice (which plane, how finely), not a physical condition. Nothing
        // here is of the kind design §8.8 forbids defaulting.
        note: "hybrid Wannier charge centres and their flow (Wannier charge centres), plus the SAME Chern number through the Fukui-Hatsugai-Suzuki plaquette sum, which is a genuinely different algorithm; two routes agreeing is worth more than either alone, and the plaquette algebra is not touched",
    },
    Flag {
        name: "--wannier-flow-axes",
        values: &["1", "2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the loop axis then the flow axis (the default); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--wannier-flow-loop",
        values: &["6"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Wilson-loop divisions, at the cheap end; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--wannier-flow-points",
        values: &["6"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "flow points across the zone, at the cheap end; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--wannier-flow-offset",
        values: &["0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the third axis' fractional coordinate (the default); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--wannier-flow-spin",
        values: &["alpha"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "which channel of a collinear open-shell reference to follow; refused alone BEFORE any SCF, and refused on a closed-shell reference once --wannier-flow is also given",
    },
    Flag {
        name: "--wannier-flow-save",
        values: &["wcc.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --wannier-flow; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--berry-dipole",
        values: &["2", "2", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        // NOT runnable alone: the temperature has no default, for the same
        // reason --transport-temperature has none -- the dipole is a
        // Fermi-surface integral whose window IS the temperature.
        note: "the Berry curvature dipole (the Berry curvature dipole) on the dipole k mesh over the BvK interpolant; refused ALONE, because --berry-dipole-temperature has no default. On the gapped box at the neutral filling the window is empty, D = 0 and the warning says so",
    },
    Flag {
        name: "--berry-dipole-temperature",
        values: &["2000"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the temperature in kelvin; REQUIRED by --berry-dipole and refused alone BEFORE any SCF. The pair with --berry-dipole is what exercises the computation",
    },
    Flag {
        name: "--berry-dipole-mesh",
        values: &["4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the dipole k mesh, at the cheap end of the legal range (3 is the floor); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--berry-dipole-doping",
        values: &["-0.5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "holes per cell, which is what puts a Fermi surface into the gapped box; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--berry-dipole-mu",
        values: &["-0.3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the chemical potential in Eh, replacing the carrier-count solve; refused alone BEFORE any SCF, and refused together with --berry-dipole-doping",
    },
    Flag {
        name: "--berry-dipole-unshifted",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "a Gamma-centred mesh instead of the half-shifted one; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--transport",
        values: &["2", "2", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        // It is NOT runnable alone: --transport-temperature has no default,
        // for the same reason --quantum-hall-field has none. Every tensor
        // reported is a function OF temperature, so inventing one would be
        // reporting an answer at a condition the caller never named.
        note: "electronic Boltzmann transport in CRTA (electronic Boltzmann transport): sigma/tau, the Seebeck tensor and the Lorenz number from the analytic band velocities. NOT the phonon Boltzmann solver, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope by name. Refused ALONE, because --transport-temperature has no default",
    },
    Flag {
        name: "--transport-temperature",
        values: &["300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the temperatures in kelvin; REQUIRED by --transport and refused alone BEFORE any SCF. The pair with --transport is what exercises the computation",
    },
    Flag {
        name: "--transport-mesh",
        values: &["4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the transport k mesh, at the cheap end; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--transport-doping",
        values: &["0.1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "electrons added per primitive cell; refused alone BEFORE any SCF, and mutually exclusive with --transport-mu",
    },
    Flag {
        name: "--transport-mu",
        values: &["-0.2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the chemical potential in Eh, replacing the carrier-count solve; refused alone BEFORE any SCF, and mutually exclusive with --transport-doping",
    },
    Flag {
        name: "--transport-save",
        values: &["transport.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --transport; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--effective-mass",
        values: &["2", "2", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        // Runnable ALONE, unlike --quantum-hall: k defaults to Gamma and the
        // degeneracy tolerance defaults to the same floor the band-by-band
        // k-derivative route refuses below. Neither default invents a
        // physical condition the caller did not ask for -- Gamma is a point
        // of the lattice, not a field -- so there is nothing here of the kind
        // design §8.8 forbids defaulting.
        note: "band group velocities and the effective mass tensor at one k (band-derived quantities), from the converged BvK Fock's analytic k derivatives; a DEGENERATE multiplet reports the eigenvalues of M^aa diagonalized WITHIN the multiplet instead of a 3x3 tensor, because the axial mass matrices do not generally commute",
    },
    Flag {
        name: "--effective-mass-k",
        values: &["0.25,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the FRACTIONAL k point; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--effective-mass-tolerance",
        values: &["1e-6"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the energy window grouping bands into one degenerate multiplet (the default); refused alone BEFORE any SCF",
    },
    Flag {
        name: "--effective-mass-spin",
        values: &["alpha"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "which channel of a collinear open-shell reference the bands come from; refused alone BEFORE any SCF, and refused on a closed-shell reference (which has only one channel) only once --effective-mass is also given",
    },
    Flag {
        name: "--effective-mass-save",
        values: &["mass.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --effective-mass; refused alone BEFORE any SCF",
    },
    Flag {
        name: "--hyperfine",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Fermi-contact tensors; exact zeros on a closed shell, real numbers on the radical",
    },
    Flag {
        name: "--magnetizability",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "chi through the imaginary CPSCF (design §8.2 (the imaginary response and magnetizability)), closed shell or per spin on the \
               radical; one response solve set per axis",
    },
    Flag {
        name: "--magnetizability-gradient",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the nuclear derivative of chi: the frozen Fock derivative of every coordinate and \
               a second-order solve for each of six field directions",
    },
    Flag {
        name: "--cotton-mouton",
        values: &[],
        // Molecular: the position-operator field response the assembly
        // stands on has no periodic form here, so a cell is refused up front
        // with the other molecular-only response routes.
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the Cotton-Mouton hypermagnetizability (the Cotton-Mouton hypermagnetizability, landed): three field legs, six \
               field pairs, three magnetic legs, nine mixed pairs and the fourth-order rows on \
               a water-sized fixture in well under a second; the radical runs the per-spin \
               assembly of open-shell Cotton-Mouton (both channels in each solve)",
    },
    Flag {
        name: "--mcd",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "closed-shell singlet TDA Faraday coefficients. Multiple roots in a degenerate \
               band are aggregated. Molecular restricted and collinear open-shell references are supported",
    },
    Flag {
        name: "--td-ecd-giao",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "pair-midpoint London ECD with spin-conserving RPA, molecules and crystals",
    },
    Flag {
        name: "--td-ecd-giao-tda",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the same London ECD from the Tamm-Dancoff excitations; it selects that report",
    },
    Flag {
        name: "--td-ecd-giao-full-phase",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "molecular spin-conserving RPA with the operator-valued London phase",
    },
    Flag {
        name: "--cotton-mouton-response-iterations",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "caps the response solves used by the Cotton-Mouton tensor and requires --cotton-mouton",
    },
    Flag {
        name: "--cotton-mouton-temperature",
        values: &["298.15"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the temperature of the Langevin term of the molar Cotton-Mouton constant; refused \
               alone BEFORE any SCF, and the pair with --cotton-mouton adds the scalar (three \
               response calculations on one state) on every molecular fixture, the radical \
               through the per-channel eta of open-shell Cotton-Mouton",
    },
    Flag {
        name: "--g-tensor",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the electronic g-tensor (the g-tensor): the per-spin imaginary CPSCF of the magnetizability contracted with H_SO. ALONE it is refused BEFORE any SCF (zeta is required); the pair with --soc-zeta or --soc-model computes on the radical and is refused by name on every closed-shell fixture (no spin to define g on)",
    },
    Flag {
        name: "--magnetoelectric",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the linear magnetoelectric response (the magnetoelectric response): the per-spin mixed magnetic x electric \
               pairs of the open-shell Cotton-Mouton assembly contracted with H_SO. ALONE it is \
               refused BEFORE any SCF (zeta is required); the pair with --soc-zeta or --soc-model \
               computes on the radical and is refused by name on every closed-shell fixture (no \
               spin, so no first-order-in-zeta cross term)",
    },
    Flag {
        name: "--optical-activity",
        values: &["0.02"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the optical-activity tensor G'(omega) (optical activity): three paired Casida solves at the \
               frequency contracted with the angular momentum; restricted and collinear \
               unrestricted molecular references are supported",
    },
    Flag {
        name: "--optical-activity-origin",
        values: &["0,0,1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the gauge origin of L for --optical-activity; alone it configures nothing and is \
               refused BEFORE any SCF",
    },
    Flag {
        name: "--roa",
        values: &["0.02"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Raman optical activity at the laser frequency in hartree: 3N \
               static + 9N dynamic second-order solves and the analytic Hessian, so heavy \
               even on water. Supports stable molecular RHF and collinear UHF references \
               below the lowest RPA excitation",
    },
    Flag {
        name: "--heisenberg",
        values: &["1:2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the broken-symmetry exchange coupling (broken-symmetry exchange coupling) between atoms 1 and 2: the \
               input must be the HIGH-SPIN state (multiplicity >= 3). No fixture is one (H2 and \
               water are singlets, the radical a doublet), so the three molecules refuse by name \
               after the SCF and the cell refuses by stage (periodic broken-symmetry exchange); the computing path is gated \
               in tests/broken_symmetry_exchange.rs, CLI included",
    },
    Flag {
        name: "--heisenberg-unpaired",
        values: &["1,1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the site counts of --heisenberg. ALONE it is refused before any SCF (it configures \
               --heisenberg, which was not requested); paired with --heisenberg it reaches the \
               same high-spin refusal as --heisenberg alone",
    },
    Flag {
        name: "--moke",
        values: &["0.02"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the magneto-optical response (the magneto-optical response) at a frequency: the paired Casida legs of both \
               channels, their odd half D = omega Delta^-1 Z and the antisymmetric DC second \
               order contracted with H_SO. ALONE it is refused BEFORE any SCF (zeta is required); \
               the pair with --soc-zeta or --soc-model computes on the radical and is refused by \
               name on every closed-shell fixture (no spin, so no antisymmetric alpha(omega))",
    },
    Flag {
        name: "--spinor-alpha",
        values: &["0.02"],
        domain: Domain::Any,
        cost: Cost::Heavy,
        note: "the spinor dynamic polarizability (the spinor dynamic polarizability): a damping-only spinor SCF with H_SO on \
               the TD-convention functional, then MINRES solves on the 2N spinors and a Davidson \
               inertia certificate. ALONE it is refused BEFORE any SCF (zeta is required); with \
               a zeta source it computes on a molecule or a Gamma cell (a k-point stack is \
               refused by name). Heavy: the spinor SCF alone can run thousands of cycles",
    },
    Flag {
        name: "--spin-orbit",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "H_SO in the spinor Fock (spin-orbit coupling in the spinor Fock): two damping-only spinor SCFs on the converged \
               reference. ALONE it is refused BEFORE any SCF (zeta is a required input with no \
               default); the pair with --soc-zeta is the computation on every fixture, a Gamma \
               cell included, and the pair with --soc-model computes on every fixture too: \
               carbon and oxygen carry s and p only in this basis (measured: `1 shell(s) with \
               l >= 1` on water and the radical) and the model assigns n from the period for \
               an occupied p shell, while H2 and the H2 box have no l >= 1 shell at all, so \
               H_SO is empty and the shift is exactly zero",
    },
    Flag {
        name: "--soc-zeta",
        values: &[SOC_ZETA],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "a zeta table with a provenance line, written by write_assets; refused without \
               --spin-orbit because nothing would consume it",
    },
    Flag {
        name: "--soc-model",
        values: &["unscreened-hydrogenic"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the one derivable zeta model, selected BY NAME because its magnitudes are badly \
               too large; refused without --spin-orbit, and WITH it computed on every fixture \
               (an empty H_SO on the two hydrogen-only ones, the occupied p shells of carbon \
               and oxygen on the other two). Its refusal of an empty polarization shell it \
               cannot assign a principal number to is gated in tests/spin_orbit_angular.rs, not \
               here: no shipped fixture carries such a shell",
    },
    Flag {
        name: "--spin-spiral",
        values: &["0.25,0,0"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "E(q_s) of the commensurate lab-frame spiral (design §9.3 (the symmetry-projected spinor SCF)): the run replicates \
               the primitive cell into the torus of --spiral-factors and converges it at Gamma. \
               Alone it is refused BEFORE any SCF (no torus size); the pair with \
               --spiral-factors 4 1 1 makes q_s = b1/4 commensurate and computes -- on the \
               closed-shell H2 box the spiral has no moment and says so in a WARNING, which is \
               the cheap fixture's honest outcome, not a refusal",
    },
    Flag {
        name: "--spiral-factors",
        values: &["4", "1", "1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the Born-von-Karman replication --spin-spiral needs; refused alone because \
               nothing would consume it",
    },
    Flag {
        name: "--spiral-cone",
        values: &["60"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the cone half-angle in degrees; refused alone (a non-default value with no \
               --spin-spiral to consume it)",
    },
    Flag {
        name: "--dmi",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the Dzyaloshinskii-Moriya odd part of the spiral energy (the Dzyaloshinskii-Moriya interaction); refused alone \
               (no spiral), and with --spin-spiral alone still refused before the SCF (no \
               torus) -- the computation is a triple with a zeta source that the pair sweep \
               does not reach, and tests/spin_orbit_dmi.rs gates it",
    },
    Flag {
        name: "--anisotropy",
        values: &["0,0,1;1,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the magnetic anisotropy over the listed moment directions (magnetic anisotropy): alone it is \
               refused BEFORE any SCF (no zeta source); with --soc-zeta or --soc-model it \
               runs one spinor diagonalization and one damping-only spinor SCF per axis on \
               every fixture, a Gamma cell included",
    },
    Flag {
        name: "--magnon",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "chi+-(q = 0) on a molecule (design §9.3, the molecular magnon steps: a reference re-polish to 1e-13 plus \
               one deflated CG per shell); a cell is a typed commensurate lab-frame spin spiral refusal BEFORE the SCF (the commensurate-q magnon step)",
    },
    Flag {
        name: "--spin-susceptibility",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "local spin susceptibility chi_spin(A,A'): one triplet response per shell",
    },
    Flag {
        name: "--pauli-susceptibility",
        values: &[],
        // `Any`, and NOT `Molecular` like its neighbour: the uniform Zeeman
        // perturbation is a q = 0 object, so a Gamma cell is admitted and only
        // a k-point STACK is refused, by name. Putting it in the periodic
        // refusal list would have been copying the neighbour rather than
        // reading the entry point.
        domain: Domain::Any,
        cost: Cost::Cheap,
        // Cheap because the DEFAULT invocation is: at kT = 0 there are no
        // diagonal unknowns, so chi is exactly zero and no solve runs at all.
        // It becomes one coupled solve only with `--etemp`, which is the
        // condition under which the number is non-trivial.
        note: "uniform (Pauli) spin susceptibility chi = dM/dh; exactly zero at kT = 0 with no \
               solve, one coupled smeared solve at kT > 0",
    },
    Flag {
        name: "--spin-couplings",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Fermi-contact J couplings: one triplet response per nucleus, with the MODEL [j fc] contact-density caveat printed beside every number",
    },
    Flag {
        name: "--nmr-shielding",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "NMR shielding sigma (design §8.3 (NMR integral families)): the three field-response solves chi uses, then one integral contraction per nucleus",
    },
    Flag {
        name: "--j-couplings",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the four-channel J (design §9.2 (nuclear-moment perturbations and J coupling)), each channel reported SEPARATELY plus the total and the anisotropy in Hz: FC + six SD triplet solves + three PSO imaginary solves per nucleus, and a three-level Becke DSO quadrature of the nine-component tensor",
    },
    Flag {
        name: "--alpha-omega",
        values: &["0,0.05"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "alpha(omega) through the paired CPSCF; the position operator makes it molecular",
    },
    Flag {
        name: "--alpha-damping",
        values: &["0.01"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "positive retarded width in Eh for --alpha-omega",
    },
    Flag {
        name: "--lanczos-spectrum",
        values: &["lanczos.txt"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the coupled dipole response at every frequency from one Krylov space",
    },
    Flag {
        name: "--lanczos-range",
        values: &["0", "0.6", "0.1"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --lanczos-spectrum",
    },
    Flag {
        name: "--lanczos-width",
        values: &["0.02"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --lanczos-spectrum",
    },
    Flag {
        name: "--lanczos-vectors",
        values: &["30"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --lanczos-spectrum",
    },
    Flag {
        name: "--lanczos-tolerance",
        values: &["1e-4"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --lanczos-spectrum",
    },
    Flag {
        name: "--time-odd-exchange",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "opt-in time-odd exchange kernel of --td, --alpha-omega, --beta and --gamma; alone it configures a response that is not running",
    },
    Flag {
        name: "--cell-opt-fmax",
        values: &["0.05"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "force tolerance of --cell-opt; alone it configures a driver that is not running",
    },
    Flag {
        name: "--cell-opt-smax",
        values: &["0.01"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "stress tolerance of --cell-opt; alone it configures a driver that is not running",
    },
    Flag {
        name: "--piezo",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "piezoelectric tensor: a reduced Berry phase per strain probe",
    },
    Flag {
        name: "--piezo-step",
        values: &["0.005"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "strain step of --piezo; alone it configures a driver that is not running",
    },
    Flag {
        name: "--piezo-columns",
        values: &["xx,yy,zz"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "Voigt columns of --piezo; alone it configures a driver that is not running",
    },
    Flag {
        name: "--piezo-relax-ions",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "relaxed-ion variant of --piezo; alone it configures a driver that is not running",
    },
    Flag {
        name: "--piezo-strain-charge",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "strain-charge form of --piezo; alone it configures a driver that is not running",
    },
    Flag {
        name: "--piezo-save",
        values: &["piezo.txt"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "output path of --piezo; alone it configures a driver that is not running",
    },
    Flag {
        name: "--molden",
        values: &["wfn.molden"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "wavefunction export",
    },
    Flag {
        name: "--response-save",
        values: &["resp"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "first-order response amplitudes as text; the field coupling is the position operator, so a cell is refused",
    },
    Flag {
        name: "--orbitals-save",
        values: &["orbitals.json"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "MO table as JSON",
    },
    Flag {
        name: "--scf-max-cycles",
        values: &["300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "a ceiling far above what these fixtures need, so it cannot itself cause non-convergence",
    },
    Flag {
        name: "--scf-energy-tol",
        values: &["1e-7"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "LOOSER than the default on purpose: the matrix tests reachability, not accuracy",
    },
    Flag {
        name: "--scf-density-tol",
        values: &["1e-6"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "looser than the default, same reason",
    },
    Flag {
        name: "--scf-residual-tol",
        values: &["1e-6"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "looser than the default, same reason",
    },
    Flag {
        name: "--opt",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "L-BFGS on the analytic gradient; ~2 s on H2, the most expensive flag still in the default tier",
    },
    Flag {
        name: "--opt-max-iterations",
        values: &["5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --opt; alone it is accepted but does not imply the optimization, so it costs one SCF",
    },
    Flag {
        name: "--stress",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "analytic stress, one extra SCF",
    },
    Flag {
        name: "--cell-opt",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "geometry + cell relaxation; see HEAVY_COST — the single most expensive flag in the CLI",
    },
    Flag {
        name: "--elastic",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "the analytic 2n+1 route by default (one SCF, one frozen Jet pass, 6 strain CPHF solves); 12 stress SCFs on the --elastic-fd fallback: 6.6 s on the 7 A cell",
    },
    Flag {
        name: "--elastic-response-iterations",
        values: &["300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "sets the maximum iterations for the elastic strain response solver",
    },
    Flag {
        name: "--elastic-fd",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elastic: selects the finite-difference cross gate instead of the analytic route (design §15(a))",
    },
    Flag {
        name: "--elastic-relax-ions",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elastic",
    },
    Flag {
        name: "--elastic-strain-step",
        values: &["1e-3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --elastic",
    },
    Flag {
        name: "--mixed-derivatives",
        values: &["c0,c0,c0"],
        domain: Domain::Any,
        cost: Cost::Heavy,
        note: "a mixed analytic third derivative (3N legs and the 2n+1 assembly): tens of seconds even on a two-atom input",
    },
    Flag {
        name: "--cubic-fc",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "2*3*nat supercell Hessians; minutes even here",
    },
    Flag {
        name: "--cubic-fc-save",
        values: &["cubic_fc.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "MANDATORY companion of --cubic-fc, and refused alone",
    },
    Flag {
        name: "--cubic-fc-step",
        values: &["5e-3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --cubic-fc",
    },
    Flag {
        name: "--cubic-fc-route",
        values: &["hessian-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --cubic-fc (the cross-gate route)",
    },
    Flag {
        name: "--toec",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "73 stress SCFs: 29 s on the 7 A cell",
    },
    Flag {
        name: "--foec",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "244 stress SCFs",
    },
    Flag {
        name: "--toec-step",
        values: &["4e-3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --toec/--foec (the stress-differences route only)",
    },
    Flag {
        name: "--toec-route",
        values: &["stress-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --toec; the default route is exercised here because the analytic one \
               pays 6 strain CPHF solves and 216 frozen triples",
    },
    Flag {
        name: "--foec-route",
        values: &["stress-differences"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --foec; `analytic` is the FULL analytic C4 (126 \
               quadruples over 21 strain pairs, hours on a cell), gated in tests/analytic_foec.rs \
               and NOT run here; the value stays the stencil route",
    },
    Flag {
        name: "--toec-save",
        values: &["toec.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --toec",
    },
    Flag {
        name: "--foec-save",
        values: &["foec.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --foec",
    },
    Flag {
        name: "--kpoints",
        values: &["1", "1", "1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "1x1x1 is the Gamma grid: it exercises the k path without paying for a supercell",
    },
    Flag {
        name: "--pbc",
        values: &["T", "T", "T"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "T T T AGREES with the cell fixture's own pbc=, so it exercises the parse and the file/command-line reconciliation without changing the physics; a molecular fixture has no Lattice= to be periodic in, which is the refusal Domain::Periodic pins. The reduced masks (T T F slab, T F F chain) need a vacuum this 7-bohr cell does not have -- they are gated in tests/pbc_reduced_periodicity.rs, where the vacuum sweeps live",
    },
    Flag {
        name: "--etemp",
        values: &["300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Fermi smearing; adds the Mermin free-energy lines",
    },
    Flag {
        name: "--nn",
        values: &[NN_CKPT],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "an UNTRAINED checkpoint, generated by the test: bit-identical to no model, so it tests the plumbing and the refusals rather than a trained network",
    },
    Flag {
        name: "--dc",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "divide-and-conquer SCF; prints the DC report and RETURNS instead of falling through to the standard report, which the outcome check allows for. Because of that return it now refuses every property flag rather than dropping it — the orbital/response family because DC never forms the full-system MOs, the derivative family because those legs re-enter the calculator with no solver installed. --stress is the one supported partner (dc_stress_report). Domain::Molecular only picks the PAIR fixture: --dc alone runs on the cell too, and --dc --stress needs it",
    },
    Flag {
        name: "--dc-cent",
        values: &["7"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --dc",
    },
    Flag {
        name: "--dc-buf",
        values: &["5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --dc",
    },
    Flag {
        name: "--dc-smooth",
        values: &["becke:3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --dc",
    },
    Flag {
        name: "--dc-preset",
        values: &["conservative"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --dc",
    },
    Flag {
        name: "--bands",
        values: &["G:0.5,0,0"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "one segment from Gamma; G is the only bare label the parser accepts by design",
    },
    Flag {
        name: "--bands-points",
        values: &["5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets the number of samples, including endpoints, of the requested band path.",
    },
    Flag {
        name: "--bands-save",
        values: &["bands.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets the destination for the requested electronic band path.",
    },
    Flag {
        name: "--cpcmx",
        values: &["eps:78.4"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "eps: form, so the run does not depend on the solvent-name table",
    },
    Flag {
        name: "--cpcmx-mode",
        values: &["post-scf"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --cpcmx; alone it is refused by name, and with the eps: form it is \
               refused too (restoration needs a named solvent) — both refusals are pinned in \
               EXPECTED",
    },
    Flag {
        name: "--alpb",
        values: &["water"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "a shipped solvent by name",
    },
    Flag {
        name: "--alpb-params",
        values: &[ALPB_FILE],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the SAME solvent by path — the two are alternatives and refusing both together is documented",
    },
    Flag {
        name: "--beta",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "analytic 2n+1 hyperpolarizability; a cell is REFUSED, not routed to a fallback — the help text used to promise the fallback and was corrected after this matrix found the divergence",
    },
    Flag {
        name: "--beta-step",
        values: &["2e-3"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "IMPLIES --beta, so it inherits its molecular-only domain — and configures the difference route, which no CLI input currently selects",
    },
    Flag {
        name: "--beta-process",
        values: &["shg"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "which set of frequency ARGUMENTS --beta reports. Refused without --beta because nothing would consume it; WITH --beta and no --beta-omega it reaches the missing-frequency guard, which is why the value here is `shg` and not `static`",
    },
    Flag {
        name: "--beta-omega",
        values: &["0.03"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the frequency MAGNITUDE in Eh; the process fixes the signs. Refused without --beta, and WITH --beta alone it reaches the other half of the same contradiction - the default process is static, and a static request carrying a frequency is two halves that disagree",
    },
    Flag {
        name: "--beta-damping",
        values: &["0.001"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Positive adiabatic linewidth per incident field in Hartree for the complex beta tensor.",
    },
    Flag {
        name: "--gamma",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the second hyperpolarizability driver. ONE flag for the static tensor, THG, the optical Kerr effect and dc-Kerr, because they are the same object at different arguments and --gamma-process picks which. CHEAP by measurement, not by hope: 0.034 s on h2 and 0.045 s on water for the static nine solves, 0.046 s for THG's fifteen plus the Davidson root. The radical is no longer refused: since open-shell dynamic response it takes the per-spin engine (the static tensor in nine coupled two-spin solves). Molecular for the same position-operator reason --beta and --polarizability are",
    },
    Flag {
        name: "--gamma-process",
        values: &["thg"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "which set of arguments. Refused without --gamma because nothing would consume it; WITH --gamma and no --gamma-omega it reaches the missing-frequency guard, which is why the value here is `thg` and not `static`",
    },
    Flag {
        name: "--gamma-omega",
        values: &["0.03"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the frequency MAGNITUDE in Eh; the process fixes the signs. Refused without --gamma, and WITH --gamma alone it reaches the other half of the same contradiction - the default process is static, and a static request carrying a frequency is two halves that disagree",
    },
    Flag {
        name: "--gamma-damping",
        values: &["0.001"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Positive adiabatic linewidth per incident field in Hartree for the complex gamma tensor.",
    },
    Flag {
        name: "--anharm",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the ROUTE decides the cost, not the molecule: the analytic 2n+1/2n+2 force field is expensive (measured 16 s on H2, 385 s on water — over CHEAP_TIMEOUT) and it is what a closed OR open shell takes, in the gas phase OR in a solvent (the open-shell frozen-kernel engine engines serve the open shell and the solvent is a joint geometry/density Jet at every order); only a finite --efield, --nn or an open-shell CPCM-X reference falls back to the cheap mode-differenced route. Heavy because the worst case sets the tier. The pre-wave-38 note (0.4 s / 17 s) described the differenced route, which is now only the fallback",
    },
    Flag {
        name: "--anharm-step",
        values: &["0.01"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "IMPLIES --anharm, and so costs one. The step reaches only the DIFFERENCED route: a closed-shell gas-phase run takes the analytic force field, where there is nothing to displace",
    },
    Flag {
        name: "--anharm-richardson",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "implies --anharm; on the differenced route it doubles the work (two step sizes), and on the analytic route it has nothing to extrapolate",
    },
    Flag {
        name: "--anharm-intensities",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the anharmonic IR intensities: the analytic force field (the --anharm cost) PLUS the analytic APT and the (R,R,F) second dipole derivative. Heavy for the same reason --anharm is, and on the same fixtures",
    },
    Flag {
        name: "--anharm-intensities-raman",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "IMPLIES --anharm-intensities and adds d2(alpha)/dq dq: six 2n+2 quadruples per unordered mode pair, the most expensive flag of this family",
    },
    Flag {
        name: "--anharm-intensities-mu3",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "IMPLIES --anharm-intensities and adds the (R,R,R,F) third dipole derivative on the 2n+2 engine; off by default because it is nmodes^3 quadruples",
    },
    Flag {
        name: "--opt-excited",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Heavy,
        note: "an excited-state geometry optimization: one SCF + TD + Z-vector per function evaluation. Alone it is refused for the missing --td N (cheap), so only the PAIR with --td runs the driver",
    },
    Flag {
        name: "--hall-conductivity",
        values: &["1", "1", "1", "1,2", "0", "3,3", "10"],
        domain: Domain::Periodic,
        cost: Cost::Heavy,
        note: "A bulk electronic reference and band solutions on two reciprocal planes determine the Hall sheet.",
    },
    Flag {
        name: "--hall-spin",
        values: &["alpha"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "The spin channel applies only to a requested Hall sheet on a collinear reference.",
    },
    Flag {
        name: "--vibronic-absorption",
        values: &["absorption.txt"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "The molecular absorption spectrum uses the ground and excited Hessians.",
    },
    Flag {
        name: "--vibronic-temperature",
        values: &["600"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Thermal initial populations require a requested absorption spectrum.",
    },
    Flag {
        name: "--vibronic-initial-quanta",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Bounds the quanta of each initially populated vibrational mode.",
    },
    Flag {
        name: "--vibronic-initial-total",
        values: &["4"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Bounds the total initial vibrational excitation.",
    },
    Flag {
        name: "--herzberg-teller",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Enables the analytic electronic transition dipole derivative in a molecular band.",
    },
    Flag {
        name: "--vibronic-origin",
        values: &["80000"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Supplies the absolute wavenumber of the absorption origin.",
    },
    Flag {
        name: "--vibronic-grid",
        values: &["75000", "85000", "100"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Supplies the absorption grid in reciprocal centimetres.",
    },
    Flag {
        name: "--fc-spectrum",
        values: &["fc.txt"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the vibronic band: two geometry optimizations and two Hessians, one of them the analytic EXCITED-state Hessian. Alone it is refused for the missing --opt-excited (cheap)",
    },
    Flag {
        name: "--fc-max-quanta",
        values: &["3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --fc-spectrum; alone it changes nothing and the run proceeds normally, which is why it is Any and cheap - a truncation knob with no spectrum to truncate is not an error, only inert",
    },
    Flag {
        name: "--fc-max-total",
        values: &["4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --fc-spectrum; inert without it, same reasoning as --fc-max-quanta",
    },
    Flag {
        name: "--fc-broadening",
        values: &["150"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Gaussian width of the written vibronic spectrum; inert without --fc-spectrum, same reasoning as the two truncation knobs",
    },
    Flag {
        name: "--floquet",
        values: &["0.12,0.001"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "The frozen molecular Fock spectrum returns occupied quasienergies and dipole harmonics.",
    },
    Flag {
        name: "--floquet-polarization",
        values: &["1,2,3"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "A non-axial polarization drives the three Cartesian dipole operators.",
    },
    Flag {
        name: "--floquet-cutoff",
        values: &["4"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Four positive and four negative photon sectors fit the small molecular fixtures.",
    },
    Flag {
        name: "--floquet-harmonics",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "The complex dipole output extends through the second harmonic.",
    },
    Flag {
        name: "--floquet-phase",
        values: &["0.37"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "The time origin changes the phase of the complex harmonics.",
    },
    Flag {
        name: "--floquet-ramp-steps",
        values: &["4"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Four field increments follow each occupied molecular state from zero field.",
    },
    Flag {
        name: "--ionic-parent-excitations",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Optical excitation from the parent determinant into a single ionic channel.",
    },
    Flag {
        name: "--ionic-attachment-excitations",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Dipole absorption within the frozen attachment spectrum.",
    },
    Flag {
        name: "--ionic-parent-gradient",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Analytic nuclear gradient of the first parent-orthogonal attachment root.",
    },
    Flag {
        name: "--ionic-attachment-gradient",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Analytic nuclear gradient of the first unconstrained attachment root.",
    },
    Flag {
        name: "--ionic-parent-hessian",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Mixed nuclear response of the first parent-orthogonal attachment root.",
    },
    Flag {
        name: "--ionic-attachment-hessian",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Mixed nuclear response of the first unconstrained attachment root.",
    },
    Flag {
        name: "--ionic-spin-orbit-excitations",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Electric-dipole transitions in the supported atomic ionic-core spinor model.",
    },
    Flag {
        name: "--ionic-two-component-excitations",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Two-component attachment levels of a molecule with Fr, Ra or Lr spin-orbit cores.",
    },
    Flag {
        name: "--extended-tda",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Self-consistent augmented SCF followed by a dense Tamm–Dancoff solve.",
    },
    Flag {
        name: "--extended-rpa",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Self-consistent augmented SCF followed by coupled X/Y response.",
    },
    Flag {
        name: "--extended-ground-gradient",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Analytic gradient of the stationary augmented difference energy.",
    },
    Flag {
        name: "--extended-tda-gradient",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Nuclear relaxation and first derivative of an augmented TDA root.",
    },
    Flag {
        name: "--extended-rpa-gradient",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Nuclear relaxation and first derivative of an augmented coupled RPA root.",
    },
    Flag {
        name: "--extended-ground-hessian",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Analytic mixed derivatives of the stationary augmented ground energy.",
    },
    Flag {
        name: "--extended-tda-hessian",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Mixed nuclear and TDA amplitude response of one augmented root.",
    },
    Flag {
        name: "--extended-rpa-hessian",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Mixed nuclear and coupled RPA amplitude response of one augmented root.",
    },
    Flag {
        name: "--ionic-mcd-curie",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Runs the atomic frozen-core Faraday C spectrum on the supported doublets.",
    },
    Flag {
        name: "--ionic-mcd-temperature",
        values: &["300"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets the population temperature of the atomic Faraday C spectrum.",
    },
    Flag {
        name: "--molecular-mcd-curie",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Molecular active-space CI population response with a specified guide and SOC source.",
    },
    Flag {
        name: "--mcd-guide-charge",
        values: &["-1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Charge of the separate even-electron SCF guide for molecular Curie terms.",
    },
    Flag {
        name: "--mcd-active-orbitals",
        values: &["3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Size of the spatial CI window for molecular Curie terms.",
    },
    Flag {
        name: "--mcd-frozen-orbitals",
        values: &["2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Doubly occupied orbitals below the molecular CI window.",
    },
    Flag {
        name: "--mcd-temperature",
        values: &["500"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Gibbs temperature of the complete molecular CI eigenlevels.",
    },
    Flag {
        name: "--ionic-virtuals",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "Runs the molecular frozen-core virtual spectrum.",
    },
    Flag {
        name: "--ionic-shells",
        values: &["2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the number of diffuse radial shells.",
    },
    Flag {
        name: "--ionic-exponent",
        values: &["0.3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the largest diffuse exponent in inverse square bohr.",
    },
    Flag {
        name: "--ionic-ratio",
        values: &["3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the even-tempered exponent ratio.",
    },
    Flag {
        name: "--ionic-max-l",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the largest extra angular momentum.",
    },
    Flag {
        name: "--ionic-multiplicity",
        values: &["2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the spin multiplicity of the ion.",
    },
    Flag {
        name: "--ionic-metric-cutoff",
        values: &["1e-9"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets the projected overlap rank threshold.",
    },
    Flag {
        name: "--ionic-memory-limit",
        values: &["4096"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Bounds the memory of the dense augmented arrays.",
    },
    Flag {
        name: "--nexafs",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Heavy,
        note: "Runs the site-resolved K-edge electronic excitation calculation.",
    },
    Flag {
        name: "--nexafs-absorber",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects a primitive absorption site.",
    },
    Flag {
        name: "--nexafs-element",
        values: &["O"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Restricts the selected sites to a K-edge element.",
    },
    Flag {
        name: "--nexafs-polarization",
        values: &["1,0,0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects a linear electric polarization.",
    },
    Flag {
        name: "--nexafs-range",
        values: &["525,550"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets absolute energy endpoints in eV.",
    },
    Flag {
        name: "--nexafs-step",
        values: &["0.2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Controls the spectral grid spacing.",
    },
    Flag {
        name: "--nexafs-width",
        values: &["1.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Sets the Gaussian full width at half maximum.",
    },
    Flag {
        name: "--nexafs-cell",
        values: &["1", "1", "1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Selects the commensurate core-hole supercell.",
    },
    Flag {
        name: "--nexafs-save",
        values: &["nexafs.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "Writes the spectrum at the selected destination.",
    },
    Flag {
        name: "--xanes",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "ALWAYS refuses, on every fixture, before any driver: g-xTB is valence-only and has no core shells, so the initial state of a core-level transition does not exist. The flag exists so the MODEL LIMITATION is reachable and quotable rather than silently absent - it never produces a curve",
    },
    Flag {
        name: "--exafs",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the EXAFS driver, molecular AND periodic. Alone it is a pre-driver refusal for the missing --exafs-absorber, and it needs FOUR flags together before any spectrum is computed, so no single or pair in this matrix ever reaches the Hessian - which is what makes it cheap here",
    },
    Flag {
        name: "--exafs-absorber",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "names the absorbing site; refused without --exafs because nothing would consume it. Paired with --exafs it reaches the next required input, --exafs-s02",
    },
    Flag {
        name: "--exafs-s02",
        values: &["0.9"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the amplitude reduction factor, a REQUIRED INPUT this model does not compute; refused without --exafs for the same reason as --exafs-absorber",
    },
    Flag {
        name: "--exafs-mfp",
        values: &["8.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the photoelectron mean free path, a REQUIRED INPUT (an inelastic loss length, never modelled here); refused without --exafs",
    },
    Flag {
        name: "--exafs-scattering",
        values: &["scattering.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the |F(k)|/phi(k) table, a REQUIRED INPUT whose file must carry a `# provenance:` line; refused without --exafs. The probe below reaches the missing-table refusal, which is the fourth and last of the required-input guards",
    },
    Flag {
        name: "--exafs-save",
        values: &["exafs.dat"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "output path for the spectrum file; refused without --exafs rather than treated as inert, because a save path with nothing to save is a typo - the same both-directions rule --cubic-fc-save keeps",
    },
    Flag {
        name: "--exafs-sigma2",
        values: &["0.004"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "supplies sigma^2 per merged path instead of computing it; refused without --exafs.",
    },
    Flag {
        name: "--exafs-qgrid",
        values: &["2", "2", "2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the phonon q grid behind a crystal's sigma^2; refused without --exafs, refused on a molecule and refused beside --exafs-sigma2, all before the scattering table is opened",
    },
    Flag {
        name: "--exafs-rpath",
        values: &["5.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "path-enumeration cutoff; configures --exafs and is INERT without it, the same way --fc-max-quanta is inert without --fc-spectrum - a cutoff with no path list to cut is not an error",
    },
    Flag {
        name: "--exafs-krange",
        values: &["3,10,0.1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the k window; configures --exafs and is inert without it, same reasoning as --exafs-rpath",
    },
    Flag {
        name: "--exafs-kweight",
        values: &["3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "k^n weighting of the transform; configures --exafs and is inert without it",
    },
    Flag {
        name: "--exafs-window",
        values: &["1.5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the Hanning taper; configures --exafs and is inert without it. With it, a taper wider than half the k window is refused, because the transform amplitude would then be set by the taper rather than by the data",
    },
    Flag {
        name: "--exafs-temperature",
        values: &["77"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "temperature of the computed sigma^2; configures --exafs and is inert without it",
    },
    Flag {
        name: "--anharm-route",
        values: &["mode-differenced"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "IMPLIES --anharm, so it inherits its domain; the probe value is the CHEAP route (mode differences of the analytic Hessian) because the analytic one is the expensive default already covered by the --anharm row. It is the flag that decides whether VPT2 reads the ANALYTIC 2n+2 fourth nuclear derivative or a second difference",
    },
    Flag {
        name: "--cubic-along",
        values: &["1,1,1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "directional cubic on mode 1: one analytic Hessian for the modes plus the 2n+1 legs and one frozen-functional evaluation; Heavy because the legs are shared with the full tensor cost",
    },
    Flag {
        name: "--patterns",
        values: &["patterns.xyz"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --cubic-along/--quartic-along; alone it is refused by name, and with them the file is only read (patterns are validated, not computed)",
    },
    Flag {
        name: "--quartic-along",
        values: &["1,1,1,1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "directional quartic on mode 1: Hessian plus legs plus pair solves plus one order-3/4 frozen evaluation",
    },
    Flag {
        name: "--cubic-block",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "cubic sub-tensor of atom 1 (4 triples): Hessian plus legs; Heavy by association with the tensor family",
    },
    Flag {
        name: "--quartic-block",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "quartic quadruples of atom 1 (15 quadruples): Hessian plus legs plus pairs",
    },
    Flag {
        name: "--cubic-tensor",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the FULL molecular Cartesian 2n+1 tensor: (3N)^3/6 frozen-functional evaluations on top of the 3N legs, the same driver cost as --anharm's analytic route. Alone it is refused for the missing save path (cheap), so only the PAIR with --cubic-tensor-save runs the driver",
    },
    Flag {
        name: "--cubic-tensor-save",
        values: &["cubic-tensor.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --cubic-tensor and is REQUIRED by it; alone it is refused by name on either fixture, which costs nothing because no SCF has run",
    },
    Flag {
        name: "--quartic-tensor",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the FULL molecular Cartesian 2n+2 tensor: C(3N+3, 4) quadruples (126 on H2) of ~30 order-3/4 frozen-functional evaluations each, on top of the legs and every pair solve. Alone it is refused for the missing save path (cheap), so only the PAIR with --quartic-tensor-save runs the driver",
    },
    Flag {
        name: "--quartic-tensor-save",
        values: &["quartic-tensor.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --quartic-tensor and is REQUIRED by it; alone it is refused by name on either fixture, which costs nothing because no SCF has run",
    },
    Flag {
        name: "--quartic-cartesian",
        values: &["1,1,1,1"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "one explicit Cartesian quadruple on coordinate 1: Hessian-free, but the 3N legs plus the pair solves plus one order-3/4 frozen evaluation, the same tier as --quartic-block",
    },
    Flag {
        name: "--kpoints-symmetry",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "configures --kpoints",
    },
    Flag {
        name: "--dos",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "density of states over the SCF k grid",
    },
    Flag {
        name: "--dos-broadening",
        values: &["0.1"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "IMPLIES --dos (the parser sets run_dos), so it inherits --dos's periodic-only domain",
    },
    Flag {
        name: "--dos-points",
        values: &["51"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "implies --dos; 51 instead of the 2001 default keeps the written table small",
    },
    Flag {
        name: "--dos-save",
        values: &["dos.dat"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "implies --dos",
    },
    Flag {
        name: "--opt-output",
        values: &["opt.xyz"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "IMPLIES --opt, so it costs an optimization wherever it appears",
    },
    Flag {
        name: "--opt-traj",
        values: &["traj.xyz"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "implies --opt, same cost",
    },
    Flag {
        name: "--hessian",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "analytic Hessian by default",
    },
    Flag {
        name: "--hessian-analytic",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the same route, named",
    },
    Flag {
        name: "--hessian-numerical",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "2*3N SCFs; the reference route",
    },
    Flag {
        name: "--hessian-save",
        values: &["hessian.txt"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --hessian",
    },
    Flag {
        name: "--td",
        values: &["2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "two states: enough for a degenerate pair, cheap enough for a pair matrix",
    },
    Flag {
        name: "--td-triplets",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td; closed-shell reference only",
    },
    Flag {
        // PRE-EXISTING gap, classified: the parser has taken this
        // singular spelling since the wave that split the two arms (a single
        // `"--td-triplet" | "--td-triplets"` alternation is invisible to the
        // `parser_flags` scraper, which is why there are two), and the matrix
        // never learned about it. Same classification as the plural: they are
        // the same flag.
        name: "--td-triplet",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the singular alias of --td-triplets, a separate parser arm so the scraper sees both spellings; configures --td, closed-shell reference only",
    },
    Flag {
        // PRE-EXISTING gap, classified: added with the Gaussian-
        // style multipole display and never given a row.
        name: "--multipole-rank",
        values: &["4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the highest Cartesian multipole printed per single point (default 4 = hexadecapole, maximum 8). It changes only the PRINTING of an already-computed single point and the parser refuses nothing but an out-of-range rank, so it is cheap and Any: on a cell it is simply inert, which is a classification and not an endorsement of periodic multipoles",
    },
    Flag {
        name: "--td-ecd",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --td (design §8 magnetic follow-up, ECD rotatory strengths); alone it \
               is refused before any SCF, and it is molecular because the length-gauge position \
               operator is i d/dk under PBC",
    },
    Flag {
        name: "--td-full",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td (RPA instead of TDA)",
    },
    Flag {
        name: "--roks",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the ROKS reference and its analytic gradient, for molecules, cells and k meshes. \
               Runs on the radical and on any fixture with --unrestricted (the n_O = 0 limit is \
               the RHF); a restricted closed-shell state and a magnetic field are refused by name",
    },
    Flag {
        name: "--roks-hessian",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --roks (the analytic ROKS Hessian and its frequencies); refused \
               before any SCF without it. With --roks it runs on the radical (CH3, a doublet)",
    },
    Flag {
        name: "--roks-stress",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "configures --roks (the analytic stress of the ROKS cell); refused before any SCF without it",
    },
    Flag {
        name: "--gks",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the molecular or periodic spinor g-xTB total energy",
    },
    Flag {
        name: "--gks-gradient",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "spinor g-xTB energy and analytic fixed-lattice Cartesian gradient",
    },
    Flag {
        name: "--gks-hessian",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "energy, analytic gradient and analytic fixed-lattice Hessian of a stable spinor state",
    },
    Flag {
        name: "--gks-stress",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "spinor g-xTB energy and analytic stress; selects the GKS driver by itself",
    },
    Flag {
        name: "--gks-follow-instabilities",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures GKS (stability analysis of the converged spinor and descent along its unstable modes); alone it is refused before any SCF",
    },
    Flag {
        name: "--gks-spin",
        values: &["0,1,0,120"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures the GKS initial spinor texture; one flag on a polyatomic fixture exercises the atom-count diagnostic",
    },
    Flag {
        name: "--gks-spin-weights",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "adds SU(2) total-spin weights and projection quality checks to a GKS report",
    },
    Flag {
        name: "--gks-soc",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "enables the on-site spin–orbit Hamiltonian for GKS; a GKS driver and named zeta source are required",
    },
    Flag {
        name: "--gks-orbital-magnetization",
        values: &[],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "evaluates the projected orbital moment of the insulating periodic spinor reference",
    },
    Flag {
        name: "--gks-orbital-mu",
        values: &["-0.25"],
        domain: Domain::Periodic,
        cost: Cost::Cheap,
        note: "sets an in-gap chemical potential in Hartree for the periodic H2 GKS orbital moment",
    },
    Flag {
        name: "--mrsf",
        values: &["2"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "MRSF-TDA from the ROKS TRIPLET of the input's electron count. Since 0.4.1 a \
               singlet input runs on that triplet, so the closed-shell fixtures (H2, water) \
               compute the states; the radical (a doublet) and the cell are typed refusals; \
               the energy table is gated in response::mrsf, not here",
    },
    Flag {
        name: "--mrsf-state",
        values: &["S1"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --mrsf (the analytic gradient of one state); refused before any SCF \
               without it",
    },
    Flag {
        name: "--mrsf-hessian",
        values: &["S1"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --mrsf (the analytic Hessian of one state); refused before any \
               SCF without it",
    },
    Flag {
        name: "--mrsf-kernel",
        values: &["exchange"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --mrsf (the exchange-only spin-flip kernel)",
    },
    Flag {
        name: "--mrsf-coupling",
        values: &["ci"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --mrsf (the union-space CI coupling)",
    },
    Flag {
        name: "--multipole-gradient",
        values: &["1"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "3*nat geometry CPHF columns, the same order as --born-charges and kept in the \
               default tier for the same reason; molecular because the position operator has no \
               matrix elements on the BvK torus, which the library refuses",
    },
    Flag {
        name: "--multipole-gradient-convention",
        values: &["buckingham"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --multipole-gradient; inert without it, so the matrix reaches it \
               through the pair. Rank 1 is identical in all three conventions, so the pair \
               tests the plumbing rather than a different number",
    },
    Flag {
        name: "--nmr-spectrum",
        values: &["nmr.dat"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "implies --nmr-shielding, so it costs the three field-response solves plus one \
               integral contraction per nucleus; molecular because periodic shielding is the \
               converse NMR (converse NMR under PBC)",
    },
    Flag {
        name: "--nmr-broadening",
        values: &["0.02"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --nmr-spectrum; inert without it, so the matrix reaches it through \
               the pair",
    },
    Flag {
        name: "--nmr-fwhm",
        values: &["0.02"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "alias of --nmr-broadening; configures --nmr-spectrum and is inert without it",
    },
    Flag {
        name: "--nmr-range",
        values: &["0,20"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --nmr-spectrum (the ppm window); inert without it",
    },
    Flag {
        name: "--nmr-points",
        values: &["200"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --nmr-spectrum (grid size); inert without it",
    },
    Flag {
        name: "--nmr-element",
        values: &["H"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --nmr-spectrum (the nucleus); inert without it",
    },
    Flag {
        name: "--vcd",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "analytic harmonic VCD: the analytic Hessian plus the production APT and \
               orbital AAT legs",
    },
    Flag {
        name: "--vcd-spectrum",
        values: &["vcd.dat"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "implies --vcd and writes the broadened spectrum",
    },
    Flag {
        name: "--ecd-spectrum",
        values: &["ecd.dat"],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "implies --td-ecd and writes the broadened spectrum; needs the TD solve",
    },
    Flag {
        name: "--vcd-origin",
        values: &["0,0,0"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --vcd (the AAT gauge origin); inert without it",
    },
    Flag {
        name: "--cd-fwhm",
        values: &["0.2"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --ecd-spectrum / --vcd-spectrum; inert without them",
    },
    Flag {
        name: "--cd-points",
        values: &["200"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --ecd-spectrum / --vcd-spectrum; inert without them",
    },
    Flag {
        name: "--cd-profile",
        values: &["gaussian"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --ecd-spectrum / --vcd-spectrum; inert without them",
    },
    Flag {
        name: "--cd-range",
        values: &["1,10"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --ecd-spectrum / --vcd-spectrum; inert without them",
    },
    Flag {
        name: "--hypermagnetizability",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "the static hypermagnetizability: field and magnetic legs plus their mixed \
               pairs, like --cotton-mouton",
    },
    Flag {
        name: "--nmr-reference",
        values: &["H=31.7"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --nmr-spectrum; a reference for ONE element, which is refused unless \
               every element present has one",
    },
    Flag {
        name: "--hyper-raman",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Heavy,
        note: "dbeta/dR for every Cartesian coordinate: the mixed 2n+2 engine assembles all \
               27 field-index orders in their OWN slot order per coordinate, so the cost \
               grows with 3N and nothing is symmetrized away",
    },
    Flag {
        name: "--unrestricted",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "runs the UHF loop on a multiplicity-1 closed-shell molecule (the \
               broken-symmetry M_s = 0 basin). Refused with any other multiplicity, with \
               an odd electron count and with --kpoints",
    },
    Flag {
        name: "--keep-degenerate-state",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "keeps a state that filled one component of a degenerate shell where the \
               SCF stopped; on every other molecule (the fixtures) the result is the \
               default one",
    },
    Flag {
        name: "--saddle-check",
        values: &["all"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "checks every molecule for an SCF state on a saddle of the orbital rotations; \
               the fixtures are minima, so the result is the default one",
    },
    Flag {
        name: "--descend-saddle",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "follows a molecule's saddle down to a minimum; the fixtures are minima, so \
               the result is the default one",
    },
    Flag {
        name: "--td-tol",
        values: &["1e-5"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td; looser than the default on purpose",
    },
    Flag {
        name: "--td-state",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td; the analytic excited-state gradient",
    },
    Flag {
        name: "--td-hessian",
        values: &["1"],
        domain: Domain::Any,
        cost: Cost::Heavy,
        note: "configures --td; the analytic excited-state Hessian of an isolated root. The root index is a VALUE, so the per-root axis lives in the_td_hessian_casida_matrix_is_implemented rather than in the pair sweep",
    },
    Flag {
        name: "--stab",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "wavefunction stability eigenvalues per channel (design §17 STAB, block Davidson); molecular and cells",
    },
    Flag {
        name: "--stab-follow",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "stability analysis, then descend unstable channels (re-converged SCF per descent); on stable fixtures no descent runs",
    },
    Flag {
        name: "--stab-follow-external",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "implies --stab-follow, then follows the lowest external instability into the spinor SCF; on stable fixtures nothing is followed",
    },
    Flag {
        name: "--stab-max-descents",
        values: &["2"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --stab-follow (the descent cap); refused before any SCF without it",
    },
    Flag {
        name: "--td-spectrum",
        values: &["td.dat"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "configures --td; length gauge, so it is refused under PBC",
    },
    Flag {
        name: "--td-broadening",
        values: &["0.4"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td-spectrum",
    },
    Flag {
        name: "--polarizability",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "CPHF static alpha",
    },
    Flag {
        name: "--ir",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Hessian + APT",
    },
    Flag {
        name: "--raman",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "Hessian + dalpha/dR",
    },
    Flag {
        name: "--diffuse",
        values: &[],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --polarizability, --raman and --td",
    },
    Flag {
        name: "--diffuse-memory-limit",
        values: &["4096"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --diffuse",
    },
    Flag {
        name: "--excitation-shifts",
        values: &["shifts.toml"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td with --diffuse; the pair sweep meets only its refusal",
    },
    Flag {
        name: "--shift-derivatives-save",
        values: &["derivatives.toml"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --td with --diffuse; the pair sweep meets only its refusal",
    },
    Flag {
        name: "--vib-step",
        values: &["5e-3"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures the --raman fallback route",
    },
    Flag {
        name: "--vib-broadening",
        values: &["10"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "configures --ir-spectrum/--raman-spectrum",
    },
    Flag {
        name: "--ir-spectrum",
        values: &["ir.dat"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "implies --ir",
    },
    Flag {
        name: "--raman-spectrum",
        values: &["raman.dat"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "implies --raman",
    },
    Flag {
        name: "--apt-save",
        values: &["apt.txt"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "implies --ir",
    },
    Flag {
        name: "--dalphadr-save",
        values: &["dalphadr.txt"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "implies --raman",
    },
    Flag {
        name: "--scale-term",
        values: &["repulsion=1.0"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "factor 1.0: the identity, so the flag's plumbing is tested without moving any number",
    },
    Flag {
        name: "--set-param",
        values: &["pa_rep_alpha[0]=2.3064151254"],
        domain: Domain::Any,
        cost: Cost::Cheap,
        note: "the shipped value written back: same reasoning as --scale-term",
    },
    Flag {
        name: "--efield",
        values: &["0.0,0.0,0.001"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "a weak field; the position operator makes it ill-defined under PBC, which is documented in EXPECTED",
    },
    Flag {
        name: "--bfield",
        values: &["0.0,0.0,0.05"],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "a uniform external magnetic field. A weak one: the finite-B SCF is complex and \
               costs a second (zero-field) SCF for the reference, and a strong field would turn \
               a cheap matrix cell into an expensive one for no new code path. Molecular \
               because a uniform B at a general flux breaks lattice translation (the \
               magnetic translation group), which is documented in EXPECTED together with the \
               commensurate-flux route of a crystal",
    },
    Flag {
        name: "--bfield-full-phase",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "the operator-valued London phase instead of the pair-midpoint one. On its own \
               this is inert — it configures --bfield and is refused without it — so the matrix \
               reaches it through the pair",
    },
    Flag {
        name: "--bfield-no-tmag",
        values: &[],
        domain: Domain::Molecular,
        cost: Cost::Cheap,
        note: "drops the T^mag kinetic extension, which is a DECLARED model extension rather \
               than a consequence of the phase. Same pairing as --bfield-full-phase",
    },
];

/// A PAIR whose cost is out of all proportion to either flag alone, demoted to
/// the heavy tier.
///
/// The tier is normally a property of one flag, because cost normally is. This
/// is the exception the matrix found: `--opt` on H2 is 2.7 s and `--nn` alone
/// is under a second, but together each L-BFGS trial geometry re-predicts the
/// parameter shifts AND assembles the `(dE/dΔp)(dΔp/dR)` chain, at `2 ×
/// (shift slots)` extra SCF solves per step, for as many steps as the line
/// search takes. Keeping `--nn` itself cheap matters: its eight refusals fire
/// before the checkpoint is even loaded, and those are the interactions worth
/// having in the fast tier.
struct SlowPair {
    a: &'static str,
    b: &'static str,
    why: &'static str,
}

const SLOW_PAIRS: &[SlowPair] = &[
    SlowPair {
        a: "--nn",
        b: "--opt",
        why: "NN-consistent forces at every optimizer step",
    },
    SlowPair {
        a: "--nn",
        b: "--opt-output",
        why: "--opt-output implies --opt",
    },
    SlowPair {
        a: "--nn",
        b: "--opt-traj",
        why: "--opt-traj implies --opt",
    },
];

fn is_slow_pair(a: &Flag, b: &Flag) -> bool {
    SLOW_PAIRS.iter().any(|pair| {
        (pair.a == a.name && pair.b == b.name) || (pair.a == b.name && pair.b == a.name)
    })
}

/// What the heavy tier actually costs, per SINGLE on the [`Fixture::Cell`]
/// geometry, measured in release with `RAYON_NUM_THREADS=1` (which
/// is what [`execute`] sets, so these are per-core numbers and do not shift
/// with the box's width). Quoted in the `#[ignore]` reason so the number is
/// visible without reading this file.
///
/// The whole tier is 71 invocations and 2683 s of serial work — 317 s of wall
/// clock at `GXTB_CLI_MATRIX_JOBS=12`. The pairs dominate it: `--cubic-fc` is
/// the most expensive single but the `--foec` and `--nn + --opt` pairs are
/// where the seconds actually are.
///
/// Re-run in full: 287 s of wall clock at the same 12 workers, and
/// the split held — 27 results, 43 documented refusals, the one recorded
/// [`KNOWN_BUGS`] entry, 0 failures. The four longest were `--cubic-fc` at
/// 180 s and the three `--nn`-driven optimizations at 165-171 s, which is the
/// measurement [`SLOW_PAIRS`] exists to act on.
const HEAVY_COST: &str = "--elastic 4 s, --phonons 21 s, --toec 30 s, --gruneisen 54 s, \
                          --foec 103 s, --cubic-fc 188 s (with --cubic-fc-save; refused \
                          instantly without it), --cell-opt 63 s (to its softmin refusal), \
                          plus the SLOW_PAIRS at 180-215 s each";

// ---------------------------------------------------------------------------
// The documented incompatibilities
// ---------------------------------------------------------------------------

/// One documented reason the CLI may refuse.
struct Expected {
    /// A distinctive substring of the crate's own message. Matched against the
    /// `error: …` line, in table order.
    needle: &'static str,
    /// Which tier is expected to trigger it. An entry no run triggers is
    /// STALE and fails the test, so this has to be honest.
    tier: Cost,
    /// Why the combination cannot work. This is the documentation half of the
    /// asset: a reader should not have to open `src/cli.rs` to learn it.
    why: &'static str,
}

/// The incompatibility list. Every non-zero exit in the matrix must match one
/// of these, and every one of these must be matched by some run in its tier.
///
/// Ordered roughly as the CLI checks them. Where two messages could both match
/// a line the more specific needle comes first — [`classify`] takes the FIRST
/// match, so a duplicated needle is a row that can never be hit.
///
/// # Library guards this table deliberately does not carry
///
/// A guard no command line can reach cannot live here: the staleness assert
/// below fails an entry nothing triggers, and rightly so. One guard is in that
/// position and is recorded here instead of in the table.
///
/// `dfpt::solve_q`'s `the per-q DFPT solve on an OPEN-SHELL k stack` is
/// FRONTED. Measured: `response h2box.xyz --phonons 1 1 1
/// --phonons-band 0,0,0:0.5,0,0 --unrestricted` refuses with `dP/dR is
/// closed-shell only` — the geometry density response is asked before the
/// q-phased solve, and refuses first for the same underlying reason (no UCPHF
/// geometry response). The deeper guard stays in the library because the Rust
/// API calls `QResponseSolver` directly, where nothing fronts it.
const EXPECTED: &[Expected] = &[
    Expected {
        needle: "the --lanczos-* controls need --lanczos-spectrum PATH",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "the quantum metric needs periodic input (a cell)",
        tier: Cost::Cheap,
        why: "The metric belongs to the bands of a lattice; its 1/V normalization has no molecular limit.",
    },
    Expected {
        needle: "--quantum-metric-save writes the metric at every k point; add --quantum-metric",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--elastic-fd requires --elastic or --elastic-moduli",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--elastic-relax-ions requires --elastic, --elastic-moduli, --christoffel, --toec or --foec",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--elastic-strain-step requires --elastic, --elastic-moduli or --christoffel",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--phonon-thermo-exclude-imaginary requires --phonon-thermo",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--phonons-save requires --phonons",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--phonons-vectors-save requires --phonons",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--gruneisen-bulk-modulus requires --gruneisen",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--quartic-fc-save requires --quartic-fc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--quartic-fc-route requires --quartic-fc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--quartic-fc-step requires --quartic-fc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--static-dielectric-epsilon requires --static-dielectric",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--kpoints-symmetry requires --kpoints",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--bfield-no-tmag requires --bfield",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cell-opt-fmax requires --cell-opt",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cell-opt-smax requires --cell-opt",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--opt-max-iterations requires --opt, --cell-opt, --opt-output or --opt-traj",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--dc-buf requires --dc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--dc-cent requires --dc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--dc-smooth requires --dc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--dc-preset requires --dc",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--fc-max-quanta requires --fc-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--fc-max-total requires --fc-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--fc-broadening requires --fc-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--exafs-rpath requires --exafs",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--exafs-krange requires --exafs",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--exafs-kweight requires --exafs",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--exafs-window requires --exafs",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--exafs-temperature requires --exafs",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--hessian-save requires --hessian, --hessian-analytic or --hessian-numerical",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--multipole-gradient-convention requires --multipole-gradient",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-broadening requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-fwhm requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-points requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-range requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-element requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--nmr-reference requires --nmr-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cd-fwhm requires --ecd-spectrum or --vcd-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cd-profile requires --ecd-spectrum or --vcd-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cd-points requires --ecd-spectrum or --vcd-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--cd-range requires --ecd-spectrum or --vcd-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--vcd-origin requires --vcd or --vcd-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--td-tol requires --td, --mcd, --td-ecd-giao, --td-ecd-giao-tda or --td-ecd-giao-full-phase",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--td-spectrum requires --td",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--td-broadening requires --td-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--vib-step requires --ir or --raman",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "--vib-broadening requires --ir-spectrum or --raman-spectrum",
        tier: Cost::Cheap,
        why: "The option configures that request and has nothing to act on without it.",
    },
    Expected {
        needle: "NEXAFS modifiers require --nexafs",
        tier: Cost::Cheap,
        why: "Absorber, polarization and core-hole controls need a NEXAFS calculation.",
    },
    Expected {
        needle: "--alpha-damping requires --alpha-omega",
        tier: Cost::Cheap,
        why: "A damping width belongs to the requested frequency-dependent polarizability.",
    },
    Expected {
        needle: "--time-odd-exchange configures the excitations and the frequency-dependent",
        tier: Cost::Cheap,
        why: "The kernel option belongs to a requested alpha(w), beta or gamma.",
    },
    Expected {
        needle: "with the time-odd exchange kernel is not implemented yet",
        tier: Cost::Cheap,
        why: "The odd-sector kernel is set up for undamped integer-occupation references without iterated basis charges or post-SCF CPCM-X.",
    },
    Expected {
        needle: "--bfield-full-phase requires --bfield",
        tier: Cost::Cheap,
        why: "The operator-valued London phase needs an explicit magnetic field.",
    },
    Expected {
        needle: "the real orbital-amplitude export cannot represent a finite-magnetic-field response",
        tier: Cost::Cheap,
        why: "These response paths require real occupied–virtual amplitudes, while a finite magnetic field uses a complex Fock and density.",
    },
    Expected {
        needle: "MCD needs global molecular orbitals at zero magnetic field",
        tier: Cost::Cheap,
        why: "The Faraday coefficients differentiate the zero-field response of global molecular orbitals.",
    },
    Expected {
        needle: "Floquet controls require --floquet OMEGA,FIELD",
        tier: Cost::Cheap,
        why: "Stationary controls need a driving frequency and field amplitude.",
    },
    Expected {
        needle: "Floquet: a molecular restricted singlet with zero electronic temperature is required",
        tier: Cost::Cheap,
        why: "The molecular sampler continues integer-occupied field-free singlet orbitals.",
    },
    Expected {
        needle: "Floquet: polarization must be a finite nonzero vector",
        tier: Cost::Cheap,
        why: "The electric-field amplitude requires a definable polarization direction.",
    },
    Expected {
        needle: "Floquet: use finite drive parameters, positive omega, cutoff and ramp_steps",
        tier: Cost::Cheap,
        why: "A requested harmonic must fit in the product of the retained photon expansions.",
    },
    Expected {
        needle: "augmented orbital calculations require a collinear ground-state SCF reference",
        tier: Cost::Cheap,
        why: "Ionic and extended orbitals use collinear ground-state references instead of a ROKS or stability-following state.",
    },
    Expected {
        needle: "use zero electronic temperature and a global molecular SCF determinant",
        tier: Cost::Cheap,
        why: "Finite-temperature occupations do not specify the model's occupied Pauli projector.",
    },
    Expected {
        needle: "ionic basis settings require --ionic-virtuals",
        tier: Cost::Cheap,
        why: "A basis or ionic spin setting needs the ionic attachment calculation.",
    },
    Expected {
        needle: "--diffuse changes --polarizability, --raman and --td; give one of them",
        tier: Cost::Cheap,
        why: "The diffuse functions enter these three properties only.",
    },
    Expected {
        needle: "requires --td N --diffuse",
        tier: Cost::Cheap,
        why: "The shifts and their derivatives belong to the excitations with diffuse functions.",
    },
    Expected {
        needle: "--diffuse-memory-limit requires --diffuse",
        tier: Cost::Cheap,
        why: "The limit applies only to the matrices of the diffuse response.",
    },
    Expected {
        needle: "--ionic-mcd-temperature requires --ionic-mcd-curie",
        tier: Cost::Cheap,
        why: "The population temperature applies only to the atomic Faraday C calculation.",
    },
    Expected {
        needle: "the molecular Curie controls require --molecular-mcd-curie",
        tier: Cost::Cheap,
        why: "The guide, active-window and population-temperature controls require a molecular Curie calculation.",
    },
    Expected {
        needle: "--molecular-mcd-curie requires --mcd-guide-charge",
        tier: Cost::Heavy,
        why: "The common guide determinant requires an explicit even-electron charge.",
    },
    Expected {
        needle: "--molecular-mcd-curie requires --mcd-active-orbitals",
        tier: Cost::Heavy,
        why: "The complete-CI space uses an explicitly selected orbital window.",
    },
    Expected {
        needle: "two-component attachment requires a doublet parent and a closed-shell singlet ion",
        tier: Cost::Heavy,
        why: "The single active electron carries the spin-orbit interaction only above a closed-shell ion.",
    },
    Expected {
        needle: "the tabulated two-component ECPs cover Fr, Ra and Lr; the molecule contains none",
        tier: Cost::Heavy,
        why: "Only those elements have semilocal spin-orbit potentials.",
    },
    Expected {
        needle: "atomic spin–orbit absorption requires one atom and a positive multiplet count",
        tier: Cost::Heavy,
        why: "Separate atomic angular momentum multiplets require a spherical one-centre reference.",
    },
    Expected {
        needle: "the Coulomb attachment operator requires an isolated field-free gas-phase molecule",
        tier: Cost::Heavy,
        why: "The periodic fixture lacks the molecular vacuum asymptote.",
    },
    Expected {
        needle: "an isolated gas-phase molecule without fields or NN shifts is required",
        tier: Cost::Heavy,
        why: "The current augmented response is an isolated-molecule operator.",
    },
    Expected {
        needle: "the packed integral solver supports up to 64 total AOs",
        tier: Cost::Heavy,
        why: "The dense augmented operator has an explicit AO memory limit.",
    },
    Expected {
        needle: "one ionic root is allowed for",
        tier: Cost::Heavy,
        why: "Each derivative order reports one attachment surface per request.",
    },
    Expected {
        needle: "select one extended-space response method",
        tier: Cost::Heavy,
        why: "Each augmented spectral request chooses one response operator.",
    },
    Expected {
        needle: "select one extended-space gradient root",
        tier: Cost::Heavy,
        why: "One TDA or RPA root defines the selected excited-surface gradient.",
    },
    Expected {
        needle: "select one extended-space Hessian root",
        tier: Cost::Heavy,
        why: "One TDA or RPA root defines the selected excited-surface Hessian.",
    },
    Expected {
        needle: "--quantum-hall needs the field it is taken at",
        tier: Cost::Cheap,
        why: "--quantum-hall alone. The field has NO default on purpose: design section 8.8 \
              forbids reporting a flux the caller did not ask for, and inventing one here \
              would be that same fault one level up",
    },
    Expected {
        needle: "configures the quantum Hall conductance; add",
        tier: Cost::Cheap,
        why: "any of --quantum-hall-flux / --quantum-hall-field / --quantum-hall-plane / \
              --quantum-hall-max-q / --quantum-hall-mesh / --quantum-hall-save without the \
              driver; refused BEFORE any SCF",
    },
    Expected {
        needle: "which is INCOMMENSURATE",
        tier: Cost::Cheap,
        why: "--quantum-hall with --quantum-hall-field at a value whose flux through this \
              cell is not p/q for any q inside the budget. This is design section 8.8 gate 5 \
              reached from the command line: the refusal names the nearest admissible \
              fields and the q each one would cost, and NOTHING is snapped",
    },
    Expected {
        needle: "both name the field; give one",
        tier: Cost::Cheap,
        why: "--quantum-hall-flux together with --quantum-hall-field: two spellings of the \
              same quantity, and silently preferring one would be a choice the caller did \
              not make",
    },
    Expected {
        needle: "configures the Wannier charge centre flow",
        tier: Cost::Cheap,
        why: "any of --wannier-flow-axes / --wannier-flow-loop / --wannier-flow-points / \
              --wannier-flow-offset / --wannier-flow-spin / --wannier-flow-save without the \
              driver; refused BEFORE any SCF",
    },
    Expected {
        needle: "configures electronic Boltzmann transport",
        tier: Cost::Cheap,
        why: "any of --transport-mesh / --transport-temperature / --transport-doping / \
              --transport-mu / --transport-save without the driver; refused BEFORE any SCF",
    },
    Expected {
        needle: "--berry-dipole needs the temperature it is taken at",
        tier: Cost::Cheap,
        why: "--berry-dipole alone, or with any modifier but the temperature. The temperature \
              has NO default: the dipole is a Fermi-surface integral whose window IS the \
              temperature, so inventing one would report an answer at a condition the \
              caller never named",
    },
    Expected {
        needle: "configures the Berry curvature dipole; add --berry-dipole",
        tier: Cost::Cheap,
        why: "a --berry-dipole-* modifier without --berry-dipole: nothing would consume it, \
              the same both-directions rule every configuring flag keeps",
    },
    Expected {
        needle: "--berry-dipole-mu and --berry-dipole-doping both fix the carrier count",
        tier: Cost::Cheap,
        why: "the two ways of naming the filling together with --berry-dipole; the chemical \
              potential IS the carrier count, so honouring both would solve one equation \
              twice with two answers",
    },
    Expected {
        needle: "--transport needs the temperature it is taken at",
        tier: Cost::Cheap,
        why: "--transport alone. The temperature has NO default on purpose: every tensor \
              reported is a function OF temperature, so inventing one would report an \
              answer at a condition the caller never named",
    },
    Expected {
        needle: "both fix the carrier count",
        tier: Cost::Cheap,
        why: "--transport-mu together with --transport-doping: two spellings of the same \
              quantity, and silently preferring one would be a choice the caller did not \
              make",
    },
    Expected {
        needle: "configures the effective mass tensor",
        tier: Cost::Cheap,
        why: "any of --effective-mass-k / --effective-mass-tolerance / --effective-mass-spin / \
              --effective-mass-save without the driver; refused BEFORE any SCF",
    },
    // REMOVED (periodic open-shell response landed). The periodic field routes
    // (--dielectric-tensor, --born-charges --born-charges-source dfpt,
    // --berry-polarization, --piezo, --quantum-hall) used to refuse an
    // open-shell reference by name; `dfpt::field_unrestricted` now supplies
    // the per-spin KPair blocks and the coupled UCPHF kernel, and the
    // report-level drivers route on the REFERENCE rather than on a flag. The
    // restricted stack's own entry point still refuses an open-shell state —
    // as a REDIRECT, not a deferral — but no CLI invocation reaches it, and
    // a documented refusal that nothing triggers is as much a bug here as a
    // missing one.
    Expected {
        needle: "not defined for a periodic cell",
        tier: Cost::Cheap,
        why: "--multipole-gradient (or any molecular-moment entry point) on the periodic \
              fixture. MEASURED: before the guard, `--multipole-gradient 1` on the \
              7 A cell exited 0 and printed a dM/dR block, which was a function of where the \
              atoms sat in the cell. `sum q r^n` is built from the position operator, which has \
              no well-defined matrix elements on the Born-von-Karman torus; the periodic \
              observables are --berry-polarization and --born-charges. Refused in the LIBRARY \
              so the Python and ASE surfaces inherit it",
    },
    Expected {
        needle: "dM/dR: the analytic route is zero-field only",
        tier: Cost::Cheap,
        why: "--multipole-gradient with --efield. The moment derivative's four parts are built \
              from the zero-field response buffers; the field channel of the FROZEN AES moment \
              derivative is not wired in, so a finite-field dM/dR would silently be the \
              zero-field tensor evaluated on a polarized density",
    },
    Expected {
        needle: "dM/dR: the analytic route does not carry the NN parameter-shift channel",
        tier: Cost::Cheap,
        why: "--multipole-gradient with --nn. The NN shifts move the H0 parameters, and the \
              moment derivative would need the (dM/dDp)(dDp/dR) chain the corrected gradient \
              carries. Refused rather than reported as the unshifted derivative",
    },
    Expected {
        needle: "dM/dR: closed shell only",
        tier: Cost::Cheap,
        why: "the multipole COORDINATE derivative on an unrestricted reference: it needs the \
              corresponding unrestricted operator response",
    },
    Expected {
        needle: "force_unrestricted is only meaningful on a multiplicity-1 molecule",
        tier: Cost::Cheap,
        why: "--unrestricted with --uhf N>0 or --multiplicity M>1. The flag asks for the UHF \
              loop on a CLOSED SHELL (the broken-symmetry M_s = 0 basin); at any other \
              multiplicity the SCF is already unrestricted, so the request is either a \
              misunderstanding or a no-op wearing a flag. Refused rather than ignored, because \
              a silently accepted no-op is how a user concludes the flag did something",
    },
    Expected {
        needle: "--cotton-mouton-response-iterations requires --cotton-mouton",
        tier: Cost::Cheap,
        why: "the response iteration cap applies to the requested Cotton-Mouton calculation",
    },
    Expected {
        needle: "configures --cotton-mouton but --cotton-mouton was not requested",
        tier: Cost::Cheap,
        why: "--cotton-mouton-temperature without --cotton-mouton: nothing would consume the \
              temperature, the same both-directions rule every configuring flag keeps",
    },
    Expected {
        needle: "but none of them was requested, so nothing would consume it",
        tier: Cost::Cheap,
        why: "--soc-zeta and --soc-model are refused when none of --spin-orbit, --dmi and \
              --anisotropy is present, the same both-directions rule every configuring flag \
              keeps: nothing would consume the table or the model name",
    },
    Expected {
        needle: "needs a zeta source",
        tier: Cost::Cheap,
        why: "--spin-orbit or --anisotropy without --soc-zeta / --soc-model. zeta is a \
              REQUIRED input with no default -- g-xTB carries no spin-orbit constant and the \
              project does not recite a table -- so a driver without a source is refused \
              before the SCF, naming the drivers that asked and the two sources",
    },
    Expected {
        needle: "needs a SPIN-POLARIZED reference",
        tier: Cost::Cheap,
        why: "--anisotropy, --g-tensor, --magnetoelectric or --moke on a closed-shell fixture \
              (the singles run every flag on h2.xyz and water). A closed-shell singlet carries \
              no moment to orient, no spin to define g on, no first-order-in-zeta electric x \
              magnetic cross term and no antisymmetric alpha(omega), so every entry would be a \
              structural zero with an undefined direction -- the matrix caught exactly that as \
              a NaN in the moment deviation. Refused by name after the SCF, before any spinor \
              or response solve",
    },
    Expected {
        needle: "the request is the HIGH-SPIN state, so its multiplicity must be at least 3",
        tier: Cost::Cheap,
        why: "--heisenberg on a molecular fixture: none is a high-spin state (H2 and water are \
              singlets, the radical a doublet). The mapping needs the HS determinant to be the \
              request and one unpaired electron per site at least, so a singlet or a doublet \
              is an input error, refused by name after the SCF and before the BS SCF",
    },
    Expected {
        needle: "the broken-symmetry exchange coupling of a periodic cell",
        tier: Cost::Cheap,
        why: "--heisenberg on the cell fixture: periodic broken-symmetry exchange. The lattice exchange is the \
              spin-spiral / magnon route, and a broken-symmetry determinant of a cell needs its \
              site split per image",
    },
    Expected {
        needle: "--heisenberg-unpaired configures --heisenberg but --heisenberg was not requested",
        tier: Cost::Cheap,
        why: "--heisenberg-unpaired alone: a configuration flag without its driver would be \
              silently ignored, so it is refused before any SCF",
    },
    Expected {
        needle: "configures --spin-spiral but --spin-spiral was not requested",
        tier: Cost::Cheap,
        why: "--spiral-factors or a non-default --spiral-cone without --spin-spiral: nothing \
              would consume the torus size or the cone angle",
    },
    Expected {
        needle: "--spin-spiral needs a periodic input (a cell)",
        tier: Cost::Cheap,
        why: "--spin-spiral on a molecule (the singles run every flag on every fixture): a \
              spin spiral is a PERIODIC object and its fractions name a wavevector of a \
              reciprocal lattice the molecule does not have; refused before the SCF",
    },
    Expected {
        needle: "builds its own Gamma-point Born-von-Karman supercell",
        tier: Cost::Cheap,
        why: "--spin-spiral with --kpoints: the torus IS the grid, and a k stack has no \
              real-space spinor density to seed a spiral from; refused before the SCF",
    },
    Expected {
        needle: "needs --spiral-factors N1 N2 N3",
        tier: Cost::Cheap,
        why: "--spin-spiral alone on the cell: the torus has no default size, because q_s \
              must be commensurate with it and a silently chosen torus would silently choose \
              which spirals exist",
    },
    Expected {
        needle: "--dmi needs --spin-spiral",
        tier: Cost::Cheap,
        why: "--dmi without --spin-spiral: the DMI energy is the odd-in-q_s part of the spiral \
              energy, so there is nothing to take it from; refused before the SCF",
    },
    Expected {
        needle: "the magnon (transverse spin-flip) susceptibility chi+-(q) of a PERIODIC reference",
        tier: Cost::Cheap,
        why: "--magnon with a cell. The molecular q = 0 spin-flip operator, its Goldstone gate \
              and chi+- are implemented (design §9.3 the molecular magnon steps); the commensurate-q pattern over \
              the Born-von-Karman supercell is the commensurate-q magnon step / the commensurate lab-frame spin spiral and is not landed, and the \
              rotating frame at arbitrary q_s needs design §12 (the primitive-cell Fock). Refused BEFORE the supercell \
              SCF so the stage is what the user sees",
    },
    Expected {
        needle: "configure --piezo N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "any of --piezo-save / --piezo-step / --piezo-columns / --piezo-relax-ions / \
              --piezo-strain-charge WITHOUT --piezo. They configure a driver that is not \
              running, so the CLI refuses rather than accepting a flag whose only effect \
              would be to be ignored — the same rule --phonons-band-points and \
              --cubic-fc-save follow. The refusal is up front, before any SCF is paid for",
    },
    Expected {
        needle: "builds its reference from the aufbau propagator",
        tier: Cost::Cheap,
        why: "`--etemp` with an occupied-virtual amplitude route: --td, --ir, \
              --raman, --apt-save, --dalphadr-save, --response-save, and --born-charges through \
              dP/dR. `OccVirtResponsePropagator::from_converged_*` SYNTHESISES an aufbau filling \
              from the converged Fock at every electronic temperature, so on a smeared state the \
              metric weight g = f_n - f_m, the energy denominators and the energy-weighted \
              density all describe a DIFFERENT reference. The result would be the cold response \
              wearing an analytic label, and nothing downstream could notice, because it is a \
              perfectly well-formed response of the wrong state. An audit and a compliance \
              review found four of these routes answering rather than refusing \
              (design §3 (metallic DFPT)); the analytic Hessian and static molecular polarizability \
              use the occupation channel of hessian::metallic",
    },
    Expected {
        needle: "an equation of state needs periodic input",
        tier: Cost::Cheap,
        why: "--eos on a molecule. E(V) is the energy as a function of the CELL volume, and a \
              molecule has no cell — there is no volume to scan, not merely a scan that is hard \
              to do. design §18.2 (the equation of state)",
    },
    Expected {
        needle: "a finite MAGNETIC field with a SMEARED reference",
        tier: Cost::Cheap,
        why: "--etemp (or --dc, which sets its own electronic temperature) with --bfield. At \
              kT > 0 the variational quantity is the Mermin free energy A = E - T*S_el -- the \
              one whose gradient is the force -- and the only occupations this path can see are \
              the ZERO-FIELD ones: H(B) is a different Hamiltonian with a different spectrum, \
              spin-Zeeman shifted on an open-shell reference. Reporting E(B) beside E(0)'s \
              entropy would hand back a free energy the gradient beside it is not the derivative \
              of, which is the class of defect the metallic Hessian's kT guard exists for. A \
              statement about the REQUEST, not a roadmap gap: run the finite-B state at kT = 0, \
              or read E(B) off `GeneratedScfState::magnetic_field`, which reports the SCF's own \
              energy without claiming a gradient. At the default kT = 0 the entropy term is \
              exactly 0.0, so nothing else moves",
    },
    Expected {
        needle: "uniform magnetic field of arbitrary strength breaks the translations",
        tier: Cost::Cheap,
        why: "--bfield with a cell at an ARBITRARY field. A uniform B breaks lattice \
              translation — the symmetry group is the MAGNETIC translation group, whose \
              elements do not commute at a general flux — so there is no Bloch Hamiltonian to \
              converge on the primitive cell. Two routes exist and neither is this flag: the \
              orbital-magnetization and GZ-X tracks (design §8.4-§8.6), which are the LINEAR \
              response and are different objects; and, at a COMMENSURATE flux of (p/q) flux \
              quanta per cell, the magnetic supercell of q cells on which the magnetic \
              translations DO commute — the Hofstadter/TKNN route to the quantized Hall \
              conductance and the self-consistent state of the response kind magnetic-gamma-scf",
    },
    // `--bfield` on a CLOSED-SHELL molecule used to appear here: the ordinary
    // calculate path always produces a gradient, the finite-`B` SCF is attached
    // ALONGSIDE the zero-field state, and that path would have handed back
    // `dE(0)/dR` for a caller who asked for a field — so it refused by name.
    // The finite-`B` geometry gradient now exists (`magnetic::gradient`,
    // design §8.2 (the imaginary response and magnetizability)) and the path returns `dE(B)/dR`, so those runs exit 0
    // and the entry would be STALE. What remains is the open-shell half, below.
    // `--bfield` on the CH3 RADICAL used to appear here too, for the other
    // half of the same reason: the restricted assembly seeds the pair-local
    // phase leg with ONE real-slot Fock `dE/dP_eff`, and a collinear UHF state
    // has two channels. That is now implemented
    // (`magnetic::magnetic_field_unrestricted_gradient`, design §8.2 (the imaginary response and magnetizability)):
    // a real-slot Fock per channel, the `-K[P] + 2K[P^sigma]` exchange
    // adjoints in their `2(A^a + A^b)` combination, the spin-polarization
    // shell potential at the finite-`B` magnetization, and the SPIN-ZEEMAN
    // block — whose explicit `dS/dR` + `d(theta)/dR` legs and Pulay leg cancel,
    // and are both built and measured because keeping only the Pulay half
    // (which the solver produces whether or not anyone asks) is wrong by
    // 9.6e-5 Eh/bohr on that fixture while passing every symmetry gate. Both
    // runs now exit 0, so the entry would be STALE.
    // -- domain: molecular-only properties on a periodic cell -----------------
    Expected {
        needle: "requests periodicity but the input has no Lattice=",
        tier: Cost::Cheap,
        why: "--pbc names which of the three LATTICE VECTORS repeat, so it presupposes a \
              Lattice= to be periodic in; the molecular fixtures have none. This refusal is \
              raised at geometry parse, before any flag validation, which is why the entry \
              leads the table. The all-false mask --pbc F F F is the one spelling that is \
              still accepted there: it means 'molecule', and a molecule is what the fixture \
              already is",
    },
    Expected {
        needle: "--kpoints requires a periodic input",
        tier: Cost::Cheap,
        why: "a k grid needs a lattice; the molecular fixtures have none",
    },
    Expected {
        needle: "--stress requires a periodic input",
        tier: Cost::Cheap,
        why: "the stress is dE/dstrain of a cell",
    },
    Expected {
        needle: "--cell-opt requires a periodic input",
        tier: Cost::Heavy,
        why: "there is no cell to relax on a molecule",
    },
    Expected {
        needle: "--elastic requires a periodic input",
        tier: Cost::Heavy,
        why: "elastic constants are strain derivatives of a cell",
    },
    Expected {
        needle: "--cubic-fc/--toec/--foec require a periodic input",
        tier: Cost::Heavy,
        why: "the molecular anharmonic route is --anharm",
    },
    Expected {
        needle: "--phonons needs periodic input",
        tier: Cost::Heavy,
        why: "a phonon is a lattice excitation: the BvK supercell the Hessian is folded on \
              does not exist without a cell. The message points at --hessian / --ir, which \
              are the molecular answers to the same question — this entry and the next were \
              MISSING until the heavy tier was first run to completion, and \
              they are the only two periodic-only drivers whose refusal nothing pinned",
    },
    Expected {
        needle: "--gruneisen needs periodic input",
        tier: Cost::Heavy,
        why: "the mode Grueneisen parameter is −(V/omega)domega/dV, and there is no V \
              without a cell; the molecular anharmonic track is --anharm",
    },
    Expected {
        needle: "the PBC electric-field response at a finite electronic temperature",
        tier: Cost::Cheap,
        why: "--dielectric-tensor with --etemp. A smeared filling makes the occupation \
              response df/deps a live leg of the perturbation, and the d/dk Sternheimer \
              stack carries only the fixed-occupation sector — so a finite kt is a typed \
              NotImplemented naming roadmap the q-phased kernel and incommensurate q, not a silently colder tensor. FOUND BY \
              THIS MATRIX when the flag was added: the library guard existed, \
              nothing on any surface reached it. Note --born-charges does NOT raise it: its \
              default source is the model route, which has no field stack",
    },
    Expected {
        needle: "the first-principles dielectric tensor needs periodic input",
        tier: Cost::Cheap,
        why: "eps_inf = 1 + (4*pi/V) alpha^cell is normalized by a CELL volume, and the d/dk \
              response it comes from replaces the position operator precisely because there \
              is no molecular limit to take. The molecular answer is --polarizability",
    },
    Expected {
        needle: "--optical-activity-origin configures --optical-activity / --roa but neither was \
                 requested",
        tier: Cost::Cheap,
        why: "the gauge origin without the tensor it configures (G'(omega) or the ROA) is a \
              typo; refused before any SCF",
    },
    Expected {
        needle: "Raman optical activity is molecular",
        tier: Cost::Heavy,
        why: "--roa on the cell: r, the quadrupole and L about a point are not periodic \
              operators",
    },
    Expected {
        needle: "the optical-activity tensor G'(omega) is molecular",
        tier: Cost::Cheap,
        why: "--optical-activity on the cell: r and L about a point are not periodic operators",
    },
    Expected {
        needle: "--dielectric-q N1 N2 N3 needs --dielectric-q-point",
        tier: Cost::Cheap,
        why: "--dielectric-q without its q point: a finite-q response has no default q (q = 0 \
              is --dielectric-tensor), so the flag alone asks nothing. Refused before any SCF",
    },
    Expected {
        needle: "--dielectric-q-point configures --dielectric-q N1 N2 N3 but --dielectric-q was \
                 not requested",
        tier: Cost::Cheap,
        why: "the q point without the torus it must be commensurate with. Refused before any SCF",
    },
    Expected {
        needle: "the finite-q dielectric function needs periodic input",
        tier: Cost::Cheap,
        why: "--dielectric-q on a molecule: a plane wave e^{iq.r} needs a lattice to be \
              commensurate with and a cell volume to normalize the induced density by",
    },
    Expected {
        needle: "the periodic first hyperpolarizability needs periodic input",
        tier: Cost::Cheap,
        why: "--periodic-beta on a molecule: beta^cell is per PRIMITIVE CELL and its covariant \
              leg is a k derivative, neither of which a molecule has. The molecular answer is \
              --beta",
    },
    Expected {
        needle: "the first-principles (d/dk-DFPT) Born effective charges needs periodic input",
        tier: Cost::Cheap,
        why: "--born-charges-source dfpt on a molecule: Z* is dmu/du per CELL through the \
              Berry connection, which has no molecular form. The molecular analogue is the \
              APT (--ir --apt-save)",
    },
    Expected {
        needle: "model Born charges need periodic input",
        tier: Cost::Cheap,
        why: "--born-charges with its DEFAULT source (model): the library's own refusal, \
              raised from phonon::nac rather than from the driver, because the model route \
              does not go through dfpt::report. Same reason as the dfpt one",
    },
    Expected {
        needle: "the Berry-phase polarization needs periodic input",
        tier: Cost::Cheap,
        why: "a Wilson loop runs on the Brillouin zone of a lattice, and the polarization \
              quantum a/V is a lattice vector over a cell volume; neither exists for a \
              molecule, whose dipole is the well-defined single-valued object instead",
    },
    Expected {
        needle: "--periodic-raman-modes projects the periodic Raman tensor on the Gamma modes",
        tier: Cost::Cheap,
        why: "the mode projection without the tensor it projects. Refused BEFORE the first SCF, \
              the rule of every configuring flag of the periodic response family",
    },
    Expected {
        needle: "the periodic Raman tensor needs periodic input",
        tier: Cost::Heavy,
        why: "--periodic-raman on a molecule: dalpha^cell/du is per PRIMITIVE CELL with every \
              image of the atom moved, and its field legs are d/dk responses, none of which a \
              molecule has. The molecular answer is --raman",
    },
    Expected {
        needle: "--dielectric-tensor-save writes the first-principles eps_inf table",
        tier: Cost::Cheap,
        why: "a save path with no driver. Refused BEFORE the first SCF, which is the whole \
              point: the crate has a recorded defect where --foec --toec-save ran 244 stress \
              evaluations and refused afterwards",
    },
    Expected {
        needle: "--born-charges-save/--born-charges-source configure --born-charges",
        tier: Cost::Cheap,
        why: "same rule, and it covers the SOURCE selector too: asking for the first-principles \
              route without asking for Born charges at all is a typo, not a request",
    },
    Expected {
        needle: "--berry-polarization-save writes the Berry-phase polarization table",
        tier: Cost::Cheap,
        why: "same rule as the other two save companions",
    },
    Expected {
        needle: "no lattice direction of the",
        tier: Cost::Cheap,
        why: "--berry-polarization on a torus with fewer than three divisions along EVERY \
              lattice direction. A Wilson loop needs at least three k points along its \
              direction to resolve a winding, and interpolating to get more would leave the \
              SCF's own k set — so the library refuses rather than returning a phase that \
              is not one. Reachable in the matrix through the --kpoints/--pbc pairs that \
              leave the flag on a mesh its own value cannot rescue",
    },
    Expected {
        needle: "--alpb is molecular-only",
        tier: Cost::Cheap,
        why: "Born radii and the solvent-accessible surface are cluster constructions; a cell would get a plausible but meaningless number",
    },
    Expected {
        needle: "--ir/--raman are molecular-only",
        tier: Cost::Cheap,
        why: "IR intensities and Raman activities need the molecular dipole/polarizability, ill-defined under PBC",
    },
    Expected {
        needle: "hyperfine couplings are molecular only",
        tier: Cost::Cheap,
        why: "the AO point evaluation carries no periodic images",
    },
    Expected {
        needle: "periodic NMR shielding is the converse NMR",
        tier: Cost::Heavy,
        why: "--nmr-shielding fronts the library's typed converse-NMR deferral before any SCF is paid \
              for: the molecular GIAO assembly would otherwise build molecular-style operators \
              on a Gamma-point periodic state. Periodic shielding is specified deferred work \
              (design §8.5 converse NMR), not a category error",
    },
    Expected {
        needle: "--td-spectrum uses the length-gauge oscillator strength",
        tier: Cost::Cheap,
        why: "the length gauge is zero under PBC; the printed velocity-gauge f_vel is the meaningful one",
    },
    Expected {
        needle: "--polarizability uses the position-operator RHS",
        tier: Cost::Cheap,
        why: "the periodic dielectric response is a planned upgrade, not a silent wrong answer",
    },
    Expected {
        needle: "the response derivatives (U^F, dP/dF, dP/dR) are molecular only",
        tier: Cost::Cheap,
        why: "same position operator, same reason --polarizability refuses cells",
    },
    Expected {
        needle: "the effective mass tensor needs periodic input (a cell)",
        tier: Cost::Cheap,
        why: "--effective-mass alone on a molecule (the singles run every flag on every \
              fixture). It is a property of a lattice with a 1/V normalization that has no \
              molecular limit, and the driver says so before any SCF",
    },
    Expected {
        needle: "the Wannier charge centre flow needs periodic input (a cell)",
        tier: Cost::Cheap,
        why: "--wannier-flow alone on a molecule, for the same reason as the effective mass: \
              a lattice property with no molecular limit, refused before any SCF",
    },
    Expected {
        needle: "spin channel of a CLOSED-SHELL reference, which has only one",
        tier: Cost::Cheap,
        why: "--effective-mass --effective-mass-spin alpha or --wannier-flow \
              --wannier-flow-spin alpha on the closed-shell cell: a channel was named for a \
              reference that has only one. The pair sweep reaches both drivers' refusals with \
              one needle, because both say it in the same words",
    },
    Expected {
        needle: "the uniform (Pauli) spin susceptibility on a k-point stack",
        tier: Cost::Cheap,
        why: "--pauli-susceptibility --kpoints 1 1 1: the uniform Zeeman perturbation is a \
              q = 0 object and a Gamma cell is admitted, but the k-stacked occupation response \
              of the longitudinal spin channel is metallic DFPT (design §19.3) and is refused by name, \
              even on the 1x1x1 grid, because a grid is a stack",
    },
    Expected {
        needle: "the uniform (Pauli) spin susceptibility needs a RESTRICTED reference",
        tier: Cost::Cheap,
        why: "--pauli-susceptibility on the radical, or with --unrestricted: an unrestricted \
              state is converged at fixed (N_alpha, N_beta) with two Fermi levels, so it is \
              not stationary in the magnetization and the finite-field definition of chi_P \
              does not apply to it; refused rather than answered with the wrong derivative",
    },
    Expected {
        needle: "the Molden export is molecular only",
        tier: Cost::Cheap,
        why: "the format has no periodic Bloch wavefunction section this writer supports",
    },
    Expected {
        needle: "hyperpolarizability (periodic) is not implemented yet",
        tier: Cost::Cheap,
        why: "beta differentiates the polarizability, so it inherits its position-operator \
              restriction. The help text used to promise a periodic FD fallback; the library \
              refuses a cell on BOTH routes, and this matrix is what caught the divergence. \
              The needle CHANGED and the matrix caught that too: the refusal \
              used to be `the hyperpolarizability is molecular-only` (an InvalidInput), and \
              is now a typed NotImplemented naming roadmap periodic third-order response — the correct upgrade, \
              because a periodic beta is deferred work rather than a category error, and \
              `field_difference_hyperpolarizability` still carries the old InvalidInput as \
              a LIBRARY guard the CLI no longer routes to. Both --beta and --beta-step \
              raise it, from `response::hyperpolarizability::periodic_beta_deferral`",
    },
    Expected {
        needle: "anharmonic analysis is molecular-only",
        tier: Cost::Cheap,
        why: "it differentiates the analytic Hessian along normal modes, and the normal-mode \
              picture is not available for a cell (the periodic route is --cubic-fc)",
    },
    Expected {
        needle: "--cubic-along is molecular-only",
        tier: Cost::Cheap,
        why: "directional triples address molecular normal modes; the periodic route is \
              --cubic-fc",
    },
    Expected {
        needle: "--patterns configures --cubic-along/--quartic-along",
        tier: Cost::Cheap,
        why: "a pattern table with no triples to evaluate is a typo, and refusing costs \
              nothing (the file is never read)",
    },
    Expected {
        needle: "--quartic-along is molecular-only",
        tier: Cost::Cheap,
        why: "directional quadruples address molecular normal modes; the periodic route is \
              --quartic-fc",
    },
    Expected {
        needle: "--cubic-block is molecular-only",
        tier: Cost::Cheap,
        why: "coordinate blocks address plain molecular coordinates; the periodic route is \
              --cubic-fc",
    },
    Expected {
        needle: "--quartic-block is molecular-only",
        tier: Cost::Cheap,
        why: "coordinate blocks address plain molecular coordinates; the periodic route is \
              --quartic-fc",
    },
    Expected {
        needle: "--hall-spin requires --hall-conductivity",
        tier: Cost::Cheap,
        why: "A selected spin channel requires the periodic Hall observable.",
    },
    Expected {
        needle: "vibronic absorption options require --vibronic-absorption",
        tier: Cost::Cheap,
        why: "A thermal or optical spectrum modifier requires the matching output request.",
    },
    Expected {
        needle: "--vibronic-absorption requires --opt-excited",
        tier: Cost::Cheap,
        why: "An absorption band needs the selected excited-state surface.",
    },
    Expected {
        needle: "--vibronic-absorption needs --opt or a supplied",
        tier: Cost::Cheap,
        why: "A frequency-weighted absorption strength requires an absolute photon energy.",
    },
    Expected {
        needle: "--fc-spectrum needs the excited state whose band it is",
        tier: Cost::Cheap,
        why: "the Duschinsky transform is between two OPTIMIZED geometries, so the vibronic \
              band cannot be built without naming the excited root; refusing costs nothing \
              because no SCF has run",
    },
    Expected {
        needle: "need a TD spectrum to select a root from",
        tier: Cost::Cheap,
        why: "--opt-excited / --fc-spectrum select a root by index into a TD spectrum, and \
              with no --td there is no spectrum. Solving strictly more roots than the one \
              requested is also what makes a crossing visible to the tracker, which is why \
              the message says so",
    },
    Expected {
        needle: "is molecular-only: the anharmonic intensities differentiate",
        tier: Cost::Cheap,
        why: "--anharm-intensities and --fc-spectrum rest on the property surfaces and normal \
              modes of a molecule; the refusal fires before any SCF",
    },
    Expected {
        needle: "a core basis for XANES",
        tier: Cost::Cheap,
        why: "--xanes on any input, always. g-xTB is a VALENCE-ONLY model: it carries no \
              core shells, so the initial state of a core-level transition does not exist \
              in the basis and neither does the edge E0. That is a MODEL LIMITATION, not \
              unimplemented work, so the flag is a typed refusal naming the absent core \
              basis and never a curve under the XANES name. Refused before any driver",
    },
    Expected {
        needle: "configures the EXAFS spectrum but --exafs was not requested",
        tier: Cost::Cheap,
        why: "every EXAFS input flag is refused when the driver is absent: with no --exafs \
              nothing would consume an absorber, an S0^2, a mean free path, a scattering \
              table, a save path or a sigma^2 list. Refusing costs nothing and catches the \
              typo the same way --cubic-fc-save does",
    },
    Expected {
        needle: "--exafs needs the absorbing atom",
        tier: Cost::Cheap,
        why: "the EXAFS spectrum is a property of ONE site, so there is no default \
              absorber; picking atom 1 for the caller would answer a question nobody \
              asked. First of the four required-input guards, all of them ahead of every \
              driver",
    },
    Expected {
        needle: "--exafs needs --exafs-s02",
        tier: Cost::Cheap,
        why: "S0^2 is a many-body intrinsic-loss factor this ground-state model does not \
              compute. Defaulting it to a habitual 0.9 would put an unattributed fitted \
              number in the amplitude of every shell, so it is a REQUIRED INPUT",
    },
    Expected {
        needle: "--exafs needs --exafs-mfp",
        tier: Cost::Cheap,
        why: "the photoelectron mean free path is an INELASTIC loss length, not a \
              ground-state property, so this model does not compute it and never models \
              it. Required, like S0^2",
    },
    Expected {
        needle: "--exafs needs --exafs-scattering FILE",
        tier: Cost::Cheap,
        why: "the scattering amplitudes and phases come from a relativistic atomic \
              calculation g-xTB does not perform, and the table must carry a \
              `# provenance:` line. Shipping a built-in set whose origin is a table \
              somebody found is exactly what this refusal exists to prevent - the same \
              provenance obligation the CPCM-X constants carry",
    },
    Expected {
        needle: "a periodic cell needs a phonon q grid",
        tier: Cost::Cheap,
        why: "a crystal's sigma^2 is a sum over the Brillouin zone, so a PERIODIC cell must say \
              on which q grid (or supply the values). There is no default: the grid is the \
              convergence parameter of the number. Refused BEFORE the scattering file is even \
              opened, because no table would make it right",
    },
    Expected {
        needle: "configures the first hyperpolarizability but --beta was not requested",
        tier: Cost::Cheap,
        why: "--beta-process, --beta-omega and --beta-damping are refused when the driver \
              is absent, the same both-directions rule the --gamma inputs keep: with no \
              --beta nothing would consume a process, a frequency or a lifetime",
    },
    Expected {
        needle: "--beta-process static takes no frequency",
        tier: Cost::Cheap,
        why: "`--beta --beta-omega W` with no process names the STATIC tensor and hands it \
              a frequency. The two halves disagree and it is refused ahead of the SCF, \
              naming the five processes a frequency could belong to",
    },
    Expected {
        needle: "needs --beta-omega W (Eh)",
        tier: Cost::Cheap,
        why: "the converse: a frequency-dependent first-hyperpolarizability process with \
              no frequency. SHG, the electro-optic effect, optical rectification, SFG and \
              DFG are the SAME object as the static beta at different arguments, so the \
              arguments are exactly what must be supplied - there is no default to invent",
    },
    Expected {
        needle: "--bands-save and --bands-points require a path supplied with --bands",
        tier: Cost::Cheap,
        why: "Sampling or saving electronic bands requires an explicit path before the SCF starts.",
    },
    Expected {
        needle: "configures the second hyperpolarizability but --gamma was not requested",
        tier: Cost::Cheap,
        why: "--gamma-process, --gamma-omega and --gamma-damping are refused when the \
              driver is absent, the same both-directions rule the EXAFS inputs keep: with \
              no --gamma nothing would consume a process, a frequency or a lifetime, and \
              refusing costs nothing while catching the typo",
    },
    Expected {
        needle: "--gamma-process static takes no frequency",
        tier: Cost::Cheap,
        why: "`--gamma --gamma-omega W` with no process names the STATIC tensor and hands \
              it a frequency. The two halves disagree, and answering would mean picking \
              which half the caller meant - so it is refused, ahead of the SCF, naming the \
              three processes a frequency could belong to",
    },
    Expected {
        needle: "needs --gamma-omega W (Eh)",
        tier: Cost::Cheap,
        why: "the converse: a frequency-dependent process with no frequency. THG, the \
              optical Kerr effect and dc-Kerr are the SAME object as the static tensor at \
              different arguments, so the arguments are exactly what must be supplied - \
              there is no default frequency to invent",
    },
    Expected {
        needle: "is molecular only: the collinear spin response",
        tier: Cost::Cheap,
        why: "the position-operator field RHS (-F.r) and the collinear spin response are \
              both ill-defined under PBC, so --gamma, --alpha-omega, --magnetizability, \
              --spin-susceptibility, --spin-couplings and --j-couplings are refused on a \
              cell BEFORE the SCF rather than after one. The periodic counterparts exist \
              under their own names (chi+-(q), --dielectric-tensor), which is what the \
              message points at. Reached in the fast tier by --gamma, the first CHEAP \
              member of that list",
    },
    Expected {
        needle: "--cubic-tensor-save configures --cubic-tensor",
        tier: Cost::Cheap,
        why: "a save path with nothing to save is a typo, and refusing costs nothing — the \
              same both-directions rule --cubic-fc/--cubic-fc-save keeps. Checked BEFORE the \
              molecular-only rule so the cheap tier reaches it on either fixture",
    },
    Expected {
        needle: "--quartic-tensor-save configures --quartic-tensor",
        tier: Cost::Cheap,
        why: "the --cubic-tensor-save rule for the fourth-order tensor: a save path with \
              nothing to save is a typo, refused before any SCF",
    },
    Expected {
        needle: "--quartic-tensor produces the full (3N)^4 tensor",
        tier: Cost::Cheap,
        why: "(3N)^4 doubles is written, never printed; the save path is mandatory",
    },
    Expected {
        needle: "--cubic-tensor produces the full (3N)^3 tensor",
        tier: Cost::Cheap,
        why: "(3N)^3 doubles is 8 MB at ten atoms and 8 GB at a hundred, so the tensor is \
              WRITTEN and never printed; --cubic-tensor-save is mandatory rather than \
              optional",
    },
    Expected {
        needle: "is molecular-only: the full Cartesian 3rd/4th-order tensors",
        tier: Cost::Cheap,
        why: "--cubic-tensor / --quartic-cartesian address plain molecular coordinates; the \
              periodic routes are --cubic-fc / --quartic-fc, which live on a BvK torus. \
              Checked BEFORE the --cubic-tensor-save rule so a cell is told the real reason \
              rather than asked for a path it would never use",
    },
    Expected {
        needle: "a uniform external field couples through the position operator",
        tier: Cost::Cheap,
        why: "--efield under PBC, refused by the periodic SCF itself",
    },
    Expected {
        needle: "--bands/--dos require a periodic input",
        tier: Cost::Cheap,
        why: "a band path and a DOS are both Brillouin-zone integrals. Added by this matrix: \
              the molecular case used to reach the band report and be told to `add --kpoints \
              N1 N2 N3`, which --kpoints then refuses for the same missing cell — a dead end, \
              reported only after the SCF had been paid for",
    },
    Expected {
        needle: "--bands/--dos need a k-point sampling",
        tier: Cost::Cheap,
        why: "the PERIODIC half of the same rule: a cell sampled at Gamma alone has one k \
              point, so there is no dispersion to plot and no zone to integrate",
    },
    Expected {
        needle: "DC-g-xTB with an explicit k-point grid",
        tier: Cost::Cheap,
        why: "DC partitions into subsystems that each need their own LOCAL eigenproblem, and \
              the k-point driver has no seam for one — its Bloch blocks are not a real-space \
              subsystem. InvalidInput and not NotImplemented (design §15(h2)) because a WORKING \
              route exists and the refusal names it: the Born-von-Karman supercell at Gamma \
              is the same calculation by the folding identity",
    },
    // -- --dc x the property surface: three refusals for one return ----------
    //
    // `--dc` prints the DC report and RETURNS. Before these entries existed
    // that return was silent in both directions, which is the defect they
    // record the fix for: every driver BELOW it never ran (`gxtb-rs --gamma
    // --dc h2.xyz` exited 0 in 0.036 s having printed no gamma at all), and
    // every driver ABOVE it ran with no DC solver installed, so a full-system
    // number was printed under a DC banner (`--dc --ir` printed an ordinary
    // analytic-Hessian IR table; `--dc --opt` took 105 L-BFGS steps on the
    // ordinary gradient and wrote h2.opt.xyz from them; `--dc --stress` spent
    // 1.09 s against 0.53 s computing a tensor that the return then discarded
    // unprinted).
    Expected {
        needle: "DC-g-xTB never forms the full-system molecular orbitals",
        tier: Cost::Cheap,
        why: "--dc with the orbital / response family: --polarizability, --alpha-omega, \
              --beta, --gamma, --td*, --opt-excited, --fc-spectrum, --magnetizability, \
              --hyperfine, --nmr-shielding, --j-couplings, --spin-*, --magnon, --stab*, \
              --orbitals*, --molden, --response-save, --bands, --dos. Not a wiring gap: DC \
              replaces the one global eigenproblem with per-subsystem ones sharing a \
              chemical potential, and the only spectrum it can report is \
              `dc::scf::DcStep::pooled_orbital_energies` — every subsystem's eigenvalues \
              pooled, which has MORE entries than the molecule has orbitals, includes buffer \
              levels the central weights discard, and has no meaningful aufbau reading. The \
              full-system MO coefficients an occ-virt propagator, a Davidson subspace, an MO \
              table or a Molden dump would need are the cubic step DC exists to remove, so a \
              subsystem-local response would be its own method",
    },
    Expected {
        needle: "re-enters the calculator on displaced, strained or trial geometries",
        tier: Cost::Cheap,
        why: "--dc with the derivative family: --opt, --cell-opt, --hessian, --ir, --raman, \
              --anharm*, --exafs, --elastic*, --eos, --toec, --foec, the cubic/quartic force \
              constants and tensors, --phonons, --gruneisen, --phonon-thermo, the dielectric \
              / Born / Berry / piezo routes. Two reasons in one refusal. Mechanically, those \
              legs re-enter the calculator through `options`, which carries NO DC solver — \
              which is how `--dc --ir` and `--dc --opt` measured above. Physically, \
              installing it on the legs would not be enough: `report_dc` itself states that \
              the DC gradient is the ordinary assembly at the DC density and \
              energy-weighted density, and that the Yang-Lee DC energy is NOT variational, \
              so it carries a residual nothing removes and no gate bounds — a second \
              derivative of which has no accuracy statement to make",
    },
    Expected {
        needle: "--multipole-rank formats the standard energy report's molecular multipole \
                 lines",
        tier: Cost::Cheap,
        why: "--dc --multipole-rank. Its own entry rather than the catch-all below because \
              the RANK cannot say whether it was asked for: the default is a real rank the \
              standard report always uses, so `--multipole-rank 4` (what the matrix passes) \
              and no flag at all parse to the same state. The CLI tracks the request \
              separately for exactly this",
    },
    Expected {
        needle: "--dc cannot be combined with",
        tier: Cost::Cheap,
        why: "--dc with anything the two entries above do not name — a driver's save path, a \
              step, a tolerance, a broadening. The catch-all is what makes the rule COMPLETE \
              rather than as complete as a hand-written list: `--dc` carries the short list \
              of what it honours (parameter and geometry flags, --scf-*/--mixer/--etemp, the \
              solvation flags, its own --dc-* knobs, --stress, and the four flags with \
              better refusals of their own) and refuses everything else by name, so a flag \
              the parser grows later cannot rejoin the silence",
    },
    // -- --static-state x everything: the same shape, one branch earlier -----
    //
    // `--static-state` skips the whole generated-SCF branch, and every
    // cross-flag rule the CLI has lived inside it. Measured before these
    // entries: every pair exited 0 with the identical report of a bare
    // `--static-state` run — including `--static-state --exafs`, which ALONE
    // refuses for a missing absorber, and including flags that are not
    // properties at all (`--charge 1` and `--charge -1` printed the neutral
    // total to every digit under a header that repeated the charge back; the
    // 7 A cell printed `periodic = true` above the ISOLATED energy).
    Expected {
        needle: "--static-state cannot be combined with a PERIODIC input",
        tier: Cost::Cheap,
        why: "`--static-state` on the cell fixture. The non-self-consistent pass evaluates \
              the molecular assembly with no lattice sum and no zone sampling, and it \
              neither refused nor went periodic: it printed `periodic = true` above \
              0.106851859408 Eh, bit-identical to the same two atoms with no Lattice= line. \
              A single, not a pair — every flag runs alone on all four fixtures",
    },
    Expected {
        needle: "the pass is evaluated at the NEUTRAL reference state",
        tier: Cost::Cheap,
        why: "`--static-state` on a state that is not the neutral singlet — the RADICAL \
              fixture reaches it through its own `--uhf 1` base argument, and --charge does \
              on any fixture. `ElectronicState::neutral` carries zero atomic charges and no \
              density, so neither the charge nor the spin state has anything to act on, and \
              the report header went on printing what was ASKED for above an energy that is \
              not of it (`--charge 1` and `--charge -1` both printed the neutral total to \
              every digit; `--uhf 1` on CH3 printed the closed-shell number under \
              `multiplicity = 2`). Keyed on the resulting STATE rather than on the flags, so \
              `--charge 0` on a neutral molecule — which asks for exactly what this path \
              does — still runs",
    },
    Expected {
        needle: "--static-state evaluates ONE non-self-consistent pass at the NEUTRAL \
                 reference state",
        tier: Cost::Cheap,
        why: "--static-state with any property or export flag. There is no converged \
              density, no orbital analysis and no SCF state for one to be a property of, and \
              before this refusal every one of them was dropped in silence rather than \
              computed or refused",
    },
    Expected {
        needle: "configures the self-consistent solve",
        tier: Cost::Cheap,
        why: "--static-state with --scf-*, --mixer, --etemp, --alpb*, --cpcmx*, --kpoints*, \
              --nn, --dc*, --efield, --bfield*. Each configures the solve this flag declines \
              to run — its convergence, its occupations, its solvent, its sampling, its \
              Hamiltonian or its solver — so each had no consumer: `--static-state --alpb \
              water` printed the gas-phase number under a solvent flag, `--static-state \
              --etemp 500` printed no smearing and no Mermin free energy, and `--static-state \
              --efield 0,0,0.05` left `external_field = 0.000000000000`",
    },
    Expected {
        needle: "consumes only what is built BEFORE the SCF",
        tier: Cost::Cheap,
        why: "--static-state with anything the three entries above do not name. The same \
              catch-all rule as --dc's and for the same reason, but with a much shorter \
              honoured list, because almost nothing survives this path: --params and \
              --set-param feed the parameter store, --scale-term feeds CalculationOptions \
              (measured: --scale-term repulsion=0.5 halves the total, which on this path IS \
              the whole energy), and --bohr/--angstrom reinterpret the coordinates. \
              Everything else consumes something only the generated-SCF branch builds",
    },
    // -- companions: a configuration flag without the driver it configures ----
    Expected {
        needle: "configure --crystal-ir N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "an eps_infinity, a damping, a save path, a grid or a Born source with no \
              crystal-IR run to configure is a typo, and refusing costs nothing",
    },
    Expected {
        needle: "--crystal-ir needs --crystal-ir-epsilon X",
        tier: Cost::Heavy,
        why: "eps_infinity is an INPUT here (--dielectric-tensor computes one) and a default \
              would be a number nobody chose, so the run is refused before any SCF",
    },
    Expected {
        needle: "--crystal-ir needs --crystal-ir-damping X",
        tier: Cost::Heavy,
        why: "gamma stands for anharmonic decay, isotope and defect scattering and \
              instrumental width, none of which a harmonic spectrum knows about. It is an \
              INPUT, it is never modelled, and there is no default that would let a width be \
              quoted without one",
    },
    Expected {
        needle: "configure --elph N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "a smearing, a mu*, a q mesh or a save path with no electron-phonon run to configure is a typo, and refusing costs nothing",
    },
    Expected {
        needle: "the electron-phonon route needs a SMEARED (metallic) ground state",
        tier: Cost::Heavy,
        why: "the two-hydrogen cell fixture is an INSULATOR at the default integer filling, \
              and the Eliashberg double delta delta(eps_n - E_F) delta(eps_m - E_F) has \
              nothing to sit on there. A lambda computed anyway would describe the smearing \
              Gaussian rather than the crystal, so the route refuses and names the electronic \
              temperature that would make the fixture a metal. This is a property of the \
              fixture, not of the flag",
    },
    Expected {
        needle: "--elph needs --elph-smearing X",
        tier: Cost::Heavy,
        why: "sigma_F is the ELECTRONIC width of the Fermi-surface double delta, which is \
              where an Eliashberg calculation is usually wrong. It is an INPUT and the run is \
              refused before any SCF rather than given a default nobody chose",
    },
    Expected {
        needle: "--elph needs --elph-phonon-smearing X",
        tier: Cost::Heavy,
        why: "sigma_ph lives on the PHONON scale, orders of magnitude below the electronic one. Reusing --elph-smearing for it would convolve the spectrum with a Gaussian far wider than itself and return an omega_log that describes the Gaussian, so the two are separate INPUTS and neither is defaulted",
    },
    Expected {
        needle: "--elph needs --elph-mu-star X",
        tier: Cost::Heavy,
        why: "mu* is an input of the Allen-Dynes FIT FORMULA -- a fit to numerical solutions \
              of the isotropic Eliashberg equations, not a solution of them -- and a T_c must \
              never be quotable without the mu* that produced it",
    },
    Expected {
        needle: "configure --electrostriction N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "a step, a column set, a route or a rotation probe with no electrostriction run to configure is a typo, and refusing costs nothing",
    },
    Expected {
        needle: "configure --piezo-higher N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "the same, for the higher-order piezoelectric family",
    },
    Expected {
        needle: "the ANALYTIC (eps, F, F) assembly of the electrostriction tensor",
        tier: Cost::Cheap,
        why: "the analytic route is a TYPED refusal that names both halves of the obstruction: the analytic field slot is molecular-only because under PBC the uniform field is a d/dk perturbation, while the strain slot requires a cell. It refuses BEFORE any SCF, which is why it is a cheap-tier expectation",
    },
    Expected {
        needle: "the ANALYTIC (F, eps, eps) assembly of d e / d eps",
        tier: Cost::Cheap,
        why: "blocked twice over -- by the periodic field leg and by the second strain slot, which needs the second-order strain response U^(eps eps) that the fourth-order route already names as absent. Refused before any SCF",
    },
    Expected {
        needle: "configure --qha N1 N2 N3; add it",
        tier: Cost::Cheap,
        why: "a volume grid, a temperature list or an equation-of-state form with no \
              quasi-harmonic run to configure is a typo, and refusing costs nothing",
    },
    Expected {
        needle: "--elastic-response-iterations requires --elastic, --elastic-moduli or --christoffel",
        tier: Cost::Cheap,
        why: "an elastic response setting needs a property that solves the strain response",
    },
    Expected {
        needle: "configure --christoffel; add it",
        tier: Cost::Cheap,
        why: "a grid, a direction, a route or a strain with no Christoffel run to configure is \
              a typo, and refusing costs nothing",
    },
    Expected {
        needle: "--toec-step/--toec-save configure --toec/--foec",
        tier: Cost::Cheap,
        why: "a step or a save path with nothing to step or save is a typo, and refusing costs nothing",
    },
    Expected {
        needle: "--toec-save writes the third-order tensor",
        tier: Cost::Heavy,
        why: "reachable only WITH --foec (which has its own --foec-save), because --toec-save \
              alone is caught by the entry above; refusing before the 73-SCF run, not after it",
    },
    Expected {
        needle: "--toec-route selects the third-order route",
        tier: Cost::Heavy,
        why: "reachable only WITH --foec: --toec-route alone is caught by the companion entry \
              above, and with --foec but no --toec the route flag configures nothing",
    },
    Expected {
        needle: "--foec-route selects the fourth-order route",
        tier: Cost::Heavy,
        why: "same, for the fourth order: reachable only WITH --toec, because --foec-route \
              alone is caught by the companion entry above",
    },
    Expected {
        needle: "a RELAXED-ION third- or fourth-order elastic tensor",
        tier: Cost::Heavy,
        why: "both higher-order routes are clamped-ion, and a caller who passed \
              --elastic-relax-ions with --toec/--foec and nothing that owns the flag would \
              otherwise silently receive the clamped-ion tensor. With --elastic present the \
              flag has an owner and the combined run is allowed",
    },
    Expected {
        needle: "--toec-step is the strain amplitude of the stress-differences route",
        tier: Cost::Cheap,
        why: "the analytic route differentiates nothing, so a step it would ignore is refused \
              rather than silently dropped — the --cubic-fc-step rule. Reached by a PROBE: the \
              pair sweep never spells --toec-route analytic, because that route would run 216 \
              order-3 frozen-functional passes (design §12 (the heavy-gate backlog))",
    },
    Expected {
        needle: "--foec-save writes the fourth-order tensor",
        tier: Cost::Cheap,
        why: "same, for the 244-SCF run",
    },
    Expected {
        needle: "--cubic-fc-save/--cubic-fc-step/--cubic-fc-route configure --cubic-fc",
        tier: Cost::Cheap,
        why: "same",
    },
    Expected {
        needle: "--cubic-fc produces a large tensor",
        tier: Cost::Heavy,
        why: "the save path is MANDATORY: the tensor is too large to print, and the check \
              only fires once --cubic-fc is actually asked for",
    },
    Expected {
        needle: "--quartic-fc-step is the displacement of --quartic-fc-route hessian-differences",
        tier: Cost::Heavy,
        why: "the default analytic 2n+2 route differentiates nothing, so a step it would \
              ignore is refused before any work; fires only once --quartic-fc is asked for",
    },
    Expected {
        needle: "--phonons-band needs --phonons",
        tier: Cost::Cheap,
        why: "the band path interpolates between the force constants of a commensurate grid, which --phonons computes",
    },
    Expected {
        needle: "--nac/--nac-epsilon configure the --phonons-band interpolation",
        tier: Cost::Cheap,
        why: "the polar-Gamma handling only exists on the interpolated path",
    },
    Expected {
        needle: "--phonons-band-points/--phonons-band-save configure the",
        tier: Cost::Cheap,
        why: "same",
    },
    Expected {
        needle: "--td-state requires --td N",
        tier: Cost::Cheap,
        why: "there is no state K without a state list",
    },
    Expected {
        needle: "configures MRSF; add --mrsf N",
        tier: Cost::Cheap,
        why: "--mrsf-state / --mrsf-hessian / --mrsf-kernel / --mrsf-coupling without the \
              driver: nothing would consume them; refused BEFORE any SCF",
    },
    Expected {
        needle: "MRSF on a smeared ROKS reference",
        tier: Cost::Cheap,
        why: "--mrsf with --etemp: the channels need the integer C | O | V partition of the \
              ROKS triplet (theory §31.2a)",
    },
    Expected {
        needle: "MRSF in a finite magnetic field",
        tier: Cost::Cheap,
        why: "--mrsf with --bfield: the London orbitals of a finite field are complex, and the spin-flip response is real",
    },
    Expected {
        needle: "MRSF starts from a ROKS TRIPLET",
        tier: Cost::Cheap,
        why: "--mrsf on an odd electron count (the CH3 radical): a doublet has no triplet \
              reference (a singlet input is mapped onto the triplet of its electron count)",
    },
    Expected {
        needle: "a ROKS reference in a finite magnetic field",
        tier: Cost::Cheap,
        why: "--roks with --bfield: the London orbitals of a finite field are complex, and the restricted open-shell orbitals are real",
    },
    Expected {
        needle: "ROKS: the reference state is not unrestricted",
        tier: Cost::Cheap,
        why: "--roks on a restricted closed-shell state: the reference starts from the UHF \
              of the same system (a closed shell takes --unrestricted, whose n_O = 0 limit is \
              the RHF)",
    },
    Expected {
        needle: "--stab-max-descents configures --stab-follow",
        tier: Cost::Cheap,
        why: "the descent cap without the descent: nothing would consume it; refused BEFORE any SCF",
    },
    Expected {
        needle: "--roks-hessian configures ROKS; add --roks",
        tier: Cost::Cheap,
        why: "--roks-hessian without the driver: nothing would consume it; refused BEFORE \
              any SCF",
    },
    Expected {
        needle: "--roks-stress configures ROKS; add --roks",
        tier: Cost::Cheap,
        why: "--roks-stress without the driver: nothing would consume it; refused BEFORE any SCF",
    },
    Expected {
        needle: "--roks on a k mesh cannot combine with",
        tier: Cost::Cheap,
        why: "the momentum-mesh ROKS route produces its own report, and another option would refer to a state it does not have",
    },
    Expected {
        needle: "--roks-stress needs a periodic cell",
        tier: Cost::Cheap,
        why: "a molecule has no strain derivative per volume",
    },
    Expected {
        needle: "--gks-stress needs a periodic cell",
        tier: Cost::Cheap,
        why: "a molecule has no strain derivative per volume",
    },
    Expected {
        needle: "--gks-follow-instabilities requires a GKS calculation",
        tier: Cost::Cheap,
        why: "the stability analysis belongs to the spinor reference",
    },
    Expected {
        needle: "--gks-spin requires a GKS calculation",
        tier: Cost::Cheap,
        why: "the local initial spin directions require a spinor calculation",
    },
    Expected {
        needle: "--gks-spin-weights requires --gks",
        tier: Cost::Cheap,
        why: "the total-spin projection needs a converged spinor stationary state",
    },
    Expected {
        needle: "--gks-soc requires a GKS calculation",
        tier: Cost::Cheap,
        why: "the on-site spin–orbit Hamiltonian must be attached to a spinor GKS calculation",
    },
    Expected {
        needle: "requires one initial spin rotation per atom",
        tier: Cost::Cheap,
        why: "one initial rotation cannot specify the fixture's complete atom-indexed spin texture",
    },
    Expected {
        needle: "requires one initial spin rotation per primitive atom",
        tier: Cost::Cheap,
        why: "periodic GKS repeats the initial spin texture only after each primitive site is specified",
    },
    Expected {
        needle: "--gks-orbital-mu requires --gks-orbital-magnetization",
        tier: Cost::Cheap,
        why: "the chemical potential is an input to the orbital moment operator",
    },
    Expected {
        needle: "--gks-orbital-magnetization needs a periodic cell",
        tier: Cost::Cheap,
        why: "the orbital moment is an integral over the periodic spinor Bloch states",
    },
    Expected {
        needle: "--gks-orbital-magnetization is a separate periodic result from geometry derivatives or spin weights",
        tier: Cost::Cheap,
        why: "the orbital moment request yields its own periodic report",
    },
    Expected {
        needle: "spinor orbital magnetization needs zero electronic temperature",
        tier: Cost::Cheap,
        why: "the implemented orbital moment uses isolated occupied spinor bands",
    },
    Expected {
        needle: "that option does not consume the periodic spinor state",
        tier: Cost::Cheap,
        why: "a second driver must use the same converged periodic spinor state for the requested combination",
    },
    Expected {
        needle: "requires cold basis charges and zero orbital magnetic field",
        tier: Cost::Cheap,
        why: "the spinor Cartesian response has no magnetic operator or iterated basis-charge derivatives",
    },
    Expected {
        needle: "molecular noncollinear spinor g-xTB does not use an NN model",
        tier: Cost::Cheap,
        why: "the GKS report has no geometry-adaptive predictor or its derivative chain",
    },
    Expected {
        needle: "--td-hessian requires --td N",
        tier: Cost::Heavy,
        why: "there is no state K without a state list (same rule as --td-state). HEAVY, not \
              cheap: `--td-hessian` is a heavy DRIVER, so the only run that reaches this \
              message is the heavy tier's single-flag one — the cheap tier never emits the \
              flag at all, and the probes below always pair it with --td N",
    },
    Expected {
        needle: "--td-full/--td-triplet require --td N",
        tier: Cost::Cheap,
        why: "--td-full, --td-triplet and --td-triplets CONFIGURE the TD solve (Casida instead \
              of TDA, triplets instead of singlets) and none of them starts one. Without \
              --td N there is no root count, and silently doing nothing would hide a command \
              line that asked for a spectrum and got none — an invented default number of \
              states would be worse. 235 invocations of the default tier reach it: each cheap \
              flag paired with either of the two, plus the two alone on every fixture. ONE \
              entry, deliberately: `classify` takes the FIRST matching needle, so a second \
              copy of this row can never be hit and fails the staleness assert (it did, \
             )",
    },
    Expected {
        needle: "--td-ecd requires --td N",
        tier: Cost::Cheap,
        why: "a rotatory strength is a property OF an excited state; without --td there is \
              nothing to report it for",
    },
    Expected {
        needle: "a crystal does not have; use the London ECD",
        tier: Cost::Cheap,
        why: "the two-gauge moment layer contracts r and (r - O) x p about one origin, which a \
              crystal does not have; --td-ecd-giao serves a periodic insulator",
    },
    Expected {
        needle: "London-orbital ECD of a crystal uses the pair-midpoint phase",
        tier: Cost::Cheap,
        why: "the full-operator phase multiplies the integrals by a phase in the electron \
              position, which a lattice-periodic density cannot carry; --td-ecd-giao and \
              --td-ecd-giao-tda serve a periodic insulator",
    },
    Expected {
        needle: "London-orbital ECD needs global molecular orbitals at zero magnetic field",
        tier: Cost::Cheap,
        why: "the rotatory strength is the first derivative at zero field, so --bfield with a \
              London ECD report asks for two different references",
    },
    // -- contradictions: two flags that mean different things -----------------
    Expected {
        needle: "--alpb and --alpb-params are alternatives",
        tier: Cost::Cheap,
        why: "name a shipped solvent OR supply your own file, not both",
    },
    Expected {
        needle: "--cpcmx and --alpb select different solvation models",
        tier: Cost::Cheap,
        why: "two implicit-solvation models cannot both be on",
    },
    Expected {
        needle: "--nac-epsilon has no effect with --nac replace:FILE",
        tier: Cost::Cheap,
        why: "the file carries its own epsilon; silently ignoring the flag would be worse than refusing",
    },
    Expected {
        needle: "--cpcmx-mode requires --cpcmx",
        tier: Cost::Cheap,
        why: "a mode without the model it configures is a configuration mistake, refused by \
              name before any SCF (the same rule as --bands-save without --bands, made a \
              refusal rather than a silent no-op)",
    },
    Expected {
        needle: "CPCM-X restoration needs a named solvent",
        tier: Cost::Cheap,
        why: "the eps: form carries a dielectric constant and nothing else: there is no solvent \
              sigma-surface to restore towards, so scf/post-scf are refused and only the \
              electrostatic core is available",
    },
    // -- capability gaps, named rather than approximated ----------------------
    Expected {
        needle: "--nn cannot be combined with",
        tier: Cost::Cheap,
        why: "the NN force chain is not threaded through the Hessian/IR/Raman/molden/DC/anharm pipelines; each refusal names its own reason",
    },
    // -- the run itself walking out of the model's validity -------------------
    Expected {
        needle: "softmin exchange images: the cell is too small",
        tier: Cost::Heavy,
        why: "NOT a flag incompatibility but a trajectory one: --cell-opt on a fixture this \
              small contracts the lattice past the smooth minimum-image convention, and the \
              cell relaxation refuses rather than returning an energy the model cannot \
              represent. Pinned here because a REFUSAL is the correct behaviour and a \
              silent number would not be",
    },
];

// ---------------------------------------------------------------------------
// Known failures owned by other files
// ---------------------------------------------------------------------------

/// A combination that is LEGITIMATE and nonetheless fails.
///
/// Separate from [`EXPECTED`] on purpose, and the separation is the point: an
/// [`Expected`] entry says "this cannot work, here is why"; a [`KnownBug`]
/// entry says "this should work and does not, here is where the defect lives".
/// Collapsing the two would let a real regression hide behind the word
/// "documented".
///
/// Every entry must still be triggered by some run, so FIXING one fails this
/// test — which is the correct outcome: the entry then has to be deleted, and
/// the combination rejoins the ordinary contract.
struct KnownBug {
    /// A distinctive substring of the failure.
    needle: &'static str,
    /// The shortest command that reproduces it.
    reproducer: &'static str,
    /// Which tier reaches it. Same role as [`Expected::tier`] and the same
    /// reason: the "no longer reproduces" check can only run in the tier that
    /// actually runs the combination, or a heavy-tier entry would be reported
    /// as fixed by every default-tier run.
    tier: Cost,
    /// Where the defect lives, and why this file does not fix it.
    owner: &'static str,
    /// What is actually wrong, as far as the matrix can tell from outside.
    diagnosis: &'static str,
}

/// One entry, in the heavy tier.
///
/// It held a second: `gxtb-rs --uhf 1 --alpb water ch3.xyz`
/// died inside `orbital_report`, because an open-shell run in a high-dielectric
/// ALPB solvent converged to a state whose density a refill of its own
/// eigenvectors did not reproduce to 1e-6 — and the refusal took the whole run
/// down, including the plain energy report the user had not asked orbitals for.
/// That is the same defect class as the `--scf-density-tol 1e-3` one
/// ([`a_loose_scf_density_tolerance_still_prints_the_energy`]): an EXPORT-only
/// consistency check standing on the ENERGY path. `src/cli.rs` now calls
/// `orbital_report_for_run`, which judges the occupation column against the
/// run's OWN SCF density tolerance and downgrades a mismatch to a `WARNING
/// [orbitals]` line, leaving the refusal to the exporters that actually write
/// the numbers out. Both invocations exit 0 today, so the entry was deleted and
/// the combinations rejoined the ordinary contract — which is exactly what the
/// "recorded known bugs that no longer reproduce" assertion in [`verdict`]
/// exists to force.
const KNOWN_BUGS: &[KnownBug] = &[KnownBug {
    needle: "relaxed-ion elastic constants: position relaxation",
    reproducer: "gxtb-rs --elastic --elastic-relax-ions h2box.xyz",
    tier: Cost::Heavy,
    owner: "src/elastic/mod.rs::relax_positions — owned elsewhere, so this matrix records \
            it rather than papering over it",
    diagnosis: "The relaxed-ion branch relaxes positions to a HARD-CODED gradient rms of \
                1e-6 Eh/bohr within a HARD-CODED 100 L-BFGS iterations, and the CLI exposes \
                no way to move either. On a molecular crystal that is out of reach: the 7 A \
                cell holding one H2 has a dispersion-only intermolecular surface whose own \
                gradients live at ~1e-6 Eh/bohr, so the tolerance sits inside the flat \
                directions rather than above them. Measured from outside: the He crystal \
                (one atom, no soft coordinate) passes; the H2 cell fails at the REFERENCE \
                cell; `--scf-density-tol 1e-10 --scf-energy-tol 1e-12` does NOT rescue it, \
                so the message's first suggestion (`tighten the SCF`) is the wrong \
                diagnosis; and plain `--opt` on the same cell needs 105 iterations to reach \
                a max gradient of only 1.7e-5. Starting from that optimized geometry the \
                reference cell passes and a STRAIN PROBE fails instead, which is the same \
                wall one strain further along. Refusing is right — a half-relaxed probe \
                would give a plausible wrong C — but a supported combination that cannot \
                complete on an ordinary input, and whose own advice does not work, is a \
                defect and not a limit.",
}];

// ---------------------------------------------------------------------------
// Probes: the combinations a PAIR matrix cannot reach
// ---------------------------------------------------------------------------

/// An explicit invocation, for an incompatibility that needs three flags or a
/// particular fixture and so cannot appear in the pair sweep.
///
/// These are not a second matrix. Each one exists to keep a specific
/// [`EXPECTED`] entry reachable — without them the entry would go stale, and a
/// stale entry means the CLI stopped refusing something and nobody noticed.
struct Probe {
    /// The [`EXPECTED`] needle this probe exists to trigger.
    targets: &'static str,
    fixture: Fixture,
    /// Arguments before the input file.
    args: &'static [&'static str],
    /// Why the pair sweep cannot reach it.
    why: &'static str,
}

const PROBES: &[Probe] = &[
    Probe {
        targets: "with the time-odd exchange kernel is not implemented yet",
        fixture: Fixture::H2,
        args: &["--time-odd-exchange", "--alpha-omega", "0.05", "--alpha-damping", "0.01"],
        why: "The damped time-odd request needs three flags, so the pair sweep never builds it.",
    },
    Probe {
        targets: "augmented orbital calculations require a collinear ground-state SCF reference",
        fixture: Fixture::H2,
        args: &["--ionic-virtuals", "--roks"],
        why: "This reference-selection conflict is detected before the attachment calculation.",
    },
    Probe {
        targets: "use zero electronic temperature and a global molecular SCF determinant",
        fixture: Fixture::H2,
        args: &["--ionic-virtuals", "--etemp", "300"],
        why: "An explicitly smeared ionic determinant needs its own Pauli-projection contract.",
    },
    Probe {
        targets: "Floquet controls require --floquet OMEGA,FIELD",
        fixture: Fixture::H2,
        args: &["--floquet-ramp-steps", "4"],
        why: "A continuation ramp alone has no field to follow.",
    },
    Probe {
        targets: "Floquet: a molecular restricted singlet with zero electronic temperature is required",
        fixture: Fixture::H2,
        args: &["--floquet", "0.12,0.001", "--etemp", "300"],
        why: "Finite-temperature filling differs from the supported occupied determinant.",
    },
    Probe {
        targets: "Floquet: polarization must be a finite nonzero vector",
        fixture: Fixture::H2,
        args: &["--floquet", "0.12,0.001", "--floquet-polarization", "0,0,0"],
        why: "A zero polarization cannot be normalized into an incident field direction.",
    },
    Probe {
        targets: "Floquet: use finite drive parameters, positive omega, cutoff and ramp_steps",
        fixture: Fixture::H2,
        args: &[
            "--floquet",
            "0.12,0.001",
            "--floquet-cutoff",
            "2",
            "--floquet-harmonics",
            "5",
        ],
        why: "With M=2 the dipole contains frequencies through 4 times the incident frequency.",
    },
    Probe {
        targets: "--roks-stress needs a periodic cell",
        fixture: Fixture::Radical,
        args: &["--roks", "--roks-stress"],
        why: "a Periodic-domain flag is paired on the cell, so only a probe asks for the stress \
              of a molecule together with its driver",
    },
    Probe {
        targets: "--roks on a k mesh cannot combine with",
        fixture: Fixture::Cell,
        args: &[
            "--roks",
            "--unrestricted",
            "--kpoints",
            "2",
            "1",
            "1",
            "--molden",
            "out.molden",
        ],
        why: "the momentum-mesh route needs the driver, an open-shell reference and the mesh \
              before another option can conflict with it",
    },
    Probe {
        targets: "the finite-q dielectric function needs periodic input",
        fixture: Fixture::Water,
        args: &[
            "--dielectric-q",
            "2",
            "1",
            "1",
            "--dielectric-q-point",
            "0.5,0,0",
        ],
        why: "a Periodic-domain flag meets a molecular fixture only in the singles, where \
              --dielectric-q alone is caught by the missing-point refusal before any cell is \
              consulted; the pair with its point is the only way to reach the periodic-input \
              refusal on a molecule",
    },
    Probe {
        targets: "--berry-dipole-mu and --berry-dipole-doping both fix the carrier count",
        fixture: Fixture::Cell,
        args: &[
            "--berry-dipole",
            "2",
            "2",
            "1",
            "--berry-dipole-temperature",
            "2000",
            "--berry-dipole-mu",
            "-0.3",
            "--berry-dipole-doping",
            "-0.5",
        ],
        why: "three-way: the pair sweep reaches the two modifiers only WITHOUT the driver, where \
              the configures-nothing refusal fires first; the exclusivity of the two fillings \
              is only reachable with all three, and it fires in the cross-flag block before \
              any SCF",
    },
    Probe {
        targets: "the ANALYTIC (eps, F, F) assembly of the electrostriction tensor",
        fixture: Fixture::Cell,
        args: &[
            "--electrostriction",
            "1",
            "1",
            "1",
            "--electrostriction-route",
            "analytic",
        ],
        why: "the FLAGS value of --electrostriction-route is strain-differences, so the pair \
              sweep never spells `analytic`; this probe does, and pins the typed refusal that \
              names both halves of the obstruction",
    },
    Probe {
        targets: "the ANALYTIC (F, eps, eps) assembly of d e / d eps",
        fixture: Fixture::Cell,
        args: &[
            "--piezo-higher",
            "1",
            "1",
            "1",
            "--piezo-higher-route",
            "analytic",
        ],
        why: "the same for --piezo-higher-route: the pair sweep runs strain-differences, and \
              the analytic refusal is reachable only by asking for it",
    },
    Probe {
        targets: "--toec-step is the strain amplitude of the stress-differences route",
        fixture: Fixture::Cell,
        args: &["--toec", "--toec-route", "analytic", "--toec-step", "4e-3"],
        why: "three-way, and the pair sweep must NOT spell --toec-route analytic anywhere: \
              that route assembles 216 order-3 six-variable frozen-functional passes \
              (~5.6e2 s of CPU each on a two-atom cell, design §12 (the heavy-gate backlog)), so the only way to \
              reach the step/route conflict is a probe whose refusal fires in the cross-flag \
              block BEFORE the tensor is started",
    },
    Probe {
        targets: "--td-hessian requires --td N",
        fixture: Fixture::Water,
        args: &["--td-hessian", "1"],
        why: "--td-hessian is classified Heavy, and the default tier runs a Heavy flag only \
              in a pair with a declared heavy partner, so the guard that fires BEFORE the \
              state list is consulted is reachable only from a probe",
    },
    Probe {
        targets: "periodic NMR shielding is the converse NMR",
        fixture: Fixture::Cell,
        args: &["--nmr-shielding"],
        why: "--nmr-shielding is Domain::Molecular, so the pair sweep never gives it the \
              periodic fixture whose converse NMR under PBC refusal this entry documents",
    },
    Probe {
        targets: "--td-spectrum uses the length-gauge oscillator strength",
        fixture: Fixture::Cell,
        args: &["--td", "2", "--td-spectrum", "td.dat"],
        why: "same shape: the length-gauge guard is inside the --td branch",
    },
    Probe {
        targets: "a crystal does not have; use the London ECD",
        fixture: Fixture::Cell,
        args: &["--td", "2", "--td-ecd"],
        why: "same shape again: --td-ecd alone is caught by `--td-ecd requires --td N` before \
              the cell is consulted, so only the pair reaches the refusal of an origin",
    },
    Probe {
        targets: "--nac-epsilon has no effect with --nac replace:FILE",
        fixture: Fixture::Cell,
        args: &[
            "--phonons",
            "1",
            "1",
            "1",
            "--phonons-band",
            "0,0,0:0.5,0,0",
            "--nac",
            "replace:born.txt",
            "--nac-epsilon",
            "2.0",
        ],
        why: "four-way, and it must reach the LAST of the four band-path guards; cheap \
              despite naming --phonons because every one of those guards fires before any \
              SCF is paid for — which is the property being pinned. The named file is never \
              read: if this ever starts failing with an I/O error instead, the guard moved \
              behind the file load and the refusal stopped being free",
    },
    Probe {
        targets: "the first-principles (d/dk-DFPT) Born effective charges needs periodic input",
        fixture: Fixture::H2,
        args: &[
            "--born-charges",
            "1",
            "1",
            "1",
            "--born-charges-source",
            "dfpt",
        ],
        why: "three-way, and the pair sweep structurally cannot reach it: --born-charges \
              alone on a molecule takes its DEFAULT source (model) and raises the model \
              route's refusal instead, while the --born-charges + --born-charges-source \
              PAIR runs on the periodic fixture because one of them is Domain::Periodic. \
              Only a molecular fixture with BOTH flags reaches the dfpt driver's own \
              refusal — which is the one a user asking for first-principles Z* would meet",
    },
    Probe {
        targets: "no lattice direction of the",
        fixture: Fixture::Cell,
        args: &["--berry-polarization", "1", "1", "1"],
        why: "the flag's own FLAGS value is 3 1 1, because a Wilson loop needs three \
              divisions along a direction to exist and the sweep must exercise the \
              COMPUTATION. That leaves the refusal for a mesh too coarse for any string \
              unreachable from the sweep, and it is the one refusal a user of this flag is \
              most likely to meet — the default replication everywhere is [1,1,1]",
    },
    Probe {
        targets: "anharmonic analysis is molecular-only",
        fixture: Fixture::Cell,
        args: &["--anharm"],
        why: "an earlier change moved --anharm itself to the heavy tier (the analytic 2n+1/2n+2 \
              force field is expensive on closed shells), which left this Cheap needle \
              unreachable from the sweep. The refusal fires before any SCF is paid for, \
              so pinning it here costs nothing and keeps the fast tier honest",
    },
    Probe {
        targets: "--cubic-along is molecular-only",
        fixture: Fixture::Cell,
        args: &["--cubic-along", "1,1,1"],
        why: "Heavy flag, same structural gap as --anharm above: the Cheap needle is \
              unreachable from the sweep without a probe, and the refusal is pre-SCF",
    },
    Probe {
        targets: "--quartic-along is molecular-only",
        fixture: Fixture::Cell,
        args: &["--quartic-along", "1,1,1,1"],
        why: "same as --cubic-along above",
    },
    Probe {
        targets: "--cubic-block is molecular-only",
        fixture: Fixture::Cell,
        args: &["--cubic-block", "1"],
        why: "same as --cubic-along above",
    },
    Probe {
        targets: "--quartic-block is molecular-only",
        fixture: Fixture::Cell,
        args: &["--quartic-block", "1"],
        why: "same as --cubic-along above",
    },
    Probe {
        targets: "is molecular-only: the full Cartesian 3rd/4th-order tensors",
        fixture: Fixture::Cell,
        args: &["--cubic-tensor"],
        why: "same structural gap again: --cubic-tensor is a Heavy DRIVER, so its singles \
              never run in the fast tier, and this refusal fires before any SCF. It is \
              checked BEFORE the mandatory-save rule, which is what makes it reachable at \
              all on a cell",
    },
    Probe {
        targets: "--cubic-tensor produces the full (3N)^3 tensor",
        fixture: Fixture::H2,
        args: &["--cubic-tensor"],
        why: "the other half of the same pair of guards, on the MOLECULAR fixture where \
              the molecular-only rule does not fire: (3N)^3 doubles is written, never \
              printed, so the save path is mandatory and saying so costs no SCF",
    },
    Probe {
        targets: "--quartic-tensor produces the full (3N)^4 tensor",
        fixture: Fixture::H2,
        args: &["--quartic-tensor"],
        why: "the fourth-order twin (0.4.1): --quartic-tensor is a Heavy DRIVER whose singles \
              never run in the fast tier, and the mandatory-save refusal fires before any SCF",
    },
    Probe {
        targets: "--hall-spin requires --hall-conductivity",
        fixture: Fixture::H2,
        args: &["--hall-spin", "alpha"],
        why: "A Hall spin channel has no independent observable.",
    },
    Probe {
        targets: "vibronic absorption options require --vibronic-absorption",
        fixture: Fixture::H2,
        args: &["--herzberg-teller"],
        why: "The electronic derivative has no optical band to modify.",
    },
    Probe {
        targets: "--vibronic-absorption requires --opt-excited",
        fixture: Fixture::H2,
        args: &["--vibronic-absorption", "band.txt"],
        why: "The excited-state geometry and Hessian need a followed electronic root.",
    },
    Probe {
        targets: "--vibronic-absorption needs --opt or a supplied",
        fixture: Fixture::H2,
        args: &[
            "--td",
            "2",
            "--opt-excited",
            "1",
            "--vibronic-absorption",
            "band.txt",
        ],
        why: "Without a supplied absolute origin the ground minimum energy must be calculated.",
    },
    Probe {
        targets: "--fc-spectrum needs the excited state whose band it is",
        fixture: Fixture::H2,
        args: &["--fc-spectrum", "fc.txt"],
        why: "--fc-spectrum is a Heavy DRIVER, so its singles never run in the fast tier; \
              the guard fires before any SCF and is the first thing a user of the flag \
              meets",
    },
    Probe {
        targets: "need a TD spectrum to select a root from",
        fixture: Fixture::H2,
        args: &["--opt-excited", "1"],
        why: "same structural gap: --opt-excited is Heavy, and this guard is what a user \
              who forgot --td meets. Pre-SCF, so pinning it here is free",
    },
    Probe {
        targets: "--exafs needs --exafs-mfp",
        fixture: Fixture::H2,
        args: &["--exafs", "--exafs-absorber", "1", "--exafs-s02", "0.9"],
        why: "the third of four required-input guards needs THREE flags together, and the \
              sweep only forms pairs. Pre-driver, so pinning it here is free",
    },
    Probe {
        targets: "--exafs needs --exafs-scattering FILE",
        fixture: Fixture::H2,
        args: &[
            "--exafs",
            "--exafs-absorber",
            "1",
            "--exafs-s02",
            "0.9",
            "--exafs-mfp",
            "8.0",
        ],
        why: "the fourth required-input guard needs FOUR flags together. It is the one \
              that carries the provenance obligation, so leaving it unreachable would let \
              the obligation quietly lapse",
    },
    Probe {
        targets: "a periodic cell needs a phonon q grid",
        fixture: Fixture::Cell,
        args: &[
            "--exafs",
            "--exafs-absorber",
            "1",
            "--exafs-s02",
            "0.9",
            "--exafs-mfp",
            "8.0",
            "--exafs-scattering",
            "scattering.dat",
        ],
        why: "five flags and the periodic fixture. The scattering file does NOT exist in \
              the assets, and that is the point: the missing q grid is checked \
              BEFORE the table is opened, so reaching this needle also proves the ordering",
    },
    Probe {
        targets: "is molecular-only: the anharmonic intensities differentiate",
        fixture: Fixture::Cell,
        args: &["--anharm-intensities"],
        why: "the molecular contract of the vibronic / anharmonic-intensity family, on the \
              periodic fixture. Heavy flag, pre-SCF refusal, unreachable from the fast \
              sweep without a probe",
    },
];

// ---------------------------------------------------------------------------
// Running one invocation
// ---------------------------------------------------------------------------

/// What one invocation is asked to do.
#[derive(Clone)]
struct Invocation {
    /// Human-readable label for the failure message: `"--ir + --raman"`.
    label: String,
    fixture: Fixture,
    args: Vec<String>,
}

/// What it did.
enum Outcome {
    /// Exit 0 with a parseable, finite result.
    Ok,
    /// Non-zero exit with a documented `error: …` line; the index is into
    /// [`EXPECTED`].
    Refused(usize),
    /// A failure this matrix has already recorded and does not own; the index
    /// is into [`KNOWN_BUGS`].
    Known(usize),
    /// Everything else. The string is the whole diagnosis.
    Bad(String),
}

struct Completed {
    invocation: Invocation,
    outcome: Outcome,
    /// Exit code, or `None` for a timeout.
    code: Option<i32>,
    stdout_len: usize,
    first_stderr_line: String,
    elapsed: Duration,
}

/// Resolve a table placeholder into the token the CLI actually receives.
fn resolve_value(value: &str, fixture: Fixture, assets: &Path) -> String {
    match value {
        PARAMS_DIR => PARAMS.to_string(),
        ALPB_FILE => ALPB_TSV.to_string(),
        NN_CKPT => assets.join("untrained.gxnn").display().to_string(),
        SOC_ZETA => assets.join("soc_zeta.tsv").display().to_string(),
        // The fixture's OWN spin state. Any other value is an input error
        // rather than a flag interaction, and would drown the matrix in
        // refusals that say nothing about combinations.
        UNPAIRED => match fixture {
            Fixture::Radical => "1".to_string(),
            _ => "0".to_string(),
        },
        MULTIPLICITY => match fixture {
            Fixture::Radical => "2".to_string(),
            _ => "1".to_string(),
        },
        other => other.to_string(),
    }
}

/// Build the argument vector for a combination of flags on a fixture.
fn build(flags: &[&Flag], fixture: Fixture, assets: &Path) -> Invocation {
    let mut args: Vec<String> = Vec::new();
    // The fixture's own arguments come FIRST, so a flag under test that sets
    // the same knob (`--uhf`, `--multiplicity`) wins — the parser takes the
    // last occurrence, and `resolve_value` gives it the fixture's own value.
    let sets_spin = flags
        .iter()
        .any(|flag| flag.name == "--uhf" || flag.name == "--multiplicity");
    if !sets_spin {
        args.extend(fixture.base_args().iter().copied().map(String::from));
    }
    for flag in flags {
        args.push(flag.name.to_string());
        for value in flag.values {
            args.push(resolve_value(value, fixture, assets));
        }
    }
    args.push(fixture.file_name().to_string());
    let label = format!(
        "{} [{}]",
        flags
            .iter()
            .map(|flag| flag.name)
            .collect::<Vec<_>>()
            .join(" + "),
        fixture.file_name()
    );
    Invocation {
        label,
        fixture,
        args,
    }
}

/// Wait for `child`, killing it after `limit`. Returns the exit code, or
/// `None` if it had to be killed.
fn wait_with_timeout(child: &mut Child, limit: Duration) -> Option<i32> {
    let deadline = Instant::now() + limit;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status.code().unwrap_or(-1)),
            Ok(None) => {}
            Err(err) => panic!("could not wait for the CLI: {err}"),
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(4));
    }
}

/// A stdout that counts as "a parseable result": non-empty, carrying at least
/// one number, and free of non-finite values. The last is the point — a NaN
/// that reaches the user's screen is a silent wrong answer, and the crate has
/// been affected by exactly that.
fn parseable(stdout: &str) -> Result<(), String> {
    if stdout.trim().is_empty() {
        return Err("exit 0 but stdout is empty: the run produced no result".to_string());
    }
    let mut has_number = false;
    for token in stdout.split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')') {
        let bare = token.trim_matches(|c: char| c == '+' || c == '-');
        if bare.eq_ignore_ascii_case("nan")
            || bare.eq_ignore_ascii_case("inf")
            || bare.eq_ignore_ascii_case("infinity")
        {
            return Err(format!("stdout carries a non-finite value: {token:?}"));
        }
        if !has_number && bare.parse::<f64>().is_ok() {
            has_number = true;
        }
    }
    if !has_number {
        return Err("exit 0 but stdout carries no number at all".to_string());
    }
    Ok(())
}

/// The ONE flag whose output legitimately goes to stderr.
///
/// Everything else the CLI prints goes to stdout — that is what makes the
/// printed text and the library's `messages` log the same thing, and
/// `cli_golden.rs` asserts an empty stderr for every case it pins. The
/// per-cycle SCC trace does not follow that rule: it is written with
/// `eprintln!` inside the SCF driver, so it never reaches the message log and
/// is invisible to the Python and ASE surfaces. Allowed here, named here,
/// and reported — the exception is deliberate in this file so the convention
/// stays enforced for the other 89 flags.
const STDERR_IS_EXPECTED_FOR: &str = "--scf-verbose";

/// Classify one finished invocation against the contract.
fn classify(invocation: &Invocation, code: Option<i32>, stdout: &str, stderr: &str) -> Outcome {
    let Some(code) = code else {
        return Outcome::Bad(format!(
            "TIMED OUT and had to be killed\n--- stdout tail ---\n{}\n--- stderr tail ---\n{}",
            tail(stdout),
            tail(stderr)
        ));
    };
    if stderr.contains("panicked at") || stderr.contains("RUST_BACKTRACE") {
        return Outcome::Bad(format!("PANICKED (exit {code})\n--- stderr ---\n{stderr}"));
    }
    if code == 0 {
        let verbose = invocation
            .args
            .iter()
            .any(|arg| arg == STDERR_IS_EXPECTED_FOR);
        if !verbose && !stderr.trim().is_empty() {
            return Outcome::Bad(format!(
                "exit 0 but wrote to stderr, which the CLI reserves for refusals\n\
                 --- stderr ---\n{stderr}"
            ));
        }
        return match parseable(stdout) {
            Ok(()) => Outcome::Ok,
            Err(reason) => Outcome::Bad(format!("{reason}\n--- stdout tail ---\n{}", tail(stdout))),
        };
    }
    let Some(line) = stderr.lines().find(|line| line.starts_with("error: ")) else {
        return Outcome::Bad(format!(
            "exit {code} with no `error: …` line — a non-zero exit must say why\n\
             --- stderr ---\n{}",
            if stderr.trim().is_empty() {
                "<empty>".to_string()
            } else {
                tail(stderr)
            }
        ));
    };
    // The reason may wrap over several lines; match against the whole tail.
    let reason = &stderr[stderr.find(line).unwrap_or(0)..];
    let flat = flatten(reason);
    // Known bugs first: a failure that is merely RECORDED must not be able to
    // hide behind an incompatibility that happens to share a phrase.
    if let Some(index) = KNOWN_BUGS
        .iter()
        .position(|bug| flat.contains(&flatten(bug.needle)))
    {
        return Outcome::Known(index);
    }
    match EXPECTED
        .iter()
        .position(|expected| flat.contains(&flatten(expected.needle)))
    {
        Some(index) => Outcome::Refused(index),
        None => Outcome::Bad(format!(
            "exit {code} with an UNDOCUMENTED refusal — add it to EXPECTED with the \
             reason it cannot work, add it to KNOWN_BUGS if it is a defect this file does \
             not own, or fix it\n--- stderr ---\n{reason}"
        )),
    }
}

/// Collapse runs of whitespace, so a needle matches a message the source wraps
/// across lines.
fn flatten(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn tail(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(12);
    lines[start..].join("\n")
}

/// Run one invocation to completion in its own directory.
fn execute(invocation: &Invocation, work: &Path, limit: Duration) -> Completed {
    let _ = fs::remove_dir_all(work);
    fs::create_dir_all(work).expect("create the run directory");
    fs::write(
        work.join(invocation.fixture.file_name()),
        invocation.fixture.text(),
    )
    .expect("write the fixture");
    let out_path = work.join("stdout.log");
    let err_path = work.join("stderr.log");
    let started = Instant::now();
    let mut child = Command::new(binary())
        .args(&invocation.args)
        .current_dir(work)
        // The parameter directory reaches the run through the ENVIRONMENT, not
        // through the working directory, so every invocation is cwd-independent
        // — which is the property `--params`'s fallback chain exists to give.
        .env("GXTB_PARAMS", PARAMS)
        // One core per process: the matrix's own parallelism is over
        // invocations, and letting each of them open a full rayon pool would
        // oversubscribe the box by an order of magnitude.
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::from(
            fs::File::create(&out_path).expect("create stdout log"),
        ))
        .stderr(Stdio::from(
            fs::File::create(&err_path).expect("create stderr log"),
        ))
        .spawn()
        .unwrap_or_else(|err| panic!("could not run {}: {err}", binary().display()));
    let code = wait_with_timeout(&mut child, limit);
    let elapsed = started.elapsed();
    let stdout = fs::read_to_string(&out_path).unwrap_or_default();
    let stderr = fs::read_to_string(&err_path).unwrap_or_default();
    let outcome = classify(invocation, code, &stdout, &stderr);
    let first_stderr_line = stderr
        .lines()
        .find(|line| line.starts_with("error: "))
        .unwrap_or("")
        .to_string();
    let completed = Completed {
        invocation: invocation.clone(),
        outcome,
        code,
        stdout_len: stdout.len(),
        first_stderr_line,
        elapsed,
    };
    let _ = fs::remove_dir_all(work);
    completed
}

// ---------------------------------------------------------------------------
// The matrix
// ---------------------------------------------------------------------------

/// Build the shared assets every run may need: an UNTRAINED GXNN checkpoint
/// for `--nn`.
///
/// Untrained is the right fixture, not a compromise: the readout starts at
/// exactly zero, so the checkpoint is bit-identical to no model at all. What
/// it exercises is the plumbing — loading, installing shifts, and the eight
/// refusals `--nn` owes the pipelines that do not carry its force chain — with
/// no dependence on a trained network no repository can ship.
fn write_assets(assets: &Path) {
    fs::create_dir_all(assets).expect("create the asset directory");
    let architecture = gxtb_rs::nn::Architecture::lite();
    let model = gxtb_rs::nn::NnModel::new(architecture, 0).expect("build an untrained NN model");
    gxtb_rs::nn::save_model(&model, assets.join("untrained.gxnn"))
        .expect("write the untrained checkpoint");
    // A zeta table for `--soc-zeta`: a WORKED EXAMPLE with a provenance line
    // that says so, covering every l >= 1 shell the four fixtures carry
    // (carbon's and oxygen's p; the d rows and the hydrogen row are ignored,
    // because in this basis the second row carries s and p only and hydrogen
    // only s -- measured, and the extra rows document the expectation that
    // was corrected). The values are hand-entered magnitudes; every identity
    // the spin-orbit driver gates holds for any zeta, which is why a table
    // like this can exist at all.
    fs::write(
        assets.join("soc_zeta.tsv"),
        "# provenance: cli_matrix worked example -- hand-entered magnitudes, not a fitted \
         table\nH p 0.0\nC p 1.0e-3\nC d 2.0e-4\nO p 2.0e-3\nO d 4.0e-4\n",
    )
    .expect("write the zeta table");
}

/// Which fixture a combination runs on: the CHEAPEST one on which the
/// combination is meaningful.
///
/// A pair of one periodic-only and one molecular-only flag has no such fixture
/// — one of the two must be refused wherever it runs. It goes to the cell,
/// where the molecular-only refusal fires; the reverse pairing is covered by
/// the singles, which run every flag on every fixture.
fn pair_fixture(a: &Flag, b: &Flag) -> Fixture {
    if a.domain == Domain::Periodic || b.domain == Domain::Periodic {
        Fixture::Cell
    } else {
        Fixture::H2
    }
}

/// Every invocation of a tier.
///
/// * singles: each flag of the tier, alone, on all four fixtures
/// * pairs: each unordered pair once, on [`pair_fixture`]
///
/// In the heavy tier a pair is only formed when at least one side is heavy —
/// the cheap-cheap pairs are the default tier's job — and the cheap partner is
/// restricted to the flags that CONFIGURE that driver plus the other heavy
/// drivers. Crossing all seven heavy drivers with all 83 cheap flags would be
/// 581 multi-minute runs, which is a fortnight, not a test. [`SLOW_PAIRS`]
/// joins it there.
fn invocations(tier: Cost, assets: &Path) -> Vec<Invocation> {
    let mut out = Vec::new();
    let in_tier = |flag: &Flag| match tier {
        Cost::Cheap => flag.cost == Cost::Cheap,
        Cost::Heavy => flag.cost == Cost::Heavy,
    };
    for flag in FLAGS.iter().filter(|flag| in_tier(flag)) {
        for fixture in Fixture::ALL {
            out.push(build(&[flag], fixture, assets));
        }
    }
    if tier == Cost::Cheap {
        for probe in PROBES {
            let mut args: Vec<String> = probe
                .fixture
                .base_args()
                .iter()
                .copied()
                .map(String::from)
                .collect();
            args.extend(probe.args.iter().copied().map(String::from));
            args.push(probe.fixture.file_name().to_string());
            out.push(Invocation {
                label: format!("probe: {} [{}]", probe.targets, probe.fixture.file_name()),
                fixture: probe.fixture,
                args,
            });
        }
    }
    for (i, a) in FLAGS.iter().enumerate() {
        for b in FLAGS.iter().skip(i + 1) {
            let pair_is_heavy = a.cost == Cost::Heavy || b.cost == Cost::Heavy;
            let slow = is_slow_pair(a, b);
            let keep = match tier {
                Cost::Cheap => !pair_is_heavy && !slow,
                Cost::Heavy => {
                    slow || (pair_is_heavy && (heavy_partner(a, b) || heavy_partner(b, a)))
                }
            };
            if keep {
                out.push(build(&[a, b], pair_fixture(a, b), assets));
            }
        }
    }
    out
}

/// In the heavy tier, is `partner` worth pairing with the heavy driver
/// `driver`? Its own configuration flags, and the other heavy drivers.
fn heavy_partner(driver: &Flag, partner: &Flag) -> bool {
    if driver.cost != Cost::Heavy {
        return false;
    }
    if partner.cost == Cost::Heavy {
        return true;
    }
    let family: &[&str] = match driver.name {
        "--ionic-virtuals" => &[
            "--ionic-shells",
            "--ionic-exponent",
            "--ionic-ratio",
            "--ionic-max-l",
            "--ionic-multiplicity",
            "--ionic-metric-cutoff",
            "--ionic-memory-limit",
        ],
        "--elastic-moduli" => &["--elastic-response-iterations"],
        "--elastic" => &[
            "--elastic-response-iterations",
            "--elastic-fd",
            "--elastic-relax-ions",
            "--elastic-strain-step",
        ],
        "--crystal-ir" => &[
            "--crystal-ir-epsilon",
            "--crystal-ir-damping",
            "--crystal-ir-save",
            "--crystal-ir-points",
            "--crystal-ir-stop",
            "--crystal-ir-born",
        ],
        "--elph" => &[
            "--elph-q-mesh",
            "--elph-smearing",
            "--elph-phonon-smearing",
            "--elph-mu-star",
            "--elph-smearing-ladder",
            "--elph-points",
            "--elph-acoustic-cutoff",
            "--elph-save",
        ],
        "--electrostriction" => &[
            "--electrostriction-route",
            "--electrostriction-step",
            "--electrostriction-columns",
            "--electrostriction-rotation-probe",
        ],
        "--piezo-higher" => &[
            "--piezo-higher-route",
            "--piezo-higher-inner-step",
            "--piezo-higher-outer-step",
            "--piezo-higher-columns",
            "--piezo-higher-directions",
            "--piezo-higher-relax-ions",
        ],
        "--qha" => &["--qha-scales", "--qha-temperatures", "--qha-form"],
        "--christoffel" => &[
            "--elastic-response-iterations",
            "--christoffel-fd",
            "--christoffel-grid",
            "--christoffel-direction",
            "--christoffel-strain",
            "--elastic-relax-ions",
            "--elastic-strain-step",
        ],
        "--cell-opt" => &["--opt-output", "--opt"],
        "--toec" => &[
            "--toec-step",
            "--toec-save",
            "--foec-save",
            "--toec-route",
            "--foec-route",
            // Not a configuration flag of --toec: the pair exists to reach the
            // refusal that stops a relaxed-ion request from silently
            // returning the clamped-ion tensor.
            "--elastic-relax-ions",
        ],
        "--foec" => &[
            "--toec-step",
            "--foec-save",
            "--toec-save",
            "--foec-route",
            "--toec-route",
            "--elastic-relax-ions",
        ],
        "--cubic-fc" => &["--cubic-fc-save", "--cubic-fc-step", "--cubic-fc-route"],
        "--cubic-tensor" => &["--cubic-tensor-save"],
        "--quartic-tensor" => &["--quartic-tensor-save"],
        "--anharm" => &["--anharm-step", "--anharm-richardson", "--anharm-route"],
        "--anharm-intensities" => &[
            "--anharm-intensities-raman",
            "--anharm-intensities-mu3",
            "--anharm-step",
            "--anharm-route",
        ],
        "--opt-excited" => &["--td", "--opt", "--opt-output", "--opt-traj"],
        "--vibronic-absorption" => &[
            "--herzberg-teller",
            "--vibronic-temperature",
            "--vibronic-initial-quanta",
            "--vibronic-initial-total",
            "--vibronic-origin",
            "--vibronic-grid",
        ],
        "--fc-spectrum" => &[
            "--fc-max-quanta",
            "--fc-max-total",
            "--fc-broadening",
            "--td",
        ],
        "--quartic-fc" => &[
            "--quartic-fc-save",
            "--quartic-fc-step",
            "--quartic-fc-route",
        ],
        "--phonons" => &[
            "--phonons-save",
            "--phonons-band",
            "--phonons-band-points",
            "--phonons-band-save",
            "--nac",
            "--nac-epsilon",
        ],
        "--gruneisen" => &["--gruneisen-bulk-modulus"],
        _ => &[],
    };
    family.contains(&partner.name)
}

/// Run a list of invocations across a small pool of worker threads and report
/// everything at once — a matrix that stopped at the first failure would hide
/// the shape of the problem, which is usually a whole family of combinations.
fn sweep(tier: Cost, limit: Duration) {
    let root = std::env::temp_dir().join(format!(
        "gxtb-cli-matrix-{}-{}",
        match tier {
            Cost::Cheap => "cheap",
            Cost::Heavy => "heavy",
        },
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let assets = root.join("assets");
    write_assets(&assets);

    let mut all = invocations(tier, &assets);
    let only = std::env::var("GXTB_CLI_MATRIX_ONLY").ok();
    if let Some(only) = &only {
        let wanted: Vec<&str> = only.split(',').collect();
        all.retain(|invocation| {
            let flags = invocation.label.split(' ').filter(|w| w.starts_with("--"));
            let flags: Vec<&str> = flags.collect();
            flags.iter().any(|flag| wanted.contains(flag))
                || (flags.len() == 1 && wanted.contains(&"alone"))
        });
        assert!(!all.is_empty(), "GXTB_CLI_MATRIX_ONLY={only} names no invocation");
    }
    // Each worker runs ONE single-threaded CLI process (`RAYON_NUM_THREADS=1`
    // in `execute`), so the ceiling is a share of the machine, not a guess at
    // its width. 8: the default tier is 1780 s of serial work on a 16-core box,
    // which is 297 s of wall clock at 6 workers and ~225 s at 8 — the target
    // is "a few minutes", and 6 left no margin on a box with other jobs on it.
    // Half the cores is the deliberate stopping point; `GXTB_CLI_MATRIX_JOBS`
    // is there for a machine where even that is too much.
    let jobs = std::env::var("GXTB_CLI_MATRIX_JOBS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
                .clamp(1, 8)
        });

    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<Completed>> = Mutex::new(Vec::with_capacity(all.len()));
    std::thread::scope(|scope| {
        for worker in 0..jobs {
            let next = &next;
            let done = &done;
            let all = &all;
            let root = &root;
            scope.spawn(move || {
                let work = root.join(format!("worker-{worker}"));
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(invocation) = all.get(index) else {
                        break;
                    };
                    let completed = execute(invocation, &work, limit);
                    done.lock().expect("matrix result lock").push(completed);
                }
                let _ = fs::remove_dir_all(&work);
            });
        }
    });
    let results = done.into_inner().expect("matrix result lock");
    let _ = fs::remove_dir_all(&root);
    verdict(tier, &results, only.is_none());
}

/// Turn the collected outcomes into a pass, or into the report a maintainer
/// needs to act.
fn verdict(tier: Cost, results: &[Completed], whole: bool) {
    if let Some(path) = std::env::var_os("GXTB_CLI_MATRIX_REPORT") {
        write_report(Path::new(&path), results);
    }
    let mut succeeded = 0usize;
    let mut refused = 0usize;
    let mut known = 0usize;
    let mut hit = vec![0usize; EXPECTED.len()];
    let mut bug_hit = vec![0usize; KNOWN_BUGS.len()];
    let mut failures = String::new();
    let mut failure_count = 0usize;
    let mut sorted: Vec<&Completed> = results.iter().collect();
    sorted.sort_by(|a, b| a.invocation.label.cmp(&b.invocation.label));
    for completed in &sorted {
        match &completed.outcome {
            Outcome::Ok => succeeded += 1,
            Outcome::Refused(index) => {
                refused += 1;
                hit[*index] += 1;
            }
            Outcome::Known(index) => {
                known += 1;
                bug_hit[*index] += 1;
            }
            Outcome::Bad(reason) => {
                failure_count += 1;
                let _ = write!(
                    failures,
                    "\n[{failure_count}] {}\n    command: gxtb-rs {}\n    {reason}\n",
                    completed.invocation.label,
                    completed.invocation.args.join(" ")
                );
            }
        }
    }
    // A documented incompatibility that nothing triggers any more is a bug in
    // the same way a missing one is: it means the CLI stopped refusing a
    // combination, and nobody noticed.
    let mut stale = String::new();
    for (index, expected) in EXPECTED.iter().enumerate() {
        if expected.tier == tier && hit[index] == 0 {
            let _ = write!(
                stale,
                "\n  {:?} — documented as: {}",
                expected.needle, expected.why
            );
        }
    }
    // A recorded bug that no longer reproduces is GOOD NEWS that still has to
    // stop the build: the entry has to be deleted, and the combination has to
    // rejoin the ordinary contract, or the next regression slips back in under
    // a needle nothing checks.
    let mut fixed = String::new();
    for (index, bug) in KNOWN_BUGS.iter().enumerate() {
        if bug.tier == tier && bug_hit[index] == 0 {
            let _ = write!(
                fixed,
                "\n  {} — recorded as: {}",
                bug.reproducer, bug.diagnosis
            );
        }
    }
    let total = results.len();
    println!(
        "cli matrix ({}): {total} invocations, {succeeded} produced a result, \
         {refused} were documented refusals, {known} hit a recorded known bug, \
         {failure_count} failed",
        match tier {
            Cost::Cheap => "default tier",
            Cost::Heavy => "heavy tier",
        }
    );
    assert!(
        failures.is_empty(),
        "{failure_count} of {total} CLI invocations broke the contract (exit 0 with a \
         parseable result, or a documented typed refusal):\n{failures}"
    );
    if !whole {
        // A part of the tier cannot say that an entry is never used.
        println!("GXTB_CLI_MATRIX_ONLY: a part of the tier; unused entries were not looked for");
        return;
    }
    assert!(
        stale.is_empty(),
        "documented incompatibilities that NOTHING refused any more — the CLI stopped \
         enforcing them, or the matrix stopped reaching them. Either is a regression; \
         remove the entry only after confirming the combination is now legitimately \
         allowed:{stale}"
    );
    assert!(
        fixed.is_empty(),
        "recorded known bugs that no longer reproduce. If the defect was fixed, DELETE the \
         KNOWN_BUGS entry so the combination is held to the ordinary contract again; if the \
         matrix simply stopped reaching it, restore the invocation:{fixed}"
    );
}

fn write_report(path: &Path, results: &[Completed]) {
    let mut out = String::from("outcome\texit\tseconds\tstdout_bytes\tcommand\treason\n");
    let mut sorted: Vec<&Completed> = results.iter().collect();
    sorted.sort_by(|a, b| a.invocation.label.cmp(&b.invocation.label));
    for completed in sorted {
        let outcome = match &completed.outcome {
            Outcome::Ok => "ok",
            Outcome::Refused(_) => "refused",
            Outcome::Known(_) => "known-bug",
            Outcome::Bad(_) => "FAILED",
        };
        let _ = writeln!(
            out,
            "{outcome}\t{}\t{:.2}\t{}\t{}\t{}",
            match completed.code {
                Some(code) => code.to_string(),
                None => "timeout".to_string(),
            },
            completed.elapsed.as_secs_f64(),
            completed.stdout_len,
            completed.invocation.args.join(" "),
            completed.first_stderr_line
        );
    }
    fs::write(path, out).expect("write the matrix report");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The classification cannot drift from the parser.
///
/// `src/cli.rs` is read at COMPILE time and its `"--flag" => …` arms extracted,
/// so a flag added to the parser without a row in [`FLAGS`] fails here — before
/// it can reach the matrix as an untested surface — and a row naming a flag the
/// parser no longer accepts fails too.
#[test]
fn every_parser_flag_is_classified() {
    let parsed = parser_flags();
    let classified: BTreeSet<&str> = FLAGS.iter().map(|flag| flag.name).collect();
    assert!(
        !parsed.is_empty(),
        "extracted no flags from src/cli.rs — the arm shape this test scans for changed, \
         and the drift guard is now blind"
    );
    let missing: Vec<&&str> = parsed.difference(&classified).collect();
    let extra: Vec<&&str> = classified.difference(&parsed).collect();
    assert!(
        missing.is_empty(),
        "src/cli.rs accepts flags the matrix does not classify: {missing:?}\n\
         Add a row to FLAGS with its arity, its domain and its cost — an unclassified \
         flag is an untested surface."
    );
    assert!(
        extra.is_empty(),
        "FLAGS classifies flags the parser does not accept: {extra:?}\n\
         Remove the rows, or restore the arms."
    );
}

/// A classification with no stated reason is not a classification, and a probe
/// that targets nothing keeps nothing alive.
///
/// Cheap to check and worth checking: every one of these tables is read by a
/// human at exactly the moment it fails, and a row whose justification is
/// blank sends that reader back into `src/cli.rs` for the thing this file was
/// written to save them.
#[test]
fn the_tables_carry_their_own_justification() {
    for flag in FLAGS {
        assert!(
            !flag.note.trim().is_empty(),
            "{} is classified without saying why — the domain and the cost are \
             judgements, and an unexplained judgement cannot be reviewed",
            flag.name
        );
    }
    for expected in EXPECTED {
        assert!(
            !expected.why.trim().is_empty(),
            "the documented refusal {:?} does not say why the combination cannot work",
            expected.needle
        );
    }
    for pair in SLOW_PAIRS {
        assert!(
            !pair.why.trim().is_empty(),
            "the demoted pair {} + {} does not say why it is out of proportion",
            pair.a,
            pair.b
        );
        for name in [pair.a, pair.b] {
            assert!(
                FLAGS.iter().any(|flag| flag.name == name),
                "SLOW_PAIRS names {name:?}, which is not a classified flag"
            );
        }
    }
    for bug in KNOWN_BUGS {
        assert!(
            !bug.diagnosis.trim().is_empty() && !bug.owner.trim().is_empty(),
            "the known bug {:?} does not say what is wrong and who owns it — a recorded \
             failure without an owner is a failure nobody will fix",
            bug.reproducer
        );
        assert!(
            bug.reproducer.starts_with("gxtb-rs "),
            "the known bug {:?} must record the exact command that reproduces it",
            bug.needle
        );
    }
    for probe in PROBES {
        assert!(
            !probe.why.trim().is_empty(),
            "probe {:?} does not say why the pair sweep cannot reach it",
            probe.targets
        );
        assert!(
            EXPECTED
                .iter()
                .any(|expected| expected.needle == probe.targets),
            "probe {:?} targets a refusal that is not in EXPECTED, so it keeps nothing \
             reachable — fix the needle or drop the probe",
            probe.targets
        );
    }
}

/// The help text is part of the same surface: a flag the parser accepts but
/// the help never mentions is undiscoverable, and one the help advertises but
/// the parser rejects is incorrect.
#[test]
fn the_help_text_and_the_parser_agree() {
    let mut parsed = parser_flags();
    // This top-level command takes its own TOML input and never enters the
    // geometry option loop. Its dispatch is checked with the CLI help below.
    parsed.insert("--response-diagnostic");
    let documented = usage_flags();
    let undocumented: Vec<&&str> = parsed.difference(&documented).collect();
    assert!(
        undocumented.is_empty(),
        "the parser accepts flags `--help` never mentions: {undocumented:?}"
    );
    // `--scf-*` stands for the four --scf- convergence knobs, which the usage
    // line spells out individually.
    let advertised: Vec<&&str> = documented
        .difference(&parsed)
        .filter(|name| **name != "--scf-")
        .collect();
    assert!(
        advertised.is_empty(),
        "`--help` advertises flags the parser rejects: {advertised:?}"
    );
}

/// `-h`/`--help` and `-V`/`--version` are handled before the argument loop and
/// are not part of the matrix, so they get their own contract here: both exit
/// 0, both say something, and neither depends on a parameter directory.
#[test]
fn help_and_version_do_not_need_parameters() {
    let work = std::env::temp_dir().join(format!("gxtb-cli-matrix-help-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("create the working directory");
    for (args, needle) in [
        (vec!["--help"], "Usage:"),
        (vec!["-h"], "Usage:"),
        (vec!["--version"], "gxtb-rs "),
        (vec!["-V"], "gxtb-rs "),
        (
            vec!["--response-diagnostic", "--help"],
            "Usage: gxtb-rs --response-diagnostic REQUEST.toml",
        ),
    ] {
        let output = Command::new(binary())
            .args(&args)
            .current_dir(&work)
            .env_remove("GXTB_PARAMS")
            .output()
            .expect("run the CLI");
        assert!(
            output.status.success(),
            "{args:?} exited {:?}",
            output.status.code()
        );
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            text.contains(needle),
            "{args:?} did not print {needle:?}:\n{text}"
        );
    }
    let _ = fs::remove_dir_all(&work);
}

/// The same molecule must have identical energies with compiled and external parameters.
#[test]
fn embedded_parameters_and_external_overrides_work_outside_the_checkout() {
    let work =
        std::env::temp_dir().join(format!("gxtb-cli-matrix-embedded-{}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    fs::write(work.join(Fixture::H2.file_name()), Fixture::H2.text()).unwrap();
    let run = |args: &[&str], env: Option<&str>| {
        let mut command = Command::new(binary());
        command
            .args(args)
            .arg(Fixture::H2.file_name())
            .current_dir(&work)
            .env_remove("GXTB_PARAMS");
        if let Some(value) = env {
            command.env("GXTB_PARAMS", value);
        }
        command.output().unwrap()
    };
    let energy = |result: std::process::Output| {
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        total_energy(&String::from_utf8(result.stdout).unwrap()).to_bits()
    };
    let embedded = energy(run(&[], None));
    assert_eq!(embedded, energy(run(&[], Some(PARAMS))));
    let missing = "missing-external-parameters.tsv";
    assert_eq!(embedded, energy(run(&["--params", PARAMS], Some(missing))));
    for result in [
        run(&[], Some(missing)),
        run(&["--params", missing], Some(PARAMS)),
    ] {
        assert!(!result.status.success());
        let error = String::from_utf8(result.stderr).unwrap();
        assert!(
            error.starts_with("error: ") && error.contains(missing),
            "{error}"
        );
    }
    fs::remove_dir_all(&work).unwrap();
}

/// The CLI's OTHER file input, held to the same standard.
///
/// REGRESSION, same fix: a geometry that is not there used to produce the same
/// contentless `I/O error: No such file or directory`, indistinguishable from
/// a missing parameter directory. With `GXTB_PARAMS` set correctly the only
/// remaining unknown is the path the user typed, so the message has to carry
/// it.
#[test]
fn a_missing_geometry_names_the_file_it_could_not_read() {
    let work = std::env::temp_dir().join(format!("gxtb-cli-matrix-noxyz-{}", std::process::id()));
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).expect("create the working directory");
    let output = Command::new(binary())
        .arg("no_such_molecule.xyz")
        .current_dir(&work)
        .env("GXTB_PARAMS", PARAMS)
        .output()
        .expect("run the CLI");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success(), "a missing geometry exited 0");
    assert!(
        !stderr.contains("panicked at"),
        "a missing geometry PANICKED:\n{stderr}"
    );
    assert!(
        stderr.starts_with("error: ") && stderr.contains("no_such_molecule.xyz"),
        "the refusal must name the geometry file it could not read, got:\n{stderr}"
    );
    let _ = fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// Regressions
// ---------------------------------------------------------------------------
//
// One test per defect that reached the SURFACE — a real command line a user
// could type — and that no unit test saw. The pair sweep above would catch
// most of them again as a contract violation, but only as an anonymous "exit 1
// with an undocumented refusal". These name the defect, pin the specific
// property that was wrong, and say what it cost, so the next person to touch
// the code reads the reason rather than rediscovering it.

/// One CLI run in a private directory, kept so its OUTPUT FILES can be read.
///
/// The matrix's [`execute`] deletes the run directory — it only ever judges
/// stdout/stderr. Half of what these regressions assert is in the files the run
/// wrote (a spectrum's stick list, a Molden occupation column), so they need a
/// directory that outlives the process.
struct RegressionRun {
    dir: PathBuf,
    command: String,
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl RegressionRun {
    /// Run `args` in a fresh directory seeded with `files` (name, contents),
    /// with `GXTB_PARAMS` exported exactly as the matrix does it.
    fn new(tag: &str, files: &[(&str, &str)], args: &[&str]) -> Self {
        Self::with_environment(tag, files, args, &[])
    }

    /// [`Self::new`] with further environment variables.
    fn with_environment(
        tag: &str,
        files: &[(&str, &str)],
        args: &[&str],
        environment: &[(&str, &str)],
    ) -> Self {
        let dir =
            std::env::temp_dir().join(format!("gxtb-cli-regression-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create the regression directory");
        for (name, text) in files {
            fs::write(dir.join(name), text).expect("write a regression fixture");
        }
        let output = Command::new(binary())
            .args(args)
            .current_dir(&dir)
            .env("GXTB_PARAMS", PARAMS)
            .env("RAYON_NUM_THREADS", "1")
            .envs(environment.iter().copied())
            .stdin(Stdio::null())
            .output()
            .unwrap_or_else(|err| panic!("could not run {}: {err}", binary().display()));
        Self {
            dir,
            command: format!("gxtb-rs {}", args.join(" ")),
            code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        }
    }

    /// The same contract the matrix applies: exit 0, nothing on stderr, and a
    /// parseable, finite result on stdout.
    fn succeeded(&self) -> &Self {
        assert_eq!(
            self.code,
            Some(0),
            "`{}` exited {:?}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            self.command,
            self.code,
            tail(&self.stdout),
            self.stderr
        );
        assert!(
            self.stderr.trim().is_empty(),
            "`{}` exited 0 but wrote to stderr, which the CLI reserves for refusals:\n{}",
            self.command,
            self.stderr
        );
        if let Err(reason) = parseable(&self.stdout) {
            panic!(
                "`{}`: {reason}\n--- stdout ---\n{}",
                self.command, self.stdout
            );
        }
        self
    }

    /// The OTHER half of the same contract, for a combination that is supposed
    /// to be refused: a non-zero exit whose stderr is the CLI's own one-line
    /// reason, and whose reason is the one named. A regression that asserts
    /// only "it failed" would pass on a panic.
    fn refused(&self, needle: &str) -> &Self {
        assert!(
            self.code.is_some_and(|code| code != 0),
            "`{}` was expected to refuse and exited {:?}\n--- stdout tail ---\n{}",
            self.command,
            self.code,
            tail(&self.stdout)
        );
        assert!(
            !self.stderr.contains("panicked at") && !self.stderr.contains("RUST_BACKTRACE"),
            "`{}` PANICKED instead of refusing:\n{}",
            self.command,
            self.stderr
        );
        assert!(
            self.stderr.starts_with("error: "),
            "`{}` exited non-zero without the CLI's own `error: …` line:\n{}",
            self.command,
            self.stderr
        );
        assert!(
            flatten(&self.stderr).contains(&flatten(needle)),
            "`{}` refused for a reason other than {needle:?}:\n{}",
            self.command,
            self.stderr
        );
        self
    }

    fn file(&self, name: &str) -> String {
        fs::read_to_string(self.dir.join(name)).unwrap_or_else(|err| {
            panic!("`{}` did not leave a readable {name}: {err}", self.command)
        })
    }

    fn cleanup(self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// The positive-frequency dipole acquires the phase of the monochromatic field.
/// See Sambe (1973), DOI 10.1103/PhysRevA.7.2203 and docs/floquet-validation.md.
#[test]
fn floquet_controls_reach_the_complex_harmonics_and_refuse_invalid_requests() {
    let files = &[("h2.xyz", Fixture::H2.text())];
    let run = RegressionRun::new(
        "floquet-controls",
        files,
        &[
            "h2.xyz",
            "--floquet",
            "0.12,0.001",
            "--floquet-polarization",
            "1,2,3",
            "--floquet-cutoff",
            "4",
            "--floquet-harmonics",
            "2",
            "--floquet-phase",
            "0.37",
            "--floquet-ramp-steps",
            "4",
        ],
    );
    run.succeeded();
    assert!(run.stdout.contains("converged = true"));
    let mut moments = Vec::new();
    for line in run.stdout.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() != Some("harmonic") {
            continue;
        }
        let Some(order) = fields.next().and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        assert_eq!(order, moments.len());
        let row: Vec<f64> = fields.map(|s| s.parse().unwrap()).collect();
        assert_eq!(row.len(), 6);
        moments.push(row);
    }
    assert_eq!(moments.len(), 3);
    let re = moments[1][2];
    let im = moments[1][5];
    assert!(re.abs() > 1e-5);
    assert!((im - re * 0.37_f64.tan()).abs() < 1e-12);
    run.cleanup();
    for probe in PROBES.iter().filter(|p| p.targets.starts_with("Floquet")) {
        let mut args = vec![probe.fixture.file_name()];
        args.extend_from_slice(probe.args);
        let probe_files = [(probe.fixture.file_name(), probe.fixture.text())];
        let rejected = RegressionRun::new("floquet-invalid", &probe_files, &args);
        rejected.refused(probe.targets);
        rejected.cleanup();
    }
}

/// The `total = …` line of the explicit energy report.
fn total_energy(stdout: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|line| line.starts_with("total = "))
        .unwrap_or_else(|| panic!("no `total = …` line in:\n{}", tail(stdout)));
    line["total = ".len()..]
        .trim()
        .parse::<f64>()
        .unwrap_or_else(|err| panic!("could not read the total energy from {line:?}: {err}"))
}

/// REGRESSION — `gxtb-rs --scf-density-tol 1e-3 water.xyz` printed NO ENERGY.
///
/// The invocation exited non-zero with an orbital-report refusal and not one
/// number of the thing it had been asked for. The cause is the shape of defect
/// this whole file exists to find: an EXPORT-only consistency check — does a
/// refill of the reported eigenvectors reproduce the SCF density? — was
/// standing on the ENERGY path, where nothing was being exported. Loosening the
/// SCF's own density tolerance to 1e-3 necessarily loosens that residual too,
/// so the user's own flag made the check fail, and the check took down a report
/// that did not depend on it.
///
/// `src/cli.rs` now calls `orbital_report_for_run`, which judges the refill
/// against the run's OWN `density_tolerance` and downgrades a mismatch to a
/// `WARNING [orbitals]` line; the exporters keep the hard refusal, because
/// there the numbers really are written out.
///
/// Every unit test passed throughout. There is no library call that reproduces
/// it — the defect lives in the CLI's ordering of two library calls.
#[test]
fn a_loose_scf_density_tolerance_still_prints_the_energy() {
    let water = [(Fixture::Water.file_name(), Fixture::Water.text())];
    let loose = RegressionRun::new(
        "loose-density-tol",
        &water,
        &["--scf-density-tol", "1e-3", Fixture::Water.file_name()],
    );
    loose.succeeded();
    let tight = RegressionRun::new("tight-density-tol", &water, &[Fixture::Water.file_name()]);
    tight.succeeded();
    // The energy is there, and it is the energy: a loose density tolerance may
    // move the last digits, not the number.
    let difference = (total_energy(&loose.stdout) - total_energy(&tight.stdout)).abs();
    assert!(
        difference < 1.0e-4,
        "--scf-density-tol 1e-3 moved the total energy by {difference:.3e} Eh, which is a \
         convergence failure rather than a looser tolerance"
    );
    // The same loosening with the ORBITAL surface actually asked for: the
    // report and the JSON export must both still be reachable, because the
    // check is judged against the tolerance the run itself declared.
    let exported = RegressionRun::new(
        "loose-density-tol-orbitals",
        &water,
        &[
            "--scf-density-tol",
            "1e-3",
            "--orbitals",
            "--orbitals-save",
            "orbitals.json",
            Fixture::Water.file_name(),
        ],
    );
    exported.succeeded();
    assert!(
        exported
            .file("orbitals.json")
            .contains("density_max_deviation"),
        "the exported orbital report must carry the refill residual it was judged on"
    );
    loose.cleanup();
    tight.cleanup();
    exported.cleanup();
}

/// REGRESSION — a Fermi-smeared run must EXPORT the occupations it converged.
///
/// `orbital_analysis()` fills AUFBAU whatever the electronic temperature. On a
/// `--etemp` run that column carries the right electron count to ~1e-14 while
/// describing a DIFFERENT density than the SCF's, so no electron-count check
/// could ever catch it — and it reached `--molden` and `--orbitals-save`, the
/// two flags whose entire purpose is to hand those numbers to another program.
///
/// 20000 K is chosen so the assertion can be sharp: water's gap is 0.7 Eh, so
/// at 5000 K the Fermi column rounds to the aufbau one to eight decimals and
/// the two are indistinguishable from outside. At 20000 K the frontier
/// occupations are visibly fractional, which an aufbau column can never be.
#[test]
fn a_smeared_run_exports_the_occupations_it_converged() {
    let run = RegressionRun::new(
        "etemp-export",
        &[(Fixture::Water.file_name(), Fixture::Water.text())],
        &[
            "--etemp",
            "20000",
            "--orbitals",
            "--orbitals-save",
            "orbitals.json",
            "--molden",
            "wfn.molden",
            Fixture::Water.file_name(),
        ],
    );
    run.succeeded();

    let molden = run.file("wfn.molden");
    let occupations: Vec<f64> = molden
        .lines()
        .filter_map(|line| line.trim().strip_prefix("Occup="))
        .map(|value| {
            value
                .trim()
                .parse::<f64>()
                .unwrap_or_else(|err| panic!("unreadable Molden occupation {value:?}: {err}"))
        })
        .collect();
    assert!(
        !occupations.is_empty(),
        "the Molden export carries no occupation column at all:\n{}",
        tail(&molden)
    );
    // 8, not water's 10: g-xTB is a VALENCE method and the q-vSZP basis carries
    // O's 6 valence electrons plus one per H. The check is a sum rule on the
    // exported column, which the aufbau bug also satisfied — it is here to
    // catch a mangled export, not the smearing.
    let electrons: f64 = occupations.iter().sum();
    assert!(
        (electrons - 8.0).abs() < 1.0e-6,
        "the exported occupations integrate to {electrons} electrons, not water's 8 valence"
    );
    // THE point: at least one occupation strictly between the aufbau values.
    // An aufbau column prints 2.00000000 and 0.00000000 and nothing else.
    let fractional = occupations
        .iter()
        .any(|occupation| *occupation > 1.0e-4 && *occupation < 2.0 - 1.0e-4);
    assert!(
        fractional,
        "every exported occupation is an aufbau integer even though the SCF ran at 20000 K \
         — the export is not the density that was converged:\n{occupations:?}"
    );

    // The JSON says WHICH filling it wrote, and at what temperature, so a
    // downstream reader is not left to guess.
    let json = run.file("orbitals.json");
    assert!(
        json.contains("\"occupation_convention\"") && json.contains("Fermi filling"),
        "the JSON export must state the filling convention it used:\n{}",
        tail(&json)
    );
    let kt = json
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("\"electronic_kt_hartree\":")
                .map(|value| value.trim().trim_end_matches(',').parse::<f64>())
        })
        .expect("the JSON export must record the electronic temperature it filled at")
        .expect("a numeric electronic_kt_hartree");
    // The library's OWN k_B, so the assertion is an identity rather than a
    // copied printout that would have to be re-derived if the constant moved.
    let expected_kt = 20000.0 * gxtb_rs::scf::KT_PER_KELVIN;
    assert!(
        (kt - expected_kt).abs() < 1.0e-12,
        "the export recorded kt = {kt} Eh for a 20000 K run, expected {expected_kt} — a \
         zero here is the aufbau bug back again"
    );
    run.cleanup();
}

/// A dimer of the heaviest shipped noble gas at 4.0 Å: bound, and its ONE
/// stretch is a genuine, real, 23 cm⁻¹ vibration.
///
/// Chosen for robustness, not novelty: the mode is real and below 30 cm⁻¹
/// across roughly 3.9–4.3 Å (38 cm⁻¹ at 3.8, 10 cm⁻¹ at 4.2), so the fixture
/// cannot flip sign under a small parameter change and turn this regression
/// into a false alarm about something else.
const KR2: &str = "2\nkr2\nKr 0.0 0.0 0.0\nKr 0.0 0.0 4.0\n";

/// REGRESSION — the vibrational spectrum writer dropped SOFT REAL MODES.
///
/// `write_vibrational_spectrum` filtered its sticks with `frequency_cm > 30.0`,
/// a magnitude threshold standing in for "is this a translation or a rotation".
/// The Eckart projection abolished that rule: rigid-body modes are now FLAGGED
/// (`VibrationalMode::rigid_body`) and are EXACT zeros, so the threshold was
/// buying nothing and costing a real observable — every torsion, floppy ring
/// pucker or van der Waals stretch below 30 cm⁻¹ vanished from the written
/// spectrum, silently, with the rest of the file looking perfectly normal.
///
/// On this fixture the old rule did not merely lose a line: the ONLY genuine
/// mode is at 23 cm⁻¹, so the stick list came out empty and `--raman-spectrum`
/// failed outright with "no Raman intensities were computed" — a correct
/// calculation reported as a missing one.
#[test]
fn a_soft_real_mode_reaches_the_written_spectrum() {
    let run = RegressionRun::new(
        "soft-mode",
        &[("kr2.xyz", KR2)],
        &["--raman", "--raman-spectrum", "raman.dat", "kr2.xyz"],
    );
    run.succeeded();
    let table = vibrational_rows(&run.stdout);
    let genuine: Vec<f64> = table
        .iter()
        .filter(|(_, rigid)| !rigid)
        .map(|(frequency, _)| *frequency)
        .collect();
    assert_eq!(
        genuine.len(),
        1,
        "a diatomic has exactly one vibration; the table shows {table:?}"
    );
    let soft = genuine[0];
    assert!(
        soft > 0.0 && soft < 30.0,
        "the fixture's stretch came out at {soft} cm^-1, outside the 0–30 window this \
         regression needs; re-tune the bond length before trusting the assertion below"
    );
    // 3 translations + 2 rotations for a LINEAR molecule: the projection's own
    // rank, not a count of small numbers.
    assert_eq!(
        table.len() - genuine.len(),
        5,
        "a linear dimer has a rank-5 rigid-body subspace; the table shows {table:?}"
    );
    let sticks = spectrum_sticks(&run.file("raman.dat"));
    assert_eq!(
        sticks.len(),
        1,
        "the {soft} cm^-1 mode is the whole spectrum and it is missing; sticks: {sticks:?}"
    );
    assert!(
        (sticks[0] - soft).abs() < 0.01,
        "the written stick is at {} cm^-1, the table's mode at {soft}",
        sticks[0]
    );
    run.cleanup();
}

/// REGRESSION — the vibrational table claimed "~6 near-zero" rigid-body modes.
///
/// It was the same abolished rule stated in prose: after the Eckart projection
/// the rigid-body rows are exactly 0.0 and carry a FLAG, so "~6 near-zero"
/// both understated the guarantee and invited the reader to identify the rows
/// by looking for small numbers — which is how a soft real mode gets mistaken
/// for a translation. The rows are labelled individually now.
///
/// Water rather than the dimer, because water is where the count is a real
/// check: 3N = 9 rows, 6 of them rigid-body, 3 genuine, and every stick in the
/// written spectrum is one of those 3.
#[test]
fn the_vibrational_table_labels_the_projected_rows() {
    let run = RegressionRun::new(
        "vib-table",
        &[(Fixture::Water.file_name(), Fixture::Water.text())],
        &[
            "--ir",
            "--ir-spectrum",
            "ir.dat",
            Fixture::Water.file_name(),
        ],
    );
    run.succeeded();
    let header = run
        .stdout
        .lines()
        .find(|line| line.starts_with("vibrational modes"))
        .expect("the vibrational table must still announce itself");
    assert!(
        !header.contains("near-zero"),
        "the header still describes the rigid-body modes by magnitude: {header:?}"
    );
    assert!(
        header.contains("rigid-body"),
        "the header must name the label the rows now carry: {header:?}"
    );
    let table = vibrational_rows(&run.stdout);
    assert_eq!(table.len(), 9, "water has 3N = 9 modes; got {table:?}");
    let rigid: Vec<f64> = table
        .iter()
        .filter(|(_, is_rigid)| *is_rigid)
        .map(|(frequency, _)| *frequency)
        .collect();
    assert_eq!(
        rigid.len(),
        6,
        "water's rigid-body subspace has rank 6; got {table:?}"
    );
    // EXACT, not "near": the projection annihilates them by construction, and
    // the printed column has to show that rather than a small residue.
    assert!(
        rigid.iter().all(|frequency| *frequency == 0.0),
        "a row labelled (rigid-body) printed a non-zero frequency: {rigid:?}"
    );
    let genuine: Vec<f64> = table
        .iter()
        .filter(|(_, is_rigid)| !is_rigid)
        .map(|(frequency, _)| *frequency)
        .collect();
    let sticks = spectrum_sticks(&run.file("ir.dat"));
    assert_eq!(
        sticks.len(),
        genuine.len(),
        "the spectrum has {} sticks for {} genuine modes — the writer is filtering by \
         something other than the rigid-body flag",
        sticks.len(),
        genuine.len()
    );
    for stick in &sticks {
        assert!(
            genuine
                .iter()
                .any(|frequency| (frequency - stick).abs() < 0.01),
            "a stick at {stick} cm^-1 matches no genuine mode of {genuine:?}"
        );
    }
    run.cleanup();
}

/// REGRESSION — `--beta` printed a DIFFERENT number than the library.
///
/// The CLI kept routing through the old six-point field-difference assembly
/// after `static_hyperpolarizability` had become the analytic `2n+1` form, so
/// `gxtb-rs --beta water.xyz` and the library call a user would write for the
/// same question disagreed in the third digit — with nothing on either surface
/// saying so. Every unit test passed: they all called the library.
///
/// The check is therefore not a pinned literal (that would drift with any
/// legitimate parameter change and say nothing about the two surfaces agreeing)
/// but an IDENTITY: this test computes β through the library, in the same way
/// the crate's own documentation shows, and requires the printed numbers to be
/// those numbers to the precision they are printed at.
///
/// It pins the ROUTE as well. `--beta`'s help says the analytic `2n+1` form is
/// "the route every CLI run takes"; the run reports which route it took, and
/// the two must be the same route the library selects — a CLI that quietly fell
/// back to field differences would still print a plausible β, with an `O(h²)`
/// error budget the help says it does not have.
#[test]
fn the_beta_the_cli_prints_is_the_beta_the_library_computes() {
    let run = RegressionRun::new(
        "beta-library",
        &[(Fixture::Water.file_name(), Fixture::Water.text())],
        &["--beta", Fixture::Water.file_name()],
    );
    run.succeeded();

    // The library call, with exactly what the CLI assembles when no flag
    // overrides anything: `GxtbCalculator::new` IS
    // `with_options(.., CalculationOptions::default())`, which is what the CLI
    // builds with no --efield and no --scale-term, and the SCF options start
    // from `GeneratedScfOptions::default()`. If the CLI ever grows a hidden
    // default of its own, this test is where it surfaces.
    let molecule =
        gxtb_rs::Molecule::from_xyz_str(Fixture::Water.text(), gxtb_rs::CoordinateUnit::Angstrom)
            .expect("the fixture must parse the way the CLI parses it");
    let calculator = gxtb_rs::GxtbCalculator::new(
        gxtb_rs::ParameterStore::from_path(PARAMS).expect("the shipped parameter directory"),
    );
    let library = gxtb_rs::response::static_hyperpolarizability(
        &calculator,
        &molecule,
        &gxtb_rs::GeneratedScfOptions::default(),
        gxtb_rs::response::DEFAULT_FIELD_STEP,
    )
    .expect("the library must be able to compute the beta the CLI just printed");

    let route = run
        .stdout
        .lines()
        .find(|line| line.starts_with("beta: "))
        .expect("the run must say which route it took");
    match library.route {
        gxtb_rs::response::BetaRoute::Analytic2np1 => assert!(
            route.contains("analytic 2n+1"),
            "the library took the analytic 2n+1 route and the CLI reported: {route:?}"
        ),
        gxtb_rs::response::BetaRoute::AnalyticPostScfTaylor => assert!(
            route.contains("post-SCF restoration Taylor response"),
            "the library took the analytic post-SCF Taylor route and the CLI reported: {route:?}"
        ),
        gxtb_rs::response::BetaRoute::AnalyticThermalEquilibrium => assert!(
            route.contains("analytic fixed-particle-number thermal equilibrium response"),
            "the library took the analytic thermal equilibrium route and the CLI reported: {route:?}"
        ),
        gxtb_rs::response::BetaRoute::FieldDifference => assert!(
            route.contains("central difference"),
            "the library fell back to field differences and the CLI reported: {route:?}"
        ),
    }
    // The gas-phase fixture exercises the ordinary analytic 2n+1 route.
    assert!(
        matches!(library.route, gxtb_rs::response::BetaRoute::Analytic2np1),
        "the closed-shell zero-field route is no longer analytic, which `--help` still \
         promises: {route:?}"
    );

    // `%.6e` is seven significant digits, so the printed value pins the
    // library's to ~1e-6 relative. Anything looser would have let the original
    // defect (a third-digit disagreement) through.
    for (label, printed, computed) in [
        (
            "max |beta| = ",
            labelled_number(&run.stdout, "max |beta| = "),
            library.max_abs(),
        ),
        (
            "beta_z = ",
            labelled_number(&run.stdout, "beta_z = "),
            library.vector_z(),
        ),
        // A COMPONENT as well: two scalars can agree for a tensor that does
        // not, and beta_zzz is the one the z-vector is dominated by.
        (
            "beta_zzz = ",
            labelled_number(&run.stdout, "beta_zzz = "),
            library.tensor[2][2][2],
        ),
    ] {
        let scale = computed.abs().max(1.0);
        assert!(
            (printed - computed).abs() <= 1.0e-6 * scale,
            "the CLI printed {label}{printed:.9e} where the library computes {computed:.9e} \
             — the two surfaces are on different routes, which is exactly the defect this \
             test exists for"
        );
    }
    run.cleanup();
}

/// REGRESSION — the `--hyperfine` report must be LEGIBLE on its own: its
/// header says what quantity it prints and what the number is divided by,
/// every coupling line names the ISOTOPE and the nuclear g-factor it refers
/// to, the dipolar block says whether it was computed or deferred, and the
/// known bias of the point evaluation is stated on the report rather than in a
/// module doc a user never opens. Users could not tell what `--hyperfine`
/// computed; this pins the labelling, and NOT the numbers (`cli_golden`
/// pins those).
#[test]
fn the_hyperfine_report_names_its_quantity_isotope_and_g_factor() {
    let radical = Fixture::Radical;
    let mut args: Vec<&str> = radical.base_args().to_vec();
    args.push("--hyperfine");
    args.push(radical.file_name());
    let run = RegressionRun::new(
        "hyperfine-legible",
        &[(radical.file_name(), radical.text())],
        &args,
    );
    run.succeeded();
    let stdout = &run.stdout;

    // The header: what is printed, from what, divided by what.
    let header = stdout
        .lines()
        .find(|line| line.starts_with("hyperfine couplings"))
        .unwrap_or_else(|| panic!("no hyperfine header in:\n{stdout}"));
    for needle in [
        "isotropic Fermi-contact A_iso",
        "MHz",
        "UHF spin density",
        "AT the nucleus",
        "2<Sz> = N_alpha - N_beta = 1",
    ] {
        assert!(
            header.contains(needle),
            "the header lacks {needle:?}: {header}"
        );
    }
    // The isotope convention and the bias are stated ON the report.
    assert!(
        stdout.contains("default_isotope") && stdout.contains("g_N = mu/(I mu_N)"),
        "the report does not say where its isotopes and g-factors come from:\n{stdout}"
    );
    assert!(
        stdout.contains("known bias")
            && stdout.contains("2162 MHz")
            && stdout.contains("1420.4 MHz"),
        "the report does not state the known bias of the point evaluation:\n{stdout}"
    );

    // Every coupling line carries its isotope and g_N: the carbon is 13C with
    // g_N = +1.404824 and each hydrogen is 1H with the CODATA proton g-factor.
    let coupling_lines: Vec<&str> = stdout
        .lines()
        .filter(|line| line.contains("A_iso =") && line.contains("MHz"))
        .collect();
    assert_eq!(
        coupling_lines.len(),
        4,
        "four nuclei, four A_iso lines:\n{stdout}"
    );
    assert!(
        coupling_lines[0].contains("13C") && coupling_lines[0].contains("g_N = +1.404824"),
        "the carbon line names neither 13C nor its g-factor: {}",
        coupling_lines[0]
    );
    for line in &coupling_lines[1..] {
        assert!(
            line.contains("1H") && line.contains("g_N = +5.585695"),
            "a hydrogen line names neither 1H nor the proton g-factor: {line}"
        );
    }
    // The dipolar block says which state it is in, and its rows carry the
    // same labels.
    assert!(
        stdout.contains("dipolar part A_dip: COMPUTED"),
        "the dipolar block does not say it was computed:\n{stdout}"
    );
    let dipolar_rows = stdout
        .lines()
        .skip_while(|line| !line.contains("dipolar part A_dip: COMPUTED"))
        .skip(1)
        .take(4)
        .filter(|line| line.contains("13C") || line.contains("1H"))
        .count();
    assert_eq!(
        dipolar_rows, 4,
        "the four A_dip rows must name their isotope:\n{stdout}"
    );
    run.cleanup();
}

/// The number after `label` on the line that carries it, up to the next comma
/// or end of line.
fn labelled_number(stdout: &str, label: &str) -> f64 {
    let start = stdout
        .find(label)
        .unwrap_or_else(|| panic!("no {label:?} in:\n{}", tail(stdout)));
    let rest = &stdout[start + label.len()..];
    let end = rest.find([',', '\n']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse::<f64>()
        .unwrap_or_else(|err| panic!("could not read {label:?} from {:?}: {err}", &rest[..end]))
}

/// The notice the library emits when `dα/dR` falls back to geometry
/// differences. The open parenthesis is part of the needle on purpose: the help
/// promises the REASON is printed, and a bare notice would not be that.
///
/// ASCII only, deliberately — the line itself carries a Greek alpha, and
/// matching on the ASCII tail keeps this file's own encoding irrelevant to
/// whether the assertion holds.
const RAMAN_FALLBACK_NOTICE: &str = "via geometry differences (";

/// The reason inside that notice, if the run took the fallback at all.
fn raman_fallback_reason(stdout: &str) -> Option<String> {
    let line = stdout
        .lines()
        .find(|line| line.contains(RAMAN_FALLBACK_NOTICE))?;
    let start = line.find(RAMAN_FALLBACK_NOTICE)? + RAMAN_FALLBACK_NOTICE.len();
    let end = line.rfind(')')?;
    Some(line[start..end].trim().to_string())
}

/// `--help`, as a user sees it.
fn help_text() -> String {
    let output = Command::new(binary())
        .arg("--help-all")
        .env_remove("GXTB_PARAMS")
        .output()
        .unwrap_or_else(|err| panic!("could not run {}: {err}", binary().display()));
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The paragraph of `--help` that starts at `from` and stops before `to`.
fn help_block<'a>(help: &'a str, from: &str, to: &str) -> &'a str {
    let start = help
        .find(from)
        .unwrap_or_else(|| panic!("`--help` no longer has a {from:?} entry:\n{help}"));
    let rest = &help[start..];
    let end = rest.find(to).unwrap_or(rest.len());
    &rest[..end]
}

/// REGRESSION — `--raman`'s help described a route the CLI does not take.
///
/// The entry read "dalpha/dR analytic (9 response solves, closed shell, zero
/// field, no --nn, no solvent); elsewhere from 2*3N displaced CPHF
/// polarizabilities, reason printed". Three of those four conditions are true
/// and the fourth is not: with `--nn` the CLI does not fall back, it REFUSES
/// ("--nn cannot be combined with --raman: dalpha/dR under --nn would omit the
/// d(shift)/dR chain on BOTH routes"). A user reading the help would budget for
/// a slower run and get an error instead — the same class of defect as `--beta`
/// printing an old route's number, one level up: the documentation, not the
/// code, describing something that had been replaced.
///
/// Unit tests cannot see this. There is no library call whose behaviour is
/// "what the help says"; the only way to check a help text is to run the
/// commands it describes and compare. So this test walks every branch of the
/// sentence:
///
/// * closed shell, `--efield`, and every solvent with either spin reference →
///   ANALYTIC (no fallback notice, and no dependence on `--vib-step`)
/// * iterated basis charges → the FALLBACK with its reason
/// * `--nn` → REFUSED, and the help must say so rather than promise a fallback
/// * `--vib-step` moves the fallback and not the analytic route, which is the
///   claim its own help entry makes
#[test]
fn the_raman_help_describes_the_route_the_run_takes() {
    const ITERATED_BASIS: &[(&str, &str)] = &[("DIAG_ITERATE_QVSZP_BASIS", "1")];
    let water = [(Fixture::Water.file_name(), Fixture::Water.text())];
    let radical = [(Fixture::Radical.file_name(), Fixture::Radical.text())];
    let help = help_text();
    let raman = help_block(&help, "\n  --raman ", "\n  --vib-step");
    let vib_step = help_block(&help, "\n  --vib-step ", "\n  --ir-spectrum");

    // -- the analytic path the help names --------------------------------
    let analytic = RegressionRun::new(
        "raman-analytic",
        &water,
        &[
            "--raman",
            "--dalphadr-save",
            "dalpha.txt",
            "--vib-step",
            "5e-3",
            Fixture::Water.file_name(),
        ],
    );
    analytic.succeeded();
    assert!(
        raman.contains("analytic"),
        "the help no longer names the analytic route it takes here: {raman:?}"
    );
    assert!(
        raman_fallback_reason(&analytic.stdout).is_none(),
        "closed shell, zero field, no solvent — the help calls this the analytic route and \
         the run fell back to geometry differences:\n{}",
        tail(&analytic.stdout)
    );

    // A step the analytic route does not have cannot move its answer. This is
    // `--vib-step`'s own help entry, checked rather than believed.
    let stepped = RegressionRun::new(
        "raman-analytic-step",
        &water,
        &[
            "--raman",
            "--dalphadr-save",
            "dalpha.txt",
            "--vib-step",
            "2e-2",
            Fixture::Water.file_name(),
        ],
    );
    stepped.succeeded();
    assert!(
        vib_step.contains("fallback route"),
        "the --vib-step entry no longer says which route it belongs to: {vib_step:?}"
    );
    assert_eq!(
        analytic.file("dalpha.txt"),
        stepped.file("dalpha.txt"),
        "a 4x change of --vib-step moved the analytic dalpha/dR, which by its own help \
         entry takes no step"
    );

    let biased = RegressionRun::new(
        "raman-analytic-field",
        &water,
        &[
            "--efield",
            "0.002,-0.003,0.008",
            "--raman",
            "--dalphadr-save",
            "dalpha.txt",
            Fixture::Water.file_name(),
        ],
    );
    biased.succeeded();
    assert!(
        raman_fallback_reason(&biased.stdout).is_none(),
        "{}",
        tail(&biased.stdout)
    );
    assert_ne!(biased.file("dalpha.txt"), analytic.file("dalpha.txt"));

    // -- solvents, on closed and open shells --------------------------------
    for (tag, files, fixture, solvent) in [
        ("raman-cpcm", &water, Fixture::Water, &["--cpcmx", "eps:78.4"][..]),
        ("raman-alpb-open", &radical, Fixture::Radical, &["--uhf", "1", "--alpb", "water"]),
        ("raman-cpcmx-scf", &water, Fixture::Water, &["--cpcmx", "water"]),
        (
            "raman-cpcmx-post",
            &water,
            Fixture::Water,
            &["--cpcmx", "water", "--cpcmx-mode", "post-scf"],
        ),
    ] {
        let run = |step: &str| {
            let mut args = solvent.to_vec();
            args.extend(["--raman", "--dalphadr-save", "dalpha.txt", "--vib-step", step]);
            args.push(fixture.file_name());
            let run = RegressionRun::new(&format!("{tag}-{step}"), files, &args);
            run.succeeded();
            assert!(raman_fallback_reason(&run.stdout).is_none(), "{}", tail(&run.stdout));
            let tensor = run.file("dalpha.txt");
            run.cleanup();
            tensor
        };
        let tensor = run("5e-3");
        assert_eq!(tensor, run("2e-2"), "{tag}: the analytic tensor moved with --vib-step");
        assert_ne!(tensor, analytic.file("dalpha.txt"), "{tag}: the solvent left no trace");
    }

    // -- the condition the help sends to the fallback ---------------------
    assert!(
        raman.contains("reason printed") && raman.contains("iterated"),
        "the help no longer says which reference falls back with a printed reason: {raman:?}"
    );
    for (tag, files, args, expected_in_reason) in [(
        "raman-iterated-basis",
        &water[..],
        vec![
            "--hessian-numerical",
            "--raman",
            "--dalphadr-save",
            "dalpha.txt",
            "--vib-step",
            "5e-3",
            Fixture::Water.file_name(),
        ],
        "iterated q-vSZP basis",
    )] {
        let run = RegressionRun::with_environment(tag, files, &args, ITERATED_BASIS);
        run.succeeded();
        let reason = raman_fallback_reason(&run.stdout).unwrap_or_else(|| {
            panic!(
                "`{}` is one of the cases the help sends to the displaced-polarizability \
                 route, and it printed no fallback notice at all:\n{}",
                run.command,
                tail(&run.stdout)
            )
        });
        assert!(
            reason.contains(expected_in_reason),
            "`{}` fell back for a reason that does not name {expected_in_reason:?}, so the \
             help's condition list and the code's guards have drifted apart: {reason:?}",
            run.command
        );
        // Same run, four times the step: the fallback IS a finite difference,
        // so its answer has to move. If this ever stops moving, the run is on
        // the analytic route and the notice is the thing that is now wrong.
        let mut coarse = args.clone();
        let step = coarse
            .iter()
            .position(|arg| *arg == "5e-3")
            .expect("the invocation must carry the step it varies");
        coarse[step] = "2e-2";
        let coarse = RegressionRun::with_environment(
            &format!("{tag}-coarse"),
            files,
            &coarse,
            ITERATED_BASIS,
        );
        coarse.succeeded();
        assert_ne!(
            run.file("dalpha.txt"),
            coarse.file("dalpha.txt"),
            "`{}` printed the fallback notice but a 4x change of --vib-step left dalpha/dR \
             bit-identical, so the notice does not describe the route that ran",
            run.command
        );
        run.cleanup();
        coarse.cleanup();
        // The analytic Hessian that supplies the modes by default has no
        // response of this basis; the run says which option does.
        let analytic_modes: Vec<&str> =
            args.iter().copied().filter(|arg| *arg != "--hessian-numerical").collect();
        let refused = RegressionRun::with_environment(
            &format!("{tag}-analytic-hessian"),
            files,
            &analytic_modes,
            ITERATED_BASIS,
        );
        assert_ne!(refused.code, Some(0));
        assert!(
            refused.stderr.contains("ITERATED q-vSZP basis")
                && refused.stderr.contains("--hessian-numerical"),
            "{}",
            refused.stderr
        );
        refused.cleanup();
    }

    // -- the NN-xTB route --------------------------------------------------
    //
    // `--nn --raman` differences the properties of the NN-xTB density over
    // displaced geometries. The untrained checkpoint shifts nothing, so the
    // tensor is the analytic one of plain g-xTB up to that difference's
    // `O(h^2)`; a step it ignored would mean another route ran.
    let assets = std::env::temp_dir().join(format!(
        "gxtb-cli-regression-raman-nn-assets-{}",
        std::process::id()
    ));
    write_assets(&assets);
    let checkpoint = assets.join("untrained.gxnn").display().to_string();
    let with_nn = RegressionRun::new(
        "raman-nn",
        &water,
        &[
            "--nn",
            &checkpoint,
            "--raman",
            "--ir",
            "--apt-save",
            "apt.txt",
            "--dalphadr-save",
            "dalpha.txt",
            Fixture::Water.file_name(),
        ],
    );
    with_nn.succeeded();
    let numbers = |text: &str| -> Vec<f64> {
        text.lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .flat_map(str::split_whitespace)
            .filter_map(|word| word.parse().ok())
            .collect()
    };
    let plain = RegressionRun::new(
        "raman-nn-reference",
        &water,
        &[
            "--raman",
            "--ir",
            "--apt-save",
            "apt.txt",
            "--dalphadr-save",
            "dalpha.txt",
            Fixture::Water.file_name(),
        ],
    );
    plain.succeeded();
    for (file, tolerance) in [("apt.txt", 1.0e-4), ("dalpha.txt", 5.0e-3)] {
        let (a, b) = (numbers(&with_nn.file(file)), numbers(&plain.file(file)));
        assert_eq!(a.len(), b.len(), "{file}");
        assert!(a.len() >= 27, "{file}: {} numbers", a.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < tolerance, "{file}: {x} against {y}");
        }
    }
    plain.cleanup();
    assert!(
        raman.contains("Under --nn"),
        "the --raman help must name the route `--nn --raman` takes: {raman:?}"
    );
    with_nn.cleanup();
    let _ = fs::remove_dir_all(&assets);
    analytic.cleanup();
    stepped.cleanup();
}

/// `(frequency, is_rigid_body)` for every row of the printed vibrational table.
fn vibrational_rows(stdout: &str) -> Vec<(f64, bool)> {
    let mut rows = Vec::new();
    let mut inside = false;
    for line in stdout.lines() {
        if line.starts_with("vibrational modes") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        // `  <index> <frequency> …`; the header row's first field is "mode".
        let Some(frequency) = fields
            .get(1)
            .filter(|_| {
                fields
                    .first()
                    .is_some_and(|first| first.parse::<usize>().is_ok())
            })
            .and_then(|field| field.parse::<f64>().ok())
        else {
            if !rows.is_empty() {
                break;
            }
            continue;
        };
        rows.push((frequency, line.contains("(rigid-body)")));
    }
    rows
}

/// The stick frequencies of a written IR/Raman spectrum, from its
/// `# stick K FREQ VALUE` comment lines.
fn spectrum_sticks(text: &str) -> Vec<f64> {
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            // "# stick" exactly — not the "# sticks:" column header.
            (fields.len() >= 4 && fields.first() == Some(&"#") && fields.get(1) == Some(&"stick"))
                .then(|| fields[3].parse::<f64>().ok())
                .flatten()
        })
        .collect()
}

/// The CASIDA-ROUTE MATRIX of `--td-hessian` — the one axis the pair sweep
/// cannot reach, because a pair fixes ONE value token per flag and the root
/// index is a value (`--td-hessian 1` is the lowest root; every higher root
/// needs `--td-hessian 2`).
///
/// Every combination the parser accepts is here, and each one is a RESULT:
///
/// ```text
///   restricted  TDA  singlet  root 0  ->  result
///   restricted  RPA  singlet  root 0  ->  result        (--td-full)
///   restricted  TDA  triplet  root 0  ->  result        (--td-triplets)
///   restricted  RPA  triplet  root 0  ->  result        (both)
///   restricted  TDA  singlet  root 1  ->  result        (MINRES)
///   restricted  RPA  singlet  root 1  ->  result        (paired MINRES)
///   restricted  TDA  triplet  root 1  ->  result        (MINRES)
///   restricted  RPA  triplet  root 1  ->  result        (paired MINRES)
///   open shell  TDA  root 0           ->  result        (--uhf 1)
///   open shell  RPA  root 0           ->  result        (paired UHF MINRES)
///   open shell  TDA  root 1           ->  result        (UHF MINRES)
///   open shell  RPA  root 1           ->  result        (paired UHF MINRES)
///   periodic    TDA  singlet  root 0  ->  result
///   restricted  TDA  triplet, equilibrium water -> result (shifted operator
///                                       not positive definite, MINRES)
/// ```
///
/// The restricted rows run on the DISTORTED water the library's own gates use
/// (bohr, hence `--bohr`), the last one on the sweep's equilibrium
/// `water.xyz` (`tests/excited_state_derivatives.rs` arbitrates both).
///
/// Heavy by construction: each row is a full excited-state Hessian.
#[test]
#[ignore = "14 excited-state Hessian invocations; run explicitly with --ignored"]
fn the_td_hessian_casida_matrix_is_implemented() {
    // The distorted water of `response::excited_hessian`'s own gates, in
    // BOHR — the geometry on which the triplet and higher-root Hessians are
    // arbitrated against their finite-difference references.
    const DISTORTED_WATER: &str = "3\ndistorted water (bohr)\n\
         O  0.030000  0.050000  0.100000\n\
         H  1.450000  1.100000 -0.200000\n\
         H -1.520000  1.040000  0.170000\n";
    const DISTORTED_NAME: &str = "distorted-water.xyz";

    // (tag, args before the input path) on the distorted fixture.
    let distorted: &[(&str, &[&str])] = &[
        (
            "tda-singlet-0",
            &["--bohr", "--td", "2", "--td-hessian", "1"],
        ),
        (
            "rpa-singlet-0",
            &["--bohr", "--td", "2", "--td-hessian", "1", "--td-full"],
        ),
        (
            "tda-triplet-0",
            &["--bohr", "--td", "2", "--td-hessian", "1", "--td-triplets"],
        ),
        (
            "rpa-triplet-0",
            &[
                "--bohr",
                "--td",
                "2",
                "--td-hessian",
                "1",
                "--td-full",
                "--td-triplets",
            ],
        ),
        (
            "tda-singlet-1",
            &["--bohr", "--td", "3", "--td-hessian", "2"],
        ),
        (
            "rpa-singlet-1",
            &["--bohr", "--td", "3", "--td-hessian", "2", "--td-full"],
        ),
        (
            "tda-triplet-1",
            &["--bohr", "--td", "3", "--td-hessian", "2", "--td-triplets"],
        ),
        (
            "rpa-triplet-1",
            &[
                "--bohr",
                "--td",
                "3",
                "--td-hessian",
                "2",
                "--td-full",
                "--td-triplets",
            ],
        ),
    ];
    // (tag, fixture, args) on the sweep's own fixtures.
    let fixtures: &[(&str, Fixture, &[&str])] = &[
        (
            "uhf-tda-0",
            Fixture::Radical,
            &["--td", "2", "--td-hessian", "1"],
        ),
        (
            "uhf-rpa-0",
            Fixture::Radical,
            &["--td", "2", "--td-hessian", "1", "--td-full"],
        ),
        (
            "uhf-tda-1",
            Fixture::Radical,
            &["--td", "3", "--td-hessian", "2"],
        ),
        (
            "uhf-rpa-1",
            Fixture::Radical,
            &["--td", "3", "--td-hessian", "2", "--td-full"],
        ),
        (
            "periodic",
            Fixture::Cell,
            &["--td", "2", "--td-hessian", "1"],
        ),
        (
            "equilibrium-triplet",
            Fixture::Water,
            &["--td", "2", "--td-hessian", "1", "--td-triplets"],
        ),
    ];

    let verdict = |tag: &str, run: &RegressionRun| {
        run.succeeded();
        assert!(
            run.stdout.contains("excited-state analytic Hessian"),
            "`{}` exited 0 without printing an excited-state Hessian:\n{}",
            run.command,
            tail(&run.stdout)
        );
        eprintln!("the excited-state Hessian CLI matrix {tag}: result");
    };

    for (tag, flags) in distorted {
        let mut args: Vec<&str> = flags.to_vec();
        args.push(DISTORTED_NAME);
        let run = RegressionRun::new(
            &format!("td-hessian-{tag}"),
            &[(DISTORTED_NAME, DISTORTED_WATER)],
            &args,
        );
        verdict(tag, &run);
        run.cleanup();
    }
    for (tag, fixture, flags) in fixtures {
        // The radical carries `--uhf 1` exactly as the sweep gives it.
        let mut args: Vec<&str> = fixture.base_args().to_vec();
        args.extend_from_slice(flags);
        args.push(fixture.file_name());
        let run = RegressionRun::new(
            &format!("td-hessian-{tag}"),
            &[(fixture.file_name(), fixture.text())],
            &args,
        );
        verdict(tag, &run);
        run.cleanup();
    }
}

/// The default tier: every cheap flag alone on all four fixtures, and every
/// cheap pair once.
/// Every flag alone, on a molecule: it is refused by name or it changes the
/// report. A flag that leaves the report as it was is one the run ignored
/// without a word.
#[test]
fn no_flag_alone_is_ignored_silently() {
    // The values of these in the table are those of the plain run, or change the
    // path of the SCF and not what it prints.
    const DEFAULTS: &[&str] = &[
        "--angstrom",
        "--params",
        "--charge",
        "--uhf",
        "--multiplicity",
        "--multipole-rank",
        "--set-param",
        "--scale-term",
        "--scf-max-cycles",
        "--scf-energy-tol",
        "--scf-residual-tol",
    ];
    let root = std::env::temp_dir().join(format!("gxtb-cli-matrix-alone-{}", std::process::id()));
    let assets = root.join("assets");
    write_assets(&assets);
    let report = |flags: &[&Flag]| -> Option<String> {
        let invocation = build(flags, Fixture::Water, &assets);
        let place = root.join(flags.first().map_or("none", |flag| flag.name));
        fs::create_dir_all(&place).expect("run folder");
        fs::write(
            place.join(invocation.fixture.file_name()),
            invocation.fixture.text(),
        )
        .expect("write the fixture");
        let output = Command::new(binary())
            .args(&invocation.args)
            .current_dir(&place)
            .env("GXTB_PARAMS", PARAMS)
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .expect("run");
        output.status.success().then(|| {
            format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
        })
    };
    let plain = report(&[]).expect("the plain run");
    assert_eq!(
        report(&[]).as_deref(),
        Some(plain.as_str()),
        "the report repeats"
    );
    let candidates: Vec<&Flag> = FLAGS
        .iter()
        .filter(|flag| flag.cost == Cost::Cheap && !DEFAULTS.contains(&flag.name))
        .collect();
    let next = AtomicUsize::new(0);
    let ignored = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(flag) = candidates.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if report(&[flag]).as_ref() == Some(&plain) {
                        ignored.lock().expect("list").push(flag.name);
                    }
                }
            });
        }
    });
    let _ = fs::remove_dir_all(&root);
    let ignored = ignored.into_inner().expect("list");
    assert!(ignored.is_empty(), "ignored without a word: {ignored:?}");
}

#[test]
fn matrix_default_tier() {
    sweep(Cost::Cheap, CHEAP_TIMEOUT);
}

/// The heavy tier: the seven multi-minute drivers, alone and against the flags
/// that configure them.
#[test]
#[ignore = "71 invocations, 2683 s of serial work (317 s wall at GXTB_CLI_MATRIX_JOBS=12); \
            run explicitly with --ignored. Measured on the 7 A two-atom cell: --elastic 4 s, \
            --phonons 21 s, --toec 30 s, --gruneisen 54 s, --foec 103 s, --cubic-fc 188 s, \
            --cell-opt 63 s to its refusal; plus the SLOW_PAIRS (--nn driving --opt) at \
            180-215 s each, which is why they are not in the default tier"]
fn heavy_tier() {
    println!("heavy tier cost: {HEAVY_COST}");
    sweep(Cost::Heavy, HEAVY_TIMEOUT);
}

// ---------------------------------------------------------------------------
// Source scanning
// ---------------------------------------------------------------------------

/// Every flag of every `"--flag" => …` or `"--a" | "--b" => …` arm of the
/// parser's match, from the source itself.
fn parser_flags() -> BTreeSet<&'static str> {
    let mut out = BTreeSet::new();
    let mut lines = CLI_SOURCE.lines().peekable();
    while let Some(line) = lines.next() {
        let mut rest = line.trim_start();
        let mut names = Vec::new();
        // A run of `"--name"` literals joined by `|`, then `=>`.
        loop {
            let Some(body) = rest.strip_prefix('"') else {
                break;
            };
            let Some(end) = body.find('"') else {
                break;
            };
            let name = &body[..end];
            if !name.starts_with("--") {
                break;
            }
            names.push(name);
            rest = body[end + 1..].trim_start();
            if rest.is_empty() {
                if let Some(next) = lines.next_if(|line| line.trim_start().starts_with(['|', '=']))
                {
                    rest = next.trim_start();
                }
            }
            match rest.strip_prefix('|') {
                Some(next) => {
                    rest = next.trim_start();
                    if rest.is_empty() {
                        if let Some(next_line) =
                            lines.next_if(|line| line.trim_start().starts_with("\"--"))
                        {
                            rest = next_line.trim_start();
                        }
                    }
                }
                None => break,
            }
        }
        if !names.is_empty() && rest.starts_with("=>") {
            out.extend(names);
        }
    }
    out
}

/// Every `--flag` token the help text mentions.
fn usage_flags() -> BTreeSet<&'static str> {
    let body = include_str!("../src/cli/usage.rs");
    let mut out = BTreeSet::new();
    let bytes = body.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'-' && bytes[i + 1] == b'-' {
            let mut j = i + 2;
            while j < bytes.len()
                && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'-')
            {
                j += 1;
            }
            if j > i + 2 {
                out.insert(&body[i..j]);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}
