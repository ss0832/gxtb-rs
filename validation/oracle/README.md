# Oracle data: independent g-xTB references for `gxtb-rs`

Every reference this repository holds from an independent g-xTB
implementation lives under this directory, together with the programs that
generate, regenerate and compare it. The consumers are the test suite
(`tests/oracle_energies.rs`, `tests/bitparity_snapshots.rs`,
`tests/multi_case_inputs.rs`, `tests/streamed_molecular_gradient.rs`,
`tests/test_official_oracle_comparison.py` and unit tests under `src/`).

## Layout

| path | what it is |
|---|---|
| `structures/`, `energies.csv` | 170 deliberately non-equilibrium structures and their energy manifest: [the distorted-structure energy oracle](#distorted-structure-energy-oracle) |
| `parity_cases/` | small to large molecular inputs, many with the official program's `.engrad` energy and gradient: [parity cases](#parity-cases) |
| `official-v2.0.1/` | official g-xTB v2.0.1 records (energy terms, gradients, charges, dipoles, optimized geometries) for 160 molecules and the 170 distorted structures: [official comparison](#official-g-xtb-v201-comparison) |
| `tools/scripts/` | generators, runners and summaries for all of the above: [scripts](#scripts) |

`data/water.xyz` stays in `data/` as the sample input of the documentation;
its official energy and gradient are `parity_cases/water.engrad`, next to an
identical copy of the geometry (`parity_cases/water.xyz`), so every oracle
pair here is self-contained.

## Cartesian gradients against re-converged energies

[Cartesian gradient differences](cartesian-gradient-energy-differences.tsv)
contain the six Cartesian components of restricted H₂ and the six of the
same atoms in a skew Gamma cell. Positions in bohr are (0, 0, 0) and
(1.26, 0.28, 0.53). The cell vectors are (11, 0, 0), (0.8, 12, 0) and
(0.3, 0.5, 13) bohr. Each displaced energy has its own converged SCF.
The four centered steps are 0.004, 0.002, 0.001 and 0.0005 bohr.
The reference uses Richardson extrapolation of the two smallest steps.
The SCF thresholds are 1e−12 hartree for energy, 1e−11 for density
and 1e−10 for the residual. This exercise checks differential consistency
within g-xTB. The finite-difference construction follows [Richardson
(1911)](https://doi.org/10.1098/rsta.1911.0009).

## ROKS Hessian against re-converged gradients

[ROKS Hessian differences](roks-hessian-gradient-differences.tsv) contain
all 81 Cartesian elements for triplet methylene. Positions in angstrom
are C (0, 0, 0), H (0, 0.9953, 0.4128) and H (0.05, −0.9953, 0.4128).
The ASE Hessian report uses the analytic ROKS reference and reports
eV/angstrom². The table converts it to hartree/bohr² for comparison.
The gradient at each displacement uses its own converged ROKS reference.
The centered steps are 0.01, 0.005, 0.0025 and 0.00125 bohr. The two
smallest steps give the Richardson reference. The maximum absolute
discrepancy is 3.766e−9 hartree/bohr².

## Magnetizability of an electric-field reference

[Magnetizability differences](magnetizability-electric-reference.tsv)
give all nine components for distorted gas-phase water in the zero-field
reference and with an applied electric field of (0.02, −0.01, 0.013) atomic
units. Positions in bohr are O (0.03, 0.05, 0.10), H (1.45, 1.10, −0.20)
and H (−1.52, 1.04, 0.17). The finite magnetic field comparison solves
the complex SCF at each signed field in the Cartesian and mixed stencils.
Magnetic steps are 1.6, 0.8, 0.4 and 0.2 Gaussian atomic units. The two smallest
steps give the Richardson reference. The largest absolute discrepancy
at the finite electric field is 2.901e−13 in atomic units.

## Distorted-structure energy oracle

_Energy oracle: `gxtb-rs` total energies against an independent g-xTB_

`structures/` holds 170 deliberately non-equilibrium structures. References
come from official g-xTB v2.0.1 (preliminary), via xtb 6.7.1, recorded with
commands and provenance in `energies.csv` and
[`official-v2.0.1/distorted/`](official-v2.0.1/distorted/).

As of 2026-09-27, **167 structures have converged official references**.
`A079_AuCl`, `A096_CmCl3`, and `A099_EsCl3` did not converge in the official
program (250 cycles, including the default-accuracy retry). Their reference
columns remain empty. They are **reference unavailable / excluded from
comparison**, not failed gxtb-rs predictions and not passes. Each JSON records
the reason. Do not substitute unconverged energies or loosen a tolerance to
turn unavailable references into results.

The energy gate compares 167 references at the unchanged 1e-6 Eh bar. 165
rows are same-state comparisons and agree. The other two are reported in
their own sections of the test output (decision 2026-09-27), not dropped:

* **Official state ambiguous** — `B020_C2H4_twist90`. The official program
  converges to different restricted solutions depending on its OpenMP thread
  count: -78.376037136618 Eh at 2 threads (the recorded reference) and
  -78.410284576604 Eh at 1 thread and in some 4-thread runs
  ([`official-v2.0.1/thread_audit.json`](official-v2.0.1/thread_audit.json):
  165 of 170 rows give the same result at 1, 2 and 4 threads). The row must
  match one of the observed official states at the same 1e-6 Eh bar; gxtb-rs
  matches the second to 5.5e-8 Eh.
* **Different SCF solutions** — `A094_PuF6` (an open-shell f system with
  near-degenerate configurations). The two programs converge to different
  UHF solutions of the same charge and multiplicity; the test prints both
  energies side by side and requires convergence, and scores neither as
  agreement nor as disagreement. `A098_CfCl3` was listed here too: its
  default SCF does not converge, and since the retry with a direct minimiser
  also runs with the degenerate shell kept, it reaches the reference
  program's state (4.9e-8 Eh) and is scored with the others.

The comparison runs with `settle_degenerate_shell = false`
(`--keep-degenerate-state`), so it compares the state each program's SCF
reaches. With the default settling, some open-shell rows reach a lower state
than the reference program (NdCl3 -0.129 Eh, FmCl3 -3.1e-3 Eh, PmCl3, DyCl3,
HoCl3 about -1.5e-3 Eh, CuCl2 -6.4e-4 Eh, PrCl3 and the benzene cation about
-6e-5 Eh); with it kept, those rows agree within 2e-7 Eh.

### Layout

| path | what it is | who writes it |
|---|---|---|
| `structures/*.xyz` | 170 extended-XYZ geometries, Angstrom, with `charge=` and `multiplicity=` in the comment line | `validation/oracle/scripts/make_oracle_structures.py` |
| `energies.csv` | one row per structure: identity, our energy, the oracle energy and its provenance | generator (metadata) + `validation/oracle/scripts/oracle_run.rs` (our columns) + a human (the `reference_*` columns) |
| `README.md` | this file | a human |

The consumer is `tests/oracle_energies.rs`.

### The structure set

170 structures in four tiers. **Not one of them is a relaxed minimum** — that
is the point. A test set of equilibrium geometries exercises the region every
parameter was fitted in and can miss a term that is simply absent, or carries
the wrong sign, away from it.

| tier | count | what it probes |
|---|---:|---|
| A | 103 | one structure per element `Z = 1..103`, each with its bonds scaled by a factor in ±10–25 % of a nominal reference length |
| B | 40 | familiar closed-shell molecules distorted: compressed and stretched bonds, bent angles, twisted dihedrals, bonds approaching dissociation |
| C | 14 | cations, anions and radicals — the unrestricted path and the charge channels |
| D | 13 | intermolecular pairs at several separations — dispersion and the AES multipoles |

**Element coverage is `Z = 1..103`.** The old 86-element ceiling belonged to
an unused D4 EN-charge path, not the production EEQ-BC single-point route.
The manifest and its coverage test include all 103 supported elements.

**Tier A distortions** cycle deterministically through
`+18 %, −12 %, +22 %, −15 %, +12 %, −20 %` by table position, so the tier is a
distortion probe as well as a coverage probe and no element sits at a length
anyone could mistake for an equilibrium value. Rn is forced to −20 % because
its structure is a rare-gas pair, where a *stretch* would probe nothing.

**Charges and multiplicities are explicit on every structure and are checked
against the electron count the crate itself derives.** The generator sums
`ps_reference_occ` over each element's shells — exactly what
`integrals::basis::generated_electron_count` does — and refuses to write a
structure whose declared multiplicity has the wrong parity. That check matters
more than it looks: the g-xTB valence count is *not* the group number.
Zn/Cd/Hg carry a filled d shell in the core and contribute 2 electrons, while
Ce–Lu carry an **explicit f shell** and contribute 4–17, which is why the
lanthanide trichlorides in Tier A are high-spin `LnCl3` with multiplicities
running 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1 across the series rather than
all singlets.

The spin state of each Tier A species is recorded in its `note` column
(`d0 singlet`, `d5 high spin`, `X2Pi`, …). Transition metals use halides and
oxides in unambiguous oxidation states — `d0`/`d10` closed shells, weak-field
`MCl2` high spins, low-spin `d6` for Rh(III)/Ir(III), square-planar `d8` for
Pd(II)/Pt(II) — rather than monohydride diatomics whose ground terms are a
literature argument in their own right.

Reference bond lengths are **nominal**: experimental `r_e` where it is well
established, otherwise interpolated within a group. They only set the scale
the distortion multiplies; nothing in this set claims to be a minimum.

### Regenerating our own column

```sh
# 1. structures + manifest metadata (idempotent; preserves any filled-in
#    energies and reference values keyed by row id)
python3 validation/oracle/scripts/make_oracle_structures.py

# 2. our energies -- fills gxtb_rs_energy_eh, gxtb_rs_converged, gxtb_rs_error
cargo run --release --example oracle_run

#    a subset, or a dry run that computes but does not write:
cargo run --release --example oracle_run -- --filter A0
cargo run --release --example oracle_run -- --dry-run
```

`oracle_run` owns exactly three columns and copies every other field through
unchanged. **It never writes the `reference_*` columns.**

### Filling the reference column

This is the one remaining step, and it needs a program this repository does
not contain and this environment does not have: a build of **xtb carrying
g-xTB** (the "xtb-bleed" bleeding-edge branch), or the standalone `gxtb`
program. Nothing here can produce those numbers, and nothing here should
invent them.

For each row, run the oracle on the structure the `file` column names and copy
the **total energy in Hartree** into `reference_energy_eh`:

```sh
# per structure, from the repository root
xtb --gxtb --chrg <charge> --uhf <multiplicity - 1> \
    validation/oracle/structures/<id>.xyz > /tmp/<id>.out
grep -i 'TOTAL ENERGY' /tmp/<id>.out
```

`--uhf` takes the number of **unpaired electrons**, i.e. `multiplicity − 1`,
not the multiplicity. The `.xyz` files carry `charge=` and `multiplicity=` in
their comment line, which this crate's parser reads (`parse_xyz_metadata` in
`src/molecule.rs`) but `xtb` does not, so both have to be passed on the
command line. Coordinates are Angstrom.

A loop over the whole set, once a binary exists:

```sh
while IFS=, read -r id file formula charge mult rest; do
  case "$id" in '#'*|id) continue;; esac
  xtb --gxtb --chrg "$charge" --uhf "$((mult - 1))" \
      "validation/oracle/$file" > "runs/$id.out" 2>&1
done < validation/oracle/energies.csv
```

then transcribe the total energies into the CSV.

#### Every reference number needs its provenance

`reference_energy_eh` may not be filled alone. The four columns beside it are
mandatory whenever it is non-empty, and `tests/oracle_energies.rs` fails the
suite if any of them is blank:

| column | example |
|---|---|
| `reference_program` | `xtb` |
| `reference_version` | `6.7.1 (g-xTB branch, commit abc1234)` |
| `reference_command` | `xtb --gxtb --chrg 0 --uhf 0 A001_H2.xyz` |
| `reference_date` | `2026-09-14` |

A bare number with no program, version, command and date behind it is not an
oracle value; it is an assertion, and six months from now nobody will be able
to tell which.

#### Why storing these numbers is fine

`energies.csv` will hold **numerical outputs** — one total energy per
structure — recorded solely so that an independent re-implementation can be
checked against them. No source file, parameter table or binary from the
reference program is vendored into this repository, and the numbers cannot
substitute for it: they are 153 floats for 153 specific geometries. That is
the same footing on which any implementation quotes a reference value, and it
is why storing the numbers is acceptable where copying the code would not be.
The provenance columns exist so that this stays visible in the file itself.

The same convention is repeated in the `#` comment block at the top of
`energies.csv`, so a reader who opens only that file still finds it.

### The gate

```sh
cargo test --release --test oracle_energies
cargo test --release --test oracle_energies -- --nocapture   # see the counts
```

Four tests:

* **`manifest_is_well_formed`** — the CSV parses (RFC4180 quoting included),
  its header is exactly the expected columns, ids are unique, every declared
  structure file exists and parses, the manifest's formula/charge/multiplicity
  agree with the `.xyz`, no element exceeds `Z = 86`, and the manifest and
  `structures/` describe the same set with nothing orphaned on either side.
  It also enforces the provenance rule in both directions: a reference energy
  without provenance fails, and provenance without a reference energy fails.
* **`tier_a_covers_every_supported_element`** — Tier A carries exactly one
  structure per element `Z = 1..86`, and each one really contains its focus
  element. "Covers every element" is checked, not asserted in prose.
* **`sampled_rows_reproduce_their_stored_energy`** — re-runs four rows and
  checks them against the `gxtb_rs_energy_eh` in the CSV, so the manifest's own
  column cannot go stale unnoticed. `GXTB_ORACLE_SELFCHECK=1` widens this to
  every row (a full sweep; slow).
* **`energies_agree_with_the_oracle`** — the comparison. Rows with an empty
  `reference_energy_eh` are **skipped and counted**, and the count is printed
  with an explicit "nothing was compared" banner. Rows that have one are run
  and compared against `TOLERANCE_EH`, and the worst deviation over all
  compared rows is printed.

#### The tolerance is not chosen yet

`TOLERANCE_EH` in `tests/oracle_energies.rs` is a **placeholder**. It cannot be
calibrated before the first oracle values exist, and picking it from what this
crate currently produces would make the comparison circular. The test prints
the worst deviation and the ten largest, so the calibration is a measurement:
run the suite, read the number, set the constant, and record in the constant's
doc comment which oracle version and which structures set it.

Expect it to become a per-tier table. A rare-gas pair at 5 Å and a lanthanide
trichloride at −15 % of its bond length do not deserve the same absolute
window, and a single loose number that both pass would be a tolerance that
tests neither.

## Parity cases

`parity_cases/` holds the inputs for cross-checking `gxtb-rs` results against
the reference g-xTB program, case by case. All coordinates are in Angstrom.
These files are intended for single-point diagnostics and trace collection,
not as optimized reference geometries. Where the official program's output
was recorded, a `<name>.engrad` (energy and Cartesian gradient) sits next to
the `<name>.xyz`.

`uranium_tetrachloride` (triplet) converges slowly: with the degenerate
shell kept, the default mixer does not converge in 500 cycles; the retry
with a direct minimiser reaches -3.6e-5 Eh against the official energy, the
default mixer given 3000 cycles -3.0e-5 Eh, and a tightly converged direct
minimisation a state 9.2e-3 Eh lower. Which of these is the official
solution has not been settled.

The original small set of non-water inputs:

- `phosphine.xyz`: PH3, trigonal pyramidal
- `borane.xyz`: BH3, trigonal planar
- `methane.xyz`: CH4, tetrahedral
- `ethane.xyz`: C2H6, staggered
- `benzene.xyz`: C6H6, near-planar aromatic ring
- `ferrocene.xyz`: Fe(C5H5)2, transition-metal sandwich complex. The
  geometry is compressed (C-H 0.529 Å, Fe-C 1.18 Å; it looks like a unit
  conversion applied twice), and its `.engrad` holds the official energy at
  that same geometry. The SCF has several solutions there: the default
  state of gxtb-rs lies 0.49 Eh below the official one (-1629.9777 against
  -1629.4902 Eh), and whether gxtb-rs reaches the official solution has not
  been checked. The ferrocene of the official records at a normal geometry
  (`official-v2.0.1`, `om29_ferrocene`) agrees within 2.7e-7 Eh.
- `cucl.xyz`: neutral CuCl diatomic
- `uranium_hexafluoride.xyz`: neutral UF6 octahedral

The subdirectories and their generators (in `tools/scripts/`):

| subdirectory | contents | generator |
|---|---|---|
| `charged/` | cations and anions (ammonium, hydronium, hydroxide, formate, nitrate) | hand-written |
| `metallocenes/` | open-shell 3d metallocenes | hand-written |
| `extended/` | idealized small molecules, several deliberately stretched a few percent | `make_extended_cases.py` |
| `qa/` | 4p/5p main group, alkaline earths, 4d/5d metals and a distorted low-symmetry case | `make_qa_cases.py` |
| `large/` | 50+ atom geometries: water cluster, octadecane, C60 | `make_large_cases.py` |
| `noneq/`, `noneq2/`, `noneq3/` | non-equilibrium (distorted) geometries of 20+ atoms, each set along different distortion vectors | `make_noneq_cases.py`, `make_noneq2_cases.py`, `make_noneq3_cases.py` |

`run_energy_parity.py` and `run_grad_parity.py` run every listed case through
both programs and compare total energies and every gradient component;
`summarize_grad_runs.py` and `inspect_grad_case.py` read the artifacts they
leave; `fd_check.py` separates a gradient defect from finite-difference noise
by comparing `gxtb-rs` finite differences, `gxtb-rs` analytic gradients and
official finite differences.

## Official g-xTB v2.0.1 comparison

`official-v2.0.1/` holds records of the official program (xtb 6.7.1
`--gxtb`, g-xTB v2.0.1 preliminary), written by `tools/scripts/oracle160.py` and
`tools/scripts/oracle_distorted.py`:

| path | contents |
|---|---|
| `drug/`, `organometallic/`, `noncovalent/` | 60 drug molecules, 60 organometallic complexes and 40 non-covalent complexes: input geometry, optimized geometry and one JSON record per system (per-term energies, gradients, charges and dipole at both geometries) |
| `pubchem/` | the PubChem 3D conformers (SDF, with the CID each resolved to) of the drugs and of the monomers the non-covalent complexes are assembled from |
| `distorted/` | one JSON record per structure of `structures/`, the source of the `reference_*` columns of `energies.csv`; a row the official program could not converge records why |
| `manifest.json` | the 160 molecules: identity, set, charge, unpaired electrons, source |
| `comparison.json` | `gxtb-rs` against the records at both geometries, per energy term, with the acceptance bars |
| `thread_audit.json` | the official program's results at 1, 2 and 4 OpenMP threads (the thread-count dependence described above) |

Organometallic inputs come from idealized coordination templates, because
PubChem has no 3D conformers for metal complexes; non-covalent complexes are
built by placing PubChem monomers. The official program prints four energy
terms (core increment, dispersion, electronic energy and total); `gxtb-rs`
prints finer terms, and its electronic energy is total − increment −
dispersion. `tools/scripts/summarize_official_comparison.py` prints the per-set
worst deviations of `comparison.json` as markdown.

## Scripts

| script | what it does |
|---|---|
| `make_oracle_structures.py` | writes `structures/` and the metadata columns of `energies.csv` |
| `oracle_run.rs` | fills the `gxtb_rs_*` columns of `energies.csv` (`cargo run --release --example oracle_run`); `tests/oracle_energies.rs` includes it by path |
| `oracle_distorted.py` | official single points on `structures/`, filling `official-v2.0.1/distorted/` and the `reference_*` columns |
| `oracle160.py` | fetch, build, run and compare the 160-molecule official set |
| `summarize_official_comparison.py` | per-set worst deviations of `official-v2.0.1/comparison.json` |
| `make_extended_cases.py`, `make_qa_cases.py`, `make_large_cases.py`, `make_noneq_cases.py`, `make_noneq2_cases.py`, `make_noneq3_cases.py` | generate the `parity_cases/` subdirectories |
| `run_energy_parity.py`, `run_grad_parity.py`, `summarize_grad_runs.py`, `inspect_grad_case.py`, `fd_check.py` | run and inspect the energy/gradient parity against the official program |

Each Python script locates the repository root from its own path, so it can
be run from any directory.
