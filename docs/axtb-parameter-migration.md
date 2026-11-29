# Parameter source migration for gxtb-rs 0.4.9

Date: 2026-11-27. Status: v0.4.9 source release prepared from gxtb-rs 0.4.8.
Parameter reconstruction, independent integrity checks and Python packaging
checks have been run. Rust calculation tests and wheel/sdist builds remain
unexecuted because this environment has no Rust toolchain. Existing numerical
references and tolerances are unchanged.

This page records the **0.4.9 parameter migration**. Version **0.4.10**
retains its numerical tables and adds a
[license and code-provenance review](license-and-code-provenance-review.md),
with corrections to source and permission explanations and the provenance
wording checks. The file counts, comparisons and validation results below
describe the 0.4.9 migration; they are not claims of a new runtime test run
or unchanged comment bytes in 0.4.10.

## Result and scope

The 21 baseline `data/parameters/*.tsv` files are regenerated from pinned
public axtb and DFT-D4 source snapshots, with six locally defined mathematical
tables. A pinned xtb snapshot supplies an additional independent comparison.
All original parameter arrays are retained; the former extracted TSVs are
comparison evidence and are never inputs to generation. The converter does
not execute an upstream engine or the original g-xTB binary.

| Item | Final result |
| --- | --- |
| Baseline TSV files | 21 |
| Original and generated arrays | 151 |
| Original and generated stored values | 83,415 |
| Arrays generated from axtb 0.2.0 | 136 |
| Local mathematical index arrays | 6 |
| Arrays generated from DFT-D4 4.3.1 | 9 |
| Arrays checked against explicit xtb 6.8.0 values | 7; 1,623 shared values |
| Arrays bit-identical to the original 0.4.8 archive | 148 |
| Changed values | 568 across three arrays |
| Added or omitted arrays | 0 |

Wheels package the canonical tree directly under `gxtb_rs/data/parameters/`.
All 414 Rust source files under `src/` and the 125 existing solvation files
remain unchanged. No axtb calculation crate or Python runtime dependency has
been added. This source migration does not extend the axtb license evidence
to solvation or training data.

The final comparison is
[`v0.4.9-comparison.json`](../validation/parameters/v0.4.9-comparison.json).
The earlier
[`axtb-0.2.0-comparison.json`](../validation/parameters/axtb-0.2.0-comparison.json)
is retained only as a historical record of the intermediate axtb-only
conversion, which had 142 arrays. Its omissions are not the final 0.4.9
inventory.

## Source identity and permission

Three unmodified source subsets are retained for offline reconstruction and
review. Each lock fixes individual file hashes as well as the supplied
archive's hash and ZIP-comment commit.

| Source | Role | Locked subset | Lock |
| --- | --- | --- | --- |
| [axtb 0.2.0](https://github.com/atomsforhumanity/axtb) | g-xTB 2.0.1 baseline tables and source definitions | 20 files | [`upstream.lock.json`](../tools/scripts/axtb_import/upstream.lock.json) |
| [DFT-D4 4.3.1](https://github.com/dftd4/dftd4) | Nine D4 reference arrays omitted by axtb's generator | 9 files | [`dftd4.lock.json`](../tools/scripts/axtb_import/dftd4.lock.json) |
| [xtb 6.8.0](https://github.com/grimme-lab/xtb) | Independent comparison of seven shared D4 arrays | 7 files | [`xtb.lock.json`](../tools/scripts/axtb_import/xtb.lock.json) |

The supplied archives are identified by these SHA-256 digests:

```text
axtb-0.2.0.zip
4901400a804eda3b579011942f3f680b452bc6becf62e91432ac323402f770ad

dftd4-4.3.1.zip
af4d793843086864a8482f2af2bff9c75e815b27d8c87744a5693d8f2a2a9bd6

xtb-6.8.0.zip
bd47b069b346ab32559f3f36fdace58257c66b768d8ce822a7abbfc91abdaf2a
```

The axtb and xtb ZIP comments declare commits
`65d0f64a9a8211f73b0738ff908b7a414975f50b` and
`4b8c987066c7e9bd0c2b727ce026fb9a581c273a`, respectively. Their live remote
Git tags were not independently verified. The DFT-D4 ZIP declares
`1107ea7c7c2131719e306fd57a5f4a1579e2577e`; its `1107ea7c` revision is also
named by axtb's `crates/d4/scripts/gen_tables.py`, and the official v4.3.1
release identifies the same revision. Archive hashes identify the exact
input bytes independently of those revision labels.

The axtb archive's `LICENSE` and `NOTICE` explicitly cover its embedded g-xTB
parameters under LGPL-3.0-or-later and record permission given by Thomas
Froitzheim and Stefan Grimme on 13 November 2026. DFT-D4 and xtb declare
LGPL-3.0-or-later in their source and project notices. gxtb-rs retains
GPL-3.0-or-later. Original upstream files preserve their notices; converted
tables are distributed as part of gxtb-rs. Full evidence, credits and license
texts are retained in [`PARAMETER_NOTICES.md`](../PARAMETER_NOTICES.md) and
the corresponding directories under `third_party/licenses/` in the checkout.

Development of gxtb-rs included independent binary analysis and numerical
comparisons. Replacing the distributed parameter data with reproducible,
identified public sources preserves that history; it does not establish a
clean-room origin for the entire implementation. The retained axtb generation
scripts and specification describe the binary-derived origin of its g-xTB
2.0.1 parameter tables. This migration does
not assert that the original g-xTB 2.0.1 implementation's complete source
has been published, or that gxtb-rs is an official or endorsed implementation.

## Reproducible conversion

For the complete current release, use `python3 tools/scripts/parameters.py --check`
or `--write`. That common entry point includes all 21 baseline and 125
solvation files, the unified manifest and embedded-array checks. The wheel
build takes all parameter assets from that verified directory. The commands below retain the independently testable
baseline-only conversion interface used for the historical migration.


`tools/scripts/import_axtb_parameters.py` requires Python 3.10+ and only its
standard library. The independent tests require Python 3.11+ for `tomllib`.
The ordinary Python package retains its existing Python 3.9 minimum; the
converter is a maintainer tool and is not run by the calculation API.

```bash
# Verify all source hashes, canonical generated TSVs and provenance.
python3 tools/scripts/import_axtb_parameters.py --check

# Reconstruct into an empty directory, without reading the old TSVs.
python3 tools/scripts/import_axtb_parameters.py --output /tmp/axtb-parameters

# Deliberately regenerate the two bundled baseline trees.
python3 tools/scripts/import_axtb_parameters.py --write

# Compare a separately retained original directory; comparison data never
# supplies the generated values.
python3 tools/scripts/import_axtb_parameters.py --output /tmp/axtb-parameters \
  --compare /path/to/original/data/parameters --report /tmp/comparison.json

# Run independent integrity, isolation and failure-path tests.
python3 -m unittest discover -s tests -p test_axtb_parameter_import.py -v

# Run the standalone Python packaging checks.
python3 python/test_packaging.py
```

The defaults are `third_party/vendor/axtb-0.2.0/`, `third_party/vendor/xtb-6.8.0/` and
`third_party/vendor/dftd4-4.3.1/`. The options `--upstream DIR`, `--xtb-upstream DIR`
and `--dftd4-upstream DIR` can point to complete checkouts or source subsets,
but every pinned file must match its lock. No upstream generator is executed.

Missing or modified sources, duplicate arrays, shape/type mismatches,
unexpected output arrays, inconsistent reference layouts, differing shared
xtb values and unreviewed numerical hashes cause failure before output is
written. A future upstream update requires a reviewed source lock and a
review of its mapping and numerical differences.

[`schema.json`](../tools/scripts/axtb_import/schema.json) fixes the typed interface,
original numerical digests and reviewed output digests. Digests encode
little-endian IEEE-754 binary64 or signed int32 values and preserve signed
zero. TSV values use round-trip decimal representations, so formatting
changes alone are not numerical changes. The generated
[`provenance.json`](../data/parameters/provenance.json) records each source
path, symbol, hash, transformation, output digest and generator-file digest,
as well as explicit-source coverage and padding decisions.

## Mapping decisions

| Tables | Direct source or transformation |
| --- | --- |
| Element, H0, ACP, charge, exchange, repulsion, AES, spin | Four axtb JSON files in `crates/gxtb/tests/reference_v2/params/` |
| Complete q-vSZP basis | `hamiltonian.json/qvszp`; flatten `[Z-1][shell][primitive]` |
| Onsite exchange and packed angular indices | `exchange.json`; preserve 1,030 entries and generate two zero padding slots |
| Spin coupling matrix | `electrostatics_spin.json`; 103 elements × 10 packed shell pairs |
| revD4 polarizabilities, weights, primary references and globals | `classical_disp.json`, preserving the documented Fortran storage order |
| GFN2 / EEQ reference charges and secondary reference data | axtb `crates/d4/src/data.rs` |
| DFT/GFF/PBC/EEQ-BC reference charges and `seccnd3` | DFT-D4 `src/dftd4/reference.inc`, with declarations in `reference.f90` |
| Pair vdW radii | `v1_1.rs::VDW_RAD_PACKED` × the source CODATA 2018 Angstrom-to-bohr factor |
| D4 elemental and erf constants | axtb `base/src/elements.rs`, `d4/src/ncoord.rs`, `base/src/ncoord.rs` |
| H0 polynomial radii | axtb `Model::h0_rad`, preserving multiplication/division order and H/F/Ne overrides |
| Double factorials | Independent `(2*l-1)!!` generation checked against `base/src/math.rs::DFACTORIAL` |
| Six integral index tables | Local Cartesian monomial ordering and combinatorial formulas in `basis.py` |

The full basis JSON is necessary: the filtered basis used by axtb's compiled
implementation omits zero-reference polarization shells. The JSON retains
all four shell slots and twelve primitive slots, including those needed by
gxtb-rs's existing parameter interface. The complete interface is preserved.

Some historical TSV names do not describe their actual stored quantity.
`d4srev_kcn` continues to store `alp=16`, `d4srev_ncoord_cutoff` stores the CN
steepness `7.5`, and `repulsion_ncoord_cutoff` stores the CN steepness `2.068`.
Their provenance records the actual source fields; these values have not
been reinterpreted as physical distance cutoffs.

## Restored D4 arrays and source coverage

All nine arrays initially omitted by axtb's D4 table generator are present
in the final distribution:

| Arrays | Role | Comparison with original 0.4.8 data |
| --- | --- | --- |
| `dftq`, `dfth` | Optional diagnostic reference charges | Bit-identical |
| `gffq`, `gffh` | Optional diagnostic reference charges | Bit-identical |
| `pbcq`, `pbch` | Optional diagnostic reference charges | Bit-identical |
| `eeqbcq`, `eeqbch` | Optional diagnostic reference charges | 257 changed values in each array |
| `seccnd3` | Unused legacy secondary coordination table | Bit-identical |

The supplied multicharge 0.6.0 archive was examined because it implements
the EEQ-BC charge model. Its elemental model coefficients are a different
quantity from the D4 reference-system charge tables and do not supply the
missing `eeqbcq/eeqbch` arrays. That inspection is recorded in
[`multicharge-0.6.0-inspection.json`](../validation/parameters/multicharge-0.6.0-inspection.json).
The complete nine-array source was subsequently identified in DFT-D4 4.3.1,
the version already cited by axtb's own D4 generator.

xtb 6.8.0 supplies a second published source for the six DFT/GFF/PBC charge
arrays and `seccnd3`. Its 269 explicit values in each charge array and nine
explicit `seccnd3` entries give `6 × 269 + 9 = 1,623` shared values. Every
one is bit-identical to the DFT-D4 conversion. The converter repeats this
check on every reconstruction; the xtb files and lock remain in the source
release for that purpose. DFT-D4 also supplies the heavy-element diagnostic
values absent from this xtb snapshot.

### Reference counts and zero storage

Each charge array retains 826 slots, arranged as seven reference slots for
each of 118 elements. DFT-D4 explicitly initializes 369 values per charge
array. Its 110 explicit elemental reference counts agree with the existing
axtb counts. Z=104-111 have no source `refn` declaration and have zero counts
in the retained g-xTB layout. The complete 118-entry count vectors therefore
agree when these eight inactive elements are represented by zero counts.

The reference counts span 372 slots. Three positions inside that span lack
DATA initializers across the source reference-layout tables:

| One-based `[reference, Z]` | Element |
| --- | --- |
| `[3, 92]` | U, reference 3 |
| `[5, 95]` | Am, reference 5 |
| `[6, 98]` | Cf, reference 6 |

The retained axtb entries at these positions have zero `refsys`, `refcn`,
`refcovcn`, `hcount`, `ascale` and all 23 `alphaiw` values. The importer
verifies that condition and represents the absent charge entries as local
positive-zero storage. Other uninitialized slots outside the reference-count
span are also storage padding. These zeros are documented conversion
conventions, not additional fitted parameters or a claim that uninitialized
Fortran storage has a defined physical value.

No source-availability array is added to the numerical parameter interface,
and no new runtime availability guard is included. The temporary xtb-only
restriction is superseded by the more complete DFT-D4 source. Default
`gxtbq/gxtbh`, GFN2 `refq/refh` and EEQ `clsq/clsh` remain available with
their existing definitions. The presence or source of `pbcq/pbch` does not
change periodic calculation support.

### Preserve the g-xTB coordination-number tables

The source audit compares the DFT-D4 reference layout with the axtb g-xTB
layout. With the documented padding, `refn`, `refsys`, `hcount`, `ascale`
and `alphaiw` are bit-identical. This does not make every generic DFT-D4
reference table interchangeable with its g-xTB counterpart:

| Table | Values differing between DFT-D4 and axtb g-xTB | Largest absolute difference | Decision |
| --- | --- | --- | --- |
| `refcn` | 173 of 826 | 0.2425908026354504 | Retain axtb g-xTB values |
| `refcovcn` | 260 of 826 | 3.346 | Retain axtb g-xTB values |

The nine-array import consequently does not replace `refcn/refcovcn` or
other g-xTB-specific tables with generic DFT-D4 data. The complete audit,
including source coordinates, counts and differences, is retained in
[`dftd4-4.3.1-source-audit.json`](../validation/parameters/dftd4-4.3.1-source-audit.json).

## Numerical changes from the original 0.4.8 archive

The final set contains 148 bit-identical arrays and three changed arrays.
All 568 changed values are accounted for below; arrays and values have not
been dropped to obtain agreement.

| Array | Changed values | Maximum absolute change |
| --- | --- | --- |
| `pa_h0_anisotropy_radius` | 54 of 103 | 4.440892098500626e-16 bohr; at most 2 ULP |
| `eeqbcq` | 257 of 826 | 0.2751 elementary charges |
| `eeqbch` | 257 of 826 | 0.1109 elementary charges |

### H0 radius precision

Despite its historical name, `pa_h0_anisotropy_radius` supplies the H0
shell-distance polynomial through `src/integrals/basis.rs`; anisotropy pair
damping uses the retained vdW pair table. For the 53 changed non-H entries,
the old TSV equals the published calculation rounded to 11 decimal places.
H instead changes from `0.761559557447` to the source literal
`0.7615595574470001`, one ULP. The new values follow `Model::h0_rad` under
the g-xTB reference conventions:

```text
covalent_rad_d3 * 0.75 / aatoau * 1.889725949
```

The operation order is preserved, followed by the source's H/F/Ne overrides.
The maximum difference is two ULP. These changes are recorded in the frozen
schema; the generated values are not rounded back to match the old data.

### EEQ-BC reference charges

The DFT-D4 `eeqbcq/eeqbch` entries differ materially from the original
extracted values. Each array has 257 changed entries, and the maxima above
exceed binary64 conversion roundoff. The reason for the historical
parameter differences has not been established; no unverified explanation
such as a particular refit or version transition is asserted. The published
source values are preserved without adjustment toward the original arrays.

The ordinary g-xTB dispersion path uses the retained `gxtbq/gxtbh` arrays.
The changed EEQ-BC arrays are optional diagnostic reference models. Their
selection can therefore change a diagnostic calculation even though the
usual g-xTB charge tables are bit-identical. Runtime equivalence has not
been inferred from the default-table comparison: SCF state selection may
also be sensitive to the small H0-radius changes. Existing strict/tolerant
snapshot baselines and oracle records are retained for subsequent testing.

## Checks and remaining runtime validation

The completed Python checks are recorded with release evidence in
[`migration-checks.json`](../validation/parameters/migration-checks.json).
The final numerical comparison and DFT-D4 source audit linked above are
separate from the historical axtb-only comparison.

| Command | Result |
| --- | --- |
| `python3 tools/scripts/import_axtb_parameters.py --check` | Passed: pinned sources, generated outputs and complete Python mirror |
| `python3 -m unittest discover -s tests -p test_axtb_parameter_import.py -v` | 14 passed |
| `python3 python/test_packaging.py` | 9 passed, 0 failed; standalone runner, no pytest required |

The independent tests cover typed array/value digests, all source locks,
deterministic reconstruction with no original TSV tree and denied network
sockets, rejection of missing or changed sources before output or report
writes, comparison completeness, rejection of unreviewed numerical changes,
read-only detection of primary and mirror drift, preservation of source
values and signed zero, DFT-D4 null-slot coverage, the xtb comparison and
original license notices. The Python packaging checks cover parameter
discovery and exact tree parity; they do not build or execute a new native
extension.

The 0.4.9 deliverable is a source ZIP. Source-archive verification consists of
extracting it to a fresh directory and rerunning `--check` using only the
archive's files, with no original parameter directory or external checkout
supplied. Its result is
recorded in the release check report. This is distinct from building a
Python wheel or sdist with the Rust-backed build backend.

Neither `cargo` nor `rustc` is available in this environment. No new SCF,
gradient, Hessian, periodic or neural-network calculation result is claimed,
and no wheel/sdist was built. The existing runtime gates can be run unchanged
in a Rust-equipped development environment:

```bash
cargo test --release --locked -j 1 --test bitparity_snapshots
cargo test --release --locked -j 1 --test oracle_energies
cargo test --release --locked -j 1 --test streamed_molecular_gradient
cargo test --release --locked -j 1 --test attribution
GXTB_BITPARITY=strict cargo test --release --locked -j 1 --test bitparity_snapshots
```

Any failure must be examined against the recorded data changes and the
calculation path it exercises. Automatic baseline regeneration or tolerance
relaxation is not part of this migration. Packaging configuration includes
the converter, all three source subsets, source locks, provenance and
license notices where required. Actual wheel/sdist contents remain to be
verified when those artifacts are built.
