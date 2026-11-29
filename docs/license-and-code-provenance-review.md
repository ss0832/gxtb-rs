# License scope and implementation provenance review — 0.4.10

Review date: **2026-11-27**. This record follows the parameter migration in
0.4.9 and records the evidence inspected for 0.4.10. It is a scoped technical
and published-license review, not a legal determination for every part of the
project or every historical act.

> This review established traceability of the target tables' current sources, regeneration paths, license notices, and numerical differences. It does not constitute a determination of full legal compliance.

The baseline scope comprises **21 TSV files, 151 arrays and 83,415
values** described in [the migration record](axtb-parameter-migration.md) and
[PARAMETER_NOTICES.md](../PARAMETER_NOTICES.md). A separate comparison of seven
arrays embedded in Rust is described below. The English-only rebuild extends
the review to all **123 solvation TSV files and two solvation DAT files**,
using the supplied xtb, CPCM-X and numsa archives. These checks do not cover
every external dependency, training dataset or possible future binary
distribution, and do not establish historical authorship from numeric equality.

## Findings and the changes made in 0.4.10

The reviewed axtb license explicitly includes its g-xTB parameter material
under LGPL-3.0-or-later. Reconstructing the identified tables and distributing
them with this GPL-3.0-or-later project is consistent with that license route.
The original author permission is evidenced by the notice distributed by
axtb; the private correspondence itself was not independently inspected.

No reverse-engineering prohibition was found in the current official g-xTB
LICENSE, README or v2.0.1 release notes that were inspected. The exact terms
accompanying the binary originally acquired for parameter extraction, and any
separately agreed terms, remain unverified. The identified oracle executable
is evidence about verification runs, not proof of the earlier acquisition.

The source review found explicit records of internal-reference observations,
including exchange-helper staging and GDB intermediate-value fixtures. These
records support describing the development history as including binary
analysis. They do not by themselves determine whether protected program
expression was copied. No original implementation source, disassembly or
complete development transcript was available for a function-by-function
comparison of that question.

Version 0.4.10 corrects the outdated top-level source description that implied
only published specifications and final-output comparisons were used. It also
corrects the original g-xTB license label, which had been incorrectly grouped
with LGPL projects, and removes the test that prohibited particular phrases
about reverse engineering. Existing license, attribution and scientific
citation checks remain. Reference-program names, versions, hashes, traces and
the recorded analysis history remain in the project.

The baseline tables and oracle fixtures are preserved. The English-only
rebuild additionally corrects five solvent densities against the supplied
CPCM-X source, repairs source-name alias transcription and catalogue lookup,
and makes the non-aqueous SMD loader recognize the `#NC3`
section already present in both distributed parameter sets. The source
inventory comparison and actual checks for this release are recorded in
[`validation/provenance/v0.4.10-checks.json`](../validation/provenance/v0.4.10-checks.json).
Rust compilation, Rust numerical regressions and wheel/sdist construction
were not run in the available environment, which has no Rust toolchain.

## 1. Permission to use and redistribute the migrated parameter tables

### The particular objects covered by the permission

The supplied axtb 0.2.0 archive is identified by SHA-256
`4901400a804eda3b579011942f3f680b452bc6becf62e91432ac323402f770ad`.
Its ZIP comment identifies commit
`65d0f64a9a8211f73b0738ff908b7a414975f50b`; that commit is archive-provided
metadata and was not independently authenticated against a remote tag.

The retained [axtb LICENSE](../third_party/licenses/axtb-0.2.0/LICENSE) covers the workspace,
explicitly including `axtb-gxtb` and its embedded g-xTB parameters, under
**LGPL-3.0-or-later**. The reviewed manifests and relevant source headers
agree. The retained [NOTICE](../third_party/licenses/axtb-0.2.0/NOTICE) records permission
from Thomas Froitzheim and Stefan Grimme, dated 2026-11-13, for axtb to use
g-xTB 1.1/2.0.1, including parameters, and distribute its implementation under
LGPL-3.0-or-later. No research-only, noncommercial-only or separate individual
approval requirement appears in the reviewed axtb LICENSE and NOTICE.

The permission in that notice is addressed to axtb. This project relies on
the public LGPL terms accompanying the material received from axtb. It does
not claim to be the direct recipient of that private permission, to be
endorsed by the g-xTB authors, or to have obtained a general relicensing of
all original g-xTB artifacts. GPLv3 section 10, incorporated into LGPLv3,
provides the downstream licensing framework.

### GPL-3.0-or-later compatibility

The Free Software Foundation's
[License Compatibility and Relicensing](https://www.gnu.org/licenses/license-compatibility.en.html)
expressly describes the LGPL version 3-or-later to GPL version 3-or-later
route. LGPLv3 supplements GPLv3 with additional permissions, which GPLv3
section 7 allows a recipient to remove from a copy. The relevant texts are
[GNU GPLv3](https://www.gnu.org/licenses/gpl-3.0.html) and
[GNU LGPLv3](https://www.gnu.org/licenses/lgpl-3.0.html), both retained with the
source inputs.

The converted tables are distributed as part of GPL-3.0-or-later gxtb-rs;
the original axtb, xtb and DFT-D4 source copies retain their upstream notices.
The conversion record identifies source files, source hashes, transformations,
padding and the conversion date. The nine DFT-D4 arrays have their own
retained LGPL-3.0-or-later source evidence. The seven xtb arrays are additional
source comparisons; the final nine arrays are generated from the more
complete DFT-D4 source.

This is the license conclusion for the identified parameter material. It
does not extend axtb's special permission to pre-existing Rust implementation
expression. In particular, a `GPL-3.0` label on an original program does not
by itself establish an `or-later` grant for a particular historical binary.
If original GPLv3-only expression were identified elsewhere, its applicable
terms would have to be addressed for that material; adding `or-later` to an
unrelated manifest would not supply that permission.

### Distribution artifacts examined

The preceding 0.4.9 ZIP was examined directly. Its SHA-256 is
`16e3946726087171867baa97a426794d4840014b973de515a16cf17d9d880947`.
All 36 then-vendored source/license files matched the supplied archives and
their locks: 20 axtb, seven xtb and nine DFT-D4 files. The retained license
texts, upstream notices, converter and provenance records were present.

Version 0.4.10 adds one unmodified axtb source file for the separate
embedded-table comparison, bringing the axtb subset to 21 files. Updating its
lock changes the converter-manifest hash in the generated provenance, without
changing any baseline TSV value. The English-only rebuild also retains 26
xtb solvation inputs, bringing the xtb subset to 33 files, and retains the
CPCM-X and numsa inputs used in the expanded solvation review. Their original
license texts and source notices accompany the retained source subsets.
The final 0.4.10 artifact checks are recorded separately from the historical
0.4.9 checks.

`pyproject.toml` includes the relevant license files in wheel metadata and
the source snapshots, conversion/verification scripts and review records in
the sdist configuration. Those settings were inspected. Actual wheel and
sdist contents have not been verified by a build. A source-ZIP inspection
must not be described as a completed binary-distribution compliance review.

## 2. Conditions attached to the originally analyzed executable

The inspected public sources are the official
[g-xTB LICENSE](https://github.com/grimme-lab/g-xtb/blob/main/LICENSE),
[README](https://github.com/grimme-lab/g-xtb/blob/main/README.md),
[v2.0.1 release notes](https://github.com/grimme-lab/g-xtb/releases/tag/v2.0.1)
and [release commit](https://github.com/grimme-lab/g-xtb/commit/23f81c2db64fa4272c25b86f8776ce862aeb59e2).
The current LICENSE is the GNU GPL version 3. No additional prohibition on
reverse engineering was located in the inspected public documents. GPLv3
sections 2 and 10 address private use and downstream rights respectively;
this is not a proprietary EULA prohibiting all analysis.

The release commit identifies the Linux archive
`xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz`. The original downloaded archive
was not available for inspection, and attempts to retrieve the tag-pinned
LICENSE did not succeed. The current main-branch license is therefore not
represented as an authenticated copy of the exact historical acquisition
terms.

The project's 330 oracle JSON records identify:

```text
xtb 6.7.1 (26dd68d), with --gxtb
g-xTB v2.0.1 (preliminary)
Recorded execution date: 2026-09-27
Recorded executable SHA-256:
1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26
```

Example records are indexed in the
[official oracle manifest](../validation/oracle/official-v2.0.1/manifest.json).
The executable bytes were not supplied or rehashed in this review. Its hash
is different in kind from an archive checksum and must not be directly
compared to the release tarball checksum. The records also do not establish
that this executable was the one originally used for parameter extraction.

No acquisition-time assent record, privately agreed condition or original
extraction archive was found in the reviewed material. That is a limit of
the available evidence, not proof that no such agreement existed. Resolving
this remaining question requires the actual acquisition route and terms,
or the user's factual account of having obtained the public release without
an additional agreement.

For the distinction between copyright analysis and contractual restrictions,
the Japanese Agency for Cultural Affairs addresses reverse engineering in
Question 12 of its
[official guidance](https://www.bunka.go.jp/seisaku/chosakuken/hokaisei/h30_hokaisei/pdf/r1406693_17.pdf)
(printed page 11). It discusses investigation/analysis under Article 30-4
and separately reserves the relationship with terms of use. This general
guidance does not decide whether a particular agreement existed, was valid,
or was breached in this project.

## 3. What the implementation review establishes

### Coverage and method

The reviewed 0.4.9 source snapshot contained **414 files**, of which **411
were Rust files**, totaling **22,572,148 bytes and 535,598 lines**. All files
were included in static candidate searches. Selected files and suspicious
or provenance-relevant regions were read manually. The 535,598 lines were
not all reviewed semantically, and the work was not a complete function-level
similarity audit.

The searches considered instruction/address-like data, decompiler-style
identifiers, assembly and binary imports, large numeric arrays, long strings,
reference tracing and attribution comments. Negative search results have
limited evidentiary value: translating languages, changing names or removing
comments can evade them. An additional exact-string/code-block comparison
against 724 files in the supplied public snapshots was similarly limited.
It did not compare the original g-xTB source or disassembly, which was not
available.

The 0.4.9 inventory and detailed findings are retained in
[`code-review.json`](../validation/provenance/code-review.json) and
[`source-inventory-v0.4.9.json`](../validation/provenance/source-inventory-v0.4.9.json).
Locations in the historical inventory refer to the reviewed snapshot, before
the documentation corrections in 0.4.10.

### Internal-reference observations are explicitly documented

[`src/formula/fock/kfock.rs`](../src/formula/fock/kfock.rs) describes a
13-call reference-helper order, intermediate buffers and reconstruction of
exchange staging. It also describes same-shell coefficients recovered by
comparing intermediate values. Other comments in
[`src/integrals/charge_kernels.rs`](../src/integrals/charge_kernels.rs),
[`potential.rs`](../src/integrals/potential.rs),
[`term_parameters.rs`](../src/integrals/term_parameters.rs) and
[`src/formula/multipole.rs`](../src/formula/multipole.rs) record internal
kernel, radius or BLAS-stage comparisons.

Those records support an account that includes studying internal behavior.
They do not support describing the whole development as having used only
the paper and final program outputs. Equally, a recovered equation or
mathematical operation order is not automatically a finding of copied
protected expression. The particular expression question remains unresolved
without the corresponding original material and development evidence.

### The GDB fixtures are intermediate numerical values

[`src/formula/fock/mod.rs`](../src/formula/fock/mod.rs) contains water and
methane fixtures explicitly identified as binary/helper or GDB traces. They
are in a `#[cfg(test)]` module. They remain in distributed source and are
not compiled into an ordinary production build as parameter tables.

These are intermediate matrices and vectors, not machine-instruction byte
arrays. Their existence is part of the development record. It would be
inaccurate to describe the source archive as containing no information
obtained by observing the reference executable.

The oracle scripts also contain a direct and inspectable input/output
verification workflow: they execute `xtb --gxtb`, parse standard output,
`.engrad` and charge files, and save numerical references. Neither that
workflow nor the intermediate fixtures establish the authorship of every
implementation function.

### Seven embedded arrays have a verified public numerical counterpart

The following arrays match the supplied axtb 0.2.0 source at every compared
binary64 bit: **seven arrays, 5,936 values, zero differences**.

| Local source and symbol | Values | axtb source and symbol |
| --- | ---: | --- |
| `formula/eeqbc_data.rs::PAULING_EN` | 118 | `crates/base/src/elements.rs::PAULING_EN` |
| `formula/eeqbc_data.rs::VDWRAD_PACKED` | 5,356 | `crates/gxtb/src/data/v1_1.rs::VDW_RAD_PACKED` |
| `formula/d4srev/model.rs::CHEMICAL_HARDNESS` | 118 | `crates/d4/src/data.rs::CHEMICAL_HARDNESS` |
| `formula/charge.rs::D4_EN_CHI` | 86 | first 86 entries of `crates/axtb/src/param/eeq_data.rs::EEQ_CHI` |
| `formula/charge.rs::D4_EN_GAM` | 86 | first 86 entries of `EEQ_ETA` in the same source |
| `formula/charge.rs::D4_EN_KCN` | 86 | first 86 entries of `EEQ_KCNCHI` in the same source |
| `formula/charge.rs::D4_EN_ALP` | 86 | first 86 entries of `EEQ_RAD` in the same source |

The newly retained axtb `eeq_data.rs` has SHA-256
`8b6937091226c229ce84befca45aa1ed4635dd8625c32c6143fe5e86f69fc3b6`.
The comparison is reproducible with:

```sh
python3 -B tools/scripts/check_embedded_parameter_sources.py
```

The checker first verifies the pinned axtb input hashes. Its default mode is
read-only; the result is stored in
[`embedded-public-tables.json`](../validation/provenance/embedded-public-tables.json).
The existing Rust numeric arrays are not rewritten. This verifies a current
public numerical counterpart, not which source was historically used to
create each local array. It does not expand the baseline 151-array converter
to cover all embedded constants.

### Other public-source and attribution questions

Solvation documents explicitly describe formulas and conventions taken from
public CPCM-X/numsa implementations. That is a separate provenance path from
analysis of the original g-xTB binary. The subsequently supplied CPCM-X 1.1.0
and numsa 0.2.0 archives allow the table-level review described below.
This is not a function-by-function audit of all solvation implementation
expression. The 125 solvation assets remain separate from the baseline
parameter migration, but are no longer excluded from the table review.

### A wording test cannot prove the source of code

The original `tests/provenance_wording.rs` prohibited six phrases, including
terms for reverse engineering and decompilation. It inspected text, not
authorship, acquisition records or expression similarity. That test was
already present, byte-for-byte, in the original supplied 0.4.8 archive; it
was not introduced by the parameter migration.

Version 0.4.10 removes this phrase-blacklist test and keeps the existing
license/attribution and scientific-citation tests. No numerical tolerance or
reference result is relaxed. Truthful attribution to a program used as a
method reference, analysis target or comparison oracle is retained.

GPL itself permits copying and modifying covered expression subject to its
conditions. Accordingly, a hypothetical finding of copied GPL-covered
expression would require checking the applicable license, notices and source
obligations; it would not automatically mean that redistribution is
prohibited. Conversely, using Rust or retaining a project GPL header does
not on its own establish that every expression has an authorized origin.

## 4. Why some TSV files are unchanged

Source replacement changes the reconstruction inputs and provenance, not
necessarily the numerical results. The converter reconstructs every baseline
TSV from pinned sources. Where values, order and formatting agree with the
old extraction, the resulting file is byte-identical.

Comparing the original 0.4.8 archive to the first axtb-only 0.4.8 migration,
eight of the 21 baseline TSVs are byte-identical. Comparing the original to
the completed 0.4.9 migration, nine are identical:
`acp.tsv`, `aes_damping.tsv`, `aes_mrad.tsv`, `dispersion_reference.tsv`,
`element.tsv`, `exchange.tsv`, `math.tsv`, `multipole.tsv` and `spin.tsv`.
For example, `acp.tsv` and `element.tsv` are reconstructed from identified
axtb JSON symbols even though their contents match the earlier extraction.

Between the first migrated 0.4.8 and final 0.4.9, only `charge.tsv` and
`dispersion_reference.tsv` change; the other 19 baseline TSVs are identical.
Some other original-to-migrated text changes are row-order changes with no
numeric difference, including `qvszp_basis.tsv`, `aes_integral.tsv` and
`repulsion.tsv`.

The 123 TSVs under `data/parameters/solvation/` were outside the original
baseline migration. Together with two `.dat` files, they comprise 125
solvation assets. Their sources are reviewed separately below; the whole
parameter directory must not be described as reconstructed from axtb.

The baseline comparison details are retained in
[`tsv-history.json`](../validation/provenance/tsv-history.json). Its follow-up
inventory identifies the current sources of all 21 baseline TSVs, including
the eight files that were byte-identical in the first migration. The baseline
TSV bytes remain unchanged in the English-only rebuild. Solvation header and
density corrections are accounted for separately below.

### Sources of all 21 baseline tables

The count of eight was a **byte-identity result**, not the number of tables
whose sources were reviewed. The remaining 13 files were also generated from
the identified inputs. Their changes in the first axtb-only migration were:

| First-migration change | Files | Meaning |
| --- | --- | --- |
| Row order only | `aes_integral.tsv`, `d4srev_globals.tsv`, `dispersion_atomic.tsv`, `exchange_globals.tsv`, `exchange_onecx.tsv`, `qvszp_basis.tsv`, `repulsion.tsv`, `spin_wll.tsv` | Eight files; every keyed value and its binary representation agree. |
| Numeric text formatting | `dispersion_d4_static.tsv`, `dispersion_ncoord.tsv` | Two files; all numeric bits agree. The latter also changes row order. |
| Numeric values | `h0.tsv` | 54 derived radii differ by at most two ULP. |
| Temporarily omitted arrays | `charge.tsv`, `dispersion_reference.tsv` | The first migration omitted nine arrays; all were restored from DFT-D4 in 0.4.9. |

In the source mapping below, H, ES, X and C are the axtb files
`crates/gxtb/tests/reference_v2/params/hamiltonian.json`,
`electrostatics_spin.json`, `exchange.json` and `classical_disp.json`,
respectively. These are licensed parameter snapshots within the supplied
axtb archive. The conversion reads these public files, not the old local
extracted tables. The full symbol lists, hashes, array counts and transforms
are stored in the existing `tsv-history.json` follow-up inventory and
`data/parameters/provenance.json`.

| Baseline TSV | Arrays | Current source |
| --- | ---: | --- |
| `acp.tsv` | 4 | H: `gxtb.pa_l_acp`, `pa_nacp`, `ps_acp_exp`, `ps_acp_level` |
| `aes_damping.tsv` | 2 | ES: `constants.aes` damping coefficients |
| `aes_integral.tsv` | 7 | `crates/base/src/math.rs::DFACTORIAL`; six local index tables in `tools/scripts/axtb_import/basis.py` |
| `aes_mrad.tsv` | 1 | `crates/gxtb/src/data/v1_1.rs::VDW_RAD_PACKED`, with the axtb `Model::vdw_pair` unit conversion |
| `charge.tsv` | 26 | H and ES: EEQ-BC/electrostatic arrays; DFT-D4 `reference.inc`: `eeqbcq/eeqbch` |
| `d4srev_globals.tsv` | 11 | C: `scalars.revD4` |
| `dispersion_atomic.tsv` | 3 | C: `d4srev_alphaiw`, `d4_freq`, `d4srev_secaiw` |
| `dispersion_d4_static.tsv` | 3 | C: `d4_sqrt_z_r4_over_r2`, `d4_tanh_params`, `d4_weight_factors` |
| `dispersion_ncoord.tsv` | 6 | C: `d4_covalent_rad_d3`; axtb base/D4 coordination definitions and `PAULING_EN` |
| `dispersion_reference.tsv` | 22 | C: g-xTB reference arrays; `crates/d4/src/data.rs`; seven restored DFT-D4 arrays, cross-checked against xtb |
| `element.tsv` | 5 | H: element/shell arrays; C: `pa_increment` |
| `exchange.tsv` | 6 | X: six atom/shell/exchange arrays |
| `exchange_globals.tsv` | 8 | X: `global_constants` |
| `exchange_onecx.tsv` | 2 | X: `onecxints_lidx`, `onecxints` |
| `h0.tsv` | 13 | H: H0 arrays; axtb `h0.rs` and `Model::h0_rad`; C: covalent radii |
| `math.tsv` | 1 | `crates/base/src/math.rs::DFACTORIAL` |
| `multipole.tsv` | 1 | ES: `arrays.pa_aes_dip_scale` |
| `qvszp_basis.tsv` | 12 | H: the 12 `qvszp` basis arrays |
| `repulsion.tsv` | 15 | C: `arrays.pa_rep_*` and `scalars.repulsion` |
| `spin.tsv` | 1 | ES: `arrays.pa_wll_scale` |
| `spin_wll.tsv` | 2 | ES: `arrays/spin_constants_wb97mv`, `arrays/spin_lidx` |

This mapping concerns the current source and reconstruction path. It does not
rewrite the historical fact that the original tables were extracted and
validated independently. Conversely, an unchanged output file does not mean
that it was used as a converter input.

## 5. Sources and verification of all 125 solvation assets

The first migration did not audit these files against their original public
source. The English-only 0.4.10 rebuild performs that additional work using
the subsequently supplied CPCM-X and numsa archives and the already supplied
xtb archive. A source label in a comment is distinguished from an actual
numeric/structure comparison.

| Asset family | Files | Public source and comparison |
| --- | ---: | --- |
| ALPB GFN2 tables | 25 TSV | xtb 6.8.0 `include/param_alpb_*.fh`, `gfn2_alpb_*`: all 7,250 raw values agree bit-for-bit. |
| D3 van der Waals radii | 1 TSV | xtb `src/param/vdwradd3.f90`: all 94 printed Angstrom values agree bit-for-bit. |
| Solvent surfaces | 88 TSV | CPCM-X 1.1.0 `DB/gtb/*.cosmo`: all 1,595 atom records and 60,603 segment records agree after the documented unit conversion and decimal formatting. |
| Solvent catalogue | 1 TSV | CPCM-X `src/cpcmx/data.f90` and the surface files: 88 solvent records and 30 source aliases; five density and four quoted-alias transcriptions corrected. |
| CRS fitted constants | 4 TSV | CPCM-X `DB/{gtb,xtb}/crs.param_{h2o,ot}`: 40 values agree. |
| Water SMD coefficients | 2 TSV | CPCM-X `DB/{gtb,xtb}/smd_h2o`: each 51-value sparse table matches the source sections and matrix indexing. |
| Non-water SMD coefficients | 2 DAT | CPCM-X `DB/{gtb,xtb}/smd_ot`: both parameter payloads agree byte-for-byte after removing three local provenance-comment lines. |
| SMD solvent descriptors | 1 TSV | numsa 0.2.0 `src/smd/init.f90`: 91 keys times six fields, all 546 values agree. |
| SMD intrinsic radii | 1 TSV | numsa `src/numsa/data.f90::vdw_rad_smd`: 88 values agree, including 44 explicit `2.000` Angstrom stubs. |

This is complete file coverage of the existing solvation store: **123 TSV
plus two DAT files**, together with their matching Python-package copies.
It is not a claim that the complete table files are unchanged upstream files.
The surface tables reproduce CPCM-X's `BtoA = 0.529177` conversion and the
existing output precision (10 decimal places for atom coordinates, eight for
segment fields). The water SMD tables use the existing sparse representation.
These transformations and padding/stub conventions are part of the evidence.
They are not substituted with more precise constants or newly fitted values.

The comparison covers 316,855 numeric entries: 7,344 from xtb tables, 308,877
from CPCM-X-derived assets and 634 from numsa tables. A separate check also
matches the 22 existing `COVALENT_RADII` entries in `src/solvation/cosmors.rs`
against CPCM-X's `initialize.f90::setup_cov`. These are parameter/source
checks; no Fortran engine or Rust energy calculation is executed by them.

The reproducible offline command is:

```sh
python3 -B tools/scripts/check_solvation_parameter_sources.py
```

Default execution is read-only. Source hashes are pinned in the existing xtb
lock and `tools/scripts/solvation_sources.lock.json`. The checker validates all
three retained source subsets before comparing the stored data. Original
license text and notices are retained in the corresponding `third_party/licenses/`
directories. The full file-level comparison and corrections are recorded in
the `solvation_table_review` field of the existing
[`code-review.json`](../validation/provenance/code-review.json).

### Source transcription errors found and corrected

Five solvent densities had been stored as 998.0 kg/m3. The supplied CPCM-X
`data.f90` explicitly defines them; the previous documentation incorrectly
said they were unnamed cases using the default. The affected case declarations
contain inline comments, which the new source parser handles. The cause of
the historical transcription is not proven solely by this pattern.

| Solvent key | Previous density (kg/m3) | Source density now stored (kg/m3) |
| --- | ---: | ---: |
| `carbontet` | 998.0 | 1590.0 |
| `hexadecyliodide` | 998.0 | 1121.0 |
| `perfluorobenzene` | 998.0 | 1610.0 |
| `tetrachloroethene` | 998.0 | 1630.0 |
| `tetrahydrothiophenedioxide` | 998.0 | 1260.0 |

Four quoted aliases containing commas were also missing: `1,2,3,4-tetrahydronaphthalene`,
`1,2,3-trimethylbenzene`, `1,3,5-trimethylbenzene` and
`2,2,4-trimethylpentane`. They are restored as complete names. Seven fragments
(`1`, `2`, `3`, `3-trimethylbenzene`, `4-tetrahydronaphthalene`,
`4-trimethylpentane`, `5-trimethylbenzene`) are removed. The resulting 30
aliases match the public source; no canonical solvent or fitted coefficient
is removed.

### Two narrow loader corrections

The source-data audit exposed two reader/data mismatches. First, the
non-aqueous SMD reader looked for an unrelated phrase instead of the actual
`#NC3` section. It now reads the section present in both shipped DAT files
and their public source. Second, catalogue lookup normalized user input while
alias insertion kept punctuation unchanged. Alias keys are now normalized at
insertion using the same function, so the restored names can be resolved.

Regression tests in the two existing Rust modules load the real shipped
non-water parameter sets and catalogue. They check both SMD sets and the
restored aliases. The tests are added but **not compiled or executed in this
environment**, which has no Rust toolchain. The Python source and structural
checks do not substitute for those Rust runtime tests. Existing numerical
references and test tolerances are preserved.

### What this changes about the provenance conclusion

The remaining tables are now connected to specific public source files and
verified transformations, rather than just being described as outside the
baseline migration. The comparison identified and corrected real transcription
errors. Matching current source does not, by itself, establish how each file
was originally obtained or certify every implementation expression. The
original binary-analysis history remains recorded, and the parameter review
does not turn that history into a clean-room claim.

## 6. Unified parameter management

The release provides a common entry point, `tools/scripts/parameters.py`, for the
146 baseline/solvation tables and their installation metadata. The canonical
distribution tree is `data/parameters/`; the Python package tree is a generated
copy. `manifest.json` is the shared file-level source and model inventory,
while `provenance.json` remains the detailed baseline compatibility record.

`--check` independently reconstructs all 146 tables in memory, verifies the
eight embedded public-source counterparts, and checks the exact file sets and
bytes of both distribution trees. `--output DIR` can reconstruct the complete
148-file bundle when neither installed table tree exists. `--write` completes
staging and validation before replacing the directories and restores the old
trees on ordinary replacement errors. A target is briefly absent between its
backup and installation renames; neither one directory swap nor both updates
form a continuously available atomic transaction. Power-loss recovery is not
provided. Unexpected entries and symbolic links are refused before replacement.
When another input root is selected, its generator code must match the code
being executed before that root's code hashes can be recorded as provenance.

The management entry point preserves scientific distinctions. ALPB solvent
files reuse field names across solvents; the gtb and xtb CRS/SMD sets reuse
coefficient names across different parameterizations. Embedded raw pair radii
are in Angstrom, while the corresponding baseline AES radius table is in
bohr. The old EEQ coefficients use an 86-element prefix, distinct from the
103-element EEQ-BC model. Formats, indexing, transformations and compiled
array interfaces remain explicit rather than merging those values by name.

The common inventory covers **146 data files plus two metadata files** in each
installation tree. The **eight embedded arrays and 5,958 compared values** are
recorded separately. These counts are not summed into a single model's number
of independent fitted parameters. Independent reconstruction and ordinary
failure/rollback tests are recorded in the existing release-check report.

## Remaining evidence limits

The exact original extraction executable and acquisition terms, any
separately agreed restrictions, and the complete historical development
record remain unavailable. The source review did not establish either the
presence or absence of protected-expression copying across the entire
implementation. It did establish concrete provenance records, public numeric
counterparts, the documented parameter-license chain and the specific
documentation inconsistencies corrected for this release.

The accompanying records are
[`legal-review.json`](../validation/provenance/legal-review.json),
[`document-review.json`](../validation/provenance/document-review.json),
[`code-review.json`](../validation/provenance/code-review.json) and
[`v0.4.10-checks.json`](../validation/provenance/v0.4.10-checks.json).
These findings preserve the existing development history and do not replace
it with a claim of clean-room authorship or comprehensive legal clearance.
