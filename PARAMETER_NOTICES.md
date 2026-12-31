# Parameter notices

## Scope

This notice records the license evidence for the g-xTB 2.0.1 baseline tables
migrated in gxtb-rs 0.4.9 and retained in 0.4.10. The 21 baseline TSV files
contain all 151 original arrays:
136 from axtb 0.2.0, nine restored from DFT-D4 4.3.1, and six locally defined
mathematical index tables. The seven tables also present in xtb 6.8.0 are
used as a second source check of every shared explicit value.
`data/parameters/provenance.json` records each origin, source hash,
transformation and any local storage padding. DFT-D4 supplies the previously
missing `eeqbcq/eeqbch` tables. No old extracted values are used as conversion
inputs or fallbacks, and no original array remains omitted.
The complete coverage and numerical comparison are summarized in
`docs/axtb-parameter-migration.md`. The data checks do not substitute for
the still-pending Rust calculation tests.

The earlier axtb-only stage (142 arrays, nine omissions) is not the final
0.4.9 coverage.
Independent binary analysis and numerical validation remain part of the
development history. This notice identifies the current source of the
specified distributed tables; it does not claim a clean-room history or a
legal review of every part of the project.

The [0.4.10 review](docs/license-and-code-provenance-review.md) checks the
permission scope, the available original-program distribution terms and
specific implementation-provenance records. It preserves the analysis history
and distinguishes current source reconstruction from historical authorship.
It does not establish which individual acquisition agreements were accepted,
certify the absence of copied program expression, or grant general legal
clearance. Its additional embedded-table comparison concerns seven existing
Rust arrays and does not expand the 151-array baseline conversion.

The English-only 0.4.10 rebuild extends the table review to the 123 TSV and
two DAT assets under `data/parameters/solvation/`. Their xtb, CPCM-X and numsa
sources and the scope of the source comparisons are recorded below and in
the existing review. They are separate from the 151-array baseline import.
Training datasets, model weights and other third-party data remain outside
this parameter notice. Rust crate dependency notices remain in
`THIRD_PARTY_NOTICES.md`.

## Common inventory and generation

`data/parameters/manifest.json` is the common inventory of all 146 table
files. It records model/family, format, storage conventions, source references,
source-lock and generator hashes, and the eight separate checks of embedded
Rust arrays. `provenance.json` remains the detailed baseline record for
compatibility. Sources retain their individual licenses and model identities;
common management does not make ALPB, CRS, SMD and g-xTB one parameter fit.

`python3 tools/scripts/parameters.py --check` reconstructs every table from the
pinned sources in memory and checks the canonical data directory.
`--write` stages and verifies the complete bundle before replacing it. Wheel
builds use the files in that directory. `--output DIR` builds an independent full bundle.
No existing parameter-table value is an input or fallback to generation.
The original source notices and the development-history qualifications in
this notice continue to apply.

## axtb source reviewed

The source project is [axtb](https://github.com/atomsforhumanity/axtb), by Colton
Hicks and its contributors, as credited in the supplied workspace manifest and
the retained upstream notices. The workspace version in `Cargo.toml` is
`0.2.0`. The source archive was supplied by the user for this migration.

- Archive: `axtb-0.2.0.zip`
- Archive SHA-256:
  `4901400a804eda3b579011942f3f680b452bc6becf62e91432ac323402f770ad`
- Commit declared by the ZIP archive comment:
  `65d0f64a9a8211f73b0738ff908b7a414975f50b`
- Review and conversion work date: 2026-11-27

The archive hash pins the exact input bytes. The commit above is retained as
archive-provided metadata; it was not independently verified against a live
remote branch or release tag. In particular, the version label alone is not
used as an integrity check. `third_party/licenses/axtb-0.2.0/SOURCE.json` records this
evidence and the hashes of the preserved license documents.

### axtb license and permission

The supplied axtb `LICENSE` states that the workspace, including `axtb-gxtb`
and its embedded g-xTB parameters, is distributed under **LGPL-3.0-or-later**.
The workspace and g-xTB crate manifests agree with that statement. The data
files `crates/gxtb/src/data/v2_0_1.rs`, `v1_1.rs`, `runtime.rs` and `qvszp.rs`,
as well as `crates/d4/src/data.rs` and `crates/base/src/elements.rs`, carry
`SPDX-License-Identifier: LGPL-3.0-or-later`.

The preserved upstream `NOTICE` records permission from Thomas Froitzheim and
Stefan Grimme, dated 13 November 2026, for axtb to use the g-xTB 1.1 and 2.0.1
parameters and distribute its implementation under LGPL-3.0-or-later. The
complete wording is retained verbatim in `third_party/licenses/axtb-0.2.0/NOTICE`.

This migration relies on the license accompanying the identified axtb source
files. It does not claim an independent project-specific permission for
gxtb-rs, an upstream endorsement of gxtb-rs, or a general relicensing of every
g-xTB artifact. Comments that identify the original g-xTB program as GPL-3.0
describe that earlier source; they are retained alongside axtb's explicit
LGPL licensing and permission notice.

`GPL-3.0` here repeats the original program's published label. This review
does not establish whether the binary originally acquired for analysis also
permitted later GPL versions. The identified axtb inputs, in contrast,
explicitly specify `LGPL-3.0-or-later`.

The evidence for the authors' permission is the statement retained in axtb's
distributed `NOTICE`; the underlying private correspondence was not separately
examined. That public LGPL distribution is the downstream licensing route
relied upon here. No research-only, noncommercial-only or additional individual
permission requirement appears in the reviewed axtb `LICENSE` and `NOTICE`.

## xtb source reviewed

The second input is the user-supplied `xtb-6.8.0.zip`, from
[grimme-lab/xtb](https://github.com/grimme-lab/xtb). Its SHA-256 is
`bd47b069b346ab32559f3f36fdace58257c66b768d8ce822a7abbfc91abdaf2a`.
The ZIP comment declares commit `4b8c987066c7e9bd0c2b727ce026fb9a581c273a`;
this is archive metadata, not an independently verified remote tag.

`src/disp/dftd4_parameters.f90` identifies Copyright (C) 2017-2019 Stefan
Grimme and LGPL-3.0-or-later. It includes `include/param_ref.fh`, which has
no separate conflicting license designation. The project README and build
manifest also identify LGPL-3.0-or-later. Original source bytes and notices
are kept in `third_party/vendor/xtb-6.8.0/`; their hashes are fixed in
`tools/scripts/axtb_import/xtb.lock.json`.

The converter reads explicit Fortran DATA initializers for `dftq/dfth`,
`gffq/gffh`, `pbcq/pbch` and `seccnd3` as cross-checks. All 1,623 shared
explicit values agree with DFT-D4 4.3.1 at the bit level. This older xtb
snapshot lacks reference data for Z=87-111, so the final arrays use the more
complete DFT-D4 source below. A temporary coverage marker and runtime guard
are not included in the final release.

`third_party/licenses/xtb-6.8.0/` retains the original `COPYING`, `COPYING.LESSER`, a
verbatim parameter-module copyright/license header, and `SOURCE.json` with
the reviewed archive and file identities.

## DFT-D4 source reviewed

The user-supplied `dftd4-4.3.1.zip` comes from
[dftd4/dftd4](https://github.com/dftd4/dftd4). Its SHA-256 is
`af4d793843086864a8482f2af2bff9c75e815b27d8c87744a5693d8f2a2a9bd6`;
the ZIP comment declares commit `1107ea7c7c2131719e306fd57a5f4a1579e2577e`.
axtb's retained `crates/d4/scripts/gen_tables.py` identifies this same
version and revision as its input, but explicitly omits the nine tables
restored here from `src/dftd4/reference.inc`.

The including module, `src/dftd4/reference.f90`, specifies
**LGPL-3.0-or-later**, as do the project README and manifests. The generated
include has no separate conflicting license designation. `fpm.toml` credits
Copyright 2017-2026 E. Caldeweyher, S. Ehlert and S. Grimme. Original source,
license and version evidence are retained under `third_party/vendor/dftd4-4.3.1/`, with
hashes in `tools/scripts/axtb_import/dftd4.lock.json`. Original `COPYING`,
`COPYING.LESSER`, the verbatim module license header and the archive identity
are also retained in `third_party/licenses/dftd4-4.3.1/`.

The transformation reads explicit DATA literals, preserves binary64 and
signed zero, and flattens the existing Fortran storage order. Uninitialized
storage uses a documented local `+0.0` convention, not an inferred fitted
value or a claim about Fortran initialization. Three empty slots within
reference-count spans are absent from all source reference fields and
are also empty in the retained axtb layout. The provenance identifies every
explicit source position and these empty positions.

The source replacement changes 257 values in each optional EEQ-BC table.
Those differences are not floating-point conversion noise, and their
historical cause has not been established. The values are not adjusted to
reproduce the old extraction. The default g-xTB reference charges and its
model-specific coordination-number tables remain sourced from axtb.

## multicharge

multicharge ([source](https://github.com/grimme-lab/multicharge), Apache-2.0,
copyright 2021-2026 Sebastian Ehlert) is related to this project in two ways.

**Code.** The molecular EEQ-BC model in `src/formula/eeqbc.rs` follows
`src/multicharge/model/eeqbc.f90` and `src/multicharge/param.f90` in naming,
comments, order of operations and the actinide electronegativity overrides.
It is treated as a modified version of that source. The file header lists the
changes.

**Values.** The public v0.6.0 tag (commit
`576f499b49eb57f8c2dc1ba6f7017800f1e332d9`) was compared with the local tables:

| Local table | multicharge table | Result |
| --- | --- | --- |
| `src/formula/charge.rs`: `D4_EN_CHI`, `D4_EN_GAM`, `D4_EN_KCN`, `D4_EN_ALP` | `eeq_chi`, `eeq_eta`, `eeq_kcnchi`, `eeq_rad` | bit-identical for Z = 1-86 (344 values) |
| `charge.tsv`: `eeqbc_avg_cn`; `element.tsv`: `pa_cn_average` | `eeqbc_avg_cn` | bit-identical (103 values in each) |
| `charge.tsv`: the other EEQ-BC element coefficients | `chi`, `eta`, `rad`, `kcnchi`, `kqchi`, `cap`, `cov_radii` | no equal value |

The four EEQ 2019 arrays also occur, bit-identical, in xtb 6.7.1
(`src/disp/encharges.f90`, LGPL-3.0-or-later) and in axtb 0.2.0. Their names
and the form of the coordination-number term match xtb, which suggests xtb as
the direct source; the import route was not recorded. The current TSV tables
are generated from axtb, whose specification says that it read the EEQ-BC
arrays from multicharge symbols in the g-xTB 2.0.1 program.

The numerical comparison is stored in
`validation/parameters/multicharge-0.6.0-comparison.json` and can be repeated
with a checkout of the public tag:

```sh
python3 -B tools/scripts/audit_multicharge_source.py --source /path/to/multicharge
```

A supplied `multicharge-0.6.0.zip` was inspected during the 0.4.9 import. That
archive and its inspection record are not available, so it has not been
compared with the public tag. multicharge does not contain the
`eeqbcq/eeqbch` D4 reference tables, which come from DFT-D4 4.3.1.

`third_party/licenses/multicharge-0.6.0/` holds the license text and a source
record.

## Solvation sources reviewed in the English-only 0.4.10 rebuild

The separate solvation store contains 123 TSV and two DAT files. Its current
sources are xtb 6.8.0, CPCM-X 1.1.0 and numsa 0.2.0; it is not an axtb-only
parameter import. The source comparison and its transformation rules are
recorded in the existing [review](docs/license-and-code-provenance-review.md).

### xtb ALPB and D3 data

The 25 ALPB files are the raw `gfn2_alpb_*` constructors from
`include/param_alpb_*.fh`: eight scalar values and three 94-element arrays per
solvent. `src/param/vdwradd3.f90` supplies the 94 D3 radii in Angstrom.
All 7,344 values agree with the supplied xtb archive. The additional 26 input
files are retained unmodified and pinned by `tools/scripts/axtb_import/xtb.lock.json`.
The original source remains LGPL-3.0-or-later. The TSV and converter comments
that previously labelled the upstream distribution GPL-3.0-or-later are
corrected to LGPL-3.0-or-later; this does not change the project's own GPL
license or any ALPB/D3 numerical value.

### CPCM-X surfaces and parameter sets

Source: [grimme-lab/CPCM-X](https://github.com/grimme-lab/CPCM-X), version
1.1.0, with Marcel Stahn identified as author in the supplied `fpm.toml`.

- Supplied archive: `CPCM-X-1.1.0.zip`.
- SHA-256: `1451dd1d847ea2b147264be829d682f153d45c8657fc09d272e6347f2c6882fe`.
- ZIP-comment revision: `e7f894c76d41ee1f703cf6f03e931cbcf046bc7f`.

The root `LICENSE` contains LGPLv3, and the reviewed source headers expressly
state LGPL-3.0-or-later. The database files are distributed within that
licensed project; they do not each carry a separate SPDX line. No separate
conflicting database condition was found in the supplied archive. The review
does not imply that every database entry has a separately authenticated grant.
Original license text, verbatim headers and archive identities are retained
under `third_party/licenses/cpcmx-1.1.0/`; the required unmodified inputs are retained under
`third_party/vendor/cpcmx-1.1.0/` and pinned in `tools/scripts/solvation_sources.lock.json`.

The 88 solvent surfaces originate in `DB/gtb/*.cosmo`. Four CRS tables and
four water/non-water SMD files originate in `DB/{gtb,xtb}/`. `data.f90`
supplies solvent names, density and the mass table used for derived metadata.
The `gtb` source records identify TURBOMOLE `ridft` COSMO calculations seeded
by P-gTB; this attribution identifies the source calculations and does not
redistribute a TURBOMOLE executable. The xtb sets are GFN2-xTB parameters.
These parameters are transferred, not fitted anew to this implementation.
The non-water DAT parameter sections are byte-identical to the source after
excluding the three locally added provenance-comment lines; the complete
annotated files must not be described as unmodified upstream files.

### numsa SMD descriptors and radii

Source: [grimme-lab/numsa](https://github.com/grimme-lab/numsa), version 0.2.0.
Its `fpm.toml` identifies Sebastian Ehlert and Copyright 2021 S. Ehlert.

- Supplied archive: `numsa-0.2.0.zip`.
- SHA-256: `cc2b44afabb700108977935b58168453f640e59142d0d72563c127f86732a4c5`.
- ZIP-comment revision: `3145b756c05883cec9698142b436c057546e2ac7`.

The manifest and the reviewed `src/smd/init.f90` and `src/numsa/data.f90`
headers specify LGPL-3.0-or-later. The original `COPYING` and `COPYING.LESSER`,
source headers and archive identities are retained in `third_party/licenses/numsa-0.2.0/`.
The source subset and hashes are in `third_party/vendor/numsa-0.2.0/` and the solvation
source lock. All 546 descriptor values (91 keys times six fields) and 88
radii match the source. The 44 radius entries using `2.000` Angstrom are the
source's explicit stub convention, not locally inferred fitted values.

The archive hashes identify the exact inspected bytes. The ZIP-comment
revisions are archive-provided metadata and were not independently verified
against remote tags. The source comparisons validate the stored data and
recorded transformations, not the accuracy of solvation energies or all
historical implementation authorship.

## License of this distribution

gxtb-rs retains **GPL-3.0-or-later**. The converted baseline and solvation
tables are distributed as part of gxtb-rs under those terms. Original axtb,
xtb, DFT-D4, CPCM-X and numsa source copies keep their upstream license and
attribution. The conversion records document
the changes from their source form; the migration does not confer ownership
of the original parameter work on the gxtb-rs authors.

LGPLv3 supplements GPLv3 with additional permissions. GPLv3 section 7 permits
removing those additional permissions from a copy. The Free Software
Foundation also expressly explains the compatibility of LGPL-3.0-or-later
with GPL-3.0-or-later in
[License Compatibility and Relicensing](https://www.gnu.org/licenses/license-compatibility.en.html).
The corresponding license texts are supplied here; no downgrade of the
gxtb-rs license to GPL-3.0-only is made.

This compatibility conclusion applies to the parameter material reviewed in
this notice. It does not assign new license-version permissions to any
pre-existing implementation expression that might have another origin.

## Attribution and retained terms

The scientific g-xTB method and original parameter work are credited to
Thomas Froitzheim, Marcel Mueller, Andreas Hansen and Stefan Grimme:
ChemRxiv (2025), [doi:10.26434/chemrxiv-2025-bjxvt](https://doi.org/10.26434/chemrxiv-2025-bjxvt).
The published axtb implementation and tables are credited to the axtb authors.
The upstream notice also credits xtb, tblite and dftd4 under
LGPL-3.0-or-later, and mctc-lib and multicharge data under Apache-2.0.

The following files are preserved byte for byte from the supplied archive:

| Local file | Source in axtb 0.2.0 |
| --- | --- |
| `third_party/licenses/axtb-0.2.0/LICENSE` | `LICENSE` |
| `third_party/licenses/axtb-0.2.0/NOTICE` | `NOTICE` |
| `third_party/licenses/axtb-0.2.0/COPYING` | `COPYING` (GNU GPLv3 text) |
| `third_party/licenses/axtb-0.2.0/COPYING.LESSER` | `COPYING.LESSER` (GNU LGPLv3 text) |

`third_party/licenses/axtb-0.2.0/APACHE-2.0.txt` supplies the canonical Apache License 2.0
text for the data origins identified in the upstream notice. It is an added
license text, not a file claimed to have come from the axtb archive. Original
source-level notices and provenance comments are retained in the imported
source subset. No copyright-holder names or additional permissions have been
invented for those sources.

The packaging configuration includes this notice and the retained license
documents in the source distribution and the Python wheel's license metadata. The conversion
script and source manifests provide the reproducible route from the pinned
source data to the generated TSV files; they do not require an axtb/xtb/DFT-D4
calculation engine or the original g-xTB binary at runtime.

The crates.io package leaves out `third_party/vendor/`, `tools/`, `tests/` and `validation/` to
stay under the registry's size limit. It keeps this notice, the license texts and the generated
TSV files. The omitted sources and conversion scripts are in the Python source distribution and
in the [repository](https://github.com/ss0832/gxtb-rs).
