# Source tables used for offline parameter regeneration

`axtb-0.2.0/` is a subset of the user-supplied axtb 0.2.0 source archive.
Every included upstream file is unmodified, and its SHA-256 is fixed in
`scripts/axtb_import/upstream.lock.json`. The archive hash and the commit
declared in the ZIP comment are also retained there. It is not a complete
checkout or a vendored calculation engine, and none of its scripts are run.

The subset includes the four v2 parameter JSON files, the shared tables and
source definitions used by the importer, two upstream generation scripts
that document data origins/omissions, the specification and license files.
It intentionally contains no `Cargo.toml`: Cargo excludes nested packages
from source archives, while these files must remain available for offline
regeneration. The version and license were read from the supplied complete
archive and are recorded in the lock and `licenses/axtb-0.2.0/SOURCE.json`.

Version 0.4.10 also retains `crates/axtb/src/param/eeq_data.rs` for the
separate comparison of seven existing embedded Rust arrays. The axtb subset
therefore contains 21 pinned files. Run
`python3 scripts/check_embedded_parameter_sources.py` to verify those
5,936 values against the licensed public snapshot. This comparison establishes
current numerical equivalence, not the source originally used to write each
array; it does not change the 151-array baseline conversion.

`dftd4-4.3.1/` is an unmodified subset of the supplied DFT-D4 4.3.1 archive.
`src/dftd4/reference.f90` and its `reference.inc` supply the nine D4 arrays
omitted by axtb's table generator: `dftq/dfth`, `gffq/gffh`, `pbcq/pbch`,
`eeqbcq/eeqbch` and `seccnd3`. This is revision
`1107ea7c7c2131719e306fd57a5f4a1579e2577e`, also identified by axtb's
`gen_tables.py` as its DFT-D4 input. Every included file is pinned in
`scripts/axtb_import/dftd4.lock.json`; the remaining files retain version
and license evidence. The importer preserves axtb's g-xTB `refcn/refcovcn`
tables and default `gxtbq/gxtbh` tables.

`xtb-6.8.0/` is an unmodified subset of the supplied xtb archive. Its original
seven files support the DFT-D4 cross-check, and the English-only 0.4.10
rebuild adds 26 solvation inputs, for 33 pinned files.
`src/disp/dftd4_parameters.f90` and `include/param_ref.fh` provide an
independent source comparison for seven of the DFT-D4 arrays. During every
generation, all 1,623 shared explicit values must be bit-identical: 269
values in each of the six DFT/GFF/PBC charge arrays and nine `seccnd3`
values. The remaining files preserve license and version evidence. Every
file is pinned in `scripts/axtb_import/xtb.lock.json`. xtb's missing
heavy-element entries are supplied by the DFT-D4 snapshot; no additional
availability array or runtime guard is needed.

The added xtb files are 25 `include/param_alpb_*.fh` files and
`src/param/vdwradd3.f90`. They supply the GFN2 ALPB constructors and the
94 D3 radii used to check the existing solvation tables. Unit conversion
is applied by the Rust loader; the TSVs retain the raw source values.

`cpcmx-1.1.0/` retains 106 unmodified files from the supplied CPCM-X archive,
including the 88 `DB/gtb/*.cosmo` solvent surfaces, the gtb/xtb CRS and SMD
parameter sets, solvent metadata, and source/license/version evidence.
`numsa-0.2.0/` retains seven unmodified files, including the SMD descriptor
and radius definitions and their license/version evidence. The input hashes
and archive identities are fixed in `scripts/solvation_sources.lock.json`.
Neither subset is a complete calculation engine, and no upstream code is
executed by the table checker.

Run `python3 scripts/check_solvation_parameter_sources.py` for the expanded
solvation-source comparison. The existing review records transformations,
source transcription corrections and the distinction between comparison of
stored parameters and validation of calculated solvation energies.

The converter distinguishes explicit source values from storage padding.
Z=104-111 have no DFT-D4 reference-count declaration and have zero counts
in the existing g-xTB layout. Within the 372 slots counted by `refn`, U
reference 3, Am reference 5 and Cf reference 6 have no DATA initializers in
DFT-D4's `refsys`, `refcn`, `refcovcn`, `hcount`, `ascale` or `alphaiw`.
Those positions are zero in the retained axtb tables. The converter checks
this correspondence and represents their absent charge entries by local
positive-zero padding, not fitted values or a Fortran initialization rule. The final 21
TSVs contain all 151 original arrays and 83,415 values: 136 axtb arrays,
six local mathematical tables and nine DFT-D4 arrays.

The supplied multicharge 0.6.0 was inspected but is not vendored: its
elemental EEQ-BC coefficients are separate from the D4 reference-charge
tables subsequently found in the DFT-D4 source above.
See `validation/parameters/multicharge-0.6.0-inspection.json`.

Run `python3 scripts/import_axtb_parameters.py --check` from the project root.
The [migration record](../docs/axtb-parameter-migration.md) documents the
source mapping, numerical differences and verification scope.
[Parameter notices](../PARAMETER_NOTICES.md) record the original
LGPL-3.0-or-later terms and the GPL-3.0-or-later terms of the converted
tables in this distribution.

The normal complete-bundle workflow is `python3 scripts/parameters.py --check`
or `--write`. It uses all five source snapshots, reconstructs the 146 table
files and records them in `data/parameters/manifest.json`. The wheel builder
packages the same files under `gxtb_rs/data/parameters/`. The component converters
and checkers remain available for focused source investigations.
