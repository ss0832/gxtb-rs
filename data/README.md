# Data Files

- `parameters/` contains external g-xTB parameter arrays split by model area.
  The baseline tables are regenerated offline from pinned axtb 0.2.0
  (g-xTB 2.0.1) and DFT-D4 4.3.1 sources, with xtb 6.8.0 cross-checks and
  six locally defined mathematical tables. Per-array origins and hashes are in
  `parameters/provenance.json`. The unified inventory is
  `parameters/manifest.json`, covering all 146 table files, their models and
  storage conventions, five public source projects, and eight separate
  embedded-array checks. See [the migration record](../docs/axtb-parameter-migration.md)
  and [parameter notices](../PARAMETER_NOTICES.md). The 125 solvation assets
  have separate xtb, CPCM-X and numsa sources; the
  [0.4.10 review](../docs/license-and-code-provenance-review.md) records their
  comparison and the corrected source transcriptions.
- `nn/nn-xtb.gxnn` is the NN-xTB model that `--nn bundled` selects, compiled
  into the library. Its training data, licences and measured errors are in
  [the NN-xTB documentation](../docs/nn-xtb.md#the-bundled-model).
- `water.xyz` is a small CLI validation input in Angstrom.
- Oracle references (official g-xTB energies, gradients and the parity-case inputs) live in [`validation/oracle/`](../validation/oracle/README.md).

The runtime-loaded TSV/DAT tables can be replaced through the existing
parameter-file/directory interfaces. The separate compiled arrays described
below retain their Rust representations and are not overridden by those files.

## One parameter-management entry point

`data/parameters/` is the canonical distribution tree.
Cargo stages these files in its build output when building the Python wheel.
The installed wheel exposes them under `gxtb_rs/data/parameters/`. The
command below reconstructs every
baseline and solvation table from the pinned public inputs without reading
the existing TSV/DAT values.

```sh
# Read-only verification of all sources, tables, metadata and the canonical bundle.
python3 -B tools/scripts/parameters.py --check

# Regenerate all tables and metadata in the canonical directory.
python3 -B tools/scripts/parameters.py --write

# Independently reconstruct the full 148-file bundle in a separate directory.
python3 -B tools/scripts/parameters.py --output /tmp/gxtb-parameters
```

The bundle comprises 144 TSV files, two DAT files, the existing baseline
`provenance.json`, and the common `manifest.json`. The manifest identifies
model/family, format, storage convention, source and transformation for each
table; it preserves cross-check roles and each upstream license. The eight
Rust arrays are checked in the same operation with their existing dimensions
and units. They remain separate compiled tables rather than additional
runtime-overridable entries in the TSV store.

`--write` validates all source hashes and checks a staged tree before
replacing the canonical directory. If installation fails after the previous
directory was moved aside, it restores that directory. Run calculations
outside the short directory replacement window.
Unrelated entries and symbolic links in a target tree are reported instead of
being silently removed. When using `--root` with another checkout, its
generator code must match the executing checkout so the recorded code hashes
describe the actual generator. Runtime loading and custom `--params`
directories retain their existing interfaces.
