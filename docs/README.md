# Documentation

Start with the guide for your task. Full signatures, derivations and historical
measurements are separate from the everyday workflow.

| File | Contents |
|---|---|
| [guide.md](guide.md) | Worked examples, usage recipes, parameter fitting, supported scope and conventions, known issues |
| [interfaces.md](interfaces.md) | Command line, native Python and ASE, and the feature matrix of all three surfaces |
| [Implementation scope for 0.5.0](guide.md#implementation-scope) | Implemented domains and remaining limits for this version |
| [reference.md](reference.md) | Complete generated API: CLI help, native Python, ASE |
| [sphinx-site.md](sphinx-site.md) | Build the Sphinx site locally or on Read the Docs |
| [periodic.md](periodic.md) | Cells, k-points, stress, slabs/chains and DFPT |
| [excited-states-and-magnetism.md](excited-states-and-magnetism.md) | MRSF-g-xTB and RO-g-xTB, magnetic response, VCD/ECD and NMR spectra |
| [solvation.md](solvation.md) | ALPB, CPCM, CPCM-X, SMD/CDS and parameter sources |
| [nn-xtb.md](nn-xtb.md) | NN-xTB training, data, implementation reference, evaluation and checkpoint identity |
| [theory.md](theory.md) | Response-framework derivations and the generalized-response foundation |
| [design.md](design.md) | The design specification |
| [development.md](development.md) | Implementation ledger, historical audits, performance measurements, release records |
| [axtb-parameter-migration.md](axtb-parameter-migration.md) | The 0.4.9 parameter-source migration, reproducible conversion and numerical comparisons |
| [license-and-code-provenance-review.md](license-and-code-provenance-review.md) | The 0.4.10 follow-up: permission and redistribution evidence, GPL compatibility, code-origin review and its limits |

## Start here

| Task | Guide |
|---|---|
| Install and run a first calculation | [Project quick start](../README.md#install) and [worked examples](guide.md#worked-examples) |
| Use the command line | [CLI](interfaces.md#command-line-usage) |
| Use native Python or ASE | [Python](interfaces.md#python-api-native-atomic-units) / [ASE](interfaces.md#ase-calculator-ev--angstrom) |
| Train or inspect NN-xTB | [Training](nn-xtb.md#nn-xtb-training) |
| Magnetic response, VCD/ECD or NMR spectra | [Magnetic response and spectra](excited-states-and-magnetism.md#magnetic-response-and-spectra) |
| Supported scope and numerical limits | [Validation and conventions](guide.md#notes-scope-validation-and-conventions) / [known issues](guide.md#known-numerical-test-failures) |
| Parameter sources, permission and redistribution | [Parameter migration](axtb-parameter-migration.md), [parameter notices](../PARAMETER_NOTICES.md) and [license and code-provenance review](license-and-code-provenance-review.md) |

## Specialist calculations

| Topic | Guide |
|---|---|
| Cells, k-points, stress, slabs/chains and DFPT | [Periodic systems](periodic.md) |
| ROKS and spin-flip excited states | [MRSF and RO-g-xTB](excited-states-and-magnetism.md#mrsf-g-xtb-and-ro-g-xtb) |
| ALPB, CPCM, CPCM-X, SMD/CDS and parameter sources | [Solvation](solvation.md) |
| Other observables and calling recipes | [Usage](guide.md#usage-recipes-for-the-remaining-entry-points) |
| Baseline TSV parameter fitting | [Fitting](guide.md#parameter-adjustment-and-fitting) |

## Detailed reference

- [Feature matrix and input/output types](interfaces.md#api-reference-every-feature-on-all-three-surfaces)
- Complete generated APIs: [CLI](reference.md#command-line-reference), [native Python](reference.md#python-native-api-reference), [ASE](reference.md#ase-calculator-reference)
- Training: [data and sources](nn-xtb.md#nn-xtb-data-sources-and-selection), [evaluation and evidence](nn-xtb.md#nn-xtb-evaluation-and-numerical-evidence), [implementation reference](nn-xtb.md#nn-xtb-implementation-reference)
- Theory: [generalized response and validation](theory.md#generalized-response-foundation-and-validation), [full derivations](theory.md)
- Theory beside the code: [molecular response](../src/response/THEORY.md), [periodic response](../src/periodic/THEORY.md)
- Formal proofs of indices, signs and derivatives: [validation/formal](../validation/formal/README.md)
- Oracle data (independent g-xTB references and their scripts): [validation/oracle](../validation/oracle/README.md)

The API matrix is checked against `src/features.rs`. The generated reference is
maintained by `tools/scripts/gen_reference_docs.py`; `--check` detects drift.

## Development records

The [testing policy](testing.md) describes scientific verification, interface comparisons, static checks and release artifact tests.

[Performance](development.md#performance-and-measurement-records) summarizes
the baselines; the raw logs it cites are not distributed.
[Historical audits](development.md#historical-implementation-audits), the
[specification](design.md) and the
[implementation ledger](development.md) describe development stages; use
the scope and known-issues chapters for present limitations. The
[v0.4.4 release](nn-xtb.md#v044-bundled-nn-xtb-inference) records model evaluation and installation
evidence. The [v0.4.5 build fix](development.md#v045-default-build-checkpoint-metadata-fix) restores default Rust and
Python-only installation. The [v0.4.6 build settings](development.md#v046-release-build-memory)
reduce release compilation memory. Release changes are in [CHANGELOG](../CHANGELOG.md).

Documentation and CHANGELOG use English and omit operational calendar dates
and clock times. Citation publication dates and measured durations remain.
Versions, settings, update counts and artifact identities identify experiments.
Sources, licenses and numerical evidence are retained in their topic chapters.
