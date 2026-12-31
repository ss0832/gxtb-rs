# gxtb-rs

**Unofficial implementation. Please use this with caution.**


An unofficial, independent Rust implementation of the g-xTB general-purpose
extended tight-binding model: energies, analytic gradients, Mulliken charges,
dipoles, a closed-form analytic Hessian with harmonic frequencies and the SCC
orbital state, TD-g-xTB excited states with analytic excited-state gradients,
polarizabilities, IR/Raman spectra, and 3D periodic boundary conditions with
analytic forces and an analytic stress tensor. With its default settings the
molecular ground state reproduces the official g-xTB reference program
(release **v2.0.1**): across a 72-structure validation matrix total energies
agree to ~1e-7 Hartree and analytic gradients to ~1e-8..1e-5 Hartree/Bohr.

What has an external ground truth and what does not is spelled out in
[docs/guide.md](docs/guide.md#notes-scope-validation-and-conventions) — **read it before trusting a number**. The
molecular single point reproduces the reference program; the analytic
gradient, Hessian and response properties are gated against finite differences
to machine precision, but the excitation energies are not
spectroscopy-calibrated; and the periodic path has no oracle at all, because
the official program is molecular-only.

> **Experimental: periodic boundary conditions and derived properties.**
> The periodic (PBC) path and the property calculations built on top of the
> energy (response properties, spectra, phonon, elastic, dielectric, magnetic,
> spin, solvation and other derived observables) are experimental
> implementations. They are checked for internal consistency, for example
> analytic derivatives against finite differences. They are **not** validated
> against an external reference, and their results may be wrong. Verify any
> such number independently before relying on it.

## Install

In **0.4.9**, the baseline parameter tables were regenerated from pinned
**axtb 0.2.0** (g-xTB 2.0.1) and **DFT-D4 4.3.1** source snapshots, with
**xtb 6.8.0** as an additional source comparison. The 21 TSVs retain all
**151 arrays and 83,415 values**: 136 arrays from axtb, six local mathematical
tables and nine D4 arrays from DFT-D4. No baseline array is omitted. The
DFT-D4 snapshot is the same revision cited by axtb's D4 table generator;
it supplies the optional EEQ-BC reference-charge tables absent from axtb
and from the inspected multicharge 0.6.0 archive.

Of the 151 arrays, 148 are bit-identical to the original 0.4.8 archive.
H0 radii differ in 54 values by at most two ULP (4.44e-16 bohr).
`eeqbcq` and `eeqbch` each differ in 257 values, by up to 0.2751 and
0.1109 elementary charges respectively; these differences exceed roundoff,
and their historical cause is not established. The default `gxtbq/gxtbh`
and g-xTB coordination-number tables are retained. All 414 files under `src/`
(including 411 Rust files) were unchanged during that parameter migration.

The [migration record](docs/axtb-parameter-migration.md) documents the source
mapping, comparisons, padding conventions and validation results.
[Parameter notices](PARAMETER_NOTICES.md) retain the source license evidence.
The Rust calculation tests and wheel/sdist builds were not run for 0.4.9
because this environment had no Rust toolchain; the numerical validation
reported above predates that migration.

Source builds use a release profile with smaller LLVM optimization units.
Pip automatically uses one Cargo job. For native source installation on a
small-memory machine, use `cargo install --path . --locked -j 1`.
[Testing policy](docs/testing.md) covers independent numerical references, Rust, Python and ASE tests, static checks and release artifact verification.

See [release build memory](docs/development.md#v046-release-build-memory) for settings and measurements.

```sh
pip install gxtb-rs-python           # or 'gxtb-rs-python[ase]' for the ASE calculator
```

The wheel bundles the parameter set, inference and training: `gxtb-rs`,
`gxtb-rs-train` and the `gxtb_rs` import work with no checkout.
The installed documentation is available under `gxtb_rs/docs`. The wheel's
package metadata directory contains the GPL text and third-party notices.
From a source checkout, use `cargo build --release -j 1` for both native binaries
or `python -m pip install -e .` for the Python package and both console scripts.

A small trained NN-xTB model ships with the crate and is off by default:
`gxtb-rs --nn bundled molecule.xyz`, Python
`single_point(..., nn_model="bundled")`, ASE `GxTB(nn_model="bundled")`. It
helps for the kinds of molecules and reactions it was trained on and can make
other kinds worse; read [its measured errors](docs/nn-xtb.md#the-bundled-model)
first. Any other GXNN checkpoint is passed by path (`--nn model.gxnn`,
`nn_model="model.gxnn"`). Baseline g-xTB remains the default. The native tools and Python extension
embed the standard tables. Use `--params`, `params=` or `GXTB_PARAMS` to
select external parameters.

## Quick start

```sh
# energy + per-term breakdown + analytic gradient + dipole
target/release/gxtb-rs data/water.xyz
```

```python
from ase.build import molecule
from gxtb_rs.gxtb_ase import GxTB

atoms = molecule("H2O")
atoms.calc = GxTB(params="data/parameters")
atoms.get_potential_energy()   # eV
atoms.get_forces()             # eV/Angstrom, the analytic g-xTB gradient
```

## Documentation

- [Localized-core C, N and O K-edge absorption](docs/nexafs.md)
- [Polarizability, Raman activities and excitations with diffuse functions](docs/diffuse-response.md)
- [Ionic-core virtual orbitals and diffuse-basis attachment spectra](docs/ionic-virtual-orbitals.md)

Start with [the documentation index](docs/README.md). It links the CLI,
Python/ASE and specialist guides, with complete reference and development
evidence kept separately.

- [Worked examples](docs/guide.md#worked-examples) and [supported scope](docs/guide.md#notes-scope-validation-and-conventions)
- [NN-xTB training](docs/nn-xtb.md#nn-xtb-training): workflow, data sources, objective and evaluation
- [Magnetic response and spectra](docs/excited-states-and-magnetism.md#magnetic-response-and-spectra): hypermagnetizability, VCD/ECD and NMR
- [Known issues](docs/guide.md#known-numerical-test-failures) and [release changes](CHANGELOG.md)

#### Every feature, on all three surfaces

Moved to [docs/interfaces.md](docs/interfaces.md#api-reference-every-feature-on-all-three-surfaces): the three-surface feature table (registry
`id`, what it is, the native call, the ASE call) plus the per-API
input/output type reference. Rust tests fail if that table stops listing a
registered feature.

## References

- g-xTB: T. Froitzheim, M. Müller, A. Hansen, S. Grimme,
  *g-xTB: A General-Purpose Extended Tight-Binding Electronic Structure
  Method for the Elements H to Lr (Z = 1-103)*, ChemRxiv (2025).
  DOI: 10.26434/chemrxiv-2025-bjxvt
- ASE: A. Hjorth Larsen et al., *The Atomic Simulation Environment — a Python
  library for working with atoms*, J. Phys.: Condens. Matter **29**, 273002
  (2017). DOI: 10.1088/1361-648X/aa680e
- NN-xTB (neural-network parameter injection): Y. Xia, A. Thie, J. Soon,
  G. M. J. Barca, *NN-xTB: density functional accuracy at semi empirical speed
  with neural network extended tight binding*, Nat. Commun. **17**, 7302 (2026).
  DOI: 10.1038/s41467-026-73184-z
- DC-g-xTB (divide-and-conquer): P. Pracht, L. B. Dittmer, A. J. Müller,
  L. S. Rindt, *Reduced-Scaling g-xTB for Large Molecular Systems through a
  Divide-and-Conquer Approach*, ChemRxiv (2026).
  DOI: 10.26434/chemrxiv.15007156/v1
  (preprint; this entry will be updated once the journal version appears)
- ALPB implicit solvation: S. Ehlert, M. Stahn, S. Spicher, S. Grimme,
  *Robust and Efficient Implicit Solvation Model for Fast Semiempirical
  Methods*, J. Chem. Theory Comput. **17**, 4250 (2021).
  DOI: 10.1021/acs.jctc.1c00471
- Divide-and-conquer (original): W. Yang, T.-S. Lee, *A density-matrix
  divide-and-conquer approach for electronic structure calculations of large
  molecules*, J. Chem. Phys. **103**, 5674 (1995). DOI: 10.1063/1.470549
- DC-xTB: M. Nishida, K. Fujiwara, T. Taketsugu, M. Kobayashi,
  *Divide-And-Conquer Extended Tight-Binding Molecular Dynamics: A
  General-Purpose, Very Large-Scale Quantum Molecular Dynamics Method*,
  J. Comput. Chem. **46**, e70255 (2025). DOI: 10.1002/jcc.70255
- D4 dispersion: E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer,
  S. Spicher, C. Bannwarth, S. Grimme, *A generally applicable atomic-charge
  dependent London dispersion correction*, J. Chem. Phys. **150**, 154122
  (2019). DOI: 10.1063/1.5090222
  The revised D4 term follows the definition in the g-xTB Supporting
  Information.
- EEQ-BC charges: T. Froitzheim, M. Müller, A. Hansen, S. Grimme, J. Chem.
  Phys. **162**, 214109 (2025). DOI: 10.1063/5.0268978
- q-vSZP basis: M. Müller, A. Hansen, S. Grimme, J. Chem. Phys. **159**,
  164108 (2023). DOI: 10.1063/5.0172373
- CPCM-X: M. Stahn, S. Ehlert, S. Grimme, J. Phys. Chem. A **127**, 7036
  (2023). DOI: 10.1021/acs.jpca.3c04382
- COSMO-RS: A. Klamt, J. Phys. Chem. **99**, 2224 (1995).
  DOI: 10.1021/j100007a062
- C-PCM: M. Cossi, N. Rega, G. Scalmani, V. Barone, J. Comput. Chem. **24**,
  669 (2003). DOI: 10.1002/jcc.10189
- Switching/Gaussian surface: A. W. Lange, J. M. Herbert, J. Chem. Phys.
  **133**, 244111 (2010). DOI: 10.1063/1.3511297
- SMD: A. V. Marenich, C. J. Cramer, D. G. Truhlar, J. Phys. Chem. B **113**,
  6378 (2009). DOI: 10.1021/jp810292n
- Born radii: A. Onufriev, D. Bashford, D. A. Case, Proteins **55**, 383
  (2004). DOI: 10.1002/prot.20033
- MRSF-TDDFT: S. Lee, E. E. Kim, H. Nakata, S. Lee, C. H. Choi, J. Chem. Phys.
  **150**, 184111 (2019), DOI: 10.1063/1.5086895; A. Chakraborty, Z. Pei,
  Y. Shao, A. I. Krylov, J. Chem. Phys. **165**, 104101 (2026),
  DOI: 10.1063/5.0340840
- NN-xTB network: I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner,
  G. Csányi, *MACE*, Advances in Neural Information Processing Systems **35**,
  11423 (2022). DOI: 10.52202/068431-0830
- NN-xTB training data: the sources, licences and references are listed in
  [docs/nn-xtb.md](docs/nn-xtb.md#nn-xtb-training).
- DIIS: P. Pulay, Chem. Phys. Lett. **73**, 393 (1980).
  DOI: 10.1016/0009-2614(80)80396-4
- L-BFGS: D. C. Liu, J. Nocedal, Math. Program. **45**, 503 (1989).
  DOI: 10.1007/BF01589116
- Fukui functions: R. G. Parr, W. Yang, J. Am. Chem. Soc. **106**, 4049
  (1984). DOI: 10.1021/ja00326a036
- Atom-centred quadrature: A. D. Becke, J. Chem. Phys. **88**, 2547 (1988).
  DOI: 10.1063/1.454033
- Lebedev quadrature: V. I. Lebedev, D. N. Laikov, *A quadrature formula for
  the sphere of the 131st algebraic order of accuracy*, Dokl. Math. **59**,
  477-481 (1999).
- GB smoothing (SASA): W. Im, M. S. Lee, C. L. Brooks III, *Generalized Born
  model with a simple smoothing function*, J. Comput. Chem. **24**, 1691
  (2003). DOI: 10.1002/jcc.10321
- ADIIS: X. Hu, W. Yang, *Accelerating self-consistent field convergence with
  the augmented Roothaan-Hall energy function*, J. Chem. Phys. **132**, 054109
  (2010). DOI: 10.1063/1.3304922

## License and attribution

This is an unofficial, independent Rust implementation of the g-xTB method as
specified in its published paper and Supporting Information. Numerical
verification used comparisons against reference outputs; the agreement reached
is reported in [docs/guide.md](docs/guide.md#notes-scope-validation-and-conventions). It is not affiliated with,
endorsed by, or maintained by the g-xTB authors, and it is not the
corresponding source for any g-xTB distribution.

Development included independent binary analysis and numerical comparisons.
The baseline parameter tables distributed since 0.4.9 are regenerated from
the identified public source snapshots, plus documented local mathematical
definitions and storage conventions. This change of distributed data source
does not rewrite that development history or assert a clean-room origin for
the whole implementation. See [PARAMETER_NOTICES.md](PARAMETER_NOTICES.md)
for the precise data scope and retained terms.

Author: ss0832
License: GPL-3.0-or-later (see `LICENSE`)

The binary and the Python extension module statically link ~168 Rust crates
under MIT, Apache-2.0, BSD, MPL and other permissive licences, so every
published artifact is a copy of a substantial portion of them and their
copyright and permission notices must travel with it.
**`THIRD_PARTY_NOTICES.md` reproduces those notices in full** and ships inside
both the wheel and the sdist. It is generated from the resolved dependency
graph by `tools/scripts/gen_third_party_notices.sh`; `tests/attribution.rs` fails
when a crate in `Cargo.lock` has no entry, so a new dependency cannot ship
unattributed. Regenerate it after any change to `Cargo.toml` or `Cargo.lock`.

This code was created primarily with Claude AI and ChatGPT+Codex.

