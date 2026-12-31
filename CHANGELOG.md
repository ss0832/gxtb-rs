# Changelog

All notable changes to this project are recorded here. Versions follow
[Semantic Versioning](https://semver.org/); the "unofficial implementation"
caveat in the README applies to every release.

## [0.6.0] - 2026-12-31

### Correction and apology

Earlier releases listed three papers with wrong author names in the README
references. We apologize to the authors for these errors. The correct
references are:

- Y. Xia, A. Thie, J. Soon and G. M. J. Barca, *NN-xTB: density functional
  accuracy at semi empirical speed with neural network extended tight
  binding*, Nat. Commun. **17**, 7302 (2026),
  doi:10.1038/s41467-026-73184-z. The initials of A. Thie and J. Soon and the
  title were wrong.
- P. Pracht, L. B. Dittmer, A. J. Müller and L. S. Rindt, *Reduced-Scaling
  g-xTB for Large Molecular Systems through a Divide-and-Conquer Approach*,
  ChemRxiv (2026), doi:10.26434/chemrxiv.15007156/v1. The initials of
  L. B. Dittmer, A. J. Müller and L. S. Rindt and the title were wrong.
- M. Nishida, K. Fujiwara, T. Taketsugu and M. Kobayashi,
  *Divide-And-Conquer Extended Tight-Binding Molecular Dynamics: A
  General-Purpose, Very Large-Scale Quantum Molecular Dynamics Method*,
  J. Comput. Chem. **46**, e70255 (2025), doi:10.1002/jcc.70255. The initial
  of M. Nishida was wrong, and the title and the co-authors were missing.

### Missing from 0.6.0-alpha.6 and 0.6.0-alpha.7

Seven commits of the open-shell strain work were not in the 0.6.0-alpha.6
and 0.6.0-alpha.7 archives, and neither were their CHANGELOG entries: the
periodic hydrogen fourth-derivative step window, `--mixed-derivatives`, the
exact divide-and-conquer stress of unrestricted runs, the clamped-ion
elastic constants of unrestricted references, and the open-shell fourth
derivatives with one or two strain slots. They were left out when those
archives were assembled; a later check of every work bundle found no other
commit missing. This release contains them; the entries below describe
them.

### Added

- Add the k-point SCF of collinear open shells: `--kpoints N1 N2 N3` with
  `--uhf N` or `--multiplicity M`, the Python `periodic_single_point`,
  `bands` and `dos` with `uhf=` and `kpoints=`, and the ASE `uhf=` with
  `kpts=`. Each spin channel is filled over the mesh with its own Fermi
  level, at zero or finite electronic temperature. Energies, spin densities,
  forces and stress agree with those of the explicit supercell at Gamma (to
  1e-9 Eh or better for NH2, O2, MnO, a CH3 layer and an NH2 chain) and with
  differences of the mesh energy to 2e-8. `--bands` and `--dos` report the
  two channels; the Python report holds the beta channel under `beta`.
- Solve D(q) of a gapped open shell per q, both spins together, instead of
  folding the analytic Hessian of the supercell. The two agree to 1e-11
  Eh/bohr² on NH2, O2, MnO and H2O. A smeared open shell folds the
  Hessian as before, through `folded_open_shell_dynamical_matrix_q`.
- A trained NN-xTB model of 0.21 MB, off by default: `--nn bundled`,
  `nn_model="bundled"`, `load_model("bundled")`. On reactions like those of its
  training the mean error falls from 2.67 to 1.83 kcal/mol; on kinds it has not
  seen it does not improve g-xTB, and some become much worse. The tables are in
  [docs/nn-xtb.md](docs/nn-xtb.md#the-bundled-model).
- `WARNING [nn-xtb]` on the command line, in Python (`UserWarning`) and in ASE
  when a result with a model has not been confirmed by an independent
  calculation: its values are likely to be wrong. `docs/nn-xtb.md`, section
  11.4, lists them.
- `gxtb-rs-train eval --report rows.csv`: the error of every reaction from real
  SCFs, with the model and without it. `eval` runs its structures in parallel.
  A structure whose SCF does not converge is named and left out with its
  reactions; it ended the evaluation before.
- TDA and RPA excitations with the exchange of the antisymmetric part of the
  transition density: `--time-odd-exchange` with `--td`,
  `time_odd_exchange=True` in `excitations`, `td_ecd`, `GxTB.get_excitations`
  and `GxTB.get_td_ecd`, and `TdOptions::include_antisym_exchange`. TDA then
  holds the whole electron–hole attraction. Closed and open shells, energies
  and strengths. Off by default. The results are likely
  wrong (not compared with reference data), and every run warns so.
- `TdState::velocity_amplitudes`, the vector `X − Y` of an RPA state.
- Excitations with diffuse functions and without two-electron integrals:
  `--td N --diffuse`, `diffuse=True` in `excitations` and
  `GxTB.get_excitations`, and `response::diffuse::diffuse_excitations`.
  Energies and strengths of singlets and triplets, TDA and RPA, for isolated
  closed-shell molecules of H, C, N and O. The parameters are those of the
  polarizability. The results are likely wrong, and every run warns so.
- `--polarizability --diffuse` and `--td N --diffuse` take `--nn` (`nn_model=`):
  the ground state is then that of NN-xTB with the given weights, and a warning
  says that the result is likely wrong.
  `--polarizability --diffuse --nn` was refused before. The Raman derivative
  still refuses it.
- Numbers per shell that change these excitations and not the ground state, the
  place for a learned correction, and the derivatives of the energies with
  respect to them: `--excitation-shifts`, `--shift-derivatives-save`,
  `excitation_shifts=`, `ExcitationShifts`.
- The analytic gradient of such an excited state: `--td N --diffuse
  --td-state K`, `gradient_state=K` with `diffuse=True`, and
  `response::diffuse::diffuse_excited_gradient`, for singlets and triplets, TDA
  and RPA, with and without `--time-odd-exchange`. Shifts, `--nn` and degenerate
  states are refused.

### Removed

- `gxtb_rs::nn::checkpoint::no_bundled_weights`. The name `bundled` was refused
  before and now loads the model above.

### Fixed

- Measure the residual of the finite-q conjugate-gradient solve in a positive
  norm. The norm in use before vanishes identically at some zone-boundary q
  and ended the iteration early there.
- The exchange within one f shell had the coefficient 6 in place of 5
  (`2l - 1`), so the energy of a molecule with occupied f orbitals depended on its
  orientation (CeCl3: up to 2e-3 Eh). Energies, forces and all derived
  properties of systems with an f shell change (UF6: 5e-7 Eh; up to 7e-5 Eh in
  the lanthanide and actinide halides of the test set for one state) and agree
  better with the reference program. s, p and d shells keep their values.
- The on-site exchange of an imaginary density had the wrong sign: the
  exchange integral `(uv|uv)` multiplied the conjugate of the density element
  with exchanged indices instead of the element, and the imaginary diagonal of
  `S·P` was dropped. Results on a real density do not change. These do:
  magnetizabilities and their nuclear derivatives, hypermagnetizabilities,
  nuclear shieldings, energies in a magnetic field, Cotton–Mouton constants,
  g-tensors, the paramagnetic part of J couplings, VCD, London ECD and MCD, the
  periodic magnetic responses, `full_complex` Floquet states, and
  polarizabilities and hyperpolarizabilities with `--time-odd-exchange`. The
  operator is now the one of the excitation, spin–orbit and phonon modules,
  and the tests fix its sign with the permutation symmetry of the integrals.
- Magnetic responses of a linear or single-atom state with orbital angular
  momentum (OH, NCO, B) are refused as orbitally degenerate from the symmetry
  of the state. Before, the refusal depended on a curvature that the wrong sign
  had made zero.
- `TdOptions::include_antisym_exchange = true` had the opposite sign in the
  closed-shell TDA of `excitations`: it took the electron–hole attraction out
  of the Tamm–Dancoff matrix instead of completing it. The Rust option was not
  reachable from the command line or Python. It now also serves RPA and
  open shells, which refused it.

### Changed

- Restart an open-shell mesh from a turned start on the supercell and keep a
  lower state. Ferromagnetic NiO on a 2x2x1 mesh first converges to a metal
  0.018 Eh per cell above the insulating state. A lower state whose order
  differs from cell to cell cannot be held by the mesh; it is reported in a
  warning, as is a band filled at some k points only at zero temperature.
  `--keep-degenerate-state` turns the restart off.
- Converge the open-shell reference of the dielectric tensor, Born charges,
  phonons, D(q) and the other torus properties on the k-point mesh of their
  torus. Before, the supercell at Gamma was used, whose spin densities can
  differ from cell to cell. Crystals where they do not differ keep their
  values within the SCF tolerance.
- Refuse analytic third and fourth nuclear derivatives of an open shell on a
  k-point mesh; run the explicit supercell without `--kpoints`.
- Check the SCF state for a saddle of the energy in the orbital rotations.
  - Periodic Gamma cells: after the SCF, the occupied orbitals are turned by
    0.01 rad along a fixed pseudo-random direction and re-converged with a
    direct minimiser; a state that comes out lower by 1e-6 Eh or more is
    taken and probed again. The default SCF stopped on saddles with no
    warning for rock-salt MgO at a = 4.21 Å (lowest eigenvalue of the
    electronic Hessian -0.353 Eh; a minimum 0.085 Eh lower) and LiH at
    a = 4.08 Å (-0.0151 Eh), and a small shear sent LiH to another
    stationary point, so its stress did not follow its energy. This changes
    the energy and every derivative of such cells (MgO: from -6.6905398 to
    -6.7759645 Eh). The probe costs 2.4 to 3 times the SCF time on 2- to
    54-atom cells. Linear and nearly linear cells are not probed.
  - Molecules: the state the SCF reached is kept, so energies stay those of
    the reference g-xTB program, and a saddle is reported with a
    `RESULT LIKELY WRONG` line on the energy and on every derivative. By
    default (`--saddle-check transition-metals`) only molecules with a d- or
    f-block element are checked, by the lowest eigenvalue of the electronic
    Hessian (below -1e-5 Eh is a saddle). Against the 487 records of
    `validation/oracle/official-v2.0.1`, the state is a saddle in 17 of 158
    records with such an element (FeCl2, CuCl2, ten lanthanide trichlorides,
    PuF6, BkCl3, FmCl3, MdCl3, W(CH3)6), in none of the 44 with main-group
    metals only, and in one of the 285 organic records (the benzene cation);
    ferrocene (-0.241 Eh), cobaltocene (-0.113 Eh) and UCl4 (-6.7e-3 Eh) in
    `parity_cases` are saddles too. The check adds 0.1 to 0.8 s per SCF on
    the molecules measured (cisplatin 0.01 to 0.15 s, ferrocene 0.13 to
    0.72 s, cobaltocene 0.10 to 0.87 s, GdCl3 0.03 to 0.81 s).
    `--saddle-check all` checks every molecule, `--saddle-check off` none;
    `--descend-saddle` (`descend_saddle=True`) follows the lowest mode down
    to a minimum, which is then not the reference program's state
    (ferrocene: from -20.7656605 to -20.8995117 Eh).
  - Not checked: closed-shell k-point stacks, smeared references and runs in
    an electric or magnetic field.
  `--keep-degenerate-state` (`keep_degenerate_state=True`) keeps the state of
  a cell as the SCF leaves it and prints one `RESULT MAY BE WRONG` line
  saying that it was not checked. New `GeneratedScfOptions` fields
  `saddle_check` and `descend_saddle`, new `GeneratedScfState` field
  `saddle_reference`; the Python functions and the ASE calculator take
  `saddle_check=` and `descend_saddle=`.
- Retry a non-converging SCF with a direct minimiser whenever the caller
  named no mixer, at integer occupation and in no magnetic field. Before,
  only open-shell molecules with a degenerate shell were retried; the
  default mixers of ferrocene, cobaltocene and UCl4 stopped after 500 cycles
  at tight tolerances.
  The retry also runs with `--keep-degenerate-state` (before, that flag
  turned it off and such an SCF stopped with an error); the SCFs inside the
  settling steps choose their own mixer and are not retried.
  A molecule converged this way prints one `RESULT MAY DIFFER FROM THE
  REFERENCE PROGRAM` line: the reference program converges with its own
  mixer and may reach another solution.
- Document that the default settling of a degenerate shell reaches a lower
  state than the reference g-xTB program for some open-shell molecules
  (validation/oracle structures: NdCl3 -0.129 Eh, FmCl3 -3.1e-3, PmCl3
  -1.8e-3, DyCl3 -1.6e-3, HoCl3 -1.2e-3, CuCl2 -6.4e-4, PrCl3 -6.7e-5, the
  benzene cation -5.6e-5).
  `--keep-degenerate-state` keeps the SCF's own state, which matches the
  reference program within 2e-7 Eh for these. The oracle energy comparison
  (`tests/oracle_energies.rs`) now runs with that setting, so it compares
  the same states; its tolerance (1e-6 Eh) is unchanged.
- Retry and settle the SCF of an open-shell molecule with a degenerate shell
  in a uniform electric field. In a field of 1e-4 a.u., CH3O distorted by
  0.01 or 0.03 Å stopped after 500 cycles of the default mixer, and at the
  symmetric geometry the state depended on the mixer by 3.2e-7 Eh.
- Choose the step window of the periodic hydrogen fourth-derivative test
  from the data instead of always using the two finest steps. The finest
  step sits on the rounding floor there, so the test failed by 8.9e-5 on
  either route. It now takes the finest three steps whose differences fall
  by the expected factor of 4, and passes on both routes: the analytic
  values agree with the extrapolation to 2.4e-6 on a scale of 10.
- Add `--mixed-derivatives`, the Python `analytic_mixed_derivatives` and the
  ASE `get_analytic_mixed_derivatives` for mixed analytic third and fourth
  derivatives over displacement, strain and field slots, on molecules and
  cells, closed or open shell. Before, these were reachable only from Rust.
  On H2 a Cartesian quadruple matches `analytic_quartic_force_constants`.
- Report the exact divide-and-conquer stress for unrestricted runs as well
  as restricted ones. The periodic DC report now uses it for an open-shell
  cell; before, it used the assembly stress with a warning. On a periodic
  chain of waters capped by a CH3 radical it agrees with free-energy strain
  differences to 1.5e-9 Eh/bohr³, where the assembly stress was off by
  4.7e-7.
- Compute the clamped-ion elastic constants of an unrestricted (open-shell)
  cell analytically. `--elastic`, `--christoffel`, the moduli report and the
  Python `elastic` call now take the analytic route for such a cell; before,
  they fell back to stress differences. This changes which route runs by
  default for open-shell cells, and the printed route says so. On an
  NH2-radical cell all 36 entries agree with the frame-corrected stress
  difference to 1.5e-8 Eh/bohr³ on a scale of 2.6e-3, and a closed-shell
  cell run through the unrestricted loop reproduces the restricted tensor
  to 3.6e-11.
- Compute the relaxed-ion elastic constants of an unrestricted (open-shell)
  cell analytically: `--elastic --elastic-relax-ions`, `--elastic-moduli`,
  `--christoffel` and the Python `relax_ions=True` relax the reference once
  and subtract the internal-strain term, as for a closed shell. Before, they
  relaxed the atoms at twelve strained cells and differenced the stress. This
  changes the default route, and at a cell under stress also the tensor:
  the analytic one is the second energy derivative, the difference is that
  of the Cauchy stress, and the two differ by the stress terms given in
  `src/elastic/mod.rs`. `--elastic-fd` keeps the difference. On an NH2-radical
  cell all 36 entries, the shear ones included, agree with stress
  differences at relaxed strained cells to 1.4e-7 Eh on a scale of 0.46 Eh
  (times the cell volume).
- Compute the analytic third derivatives of an unrestricted (open-shell) cell
  with two strain slots, all strain pairs including the shears
  (`--mixed-derivatives "c0,e0,e4"`, Python `analytic_mixed_derivatives`).
  Before, a second strain slot was refused. On an NH2-radical cell the 36
  ordered pairs agree with displacement differences of the analytic elastic
  tensor to 2.3e-8 relative. Three and more strain slots per tuple are still
  refused by name.
- Warn when an open-shell mixed derivative holds strain slots whose values have
  not been compared with finite differences: third order with one strain other
  than xx, fourth order with one strain other than xx or with a pair other than
  xx, yy. The values themselves are unchanged.
- Speed up the analytic elastic constants and internal strain of a cell. The
  potential of the anisotropic electrostatics is built only for the moment
  coefficients up to half the order (the interaction is symmetric), the
  moments about the second centre of a shell pair follow from those about the
  first, the strain Focks are built once, and the internal strain evaluates
  two strains at a time in parallel. For the 3-atom NH2-radical cell on 4
  cores the clamped-ion tensor takes 8.0 s instead of 13.5 s and the
  relaxed-ion one 19.5 s instead of 43.5 s. The printed tensors are the same.
- Compute analytic fourth derivatives with one or two strain slots on an
  unrestricted (open-shell) periodic cell. Before, any strain slot there was
  refused. On an NH2-radical cell, one strain slot agrees with the strain
  difference of the analytic cubic to 3.6e-8 on a scale of 0.092, and two
  strain slots agree with the displacement difference of the two-strain
  cubic to 2.9e-9 on a scale of 0.071.

### Documentation

- Correct the DOI of the Olsen and Jørgensen response-function paper to
  10.1063/1.448223.
- Correct the authors of *Formulation of magnetically perturbed
  time-dependent density functional theory* to Seth and Ziegler.
- Correct the source of the two-dimensional Ewald sum used in the slab test to
  Parry (1975) and Grzybowski, Gwóźdź and Bródka (2000).
- Add the missing references for the implemented methods and the NN-xTB
  training data, and the published versions of preprints.

### Planned for 0.6.1

These are not in this release; the requests that need them are refused
with a message that names what is missing.

- Analytic third and fourth derivatives of open-shell cells with three or
  more strain slots. Tuples with one or two strain slots are carried; a
  warning names the strains whose values have not been compared with finite
  differences.
- Shifted (not Gamma-centered) k-point grids.

## [0.6.0-alpha.7] - 2026-12-31

### Added

- Slabs with a dipole across them (`pbc="T T F"`), which were refused. The
  lattice sum of a slab contains the slab dipole term
  ([Yeh and Berkowitz 1999](https://doi.org/10.1063/1.479595)) as a pair kernel
  for charges, dipoles and quadrupoles, so it enters the energy, the orbital
  energies and every derivative. Results no longer depend on the vacuum beyond
  an exponentially small rest. The report and
  `periodic_single_point()["vacuum_potential_step"]` (ASE:
  `calc.vacuum_potential_step`, in V) give the difference of the potential on
  the two sides. Polar chains are still refused.
- Derivatives of the NN-xTB energy with the shifts that follow the structure,
  for closed and open shells, molecules and cells, and for models that read
  charges and spins: forces, stress, Hessians, third and fourth derivatives,
  VPT2, IR, Raman and hyper-Raman tensors, anharmonic intensities, elastic
  constants, equations of state, phonons, Grüneisen parameters, Born charges
  and piezoelectric constants. The tests compare each with differences
  (`docs/nn-xtb.md`, section 11.4), and the warnings of 0.6.0-alpha.6 are gone.
- Linear response with an NN-xTB model: polarizabilities at any frequency and in
  a magnetic field, hyperpolarizabilities, excitation energies (TDA and
  Casida), stability, magnetizabilities, nuclear shieldings, spin
  susceptibilities, dielectric tensors and Berry-phase polarizations. `--nn`,
  `nn_model=` (69 Python functions) and `GxTB(nn_model=...)` take a model there.
- Hessians of NN-xTB in ALPB, in CPCM-X (both modes) and in a uniform field for
  every kind of model, and IR and Raman tensors in ALPB, self-consistent CPCM-X
  and a uniform field.
- The dipole spectrum at every frequency from one Krylov space
  (`--lanczos-spectrum`, `lanczos_spectrum`, `get_lanczos_spectrum`).
- The quantum metric of the occupied bands of an insulator and the conductivity
  sum rule it fixes (`--quantum-metric`, `quantum_metric`,
  `get_quantum_metric`).
- Extend the script that builds a training subset from SPICE 2.0.1. The subset
  covers all ten kinds of SPICE data, from ion pairs of 2 atoms to solvated
  molecules of 110. The earlier sample stopped at 36 atoms, and a fault in the
  reader left out every molecule of fewer than eight.
- Add `tools/scripts/prepare_nn_corpus_reactions.py`: training manifests of
  reaction barriers and energies from RDB7 and of atomization energies from
  MSR-ACC/TAE25, from the authors' deposits. `gxtb-rs-train fit` takes
  `force_seed`, so that the force frames of an epoch can be drawn anew without
  changing the initial weights.
- `gxtb-rs-train fit --continue` goes on with a fit that was stopped, after its
  last whole epoch, to the same weights bit for bit. The state is in a file
  beside the checkpoint (`model.state`) while the run is unfinished.

### Changed

- Third and fourth nuclear derivatives (cubic and quartic force constants) and
  VPT2 in ALPB, CPCM or CPCM-X print one `WARNING [solvation]` line each: the
  cavity of ALPB is smooth only to the first derivative and that of CPCM and
  CPCM-X only to the second, so these values can jump where a cavity point
  crosses a switching edge. The values are unchanged; the Hessian and the gas
  phase print nothing.
- Derivatives of an open-shell state that fills one component of a degenerate
  shell (CH3O, C5H5, C6H6+, CH4+ near their symmetric geometry) print one
  `WARNING [degenerate-shell]` line: the Hessian (also in its `warnings`), the
  static and frequency-dependent polarizabilities, the dipole derivatives, the
  Raman tensor, the first and second hyperpolarizabilities and the cubic and
  quartic constants. They are the exact derivatives of that state, but the
  states that fill the other components lie close by, so differences of
  energies and finite-field runs follow them only over a range about as large
  as the distance from the symmetric geometry, and the values grow without
  bound there (the polarizability trace of symmetric CH3O is 4150 bohr^3). The
  values are unchanged. The warning comes when the SCF settles such a state and
  goes, once, as the geometry moves away (CH3O: up to 0.06 Å, not from 0.1 Å).
- The settling of open-shell states on a degenerate shell no longer runs on a
  cell: its symmetry operations and spin moments are those of a molecule.
- `--keep-degenerate-state` prints one line saying that it was taken.

- For slabs without a dipole the energy, forces and stress are unchanged. Their
  orbital energies shift by one constant (they are now measured from the middle
  of the two vacuum levels), and Hessians and phonons change for motion along the
  normal, which makes a dipole: the former values belonged to a stack of slabs.
  `pbc="T T T"` over the same cell still gives the stack.
- Periodic calculations are faster: on four cores the forces of 64 NaCl atoms
  take 3.7 s (87 s before), those of 64 urea atoms 1.8 s (56 s), the stress of
  16 urea atoms 0.9 s (60 s) and the energy of 216 NaCl atoms 21 s (101 s).
  Images are summed before the spherical transform and response sets, the
  lattice sums of the multipole and dispersion interactions are formed once per
  geometry, three-body dispersion visits each triangle once, and the k-point SCF
  multiplies its matrices per k point. Energies, forces and stresses change in
  the last digits (about 1e-13); a k-point SCF stops within its convergence
  threshold of the former result (5e-11 Eh in the total energy).
- Molecular calculations take the same integral kernels: the energy and gradient
  of imatinib (68 atoms) take 1.1 s (3.9 s before). Values change in the last
  digits (about 1e-14 in gradients). `DIAG_GENERAL_IMAGE_INTEGRALS=1` restores
  the former integral route.
- Vectorized loops use AVX2 where the CPU has it, chosen at run time. The result
  has the same bits with and without it. `GXTB_RS_SIMD=baseline` turns it off;
  `gxtb_rs::simd` in Rust and `gxtb_rs.simd_instruction_set()` in Python name the
  route in use.
- The gradient of a cell no longer builds its derivative matrices in memory: 64
  NaCl atoms need 0.14 GB (2.2 GB before). `DIAG_MATERIALIZED_GRADIENT=1`
  restores the former route.
- The analytic Hessian of a cell sums the second derivatives of its integrals,
  multipoles, dispersion, repulsion and reference charges over the images first
  and applies the chain rule once: 2 NaCl atoms take 0.4 s (56 s before), a BN
  layer 0.07 s (10 s). Molecules take the same kernels. Values change in the last
  digits (at most 1e-13 Eh/bohr² in these cells). In Rust the `step` argument of
  `DispersionSecondDerivatives::atm_frozen_density_hessian` has no effect any
  more.
- The third and fourth derivatives and the strain derivatives of a cell evaluate
  the three-body dispersion once per triangle and its damping once per pair: the
  cubic force constants test of an NH2 crystal takes 77 s, against 249 s without
  this change.
- Forces on a k-point grid no longer store derivative matrices of the supercell
  and evaluate the atom pairs of one cell only.
- **Values of cells change.** The dispersion sums of a cell stopped at a distance
  (pairs at 60 bohr, triangle edges at 25), so the energy jumped when neighbours
  crossed it: by up to 6e-5 Eh in CsI. They now fade out beyond that distance, to
  70 and 32 bohr, with a switch that is four times differentiable, in energies,
  forces, stress, Hessians and all higher derivatives. The energy changes by
  +9e-6 Eh for NaCl, +3e-5 for CsI, −6e-6 for a BN layer (2 atoms each) and
  +2.8e-5 for urea (16 atoms), pressures by up to 0.005 GPa. Molecules do not
  change. The Rust structure `D4SRevParameters` has the new field `periodic`.
- The IR and Raman tensors of NN-xTB are analytic. They were differences over
  displaced structures.
- Rust API: `nn::consistent_hessian` has no `step` argument, and the
  `step_bohr` option of the NN-xTB spectra has no effect.
- Optimizers: `initial_step` sets the length of the first step only. It scaled
  every quasi-Newton step before, so the relaxation of the ions behind
  `--elastic-relax-ions` could stop at its 100 iterations, and
  `optimize_periodic` in Python (default 0.05) took many more steps than it
  needed. The minima are the same.
- With a model, derivatives that hold the shifts fixed are refused by name:
  gradients and Hessians of excited states, the geometry derivatives of the
  magnetizability and the optical rotation, and vibronic couplings.

### Fixed

- Python and ASE say with a `UserWarning` when a structure holds elements that
  the NN-xTB model was not trained on. The command line said so already. The
  text names the elements and also says how the atoms beside them are treated.
- `GeneratedScfOptions::periodic_matrix_free_ewald` (Rust only, off by default):
  the energy of the converged state lacked the second-order charge term without a
  word (0.03 Eh for a layer of HF).
- Settle open-shell states on a degenerate shell, so the energy, gradient,
  Hessian and responses no longer depend on how the molecule is oriented or
  where the SCF started:
  - Nearly linear π radicals (NCO, CO₂⁺, N₂O⁺, NCS, HCCH⁺, NCCN⁺ and others)
    are put on the lower of the two symmetric orientations of the π shell.
    The soft turn of the shell is solved in the response (by block
    elimination) where its curvature is resolved, from bends of 1e-4 Å up.
    Below that the result is returned with `WARNING [reference] RESULT
    LIKELY WRONG` and `converged = false`, as in alpha.6. Values change from
    alpha.6 where alpha.6 kept another orientation: HCCH⁺ bent by 1e-2 Å has
    its bend at 563.2 cm⁻¹ (728 before), and NCCN⁺ no longer stops.
  - Open-shell states that fill one component of a shell degenerate in the
    symmetry of their geometry (CH₃O, C₅H₅, C₆H₆⁺, CH₄⁺ and others with a C₃
    to C₈ axis or an S₄, S₆, S₈ axis, at or up to about 0.2 bohr from the
    symmetry) are converged tightly, followed down from a saddle in the
    orbital rotations, and compared with their neighbouring minima. The
    lowest is kept. Before, CH₃O's polarizability ranged from 3566 to 8894
    bohr³ (once 199215) between orientations with no warning, and a start
    on a saddle was refused. Where the default open-shell mixer does not
    converge on such a molecule, the SCF is solved again by direct
    minimisation (GDM); the state's `scc_options` shows the mixer used.
  - These molecules need more SCFs: CH₃O's SCF takes 0.26 s (0.016 s before),
    its Hessian 0.74 s. Molecules that break no symmetry pay only a
    permutation test of the frame and are bit-identical to before (water,
    CO₂, CH₃, HCN, NO₂, NH₃⁺, benzene, allyl), in the same time.
  - New option `GeneratedScfOptions::settle_degenerate_shell` (default
    `true`; replaces `orient_pi_shell`, which no release had), CLI
    `--keep-degenerate-state`, Python `keep_degenerate_state=` on every
    molecular entry point and in the ASE calculator: keep the state where
    the SCF stopped. New report fields `GeneratedScfState::pi_orientation`
    and `GeneratedScfState::degenerate_shell`.
  - The decision rules are proved with Kani (13 properties, each checked to
    fail when its rule is broken on purpose; `validation/kani/orientation`).
- NN-xTB: a trained atom no longer reads a neighbour whose element was not in
  the training data. It read an untrained row of weights, so energies and
  derivatives of such structures depended on the initial weights: by up to
  6 kcal/mol for TiCl4 with a test model. The energies of structures that hold
  an element outside the training change; all others keep every bit.
- NN-xTB with post-SCF CPCM-X: the Hessian holds the network's share of the
  restoring free energy. It was missing, by up to 3e-3 Eh/bohr^2 for water
  with a test model, and with it the frequencies were off.
- ASE: `efield=` of the calculator is refused by the 29 `get_*` methods that
  have no field (magnetic, Floquet, conceptual-DFT and X-ray properties among
  them). They returned the values without the field. `get_stability` and
  `get_magnon` now hand the field on.
- ASE: `get_conceptual_dft` returns `ionisation_potential` and
  `electron_affinity` in eV and the softnesses in 1/eV, and
  `get_spin_conceptual_dft` returns `chemical_potential`, the hardnesses, the
  charge-spin coupling, the softnesses and the densities of states in eV units.
  They were in hartree beside chemical potentials in eV.
- ASE: `get_electron_phonon` returns `omega_log`, the frequency grid, the
  phonon smearing and the area under the spectral function in eV and the
  density of states in states/eV, and `nearest_band_offset` as the multiple of
  the smearing that it is. The first four were in atomic units, and the last
  was multiplied by the hartree in eV.
- ASE: the terms of the energy in `get_magnetic_field_state` (`charge_terms`)
  and `get_magnetic_field_gradient` (`energy_breakdown`), and the orbital
  energies and Fermi levels in `get_electronic_structure`, are in eV like the
  energies beside them. They were in hartree.
- ASE: `get_cotton_mouton` uses the solvent, field, temperature, model and SCF
  settings of the calculator. It returned the gas-phase value whatever they
  were. `cotton_mouton` in Python takes them too.
- Command line: 46 options that only configure another request, such as
  `--elastic-relax-ions` for `--elastic` or `--bfield-no-tmag` for `--bfield`,
  are refused when that request is missing. The message names the request. They
  were ignored.
- Free energy at an electronic temperature: `free_energy` of a periodic
  calculation from Python and ASE holds the entropy term (it was the internal
  energy, and `electronic_entropy` was 0). The optimization of a molecule,
  the equation of state, the quasi-harmonic volume scan and forces by
  differences use the free energy, whose derivative the forces are. Without an
  electronic temperature nothing changes.
- Electronic temperature: the occupations of a molecule hold the number of
  electrons to rounding. They were accepted within 1.5e-8 electrons, which left
  steps of up to 5e-9 Eh in the energy and 1e-6 in differences of it.
- A calculation in a process that Python made with `fork` (the default of
  `multiprocessing` on Linux before Python 3.14) waited without end, because the
  threads of the parent do not exist there. Such a process now starts its own.
- The response solvers refused a reference with a flat direction only if
  its curvature rounded to a negative number. A curvature below 1e-12 Eh is now
  refused whatever its sign.
- After a panic in another thread the divide-and-conquer SCF no longer
  named a limit cycle of the charges.
- Fix a panic ("RefCell already borrowed") when SCF densities are built on
  several rayon threads at once, as a finite-difference Hessian or a caller's
  own parallel loop does: the work buffer of the density product was held
  across faer's parallel product, and a waiting worker could start another
  density on the same thread. Values do not change.
- Fix a possible deadlock in the analytic Hessian with self-consistent CPCM-X:
  the shared value cache was filled under a `OnceLock` initialization guard
  from inside the per-coordinate parallel loop, and its fill runs parallel
  solves. It is now built outside the guard (racing callers may build it more
  than once and all use the first). Values do not change.

## [0.6.0-alpha.6] - 2026-12-30

- Add `--diffuse` for `--polarizability` and `--raman`: the linear response with
  added diffuse functions on the unchanged g-xTB ground state, without
  two-electron integrals, with analytic nuclear derivatives. It covers isolated
  closed-shell molecules of H, C, N and O in the gas phase and is experimental.
  Python and ASE take `diffuse=True` and `memory_limit_mib=` in
  `polarizability` / `get_polarizability` and `vibrational_spectra` /
  `get_vibrational_spectra`. Rust has the module `response::diffuse`, and
  `VibrationalOptions` has the new field `diffuse`. Results without the option
  do not change. [Model and accuracy](docs/diffuse-response.md)
- Remove the fixed size limits of the extended-basis (`--extended-tda`,
  `--extended-rpa`, their gradients and Hessians), ionic and guide-CI
  calculations: 64 AOs, 768 particle-hole pairs and 256 augmented AOs. A
  calculation now compares its estimated memory with the available memory, or
  with a limit given by `--ionic-memory-limit MIB`, `memory_limit_mib=` in
  Python and ASE, or `memory_limit_bytes` in `ExtendedTdOptions` and
  `IonicVirtualOptions`. The two Rust option structures have this new field.
  Building the packed integrals takes half the peak memory it took before.
- UNVERIFIED: derivatives of the NN-xTB energy along the path of the
  network's shifts. The Hessian of open shells and cells, the forces and stress
  of open-shell cells, the third and fourth nuclear derivatives and VPT2 now run
  with `--nn` (and, except for the third and fourth derivatives, with
  `nn_model=` in Python and ASE). They print a warning: the code is unfinished
  and most of it has not been compared with differences. Models that read
  charges and spins are refused there. See `docs/nn-xtb.md`, section 11.4.
- The parameter slopes of a closed-shell cell with an NN-xTB model come from
  one converged SCF for all classes. Four classes took differences of 14 SCFs
  per atom before. Forces and stress agree within the error of those differences.
- Fix the analytic Hessian of linear molecules with a partly filled π shell
  (radicals such as OH, NO, CN and NCO, triplet O₂, and singlets such as O₂
  and NH, restricted or not). The rotation of the shell about the axis is
  free, and the response solves now run in its complement. Before, the
  Hessian failed in about half of the orientations of the molecule, and more
  often when the SCF started from another geometry's density (a scan, an
  optimization step, `--stab-follow`). It now gives one Hessian in every
  orientation. Molecules without such a shell get bit-identical Hessians.
- Decide whether a molecule is linear the way the vibrational analysis does
  (by its moments of inertia), so the response and the projection of the
  frequencies agree. A bend of 1e-6 Å used to count as linear in one and bent
  in the other, which mixed the two bending frequencies of a π radical.
- Flag the Hessian of a NEARLY linear molecule with a partly filled π shell
  whose turn about the axis is soft (curvature below 1e-3 Eh). The result is
  still returned, with a `WARNING [reference] RESULT LIKELY WRONG` line that
  says which values are affected (the bending block and everything built on
  it) and what to do (start the SCF fresh, without a density from another
  geometry), and the Hessian is reported as not converged (`converged =
  false`, provenance `Unconverged`, "UNCONVERGED" on the command line). This
  release errs on the safe side: a correct result gets the warning too.
  Before, such a run could return a wrong bending frequency with no warning
  (655 cm⁻¹ for NCO bent by 1e-6 Å, against 567.5 and 668.2 for the two
  orientations of the shell; 600 to 657 against 542.9 for CO₂⁺). When a
  response solve stops on negative curvature, so there is no value, the error
  says why.

## [0.6.0-alpha.5] - 2026-12-28

- Complete the derivatives of the additive CPCM-X mode (`--cpcmx-mode
  post-scf`). Dipole moments, IR and Raman intensities, frequency-dependent
  polarizabilities and hyperpolarizabilities, mixed nuclear and field
  derivatives, magnetizabilities, nuclear shieldings, excited-state surfaces,
  and the Hessians of RO-g-xTB, GKS and MRSF-TDA references include the
  response of the restoring free energy, for closed and open shells and at a
  finite electronic temperature where the reference has one. Energies,
  gradients, dipole moments and polarizabilities in a magnetic field do too.
  Some of these were refused before, and some left the restoring part out.
- Differentiate the surface term of the SMD model analytically for every
  solvent, the pair tensions included.
- Speed up solvated derivatives: the cavity equations are solved in the nuclear
  variables alone. The post-SCF CPCM-X Hessian of water takes 12 s where it
  took 106 s, and its IR intensities 13 s where they took 152 s.
- Take `cpcmx=` and `cpcmx_mode=` in every Python function that takes
  `solvent=`, and in the ASE methods on them. The functions that describe the
  density of the conductor in the post-SCF mode warn about it, and the command
  line prints the same line.
- Report the origin of a GKS Hessian in Python as `hessian_provenance`.
- Serve the mixed nuclear and field third derivative of open shells
  (`analytic_third_derivatives_along`), with and without a solvent. The
  anharmonic IR intensities of an open shell (`--anharm-intensities` and
  `anharmonic_intensities` in Python) were refused before.
- Correct the dipole moment of the post-SCF CPCM-X mode. It was the moment of
  the conductor density and is now the field derivative of the energy.
- Correct NN-xTB in the post-SCF CPCM-X mode. The gradient left the density
  response out of the network's part, and `nn::consistent_energy` returned the
  energy without the free energy of the solvent or the electronic entropy.
- Record two changes of 0.6.0-alpha.1 that change values and that its entry
  left out. The full-operator London phase (`FullOperator`) scales the diatomic
  overlap with the projectors of the bond, so its energies no longer depend on
  the azimuth of the bond frame; values change for systems with p or d shells
  in a magnetic field. The smooth `erf` partition of DC-g-xTB uses the
  full-precision error function in place of a fit with an error of 1.5e-7, so
  its energies change by about 1e-7 Eh.
- Take three SCF snapshots of the tests again (closed-shell water, a water
  crystal and cobaltocene). The earlier files came from before 0.5.0 and were
  less converged; new tests check the stored states for convergence. No
  calculation changes.
- Rust API: `cosmors::geometry_gradient` is removed, and
  `NonElectrostaticReport` holds the surface term in `cds` with its gradient in
  `cds_gradient`.
- Let the NN-xTB network read charge and spin. A model trained with `[model]
  density_head = true` adds an energy that depends on the atomic charges and
  spin moments of the SCF, at most 0.05 Eh per atom. It is part of the SCF
  functional, so gradients, stress, polarizabilities and excitation energies
  include it. `--nn`, `nn_model=` and `GxTB(nn_model=...)` run such a model
  without a further option. Older weight files give the results they gave.
- Refuse damaged NN-xTB weight files: cut or extended files, sizes that do not
  match the header, weights that are not finite and stored responses with
  numbers that are not finite.
- Add `[fit] subset_weights` and `[output] report` to `gxtb-rs-train fit`: an
  extra weight for chosen data sets, and a table of the error of every training
  and validation row with and without the correction.
- Add scripts that build a training subset from SPICE 2.0.1 and grouped
  cross-validation folds.
- Compute analytic quartic force constants several times faster, with the
  same values. Each density-carrying term of the frozen functional now builds
  its integrals only to the geometry order it reads, and the terms on four
  (three) Cartesian slots use the polarization identity over one-variable
  Jets. On eight methanol quadruples the quadruple stage went from 9.0 s to
  0.9 s; on four CH2F-radical quadruples the whole run went from 5.8 s to
  1.2 s (4 threads). The largest change in any value is 2e-15 absolute. The
  old route stays reachable with `DIAG_QUARTIC_UNSTAGED=1` and
  `DIAG_QUARTIC_UNPOLARIZED=1`.
- Report the exact divide-and-conquer gradient for unrestricted runs as well
  as restricted ones: one adjoint per spin channel, coupled through the
  unrestricted response kernel. On a water chain capped by a CH3 radical it
  agrees with the free-energy difference to 3.6e-11 Eh/bohr, where the
  previous assembly gradient was off by 1.2e-4. The stress of an unrestricted
  DC run still uses the assembly route and says so.
- Compute the mixed analytic third derivatives with one strain slot on an
  unrestricted (open-shell) periodic cell. The new per-spin strain response
  supplies the first-order strain legs. On an NH2-radical cell the third derivatives
  Φ(R,R,ε_xx) agree with the strain difference of the analytic Hessian to
  2.5e-7 on a scale of 1.1. Open-shell fourth derivatives with a strain
  slot, third derivatives with more than one, the open-shell elastic
  constants and the open-shell DC stress are still refused by name.

## [0.6.0-alpha.4] - 2026-12-27

- Compute forces and stress of periodic cells on the NN-xTB energy. The
  parameter shifts follow the atoms and the cell in both. The command line
  (`--nn`, also with `--opt`, `--stress` and `--cell-opt`), Python
  (`periodic_single_point` and `optimize_periodic` with `nn_model=`) and ASE
  (`GxTB(nn_model=...)` with energy, forces and stress) take cells.
- Correct `--nn --stress` and `--nn --cell-opt`. The stress they used left the
  parameter shifts out.
- Compute IR and Raman spectra on the NN-xTB energy (`--nn` with `--ir` or
  `--raman`, `vibrational_spectra(nn_model=)`, ASE `get_vibrational_spectra`).
  The parameter shifts follow the atoms in the dipole and polarizability
  derivatives.
- Refuse `--nn` with drivers that displace or strain the structure at the
  shifts of the input geometry (`--elastic`, `--phonons`, `--eos`, `--toec`,
  `--cubic-fc`, `--born-charges`, `--piezo` and related options). Their results
  did not belong to the NN-xTB energy.
- Add `gxtb-rs-train fit`: train an NN-xTB model on stored electronic
  responses. One SCF per structure is kept in a file that later runs share, and
  an epoch then costs network passes only. It trains reaction energies and
  forces, for closed and open shells, and re-anchors on real SCFs. `[fit]
  classes` restricts the correction to chosen parameter classes.
- Add `gxtb-rs-train compact`, which writes a finished checkpoint in single
  precision at half the size.
- Speed up small networks: the activation no longer calls the C library's
  exponential. Forward passes of the `lite` size take an eighth of the time and
  reverse passes a quarter.

## [0.6.0-alpha.3] - 2026-12-26

- Compute the analytic excited-state gradient and Hessian of periodic cells and
  optimize excited states in a fixed cell, for singlets, triplets and open
  shells, TDA and RPA. The command line (`--td-state`, `--td-hessian`,
  `--opt-excited`), Python (`excitations` and `optimize_excited_state` with
  `cell` and `kpoints`) and ASE (`get_excitations`,
  `get_optimized_excited_state`, and `excited_state=` for energy and forces at
  the Γ point) take them.
- Extend the analytic excited-state Hessian to triplet roots above the lowest
  and to RPA roots of molecules with degenerate orbitals.
- Extend the Herzberg–Teller transition-dipole derivatives to RPA, to every
  root and to open shells.
- Sum the EXAFS Debye–Waller factors of a crystal over its phonons on a q grid
  (`--exafs-qgrid`, `qgrid=`). Supplied values keep working.
- Analyse the stability of an unrestricted reference against complex and
  spin-mixed orbitals (`external-complex`, `external-generalized`). Both are
  now part of the default analysis of an open shell, whose `stable` verdict
  covers them.
- Follow an external instability into the complex noncollinear spinor SCF on
  request (`--stab-follow-external`, `follow_external=True`).
- Convert `lowest` and `resolution` of the ASE method `get_stability` to eV,
  like its other energies. They were in Hartree.
- Extend RO-g-xTB (`--roks`, `roks`, `get_roks`, `GxTB(roks=True)`) to cells on
  a k mesh with the analytic gradient, stress (`--roks-stress`, `stress=True`)
  and Hessian of cell-periodic displacements, to static electric fields, and to
  the gradient in every CPCM-X mode. The Hessian now covers thermal
  occupations, a field, ALPB and variational CPCM-X.
- Report the dipole moment, static polarizability, atomic polar tensors and IR
  intensities of the ROKS and noncollinear GKS references. With
  `GxTB(roks=True)` the ASE frequencies, IR spectrum, dipole moment and
  polarizability follow the ROKS surface.
- Include the derivative of the network shifts in the ROKS gradient under an
  NN model. `--roks --nn` and `--roks --opt --nn` use it. The former gradient
  held the shifts fixed.
- Extend MRSF-g-xTB to static electric fields and cells at Γ, and its gradient
  and Hessian to ALPB and CPCM-X. Python and ASE accept these settings.
- Add the analytic stress of noncollinear GKS (`--gks-stress`, `stress=True`),
  CPCM-X solvation, and geometry optimization on the GKS surface
  (`--gks --opt`).
- Add an optional stability analysis of the spinor reference that follows an
  unstable mode to a lower state (`--gks-follow-instabilities`,
  `follow_instabilities=True`).
- Improve the convergence of ROKS and GKS. Thermal references use a
  trust-region Newton step for orbitals and occupations together, and k-mesh
  references keep the translation symmetry. A thermal spin–orbit case takes 42
  cycles in place of 314 to 416.
- Compute the GKS Hessian of linear radicals such as OH, whose spatial
  degeneracy does not couple to the displacements.
- Add machine-checked proofs of selected functions with the Z3 theorem prover:
  packed and periodic indices, determinant signs, the k-point reduction, the
  hand-written derivatives of the interaction kernels, switching functions and
  the Taylor-jet algebra. They read the Rust source and are development tools;
  no user needs Z3. See `validation/formal/README.md` for their limits.
- Refuse a k-point grid whose number of points does not fit the address space,
  such as `--kpoints 4194304 2097152 2097152`. The product used to wrap around,
  and the program could run out of memory instead of reporting the input.
- Pair every point of an even Monkhorst-Pack grid with its negative in
  `time_reversal_reduce`. Shifted grids used to combine points that are not
  related by time reversal. The command line and Python only use grids that
  contain the zone centre, whose results do not change.
- Return 0 from `eeqbc_vdw_rad_pair` when an atomic number is 0, as it does
  beyond the table. It used to return the radius of another pair, or to
  panic in debug builds.
- Return the coupling `alpha` from `mfx_offsite_gamma_deriv_w` at zero
  distance, where it used to return 0. No calculation evaluates it there.

## [0.6.0-alpha.2] - 2026-12-25

- Convert every dimensional field of the ASE Floquet results. The Cartesian
  Hessians and gradients, path derivatives, nuclear forces, multitone
  quasienergy shifts and complex harmonics were still in atomic units, although
  the ASE surface is documented in eV and angstrom. The Rust, native Python and
  command-line values do not change.
- Bring the remaining Python tests up to date with the ASE units used since
  0.5.1, and check the CPCM-X second hyperpolarizability against field
  differences of the first.
- Add the magnetic response of periodic insulators: the magnetizability and its
  nuclear derivative, the hypermagnetizability, nuclear shieldings, magnetic
  circular dichroism and London-orbital circular dichroism. Extensive values
  are per primitive cell. The command line, Python and ASE report them.
- Extend the self-consistent field in a commensurate magnetic flux to general
  flux directions, momentum meshes, the complete model with multipoles and
  semilocal potentials, and thermal occupations.
- Expose the nuclear derivative of the magnetizability as
  `--magnetizability-gradient`, `magnetizability_gradient` and
  `get_magnetizability_gradient`.
- Evaluate the periodic nuclear-dipole integrals with an Ewald split. The
  result no longer depends on the wave-vector cutoff, whose default is now
  8 bohr⁻¹. Periodic nuclear shieldings change where the former cutoff was too
  short for compact orbitals such as those of oxygen.
- Make the opt-in time-odd exchange of the dynamic polarizability and the first
  and second hyperpolarizabilities available from the command line
  (`--time-odd-exchange` with `--alpha-omega`, `--beta` and `--gamma`) and from
  Python (`time_odd_exchange=True` on `dynamic_polarizability`,
  `hyperpolarizability`, `second_hyperpolarizability` and the matching ASE
  methods). The default is unchanged. Damped response, smeared occupations,
  iterated basis charges and post-SCF CPCM-X are refused with the reason.
- Run the frozen Floquet spectrum of an unrestricted reference from the command
  line (`--floquet` with `--uhf`) and from Python (`floquet_spectrum` and
  `floquet_multitone` with `uhf`), with each spin channel and the spin-summed
  harmonics in the result.
- Add the molecular two-component ionic-core spectrum to the command line
  (`--ionic-two-component-excitations N`) and to Python
  (`ionic_two_component_excitations`, `GxTB.get_ionic_two_component_excitations`).
- Report the number of discarded metric directions and the cutoff margin of the
  frozen ionic-core gradient on the command line and in Python.

## [0.6.0-alpha.1] - 2026-12-25

This is a preview of 0.6.0. Interfaces can still change before the release.

- Add mixed nuclear-strain analytic fourth derivatives for closed-shell
  references.
- Add the exact DC-g-xTB gradient and stress, including the density response of
  the divide-and-conquer map. The command line and Python report them for
  restricted runs.
- Strengthen Floquet and ionic-core excitations.
- Add the nuclear gradient of the full-operator London phase and the analytic
  nuclear derivative of the magnetizability.
- Extend London ECD to the Tamm-Dancoff approximation, triplets and general
  references, and extend MCD to triplets.
- Add opt-in time-odd exchange to the dynamic polarizability and first and
  second hyperpolarizabilities. It is available from Rust only in this preview.
- Update PyO3 and numpy to 0.30, and update the dependencies that had security
  advisories or yanked releases. Add a cargo-deny policy.
- Keep the crates.io package under its 10 MB limit by leaving out files that a
  build does not read.
- Attribute the EEQ-BC implementation to multicharge (Apache-2.0) and record the
  EEQ 2019 coefficients and average coordination numbers that are bit-identical
  to its public 0.6.0 tables. This replaces the statement that multicharge was
  inspected but not imported. No numerical value or calculation changes.

## [0.5.2] - 2026-11-29

- Include the required Cargo build module when creating a Git repository from
  the source release. Generated files under build directories remain ignored.

## [0.5.1] - 2026-11-29

- Convert ASE mechanical and electronic results at the API boundary. Energies,
  Cartesian derivatives, dipoles and polarizability volumes use eV and Å.
  Use the native API when a workflow needs atomic units.

## [0.5.0] - 2026-11-29

- Build the standard parameters from a single canonical source tree. The
  Rust CLI and Python extension can use the resulting standard data from an
  empty working directory. Explicit external parameters remain available.
- Add noncollinear spinor g-xTB for supported molecular and periodic
  references, with analytic Cartesian derivatives, thermal occupations,
  on-site spin–orbit coupling and total-spin weights in their stated domains.
- Add frozen and self-consistent molecular Floquet analyses, localized-core
  C/N/O NEXAFS, and frozen-ion and augmented-space molecular excitations.
- Extend magnetic, nonlinear optical, vibrational and periodic response.
  Reports identify the applicable reference, derivative route and units.
- Keep the selected unrestricted SCF mixing scheme through convergence.
  Balance the electron and hole populations in low-temperature occupation
  derivatives.
- Stabilize the Vinet fit near its least-squares optimum on real volume scans.
- Preserve the SCF overlap convention in London ECD so translating the
  gauge origin leaves the rotational strengths invariant.
- Pass explicit periodic axes and the SCF seed mixer through the periodic
  GKS command.
- Use CDIIS to prepare unrestricted references for periodic analytic Hessians
  and molecular London ECD when the caller leaves the mixer unset.
- Include the documentation and license texts in both Python distributions.
- Add the Sphinx and Read the Docs configuration, with references generated
  from the Rust CLI and the public Python and ASE signatures.

The [0.5.0 implementation scope](docs/guide.md#implementation-scope) lists the
tested domains, numerical evidence and remaining limitations.

## [0.4.10] - 2026-11-27

- Record the follow-up review of upstream permission, redistribution terms,
  GPL-3.0-or-later compatibility and code provenance in
  [the license and code-provenance review](docs/license-and-code-provenance-review.md).
  Preserve the source notices, parameter-origin evidence and development
  history, including independent binary analysis and numerical comparisons.
- Correct license and provenance comments to distinguish documented grants,
  source attribution and numerical verification from conclusions that the
  available development records cannot establish. The review records its
  scope and limitations; it is not a certification of every function's
  origin or a complete legal determination.
- Remove the unsupported prohibition on reverse-engineering-related words
  from the provenance wording test. A keyword restriction cannot establish
  where code originated, and truthful attribution remains part of the
  record. Retain the existing checks for license declarations, attribution
  and required paper citations.
- Preserve the 21 baseline tables, numerical reference fixtures and existing
  numerical test tolerances from 0.4.9. The original parameter migration and
  its comparisons remain historical release records. Solvation transcription
  and loader corrections in the English-only rebuild are listed below.
- Add a read-only checker for seven existing embedded parameter arrays
  (5,936 values) against pinned public axtb source. Retain one additional
  unmodified source file and its hash; refresh the converter-lock hash in
  both provenance manifests without changing any baseline TSV bytes. The comparison
  verifies a present public counterpart, not historical authorship.
- Prepare the versioned source ZIP. Rust calculation tests and wheel/sdist
  builds remain unexecuted because the environment has no Rust toolchain;
  this documentation and audit update makes no new runtime-validation claim.
- Unify management of all 146 table files behind `scripts/parameters.py`, with
  `--check`, `--write` and independent `--output` modes. Generate the canonical
  `data/parameters` tree from pinned sources and derive the Python installation
  copy from the same staged tree. Add `manifest.json` as the common inventory;
  retain the baseline provenance format and existing runtime file formats.
- Add independent solvation rendering from source-only inputs, exact file-set
  checks, ordinary-error rollback during publication, and integration tests.
  Refuse unrelated output entries and mismatched generator code across roots.
  Include the eight existing embedded-array comparisons in the same command.
  Preserve all previously audited table bytes and distinct model/unit scopes.
  Add the common parameter check to the existing development gate.
- Pass 14 baseline integrity tests, 10 unified-bundle integration tests and
  nine Python packaging tests. The unified tests include offline source-only
  regeneration, output preservation and rollback, and generator-root checks.
  Rust execution and wheel/sdist builds remain untested in this environment.
- Translate the remaining Japanese documentation, review-record text and
  generated report messages into English. Reuse the existing Markdown files;
  the version remains 0.4.10.
- Record the current source of every baseline TSV, including the eight files
  that were byte-identical in the first axtb-only migration. Classify the
  remaining 13 as eight row-order changes, two numeric-format changes, one
  derived-radius change and two files with then-omitted arrays; the omissions
  were restored in 0.4.9.
- Audit all 123 solvation TSV and two DAT files against the supplied xtb
  6.8.0, CPCM-X 1.1.0 and numsa 0.2.0 archives. Retain the required unmodified
  source subsets, source hashes, license texts and notices, and add the
  read-only offline source checker. Correct the upstream xtb license labels
  in ALPB/D3 table comments and their converters to LGPL-3.0-or-later.
- Correct five solvent densities previously transcribed as 998.0 kg/m3:
  carbontet 1590.0, hexadecyliodide 1121.0, perfluorobenzene 1610.0,
  tetrachloroethene 1630.0 and tetrahydrothiophenedioxide 1260.0. These are
  explicit values in CPCM-X's density function, not unspecified defaults.
- Restore four complete solvent aliases containing commas and remove seven
  fragments caused by splitting inside quoted source names. Normalize alias
  keys when loading the catalogue, matching the existing lookup normalization.
- Correct the non-aqueous SMD loader to read the shipped `#NC3` section.
  Add two regression tests within existing Rust test modules for actual
  shipped non-water parameters and solvent aliases. Their Rust execution
  remains pending because the environment has no Rust toolchain.
- Correct the two water-SMD source headers to `DB/{gtb,xtb}/smd_h2o`;
  the old headers incorrectly cited the unrelated CRS parameter files.
- Clarify that the non-water SMD DAT payloads retain the upstream parameter
  sections while the complete files include three local provenance comments.
  The parameter coefficients themselves are unchanged. Update the stale
  documentation that described already-shipped numsa inputs as absent.

## [0.4.9] - 2026-11-27

- Regenerate the 21 baseline TSVs from pinned axtb 0.2.0 and DFT-D4 4.3.1
  source subsets, with an additional xtb 6.8.0 source comparison, without
  executing the upstream engines or the original g-xTB binary. Retain all
  151 original arrays and 83,415 values: 136 axtb arrays, six local
  mathematical tables and nine DFT-D4 arrays. The original extracted
  tables are comparison evidence, not converter inputs.
- Restore `dftq/dfth`, `gffq/gffh`, `pbcq/pbch`, `eeqbcq/eeqbch` and unused
  `seccnd3` from `dftd4/dftd4` v4.3.1 `src/dftd4/reference.inc`, revision
  `1107ea7c7c2131719e306fd57a5f4a1579e2577e`, the revision cited by axtb's
  D4 table generator. No baseline array is omitted. The supplied
  multicharge 0.6.0 contains EEQ-BC model coefficients but not these D4
  reference-charge tables; its inspection remains recorded separately.
- Verify all 1,623 shared explicit values in the seven corresponding xtb
  6.8.0 arrays against DFT-D4 during generation: 269 values in each of the
  six DFT/GFF/PBC charge arrays and nine `seccnd3` values are bit-identical.
  Preserve the xtb source subset and its lock for this independent check.
- Preserve 148 of the 151 arrays bit-for-bit against the original 0.4.8
  archive, including seven of the nine restored D4 arrays. The 568 changed
  values comprise 54 H0 radii, at most two ULP
  (4.440892098500626e-16 bohr), and 257 values in each of `eeqbcq` and
  `eeqbch`. The latter maxima are 0.2751 and 0.1109 elementary charges
  respectively. Those EEQ-BC differences exceed roundoff; their historical
  cause has not been established.
- Preserve the default `gxtbq/gxtbh` and the g-xTB `refcn/refcovcn` tables;
  the generic DFT-D4 coordination numbers do not replace them. DFT-D4
  supplies the heavy-element diagnostic values missing from xtb 6.8.0.
  Z=104-111 have zero reference counts in the existing layout. U reference
  3, Am reference 5 and Cf reference 6 are null slots with zero metadata
  and polarizability and retain documented zero padding. No additional
  availability metadata or runtime guard is included. All 414 Rust source
  files under `src/` are unchanged from 0.4.8.
- Add the offline converter, source locks, per-array provenance, upstream
  license notices and integrity tests. Keep GPL-3.0-or-later. Solvation
  files and historical numerical comparison records are unchanged.
- Data and Python packaging checks are recorded in
  [the migration record](docs/axtb-parameter-migration.md). Rust SCF and
  derivative/snapshot tests, and wheel/sdist builds were not executed
  because no Rust toolchain was available. The 0.4.9 deliverable is a source
  ZIP. No numeric test tolerance or stored reference was changed.

## [0.4.8]

This section summarizes the 0.4.8 release. The detailed 0.4.8 records at
the end of this file retain earlier findings and subsequent corrections.

### Fixed

- Direct Python extension calls use the same installed-package parameter
  locator as the Python and ASE wrappers. Default discovery is independent
  of the working directory and does not embed the build machine's paths.
  Resolved parameter paths are absolute runtime paths, and stale parameter
  discovery docstrings have been updated.
- Transport ratios use propagated velocity-contraction and moment-summation
  error and eigensolver roundoff to resolve conductivity directions. No
  fixed absolute or relative conductivity cutoff is applied. Noise-dominated Seebeck and
  Lorenz and open-circuit thermal conductivity tensors are unavailable
  when no direction is resolved; raw
  conductivity and `sigma_roundoff_bound` remain exposed. Common moment
  scaling avoids inverse overflow for subnormal conductivity. Fermi windows
  retain representable thermal tails beyond the former cutoff of 700.
- Periodic geometry response reconstructs inconsistent home-row Fock images
  from the validated SCF pencil. Each original grid Hamiltonian must remain
  within the existing fidelity threshold, and strict adjoint checks remain
  in effect for the reconstructed image pairs.
- Periodic cell optimization with an output path no longer starts an
  additional fixed-cell atomic optimization. Accepted geometries carry the
  converged density forward, and forces and stress use the same electronic
  state. Bounded trial steps, backtracking and lattice-image limits prevent
  invalid trials from causing unbounded image allocations.
- Periodic band interpolation uses a matched orthogonal Hamiltonian and
  overlap metric. Analytic k derivatives use adjoint image pairs and matrix
  root derivatives. Five ionic crystals retain open gaps and consistent
  zero Chern results after the artificial LiF half-quantum branch and NaCl
  gap closure were removed.
- Fractional-occupation ROKS updates occupations through joint convergence
  and uses a residual Newton step near stationarity. Metallic DFPT and
  electron-phonon response preserve Hermitian density variations and real
  Gamma-point occupation unknowns without relaxing convergence criteria.
- SASA retains positive accessibility below 1e-6. Hessian input symmetry
  residuals remain available before vibrational projection. Rigid molecular
  modes have zero IR/Raman transition weights, and degenerate conceptual
  frontier descriptors use ensemble projectors.
- SOC g corrections use the Gaussian-unit Bohr magneton and support the
  documented frontier-electron/hole Kramers active manifold. Symmetry-zero
  TDA response right-hand sides use a roundoff-scaled criterion.
- VPT2 includes the potential ground-state correction, leading equilibrium
  J=0 Coriolis terms and all three cubic resonance factors. Excluded soft
  modes remain reported. Thermal chemical-potential solves balance electron
  and hole tails using logarithmic arithmetic.

### Performance and distribution

- `--anharm` reuses identical scalar contributions within each quadruple
  and shares the harmonic reference with intensity calculations. Five
  molecular reports retained identical numerical results; measured speedups
  were 1.87 to 2.95 times.
- Periodic opposite-image lookup uses a linear-size index with the existing
  coordinate-roundoff fallback. Fifteen property calculations retained
  byte-identical scientific output after this optimization.
- Validation harnesses use source-relative paths. Release builds remap
  machine-local paths, and the ZIP excludes the packaging helper. Existing
  author identifiers and email addresses are preserved.

### Validation and remaining scope

- Targeted response, interpolation, symmetry, finite-difference and
  optimization regressions are retained with raw evidence. Seven crystal
  systems were attempted in both atomic and cell relaxation modes. LiF on
  a 2x2x2 grid converged in joint optimization; fixed-cell optimization
  reached its iteration limit. The optimized lattice remains shorter than
  experiment, so convergence does not certify experimental accuracy.
- Python packaging tests: all eight passed with NumPy 2.3.5, including the
  previously skipped NumPy-present/ASE-absent branch. This is packaging
  coverage, not a claim that every native NumPy calculation was tested.
- The relocated source passed an offline Cargo check of the library, tests
  and examples with the Python feature. The relocated Linux executable
  passed version and water-energy checks using relative parameter paths.
- General variational polyads, higher rotation-vibration terms, general
  multistate spin response and the documented model limitations remain
  outside the implemented scope. Incomplete runs and unresolved experimental
  discrepancies remain recorded in `verification_report.md` and validation
  evidence; they are not counted as successful predictions.

## [0.4.7]

A release prepared for external publication. The numerical code is
unchanged; the distribution, the documentation and the development markers
in text are.

### Removed

- **The bundled NN-xTB weights.** The 250 MB experimental checkpoint that
  0.4.4-0.4.6 embedded (`data/models/`, the internal `gxtb-rs-bundled-model`
  crate and its release profile entry) is gone. Public API removed:
  `gxtb_rs::nn::load_bundled_model`, `load_bundled_model_with_metadata` and the
  `BUNDLED_MODEL_*` constants. The `bundled` selector (`--nn bundled`,
  `nn_model="bundled"`, `GxTB(nn_model="bundled")`) is kept as a reserved name
  and fails with a typed `InvalidInput` that points to path selection. A file
  that is literally named `bundled` is reachable as `./bundled`. Any GXNN
  checkpoint still loads by path. The 0.4.4-0.4.6 checkpoint can be assembled
  from a 0.4.6 source archive with `scripts/assemble_nn_model.py --manifest`.
  Its identity table (structure, parameter count, SHA-256 of the file and of
  each part) is kept in `docs/nn-xtb.md`. A lighter checkpoint (target about
  10 MB) is planned for a later version.
- `tests/bundled_model.rs` (its subject is gone). New regression tests check
  that the `bundled` selector is refused with directions, in the library and
  on the CLI.
- `tests/tmp_scffail.rs`, a temporary probe that declared itself for deletion.
- `scripts/obs_sync.sh`, a machine-specific sync helper.

### Changed

- **Oracle data in one place, `validation/oracle/`**: the distorted
  structures and energies, `parity_cases/` (formerly `data/parity_cases/`,
  with the water engrad/xyz pair), `official-v2.0.1/` (formerly
  `validation/official-v2.0.1/`) and `scripts/` (the case generators, the
  parity runner, the official-oracle scripts and `oracle_run.rs`, formerly
  under `scripts/` and `tools/`). One README covers provenance, the layers, the
  official v2.0.1 comparison with its exclusions, and regeneration.
  `validation/generalized-20260920/` is now `validation/generalized-response/`.
  Every test, script and document path follows.
- **Documentation: eleven Markdown files instead of forty-odd.**
  `docs/README.md` (index), `guide.md`, `interfaces.md`, `reference.md`
  (generated: CLI, Python, ASE), `periodic.md`,
  `excited-states-and-magnetism.md`, `solvation.md`, `nn-xtb.md`,
  `theory.md`, `design.md` (formerly `docs/plan/SPEC.md`) and
  `development.md` (the former development ledger, audits, performance
  notes and release notes). Section numbers are preserved, and old anchors
  are kept as `<a id>` targets. Data files moved to `docs/data/`. The raw
  performance logs under `docs/perf/` are not distributed; their prose is in
  `development.md`. `scripts/gen_reference_docs.py` writes the three
  generated chapters of `reference.md`.
- **Development-process markers neutralized** in every published file:
  code comments, runtime strings, test and file names, the CHANGELOG and the
  docs. Internal stage and plan codes became descriptive labels. Review,
  wave and batch counters, commit hashes, dates of internal decisions,
  session and contributor references and machine-local paths were removed.
  `SPEC`/`LEDGER` references now read `design`/`development record`.
  - `GxtbError::NotImplemented { stage }` keeps its field. Its value is now a
    descriptive label, and the Display text reads
    `… is not implemented yet (roadmap item: <label>)`.
  - The deferral-ledger audit (`error.rs`) now requires a descriptive label:
    trimmed, starting with a word, not a placeholder, and containing no bare
    tracking code.
  - Test files renamed: `pbc_magnetism_verification.rs`,
    `spin_orbit_angular.rs`, `spin_orbit_fock.rs`,
    `spin_spiral_lab_frame.rs`. Test functions lost their stage prefixes
    (`s7p_gate1_…` became `gate1_…`).
- The Markdown documents and this file use a neutral tone: all-caps emphasis
  is lowercased, strongly worded passages are rephrased, and references to
  individuals and to the development machine are removed.
- The README states that the periodic path and the derived properties are
  experimental. They are checked for internal consistency, have no external
  validation, and may be wrong.
- Statements that no longer matched the tree were corrected. These include
  the bundled-model instructions (now marked historical), paths to moved or
  removed files, and stale tool names.

### Gates

- Release build of all targets and of `--features python`, both with
  `-D warnings`.
- Targeted tests, all passing:
  - lib `error::` (the deferral-ledger audit on the new labels),
    `features::` and `nn::checkpoint` (22);
  - `magnetic_spin_scaffolding` (10), `oracle_energies` (6),
    `bitparity_snapshots` strict (5/5), `cli_commands` (8);
  - `cli_golden` (21, no golden regenerated), `multi_case_inputs` (3),
    `streamed_molecular_gradient` (5), `attribution` (8), `td_ecd` (11).
- The full test suite and the Python tests were not run for this release.

### Fixed

- `tests/cli_matrix.rs` failed 2 checks, which was already the case in 0.4.6.
  - Its source scanner read only single-flag parser arms (`"--x" =>`), so the
    or-pattern arms (`"--a" | "--b" =>`) looked unaccepted. These are
    `--ecd-spectrum`, `--vcd-spectrum`, `--vcd-origin`, `--nmr-broadening`
    and `--nmr-fwhm`. The parser did accept them; the scanner now reads every
    flag of such an arm.
  - The flags added since then are now classified in the matrix: `--vcd`,
    `--vcd-spectrum`, `--ecd-spectrum`, `--vcd-origin`, `--cd-fwhm`,
    `--cd-points`, `--cd-profile`, `--cd-range`, `--nmr-fwhm`,
    `--nmr-range`, `--nmr-points`, `--nmr-element` and
    `--hypermagnetizability`.
  - `cli_matrix` passes 14 checks; 2 heavy-tier checks are ignored by design.

## [0.4.6]

- Compile the immutable bundled weights in a small internal asset crate with
  exported byte-slice statics, keeping the 250 MB payload out of the numerical
  crate's optimizer. Embed the same original bytes in installed artifacts.
- Split release optimization into 64 codegen units, explicitly disable LTO,
  debug information and incremental compilation, and retain optimization level 3.
- Limit standard pip wheel and editable builds to one Cargo job through
  `pyproject.toml`; document `-j 1` for native source builds without shipping
  dot-prefixed configuration directories.
- Preserve the unified inference/training installation and the exact frozen
  v0.4.4 model weights. No training restart or model conversion is involved.
- Verify Python 3.12 editable and native release builds under a 4 GiB RAM cap
  with swap disabled, both installed CLIs, exact weight parity, 11 targeted
  Rust regressions, eight Python packaging checks and strict release Clippy.

## [0.4.5]

- Unify inference and training in standard Rust and pip installations. Always
  compile dataset parsing and the training CLI, make serde/TOML ordinary
  dependencies and register the Python training entry point unconditionally.
  Retain `train` only as an empty compatibility flag for existing commands.
- Fix the mismatched conditional availability of optimizer metadata removal
  that caused three E0599 errors during the standard Python editable build.
- Add a feature-independent regression test for stale Adam denominator and
  training-loss EMA metadata cleanup. Verify the unified standard installation
  with Python 3.12, both installed CLIs and strict Clippy.
- Retain the v0.4.4 inference weights and four-part delivery unchanged.

## [0.4.4]

- Store the bundled inference checkpoint in four parts of at most 64 MiB
  for GitHub source hosting. Stream their original f64 bytes in the embedded
  Rust/Python loader; retain the exact frozen model identity and checksum.
  Include per-part integrity metadata and an optional assembly command.
- Fix wheel parameter inclusion by shipping package-local baseline and
  solvation assets. Check exact parity with the authoritative parameter tree.
- Export the existing analytic quartic force-constant tensor wrapper from
  the native Python API instead of shadowing it with the raw extension.
- Add analytic harmonic VCD for restricted and collinear unrestricted
  references, including the production APT, electronic and effective-core
  nuclear AAT, normal-mode rotatory strengths and response reports.
  Document the common-origin model and references in
  [the CD implementation note](docs/excited-states-and-magnetism.md#circular-dichroism).
- Add continuous ECD and VCD spectra with signed, unit-area Gaussian or
  Lorentzian profiles, explicit FWHM and differential molar extinction.
  Expose Rust, CLI, Python and ASE routes; reusing sticks needs no new SCF.
- Fix NMR spectrum undersampling across broad ppm ranges. Resolve the
  Lorentzian FWHM with at least 32 grid intervals per width, refuse coarse
  explicit grids, retain narrow-width output precision and add
  `--nmr-fwhm`, element/range selection and Python/ASE spectrum routes.
  Keep `--nmr-broadening` as an alias; see [NMR widths](docs/excited-states-and-magnetism.md#nmr-spectra).
- Add analytic pure magnetic hypermagnetizability `X(B,B,B,B) = -d4E/dB4`
  for molecular restricted and collinear unrestricted integer occupations.
  Use magnetic Taylor energy and coupled second-order CPSCF; expose all 81
  tensor entries, convergence and reconstruction diagnostics through Rust,
  CLI, Python and ASE. Document the definition, units, sources and explicit
  unsupported-reference refusals in [the implementation note](docs/excited-states-and-magnetism.md#hypermagnetizability).
- Document targeted correction of g-xTB weaknesses and a four-layer,
  256-channel, 128-wide-readout replacement setup. Screen existing DES370K
  training structures using measured baseline residuals; keep 77 stacking
  references while preserving raw data and every validation/test file.
- Screen all other training sources by original g-xTB energy or force
  residuals, retaining 1,631 energy references and 2,815 force frames in total.
  Preserve complete validation/test splits and original labels; record ten
  BH9 training force SCF refusals instead of assigning surrogate errors.
- Add opt-in per-step training-loss EMA decay monitoring for the plateau
  schedule, with warmup, lag, sustained-stalling patience and cooldown.
  Checkpoint the exact monitor state and allow authenticated schedule-only
  migration while preserving Adam moments, sampling position and current rate.
- Add a separate authenticated learning-rate-only resume option. Restore the
  original optimizer under its original contract, change only the configured
  and effective rates, and preserve exact moments, denominator encoding,
  bias-correction step and sampler positions. Restart monitoring for the new
  rate and refuse simultaneous objective, optimizer, batch or schedule changes.
- Add opt-in dimensionless force/energy task means with fixed residual scales
  and equal coefficients for equal weights. Apply the same normalization to
  the scalar, force response, network tangent and energy adjoint. Correct
  minibatch force loss-share reporting while retaining physical MADs, and log
  the gradient norm and clip multiplier. Add an explicit optimizer reset that
  keeps weights and sampler positions when changing objectives; ordinary
  resume still verifies the original contract.
- Add opt-in epsilon-free AdamW using a normalized first-moment/RMS ratio
  and a logarithmic undecayed variance accumulator. Preserve the Adam betas,
  bias correction and decoupled decay; keep zero-gradient accumulator state
  exact, use stable `hypot`/`expm1`/`mul_add` arithmetic, and mark the new state
  encoding explicitly. Retain historical epsilon-mode behavior by default.
  Check extreme/subnormal gradients, cancellation, scale invariance and exact
  resumption; compare the actual update with a 160-digit independent history.
- Evaluate unrestricted force-training mixed rows only in parameter-dependent
  energy sectors and skip proven-zero extra metric legs. Retain the complete
  Taylor reference and the unchanged independent derivative accuracy gates.
  Add force-frame, update and holdout progress logging and native CLI profile
  reporting. Preserve original BH9 reverse labels for evaluation while a new
  reproducible selection uses forward barriers and reaction energies in learning.
- Connect alpha/beta path Focks, coupled UCPHF responses and analytic spin
  mixed derivatives to molecular integer-occupation deployed-force training.
  Restore the missing spin-scale parameter seed in the frozen Fock channel.
  Restricted regression, unrestricted weight-direction finite differences
  and an independent frozen-energy/Fock comparison pass without changing
  their accuracy thresholds.
- Stream GXNN checkpoints and the existing hexadecimal Adam state through
  bounded buffers. Release completed-update work buffers before holdout and
  checkpoint writing. The established file bytes and the next resumed Adam
  update remain bit-identical; the targeted nextest regression passes.
- Document the six unresolved full-suite numerical failures and their
  measured failure mechanisms in [known issues](docs/guide.md#known-numerical-test-failures).
  Distinguish confirmed observations from causes still under investigation.
- Accept physically valid degenerate periodic TDA roots in the smoke test;
  retain positivity, normalization and residual checks and add pairwise
  amplitude orthogonality. Compare frozen-Jet adapter outputs at machine
  precision, retaining exact checks on proven-zero channels. All seven
  affected integration tests pass.
- Exclude dot-prefixed directories at every depth from source ZIPs, Cargo
  packages and Python distributions.
- Use a tensor-scaled machine-precision tolerance for the cubic overlap-cache
  comparison, as requested. Check every entry and both measured residuals;
  keep exact cache accounting and evaluation-count checks.
- Add reproducible preparation of DES370K representatives and corrected BH9
  energy data, with stationary zero-force targets for BH9 and frozen holdout
  protection. Record the source methods and data licenses in the docs.
- Restore the typed-deferral audit coverage for five source files containing
  NN force/Hessian/tangent and spinor/path-Hessian refusals. The source-list
  audit found the missing entries; all four existing audit tests pass with
  90 construction sites checked.
- Fix the extension-free optional-ASE packaging test: stub the extension's
  unit constant as well as the native wrapper, and clean up both stubs.
  The original fixture failed at the wrapper's extension import before it
  reached the ASE availability assertions. The existing six packaging tests
  now pass, including import without ASE and the calculator's install hint.
- Bundle the frozen inference checkpoint with 308 completed updates, preserving
  every weight bit and omitting optimizer/scheduler/sampler state. Embed the
  same asset in Rust binaries and Python extensions; select it with
  `--nn bundled`, `load_bundled_model()` or `nn_model="bundled"`. Baseline
  g-xTB remains the default. Report dataset-specific validation regressions;
  it was accepted WTMAD-2 degradation. See [release evidence](docs/nn-xtb.md#v044-bundled-nn-xtb-inference).
- Consolidate training, magnetic-response, theory and historical documentation
  into topic chapters and a task index, retaining sources and numerical evidence.
  Add stable anchors to generated Python/ASE references.

## [0.4.3]

Current code snapshot, including training preparation and batch-change resume
support. No trained NN-xTB weights are bundled. Python uses the Cargo package
version through maturin's dynamic version field.

### Training preparation and resume

- Accept force-only extended-XYZ frames without artificial energy labels;
  refuse unlabelled frames and partial force labels. Add a provenance-checked
  generator for inferred zero-force labels at verified stationary geometries.
- Preserve the existing SCF-failure handling in the training code.
- Allow batch-size changes on resume by verifying the original training
  contract with both original sizes. Retain weights, AdamW moments, plateau
  state and independent frame/reaction sampler positions. Other numerical
  or dataset changes remain rejected.

### Performance

- **G2 validation report** (the masked-contraction restructure of the overlap-Hessian channels that 0.4.2 carried "in validation"): the charge-curvature contraction as `DᵀMD + Σ u d²q + t d²CN` with the pair-parallel batched contraction and the deferred charge curvature. Against the previous route, worst relative difference 4.5e-15 (caffeine) and 8.0e-15 (sildenafil); production cost probe, 4 threads: caffeine 9.99 → 5.24 s (−47.5 %, median of three), sildenafil 107.5 → 68.4 s (−36.4 %, one run). Regression: `hessian::` 243 passed, `jet::first_slice` 5, the new batched/factored/deferred gates, clippy (train all targets, python). `tests/pbc_hessian.rs` then failed in `fixed_basis_charges_periodic_hessian_matches_richardson` (open shell) — see Fixes.

### Fixes

- **`tests/pbc_hessian.rs::fixed_basis_charges_periodic_hessian_matches_richardson`, open shell**: exposed once 0.4.2's warning-expectation fix let the case reach its finite-difference reference, where four x-displaced UHF SCFs of the OH (²Π) cell hit `did not converge in 500 cycles`. Diagnosed, not relaxed: the singly occupied π orbital's orientation is a soft mode; an x displacement breaks the yz mirror plane and tilts it along an energy-flat rotation (energy settled to 1e-15 while the density kept moving 1.5e-9 per cycle, all in the quadrupoles), which the DIIS-family mixers (Legacy — the open-shell default — ADIIS/CDIIS, CDIIS) only creep along; y/z displacements keep the plane and converge in 2 cycles. GDM converges the same fixed point in 2 cycles from warm or cold starts (energies equal to 1e-14), so the reference's SCFs are now solved with `MixerKind::Gdm`; fixture, Richardson steps and the 2e-6 bar are unchanged. Result: open shell 4.2e-10, closed shell 1.2e-9. Finding left open: SOSCF (and the ADIIS/CDIIS→SOSCF hybrid) refuses an SCF that starts already converged ("eight trust-region shrinks without an energy-lowering step") instead of recognizing convergence.

### NN-xTB training

- **The force loss trains the deployed force** (`nn::force_training`, `TrainOptions::force_target`, default `"deployed"`; [docs/nn-training.md](docs/nn-xtb.md#nn-xtb-training) §5.3). The loss compares `g = E_R + E_x x_R` — what inference reports — and its weight gradient is `Σ_k μ_k ∂x_k/∂θ + ∇_θ[E_x·(x_R r)]`, `r = ∂L/∂g`, with `μ` one directional derivative of the parameter slopes along `(r, v = x_R r)`: one path Fock, one CPHF solve, one row of the frozen path Hessian with the density legs (`path_hessian::frozen_path_row`, local second-order adjoints), the bounded map's own term; the network term by a forward-over-reverse sweep with weight cotangents (`NnModel::tangent_weight_gradient`). The fixed-shift surrogate stays as `force_target = "fixed_shift"` (narrow widths, cells); a deployed force loss beside a dipole/polarizability/magnetizability term, and `--verify-gradient` under it, are refused by name; the holdout and `eval` score the deployed force. Gates (bars set before the run): the frozen row against whole-functional Jets (water/ethane/cisplatin, ≤ 2.8e-15 of max, bar 1e-10) and its legs against a Richardson difference over `(P, W)` (≤ 2.6e-10, bar 1e-8); the network term against the positional derivative of the ordinary weight gradient, all 374,883 parameters (≤ 1.0e-9, bar 1e-8); `dL/dθ` end to end against a Richardson difference of the deployed force loss over the weights along the heads, the interaction blocks and all weights (7.9e-11, 9.1e-9, 2.0e-9; bar 1e-6 — the first run's 1.4e-3 on the interaction blocks was the reference's step, 1e-4, measured pre-asymptotic by a step ladder); `nn::hessian` (8), `nn::train` (22), `nn::cli` (9), clippy. Measured per structure, unified model, 4 threads: deployed point + gradient route ethanol 0.30 + 1.26 s, acac 0.81 + 2.86 s, 3BPA 6.39 + 9.99 s, caffeine 4.54 + 7.38 s; the fixed-shift `E_Rp` tables took 25.7 s (ethanol) and 321.7 s (acac).
- **Minibatches and mixed datasets** (`TrainOptions::batch_frames` / `batch_reactions`, `TrainingSet::merge`, `[data] dataset = [..]`; [docs/nn-training.md](docs/nn-xtb.md#nn-xtb-training) §6.2). The trainer walked the whole set every step and took one manifest per run, so the deployed-force route — fast per structure — still meant one step over all 3,593 corpus frames, and reactions and forces could not be trained together. Now each step draws frames and reactions from per-epoch seeded permutations of the optimizer step, scales the frame terms by `N_frames/B_frames` and the reaction terms by `N_reactions/B_reactions` over the full set's normalization (an unbiased estimate of the full-batch objective), and a run may list several manifests: reaction structures (unlabeled) are evaluated energy-only and enter through the reaction term, frames carry the frame terms. Gates: `minibatch_losses_average_to_the_full_batch_objective` (mixed reactions + deployed-force frames; at a zero learning rate the mean of an epoch of one-frame batch losses equals the full-batch loss, 8.322558846650e-4 both, bar 1e-10), `epoch_batches_cover_each_epoch_once_and_are_deterministic`, `merged_sets_batch_their_frames_and_reactions_consistently`; `nn::train` 25, `nn::cli` 9, the deployed-force gate, clippy. Measured on the corpus-v2 training set merged (reactions + non-covalent + forces, 7,786 structures, 1,954 reactions) with the unified model (33.5 M weights, 38 elements), deployed-force loss, 8 frames + 16 reactions per step, 4 threads: steps of 67.9 s (the first), 36.1 s and 52.4 s; peak RSS 4.5 GB.
- **Training corpus v2** (`scripts/prepare_nn_corpus_v2.py`; §12): GMTKN55, MOR41, W4-17 (63 new TAEs; the 140 W4-11 duplicates excluded) and psi4 reactions, BOTNet and rMD17 ethanol frames; the paper-style split (system-wise, stratified by subset, 85/5/10) over groups united by geometry, psi4 complex and the principal structure's chemical family, with the leakage audit asserted and its exceptions reported. 2,274 reactions, 8,545 frames; all nine manifests pass `gxtb-rs-train dataset check`.

## [0.4.2] — (zip snapshot, working tree on 4361142)

The 0.4.2 zip is the working tree on head 4361142 as it stood, version bumped to 0.4.2. Besides the entries below it carries, as-is and not yet summarized by their own entries: the G2 masked-contraction restructure of the overlap-Hessian channels (`hessian::overlap`, in validation at zip time, its report pending), the periodic open-shell Hessian warning-expectation fix, and a jet-builder cold-cache/once-scheduling fix. The four fused integral passes and the AES gauge reuse were re-measured together on the bumped 0.4.2 binary (top bullet). Not a completed release and not a qualified trained model. Each item names its gate; what has not run is listed at the end. Measurement details: [docs/perf/README.md](docs/development.md#performance-and-measurement-records) ("v0.4.2: the periodic phonon Hessian and the usage examples"); the NN corpus: [corpus sources](docs/nn-xtb.md#base-corpora); the call-site audit of numerical derivatives: [docs/v042-numerical-derivative-audit.md](docs/development.md#numerical-derivative-audit); the 143-feature inventory: `docs/v042-feature-inventory.json` (symbol and source checks, not test passes).

### Performance

- **v0.4.2 snapshot re-measurement of the four the fused integral passes fusions (the 0.4.2 binary).** The four production-cost probes re-run on the bumped 0.4.2 test binary (same-binary A/B, one warmup then median of three, energies bit-equal; each probe switches one family, so the savings are not additive): H0-anisotropy fused caffeine +5.71 %/+5.37 % and imatinib +1.35 %/+1.46 % at 4/8 threads; overlap fused caffeine +4.80 %/+4.10 % and imatinib +5.39 %/+6.73 % (2.414 -> 2.284 s, 2.192 -> 2.044 s); ACP fused caffeine +3.24 % (4 threads) and imatinib +7.12 % (2.356 -> 2.188 s), with both 8-thread cells inside the few-percent run noise; AES gauge reuse re-confirmed on imatinib (2.369 -> 1.972 s, +16.75 %; 1.930 -> 1.738 s, +9.93 %) and caffeine (0.326 -> 0.294 s, +9.64 % at 4 threads; not resolvable better than a few percent at 8), after one inverted caffeine 4-thread first-pass cell (-14 % against every earlier measurement of the same change) was identified as run noise and re-run. Raw logs and the noise notes: [docs/perf/v042-snapshot-20260929/](docs/development.md#v042-snapshot-re-measurement).

- **The overlap and ACP fused value + gradient + response passes.** Each overlap shell pair with derivative buffers (raw and diatomic-frame scaled, molecular and periodic band) and each ACP projector image now builds one `overlap_1d_table` for the value, the centre-`A` gradient and the q-vSZP response sets (`overlap_grad_blocks_shells_sets`), with the contraction loops verbatim, so every block is bit-identical to the separate passes. The half-done fused scaled family had a real error, found by the gates and fixed before landing: its centre derivative applied the value's diatomic frame to the Cartesian derivative and dropped the frame's own derivative (cisplatin gradient component off by 4 %, the periodic band derivative off its finite difference); it now shares the separate route's derivative finish. Gates: fused-vs-separate bit equality of every family block (water + cisplatin, image-shifted right shells, raw and scaled, 1414 families, 6032 response blocks), cisplatin streamed energy and gradient bit-identical, the ACP base matrix and every materialized/contracted derivative word bit-identical (water, cisplatin, NaCl cell); the periodic-band (19), streamed-gradient (5), periodic force/stress (26), `nn_periodic` (7) and `integrals::tests` (25) suites pass. Same-binary release A/B on the default streamed E+G, median of three, energies bit-equal: overlap imatinib 1.979 -> 1.796 s (4 threads) and 1.564 -> 1.529 s (8), caffeine inside noise (−2.0 % / +2.1 %); ACP 1.2–6.7 % on caffeine and imatinib. [Files, the bug, tests and raw measurements](docs/development.md#overlap-and-acp-fused-value--gradient--response-passes).
- **The fused integral passes H0-anisotropy fused value+centre pass.** Each shell pair with derivative buffers built two tabulated passes (value multi-set + centre derivatives); one gradient-width `moment_1d_table` build now serves both, with both contraction loops verbatim so every block is bit-identical. New fused-vs-separate bit gate (water pairs + image-shape variant, response non-vacuity), plus the streamed-gradient (5), periodic-band (19) and periodic force/stress (26) suites and the `integrals::` lib suite (1 pre-existing `roks` reference-SCF failure, also on the base commit). Same-binary release A/B on the default streamed E+G, median of three, energies bit-equal: imatinib 2.257 -> 2.215 s (+1.9%, repeats +3.4%/+1.7%) at 4 threads; caffeine and 8-thread runs inside noise (-3.6% to +2.0%). Overlap and ACP keep their duplicated-table shape and are not included. [Files, scope, tests and raw measurements](docs/development.md#h0-anisotropy-fused-valuecentre-pass).
- **The fused integral passes AES derivative gauge reuse.** The paired left/right gauge items now share one integral evaluation: the right dipoles/second moments, centre gradients and four q-vSZP coefficient-response legs follow from the binomial origin shift; the moving-origin derivative is included exactly once. Energy integrals and merge order are unchanged. New independent-integral/translation and production 1/4-thread gates pass, together with the relevant integral, NN, streamed-gradient and periodic force/stress tests (240 passes; ignored probes excluded). Same-binary release A/B, median of three: caffeine E+gradient 0.305 -> 0.273 s (4 threads), imatinib 2.111 -> 1.981 s; at eight threads 0.283 -> 0.268 s and 1.672 -> 1.571 s. Full unified NN-xTB additional/new-g-xTB cost: caffeine 50.5%/48.2%, imatinib 16.9%/21.1% at 4/8 threads. The 10% target was withdrawn; absolute times and ratios are both retained. This is the AES part only; G2, H0-anisotropy, overlap and ACP are not claimed completed. [Files, scope, tests and raw measurements](docs/development.md#aes-derivative-gauge-reuse).
- **The NN-xTB Hessian's frozen part by local second-order adjoints** (`response::strain_frozen::path_hessian`, [docs/perf/nn-path-hessian-20260929/](docs/development.md#nn-xtb-hessian-the-frozen-part-by-local-second-order-adjoints)): every term of the frozen functional — a shell-pair block of `S`, `H0`, the ACP projector overlap, the AES moments or the H0-anisotropy operator contracted with its adjoint, a charge-family, repulsion, D4, AES or exchange-kernel pair element, a D4 three-body triple, a coordination-number pair — is one small second-order Jet over its own variables (the difference vector of its atoms, the parameter slots of its shells and atoms, the descriptor drivers `q_EEQ`, `CN^basis`, `CN^H0`, `CN^D4`, and the Mulliken charges, AES multipoles and anisotropy fields as intermediates), and the path Hessian is `WᵀGW` plus the EEQ-BC charge node's own curvature (the production `R`–`R` table and an analytic χ channel), the slots' curvature, and the two bilinear matrix parts (ACP `Σ 2w (∂b)ᵀP(∂b)`, and the exchange `E_SS`, `E_Sκ` from the exchange `S` adjoint with `S` or the kernels replaced by path derivatives — homogeneous quadratic in `S`, linear in the kernels). It replaces the `nat(nat+1)/2` evaluations of the whole functional on atom-pair seeds. Gates: the path route against the atom-pair route sector by sector with every slot of every path class moving and dense curvatures (water 50, ethane 124, cisplatin 192 slots; the thirteen sectors these functionals carry within 1.8e-14 of the sector's largest entry, the two absent charge sectors zero on both routes; bar 1e-10); the NN-xTB Hessian gates unchanged to every printed digit (Romberg difference of the consistent gradient: trained-like 1.12e-10, wide contracted 2.61e-9, saturated 8.65e-8; untrained network vs the g-xTB production Hessian 4.59e-10). Measured caffeine, unified model, 4 threads: NN-xTB Hessian 97.18 → 19.89 s (g-xTB 15.14 s), the frozen part about 3.8 s per Hessian (was about 90 s); water unchanged (0.21 s).
- **The NN-xTB Hessian's pair seeds share fixed-centre shell-pair blocks** (`jet::static_blocks`, on by default; [docs/perf/nn-static-default-20260929/](docs/development.md#nn-xtb-hessian-fixed-centre-shell-pair-blocks-and-streamed-slopes)): a shell pair whose centres no seed direction moves is a bilinear form in the coefficient Jets over unit-coefficient primitive blocks built once per geometry (raw overlap, H0-basis scaled overlap with the exponent scale as its second-order Taylor coefficients, AES moment powers, H0-anisotropy dipoles, ACP projector rows). The contracted route's slopes `μ` come from the streamed gradient's captured adjoints where the streamed route serves the molecule. Gates: the stored blocks against the Taylor route on every coefficient and placeable slot (water 4.4e-16, ethane 8.3e-16, cisplatin 6.5e-16; bar 1e-12), the `nn::` (175), `jet::builder` (42), molecular/open-shell frozen and `nn_periodic` suites; the builders' value-slot bit-identity checks became numeric value-and-derivative checks (the blocks agree up to summation order). Measured caffeine, unified model: NN-xTB Hessian 313.07 → 97.18 s at 4 threads (g-xTB 15.45 s), 74.49 s at 8 threads (g-xTB 13.68 s). The frozen part is still `nat(nat+1)/2` pair evaluations; the analytic `O(N³)` route is open.
- **The NN-xTB Hessian's `3N` path CPHF solves run in parallel** (`nn::consistent_analytic_hessian`): the kernel is prepared once (`hessian::cpscf::PreparedCpscfKernel`) and shared, and the columns run in the fixed-parameter Hessian's budgeted chunks, folded in path order (each column is the serial column's computation). Caffeine, unified model: `nn.hessian.cphf` about 1.7 s per Hessian. Gates: the seven `nn::hessian` tests (contracted vs atom-pair route 2.0e-15, the Romberg consistent-gradient gates, path Fock vs frozen functional 5.5e-15). `tests/nn_performance.rs` prints every profiled scope with `NN_PERF_ALL_SCOPES=1`. Measured breakdown of the caffeine NN-xTB Hessian (313 s per Hessian against 13.6 s for g-xTB): the atom-pair frozen-functional loop 274 s (per evaluation: AES moments 43 %, S/H0 Jet matrices 18 %, ACP 16 %, H0 anisotropy 12 %, exchange 5 %), network and slopes 17 s, path Fock 4.2 s.
- **The AES `v·d²y` term of the molecular analytic Hessian in one pass per shell pair** (`hessian::moment::aes_moment_second_contracted`). The ten packed components of every atom are folded with their potential adjoint into one operator `Ω_I = Σ_p w_p (r − R_I)^p` before any integral is formed; the origin sits on the bra atom, so a pair's position derivatives are `±∂/∂B`, `±∂²/∂B∂B` of one `moment_1d_table` run per primitive pair (`formula::overlap::left_origin_moment_contractions`) and a same-atom pair has none; the coefficient channel is accumulated as a driver quadratic form `Uᵀ G U` (and `K U + (K U)ᵀ` for the position × coefficient channel) instead of a dense `3N × 3N` update per shell pair. The external-field dipole channel uses the same pass. Caffeine analytic Hessian (release CLI, 4 threads): `hessian.frozen.aes.moment_second` 12.27 → 0.044 s, wall 26.6 → 14.5 s; the full `3N × 3N` Hessian agrees with the previous route to 1.1e-15 of its largest entry. Gates: `the_contracted_moment_second_is_the_per_component_route` (water, cisplatin, ferrocene; bar 1e-12 of the largest entry, set before the run; measured 2.9e-15 / 2.0e-14 / 2.0e-14), the row-FD AES gate (7.1e-8 < 5e-6), the public-entry and relaxed water numerical Hessians, `efield_dipole` (field Hessian FD), `molecular_derivative_threads` (bit-identical at every thread count), release clippy `-D warnings` (train all targets, python lib). The per-component route stays as the gate reference.
- **a recorded run: J + HVP physical NN Hessian integration validated and benchmarked.** Updated the frozen-Fock regression to the `NetworkPath` interface and added exact SIMD row-update coverage (tails, repeated rows and signed/zero coefficients). Current NN library gates: 174 passed, 10 ignored; periodic: 7 passed; release clippy train/Python clean. Unified 4/256/3 with all 79,700,131 weights, nonzero heads, four threads: caffeine network-only J + contracted Hessian over all 72 directions 6.759 s / g-xTB 25.528 s = 26.5%; production E+gradient additional cost caffeine 0.1565 s (52.2%), imatinib 0.3571 s (15.9%). Water full-output network Hessian 0.0759 s, contracted 0.0991 s; full physical NN Hessian 0.190–0.194 s. The short water baseline varied enough that subtracting total times is not a usable isolated NN cost. The 10% target remains unmet; imatinib's full 204-direction Hessian and caffeine's full physical NN Hessian are unmeasured. A bit-identical HVP SIMD batching trial slowed imatinib and was rejected. Scope, commands, memory, hashes and raw results: [latest inference report](docs/development.md#latest-verified-checkpoint-a recorded run-j--hvp-integration).
- **NN slope-contracted Hessian by forward-over-reverse** (`NnModel::contracted_hessian_products`, `nn::model::tangent`; design §12, NN-xTB performance): `(∇²_R Σ_s μ_s x_s) v` for any weights `μ` and directions `v`, with the tangents of the same pass — the reverse sweep of `Σ μ x` with every cotangent carrying its tangent planes: `σ''` in the radial MLP and the heads, the product DAG's second-order terms, the edge sweeps with the same geometric decomposition as the forward tangents (`∂Y/∂Δ_x`, `∂R/∂r`), `∇²Y` (a three-variable Jet of the production harmonics) and `φ''` in the position steps. Gate `hessian_vector_products_are_the_pair_route_contraction` (against `Σ μ_s ∇²x_s` from the exact atom-pair route; every Cartesian and a mixed direction, every class weighted, water and methanol; bar 1e-9·(1+|ref|) set before the run): worst 1.0e-17 scaled (a recorded run, 171 lib tests).
- **NN edge sweeps channel-blocked, radial products per atom group, and the output Jacobian by forward tangents** (`nn::simd::edge_message{,_reverse}`, `nn::model`, `nn::model::tangent`). The message sweep and its reverse run all of an edge's entries per block of 16/32 channels (a run of one output slot or path accumulating in registers; single-edge A/B: forward 15.4 → 11.2 µs, reverse 27.6 → 24.6 µs); the fused radial last layer runs one product per ≥ 64 edges (consecutive atoms) instead of per atom; the atom-pair Hessian caches every edge's radial rows once per call (one caffeine pass 2.23 → 1.91 s). `NnModel::output_tangents` returns `J·v` of every raw output for any set of nuclear directions from one forward pass plus one tangent plane per direction (per edge four geometric sweeps shared by every plane: `∂Y/∂Δ_x` and `∂R/∂r`). Gates (bars set before the run): `the_blocked_edge_kernels_are_the_per_entry_sweeps` (1e-13·(1+|ref|)); `output_tangents_are_the_pair_route_jacobian` (every class and direction, water and methanol, 4 layers / 32 channels / lmax 3; bar 1e-10·(1+|J|), worst 2.8e-18). a recorded run/a recorded run: 169/170 lib tests, 7 periodic, clippy train/python.
- **NN output Hessian: no diagonal pair passes, and each pass uses the whole pool** (`NnModel::nuclear_derivatives`). An off-diagonal pair's Jet carries both atoms' diagonal blocks with the coefficients a diagonal pass computes (each Taylor coefficient is formed from the value and its own index's lower coefficients), so atom `a` reads its Jacobian and diagonal block from pair `(a, a+1)` (the last one from `(a−1, a)`): `(N−1)(N−2)/2` passes instead of `N(N−1)/2` (water 1 instead of 3). Inside a pass the edges (per target), the products and readouts (per atom, heads in parallel) and the channel maps (per degree) run in parallel with fixed write order, so small molecules use the pool. Existing gates unchanged and passing (a recorded run: 168 lib, 7 periodic including the wide periodic Hessian and 1/4-thread identity; clippy train/python). Measured: water network Hessian 0.090 s vs g-xTB 0.176 s = 51.0 % (80.8 % in a recorded run). The unit of larger molecules (ignored `probe_hessian_pair_pass`, one pass, one thread): caffeine 2.23 s, imatinib 8.34 s; with 253 and 2211 passes that extrapolates to ~141 s and ~4600 s on four threads against a 28.9 s g-xTB Hessian for caffeine — the atom-pair route cannot reach the 10 % target there (design §12, NN-xTB performance).
- **NN symmetric product: every read monomial once, and the coordinate-Jet sweeps vectorized** (`nn::symmetric::ProductPlan`, `nn::model::coordinate`). A contraction lists every symmetry-allowed monomial of its order but its coefficients read only some of them (unified shape, per layer: 1846 listed, 2582 entries read 913 planned monomials including prefixes; the `L = 0`-only last layer: 411 listed, 94 entries, 165 planned). The plan forms each read monomial once per atom as prefix × last factor — the per-contraction multiplication order, so every value is bit-identical (gate `the_product_plan_evaluates_every_read_monomial_bit_identically`); the f64 forward product therefore returns the same bits, and the reverse runs the plan's product DAG (roundoff-level change, wide models only; narrow widths keep their legacy order). For the output Hessian (adopted even though it alone is a small gain) the species weights are PRECONTRACTED once per call, `W̃ = U W_z` (one faer product per layer and species; 1555 `(M, τ)` pairs for 2582 entries), and the Jet product runs on SIMD lanes across channels (pulp, runtime-dispatched). The Jet edge sweep composes the radial weight as `d₀ + d₁ δr + d₂ δr²` so `w ⊗ h̃` is shared by every entry of a `(path, m1)` group. Gates (bars set before the run, 2e-12·(1+|ref|)): `planned_jet_product_matches_the_per_contraction_route` (all 28 coefficients, hidden and last-layer shapes, widths 37 and 256; worst 2.4e-15) and `simd_jet_edge_matches_the_per_entry_route` (worst 3.3e-16); the existing full-Hessian/VJP and thread-count gates pass (a recorded run: 168 lib tests, 7 periodic, clippy train/python). Measured (unified, full element table, 4 threads): water network Hessian 0.134 s vs g-xTB 0.166 s = 80.8 % (1.48 s before, 1148 % in a recorded run); imatinib NN part of E + gradient 0.375–0.415 s = 17.8–19.4 % (19.9 % before); caffeine unchanged at 40.7–41.8 %. The 10 % target is not met.
- **NN radial output Hessians**: wide models evaluate the radial MLP in its single distance variable using three-column faer products, then apply the complete second-order coordinate chain rule. The symmetric-product path also copies its first Jet factor instead of multiplying by a unit Jet. All 3N directions remain present. Direct 28-coefficient reference and existing full-Hessian gates are retained; measurement scope and target status are in [the NN inference report](docs/development.md#unified-nn-inference-performance).

- **Unified NN inference (4 layers / 256 channels / lmax=3)**: position reverse propagation no longer computes unused weight cotangents; prediction avoids unused MLP caches; channel maps and radial MLPs batch dense operations. The full output Hessian uses dense Taylor-coefficient linear maps, explicit second-order product/SiLU rules, deterministic parallel atom-pair sweeps, and translation invariance to reconstruct the last atom. All 3N directions and global heads remain present. Dense sums can change roundoff; no accuracy/convergence relaxation or model shrinkage. The 10% overhead target remains open; measurement definitions, results, validation and exclusions are in [the NN inference report](docs/development.md#unified-nn-inference-performance).
- **NN-xTB mechanism-B/C parameter slopes by adjoint contraction** (design §12 (NN-xTB performance) step 1, `nn::adjoint_contracted`): `qvszp_exponent_scale`, `acp_projector_exponent`, `eeqbc_chi` and `cn_covalent_radius` are contracted against the adjoints the streamed gradient already traces (`CapturedAdjoints`: the matrix-family adjoints and the per-atom q-vSZP basis-charge chain traces) instead of one frozen-functional Jet evaluation per slot. `eeqbc_chi` takes one EEQ-BC solve (`formula::eeqbc::eeqbc2025_chi_adjoint`) instead of `nat`; `cn_covalent_radius` contracts `∂CN/∂r_cov` with the CN adjoint of the H0 levels, `η(CN)` in `γ₂`/`τ₃` (`kernel_hubbard::charge_hardness_adjoint`, all shells in one `O(nshell²)` pass), the IPEA potential, repulsion `α(CN)` and AES `S_μ(CN)`; the AES moments' own basis response is `integrals::aes_moment_basis_driver_adjoint`. Gate against the Jet route, every slot of the four classes on water and caffeine at a generic shifted point, bar 1e-8 of each column (set before the run): measured 2.0e-16 … 3.6e-14 relative. Caffeine: 0.031 s against 9.5 s. Component gates: the one-solve χ adjoint equals the contracted `nat`-solve table to 1.2e-16; the hardness adjoint reproduces the per-slot `hubbard`/`shell_hubbard` kernel legs to 5.6e-17 absolute.
- **The consistent NN-xTB gradient runs on the streamed g-xTB gradient** (NN-xTB performance step 2): `nn::consistent_calculate` (CLI `--nn`, Python, ASE, the optimizer) takes the streamed route with the contracted B/C slopes whenever the streamed gradient's and the contracted slopes' screens pass and every class is served analytically; `nn::consistent_calculate_materialized` keeps the materialized state with the Jet slopes (the CLI uses it when `--multipole-gradient` reads the `3N` families from the state). The training loop's phase-1 slopes and `evaluate_model_sample` take the same route. Gates: streamed vs materialized consistent gradient on distorted water and caffeine with a calibrated `lite` model (largest shift 0.3 of its bound), bars 1e-10 Eh / 1e-8 of the largest component (set before the run): `|ΔE| = 0`, `max |Δg|` 1.5e-16 (water) and 3.3e-15 (caffeine) of the scale; the H2 consistent-force finite-difference gate (1e-7) now runs on this route. Caffeine, `lite` model: 0.405 s against 7.80 s for the materialized Jet route. The CLI runs the network once per geometry (`nn::prepare_forward` / `consistent_calculate_prepared`), not once to report the shifts and again for the forces.
- **NN faer follow-up on the recorded-run row-stacked kernels**: the nuclear-derivative channel maps stack atoms, angular components and Taylor coefficients into one GEMM per degree; narrow maps preserve scalar forward/input-adjoint accumulation order for the exact fragment and legacy checkpoint gates. Checkpoint loading no longer initializes millions of random weights that it immediately overwrites. Format/metadata compatibility and fresh-model initialization are preserved; startup phases are profiled separately. See the same inference report for measured status.

No tolerance, step size, cutoff or convergence setting changed for these optimizations. Bit-identity claims below apply only to the named paths; the NN dense kernels change summation order and use numerical-equivalence and derivative gates instead.

- **The overlap Hessian contractions skip AO blocks that are exactly zero in both orientations** (atom/shell charge masks contracted them repeatedly), and the PP/PC/CC channels build their per-image integral blocks in parallel in item order and fold them serially in item order. 2-atom NaCl analytic Hessian, hash `a331c06a788b0095` unchanged at 1/2/4/8 threads: wall −23% at 4 threads, −32% at 8. Gates: the 10 `hessian::overlap` finite-difference gates, `analytic_hessian_accepts_closed_shell_periodic_cell`.
- **The periodic AES `F_R` potentials are built once** (`PeriodicAesShared`) instead of per coordinate: 96 Ewald evaluations down to 2 for a 16-atom cell. All 36 NaCl Hessian entries identical in hex bits.
- **Geometry-only periodic frozen rows** for the H0 anisotropy, ACP and AES sectors under the default geometry-only EEQ basis (`geometry_only_basis`): the displaced operators are rebuilt from the geometry instead of a full displaced SCF (SCF builds per NaCl Hessian 13 → 1, wall −46% at 4 threads). Gate: row parity against the full displaced state at 2e-11 absolute, fixed-charge variants included.
- **The periodic H0 pair loop** builds its per-image blocks in parallel in item order (the H0-base lap 8.70 → 7.04 s on the 2-atom proxy; the gain is on larger cells).
- **Molecular Hessian:** the AES quadrupole diagonal powers are computed once instead of twice (`moment_second` −25% on the water 16-mer; 106.7 → 90.2 s), and the EEQ-BC basis-charge second derivatives are solved in parallel over their independent blocks (that scope 6.26 → 1.25 s). Same hashes; moment/AES FD gates 9, eeqbc 15/15.
- **The final gradient-buffer pass reuses the AES value integrals of the converged energy pass** (same geometry, basis charges and basis options; never across outer basis iterations). Gate: `buffered_pass_aes_cache_matches_fresh_integrals` (every block equal to a fresh build: closed shell, radical, cell).
- Two experiments were measured and reverted (+5% each): nested parallelism inside `moment_second_derivative_contract_raw` and across the MFX adjoint loop.
- **Tabulated shell-pair integral kernels in the production derivative buffers**. The per-function route recomputed every 1D Gaussian integral (with its exponential prefactor) for each Cartesian function pair, each primitive pair and each coefficient set; three f64 kernels in `formula::overlap` form each distinct 1D integral once per primitive pair and axis and replay the per-function arithmetic term for term: `overlap_blocks_shells_sets` (the value block and the q-vSZP coefficient-response blocks of one shell pair in one pass), `overlap_grad_blocks_shells` (value and centre gradient) and `moment_grad_blocks_shells` (the batched moment gradients of the AES multipole derivatives). Routed through them: the raw and scaled overlap blocks, their response and centre-derivative blocks (molecular and periodic band builders), the ACP projector rows and their response blocks, and the AES pair moment gradients. Bit-identical by construction and gated: `the_multi_set_and_gradient_shell_kernels_are_the_per_function_integrals_bit_for_bit` (`to_bits`, every entry, `l = 0..3` on both sides, three coefficient sets including the per-set fallback), the rattled 16-atom NaCl gradient and water printed byte-identical before and after, the 10 `hessian::overlap` finite-difference gates, bit-parity 5/5, thread determinism 4/4. Measured (release, 4 threads, rattled NaCl 16 atoms, energy + gradient): **41.6 s → 20.4 s wall**; band derivative integrals 29.9 → 4.6 s CPU, band values 6.1 → 2.3 s CPU, ACP rows 7.7 → 1.6 s wall, AES multipole derivatives 15.4 → 9.2 s wall.
- **The same kernels for the molecular moment integrals**: a multi-set moment kernel `moment_blocks_shells_sets` (every Cartesian function pair of a shell pair, every power, every coefficient set, each value bit for bit `moment_cgto_multi_sets`), and both moment kernels now take their 1D moments from one `moment_1d_table` run per primitive pair and axis (its entries are the values `moment_1d_orders` returns: the same terms in the same `(m, n, t)` order) instead of re-forming every shift power and Gaussian moment per term. Routed through them: the AES moment-block cache, the AES q-vSZP response moments (Cartesian and strain), the AES pair moment gradients of the strain carriers, the H0-anisotropy base/response blocks and centre-derivative blocks, the molecular AO multipole integrals the CLI prints, and the per-coordinate AES `F_R` blocks of the molecular Hessian and the periodic AES geometry. Gates: `the_tabulated_moment_sets_kernel_is_the_per_function_integrals_bit_for_bit` (`to_bits`, l = 0..3 × 0..3, 13 powers up to rank 4, three coefficient sets, and the single-set `moment_cgto_multi` identity), the existing gradient-kernel gate, imatinib / ferrocene / nickelocene (open shell) / RhCl(PMe₃)₃ / water energy + gradient and the sildenafil analytic Hessian printed byte-identical before and after, bit-parity 5/5, thread determinism 4/4, the touched lib tests 48/48. Measured (release, 4 threads, imatinib, 68 atoms, energy + gradient): **3.91 s → 2.78 s wall**; AES moment cache 193 → 73 ms, AO multipoles 243 → 110 ms, H0 anisotropy with derivatives 1015 → 518 ms, AES multipole derivatives 649 → 479 ms. What remains in the molecular gradient is mostly the materialization of the `3N` derivative families (the per-component overlap / H0-anisotropy blocks), and the molecular analytic Hessian (sildenafil, 63 atoms: 262 s) is the largest molecular cost; neither is addressed here.
- **NN training converges the structures of a step in parallel** (`[train] parallel_structures`, 0 = one per worker thread): the forward pass and SCF of phase 1, the SCF-bearing adjoint columns of phase 3 and the holdout SCFs run in parallel and are collected in sample order, while the saturation barrier and the backward pass into the one shared gradient stay serial in sample order, so every value is the serial one; warnings are carried back and printed in order. The analytic `∂E/∂x` columns (mechanism-A closed forms and density-Jet columns) are now taken from phase 1's own SCF, which is converged at the same shifts with the same options, and the state is dropped at once: an energy or reaction step costs one SCF per structure where it cost three (phase 1, then one state each for the closed forms and the Jet columns); only the force adjoint and the difference probes still converge their own. Gate: `the_parallel_step_is_the_serial_step_bit_for_bit` (two steps over three frames with `increment`, `hubbard`, `h0_selfenergy` and `qvszp_exponent_scale` trained and a holdout: losses, holdout losses and every weight equal in bits at 1 and 3 structures in flight); NN training tests 18/18. The knob is excluded from the resume contract (it does not change any value).
- **Energy-only SCFs in NN training without a force term.** The loop's SCFs (phase 1, the holdout, the difference probes and the state of the analytic columns) built the `3N` geometry-derivative families of a gradient that nothing read; without a force term they are now energy-only. Not bit-identical to the buffered route: the buffered route re-converges in its final pass, so energies differ at the SCF tolerance. Gate (bars set before the run): `the_energy_only_route_matches_the_buffered_one` — energy within 1e-10 relative and every mechanism-A and density-Jet column within 1e-7 of its scale, water with nonzero shifts on every class (passed).
- **Molecular gradients no longer build the `3N`-long derivative families** (design §12 (response caching and streaming (iv)); ). The streamed gradient now covers molecules — the molecular overlap builder writes `∂S`/`∂S̃` through the derivative sink (`build_overlap_matrices_into`), the EHT branch registers its `∂S̃` adjoint, and the molecular AES and implicit-solvation legs fold their charge potentials into the `∂S` adjoint — and the rank-one structure of the q-vSZP response is contracted directly: on a contracting sink the overlap, H0-anisotropy and ACP builders emit each response block and each atom-field derivative block once as a *chain block*, traced once and multiplied by its `dq/dR`, `dCN/dR` or `∂F/∂R` row, instead of forming one block per Cartesian component. Release CLI, energy + gradient, 4 threads: imatinib (68 atoms) 3.04 s / 796 MB → 2.28 s / 70 MB, sildenafil 2.74 s / 557 MB → 2.06 s / 63 MB, C₆₀ 3.86 s / 1043 MB → 2.74 s / 93 MB, water 17-mer 1.16 s / 261 MB → 0.92 s / 40 MB. The energy is bit-identical; the gradient differs from the materialized one at the summation-order level, gated at ≤ 1e-12 relative by `tests/streamed_molecular_gradient.rs` (caffeine, cisplatin, ferrocene, a field, ALPB and CPCM water: measured 1.2e-15 to 4.2e-14; the periodic gate 7.3e-15). The materialized families are unchanged bit for bit (bit-parity snapshots, `acp_derivative_pieces`, thread determinism). Details: `docs/perf/README.md`.
- **Measured, the three training-loop changes together** (96 GMTKN55 training structures of ACONF, ALK8, WATER27, PCONF21 and SCONF up to 39 atoms, 77 reactions, `lite`, `increment`/`hubbard`/`h0_selfenergy`, 2 steps, 8 threads, `nn-v042/bench/` (a local working file, not distributed)): the pre-change binary (serial, buffered SCFs, three SCFs per structure per step) **122.7 s wall** (574 s CPU); the new loop with `parallel_structures = 1` 17.4 s; with the default parallel structures **6.1 s** (30 s CPU) — 20× on the wall, 19× on CPU. The step-0 loss is identical in all three to the printed digits (the untrained model is baseline g-xTB).

### Changed

- **NN-xTB training defaults follow the paper and its reference implementation**. A reduce-on-plateau learning-rate schedule is on by default (`[train] lr_schedule = "plateau"`; NN-xTB Methods: factor 0.5 after more than 10 evaluations without a relative improvement of 1e-4, minimum 1e-9, and the run stops when the rate is at the minimum and the loss still does not improve). The monitored loss is the holdout loss at the steps `eval_every` evaluates it, the training loss when there is no holdout. The schedule state (current rate, best loss, evaluations since it) is carried in the checkpoint metadata, so a resumed run continues the schedule; `lr_schedule = "constant"` keeps the old behaviour. The default gradient clip is 0.5 (the global gradient-norm clip of the paper's reference implementation, CodeOcean capsule 1479726, `train_unified.yaml`, MIT — the value gfn2-rs records adopting from it; the paper's text states no clip), was 1.0. Both change the training contract, so a checkpoint written before this refuses to resume under the new defaults (it still loads for inference and `eval`). Gate: `the_plateau_schedule_reduces_after_patience_and_stops_at_the_minimum` (PyTorch `ReduceLROnPlateau` semantics, the stop rule, the checkpoint round trip and the update at the reduced rate).
- **NN parameter heads and configurable paper sizes:** new models read only the final scalar features through independent three-linear-layer MLPs for every parameter/shell (two SiLU hidden layers). `unified` is 4 layers / 256 channels / lmax 3, `benchmark` is 4 / 150 / 2, both with head width 128; `layers`, `channels`, and `lmax` are independently configurable (`lmax` 0–3). New checkpoints use `GXNNv004`, JSON schema 3 (superseded by `GXNNv005` / schema 4 with the global heads, which read both). Existing MACE `GXNNv003` / schema 2 models retain their original layer-summed heads and can still be loaded and saved; a pre-change binary fixture pins predictions and position VJPs bit for bit. This supersedes the per-layer readout and format statements in the original MACE migration entry below. Twenty illustrative reaction-training steps match a 10+10 resumed run byte for byte; a full 4/256/3 one-step training smoke test also completed. Neither run is an independent accuracy qualification.

- **An eligible molecular gradient takes the streamed route by default** — `GxtbCalculator::calculate_with_generated_scf` (the optimizers, the frozen-phonon and elastic loops, NN training without a state), the CLI single point and `gxtb_rs.calculate`. Eligible means a closed-shell restricted reference at integer occupation with the unified exchange, no finite magnetic field, no post-SCF CPCM-X and no iterated q-vSZP basis; everything else, every cell, and `calculate_with_generated_state` keep the materialized route (the latter streams only on an explicit `GeneratedScfOptions::derivative_streaming`, now honoured for molecules too). Printed gradients move in the last digits only; energies are identical. A streamed state carries no `3N` family and is marked (`ElectronicState::derivative_families_streamed`): its family fields are `None`, so a consumer that needs one fails by name, and `calculate` refuses such a state instead of assembling a gradient with those legs missing. The CLI keeps the materialized route when `--multipole-gradient` reads the families from the single-point state; `DIAG_MATERIALIZED_GRADIENT=1` forces it for measurement. `streamed_gradient` is the new public entry; `streamed_periodic_gradient` keeps its contract.
- **The NN-xTB network is MACE** (Batatia et al., NeurIPS 2022), the architecture NN-xTB uses; before, it was a two-body equivariant message-passing network (NequIP-like, no product basis). `src/nn/model.rs` per layer: channel-mixing lift of the incoming features, the A-basis (radial MLP × edge harmonics, coupled with the triple-product table and normalized by `avg_neighbors`), a channel-mixing linear on A, the symmetric contraction `m = Σ_{ν,η} W_{z,ν,L,η,k} B^{ν,L}_η(Â)` with element-dependent weights (correlation order up to 3, i.e. four-body features per layer), a linear on the messages, an element-dependent skip connection in every layer (mace-torch's residual interaction block; in the first layer it carries the species embedding into the scalars), and a per-layer readout on the scalars (linear, and an MLP for the last layer) summed over layers; every readout starts at zero, so an untrained model is baseline g-xTB bit for bit. The generalized Clebsch–Gordan tensors (`src/nn/symmetric.rs`) are computed as the null space of the O(3) equivariance constraint on the network's own real harmonics (Wigner blocks projected with the exact Lebedev rule), split by degree multiset, put in a canonical basis (RREF + Gram–Schmidt) and shared per shape. Species rows: the covered elements (by default the training set's) plus one shared row. Normalization and initialization follow e3nn's conventions as MACE does, so features stay `O(1)` through the layers: component-normalized edge harmonics (`√(4π) Y`), every edge-coupling path scaled to unit gain, the second-moment SiLU gain 1.679 in the radial MLP, and `N(0, 1/fan_in)` per weight matrix (the contraction weights `N(0, 1/N_basis)` over unit-norm basis polynomials, the embedding `N(0, 1)`), replacing the former single `0.5/√channels` for every tensor, so `channels`, `layers`, `lmax`, `hidden_lmax` and `correlation` scale independently. New `[model]` keys `hidden_lmax`, `correlation`, `radial_depth`, `avg_neighbors` (default: the training set's mean neighbour count), presets `lite`, `mace` (the MACE paper's default model) and `faithful` (4 × 150 with MACE defaults for the rest — the reference work's remaining hyperparameters are not verified). Breaking: checkpoints are `GXNNv003` and weight files schema version 2; `GXNNv001`/`GXNNv002` and version-1 files hold the old network and are refused by name. Gates (`nn::symmetric`, `nn::model`): the number of basis polynomials for every `(ν ≤ 3, L ≤ 2, lmax ≤ 3)` equals the irrep multiplicity from the Weyl character integral over O(3); every basis polynomial rotates as `D^L` to 1e-10 at unseen rotations and picks up `(−1)^L` under inversion; the Wigner blocks reproduce the harmonics to 1e-12; the model is invariant under rotation, translation and reflection on a chiral fixture (1e-10), permutation equivariant, exactly separable for distant fragments (bits), element dependent; the training VJP matches a central difference for every parameter (1e-6 relative) and the position VJP for every coordinate; checkpoint and JSON round trips bit for bit; pre-MACE files refused.
- **The periodic frozen Hessian rows are analytic under the default basis.** ACP folds the image-resolved projector overlap before its quadratic contraction (cross-image terms kept); H0 anisotropy uses image-resolved moment and atom-field product rules; AES uses Cartesian Taylor jets of the image-folded moments with the Mulliken, EEQ/CN basis, dipole-scale and periodic-kernel drivers. The central difference of the analytic frozen-P row remains the reference, and the fallback for supplied or iterated basis charges and for a nonzero H0-anisotropy override, where it carries `FiniteDifference` provenance. Gates: ACP on the triclinic water/OH fixtures 1.898e-13 / 4.316e-13 Eh/bohr² against Richardson (limit 2e-8), with step halving, nonzero image contrast, symmetry, translation and 1/4-thread bit equality; `periodic_operator_analytic_matches_richardson_rows`, `periodic_aes_analytic_matches_richardson_rows` and their fixed-charge variants. The integrated regression of the switched route has not finished (see below).
- **Usage examples:** the 16-atom phonon, elasticity/EOS/relaxation and duplicate ASE examples are `# expensive`; the ordinary ones use one hyper-Raman coordinate and a demonstration 2×2×2 k grid. Ordinary run on the first modified wheel: 10 passed, 6 expensive skipped, 58.08 s (every block under 60 s).

### Fixed

- **Fused NN joint reverse propagation**: requesting both weight and nuclear-coordinate cotangents no longer skips the edge position path. A nonzero wide-network regression compares joint/separate calls, the materialized reference, and all water coordinate finite differences; restoring the original bug in a scratch copy makes the test fail. Public separate weight/position calls were unaffected.

- **The production analytic Hessian at a fixed NN shift table** (`hessian::analytic_hessian_report` with `nn_shifts` installed — internal consumers; the CLI and Python NN Hessian take `nn::consistent_analytic_hessian`) read several sectors at the element parameters while the SCF had converged at the per-atom shifted ones. Measured class by class (`probe_fixed_shift_production_hessian_per_class`, water, `|u| ≈ 0.5`) against the Richardson difference of the fixed-shift gradient: `repulsion_alpha` 1.1e-1 and `repulsion_zeff` 9.4e-2 relative (the repulsion elements were built with `RepulsionElement::from_store`), `cn_covalent_radius` 3.0e-2 (the H0 coordination number, its derivatives and its atom Hessians were counted with element radii in the frozen gather, the EHT prefactor Hessian, the AES `S_μ` channels and the overlap context's global-CN option), `hubbard` 2.6e-3 and `shell_hubbard` 1.0e-3 (the γ2, τ3 and MFX kernel second derivatives took the unshifted hardness), `aes_dipole_scale` 8.5e-5 (the `S_μ` channels and the AES frozen rows), and `fock_cscale` refused outright ("BOCORR pair (0,1): rebuilt kernel != state kernel"). Every one of these sites now reads the state's (or the options') shift view — `coordination_number_atom_hessian_with_shifts` is the new per-atom-radius sibling of the CN atom Hessian, bit-identical without a model — and so does the response kernel-geometry CN (Raman, excited-state Hessians). After: every class at the difference's floor (4e-10 … 4e-9 relative), and the gate `the_fixed_shift_production_hessian_matches_the_difference_of_the_fixed_shift_gradient` (a randomized model's full shift table, all 17 classes; bar 1e-6 set before the run) measures 4.4e-10 with the shifts moving the Hessian by 1.2e-2 of its scale. Audited and deliberately left: the logistic basis CN (an analysis-only variant whose value function also uses element radii), the H0-anisotropy pair tables and the IPEA shift (no NN class), D4 (excluded), the ACP block (already shifted), the AES Fock's diagnostic-only dipole scale. The existing gates of every touched module pass unchanged (`hessian::analytic` 9, `frozen_total` 14, `frozen_bocorr_molecular` 7, `moment` 7, `frozen_aes_row` 1, `overlap` 10, `kernel_geometry` 7, the EHT prefactor gate).
- **Feature registry completeness:** `analytic-quartic-fc-tensor` (wired at 0.4.1) is now in the three-surface table of `docs/api.md` and compile-checked by `rust_entries_resolve`, and the `_profile_snapshot` / `_profile_reset` hooks registered on the Python module have `.pyi` stubs. The three `features::tests` gates that caught them pass again.
- **Gradients of axis-parallel diatomic-frame pairs** (found by the official oracle below): the scaled-overlap derivative differentiated the diatomic frame's harmonic transform, whose azimuth derivative has `1/sin θ` terms; the gauge-free channel-projector form was used only for `xy/r ≤ 1e-10`, so a bond `1e-9 … 1e-3` off an axis — the central metal of an optimized symmetric complex (WMe₆, Cr(CO)₆, ferrocene-type axes) — got gradients of 1e2 … 1e8 Eh/bohr from round-off `ε/sin²θ`. The production derivative now differentiates the projector form (polynomial in `u = bond/r`, exact through the axis) at every orientation, with no angular threshold; the transform derivative is kept only as a test oracle. Gates: the projector derivative against Richardson differences on and near the axis; `the_projector_and_transform_branches_agree_away_from_the_axis` (bars registered before the run: ≤ 1e-11 of the derivative scale for `sin θ ≥ 1e-2`, and the transform worse than 1e-6 at `sin θ = 1e-9`, so the gate is not vacuous); the Jet overlap-slice gate 5 on the axis and `1e-9` off it; the 160-system oracle failed on 12 systems before the fix and passes on all 160, every term, with the final build (`validation/official-v2.0.1/comparison.json`, binary sha256 `740a0412…`, run; records in `gauge-free-root/` (a local working file, not distributed)).
- **NN: the cotangent of an atom the model does not cover is no longer propagated.** Its output is replaced by zero after the forward pass, but the backward passes read the cotangent at that atom anyway and moved the shared weights through a readout whose output had been discarded (both the training VJP and the position VJP). Gate: `an_uncovered_atom_is_masked_both_ways` (zero shift, and exactly zero weight gradient from a cotangent on uncovered atoms only).
- **Vinet EOS fit:** energy-zero centering and the analytic parameter Jacobian (no subtraction of large electronic energies to get small derivatives). Gates: `vinet_converges_on_the_usage_scan_with_an_arbitrary_energy_zero` (the measured nine-point usage scan with a shifted origin), the synthetic recovery test; EOS unit tests 6/6.
- **Cotton–Mouton scalar:** the internal magnetic operators use the Gaussian field (B/c) while the conversion used the conventional Hartree field unit; the molar scalar changes by c² (the Hartree magnetic unit as tabulated by [NIST CODATA](https://physics.nist.gov/cuu/pdf/CODATA_RMP2016.pdf)). Gates: `magnetic_response_conversion_preserves_a_physical_field`, the conventional-unit reference prefactor; scalar/rotation tests 4/4.
- **NN training:** the mean objective averages its weight gradient before clipping, consistent with the reported mean scalar. NN training tests 17/17 (run from the repository root; one direct-binary run from another directory could not find the parameters).
- **Stale documentation:** all 15 NN parameter classes have analytic `E_p` and `E_Rp` (the full geometry-dependent force-loss chain is separate, see Known issues); the ALPB/CPCM production Hessian block is analytic; the NN difference-reference module.
- **clippy 1.97 (`-D warnings`) was red** on three sites: two `manual_is_multiple_of` in `src/nn/train.rs` (both behind a `> 0` guard, so `is_multiple_of` is behaviour-identical — the zero divisor is never reached) and a `let_and_return` in the parallel EEQ-BC second-derivative block. Fixed at the site; `--all-targets` and `--features python --lib` clean.
- **`analytic_hessian_accepts_open_shell_periodic_cell`** asserted `warnings.is_empty` since the previous revision and broke when the design §15(e) provenance warning landed (red on the pre-change baseline as well). It now pins exactly that warning (length 1, both §15(e) markers) and still rejects anything else; its numeric check (2e-5) passes.

### Added

- **The analytic NN-xTB Hessian, molecular, full `3N × 3N` with the network chain** (`nn::consistent_analytic_hessian`; `gxtb-rs --nn model.gxnn mol.xyz --hessian`, which refused before). Along each network path direction (a nucleus moves and every parameter shift follows to second order) the non-stationary 2n+1 form over the frozen Lagrangian gives every term of the paper's Eq. (25) at once, with one CPHF solve per coordinate: the frozen part is the frozen functional on atom-pair Route-A seeds (`Jet<6, 2, 28>`) carrying each parameter slot's second-order Taylor increment through the bounded map (`exp(Δlog p) − 1` for multiplicative classes), the response part the path Fock and metric of the frozen kernel Jet — which now accepts NN shifts (shifted views; hardness, Hubbard, `γ3`, repulsion, AES and exchange seeds) — and `W^(c)` from the certified `W = ½PFP`; `increment` in closed form. This route converges the SCF to at least 1e-10/1e-10/1e-12 (caffeine violated `W = ½PFP` by 2.8e-6 at the single-point defaults, and the certification refuses rather than differentiate it). Gates on water, bars set before the runs: the path Fock against the frozen functional's own derivative 5.0e-15 (bar 1e-9); an untrained network against the production g-xTB analytic Hessian 4.6e-10 (1e-7); a trained-like (`|u| ≤ 0.5`) and a saturated (`|u| = 3`) network against the Romberg difference of the consistent gradient 1.1e-10 and 8.6e-8 (1e-6), the network's share 3.0e-2 and 0.69 of the scale. The saturated gate first ran against a one-level Richardson pair and measured 1.8e-5; `probe_saturated_step_convergence` showed that residual falling ×17–20 per halving of the pair (the reference's `O(h⁴)` truncation, the same with and without global heads), so both difference gates use the two-level Romberg value of `(2e-3, 1e-3, 5e-4)`; the bar did not move. Cost (release CLI, 4 threads, two runs on a shared machine): water 0.44 s; caffeine 440–777 s, of which 301–629 s are the 300 frozen pair evaluations and 87–89 s the network's pairwise second derivatives — `O(nat²)`, so drug-sized molecules are out of reach on this route. Refused by name: a cell, an open shell, a smeared reference, a field, solvation, a magnetic field, the iterated basis. `docs/nn-training.md` §11.2.
- **NN-xTB global heads, on by default** (paper Eqs. 17 and 21). A global class is one value per structure (`Layout::Global`), predicted by its own three-layer head from `(Q, M, Σ_i z_i)` — the total charge, the spin multiplicity and the sum-pooled final scalar features — with a zero-initialized last layer. Two classes, the g-xTB counterparts of a subset of the paper's globals: `h0_kshell` (`pg_h0_kshell`, the H0 shell-pair factor `W_ab = c·½(K_a + K_b)`; the paper's `k_ss, k_sp, k_pp, …`) and `tb3_kshell` (`pg_tb3_kshell`, the `K_l` of `γ3 = Γ_A·K_l`; the paper's `K_s, K_p, K_d`), multiplicative, ±10% in log space; the D4S globals stay excluded. Both carry the full analytic chain: closed-form `∂E/∂Δp` by linear-form identities on the production EHT `H0` (molecular and the periodic band fold) and third-order energy; Route-A seeds (`h0_kshell` on the H0 prefactor, exact because it is linear in `W`; `tb3_kshell` on the `γ3` increment, formed together with `hubbard_derivs` so the mixed term is kept) for `∂²E/∂Δp∂R` and the Hessian; the network's VJPs and nuclear Hessian through the pooled sum. The cost is stated, not hidden: the global classes are not size-consistent (two distant fragments pool to `z_A + z_B`); the per-atom classes stay exactly separable. The heads are inactive (exact baseline, no gradient) under a periodic cell (a unit-cell sum is not supercell-invariant) and on a structure with an uncovered element, and the CLI says which. Checkpoints are `GXNNv005` (a `global_heads` flag) and weights JSON version 4; `GXNNv004` / version-3 files load as models without global heads, predict exactly as before, train their per-atom classes only by default (an explicit global class is refused by name) and can be grown into models with them, per-atom predictions kept bit for bit. Gates: the analytic `∂E/∂Δp` against the arbitrated full-SCF difference on water and the methyl radical (7e-8 … 1.8e-7 relative, ratio 3.99, the same Richardson floor as the other classes), the Euler identity of the third-order energy in both factors (1e-13), `∂²E/∂Δp∂R` against the difference of the re-converged gradient (h0_kshell 1.2e-8 … 1.5e-8, ratio 3.996; all 17 classes covered), the periodic analytic adjoint against its re-converged difference (h0_kshell slot 0: 7e-9, ratio 3.9994), the large-box limit and the flat-band supercell (`∂E/∂K` of the doubled cell twice the primitive one to 2e-8 / 3.5e-7), the model gates (training VJP and position VJP for every weight and coordinate, every output's nuclear Hessian, invariances, `the_global_heads_read_the_pooled_sum_and_q_m`: pooled input of two distant copies = twice one copy, `(Q, M)` reach only the global heads, inactivity), growth and the v004 / version-3 compatibility loads. `docs/nn-training.md` §1.2.
- **NN output nuclear Hessian tensors:** `NnModel::nuclear_derivatives` evaluates every atom/shell output in all 15 classes with second-order Taylor arithmetic and returns its full `3N × 3N` matrix and Jacobian. `bounded()` includes the tanh `B''` term. A nonzero-model gate checks every output and coordinate pair against Richardson-extrapolated differences of the independent position VJP, plus translation sums. These are NN output derivatives, **not yet the SCF-relaxed energy Hessian**: the physical `E_pp` response and full Eq. (25) chain remain unconnected, and `--nn --hessian-analytic` still refuses with that specific reason. The paper's Eq. (25) and multiplicative-parameter chain are recorded in `docs/nn-training.md` §11.1. (Connected since: the analytic NN-xTB Hessian above.)

- **Experimental, outside g-xTB: the coupled basis-charge response of the iterated q-vSZP basis** (`DIAG_ITERATE_QVSZP_BASIS` / `iterate_qvszp_basis_charges`; g-xTB itself has no basis-charge iteration and no coupled response, and nothing computed with this option is a g-xTB result). `response::basis_charge_response` (design (a), the outer response iteration): the iterated basis is the fixed point `q = M(R, P, q)` of the Mulliken map, its energy is stationary in `P` but not in `q`, and the gradient needs `dq*/dR = M_R + M_q dq* + M_P dP`. For a candidate derivative `D` the existing machinery — the derivative buffers and `F_R` columns built with `D` as the basis-charge derivative, the CPHF `dP/dR` with its metric term — gives the Mulliken response `G(D)`; `G` is affine in `D` with one `nat × nat` Jacobian for every coordinate, so the outer iteration is Newton with that Jacobian (one base evaluation, one probe, then steps until the fixed-point residual is below 1e-8) and costs about `2·3N + N` response solves instead of the ~30·3N first estimated. The accepted state carries its buffers on `dq*`, so the ordinary assembly returns the coupled gradient. Default path untouched (the dispatch fires only for the iterated option with derivative buffers). Gates, bars registered before the first run (`the_coupled_basis_charge_response_differentiates_the_iterated_basis`, water and the water cation doublet, all 9 components each): `dq*/dR` against the Richardson difference of the converged basis charges 1.3e-10 / 1.2e-9 (bar 1e-6); gradient against the Richardson difference of the iterated energy 2.9e-11 / 3.4e-11 (bar 1e-6; the cold-EEQ route was off by 1.9e-4); fixed-point residual after the first Newton step 2.0e-13 / 1.7e-13 (bar 1e-8); the energy beside the gradient equal to the plain loop's to 1.4e-14 / 0 (bar 1e-10); non-vacuity: `max |dq* − dq_EEQ|` 0.27 / 0.36 (> 1e-2). Refused by name (`the_uncovered_iterated_basis_routes_are_refused`): a cell (the periodic basis-charge response: the periodic AES `F_R` seed rebuilds the cold EEQ-BC basis), a supplied `initial_charge_derivatives`, and `dP/dR` asked with the iterating options (the APT and everything else built on it); the analytic Hessian keeps its refusal. `tests/basis_response_audit.rs` (ignored, run): molecular water `eeq` 5.9e-12, `fixed` 1.7e-11, `iterated` 4.2e-13; the periodic water `eeq` 6.9e-12, `fixed` 1.0e-11, `iterated` refused by name. On the same tree: clippy `--all-targets` and `--features python --lib` clean, the lib tests touching the iterated basis or the state path (molden, spin coupling, elastic, periodic frozen rows, state generation, `dP/dR`) 52/52, bit-parity 5/5, thread determinism 4/4.
- **Official g-xTB oracle for molecules** (`validation/official-v2.0.1/`, `scripts/official_oracle/`): the official binary (xtb 6.7.1 26dd68d with `--gxtb`, g-xTB v2.0.1 preliminary) on 160 systems — 60 drug molecules from PubChem (SDF and CID kept), 60 organometallic complexes and 40 non-covalent complexes — each optimized by the official program (`--opt`) and single-pointed at both its input geometry and its optimized one, with every printed term (core increment, dispersion, electronic, total), the gradient, the Mulliken charges, the dipole and the HOMO–LUMO gap stored as JSON; plus official single points on the 170 deliberately distorted structures of `validation/oracle/` (167 references; the official SCF does not converge for AuCl, CmCl₃ and EsCl₃, which keep an empty reference). Bars registered before the comparison: increment and dispersion 1e-9 Eh, electronic and total 1e-6 Eh, gradient 1e-5 Eh/bohr, charges 1e-4 e, gap 1e-5 Eh. Result (after the gradient fix under Fixed): 160/160 pass on every term; worst totals 9.9e-7 (drugs, imatinib), 4.6e-7 (organometallics), 3.1e-7 (non-covalent); worst gradients 6.5e-7, 8.0e-6 (WMe₆, input geometry), 9.3e-8. `tests/oracle_energies.rs` on the distorted set: 164/167 within 1e-6; the three others are not implementation differences (Known issues).
- **NN checkpoints carry the AdamW state** (moments and step in optional GXNN v002 metadata; old files still load), explicit validation datasets (`[data] validation_dataset`) and a separate `<stem>.best.gxnn`. Gates: exact optimizer resume, malformed-state refusal; an RG18 pilot resumed 4+4 steps byte-identical to 8 continuous steps.
- `scripts/profile_usage.py` (one process per call, `VmHWM` sampling, completed-call marker), `scripts/prepare_nn_corpus.py` (pinned GMTKN55/BOTNet acquisition), `scripts/validate_water_response.py`, `scripts/inventory_validation.py`, and the ignored `tests/basis_response_audit.rs` (energy/gradient consistency per basis-charge mode).

### Verification so far

Starting point: the shipped v0.4.1 zip (SHA256 `97bba0371d2102ec0cd337a34ed069609b07856e886d4acd7882e45cc748aa4c`) matched the working tree file for file (1,174 files, after newline normalization). The recorded-run kpts EOS failure recorded at 0.4.1 came from the old test; the corrected, shipped test is not a regression on that evidence. The capability section of the usage page passed in the ordinary run. Only the lines added in this work were conformed to rustfmt (the tree has older rustfmt drift, and a whole-file reformat or CRLF normalization belongs in a separate whitespace-only commit). An independent review of the performance changes (source hashes in `v042-review/reviewed-source-sha256.json` (a local working file, not distributed)): 222 Hessian-related tests passed (14 ignored), EEQ 15/15, bit-parity snapshots 5/5, public periodic Hessian tests 6/6, thread determinism 4/4. Open-shell periodic Hessian sector ladder against the numerical Hessian (as preserved in the log; its first rungs were lost): +ACP 8.4e-6, +H0 anisotropy 5.5e-6, +exchange 6.6e-6, full physics 7.3e-6; relaxed vs Richardson 1.64e-7; dense NaCl primitive cell vs Richardson 3.36e-8; H0-base gate 1.1e-6. Water's out-of-plane polarizability (`scripts/validate_water_response.py`): α⊥ = 0.0235691791152 bohr³, Richardson dipole difference 1.722e-12, axis-permutation covariance 1.776e-15 — model-internal consistency, not agreement with experiment.

### Not yet done

- Controlled before/after profiles of the energy, gradient and all five phonon calls, with SCF/response counts, thread reproducibility and physical invariants; ground-state optimization based on them.
- The standalone relaxation and the `# expensive` sections; the ordinary usage run on the final wheel and the corrected kpts EOS test.
- The integrated regression of the analytic periodic rows; the rest of the magnetic-unit audit.
- Numerical validation and a CLI flag audit of the 143-feature inventory.
- NN: the full analytic force-loss chain, loss/weight checks at nonzero outputs, the grouped split audit, staged training, independent evaluation, final best/last models with configs and a cost/accuracy report.

### Known issues

- **Periodic Hessian and stress paths under an NN shift table** still count the H0 coordination number with element radii (`hessian/periodic/band_second.rs`, `calculator/periodic_stress.rs`, `response/strain_response.rs`). No NN surface reaches them — the NN-xTB Hessian refuses a cell and the periodic NN force is refused — so they are recorded here rather than fixed blind.
- **Iterated q-vSZP basis (`DIAG_ITERATE_QVSZP_BASIS`, an experimental option outside g-xTB: g-xTB has no basis-charge iteration and no coupled basis-charge response):** the molecular gradient is now the coupled one (Added, above). Before, the gradient differentiated the cold EEQ-BC basis: `tests/basis_response_audit.rs` failed on the periodic water by 1.894e-4 against the 1e-6 Richardson bar (−1.54477e-2 vs −1.52584e-2). Still not covered, each refused by name: the periodic gradient (the periodic basis-charge response), `dP/dR` and the properties on it, the analytic Hessian (`iterated_basis_is_not_silently_differentiated_as_cold_eeq`; it needs the second-order coupled response), the periodic stress and the strain Jet builders; the numerical Hessian works. A smeared reference is refused by the `dP/dR` engine. Two stashes of foreign in-progress coupled-basis work are preserved, not applied (`QUARANTINE`, `QUARANTINE-2`). See docs/notes.md for what the option is.
- **A constant per-element offset against the official g-xTB (+1.6e-8 Eh per atom on average).** gxtb-rs is higher than the official program by an amount that is a property of each atom, not of the geometry: He +1.635e-8 Eh and He₂ exactly twice that, H₂ at 0.74 and 1.10 Å the same +6.3e-9, Ne +7.1e-8, Ar +5.4e-8, Kr +5.3e-8, N₂ +6.3e-8, CH₄ +3.4e-8 (the probe `offset_probe.sh` (a local working file, not distributed), both programs converged tight). On He (one basis function) it sits in the electronic energy with the core increment identical to all printed digits. Being constant per element, it cancels exactly in every reaction energy, conformer energy and gradient. Not its cause: rounding the parameter set to single precision (that moves the energies by 1e-7 … 1e-6, the wrong size and pattern). Unresolved.
- **Three distorted rows of `tests/oracle_energies.rs` are reported in their own sections** (decision; the 1e-6 Eh bar is unchanged and no row is dropped). *Official state ambiguous:* B020 (ethene twisted by 90°, restricted) — the official program converges to different restricted solutions depending on its OpenMP thread count: −78.3760371366 Eh at the 2 threads the reference was recorded with (a zwitterionic solution, dipole 0.9 au), −78.4102845766 Eh at 1 thread and in some 4-thread runs; the row must match one of the observed official states and gxtb-rs matches the second to 5.5e-8 Eh (the per-atom offset above). That solution is stationary and stable within the restricted class (the only negative Hessian eigenvalue, −0.092 Eh, is the RHF → UHF triplet channel expected for a twisted double bond). A thread audit of all 170 rows (1, 2 and 4 threads, `validation/official-v2.0.1/thread_audit.json`): 165 give the same result at every count; besides B020, the CfCl₃ run at 1 thread and the AuCl and CmCl₃ runs did not converge within 250 cycles, and EsCl₃ (no reference) gives two values 1.5e-3 Eh apart at 1 and 4 threads. *Different SCF solutions:* A094 PuF₆ and A098 CfCl₃ (open-shell f systems with near-degenerate configurations) — the two programs converge to different UHF solutions of the same charge and multiplicity; the test prints both energies side by side (gxtb-rs −4.6e-5 and −1.3e-4 Eh from the reference at its default settings) and scores neither as agreement nor as disagreement.
- **The default SCF can stop on a saddle for open-shell f-element systems** (above): CfCl₃ at the default tolerances reports convergence while the orbital density disagrees with the SCF density by 1.2e-3, and does not converge in 500 cycles at tight tolerances without `--stab-follow`.
- Still finite differences in production (the audit table): the Grüneisen force constants at three volumes, the fourth-order elastic constants, the piezoelectric strain routes, the `param_fit` loss.

## [0.4.1]

Fixes found after the provisional v0.4.0 zip and two additions requested. Every item names its gate; what did not run on this tree is marked.

### Added

- **MRSF-g-xTB from a closed-shell (singlet) input**. MRSF builds its states from the `M_s = 1` ROKS triplet of the input's own atoms, charge and electron count (`response::mrsf::tda::mrsf_reference_molecule`, theory §31.1): a singlet input is mapped onto that triplet, so `gxtb-rs mrsf water.xyz --mrsf 4`, `gxtb_native.mrsf(numbers, positions)` (new `uhf=` keyword, default 0) and `GxTB().get_mrsf(atoms)` run on a closed-shell molecule; the triplet input (`--multiplicity 3`, `uhf=2`) gives the same states bit for bit. The report records the input (`input_multiplicity`, `reference_multiplicity`, a `MODEL [mrsf]` line): for a closed-shell molecule S0 is its ground state, not the RHF. MRSF produces singlets and triplets only: an odd electron count (doublet, quartet) has no triplet reference and is refused by name (from a quartet, `M_s = +1/2` is one flip from `+3/2` but not from `−3/2`, so the mixed-reference construction does not exist); a quintet reference too. Gates: the singlet and triplet inputs give bit-identical states and S0 gradients, a doublet and a quintet are refused (`a_singlet_input_runs_on_the_triplet_of_the_same_electron_count`, formaldehyde; lib `response::mrsf` 9/9); Python parity on water (ASE = native, singlet = triplet bit for bit) and the doublet refusal on both surfaces; the CLI on closed-shell water (S0 at ω = −0.588 Eh below the ROKS triplet, ⟨S²⟩ 0, below every triplet root; Goldstone residual 3.7e-16); the CLI matrix now runs `--mrsf` on the closed-shell fixtures (30156 invocations, 0 broken). A 15-molecule closed-shell validation (`mrsf_from_a_closed_shell_singlet_input`, ignored) is in the repository and has not run on this tree.
- **The full molecular analytic quartic tensor on every surface**. `response::quartic_force::analytic_quartic_force_constants_tensor_report`: every unordered quadruple `a ≤ b ≤ c ≤ d` assembled once by the `2n+2` engine and written into all its orderings; sampled quadruples re-assembled in two further slot orders to measure the permutation asymmetry; the translational sum rule on the full array. CLI `--quartic-tensor --quartic-tensor-save PATH`; new task commands `gxtb-rs cubic IN.xyz --cubic-tensor-save PATH` and `gxtb-rs quartic IN.xyz --quartic-tensor-save PATH` (the `anharmonic` command lists `--quartic-cartesian` and points at them); Python `analytic_quartic_force_constants_tensor`, ASE `get_analytic_quartic_force_constants_tensor`, registry row `analytic-quartic-fc-tensor`. Gates: on tilted H2 (126 quadruples) every probed entry is bit for bit the Cartesian request on its own quadruple and every ordering holds that value, permutation asymmetry 8.9e-16 and translation residual 2.7e-15 on max |Φ| 5.09 (`tests/analytic_quartic.rs`); Python/ASE parity and the block quadruples bit-identical in the dense array; the CLI on H2 (14.4 s, asymmetry 1.3e-15, sum rule 4.4e-15).

### Fixed

- **`bands` / `dos` (Python, ASE) took NaCl 4x4x4 past 9 GiB**: the state was generated with the geometry-derivative buffers (3N matrices per family on the 128-atom supercell) that the report never reads. Now off: `bands` and `dos` 4x4x4 peak at 0.35 GiB (31 s). The two states are the same functional but not bit-identical (building the buffers reorders setup arithmetic at round-off, which moves the SCF's stopping iteration: 4.9e-8 Eh on the Fermi level at the default tolerances; the first form of the gate asserted bit identity and failed); the gate is agreement at tight SCF tolerances (`the_bands_do_not_depend_on_the_derivative_buffers`, NaCl 2x2x2, bounds registered before the run: at tight SCF tolerances |ΔE_F| 3.8e-11, SCF bands 8.0e-11, interpolated path 2.8e-10 Eh, DOS 2.1e-9 of its maximum; at the default tolerances 4.9e-8, 5.6e-7, 5.6e-7, 5.1e-6).
- **Band interpolation between grid points was wrong on compact cells** (present since the band feature). The Fourier sum placed every torus block at its raw offset `0 ≤ n_i < N_i`, which is exact on the folding grid but not between its points, where a neighbour one cell to the left was summed as if `N − 1` cells to the right: on NaCl 4x4x4 `S(k)` along the documented path had eigenvalues down to −2.6 and `bands` failed. The blocks are now placed at the minimum image per atom pair, split over ties (Wannier interpolation's rule, `periodic::MinimumImageBlocks`). Gate (NaCl 4x4x4): the 64 grid points reproduce the SCF bands to 7.4e-14 Eh, `F(k)` and `S(k)` Hermitian to 5.3e-15 along the path, smallest eig S(k) +1.14e-3 (raw offsets −2.61). The existing band gates used a sparse water crystal whose off-cell blocks vanish. The CLI golden `bands_dos` (H2 in a 7 Å box, 2x2x2) was regenerated after the pre-registered check: the grid points (k = 0, 0.5) unchanged (0 relative), the DOS unchanged (1.8e-12 of its maximum), the off-grid point k = 0.26 moved by 3.8 %.
- **The periodic derived properties ignored the k grid** (ASE dropped `kpts` silently; the native functions had no k-point argument). The root fix rests on the folding identity — the primitive cell on the `N1×N2×N3` grid is that Born–von-Kármán supercell at Γ:
  - native `kpoints=` on `equation_of_state`, `elastic_constants`, `elastic_moduli`, `third_/fourth_order_elastic_constants`, `christoffel_velocities`, `optimize_periodic`, `periodic_dc`, `dc_stress` and `stability` (on a cell): the supercell runs at Γ (not through the k-split diagonalization, so every strained, relaxed or displaced geometry these visit is exact) and the extensive results are folded back per primitive cell (EOS volumes, energies, V0, E0; DC energies and volume; the relaxation's home-cell positions, cell/grid and energy, with `image_spread` measuring that the images stayed translates); the dict carries `kpoints` and `cells`;
  - ASE: those helpers take the calculator's `kpts`; the helpers whose `replication` torus is their electronic k grid (the q = 0 response family, Berry phase, transport, effective mass, …) take `kpts` as their default after an explicit `replication` and a non-Γ calculator setting, and name a superseded `kpts`; the phonon-type helpers (whose own supercell also fixes the q grid; the spin spiral) refuse a non-trivial `kpts` by name; EXAFS names it as unused;
  - CLI: `--kpoints` next to a property that builds its own torus (`--phonons`, `--dielectric-tensor`, `--born-charges`, … 23 flags) replicated the replica and ran it through a k-split engine built for the original cell's torus — refused by name now, before any SCF.
  Gates: the CLI's k-split route equals the Γ supercell on compact LiH [2,1,1] — energy 3.6e-15 Eh, finite-difference C_IJ 1.9e-14 and analytic C_IJ 6.2e-17 on 7.7e-3 (`tests/kpoints_derived.rs`); ASE `kpts=(2,2,2)` EOS on the 2-atom NaCl cell equals the explicit 16-atom supercell per cell, the relaxation folds back (image spread < 1e-6 bohr), the replication precedence and the refusals (`python/tests/test_ase_kpts_scope.py`); the CLI refusal before any SCF (`tests/cli_commands.rs`).
- **docs/usage.md examples that did not run** (the page had never been executed to the end):
  - the spin conceptual-DFT example: OH is gapped (829 kT at 300 K), so the default grand-canonical route is refused; the example now takes the finite-difference route and the text says when grand-canonical applies. The v0.4.0 "fixed in 88f51e0" was wrong: that change was not executed before it shipped.
  - the elasticity / EOS / relaxation examples ran on the 2-atom NaCl cell at Γ, where E(a) has no minimum between 4.9 and 6.6 Å (measured); they now use the 2x2x2 supercell (its Γ is the 2x2x2 k grid) and an EOS scan that brackets the model's minimum (a ≈ 5.43 Å).
  - the anharmonicity table said the cubic sub-tensor was Python/ASE only (`--cubic-block` exists); it lists every 3rd/4th-order entry point on all three surfaces now.
  Gate: `python/tests/test_usage_examples.py` on the 0.4.1 wheel: the page's setup and the first nine blocks passed (the ASE block, the conceptual-DFT block, bands/DOS among them); the phonon, the elasticity/EOS/relaxation and the capability blocks had not finished when this version was packaged (the phonon block runs five 16-atom supercell Hessians), and the `# expensive` blocks did not run.
- **`--hyper-raman` printed only a summary** (max |dbeta/dR|, the asymmetry, the solve counts), never the tensor it computed. The report now prints the Kleinman-unique components of `dbeta_abc/dR` per atom and axis (each as assembled in the order `a <= b <= c`) and the translational sum rule `max |Sum_atoms dbeta/dR|`, on every surface (the same report lines reach Python and ASE `messages`); the flag has a help entry. Checked by a build and a CLI run on H2 (sum rule 2.7e-15); not re-run through the Python surface on this tree.
- **The tensor exports did not say what they omit**: entries at or below the threshold (1e-12 molecular, the symmetry zeros of a symmetric geometry) are left out of the text files; the molecular cubic and quartic and the periodic cubic and quartic exports now state how many of the ordered entries were written and that the rest read as 0.
- **`test_ase_wiring.py`** still expected the `FiniteDifference` provenance for the DFPT Born charges after the periodic AES F_R ledger item closed; it expects `Analytic` now (it was red in v0.4.0 and not run there).
- **docs/reference** lacked `get_periodic_raman`, `get_spinor_dynamic_polarizability`, `periodic_raman`, `spinor_dynamic_polarizability` (regenerated).
- **CHANGELOG 0.4.0, periodic Raman validation**: "ASR ≤ 1e-12" read 1.14e-12 (distorted NaCl) and "`|T_ab − T_ba|` ≤ 1.5e-12" read 1.53e-12 (Si) in the pre-run; corrected in place.

### Verification on this tree

clippy (`--all-targets` and `--features python --lib`, `-D warnings`); lib `periodic::band_report`, `response::mrsf`, `response::cubic_force`, the periodic quartic export; integration `kpoints_derived`, `analytic_quartic` (the full tensor), `pbc_bands_dos`, `cli_commands`, `cli_golden` (after the regeneration above), `bitparity_snapshots`, `thread_determinism`, `stability`, `alpb_solvation`, `cli_matrix` (0 broken); the release binary and the wheel `gxtb_rs_python-0.4.1`; pytest `test_ase_kpts_scope` (7; the EOS comparison at tight SCF: the ASE and native supercells differ in the last bits of the positions, and at the default tolerance the E(V) fit amplified the different stopping points to 6e-7 on B0), core (34), parity (22: mrsf / roks / quartic / cubic / registry / elastic / eos / dc / stability), `test_ase_wiring` (59). Not run on this tree: the last three ordinary usage blocks (see above) and the heavy (`# expensive`) ones, `python/test_gxtb_api.py`, `test_api_wiring.py`, the periodic cubic golden (ignored), the periodic Raman 17-row and MRSF 16-triplet / 15-closed-shell validations, nextest.

### Known issues

- The smeared ROKS (`kT > 0`) does not reach a 1e-10 orbital gradient on displaced twisted ethylene: the new diagnostic (`roks_smeared_stall_diagnosis`, ignored) shows 7 of 8 points at max|g| 1.6e-10 … 5.1e-10 after 300 alternations while the occupation change sits at 9.2e-11 … 1.0e-10, i.e. the floor is in the fixed-occupation SOSCF itself, not in the occupations; the `kT = 2e-2` lib gate fails for this reason. The integer ROKS is unaffected.
- CH2 + H2 MRSF size consistency: the g-xTB model's (the official program gives the same −8.707e-5 Eh).
- `spin_conceptual_dft` defaults to the grand-canonical route, refused on any ordinary gapped molecule; changing the default is left to the user.
- The periodic cubic golden (`cli_golden_cubic_fc`, ignored, ~24 min) predates the `# route:` header line and needs regenerating.
- `hyper_raman_report` judges the field-permutation asymmetry relative to max |dbeta/dR|; on a tensor that vanishes by symmetry (H2: 7.5e-15) that fires a false warning at round-off.
- Water's out-of-plane polarizability is 0.024 a.u. (in-plane 4.9 and 2.3): the finite-field difference reproduces the CPHF value to five digits and the small component follows the plane normal under rotation, so it is the g-xTB Hamiltonian's (the response is not at fault); its physical origin (the restricted virtual space of q-vSZP) and the magnetic unit convention behind the Cotton-Mouton constant are being checked next.

## [0.4.0] — (provisional zip, d0d181b)

### MRSF-g-xTB and RO-g-xTB: the ROKS reference with its analytic gradient and Hessian, MRSF-TDA with transition properties, the analytic MRSF gradient and Hessian (theory §31)

- **Why:** requested a mixed-reference spin-flip TDA on g-xTB (spin-adapted singlets and triplets from a ROKS triplet, the S0/S1 conical intersections a linear-response TD from a closed shell cannot describe), with its analytic gradient and Hessian, derived from first principles before the code (theory §31, 568da88). The non-TDA MRSF-TD is deferred to the next version. The ROKS ground state is exposed as RO-g-xTB: energy, gradient, Hessian, optimization, frequencies; ROKS response properties are out of scope.
- **The ROKS reference** (`integrals::restricted_open_shell_reference`, `integrals/roks.rs`):
  - One set of spatial orbitals with per-spin occupations; the energy is the production unrestricted functional `E[P^α, P^β]` (`h_core = h0 + H_aniso`; the Fock builder the UHF SCF runs, NN shifts, ALPB / CPCM-X, molecules and Γ-point cells), checked to reproduce the UHF energy at the UHF densities first.
  - The SCF: the UHF natural orbitals, Guest–Saunders + DIIS (error = the three stationarity blocks `F̃^β_CO`, `F̃^α_OV`, `(F̃^α+F̃^β)_CV`), then SOSCF on the exact orbital Hessian (the Steihaug–Toint helper factored out of `direct_minimization`, shared). `kT > 0` is the restricted Mermin functional (the Fermi filling of the diagonals of `F̃^σ`, alternated with SOSCF). k-point ROKS and divide and conquer are refused by name.
  - Gates: `n_O = 0` equals the RHF to the printed digits; the exact Hessian action against Richardson differences of `E(κ)` (O2, twisted ethylene, O2 in a Γ cell, `kT = 3e-3`: 2e-10 … 1.3e-9 relative); Guest–Saunders alone and SOSCF reach the same energy (0) and densities; `kT → 0` recovers the integer reference.
- **The ROKS gradient** (`integrals::restricted_open_shell_gradient`): production's gradient at the ROKS densities with `W = C·½(ε + εᵀ)·Cᵀ`, `ε = Σ_σ F̃^σ f^σ` (the Lagrange multipliers, symmetric at stationarity; never orbital energies, which depend on the canonicalization). Richardson on twisted ethylene: integer 8.2e-12, `kT = 2e-2` …, NN shifts 1.3e-13, ALPB water: the ~9e-9 of the first ALPB gate was the finite-difference reference crossing the SASA switch's C1 kink, not the gradient.
- **The spin-flip kernel** `K_SF` (`response::mrsf::kernel`): `covariant` (the non-collinear exchange plus the transverse spin polarization; exact Goldstone identity) by default, `exchange` selectable. The antisymmetric half is `K^NC[T_a] = −2·anti(K1[T_a])` — the plan's `−2K1[T_a]` failed its gate by 18 %: the production stage map is not transpose-covariant, the quadratic forms agree (theory §31.3, corrected).
- **MRSF-TDA/MRSF transition dipoles, MRSF-TDA** (`response::mrsf::tda::mrsf_states`): the singlet and triplet channels of the union space (`A⁺ ∓ U`), the published coupling (Eq. 11) by default and the union-space CI coupling (`√2` on the O–O rows) selectable; `⟨S²⟩`, the dominant configurations, `ω` without the antisymmetric exchange, transition dipoles and oscillator strengths S0→Sn. Gates: the toy brute-force CI at (C,O,V) = (2,2,2) and (3,2,4), both couplings, ≤ 1.3e-15; Davidson against dense 4.4e-16; C–C/O–O/V–V rotation invariance ≤ 1e-14; the Goldstone identity 1.8e-16.
- **The MRSF gradient** (`response::mrsf::gradient::mrsf_gradient`): the energy expansion, the Z-vector on the exact ROKS Hessian with `g_SF`, and the explicit kernel derivative expanded exactly in the stage tables of a first-order Jet frame (the metric and the kernel tuple of the Mulliken charges; polarization of a quadratic, not a difference quotient). A first route through the finite-field complex exchange was withdrawn: it is not the transverse ring of the non-collinear functional (1.7 % on the identity gate, 3.2e-6 on the gradient). Gates: against the Richardson difference of the state energy, twisted ethylene S0 / T and formaldehyde S0 / S1 on the covariant kernel and ethylene S0 on the exchange-only union-CI coupling, |delta| 2.2e-12 ... 6.4e-11 at ratio 4.000 (4.002 on the exchange-only S0); Z-vector residual <= 1.7e-12 in 14-15 iterations; the energy expansion and the translational sum rule at 1e-16; the stage-formula identity against `K_SF` 0 on both kernels.
- **The Hessians** (`response::mrsf::hessian::{restricted_open_shell_hessian, mrsf_hessian}`): the ROKS Hessian from the frozen-(P, W) Hessian plus the orbital legs; the MRSF Hessian in the 2n+1 form `D²Φ[T_a,T_b] + 2(A^{[a]}v)ᵀv^b` (the multiplier responses cancel exactly), the amplitude responses by the TD Hessian's projected MINRES; three internal routes (`ω^{[a]}` against the MRSF gradient, the ROKS Hessian two ways, the Jet frame against `K_SF`); refused within 1e-6 Eh of another root, warned below 1e-3. Gates: the ROKS Hessian (CH2 triplet) and the MRSF Hessian (CH2, S0) against Richardson differences of their analytic gradients, 1.9e-9 on a 0.56-0.59 scale (worst |ratio - 4| 0.34, the FD floor of a second derivative); asymmetry 4.5e-12, translational sum 4.8e-12 / 5.2e-12; the internal routes on the validation set: omega^[a] against the MRSF gradient <= 5.6e-12, the ROKS Hessian two ways <= 5.8e-9, the Jet frame against K_SF <= 1.4e-17, amplitude residual <= 1.6e-10.
- **The MECI search** (test tooling): the penalty MECI and the branching-plane fit of `ΔE² = a + b·r + rᵀCr`.
- **Surfaces:** CLI `--roks`, `--roks-hessian`, `--opt --roks`, `--mrsf N`, `--mrsf-state L`, `--mrsf-hessian L`, `--mrsf-kernel`, `--mrsf-coupling`; Python `roks(hessian=)`, `mrsf(gradient_state=, hessian_state=)`; ASE `get_roks`, `get_mrsf`, `GxTB(roks=True)` (energy and forces on the ROKS surface). Registry rows `roks`, `roks-hessian`, `mrsf`, `mrsf-state`, `mrsf-hessian`, parity on the CH2 triplet.
- **Validation on 16 triplets** (`tests/mrsf_validation.rs`, ignored; O2, S2, SO, NH, NF, PH, CH2, SiH2, twisted ethylene, formaldehyde, acetone, D3h trimethylenemethane, square cyclobutadiene, stretched H2, TiO, Li2): per molecule the ROKS convergence and `E_ROKS ≥ E_UHF`, the determinant `⟨S²⟩`, the RO-g-xTB Hessian identities and `dᵀHd` against Richardson, the ROKS gradient sum rules and directional Richardson, the MRSF Davidson / Goldstone / `ω_T ≤ 0` / `⟨Ŝ²⟩` / symmetry degeneracies, MRSF transition dipoles oscillator strengths, the MRSF gradient and the ROKS/MRSF Hessians Hessian of a well-separated state (internal routes, identities, Richardson), and covariance under rotation, translation and atom reversal. The first complete run had 6 failures; each was attributed and resolved:
  - **SiH2 (4 failures, a bug):** one displaced integer ROKS (`t = −2.5e-3`) stopped with "eight trust-region shrinks without an energy-lowering step" in SOSCF, so four Richardson references were NaN. Guest–Saunders alone converges the same point (2.5e-11 in 11 cycles, the energy continuous with its neighbours). Fix: when SOSCF finds no energy-lowering step the run returns to Guest–Saunders from where SOSCF stopped, to the final tolerance (same exact-gradient convergence test; the switch is in the history as `soscf-failed`). The displaced point now converges in 9 cycles.
  - **TiO (2 failures, the input UHF):** `E_ROKS < E_UHF` by 4.6e-2 Eh because the UHF it was compared with (and started from) is a saddle of its own class (unrestricted-internal −4.4e-2 Eh). The invariant refers to the UHF minimum: the harness now follows the UHF's internal instability first (inside the unrestricted class, `stability::stabilize`) and starts every calculation of the molecule from the stabilized densities (1 descent, −7.2045 → −7.2522 Eh).
  - **Size consistency, O2 + N2 (harness):** the second O2 triplet (+0.164) was matched to the nearest of only 6 dimer roots; with 12 roots it is found: energies additive to 1.9e-11 Eh, states to 6.1e-11.
  - **Size consistency, CH2 + H2 (the g-xTB model's, verified against the official program):** 100 bohr apart the ROKS energies are non-additive by -7.6e-5 Eh and the fragment states move by up to 2.7e-4 Eh. The UHF is non-additive by -8.707e-5 Eh, independent of the separation (25 to 200 bohr: the model's EEQ charges put +0.031 e on each H of the distant H2), and the official g-xTB v2.0.1 (xtb 6.7.1-gxtb, grimme-lab/g-xtb release) gives the same -8.707e-5 Eh at 100 and 200 bohr. So it is the model's global basis-charge equilibration, reproduced, not a defect of this code or of MRSF. The size test stays strict and keeps failing on this pair, with the UHF sum printed beside it.
  - **Stretched H2 (harness):** no occupied→virtual rotation in either spin, so the UHF stability step has nothing to follow and is skipped by name.
- **Known open issue, the smeared ROKS (`kT > 0`):** on displaced twisted ethylene at `kT = 2e-2` the alternation of the Fermi filling and SOSCF stalls at an orbital gradient of 1.2e-10 .. 1.2e-9 and does not meet a 1e-10 tolerance (the ROKS gradient `kT = 2e-2` lib gate fails for this reason). Two hypotheses were tested and refuted by measurement: the trust-region ratio at the energy resolution (accepting by the gradient made it worse), and the occupation lag (occupations exact to 1e-11 left the floor unchanged); both changes were withdrawn. The production surfaces use 1e-9, which most displaced points meet and one (1.19e-9) did not. The integer (`kT = 0`) ROKS is unaffected.

### the spinor dynamic polarizability: the dynamic polarizability of the spin–orbit spinor state, and the oracle of the magneto-optical response (theory §32)

- **Theory §32 (written before the code, reviewed twice)**: the complex spinor linear response at real `ω` (complex `X, Y` on the `2N` spinors, the field operator `h ⊗ 1₂`, the complex-linear extension `K^ℂ[M] = K[H₁] + iK[H₂]` of the exact kernel, the Hermitian `Λ`), and one exchange convention: the model functional `E_TD[P] = E[Π_s P]` reads only the AO-transpose symmetric part of every spin block — the crate's TD convention `A − B = Δ` as one functional, governing the reference as well as the kernel, because the magneto-optical response's Hellmann–Feynman `λ` presumes a reference whose static SOC response carries no anti-Hermitian exchange, which the covariant spin-orbit coupling in the spinor Fock functional does carry through (15.32). `Λ − ωΔ_m` is not positive definite on a magnetized reference: the spin-rotation Goldstone pair becomes the precession root at `ω_p = O(ζ²)`, one negative eigenvalue at every optical frequency — preconditioned MINRES, and two inertia certificates (block Davidson) in place of the lowest-root test.
- **`spin::noncollinear`**: `NoncollinearScfResult` carries the spinor MO coefficients (`SpinorOrbitals`, spin-major rows, column `j` belonging to `orbital_energies[j]` on both eigen routes, the FixedSz merge by the same stable sort) and the minimized functional; `SpinorFunctional::{Covariant, SymmetricPart}` and `run_noncollinear_scf_with_functional` (on an exactly collinear density both functionals take the same code path, bit-identical); `ComplexBlock::transpose_symmetric_part`, `SpinBlockDensity/SpinBlockOperator::symmetric_part` (`Π_s`).
- **`response::spinor_polarizability`** (new): `spin_orbit_spinor_reference` (the SOC spinor SCF on the chosen functional), `spinor_dynamic_polarizability` (refuses a reference converged on the covariant functional unless AO-symmetric, a local-moment reference without net spin, `max|ω| + w ≥ min Δ`, a failed certificate), `spin_orbit_dynamic_polarizability` (the surface product); the kernel `K_TD` by exact algebra (the non-exchange charge families through the production analytic kernel at the reference charges, the covariant exchange by its polarization identity plus its affine charge slot, the linear spin term); MINRES (Paige–Saunders) and a block Davidson.
- **Gates** (water cation, magnetization along the C₂ axis; `response::spinor_polarizability::tests`; figures of the run on the merged tree 922350e, re-run on the branch tip with the release checks):
  - the kernel: on a collinear reference it is the UCPHF kernel (2.2e-16); at a general point it is the derivative of the TD Fock (Richardson 4.2e-12 on 0.90); the exchange is homogeneous in the density (0.0) and affine in the charges (second difference 1.1e-16);
  - the orbitals: the symmetric-part functional is bit-identical on the collinear manifold; the stored spinors reproduce the density and the Fock spectrum (6.7e-16 / 1.6e-15);
  - `ζ = 0` reproduces the collinear UHF `α(ω)` (1.29e-12 on 3.48), with the Goldstone pair at 1.3e-12;
  - the identities: `Re α^A = 0` (6.7e-15), `α(−ω) = α(ω)*` (8.9e-16), `α^A` odd in `ω` (3.9e-17); exactly one negative eigenvalue of 70 in the dense operator; MINRES against the dense solve 1.9e-14;
  - the precession root `ω_p ∝ ζ²` (ratio 4.0038; `ω_p` 2.065e-3 → 5.157e-4); `α^A/ω` linear at small `ω` below the precession pole (ζ_O = 2e-3, ratio 4.1010), and `ω = 0.01` refused by name (precession) at ζ_O = 2e-2 where it lies above the pole;
  - a covariant-functional reference misses the magneto-optical response by 24.5 %, which is why the model functional governs the reference too.
- **The magneto-optical response is ORACLE-GATED**: the central `ζ`-difference of `Im α^A`, Richardson-extrapolated, is −2.6648050571e-3 against the magneto-optical response's −2.6648045369e-3 (worst component 5.2e-10 on 2.665e-3, ratio 4.4262). The "not oracle-gated" text of the magneto-optical response (§33.7) is updated on every surface.
- **15-molecule validation** (ω = 0.02 Eh; 10 doublets H2O+, NH2, CH3, HO2, H2S+, PH2, AsH2, H2Se+, GeH3, SnH3 and 5 triplets CH2, NH, O2, S2, AsH): 15/15 pass. `Re α^A` ≤ 1.4e-13, `|α(−ω) − α(ω)*|` ≤ 1.4e-14, `α^A` odd ≤ 5.2e-15, `ζ = 0` vs UHF ≤ 6.1e-10, one negative guard eigenvalue each. Attribution: the one-sided `Im α^A`/the magneto-optical response spans 0.9825 (CH3) … 1.0169 (SnH3), the O(ζ) nonlinearity of the model in the spin–orbit strength; the central ζ-difference removes it to 0.99790 … 1.00020 (worst SnH3 0.997895, then AsH 1.000199, H2Se+ 1.000187: O(ζ²) on the heavy centres).

### periodic Raman: the periodic Raman tensor `∂α^cell/∂u` on the Bloch `k` stack, closed and collinear open shell (theory §30)

- **The route (theory §30, derived first)**: the displacement `u_κγ` (every image of sublattice `κ` moved) is the Hellmann–Feynman index of the Nunes–Vanderbilt functional, so the tensor reuses the `k` stack's three field legs (the periodic electric-field response) and six second-order pair solves (periodic β): **9 response solves for any atom count**, every displacement entering through frozen contractions — the displacement derivative of the ket-cell position operator (the Born-charge object), the `q = 0` fold of the production `F_R` columns, the frozen-kernel Jet `Tr(P^a F^{(u)}_P[P^b])` along the displacement pattern, the periodic AES map derivative at the field's dipole potentials, and the full second-order density and energy-weighted density with the Hermitian multiplier (30.9).
- **`dfpt::field_raman`** (closed shell) and **`dfpt::field_raman_unrestricted`** (collinear open shell: per-spin `k` stack, coupled UCPHF kernels); `periodic_raman_tensor` routes on the reference, `periodic_raman_report` adds the `Γ` modes (`vibrational::periodic_raman_modes`: activities and depolarization ratios from the tensor projected on the periodic Hessian's modes, an imaginary `Γ` mode named by a warning rather than refused). The Cartesian tensor is `Analytic`; the mode activities carry the periodic Hessian's `FiniteDifference` provenance (the periodic finite-difference rows). `response::raman` routes a cell to the periodic engine (Γ torus) instead of refusing.
- **What the tensor is on a finite grid** (theory §30.6): the trapezoidal discretization of the dense-`k` identity, differing from the displacement derivative of the grid `α^cell` by the grid residue Δ (30.13), a sum of total `k` derivatives that vanishes in the dense limit. The tensor carries its grid diagnostics (the metric companion (30.6*), the field legs' interchange residue (23.15)); a warning above 1e-2 of `max |∂α/∂u|` says the replication is not converged.
- **A non-finite piece is refused by name** (`require_finite_pieces`: the orbital term, the frozen second-order traces, the AES channel or the kernel geometry, with the coordinate) — never a non-finite tensor.
- **The two validation refusals, root-caused and fixed**:
  - **CsCl (non-finite)**: the kernel geometry's `dispersion.d4_scf` channel. The D4 pairwise reference weights of chlorine against a chlorine partner (CN 7.343 against references `[0, 0.998]`, width 6, dominant exponent 241.6) had `N = 1.19e-105` — inside the old `sqrt(MIN_POSITIVE)` guard, yet `2/N³ = ∞` in the order-2 Jet reciprocal. Fixed at the root by the dominant-exponent (log-sum-exp) shift, `N ≥ 1` by construction (d39fdb6, gated at the chlorine and at a generic point; the bitparity cobaltocene fixture re-pinned with the measured attribution).
  - **MgO (not a minimum)**: an electronic internal instability of the Γ-only 2-atom torus (`InternalReal` −0.3526 Eh, triply degenerate; `ExternalSpin` +0.069, `ExternalComplex` +0.164; the `[2,2,2]` reference is stable at +0.214 in every channel). Followed inside RHF (`stabilize` + `options_for_stabilized_reference`, never a class change): 2 descents, energy drop 8.542e-2 Eh, lowest eigenvalues → [+0.0131, +0.0881, +0.1570]. The stabilized basin breaks the lattice symmetry (α^cell anisotropy 0.979) and its `Γ` modes carry 3 imaginary modes (lowest −1503.6 cm⁻¹), which the report names and the tensor proceeds past (a negative wave-function curvature is followed by the stability analysis). The physical row is `[2,2,2]`.
- **Gates** (measured before the branch-tip run; the whole suite is re-run there): the [R12] discretization identity (30.13) on distorted NaCl `[2,2,2]` — the Richardson grid derivative of `α^cell` equals (30.10) − Δ to 1.97e-8 on 12.28 (1.6e-9 relative; ratios 3.97–4.00; Δ is 36–53 % of the tensor there, so the identity is tested where it matters; FD step cap 6e-3 bohr, where the h⁴ term stays below the h² term — at 1.54e-2 the ratio read 5.26); the AES term at the ground density is the Born-charge AES term (9.7e-16); the multi-potential AES switch is bit-identical (12168 entries); the acoustic sum rule 9e-14 on NaCl `[2,2,2]`.
- **15-system validation** (`dfpt::field_raman::validation`, `#[ignore]`; the pre-run on the tree before the D4 fix, 5862 s): NaCl, LiF, KBr Γ tori `|T|` 1e-11 / 2e-14 / 8e-14 (zero by inversion), CaF2 19.1 (the Ca site 7e-14), Si 328 (closed-shell limit 2.7e-9), ZnS 1077, distorted NaCl 2724, the LiH chain 62.8, H2O / NH2 / CH3 / O2 / H2O+ in 12-bohr boxes 3.9–19.8; ASR ≤ 1.2e-12 (1.14e-12 on distorted NaCl; this entry read "≤ 1e-12" until 0.4.1), `|T_ab − T_ba|` ≤ 1.6e-12 (1.53e-12 on Si; read "≤ 1.5e-12"), covariance under every symmetry of the 48 signed permutations about the sites and pair midpoints ≤ 2.4e-11; the two refusals are the CsCl and MgO items above. The Im check is 1e-10 relative with the table's `max(scale, 1)` floor for a tensor that vanishes by symmetry (MgO `[2,2,2]`), and a NON-vanishing tensor at complex `k` (distorted NaCl `[2,2,2]`) carries it under the plain relative bar. The branch-tip run (17 rows) is reported with the release checks.
- **design §12 (the heavy-gate backlog) entry 8**: the `[3,3,3]` refinement arm of the discretization gate is registered, not run — the `[2,2,2]` tensor measured 934 s (AES 415 s over 144 calls, the frozen-kernel Jet 352 s over 9 calls, pairs 81 s, columns 53 s, legs 32 s), extrapolating to ≈2.5–3 h per tensor and ≈4 h for the gate. The AES term now goes through main's multi-potential entry (ad73db0; one moment-block build for the three dipole potentials, `to_bits`-gated in `the_multi_potential_aes_derivative_is_the_single_potential_route_bit_for_bit`).

### Stability follow on the stabilized reference, internal channels only

- **Why:** `--stab-follow` ran the descent and then discarded the stabilized state (`let (report, _) = stabilize(..)`): every other requested property came from the PRE-descent reference, printed beside a "stabilized" verdict. And the descent followed the RHF → UHF triplet channel by switching the run to a forced UHF, a change of the reference class the user never asked for. Decision: this is the stability of the CP equations of the class that was requested, so the class is never switched.
- **The descent runs first:** its densities become the SCF warm start (`stability::options_for_stabilized_reference`), so every property of the run, the optimizer included, is computed on the stabilized reference; the re-converged energy is checked against the stabilized one (1e-6 Eh) and the final report reuses the descent's own analysis when the geometry did not move.
- **Internal channels only:** `stabilize` follows `internal-real` on RHF and `unrestricted-internal` on UHF. An external instability (`external-spin` RHF → UHF, `external-complex`, the GHF channel) is analysed and reported with a `NOT followed` warning that names the explicit way out: `--unrestricted` / `unrestricted=True`, whose internal channel carries the same instability. `force_unrestricted` is never set by the follow, and a stabilized state whose reference class differs from the requested one is refused.
- **`--stab-max-descents N`** caps the descents (default 3, each followed by one analysis); reaching the cap with an internal channel still unstable is a warning; the cap without `--stab-follow` is refused before any SCF.
- **Python / ASE:** `single_point(..., stabilize=True)` returns the stabilized reference's energy, gradient, charges and dipole with `stability_descents`, `stabilized`, `stability_warnings`; `GxTB(stabilize=True)` carries it on the single point, and the derived getters refuse it by name (they build their own reference).
- **Gates:** the lib stabilize tests (stretched H₂: the RHF triplet instability reported and not followed, the class unchanged; the forced-UHF H₂ followed inside its class to a stable broken-symmetry basin); `tests/cli_commands.rs` and `python/tests/test_stabilize.py` on both cases; the CLI matrix row for `--stab-max-descents`.

### Surfaces and documentation: the `roks` / `mrsf` commands, the MRSF / RO-g-xTB guide, usage recipes, a generated API reference (4912d76, a0c8e19)

- `gxtb-rs roks` (implies `--roks`; `--roks-hessian`, `--opt`) and `gxtb-rs mrsf` (requires `--mrsf N`; `--mrsf-state`, `--mrsf-hessian`, `--mrsf-kernel`, `--mrsf-coupling`): both methods were reachable only through the flat flag list (`excited` requires `--td`).
- `docs/mrsf.md`: which method, the input (the triplet for MRSF), the three surfaces and Rust, reading the output, the scope, what to trust (measured gates; model caveats: the CH₂ singlet–triplet gap from g-xTB's spin term, `E_ROKS < E_UHF` as the sign of an unstable UHF).
- `docs/usage.md`: a working call for every entry point no guide walked through, per surface, with the key to read first; `python/tests/test_usage_examples.py` runs every block as written.
- `scripts/gen_reference_docs.py` → `docs/reference/python.md` (every `gxtb_native` function), `docs/reference/ase.md` (every `GxTB` method), `docs/reference/cli.md` (the captured `--help` / `--help-all`); `--check` fails on a stale page.

### The perf survey phase 2 and the molecular derivative perf phase 2 merged, and the quartic timing line once

- **Perf survey phase 2** (bit-identical by construction, each change gated with `to_bits`): `H_core`, `S` and the exchange / ACP kernels moved, not cloned, through the SCF; the SCC potential moved into the cycle result; the converged cycle dropped before the buffered final pass; the DIIS / ADIIS / CDIIS operators stored as their packed upper triangle, every dot product and mix expanded in the original full-index order; each `nao²` stage of the generalized eigensolve released once the next is formed, the ACP projector expansion chunked under a memory budget; the unified exchange passes reordered and scaled in place, `Sᵀ` borrowed when `S` is symmetric (VmHWM 350.0 → 342.6 MiB at 128 atoms, 1224.3 → 1197.9 MiB at 250); the primitive-cell Fock block-sparse design for the 1024-atom target (now in the development record).
- **Molecular derivative perf phase 2** (merge 506eb71): the frozen `λ + ri` stencil columns and the open-shell UCPHF columns in parallel, the CPHF / UCPHF exchange sector's state-constant terms computed once per state. Gated by IEEE bits against a main 0bd9239 binary (analytic Hessians of water, formaldehyde, caffeine, NH₂, allyl, benzene cation; cubic and quartic water / NH₂; the ethane excited-state Hessian; kernel / g / h / UCPHF application hashes). Caffeine frozen `λ + ri` 40.7–60.0 s → 3.65 s. Correction: the merge message stated the 23864d4 prepared-kernel `to_bits` unit gates as gated at merge time; they were run afterwards by the same contributor and both pass.
- **The quartic stage timing reaches every surface once** (merge 3f3bd06, from the quartic-timing session): the analytic quartic engine sent its `MEASURED` stage-cost line to the warning sink and into `warnings`, so Python raised it twice and `--quartic-cartesian` printed it twice; the sink alone carries it now. Gates: the new `test_the_quartic_stage_timing_surfaces_exactly_once`, `cli_golden` 21 passed (the pinned line unchanged).
- **clippy 1.97**: the effective-mass multiplet arrays `to_vec` instead of `iter().cloned().collect()` (`iter_cloned_collect` under `--features python`), left by the earlier lint fix 3d1105e.

### open-shell dynamic response: the open-shell frequency-dependent `β(ω)` and `γ(ω)` — the signed legs per spin, the per-spin odd sector of a pair, derived first (theory §24.11)

- **Theory §24.11 (written before the code)**: the collinear quasi-energy Lagrangian couples the spins only through `E(P^α, P^β)`, so the open-shell static tables (the open-shell 2n+1 assembly `2n+1`, the open-shell frozen-kernel engine `2n+2`) are the quasi-energy derivatives with the substitution of §24.10 applied inside each spin block. Under the TD convention `A − B = Δ^α ⊕ Δ^β` is spin-DIAGONAL and `A + B` spin-COUPLED (the UCPHF operator): a time-even leg's odd half `D^σ = ω(Δ^σ)⁻¹Z^σ` is closed form per channel, a time-odd leg's partner half `ω(A+B)⁻¹D` is not — so `second_order::signed_first_order_unrestricted` takes the solved halves of both spins and a partner inverse on the spin pair (gated for both parities against a stacked Casida solve whose `A ± B` both couple the spins). The odd sector of an `(F(ω_a), F(ω_b))` pair is spin-diagonal and kernel-free, `Δ^σD^{(ab),σ} = (ω_a+ω_b)Z^{(ab),σ} + y^σ` (24.29); the channels meet only in the one coupled even solve (24.30) and in the kernel images of symmetric densities (the `−D^βD^β` of a `UuBlock` reaches `K_α`).
- **`response::dynamic_open_shell`** (new, crate-internal): the per-spin legs of each `|ω|` group (three coupled two-spin paired solves through `dynamic_polarizability::UnrestrictedPaired::solve`, completed by the static open-shell leg builder `field_first_order_legs_unrestricted`), the open-shell `2n+1` (`third_derivative` per spin with (24.19) per spin) and `2n+2` (the pairs keyed on the signed leg frequencies as the closed shell keys them, `second_order::second_order_pair_response_unrestricted_at_frequency` with the per-spin odd sector, the per-spin ket multiplier split into its even and odd halves, `UuBlock`s and variations with the coupled kernel, `fourth_derivative` per spin block with (24.24) per spin, `h` on the total densities in slot order as the quartic engine evaluates it). `dynamic_beta_from_state` and `dynamic_gamma_from_state` route an unrestricted state there after the shared argument checks and the resonance test (against the lowest UHF RPA root); the closed-shell bodies moved verbatim into `restricted_beta_tensor` / `restricted_gamma_tensor`. Solve counts are the closed shell's, each solve one coupled CG.
- **Refusals lifted / kept**: `dynamic_beta_from_state`'s open-shell dynamic response and `dynamic_gamma_from_state`'s open-shell second-order response refusals are gone; `dynamic_second_hyperpolarizability` asks the new `second_hyperpolarizability::analytic_second_hyperpolarizability_scope` (the static predicate's rows with the reference-class allow-list widened to the collinear unrestricted class, one shared implementation so the messages cannot drift), and both dynamic entries route on the converged state's `reference_class()` (restricted → the closed-shell assembly, unrestricted → the per-spin engine, a class added later refused by its label). Kept: `static_second_hyperpolarizability` and `second_order_field_responses` refuse an open shell at open-shell second-order response (their `FieldSecondOrder` route is restricted), a time-odd dynamic leg in a pair is refused at open-shell Raman optical activity on both references, periodic / field / NN / solvation / damping as before.
- **One open-shell paired solve**: `dynamic_polarizability::UnrestrictedPaired` is the single construction of the coupled `[(A+B) − ω²Δ⁻¹]Z = −V` solve; the open-shell `α(ω)`, the magneto-optical response legs (`unrestricted_dynamic_legs`) and the new `β(ω)`/`γ(ω)` legs all call it (operation for operation what the three transcriptions did).
- **Gates (all measured; before: every open-shell row a typed refusal)**: the per-spin signed leg against the dense two-spin Casida solve 1.1e-16 (both parities; the spin-by-spin completion misses by 4.0e-3 / 4.5e-4); on both channels of the NH₂ doublet the ket multiplier's reversal 2.2e-16 and static reduction bit for bit, the pairing term exact against the literal ket/bra form, a real coupled pair's `Z`/`P` even and `D` odd bit for bit. **Static limit** (NH₂): `β(0;0,0)` 0/27 components differ in any bit from the open-shell static `β`; `γ(0;0,0,0)` 0/8 from `−Φ(F,F,F,F)` of the quartic engine. **Closed-shell limit** (`force_unrestricted` water, SCF/CG 1e-12): `β` 1.22e-12 at static/SHG/EOPE/or, `γ` 1.46e-11 at static/THG/dc-Kerr/Kerr (floor `α(ω)` 6.5e-13), the two channels' parts identical. **dc-Kerr oracle** at the static floor at `0.1 / 0.2 / 0.4 ω₁`: NH₂ doublet 2.745e-6 (0.86–0.99 ×), CH₂ triplet 2.287e-6 (0.93–1.00 ×), O₂ triplet 4.165e-7 (0.86–0.99 ×), self-convergence 3.994–4.004. **Electro-optic oracle**: NH₂ 5.513e-7 (0.82–0.99 ×), CH₂ 6.749e-8 (1.00–1.07 ×). **Permutations** (NH₂ doublet and CH₂ triplet): the Kerr output-leg residual ≤ 1.9e-12 at every `ω` of the ladder — the UCPHF solves' floor, which follows the solver (1.2e-12 → 1.3e-15 on NH₂ and 1.9e-12 → 3.1e-15 on CH₂ with the CG tolerance at 1e-13); gate 9 across processes ≤ 1.8e-12 (`γ`), ≤ 3.3e-16 (`β`). **Non-vacuity**: the CH₂ triplet vs the restricted singlet on the same geometry 0.99 (`γ`) / 1.09 (`β`) relative; every per-channel even and odd contribution resolvable (Kerr `γ`: 49 / 413 even, 0.093 / 1.46 odd on 459); the cross-spin kernel image 0.82 of the full one.
- **Surfaces** (`--gamma` / `--beta-process` on an open shell, the `second_hyperpolarizability` / `hyperpolarizability` docstrings, `get_*`) in a separate surface commit.

### The periodic PES without hard-cutoff jumps — a C⁴ switch on the AES short-range sum, and the moment, band and ACP image caps at the basis's overlap-screen radius

- **Why:** an earlier change gates found that the periodic sums were truncated, not switched, so the PES jumped whenever an image pair crossed a cutoff. A central difference across a crossing read `jump/h`: a self-convergence ratio of 0.478 on NaCl and 65 on the LiH chain. That forced crossing-free FD windows on every periodic gate.
  - The AES short-range `1/r⁴`, `1/r⁵` channels stopped at 40 bohr (jumps ~1e-8).
  - The AES moment images stopped at a fixed 25 bohr, the band S/H0 images at 40 bohr and the ACP projector–AO images at 30 bohr. For diffuse q-vSZP shells all three sit inside the overlap-screen radius (Na 3s/3p exponent 0.026: primitive bound ~5e-10 at 40 bohr; H–H 4e-10 at 25 bohr). Jumps were up to ~1e-7 in the AES `F_R`.
  - User decisions: the switch is C⁴, not C², because Jets reach order 4; the band and the ACP follow the same rule; the ACP comes with an equivalence check against the old code.
- **The switch** (`formula::multipole::aes_sr_switch`, theory `src/periodic/THEORY.md` §8):
  - Every image pair's short-range difference `D = damped − bare` is multiplied by `s(r) = 1 − S((r − 34)/6)` with the nonic smoothstep `S(x) = x⁵(126 − 420x + 540x² − 315x³ + 70x⁴)`. `s ≡ 1` below 34 bohr (bit for bit the unswitched pair) and `s = 0` at 40, with its first four derivatives zero at both joints.
  - Channels 0–1 of `D` are erfc-dead there, so the switch acts on channels 2–3.
  - It is carried by the value/Jet body (energy and every potential), the fixed-moment force and virial (the new `D·s′(r)·r̂` term), the `S_µ` adjoint and the legacy reference body.
- **The caps** (`integrals::periodic_band::overlap_screen_radius`, `aes_moment_image_cutoff(shells)`, `periodic_band_cutoff(shells)`, `periodic_acp_cutoff(projectors, shells)`):
  - The radius is `sqrt(−ln 1e-16/μ_min) + 1 bohr`, with `μ_min` the smallest pair exponent `ab/(a+b)` (basis–basis for S/H0 and the AES moments, projector–basis for the ACP). Beyond it every pair's overlap bound is below the 1e-16 screen, so a crossing moves a value by at most that.
  - The band keeps 40 bohr as a floor (its same-atom self-images are unscreened) and the ACP keeps 30. Compact cells therefore keep their old image sets bit for bit.
  - Every value, force, stress, Hessian, Jet, NN-adjoint and strain fold now calls the one owner with the SCF's shells. Two private copies were found and removed: `response::strain_frozen` held its own 25-bohr moment cutoff, and `jet::builder` its own 30-bohr ACP cutoff.
  - Typical caps: water 33.6 (moments) / 40 (band) / 30 (ACP); NaCl 53.8 / 53.8 / 40.5; ferrocene ~64 / ~64 / 49.6.
- **Gates:**
  - `the_short_range_switch_is_c4_and_its_slope_is_the_jet_derivative`: `|d^k s| ≤ 1.9e-6` for k = 1…4 at 1e-6 bohr from each joint (a C² switch would leave a third derivative of ~0.28 there); the hand-written `s′` equals the Jet derivative to 1e-13 on 599 points; `s` is monotone.
  - `the_periodic_aes_energy_is_continuous_across_the_short_range_cutoff`: an image pair moved across 40 bohr gives a first-difference mismatch of 7.3e-16 at ε = 1e-6, where a hard cut would drop 5.1e-10. The switch moves the toy energy by 1.0e-8, less than the 1.2e-7 the 40-bohr truncation already carried.
  - G3 is back to fixed steps (1e-2, 5e-3, 2.5e-3) across the old crossings, the configuration that read 0.478 before: 12 of 12 coordinates (NaCl 6, water crystal 3, NH2 cell 3) now difference across an old 25/40-bohr crossing (margins 7.9e-4 to 3.0e-3 bohr), every FD ratio 4.000, |analytic - Richardson| 9.3e-14 to 2.0e-12 (relative 5.1e-12 to 1.3e-10); the periodic frozen-kernel Jet (b) on the water crystal closes to 3.7e-16 (the retired the periodic AES F_R row truncation was 2.1e-8).
  - The AES legacy bit gate and the SR stress / fixed-moment gradient / `S_µ` FD gates now include the switch; the Jet fixed-set references run at the production cutoff.
- **Equivalence with the old code** (`equiv_probe.py` (a local working file, not distributed): the pre-wave binary, and the new binary with each old cap restored by its env override; per-term energies and the gradient), 11 cells: water crystal, NaCl, LiH, KCl, H2 crystal, ammonia, phosphine, ammonia borane, diborane, Ni(CO)4, ferrocene.
  - The ACP cap is identical to the printed digits wherever the old 30 bohr already covered the radius (water, H2, NH3, PH3, NH3BH3, diborane: ~1e-15). Where it widens: NaCl -1.7e-9 Eh / gradient 6.9e-10, LiH 2e-12 / 8.8e-9, KCl +2.3e-8 / 6.7e-10, Ni(CO)4 -4.6e-10 / 4.8e-11, ferrocene 7.3e-9 / 1.5e-9 — the size of what the old cap truncated.
  - The switch itself moves the energy by at most 2.2e-7 Eh (diborane; ferrocene -5.4e-7), i.e. by what the hard 40-bohr cut already carried.
  - The moment cap is what mattered for LiH (5.9e-7 Eh in the energy, 1.8e-6 in the gradient), and LiH with the old caps did not converge where the new code does.
  - Cost: diffuse bases pay for the wider image sets (NaCl 3.8 -> 8.0 s, KCl 2.4 -> 7.4 s, ferrocene 18 -> 38 s); compact cells keep their old image sets and timings.
- `periodic::neighbors::hard_cutoff_crossing_margin` (test support) now lists only the EEQ-BC, basis-CN and erf-CN cutoffs, whose kernels are below 1e-100 there.
- **Baselines regenerated** (each diff read before it was accepted): `tests/bitparity/` `water_crystal_gamma.hex` and `water_kpoint_211.hex` (the switch and the wider caps move the water-crystal energy by +4.6e-8 Eh); `tests/cli_golden/` `bands_dos`, `elastic` and `piezo` (same cause: the band Fermi level moves by 4.5e-7 Eh, the elastic constants by ~1e-10, the piezoelectric tensor by at most 2.4e-6 e/bohr², which is 1.3 % of its smallest nonzero elements). `gamma` and `gamma_thg` follow the signed dynamic-response legs merge: the signed first-order response moves gamma(-3w; w, w, w) by ~0.5 % at w = 0.03 Eh.
- `tests/cli_matrix.rs`: the "analytic APT is closed-shell only" needle is now reached only by `--anharm-intensities --unrestricted` (Heavy tier); since an audit `--ir` / `--raman` / `--ir-spectrum` read the reference class and take the field-difference APT.

### An audit and the perf survey phase 1 merged into main — the refusals that named the multiplicity now name the reference class, five traced defects, and the molecular analytic Hessian's serial phases parallel

- **An audit** (merge dcedba1; every gate written on 9235134, failing there, passing here):
  - A `force_unrestricted` Γ cell reached the streamed gradient past a multiplicity check and failed inside the SCF's last pass ("dimension mismatch in spin moment overlap derivative blocks"). It is now refused by name before any SCF.
  - **`integrals::ReferenceClass { Restricted, Unrestricted { forced } }`**: `GeneratedScfOptions::reference_class_for` before the SCF, `GeneratedScfState::reference_class` after it (read from the spin densities, never the multiplicity). The closed-shell-only routes ALLOW-LIST the classes they serve (elastic analytic route, γ predicate, anharmonic CPCM-X clause, electrostriction, the cubic and quartic strain slots, IR's analytic APT, Raman), so a future class (`RestrictedOpenShell`, the ROKS reference) is refused automatically.
    - `--ir` / `--raman` with `--unrestricted` now take the field-difference APT instead of refusing.
    - `force_unrestricted` with an odd electron count is refused (it quietly ran restricted).
  - Smaller fixes:
    - An empty spin channel has an exactly zero density derivative (its NaN Fermi level had turned the Newton–Krylov Jacobian NaN, which `f64::max` hid from the gate).
    - SOSCF refuses the split-exchange variant by type instead of panicking.
    - The NotImplemented stage audit lists every construction site again.
    - The unknown-mixer Python message is one line.
  - **DC at kT = 0**: the Jacobian carries the moving boundary occupation (theory §29.11). On a real 3-subsystem partition it read 1.237e-3 relative before and 4.9e-11 after. The wave-122 DC gate had run in one subsystem.
- **Perf survey phase 1** (merge 7bac815; bit-identical by construction, each change gated with `to_bits`):
  - The closed-shell CPHF columns of the analytic Hessian run in parallel under a memory budget (caffeine: CPHF loop 114 → 12 s, wall 201 → 90 s).
  - The frozen functional's shell-pair loops run in parallel (frozen triple on a cell: wall 97.7 → 42.9 s).
  - The AES short-range pair kernel's geometry half is formed once per image pair (26.8 → 23.2 s).
  - CPCM-X: one `A_0` factorization per `charge.alpb` row (benzene: 38 → 3 LU), seed-independent cavity/σ-averaging bases, and one σ-averaging pass per coordinate (benzene `potential_geometry` 324 → 183 s summed).
  - The 1000-atom memory census and static model (`docs/perf/census-2026-09-24.json`).
- **Main-owned text after the audit**:
  - Theory §29.2/§29.6/§29.7 now say what the drivers measure: the raw AO commutator `FPS − SPF` (`rms(F − H)` on the auxiliary engine), which vanishes exactly where the orbital gradient does; the orthonormalized commutator is only what DIIS is fed.
  - Theory §29.11 gains the kT = 0 boundary-occupation term.
  - The wave-122 entry's wording is corrected in place.
  - `--static-state` needs no class test (the neutral pass is the restricted closed shell; `--unrestricted` is refused by its catch-all).
- **Gates of the integration** (the merged tree): `RUSTFLAGS=-Dwarnings cargo check --release --all-targets`, clippy and the `--features python` check clean; lib gates of the three branches 99/99 (signed dynamic-response legs second order / dynamic β, γ; direct_aux, direct_minimization, dc::, cpscf, features, error; the three CPCM-X `to_bits` gates; formula::multipole); the periodic AES F_R on the merged tree (G3 12/12, the periodic frozen-kernel Jet AES group 5.8e-17); `reference_class_guards` 8/8, `reference_class_vibrational` 2/2, `scf_direct_minimization` 8/8, `dynmat_q` 3/3, `pbc_forces_stress` 26/26, `bitparity_snapshots` 5/5, `thread_determinism` 4/4; Python parity subset 23/23. Two surface checks were red after the merges and are fixed in the next commit: the `gamma` / `gamma_thg` goldens predate signed dynamic-response legs's reworded model line and its removed `O(w²)` warning, and `cli_matrix` flagged the "analytic APT is closed-shell only" needle, which `--ir`/`--raman --unrestricted` no longer reach since an audit routes them to the field-difference APT

### Ledger the periodic AES F_R closed — the periodic AES `F_R` terms and the AES Born-charge term are analytic, and two hard cutoffs of the periodic sums found by the gates

- **The analytic periodic AES `F_R`** (`hessian::fock_geometry::aes_fock_geometry_terms_periodic`, new `integrals::aes_geometry_periodic`): `aes_mult = map_deriv(V_fock) + map(∂V_fock/∂R|_y + K_fock dy)` and `charge.aes` by the charge-channel product rule, with the map derivative summed over the periodic work items (left gauge home, right gauge at the image centre, every image of the moved atom displaced together, the q-vSZP coefficient channels included) and the potential derivative as ε¹ of the periodic AES Jet on a Cartesian seed. It replaces the last production FD row of `fock_geometry` (the cell-preserving central difference, FD-inventory item the periodic AES F_R), which stays reachable as the G3 reference and the `DIAG_PERIODIC_AES_FR_FD` A/B switch. **Gate G3** (`periodic_aes_fr_terms_are_the_limit_of_the_fd_row`, distorted NaCl Γ all 6 coordinates, triclinic water crystal, NH₂ doublet cell): analytic vs the Richardson limit of the retired row **1.1e-13 … 1.3e-12 (relative 9.3e-12 … 8.9e-11)**, self-convergence ratios **3.997 … 4.002** on all 12 coordinates; the analytic terms cost 0.2–0.7 s per coordinate against 6–13 s for the FD row. `periodic_fock_geometry_channel_sweep`: `+aes` from 1.6e-2 (the molecular form) to 6.4e-6 against the swept reference, the other sectors 6e-8 … 1e-7.
- **The AES term of the Born charges in closed form** (`dfpt::field::aes_field_frozen_derivative`, both spin routes): `F^{AES}_α = ∂/∂P[−Σ_A μ^{AES}_{A,α}(P)]` and the atomic dipoles are linear in `P`, so `−Tr(P ∂_u F^{AES}_α)/N_cells = (1/N_cells) Σ_c Σ_A ∂μ^{AES}_{A,α}/∂R_{(c·n_p+κ),β}|_P`, read from the state's frozen AES multipole derivatives. The per-coordinate pair of supercell SCFs is gone; `born_effective_charges_with_columns` and its unrestricted sibling lose their `calculator` argument (nothing else read it). **Gate G5**: the value identity `Tr(P F^{AES}_α) = −Σ_A μ_{A,α}` to 5e-17 / 4e-16 / 2e-16, and the closed form against the Richardson limit of the retired FD row 7.5e-12 (water cell), 3.9e-13 (LiH chain [3,1,1], scale 0.16), 3.0e-12 (NH₂ doublet cell), 18 of 18 coordinates.
- **Provenance**: `response::cubic_force::periodic_aes_fd_rows` answers `None` in production and names the retired rows only under the A/B switch, one wording (`periodic_aes_warning`) for every consumer; `DisplacementColumns`, `SpinDisplacementColumns`, `dynmat_q` and `geometry_density` read it. The periodic Hessian keeps `FiniteDifference` and now names its frozen FdRows (the periodic finite-difference rows: AES multipole, ACP projector, H0 anisotropy) — `relaxed_total::inherit_finite_difference_rows`; before this change a cell with the AES sector off reported `Analytic` over them, and closing the periodic AES F_R alone would have relabelled every periodic Hessian. Cartesian tensors on `F_R` and Jet pieces (periodic cubic, quartic, `Z*`) become `Analytic`; mode-projected quantities keep the periodic finite-difference rows label.
- **Found by the gates, not fixed here (the next change): the periodic sums are truncated, not switched.** The first G3 run read a self-convergence ratio of **0.478** on NaCl (the `1/h` signature of a jump), the first G5 run **65** on the LiH chain. Not the SCF: the frozen-P Fock of a displaced state was bit-identical between SCFs converged to 1e-7 and 1e-12. (a) The AES short-range image sum keeps its `1/r⁴` / `1/r⁵` channels undamped up to its 40-bohr cutoff — jumps ~1e-8; NaCl has 8 image pairs per atom within 1e-2 bohr of it. (b) The AES moment-image set stops at 25 bohr, where the overlap screen `exp(−μ_min r²) < 1e-16` does not discard diffuse shells (a Li–H pair at 25.004 bohr) — jumps ~1e-7. The retired the periodic AES F_R row was noisy at `jump/h` for the same reason. Every FD gate of a periodic derivative now takes its steps inside the crossing-free window of `periodic::neighbors::hard_cutoff_crossing_margin` (test support). Decision: an adaptive moment-image cap and a C² switch on the 1/r⁴, 1/r⁵ channels, next.
- **Fixed on the way: the periodic AES derivative work items were not the value's image set.** `integrals::aes_moment_derivative_work_items` (shared by the periodic gradient, the stress leg and now the analytic `F_R`) never screened the home pair, while the value cache screens every image with the 25-bohr separation cap and the overlap screen and falls back to the nearest image. In a supercell longer than the cap a home pair beyond it was differentiated though the value did not contain it, and its translation-equivalent image pair was screened out — invisible in small cells (G3's fixtures), exposed by the q-phased kernel's q-symmetry check on the LiH chain `[4,1,1]` (`tests/dynmat_q.rs` at `q = 1/4`: relative defect 8.7e-8 against the 1e-8 the physical sector keeps at ~1e-14). The items now take the cache's selection image for image; molecules are unchanged (home image only, unscreened).
- **The Born charges' acoustic sum rule drops to the closed-form floor**: `4.853e-11 e` at `N = 4` and `6` on the LiH chain (it was `1.4e-6` / `5.6e-7`, the periodic AES F_R row's error entering the solved response); the gate is tightened from `2e-6` to `1e-9 e`. The `d/dk` Z* against the Berry limit is unchanged (`Δ = 4.595e-5 e`).
- Also: `features::rust_entries_resolve` lists `broken_symmetry_exchange` (the wave-121 registry row it was missing — `rust_entry_references_match_the_registry` was red at 9235134); `excited_hessian`'s out-of-scope test no longer expects the UHF higher-root refusal an earlier change lifted (a root beyond the spectrum is an input error).
- **Gates of the wave**: `RUSTFLAGS=-Dwarnings cargo check --release --all-targets`, clippy `-D warnings` and the `--features python` check clean; G3 12/12 coordinates in crossing-free windows (382 s); G4 `periodic_frozen_first_order_slot_is_the_periodic_fock_geometry_column` water crystal AES group 5.8e-17, total gap 3.2e-16 on an `F_R` scale of 0.24 (the retired row's truncation was 3.4e-6); G5 3/3; `born_charges_of_rocksalt_nacl` (ignored crystal gate) passes; `tests/dynmat_q.rs` 3/3 (q = 1/4 worst 2.5e-13 against 5.2e-2 — it read 8.7e-8 before the work-item fix), `tests/pbc_forces_stress.rs` 26/26, `tests/dfpt_report_surface.rs` 6/6, `open_shell_cell_with_aes_is_analytic` 1/1 (2396 s), the lib the periodic AES F_R / the periodic open shell set 25/25 + 5 ignored; `bitparity_snapshots` 5/5, `thread_determinism` 4/4. `cli_golden` read 18/21 at this commit: `gamma`, `gamma_thg` and `anharm` were already red on 9235134 (a static-gamma block resurrected by c4ad449, and an earlier change unpinned route and timing lines) — fixed in the next commit.

### signed dynamic-response legs: the signed first-order response in the frequency-dependent `β(ω)` and `γ(ω)` — the `O(ω²)` defect of theory §24.9 repaired, derived first (theory §24.10)

- **Theory §24.10 (written before the code)**: the TDHF quasi-energy Lagrangian differs from the static one by a term exactly quadratic in `U` and free of `λ`, so it enters only `L_xx`, which the bracket form of §6.1's pairing functional does not contain — the §4 and §6 term tables are the quasi-energy derivatives verbatim. What changes is what each object is: every `U^x` becomes the ket `X = Z + D` and every `U^{xᴴ}` the bra `Yᵀ = (Z − D)ᵀ` (`D = ωΔ⁻¹Z`, (24.14)), the multiplier the un-conjugated ket one. Under the TD kernel convention (`K` sees only the symmetric part) this settles §24.9's open question object by object: the first-order density, `𝔉^x`, `ε^x_o` and every kernel argument stay `Z` (why `α(ω)` is exact and a valid oracle); every bilinear rotation product (the `UuBlock`s, `Tr(𝐅^k P^{(lδ)}_UU)`, the constraint traces) gains `−DD` with the sign of the product of the two leg frequencies; the `Z D` cross terms are antisymmetric and survive in exactly one place, the antisymmetric half of the second-order multiplier against the antisymmetric half of the constraint cross (24.24).
- **The parity dependence, stated and implemented**: `U(±ω) = Z ± ωΔ⁻¹Z` is exact for TIME-EVEN (real symmetric) perturbations; for TIME-ODD ones (`V = iM`) the roles of `(A+B)` and `(A−B)` swap — `D` is solved and `Z = ω(A+B)⁻¹D` needs a static coupled solve, and `Y(ω) = −X(−ω)` instead of `+X(−ω)` (24.17). `response::second_order::SignedFirstOrder::from_solved` is keyed on `OperatorParity` and takes the partner inverse as an argument, for a later open-shell ROA stage's time-odd legs.
- **The `(F(ω_a), F(ω_b))` odd sector** (theory (24.20)–(24.23); `second_order_pair_response_at_frequency` now takes `Option<SignedPair>` and returns `SignedSecondOrder`): the half-difference of the ket and bra equations loses every kernel and gives `ΔD^{(ab)} = (ω_a+ω_b)Z^{(ab)} + y` in closed form; its substitution puts the source line `(ω_a+ω_b)Δ⁻¹y` on the shifted even equation; `T^{(ab)} = Y_aᵀX_b + Y_bᵀX_a` fixes `Z^{(ab)}_oo = −½ sym T` and `D^{(ab)}_oo = −½ antisym T`; the ket multiplier (`signed_second_order_multiplier`) obeys `ε(−ω) = ε(ω)ᵀ`. With one leg static it reduces to Raman optical activity's (27.7)–(27.9) and is gated against that code.
- **Pair-frequency bookkeeping**: pairs are deduplicated on the signed leg frequencies (a `(−ω, ω)` pair is not its axis-swapped `(ω, −ω)` partner), a zero-frequency pair with dynamic legs is not a static object (§24.4's "four static Kerr pairs" withdrawn), a `UuBlock` depends on the product `ω_iω_j`. Solve counts: static 9 (unchanged, bit-identical), THG 15, Kerr 18 (was 15), dc-Kerr 24 (was 21).
- **`response::dynamic_beta`**: the per-slot `D_j D_k` terms of (24.19) — `β(ω)` has no pair, so its defect was entirely the legs' rotation factor.
- **Gates (water; before → after)**: dc-Kerr oracle (gate 8, `γ(−ω;ω,0,0)` vs the second field difference of `α(ω)`): 1.8e-4 / 7.3e-4 / 2.9e-3 relative at `ω = 0.01 / 0.02 / 0.04` (ratios 4.004 / 4.013) → 1.741e-6 / 1.740e-6 / 1.739e-6 / 1.734e-6 at `ω = 0.005 / 0.01 / 0.02 / 0.04`, the static floor (1.741e-6) at every `ω`, self-convergence 3.9963 throughout; the gate now asserts ≤ 1e-5 and ≤ 1.5× the floor at every `ω` instead of pinning a `ω²` law. Electro-optic oracle (gate hyperfine dipolar terms, `β(−ω;ω,0)` vs the first field difference of `α(ω)`): 7.431e-5 / 2.974e-4 / 1.192e-3 → 2.287e-9 / 2.290e-9 / 2.301e-9 (and 2.286e-9 at 0.005), the static floor 2.286e-9, self-convergence 4.0003. Kerr output-leg residual (gate 7): 2.844e-8 / 1.145e-7 / 4.692e-7 / 2.059e-6 at `ω = 0.005 → 0.04` (ratios 4.03 / 4.10 / 4.39) → 9.3e-16 / 5.3e-16 / 7.0e-16 / 9.7e-16, flat — now a gate (≤ 1e-11). The lossless permutation across processes (gate 9, new): THG vs `γ(ω; −3ω, ω, ω)`, dc-Kerr vs `γ(ω; −ω, 0, 0)` and `γ(0; ω, −ω, 0)`, Kerr vs `γ(ω; −ω, ω, −ω)` at `ω = 0.03`: 1.0e-15 / 4.7e-16 / 1.9e-15 / 4.6e-16 relative across calls that solve different pair sets (≤ 1e-11 gated). Identities: the signed leg vs a dense `2m × 2m` Casida solve with generic `A ± B`, both parities, 5.6e-17; the ket multiplier's time reversal 2.2e-16 (antisymmetric half 0.55, non-vacuous) and its static reduction BIT-identical; even pairing term + (24.24) vs the literal ket/bra substitution 1.3e-15 on 2.5, the `2n+1` slot term 3.9e-16, the symmetric `P_UU` exact; the `(F(0.03), F(0))` pair through the new path vs Raman optical activity's `second_order_pair_response_static_dynamic` exactly (0.0 on `Z^{(ab)}`, `P^{(ab)}`, `D^{(ab)}`). Static limits bit-identical (0 of 81 / 0 of 27 components differ).
- **The electro-optic verdict, recorded (it existed nowhere)**: on the unmodified tree (9235134) `β(−ω;ω,0)` inherited the defect with the `ω²` law — gaps 7.431e-5 / 2.974e-4 / 1.192e-3 at `ω = 0.01 / 0.02 / 0.04` against a static floor of 2.286e-9, ratios 4.002 / 4.007, self-convergence 4.0003. Verdict: the leg — precisely its rotation factor, not its solve, density, Fock or multiplier. It neither convicts nor exonerates the pair machinery (`β` has none); the `γ` pairs needed their own odd sector (§24.10.4).
- **Warnings**: the `MODEL [gamma(w)] … O(w^2) error` line and the `MODEL [beta(w)] … Z = X + Y` line are removed; the remaining model lines say the legs are signed. Surfaces (`--gamma` help, `second_hyperpolarizability` docstrings, `get_second_hyperpolarizability`) updated in a separate surface commit.

### Direct minimization of the SCF energy — GDM, SOSCF and the ADIIS→CDIIS→SOSCF / ADIIS→GDM hybrids, on every SCF this code runs, with the exact Hessian and Jacobian (theory §29)

- **Four new `--mixer` kinds** (`accel::MixerKind`; CLI `--mixer`, Python `mixer=`): `gdm`, `soscf`, `adiis-cdiis-soscf` (`hybrid-soscf`) and `adiis-gdm`. The hybrids run the Fock accelerator until its own stop-rule residual reaches an RMS of 1e-3 and hand the orbitals (or the Hamiltonian) to the minimizer. (Corrected after an audit: that residual is the raw AO commutator `FPS − SPF` the Fock drivers report, `rms(F − H)` on the auxiliary engine — the orthonormalized commutator is only what DIIS is fed.)
- **Orbital rotations** (`integrals::direct_minimization`, integer occupations, restricted and unrestricted): `C exp(K)` from the current orbitals in the pseudo-canonical frame, gradient `2f F_vo`, GDM = L-BFGS with transported pairs and the `2f(ε_a − ε_i)` preconditioner; SOSCF = Steihaug trust-region CG on the exact Hessian action `2f[(F_vv κ − κF_oo) + C_vᵀ 𝒦[δP] C_o]`. `F_ov` drops out of the second order at any point, and `𝒦 = ∂F/∂P` is the analytic SCF kernel (`hessian::cpscf`, the coupled UCPHF kernel per spin) applied at the current density: a kernel template of the geometry-only charge tables is built before the SCF by the same assignments the final state uses, and the point supplies the density, the spin densities and the Mulliken charges. No difference quotient.
- **The auxiliary-Hamiltonian engine** (`integrals::direct_aux`) runs the same four mixers where there are no integer orbitals: a smeared state (`kT > 0`, the Mermin free energy `A = E − TS` as the merit, `dA = Tr(R dP)`), the `k`-point SCF (the `k`-split filling of the BvK supercell) and divide and conquer (residual minimization `½|R|²` — the DC map is not the gradient of a free energy). SOSCF there is Newton–Krylov with the exact Jacobian `J v = 𝒦[𝒟[v]] − v`: `𝒟 = ∂𝒫/∂H` the Daleckii–Krein derivative of each filling with the Fermi-level shift of its count (`integrals::density_derivative`, the divided difference in a closed form stable at every separation, following the filling rule the occupations came from — the evaluated level, the molecular routine's `x ≥ 50` cut, the aufbau step at `kT = 0`); the `k`-point derivative applies it per `k` with one level for the grid (full and time-reversal-reduced), DC per subsystem with one level fixed by the central-region weighted count. GDM there is L-BFGS in the natural metric of the map (`−R`, the gradient preconditioned by `(−𝒟)⁻¹`: `A` is flat along the gauge directions of `H`, which the stop rule `rms(F − H)` still requires to close). The SCC-variable (Broyden) mixer combines with any of them as the warm-up.
- **Refactors, bit-identical by construction and by gate**: `scf::fermi_filling_detail` (the level the occupations were evaluated at; `fermi_occupations_with_level` delegates), `kscf::kpoint_density_core`, `DcSolver::solve_and_fill` — `pbc_kscf` 4/4, `dc_gxtb` 10/10, `dc_periodic` 4/4 unchanged.
- **Gates** (theory §29.8/§29.13, all measured): the Hessian action against Richardson differences of `E(t)` along a rotation, closed shell 4.2e-10 and open shell 1.2e-10 relative (`g·d` 5.2e-11 / 5.4e-12); the exact Jacobian against Richardson differences of the production map's residual, smeared closed shell 1.1e-11, smeared open shell 8.1e-12, `k` grid [2,1,1] 1.1e-11, time-reversal-reduced [3,1,1] 1.9e-11, DC 2.6e-11 relative (on a single-subsystem partition — the default 7 Å central radius put the 3-water chain in one subsystem; on a real 3-subsystem partition an audit measured 2.3e-10 at 300 K, and at kT = 0 1.237e-3 before and 4.9e-11 after the boundary-occupation term of theory §29.11); the closed-form divided difference against the plain quotient (1e-12), `f′` (1e-13) and a 1e-7 separation; the channel derivative with `dμ` against an exactly solved Fermi filling, 2.6e-10 relative. **Cold starts** (fixed EEQ basis charges — the default q-vSZP outer iteration reports only its warm last pass): every mixer reaches the production energy to ≤ 1.2e-14 Eh on water, the methyl radical, stretched water, the smeared pair (`kT = 3e-3`), a `k`-point cell and with the Broyden warm-up, and the DC free energy to ≤ 1.7e-13; SOSCF in 5–7 cycles against the production 10–13 with the quadratic signature (water `1.5e-4 → 1.7e-7 → 3.0e-14`, CH₃ `2.3e-4 → 2.2e-7 → 3.2e-13`), GDM linear in 12–14.

### The broken-symmetry exchange coupling `J` (broken-symmetry exchange coupling) on three surfaces — and the spin-polarization energy every `M_s = 0` unrestricted state had been missing

- **`spin::broken_symmetry_exchange`** (theory §28), CLI `--heisenberg A:B [--heisenberg-unpaired NA,NB]` with `--uhf N`, Python `gxtb_native.broken_symmetry_exchange` / `GxTB.get_broken_symmetry_exchange()`, registry row `broken-symmetry-exchange` wired: the high-spin determinant (the request) and the flipped `M_s = |S_A − S_B|` determinant from a guess built on the HS spin densities; `J` by the Yamaguchi mapping (the headline) beside Noodleman and Bencini, in Eh and cm⁻¹, with both `⟨Ŝ²⟩`, the Mulliken site spins and whether the BS SCF kept the flip. `spin::spin_squared` is the library home of the `<S**2>` the CLI has printed since the UHF track. A cell is refused (periodic broken-symmetry exchange).
- **Fixed: the spin-polarization energy of an `M_s = 0` unrestricted state.** The final state carried its spin moments only when the molecule's multiplicity was not 1, so a `force_unrestricted` singlet — the broken-symmetry singlet, and the determinant a triplet-instability follow lands on — minimized `E_spin` in its SCF and then reported an energy (and a gradient) without it. Found by the separated-site limit: at two H atoms 20 bohr apart the BS energy came out `2 E_spin(H) = 1.628e-2` Eh below `2 E(H)` while the triplet matched it to the D4 tail; the gate `the_separated_sites_have_additive_energies` now finds `E_BS = E_HS` to 1e-15 (`J = −2.6e-15` Eh). Every unrestricted state now carries its moments; a state that collapsed to the closed shell carries zeros, so nothing changes there (`stability` 13/13, `pbc_field_unrestricted` 4/4).
- **Gates**: the localized limit on H···H (`J_Y` −1.19e4 / −4231 / −1305 / −380 cm⁻¹ at 3 / 4 / 5 / 6 bohr, `⟨Ŝ²⟩_BS` 0.372 → 0.986, `|J_Y − J_N|/|J_N|` 1.4e-2 at 6 bohr); the collapse identity on H₂ (`J_Y = J_B` to 4.9e-16, and `(E_S − E_T)/⟨Ŝ²⟩_T` against an independent restricted singlet to the SCF tolerance); site-swap invariance (bitwise); the typed refusals; the CLI prints the library's `J`.
- **Measured on real pairs** (the validation protocol): CH₃···CH₃ at 4 Å, `J_Y = −56.7` cm⁻¹ (localized BS, `⟨Ŝ²⟩` 2.052 / 1.050); linear H–He–H `J_Y = −144.9` cm⁻¹ at `R(H–He)` = 1.25 Å, **+1.9** cm⁻¹ at 1.625 Å and −13.3 cm⁻¹ at 2.0 Å — Not monotonic. At 1.625 Å `E_BS − E_HS = +8.7e-6` Eh is the residue of term differences a hundred times larger (EHT +9.5e-4, MFX −1.6e-3, first-order charge +1.2e-3, ACP −5.1e-4): a model property, classified by a 0.05 Å scan from 1.20 to 2.40 Å (`h_he_h_scan_diagnostic`, `#[ignore]`): `J(R)` is smooth, antiferromagnetic to ≈1.33 Å (−375 → −20 cm⁻¹), ferromagnetic in a window to ≈1.63 Å (maximum +53 cm⁻¹ at 1.40 Å) and antiferromagnetic beyond it with a smooth tail (−17.3 cm⁻¹ at 1.85 Å, −2.5 at 2.40 Å); every term difference is smooth, and the window is where the EHT (kinetic superexchange) difference and the unified-exchange difference change sign against the first-order charge difference — the competition of the model's mean-field terms through He's minimal basis, not a numerical or implementation defect. The measurement test asserts the flip everywhere, the antiferromagnetic sign at 1.25 Å and that the longer separations are small against it; the sign beyond is reported (theory §28.9).

- **Surfaces**: `cargo check --features python` and rustdoc clean (`-D warnings`); the CLI prints the library's `J` and every `--mixer` kind gives the same total; Python parity 20 passed (the native wrapper had passed `site_a` / `site_b` / `uhf` positionally into `_feature_call`'s `cell` slot — found by the parity test, fixed; the parity fixture moved to 6 bohr, where the BS is localized); CLI matrix default tier 27749 invocations, 5120 results, 22629 documented refusals, 0 failed.

### The second audit (five commits, integrated), the C1111 FOEC gate on the analytic route, and two report-only items fixed at the root

- **Integrated from the audit worktree (fast-forward, ), each defect with a gate that fails on the old code:**
  - **Regression**: `response::raman::analytic_raman_tensor_unrestricted` leaned on the open-shell frozen-kernel engine's cell refusal, which an earlier change lifted; a periodic NH₂ doublet came back as a 9-coordinate Raman tensor labelled `Analytic`. The public entry now screens the molecule and the state's own molecule (`the_unrestricted_entry_refuses_a_periodic_state_itself`).
  - **The wave-117 class of bug**: `response::taylor_fock::d4_pair_data` built the D4 pair table from the home cell only, so every D4 remainder of the public `TaylorFunctional` on a cell was the molecular one — NaCl Γ: `F₂ − ½g` 4.6e-4 (4.0e-2 of `|g|`), `F₃ − ⅙h` 4.8e-5, `F₍₁,₁₎ − g[X,Y]` 5.9e-4; after the image-set helper of the g/h kernels (self-images included) 4.3e-18 / 1.6e-18 / 1.1e-17, molecules bit-identical by construction.
  - **Latent**: `response::kernel_geometry`'s three entry points refuse a periodic state themselves (the excited-state Hessian), rather than trusting every caller to have done it.
  - Docs that still named refusals an earlier change/117 lifted; a const axis table instead of a `debug_assert`-guarded decoder in `magnetic::moment_geometry`; the D4 kernel cutoff reads `D4_SCF_PAIR_CUTOFF`.
  - Re-run on the merged trunk (with this change's other changes): the four new gates pass.
- **Report-only items fixed here**: the two `.expect("one multipole set in, one potential out")` on the library path of `formula::multipole` are a typed error; the two `#[allow(dead_code)]` fields of the `CpscfRightHandSide` seam (`coordinate`, `overlap_derivative`, read by nothing, test included) are removed instead of excused.
- **The C1111 FOEC gate ran to completion on the analytic route** (`tests/analytic_foec.rs`, NaCl Γ): `C_1111 = +14.50005556` Eh/bohr³ with provenance `Analytic` (converged), against the stencil route `13.57857` (h = 4e-3) / `14.25797` (h/2), gaps 9.2e-1 / 2.4e-1, Richardson ratio **3.807**; torque residuals 1.6e-16 / 2.3e-16 Eh. Stage costs: six first-order legs and the frozen pair objects 19.7 s, one second-order pair solve 0.1 s, **one quadruple 3509.4 s** (3533.6 s the analytic value, 1 h 01 min the gate). Its first completed run had failed on the provenance assertion: `quartic_force::analytic_fourth_derivatives_along` relabelled every periodic request `FiniteDifference` because the nuclear legs read the ledger-row AES rows — but a pure-strain quadruple has no nuclear leg. The relabelling now applies only when a slot is a Cartesian pattern.

### The performance survey — six bit-identical commits (integrated from the perf-survey session)

- 22d8255 per-sector profile scopes and a CPU-clock probe of one frozen triple; 49b4c30 the truncated Jet convolution skips exact-zero factors (finite operands only); 27df7b0 shell-pair integral kernels for the Jet folds; e942bf1 the CPCM-X analytic Hessian shares its value factorization and Jet cavity across seeds; 72bb10a the ADIIS model without its difference vectors and one Fock copy per mixer slot; 8b15a82 every Taylor-coefficient moment set of the frozen AES sector on one set of geometry kernels. Every number bit-identical (`to_bits` gates, end-to-end bit dumps, bitparity strict 5/5). One frozen cell triple 1116 → 107 s, the open-shell cubic tensor 627 → 57 s CPU, benzene's CPCM-X Hessian 2448 → 1098 s CPU, periodic SCF peak RSS −5 %. The open items and their routes: design §12 (the PERF wave ).

### The two CLI paths that left early — `--dc` and `--static-state` stop dropping the request they were given (the `--dc` session, integrated)

Integrated on top of trunk's own `--dc` allow-list: the
two lists are folded into this one, which classifies the refused flags by
reason and carries `--stress`; trunk's `--unrestricted` entry is kept.


**A flag the CLI accepts is either honoured or refused by name.** Two paths had
made that false, and for the same structural reason: both leave the driver
chain early, and every cross-flag rule the CLI owns is downstream of where they
leave.

`--dc` prints the DC report and `return`s. Everything below that return never
ran:

```text
gxtb-rs --gamma --dc h2.xyz     exit 0 in 0.036 s, no gamma printed at all
```

and everything above it ran with no DC solver installed, so a full-system
number was printed under a DC banner:

```text
--dc --ir       an ordinary analytic-Hessian IR table above the DC report
--dc --opt      105 L-BFGS steps on the ORDINARY gradient, h2.opt.xyz written
                from them, the DC report then evaluated at that geometry
--dc --stress   1.09 s against 0.53 s for --dc alone: a full stress tensor
                computed and then discarded, unprinted, by the return
```

`--static-state` skips the whole generated-SCF branch. Every pair exited 0 with
the identical report of a bare `--static-state` run — including
`--static-state --exafs`, which alone refuses for a missing absorber — and the
silence reached past the property flags:

```text
--static-state --charge 1   `charge = 1` in the header, the NEUTRAL total
                            below it, to every digit (--charge -1, --uhf 1 too)
--static-state h2box.xyz    `periodic = true`, then 0.106851859408 Eh — the
                            ISOLATED energy, bit-identical to the same two
                            atoms with no Lattice= line
--static-state --efield     external_field = 0.000000000000
--static-state --alpb water the gas-phase number under a solvent flag
```

**Both now refuse, each reason named, and both refuse in the pre-driver block
where it costs nothing.** For `--dc` there are two reasons and they are
different in kind. The orbital and response family cannot be built at all: DC
replaces the one global eigenproblem with per-subsystem ones sharing a chemical
potential, and the only spectrum it can report (`dc::scf::DcStep::
pooled_orbital_energies`) is a density of states — more entries than the
molecule has orbitals, buffer levels included, no aufbau reading meaningful —
while the full-system MO coefficients a propagator, a Davidson subspace, an MO
table or a Molden dump would need are precisely the cubic step DC exists to
remove. The derivative family fails twice over: those legs re-enter the
calculator through `options`, which carries no solver, and even installing it
there would not settle it, because `report_dc` already states that the DC
gradient is the ordinary assembly at the DC density and that the Yang–Lee
energy is not variational — so it carries a residual nothing removes and no
gate bounds, and a second derivative of that has no accuracy statement to make.

For `--static-state`: the reference state (`ElectronicState::neutral` carries
zero atomic charges and no density, so the total is the classical repulsion —
every electronic term of the report comes out exactly zero), a periodic input,
the properties, and the SCC knobs.

**`--dc --stress` is wired rather than refused.** `dc::dc_stress_report` was
already gated and already on the Python surface; only the CLI was missing it.
It takes the stress on the run's own partition and resolved electronic
temperature, so the tensor and the energy beside it cannot come from different
partitions. On the 7 Å H2 cell it reproduces the production Γ stress digit for
digit in the single-subsystem limit:

```text
DC   sigma[0][0] +8.9496587315e-7   [1][1] +7.7078367447e-7   [2][2] +2.7024810048e-6
prod             8.9496587315e-7           7.7078367447e-7           2.7024810048e-6
```

and it is now faster than the old broken pairing — 0.38 s against 1.09 s —
because the ordinary tensor that the return used to discard is no longer
computed.

**Each path carries the short list of what it can honour and refuses the rest
by name.** That is what makes the rule complete rather than as complete as a
hand-written table: a flag the parser grows later is refused on these two paths
until someone classifies it, instead of joining the silence. `--multipole-rank`
needed the request tracked separately from the value, because its default is a
real rank the standard report always uses — `--multipole-rank 4` and no flag at
all parse to the same state.

Nine entries added to `tests/cli_matrix.rs::EXPECTED`, which is where the
incompatibilities are now machine-readable; the `--dc` and `--static-state`
rows of `FLAGS` say what changed and why. `docs/api.md` gains the cross-flag
contract and the two CLI notes.

A **tenth** entry for a defect this audit walked into rather than introduced:
`--td-full`, `--td-triplet` and its `--td-triplets` alias each refuse alone
with `--td-full/--td-triplet require --td N`, a message `EXPECTED` did not
carry — so twelve singles (three flags x four fixtures) were landing as
Undocumented. The refusal is right; the table was missing its row. It is the
only parser-raised refusal of that family, which is likely why it was missed:
every neighbouring one comes from a cross-flag block.

Verified on the `--dc` / `--static-state` slice of the matrix contract (282
invocations: 41 results, 241 documented refusals, 0 undocumented, 0 stale).
Each of the ten new entries is reached, including the neutral-reference one,
which only the radical fixture can reach — through its own `--uhf 1` base
argument, not through any pair. The full default tier was not run here.

> **On wave numbers.** Waves were numbered by whichever contributor wrote them, in parallel, so the sequence is sparse (45 numbers below 98 are unused) and is a set of labels rather than a count. Four changes merged had collided with existing numbers and were relabelled 98–101 so that every number identifies exactly one change; `An earlier change` appears twice and is left as it is, having no references to break.

### The periodic open-shell cubic and quartic force constants (periodic open-shell response), and the D4 lattice sum the third- and fourth-order kernels were missing

- **Periodic open-shell cubic and quartic force constants** (periodic open-shell response): the per-spin engines on a Γ cell. The per-spin frozen-kernel Jet on a cell ([0,0] vs the periodic UCPHF kernel 1.5e-16, frozen [0,0] vs the spin Focks 2.3e-16, frozen [1,0] vs the periodic spin F_R 3.3e-16, the density slot and the frozen [1,1] vs the functional 1.7e-15 and 1.0e-14 relative; the cell's kernel action differs from the molecule's by 1.69); the cubic vs the Richardson difference of the open-shell periodic Hessian (worst 3.8e-8 on the scale 0.157 of seven triples, Richardson ratio 4.13 on the largest element, the cell 2.6e-3 away from the bare molecule); the quartic vs that of the periodic cubic (worst 9.6e-11 on the scale 0.565 of four quadruples, ratio 4.000, permutation asymmetry 3.8e-14, the cell 1.4e-2 away from the molecule); AES on: both routes return `FiniteDifference { step: 1e-3 }` and name the ledger-row rows. The closed-shell periodic pattern cubic now reports the `FiniteDifference` provenance its own warning announced (it printed the warning and returned `Analytic`). Costs: seven cubic triples 64 s; five quartic quadruples 4676 s (9 leg solves, 15 pair solves); the whole gate file 7760 s wall.
- **Fixed: the periodic `g` and `h` kernels.** **The defect the measurement found (and fixed)**: the D4 SCF-charge arm of the third- and fourth-density-derivative kernels (`response::third_derivative`'s `g`, both the diagonal and the bilinear form, and `response::fourth_kernel`'s `h`) summed the home cell only (`iat != jat`), while the periodic SCF potential and the second-order kernel sum the 60-bohr lattice with self-images. On the NH₂ cell `g` was off by 1.7e-2 relative against the density-Jet functional (9.3e-16 after); it surfaced as a ~1.8e-6 error of two of seven cubic elements, closed and open shell (NH₃ in the same cell: up to 8.3e-7), and was invisible to every molecular gate (4e-11) and to the pair-object gates, which stop at second order. Located by elimination, each step measured: the analytic gradient on the cell equals the energy difference to 1e-11; the functional's third coefficients (pure geometric, one and two density slots) equal fixed-(P, W) differences of its second to 1e-11; only the pure density third derivative disagreed, by the size of its D4 sector. Both kernels now take the image set of `D4_SCF_PAIR_CUTOFF` (a molecule keeps the home-image loop operation for operation); `the_third_and_fourth_density_derivatives_on_a_cell_are_the_functionals` gates g and h against the functional on the NH₂ and NaCl cells (4.6e-14 / 1.3e-16 and 8.7e-16 / 9.7e-16 relative). The closed-shell NaCl periodic cubic gates, re-run on the fixed kernels: 1.5e-8 (AES on, relative 1.2e-7, ratio 3.51) and 2.6e-8 (AES off, relative 1.9e-7, ratio 3.56). Every periodic cubic and quartic force constant computed before this change carried the error (closed shell included); molecules are unchanged, bit for bit.
- **Gates added** (`response::kernel_jet::periodic_gates`): the g / h kernels against the functional on two cells (default tier, 94 s); and, `#[ignore]`d for runtime, the analytic gradient of the open-shell cell against the functional's coefficient and the energy difference, and the functional's third coefficients against fixed-(P, W) differences of its second.

### The open-shell excited-state track completed — the UHF-RPA gradient, UHF higher roots, and the UHF-RPA Hessian

- **UHF-RPA excited-state gradient** (`response::gradient`): `T^σ = ½(V₊V₊ᵀ + V₋V₋ᵀ)` with `V₋^σ = ω(Δε^σ)⁻¹V₊^σ`; bit-identical for TDA. Gates: the `(P/2, P/2)` embedding against the restricted singlet and triplet RPA gradients (singlet 2.2e-16, triplet 2.8e-16 Eh/bohr; the embedded UHF-RPA spectra reproduce the restricted roots to 3e-16 Eh); CH₃ doublet, roots 0 and 1, against finite differences of the UHF-RPA ω (root 0 (ω = 0.3002 Eh) 2.94e-9 Eh/bohr, root 1 (ω = 0.3111 Eh) 2.67e-9, Richardson ratios 4.16 / 3.90; the RPA gradient differs from the UHF-TDA one of the same root by ~2e-3 (non-vacuity)).
- **UHF-TDA higher roots of the excited-state Hessian** through the projected MINRES shared with the closed shell (`td_response::projected_minres`, extracted with the arithmetic unchanged): CH₃ UHF-TDA root 1 (ω = 0.3226 Eh) 2.1e-8 on a 0.716 scale, |ratio − 4| ≤ 0.085 over 8 columns, ω^b vs the gradient 2.1e-12, asymmetry 5.3e-12.
- **UHF-RPA excited-state Hessian** (`td_response::uhf_rpa_amplitude_geometry_response`: the paired response over `α ⊕ β` with per-spin canonical-gauge commutators, one MINRES for every root; theory §20.9): CH₃ UHF-RPA root 0 4.6e-8 on 0.776 and root 1 2.1e-8 on 0.733 against the Richardson difference of the UHF-RPA gradient, |ratio − 4| ≤ 0.106, ω^b 1.5e-12 / 1.2e-12, asymmetry 6.0e-12 / 4.3e-12.
- Surfaces follow the library: the CLI matrix loses two refusal rows and two probes, the per-root Casida matrix gains results for UHF-RPA root 0 and roots 1.
- Recorded: design §12 (the scaling survey) follow-up — the evening PBC ladder (432 atoms in 251 s / 5.7 GB; 1024 atoms OOM-killed at 10.2 GB on the 12 GB VM; `docs/perf/baseline-2026-09-23b-*`).

### Raman optical activity (Raman optical activity) — the odd sector of the static–dynamic second order, the electric-dipole–quadrupole tensor, and the mode invariants on three surfaces; the FOEC audit

- **`magnetic::roa` (theory §27)**: `∂α/∂R`, `∂G′/∂R`, `∂A/∂R` at the laser frequency from the `(R, F(ω))` second order with its odd sector, contracted with the exact `r`, the traceless quadrupole and `L` about the gauge origin, projected on the analytic Hessian's modes; per mode Barron's invariants and the four CIDs. `--roa W`, `gxtb_native.roa`, `GxTB.get_roa`, registry row `roa` wired.
- **`response::second_order::second_order_pair_response_static_dynamic`**: the paired solve at the shifted operator plus the source line (27.8) — `ω 𝔰^a_vv D_b + ωΔ⁻¹[ω 𝔰^a_vv Z_b − 𝔉^a_vv D_b + (𝔰^a_vv D_b) ε_o + D_b ε^a_o]` — and the closed-form odd rotation `Û_D` (27.7, 27.9). The plain `second_order_pair_response_at_frequency` is unchanged (its `(F(ω), F(ω))` repair is signed dynamic-response legs).
- **`magnetic::moment_geometry`**: geometry derivatives of the length-gauge property integrals (`r`, second moments, `L`) about a fixed origin as explicit AO matrices per coordinate, with the q-vSZP coefficient response; gated element by element against Richardson differences of the base matrices.
- **`optical_activity` gains `dipole_quadrupole`** (`A_{a,bc}(ω)`, traceless and symmetric in `bc`, about the same origin as `L`).
- **Gates**: H₂O₂ at `ω = 0.02`, Richardson differences along two nuclear coordinates, every component — `∂α` 3.7e-10 / 1.9e-10, `∂G′` 1.1e-9 / 2.8e-9, `∂A` 6.7e-10 / 1.6e-9 relative; identity vs §26 at the level of two independent PCG solves, ~1e-10 of the scale; water's ROA invariants αG′ ~1e-16, β(G′)² ~2e-16, β(A)² ~3e-18 of their absolute-value sums; `Δ(180°)` on H₂O₂ from −3.6e-5 to +2.5e-5; origin dependence 1.0e-7; integral derivatives worst 3e-10 absolute on scales 0.07–3.5, every element of r, the second moments and L. Python 21 passed (the roa parity on H₂O₂ with the achiral zero on water and the open-shell refusal, the optical-activity parity with the quadrupole checks, wiring, stubs, attributes, registry); matrix 27282 invocations, 5277 results, 22005 documented refusals, 0 contract breaks.
- **FOEC audit**: the full analytic `C⁽⁴⁾` gate ran 3 h 41 min to a stale typed refusal (`FourthOrderFrozen::validate` refusing a `Strain` kind that analytic fourth-order elastic constants already seeds). Fixed, with `check_kinds` before any SCF and the engine's stage costs reported (`MEASURED [quartic-engine] …`); the C1111 subset gate after the fix: running at the time of this commit (the NaCl Γ fixture); its stage timings are recorded in the development record row of this change when it finishes. The PBC perf ladder to 1024 atoms is OOM-killed at 10.2 GB RSS on the 12 GB VM (the scaling survey: the ceiling is memory, measured).

### The optical-activity tensor `G′(ω)` without eigenstates (optical activity), and ROA's remaining half named (Raman optical activity)

**The object** (`magnetic::optical_activity`, theory §26): Barron's electric-dipole–magnetic-dipole
polarizability `G′_ab(ω) = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩)/(ω_n² − ω²)` in the conventions
`magnetic::ecd` already pins (`μ = −r`, `m = −L/2c`, `R_n = −(1/2c) d_n·l_n`), so
`G′_ab = (ω/c) Σ_n d^n_a l^n_b/(ω_n² − ω²)`. It is the first ingredient of ROA and the whole of
optical rotation (its isotropic part).

**Without eigenstates.** The paired Casida solve for the electric perturbation `r_a` at `ω`
gives `Z_a = (X+Y)/2`; the odd half `D_a = ωΔ⁻¹Z_a` is closed form under `A − B = Δ` (theory
§33.7.2, the object the magneto-optical response built), and the anti-Hermitian `L` reads only the antisymmetric part of
the first-order density, bilinear in `D`. Spectrally `D = −Σ_n ω(X−Y)_n⟨(X+Y)_n|V⟩/(ω_n²−ω²)`,
so `G′_ab(ω) = −(2/c) Σ_ai m_ov[b]_ai D_a,ai` — three PCG solves per frequency, no
diagonalization (26.2).

**Measured** (chiral H₂O₂, gauge origin at the coordinate origin): the response route against
the COMPLETE-manifold sum over states of `magnetic::ecd`'s per-state moments
(21 RPA states, `manifold_complete` asserted) — a Davidson eigen route against a PCG
response route, the same operators — **2.1e-14, 6.4e-13, 1.3e-12** relative over `ω = 0.04, 0.02, 0.01` Eh;
isotropic `G′(0.02) = +2.913340e-6 (G'/omega +1.4567e-4; G'_xy = -2.8088e-4 the largest component)`; the `O(ω)` law on `G′/ω` with Richardson ratio 4.18;
the achiral structural zero of the isotropic part on water 1.9e-17 of the tensor; the
finite-basis origin dependence of the length-gauge isotropic part for a 1-bohr shift
2.5e-2 of `|G′|`, measured and reported, as §22.1 does for `R_n` (no London phase is
claimed). Refused by name: a cell, an open shell (open-shell optical activity: the per-spin paired legs
exist but are solved with the model's field-coupling operator, and this route needs the exact
dipole as the perturbation per channel), a frequency at or above the lowest RPA root.

**Surfaces.** `--optical-activity W1[,W2,...]` with `--optical-activity-origin X,Y,Z`,
`optical_activity(numbers, positions, omegas, origin=, near_resonance_window=)` returning one
dict per frequency (`g_prime` 3×3 `[electric][magnetic]`, `isotropic`, `isotropic_over_omega`,
`alpha_length`, the design §2.2 report), `get_optical_activity`, registry row `optical-activity`
Wired, matrix flags with their four refusals, a parity test on H₂O₂ with the achiral zero on
water, `docs/api.md`, `docs/cli.md`.

**Named.** Raman optical activity intensities need `∂G′/∂R` and the
electric-dipole–quadrupole `∂A/∂R` at the same finite `ω` — a mixed `(R, F(ω), B)` third order on
dynamic legs the 2n+1 engine does not take, plus the quadrupole coupling operator. `--roa` is a
refusal that names both halves and points at `--optical-activity` for the tensor that is
computed; design §13's ROA row carries the stage.

**Gates.** `cargo check --all-targets` and `--features python` under `-D warnings`, clippy on the
library, `magnetic::optical_activity::tests::` 2/2, the registry census, the Python selection
(20 passed — the optical-activity parity on H2O2 with the achiral zero on water and the open-shell refusal, wiring, stubs, attributes, registry), the default-tier CLI matrix (27516 invocations, 0 contract breaks, every documented refusal reached; 699 new invocations of the three flags).

### The finite-`q` dielectric function `ε_L(q)` — the field leg of the q-phased DFPT kernel lands on the `(k+q, k)` layout (the finite-q dielectric response), with the head of a damped kernel measured rather than assumed

**What the deferral said, and what was true.** `dfpt::field::dielectric_response_at_q` refused
by name with two missing objects: "the `(k+q, k)` matrix elements of `e^{i(q+G)·r}`, for which
the `d/dk` position operator has no counterpart", and "the macroscopic `G = 0` member, which the
phase-folded charge sector inherits as removed". Neither is missing (theory §25). The g-xTB
energy sees an external potential only through the shell charges, point-like at the sites, so a
plane wave `e^{iq·r}` is the q-MODULATED shell potential `v_s = e^{iq·τ_{A(s)}}` on the primitive
shells, and its AO operator is the column-phased map of `CONV-COLPHASE`
(`PhasedHomeRow::shell_potential_map`) — the very map the q-phased kernel applies to its own
induced potential. And the head is there: the kernel's own plane-wave head (a unit q-modulated
charge on every shell, projected back on the plane wave, `RouteBKernel::charge_potential`)
Measures 0.56, 0.63, 0.73 of the bare `4π N_s/(V|q|²)` on rock salt at `q = b₁/2, b₁/3, b₁/4` —
present, and damped by the `γ₂` pair interaction at those wavelengths.

**The pieces.** `dfpt::field_q::dielectric_response_at_q(generated, molecule, replication,
options, q, config)`: one `BlochGroundState`, one `RouteBKernel` at `q`, one `QResponseSolver`
solve of a `PhononPerturbation` built from the phased shell-potential map with a zero overlap
leg (`PhononPerturbation::from_phased_home_row`, which also names the solve explicitly), one dual
population (design §3) → `χ(q)`, the plane-wave component of the induced Mulliken charge
density per unit external potential. `RouteBKernel` gained `nshell()`, `ao_shell()` and
`charge_potential()`; the stub in `dfpt::field` is retired with a pointer.

**The normalization gate (decisive).** At `q = b₁/2` on `[2,1,1]` the plane wave is real,
`cos(q·R)`, so the same response was solved on the supercell at Γ with the production restricted
CPHF and the production Γ kernel — a second solver and a second kernel. The finite-q shell
charges unfolded as `Re(δq_s e^{iq·T_L})` reproduce the Γ solve's Mulliken charges shell by shell
to **1.8e-14** relative (`dfpt::field_q` gate 0). `χ(q)` is the model's response, exactly.

**Which dielectric function.** The number shipped is the one design §13's product-space table
writes for this leg, `ε_L(q) = 1 − (4π/|q|²) χ(q)` — `1 + 4π P(q)/E_ext(q)` with the
longitudinal polarization of the continuity equation and the external field. The test-charge
form `1/(1 + vχ)` coincides with it only for a point-charge head (Sherman–Morrison on the
rank-one head gives `χ̄ = χ/(1 + vχ)`), and on g-xTB's damped kernel it is out of range at the
`q` a small torus reaches: `1 + vχ = −0.63, −2.57, −2.94` on rock salt at `q = ½, ⅓, ¼` (measured)
against `ε_L = 2.63, 4.57, 4.94`. The model screens a plane wave of two to four lattice
constants more than a point-charge head allows — a property of the shell-charge model, stated
by the printed diagnostics (`test_charge_epsilon_inverse`, `kernel_head` against
`coulomb_head`, and a warning when the test-charge inverse is not positive), not hidden. The
`q → 0` comparison with the `d/dk` route is recorded on the ladder the fcc cell's softmin window
allows (`[N,1,1]` up to 4; the `d/dk` Hermiticity screen refuses `[4,1,1]`): `ε_L = 2.63, 4.57,
4.94` vs `d/dk 11.3, 5.98, —`; `2.66` vs `4.24` on `[2,2,2]`, `3.62` vs `3.17` on `[3,3,1]` — the
gap shrinks along `b₁` (0.87 → 0.25) and the best-sampled torus sits at 0.14; two
discretizations that meet only in the dense-k, `q → 0` limit this cell cannot reach, asserted as
the trend and the measured margin. Structure: `|Im ε|/|ε| ≤ 3e-10` on rock salt,
`ε(−q) = ε(q)*` to 2e-15, `ε_L > 1`.

**Surfaces.** `--dielectric-q N1 N2 N3 --dielectric-q-point Q1,Q2,Q3`,
`dielectric_at_q(numbers, positions, cell, q, replication=, response_*)` (complex values as
`(re, im)` pairs, the diagnostics included), `get_dielectric_at_q(atoms, q=, replication=)`,
registry row `dielectric-q` wired, matrix flags with their three refusals and a probe for the
periodic-input one, a parity test on the LiH chain, `docs/api.md`, `docs/cli.md`. LiH chain:
`ε_L(½) = 1.3631317108` on `[2,1,1]`, `ε_L(¼) = 1.4394450065` on `[4,1,1]` against
`ε∞_xx = 1.119209 (a chain in a vacuum box: the plane wave's 4π/|q|² sees the whole box, the d/dk route the chain — recorded, not compared)` from `--dielectric-tensor 4 1 1`.

**Gates.** `cargo check --all-targets` and `--features python` under `-D warnings`, clippy on the
library, `dfpt::field_q::tests::` 3/3 (refusals, the Γ gate, the ladder), the `NotImplemented`
census, the registry census, the Python selection (20 passed — the finite-q parity on the LiH chain (native, ASE, ε(−q) = ε(q)*, the Γ-lattice refusal), wiring, stubs, attributes, registry), the default-tier CLI matrix
(26817 invocations, 0 contract breaks, every documented refusal reached; 462 new `--dielectric-q` / `--dielectric-q-point` invocations and one probe).

### The periodic `β` "standing defect" is an identity, `β^cell` reaches the three surfaces, and the collinear OPEN-SHELL cell gets its own assembly (open-shell periodic β)

**What the record said.** `dfpt::field_beta` gate 4 — the symmetric 2n+1 tensor
(theory (23.5)+(23.7)) against the Hellmann–Feynman tensor (23.13) on distorted NaCl `[3,1,1]` —
was `#[ignore]`d as failing: the routes differed by `5.269e-1` relative with the covariant
`i s_F ∂_kU` legs in and agreed to `5.995e-6` with them out, and the HF route's own Kleinman
asymmetry was `7.904e-1`. The the development record row called it a standing defect of the legs.

**What the component table says.** Read component by component (`tests/periodic_beta_grid.rs`,
`#[ignore]`d probe), every diagonal component agrees between the routes — `β_xxx` to `6e-6`,
`β_yyy` to `3e-6` on `[3,1,1]`; `β_xxx` bit for bit on `[3,3,3]` — and every mixed component
disagrees, on `[3,1,1]`, `[2,2,2]`, `[3,3,1]` and `[3,3,3]` alike (`23 %` → `14 %` of the tensor);
the symmetric route's covariant leg is three times the HF route's explicit one (`8.116e3` against
`2.705e3`: three slots against one). So the legs are the same objects and the question is how the
slot-`b`, slot-`c` covariant terms reach the HF route through the pair solve.

**The derivation (theory §23.8).** With `L U^a = −ω^a_vo` and `L` self-adjoint, the HF route's
`2 Re Tr[ω^a_ov U^{(bc)}]` is `2 Re ⟨U^a, R^{(bc)}⟩`, whose covariant part is
`2 s_F f Re i (Tr[U^{aᴴ}∂_bU^c] + Tr[U^{aᴴ}∂_cU^b])`; the symmetric route's slot terms carry
`Tr[U^{cᴴ}∂_bU^a]` and `Tr[U^{bᴴ}∂_cU^a]` instead. Their difference is a total `k` derivative:

    β^sym_abc − β^HF_abc = s_F f Im Σ_k w_k ( ∂_b Tr[U^{cᴴ}U^a] + ∂_c Tr[U^{bᴴ}U^a] )        (23.15)

— the imaginary part of the trapezoidal grid sum of the derivative of a smooth BZ-periodic
function: exactly zero on every diagonal component (`Tr[U^{aᴴ}U^a]` is real — which is why
`β_xxx` agreed all along), and on a mixed component the grid sum of the derivative of a
time-reversal-ODD function, i.e. a quadrature residue of the BvK grid that vanishes in the
dense-`k` limit and not before. The `covariant_imaginary` diagnostic of §23.3 measures the real
part of the same sums (`Im i·G = Re G`), which is why it read `1e-15` throughout and could not
see this. Neither route is wrong: they are two discretizations of one third derivative that
coincide when `Σ_k w_k ∂_k(·) = 0`, and (23.15) is their exact difference on any grid.

**Measured.** Gate 4 rewritten to the identity it satisfies
(`the_route_gap_is_the_grid_sum_of_total_k_derivatives`, un-ignored): `|β^sym − β^HF − Δ|`
with `Δ` built from the legs alone is **`4.893e-2` on `8.163e3` (`5.995e-6`) on `[3,1,1]`** and
**`3.196e-5` on `1.510e2` (`2.117e-7`) on `[2,2,2]`** — in both cases equal to the floor at which
the routes agree with the covariant pieces dropped (`5.995e-6` / `2.117e-7`), so the identity
holds to the last digit the pair solves have; `Δ` on the diagonal is `0.0` exactly; the
symmetric tensor is Kleinman symmetric to `1e-16`. The other four `field_beta` gates
(`∂_kU` vs a frame-invariant central difference, the big-box limit, the centrosymmetric zero,
representative independence) pass unchanged.

**What ships (closed shell).** `PeriodicHyperpolarizability::interchange_residue` — the largest
`|Δ_abc|` — is computed in production by both routes and is the grid-convergence diagnostic of
`β^cell`: `dfpt::report::periodic_beta_report` prints it beside the 27 components and raises
`WARNING [periodic-beta]` above `1e-2` of `max |β|` ("not converged in the replication"), as
`ε∞` "converges to its dense-k limit in this number". Surfaces: `--periodic-beta N1 N2 N3`,
`periodic_hyperpolarizability(numbers, positions, cell, replication=, response_*)`,
`get_periodic_hyperpolarizability(atoms, replication=)`, registry row `periodic-beta` wired, a
CLI-matrix flag with its refusal (a molecule), a parity test on the polar LiH chain (the H₂ box
is centrosymmetric and its `β` a symmetry zero), `docs/api.md`, `docs/cli.md`. The molecular
`--beta` is untouched and still refuses a cell by name. On the LiH chain at `[1,1,1]`:
`max |β^cell| = 2.292310e3`, `β_xxx = +2.2923104211e3`, the interchange residue a structural zero
(every `k` derivative sits at Γ, where the amplitudes are real); at `[3,1,1]` `β_xxx = −5.4883413977e2 (the three-point grid along the chain changes the sign: β^cell of a two-atom chain is far from its dense-k limit at either grid)`
with a residue of `2.6e-16 (a structural zero on a chain: every mixed component vanishes by symmetry)` of the tensor, and the printout says so.

**The collinear OPEN-SHELL cell (open-shell periodic β, `dfpt::field_beta_unrestricted`).** The
closed-shell assembly is restricted-specific in exactly three places — the same three the
molecular open-shell `β` and the open-shell Cotton–Mouton assembly found — and that is what was
written per spin: (1) every per-`k` object (`C^σ(k)`, `U^{k,σ}`, `Ω^σ`, `U^{c,σ}`, `∂_kU^{c,σ}`, the
per-`k` context) is the channel's own with `f = 1`, on the periodic open-shell response two-spin `k` stack, the two
channels summed; (2) the kernels couple the channels — the legs are solved with the coupled UCPHF
kernel, the response Fock inside `𝔉^{c,σ}` is the coupled image, and the third kernel is
`unrestricted_g_bilinear` (`g_σ[P^b, P^c]` with both channels inside) contracted per channel;
(3) nothing else — the covariant leg, the multiplier term, the interchange residue and
`α^cell = −2⟨Ω, U⟩_g` keep their form per channel. `periodic_beta_report` routes on the
reference, so `--periodic-beta`, `periodic_hyperpolarizability(uhf=)` and
`get_periodic_hyperpolarizability` on a radical cell return `β^cell` under the same names, and
the report's first line says which assembly ran. Gates: the CLOSED-SHELL limit (distorted NaCl
`[2,2,2]` converged `force_unrestricted` through the per-spin assembly against the restricted
one, two code paths that share no assembly) **3.955e-10** relative on `1.510e2 (covariant leg 8.2e-8 on 1.1e3, interchange residue 35.31712 on both, α^cell_xx 75.500243777 vs 75.500243779)`,
covariant leg and interchange residue alike; the BIG-BOX limit of the H₃ doublet against the
molecular open-shell analytic `β` — deviation `2.550e-2` at 20 bohr → `7.195e-3` at
30 bohr; the H₃ doublet chain (`[3,1,1]`, periodic along `x`) non-vacuous at `|β| = 9.569004e1 (β_xxx = −95.69, covariant leg 167.2, α^cell_xx 16.35)`,
Kleinman symmetric to machine precision, interchange residue `1.9e-22 relative` reported.

**Gates.** `cargo check --all-targets` and `--features python` under `-D warnings`, clippy on the
library, `dfpt::field_beta::tests::` 5/5, `dfpt::field_beta_unrestricted::tests::` 3/3, the
registry census, the Python selection (20 passed — the periodic-beta parity on the polar LiH chain, wiring, stubs, attributes, registry), the default-tier CLI matrix (26355 invocations, 0 contract breaks, every documented refusal reached; 229 new `--periodic-beta` invocations).

### The magneto-optical (Faraday / Kerr) response — the magneto-optical response lands on all three surfaces, oracle named for the spinor dynamic polarizability

**The object** (`spin::magneto_optical`, theory §33.7 written before the code): `α^{MO}_{ab,k}(ω)`, the
`a↔b`-odd part of `∂α_ab(ω)/∂λ_k` on a collinear open-shell reference — the antisymmetric dynamic
polarizability that carries the Faraday rotation and the magneto-optical Kerr effect, to first
order in the spin–orbit coupling (`½[α_ab − α_ba] = i α^{MO} λ`). By the quasienergy
Hellmann–Feynman theorem in the static parameter `λ` it is one contraction,
`α^{MO}_{ab,k} = −Σ_σ s_σ Tr(Λ^k A^{(ab),σ})`, with `A^{(ab),σ}` the antisymmetric part of the DC
second-order density bilinear in the complex amplitudes `F_a(−ω)F_b(ω)`. That object is exactly
what the crate's `Z`-only dynamic legs (`β(ω)`, `γ(ω)`) drop identically: it is bilinear in
`Z = (X+Y)/2` and the odd half `D = (X−Y)/2 = ωΔ⁻¹Z` of the Casida response, which the second
Casida row gives in closed form under the crate's frozen TD convention `A − B = Δ` (no
anti-Hermitian exchange in the dynamic response — the static magnetic sector's `K_anti` is a
different Hamiltonian, theory open 15.8(a), and MOKE, a dynamic property, inherits the TD one).
The Fourier bookkeeping (products pair a leg with the other leg's conjugate at the same
frequency) then makes the whole antisymmetric DC sector algebraic — the `ZZ` and `DD` terms cancel
in every antisymmetric part, the `vv` and `oo` blocks are `−(Z_aD_bᵀ + D_aZ_bᵀ − Z_bD_aᵀ − D_bZ_aᵀ)`
and its `oo` twin, and the `vo` block is the `a↔b`-antisymmetrized commutator of the field Fock
with the odd amplitude divided by the gap, because `K` of an antisymmetric density and the odd
part of the pair kernel both vanish in the TD convention. No second-order solve.

**The pieces.** `response::dynamic_polarizability::unrestricted_dynamic_legs` exposes what the
paired UHF solve already had — `Z^σ_κ` per channel, `δP^σ(Z)`, and the full first-order field Fock
`𝔉^σ_κ = C^σᵀ(h_κ + K^σ[δP(Z)])C^σ` with the coupled kernel of both channels' densities inside —
and `magneto_optical_response(generated, options, zeta, omegas, dynamic, config)` builds `D`, the
three blocks, `Λ^k` in each channel's MO basis and the contraction, per frequency, after the same
resonance test `α(ω)` makes (every `ω` against the lowest UHF-RPA root before any solve). Surfaces:
`--moke W1[,W2,...]` with `--uhf N` and a `ζ` source; `magneto_optical(numbers, positions, omegas,
zeta=, provenance=, model=, near_resonance_window=)` returning a list of dicts (`tensor` 3×3×3 as
`[F][F][spin]`, `vector` the Faraday/Kerr pseudo-vector `½ε_abc α_ab` per spin axis, `scale`,
`antisymmetry_defect`, `lowest_excitation`, the design §2.2 report); `get_magneto_optical(atoms,
omegas=, zeta=, ...)`; registry row `magneto-optical` wired; a CLI-matrix flag and a parity test.
Every surface says not yet ORACLE-GATED and names the oracle.

**What was measured** (water cation `²B₁`, `ζ_O = 2e-3` on every `l ≥ 1` shell, `ω = 0.02` Eh
below `ω₁ = 0.128292` Eh): exactly `0.0` at `ω = 0` (`D = 0` bit for bit); `max |α^{MO}| =
2.664805e-4`; the `a↔b` antisymmetry MEASURED on the assembled tensor `1.3e-17` (never imposed);
Exactly linear in `ζ` (`0.0 exactly` on the scale — the λ leg is a Hellmann–Feynman index and nothing
else carries `ζ`); rotation covariance on all three indices `6.9e-18` on the scale; the `O(ω)`
law on the ladder `ω, ω/2, ω/4` — `α^{MO}/ω = −1.3324022685e-2 → −1.3051711247e-2 → −1.2985189516e-2` on the pivot
`α^{MO}_{xy,z}`, Richardson ratio **4.094** (the correction is `O(ω²)` from `Z(ω)`, as
§33.7.5 predicts). Refused by name: a closed shell, an unrestricted `N_α = N_β`, a frequency at or
above `ω₁`. On the methyl radical the CLI prints `max |α^{MO}| = 1.978796e-5` at `0.02` Eh and
`3.995610e-5` at `0.04` Eh (`ω₁ = 0.306421` Eh).

**What is not claimed.** The physics gate — the one independent route — is the antisymmetric part
of `α(ω)` on the spin-orbit coupling in the spinor Fock spinor reference at finite `±ζ`, differenced in `ζ` with Richardson
arbitration. That needs the dynamic polarizability of a complex spinor state (the paired Casida
solve over `2N` spinor orbitals with complex `X, Y`, the field operator `h ⊗ 1_spin`, the kernel on
the real part of the spin-summed density), which does not exist. the magneto-optical response ships the closed form
with its structural gates and names that oracle as the acceptance condition of The spinor dynamic polarizability; the
Rust docs, the CLI printout, the Python docstrings, `docs/api.md`, `docs/cli.md`, the design notes and the
theory all say so in the same words. Also omitted by name: the relativistic mass and diamagnetic
gauge corrections, second-order SOC, nuclear and local-field terms, and the bulk conversion to a
rotation angle.

**Gates.** `cargo check --all-targets` and `--features python` under `-D warnings`, clippy on the
library, `tests/spin_orbit_magneto_optical.rs` 3/3, the registry census, the Python selection
(21 passed — parity on the methyl doublet at 0 and 0.02 Eh, wiring, stubs, attributes, registry), the default-tier CLI matrix (26126 invocations, 0 contract breaks, every documented refusal reached; 228 new `--moke` invocations).

### The open-shell Cotton–Mouton effect (open-shell Cotton-Mouton) and the magnetoelectric response (the magnetoelectric response)

**The collinear open shell, per spin channel** (`magnetic::cotton_mouton_uhf`, theory §33.5;
`cotton_mouton_hypermagnetizability` now dispatches on the reference, so `--cotton-mouton --uhf N`,
`cotton_mouton(..., uhf=N)` and `get_cotton_mouton` on a radical return `η` instead of the open-shell Cotton-Mouton
refusal). The closed-shell assembly of §33.2–33.4 is restricted-specific in exactly three places
and nowhere else, and that is what was changed: (1) every propagator, `U`, `ε_o` and `C(·)Cᵀ` is
the channel's own with `f = 1`, on the two UCPHF propagators the field legs are solved on; (2) the
PAIR-LOCAL kernels couple the channels (charge and AES on `δP^α + δP^β`, the spin sector on the
difference — `ucphf_analytic_kernel_apply_sectors` with `PairLocalOnly`, and the same split of the
unrestricted third-order kernel, `unrestricted_g_bilinear_sectors`) while the exchange kernels run
per channel at that channel's density with the open-shell weight 2 (the same 2 the finite-`B` UHF
Hamiltonian applies) and the OFX `λ(q)` chain takes the total Mulliken response; (3) every row is
`Σ_σ` of the closed-shell row and the gauge-invariant energy-weighted density is `W^σ = P^σF^σP^σ`.
The pieces: a two-block anti-Hermitian sector (`UnrestrictedImaginarySector`; the channels
decouple there, so one solve serves both), the mixed pair split into prepare/solve/finish over an
`AntiHermitianKernel` trait so one construction serves both references (`f_max` in the closed
form `W = (1/f_max)P𝔉P`), the frozen second-order Fock per channel with the coupled kernel image
(`FrozenSecondOrderFock` holds one block per channel and `trace_against` sums), the field second
order on the open-shell frozen-kernel engine pair solve with the field zeros in the frozen slot, and the channel-summed
rows of `mixed_magnetic_field_pairs_unrestricted`.

**What decided it.** The CLOSED-SHELL limit: water converged `force_unrestricted` (`N_α = N_β`)
through the per-spin assembly against the restricted one, two code paths that share no assembly —
every one of the fifteen fourth-order rows agrees to `≤ 1.2e-11` relative, `E^{(BBF)}` to `3.9e-16`
on `1.2e-4`, and `η` to `1.0e-11` on all 20 compared components (anisotropy `−8.7085594409e-5` on
both). Then the oracle on a genuine doublet, the water cation: the open-shell `E^{(BBF)}` against
the Richardson-arbitrated field difference of the unrestricted `χ` (`6.3e-8` relative, ratio
3.988) and the full `η` against its second field difference — all 20 components above 1e-2 of the
scale (`8.8e-3`, ten times water's) within **9.6e-7** relative (worst at `η_xxxx`,
`−8.1598087263e-4` vs `−8.1598008853e-4`, pivot ratio 3.995), `Δη = −7.9891742840e-4` vs
`−7.9891705474e-4` (`4.7e-7`). Beside them, on the doublet, every identity the closed shell
carries, measured on the channel sums: pairing `1.5e-16`, index symmetries `7.6e-17` / `2.0e-20`,
`E^{(BBF)}` α↔β symmetry `6.5e-19` on `5.5e-4`, the multiplier closed form `2.7e-15`, the field
`W` closed form `7.4e-12`, the chain affinity `7.9e-14` and self-adjointness `1.2e-16`, the
exchange homogeneity `1.1e-14`, and the first-order equations of every leg as handed in (field
`9.8e-15`, magnetic `1.3e-15`, a new measurement on the report). Non-vacuity: the two channels'
mixed densities differ by `9.1e-2` on `8.5e-2`, and the cation's `η` is not the neutral's.

**Two measurements changed two diagnostics.** The multiplier ROW-FORM gap read `2.46` on the
doublet with every first-order equation holding to `1e-14` — the algebra was re-derived and the
two forms must agree — and localising it per pair and channel found five β-channel multipliers
that are symmetry zeros at `1e-18` (with the `oo` block of their second-order Fock equally zero): a
ratio of two rounding-sized numbers. The gap is now read against the size of the terms the two
forms are built from — `Φ̃`, `𝔽^F Ũ^B`, `G U^F` — as well as the multiplier (the closed-shell
numbers are unchanged; the doublet's read `2.3e-15`). And the exchange charge
chain's affinity check refused the methyl radical from the CLI at `8.4e-9` "nonlinearity" — a
chain `1e-8` of its kernel judged against a fixed `1e-9`; the two-point difference carries the
rounding of the kernel evaluations, `~ε·|K|`, so the tolerance is now the larger of `1e-9` and
that rounding floor read on the chain's own scale (water's `4e-12` unchanged). The matrix then
found the same fixture's field along its normal: a charge response that is exactly zero by D3h
and comes back at `1e-9` of the charges from the CLI's default SCF — under the old `1e-12`
structural-zero floor, so a chain `8.7e-8` of its kernel was built from SCF noise and its two
readings differed by `2.3e-5`. Two floors now: a charge response below `1e-9` of the charges
is the structural zero it is (a genuine unit-field response is `1e-2` or more), and a chain
below `1e-6` of its kernel — which cannot move any row above the oracle floors — is kept as read
with no affinity claimed.

**The linear magnetoelectric response** (`spin::magnetoelectric`, `--magnetoelectric`,
`gxtb_native.magnetoelectric`, `get_magnetoelectric`; registry row `magnetoelectric`):
`α^{ME}_{ab,k} = ∂μ_a/∂B_b = −E^{(F_a, B_b, λ_k)}`, the electric dipole a magnetic field induces on a
collinear open-shell reference to first order in the spin–orbit coupling. A real reference has no
`E^{(F,B)}` (time reversal), so the effect first appears at first order in `ζ`, and by `2n+1` with
the pair on `(B, F)` and `λ` as the Hellmann–Feynman index every frozen term vanishes (`H_SO` is
on-site, hence unphased, and field-free): the tensor is one contraction of the per-spin mixed
second-order density of open-shell Cotton-Mouton with `Im(ζ L_k/2)` — `−Tr(Λ^k A^{(BF),α}) + Tr(Λ^k A^{(BF),β})` — the
`g`-tensor's contraction with the mixed pair in place of the first-order density, exactly linear
in `ζ`. Included: the coupled response to `B` and `F` and their mixed second order; omitted and
said on every surface: the relativistic mass and diamagnetic gauge corrections, every second-order
spin–orbit term, every nuclear contribution. Gates: the oracle — the Richardson-arbitrated
electric-field derivative of the `g`-tensor's own contraction on the finite-field UHF state — on
the water cation reproduces the largest component to **7.2e-10** relative (ratio 4.011,
`α^{ME}_{xx,z} = +1.8117729341e-4`, `max |α^{ME}| = 1.811773e-4`); O₂ `³Σ_g⁻` gives a structural
zero (`≤ 8e-20`, `F` odd under inversion); the tensor is linear in `ζ` to `0.0 exactly (bit for bit: the λ leg is a Hellmann–Feynman index and nothing else carries ζ)` and
covariant under a rigid rotation on all three indices to `4.3e-18 on 1.8e-4`; a closed shell and an
unrestricted singlet are refused by name. Parity on the methyl doublet with the closed-shell
refusal; the CLI matrix's `--magnetoelectric` alone refuses before any SCF (`ζ` required) and on
a closed shell after it.

### The open-shell excited-state Hessian is right — one line, found by halving

The `excited_hessian` requirement was: some excited-state Hessians
were suspected of being computed incorrectly. The suspect was the collinear open-shell
(UHF-TDA) arm, refused by name since the previous revision because it disagreed with the Richardson difference
of its own shipped gradient by 26 % (1.953e-1 on 7.467e-1, h-independently). It now agrees to
4.489e-8 on 7.612e-1 (worst |ratio − 4| 0.090), with a permutation asymmetry of 5.4e-12 where it
had 7.174e-2, a translational sum rule of 1.7e-12 and `ω^b` against the Z-vector gradient at
1.0e-12; `excited_state_hessian` returns it on every surface (`--td-hessian K` with `--uhf N`,
`excitations(hessian_state=K)`, `get_excitations(hessian_state=K)`), the registry row `td-hessian`
unchanged because the entry point is. Open-shell higher roots and open-shell RPA stay typed
refusals under `the excited-state Hessian: UHF` (the latter because the UHF-RPA gradient is refused).

**How it was found**, because the method is the deliverable next time. The theory note of 09-21
asked for "the UHF Lagrangian exposed from `response::gradient` rather than duplicated in a test";
`UhfExcitedGradientPieces` now carries `Y^σ`, `T^σ`, `Z^σ_s`, `W^σ` and the three pieces of the
gradient, and three oracles difference them along `R_b` with Richardson arbitration. (i) groups
(`uhf_hessian_groups_against_the_richardson_difference_of_the_shipped_gradient_pieces`, a default
gate now asserting all three): Fock 2.08e-1 on 1.86, Pulay 3.5e-2 on 0.91, coupling 4.6e-9 —
two wrong groups, the out-of-plane columns worst. (ii) halves
(`uhf_hessian_halves_against_finite_differences_of_the_shipped_objects`, kept as an explicit
diagnostic): each wrong group split into the half that differentiates the operator
(`⟨Y, dF_R⟩`, `−⟨W, dS_R⟩` — 1e-10 and 1e-14, exact) and the half that differentiates the
DENSITY-LIKE object (`⟨dY, F_R⟩`, `−⟨dW, S_R⟩` — wrong). (iii) `dY` split into `T` and `Z`:
`⟨dT, F_R⟩` carried the largest defect (0.19 on 0.15). That pins one line of (20.4-UHF): the
rotation term of `δ_b T` was assembled as `U X̃ + X̃ Uᵀ` with the amplitude embedding — the pattern of
the `D`-type rotation just below it, where `D` is linear in `X` — instead of `U T̃ + T̃ Uᵀ` with `T̃`
itself, which is what the closed-shell arm does. Because `δT` feeds `K[δT]`, `Q^b`, the multiplier
vector and `W^b`, all three density-response halves were wrong at once while every operator half was
exact: the group oracle could say where but not which line, the halves oracle could. After the fix
the groups read 6.7e-8 / 2.3e-8 / 4.6e-9 and every half ≤ 3e-8. The full gate's bounds were never
relaxed; its `#[ignore]` reason, which carried the red measurement, is gone with the red.

**Surfaces.** `HessianBreakdown` gains `fock_t_moved` and `fock_z_moved` (the `T`/`Z` split of
`fock_geometry_moved`, open-shell arm); the CLI matrix's open-shell row moves from "refused" to a
Result in the Casida matrix, and the two refusals that remain (RPA, higher roots) get their own
documented rows and probes; `docs/api.md`, `docs/cli.md` and theory §20.6 say what is in scope.

### The Cotton–Mouton constant, the electronic g-tensor, and the merged trunk's parity debt paid

**The scalar a Cotton–Mouton experiment reports** (`magnetic::cotton_mouton::cotton_mouton_constant`,
`--cotton-mouton-temperature T`, `cotton_mouton(temperature=)`, `get_cotton_mouton(temperature=)`).
The molar constant in the Buckingham–Pople form `_mC = (2πN_A/27)[Δη + (2/(15kT))Δ(αχ)]`,
`Δ(αχ) = ½Σ_ab(3α_abχ_ab − α_aaχ_bb)`, derived here as the orientational Boltzmann average of the
field-induced polarizability anisotropy rather than transcribed: the two isotropic contractions are
gated against an exact `SO(3)` product quadrature (8 × 4 × 8 Euler points, exact to degree four in
the rotation entries — the reason it is exact is written down) on random tensors with the symmetries
of `α`, `χ` and `η` (`1e-13`), and the unit chain `a₀³/B_au²` reproduces the published single-atom
gas constant `k_CM = 6.18381e-14/T` to five digits (`6.18386e-14`; the sixth is the CODATA vintage).
On water: `Δη = -1.1653007704e-4 a.u.`, the Langevin term `-8.0378099645e-3` a.u. at 298.15 K (it dominates by
two orders of magnitude, as it must on a molecule), `_mC = -3.065012e-23 cm³ G⁻² mol⁻¹`; a rigid rotation of
the molecule moves the scalar by `2.8e-14` relative, and the Langevin term is exactly `1/T`. No
default temperature on any surface — the Langevin term is the temperature dependence.

**The electronic g-tensor, the g-tensor** (`spin::g_tensor::g_tensor`, `--g-tensor`,
`gxtb_native.g_tensor`, `get_g_tensor`; registry row `g-tensor`). `g = g_e 1 + Δg` with
`Δg_lk = (2/S) E^{(B_l, λ_k)}`, the coupled orbital-Zeeman / spin–orbit cross term of a collinear
open-shell reference: by `2n+1` the mixed second derivative is one contraction of the per-spin
London first-order density of the magnetizability (now exposed inside the crate by
`susceptibility::unrestricted_magnetic_first_order`, the same solve `χ` runs) with `Im(ζ L_k/2)`
read off the spin blocks of `H_SO` — no frozen cross term (`H_SO` carries no London phase, `S` no
`ζ`), so `Δg` is exactly linear in `ζ`. Included: OZ/SOC, coupled. Omitted, and said on every
surface: the relativistic mass and diamagnetic gauge corrections. Gated on NH `³Σ⁻`: the parallel
shift is a structural zero (`L_z` cannot excite a `Σ` state at first order; measured at `1e-74`
against a perpendicular shift of `+4.0675377952e-5`), the perpendicular pair degenerate, rotation covariance
`1.8e-19 on 4.1e-5` and translation invariance `2.4e-19` (GIAO on the `B` leg, on-site `L` on the `λ` leg),
and the oracle — `∂⟨H_SO⟩/∂B` on the finite-`B` London-UHF state, Richardson-arbitrated — reproduces
the contraction: analytic `+4.0675377952e-5` vs `+4.0675376067e-5` (ratio `4.015`, gap `1.9e-12 (4.6e-8 relative)`). A
closed shell is refused by name; `ζ` as for `--spin-orbit`.

**The merged trunk's parity debt.** The first run of the Python parity gate on the merged trunk found
Sixteen Wired rows with no parity assertion and no exemption (`test_every_wired_feature_is_claimed`
was red on the merge, not on either branch): default-budget parity tests now cover
`magnetizability`, `stability`, `unrestricted`, `td-hessian`, `elastic-fd`, `effective-mass`,
`boltzmann-transport`, `wannier-flow` and `quantum-hall`, and `@slow` ones with cost statements cover
`toec-analytic`, `christoffel`, `crystal-ir`, `electron-phonon`, `electrostriction`, `piezo-higher`
and `quasi-harmonic`; the five rows are claimed too. The magnon parity asserted a
residual above the cancellation floor (it sits at the floor, `6.7e-13`, which is the expected
result); the Cotton–Mouton wiring test still asserted the Cotton-Mouton hypermagnetizability refusal. Both fixed. The Python selection (parity, wiring, stubs, attributes) is green after three further fixture corrections the runs demanded: the hydrogen chain of the transport parity at the Rust gate's spacing (its 4.8-bohr family was not closed), the `g`-tensor parity's D3h degeneracy at the fixture's own six-decimal precision, and the radical magnetizability wiring test's electron count (g-xTB is valence-only: CH3 has 4 + 3 electrons, not 5 + 4). Two wrapper defects found on the way: `magnetizability(numbers, positions)` defaulted to `uhf = 1` (now `0`, as every molecular entry point), and `boltzmann_transport`'s wrapper passed its temperatures POSITIONALLY into a helper whose fifth positional slot is `params` (now by name; `berry_curvature_dipole` had copied the pattern).

**The CLI matrix caught a NaN.** `--anisotropy` on a closed-shell fixture printed `NaN` for the moment
deviation: a closed-shell singlet has no moment to orient. It is refused by name now
(`needs a SPIN-POLARIZED reference`, the same needle `--g-tensor` uses), and `moment_deviation` is
`Option<f64>` / `None` on every surface where the relaxed moment collapsed — a typed absence, never a
NaN. The default-tier matrix runs 25670 invocations with 0 contract breaks and every documented refusal reached (one new probe for the three-way `--berry-dipole-mu` + `--berry-dipole-doping`).

**Three lints the merged trunk carried**: the excited-gradient pieces struct is `pub` (its fields are read
by the open-shell Hessian oracle), two quartic-force call sites passed `&mut` where `&` suffices, and a
`Copy` provenance was cloned. Both compile surfaces and `clippy --lib` are clean under `-D warnings`.

**The open-shell excited-Hessian oracle, per group (measurement).** The per-group oracle (the Richardson difference of the shipped gradient pieces) gave: coupling 4.6e-9 on 0.19 (exact), Fock 2.08e-1 on 1.86 and Pulay 3.5e-2 on 0.91, the out-of-plane columns worst (up to 100 %). A second oracle then split each wrong group into the half that differentiates the operator (`<Y, dF_R>`, `-<W, dS_R>`: 1e-10 and 1e-14, exact) and the half that differentiates the DENSITY-LIKE object (`<dY, F_R>`, `-<dW, S_R>`: wrong), and a third split `dY` into its `T` and `Z` parts -- and `<dT, F_R>` was the largest defect (0.19 on 0.15 in column 2). That pinned one line: the rotation of `T` used the amplitude `X` (`U X + X U^T`, the D-type pattern, where `D` is linear in `X`) instead of `T` itself (`U T + T U^T`); because `delta T` feeds `K[delta T]`, `Q^b`, the multiplier vector and `W^b`, all three density-response halves were wrong at once. Fixed; the oracles are re-run in the next change and the public refusal is retired only when the full Richardson gate closes.

**DMI mirror rule, the numbers the wave-106 text was waiting for.** D1(+y) = -1.507589724e-5, D1(-y) = +1.507589724e-5 Eh/cell, sum 3.0e-19 (4 cells, zeta = 4e-3)

### The Berry curvature dipole lands on all three surfaces

`dfpt::berry_dipole::{berry_curvature_dipole, berry_dipole_report}`, `--berry-dipole N1 N2 N3
--berry-dipole-temperature T [--berry-dipole-mesh M] [--berry-dipole-doping D | --berry-dipole-mu MU]
[--berry-dipole-unshifted]`, `gxtb_native.berry_curvature_dipole`, `get_berry_curvature_dipole`;
registry row `berry-dipole`.

**The object.** `D_ab = Σ_n ∫[dk] f_0 ∂_a Ω^n_b = −Σ_n ∫[dk] (∂f/∂ε) v^a_n Ω^n_b` (Sodemann–Fu), the
intrinsic time-reversal-even second-order Hall coefficient: a PSEUDOTENSOR (zero under inversion,
only `D_xy = −D_yx` in polar `C_4v`, no trace under any mirror) and a FERMI-SURFACE quantity (zero in
a gapped crystal at `T → 0`), so the driver takes a temperature and a filling exactly as the
Boltzmann transport does and the neutral filling of an insulator comes back zero with
`active_states = 0` and a warning that says why. The second-order Hall conductivity needs a
relaxation time no ground state supplies, so `D` (1/bohr) is reported and `χ_abc` is not.

**How.** The velocity is the exact band-energy gradient of `d/dk`; the curvature is a
Fukui–Hatsugai–Suzuki plaquette flux with the crate's `S(k, k+b)` link and AO-position phases — but
taken through the band group a band belongs to. The first version followed single bands and refused
wherever a link modulus dropped below its floor, which on a polar crystal was everywhere along one
axis: bands that actually swap weight across any mesh link (`|⟨u_n|S|u_m⟩|² > BERRY_DIPOLE_MIX =
0.25`, a quarter of the weight) are now united into one group, the group's `D × D` links are
unitarized (polar decomposition) and its Wilson loop `W` is well conditioned where one band is not,
and the abelian flux of band `n` is recovered (to second order in the step) from the non-abelian
objects through `ω_n = Θ_nn − i[Φ̄_a, Φ̄_b]_nn`, `Θ = −i log W`, `Φ_a = −i log U_a` — the continuum
identity `Ω_n = F_nn + i[A_a, A_b]_nn` written in the crate's Chern-number sign convention, with the
plaquette's parallel edges transported to one corner and averaged. The threshold is a measurement,
not a guess: at `1e-2` the `[σ, σ*]` pair of H₂ became a group and its commutator term — second
order, not exact — left `6e-6` on a centrosymmetric dipole that the exact abelian singleton link
makes zero, so bands that merely mix a little across a step stay on their own exact links and only
bands that swap are grouped. The matrix logarithm of a unitary is taken on its normal eigenbasis (a
degenerate `sin` split on the `cos`), and both it and the polar decomposition are unit-tested
against their inverses. A group of one band is the scalar plaquette phase of `chern_number`; the
plaquette flux is centred on the plaquette, so the curvature at a mesh point is the mean of the four
plaquettes around it, and the three plane fluxes are solved for the Cartesian vector through
`F_ab = Ω·(b_a × b_b)`. The mesh is half-shifted off Γ by default so no mesh point sits on a
symmetry line. The Fermi window and the chemical potential are `boltzmann`'s own.

**The fixture had to be found.** The transport gate's H₆ octahedron, whose `T_1u` triplet straddles
the Fermi level, has bands degenerate along the fourfold axes; a plaquette pierced by such a nodal
line carries a flux of order `π` whatever the mesh (measured at `0.75–2.99 π` on 6–24 meshes) and the
centrosymmetric `D` came out `7e-3` instead of zero — the lattice flux is the curvature only while
the phases stay well inside `(−π, π]`, which is now a warning with that number in it
(`BERRY_DIPOLE_PHASE_WARNING = 0.5 π`). A `LiH` in a 7-bohr box has lithium bands 0.5 Eh wide that
overlap the σ band (the group `[0..5]` leaked across every link, `0.43` deficit). The gates run on a
Diatomic in A 10-BOHR box, hole-doped by `0.5 e/cell` so the Fermi level sits inside the lowest
σ-bonding band, which the molecular σ/σ* gap isolates from every other: its abelian curvature is
smooth and a mesh resolves it. `H₂` centred in the box is centrosymmetric (`D_4h`), `LiH` along `z`
is polar `C_4v`, `LiH` along a generic axis is chiral `C_1`; one `[2, 2, 2]` supercell SCF per
fixture (that family is closed on a 10-bohr box), 300 K (`kT = 9.5e-4 Eh`, the width of the narrow
σ band).

**Gates** (`tests/berry_dipole.rs`): the centrosymmetric H₂ crystal carries `max |D| = 1.6e-18 /bohr (H2 in the box, every plaquette flux 3e-17 pi)` with states inside
the window; the polar `C_4v` LiH crystal keeps only `D_xy = −D_yx = +1.9675014e-5 /bohr (LiH along z in a 10-bohr box, [2,2,2], 300 K, 1.5 e/cell, 8^3 mesh)` with every forbidden
component below `2.5e-18 (1.3e-13 relative)` of it; a rigid 90° rotation gives `R D Rᵀ` to `7.0e-18 on 8.7e-6 (8e-13 relative)`;
on the chiral fixture the mesh ladder 6 → 12 → 24 goes `|D(6) - D(12)| = 2.0e-4 -> |D(12) - D(24)| = 9.7e-5 (ratio 2.1) on a 3.6e-4 scale` and the pseudoscalar trace,
which no symmetry forbids there, is `3.2e-8 on 3.6e-4 (9e-5)` of the tensor; a molecule, `kT = 0` and a
two-division mesh are typed refusals, and the report path agrees with the channel path bit for bit.
Every gate asserts the plaquette phases stay below `0.25 π` and the lowest band is a singleton group
(the exact abelian link), so a fixture whose bands cross cannot pass by accident. Parity on the
helium box (a structural zero, asserted as one).

### The Dzyaloshinskii–Moriya energy and the magnetic anisotropy land on the same operator, and the spin spiral reaches the surfaces

**The Dzyaloshinskii-Moriya interaction.** `spin::spin_orbit_scf::dzyaloshinskii_moriya` returns the
ODD-in-`q_s` part `½[E(+q_s) − E(−q_s)]` per cell of the spin–orbit energy of a
commensurate lab-frame spiral, in two routes that are kept apart because
they mean different things. **First order** (the deliverable): `⟨H_SO⟩` on the
Projected spiral states converged without `H_SO` — the spiral is an exact
symmetry sector there, the projection is exact, and the result is exactly
linear in `ζ` (the standard first-order treatment of spin–orbit coupling on a
spin spiral). **Self-consistent** (a reported companion): the unconstrained
spinor SCF with `H_SO` in its Fock — `H_SO` breaks the spiral's symmetry, so a
projection would impose a symmetry the Hamiltonian no longer has; whether the
unconstrained SCF stayed near the spiral is measured (`spiral_residual`) and
reported as `self_consistent_in_sector`. The spiral driver
(`lab_frame_spiral_run`) learned to carry a constant spinor operator and to
hand back its converged state; `external = None` is the public routes bit for
bit.

Measured on a carbon chain with one pendant hydrogen per cell (`C–H` units
along `x`, hydrogens on one side: no inversion centre; a planar spiral about
`z`, one turn over the torus): the reference odd part without `H_SO` is
`+0.000e0` (the structural zero, measured); on 8 cells `E₁(+q) = −2.0575e-4`
and `E₁(−q) = +2.0575e-4` Eh/cell at `ζ = 4e-3`, so `E_DM = −2.0575e-4` with the
even part exactly zero, and **`D₁(2ζ)/D₁(ζ) = 2.000000000000`**; the
unconstrained SCF left the spiral (residual 1.5 at `|m| = 1.04`) and did not
converge within its budget, which is what the flag is for. **Moriya's mirror
rule as a sign**: the chain with its hydrogens on the `−y` side is the
`σ_y` image of the `+y` chain, `D_z` flips under that mirror and the planar
spiral maps onto the reversed one, so `E_DM(q)` of the mirrored chain is
exactly `−E_DM(q)` of the original — gated on 4 cells: D1(+y) = -1.507589724e-5, D1(-y) = +1.507589724e-5 Eh/cell, sum 3.0e-19 (4 cells, zeta = 4e-3) (The
first fixture tried for the symmetry statement, a straight monatomic boron
chain, has the inversion centres and the mirrors that make `⟨H_SO⟩` on the
spiral vanish outright — measured `E₁ = ±6e-20` — so its `D = 0` tests
nothing; the mirror pair does.) The `dzyaloshinskii_moriya_vector` stub is
gone; the one refusal left is `q_s = 0`, which has no odd part.

**Magnetic anisotropy.** `spin::spin_orbit_scf::magnetic_anisotropy` over a list of moment
directions: the collinear reference rotated to each axis, one spinor
diagonalization with `H_SO` and the Aufbau band-energy difference (the force
theorem: the NON-self-consistent second order), beside the unconstrained
self-consistent spinor SCF from the same rotated guess, whose moment is free
to turn and is reported (`moment_deviation`). Measured on the NH `³Σ⁻`
triplet: the reference band energy is axis-independent to `1.8e-15` (SU(2));
`E(x) = E(y)` exactly and `E(z)` differs (the zero-field splitting); both
anisotropies are second order in `ζ` (ratios **3.992** and **3.968** on
doubling); and the self-consistent anisotropy is **3.0 times** the
force-theorem one (`−6.14e-5` against `−2.01e-5` Eh at `ζ = 4e-3`), constant
between `ζ` and `2ζ` — the relaxation of the spin density under `H_SO` is not
a small correction in this model. So the self-consistent energies are the
deliverable where the moment stayed on the requested axis (it did on the
molecular axis and the perpendiculars, deviation `0.0`; it turned on the
diagonal, `0.14` rad, and that run is reported unconverged rather than
asserted), and the force theorem is the estimate beside them. The docs say
this in these words; an earlier draft called the force theorem the
deliverable, and the measurement corrected it.

**Surfaces.** `--spin-spiral F1,F2,F3 --spiral-factors N1 N2 N3 [--spiral-cone DEG]`
(the run replicates the primitive cell into its torus and converges it at
Γ; `q_s` as fractions of the primitive reciprocal lattice, commensurability
checked), `[--dmi]` and `--anisotropy "x,y,z;..."`, each with the `ζ` sources
of `--spin-orbit`; `gxtb_native.spin_spiral / dmi / magnetic_anisotropy`
and `GxTB.get_spin_spiral / get_dmi / get_magnetic_anisotropy`. The registry
row `lab-frame-spin-spiral` goes from NotWired to wired (its reason had
already said "what remains for a surface is wiring only"; census 12 → 11), and
`dmi` / `magnetic-anisotropy` are new wired rows. The CLI matrix carries the
five flags and their six refusals, and the parity tests walk the hydrogen
chain (an empty `H_SO`, so the DMI is an exact zero on both routes — the
plumbing and the structural zeros, not a number) and the methyl radical.

### Spin–orbit coupling reaches the Fock matrix — spin-orbit coupling in the spinor Fock lands on all three surfaces

the angular spin-orbit operator had built `L⃗·S⃗` on one shell and made `ζ` a required input; nothing put
the operator into a Hamiltonian. `spin::spin_orbit_scf` now builds
`H_SO = Σ_A Σ_{l ≥ 1} ζ_{Z_A,l} L⃗_{A,l}·S⃗` on the AO ⊗ spin basis from the real
shells of a converged SCC potential (`αα = +½ζ L_z`, `ββ = −½ζ L_z`,
`αβ = ½ζ (L_x − i L_y)`, `βα = ½ζ (L_x + i L_y)`, in the `m = −l…l` real-harmonic
order the angular spin-orbit operator rotation gate pinned) and hands it to the spinor SCF as a
Constant spinor operator through the seam the magnon finite-field oracle
already used — added to the spinor Fock at every cycle, its energy added to
the electronic energy. `H_SO` is one-electron and density-independent, so
that seam is the Fock wiring, not an approximation of it. The spin–orbit
energy is `E_el(ζ) − E_el(0)` between two spinor SCFs on one code path (a
zero-`ζ` spinor SCF is the reference; the production restricted energy
differs from it in the last bits and is not used).

**Gated on the production SCF, not on an isolated block** (`tests/spin_orbit_fock.rs`, 6/6):
the operator is Hermitian to 0.0 and exactly shell-local (HCl: 10 AOs, two
`l ≥ 1` shells, both on chlorine — hydrogen carries only an `s` shell in this
basis, which is how the gate corrected the author); **a full shell is inert
and its levels obey the Landé rule** (neon: `E(ζ) − E(0) = +0.000e0`,
`⟨H_SO⟩ = −3.5e-19`, the six `p` spinor levels split 2 at `−ζ` and 4 at `+ζ/2`
with worst deviation `2.0e-11` Eh at `ζ = 2e-3`); **the energy of a real
reference is second order in `ζ`** (HCl: the first-order term is exactly zero,
`L_z` being imaginary against a real density; the shift is `−3.451e-5` Eh at
`ζ = 4e-3` and `−1.373e-4` at `8e-3`, ratio **3.979** against 4, and the relaxed
`⟨H_SO⟩/shift = 1.995` against 2); `ζ ≡ 0` reproduces the zero-field spinor
SCF bit for bit (2 / 2 cycles); a missing `ζ` refuses per element naming
`Z = 35`; a rigid rotation of HCl moves `E(ζ)` by `1.8e-15` and the shift by
`4.4e-15`.

**Surfaces.** `--spin-orbit (--soc-zeta PATH | --soc-model unscreened-hydrogenic)`,
`gxtb_native.spin_orbit(zeta={(Z, l): ζ}, provenance=..., model=...)`,
`GxTB.get_spin_orbit(...)`. `ζ` stays a required input with no default: a
table needs its `# provenance:` line (read before any SCF, printed first on
every surface), both or neither source is refused before the SCF, and the
hydrogenic model refuses by name any empty polarization shell whose
principal number it cannot assign — the second row's empty `d`, which the CLI
matrix reaches on water and the radical. The result carries the first-order
term, the relaxation, `⟨H_SO⟩` at the converged density and the spinor levels
beside the zero-`ζ` ones. The registry row `spin-orbit` is `WIRED`.

**The merged trunk's CLI matrix had never been run.** 38 invocations broke
its contract, none of them from this change: three needles had gone stale when
messages were rewritten in merged worktrees (`--molden`, `--response-save`,
the periodic `--td-state` gradient, whose message now carries the measured
3.3e-2 reason for the refusal), and five refusals had never been documented
(the effective mass and the Wannier flow on a molecule, a named spin channel
of a closed-shell reference, and the two Pauli-susceptibility refusals — a
k stack and an unrestricted reference). And `gxtb_native` had no wrapper
for `pauli_susceptibility`, so `get_pauli_susceptibility` raised
`AttributeError` on the merged trunk; it and `spin_orbit` are listed now, and
the `cotton_mouton` wrapper's docstring stops calling it a refusal.

### `beta(-w_sigma; w1, w2)` reaches all three surfaces — the last NLO row is wired, and the CLI matrix loses six rows a merge had doubled

The frequency-dependent first hyperpolarizability, which the NLO merge had
landed in the library (`response::dynamic_beta`) and the census had
registered as `NotWired` because "how does a flag spell a frequency triple"
was an open surface question, is now on `--beta`, `gxtb_native.hyperpolarizability`
and `GxTB.get_hyperpolarizability` — answered the way `gamma` had already
answered it one order up. The static entry points gain `process=` /
`--beta-process static|shg|eope|or|sfg|dfg` with the frequency magnitudes
(`--beta-omega W[,W2]`, `omega=`, `omega_2=`); the process fixes the signs;
the static arguments are the static route (open shells, `--nn`, solvation and
a finite field included, bit for bit and in the same three solves), and a
named process is the `2n+1` assembly on three FIRST-ORDER paired legs per
`|w|` group with no second-order pair — six solves for shg / eope / or, nine
for sfg / dfg, closed shell only (open-shell dynamic response), every leg tested against the
lowest RPA excitation before any solve. `damping` is the damped dynamic response deferral
for every process, before any SCF. A named process without its frequency, a
static request carrying one, one frequency where sfg / dfg need two or two
where shg needs one, are all refused before the SCF with the same words on
every surface; `test_dynamic_beta_parity` walks the static route, five such
refusals, the damping deferral and SHG at `w = 0.03` on both surfaces.

The result dict spells the static and the finite-frequency cases in one
shape (`process`, `label`, `input_frequencies`, `omega_sigma`,
`leg_frequencies`, `lowest_excitation`, `resonance_margin`), and keeps the
three permutation numbers apart because they mean three things: the full
6-permutation residual is `permutation_asymmetry` (an error bar) at static
arguments and `kleinman_dispersion` (a dispersion measure, with
`permutation_asymmetry` deliberately absent) at finite frequency; the
input-leg swap `intrinsic_asymmetry` is the gate; the output-leg swap
`overall_permutation_residual` is measured, with `overall_comparisons` saying
whether the arguments gave anything to compare — SHG, the electro-optic
effect and optical rectification never do, and the test asserts the count is
zero rather than reading a vacuous zero as a pass. The CLI prints the same
three with the difference spelled out, as `--gamma` does. The registry row
moves to `WIRED` and the NotWired census to 12.

**The CLI matrix had six rows a merge had doubled without a conflict
marker** — `--gamma`, `--td-triplet` and `--multipole-rank` in `FLAGS`, and
three `--gamma` refusals in `EXPECTED` — the pattern the development record's
merge-duplication note describes. A duplicated needle is a row `classify`
can never reach (it takes the first match), and a duplicated flag row runs
the flag twice under two classifications. The richer copy of each is kept;
the scan that found them (every `name:` and `needle:` literal counted) is
what the dedup was decided by, not a reading of the diff.

### The Cotton–Mouton hypermagnetizability computes — the Cotton-Mouton hypermagnetizability lands, and the gate finds three things on the way

`--cotton-mouton`, `gxtb_native.cotton_mouton` and `get_cotton_mouton` return
`η_{αβγδ} = −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ` and its anisotropy instead of a typed refusal.
The assembly is analytic and has the structure of theory §6.1 — the
first-order-only rows with every second-order density its `_UU` block, plus
the three pairing terms `ρ` of §6.3 written out for legs that carry a metric
(`S^{(B)} = iΣ`), every `i` tracked and divided out — with the exchange charge
chain `λ(q)` included exactly and consistently in the four places it enters.
Every row is kept on `MixedPairReport::fourth_order` so the oracle comparison
names the row that is wrong when one is.

**Measured on water**, against the second field difference of the analytic
`χ` (Richardson over three steps, pivot ratio 3.9997): all 20 components above
1e-2 of the tensor's scale agree to **2.706e-6 relative** at worst; the three
components the oracle test pins to 1.549e-7, 1.757e-7 and 1.058e-9;
`Δη = −8.7085594409e-5` against `−8.7085592570e-5` (2.1e-8), the pinned
`−8.708559e-5` to every printed digit. Beside it, five identities that share
no objects with the oracle, all at machine precision: the pairing identity
`ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` 8.0e-17, `W^{(FF)}` from the multiplier
against the gauge-invariant `½PFP` 3.1e-12, the charge chain's affinity in the
shell charges 3.8e-12, `dK_anti/dq` self-adjoint 1.5e-15, and both index
symmetries of the assembled tensor, 2.2e-17 and 1.7e-19 — the last two being
measurements of the hand-derived signs, since several rows are asymmetric
term by term. The result carries them (`pairing_asymmetry`,
`index_symmetry_magnetic`, `index_symmetry_field`,
`charge_chain_nonlinearity`) and every surface prints them beside `η`.

**The third derivative was taken first**, `E^{(BBF)} = −∂χ/∂F` against the
first field difference of `χ` (7.263e-8), and it is what found theory §33.4
missing a term: with the six listed entries it was 26.95 % low against a
converged oracle, three of the six are asymmetric in the magnetic indices
yet their sum was symmetric to 3e-16, so the absent term had to be symmetric
— `+Tr(F^{(BB)}_frozen P^{(F)})`, the object built one commit earlier.

**What the fourth-order gate found.** (1) The first assembly put the full
`P^{(FF)}` and the solved `A^{(BF)}` into the explicit rows with no `ρ`: 50–65 %
low. (2) With §6.1's structure the pairing identity read 5e-17 while the
oracle was still 1.5e-3 off — a consistent-omission artefact. The exchange
charge chain enters the mixed sector in four places (`g[P^B, P^F]` in the
mixed pair's right-hand side, which the Cotton-Mouton mixed pair had only bounded with a probe; the
charge slot of `F^{(B)}_P[P^F]`; the two explicit rows; the same contractions
inside both `ρ`), the identity is blind to a chain omitted everywhere and sees
one included on one side only (5e-4), and with all four in it returns to
8e-17 and the oracle closes. The chain is affine (`λ_ij = λ0_ij(1 − ½(q_i kq_i
+ q_j kq_j))`, the only charge-dependent input, the exchange Fock linear in
it), so each piece is an exact two-point identity on the charge slot — the
argument `ExchangeSlots` makes on the metric slot — with the affinity measured
at twice the displacement and a switching `λ(q)` refused by name; `h[iA, iA,
P^F, P^F]` is then a certified zero. (3) The first-order `(B, q)` cross term
is measured identically zero: the OFX onsite terms carry no metric. (4)
`g^{(B)}[P^B, P^F, P^F]` and `⟨P^F, F^{(BB)}_P[P^F]⟩` need the PAIR-LOCAL third-order
kernel (`restricted_g_bilinear_sectors(PairLocalOnly)`, new): the exchange
sees `B` through the metric slot, not the Mulliken phase, and the full `g`
traced against `A ∘ θ` put it through the phase — 9.1e-4 on `η_yyzz`, a
component the three first gated were blind to by symmetry. (5) §33.2's
"small" for the chain rows measured 1e-4 to 1e-3 of `η`: an argument the
measurement corrected.

Also in this change: `MixedFieldMagneticPair` publishes `W̃^{(BF)}`,
`frozen_and_first_order` (two rows of the term tables in one operator) and
`charge_chain`, and its charge-chain bound became the term; the Cotton-Mouton mixed pair gate is
unchanged at 9.322e-8. The one refusal left is the collinear open shell, open-shell Cotton-Mouton,
by name. The release gate runs under `cargo nextest`.

### CPCM-X stops factorizing the same matrix once per atom — a 3.24x single point, bit for bit

**A CPCM-X gradient factorized one `n × n` matrix `nat` times.** `cpcmx::fixed_gradient` evaluates the whole CPCM-X chain once per atom, seeding a
different `Jet<3,1,4>` direction each pass, and `JetLinearSolve::solve`
rebuilt and LU-factorized the value matrix `A_0` on every one of them. A Jet
carries its base point in the degree-0 coefficient and the seed in every
coefficient above it, so `A_0` is bit-identical across all `nat` passes: those
were `nat` identical `O(n³)` factorizations of one matrix. Measured on benzene
(12 atoms, `--cpcmx water`, self-consistent, shipped `DEFAULT_SASA_GRID = 230`)
that single LU was **66.5 % of the entire single point**, and the base-point
`σ` beside it — also value-only, also repeated `nat` times — a further ~8 %.

**Now it is factorized once.** `JetLinearSolve` gained `factor` and
`solve_with`; `solve` is exactly the two in sequence, so the other five call
sites are unchanged. `cpcm::JetSurfaceValueCache` carries the LU and the
base-point `σ` from `fixed_gradient` down through `energy_jet_cached` →
`conductor_surface_jet_cached` → `surface_charge_jet_at_factor_cached`. The
per-seed half is untouched by construction: the Jet cavity operator, the
order-by-order back-solves, the SMD surface and the restoring free energy all
read the coefficients above degree 0, which is what the seed changes.

**Measured, two alternating before/after repetitions on one box with the
loadavg quoted per run.** Benzene falls from **11.56 s at loadavg 7.31 and
10.92 s at 5.91** to **3.42 s at 6.33 and 3.37 s at 5.15** — a **3.24–3.38x**
single point, a saving of **70.4 % and 69.1 %** against a prediction of ~69 %.
The load-immune half is the call counts, and they are exactly the predicted
ones: `jet.linear.lu_factor` **12 → 1**, `solvation.cpcm.jet_base_sigma`
**12 → 1**, `solvation.cpcm.dense_operator` **15 → 4**, while
`jet.linear.back_solve` stays at 12 and `solvation.cpcm.jet_cavity_operator`
stays at 12. Peak RSS is unchanged (128.3 → 125.9 MB). **The grid was not
touched and no accuracy was traded**; the printed total is
`-232.218619137217` Eh in all four runs and the CPCM-X provenance block still
prints in full.

**Gated bitwise, not to a tolerance.** `f64` addition is not associative, so a
small difference would be the signature of a changed summation or pivoting
order rather than acceptable noise; `f64::to_bits` also catches a `-0.0` that
became `+0.0`. `the_shared_gradient_moves_no_bits_*` compares every component
of `fixed_gradient`'s output against the per-seed route on water at grids 110
and 230 and on a six-atom mixed-element solute (36 components, **zero moved
bits**, lengths and a non-vacuity floor asserted first);
`a_shared_value_cache_moves_no_bits_in_the_surface_charge_jet` compares 6800
Taylor coefficients across five seeds and asserts the cache is filled before
each reuse; `a_shared_factorization_moves_no_bits` gates `factor` +
`solve_with` against `solve`. `bitparity_snapshots` stays 5/5. The cache is
also keyed on the `O(nat)` value inputs it is a function of and empties itself
when they move, so a cache carried to the wrong base point costs time and not
correctness. design §12 (CPCM-X performance) carries the full measurement.

### A seven-crystal PBC sweep against experiment — two routing bugs found and fixed, and the Γ-only claim in design §12 (the heavy-gate backlog) entry 3 refuted by measurement

Seven crystals of seven structure types (rock salt NaCl, diamond Si, zincblende
GaAs, fluorite CaF₂, wurtzite ZnO, fcc Al, layered graphite) were run under PBC
with the wired periodic properties and compared against experiment, with every
deviation given an explicit BUG-or-MODEL-LIMITATION verdict. Two of them were
bugs and are fixed here; the third finding is a normative claim that measurement
refutes.

**Fixed — `--elastic-moduli` took a different elastic route from `--elastic`,
and neither surface said so.** `elastic::moduli::elastic_moduli_report` called
`elastic::elastic_constants` unconditionally — the finite-difference stress
cross gate `B_IJ = ∂σ_I/∂ε_J`, 12 stress SCFs — while `--elastic` and
`--christoffel` had been on the analytic `2n+1` energy second derivative
`C_IJ = (1/V) ∂²E/∂ε_I∂ε_J` since design §7 (strain response). Measured on the Γ-only 2-atom
NaCl cell at `a = 5.6 Å` (base stress `−25.5 GPa`), a single
`--elastic --elastic-moduli` run printed the analytic tensor
(`C11 58.463`, `C12 99.404`, `C44 +1.198` GPa, interchange asymmetry
`8.674e-19` Eh/bohr³) and then, four lines later, a Born stability verdict
belonging to the finite-difference tensor (`B11 58.534`, `B12 124.851`,
`B44 −11.542` GPa, symmetry deviation `5.241e-13`) — including a shear
Instability the energy Hessian does not have. That `B ≠ C` away from a
stress-free reference was already gated
(`tests/elastic.rs::the_fd_route_is_the_analytic_tensor_plus_the_closed_form_stress_terms`,
`B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J`); what was missing was the routing and
the label. `elastic_moduli_report` now selects the route exactly as
`christoffel_report` does, names it on a `source:` line and in a new
`ElasticModuliReport::route` / `result["route"]`, honours `--elastic-fd` and the
new `finite_difference=` kwarg, warns when the reference carries a base stress
above `1e-3` of `max |C|` (the Born criteria are a statement about an
Unstressed reference), and no longer prints a "strain step" the analytic route
does not have. Gate: `tests/elastic_moduli_route.rs` — the default tensor is
Bitwise the analytic one and the `finite_difference` tensor bitwise the cross
gate's, each `route` names itself, and the two verdicts must stay resolvably
apart on the stressed He cell or the fixture no longer gates the routing.

**Fixed — the ground-state report printed a length-gauge dipole for a cell.**
`CalculationResult::dipole` was filled unconditionally with the home-cell sum
`Σ_A q_A r_A + Σ_A μ_A`, printed as `dipole_au = …` in a.u. And Debye directly
under the energy, returned as `result["dipole"]` and converted into ASE's
`results["dipole"]` (what `atoms.get_dipole_moment()` reads). Under PBC the
position operator is `i ∂/∂k`: translating one basis atom by a lattice vector
maps the crystal onto itself and changes that sum. Measured on rock-salt NaCl at
`a = 5.6 Å` — Cl at `a/2(1,1,1)` gives `|μ| = 8.460008` a.u. (21.503196 D) and
Cl at `a/2(1,1,1) − a₁` gives `4.884388` a.u. (12.414876 D), a factor `√3`,
while the total energy agrees to all twelve printed digits
(`−622.499456566967` Eh) and the pressure to every digit of `25.480301` GPa.
The rest of the crate already took the other position (`response` zeroes the
length-gauge transition moments under PBC and reports the velocity gauge;
`--multipole-gradient` and `magnetic::ecd` refuse a cell by name). The field is
now `Option<[f64; 3]>`, `None` for any cell; the CLI prints one line naming
`--berry-polarization`, `--born-charges` and the slab stack report instead of a
number; the native surface returns `None`; ASE omits the key so
`get_dipole_moment()` raises its own `PropertyNotImplementedError`; and an NN
training run with `dipole_weight > 0` on a periodic frame is a typed refusal
rather than a fit to a lattice-gauge artefact. Gate:
`tests/periodic_dipole_gauge.rs` — a molecule still reports its dipole, a cell
reports `None`, the energy is gauge invariant to `≤1e-9` Eh, and the raw
home-cell sum is rebuilt from the Mulliken charges and asserted to move, so the
fixture keeps demonstrating why the field is `None`.

**Refuted — `--kpoints` does reach the Γ-only stress path.** design §12 (the heavy-gate backlog)
entry 3 records "the fix is a BvK supercell; `--kpoints` does not reach the
Γ-only stress path, so it is not a flag". The `--kpoints` arm replaces the
molecule with the explicit BvK supercell before any property driver runs, and
the measurement is unambiguous: rock-salt NaCl at `a = 5.6 Å` has
`p = +25.480301` GPa at Γ, `−1.872635` GPa at `--kpoints 2 2 2` (16 atoms) and
`−3.811281` GPa at `3 3 3` (54 atoms), with `E`/primitive cell
`−622.499457 → −622.619509 → −622.627758` Eh, and a second sequence at the
experimental `a = 5.6402 Å` agreeing (`+23.369159 → −2.173744 → −3.757914` GPa).
The two lattice constants also give an independent check on the analytic stress
itself: the energy secant `−ΔE/ΔV` over them, which uses no strain virial,
matches the mean of the two analytic `σ` endpoints to **0.079 % at `1 1 1`,
0.208 % at `2 2 2` and 0.005 % at `3 3 3`** — the residual shrinking as the mesh
converges, which is what a secant of a flattening `E(V)` must do. The entry is
rewritten with both sequences, that cross-check, the corrected (analytic-route)
Born eigenvalues and the measured cost of the supercell that converges it. The refuted clause is kept struck
through in place rather than deleted (design §12 (the heavy-gate backlog) entry 3, sub-entries 3a–3d),
so the reasoning that produced it is not re-derived.

**Verification status of this change.** Both new gates
(`tests/elastic_moduli_route.rs`, `tests/periodic_dipole_gauge.rs`) are
WRITTEN-NOT-VERIFIED: the build host became unavailable (after a
`gxtb-rs` OOM kill at `anon-rss 6216880 kB` on a 12 GB VM) and the Windows
fallback cannot build (application-control `os error 4551` on a build-script
executable in a freshly created target directory), and the round was
instructed to stop compiling. Every number quoted above was measured on the CLI
with the pre-fix binary and is reproduced inside the gate text; the gates
themselves must be run before merge. The seven-crystal comparison against
experiment is partial for the same reason and is bounded explicitly in design §12
The heavy-gate backlog entry 6, which lists what was measured, what was not, and the cost model to
plan the rest from.

### Finite q in the generalized adapter, the NMR spectrum, the dM/dR surface, and the compliance audit's first six findings

**Added — finite `q` in `dfpt::generalized`.** The spectral propagator carries
two band spaces instead of one: a bra space (rows, at `k+q`), a ket space
(columns, at `k`) and the transfer it was built for, so
`δρ_mn(k+q,k) = [f_n(k) − f_m(k+q)] V_mn / [z − (ε_m(k+q) − ε_n(k))]`.
`SpectralHierarchy::sector` now matches the summed source transfer against the
propagator's own rather than demanding `q = 0`; answering a finite-q request
with the uniform propagator would report the `q = 0` response under a
finite-momentum name. Three properties are gated rather than assumed: the
`q = 0` path is BIT-IDENTICAL to the previous uniform code (all four
frequency × constraint combinations, `to_bits` equality), the finite-q response
of a 1D tight-binding chain reproduces the Lindhard sum written out
independently in the test (relative agreement < 1e-12 at `q/2π` = 1/8, 1/4,
1/2), and a finite-q response is not Hermitian — asserted, not symmetrized,
because the partner of `δρ_{mn}(k+q,k)` lives in the `q → −q` block. The
particle-number correction is skipped at finite `q` because it is identically
zero there (a uniform `μ` shift couples only to the uniform density), and
`is_uniform()` is decided by the content so a pair built at zero transfer still
receives it. design §20.3's `Response<Density, v(q)>` cell moves from
`Unreachable` to `Implemented`.

**Added — `--nmr-spectrum`, `--nmr-broadening`, `--nmr-reference`.**
`--nmr-shielding` printed tensors and nothing plotted them. The spectrum file
follows the `--ir-spectrum` house style with the three differences NMR forces:
the line shape is **Lorentzian** (an NMR line is the Fourier transform of an
exponentially decaying FID) so the width is an **FWHM**, not a Gaussian σ; the
axis is the **absolute shielding σ** unless `--nmr-reference EL=SIGMA_PPM` is
given, because a chemical shift needs a reference computed at the same level
and a literature TMS number would silently mix two levels of theory; and a
reference given for any element is required for every element present, since
one abscissa cannot carry δ for one element and σ for another. The intensity is
one unit-area line per nucleus and the header says that it is not an
experimental intensity.

**Added — `--multipole-gradient N` and `--multipole-gradient-convention`.**
`multipole::molecular_multipole_gradient` had a Rust entry point, a Python
binding and an ASE method, and no CLI flag — which is also why
`tests/cli_matrix.rs` carried a documented refusal (`dM/dR: closed shell only`)
that no command line could reach. The block is referred to the centre of mass
like the printed multipole block, and reports the translational sum rule as a
residual against its analytic value `n·sym[ê_a ⊗ M^(n−1)]` rather than against
zero, which only the rank-1 moment of a neutral system satisfies.

**Fixed — the molecular multipole and its gradient answered for a periodic
cell.** Measured: `--multipole-gradient 1` on a 7 Å cell exited 0 and printed a
`dM/dR` block whose value depended on where the atoms sat in the cell. `Σ q rⁿ`
is built from the position operator, which has no well-defined matrix elements
on the Born–von-Kármán torus. Both entry points now refuse in the library, so
the Python and ASE surfaces inherit the refusal, and the message names the
periodic observables (`--berry-polarization`, `--born-charges`).

**Fixed — the periodic Γ analytic Hessian reported
finite-difference-fed results as `Provenance::Analytic`.** Under PBC
`hessian::fock_geometry` injects the two cell-preserving central-difference
`F_R` rows of the AES sector (FD-inventory item the periodic AES F_R), and `relaxed_total`'s two
report builders read the provenance from the CPSCF report alone. Measured: a
periodic cell with AES live returned `Analytic` with an empty warning list. Both
builders now apply the same rule `response::cubic_force` and `dfpt::dynmat_q`
already apply to this exact ingredient, and the two gates that asserted the
relabelled verdict now assert the correct one.

**Fixed — two meta-gates were red at head.**
`error::not_implemented_stage_audit` listed two modules that no longer construct
a typed deferral — `anharmonic/mod.rs` and `magnetic/j_coupling.rs`, the second
hidden behind the first because the assert stops at the first stale entry — and
missed five modules that do (`elastic/mod.rs`, `nn/train.rs`,
`solvation/{cosmors,cpcmx_post,smd}.rs`);
`jet::kink_audit` had four genericized CPCM-X modules outside its `SOURCES`, so
their branch points were audited by nothing.

**Fixed — three coverage cells claimed more than their entry
points deliver.** The magnon cell declared `Commensurate × Periodic` and
`Implemented` while `spin::magnon::magnon_susceptibility` refuses every
periodic state (noncollinear g-xTB) and every `q ≠ 0` molecular one: split into the
molecular Γ row that is implemented and the periodic row that is refused by
name. The J-coupling cell named a function whose only in-crate mention was the
registry's own compile-time reference — the CLI, Python and ASE all reach
`spin::coupling::fermi_contact_couplings`. And nothing connected
`coverage.rs` to `features.rs`, so a cell could claim `python+ase` with no
surface: two assertions now do, and the five library-only cells (the Hall
conductivity among them) have the §11c rows that make them visible to the
wiring census.

**Fixed (F8, F9, F10) — three smaller honesty gaps.** `train_cli_main` was
registered on the Python module and absent from the stub, and the signature
gate structurally could not see it (it compares only functions carrying a
`#[pyo3(signature)]`): stubbed, plus a new gate that scrapes the REGISTRATION
list. The one bare `#[ignore]` in the tree now carries its reason and cost like
the other twenty-four. Five tests returned green when the parameter tree was
missing — two of them real finite-difference gates that would have asserted
nothing — and now `.expect("parameters")`.

**Fixed (second compliance audit) — the periodic excited-state
gradient had no library refusal, and the route it stands on is 3.3 % wrong
under PBC.** Measured by the auditor: `excited_state_gradient` on a periodic
cell returned A number, while the CLI and Python each refused with their own
string. The streamed `F_R` contraction it uses passes
`include_aes_sector = false`, which skips the branch that injects the
cell-preserving the periodic AES F_R finite-difference AES rows, and then adds the molecular
home-cell AES with no cell test — 3.3e-2 relative against the materialized
route, against 6.6e-15 molecular. Both now refuse in the library
(`response::gradient::periodic_excited_gradient_deferral`, the excited-state Hessian; the
streamed contraction, periodic F_R streaming), the two surfaces return the library's
typed refusal, and the entry point's rustdoc no longer claims the only
remaining refusals are the open-shell RPA gradient and a research flag.

**Fixed — `SpectralPropagator` answered a `FixedNumber` request in
the GRAND-CANONICAL ensemble.** `uniform` was decided by `transfer == [0,0,0]`,
so an UMKLAPP transfer (`q = G`, an integer in fractional coordinates, where
`ε(k+G) = ε(k)`) counted as finite-q and the particle-number correction was
dropped: measured bit-identical to `FixedChemicalPotential`, i.e. 100 % of the
term. The same happened at zero transfer when one band energy differed by a
single ulp, because `bra == ket` is bitwise. `q` is now reduced modulo `G`, and
`q ≡ 0` with UNEQUAL band spaces is refused by name — there the correction is
neither zero (that argument needs `q ≠ 0`) nor computable (two band windows
share no diagonal).

**Fixed — the CPCM-X stable softplus returned the wrong sign
derivative at exactly zero.** `x.max_f64(0.0) + (−x.abs()).exp().ln_1p()` looks
like one C^∞ function and is not, for a Jet: `abs` returns `self` at 0
(slope +1) while `max_f64` returns the constant (slope 0), so the two
half-kinks add and the first derivative came back as `−1/2` where the logistic
says `+1/2` (measured; the value was right, which is why nothing noticed).
Rewritten as `(x + |x|)/2 + ln(1 + e^{−|x|})`, where both halves read the same
`abs` branch: on either branch it is `ln(1 + e^x)` as a function of `x`, so
every Taylor coefficient is right at every order. The hinge this smooths is a
difference of two charges, so exactly zero is what a symmetric pair gives. The
allow-list reason written earlier the same day — which asserted the two kinks
"cancel exactly" — was wrong and is replaced; the `carbon^1.3` reason now says
that its guard is zero-derivative to first order only (`d²/dc²` diverges).

**Fixed — `dP/dR` reported `Analytic` on a periodic cell built from
the periodic AES F_R finite-difference rows.** The same defect as the Γ-Hessian provenance fix above, on a second entry point,
and this one is production-reachable: `phonon::nac::model_born_charges` calls
`density_geometry_derivatives_for` on a BvK supercell, so `Z_model`, the LO–to
term and `static_dielectric_tensor(BornSource::Model)` all stood on the FD rows
without saying so. Fixed at the type: `ResponseReport` gains
`inherited_fd_step`, `provenance()` honours it, and every consumer of the
report inherits the accurate label. (`ModelBornCharges` still carries no
provenance field; the warning reaches the user through the report's sink, and
the field is a follow-up.)

**Fixed — the coverage registry's compile-time block missed the entry
the F5 fix introduced** (`response::raman::analytic_raman_tensor`), so a rename
would have been caught only by coincidence. The gate's own limitation — it
tests the surfaces leg and not "does this entry point accept the axes the cell
declares", which is what These was — is now recorded on the gate.

**Fixed — three stale `cli_matrix::EXPECTED` entries.** The failure assert runs
before the staleness assert, so every earlier run stopped at the undocumented
refusal and the staleness list had never been read. `--td-full/--td-triplet
require --td N` appeared twice and `classify` takes the first match, so the
second row could never be hit; the per-q open-shell DFPT guard is fronted by
`dP/dR is closed-shell only` (measured) and now lives in the table's
documentation instead of the table, because a CLI contract cannot carry an
entry no command line reaches.
### The `3N` factor comes off the ACP derivative family, bit-identically

**The rank-2 outer product, implemented** (`integrals::aux_build::AcpProjectorDerivativePieces`,
opt-in via `GeneratedScfOptions::acp_projector_derivative_pieces` / `DIAG_ACP_PIECES=1`).
design §12 (response caching and streaming (iv)) rejected atom-major staging because "the q-vSZP basis
response makes every pair contribute to every component — an atom-major pass
is `N×` the work". The first half is true; the second does not follow. In
`build_projector_rows` the response is `derivs[c] += s_dq(c)·B_dq +
s_dcn(c)·B_dcn`, and the two blocks do not depend on `c` at all — the
component enters through two scalars. A rank-2 dependence is replayed by
scaling a stored block, not by recomputing an integral, so the integrals are
still evaluated exactly once. Storage goes from `3N·nproj·nao` to
`5·nproj·nao`: `0.6·nat`, 58× at 96 atoms and 600× at a thousand.

**It is bit-identical by construction, not by tolerance.** `write_spec_block`
replays the original scatter in the original order (shells in shell order,
direct before response, each row-major), so for a fixed component it performs
exactly the `+=` sequence the expansion performed; `contract` accumulates the
projectors' disjoint, ascending row bands into one running scalar per adjoint,
which is the order `Matrix::trace_product` walks the expansion in. The
zero-scalar skip is reproduced deliberately (`-0.0 + 0.0` is `+0.0`). The
Materialized route now goes through the same replay, so the two cannot drift.
Both molecular consumers reduce to one primitive, so `calculator::assembly`
forms both adjoints and contracts once, applying the legs in their original
order. Under a cell the pieces are per (shell, image), because the expansion
scatters image by image.

**Gated, and the status stated precisely.** `tests/acp_derivative_pieces.rs`
asserts zero moved bits on a water dimer, an LiF chain (so the projector set
carries `l ≥ 1`) and a periodic cell — deliberately not the ≤1e-12 exception
Response caching and streaming(iv)'s streamed gradient is. On LINUX the route passed 3/3 with 0 moved
bits of 23/17/14 values, alongside `bitparity_snapshots` 5/5 and
`thread_determinism` 4/4. One later five-line change — skipping
`MaterializeSink::reserve` on the pieces route, because `vec![Matrix::zeros(..);
n]` clones and memcpys every matrix and so touches every page — has passed
`cargo check --all-targets -D warnings` on the WINDOWS toolchain only and is
Not yet certified on Linux.

**What it buys is still unmeasured, and the one number taken is void**: the
96-atom expanded-vs-pieces comparison (1282.4 → 1227.6 MiB) predates the
`reserve` fix, when the reservation still touched the whole expansion on both
routes. The 192-atom row of that run was OOM-KILLED at 6.2 GB anon-RSS, which
is missing rather than failed. **The result that does stand is that the
technique generalizes**: `integrals::basis::build_overlap_matrices` has the
identical structure at rank four, and the `3N·nao²` families there — raw and
scaled overlap, `H0`, the H0 anisotropy, `ofx_lambda` — are where the memory
actually is. ACP is the proof that the replay can be bit-identical.

Also recorded, needing no compiler: design §12 (NN-xTB performance) now says what the radial
MLP's 87.2 % is made of (per-edge, per-layer `Mlp::forward`; 5 allocations per
call, ~106 000 per 192-atom forward pass; a cache clone performed even on the
`predict` path that discards it; the harmonics and Bessel features are not
recomputed, so the fix is batching and not caching), and design §12 (the load-contamination checklist) is a
standing list of which measurements on this shared machine are load-robust and
which are upper bounds awaiting a retake.

### The thread-pool ceiling, a pair-batch budget that was not binding, and the first profile the NN-xTB network has ever appeared in

Two targets: the basic energy/gradient path that every other feature stands
on, and the NN-xTB network, which no survey had ever measured because every
one of them profiled `gxtb-rs energy` and `--nn` is opt-in. **Both landed
changes are bit-identical and both were gated rather than asserted**
(`tests/bitparity_snapshots.rs` 5/5, `tests/thread_determinism.rs` 4/4, plus
the printed total quoted to the last digit on every measurement row). The box
was shared with three other contributors for the whole session, so every timing
carries its `/proc/loadavg` and the load-immune quantities — page-fault
counts, call counts and printed digits — carry the claims.

**The measurement that reframes the memory wall: at 192 atoms the default path
is SWAP-BOUND on an 11 GB box, and the wall clock there measures the pager.**
Same fixture, same binary, `/usr/bin/time -v`: default 384.89 s wall / 398.17 s
CPU / 7612 MiB peak with **546 190 major page faults**; `DIAG_NO_GRADIENT=1`
9.23 s / 39.31 s / 371 MiB with **3**. Major faults are a count, not a
duration, which is why they settle this where a wall time under load could
not. Both were taken with 7.8 GB of the box's 11.7 GB free; a
major-fault count is a property of the run and of the free memory around it, so
the pair is quoted together. The attribution inverts when the run fits: `calculator.calculate` is 61 %
of the run at 192 atoms and **5 % at 96**, and `calculator.unified_exchange`
reads 74.66 s at 192 against **0.072 s at 96** — a factor of 1038 for a 2×
size step, which is paging and not an `O(N³)` term coming into view. Recorded
in design §12 (the scaling survey) as a correction to how that section's own numbers must be read.

**So the `O(N³)` tail's ACP memo is the final derivative-buffer
build, and the diagonalization is now confirmed not worth attacking on the
Default route as well as the energy-only one.** At 96 atoms, `majflt = 0`:
`generate_scf_state` is 8.07 s of 8.52 s (95 %), of which the final buffered
pass is ≈7.0 s — `setup.overlap` ≈1.75 s, `setup.h0_anisotropy` ≈1.17 s,
`setup.acp` ≈0.99 s, the final pass's SCF RE-CONVERGENCE ≈0.97 s,
`aes_mult.derivatives` 0.85 s. **`scf.generalized_eigen` is 0.53 s — 6 %.**

**A measured "this is not the bottleneck", reported as a result**: the serial
`3N` contraction loop in `calculator::assembly`'s unified-exchange leg looked
like the single largest named scope on the default path (19.4 % at 192 atoms)
and was a parallelization candidate. At 96 atoms, in RAM, it is **0.8 %**. It
was left alone.

**`DIAG_NO_GRADIENT=1` is not a free stand-in for the default run.** 96 atoms
`-2445.739584562657` against `-2445.739584561018`; 192 atoms
`-4891.548771902385` against `-4891.548771894916` — `≈7e-13` relative. The
cause is structural: the final buffered pass re-converges the SCF from the
converged density and lands on a slightly different fixed point. Anything
comparing the two routes is comparing two calculations.

**The PAIR-BATCH budget was not binding on the path that has the memory
Problem.** `integrals::basis::build_overlap_matrices` derived its chunk from
`per_pair = 14·block²·8 B` — "the two base blocks plus derivative blocks for
the six components the pair's two atoms move along". That is right only with
the q-vSZP basis response off. With it on — the default, since
`generate_qvszp_scf_state` derives `initial_charge_derivatives` internally —
`accumulate_pair_response` writes `s_dq(c)·B_dq + s_dcn(c)·B_dcn` into every
component whose chain scalar is non-zero, and both the EEQ charge response and
the (uncut) molecular CN derivative are dense over the atoms in range. The
staged count is `2 + 2·ncomp`, so the stated 256 MiB bound was under-enforced
by `(2 + 2·ncomp)/14 ≈ 0.43·nat` — 41× at 96 atoms, and a budget that would
have permitted ~100 GB of live staging at a thousand.
`per_pair` now counts `2 + 2·ncomp` blocks; `ncomp` is already 0 when the
buffers are off, so the no-derivative case needs no branch and keeps its
single-batch behaviour. **Bit-identical by construction, not by tolerance**:
chunks are consecutive slices of `pairs` processed in order and each chunk's
contributions are collected in order, so `add_symmetric_block` is called in
exactly pair order whatever the batch size is. The ACP loop's `per_spec` and
the moment loop's model were audited at the same time and are correct.
Measured at 96 atoms at a fixed 16 threads, so the thread policy below cannot
be confused with it: **peak RSS 1456.3 → 1313.1 MiB (−9.8 %)**, printed total
unchanged to the digit.

**The THREAD-POOL ceiling (design §12 (the thread-pool policy), `src/threads.rs`).** `rayon` sizes
its global pool from `available_parallelism()`, i.e. LOGICAL cpus, which on
this 8-core SMT2 machine is 16 — and 16 was the worst row of the sweep. The scaling survey
measured this but deferred a default because its box was oversubscribed; the
re-measurement, with the load recorded per point, is in the thread-pool policy. There is no
single best count (6, 8 and 10 are within 5 % of each other, and the knee moves
with size and stage), so the policy is a ceiling and not a tuned number:
**never more worker threads than physical cores**, `RAYON_NUM_THREADS` left
entirely alone so an explicit request still wins, and an embedder's existing
global pool respected. Installed from `cli::run_cli` and from the `#[pymodule]`
init. Measured, 96 atoms, default path: **16 threads 10.330 s wall / 50.82 s
CPU; the policy 5.810 s / 26.16 s** — 1.78× wall and 1.94× CPU, with the
printed total `-2445.739584562657` identical at all eight thread counts
measured. At 48 atoms the CPU ratio is 2.35×.

**RETAKEN on a quiet box (min-of-5), because those walls were measured at load
8–18 and a wall under load is an upper bound.** The ruling holds — 16 threads
6.680 → 11.760 s wall and 30.96 → 46.71 s CPU against 8, and the CPU column
still rises monotonically from 8 to 16 — but **one number was badly inflated and
is corrected**: the 1-thread wall was 28.170 s under load and is 15.380 s quiet,
so the 1 → 8 speedup is **2.3×, not 4.4×**. The claim that "6/8/10 are within
5 %" is also corrected: quiet, 6 threads is 13 % worse than 8 and the knee is
8–10. Full table in design §12 (the thread-pool policy).

**The gate that makes that safe was missing and is now there.**
`tests/thread_determinism.rs` covered the periodic pipeline only; the route the
CLI runs by default is the molecular one, and it was covered only indirectly
(`bitparity_snapshots` pins its values, but at whatever pool size the runner
happened to have, so a pool-size dependence would move the baseline and the
recorded file together and never be seen). Two molecular gates were added over
the same pool sizes {1, 2, 3, 7, 16} — a water dimer, and the hydroxyl radical
so the UHF branch, the spin moments and the spin-resolved exchange legs are
covered too.

**NN-xTB, the first attribution (design §12 (NN-xTB performance)).** `src/nn/model.rs` is
instrumented and `tests/nn_cost_probe.rs` is the `#[ignore]`d probe.
`profiler::record_batch` was added for it: a `ProfileScope` costs a mutex and a
map lookup per interval, which is nothing at hundreds of calls and prohibitive at
the millions a per-edge loop sees, so such a loop times itself and reports the
count and the total once. Measured, molecular `faithful`, 192 atoms, 5328
edges: **the radial MLP is 87.2 % of the forward pass** (42 624 evaluations,
2111.8 ms), the Clebsch–Gordan message contraction is 4.4 %, and the neighbour
list plus the spherical harmonics together are **0.07 %**. Four of the five
usual suspects for this architecture are measured not to be costs here — the
CG table is already sparse, the harmonics are already cached on the edge, the
graph is built once per geometry rather than per SCC cycle, and the reverse
pass is cheaper than the forward it inverts. The periodic case has the same
shape and the image enumeration is not a cost.

**And the cost of an `--nn` run is not in the network at all.**
`nn::driver::consistent_calculate` — the route `gxtb-rs energy --nn` takes —
fills the non-analytic columns of `∂E/∂Δp` with a central finite difference
per raw output element, and each probe is a full SCF (`nn::adjoint::energy_at`
→ `calculate_with_generated_scf`). Four of the fifteen implemented classes are
outside `ANALYTIC_CLASSES` — `qvszp_exponent_scale` (AtomShell, `4·nat`),
`cn_covalent_radius`, `eeqbc_chi` and `acp_projector_exponent` (Atom, `nat`
each) — so one single point costs **`2 × 7·nat = 14·nat` full SCF
evaluations**, and the profiler prints the count itself as
`calculator.calculate_with_generated_scf, calls = 1 + 14·nat` — a count, which
load cannot move. Measured, with the untrained checkpoint's exactly-zero shifts
serving as their own control: 6 atoms **1 → 85 calls, 0.09 → 2.14 s**; 24 atoms
**1 → 337 calls, 0.25 → 94.52 s (378×)**, printed totals identical to the last
digit on both pairs. Optimizing the network's own loops would therefore be
optimizing ~0.1 % of an `--nn` run; the radial-MLP batching is worth doing for
Training, and for inference the item is the FD hybrid, whose proper fix is
design §11 (analytic NN parameter adjoints)'s own roadmap (analytic adjoints for the four mechanism-B
classes). One cheaper interim is recorded rather than taken because it is not
bit-identical: `energy_at` inherits `include_derivative_buffers = true`, so
every probe builds the full `3N·nao²` families to read one scalar.
### The energy adjoint stops differencing, and an `--nn` single point costs one SCF

**Measured law: `SCF solves = 1 + 0*nat`**, from the same two-point probe that
measured the old one — 43 solves at `nat = 3` and 57 at `nat = 4` became **1
and 1**. Two points, because one cannot separate a slope from an intercept,
and the probe now asserts the slope is zero as well as the count: a partial
wiring that left one of the four classes on the difference would still look
cheap at `nat = 3` and would show up here as a non-zero slope.

The remedy was unwired rather than missing, exactly as an earlier change recorded.
`adjoint_jet::jet_energy_gradient_from_state` produces `dE/dDp` for the four
classes `finish_hybrid` was differencing, takes an ALREADY-CONVERGED state —
what `finish_hybrid` is holding when it decides to difference — and is gated
against the arbitrated full-SCF difference for every one of those four
(`tests/nn_jet_adjoint.rs`). `train.rs` routed through it; `finish_hybrid` did
not. So this change substitutes a certified route for the difference it was
certified against, rather than introducing a new approximation.

**The conversion from raw network output to parameter is not re-derived here,
and that is deliberate.** The four are mixed — `qvszp_exponent_scale`,
`cn_covalent_radius` and `acp_projector_exponent` are `Multiplicative`,
`eeqbc_chi` is `Additive` — and placing four seeds at once with a uniform
assumption is precisely how `aes_dipole_scale` went wrong two changes ago. That
handling lives inside `adjoint_jet` and is already gated, so what this change
adds is routing, and the routing is gated bitwise against `adjoint_jet`'s own
output, per class, element by element, with the column lengths asserted first.
The layout asymmetry is the reason: `qvszp_exponent_scale` is `AtomShell` with
four slots per atom while the other three are `Atom` with one, which is what
made the old count `7*nat` rather than `4*nat` and is the error no shape check
catches.

**A consumer precondition caught the first attempt**, which is the argument
for reading it rather than assuming: `jet_energy_gradient_from_state` requires
the options to carry the same shift table as the state, because its frozen
functional reads the shifted parameter view through them, and `finish_hybrid`
holds the unshifted base options. It refused by name rather than returning a
plausible wrong column.

Under a periodic cell the four stay on the difference: `adjoint_jet` refuses a
cell by name (its `Direction::Param` seed has no periodic descriptor legs),
while this module's own eleven do support one. That fallback is explicit and
commented rather than a silent zero, and the periodic jet adjoint remains the design notes
§11 periodic NN-xTB's outstanding work.

### `spin_scale` analytic, and all fifteen NN parameter classes now have a closed-form `d2E/dDp dR`

**15 of 15, of the force adjoint `d2E/dDp dR`.** Nothing in
`nn::force_adjoint` falls back to the exact finite difference any more.

**This does not collapse the `--nn` single point, and an earlier draft of this
entry said it did.** That was wrong and is corrected here, by measurement.
`--nn` takes the energy adjoint `dE/dDp`, a different object:
`adjoint_analytic::finish_hybrid` differences every class not in
`ANALYTIC_CLASSES`, which has eleven members, at one full SCF per probe — and
that module does not reference `adjoint_jet` at all. The four left out are
`qvszp_exponent_scale` (AtomShell, `4*nat` slots), `cn_covalent_radius`,
`eeqbc_chi` and `acp_projector_exponent` (Atom, `nat` each): `7*nat` slots,
central-differenced at two probes each, plus the base point.

Measured on the merged trunk through the profiler's call counter
(`the_nn_single_point_scf_count_is_measured_not_assumed`): **43 SCF solves at
nat = 3 and 57 at nat = 4, i.e. exactly `1 + 14*nat`**, unchanged by this
wave. The cost claim belongs to the energy adjoint and is not affected by the
force adjoint being complete.

What would collapse it is sitting one module over, unwired:
`adjoint_jet::jet_energy_gradient_from_state` computes `dE/dDp` for exactly
those four classes and takes an already-converged state — the arguments
`finish_hybrid` already holds. `train.rs` uses that route; `finish_hybrid`
does not. That is the same shape as `spin_scale`: solved in production, not
projected onto the surface that needs it.

**The blocker was wiring, not physics — but it was four surfaces, not one.**
The refusal named "the open-shell density response". Reading the consumers
showed the equation was already solved in production:
`assembly_2np1::nuclear_first_order_legs_unrestricted` builds the per-spin
`F_R^s`, applies the coupled UCPHF kernel and solves through the same unified
solver, and it had four consumers already. Each `FirstOrderLeg` it returns
carries both the rotation `U^{a,s}` and the AO density response `P^{a,s}` —
exactly the two fields a `GeometryResponseColumn` holds. What was missing:

1. the projection from those legs to columns (`geometry_density`);
2. a PER-SPIN column — the total `dP/dR` is `dP_alpha/dR + dP_beta/dR`, and
   summing destroys the `m = P_alpha - P_beta` the spin sector reads, so the
   pair is carried beside the sum rather than reconstructed from it;
3. the OPEN-SHELL Pulay leg. `W = P F P / 2` holds because a doubly occupied
   `P` carries the factor 2; per spin the occupations are 1, so the identity
   is `W_s = P_s F_s P_s` with no half and `W = W_alpha + W_beta`. This is a
   Distinct object from (1) and (2) and would have shown next: the
   restricted check is certified against a measured residual and refuses an
   open shell in its own right. It is now certified the same way, at
   `8.211e-12` on the doublet (corrected: the 9.9e-13 first reported was
   the CLOSED-shell `W = PFP/2` line, read from a log two concurrent runs
   were writing to; the open-shell CPHF max residual is `8.260e-11` and
   charge conservation `1.129e-11`, both inside the 1e-9 gate);
4. the frozen functional driven by per-spin density Jets.

The seed itself is then one factor: `E_spin = 0.5 m^T W m` is linear in `W`
and `W_{ll'} = base_{ll'} * scale_{atom(l)}` on same-atom shell pairs, so the
seeded coupling is `W + t_A (W/scale_A)`, additive and exact at every Jet
order. Additive because the registry declares it so — the rule added in wave
95 after `aes_dipole_scale`.

**The gate is OPEN-SHELL, because a closed-shell gate would prove nothing.**
`m` is identically zero at `P_alpha = P_beta`, so the closed-shell column is
an exact structural zero — now asserted bitwise in the closed-shell gate,
which is the statement that makes a separate open-shell gate necessary. On a
methyl-radical doublet: **48 resolvable (slot, component) pairs, 38 of them
arbitrated against a reference in its O(h^2) regime**, worst relative
`4.379e-5` and that on a component carrying 0.9% of its row at an absolute
residual of `7.2e-14`; the well-resolved components agree at `1e-8` to
`2e-7` with step-halving ratios `3.9959`-`3.9970`.

Components are classified in three states rather than forced through one
tolerance: an asymptotic ratio gets a relative bound, a non-asymptotic one
(measured 2.6-3.5 on the hydrogen slots, whose components run an order below
carbon's and whose differences then agree to their last digits) is compared
Absolutely against the row scale, and the rejection in that branch belongs to
the reference rather than the analytic column. At least ten components must
land in the strict branch or the gate fails as vacuous.

Closed-shell bit-parity held throughout: `bitparity_snapshots` 5/5.

### `hubbard` analytic at both read sites, and the gate catches an analytic column that was wrong

**14 of 15 classes now have an analytic `d2E/dDp dR`.** `spin_scale` alone
remains, refused at the open-shell Pulay leg.

**`hubbard` is the one class with two read sites, and the seed is placed at
both.** The charge hardness `eta_s = U_A S_{A,l} (1 + k_cn(sqrt(CN) - d))`
and the MFX exchange hardness `U^x_s = U_A ps_fock_shell_hubbard(Z_A, l)` are
each homogeneous of degree one in `U_A`, so a per-atom multiplicative seed is
exact at every Jet order — not the `avg_mfx_hardness_deriv_first` shortcut,
which is exact only at the mixed (1,1) term and silently wrong at second
order on a shared seed. Both accessors were read to confirm the
multiplicativity rather than inferred, and a census confirmed there is no
third site. Under `DIAG_MFX_U_DIRECT` the exchange hardness contains no
`U_A` at all, so the seed is inert there.

Unlike `fock_cscale`, the exchange kernel is not linear in its weight — `w`
enters `mfx_offsite_gamma_jet` as `1/w` in the denominator — so the hardness
had to become a genuine Jet, which is what the generic `mfx_shell_weight` /
`avg_mfx_hardness` were for. Every seeded quantity is an `Option`
beside the original `f64` rather than a Jet replacing it, because `Jet / f64`
divides each Taylor coefficient while `Jet / Jet` convolves with the
reciprocal: the two agree in the value slot and not above it, so routing the
unseeded path through the Jet divisor would have moved the derivative
coefficients of every route reading this kernel.

**The `aes_dipole_scale` column was wrong, and running its gate is
what found it.** It was seeded multiplicative, copied from `fock_cscale`,
while the NN registry declares the class `Parameterization::Additive` ("sign
is not fixed"). `force_adjoint_jet` applies a `dp/dx` chain that assumes an
additive class's seed carries the parameter itself and a multiplicative
class's carries the log direction, so all 27 components came out scaled by
`s_A` — measured at exactly `-0.669722779`, which is `pa_aes_dip_scale` for
oxygen, sign included. Now additive; the class is green. This is the third
time in two changes that copying a sibling instead of reading the declaration
that governs it produced a confident wrong answer.

**The full `cargo test --release --lib` was run for the first time in several
changes** (54 minutes, 1686 passed, 12 failed). Every one of those failures had
been invisible to the narrow test selections previous changes were verified
with. Three were this branch's and are fixed: the Route-A refusal probe stood
on `hubbard` after that class was seeded, six numerical guards in
`formula/fock/mod.rs` entered a genericized body when an earlier change made those
kernels generic (allow-listed with their smoothness class — the two `.abs()`
branches test an f64 model parameter and the branches agree analytically, so
they are "not a kink"), and four files from earlier COMMITTED changes
(`dfpt/elph.rs`, `elastic/christoffel.rs`, `elastic/mod.rs`,
`elastic/piezo_higher.rs`) had never been registered in `error.rs` sources,
so their typed-refusal stage literals had gone unaudited since they landed.

### `aes_dipole_scale` is analytic, and the `dS_μ/dCN` alarm was a false alarm

**The finding this change started from was wrong, and establishing that is the
result.** An earlier change refused `aes_dipole_scale` naming
`AesAtomicMultipoles::dipole_kernel_scale` as the blocker, on the evidence
that `response::strain_frozen` calls `.value()` on the Jet CN where it fills
that `Vec<f64>`; it went further and warned that the geometry derivative
`dS_μ/dCN` was therefore silently dropped in the strain builder while its
Cartesian sibling kept it — the shape of a defect this project has hit twice
before.

**Reading the consumer refuted it.** `jet::builder::aes_interaction` rebuilds
`S_μ = 1 + s_A(√(CN+1e-12) − 1e-6)` **as a Jet** from `geometry.cn_h0`
whenever the scale table is passed, term by term on the Jet CN, so the chain
rides every geometry direction the seed carries. The `Vec<f64>` is not the
channel the derivative travels through — it is the zeroth-order ANCHOR of a
guard that rejects multipoles whose CN is not the seed's. Three independent
confirmations: the code path, that guard, and the existing strain gate
`aes_jet_gate2_aes_second_derivatives_match_richardson`, which arbitrates the
chain-active strain seed against a Richardson reference, exercises the mixed
`(R,ε)` cross coefficient, and pins all three negative cases.

The term is large, so this was worth settling rather than assuming:
`dS_μ/dCN = s_A/(2√(CN+1e-12))` with `pa_aes_dip_scale` = 5.786 / 54.166 /
1.372 for the first three elements — O(10) on hydrogen, nowhere near a
structural zero. Every sibling that needs it carries it: the Cartesian
Hessian (`hessian::fock_geometry::aes_potential_geometry_derivative`), the
periodic stress (twice), the frozen AES row, and the strain builder.
**No asymmetry, and no production value is missing the term.**

**`aes_dipole_scale` is now analytic (13 of 15 classes).** The real obstacle
was the `s_A` table one argument over, and it is affine: `S_μ` is affine in
`s_A`, so a Jet table entry is exact at every Jet order rather than a
first-order placement. The seed rides `SeededGeometry::parameters` as
`atom_aes_dipole_scale` — the `fock_cscale` mechanism, so no signature
changes — and the unseeded expression is left byte for byte, so bit-parity
cannot move. Because `JET_FORCE_ADJOINT_CLASSES` is
`SEEDED_PARAM_CLASSES`, the existing exact-difference gate picked the class
up automatically. A frozen-`S_μ` read (`dipole_scales = None`) from a
geometry carrying the seed is now a refusal: freezing the scales freezes the
very parameter, and the column would be zeros with the right shape.

**Convention added** at `nn::force_adjoint::unplaceable_reason`: *a named
blocking object is a FACTUAL claim about the code and must be verified by
reading the code that would carry the derivative, not inferred from the shape
of the call site.* Two successive refusals of this one class named an object
that was not blocking; the convention is written with that as its worked
example. The `hubbard` refusal was corrected under the same rule —
`avg_mfx_hardness`/`mfx_shell_weight` are generic over `Scalar` as of this
wave (the obstacle was never `powf`, which `Scalar` already had: a
`f64: LhsOps<T>` bound makes the compiler read every `f64 * f64` in the body
as `f64 * T`), so what remains is `ExchangeInputs::hardness` carrying the Jet
scalar.

**Two stale reds fixed**, both in `nn::force_adjoint`'s own unit tests and
both invisible to `tests/nn_force_adjoint_jet.rs` — which is what an earlier change was
declared green on: `fock_cscale` was still in the must-refuse list after wave
93 placed it, and the refusal message never contained the
`∂²E_frozen/∂Δp∂R` string that same test asserts.

### `fock_cscale` gets an analytic `∂²E/∂Δp∂R`, and the other three are refused with their blocking object named

the analytic force-loss adjoint left four mechanism-A classes falling back to the exact
difference of the re-converged gradient. All four were attempted; one is
closed and three are blocked by three different things, which is why each
refusal now names its own object instead of sharing a sentence.

**`fock_cscale` is analytic (12 classes of 15 now are).** Its parameter has
exactly one read site and the whole dependence is geometry-free: the BOCORR
kernel `½·coeff·erfc(s(r−r0)/d)` is exactly linear in `coeff`
(`formula::fock::ofx_bocorr::gbocorr_kernel`), and `coeff_AB = ½(c_A + c_B)`
is exactly linear in the two per-atom table entries. So the seeded kernel is
the unit-coefficient kernel times the Jet `½(c_A t_A + c_B t_B)` — exact at
every Jet order, not a first-order Taylor placement. `ExchangeInputs` now
carries the per-atom `c_A` beside the averaged pair coefficient, because the
average alone cannot say which contributor moved. Unseeded, the expression is
the original one term for term: the `Option` is the branch.

**Gated by the existing exact-difference gate**, which iterates
`SEEDED_PARAM_CLASSES` and therefore picked the class up automatically:
`|∂²E/∂Δp∂R|max = 3.362635e-7` (non-vacuous), 27 (slot, component) pairs, each
agreeing with the full-SCF difference of the re-converged gradient at relative
`~1.3e-8` with Richardson ratios **3.9962–3.9966** — the window asserted
before the comparison was believed. Suite verdict: 306 resolvable pairs, worst
relative `1.559e-7`, none above the bound.

**The three refusals, each naming its object:**
- **`hubbard`** — Two read sites, only one Jet-reachable. The charge half is
  the `η_s` site `shell_hubbard` already seeds; but `pa_hubbard_parameter`
  also sits inside the MFX exchange hardness, which reaches
  `exchange_kernels_jet` through `ExchangeInputs::hardness: Vec<f64>` and
  `formula::mfx_shell_weight` / `formula::avg_mfx_hardness`, both `f64 → f64`
  and not generic over the Jet scalar. Placing only the charge half would
  produce a column that is wrong with every shape intact. A first-order Taylor
  placement through the existing `nn::kernel_hubbard::avg_mfx_hardness_deriv_first`
  would be exact for the `(1,1)` mixed term but not for a second parameter
  order, and the seed is shared — so it is refused rather than truncated.
- **`aes_dipole_scale`** — its parameter enters through a PRE-COMPUTED `f64`
  table, not an expression the seed can reach:
  `integrals::term_parameters::aes_dipole_kernel_scale_from_cn` builds
  `S_μ(A) = 1 + s_A(√(CN_A+1e-12) − 1e-6)` outside the Jet path, in both a
  per-atom `Vec` and a per-pair `Matrix` form. Unlike the BOCORR coefficient
  its derivative is GEOMETRY-DEPENDENT through the general erf CN, which
  `SeededGeometry` does not carry (it carries `cn_basis` and `cn_h0`), so a
  constant-coefficient placement would be wrong.
- **`spin_scale`** — a structural zero wherever this route can run, and
  non-zero only where it cannot. `E_spin = ½ mᵀ W m` is quadratic in the shell
  magnetization, identically zero on a closed shell; on an open shell the
  analytic route refuses at its Pulay leg, because `nn::force_adjoint_jet`
  rests on `W = ½ P F P`, which holds for a closed shell with integer
  occupations only.

The coverage test now asserts that each refusal names its blocking object, so
a future blanket message fails rather than hiding which of the three is cheap
to close next.

**Cost, both ways, measured — and it does not say what one would assume.** On
the distorted-water fixture: the fallback is `2·n_slots` full SCF-plus-gradient
solves per class, **132 solves ≈ 2.1 s at 0.016 s each**, against the analytic
route's **5.2 s** for all ten Jet classes in one geometry CPHF pass. So on a
three-atom system the analytic route loses. Its benefit is a fixed pass
against a per-slot cost that grows with both the slot count and the SCF cost,
so the crossover arrives quickly with size — but it is a crossover, not a
uniform win, and the training loop should pick the route from that comparison
rather than from the assumption.

### The ACP Hamiltonian memo, one batch-budget policy, one moment pass, and the `U^(R)` cache settled

Acting on the scaling survey (design §12). **Every item claims
bit-identical output and every claim was verified, not trusted**, against
`tests/bitparity_snapshots.rs` (5/5) and `tests/thread_determinism.rs` (2/2)
after each change, plus a purpose-built bitwise gate per item. The box is
shared, so wall times carry `/proc/loadavg` and the load-immune evidence is
call counts from `RUST_GXTB_PROFILE`.

**`H^ACP = Prᵀ W Pr` is built once per potential, not once per SCC cycle.**
It is a hand-written triple loop that the survey measured at `N^2.94` and
137.07 s over 10 calls — 35 % — of a 648-atom energy-only run, which makes it
and not the diagonalization the real `O(N³)` term of a g-xTB single point. Its
two inputs are fixed for the life of the potential. `GeneratedSccPotential`
now memoizes it (`acp_hamiltonian_memo`), cleared where the inputs are.
Measured on the 96/192-atom water clusters: `scc.acp.hamiltonian_build`
reports **2 calls against `scc.acp.contract`'s 16** — one per potential rather
than one per cycle.

**The same loop is now row-parallel, and the loop order is why it is
bit-identical.** `mu` became the outer (parallel) index and `projector` the
inner one, so every element still sums over projectors in the original order;
nothing is reduced across threads. Both zero-skips are kept deliberately —
`-0.0 + 0.0` is `+0.0`, so skipping a zero term is not the same as adding it.
Build cost **41.75 → 8.80 ms per call** at 8 threads. Gated by
`the_row_parallel_weighted_hamiltonian_is_bitwise_the_sequential_nest`, which
asserts every element against the original nest on the bit.

**The SCC path also stopped building an adjoint it discards.**
`acp_energy_fock{,_weighted}` returns `projector_overlap_adjoint`, which only
the gradient assembly uses; the per-cycle Fock path was paying two
`nproj×nao × nao×nao` products and a full `nao²` density transpose for it
every cycle. It now calls `acp_energy_with_hamiltonian`, which is the trace
and nothing else.

**One batch-budget policy replaces three fixed chunk counts.** The overlap
family, the ACP projector family and the AO moment integrals each chunked a
shell-pair loop by a fixed count (64, 16, 1024) to bound live staging — a
bound that is only binding at the size the constant was chosen for, and that
otherwise buys a pool-wide barrier per chunk (measured: 53 % of
`setup.overlap` and 26.7 % of `setup.acp` were barrier/imbalance, and the
moment loop paid 6.656 s against 3.267 s unchunked while peak RSS moved by
0.2 %). The invariant is unchanged and is now stated in bytes
(`integrals::PAIR_BATCH_BUDGET_BYTES`, 256 MiB) with the count derived from
it, so a system whose transient is small runs as one batch and a thousand-atom
one is still bounded. `setup.acp` measured **343.9 → 239.2 ms** over two runs.

**Four printed multipole ranks now cost one shell-pair pass, not eight.** Each
`molecular_multipole` call ran two passes — its own rank and a redundant
rank-0 one for the raw monopole the covariance needs — and the CLI called it
once per rank. `molecular_multipole_series` makes one pass over the union of
the powers (fitted cost: 2231 ms per pass against 80.5 ms per power, so 5.05 s
instead of 11.98 s). Gated by
`the_one_pass_multipole_series_is_bitwise_the_per_rank_route`.

**The `U^(R)` cache is settled: it HITS, and every run now says so.** The
cache claimed a `6N → 3N` reduction that a wall-clock measurement at 24 atoms
could not see, its counters were never printed on the CLI path, and the
fallback solved `3N` again without a word. The counters are now snapshotted
around the APT call and reported. On a real CLI `--ir` run on water:
`ir: APT U^(R) columns — 9 reused from the Hessian's cache, 0 solved here` —
i.e. `solved == 0` where the cache must hit, which is the assertion the claim
needed. The other branch names all three ways the cache can be empty (a
numerical Hessian, the metallic branch, a refused foreign key) instead of
falling back silently. **This also corrects design §12 (the scaling survey)'s "the CLI does not
use it"**: it does, and the line proves it per run.

**Net, min-of-5, default energy-only path** (loadavg 2.48 before, 3.27 after;
baseline taken at loadavg 3.91): 96 atoms **0.8249 → 0.6389 s**, 192 atoms
**3.8473 → 3.0252 s**, CPU median 3.84 → 3.43 s and 15.17 → 13.82 s, peak RSS
+3 % and +4.8 %. Printed energies identical to every digit at both sizes
(`-2.2406558411e2`, `-4.4820391692e2`).

### Electrostriction on three surfaces, higher-order piezoelectricity, and a Maxwell relation that needed correcting

**Added — `elastic::piezo_higher` (design §13), on all three surfaces**
(`--piezo-higher N1 N2 N3`, `gxtb_native.piezo_higher`,
`GxTB.get_piezo_higher`): `∂e/∂ε`, the `(F, ε, ε)` third derivative, as
Richardson-arbitrated central differences of the proper piezoelectric tensor,
plus `∂e/∂F` carried from the electrostriction route under its other name.

**Wired — `dfpt::electrostriction`**, which existed but was on no surface and
in no registry row (`--electrostriction N1 N2 N3` with `-route`, `-step`,
`-columns` and `-rotation-probe`; `gxtb_native.electrostriction`;
`GxTB.get_electrostriction`; a `features::feature_registry()` row). That was
the design §11c census hole the compliance audit recorded as F7.

**The naive Maxwell relation is false, and the correction is measured.** This
module first claimed `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I` and measured it failing
by 31 % on a polar tetragonal cell. The reason is a convention, not a bug in
the stencil: `e` is the proper tensor and carries a `1/V` that is re-evaluated
at every strained corner. With `V e_{α,I} = −∂²E/∂F_α∂v_I` and
`∂V/∂v_J = V tr(ε^{(J)})`, the object that is actually symmetric is

```text
  s_{α,IJ} = ∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})
```

On the LiH chain the naive residual is `4.476e-4` against a tensor scale of
`4.300e-4` — relative `1.041` — and `s` takes it to `1.937e-6`, relative
`4.5e-3`: a factor of **231**. Both numbers are reported, so the correction is
visible rather than assumed. Only commuting (normal-strain) pairs are
compared, because for two shears the affine parameterizations do not commute.

**`∂e/∂F` is the same object as electrostriction, and the module says so.** A
second numerical assembly would be a field difference of `e`, and a finite
uniform field under PBC is refused at the SCF itself, so it does not exist
here. What is gated is the convention relation
`∂e_{α,I}/∂F_β = M_{αβ,I} + χ_{αβ} tr(ε^{(I)})`, reassembled from the same
`ε∞` and the same Voigt amplitude map: `convention_residual` comes out
**exactly `0`**, so it is asserted at `==` grade and a dropped `4π`, `1/V` or
volume term fails there.

**Both analytic routes are typed refusals that name what is missing.** the design notes
§13 gives the `(ε,F,F)` tuple's second-order requirement as `−` — the `2n+1`
theorem needs only `U^ε` and `U^F`, and this crate has both. It cannot use
them together, and the obstruction is structural: the analytic field slot is
MOLECULAR-ONLY (`response::raman` and `response::hyperpolarizability` both
refuse `molecule.cell().is_some()`, because under PBC the uniform field is a
`d/dk` perturbation), the strain slot requires a cell, and a finite field
under PBC is refused at the SCF. So `--electrostriction-route analytic`
(the analytic electrostriction route) names `F^{(F ε)}_frozen` under PBC and a strain perturbation on
the BvK k stack, and `--piezo-higher-route analytic` (analytic higher-order piezoelectricity) adds the
second-order strain response `U^{(εε)}`.

**The nested stencil has a floor, and two controls say what it is not.** This
route differences a quantity that is itself a central difference, so the outer
difference divides whatever floor `e` carries by `2h`. Measured: the
step-halving ratio for `∂e_x/∂v_xx` is `−0.4463` at `8e-3`, `−1.9099` at
`1.6e-2`, `+5.4339` at `3.2e-2` and `+3.7700` at `6.4e-2` — it degrades as `h`
Shrinks, which is a floor reached from above and not a kink. Tightening the
SCF by 1000× leaves every difference identical to nine significant figures,
and removing the vacuum (a dense polar cell at `[3,3,1]`) does not restore the
window either, while the `x↔y` symmetry pairs there agree to `2e-11`. So the
default outer step is `6.4e-2`, an order of magnitude coarser than any other
strain step in this crate and measured to be so; an outer step below `4×` the
inner one is refused; the per-component status is reported
(`status_census`, `ratio_windows`); and where the ratio is unreachable the
gate asserts the criterion that remains — **the value does not move when the
outer step is halved** (`5.6e-3` of the tensor scale). design §12 (the heavy-gate backlog) entry 5.

**Gated** (`tests/piezo_higher.rs`, 5):
- the stencil's reference tensor is **bitwise** a standalone
  `piezoelectric_tensor` call — 54 entries, `==` on the bit patterns, because
  the two are the same arithmetic on the same geometry;
- the `(H.3)` convention relation reassembles to exactly `0`;
- the corrected Maxwell relation, with the naive one printed beside it;
- the two assemblies (proper vs `improper − convective`) agree to `6.1e-3`
  relative and are not asserted bitwise, and the report says why;
- both analytic refusals are typed, name their stage, and refuse before any
  SCF; molecular input, an out-of-regime step and an empty direction set are
  refused by name.

**Also**: the step-halving classifier is now one implementation
(`dfpt::electrostriction::classify_step_halving`) shared by both routes rather
than two copies that could disagree in their third state, and `--piezo-columns`
now parses through the same named-Voigt helper as the four new column flags.

### Electron-phonon coupling, `α²F(ω)`, `λ` and the Allen-Dynes `T_c`

**Added — `dfpt::elph` (design §18.4 (electron-phonon coupling)), on all three surfaces**
(`--elph N1 N2 N3`, `gxtb_native.electron_phonon`, `GxTB.get_electron_phonon`):
the vertex `g^b_mn(k,q) = 𝔉^b_q(k)_mn − ½(ε_m(k+q) + ε_n(k)) 𝔰^b_q(k)_mn`
from the DFPT solves `D(q)` already runs, the mode vertex
`g^ν = Σ_b e^ν_b g^b/√(2 M_b ω)`, the Eliashberg spectral function `α²F(ω)`,
`λ = 2∫α²F/ω dω`, `ω_log`, a `σ_F` convergence sweep, and the Allen–Dynes
`T_c`. `QResponse` now carries `fock_mo`, the full first-order Fock on the
`(k+q, k)` band block, because the vertex joins a band at `k` to a different
band at `k+q` while the `D(q)` assembly needed only its occupied block.

**The semiempirical caveat is not a footnote.** g-xTB is a minimal-valence
tight-binding-like model whose parameters were fitted to energies, geometries
and a few response properties — never to a deformation potential, which is
exactly what `g` is — and the screening inside `g` is its own SCC kernel. The
`λ` is internally consistent with the bands and phonons this crate reports and
is not a predicted material `λ`; the sentence is a constant
(`elph::SEMIEMPIRICAL_CAVEAT`) printed on every surface and written into the
spectrum file header.

**`T_c` is a fit formula and says so.** Allen–Dynes is a fit to numerical
solutions of the isotropic Eliashberg equations, not a solution of them. The
imaginary-axis solver is a typed `NotImplemented` (the Eliashberg solver) naming the
Matsubara grid and cutoff, the self-consistent `Z`/`Δ` iteration and the `T_c`
bisection, and the report prints that refusal beside the `T_c` so the fit can
never be mistaken for the thing it fits. `μ*` is an input, echoed on every
result.

**Two smearings, on two scales, both inputs.** `σ_F` (electronic) sets the
Fermi-surface double delta and the `N(E_F)` that divides `α²F`; `σ_ph` (phonon)
sets `δ(ω − ω_qν)`. A first revision used one number for both, which on a
chain whose highest branch is 261 cm⁻¹ convolves the spectrum with a 2195 cm⁻¹
Gaussian and returns an `ω_log` of 422 cm⁻¹ — a property of the Gaussian. They
are now separate required inputs, both echoed, with `σ_ph/ω_max` reported and
warned above 0.1.

**"Smeared" is not "metallic", and the report says which.** A positive
electronic temperature does not make a gapped cell a metal, so the report
prints `min |ε_n(k) − E_F| / σ_F` and warns above 3: past that `N(E_F)` is the
Tail of the Gaussian rather than a density of states, and every `λ` divided by
it describes the smearing. Reported, not refused — a coarse k grid can make a
real metal look gapped. Found by driving the CLI end to end rather than only
the gates: a stretched Li chain reports 4.808 `σ_F` and
`N(E_F) = 3.0e-4 Eh⁻¹`, which is why its `λ` is 0.

**Refusals, not repairs.** An integer-filled ground state has no Fermi surface
and is refused. Acoustic and imaginary branches are excluded and named (the
mode vertex carries `1/√(2Mω)`). A `q` mesh factor that does not divide the
BvK replication is refused rather than interpolated. And if any `q` of the mesh
is refused by the DFPT route, the per-`q` frequencies are still reported but
`λ`, `ω_log` and `T_c` are not produced and `--elph-save` writes nothing: a
Brillouin-zone average with a hole in it is a wrong average, not a smaller one.

**Gated** (`tests/elph.rs`, 8):
- **An exact identity on a real crystal.** The band diagonal at `q = 0` equals
  the crate own `δε_n = 𝔉_nn − ε_n 𝔰_nn` (theory 17.5) bit for bit — 96
  elements on a dimerized Li chain, worst `|Im g_nn|` 1.331e-16 Eh/bohr. That
  is what fixes the symmetric (Löwdin) Pulay convention; asserted with `==`,
  not to a tolerance, in the same discipline that caught the one-ULP complex
  division in the crystal-IR route.
- **Closed-form `λ` and `ω_log`.** A single Einstein branch with every
  electron on the Fermi level gives `α²F = A g_σph(ω − ω₀)` with `A` in closed
  form, hence `λω₀/(2A) = 1 + s² + 3s⁴` and `−ln(ω_log/ω₀) = (3/2)s² + …`,
  `s = σ_ph/ω₀`. Measured: 1.001880885 against the exact 1.001875 at
  `s = 1/40`, 1.502979547 against 3/2; residual ratios on halving `σ_ph`
  4.0094 and 4.0109, arbitrated per quantity so a rejection names its side.
  `∫α²F dω` reproduces `A` to < 1e-12 relative, which also gates the
  quadrature.
- **Allen–Dynes against hand arithmetic** at `λ = 1`, `ω_log = 10⁻³ Eh`,
  `μ* = 0.10`: 21.990469617877114 K, relative 0.000e0; plus the refusals for a
  non-positive denominator, `μ* < 0`, `λ ≤ 0` and `ω_log ≤ 0`.
- The sweep reproduces a direct evaluation at each width bitwise and is
  asserted to actually move `λ`; the mode vertex with a unit polarization is
  bitwise the Cartesian vertex over `√(2Mω)`; and the typed Eliashberg solver deferral
  names Matsubara and the word fit.

**Measured cost, registered in design §12 (the heavy-gate backlog) entry 4.** The instruction was to
measure one `q` before committing to a mesh, and the measurement inverted the
prediction: the per-`q` solve is 0.02–0.16 s and the `DynmatQInputs` build is
the whole cost (NaCl `[1,1,1]` 158.68 s; Li chain `[2,1,1]` 48.28 s, `[4,1,1]`
239.03 s, `[6,1,1]` refused — SCF did not converge in 500 cycles). The driver
runs the `3N` solves twice per `q` on purpose rather than opening a second
assembly path for `D(q)`.

### Crystal lattice IR, `ε(ω)` and reflectivity — and the LST two-route gate closed

**Added — `phonon::crystal_ir` (design §18.2 (crystal lattice IR)), on all three surfaces**
(`--crystal-ir N1 N2 N3`, `gxtb_native.crystal_ir`, `GxTB.get_crystal_ir`):
the mode oscillator strengths, the complex
`ε_αβ(ω) = ε∞_αβ + (4π/V) Σ_m S^m_αβ/(ω_m² − ω² − iγω)` and the
normal-incidence reflectivity, with a spectrum file in the `--ir-spectrum`
house style whose header states the axis, the line shape, and what the
intensity is and is not (`Tr S^m`, an oscillator strength — Not a km/mol and
not a cross-section).

**`γ` is an input and is never modelled.** It stands for anharmonic decay,
isotope and defect scattering and instrumental width. It is required on every
surface, echoed in the report and in the file header, and `γ ≤ 0` is refused:
at `γ = 0` the dielectric function has a real pole. `ε∞` is an input too and
is equally required — no default that could be quoted.

**The transverse character is the caller's declaration, echoed.** `ε(ω)` sums
the ionic response to the macroscopic field, which an LO-split spectrum
already contains; the module cannot tell which it was given, so
`declaration = "lo-split"` is a typed refusal rather than a warning.

**The LST TWO-ROUTE gate is closed.** `phonon::dielectric`'s header recorded
that its LST check was the same mode sum rearranged and that "nothing here yet
falsifies `dd_split`'s splitting against `Z*`/`ε∞`".
`longitudinal_gamma_frequencies` now builds the LO spectrum from `dd_split`'s
Ewald-split non-analytic term and reproduces the cubic-diatomic closed form
`ω_LO² = ω_TO² + 4πZ*²/(Vμ ε∞)` to the printed digits:
`200.0000 → 250.017234` vs `250.017234` cm⁻¹ and
`350.0000 → 362.787899` vs `362.787899`, with the transverse partners and the
acoustic branches untouched. The identity runs as a gate on every
`--crystal-ir` call and refuses rather than reports.

**The acoustic branches are asserted to carry zero oscillator strength.**
`static_dielectric_tensor` used to `continue` past them; it now computes and
carries their `S^m` (`StaticDielectric::acoustic_strength`, alongside the
`volume` the `4π/V` prefactor used) and the IR route refuses on it. Stepping
over a mode checks nothing.

**Found by its own gate:** `ε(ω = 0)` was one ULP from the static tensor,
because the textbook complex division computes `n·a/a²` where the static route
computes `n/a`. Replaced by **Smith's algorithm**, which reduces to exactly
`n/a` at `ω = 0` — so the gate needs no tolerance — and also removes the
`a² + b²` overflow of a lightly damped mode far from resonance. `ω_m² − ω²` is
factored as `(ω_m − ω)(ω_m + ω)` for the same reason `phonon::qha`'s fits are
centered, and the conditioning of the signed mode sum is reported.

**Gated** (`tests/crystal_ir.rs`, 5, closed-form, no SCF): the exact static
limit; the reststrahlen band (`Re ε < 0` over 164 points between to and LO,
peak `R = 0.9374`, `Im ε` peaking at `200.014 cm⁻¹` = the to mode, `Im ε > 0`
and `R ∈ [0,1]` throughout); the textbook reflectivity formula; the
independent LO frequency above; and the refusals.

### Quasi-harmonic thermal expansion, with `α_V` as an identity

**Added — `phonon::qha` (design §18.2 (quasi-harmonic expansion and thermal transport)), on all three surfaces**
(`--qha N1 N2 N3`, `gxtb_native.quasi_harmonic`, `GxTB.get_quasi_harmonic`).
`F(V,T) = E_static(V) + F_vib(V,T)` minimized over volume at each temperature,
giving `V(T)`, `α_V(T)`, the isothermal `B_T(T)`, `C_v`, `C_p` and
**`C_p − C_v` on its own line** — identically zero in the harmonic
approximation, so it is the whole of what the quasi-harmonic treatment adds.
`phonon::thermo` and `phonon::gruneisen` were the ingredients; this is the
`V(T)` minimization they were waiting for.

**`α_V` is a thermodynamic identity, not a temperature difference.** At the
minimum `∂F/∂V = 0` for every `T`; differentiating that condition gives
`α_V = (∂S/∂V)_T / B_T`, both of them V-derivatives at fixed `T`. `B_T` is the
analytic curvature of the fitted equation of state and `(∂S/∂V)_T` the
analytic derivative of a least-squares quadratic through the sampled
entropies, so no finite difference enters a production value.

**Refusals rather than quiet substitutions.** A volume whose spectrum has an
imaginary branch is refused with its frequencies named
(`ImaginaryModePolicy::Refuse`, never by excluding the mode and keeping the
volume, which would replace the crystal at that point of the grid); if fewer
than five volumes survive, the run refuses and lists them. A temperature whose
fitted minimum falls outside the sampled volume range is refused with that
reason rather than extrapolated — the failure mode that makes published QHA
expansion curves diverge at high `T`. The grid, the equation-of-state form and
Both fit residuals are on every row.

**Found by its own gate:** the quadratic `S(V)` / `C_v(V)` fits were solving
the normal equations in raw volume, whose Vandermonde columns are `1`, `10³`
and `10⁶` for a cell of a few hundred bohr³; the interpolation of a constant
`C_v(V)` came back wrong in the ninth figure. Centering on `v − v̄` fixed it
and dropped the entropy-fit residual of an exactly-linear `S(V)` from
`2.770e-18` to `3.388e-21`.

**Gated** (`tests/quasi_harmonic.rs`, 4 gates, none of which needs an SCF):
`F(V)` generated from the Vinet form recovers `V = 296.000000` (in
`296.000000`), `B_T = 3.000000e-3` (in `3.000000e-3`) with a zero fit
residual; a linear `S(V)` returns its own slope `7.000000e-8`; `α_V` is
asserted equal (not close) to `(∂S/∂V)/B_T` and `C_p − C_v` equal to
`T V α_V² B_T`, with the correction non-vacuous (`1.450400e-7` against
`C_v = 5.0e-5`); a minimum below the sampled grid is refused by name; and the
whole input contract is refused before any Hessian is paid for.

### Christoffel acoustic changes, with the label measured and the instability reported

**Added — `elastic::christoffel` (design §18.2 (derived elastic quantities)), on all three surfaces**
(`--christoffel`, `gxtb_native.christoffel_velocities`,
`GxTB.get_christoffel_velocities`). The Christoffel matrix
`Γ_ik(n̂) = C_ijkl n̂_j n̂_l`, its three branches with their polarizations, the
solid-angle averages and the anisotropic Debye velocity
`v_m = [⅓⟨Σ_i v_i⁻³⟩]^{−1/3}`. `elastic::moduli::christoffel_velocities`
returned three bare numbers and reached no surface; this is the object behind
them.

**Quasi-longitudinal is measured, not assumed.** Each branch carries
`|p̂·n̂|` and the largest one is the quasi-L branch;
`fastest_is_quasi_longitudinal` says when the usual shortcut (largest
eigenvalue = longitudinal) would have mislabelled the direction — Measured
true on Γ-only silicon along `[110]`, where the fastest branch is
quasi-transverse. Degeneracy is measured too: inside a degenerate multiplet
the polarizations span a plane, so the split between its members is an
eigensolver artefact and the report says so instead of printing it as physics.

**An unstable direction is reported, never clamped.** A non-positive
Christoffel eigenvalue leaves that branch's velocity `None` (the negative
stiffness is kept so its size is readable) and withholds the solid-angle
averages for the whole sphere — an average over the stable subset would be a
number about a set nobody chose, which is the rule
`moduli::ElasticModuli::moduli` already follows for the bulk modulus.

**Every result says which `C` it was built from.** `ChristoffelSource` carries
the route (analytic `2n+1` by default, the finite-difference cross gate under
`--christoffel-fd`, with any fallback reason printed), clamped or relaxed ion,
and the base stress as a fraction of `max |C|` — because `Γ = C:n̂n̂` is the
acoustic operator of an unstressed reference and the Birch initial-stress
terms enter at first order in `σ⁰`. The run warns, with the ratio, when the
reference is not relaxed.

**Refused by name — the pre-stressed / finite-strain operator (acoustics of a pre-stressed medium).** `--christoffel-strain` raises a typed `NotImplemented` naming the
Birch coefficients. `C⁽²⁾ + C⁽³⁾:ε` is the strain derivative of the energy
Hessian in the reference frame, not the acoustic stiffness of the strained
medium; the unambiguous strain dependence `∂C_IJ/∂ε_K = C⁽³⁾_IJK` is what
`--toec` reports.

**Gated** (`tests/christoffel.rs`, 7 closed-form gates): the isotropic closed
forms `v_l = √((B+4G/3)/ρ)` and `v_t = √(G/ρ)` reproduced in six directions to
`1e-6` relative (a Voigt shear-convention slip moves `v_t` by `√2`); the
polarization completeness `Σ_i (p̂_i·n̂)² = 1` to `1e-12`; and the TWO-ROUTE
Debye agreement — the anisotropic solid-angle `[⅓⟨Σ 1/v³⟩]^{−1/3}` against
`moduli::acoustic_properties`' isotropic closed form, measured equal to
`v_l 15839.2259`, `v_t 8367.3965`, `v_m 9353.8731 m/s`, `Θ_D 1428.4903 K` on
both routes with a grid convergence of `5.8e-16`.

### The analytic third-order elastic constants, and the fourth order refused by name

**Added — `Slot::Strain(voigt)` in the mixed `2n+1` engine (analytic third-order elastic constants).**
`response::quartic_force::Slot` gains a third variant, and
`response::cubic_force::analytic_third_derivatives_along` is the mixed
third-derivative entry point that takes it: nuclear displacement patterns and
Engineering Voigt strain components in any combination, assembled by the same
`assembly_2np1::third_derivative` every other third derivative in the crate
goes through. A strain slot needs exactly two things that already existed and
were not reachable together — the strain response strain CPHF legs (lifted out of
`strain_response::strain_density_response_for_state` into
`strain_legs_on_propagator`, so there is still one implementation of the strain
response and the production `--elastic` route runs the same code) and the
density-Jet frozen functional on `Direction::Strain`. `2n+1` needs FIRST-order
responses only, which is precisely why a strain slot reaches the third order
and not the fourth.

**Added — `--toec-route analytic|stress-differences` on all three surfaces.**
`elastic::third_order::analytic_third_order_elastic_constants` builds
`C⁽³⁾_αβγ = (1/V₀)∂³E/∂ε_α∂ε_β∂ε_γ` with no strain step anywhere in the value.
All `6³ = 216` ordered triples are assembled independently — nothing is
scattered from a canonical ordering — so the reported permutation (Maxwell)
asymmetry compares two independent `2n+1` assemblies of the same constant
instead of a stencil against itself. `HighOrderElasticRoute` travels on the
result beside a `Provenance`, which is `Analytic`: unlike the Cartesian `F_R`,
whose periodic AES rows are the periodic AES F_R ledger item, the strain carriers of
`response::strain_response` carry no finite-difference row in any sector.
`rotational_residual` becomes `Option<f64>` and is `None` on this route — it
builds no `G = V·σ·(1+ε)⁻¹`, and not measured is not the same as measured zero.
`--toec-step` / `strain_step=` configure the difference route only and are
Refused with the analytic route, exactly as `--cubic-fc-step` is.

**Refused by name — the analytic fourth order (analytic fourth-order elastic constants).**
`--foec-route analytic` / `route="analytic"` raises a typed
`NotImplemented` from the `2n+2` engine itself
(`response::quartic_force::strain_slot_refusal`), before any SCF, naming the
three objects that do not exist for a strain direction: the second-order frozen
`F^{(ε_I ε_J)}_frozen`, `S^{(ε_I ε_J)}` and the density-differentiated
`F^{(ε_I)}_P[X]` as AO matrices, plus the second-order strain CPHF they drive.
`response::kernel_jet::FrozenKernelJet::fock_p_directions` builds exactly those
three — for cartesian patterns only. A silent fall-back to the difference route
under the analytic flag is the one outcome that was not acceptable, and the
wrapper routes the refusal through the real engine so the day the pair objects
land the function starts working without anyone deleting a stub. The
stress-difference route to `C⁽⁴⁾` is unchanged.

**Also refused by name:** an OPEN-SHELL cell on the analytic third order
(periodic open-shell response, the same stage and the same missing object the production
`--elastic` analytic route names), a molecule (nothing to strain), and every
configuration `elastic::analytic_route_blocker` screens — read before any SCF,
so a refusal costs milliseconds.

**Relaxed ion is out of scope at third and fourth order, and now says so.**
Both routes are clamped-ion (the analytic one would have to differentiate the
internal-strain relaxation a third time; the stencil one would have to relax
the positions at each of its 73/244 probes). `--elastic-relax-ions` together
with `--toec`/`--foec` and nothing that owns that flag was silently answered
with the clamped-ion tensor; it is now a typed `NotImplemented` naming relaxed-ion higher-order elastic constants. With `--elastic` or `--elastic-moduli` present the flag has an owner
and the combined run is unchanged.

**Measured** on the ideal rock-salt NaCl Γ cell (`a = 5.6 Å`), the fixture the
stress-difference route's own gates use (`tests/analytic_toec.rs`):

* **Permutation symmetry, measured on independent assemblies.** The six slot
  orders of `C_123` give `+8.521482e-2 Eh/bohr³` with a spread of
  **`2.8e-17`** (`3.3e-16` relative); the two orders of `C_112`/`C_211` give
  `−5.4075915e-2 Eh/bohr³` with a spread of **`2.9e-14`** (`5.3e-13`
  relative). Eight separate `2n+1` contractions, nothing scattered.
* **Against the stress-difference route, per component, under Richardson
  arbitration.** `C_112` (the mixed `(ε₁, ε₂)` corner stencil): errors
  `3.254e-3` at `h = 4e-3` and `8.678e-4` at `h/2`, ratio **`3.750`** — inside
  `[3.5, 4.5]`, so the comparison stands, and the analytic value sits
  **`7.2e-5 Eh/bohr³` (`1.3e-3` relative)** from the Richardson-extrapolated
  stencil. `C_211` (the pure `ε₁` second difference) ratios at **`4.75`** and
  is therefore **rejected** by the arbitration: no residual is read from it.
  The reason is visible in the reference, not in the analytic value — the
  stencil's own two orderings differ by `1.39e-3` at `h` and `1.26e-3` at
  `h/2`, an `h`-INDEPENDENT bias of the stress-difference route that no
  extrapolation removes, while the analytic pair agrees to `5.3e-13` relative.
* **Cost, measured before anything long was started** (design §12 (the heavy-gate backlog)): 1 triple
  `1046.86 s`, 2 triples serially `1950.56 s` ⇒ **fixed `143.15 s`** (one SCF,
  the six strain legs, the frozen context) and **`903.70 s` per triple**, at
  load average ≈ 31 on 16 cores, so upper bounds. The full 216-triple tensor
  is therefore `2.0e5 s` CPU (≈ 54 CPU-hours) on a TWO-ATOM cell. That run has
  Not been performed and is not claimed; the gates use
  `analytic_third_order_components` (2 and 8 triples). One PERF action was
  taken: a pure-strain triple now uses `ReciprocalPhase::StrainInvariant`, the
  exact `G(F)·r(F) = G⁰·r⁰` identity, so the Ewald long range stops carrying
  the 84-coefficient Jet.

### The Hall observable, the coverage registry, the J-coupling channels, and the first PERF actions

**Added — `dfpt::hall`, the Hall observable (design §8.9 (the Hall conductance)).**
`Response<Current, E>`: the TKNN integer of the occupied manifold by the
Fukui–Hatsugai–Suzuki lattice construction, which is an exact integer on any
mesh rather than a differenced curvature, and the conductivity it fixes. It
shares `berry::link_overlap`, so the crate keeps one position convention.
Measured on the Qi–Wu–Zhang lattice Dirac band: `C = +1` / `−1` in the two
topological regions with deviations 6.7e-16 / 1.3e-15, `C = 0` outside with
deviation 2.2e-17, unchanged over meshes 8/12/20/32, and a sheet conductance of
exactly one conductance quantum. The sign convention is stated, because the
lattice construction fixes `A_μ = −i⟨u|∂_μ u⟩` where the textbook numbers are
quoted with the other sign. It takes any occupied manifold through a trait, so
design §8.8's magnetic supercell will produce the quantum Hall staircase without
touching the plaquette algebra.

**Added — `dfpt::generalized::coverage`, design §20.3 as enforced code.** Every
cell of the five-axis product space is `Implemented`, `Refused` or
`Unreachable`, the last of which must name the specification section that owns
it. Four tests hold it up, including a compile-time reference block so a rename
breaks the build rather than leaving the table describing a crate that has moved
on. 31 cells: 22 implemented, 3 refused by name, 6 unreachable and owned.

**Added — the indirect nuclear spin–spin coupling J, all four channels.** SD,
PSO (a finite imaginary field through the complex SCF) and DSO join FC, with
per-channel tensors, the isotropic and Haeberlen anisotropy, and the
antisymmetric part. **The Fermi-contact audit's verdict: the analytic route and
a finite-FC-field UHF oracle agree**, so the operator normalization is right and
the disagreement with experiment is a limitation of the contact density in this
model — quantified (H2 FC-only `J = 1.16e3` Hz against an experimental ~280 Hz;
`|K^FC(O,H)|` 16× smaller than `|K^FC(H,H)|` on water) and pushed into
`warnings` by both entry points. The FC–SD cross term is the largest single
component of the water tensor. DSO has no finite-field oracle and none was
made up.

**Fixed — seven order-dependent rayon reductions.** Six periodic virials and
adjoints plus the matrix-free Ewald reciprocal sum, which runs every SCC cycle,
grouped their sums by thread count and load. The measured symptom was the
`bands_dos` golden regenerating a different Fermi level on an unchanged binary.
All seven take the fixed-partition idiom, and `tests/thread_determinism.rs`
gates the periodic single point and stress at pool sizes {1, 2, 3, 7, 16} with
zero moved bits.

**Fixed — the finite-`B` UHF route and the CLI `--ir` path.** The finite-`B`
route derived its channel filling from the molecule's multiplicity instead of
the state's own recorded counts, so `--unrestricted --bfield` was refused; the
state is the authority now. The CLI `--ir`/`--raman` share the `U^{(R)}` cache
with the Hessian (`6N` → `3N` solves) and stop dropping the design §2.2 verdict.

**Changed — `ao_moment_integrals` is parallel**, bit-identical by construction:
the loop sums nothing, so no grouping can change.

**Specification.** design §12 (the scaling survey) records the scaling survey, including
the part that contradicts the section: the `O(N³)` diagonalization is 5.4 % of
an SCF-only run at 648 atoms and scales as `nao^1.68`, and divide-and-conquer is
2.0–5.1× the reference in CPU at every size from 24 to 648 atoms with no
crossover. `docs/perf/README.md`'s `memory: scf` exponent is marked as a harness
artefact rather than overwritten.

### The merge verification, the mojibake repair, γ and hyper-Raman on the surfaces, one `tools/` directory

**Merge verification.** On the merged `main` plus the round- working
tree: `cargo build`, `cargo check --all-targets` and `cargo check --features
python` green under `RUSTFLAGS=-D warnings`; features registry 12/12,
`dfpt::generalized` 16/16, `dfpt::thermodynamic` 3/3, `cli_commands` 5/5,
`stability` 12/12, strict bit-parity 5/5. Three gates were red and are fixed:
clippy (7 errors — `ResponseSolverConfig` became `Copy`, so three `.clone()`
calls on it are now lint errors; an `f64` clone; a one-element slice built by
cloning; a `&mut` where `&` is taken), rustdoc (4 errors — a bare URL and
three public doc links to private items), and `cli_matrix`.

**Fixed — the merge mojibake.** `src/cli.rs` and four other files carried 2071
mojibake characters. They came from the contributor-wave merge commits, not from the
contributors: every `contributor wave as received` commit is clean and the `merge contributor
wave` that follows it is corrupted, so the merges were written back through a
cp932 round trip. The transform is lossy — it also swallowed the character
after each non-ASCII one, welding pairs of source lines together where that
character was the newline — so 165 of the 181 affected lines were restored
verbatim from the clean ancestors in `git log --all` and the remaining 12 site
by site against the same corpus. No production file carries a CJK codepoint
any more.

**Fixed — the CLI dropped a misplaced command word.** `gxtb-rs --params P
hessian water.xyz` ran a bare single point: the command layer inspects only
`argv[0]`, and the option loop assigned every positional to the input path, so
the command was overwritten with no diagnostic. A second positional is refused
by name now, and a misplaced command word gets its own message naming the
correct shape.

**Changed — the printed multipoles are referred to the centre of mass.** Every
rank above the first nonvanishing moment is origin dependent, so the reported
H2 octupole used to be a function of where the molecule sat in the file. The
block starts at rank 1 so that all of its rows share one origin, and the header
prints the origin. Gate: the centre of mass is affine under a rigid shift, and
about it every component of the H2 octupole vanishes (measured, for the centred
and for a shifted placement).

**Added — the second hyperpolarizability γ on all three surfaces.**
`--gamma`, `gxtb_rs.second_hyperpolarizability`,
`GxTB.get_second_hyperpolarizability()`. The analytic `2n+2` assembly: three
first-order field legs and six second-order field pairs, nine response solves
for all 81 components and independently of the atom count. The report carries
the fluid average and the `pairing_asymmetry`, which is the error bar the
assembly measures on itself (the two sides of `ρ^{(cd)}(x^{(ab)}) =
ρ^{(ab)}(x^{(cd)})` are built from different arithmetic) and is never
symmetrized away. Before this the `response` command advertised a `--gamma`
flag the parser rejected.

**Added — `--hyper-raman`**, which had Python, ASE and a registry row saying
Wired, and no CLI flag.

**Added — `--unrestricted` / `unrestricted=`**: the UHF loop on a
multiplicity-1 closed shell (the broken-symmetry `M_s = 0` basin), which
previously reached the surfaces only through `--stab-follow`. Restricted stays
the default and stays bit-identical. Carried by the single point and not by the
derived-property entry points, which build their own restricted reference.

**Specification.** design §20 fixes the generalized-response frame that contains
§19: source fields and observables, the generating functional and `χ⁽ⁿ⁾`, the
stationarity hierarchy with the same operator `A` at every order (a new order
is a new forcing builder, never a new solver), the five axes with a coverage
registry, the `Response<Observable, Source…>` naming algebra, and the honesty
clause — a source label is not an implementation; a cell counts only with its
coupling, kernel, observable, conservation law and surfaces. design §8.8 adds the
commensurate-flux route to finite `B` under PBC (the commensurate-flux magnetic supercell): the
magnetic translations commute when the flux per cell is `(p/q)Φ₀`, a magnetic
supercell of `q` cells carries an ordinary Bloch problem, and the observables
are the Hofstadter spectrum, the TKNN Chern numbers and `σ_xy`. The periodic
finite-`B` refusal names that route instead of implying the field is
impossible.

**Changed — one directory for the developer programs.** `examples/` and
`tools/` are merged into `tools/`, with a README stating the rule. The five
Rust programs are explicit `[[example]]` targets, so
`cargo run --release --example NAME` is unchanged.

### The triplet excited-state Hessian closes, the RPA higher-root solver is fixed

**The two triplet excited-state Hessian gates pass.** `coupling_frozen` — the
`∂_a∂_b c` leg read off the spin-embedded `(P/2, P/2)` frozen functional —
carried the CLOSED-SHELL prefactor 2 into the spin seed. The three seeds give
three different second `u`-derivatives: a total-density seed has
`c^S = 2·∂²_u E`, a per-spin seed has `c^UHF = 1·∂²_u E` (that sum is the
quantity `kernel_geometry::spin_coupling_geometry_gradient` differentiates),
and the triplet `(+D, −D)` embedding has `c^T = ½·∂²_u E` — the same factor 2
that makes `response::gradient` halve the spin coupling gradient on its
triplet arm. The leg was exactly twice its value, which was the whole of the
two gates' constant residual.

It was found by measurement, not by inspection: a new per-group
finite-difference gate
(`triplet_breakdown_groups_against_the_finite_difference_of_the_gradient_pieces`)
differences the three gradient pieces separately and adds a fourth column that
freezes the AO transition density, so the `c_R` difference splits
`coupling_frozen + coupling_density` from `coupling_moved`. Before the fix it
put groups 0 and 1 at Δ ≤ 4.4e-8, `coupling_moved` at an analytic/FD ratio of
exactly 1.000000, and every group-2 residual at exactly `coupling_frozen/2`.
After it, all three groups are at Δ ≤ 2.5e-8 and the frozen+density row at
≤ 4e-14; the gate asserts 1e-6 on each. Measured full gates on distorted
water: TDA triplet worst |d²ω − Richardson FD| **6.731e-8** on a 6.905 scale
(ratios 3.999–4.000, permutation asymmetry 8.8e-13, translational sum rule
8.1e-12, frequencies vs the FD Hessian 4.3e-6 cm⁻¹); RPA triplet **7.205e-8**
on a 6.984 scale (ratios 3.999–4.000, asymmetry 8.0e-13, frequencies
4.7e-6 cm⁻¹).

**`rpa_amplitude_geometry_response_minres` solved the wrong equation.** In
split-preconditioned form the operator is `Â = S(Ω − ω²)S`, so the second `S`
multiplies after the shift (as the TDA twin does). The RPA twin folded it into
the `Ω` product and then subtracted `ω²·(S x̂)`, building `SΩS − ω²S`. That
matrix is still symmetric, so MINRES converged on it without complaint — to
the solution of `Ωu − ω²S⁻¹u = b`. Measured on root 1 of distorted water
before the fix: preconditioned residual 1e-10 while the true residual was
1.27, the assembled `d²ω` 1.06 off a 7.53 scale with a Richardson ratio of
1.000 (h-independent, so not finite-difference error), permutation asymmetry
3.6e-2. The lowest root never saw it because it routes to the CG twin.

Both MINRES routes now decide `converged` from the true residual (one explicit
physical apply) instead of the Lanczos recursion's preconditioned one, and
emit a `WARNING [cpscf]` when the two disagree — design §2.2: a defective
preconditioned operator must not be able to certify itself.

**The open-shell (UHF) excited-state Hessian is now refused by name, and the
refusal says exactly how far the work got.** Its coupling sector is gated: a
new `uhf_coupling_group_against_the_finite_difference_of_the_coupling_gradient`
differences `kernel_geometry::spin_coupling_geometry_gradient` (the object the
shipped UHF gradient assembles `c_R` from) with and without the AO transition
density frozen, which splits `coupling_frozen`, `coupling_moved` and
`coupling_density` from each other without needing the Z-vector or `W` at all.
Measured on the CH3 radical, two response columns, every `a`: worst group
residual **2.952e-9**, `coupling_frozen + coupling_density` **1.251e-12**,
`coupling_moved` **2.952e-9**. That gate also pins this arm's frozen-leg
prefactor at 1 rather than the closed-shell 2 (same seed argument as the
triplet), a correction made here.

The Fock `⟨Y, F_R⟩` and Pulay/`W` `−⟨W, S_R⟩` sectors are not gated and are
wrong: against the Richardson difference of the shipped UHF-TDA gradient the
assembled `d²ω` is off by **1.953e-1 on a 7.467e-1 scale**, h-independently
(Richardson ratio 1.000 — an analytic defect, not finite-difference error),
with a permutation asymmetry of **7.174e-2** where the closed-shell arms reach
≤1e-12; the out-of-plane columns carry 1.2e-1 to 2.0e-1 and the in-plane ones
7.7e-3 to 2.3e-2. Returning a 26%-wrong analytic Hessian is worse than
refusing, so `excited_state_hessian` refuses every open-shell request with
`the excited-state Hessian: UHF` and the assembly stays reachable from the
tests through `excited_state_hessian_uhf`'s `refuse_unverified` flag. The full
FD gate is kept, red and `#[ignore]`d, with the measurement in its ignore
reason — its bounds are not relaxed to make it green.

**Two test-side defects fixed with it.**
`triplet_coupling_frozen_matches_the_difference_of_the_triplet_coupling_gradient`
built its transition density as `C·(C X Cᵀ)·Cᵀ`
(`transition_density_from_amplitudes` already returns the AO matrix), so it
arbitrated a different object from the one the assembly stores, and it
differenced the UNHALVED `spin_coupling_geometry_gradient`. Both are corrected
and the gate now pins the stored leg. `uhf_breakdown_groups_against_fd_of_gradient_pieces`
indexed `z_sym[1]` from inside the loop that fills `z_sym`, so it had never run
at all (index-out-of-bounds on its first execution).

**The periodic refusal is now precise.** `periodic_td_hessian_refusal` used to
name the periodic frozen-kernel Jet as missing; it is not (increment the periodic frozen-kernel Jet
builds the image-folded kernel tables, and `strain_frozen::FrozenContext` takes
a cell as a first-class input — the generic frozen-energy engine), and the Γ TD solve and Γ kernel both
run. The Γ blockers are named instead: `response::kernel_geometry` has no
periodic branch at all (its AES sector evaluates the molecular home-image
multipole potential, its D4 sector walks molecular pairs), there is no periodic
analytic excited-state gradient to differentiate or to gate against, and the
periodic `F_R` leg routes its AES channels through the semi-analytic
finite-difference fallback, which a Richardson-arbitrated second derivative
cannot use. Finite `q` (finite-q excited states) needs `dfpt::kernel_q` on top of all three.
Gated by name and by content (`periodic_excited_state_hessian_is_refused_by_name`,
all five TD tracks).

**Surface.** `tests/cli_matrix.rs` gains
`the_td_hessian_casida_matrix_is_implemented_or_refused_by_name`: the twelve
`--td-hessian` combinations the parser accepts (singlet/triplet × TDA/RPA ×
root 0/higher × restricted/open-shell, plus the periodic cell), each either a
printed Hessian or a stage-named refusal. The pair sweep cannot reach that axis
because the root index is a value token, not a flag.
### The Cotton-Mouton hypermagnetizability begins with its arbiter — the `η` oracle built, characterised, and a sector removed from the plan

**The oracle first, because `η` only ever gets one.** Theory §33.1 records that
of `η`'s two readings only the `F`-difference of `χ` has a route: the
`B`-difference needs `α` on a finite-`B` state, and that SCF is complex while
the CPSCF is real. A static electric field leaves the SCF real, so `χ` on a
field-polarised state is just the shipped analytic `χ` and `∂²χ/∂F∂F` needs
no new object. Built now, before a single term of §33.2's table, so the
assembly has something to be judged against from its first line.

Arbitrated the way an earlier change gate 8 arrived at the hard way: the difference
sequence's own self-convergence on one component held fixed, never a maximum
retaken at each step.

**The first `η` numbers this crate has produced** (water, `LondonPhasePlusTmag`,
`TracePairing`, steps 8e-3/4e-3/2e-3, Richardson-extrapolated):

```text
  self-convergence ratio            3.9997
  |eta|max                          6.300905e-4 a.u.  (the maximum IS a mixed component)
  Delta_eta                        -8.708559e-5 a.u.
  eta_xxxx +2.192907e-4   eta_yyyy +9.167675e-7   eta_zzzz +2.647603e-5
  eta_zzxx +2.963517e-4   eta_xzxz -1.403042e-4
  |eta_abcd - eta_bacd|             1.134e-15   (MEASURED, inherited from chi)
  |eta_abcd - eta_abdc|             0           (imposed by the stencil, asserted)
```

The `ab` residual is a real check rather than a construction: `magnetizability`
measures `χ`'s own `ab` symmetry instead of imposing it, so the oracle inherits
the measurement. `η` is small in this model, which is part of the design —
`|D(h/2) − D(h/4)| = 8.6e-9` on a `6.3e-4` tensor puts the extrapolant's floor
near 1e-6 relative, well below anything the assembly will be judged at.

**And a scoping result that removes a whole sector from the Cotton-Mouton hypermagnetizability.** The `2n+2` rule
needs one second-order object per pairing, not both members — `pairing_term`
takes `(variation, leg_k, leg_l)` and never the other member's solve. Taking
`(BB|FF)` through its `(F,F)` member uses the existing `U^{(FF)}`, so **no
`U^{(BB)}` solve is required at all** and the Cotton-Mouton hypermagnetizability does not have to derive a third
(anti-Hermitian × anti-Hermitian) sector with its own normalization. Written
into theory §33 so it is not re-derived. What remains is genuine assembly work:
`η`'s legs are mixed, so `fourth_derivative` — written for four real Hermitian
legs — cannot be called as it stands and §33.2's parity table has to be
followed term by term.

`η` remains a typed Cotton-Mouton hypermagnetizability refusal on all three surfaces; the Cotton-Mouton mixed pair's three gates
are unchanged and green.

#### The mixed second-order multiplier `ε̃^{(BF)}_o` (theory §33.3.5)

`U^{(BF)}` alone does not finish the Cotton-Mouton mixed pair for the use the Cotton-Mouton hypermagnetizability makes of it. The pairing
functional varies the full variational variable
`x^{(ij)} = (U^{(ij)}_{·o}, Λ^{(ij)} = fε^{(ij)}_o)`; varying the `vo` amplitudes
alone is the reduction theory §6.1 forbids and the first design §5.3 draft was
withdrawn for. The multiplier is now built, in the mixed sector where every
`B`-carrying object is `i` times a real one and conjugation flips the sign of
each `U^{aᴴ}` and `ε^{aᴴ}`.

It is arbitrated by three statements, none of which is a finite difference:

```text
  max|eps~^(BF)_o|                  1.415963e-3   (non-vacuity, asserted first)
  antisymmetry of eps~^(BF)_o       1.905e-14     (eps^(BF) = i eps~ stays HERMITIAN)
  Hermitian form vs row form        1.032e-14     ((33.7) vs (33.8))
  W~^(BF) antisymmetry              1.032e-15
  multiplier vs 1/2 P F P           1.188e-15     ((33.9) vs (33.10))
```

The Hermitian form comes from the `λ_Bλ_F` coefficient of `ε_o = Vᴴ𝔉V`; the row
form is read off the `oo` rows of `G^{(BF)} = 0` and carries `Σ̃` in three places
the first does not, so their agreement is a real statement about the mixed
sector's metric terms rather than a restatement.

**The third route earned its cost on the first run.** (33.7) and (33.8) share
`𝔉^{(BF)}` with coefficient `+1`, so they are structurally blind to a whole
class of error. The gauge-invariant closed form `W = ½P𝔉P` — which never
mentions a multiplier — caught a sign in the last group of (33.9): because
`ε̃^B_o` is ANTIsymmetric, `fε̃^B_o U^{Fᵀ} = −(U^F fε̃^B_o)ᵀ`, so that group
subtracts its transpose where the all-Hermitian formula adds it. Both of the
first two gates were green at `1e-14` while that sign was wrong.

What the three do not cover is `𝔉^{(BF)}` itself, which is stated in the theory
and covered instead by composition: its frozen and first-order halves are the
solve's right-hand side and its kernel half is the production kernel at the
solved density, so the Cotton-Mouton mixed pair density gate moves if either is wrong.

**Two scoping statements recorded in theory §33.3.6, one of them a correction.**
The per-pairing result removes the `U^{(BB)}` solve — it does not remove §33.2's
two rows written with `P^{(BB)}`. In the bracket form the crate implements those
rows carry the pure-quadratic `P^{(BB)}_UU` block, which is built from the
first-order amplitudes and costs nothing. All three pairings are now reachable
from objects that exist.

**The next increment is named with its oracle.** `E^{(BαBβFγ)} = −∂χ/∂F` is a
`2n+1` third derivative needing no second-order solve beyond the Cotton-Mouton mixed pair's, gated by
the first `F`-difference of the analytic `χ`. Every one of its terms is an
object that now exists except `F^{(BB)}_frozen`, whose three halves are derived
in §33.4. Building it under a THIRD-order oracle puts every hard
magnetic-sector object under measurement before it is buried in a fourth-order
sum.

### The dc-Kerr oracle — the `O(ω²)` suspicion confirmed, located, and costed

**The gate an earlier change named as the one it could not build.** `γ(−ω; ω, 0, 0)`
against the second field difference of the analytic `α(ω)`: an object outside
the `2n+2` assembly, reached by expanding
`α_{ab}(ω; F) = α_{ab}(ω) + β_{abc}(−ω;ω,0) F_c + ½ γ_{abcd}(−ω;ω,0,0) F_c F_d`
and differencing in the static field, which is smooth even though the
frequency argument is not.

**Two questions, kept apart — and the first posing of the first one was
wrong.** The gate initially ratioed `max_components |analytic − D(h)|` at two
steps. That is a maximum over many independent `O(h²)` errors, and when the
arg-max moves between steps its ratio is not the ratio of any one error: the
`ω = 0` leg kept its component and read **3.997**, the `ω = 0.02` leg switched
from `γ[2][1][2][1]` to `γ[2][2][2][2]` and read **3.498** — correctly
rejected, but for a reason about the metric rather than the physics. The
arbitration is now the difference sequence's own self-convergence,
`|D(h)−D(h/2)| / |D(h/2)−D(h/4)|`, on one component held fixed. It never
mentions the analytic value, so "is the difference converging?" is answered
separately from "does it converge to the analytic tensor?" — which is then the
gap to the Richardson extrapolant.

**The measurement** (water, `|γ|max ≈ 30.4`, step 8e-3 halved twice):

| `ω` | self-convergence | gap to the extrapolant | ratio on doubling `ω` |
|---|---|---|---|
| 0.00 | 3.9963 | **1.741e-6** | — |
| 0.01 | 3.9963 | 1.828e-4 | — |
| 0.02 | 3.9963 | 7.318e-4 | **4.004** |
| 0.04 | 3.9963 | 2.937e-3 | **4.013** |

The self-convergence ratio is identical at every frequency, so the difference
machinery is equally healthy and the second column is not an artefact of the
stencil. At `ω = 0` the two routes agree to the extrapolation floor. Above it
the gap follows `ω²` to three figures.

**Which of the two possible answers happened: the oracle shows it.** The
dc-Kerr arguments have no input leg at the output's signed frequency, so they
exercise no output-leg swap at all — and they carry the same `ω²` error
anyway. An earlier change residual was therefore one symptom of a general defect, not
a property of that pairing.

**And the oracle localises it.** `α(ω)` is the crate's first-order frequency
machinery — three paired solves per field and nothing else — so the
first-order solve is not the suspect; what the assembly does with its result
is. Theory §24.9 has the mechanism: (24.2) returns the contracted variable
`Z = X + Y`, which is even in `ω`, and the module builds every leg from it;
the bilinear objects the `2n+2` table contracts need the signed response
`U(±ω) = Z ± D` with `D = ω Δ⁻¹ Z` from the second Casida row — `O(ω)`, odd
in `ω`, entering a fourth-order quantity at `O(ω²)`. That is the observed
order and it explains all three processes at once: static exact (`D = 0`),
THG and dc-Kerr affected but with no internal check that can see it, Kerr
affected and exposed by the output-leg swap.

**So the accurate statement about the shipped tensor, now on every surface:**
the static limit is exact and every finite-frequency value carries a measured
`O(ω²)` model error. It travels as a `warnings` line with every
finite-frequency result rather than living only in the documentation, and the
CLI help, the Python and ASE docstrings and `docs/api.md` all state it with
its size.

**The repair is named and costed, not hand-waved.** `D = ω Δ⁻¹ Z` is
computable with machinery that already exists (`frequency_shift_scale` is
`Δ⁻¹`). What must be derived first is which objects take `U(ω)` and which
take `Z` — the first-order density that couples to a static perturbation is
the `Z` combination, which is exactly why `α(ω)` is right and is a valid
oracle. Guessing that distinction is the error this change exists to avoid
repeating. Stage **signed dynamic-response legs**, gated by this oracle: the gap at `ω = 0.04`
must fall from 2.9e-3 to the 1.7e-6 the static leg already reaches.

### The frequency-dependent `γ` — THG, the optical Kerr effect and the static tensor as one object at four sets of arguments

**Derived first (theory §24), then built.** The result that decides the
implementation: nothing in the `2n+2` term table changes with frequency,
because every frozen operator and every kernel is a derivative of the
TIME-INDEPENDENT energy functional. The frequency enters only through which
response object is substituted, and each carries the frequency it oscillates
at — first order at `ω_x`, second order at `ω_x + ω_y`. The contracted
pair equation sees `ω` only as `ω²`, so the response is even in its frequency
and the twelve `(slot, axis)` legs collapse onto one per `|ω|` group.

**The pairing identity.** For a `§6.3` pairing to be one frequency-consistent
object its two members must carry the same frequency, and the sum rule is
exactly why they do: `ω_a + ω_b = −ω_σ + ω₁ = −(ω₂ + ω₃) = −(ω_c + ω_d)`.
Asserted, with the sum rule, rather than trusted.

**The static limit is an identity, not a plot**: all four frequencies zero
reproduces `response::second_hyperpolarizability` in **0 of 81 components
differing in any bit**, spending the **same nine solves** — the count is
asserted too, because equal tensors from different work would be a
coincidence rather than the same calculation. `ω = 0` skips the shift term
rather than adding an exact zero, which is what makes that possible.

**The resonance behaviour is the measured result.** The object frequencies of
THG are `{ω, 2ω, 3ω}`, so there are three resonance conditions and the
lowest is the THREE-photon one at `ω_I/3`. On the gate's water fixture
(`ω_I = 0.475696` Eh from the independent RPA spectrum), walking to
20/50/80/95/99.5 % of `ω_I/3` grows `max|γ|` **31.3 → 37.4 → 55.8 → 81.4 →
96.5** and the last admissible point sits **0.5 %** below the predicted pole.
From the CLI, on `water.xyz` in Ångström (`ω_I = 0.658062` Eh, so the THG pole
is at `0.219354`): `max|γ|` goes **9.72** (static) **→ 9.88** (`ω = 0.03`)
**→ 24.3** (`ω = 0.20`, 91 % of the pole), and `ω = 0.219` is refused naming
the object (`the first-order leg 0 is solved at |ω| = 0.657000 Eh`, inside the
`1.0e-2` window of `ω_I`). The pole location is a prediction of the frequency
bookkeeping checked against an object that knows nothing about the assembly —
the one gate the static limit cannot provide, since at `ω = 0` every label
collapses.

**Kleinman at finite frequency is dispersion, not error.** The tensor is
symmetric only under permutations of the (index, frequency) pairs, so the
24-permutation residual is reported as a dispersion measure: **3.5e-16 →
1.64e-4 → 6.54e-4 → 1.46e-3** at `ω = 0, 0.01, 0.02, 0.03` on the gate
fixture, and **6.03e-16 → 5.89e-4 → 1.27e-1** from the CLI at
`ω = 0, 0.03, 0.20`.

**And the identity that survives at finite ω turned out to be two identities,
the second of which is an open question.** "Legs permuted with their
frequencies" covers (a) swapping two input legs at the same frequency, which
the assembly imposes structurally, and (b) swapping an input leg with the
Output leg at the same frequency — the lossless overall permutation symmetry,
equally true of the exact response but not imposed by the `2n+2` assembly,
which reads `variations[p]` for the slot pairs (0,1), (0,2), (0,3) and so
gives slot 0 a role the other three do not have. Reported as one number, (b)
was being printed under the word "gate". They are separate numbers now:
`intrinsic_asymmetry` (a gate) and `overall_permutation_residual` (measured).

Of the four processes only the optical Kerr effect makes (b) testable —
`(−ω; ω, ω, −ω)` puts slot 0 and slot 3 both at `−ω`, while THG and dc-Kerr
have no input leg at the output's signed frequency, so their residual is an
Exact zero for want of anything to compare, which the gate asserts as an exact
zero so that "untested" cannot read as "passed". On water, at the same
arguments and on the same tensor, the Kerr **output-leg** residual is
**2.844e-8 → 1.145e-7 → 4.692e-7 → 2.059e-6** at `ω = 0.005, 0.01, 0.02,
0.04` — ratios **4.025, 4.099, 4.388** on each doubling, a `ω²` law with the
next even power showing through — while the **input-leg** residual on the very
same runs stays at **7e-18 … 6e-17**. The CLI fixture corroborates it from a
different geometry (**2.967e-8 → 7.185e-6** over `ω = 0.005 → 0.08`, ratios
4.00/3.99/3.96/3.83), where THG and dc-Kerr — which have no output-leg swap to
perform — sit at **~1e-16** throughout. Solver noise does not scale as `ω²`. This is a systematic `O(ω²)` asymmetry of the
assembly, and the leading suspect is named rather than guessed: the
even-in-`ω` collapse identifies a leg at `+ω` with a leg at `−ω`, exact for
the contracted pair variable `Z = X + Y` but not for the `X`/`Y` split the
second-order pairs consume, and `X − Y = O(ω)` enters a fourth-order quantity
at `O(ω²)` — exactly the observed order. A gate pins the law (a ratio in
[3.5, 4.5] on doubling `ω`) rather than a tolerance, so the day the cause is
found the gate fails loudly instead of quietly passing.

**Damping is an input that refuses by name.** `DynamicGammaOptions::damping`
and `--gamma-damping` exist so the deferral is reachable and quotable:
`ω → ω + iΓ` makes the paired operator complex symmetric (not Hermitian), so
CG and MINRES do not apply and the missing piece is a COCG/QMR solver — damped dynamic response. The refusal says why faking it is wrong: adding `iΓ` and taking
the real part of an undamped solve is the undamped response with a wrong
denominator. It fires **before the SCF** (0.017 s), so being told the solver
does not exist costs nothing.

**All three surfaces, and the arguments printed in standard notation.** CLI
`--gamma [--gamma-process static|thg|kerr|dc-kerr] [--gamma-omega W]
[--gamma-damping G]`, `gxtb_native.second_hyperpolarizability(...,
process=, omega=, damping=)` and `GxTB.get_second_hyperpolarizability(...)`,
with the registry row `gamma` and the parity gate `test_gamma_parity`. Every
surface prints/returns `γ(−ω_σ; ω₁, ω₂, ω₃)` with the numbers substituted,
so THG and Kerr are VISIBLY the same object at different arguments rather
than two features that happen to share code. `--gamma` is classified cheap in
`cli_matrix` by measurement: 0.034 s (h2), 0.045 s (water static), 0.046 s
(water THG), 0.047 s to the open-shell refusal on the radical.

**One flag, four processes, and every contradiction refused ahead of the
SCF.** A static request carrying a frequency and a named process without one
are both typos whose two halves disagree, so both are refused rather than
resolved by guessing which half the caller meant — in 0.017 s, ahead of the
geometry optimizer and every driver, which is the batch-2 ordering lesson
applied from the start. `--gamma` beside a cell, an open shell, a finite
applied field, `--nn`, ALPB/CPCM-X or a smeared reference each reach their
own typed refusal, and `--gamma` differs from `--beta` in two of those:
solvation and `--nn` are exact for the `2n+1` assembly and refused for
`2n+2`, because there is no difference route to fall back on at fourth order.

**Two bugs the gates caught, both worth recording.** (1) The static
comparison failed by exactly twice each component — `γ = −E⁽⁴⁾` and the new
route was returning `E⁽⁴⁾`. (2) After the sign fix, 40 of 81 components still
differed in their last ulps: `restricted_h_trilinear` is symmetric in exact
arithmetic but not bit-wise, and the new cache computed it in whatever order
the assembly asked first while the static route always computes it in sorted
leg order. Computing in the canonical order closed it to 0/81. A structural
gate now compares the objects (legs, pairs, propagator, field operators) at
`ω = 0` so that a future divergence is localized rather than only detected —
that gate is what turned "disagrees by 2.1e-1" into "the inputs agree bit for
bit, so it is the assembly".

**And a third the CLI smoke caught: a refusal that stated a false
inequality.** One message covered two different reasons, so an object above
the lowest excitation was refused with the window comparison as its
justification — printing `|ω − ω_I| = 9.194e-2 < 1.000e-2`, which is not
true. Past the pole and merely too close to it are now said apart. The same
pass replaced a `{:?}` dump of the object frequencies (`0.43800000000000006`,
which reads as a precision claim about three times `0.146`) with a formatted,
Named line.

**And a vacuous fixture caught by asserting non-vacuity.** The first run used
H2, whose every non-zero `γ` component is `γ_zzzz`; every index permutation
maps it to itself, so the dispersion residual was exactly zero at every
frequency and the gate passed without testing anything. The fixture is water
now and every permutation gate asserts a resolvable mixed-index component
first.

### The Cotton-Mouton mixed pair — the mixed anti-Hermitian × Hermitian second-order pair

**The derivation came first, and it is written out.** Theory §33.3 was a
statement of results; it is now a step-by-step derivation (§33.3.0–§33.3.4)
because a MIXED-sector pair does not reduce to §3.1 with relabelled legs. Two
facts are kept apart there: `T^{(ab)}` is Hermitian for every pair (proved term
by term), so Hermiticity is not what changes; what changes is the
PARAMETRIZATION. For a real `X` (Hermitian sector) `X + Xᴴ = 2 Sym(X)` and the
constraint fixes the symmetric part; for `X = iY` with `Y` real (the
anti-Hermitian sector a `(B,F)` product lives in) `X + Xᴴ = 2i Anti(Y)` and it
fixes the antisymmetric part. **The constrained and the free halves swap**, so
`U^{(BF)}_oo = −½T^{(BF)}_oo` written with a complex `T` is true but does not apply here:
in the production variables the rule is `Anti(Ũ_oo) = −½T̃_oo`. The metric
terms of §3.3's right-hand side also lose their `(a,b)`-symmetric partner,
because the field leg has no metric response at all, which removes one member of
each pair and leaves the surviving sign to come from `Σ̃ᵀ = −Σ̃` alone.

**The Cotton-Mouton mixed pair built and gated** (`src/magnetic/mixed_pair.rs`, driven by
`magnetic::cotton_mouton::mixed_magnetic_field_pairs`): nine `U^{(B_α F_γ)}`
solves against the same anti-Hermitian operator the magnetizability inverts, in
the crate's fixed-projector form. Gated on water against the
Richardson-arbitrated central `F`-difference of the analytic `P^B` — a
difference of two analytic first-order densities, not of energies, so it tests
the one thing the pair adds: **ratio 4.0006**, gap **9.322e-8** relative on the
largest element and **5.0e-7** element-wise on the matrix's own scale. The
structural identities are measured, not imposed: the normalization's
antisymmetry **3.509e-15** and `A^{(BF)}`'s **2.244e-16**.

**The `λ`-chain was measured before being built, as theory §33.2 asks**, and the
measurement is reported for what it is: an upper bound of **1.827e-3** of the
right-hand side, step independent across three displacements — three and a half
orders above what the gate says the omission costs, because displacing the
shell charges rebuilds the whole unified-exchange input set and not `λ` alone.
The gate is the arbiter; the term stays out and the bound is labelled a bound.

**`hessian::cpscf::KernelSectors`** splits the Hermitian kernel into its
pair-local families and the exchange, because they reach `B` through different
chains: the pair-local ones only through the Mulliken phase (so their part of
`F^{(B)}_P[D]` is a Hadamard product with `θ`) and the exchange only through
the metric slots (so its part is the metric-slot derivative at `D`). Applying
the production kernel whole and Hadamard-multiplying would put the exchange
through the pair-local chain. `KernelSectors::All` is addend-for-addend
identical to the previous single path.

**The observable is still refused, and that is the point.** the Cotton-Mouton mixed pair produced the
missing object, not a number: `η` needs the Cotton-Mouton hypermagnetizability assembly of §33.2's term table
over both pairings with their difference reported, so
`cotton_mouton_hypermagnetizability` refuses exactly as before — the stage it
names moved from the Cotton-Mouton mixed pair to the Cotton-Mouton hypermagnetizability and nothing downstream changed. Every surface
that pinned the old stage name was updated to the Cotton-Mouton hypermagnetizability and to say that the Cotton-Mouton mixed pair landed.

**`cotton_mouton`'s `uhf` default fixed from 1 to 0.** It was the only molecular
entry point defaulting to an open shell, so
`gxtb_native.cotton_mouton(numbers, positions)` on closed-shell water refused
naming a "collinear open-shell" reference while `GxTB.get_cotton_mouton`
(passing `uhf = 0`) named "closed-shell" — two surfaces describing different
systems, which `test_cotton_mouton_parity` asserts they must not. Safe because
the entry point is refusal-only. `magnetizability`'s `uhf = 1` is left alone: it
returns numbers and its default may be deliberate.

**Two PRE-EXISTING audit reds closed on the way.** `SOURCES` in `src/error.rs`
had gone stale in both directions: `anharmonic/mod.rs` and
`magnetic/j_coupling.rs` no longer construct a typed deferral (the second only
destructures one in a test), and eight files that do — `anharmonic/intensities.rs`,
`elastic/mod.rs`, `nn/train.rs`, `response/excited_optimize.rs`,
`solvation/{cosmors,cpcmx_post,smd}.rs` and `xafs.rs` — were never listed, so
their stage literals were never audited. `error::not_implemented_stage_audit`
is 4/4 again (was 2/4).

### X-ray absorption — EXAFS from the crate's own phonons, and XANES as a typed refusal

**XANES is a refusal, and that is the deliverable.** g-xTB is a VALENCE-ONLY
model: it carries no core shells, so the initial state of a core-level
transition does not exist in it, and neither does the absorption edge `E₀`
that would set an energy origin. That is a model limitation, not unimplemented
work. `xafs::xanes_refusal()` is a typed `NotImplemented` naming the absent
core basis at A core basis for XANES, reachable on all three surfaces (`--xanes`,
`gxtb_rs.xanes()`, `GxTB.get_xanes()`) and registered (`xanes-refusal`) so the
limitation is quotable rather than silently absent. No flag, function or
getter produces a curve under that name, and no route is built on a valence
orbital relabelled as a core one.

**EXAFS `χ(k)`, with the Debye–Waller factor as the centrepiece**
(`src/xafs.rs`, design §11g). A single-scattering path expansion with `S₀²` and
the mean free path as inputs the model does not compute — neither has a
default that could pass for a physical choice, and both are refused by name
when missing. `σ²` comes from this crate's analytic Hessian: the mean-square
Relative displacement `Σ_ν ⟨Q_ν²⟩ |R̂·(L_{ν,a}/√m_a − L_{ν,b}/√m_b)|²`
over the ECKART-PROJECTED genuine modes, which is the connection a standalone
EXAFS code cannot make. It is **never defaulted to zero**: `σ² = 0` is the
physical claim of a rigid lattice at `T = 0`. Gated against the diatomic
Closed form `coth(ħω/2k_BT)/(2μω)` on HF: relative **3.772e-16** at 0/100/300 K,
**5.612e-16** at 1000 K, **5.470e-16** at 3000 K, zero-point
`4.5991554703e-3` Å² — and the near-T-independence below ~1000 K is the
physics, not a bug (an ≈ 4000 cm⁻¹ stretch is ≈ 5700 K, so `σ²` is
zero-point dominated; water measures `4.836171e-3` Å² at 300 K against
`4.836151e-3` at 77 K). Where a soft mode governs the pair, the temperature
dependence is the whole signal and it is there: CO₂ from an oxygen absorber,
10 → 2000 K, gives `σ²` **1.2148e-3 → 2.0720e-3** Å² on the C shell at
1.16 Å and **1.5743e-3 → 3.5186e-3** Å² on the O···O shell at 2.32 Å — the
far shell both larger and rising faster (×2.23 against ×1.71), because the
667 cm⁻¹ BEND moves the two oxygens against each other while barely
stretching the C–O bond, and the first shell's transform amplitude falls
5.0507 → 4.4685 across the same range. That is the connection working.

**Molecular and periodic**, because the periodic path list is the lattice
image sum the crate already does: one `pair_images` sweep, merged by element
and radius into degeneracies. Gated on the exact simple-cubic shell list
`[(3.0, 6), (4.2426, 12), (5.1962, 8), (6.0, 6)]`. A periodic cell must supply
`σ²` — the crystal value is a Brillouin-zone integral and a Γ-point sum over
one cell is not it (Periodic EXAFS Debye-Waller factors), refused before the scattering file is
even opened.

**Provenance, with the CPCM-X obligation.** The amplitudes `|F(k)|` and phases
`φ(k)` are a required input from a relativistic atomic calculation g-xTB does
not perform. `ScatteringData::from_text` refuses a table without a
`# provenance:` line, a missing element is `missing_scattering_refusal(Z)` at
Relativistic scattering phase shifts naming `Z`, and every provenance string is echoed in
the report and written into the spectrum header. No table ships with the
crate: none could be justified for this model, and numbers whose origin is "a
table somebody found" must not appear under this crate's name.

**The transform, with its window stated.** `χ̃(R)` by direct quadrature with a
Hanning taper of stated width (refused if wider than half the `k` window). The
file follows `--ir-spectrum` house style and states the axis, the window, the
taper, the `k`-weight, the `σ²` source and temperature, every provenance line,
and what the numbers are not — `χ(k)` is not an absorption coefficient, `R` is
conjugate to `2k` and is not a bond length, `|χ̃(R)|` is not a radial
distribution function. A phase-free shell at 2.5 Å transforms to a peak at
**2.5000 Å**, and doubling a degeneracy doubles `χ` to **0.000e0**.

**Every validation ahead of every driver.** `cli::prepare_exafs` refuses all
thirteen incomplete combinations — the four required inputs by name, index
bounds, the `k` window, the taper, the cutoff, the `σ²` length, the periodic
refusal — before the optimizer, the SCF and the Hessian, and this was verified
by running the binary on each one: every refusal returns in **≤ 0.04 s**,
against **0.26 s** for a complete water run. The first draft left the `S₀²`
and mean-free-path range checks to the library, which meant `--exafs-s02 0`
paid for a full Hessian before being told `0` is not a value; the smoke test
found it and the checks moved forward. This is the rule the wave-43
`--opt-excited` bug earned.

**Surfaces**: `--xanes`, `--exafs` and eleven `--exafs-*` flags; `exafs` and
`xanes` in Python; `get_exafs` and `get_xanes` in ASE; two registry rows, two
`docs/api.md` rows, two surface-parity tests, `cli_matrix` flags rows +
Expected needles + three probes.

**Two PRE-EXISTING Python-surface defects fixed on the way**, both found by
the gates the new rows had to pass. (1) `to_py_err` mapped every crate error
to `ValueError`, so the typed roadmap deferrals raised the wrong exception:
the docstrings, `docs/api.md` and the parity tests have said "raises
`NotImplementedError` naming the Cotton-Mouton mixed pair" for some time, a caller who wrote
`except NotImplementedError` to branch on "this model cannot do that" caught
nothing, and every test asserting the promised type was red.
`GxtbError::NotImplemented` now raises `NotImplementedError`; every other
variant keeps `ValueError`. (2) Five wrappers in `gxtb_native` — `magnon`,
`magnetizability`, `cotton_mouton`, `mcd`, `td_ecd_giao` — were missing from
`__all__`, so the raw PyO3 functions SHADOWED them in the package namespace,
which is the exact failure every comment in that list warns about.

### The vibronic wave — anharmonic intensities, excited-state optimization, Franck–Condon

**A new energy-derivative surface: the mixed `(R, R, F)` third derivative.**
`response::cubic_force::analytic_third_derivatives_along` takes the `Slot` API
of the `2n+2` engine one order down: displacement patterns and uniform-field
axes in any combination on the `2n+1` assembly. It fills design §13's empty
`(R, R, F)` row, which is `∂²μ/∂R∂R` — the geometry derivative of the atomic
polar tensor, and the electrical anharmonicity of the infrared intensities.
Gated against a Richardson-arbitrated central difference of the analytic APT:
**25 elements arbitrated, ratios 3.94–4.10, worst gap 2.5e-10 on a 1.68e-1
scale (1.5e-9 relative)**. A pure-nuclear request routes to
`analytic_cubic_force_constants_along` and is asserted BIT-identical to it,
so there is one engine and not two.

**Anharmonic IR and Raman intensities** (`anharmonic::intensities`, the design notes
§11d): mechanical anharmonicity from the first-order vibrational wavefunction
in `Φ_ijk` and electrical anharmonicity from the second (and, for `μ`, third)
property derivative, each switchable and each named on every band
(`AnharmonicContent`). Fundamentals, overtones and combination bands are
reported separately, each beside its double-harmonic value — exactly `0.0`
for the two forbidden kinds, which is what makes the correction visible. The
FORCE-FIELD route is on the report, so an intensity whose mechanical part came
from a mode-differenced field cannot present itself as analytic. `∂³α/∂q³` is
a fifth energy derivative and is a typed `NotImplemented` naming fifth-order energy derivatives,
never a silently dropped term. Truncation stated on every run: first order in
the wavefunction, property surface at second order — Not the complete VPT2
intensity term list.

**Excited-state geometry optimization** (`response::excited_optimize`, the design notes
§11e): the L-BFGS minimizer on the analytic excited-state gradient with the
root followed by its amplitude vector rather than its index. A crossing is
recorded and the gradient RE-SOLVED at the followed root; a character change
is reported (or refused on request); both the step-to-step and the
since-the-start overlaps are in the step table, because a slow drift shows
only in the second. The adiabatic excitation energy is reported only when the
caller supplies the optimized ground-state energy, and is withheld by name
otherwise rather than replaced by the vertical one. `ExcitedStateGradient`
gained `ground_energy` / `excitation_energy` / `total_energy` so the value and
its derivative travel together.

**Franck–Condon / Duschinsky vibronic spectra** (`vibronic`, design §11f),
newly reachable because the analytic excited-state Hessian exists: `J` and `K`
between the two optimized geometries with the excited one ECKART-ALIGNED
(mass-weighted Kabsch through the Horn quaternion, which cannot return an
improper rotation) and `max|(JᵀJ − 1)|` measured; then the multidimensional
factors by a Doktorov-type recursion derived in the module docs from its
generating function. Gated against closed forms rather than another
implementation: the three-dimensional displaced-oscillator POISSON limit to
**1.2e-13 relative over 395 lines**, the one-dimensional squeezed-vacuum
`|⟨0|0⟩|²` and `⟨0|2⟩` to **12 digits** with odd overtones exactly zero, a
state against itself (orthogonality residual **8.9e-16**), and the sum rule
rising monotonically **0.587 → 0.841 → 0.990 → 0.9999985 → 0.99999999999999**
with the truncation. The written spectrum's header states the axis, the
truncation, the achieved sum rule and what the intensity is not.

**Surfaces**: `--anharm-intensities[-raman|-mu3]`, `--opt-excited K`,
`--fc-spectrum PATH` with `--fc-max-quanta` / `--fc-max-total` /
`--fc-broadening`; `anharmonic_intensities`, `optimize_excited_state`,
`franck_condon` in Python; `get_anharmonic_intensities`,
`get_optimized_excited_state`, `get_franck_condon` in ASE; three registry rows
and three `docs/api.md` rows.

### The high-order nuclear derivatives — VPT2's fourth derivative named, the solvation reachability table, the three surfaces closed, and the heavy-gate backlog's pair cache

**VPT2 already read the analytic fourth nuclear derivative; now it says so.**
`anharmonic::analytic_force_field` has taken `Φ_iijj` from the `2n+2` engine
(`response::quartic_force::analytic_quartic_force_constants_along` on the mode
patterns) — no finite difference was anywhere on that path. What
was missing was the statement: the route was a bare `AnharmonicOptions::analytic:
bool` and no surface could read which one ran. Replaced by
`anharmonic::AnharmonicRoute` (`Analytic` / `ModeDifferenced`) with `label()`,
`tag()` and `parse()`, carried as `CubicForceConstants::route` and
`AnharmonicReport::route`, printed by the report (including a line naming which
fourth derivative VPT2 consumed) and selectable on all three surfaces:
`--anharm-route`, `anharmonic(route=)`, `get_anharmonic(route=)`, with `route`
and `route_label` in the result dict. New gate
`the_analytic_fourth_derivative_matches_the_richardson_arbitrated_mode_differences`
holds the analytic `Φ_iijj` against second differences of the analytic Hessian
at `h`, `h/2`, `h/4` with the ratio asserted into `[3.5, 4.5]` before the
comparison is believed. Three-surface status: Rust / Python / ASE all wired.

**Solvation × derivative order, measured and tabulated.**
`tests/solvation_reachability.rs` walks (ALPB, CPCM-X electrostatic, CPCM-X
post-scf, CPCM-X scf) × (closed, open) × orders 1–4 and prints one line per
cell; the table is transcribed into `solvation::mod`'s documentation. Every
cell answers except open-shell CPCM-X at orders 3 and 4, which refuse with
`GxtbError::NotImplemented { stage: "arbitrary-order response (design §4b: open shell = per-spin Jet
densities, after the periodic open-shell response)" }` — reached and asserted by
`open_shell_cpcmx_high_order_refuses_with_its_stage`. A second gate asserts the
positive direction (a solvated high-order value is not the gas-phase one).
CPCM-X parameter provenance is restated on every surface touched.

**The molecular analytic 3rd/4th on all three surfaces.** New
`response::quartic_force::analytic_quartic_force_constants_block` (the quartic
sibling of the cubic block route) with `analytic_quartic_force_constants_block`
in Python and `get_analytic_quartic_force_constants_block` in ASE, a registry
row, a `docs/api.md` row and a surface-parity test. New CLI flags
`--cubic-tensor` / `--cubic-tensor-save` (the full molecular Cartesian `Φ_abc`
with its measured residuals, written rather than printed) and
`--quartic-cartesian` (explicit Cartesian coordinate quadruples), plus
`AnalyticCubicForceConstants::export_text`. `--quartic-block` now routes
through the new library entry point instead of building its quadruples in
`cli.rs`. Each new flag has a `tests/cli_matrix.rs` row and its refusals are in
`EXPECTED`.

**PERF / design §12 (the heavy-gate backlog): the pair-keyed raw-overlap cache.**
`response::cubic_force::triple_frozen_directions` materialized three
`S^{(jk)}` blocks per triple although each depends only on the pair, so an
`O(ndof³)` sweep was recomputing an `O(ndof²)` set. `PairOverlapCache` keys
them on the pair of slot indices — a Cartesian coordinate or a pattern index,
which is what lets the full-tensor and directional routes share one
implementation — with an explicit budget
(`AnalyticCubicOptions::pair_overlap_cache_mib`, default 512 MiB, `0` = off)
and a documented rule: nothing is ever evicted, admission stops at the budget,
because every pair recurs `O(ndof)` times and carries no recency signal to
evict on. `OverlapCacheStats` travels on the result and is narrated by the
report. In `quartic_force::quadruple_frozen` the order-3 Route-A seed of block
(D) was rebuilt three times per slot (twelve per quadruple) for evaluations
that differ only in their densities; it and the per-pair seeds of blocks (C)
and (E) are now per-quadruple memos. BIT-IDENTITY is gated, not assumed:
`the_pair_overlap_cache_is_bit_identical` compares the cached and uncached
tensors `to_bits`-equal element for element, closed shell and open shell, and
a whole-tree probe finds every printed bit pattern byte-identical to the
pristine checkout. The gate earned its keep immediately: the first key tried
(the unordered pair) passed on the tensor and failed on the open-shell
`permutation_asymmetry`, whose samples are assembled in the reversed slot
order — a mixed second derivative is a convolution enumerated in the Jet's
multi-index order, so the same two directions with their roles exchanged sum
the same products in a different order. The key is ordered for that reason.

**And what the measurement says, stated because it contradicts the
expectation.** The cache removes 79 % of the `materialize(RawOverlap)` calls
(167 → 35 on water's full tensor) and that buys essentially nothing in wall
time: the `timing_probe_one_frozen_triple` cold/warm split is 1.630 s → 1.629 s
per triple on the molecular NaCl pair (0.1 %). The probe also settles design §12
The heavy-gate backlog's open entry: one frozen triple on the NaCl Γ cell costs **481.4 s** against
**1.63 s** on the same two atoms without a lattice, with the `3N` legs at
21.7 s and a whole analytic periodic Hessian at 111.6 s — the periodic
density-Jet frozen functional is the cost, by a factor of 295, and it is now
the named PERF target. The quartic seed memos, which do sit on the
frozen-functional path, moved: 254.6 s → 237.3 s and 146.7 s → 129.0 s on
water against the pristine tree.

### An earlier change (checkpoint): periodic cubic force constants, periodic β, the DFPT product space

**Periodic analytic cubic force constants.** `--cubic-fc` now takes the
analytic 2n+1 route on the BvK supercell for closed-shell cells (assembly
restricted to the triples touching the home cell); `--cubic-fc-route
hessian-differences` keeps the central differences of the analytic
supercell Hessian as the cross gate. Python `cubic_force_constants(route=)`
and ASE `get_cubic_force_constants(route=)` carry the same choice and report
`route` and `provenance`. Under PBC the AES `F_R` rows of the legs are still
finite-difference rows (the periodic AES F_R ledger item), and the result says
`Provenance::FiniteDifference` with a `WARNING [provenance]` line. The heavy
Richardson gates are written but not yet run to completion.

**Periodic first hyperpolarizability** (`dfpt::field_beta`, theory §23):
the symmetric 2n+1 β on the `k` stack with the covariant `i∂_k` leg that a
crystal adds, `∂_kU` in closed form, and the Hellmann–Feynman route on
`k`-stacked second-order field responses as its interchange partner. Library
entry points `periodic_hyperpolarizability` and
`periodic_hyperpolarizability_hellmann_feynman`; the CLI/Python/ASE surfaces
follow once the remaining gates are run.

**Fixed.** `phonon::supercell::build_supercell` reset the spin multiplicity of
every supercell to a singlet; it now replicates the spin state
ferromagnetically (`N(M−1)+1`). The frozen H0-anisotropy Hessian block was not
bit-reproducible across thread counts (rayon grouping); it now sums over a
fixed partition.

**Specification.** design §19 fixes the design target of the response engine:
`q` × temperature × spin representation × perturbation on the spinor density
response `δP_{ss'}(k, k+q)`, with the multiplier rules and the gates that keep
`q = 0`, `q → 0` and the commensurate supercell separate.

### CPCM-X complete in two modes, the CLI command layer

**CPCM-X is complete — energy, analytic gradient and analytic Hessian,
molecular, closed and open shell — and ships in two modes.** `--cpcmx SOLVENT`
now selects the full model: the conductor-limit electrostatic core, the
COSMO-RS restoring free energy, the SMD/CDS term for every solvent with
descriptors, and the ring, standard-state, thermostatic and empirical-shift
corrections. `--cpcmx-mode post-scf` is the reference method (the SCF holds
the conductor core; the non-electrostatic half is added on the converged
charges with `dq/dR` carried through the gradient and, in the closed-shell
Hessian, `Σ_A v_A d²q_A/dR²` obtained as the mixed third derivative
`∂³E_λ/∂R∂R∂λ` of the SCF functional with a fixed shell potential
`λ Σ_A v_A q_A` — the symmetric 2n+1 assembly on the 3N nuclear legs plus one
extra first-order solve, `PerturbationKind::ShellPotential`; the pairwise
second-order route stays as the cross gate and the open-shell route —
`solvation::cpcmx_post`). `--cpcmx-mode scf`, the default, is a **variational
variant the reference does not have**: `∂G_res/∂q` enters the SCF
(`solvation::restoring_charge`, reverse-mode through the geometry-only linear
maps so the per-cycle cost is independent of the atom count) and
`∂²G_res/∂q²` reaches the CPSCF kernel through the new
`SolvationState::charge_kernel_action` — the shared kernel path used to
substitute `charge_potential(δq)` for `K·δq`, exact only for a quadratic
form. `--cpcmx-mode electrostatic` and `--cpcmx eps:VALUE` keep the core
alone. Python (`cpcmx_mode=` on `calculate`, `hessian`, `frequencies` and
their report variants) and ASE (`GxTB(cpcmx_mode=)`, `get_hessian`,
`get_frequencies`) carry both modes. `docs/solvation.md` §0 states why the
two are different methods; `tests/cpcmx_full.rs` pins, in both modes, that
the gradient is the derivative of the energy and the Hessian of the gradient
(Richardson ratios), that the post-SCF total reproduces the transcription
report, and that the two modes differ by a second-order amount.

**Provisional parameters, stated on every run.** No CPCM-X constant was fitted
to g-xTB; the COSMO-RS constants, the solvent σ-surfaces and the SMD tensions
are CPCM-X's `gtb` (default) and `xtb` sets, transferred as shipped. The four
SMD tables (`smd_radii.tsv`, `smd_descriptors.tsv`, `smd_{gtb,xtb}_other.dat`)
are transcribed by `tools/import_numsa_smd.py`; development record §5.1 records the
sources. Two reference conventions are copied deliberately: the SMD probe is
0.4 bohr and the oxygen radius increment is added in bohr (`smd_complete`
module doc); the SMD SASA uses numsa's 110-point grid.

**Defects closed by the audit.** `geometry_dependent_energy`
divided `ΔG_cc` by 627.509 although the reference keeps it in Hartree — a
transcription error every derivative gate was blind to, caught by the new
report cross-gate; the first draft of the full model omitted `ΔG_shift`; a
finite magnetic field with the post-SCF mode would have returned before the
correction (now refused by name); the frozen-kernel engine and the strain
functional now key their one solvated configuration (molecular post-SCF
CPCM-X) on a single predicate, so the guard and the channel cannot disagree.

**Lifted.** The anharmonic driver's CPCM-X refusal (every solvated Hessian is
analytic now; the frozen-P CPCM block dispatches to the Jet blocks, the FD row
is a test-only oracle). The `tests/cli_matrix.rs` entry for that refusal is
deleted; entries for the two new `--cpcmx-mode` refusals are added.

**CLI command layer** (`src/cli/commands.rs`): `gxtb-rs command input.xyz
[Options]` with `energy`, `optimize`, `hessian`, `spectra`, `orbitals`,
`response`, `excited`, `stress`, `cell-optimize`, `elastic`, `phonons`,
`periodic`; `--help` is a short overview on stdout, `COMMAND --help` the
per-command reference, `--help-all` the complete flag list. A word that names
an existing file is an input, not a command. The classic
`gxtb-rs [OPTIONS] INPUT.xyz` syntax is unchanged.

### The response-solver controls, a reported Hessian, and attribute access on results

**The six design §2.2 response-solver controls on Python and ASE.**
`ResponseSolverConfig` has carried all six since the response-framework foundation, but only
`response_max_iterations` was reachable from Python — a caller could not loosen
the CG tolerance, tighten the acceptance threshold, or move the degeneracy
screen. Every `#[pyfunction]` that ran a response now takes
`response_tolerance`, `response_accept_residual`, `response_divergence_factor`,
`response_min_denominator` and `response_preconditioner_floor` alongside the
existing cap, and all six are `GxTB(...)` constructor options inherited by every
response getter (a per-call keyword still overrides for that call). The 37
hand-repeated `solver_config.max_iterations = cap; validate()` blocks are one
helper, `response_solver_config(ResponseSolverOverrides { .. })`, which applies
Only the overrides the caller passed — so an untouched control keeps its the design notes
§2.2 default bit-for-bit and the bit-parity snapshots cannot move.

Two of the retired open-coded blocks (`born_charges`'s `dfpt` branch and
`dielectric_tensor`) assigned the cap without calling `validate()`, so
`response_max_iterations=0` reached the solver; routing them through the helper
closes that.

**The relaxed Hessian now carries the whole solver config.** It used to arrive
as the two scalars `(cg_max_iterations, cg_tolerance)` and `relaxed_total`
re-defaulted the other four, silently dropping an `accept_residual` /
`divergence_factor` / `min_denominator` / `preconditioner_floor` a caller had
set. `analytic_hessian_report_with_solver` is public for the same reason: the
Python surface needs a seam to reach the Hessian's CPHF.

**`hessian_report` / `frequencies_report` (new, three surfaces).**
`gxtb_native.hessian` returns a bare `PyArray2` and `frequencies` a bare
`PyArray1`; the ASE calculator's `_record` returns a non-dict unchanged, so
`get_hessian()` never updated `calc.converged` and a user who checked the flag
after a Hessian got a stale answer. `hessian::harmonic_analysis_report` and
`HarmonicAnalysisReport` are the new library entries (the existing
`HessianReport` and `analytic_hessian_report` already carried the verdict);
`gxtb_rs.hessian_report` / `frequencies_report` return dicts with `converged`,
`max_residual`, `antisymmetry`, `provenance`, `warnings` and `messages`; and
`GxTB.get_hessian()` / `get_frequencies()` route through them, so the report is
filed on the calculator while the return types are unchanged.
`get_hessian_report()` / `get_frequencies_report()` hand it back instead.
`hessian` / `frequencies` keep their bare-array returns on every surface, and
now also surface the numerical engine's verdict, whose displaced SCFs run on
rayon workers and therefore never reached the thread-local warning sink.

**Attribute access on results.** Every dict `gxtb_native` returns is a
`ResultDict` — a `dict` SUBCLASS resolving keys as attributes
(`res.isotropic`), applied once over `__all__` rather than at ~45 return
statements. `isinstance(res, dict)`, `**res` and `json.dumps` are unchanged and
the dict form remains the contract. A missing name raises `AttributeError`
listing the available keys. One key collides with a `dict` method today —
`analytic_quartic_force_constants(...)["values"]` and the nested
`["dos"]["values"]` — and is documented rather than renamed; a test enumerates
every key from the `set_item` literals in `src/python.rs` and fails on a new
collision.

**Per-function `TypedDict`s in `gxtb_rs.pyi`**, replacing the blanket
`_result = dict[str, Any]` that type-checked `result["tensro"]` as happily as
`result["tensor"]`. The point is the drift gate:
`python/tests/test_result_stubs.py` parses the `set_item` literals out of
`src/python.rs`, resolves each `def`'s return annotation to its class, and fails
when a key was renamed on one side only — helpers (`set_solve_report`,
`set_report_log`, `set_report_and_solve`, `set_dc_calculation_items`,
`phonon_grid_into_dict`, `run_bands_dos`) handled explicitly.

### ECD rotatory strengths on three surfaces

**`magnetic::ecd`** (new): the rotatory strength of every TD excited state in
Both gauges — `td_ecd`, `td_ecd_from_state`, `rotatory_strengths`,
`EcdSpectrum`. Closed shell (TDA and RPA, singlet and triplet) and open shell
(UHF-TDA, implemented rather than deferred: the spin-orbital amplitudes are a
straight generalization — drop the `√2`, concatenate the α/β blocks with their
own propagators). `TdState::transition_dipole` is reused verbatim; only the
velocity and angular moments are built here, from a global gauge origin
(`MomentOrigin::Global`), not the pair midpoint the magnetic track uses.
`R^length = −(1/2c)·d·ℓ` and `R^velocity = +(1/(2cω))·w·ℓ`, with the magnetic
transition moment stored as its imaginary part rather than as an artificial real
vector.

Every sign was pinned by a measurement, not by inspection: the velocity
oscillator strength `f = (2/3ω)|w|²` reproduces the crate's stored value to
0.000e0 relative (a transposed `(a,i)` block or a lost `√2` dies there), the
complete-basis limit `w → −ωd` forces the gauge ratio to `+1` (measured
+0.982 on the strongest state), and the origin-shift closed form and the
enantiomer flip close the remaining freedom. The cgs factor is derived:
1 a.u. of `R` with `m = −L/2c` is `(e·a₀)² = 64604.75 × 10⁻⁴⁰ esu²cm²`, and
the literature's 471.44 belongs to the `c`-free convention `R̃ = c·R` —
`471.443 × c = 64604.75` is asserted by a unit test.

Gates: over the complete TDA manifold the sum `Σ_n R_n` matches its
occupied–virtual trace closed form to 1.364e-18 on a 3.904e-3 scale; the
Condon sum rule against zero is 6.37e-4 relative and cannot be exact —
`Σ_α r_α L_α ≡ 0` is an operator identity and a finite basis inserts `S⁻¹`
between the factors — so it is asserted at 5e-3 with the cause written down
rather than at a threshold chosen to pass. Origin shift 1.220e-19 against a
1.331e-14 bar with `R^velocity` invariant to 1.626e-19; achiral water and
planar trans-HOOH give 1.72e-18 and 2.17e-18; enantiomers flip to 2.37e-17.
A finding worth the reading: at a gauge origin off the symmetry element,
planar trans-HOOH shows `R^length = 3.33e-4` a.u. — real signal, exactly the
origin-shift closed form, because `L̂ = (r−O)×p̂` is covariant only when `O`
lies on the element; `R^velocity` stays at 5.7e-18 either way.

Surfaces: `--td-ecd` (refused before the SCF without `--td N`), two stick and
two grid columns on `--td-spectrum` with the broadening convention documented
(a unit-height Gaussian weighted by `R`, explicitly not molar `Δε`), the CLI
golden `tests/cli_golden/td_ecd/`, `gxtb_native.td_ecd`, the ASE
`get_td_ecd()`, a Wired registry row and the README / `docs/cli.md` /
`docs/python.md` entries.

**The CLI matrix's two remaining refusals**: with the twelve
previously unclassified flags now in the matrix, the default tier reached
fourteen `--piezo-*`-without-`--piezo` combinations and one `--nn` under a
cell. Both are intentional and already carried a reason in the crate; what was
missing was the matrix's own record, which is what makes an exit-1 a
documented incompatibility instead of a contract break.

### Five routes on three surfaces, the geometry Fock derivative under NN shifts, and the CLI matrix's own contract

**Three-surface wiring** (design §11c): periodic DC
(`dc::periodic_dc_report`), the DC stress (`dc::dc_stress_report`),
hyper-Raman (`response::hyper_raman::hyper_raman_report`), the molecular
analytic quartic force constants
(`response::quartic_force::analytic_quartic_force_constants_report`) and the
molecular analytic cubic force constants
(`response::cubic_force::analytic_cubic_force_constants_report`) now each have
a library report type, a `gxtb_native` function and an ASE method, with
`converged` / `max_residual` / `messages` / `warnings` on every one. The
molecular tensors carry an `analytic_` prefix because the unprefixed names
already belong to the periodic phonon tensors — a collision the contributor found
and recorded rather than overwrote, asserted by
`test_the_molecular_analytic_tensors_are_not_the_periodic_ones`. Measured
native↔ASE agreement: periodic DC and both force-constant routes
BIT-IDENTICAL, the DC stress to 6.6e-21…3.1e-20 relative (the differing
entries are the symmetry-zero off-diagonals, i.e. the rayon reduction),
hyper-Raman within rtol 1e-10 with a field-permutation asymmetry of exactly
0. `DcReport` and the existing `divide_conquer` surface gained the `converged`
flag they had been missing since the DC row landed. Fixture note: These is
INADMISSIBLE for hyper-Raman (on a centrosymmetric molecule `∂β/∂R` vanishes
identically, so the test would compare two zeros), hence HeH⁺ at 302 s
against LiH's 900 s and HF's 2400 s.

**`hessian::fock_geometry` reads the shifted tables**: it built
its parameter view with `parameters.gxtb()` and its coordination numbers and
EEQ-BC basis-charge derivatives from the unshifted store, so under `--nn` the
analytic Hessian, the APT and `dP/dR` were wrong for every class whose table
it consults — the analytic force-loss adjoint contributor measured `F_R` residuals of 8.19e-4
(`cn_covalent_radius`) and 3.06e-6 (`eeqbc_chi`) against an 8.6e-9 floor. All
four entry points now thread `options.nn_shift_view()`
(`gxtb_with_shifts`, `gxtb_erf_coordination_numbers_with_shifts`,
`eeqbc2025_basis_charge_derivatives_analytic_with_shifts` — every sibling
already existed), so the refusal an earlier change put in front of those parameter
points is no longer reached and the force adjoint covers them.

**The CLI matrix's own contract**: `every_parser_flag_is_classified`
had been red — eleven flags and 22 (the piezoelectric family,
the two collinear spin responses, `--alpha-omega`, the two cell-optimizer
tolerances) never got a `FLAGS` row, and an earlier change `--magnetizability` was a
twelfth. All twelve are classified with their arity, domain and cost. The
Raman routing test drove three fallback cases of which two are analytic now
(ALPB since the generic solvation value paths, the open shell since an earlier change); it drives the three that
still fall back instead — an applied field, CPCM-X, and an open shell with a
solvent — so the help's condition list and the code's guards are checked
against each other again rather than against history.

### design §11 (the analytic force-loss adjoint) — the analytic force-loss adjoint, and five mechanism-A parameter legs for the Route-A seed

**The Jet force adjoint** (`nn::force_adjoint_jet`):
`∂²E/∂Δp∂R` for the mechanism-B/C classes through a mixed `(Cartesian, Param)`
`Jet<2,2,6>` Route-A seed evaluated on the density-Jet frozen functional, with
`P^{(R_c)}` on the same Jet variable as the Cartesian leg — so the `(1,1)`
coefficient is `∂²L/∂x∂R|_{P,W} + Tr(P^{(R)}F^{(x)})` in one evaluation — plus
one metric materialization per slot for `S^{(x)}` and `W^{(R)} = ½ d(PFP)/dR`
for the Pulay leg. `3N` CPHF solves per molecule regardless of the slot count.
Gate: worst 1.559e-7 relative over all 117 `(slot, component)` pairs of
the four classes (ratios 3.96–4.01); the sum over classes against the finite
difference of the whole loss 5.095e-8.

**A finding that contradicted the tree, handled without hiding it**:
`hessian::fock_geometry` is not NN-shift-aware — it builds its parameter view
and its coordination numbers from the unshifted tables — so under `--nn` the
analytic Hessian, the APT and `dP/dR` are wrong for `cn_covalent_radius`
(measured `F_R` residual 8.19e-4, `dP/dR` 4.8e-3) and `eeqbc_chi` (3.06e-6 and
1.1e-5) against an 8.6e-9 floor. Rather than paper over it, the force adjoint
Refuses such a parameter point by name, `ForceAdjointReport::fock_geometry_residual`
reports the measured residual, the trainer routes that whole column back to the
exact difference, and a test asserts the refusal list equals the measured
failing set — so it fails loudly when `fock_geometry` is fixed rather than
silently keeping a workaround.

**Five mechanism-A parameter legs**: the Route-A seed now
Places `h0_selfenergy`, `h0_selfenergy_cn`, `shell_hubbard`, `repulsion_alpha`
and `repulsion_zeff`, each at the one read site of the table it lives in — the
H0 shell level `ε_l(CN) = selfenergy − cn_shift·CN` in the matrix builder
(additive; the CN slope multiplies the full seeded `CN(t)`), the charge-sector
shell hardness and the two repulsion element scales (multiplicative, and each
of `η_s`, `α(CN)`, `Z(q)` is homogeneous of degree one in its parameter, so
scaling the assembled Jet is scaling the parameter at every order). The
direction convention matches what the chain expects: additive classes carry
`t`, multiplicative ones `1 + t` (the log direction), which is why both routes
multiply by `B'(x)` alone. `jet::seed::SEEDED_PARAM_CLASSES` is now the single
source of truth for "does a parameter direction exist", read by the seed's own
match arm and by the NN routing, with a test asserting the two agree in both
directions. `nn::force_adjoint` therefore covers **11 of 15 classes**
analytically, up from 6. Gate: the newly analytic columns against the
Richardson-arbitrated difference of the re-converged gradient, worst
1.559e-7 over all nine classes relative (ratios 3.937-4.015).

Still on the finite difference, by name: `hubbard` (it scales the charge
hardness and the MFX exchange hardness, whose `mfx_shell_weight` takes `f64`
hardnesses), `fock_cscale` (baked into the BOCORR pair coefficients at gather
time), `aes_dipole_scale` (a second read site deliberately drops to `f64`, so
seeding only the first would give an incomplete derivative) and `spin_scale`
(which additionally needs the open-shell density response that
`response::geometry_density` refuses outright).

### Fourth increment — the open-shell mixed `2n+2` engine, and the magnetizability on three surfaces

**The open-shell quartic force constants and hyper-Raman**
(`response::quartic_force_uhf`): the mixed `2n+2` engine spin block by spin
block. `analytic_fourth_derivatives_along` dispatches an unrestricted SCF
state here, so the Cartesian quartic entry, the pattern entry and
`response::hyper_raman` serve open shells with no code of their own — the
open-shell frozen-kernel engine refusals of all three are gone, replaced by a route. Per spin: the
`3N` coupled-UCPHF nuclear legs and the three UCPHF field legs; the pairs
through `second_order_pair_response_unrestricted` on open-shell frozen pair
objects (`(R,R)` from the open-shell frozen-kernel engine; `(R,F)` = the
spin-free mixed column `F^{(RF)}_frozen` of production's `F_R` builder at the
unit field plus the per-spin `F^{(R)}_P[P^F]` from the engine's `[1,0]` slot,
`F^{(F)}_P[P^R]` being a proven zero; `(F,F)` the proven zeros); the
`P^{(ij)}_{UU,σ}` blocks and the variations `x^{(ij)}_σ` carrying the coupled
kernel action. The frozen scalars are `quartic_force`'s term list (theory
§6.2/§6.3) read off the OPEN-SHELL density-Jet functional
(`spin_density_jets` / `on_seed_with_spin_densities`), with the
energy-weighted objects spin-summed against the spin-free metric
derivatives — single numbers of the whole tuple, so
`assembly_2np2::fourth_derivative_unrestricted` adds them once (the β copy
carries zeros), exactly as the third-order sibling does. `g_σ` is
`unrestricted_g_bilinear`; `h_σ = h[X_tot, Y_tot, Z_tot]` because the only
non-zero `h` channels are the charge family (the unified exchange is cubic in
`P` and the spin channel quadratic, so their fourth density derivatives
vanish for every spin).

Gates (distorted NH₂ doublet, `tests/analytic_quartic_uhf.rs`): `Φ_abc,4` vs
the Richardson difference of the open-shell analytic cubic force constants
along `R_4` — worst 3.4e-10 on a 1.79 scale, Richardson ratio
3.996 on the largest element, slot-permutation asymmetry 8.8e-14
(measured on the unsymmetrized assembly); the mixed `(R, F, F, F)`
derivatives vs the Richardson difference of the open-shell analytic `β` —
worst 3.4e-9 on 1.72, ratio 3.872, slot-order asymmetry
2.9e-12.

**The magnetizability on three surfaces** (design §11c DoD for an earlier change
library landing): `--magnetizability` prints `χ` in a.u. with the isotropic
value in cm³/mol, the gauge origin (gate N1 is a statement about that choice)
and the measured symmetry residual; `gxtb_native.magnetizability` and the ASE
`get_magnetizability()` return the same numbers with `converged` and
`warnings`; the feature registry gained a `magnetizability` row (Wired) and
the README table, `docs/cli.md` and `docs/python.md` the matching entries.
Molecular and closed-shell, `[experimental]` on every surface.

**Hygiene**: the `NotImplemented` stage audit now passes 4/4 — four more
files listed (`dfpt/electrostriction.rs`, `integrals/cycle_build.rs`,
`optimizer.rs`, `response/quartic_force.rs`), the stale `response/assembly_2np1.rs`
entry removed (it no longer constructs a deferral), three free-form stage
literals given roadmap heads (metallic DFPT, the Ewald structure-factor route, the generic charge value paths), and `is_stage_code`
extended to the compound codes the roadmap actually uses (periodic arbitrary-order response,
the periodic frozen-kernel Jet) instead of one suffix group.

### design §8.2 (the imaginary response and magnetizability) — the static magnetizability χ analytic through the imaginary CPSCF

**`magnetic::susceptibility`** (+1882 lines): `magnetizability(state, options, model,
exchange_antisym)` assembles `χ_αβ = −∂²E/∂B_α∂B_β` of the pair-midpoint
(Peierls) Hamiltonian — deliberately the Hamiltonian `magnetic_field_scf`
converges, which is what makes the oracle gate a gate — as
`E^{(αβ)}|_P + Tr(F^{(α)}|_P P^{(β)}) + Tr(F^{(β)} P^{(α)}) + Tr(F P^{(αβ)})`,
the last in closed form from `CᴴS(B)C = 1` (no second-order density; the
phased `S^{(BB)}` Pulay term falls out of it); unsymmetrized, `χ_αβ = χ_βα`
asserted. `MagneticOperators::build`: the whole pair-local sector (H0 +
anisotropy, the charge stages, AES, D4, repulsion, solvation, vsh, the OFX
λ chain) collapses to one object because `P_eff^{(α)}|_P = 0` and
`P_eff^{(αβ)}|_P = −P0∘θ^{(α)}θ^{(β)}` — the real-slot Fock from
`magnetic_geometry_seeds` — so design §8.1(d)'s `Σ_s v_s pop_s^{(BB)}` is present
for every Mulliken-dependent term at once; plus the three-centre ACP phase
legs, the `T^mag` legs (paramagnetic `−(1/2c)M_α`, the `Θ×t⁽¹⁾` cross term,
the Langevin second order) and the exchange legs. `ExchangeSlots`: `E_x` and
`F_x` are exactly homogeneous quadratic in `S`, so
`[Q(S+λΔ) − Q(S−λΔ)]/(2λ) = DQ(S)[Δ]` is an algebraic identity for every λ
(λ-independence measured: 0.000e0 / 6.1e-16). `imaginary_sector_exchange_kernel`
= `Im F_x(S, iA)`, the operator the shipped finite-`B` Hamiltonian applies.
`finite_field_susceptibility_oracle` = `magnetic_field_scf` with tightened
thresholds (the stale "needs a test-only scf_complex" refusal replaced: it
had landed). `assert_imaginary_sector_is_exchange_only()` executes design §2.1
the density-dependence classes as a registry-derived assertion on every χ (5 surviving `DensityBilinear`
terms). **`response::solver`** (+268): the anti-Hermitian sector (the anti-Hermitian response sector
refusal removed) — `delta_density` writes the partner entry `−conj` for
`U = iŨ`; the Hermitian branch is untouched and its bit parity with the
legacy `amplitudes_to_ao_density` re-verified. **`magnetic::giao`** (+402):
`h0_first_derivative` closed form with the phase inherited through `S̃`
(the q-vSZP H0 coefficient response pushed through production's own
`pair_diatomic_scales` + `diatomic_frame_scaled_spherical_overlap`).
`response::kernel`: the TD `apply_singlet_kernel(include_antisym_exchange)`
audit recorded (not changed: a Frobenius pairing of two transition densities
is what `K₁` is the gradient for; the flag defaults to `false`).

**The exchange sign, decided by the oracle on the operator itself**: on
`δP = iA` the shipped Hamiltonian's operator has residual 1.455e-1 against
`+Antisym(K₁[A]ᵀ)` and 1.968e0 against `−Antisym(K₁[A]ᵀ)` (projection
+1.057) — the design §8.2 transpose correction is confirmed, and `Φ + K₁[A]`
as first written is refuted. The two do not coincide: the 14.6 % residual is
theory open 15.8(a) (`stage + stageᵀ` vs `stage + stage⋆`, identical on a
real symmetric density, 14.6 % apart on `iA`), now measured; χ acts with the
Hamiltonian's own operator (it is the second derivative of the shipped
energy), `antisymmetric_exchange_kernel` stays as the design notes's literal object and
the reference the gap is measured against. Both are self-adjoint on the
sector (8.6e-16 / 3.8e-16).

Gates: N1 rigid translation 1.838e-13 (`max|θ|` 0 → 1.266e-2, non-vacuous);
analytic vs the finite-`B` complex-SCF oracle at the design notes's h = 1e-3: water
8.784e-5, H2S 3.250e-5 (≤1e-4) — that step is round-off dominated (the signal
`−½χh² ≈ 7.5e-11 Eh` on 20 Eh; the error DEcreases with h up to ≈5e-2), so the
Richardson arbitration is taken at h = 8e-1/4e-1: ratios 3.9988 / 4.0004,
extrapolated residuals 5.128e-10 / 1.241e-9; He one-centre closed form
`χ_iso = −Σ f_i⟨r²⟩_i/6c²` exact (0.000e0; `|χ| = 0` exactly without `T^mag`);
`χ_αβ = χ_βα` 1.449e-17 / 9.768e-18; `∂H0/∂B` vs the Richardson FD of the
full-phase `H0(B)` ratios 4.001 / 4.000 / 4.000 (residuals ≤4.3e-19);
anti-Hermitian conformance asymmetry 0.000e0, kernel antisymmetry defect
0.000e0, positive curvatures; a direct anti-Hermitian `solve()` 8 iterations,
residual 1.856e-16; theory (15.51) 0.000e0. `[experimental]`: H2
χ_iso = −4.0144e-6 cm³/mol (literature −4.0e-6, ratio 1.004); benzene
anisotropy +6.28e-5 cm³/mol > 0 (the ring-current sign); water −9.366e-6,
H2S −1.815e-5 cm³/mol. `magnetic::` 106/106, `response::solver` 32/32,
`magnetic_spin_scaffolding` 10/10, bitparity 5/5, clippy/rustdoc clean.
Refused by name: UHF χ per spin (the imaginary response and magnetizability), the H0 anisotropy block's own phase
(molecular GIAO conventions), `LondonPhaseModel::FullOperator` (AES, anisotropy), σ/J (NMR integral families),
periodic (the periodic magnetism stages). design §8.2's own `∂χ/∂R` and interchange gates are not
implemented (the interchange is implied by the χ symmetry gate).

**Hygiene the contributor's full-lib sweep found**: the
`NotImplemented` stage audit `every_not_implemented_source_is_scanned` was
Red — eight files constructed a typed deferral without being in
`error.rs::SOURCES` (`coordination.rs`, `formula/eeqbc.rs`,
`magnetic/j_coupling.rs`, `nn/adjoint_jet.rs`, `response/cubic_force.rs`,
`response/excited_hessian.rs`, `response/kernel_jet.rs`,
`response/td_response.rs`), so the CHANGELOG claim that a free-form stage
"cannot be added without failing the build" was untrue; listed now, and the
three literals that did not start with a roadmap code fixed
(`§9.2 SD` → nuclear-moment perturbations and J coupling, `NMR integral families/§8.3` → NMR integral families in `j_coupling.rs`; the periodic frozen-kernel Jet → the periodic frozen-kernel Jet in
`kernel_jet.rs`). The shared-cache solve-count gate of
`response::geometry_density` reads a process-global counter and is racy
under `cargo test` (measured in a full `--lib` run: 126 → 137, a negative
saving); the pipeline count is now asserted under nextest (one process per
test, the check.sh gate) and printed under `cargo test`, the per-object cache
counters carry the saving in both modes, and the printout no longer
underflows a `u64`.

### Third increment — the open-shell analytic Raman `dα/dR`

**The open-shell `(R, F, F)` route** (`response::raman::analytic_raman_tensor_unrestricted`,
catalogue row `RAMAN_DALPHA_DR_SYMMETRIC`): the symmetric `2n+1` form on the
per-spin first-order legs — the `3N` coupled UCPHF nuclear legs
(`nuclear_first_order_legs_unrestricted`) plus the three UCPHF field legs
(`field_first_order_legs_unrestricted`), `3N + 3` solves — assembled by
`third_derivative_unrestricted` per coordinate and field pair, all nine
`(α, β)` built independently. The frozen tuple per coordinate: the spin-free
mixed columns `F^{(R F_α)}` of `field_geometry_frozen_fock` (contracted with
the per-spin field densities inside the assembly), the R-slot density
partner `Σ_σ ⟨P^{F_α,σ}, F^{(R)}_P[P^{F_β}]^σ⟩` read off the open-shell
frozen-kernel engine (`fock_p_directions_unrestricted`; the pair engine's two
geometry directions serve two coordinates per evaluation), `g_σ[P^{F_α}, P^{F_β}]`
from `unrestricted_g_bilinear` hoisted over the coordinates; every other
object a proven zero of the two field slots. `analytic_raman_applies` routes
the open shell now; a solvated open shell still names the geometry-difference
fallback (the engine does not carry the solvation operator, the generic solvation value paths), as do an
applied field, NN shifts and CPCM-X. `vibrational.rs` (and so `--raman`, the
Python `vibrational_spectra` and the ASE getter) takes the analytic tensor
for open shells with no code change of its own. The closed-shell 9-solve
Hellmann–Feynman route is untouched (its tensors are bit-identical); the HF
form on an open shell (the open-shell field pairs `U^{(FF)}_σ` + an
unrestricted `third_derivative_hf`, `3N + 3 → 9` solves) is the recorded
next step.

Gate (distorted NH₂ doublet, tight SCF, `tests::open_shell_analytic_raman_matches_the_geometry_difference_route`):
`max|dα/dR|` 7.43, `α↔β` asymmetry 5.0e-16 (built for all nine),
translational sum rule 1.6e-11; vs the geometry differences of the UCPHF
polarizability: element-wise 6.0e-7 relative against the Richardson
sweep on `|dα/dR| > 1e-3`, the raw steps 8.1e-6 (h = 5e-3) → 2.0e-6
(h/2) of the tensor scale (h² convergence toward the analytic tensor), a
Richardson-arbitrated random contraction 6.8e-11 on 2.41 (ratio 4.106).
The closed-shell Raman gates, the observable catalogue (the new row solves
`3N + 3` for every atom count and never a pair) and the out-of-scope test
(the CH₃ radical is routed; CH₃ + ALPB names the fallback) pass.

### Second increment — the open-shell frozen-kernel engine and the open-shell second-order pair

**The frozen-kernel engine on an open-shell reference**
(`response::kernel_jet`, `FrozenKernelJet::fock_p_directions_unrestricted`):
the const-generic engine takes per-spin density coefficient lists
(`Engine::build_with_spin`; the total density the spin-free channels read
is their position-wise sum), and reproduces the production unrestricted
Fock structure (`unrestricted_spin_g_focks`) on the Jet — every spin-free
channel on the total density, the unified exchange as `2X[P^σ]` with the
λ tuples from the total shell charges and the λ-response
`2(V[P^α] + V[P^β])` (the swap's `−X[P_tot]` / `−V[P_tot]` cancel the
exchange the production breakdown carries at the total density, which the
engine's spin-free channels never had — the first gate run caught exactly
that double subtraction), and the spin-polarization channel `±(W m)` on
the shell magnetization `m = pop(P^α) − pop(P^β)` over the Jet metric. Each
channel carries its α Jet and, where the two spin Focks differ, a β Jet;
the pair read-out delivers `(α, β)` `FockPGeometry`s, now also carrying
`S^{(ab)}` (`overlap_ab`). Gate (distorted NH₂ doublet): the `[0,0]`
density-derivative slots vs the coupled UCPHF kernel action 2.2e-16 on a 1.25 scale; the
frozen `[0,0]` vs the converged spin Focks 2.2e-16 (scale 0.91) and the frozen `[1,0]`
vs the per-spin frozen Fock geometry columns 1.7e-16 (scale 0.21); `Σ_σ⟨Y^σ, F^{(a)}_P[X]^σ⟩`
vs the open-shell density-Jet functional's `(1,1,1)` over `(a, s, u)`
identical to 12 digits (−1.090531819608) and `Σ_σ⟨X^σ, F^{(ab)σ}_frozen⟩` vs its `(1,1,1)` over `(a, b, s)`
identical to 12 digits (−1.615362948473e-2); the closed-shell entry refuses the open shell by name.

**The open-shell second-order pair** (`response::second_order`):
`FrozenPairUnrestricted` (`F^{(ab)}_frozen`, `F^{(a)}_P[P^b]`, `F^{(b)}_P[P^a]`
per spin, `S^{(ab)}`), `frozen_pair_objects_unrestricted_nuclear` (two
evaluations of the open-shell pair object), and
`second_order_pair_response_unrestricted` — the closed-shell pair solve spin
block by spin block: the closed-form `U^{(ab)}_oo` and `P^{(ab)}_known` per
spin, `g^σ[P^a, P^b]` from `unrestricted_g_bilinear`, `K^σ[P^{(ab)}_known]`
from the coupled UCPHF kernel, the fixed-projector right-hand side per spin
with that spin's legs, one coupled solve on the unrestricted the unified response system, the
completed rotations and the full `P^{(ab)}_σ`. The library entry
`second_order_nuclear_pairs_unrestricted` runs the UHF state, the `3N`
per-spin legs and one coupled pair solve per requested coordinate pair.
Gate (NH₂, tight SCF): `P^{(ab)}_σ` vs the Richardson difference of the
unrestricted legs' `P^a_σ` along `b` 4.7e-10 on a 0.19 scale (three steps, worst
`|ratio − 4|` 0.000), the `(b, a)` pair the same object to
6.1e-16 (measured, never symmetrized). Open: the open-shell `(R, F, F)`
Raman (the symmetric 2n+1 form on the per-spin legs first, the HF form on
the field pairs after), the open-shell 2n+2 (quartic force constants,
hyper-Raman: an unrestricted `fourth_derivative` — `h` per spin is the
total-direction `h`, the exchange being cubic and the spin channel
quadratic in `P`), the open-shell Taylor recursion (per-spin Jet
densities).

### README as a landing page, the user reference under `docs/`, the display name gxtb-rs

`README.md` went from 967 to 201 lines: the intro, install, a minimal CLI
and ASE example, the three-surface feature table (kept verbatim — the
registry test `readme_table_lists_every_wired_feature` reads it), the
documentation index, the references and the license. Every removed section
moved verbatim into the new user reference — `docs/cli.md` (command-line
usage), `docs/python.md` (the native API), `docs/ase.md`,
`docs/examples.md`, `docs/periodic.md` (with sub-headings for the slab /
chain masks, k-points, cell relaxation), `docs/fitting.md`, `docs/notes.md`
(scope, validation, caveats, a version-history pointer to this file) and
`docs/README.md` as the index (design §11c). A sorted-unique line
comparison of the old README against README + docs proves nothing was
dropped (only retitled headings, cross-references rewritten as links and
two reflowed paragraphs differ); a link check covers the 43 relative links.

The display name `Rust-g-xTB` / `Rust g-xTB` is `gxtb-rs` everywhere a
user sees it (README, the two CLI report banners, `profiler.rs`,
`print_terms.rs`, `scaling_probe.rs`, the Python docstrings, the scripts
and the 14 CLI golden files carrying the banner); directories, identifiers,
crate and package names and the GitHub URLs are unchanged. Found stale and
fixed: the scripts `compare_mixers.sh`, `fd_check.py`,
`run_energy_parity.py` and `run_grad_parity.py` still looked for a
`rust-g-xtb` binary that `Cargo.toml` never produces (the bin is
`gxtb-rs`). The `anharm` CLI golden had diverged from the wave-23 analytic
wording (`src/anharmonic/mod.rs`) since bccbe8a — regenerated.

### The periodic Route-A seed and the periodic AES moment fold

**`CartesianOverlapSeed::seed_route_a` on a cell** (`jet::builder`): the
cell refusal is gone. The lattice rows are seeded too, so under a strain
direction every image translation `T = n·A(ε)` is a Jet; `CN^{H0}` and
`CN^{basis}` are the ordered `(image, i, j)` image walk of
`coordination::periodic_coordination_sum` over each CN's own production
image set (its cutoff and pair margin, the home self-pair skipped, the set
fixed on the base `f64` cell as design §1.4(e) states); `q_EEQ` goes through
the folded periodic EEQ-BC system (`eeqbc_periodic_images`,
`periodic_eeqbc_cn_qloc`, `assemble_periodic_eeqbc_system` over Jet
translations) solved by `JetLinearSolve` on the production
`eeqbc2025_solve` value; `driver_order = ORDER` on a cell for Cartesian,
strain and mixed seeds alike.

**`MatrixKind::Moment { power, gauge }`** with `MomentGauge::{Origin,
AesPairLeft, AesPairRight}`: the two AES gauges are the periodic moment
object — `PeriodicFold::aes_moment` / `JetElementBuilder::aes_moment_pair_block`
mirror `build_aes_moment_block_cache_periodic` (its image set through the
one owner `aes_moment_image_cutoff`, its per-image screen, the right
shell's centre and right gauge shifted by `+T`, the production
single-nearest-image fallback, the same-atom `½(left + right)` half-sum).
The fixed-origin moment on a cell stays the retiring the periodic finite-difference rows refusal (production never
forms one). The module docs record the `nao × nao` mirror caveat: the
mirrored lower triangle of an `AesPairLeft` matrix holds the other gauge
(the production storage identity, not a symmetry claim).
`response::excited_hessian` names the molecular `MomentGauge::Origin` for
its dipole matrices.

Gates (`jet::builder::tests`, a water cell and NaCl): (a) Route-A values
vs the periodic table seed **bit-identical** (65 / 46 slots), orders 1–2
within 1.7e-15; (b) order 3 vs the Richardson difference of the order-2
tables, Cartesian (ratio 4.000, 2.8e-11 rel) and the three diagonal unit
strains (ratio 4.000, 2.7e-10 rel — diagonal on purpose: the Jet seed is
linear in the strains while the FD probe composes two deformations, and
the two agree only where `ε_iε_j = 0`); (c) the periodic `q_EEQ` first and
second derivatives vs `eeqbc2025_charge_derivatives_analytic` and the
strain variants 1.5e-15 / 1.1e-15; (d) the Moment fold value vs the
production cache **1098/1098 bit-identical**, `dM/dR` vs the folded
production derivatives 1.1e-13, `dM/dε` vs the folded virial contraction
3.8e-14, the legs that must vanish 1.5e-16, `∂²M/∂R∂R` vs Richardson ratio
4.000 / 1.4e-11 rel; (e) wrap invariance 5.0e-15 (not bit-identical: the
wrap relabels which `T` carries a pair, so the same terms sum in a
different order); (f) typed refusals — the fixed-origin moment on a cell
(retiring the periodic finite-difference rows), the descriptor parameter classes `eeqbc_chi` / `cn_covalent_radius`
on a cell (the parameter-direction Jet seed, Route A must not be a back door around the table seed),
the logistic q-vSZP CN (nuclear frozen-Fock derivatives in Route A, the periodic Jet seed in the table seed).
`jet::` 145/145, clippy and rustdoc clean, strict bit-parity 5/5.

Recorded, not touched: the AES value cache screens every image including
home (`aes_build.rs:194-202`) while `aes_moment_derivative_work_items`
exempts the home image (`:936`); they agree whenever home is the nearest
image (the cache's fallback rebuilds it), and the fold mirrors the value
cache. And the brief's "½ per offsite item" was the derivative work-item
weighting, not the value cache's rule (same-atom pairs average at ½, offsite
pairs keep both gauges) — the builder mirrors the code.

### Arbitrary-order response nuclear directions — the const-generic frozen-kernel engine, the single-direction Taylor object, and the third-order Fock seam

**The frozen-kernel engine is const-generic over its working Jet**
(`response::kernel_jet`, `Engine<D, ORDER, N>`): the geometry directions and
the density are Jet-valued in the same variables, so one engine serves the
Pair object (`Jet<3, 3, 20>` over `(t_a, t_b, s)` — the two directions carry
the table seed to second order as before, the third variable moves no
nucleus and carries `P(s) = P + sX`) and the new single-direction TAYLOR
object (`Jet<1, 4, 5>`: one nuclear pattern to fourth order on the Route-A
seed, the density a polynomial `P(t) = Σ_k t^k P_k`). What changed
underneath: the Mulliken charges are the Jet product `S(t)·P(t)`; the AES
multipoles contract the Jet density; the unified exchange is enumerated as
the finite sum over (density coefficient, kernel-tuple coefficient, S pair)
of production `kfock_unified` evaluations on Taylor coefficient matrices
(`quadratic_overlap_expansion`; the pair object's `(X,Λ0)/(P,Λ1)/(X,Λ1)/(P,Λ0)`
slots are the low degrees of that enumeration, and `Λ2 ≡ 0` is no longer an
assumption — its tuples are zero and skipped), the λ-adjoint likewise over
ordered pairs of density coefficients; the model-function derivatives the
lifted-Jet trick used to supply (`S'(Q)` of the onsite switch, `∂W/∂q` of
the D4 weights) now come from the closed-form derivative tables of
`taylor_fock` composed with the Jet (`Jet::compose_table`) — the `ORDER ≤ 4`
truncation forbids lifting a fourth-order Jet, and `Jet::remap` went with
the trick. The seven existing engine gates are unchanged and pass
(kernel-geometry agreement 5e-16 relative).

**The arbitrary-order response recursion along a nuclear pattern**
(`response::taylor_nuclear::NuclearTaylorSource`,
`taylor_response_along_pattern(_from_state)`; a single `NuclearDisplacement`
through `taylor_response` is routed to it): the fixed-geometry split of the
field case (`TaylorFrozen` + `TaylorFunctional`) is replaced by one Jet-valued
object per order — `F_k^known = [F[P^known(t); R(t)]]_k` from
`FrozenKernelJet::fock_taylor_along` (every SCC channel and the operator
terms `H0` / ACP / anisotropy on the Route-A seed of the pattern, exact to
the order), `S_k` from the same seed, `F_k = F_k^known + K[P_k − P_k^known]`
after the solve, and `E_k` from the density-Jet frozen functional on the
complete coefficients with the Pulay sector excluded (the density is exactly
normalized order by order, so the Lagrangian's constraint term vanishes).
The recursion itself (`run_recursion` over a `Source`) is the one the field
uses. Gates (distorted water, tight SCF): order 1 vs the production gradient
2.5e-15 relative (|Δ| 4.2e-17 on −1.646e-2; stationarity defect 5.9e-17) and vs the geometry density response `dP/dR` 8.3e-16 on a 0.25 scale; order 2 vs
the analytic Hessian's quadratic form 1.9e-10 relative (|Δ| 5.8e-11 on 0.312); **order 3 vs the 2n+1 cubic
force constants 1.8e-15 relative (+6.663880354778e-1 on both routes) and order 4 vs the 2n+2 quartic constant along the
pattern 6.9e-16 relative (+9.657372655023e-1 on both routes; 9 leg + 1 pair solves on the 2n+2 side, 4 solves on the Taylor side) — the 2n+1 / 2n+2 theorems as numerical gates (design §4b
(iii))**; the refusals (a cell, an open shell, a finite field, an order
outside `1..=4`, several nuclear or mixed directions = mixed-direction arbitrary-order response) are
typed. Runtimes: the four gates 302 s on two threads (the cubic-tensor and quartic references dominate; one arbitrary-order response order costs one engine and one functional evaluation plus one solve).

**The third-order Fock seam** (`FrozenKernelJet::frozen_triple`,
`FrozenJet::fock([R,R,R])` / `overlap([R,R,R])`): the three-direction engine
on the Route-A seed with the converged density alone, read at `(1,1,1)`.
Gates: `⟨X, F^{(abc)}⟩` vs the density-Jet functional's `(1,1,1,1)`
coefficient over `(a, b, c, s)` identical to 12 digits (−1.255213905248e-2), `−Tr(W S^{(abc)})` vs its Pulay
sector identical to 12 digits (−9.514050905065e-3), the cyclic-permutation asymmetry 6.1e-18 (F, scale 2.6e-2) / 6.9e-18 (S, scale 1.3e-2);
`fock([R,R,R])` vs `3!·F_3` of the single-direction Taylor object 5.1e-16 on a 0.51 scale (S: 4.2e-16 on 0.65)
(two instantiations of the engine, one physics). Still refused by name: a
fourth-order frozen AO matrix (the pure-direction Taylor object and the
streamed traces carry order 4), a field leg in a triple, arbitrary-order response over several
nuclear directions or a nuclear–field mix (the multi-variable Jet), arbitrary-order response
under PBC, the open shell.

### Excited-state vibrational frequencies, and the FrozenJet energy channel

**Excited-state frequencies** (`response::excited_hessian::excited_state_frequencies`):
the harmonic analysis of the excited-state PES Hessian with the translations
and rotations removed by ECKART projection (`hessian::rigid_body::harmonic_modes`,
`RigidBodyTreatment::Project`), never by a frequency cut; the assembled
Hessian is unsymmetrized and its asymmetry is measured
(`permutation_asymmetry`), so the symmetrization is confined to the
eigenproblem's input and the residual travels with the result
(`ExcitedStateFrequencies { frequencies_cm, genuine_cm, rigid_body,
eigenvectors, permutation_asymmetry, converged, warnings }`). An imaginary
genuine mode is a property of the excited surface at that geometry and is
reported negative. Gate (inside the excited-state Hessian gate, distorted water S₁ TDA):
exactly six projected rigid-body directions, `3N − 6` genuine modes, and
the spectrum of the analytic excited-state Hessian vs the spectrum of
`ground + Richardson-FD ω-Hessian` within 5.2e-6 cm⁻¹ (genuine
frequencies −11849.73 / −2706.67 / +6323.46 — two imaginary modes of the S₁ surface at the ground-state fixture geometry, reported as such, and the six projected rigid-body eigenvalues exactly 0.0; the whole the excited-state Hessian module (Hessian 9.0e-8 on 6.87, ratio deviation 0.001, frequencies, Herzberg–Teller) in 63 s cm⁻¹).

**The FrozenJet energy channel** (`response::perturbation`):
`FrozenJet::energy([a])` and `energy([a, b])` are no longer seams — the
adapters gather the density-Jet frozen functional lazily
(`AnalyticFirstOrderAdapter::frozen`, one EEQ solve and the descriptor
tables per adapter) and read `E^{(a)}|_P`, `E^{(ab)}|_P` off a Route-A seed
of the directions (a Γ nuclear displacement, a nuclear pattern, a
uniform-field axis — the field through an earlier change sector), with the Pulay
sector `−Tr[W S]` excluded (the constraint term is the assembly's, through
`overlap` and the energy-weighted density). Gates (the former seam tests,
turned into identities): `E^{(a)}|_P − Tr(W S^{(a)})` vs the production
gradient component 1.5e-15 (worst 9.7e-17 Eh/bohr on the 6.7e-2 largest component, every coordinate of a tight-SCF state) relative; `E^{(RR)}|_P − Tr(W S^{(RR)})` vs
the production frozen Hessian element 4.9e-12 (0.7978306111517 vs 0.7978306111478 on a 0.80 scale) of its scale. Orders
above 2 through the adapter remain a typed refusal (the higher-order
assemblies read the functional directly); the third-order Fock seam
(`fock([R,R,R])`) is still nuclear frozen-Fock derivatives's — it needs the frozen-kernel Jet at
geometry order 3, the same piece arbitrary-order response's nuclear directions wait for.

**Herzberg–Teller** (`response::excited_hessian::transition_dipole_derivatives`):
the geometry derivative of the TDA singlet transition dipole
`μ_{0I} = √2 Σ_ai X_ai μ_ai` in the parallel-transport gauge of the excited-state Hessian
— `dμ/dR_b = √2[⟨X^b, μ_MO⟩ + ⟨X, U^{bᵀ}μ_MO + μ_MO U^b + Cᵀ μ_AO^{(b)} C⟩]`
with `X^b` the amplitude geometry response, `U^b` the completed CPHF leg and
`μ_AO^{(b)}` the AO dipole integrals' derivative from the Jet matrix
builder's moment kind (its value slot checked against the production
integrals, the reassembled `μ_{0I}` checked against the spectrum's). The
root's sign is arbitrary, so the phase-free `d|μ_{0I}|²/dR` and the
oscillator-strength derivative `df/dR = ⅔(ω^b|μ|² + ω d|μ|²/dR)` are
returned beside `dμ/dR`; the excited-state Hessian scope refusals (a cell, RPA, a triplet, a
higher root, the research flag) now live in one helper shared with the
Hessian. Gate (distorted water S₁, three coordinates): `d|μ|²/dR` vs the
Richardson difference of the spectrum's own `|μ_{0I}|²` 4.3e-12 on a
4.9e-2 scale, `df/dR` 1.9e-12, worst `|ratio − 4|`
0.000 (every ratio 4.000; |XᵀX^b| exactly 0). Not yet: the non-adiabatic coupling between two roots (the
two-root Lagrangian), the triplet / RPA / open-shell arms (their gradients
first), the three surfaces.

### The frozen functional on an open-shell reference, and the analytic cubic force constants of an open shell

**The open-shell density-Jet frozen functional** (`response::strain_frozen`):
`FrozenContext::gather` keeps an open-shell reference instead of refusing it
(`SpinInputs`: the converged `P^α`, `P^β`, the shell spin-coupling table;
the caller's density must be their sum, checked). Every sector but two reads
the total density as the production restricted assembly does; the exchange
sector becomes `2 Σ_σ E^R[P^σ]` with the λ kernels of the total shell
charges (the production `energy_and_focks` adds `−E^R[P] + 2(E^R[P^α] +
E^R[P^β])` on top of the restricted functional), and the spin sector
`½ mᵀ W m` on the shell magnetization `m = pop(P^α) − pop(P^β)` of the
seeded overlap is new. Per-spin density directions enter through
`spin_density_jets` / `on_seed_with_spin_densities`; the total-density
direction entry refuses an open shell (it cannot say how a direction splits
between the spins). Gate (`open_shell_frozen_functional_is_the_production_uhf_energy_gradient_and_kernel`,
a distorted NH₂ radical): the spin sector vs the production spin energy
identical to 12 digits (−1.849311428162e-2 Eh) relative, the exchange sector vs `2 Σ_σ E^R[P^σ]` from the
production components identical to 12 digits (−1.038598033484e0 Eh), the energy sectors vs the production
total identical to 12 digits (−5.579534980693e0) Eh; the first derivative vs the production UHF gradient
3.7e-16 Eh/bohr (scale 3.7e-16SCALE — stationarity in both spin
densities at the converged `(P^α, P^β, W)`); the `(s, u)` coefficient over
per-spin directions vs the coupled UCPHF kernel `Σ_σ Tr(X_σ K_σ[Y])`
identical to 12 digits (3.254067618106e-2) relative; a total-density direction refused.

**The open-shell analytic cubic force constants** (`response::cubic_force`,
`assembly_2np1`): `nuclear_first_order_legs_unrestricted` solves the `3N`
per-spin legs on the coupled UCPHF (the `relaxed_total` open-shell route:
the per-spin analytic `F_R^σ`, the known metric densities, one coupled
kernel apply for the right-hand side, the identity-preconditioned solve)
and completes the leg objects per spin (`𝔉^{R,σ}` on the full coupled
first-order spin densities, `𝔰^{R,σ}`, `U_oo`, `ε^{R,σ}_o`); the triple's
frozen scalars are read off the open-shell functional over the per-spin
first-order densities (so each scalar is already `Σ_σ`), the `g_σ[P^b, P^c]`
blocks are `unrestricted_g_bilinear`, and `third_derivative_unrestricted`
now adds the scalar frozen objects once — the α copy of the tuple carries
them, the β copy zeros — instead of refusing them (its test became the
"once" identity). The restricted engine is untouched: the shared assembly
loop was factored out (`assemble_cartesian`, `frozen_tuple`) around the
same statements. Gate (`tests/analytic_cubic_uhf.rs`, distorted NH₂, tight
SCF): the full open-shell tensor's `Φ_ab,4` vs the Richardson difference
of the analytic UHF Hessian 8.3e-10 Eh/bohr³ (6.4e-10 relative, worst at (4, 4)) on a 1.30 Eh/bohr³ scale (ratio
4.008), permutation asymmetry not sampled (the default `permutation_samples` is 0 on this route; 165 evaluations, 9 UCPHF leg solves, 384 s), translation 1.4e-12.
Not yet: the open-shell second-order pairs (`U^{(RR)}`, `U^{(RF)}`) and so
the open-shell quartic constants and hyper-Raman (the mixed engine still
refuses an open shell), the open-shell `(R, F, F)` Raman through this route
(the field legs per spin exist; the Raman assembly's HF form on an open
shell is the remaining piece), and the analytic anharmonic route's
open-shell branch (`analytic_force_field_applies` still routes an open
shell to the mode differences because the quartic constants are not there).

### The uniform field as a sector of the density-Jet frozen functional, the quartic engine on mixed nuclear/field slots, analytic hyper-Raman derivatives

**The field sector** (`response::strain_frozen`, `jet::builder`): the
production `external_field` term `E = −F·[Σ_A q_A R_A + Σ_A μ_A]` is a sector
of the frozen functional on a molecule, with the field itself a Jet — the
seed records `F(t) = Σ_d t_d f_d` over its `Direction::Field` legs
(`SeededGeometry::field`, `None` when no field leg carries a tangent, so
the zero-tangent density placeholders change nothing) on top of the
converged base field the context now keeps instead of refusing
(`FrozenContext::base_field`; the PBC refusal stays: the periodic field is
d/dk). Linear in `F` and in `P`, its mixed coefficients are the objects the
mixed tuples need — `(F, s)` the field Fock, `(F, R)` the mixed
field-geometry frozen Fock, `(F, R, …)` the dipole's geometry derivatives at
fixed `P` — read through the same `on_seed_with_density` as every other
sector. Gate (`molecular_frozen_field_sector_is_the_production_field_term`,
distorted water at a finite applied field, every reference a production
object at the same state): the sector value vs the production term
identical to the 12 printed digits (1.775152099992e-3 Eh; ≤1e-12 relative) relative; the `(F)` coefficient vs `−μ·f` with the production
dipole (Mulliken plus AES) identical to 12 digits (8.116175175218e-1); exactly linear in `F` (the `(2F)`
coefficient is `0.0`); `(F, s)` vs `Tr(X h_F)` with the production field Fock
identical to 12 digits (3.675073144725e-2); `(F, R_a)` vs the closed form `−q_ref,A f_axis + Tr(P Σ_α f_α
F^{(F_α R_a)})` with the production mixed field-geometry table identical to 12 digits (2.721980176930e-1);
no sector without a field.

**The mixed quartic engine** (`response::quartic_force`):
`analytic_fourth_derivatives_along` takes slots (`Slot::{Pattern, Field}`)
— field legs from the production field CPHF
(`static_polarizability_and_response`), `(R, F)` pairs through the
adapter's `MixedFieldGeometry` channel (patterns included), `(F, F)` pairs
the proven zeros, `S^{(F)} = 0`, `W^F` from the leg, and every frozen scalar
the density-Jet functional seeded on the slot directions — a field slot is
read exactly like a nuclear one. `FourthOrderFrozen::with_scalars` carries
the caller-supplied scalars for any nuclear/field mix (a strain slot stays
Strain response's). The pattern and Cartesian entry points are this engine on pattern
slots (the Cartesian path unchanged bit for bit).

**Analytic hyper-Raman derivatives** (`response::hyper_raman`):
`∂β_{αβγ}/∂R_a = −Φ(R_a, F_α, F_β, F_γ)` on the mixed engine — per
coordinate one nuclear leg (of the `3N`), three field legs, three `(R, F)`
pairs and the six `(F, F)` pairs, all 27 field-index orders assembled in
their own slot order and the intrinsic asymmetry measured
(`field_permutation_asymmetry`), never symmetrized; closed-shell molecules
at zero or finite applied field; a periodic cell and an open shell are the
engine's typed refusals. Gate (`tests/hyper_raman.rs`, distorted water,
coordinate 4, `h = 1e-3` bohr): `∂β/∂R` vs the Richardson difference of the
Analytic `β` 1.779e-7 a.u./bohr (3.0e-8 relative, worst at [0,0,0]) on a 6.01 a.u./bohr scale (Richardson ratio
4.000 on the largest element), field permutation asymmetry
8.9e-16; 12 (9 nuclear + 3 field) leg solves, 9 (three (R,F), six (F,F); max residual 8.4e-11; 3072 s for the 27 quadruples — the same ~110 s per quadruple as the quartic column) pair solves. Also
verified in passing: the strict Raman interchange (the Hellmann–Feynman
index on a field slot, `U^{(RF)}` through the mixed table) has been a
standing lib gate since the strict field-slot interchange (`the_strict_interchange_with_the_hf_index_on_a_field_slot_agrees`,
39 solves on water) — the queue item was stale. Not yet: electrostriction
`(ε, F, F)` (the periodic field is d/dk — the molecular field sector does
not reach a cell), the hyper-Raman surfaces, a full-molecule hyper-Raman
spectrum (per coordinate ~30 Jet evaluations of orders 3–4 per quadruple,
Response caching and streaming ledger), the open-shell frozen-kernel engine.

### The phonon suite's four gaps, the electrostriction first increment, the periodic legs of the NN adjoint — contributor (its report was lost to the round limit; recorded from the code)

**design §14 phonon suite — the four gaps** (`tests/phonon_structures_gaps.rs`,
`tests/phonon_suite/mod.rs`, `scripts/phonon_suite_calibration.sh`): (1)
`ε∞` symmetric and positive definite, asserted on every structure
(`assert_dielectric_symmetric_positive_definite`; the cheapest gate in the
suite — ZnO's dielectric response measured 1 s beside its 1427 s Hessian);
(2) the SPECTRUM-UNION folding identity (the supercell Γ spectrum equals the
union of the primitive spectra at the commensurate q's;
`SupercellBattery::assert_spectrum_union_folding`, wired into the existing
structure tests as well) — measured exactly 0 on every `[1,1,1]` torus
(NaCl, ZnS, CaF2, ZnO), 5.231e-8 cm⁻¹ on NaCl `[2,1,1]`, 1.507e-6 cm⁻¹ on
ZnS `[2,1,1]`, the tolerance one decade above; (3) the degeneracy threshold
tightened from 1.0 to the design notes' 0.05 cm⁻¹ on the NaCl and ZnS Γ optic
triplets (eight orders of headroom measured; the old 1.0 was hiding nine),
with the floor of every structure measured rather than assumed; (4) ZnS and
CaF2 two-route (analytic vs frozen-phonon) gates, `ε∞`/LO–to and
acoustic-dispersion reports, one supercell Hessian per structure. The
measuring tests are `#[ignore]` (one `[2,1,1]` NaCl analytic Hessian 561 s,
`[1,1,1]` NaCl 141 s) and run from the calibration script.

**Electrostriction, first increment** (`src/dfpt/electrostriction.rs`,
`tests/electrostriction.rs`): `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl` as a
Richardson-arbitrated central difference of the periodic-field `ε∞` over the six
Voigt strain columns of `CONV-VOIGT` (the same amplitude registry
`--elastic`, `--toec` and `elastic::piezo` seed), labelled
`Provenance::FiniteDifference` with the coarsest step — the analytic
`(ε, F, F)` route (`U^{(εF)}` with `U^{(FF)}`) is not implemented, and under
PBC the field is d/dk, so an earlier change molecular field sector does not reach
it. The convention is stated against the `∂χ/∂ε` variant (a pure trace
difference of `(ε∞−1)/4π` on the normal columns, O(0.1) on NaCl) and the
impermeability form is deliberately not produced. Gates (identity-first,
all `#[ignore]`): the first-pair symmetry on the unsymmetrized object, the
Richardson window, the cubic equalities on `[1,1,1]` rocksalt, the rotation
identity `∂ε∞/∂ω = [ω, ε∞]` that makes the second-pair symmetry
non-vacuous (the Voigt probe cannot resolve it), a non-vacuity floor; a
Finding asserted as a signature rather than hidden: on the extended NaCl
tori (`[2,1,1]`, `[3,1,1]`) `ε∞` carries a step across the strain probe
rather than a derivative. Refusals before any SCF (a molecule, a slab or
chain, an open shell, a bad step). Library entry only — no CLI/Python/ASE
surface yet (design §11c).

**Periodic NN-xTB follow-up — the periodic legs of the analytic `∂E/∂Δp`**
(`nn/adjoint_analytic.rs`, `nn/kernel_hubbard.rs`, `nn/driver.rs`,
`integrals/periodic_band.rs` with `periodic_band_shell_level_adjoint`,
`integrals/charge_kernels.rs`; `tests/nn_periodic_adjoint.rs`): under a cell
every leg calls its periodic production sibling — the H0 self-energy and
its CN chain through the band fold's own shell-level adjoint, the repulsion
`α`/`zeff` through the image-summed kernel matrix, the AES dipole scale
through its periodic adjoint, `hubbard`/`shell_hubbard` through the Ewald
long-range plus short-range image `∂γ₂/∂η` and the image-summed `∂τ₃/∂η`,
the exchange hubbard and `fock_cscale` through the softmin image blend;
`increment`, `hubbard_derivs` and `spin_scale` read state quantities that
were already periodic. Gates (measuring, `#[ignore]`): (a) every class
against the re-converged periodic finite difference under Richardson
arbitration — the gate a still-molecular leg fails by O(1); (b) the
large-box limit converging to the molecular adjoint over a box sweep;
(c) a `[2,1,1]` replica carrying the primitive adjoint on every copy and
exactly twice the per-class sum; the k-point and open-shell refusals. The
contributor's measured numbers for (a)–(c) did not reach the maintainers (the
report was cut at "All gates green"); the tests print them when run.

### The analytic anharmonic force field — the mode-projected 2n+1 cubic tensor and the 2n+2 semi-diagonal quartic constants on the normal-mode patterns, VPT2 on them

**`anharmonic::analytic_force_field` is the production route of `--anharm`.**
The cubic constants are the analytic Cartesian cubic tensor of
`response::cubic_force` projected onto the mass-weighted normal modes,
`Φ_ijk = Σ v_ia v_jb v_kc Φ_abc` with `v_i = L_i/√m`; the semi-diagonal
quartic constants `Φ_iijj = ∂⁴E/∂q_i²∂q_j²` are the `2n+2` quartic engine
seeded on the mode patterns `v_i` (`analytic_quartic_force_constants_along`,
an earlier change) — one pattern quadruple `[i,i,j,j]` per unordered mode pair, one
second-order pair solve per pair, never the full Cartesian quartic tensor.
Nothing is displaced and nothing is differenced: the `O(δ²)` truncation of
the mode-differenced route is gone, and what remains is the assembly's own
permutation residual and the response tolerance. `cubic_force_constants`
routes to it where `analytic_force_field_applies` (a closed-shell molecule
in the gas phase at zero field without NN shifts) and `options.analytic`
allow, and to the mode-differenced route otherwise —
`mode_differenced_force_field`, the former production route, kept as the
cross gate and as the fallback that `anharmonic_report` announces with the
reason (an open shell → the open-shell frozen-kernel engine, an applied field → the frozen functional's
field sector, `--nn` → the remaining force-adjoint classes, solvation → design §11b). `CubicForceConstants`
carries its `provenance`. Gates (`tests/analytic_anharmonic.rs`, distorted
water, tight SCF): the analytic cubic tensor vs the Richardson-extrapolated
mode differences 9.2e-10 (1.6e-9 Eh·amu⁻³ᐟ²·bohr⁻³ on a 1.72 scale) relative, `Φ_iijj` 6.8e-9 (3.9e-8 on a 5.70 scale) relative, the
analytic permutation asymmetry 6.5e-17 (the differenced route's
7.0e-10), the VPT2 fundamentals of the two force fields within
6.6e-6 (fundamentals 1482.77 / 3370.04 / 3665.62 cm⁻¹, the anharmonic ZPE identical to four decimals) cm⁻¹; the production route is analytic on water and announces
the mode-differenced fallback on CH₃; the pattern engine: a two-coordinate
pattern's `Φ(v,v,v,v)` vs the contraction of its sixteen Cartesian
quadruples assembled in the same call 3.6e-13 (largest term 0.40; 1872 s for the three gates) (the combined legs,
the pattern-seeded pairs and the pattern-seeded frozen scalars all enter).
Cost: one analytic Hessian, the `3N` legs twice (the cubic engine and the
quartic engine each solve them — sharing the leg cache is response caching and streaming(ii)), and
`N_modes(N_modes+1)/2` pair solves. The existing `tests/anharmonic.rs`
gates (permutation symmetry, the triple energy difference, the solvated
route, the refusals) run on the routed production path unchanged. Not yet:
the leg cache shared between the cubic and quartic engines; the full
quartic tensor in the mode basis (VPT2 needs only the semi-diagonal set);
open-shell (the open-shell frozen-kernel engine), solvated and field-polarised analytic force fields.

### The structure-factor Ewald and the matrix-free periodic charge kernel (the Ewald structure-factor route, opt-in), PBC structure optimization on three surfaces (§11c item 7) — contributor

**design §12 (the Ewald structure-factor route) — the structure-factor Ewald and the matrix-free periodic
charge kernel.** `periodic/ewald_matfree.rs` (`EwaldKernelOperator`)
refactors the reciprocal sum out of the pair loop — `E_recip = ½ Σ_G
A_G|S(G)|²`, `v_i = Σ_G A_G[cos(G·r_i)ReS + sin(G·r_i)ImS]`, `O(N·N_G)`
against `coulomb_matrix`'s `O(N²·N_G)` — with the real-space `erfc` half
enumerated once through a cell-linked grid into sparse rows and a cached
`(G, atom)` phase table (`O(N^{3/2})`, below the `O(N²)` matrix it
replaces). `integrals/charge_kernels_matfree.rs` (`PeriodicGamma2Operator`)
carries it to the shell kernel: the Ewald half is atom-resolved, so it is
one atom-level application scattered to the shells. Opt-in
(`GeneratedScfOptions::periodic_matrix_free_ewald`) into the periodic SCC
charge stage (`charge.second`, `charge.first_offsite`,
`charge.second_reference`; the dense arms byte-for-byte unchanged) and the
CPHF charge-sector closure; a periodic run also asking for derivative
buffers is a typed `NotImplemented`. The SCF-invariant contractions of
`charge.first_offsite` / `charge.second_reference` are cached
(`offsite_apply_reference`) — without that the operator route only reached
parity. Gates (10): `Γ_per·q` vs dense 1.551e-15, energy 8.556e-16,
`|S(G)|²` vs the pair double sum 4.010e-15, forces vs `field_kernel`
1.044e-13, shell matvec 1.321e-13, masked forms ≤9.824e-14, an inactive
shell exactly zero, linearity 2.673e-16. Measured (NaCl, median of 3): γ2
build 167.4 → 27.7 ms at 128 atoms (6.0×, p 1.35 → 0.71; `N_G ∝
N^{0.50}`). End to end the routes are at parity (128-atom SCF 27.9/29.6 s
dense vs 26.5/27.9 s matrix-free back to back, RSS 521 vs 523 MiB, energy
identical to every printed digit): the dense build is 0.6 % of that stage,
so the Ewald part is not the bottleneck at these sizes; the short-range
entry count equals `nshell²` at all three sizes (60-bohr cutoff, sparsity
crossover near 6·10³ atoms — neighbour lists's item). Not bit-identical by
construction (summation order), hence opt-in; strict bit-parity 5/5. Not
done: "on every route" (gradient/stress/derivative-buffer routes stay on
the dense pair route, typed refusal) and PME.

**design §11c — PBC structure optimization, two modes, three surfaces.**
`optimize_periodic_fixed_cell` (atoms, input cell carried through
bit-identically, `max|F| ≤ 1e-4 Eh/bohr`) and
`optimize_periodic_variable_cell` (unit-cell filter over `[3N u; 6 Voigt
ε]`, analytic gradient and stress, additionally `max|σ| ≤ 1e-5 Eh/bohr³`)
are separate entry points, not a flag, because they consume different
analytic quantities; `lbfgs_minimize_with_criterion` lets the physical
criteria replace a DOF-space RMS that is a statement about neither. CLI
`--cell-opt` + `--cell-opt-fmax`/`--cell-opt-smax`, Python
`optimize_periodic(relax_cell=)`, ASE `GxTB.optimize_periodic()`, registry
rows `opt-fixed-cell`/`cell-opt` (Wired). Gates (`tests/pbc_optimization.rs`,
5): fixed-cell water crystal 7 iterations, max|F| 5.035e-5 Eh/bohr,
descent 1.482e-3 Eh, worst accepted rise 0.000e0; variable-cell NaCl from
3 % compression 8 iterations, a 10.3402 → 10.7371 bohr, max|σ| 1.146e-3 →
7.268e-4 Eh/bohr³; a finite `etemp` is a typed refusal on both modes;
non-positive thresholds are input errors; Python/ASE 7 tests (parity for
both modes, cell untouched in mode i, the refusals, registry coverage).
Open: the lattice-constant cross-route gate against ASE's cell filter is
written but not closed — at Γ the 2-atom rocksalt cell is unbound out to
a = 13.858 bohr (`dE/da` still −1.0e-3 there; the first attempt's
expansion to 13.10 bohr was the optimizer being right about an unbound
surface), its `2×2×2` replica binds (`dE/da` crossing zero between 10.127
and 10.660 bohr) and that run exceeds an hour (`#[ignore]`/`@slow`); `--opt`
on a periodic input still uses the RMS criterion.

**Verified rather than reimplemented**: design §1.3 (the generic solvation value paths) (the ALPB Jet layer,
the ALPB analytic row) had; the contributor re-measured its gates (first order vs
hand-written 8.903e-16, second order vs Richardson 3.298e-11 with ratios
in [3.583, 4.253], the analytic `charge.alpb` F_R vs the retired FD row
5.201e-10 Eh/bohr², the frozen block 4.028e-10, solvated dα/dR 1.244e-9
relative) and left CPCM-X's production FD row in place (its σ is not a
Jet, the Jet-valued CPCM-X charges) rather than downgrading a working route to a refusal.

### Periodic DC-g-xTB at Γ (the divide-and-conquer track) — the torus partition, the cell-width guard, DC stress

**`dc` on a periodic cell.** The DC solver already replaces the
diagonalization step inside the production SCF, and the periodic Γ SCF runs
through that same driver, so periodic DC is the molecular machinery on the
folded Γ Fock plus one new ingredient: the partition sees the torus.
`partition::distance` is the minimum-image distance when the molecule
carries a cell (`Lattice::minimum_image_distance`), so a central region and
its buffer are sets of home-cell atoms claimed by their nearest image —
exactly the coupling the folded Fock has. A cell narrower than one subsystem
(the smallest perpendicular width below `2·(central + buffer)`, with more
than one subsystem) is refused by name with the remedy (a supercell): a
buffer wrapping through a lattice image onto its own central region claims
an atom twice under two images, which no partition of unity represents; one
subsystem covering the cell needs no guard, being the folded Γ SCF itself.
`run_dc`'s cell refusal is lifted; an explicit k-point grid is refused
toward the Born–von-Kármán supercell (DC at Γ on the supercell is the
k-point calculation, by the folding identity). `DcCalculation::scf_options`
keeps the options with the solver installed, and `dc_stress` re-runs the
production stress path with a fresh solver so every strain leg reads the
DC density and the DC energy-weighted density
(`energy_weighted_density_override`) — exact in the single-subsystem
limit, a Yang–Lee residual on a real partition, like the gradient. Gates
(`tests/dc_periodic.rs`, 300 K): the single-subsystem identity on the
10-bohr water cell — free energy 0.000e0 (bit-identical), gradient 4.0e-11 Eh/bohr
(largest force 4.0e-11S), stress 7.5e-14 Eh/bohr³ (scale 7.5e-14S); a
seamless four-water torus chain in a 22-bohr box (central 3.0 / buffer 7.5
bohr, four (each 3 central + 6 buffer atoms) subsystems): wrapping atoms through the boundary leaves
the torus partition identical, the production Γ free energy within
0.000e0 (bit-identical) and the DC free energy within 0.000e0 (bit-identical), while the Cartesian
partition of the same wrapped cell differs (the non-vacuity of the torus);
the partitioned run tracks the production value at 1.76e-6 Eh/atom
without collapsing onto it; DC on the `[2,1,1]` BvK supercell vs the
k-point SCF of the same grid 1.4e-14 Eh/cell; the guard refuses the narrow
cell (both a narrow cube and a narrow axis) and accepts the wide one. The
CLI `--dc` reaches `run_dc` with the input cell; the Python/ASE `dc` surface
is still molecular (`molecular_setup`), and `dc_stress` has no surface —
the three-surface wiring of periodic DC is open (design §11c), as are the
Yang–Lee two-layer stress gate on a real partition (the design notes the periodic torus partition's second layer)
and open-shell periodic DC (per-spin `KPair`, the periodic open-shell response).

### Analytic quartic force constants — the 2n+2 assembly on four nuclear legs

**`response::quartic_force` — `Φ_abcd = ∂⁴E/∂R_a∂R_b∂R_c∂R_d` by theory §6
on four nuclear legs** (the design §13 "quartic FC" row, the observable listed with
"`U^{(RR)}` pairs"; opened by the frozen Fock Hessian Jet). `assembly_2np2::fourth_derivative`
keeps its `|Λ| = 0` line and the three pairing functionals; every term with
an explicit nuclear derivative — the `|Λ| ≥ 1` lines of §6.2, the
constraint traces with `S^{(a)}…S^{(abcd)}`, and the frozen pieces of the
pairing functionals of §6.3 — is a Taylor coefficient of the density-Jet
frozen functional on a Route-A seed of the coordinates involved
(`E^{(abcd)}_frozen − Tr(WS^{(abcd)})` from `[t_a t_b t_c t_d]`,
`Tr(F^{(abc)}P^d)` from `[t_a t_b t_c s]`, `⟨P^c, F^{(ab)}_P[P^d]⟩` and
`Tr(F^{(ab)}P^{(cd)}_UU)` from one `Jet<5,4,126>`, `g^{(a)}[P^b,P^c,P^d]`
from `[t_a s u v]`, `⟨P^{(bc)}_UU, F^{(a)}_P[P^d]⟩` from `[t_a s u]`, the
pairing pieces from one `Jet<5,3,56>`), the overlap traces `Tr(S^{(abc)}W^d)`
from the raw-overlap builder's `contract`, and the `S^{(ab)}`, `S^{(a)}`
traces with the theory-§4 energy-weighted objects (`W^d`, `W^{(cd)}_UU`,
`W^δ`, `W^{(lδ)}_UU`, `W^{(bcd)}_ΛUU`) in closed form. The caller hands the
summed scalars to the assembly as `NuclearFrozenScalars`
(`FourthOrderFrozen::nuclear_quadruple`), so the generic assembly stays
generic and the four-field tuple is untouched. `3N` legs, one second-order
pair per distinct unordered coordinate pair the request touches (each a
`second_order_pair_response` on the frozen Fock Hessian Jet), ~30
frozen-functional evaluations per quadruple; nothing symmetrized. Gates
(`tests/analytic_quartic.rs`, distorted water, tight SCF): every
`Φ_abc,d` with `d = 4` (165 quadruples) against the Richardson difference of
the analytic cubic force constants along `d`: 2.314e-10 Eh/bohr⁴ (1.2e-10 relative, worst at [2,3,3,4]) on a 1.94 Eh/bohr⁴
scale (Richardson ratio 4.000 on the largest element); the slot
permutation asymmetry of three quadruples re-assembled in other slot
orders 1.9e-13; the translational sum rule over the fourth index
2.8e-12; 45 (all pairs of the nine coordinates; 9 leg solves, max residual 9.8e-11; 14895 s single-threaded for the full 165-quadruple column, which is why the standing gate keeps the a ≤ b ≤ c ≤ 2 subset (22 quadruples, 3631 s measured for the 32-quadruple c ≤ 3 form — every number identical to the full column) and the full column is the #[ignore] calibration) pair solves. Typed refusals: a periodic cell
(the periodic Jet seed), an open-shell reference (the open-shell frozen-kernel engine). **The engine works on
displacement patterns** (`analytic_quartic_force_constants_along`: one
3-vector per atom per pattern, `Φ = ∂⁴E/∂t_a∂t_b∂t_c∂t_d` along
`r → r⁰ + Σ t_i v_i`); the Cartesian entry point is that engine on the `3N`
unit patterns. A unit pattern keeps its Cartesian identity and its
bit-identical path; a general pattern's first-order leg is the linear
combination of the Cartesian legs (every block of a leg is linear in the
perturbation, the multiplier included) and its second-order pair and its
frozen scalars are the Jet engines seeded on the pattern through the new
`PerturbationId::NuclearPattern` (resolved by the adapters' pattern table,
`with_nuclear_patterns`; `FrozenKernelJet::fock_p_directions` and the
Route-A seed already took patterns). A mass-weighted normal mode `L/√m` as
a pattern gives `Φ_iijj` in the normal-coordinate units VPT2 uses, at
`N_modes(N_modes+1)/2` pair solves instead of the full Cartesian tensor —
an earlier change builds the analytic anharmonic force field on it and gates the
pattern engine against the contraction of Cartesian quadruples. Not yet
in this change: the CLI/Python/ASE surfaces of the Cartesian quartic.

### The frozen Fock as a Jet over the geometry (the Fock Hessian matrix), and the nuclear second-order response pairs

**`response::kernel_jet` now carries the frozen Fock, `F^{(α)}_frozen
= ∂^α F|_P` for `|α| ≤ 2`, in the `s⁰` slot of the same Jet whose `s¹` slot
is `F^{(α)}_P[X]` and whose `s²` slot is `g^{(α)}[X,X]`.** The SCC channels
had it for free (their Fock is evaluated as a Jet in `(t, s)`; the AES
channel's s-free potential slots, deliberately skipped for the kernel, are
now read out to second order in the geometry); the pieces the kernel does
not need but the FOCK does were added: the P-independent operators `H0(t)`
and the ACP Hamiltonian `B(t)ᵀ diag(w) B(t)` from the Jet matrix builder, the
H0 anisotropy `H_aniso(t)` from the frozen functional's block assembly
(`strain_frozen::aniso_matrix_jet`, refactored out of the energy sector,
which is now its trace), the degree-1 charge channels
`charge.first_offsite` / `charge.second_reference` as their s-independent
shell potentials, and the exchange's `kfock(P, S(t), Λ0(t))` stage with the
`(seed(P), P)` λ-adjoint. `FockPGeometry::frozen_fock([α])` reads it; a
finite external field refuses the slot by name (its operator's geometry
derivatives are not built). Gates on distorted water: `[0,0]` reproduces
the converged production Fock to 1.1e-16 on a 1.03 scale (every term, the
per-channel magnitudes printed — H0 0.51, ACP 0.37, first-order onsite
0.44, exchange 0.63, AES 1.1e-2, …), `[1,0]` the analytic frozen Fock
geometry column `F_R` to 1.3e-16, and `[1,1]` — the frozen Fock hessian
matrix, the object the nuclear frozen-Fock derivatives refusal withheld — contracted with a random
symmetric `Y` equals the density-Jet frozen functional's `[t_a t_b s]`
coefficient to 12 digits for a mixed and a diagonal pair (an independent
evaluation of the same physics), the matrix symmetric to 6.9e-18.

**The nuclear second-order response pairs.** `JetFrozenAdapter::fock([R, R])`
answers through the new slot, so `frozen_pair_objects` no longer refuses
an `(R, R)` pair and `second_order_pair_response` solves `U^{(ab)}` for
two nuclear coordinates with the same fixed-projector right-hand side the
field pairs use. Gate: `P^{(ab)}` of the pair (1, 5) on distorted water
against the Richardson difference of the first-order density `dP/dR_a`
re-solved at `R ± h e_b` (gauge-free, the AO density): 1.8e-11 on a 0.13
scale (ratio 4.001), and `P^{(ab)} − P^{(ba)}` of two independent solves
1.8e-16. This is the prerequisite of the 2n+2 nuclear assemblies (the
quartic force constants `Φ_ijkl`, design §13) and of the mixed nuclear
tuples.

### The analytic Hessian of a TDA excited state (theory §20) and the frozen-kernel Jet's `s²` slot (the kernel-Jet second-order slot)

**The analytic Hessian of a TDA excited state (`response::excited_hessian`,
`response::td_response`, theory §20).** `d²ω/dR_a dR_b` is the total
derivative of the excited-state gradient expression along `R_b` with
FIRST-order responses only: the Hessian's CPHF legs `U^b`, completed in the
parallel-transport gauge (`vv = −½𝔰_vv`, `ov = −𝔰_ov − U_voᵀ`) with the
first-order Fock in the transported basis `𝓕^b = 𝔉^b + U^{bᵀ}ε + εU^b` —
whose `oo` and `vv` blocks, not their diagonals, drive the operator
derivatives (the transported orbitals are not canonical at the displaced
point; its `vo` block is the CPHF residual, measured at 8.7e-12); the
amplitude response `X^b` of the linearized TDA eigenproblem
`(𝒜 − ω)X^b = −P_⊥(𝒜^bX)` on `X^⊥` (projected Jacobi-PCG with `tda_sigma`
as the operator, 7 steps to 1e-15 on water); and the multiplier response by
Interchange — `G_{a,Z}[Z^b] = −⟨Λ^a, (A+B)^bZ + Q^b/2⟩` with the Z-adjoint
`(A+B)Λ^a = G_{a,Z}` solved by the production CPHF solver, so `dZ/dR` is
never formed. One operator geometry derivative `𝒜^b[V]` (theory (20.9))
serves the TDA operator (`κ = 2`) and the CPHF operator (`κ = 4`). The
explicit part reads three Taylor coefficients of one density-Jet frozen
functional per coordinate pair (the generic frozen-energy engine, gathered with the excited-state `W`):
`⟨T + 2Z_s, F^{(ab)}⟩ = [t_a t_b s]`, `∂_a∂_b⟨D_s, 𝒦[D_s]⟩ = 2·[t_a t_b u²]`,
`−Tr(W S^{(ab)})` from the `overlap.pulay` sector; every kernel geometry
object (`K^{(b)}[T]`, `K^{(b)}[D_s]`, `K^{(b)}[Z_s]`) is the frozen-kernel
Jet's `[1,0]` slot, and The kernel-Jet second-order slot exposes that Jet's `s²` slot,
`g^{(b)}[X,X] = ∂_b ∂²F/∂P²[X,X]` (`FockPGeometry::g_geometry`; the
hand-expanded exchange gained its `s²` terms, `kfock(X, S(t), Λ1(t))` and the
`(seed(X), X)` λ-adjoint, and the affinity of `λ(q)` in the density
direction is checked on the `[γ, 2]` Taylor slices rather than assumed).
Gates: The kernel-Jet second-order slot — `g[X,X]` from the `s²` slot vs `restricted_g_bilinear` 5.6e-17
on a 0.11 scale, `⟨W, g^{(a)}[X,X]⟩` vs the density-Jet functional's
`[1,1,2]` coefficient to 12 digits (an independent evaluation of the same
physics); gate 1 — `ω^b = Xᵀ𝒜^bX` (the `U^b` route, no Z-vector) vs the
Z-vector excited-state gradient 1.4e-13 on a 0.54 scale over all 9
coordinates of distorted water; gate 2 — the gauge-free transition-density
response `dD_s/dR_b = Sym(CX^bCᵀ) + Sym(C(U^bX + XU^{bᵀ})Cᵀ)` vs the
Richardson difference of re-converged SCF+TD roots (sign fixed by
`⟨D_s(R), D_s(R ± h)⟩ > 0`) 2.2e-10 on a 1.2 scale, ratio 4.000 (the
amplitudes themselves are not gauge-free and are not compared); gate 5 —
the assembled, unsymmetrized `d²ω` (row = Hellmann–Feynman index, column =
response index) vs the Richardson difference of the analytic excited-state
gradient at the analytic-Hessian SCF tolerances: 9.0e-8 Eh/bohr² (1.3e-8 relative) on a
6.9 scale (worst |ratio − 4| 0.001), permutation
asymmetry 1.0e-12, translational sum-rule residual 9.4e-12,
`ω^b` vs `dω/dR` inside the run 1.4e-13; the water S₁ root at
ω = 0.63141869 Eh. **The first assembly failed this gate at 2 %**
(0.128 on a 7.0 scale, the error independent of the step): the per-term
breakdown (`HessianBreakdown`, kept on the result) bisected against the
Richardson difference of the three gradient pieces separately localized it
to the `W` group (the `F_R` and coupling groups agreed to 6e-8 and 6e-9
while the `W` group was off by 0.11) — the rotation of `W`'s AO embedding,
`⟨U^bW + WU^{bᵀ}, 𝔰^a⟩` (theory (20.12)), was missing; adding it closes the
gate. The conjectured closed form of the Z-adjoint (`Λ^a = −2U^a_vo +
κ𝔰^a_vo`) was measured and rejected (0.22–0.67 on a 0.39 scale for
κ = 0, 1, 2), so `Λ^a` stays a solve. The excited-state Hessian is the ground-state analytic
Hessian plus `d²ω` (`ExcitedStateHessian::total_hessian`). Typed refusals:
a periodic cell (finite-q excited states), RPA, the triplet arm, a root above the lowest
(`IndefiniteStrategy`), the antisym-exchange flag. Not yet: the
CLI/Python/ASE surfaces (§11c backlog), excited-state frequencies with the
Eckart projection, and the response caching and streaming(ii) sharing of the ground-state CPHF legs
(the ground-state Hessian is re-solved today).

### The cell list (neighbour lists), one geometry-response cache for the Hessian and the APT (response caching and streaming(ii)), and the Fermi-contact `J` assembly (§9.2 nuclear-moment perturbations and J coupling) — contributor

**design §12 (neighbour lists), the cell list, wired into repulsion and D4.**
`periodic::neighborlist` is the cell (Verlet) list design §12 (neighbour lists) asks for,
built to the one constraint that matters: it **re-sorts**, so each row's
candidates come out ordered by `(j, image_index)` — exactly the sequence
`for i { for j { for image } }` visits — and every pair reduction sums the
same products in the same order, bit for bit. Distances are the production
expression `(r_i − r_j) + T` then `norm`, with the same `1e-14 < r ≤ cutoff`
tests, and the periodic form never bins an image: the home-cell grid is
queried at `r_i + T`, so an image that cannot reach anything is rejected in
`O(1)` while the image count grows as `(2⌊cutoff/h⌋+1)³`. Wired into
`formula::repulsion` (`repulsion_matrix_images`, `repulsion_gradient_images`,
`repulsion_energy_potential_gradient`) and `formula::d4srev`
(`d4srev_pairwise_scf_energy_potential[_images]`), molecular and periodic;
periodic D4 additionally skips the `n_ref²` reference reduction for pairs no
image brings in range (value-neutral — such a pair contributed nothing).
Gates: strict bit-parity **5/5**, `pbc_forces_stress` **26/26**,
`formula::repulsion` **17/17**, `formula::d4srev` **32/32**, plus a new
enumeration gate asserting set and order and `to_bits` of every
`delta`/`distance` against the brute-force triple loop on a random 60-atom
cloud (cutoffs 4/10/50/∞ × 3 orders: 18/206/1770/3540 pairs), a NaCl 3×2×2
supercell (96 atoms, 27 images: 864/1728/12000/24000) and the water crystal
(3 atoms, 2197/3375 images: 3068/4594/5478/8184). **That gate earned its
place immediately**: the first wiring failed strict bit-parity on both
periodic fixtures (`water_crystal_gamma` value 0 `-6.216455806984389e-1 →
-6.216455803943761e-1`, 4.9e-10 relative) because the cell band was
half-open at the top while the binning clamps a point sitting exactly on
`max` into the last cell — and a 10-bohr cubic cell with a 50-bohr cutoff
produces `|T| = 50.0` *exactly* at `T = (±5,0,0)`. The enumeration gate
localized it as 3066 vs 3068 pairs; the band is now widened one cell each
way. Measured on `examples/scaling_probe.rs` (one run, two sizes, box idle,
energies identical to every printed digit): molecular gradient 30 atoms
0.804 s / 5.81 s CPU → 0.737 s / 5.54 s, 63 atoms 3.950 s / 26.12 s →
3.748 s / 24.59 s; PBC NaCl gradient 16 atoms 15.03 s / 121.54 s → 13.51 s /
119.99 s, 54 atoms 63.09 s / 431.83 s → 50.63 s / 424.99 s. **No order
reduction is claimed**: the production repulsion cutoff is 50 bohr and a
63-atom water cluster spans far less, so the grid legitimately degenerates
to one cell, and the molecular D4 route applies no cutoff at all — the
wired loops are simply not the bottleneck at these sizes. The CN loops, the
γ2/AES short-range halves, τ3, the exchange softmin, EEQ-BC and the ACP
enumeration are the next increment.

**design §12 (response caching and streaming (ii)), one geometry-response cache shared by the Hessian and
the APT.** `response::geometry_density::GeometryResponseCache` holds the
converged per-coordinate `dP/dR` and `U^R` of one state, keyed by a
`GeometryResponseKey` (geometry, charge, multiplicity, `nao`, electron count
and an FNV-1a digest of the converged density — which is what distinguishes
two states that share a geometry but not their options), with
`get_or_solve` solving only the missing columns. The analytic Hessian fills
it as its CPHF loop runs (the loop is untouched; it inserts `dP(U^a) + P_a^S`
from the two objects it already holds) and the analytic APT reads it, so an
`--ir` run solves each `U^{(R)}` column once instead of twice. The old body
of `density_geometry_derivatives_for_with_report` became
`solve_geometry_response_columns` and the `_with_report` entry is now a
projection of it, so there is still exactly one `U^{(R)}` assembly in the
crate. Caching is **opt-in**: `hessian::analytic_hessian_report` allocates
none, because a full cache is `O(3N·nao²)` — the residency response caching and streaming(iv) spent its
increments removing (~192 MiB of densities plus ~48 MiB of amplitudes at
126 atoms / nao 252) — and only a caller with a second consumer lined up
pays for it, for whom the densities were being materialized anyway.
Measured through a new process-wide solve counter
(`response::solver::solves_performed`, a diagnostic nothing branches on):
**water 18 → 9 solves (saved 9 = 3N)**, **a 21-atom 7-water cluster 126 →
63 (saved 63 = 3N)**, with `solved() = reused() = 3N` in both. Bit-identity
is asserted twice: isolated (on one generated state, cached vs freshly
solved columns — **0 differing `dP/dR` elements and 0 differing `U^R`
elements**, max |dP/dR| 6.0851e-1 / 6.0963e-1) and end to end, with the
identical uncached pipeline run a third time as the control so the
pipeline's own reproducibility is measured rather than attributed to the
cache (Hessian elements differing uncached-vs-repeat 0, uncached-vs-cached
0; APT entries differing 0, max |APT| 0.8492 / 0.8520). A foreign state, a
foreign solver configuration and an out-of-range coordinate are typed
refusals, and the design §2.2 verdict travels with the reused columns. The
vibrational path threads one cache from the Hessian into the APT; the
public `vibrational_analysis_*` signatures and the CLI/Python surfaces are
unchanged. The Raman routes have nothing to share (the analytic one solves
`U^F`/`U^{(FF)}`, the fallback runs displaced polarizabilities at other
geometries), so `3N` is the whole available saving; `elastic::internal_strain`
and `phonon::nac` can now take the type and remain on the ledger.

**design §9.2 (nuclear-moment perturbations and J coupling), `J_NN'` assembly for the Fermi-contact channel.**
`magnetic::j_coupling` is the `J` assembly and reporting layer over the
Fermi-contact physics that landed in `spin::coupling` — it converts
`K^FC_{NN'} = Tr[P^{(N)} h^FC_{N'}]` to `J[Hz]` through the one unit chain in
the crate and exposes the identities as readable properties, and it
deliberately does not re-derive `h^FC`, the triplet response or
`γ_Nγ_{N'}ħ/2π` (two homes for a `±½` or a `2π` is how two answers to the
same question drift apart). `FermiContactCoupling` carries per-ordered-pair
`k_fc_au` / `j_fc_hz` with the isotope used, plus `j_fc_hz_for_isotopes`
for isotopologues — `K` is electronic, so HD is H₂'s `K` with `g(²H)` on one
side. SD, PSO and DSO are typed, stage-named refusals (`§9.2 SD`; `NMR integral families/§8.3`
for the `⟨μ|r_N/r_N³|ν⟩` integrals plus the anti-Hermitian solver sector;
`NMR integral families/§8.3` for the two-centre Becke quadrature with its grid-convergence
report), never zeros, and `total_j_couplings` forwards to the single nuclear-moment perturbations and J coupling
refusal, so an FC-only number cannot leave under the name `J`. Gates (all
printed): the Maxwell symmetry computed both ways with nothing symmetrized —
water **2.436e-13** relative at max |K| = 5.803844e-8 a.u. and the doublet
water cation **9.990e-13** at 5.587425e-8 (gate 1e-8); versus a real
finite-FC-field UHF calculation on CLOSED-SHELL H₂ (new coverage — the
landed gate is on a UHF doublet), raw quotients 2.7205e-4 and 6.8050e-5
relative at Fock amplitudes 3.2e-3/1.6e-3 with **Richardson ratio 3.998**
(gate [3.5, 4.5]) and the extrapolated quotient **4.8430e-8 relative**
(3.6984e-15 absolute, gate 1e-6); rigid-motion invariance of `K` under a 40°
rotation about (1,2,3) plus a translation, **2.740e-12 relative** (gate
1e-10, and it needs tight SCF stop rules — at `K ≈ 5.8e-8 a.u.` a 1e-10
relative gate is ~6e-18 absolute, so the production stop rule would
otherwise be what is measured: 5.263e-9); and the `[experimental]` anchor,
H₂ at 0.741 Å giving `K = 7.636632e-8 a.u.`, `J^FC(¹H,¹H) = 1.1625e3 Hz` and
`J^FC(¹H,²H) = 1.7845e2 Hz`, i.e. 4.15× the experimental 280 Hz / 43 Hz —
expected, since FC is one channel of four and the minimal q-vSZP basis has
no nuclear cusp. Open-shell references are computed rather than refused
(the triplet response already takes a UHF reference; refusing would have
deleted gated physics), while a periodic cell is refused by name.
Cross-checking also turned up stale measured numbers in `spin::coupling`'s
own doc blocks — H₂ was quoted as `9.389877e-8` / `1.4294e3 Hz` and the
cation symmetry residual as `1.391e-20` where the live code gives
`7.636632e-8` / `1.1625e3` / `5.582e-20` — now corrected in
`spin/coupling.rs` and the `spin/mod.rs` measured table. Library entry
point only; the CLI/Python/ASE wiring for `J` stays on the §11c backlog next
to `spin::collinear::local_spin_susceptibility`.

### The frozen functional for molecules at any order over a Jet density (the generic frozen-energy engine), the NN adjoint of the basis classes (the parameter-direction Jet seed step 2), analytic cubic force constants

**`response::strain_frozen` on molecules, at any Jet order, over a
Jet-valued density.** The Jet frozen functional (born periodic and
order-2 for the strain track) is now (i) generic in the Jet order — every
sector `Jet<D, O, N>`, the driver-order requirement `≥ O`, and the AES
energy rewritten as the all-orders Taylor expansion of the linear
interaction (one `aes_interaction` per Taylor coefficient of the moments,
exact at every order; the old order-2 completion is its truncation); (ii)
molecular — `FrozenContext` takes `cell: Option`, every image list is the
single home translation, the Ewald long range is absent, and the charge /
third-order / exchange / anisotropy sectors carry their molecular
production forms (the direct effective-Coulomb kernel with `r = 0` as a
Constant on same-atom pairs, the direct MFX / BOCORR kernels, no cutoffs);
(iii) evaluated over a JET-VALUED density `P(s) = P + Σ s_k X_k`
(`on_seed_with_density`, `density_jet`), so the mixed density / geometry
coefficients are the density-differentiated frozen objects the 2n+1 / 2n+2
assemblies read — `Tr(X F^{(a)}_frozen)`, `⟨X, F^{(a)}_P[Y]⟩`,
`⟨X, F^{(ab)}_P[Y]⟩` and, at order 4, the excited-state Hessian leg
`⟨X, ∂²K/∂R²[Y]⟩` — with no AO matrix `F^{(ab)}_frozen` ever formed (the
object design §5 asked for as a matrix arrives as every trace a consumer can
ask for); (iv) shift-aware (the sectors read the installed NN model's
view). Gates on distorted water: (0) — all 13 sectors reproduce the
production energy breakdown to 1.4e-15 relative and the total to
round-off; (1) — the first derivative is the production analytic gradient
(5.6e-16 worst over 9 coordinates: the Lagrangian is stationary in `P`);
(2) — the second derivatives against a Richardson-arbitrated difference of
the fixed-`(P, W)` first derivative (`gather_with_weighted`): the Jet
agrees to 1.0e-11 Eh/bohr² (4.6e-11 relative on a 0.218 scale, worst |ratio − 4| 0.000), while the production frozen Hessian deviates from the
same arbitrated difference by 2.3e-9 Eh/bohr² (2.3e-9 Eh/bohr² on a 0.22
scale, 1.07e-8 relative — a measured statement about the production
frozen Hessian, far inside its 2e-5 acceptance gate, recorded here); (3) —
the third derivative of a `Jet<3, 3, 20>` Route-A seed against the
Richardson difference of the second: ratio 4.000, 2.9e-13 on a 1.6e-3
scale (every sector printed) — the first analytic `E^{(RRR)}_frozen` the
crate produces; (4) — the density coefficients: `⟨X, K[Y]⟩` vs the
production kernel apply to 12 printed digits (−2.221234016477e-2 both routes), `Tr(X F^{(a)}_frozen)` vs the analytic
`F_R` column to 12 printed digits (+9.889992732964e-2 both routes), `⟨X, F^{(a)}_P[Y]⟩` vs the nuclear frozen-Fock derivatives kernel_jet engine
to 12 printed digits (+3.341011059943e-3 both routes). The periodic strain gates (values, stress, pure and mixed
second derivatives) are unchanged and green on the refactored functional.

**The parameter-direction Jet seed step 2 — the analytic NN adjoint of the four basis-affecting /
operator classes (`nn::adjoint_jet`).** `∂E/∂x` of `qvszp_exponent_scale`,
`cn_covalent_radius`, `eeqbc_chi` and `acp_projector_exponent` is the
first Taylor coefficient of the frozen functional on a Route-A seed whose
one direction is the parameter — the Lagrangian is stationary in `P`, so
its explicit parameter derivative at fixed `(P, W)` is the total
derivative, Pulay term included (the `overlap.pulay` sector) — times the
bounded chain `B'(x)`, taken at the shifted point. Slots the basis does
not use (an absent `(atom, shell)`, an atom without ACP projectors) are
exact zeros, stated. Gate (`tests/nn_jet_adjoint.rs`): every slot of the
four classes on distorted water at a shifted point (0.3·bound on several
slots of each class plus two mechanism-A shifts) vs the Richardson-
arbitrated central difference of the re-converged SCF energy: 13 slots gated, every Richardson ratio 3.998–3.999, worst |analytic − Richardson FD| 1.3e-13 (3.9e-9 relative on the 3.4e-5 qvszp column); the eeqbc_chi column is 1.9e-7 (∂E/∂χ × the 1e-4 inner scale) and agrees to 5.8e-15 (3e-8 relative).
Routing (`energy_gradient_hybrid`, the registry's `analytic_adjoint`
flags, `nn_train`) follows once the in-flight periodic NN legs land; the
mechanism-A route is untouched. With this, 15/15 classes have an analytic
`∂E/∂Δp`.

**Analytic cubic force constants (`response::cubic_force`).**
`Φ_abc = ∂³E/∂R_a∂R_b∂R_c` by the symmetric 2n+1 form on three nuclear
legs (`assembly_2np1::nuclear_first_order_legs`, promoted from the Raman
interchange gate to a production routine; `3N` CPHF solves), with every
frozen object read off one density-Jet frozen functional per triple
(`Jet<6, 3, 84>` over the three coordinates and the three leg densities):
`E^{(abc)}_frozen`, `Tr(W S^{(abc)})` (the Pulay sector's third
coefficient), `Tr(F^{(bc)}_frozen P^a)` and `⟨P^b, F^{(a)}_P[P^c]⟩` as
Taylor coefficients, `S^{(bc)}` from the seed's raw overlap;
`ThirdOrderFrozen` gained the pre-contracted forms (`f_ab_trace`,
`w_s_abc`) for it. The tensor is filled from the `a ≤ b ≤ c` evaluations;
the permutation asymmetry of the non-symmetric assembly and the
translational sum rule are measured, never symmetrized. Gates on distorted
water: the full `3N × 3N` slice along one coordinate vs a Richardson-
arbitrated difference of the analytic Hessian 5.7e-8 relative (ratio 3.972; 165 triples, max |Φ| 0.827); permutation
asymmetry 1.2e-16; translation residual 1.3e-12; the
mode-basis projection vs `anharmonic::cubic_force_constants` (the
finite-difference-of-Hessians route, now the cross gate) 4.0e-8 relative (worst |Δ| 2.7e-8 on a 0.668 scale).
Typed refusals: a cell (the periodic Jet seed), an open-shell reference (the open-shell frozen-kernel engine).

### Three surfaces for the piezoelectric tensor, the spin response, α(ω) and the orbital export (design §11c)

**The piezoelectric response piezoelectric tensor — three surfaces.**
`elastic::piezo::piezoelectric_tensor` reaches the CLI (`--piezo N1 N2 N3`,
with `--piezo-step`, `--piezo-columns xx,yy,zz,yz,xz,xy`,
`--piezo-relax-ions`, `--piezo-strain-charge` and a self-describing
`--piezo-save` text file carrying `e` in e/bohr² and C/m², `d` in pC/N, and
the determination mask in its header), Python
(`gxtb_rs.piezoelectric_tensor(...)`, every tensor a `(3, 6)` array plus
the phase/AES legs, `improper`/`convective`, `column_determined`,
`converged`, `warnings`, `provenance`) and ASE
(`GxTB.get_piezoelectric_tensor()`; diagnostics on
`calc.warnings`/`calc.converged`, never in `calc.results`). Molecular
input, a slab/chain, and every flag that would be silently ignored are
refused before any SCF. Registry row `piezoelectric-tensor`; README row.
Parity on the LiH chain of `tests/piezoelectric.rs` (`[3,1,1]`, normal
strains): Rust, Python and ASE all return `e_xx = 4.4888791256911199e-4`
e/bohr² bit-identically (relative 0.0 against the Rust-produced
reference; asserted at rtol 1e-10), with the AES leg measured at 60.4 % of
the tensor and `route_deviation` 1.28e-9. New golden case
`cli_golden_piezo` (3.1 s). The CLI gained the named `--piezo-columns`
mask so the three surfaces express the same `columns` argument.

**design §9 spin response — three surfaces.**
`spin::collinear::local_spin_susceptibility` and
`spin::coupling::fermi_contact_couplings` reach the CLI
(`--spin-susceptibility` prints the atom-resolved χ with the sum-rule and
symmetry residuals beside `max|χ|`; `--spin-couplings` prints `K^FC` in
a.u. and the Fermi-contact channel alone in Hz per ordered pair with its
isotope, and states that SD/PSO/DSO are deferred so no `J` exists), Python
(`spin_susceptibility` → `{chi, chi_atoms, shell_atoms, reference,
sum_rule_residual, symmetry_residual, max_abs, converged, warnings,
provenance}`; `fermi_contact_couplings` → per-pair `fc`/`fc_j_hz`/
`j_hz=None`/typed deferral strings) and ASE (`get_spin_susceptibility`,
`get_fermi_contact_couplings`). Both are molecular-only refusals before
the SCF. The hyperfine dipolar tensor (`DipolarPart::Computed`) is
confirmed to reach all three surfaces and is asserted at the parity level
(traceless to ≤ 1e-8·max, entry by entry ASE↔native; CH₃ carbon
±90.996/+181.991 MHz). Registry rows `spin-susceptibility` and
`fermi-contact-couplings`; README rows. Measured at the Python surface:
water (RHF triplet) sum rule 8.88e-16 against `1e-10·max|χ| = 4.82e-10`;
CH₃ (`uhf=1`) 8.15e-11 against 6.62e-10; FC symmetry residual 1.73e-20 on
a scale of 5.95e-8. New golden case `cli_golden_spin_alpha` (0.05 s).

**α(ω) and the orbital JSON export — the NotWired census 4 → 3.** `response::dynamic_polarizability` reaches the CLI
(`--alpha-omega ω1[,ω2,…]` in Hartree: ω₁ printed once in Eh and eV, then
the tensor and isotropic value per ω; molecular-only refusal before the
SCF, mirroring `--polarizability`), Python (`dynamic_polarizability(...,
omegas=[...], near_resonance_window=1e-2)` → one dict per frequency) and
ASE (`get_dynamic_polarizability`, atomic units — the Å³ conversion stays
with the `polarizability` property alone). `α(0)` is bit-identical to the
static tensor on both the native and the ASE surface (asserted with `==`),
with resolvable dispersion to ω = 0.05 Eh (2.422605 → 2.430067 a.u.) and
ω₁ = 0.658062 Eh. The `orbitals-save` row is now `WIRED`:
`gxtb_rs.save_orbitals(numbers, positions, path, …)` and
`GxTB.save_orbitals(path)` build the report with
`output::orbitals::orbital_report_for_run` and hand it to the same
`output::orbitals::write_orbital_report_json` the CLI's `--orbitals-save`
uses — one writer, three surfaces, files compared byte for byte — so every
surface receives the Fermi levels, the kt, the measured report-vs-SCF
density deviation and the refusal to write a mismatched occupation
column. The registry census pin moves 4 → 3; the remaining
`taylor-response`, `third-derivative-2n1` and `streamed-gradient` rows
and their reasons are unchanged. Contributor-side gates: pytest 61 passed / 6
skipped on the touched suites, `cli_golden` 18 passed / 5 ignored, clippy
(default and `python` feature) and rustdoc clean.

**Build-tree note.** An editable Python install drops
`gxtb_rs.abi3.so` into the source `python/gxtb_rs/`, and a plain
`rsync --delete` from Windows deletes it; the sync commands now exclude
`*.so` and `__pycache__`.

### The Route-A seed (any order, mixed parameter/geometry directions) and the Jet division value slot

**Route-A seed (design §1.4(b)) — `CartesianOverlapSeed::seed_route_a`.** The
descriptors and the contraction coefficients are computed as Jets directly
from the `Scalar`-generic value kernels of the first Jet slice–the generic q-vSZP value path over the seeded
positions and parameter variables — no driver table, no composed
coefficient: `CN^{H0}(t)` from the erf count (generic in the radius too,
`coordination::d4_erf_count_with_radius`, bit-identical to `d4_erf_count`
at a constant radius over a 4000-point grid), `CN^{basis}(t)` from the
option-selected form (MCTC-erf, or the global count), `q_EEQ(t)` from the
The generic EEQ-BC value path chain (`eeqbc_cn_qloc` → `assemble_eeqbc_system` → `JetLinearSolve` on
the production value solution), the coefficients from
`qvszp_qeff_value` → `qvszp_raw_coefficients` → the metric normalization
(the H0 basis over the Jet metric of its exponents when an exponent
direction scales it). The parameter classes enter where they act:
`cn_covalent_radius` as `r_cov·(1 + t)` in the count, `eeqbc_chi` as the
exact affine difference of two right-hand-side assemblies, the exponent
classes as in step 1. Consequences: `driver_order = ORDER` — a
`Jet<3, 3, 20>` seed carries `∂³q_EEQ/∂R³` and `∂³coeff/∂R³` — and a
parameter direction may be mixed with geometry directions. Gates on water:
value slots all 65 bit-identical to the table seed (`to_bits`; the generic EEQ-BC value path EEQ gate's ulp count of Jet value coefficients went from a few to 0 with the division fix below); first and second Taylor coefficients of every
descriptor and coefficient vs the (exact) tables ≤ 4.4e-16 absolute at O(1)
scale over three direction sets (Cartesian pairs and a molecular strain +
Cartesian pair); third coefficients vs a Richardson-arbitrated central
difference of the table seed's second coefficients, ratio 4.000, 2.5e-11
relative — the first order-3 descriptor derivative the crate produces; the
mixed `(H1_y, χ_O)` seed's pure slots reproduce the step-3 tables exactly
(0.000e0) and its `∂²q_EEQ/∂R∂χ` matches the Richardson difference of the
χ table at 1.4e-14 (ratio 4.000), while the mixed `∂²S~/∂R∂χ` matrix block
matches the difference of the table route's χ derivative at 5.1e-13
relative (ratio 4.000) — the object the NN force-loss adjoint needs.
Refusals name their stage: a cell (the periodic Jet seed, the periodic increment), the
logistic basis-CN form (nuclear frozen-Fock derivatives), a mechanism-A class (the parameter-direction Jet seed), a probe
override or the iterated basis. The table seed keeps refusing mixed sets;
its role is now the cross gate of Route A at orders 1–2.

**Jet division: the value slot is the direct quotient.** `a / b` on Jets
was `a · b.recip()` in every coefficient, so a value coefficient that went
through a division carried the reciprocal's rounding (the generic EEQ-BC value path counted it in ulp;
the Route-A gate measured a 1-ulp drift of the q-vSZP normalization
`raw/√(rawᵀMraw)` on three of twelve H0 coefficients). The value slot of
`Jet / Jet`, `Jet /= Jet` and `f64 / Jet` is now `a₀ / b₀` (one rounding);
the derivative coefficients keep the reciprocal series. The f64
instantiation of every genericized kernel is untouched (it never sees
`recip`; strict bit-parity 5/5), and every Jet value coefficient now
reproduces the f64 expression it was genericized from bit for bit through
divisions as well.

### NN-xTB — every mechanism-A adjoint, the periodic graph, the analytic force-loss adjoint

**Analytic NN parameter adjoints (design §11).** Completed the analytic `∂E/∂Δp` for
mechanism A: `hubbard`, `shell_hubbard` and `fock_cscale` join the eight
existing classes, so all eleven Fock-level classes now have a closed form
and only the three basis-affecting classes and the one integral-operator
class remain on the full-SCF difference. The three reach the energy through
kernels rather than matrix elements, so `nn::kernel_hubbard` contracts the
Same `∂E/∂(kernel)` adjoints the geometry gradient uses — the production
γ₂/τ₃ gradient routines fed `∂kernel/∂parameter` in place of `∂kernel/∂R`,
and `kfock_unified_with_adjoint`'s `gamma_adjoint`/`bocorr_adjoint` —
against exact proportionality chains (`η_s ∝ U_A`, `U^x_s ∝ U_A`, `κ`
linear in `½(c_I+c_J)`). Three closed forms were new: `∂γ_MFX/∂w`,
`∂avg_mfx_hardness/∂U` and `∂τ₃/∂η`. Gated against the step-halving-
arbitrated central difference of the re-converged SCF at ≤ 9.6e-8 relative
on closed- and open-shell fixtures (gate 1e-7, Richardson ratios 3.99),
against `param_fit`'s per-element difference at ≤ 8.4e-9 (gate 1e-5), with
every leg's share printed (the MFX exchange leg is 1.09 of `hubbard`'s
gradient, the BOCORR leg is all of `fock_cscale`'s) and the linear-form
identity certified by Euler's identity at 0.000e0 relative. The split
(non-unified) exchange assembly is refused by name rather than contracted
in the wrong space. `shell_hubbard` does not reach the exchange (whose
hardness is `ps_fock_shell_hubbard`, a different array) — established from
the code, not assumed.

**Periodic NN-xTB (design §11).** The equivariant network now builds a
Periodic neighbour graph: every lattice image of every atom within `rc`,
including an atom's own images, with no minimum-image convention (`rc` =
5 Å routinely exceeds half a cell edge). The image translation is carried
on the edge and the reverse pass differentiates with it held constant, so
`dΔp/dR` accumulates onto home atoms and a self-image edge contributes
exactly zero. A run with no cell stays bit-identical. Gated: the large-box
limit reproduces the molecular prediction exactly (0.000e0, gate 1e-12),
2×1×1 and 2×2×2 supercell replicas reproduce the primitive `Δp` on every
copy (0.000e0 and 5.6e-17, gate 1e-12), translation and rotation of the
contents together with the lattice are invariances (0.000e0 and 5.6e-17,
gate 1e-10), the position VJP matches a Richardson-arbitrated difference at
1.7e-11 of the gradient scale (gate 1e-8), and the periodic graph carries
28 edges against the molecular 2 on a 4-bohr cell — 26 image edges, 12 of
them an atom's own. `NnModel::predict` accepts a cell; `nn::driver` (and
through it the CLI and Python) still refuses one, and the refusal now names
the gap that remains — `∂E/∂Δp` is assembled from molecular
H0/repulsion/AES adjoints — instead of the graph, which is no longer
molecular. `∂Δp/∂ε` is not implemented, so an NN-consistent stress stays
unavailable.

**The analytic force-loss adjoint (design §11).** The force-loss adjoint `∂²E/∂Δp∂R` is
now analytic for `increment` (an exact structural zero: all three terms of
the 2n+1 form vanish individually) and `hubbard_derivs`, replacing the
finite difference over `Δp` of the re-converged gradient for those columns
in `nn_train`. The route is the non-stationary 2n+1 form with `Δp` as the
Hellmann–Feynman index and `U^{(R)}` for the response — `3N` CPHF solves
per sample per step regardless of how many slots are trained, chosen over
`U^{(Δp)}` because the latter is `n_slots ≈ 20N`–`30N` solves and would
need a `Δp` `Perturbation` that design §2.1 has not built. The remaining nine
mechanism-A classes are refused by name, each naming the one object it
lacks (its own `∂²E_frozen/∂Δp∂R` — exactly what the Route-A parameter
seed of design §1.4(b) supplies at once), and the mechanism-B/C classes are
refused for the missing `−Tr(W^{(R)} S^{(Δp)})`. Gated against the
arbitrated central difference of the production gradient at 3.8e-8
relative over 27 components (gate 1e-7, ratios 3.996–3.998), and
end-to-end against the finite difference of the whole weighted loss at
2.0e-7 (gate 1e-6). The design §15(c) interchange identity is recorded as
deferred — only one route exists — and a reference-free identity stands in
its place: `Σ_s dq_s/dR_c = 0`, measured at 1.0e-14. A non-converged CPHF
makes the assembly refuse, per design §2.2. Stale justification text in
`tests/cli_matrix.rs` (the NN graph "carries no lattice images") corrected.

### Parameter Jet directions for the descriptor classes (the parameter-direction Jet seed step 3)

**The parameter-direction Jet seed step 3 — `Direction::Param` for the two descriptor classes**
(`eeqbc_chi`, `cn_covalent_radius`; design §1.3 (the parameter-direction Jet seed)). Each seeds a new
`DescriptorLeg::Param` of the seed's driver tables instead of the Cartesian
tangent: `eeqbc_chi[B]` carries `∂q_EEQ/∂χ_B`, the exact response of the
EEQ-BC solve — the right-hand side of the augmented capacitance system is
affine in χ and its matrix does not depend on χ, so one dense solve per atom
on the same matrix gives the derivative to round-off
(`formula::eeqbc::eeqbc2025_chi_derivatives`; the part gate checks that
central differences of the production solve at h = 1e-2 and 1e-3 agree with
the table and with each other to 2.5e-14, i.e. no truncation error at all,
and Σ_i ∂q_i/∂χ_B = 0 to 1e-12); `cn_covalent_radius[B]` carries the log
direction `r_cov,B·∂CN^{H0}/∂r_cov,B` from the closed-form radius derivative
of the erf count (`coordination::d4_erf_count_rcov_derivative`, Richardson-
arbitrated against a central difference in the radius at p = 1 and at
fractional p — ratios 3.999–4.002, ≤ 4.4e-8 relative vs the extrapolated FD; `gxtb_erf_coordination_rcov_derivatives_with_shifts`, gated
against the production shifted count through the multiplicative chain
`dp/dx = r_cov·B'(0)` with ratio in [3.5, 4.5] (asserted per atom and coordinate) and ≤ 1e-7 relative vs the
extrapolated FD, every atom of water shifted in turn). The legs are
Selective and gated as bitwise zeros: the q-vSZP basis CN reads its own
radius table (`qvszp_cov_radius`) and the EEQ-BC its own, so a radius seed
leaves `S~` and the ACP projector overlap exactly unmoved. The seed's base descriptors are now the shifted ones
(`eeqbc2025_basis_charges_with_shifts`,
`gxtb_erf_coordination_numbers_with_shifts` on `options.nn_shift_view()`),
gated by rebuilding water's production `S~`/`H0` under 0.4·bound shifts of
both classes at once (the matrices move by more than 1e-4 (asserted); the seed's value
slot under the same shifts agrees to 2.2e-16 (S~) / 1.1e-16). Matrix gates (the
step-1 protocol): `S~`, `H0` and `S_proj` under `χ_O` (the χ class reaches every
matrix built on the q-vSZP basis, the projector overlap included, through
the contraction coefficients), `H0` under `r_cov,O` — value
slots 2.2e-16 / 5.6e-17 / 2.2e-16 / 5.6e-17 for S~(χ), H0(χ), S_proj(χ), H0(r_cov); first derivatives vs the shift-rebuilt production matrices
over the FD adjoint's own raw step, Richardson ratios 3.997 in all four cases, 2.1e-7 (S~, H0, S_proj under χ) and 2.1e-7 (H0 under r_cov)
relative vs the extrapolated FD. A parameter seed reports `driver_order = 1`
(no second-order parameter table; the affine χ class could be promoted
exactly when a consumer needs `|α| = 2`). Typed refusals: a parameter leg in
an order-2 mixed `(R, ε)` set, a descriptor class on a cell (no image-summed
tables), a mechanism-A class (no matrix-element dependence to seed), and —
still — a parameter direction mixed with geometry directions in one seed
(the Route-A seed of design §1.4(b) is what lifts that). The kink audit's
`SOURCES`/`CLEAN_FILES` are unchanged: the new derivative routines are
plain `f64` bodies.

### Parameter Jet directions (the parameter-direction Jet seed step 1) and the triplet / open-shell excited-state gradients

**The parameter-direction Jet seed step 1 — parameter directions in the Jet builder for the two exponent
classes** (`qvszp_exponent_scale`, `acp_projector_exponent`; design §1.3 row
The parameter-direction Jet seed). `Direction::Param` now seeds: the targeted shell's H0-exponent basis
carries the log direction `1 + t` of its scale (`d/dt = p·d/dp`), and its
H0 contraction is re-normalized over the Jet metric of the scaled exponents
(`primitive_metric_jet` + `normalize_with_jet_metric`, the production
`raw/√(rawᵀ M raw)` with a Jet-valued `M`); every projector of the targeted
atom carries the same log direction on its Gaussian exponent. The contracted
functions, the ACP block and the metric are generic in the exponents (a
geometry seed passes constants — `x·1` is exact, so nothing else moved bit
for bit). Gates (`gate_parameter_seeds_match_the_shifted_production_matrices`):
the value slot equals the production `S̃` / `H0` / `S_proj` rebuilt through
the NN shift route (2.2e-16 / 2.8e-17 / 2.2e-16), and the first derivative
agrees with the central difference of those production matrices over the
finite-difference adjoint's own raw step with Richardson ratio 3.997 (`S̃`,
`H0`) and 2.1e-7 relative against the extrapolated FD; S_proj (the ACP projector exponent of oxygen): Richardson ratio 3.997, 2.1e-7 relative against the extrapolated FD, max|∂S_proj/∂ln p| = 0.29.
Still typed refusals: the descriptor classes (`cn_covalent_radius`,
`eeqbc_chi`: they need `∂CN/∂p`, `∂q_EEQ/∂p` driver tables) and a parameter
direction mixed with geometry directions in one seed. The ACP projector
enumeration of the Jet builder now reads the shifted parameter view like the
production builder (it read the baseline before — invisible without an
installed model). The analytic NN adjoint of these two classes
(`∂E/∂x = Tr(P ∂H0/∂x)`, `Tr(P ∂H_acp/∂x)`) is the next step, on top of the
NN contributor's mechanism-A work.

**The excited-state Hessian follow-up — triplet and open-shell excited-state gradients
(`response::excited_state_gradient`).** Closed-shell triplet
TDA/RPA roots substitute three objects on the Furche–Ahlrichs Lagrangian the
singlet path uses — the triplet transition kernel (W-spin magnetization leg
+ same-spin exchange), its third-derivative matrix `g^T[D,D] = 2·vsh(D;q)`,
and a new spin-resolved kernel-geometry arm
(`kernel_geometry::spin_coupling_geometry_gradient`, exact polarization
identities, never a difference quotient) — while the Z-vector, `W` and
`F_R`/`S_R` stay the closed-shell CPHF ones. Open-shell UHF-TDA roots run
the same Lagrangian at per-spin occupation on the coupled UCPHF kernel with
`unrestricted_g_matrix` promoted to a production path. Gates: the
`(P/2, P/2)` UHF embedding of a closed-shell reference reproduces the
restricted singlet and triplet TDA energies (0.0 / 1.3e-15 Eh) and gradients
(1.0e-15 / 3.3e-16 Eh/bohr); water triplet TDA and RPA gradients vs a
Richardson-extrapolated FD of `ω` and of `E₀+ω` at 7.5e-10 Eh/bohr (ratio
3.999); the CH₃ doublet UHF-TDA gradient at 2.9e-9 Eh/bohr (ratio 4.155);
translation sum rules 2.2e-16 / 1.2e-16; the spin kernel geometry vs a
frozen-density FD at 6.2e-10 with its W leg vs an exact reference at
8.3e-12; switching the W table off moves the CH₃ gradient by 3.7e-3 Eh/bohr
(5.9 %). A Z-vector capped at one iteration returns `converged = false` with
its warning. Lesson recorded: an analytic excited-state gradient is exact
only at a stationary density — at the default SCF tolerances the CH₃
gradient carried a smooth 9.7e-6 Eh/bohr bias that the Richardson ratio
(4.00) could not reveal, so these gates run at the analytic-Hessian
tolerances. Remaining typed refusal: the open-shell RPA/Casida gradient.
The CLI (`--td-state` with `--triplets` or an open-shell input), Python and
ASE surfaces gain the sectors with no wiring change.

**Record correction**: the paragraph that stood here attributed
the removal of the `r == 0` guard of `mfx_offsite_gamma` (and of its `Scalar`
twin) and the kink audit's clean-file listing of `formula/fock/mod.rs` to
this change; both landed. An earlier change touched the kink
audit only to allow-list the second `norm2` guard, the one in
`normalize_with_jet_metric` (count 2, the same reason as its sibling).

### Five unimplemented items landed in one integration

**The proper piezoelectric tensor (`elastic::piezo`, theory §19).**
`piezoelectric_tensor` differentiates the reduced Berry phases on a fixed
BvK torus (the reduced k points do not move under strain) with the prefactor
`a_a/V` held at the unstrained cell — which is exactly the current-defined
(proper) response, derived in §19.3 rather than cited — and reports the
Berry-phase leg and the AES atomic-dipole leg separately (the AES leg is a
vector attached to an atom; its proper form is its Cartesian derivative minus
its own convective term). The improper tensor and the convective term
`δ_ij P_α − ½(δ_αi P_j + δ_αj P_i)` are reported beside it, so
"proper" is a measured distinction: the two routes to the proper tensor
agree to the `O(h²)` truncation of the prefactor derivative
(`route_deviation`), and the reduced ionic coordinates are asserted not to
move under a clamped-ion probe (`ionic_phase_drift`, theory 19.7). Relaxed
ion on request through `Z*·(−Φ⁺Λ)/V₀` with the same acoustic-projected
pseudo-inverse the relaxed-ion elastic constants use (a second private
inversion is where a silent difference would hide), refusing a geometry that
is not at internal equilibrium; the strain-charge tensor `d = e·C⁻¹` on
request. Every ingredient's `converged`/`warnings`/provenance is combined,
never assumed; the tensor carries `FiniteDifference` (the strain FD of the
phase), labelled. Gates (`tests/piezoelectric.rs`): rocksalt NaCl on a `[3,3,3]` torus (13 SCFs of 54 atoms): every column of the proper tensor, and each leg separately, below the 1e-6 e/bohr² gate floor with all 18 entries determined, reduced-coordinate drift ≤1e-12; the polar LiH chain (`[3,1,1]`, normal strains): `e_xx = 4.489e-4` e/bohr², the transverse convective term is `−P_x = −1.494e-3` exactly and the longitudinal one is identically zero (the (19.5) structure), improper − proper = convective on every determined entry, the two proper routes agree to the prefactor truncation (1.28e-9 at h = 1e-3, O(h²) between steps), reduced-coordinate drift 5.6e-17, undetermined rows named in the warnings; typed refusals for molecular input, an out-of-regime step, a zero replication and (relaxed ion) a geometry off internal equilibrium. Library only — the CLI/Python/ASE surfaces and the literature comparison (wurtzite ZnO `e33`) are the next items on this feature.

**The off-resonant dynamic polarizability `α(ω)`
(`response::dynamic_polarizability`).** Closed- and open-shell
molecules, solved in the contracted `(A+B)/(A−B)` pair, not as two
independent shifted solves: with `(A−B) = Δ` diagonal under the frozen
convention the equation is the symmetric `[(A+B) − ω²Δ⁻¹]Z = −V`, a
congruence of Casida's `Ω − ω²` and therefore positive definite exactly
below the lowest excitation `ω₁`, so the crate's PCG in the signed metric
solves it and no MINRES is needed; `ω ≥ ω₁` and the near-resonant window
(default 1e-2 Eh) are typed refusals naming the resonance, and the solver's
negative-curvature refusal is the backstop. `α(ω → 0)` is bit-identical to
the static CPSCF/UCPHF polarizability (0e0 on water and on CH₃), `α(ω)`
reproduces the complete RPA sum over states `2Σ_I ω_I|μ_I|²/(ω_I² − ω²)` to
1.1e-15 on LiH with every root converged, the Cauchy moment `S(−4)` comes
out of a Richardson difference in `ω²` with ratio 4.10 and 1.2e-7
agreement, tensor symmetry is asserted (≤1.3e-15), and the §2.2 report is
carried (`converged`, residual, iterations, warnings, provenance). Library
only; the CLI/Python/ASE surfaces are an open wiring item.

**The ALPB solvation chain is a Jet (design §1.3 (the generic solvation value paths), §11b).** `shape_descriptor`, `interaction_matrix` and `gb::build_state`
generic over `Scalar` under their own names; `pair_integrand`,
`descreening_integral`, `born_radii`, `surface_areas`, `p16_kernel` as
value-path twins — bit-identical at f64 (1000-point `to_bits` gates, strict
bit-parity 5/5) with 13 audited kinks (Born region edge C¹, engulf edge C²,
SASA shell edges C¹, `tolsesp` C⁰). the ALPB analytic row is retired: the `charge.alpb` F_R row
is analytic (`∂A/∂R` from a first-order Jet), 5e-10 Eh/bohr² against the FD
row; the frozen ALPB Hessian block is analytic (per-atom/pair second-order
Jets plus the adjoint `v·q_ab`), 4e-10 against the FD block, and the
solvated relaxed Hessian now matches the numerical one at 2.9e-6 (gas phase
3.2e-6). `hessian::frozen_total` dispatches ALPB → analytic straight from
the state's frozen-P charges (no second SCF), CPCM-X → the FD row with its
FD provenance. Orders 1–4 of the chain gate at ≤3e-12 with every Richardson
ratio in [3.58, 4.42]. The ALPB refusals of `--anharm` and analytic Raman
are lifted (solvated dα/dR 1.2e-9 vs FD-α; solvated cubic constants at the
model's own C¹ floor, documented); CPCM-X stays on the FD routes pending its
σ Jet (§11b the Jet-valued CPCM-X charges).

**`F^{(a)}_P[X]` and `F^{(ab)}_P[X]` for nuclear displacements
(`response::kernel_jet`).** The SCC Fock evaluated on a
`Jet<3,3,20>` over two seeded Cartesian directions plus the density
direction as a nilpotent variable: every table re-evaluated on the Jet matrix builder's
generic kernels with its value slot pinned to the production table, the
unified exchange expanded exactly over the Taylor coefficients of `S` with
the production `kfock_unified`. The value slot reproduces the production
kernel action to 1.1e-16; the first order agrees with `kernel_geometry`'s
bilinear form to ≤1.2e-15 relative (water, CH₃⁺, a charge-only subset);
the second order agrees with a Richardson difference of the first at
6.8e-12 (mixed) / 2.6e-11 (diagonal) relative, ratios [3.9997, 4.0002];
`(ab) = (ba)` to 6.9e-18 unsymmetrized; every degree ≤ 1 registry channel
asserted an exact zero; the `(R,F)` partner is a proven zero and is measured
as one. Lifted: `NuclearDisplacement::fock_density_partner`,
`AnalyticFirstOrderAdapter::fock_p([R])`, `JetFrozenAdapter::fock_p([R,R])`
/`([R,F])`; the `(R,F)` second-order pair is complete (`P^{(RF)}` vs a
Richardson field difference at 2.0e-8·‖P^{(R)}‖), the 2n+1 `fp` slots fill
from the Jet, and the Raman strict interchange (HF index on a field slot,
39 solves) agrees with production to 4.3e-16. Still refused, typed: periodic
cells (the periodic frozen-kernel Jet), open shell (the open-shell frozen-kernel engine), solvation, `q ≠ 0`, the `(1,2)` channel,
and the frozen Fock Hessian matrix `fock([R,R])` — so `(R,R,R)` cubic force
constants through 2n+1 still wait. Registry note: `charge.second_reference`
carries degree 2 but its kernel is identically zero (E is linear in q).

**The nuclear-attraction integral family (`formula::coulomb`).** Boys `F_m`, `m ≤ 12` (series + downward recursion below `x = 30`,
closed-form `F_0` + upward above); McMurchie–Davidson `E^{ij}_t`, `R_{tuv}`
(`L ≤ 11`); over the contracted production AOs: `⟨μ|1/r_N|ν⟩`, the nuclear
field, the field gradient, the traceless spin-dipole operator, PSO, the
ket-referenced/Hermitized DSO, and the three analytic centre derivatives —
every nuclear derivative a Hermite index shift. Gates: s–s closed form
2.0e-16; `E` vs `formula::overlap` 1.5e-15; MD vs a 3.5-million-point Becke
grid (`1/r_N` 4.4e-12, field 4.0e-11, spin dipole 5.8e-9, PSO 9.5e-10, DSO
2.2e-11); translation invariance 7.8e-16; the Laplace identity
`Σ_α⟨μ|∂²_α(1/r_N)|ν⟩ = −4πχ_μχ_ν` at 4.4e-15 (the sign pin of theory §13);
Hermiticity 4.4e-16 / PSO antisymmetry 1.1e-16 on the raw assemblies;
a synthetic `l = 4 × l = 3` fixture at the crate's upper `l`. Correction on
the way in: the field operator is `+∂/∂R_N` of the attraction integral.
**The hyperfine dipolar tensor is now computed**: `magnetic::hyperfine`
gains `dipolar_hyperfine_tensors` (traceless 3.0e-15, exactly symmetric,
rotationally covariant 2.3e-15, 1.5e-9 from quadrature) and
`hyperfine_couplings` returns `DipolarPart::Computed` for molecular input
(the CLI prints `A_dip`, Python returns `dipolar`); a periodic cell keeps a
typed deferral.

**Spin susceptibility gates at the public surface, and a kernel defect
found.** The local static spin susceptibility of design §9.1 had
already (`spin::collinear::local_spin_susceptibility`);
`tests/spin_susceptibility.rs` now gates it through the public API on water
and a CH₃ radical: sum rule 5.6e-16 / 7.2e-11, symmetry on the
unsymmetrized matrix 6.7e-16 / 8.6e-11, a finite-field UHF cross gate
through an independent public `LocalSpinFieldPotential` (1.2e-6 at
`h = 1e-4` against `1e-6·max|χ|`, Richardson 3.997), the `nat × nat`
contraction, and the `kT > 0` deferral. **Found and fixed**:
`integrals::cycle_build` built the shell spin coupling `W` only for
`spin_multiplicity != 1`, so every CLOSED-SHELL triplet response (the TD
triplet kernel and `χ_spin` on an RHF reference) ran on same-spin exchange
alone — measured 11 % of `χ_spin` on H₂O⁺. `W` is now built for every
reference; a restricted SCF never reads it (strict bit-parity 5/5 unchanged).

### Response caching and streaming(iv) increment 3: no `nat²·3N` object left

Two objects still scaled as `nat²·3N` after the streamed gradient — ~50 MB
each at 128 atoms, ~24 GB each at 1000 — and neither was ever read as a
table:

- `h0_distance_derivatives`, `3N` dense `nat×nat` matrices holding one unit
  vector per pair scattered four times, is now
  `formula::PairDistanceDerivatives`: the unit vectors (`O(nat²)`), an
  element lookup that reproduces the old table bit for bit for the Hessian's
  molecular `dH0/dR` reconstruction, and a single-pass distance gradient in
  place of the former one-AO-pair-walk-per-coordinate (`O(3N·nao²)` →
  `O(nao²)` time). The pass is bit-identical to the old one — the dropped
  terms are exact `±0.0` and an accumulator started at `+0.0` is never
  `−0.0` — and is gated `to_bits` against the verbatim old code kept as a
  test-only module. A periodic state builds no distance table at all.
- The AES per-component derivative blocks cloned the base set's packed
  `nat²` `pair_radii` table `3N` times. They are now their own type,
  `formula::AesMultipoleDerivative` (moments plus `∂S_mu`); every consumer
  reads moments only, and the Hessian's `K·∂y` evaluations rebuild a full
  set from the base geometry one block at a time (`with_geometry_of`).

Measured at minimal points only (: probes where a
claim needs them). NaCl streamed gradient 54 / 128 atoms: 175.2 / 873.6 MiB
peak RSS — unchanged within run-to-run variation from the streamed
measurement of the same day (159.3 / 853.2), because at 128 atoms the
~100 MB removed lived inside the heap slack the SCF stage frees. The removal
is a structural fact (the types no longer exist), which is what the
1000-atom target needs; it is not a number at this size. Strict bit-parity
5/5.

### The periodic gradient without its `3N·nao²` derivative tables (design §12 (response caching and streaming (iv)))

The 54-atom NaCl gradient peaked at 1410 MiB and the 255-atom one was refused
at an estimated 23.7 GiB. Measured with a new `DIAG_RSS` lap at every family
boundary of the SCC build, the whole of that growth was the final derivative
pass materializing one `nao×nao` matrix per Cartesian component per family:
`∂S_Γ`, `∂S̃_Γ`, `∂H0_Γ` at 152 MiB each, the H0 anisotropy, the ACP projector
rows, and — because they were stored AO-EXPANDED from shell- and atom-level
kernels — `γ_MFX` and the BOCORR kernel at 152 MiB each too. The SCF itself
was 93 MiB.

**The consumers never needed the matrices; they needed `Σ_ij A_ij·∂M_c[ij]`
for an adjoint `A` each leg already had.** `integrals::derivative_sink` is the
seam: every builder now writes through a `DerivativeSink`, and the two
destinations are a `MaterializeSink` (the former tables, produced by the same
`+=` sequence — bit-identical, and the Hessian, the response solver and every
cross gate keep reading them) and a `ContractSink` (an adjoint per family in
the family's own index space — AO, shell, or atom — contracted as blocks
arrive; `O(n²)` per adjoint instead of `O(3N·nao²)` per family). Every builder
keeps its old name as a materializing front and gains an `_into(sink)` form;
`γ_MFX` and BOCORR are contracted in shell and atom space and never expanded.

`calculator::streamed_periodic_gradient` (opt-in through
`GeneratedScfOptions::derivative_streaming`) runs the same SCC driver with the
band derivatives switched off, lets each `calculate` leg REGISTER the adjoint
it would have traced — fifteen of them: the Pulay `−W`, the Mulliken shell
response, the unified-exchange overlap / `γ_MFX` / BOCORR adjoints, the
dynamic-λ response, `P` for `H0_Γ` and for the anisotropy, the ACP projector
adjoint, `½ q qᵀ` and the reference-offsite mask for `γ₂`, `γ₃q²⊗q/3` for
`τ₃`, and every consumer of `dq/dR` (repulsion, D4, the external field, the
AES charge leg) folded into one `∂S` adjoint `−V_{atom(μ)} P_μν` so that
`dq/dR` is a quantity that never exists — and then runs the builders once with
the contracting sink. All eight families the periodic closed-shell gradient
reads are streamed; `∂S̃_Γ`, which that gradient never reads, is not built.

**What changes and what does not, stated exactly.** The contracted trace sums
the same products in pair order instead of row-major, so the streamed gradient
is not bit-identical to the materialized one; it is gated against it at the design notes
§12 neighbour lists's ≤1e-12 relative (measured **3.5e-15** on the strained water crystal,
with the energy asserted `to_bits`-equal and every expected leg asserted
present). The SCF, the energies, the strict bit-parity snapshot and the
default route are untouched: strict bit-parity 5/5, `pbc_forces_stress` 26/26.
Atom-major staging, which would have been bit-identical, was rejected on a
measured fact: the q-vSZP basis response makes every pair contribute to every
component, so an atom-major pass is `N×` the work.

**Measured** (NaCl Γ supercell, `examples/scaling_probe.rs --periodic
--streamed`, a new switch): gradient peak RSS 54 atoms **1410.6 → 159.3 MiB**,
128 atoms **853.2 MiB** where the materialized route was refused at ~17 GB;
memory exponent over 16→128 **2.62 → 1.59**, which is the SCF's own 1.56 — the
gradient no longer has a wall of its own. Time exponent 1.08 unchanged, CPU
+6 % at 54 atoms. The probe's budget guard knows the streamed route has
nothing `3N`-sized to estimate.

**The gate earned its keep once.** The first eight-family pass came back at
6.9e-5 relative — five digits, not round-off. The contraction was right; the
anisotropy builder had been handed the general erf-CN derivatives where the
SCC build hands it the q-vSZP basis CN derivatives. Found by reading the two
call sites side by side, fixed by passing the same slice, and recorded in
the development record because a summation-order route is exactly the kind that would have
been "close enough" without a `1e-12` bound.

**What is still `3N`-scaling, named**: the `nat²·3N` objects
(`h0_distance_derivatives`, which the periodic route never reads, and the
per-component `pair_radii` clones inside the AES multipole derivatives) —
~50 MB each at 128 atoms and ~24 GB each at 1000 atoms — are the next wall;
the molecular route, open shell, solvation and `kT>0` take the same sink in
the increments after. The streamed route is opt-in in this commit; flipping
the periodic closed-shell default is a policy decision recorded in design §12.


### The analytic elastic tensor was right and the reference was in the wrong frame

The clamped-ion gate stood at `max |C_analytic − C_FD| = 8.729e-4` Eh/bohr³
against a `1e-5` bound — 18 % of the tensor's own scale — and the whole of it
was the reference.

`elastic_constants` differences the raw stress. `periodic_stress` returns
`σ = W/V(ε)` with `W` the virial about the strained configuration, so at a cell
that carries stress, differencing `σ` is not `∂²E/∂ε²`. `elastic::third_order`
already records this as an error it had to fix once — it broke permutation
symmetry by `7.8e-3` on compressed NaCl — and uses the per-probe
`G(ε) = V(ε)·σ(ε)·(1+ε)⁻¹`, `T̃_α = (1/V₀)∂E/∂ε_α`. The SECOND-order route did
not. **The tell was that the miss was identical against both references**
(`8.649e-4` against the FD route and against the L-BFGS route): both take their
stress from `periodic_stress` and difference it raw, so one frame error lands
on both, and two independent-looking references agreeing on a wrong number is
not corroboration.

Two rival hypotheses were ruled out by measurement rather than by argument. The
reference's own inner FD is inert — sweeping the inner stress step over
`2e-3 / 1e-3 / 5e-4` left the residual BIT-IDENTICAL at `2.526655e-5`, because
the stress is analytic on this path. And the "real discontinuity in the
reference" reported by a stopped contributor does not exist on that component: a
24-point amplitude walk over `ε ∈ [1e-4, 2.4e-3]` gives a smooth `T̃₀(ε)` whose
slope drifts 3.3 %, which is ordinary anharmonicity.

**Measured after correcting the reference** (`frame_corrected_elastic_reference`
in `tests/internal_strain.rs`):

| fixture | frame-corrected | raw σ |
|---|---|---|
| distorted NaCl | **9.456e-8** | 8.729e-4 |
| ideal NaCl | **1.510e-7** | 8.649e-4 |

A prediction made along the way was wrong and is recorded because it was
load-bearing: the correction was expected to be `O(σ)` and therefore to vanish
on the unstressed cell. It does not — ideal NaCl misses by the same `8.6e-4`,
so the frame error is more general than "pre-stress only".

**No tolerance was loosened.** design §7's `1e-5` passes with a hundredfold
margin. The step is `2.5e-4` rather than the `1e-3` default, and the
justification is reference convergence rather than which value looked best:
halving it again moves the reference by `7.42e-8`. The default is tuned for the
main block, while the shear block (`|C₄₄| ≈ 1.4e-4`) is forty times smaller, so
the same absolute `O(h²)` contamination dominates there — which is also why the
residual sequence looked erratic (`2.5e-5 → 5.0e-5 → 9.5e-8`): the argmax hops
between entries of very different magnitude, and no threshold is crossed
anywhere.

Two of the three gates are recovered and un-ignored. The third
(`relaxed_ion_from_internal_strain_tracks_the_lbfgs_route`) stays `#[ignore]`d
with an actionable reason: its water cell has `Λ > 1e-3`, so the clamped
substitution the rocksalt sibling uses (`Λ ≡ 0` at an inversion centre) is not
available and it needs a RELAXED-ION frame-corrected reference. Its `Λ` leg
passes at `1e-4`; only the `C^rel` comparison is affected. The note says
explicitly not to widen the `2e-5` bound instead, because the raw reference
measures a different quantity at a stressed cell rather than the same quantity
less precisely.

**Two further defects fell out of the red gate, both of them things a red gate
was hiding.** The ideal-NaCl leg had never executed, because the distorted leg
failed first — and its `swapped_xy` helper swapped only the x/y columns,
flipping `det A` and handing `Lattice::new` a left-handed cell; it is now the
similarity `A' = P A Pᵀ`. And the AES guard inside `strain_response` used
`worst <= 1e-10 · value_scale` with the scale floored at `1e-12`, which is a
floor on the scale and not on the tolerance: at `rtol = 1e-10` that is a
threshold of `1e-22`, below f64 round-off, so the guard blocked its own
numeric comparison. Both guards now read `1e-15 + 1e-10 · scale`.

### The orbital output becomes platform-portable

`--molden`, `--orbitals-save` and `--response-save` print MO coefficients, and
an eigenvector of a non-degenerate eigenvalue is defined only up to a sign.
LAPACK's choice is an artefact of the arithmetic: measured on water, the same
coefficient is `+8.5295719819140503e-1` under Linux and `-8.5295719819140525e-1`
under MSVC, with the magnitudes agreeing to fifteen digits.

This was first treated as a golden-file problem and the goldens were
regenerated on Windows. That was wrong — it turned the Windows run green and
the Linux run red, and the Linux run judges strict bit-parity. A sign that
differs between platforms cannot be satisfied by a stored file on either.

`scf::fix_eigenvector_phase` is a deterministic gauge at the one choke point
where eigenvectors leave `GeneralizedEigenContext::eigen`: make the
coefficient of largest magnitude positive, ties broken by the lowest index so
an exact tie is still deterministic. That this cannot change any physics is
exact rather than approximate — `P = C f Cᴴ` gives `(−c_i)(−c_j) = c_i c_j`, so
`P` is unchanged bitwise and with it the Fock, every energy term and the SCF
iteration path. It was nonetheless measured before being believed: strict
bit-parity is 5/5 with the convention in, and the goldens regenerated on Linux
then pass unchanged on Windows — which is the cross-platform property that was
missing and that no single-platform run could have demonstrated.

What the convention does not fix is a degenerate eigenvalue, whose subspace is
fixed only up to a rotation; benzene's `e1g`/`e2u` pairs are where that shows.
The limit is written in the function's doc rather than implied away.

### The parity test that compared nine structural zeros

Two `python/tests` failures surfaced only after the Rust suite went green, and
that is the finding as much as the failures are: **`check.sh` runs pytest
After nextest and exits on the first red stage**, so the three-surface suite
had not run since the open-shell finite-`B` gradient landed. A red gate hiding
the gates downstream of it is the third instance of this shape in this change
alone — the strain response ideal-NaCl leg had never executed because the distorted leg
failed first, and the AES guard blocked its own numeric comparison.

**`test_every_wired_feature_is_claimed`** refused `bfield-gradient`: a feature
registered `Wired` on three surfaces with no surface-parity assertion and no
stated exemption. That is the registry design working — the coverage map is
the single source, so a new feature cannot arrive unclaimed.

**`test_magnetic_field_gradient_parity`** failed on the non-vacuity guard in
`assert_surface_parity` with "every component is at the cancellation floor",
and the cause is physics rather than wiring. The Peierls phase is
`θ_μν = (1/2c) B·(R_μ × R_ν)`, and for a planar molecule every `R_μ × R_ν`
lies along the plane normal — so an in-plane `B` gives `θ ≡ 0` and the phase
legs are structurally zero. The test used one field direction, `B ∥ z`, for
two molecules lying in different planes: the CH₃ radical is in `xy` (normal
`z`, fine) but the water fixture is in `yz` (normal `x`), so the restricted
half was comparing nine zeros on the legs that carry the entire difference
from a field-free gradient.

Each half now gets the normal of its own molecule, and **the zero case was
kept as a gate instead of being avoided**: with an in-plane field the phase
legs must collapse while `T^mag`, which is not a pair phase, must not. It is
asserted as a ratio rather than an exact zero, because the leg is a cancelling
product and not a skipped branch — `dθ/dR` is itself non-zero
(`∂(R_μ × R_ν)_z/∂x_μ = y_ν`), and what vanishes is the `sin θ` multiplying
it. Measured `1.734e-38` in plane, and the bound is `1e-20` of the same leg
with the field perpendicular.


### A gate that discarded its own evidence

`check.sh`'s nextest branch summarised failures through
`grep -A 4 | head -60`, and a four-failure run printed three — the fourth was
past line 60, and the raw log lived only in a shell variable that died with the
script. The same shape had already hidden two of five behind a `tail -60` in
the wrapper. The cost is not cosmetic: recovering one test name costs a
two-hour re-run of information the gate had already computed.

The branch now writes the raw log to `nextest_full.log` (a local working file, not distributed) before
summarising anything, and prints nextest's own `FAIL [` roster first — one line
per failure, so it cannot be truncated by a bound chosen for readability. The
commit wrapper prints that roster ahead of its own `tail`.

Separately, `tests/cli_golden.rs` gained an absolute floor. Its per-line
tolerance is relative to the largest magnitude on that line, which degenerates
when that magnitude is itself at machine precision: `--beta`'s
`worst CPHF residual = 4.295e-16` was being pinned to eight significant figures
with a floor of `4.3e-26`, so a correct solver change turned the gate red. Below
`ABS_FLOOR = 1e-12` the testable claim is "it stayed small", which is what the
floor enforces on both sides; above it nothing changes, so a residual that moves
from `1e-16` to `1e-9` still fails.

That floor collided head-on with one of the comparator's own self-tests, and
the collision is worth recording because the lazy resolution was available and
wrong. `a_small_number_on_a_small_line_is_still_compared` asserted that
`1e-17` versus `2e-17` must fail, and its doc said a small number on an
all-small line "is the quantity itself". That reading is false for the lines
this crate actually prints at that magnitude — a converged CPHF residual is
where the iteration stopped, not a quantity — so the floor is right and the
test's premise was stale. But the test was also protecting something real (the
per-line relative rule, the contrast with a cancellation zero beside physical
entries), so its magnitudes were moved above the floor rather than the test
being deleted, and two tests were added to pin the floor's own semantics: that
a pair under it is tolerated, and that it takes both sides to be under it. The
last one is the non-vacuity leg — without it the floor would be
indistinguishable from "stop checking residual lines".


### The OPEN-SHELL finite-`B` geometry gradient, and the term that cancels itself (design §8.2 (the imaginary response and magnetizability))

`dE(B)/dR` existed for a restricted reference. That gutted the track: the
finite-field physics this work is for — Zeeman versus orbital-current
competition, perpendicular paramagnetic bonding, the cigar deformation of an
atom in a strong field — is geometry response, and much of it is open shell.
`E(B)` for a radical was available with `breakdown.spin_zeeman` on it; there
were no forces, so exactly the systems a field reshapes could not be relaxed or
have their forces checked.

**What landed.** `magnetic::magnetic_field_unrestricted_gradient`, and the
seeds it rides on (`magnetic_unrestricted_geometry_seeds`,
`MagneticSpinSeeds`). Four things change from the restricted assembly, and
nothing else does — the London pair phase, the `P_eff` theorem on the total
density, the phased ACP and `T^mag` are the same objects:

* the pair-local phase leg becomes `Σ_σ F^σ_pl ∘ P′^σ_eff`, a real-slot Fock
  `∂E/∂P_eff^σ` per channel. Pooling the densities first cancels exactly the
  spin-dependent part, because `V^α_spin = −V^β_spin` and `h^α_Z = −h^β_Z`;
* the unified exchange enters as `2(A^α + A^β)` in every adjoint slot — the
  same combination `calculator::assembly`'s real UHF path forms, so the
  finite-`B` correction stays a difference of two evaluations of one
  functional;
* the spin-polarization term is production's own, at a magnetization and a
  `dm/dR` rebuilt from the effective channel densities. The stored ones belong
  to the zero-field densities, and `calculate` prefers a stored table, so
  inheriting them would have put a field-free `dm/dR` into a finite-`B`
  gradient;
* the SPIN-ZEEMAN block, which is the one that hides.

**The spin-Zeeman block is a multiple of the phased metric, and that makes it a
trap.** `h^σ = ±shift·S(B)` with `shift = −(g_e μ_B/2)|B|`. Because the
orbitals are normalized against `S(B)`, `Re tr(P^σ S(B)) = N_σ` exactly, so
`E_Z = shift·(N_α − N_β)` is a constant in the geometry and contributes nothing
to the gradient — an implementation that dropped it entirely would be right.
What it cannot do is drop half. The shift enters every orbital energy of its
channel rigidly, so `W = W_0 + shift(P^α − P^β)` exactly, and the Pulay leg
`−Re tr(W dS(B)/dR)` carries it whether or not anyone asked. An assembly that
takes `W` from the solver — as any variational gradient must — and omits the
explicit `∂S/∂R` and `∂θ/∂R` legs is wrong by the full size of that Pulay half,
**while still reducing to production at `B = 0`, still satisfying
`Σ_κ dE/dR_κ = 0`, and still passing N1 translational covariance**. On the
distorted CH3 radical that error is 9.6333e-5 Eh/bohr against a 1.1904e-2
gradient — 0.8 %, which reads as a converged force to any optimizer. All three
legs are therefore built explicitly, reported on `MagneticGradient`
(`zeeman_integral_leg`, `zeeman_phase_leg`, `zeeman_pulay_leg`) and gated.

**Gates, all on the distorted planar CH3 radical (doublet, off every symmetry
element) at `B = (0.6, −0.4, 1.0)` a.u. = 2114.71 T unless stated.**

| gate | measured | bound |
|---|---|---|
| `dE/dR` vs a Richardson-arbitrated FD of the energy the same code reports | 4.0809e-9 Eh/bohr on a 1.1904e-2 gradient; coarse ratios [3.9586, 4.0527], fine [3.9897, 4.0132], 12/12 components arbitrated | ratios in [3.5, 4.5] or rejected (design §15(b)); 1e-8 |
| non-vacuity vs the zero-field gradient | 1.4238e-5 Eh/bohr, 3489× the agreement | > 100× |
| **spin-Zeeman explicit leg, non-vacuity** | 9.6333e-5 Eh/bohr, 23606× the agreement | > 100× |
| the three spin-Zeeman legs cancel | 1.3553e-20 Eh/bohr | 1e-12 × the leg |
| **the `±shift·S` rows really are in the two channel Focks**, isolated at the seeds (see below) | rows 1.1276e-17 against a `shift·S` of 4.5036e-3; the phase leg they produce is the reported one to 8.7309e-22 of 3.7402e-9 | 1e-13 / 1e-9 relative |
| `phase_leg` is net spin-Zeeman-free (both phase halves cancel inside it) | 3.3611e-16 Eh/bohr against one half of 3.7402e-9 | 1e-3 × the half |
| `G(spin-Zeeman on) = G(off)` — two solves, two assemblies | 2.3061e-13 Eh/bohr while `E` moves by the full −4.503607e-3 Eh | 1e-8 |
| CLOSED-SHELL limit vs the restricted assembly (water) | 4.2352e-22 Eh/bohr, 8 of 9 components BIT-IDENTICAL, energy bit-identical | 1e-15 relative |
| N1 rigid-translation covariance | 2.3389e-13 Eh/bohr | 1e-8 |
| translational sum rule (and the spin-Zeeman leg's own) | 5.6091e-14 (1.3553e-20) | 1e-9 (1e-12) |
| every finite-`B`-only leg clears the FD resolution | exchange 1.1980e-6, ACP 5.5445e-6, pair-phase 2.1992e-6, ACP phase 1.5509e-6, `T^mag` 1.3747e-5, Zeeman 9.6333e-5 | > 1e-8 each |
| `B = 0` is production's UHF gradient, entry by entry | Bitwise, and every finite-`B` leg exactly `+0.0`, at a shell magnetization of 1.2602 and a production gradient of 1.1897e-2 — so the spin-resolved legs are live and not reducing for the wrong reason | `to_bits()`, magnetization > 1e-2 |
| the spin-polarization seam: the SCF's own value, the gradient assembly's, and the reported breakdown's | −2.958238694149e-2 Eh, all three | 1e-12 / 1e-10 |

**A gate that caught its own author.** The first version of the on/off test
asserted that switching the coupling off would move `phase_leg` by the reported
`zeeman_phase_leg`. It moves it by nothing (3.3611e-16), and the reason is the
same cancellation one level down: `phase_leg` carries both phase halves — the
`±shift·S` rows of `F^σ_pl` and the Zeeman part of `W` through
`pulay_phase_adjoint` — so it is net Zeeman-free and cannot show either. Each
half is 3.7402e-9 Eh/bohr, **under both the finite-difference agreement
(4.0809e-9) and the on/off bound (1e-8)**, so an assembly carrying only one of
them would have passed every other gate in the file. The gate that catches it
had to move to the seeds, where the halves are still separate: one converged
state, one pair of channel densities, the seeds built twice, and the difference
in `⟨phase_adjoint, ∂θ/∂R⟩` compared against the reported vector — no SCF noise
in it at all. Reported rather than hidden: the phase half is not
resolved by the finite-difference gate, and the structural gate is what
constrains it.

The closed-shell limit is nearly BIT-identical and the reason is stated rather
than assumed: the three places the two paths differ (the exchange entered twice
at half the density, the phase leg summed twice, production's own `spin_unified`
branch) are rescalings by a power of two, and IEEE-754 scaling by a power of two
is exact and distributes over `+` and `×` — the same argument design §2.2 makes
for the signed-occupation metric weights. The gate is still a stated rounding
bound, because bit-identity is not what was measured on all nine components and
asserting it would make the gate a hostage to any future accumulation-order
change.

The restricted gates are untouched and re-measured unchanged (FD 2.6008e-9 with
ratios [3.9775, 4.1644], N1 2.4290e-11, `B = 0` bitwise, every leg exactly
`+0.0` at zero field).

**A fixture bug the gates caught, worth recording.** `displaced()` built the
finite-difference geometries with `Molecule::new`, which defaults the
multiplicity to 1 — so a displaced doublet converged a restricted state and the
open-shell FD ladder would have differenced closed-shell energies. The
`unrestricted_scf.is_some()` assertion in the fixture helper caught it on the
first run. Fixed by carrying the multiplicity; water is multiplicity 1, so the
restricted gates are unmoved.

**Refusals.** `calculator::assembly`'s
`NotImplemented` refusal for the open-shell gradient is deleted (with its
`error::SOURCES` row, since that file now constructs none — the same rule the
 lesson records: a row must name a file that constructs a refusal).
`magnetic_geometry_seeds` still refuses an unrestricted state, but as an
`InvalidInput` naming `magnetic_unrestricted_geometry_seeds` — a routing
statement whose alternative works, which design §15(h2) says is not a
`NotImplemented`. `LondonPhaseModel::FullOperator` (the imaginary response and magnetizability) and PBC (the periodic magnetism stages) are
unchanged.

**`EnergyBreakdown::spin_zeeman`** is a new slot. `T^mag` already rides in
`external_field` (and the calculator refuses a simultaneous electric field
rather than summing two physical terms into one number); giving the spin
coupling the same treatment would have been the second instance of exactly that
hybrid, so it gets its own field, its own `components()` row and its own place
in `total()`. Exactly `0.0` on every other route — a restricted reference has
`N_α = N_β`, so it is a structural zero.

**Three surfaces (design §11c).** New registry row `bfield-gradient`:
`magnetic::magnetic_field_gradient` / `gxtb_rs.magnetic_field_gradient` /
`GxTB.get_magnetic_field_gradient()`, with the `.pyi` stub, the
`gxtb_native` wrapper **in `__all__`** (a wrapper missing from it is shadowed by
the raw PyO3 function — the defect five wrappers shipped with), the README
three-column row, and a surface-parity test that runs both references and
compares the per-leg vectors, not just the total. The ASE getter refuses a
configured solvent loudly, like `get_magnetic_field_state`: the finite-`B`
entry point takes no solvation, and splatting the generic SCF conditions is how
that getter shipped raising `TypeError` on every call.

**A reporting defect the new slot created, and the structural gate for it.**
`cli.rs`'s per-term energy report is a HAND-WRITTEN list of `println!` lines
(the formats differ per term and the printed text is an API, so it is not a
loop over `components()`), which makes it the one surface where a new component
can be summed into `total()` and never printed. It was: the CH3 radical at
`|B| = 1.23` a.u. printed terms adding to `4.503606801e-3 Eh` less than its own
`total` line — a per-term list nobody can check. Fixed, and gated by
`the_cli_energy_report_prints_every_breakdown_component`, a source-text scan of
`cli.rs` against `EnergyBreakdown::components()` (the `features.rs` idiom). The
line is conditional on a non-zero value, so every other run's output is
byte-identical.

**A smeared finite-`B` run is now refused.** The magnetic branch of
`calculate_with_generated_state` was taking the Mermin entropy from
`generated.scf` — the ZERO-FIELD spectrum — while reporting `E(B)`. At `kT > 0`
the variational quantity is `A = E − T·S_el`, so that would have been a free
energy the gradient beside it is not the derivative of; at the default `kT = 0`
the term is exactly `0.0`, which is why it had no effect so far. `InvalidInput`,
naming both alternatives (run at `kT = 0`, or read `E(B)` off
`GeneratedScfState::magnetic_field` without claiming a gradient).

**Two stale statements corrected.** `--bfield`'s help text and the CLI's own
comment both still said the geometry gradient is refused at finite `B` and that
the printed gradient is the field-free one. Neither had been true since the
restricted gradient landed: `calculate_with_generated_state` routes a magnetic
request to the finite-`B` assembly, so the CLI has been printing `E(B)` and
`dE(B)/dR` all along. `tests/cli_matrix.rs`'s open-shell `EXPECTED` refusal
entry is removed the way its closed-shell sibling was — replaced by a comment
recording what it used to say and why it is stale.

### design §17 STAB: the response solver's standing assumption becomes a measured number

Every SCF result in this crate rests on the assumption that the converged
reference is a minimum, and nothing measured it. `IndefiniteStrategy::Refuse`
fired when a CG direction happened to notice otherwise, and the finding then
had to be diagnosed by hand — cubic SrTiO₃ on a `[1,1,1]` torus cost 2877 s to
learn that its closed-shell reference is a saddle. `response::stability` turns
that into one number with its channel, in 116 s on the same fixture.

**It is not new theory.** The electronic Hessian is `D + K̃` in the signed
occupation metric of design §2.2 — the operator the response solver already
applies — so the internal channels are diagonalized through
`solver::operator_apply` on the very `ResponseSystem` the CG runs on, not
through a second implementation of it. What is new is the eigensolve (the block
Davidson that already existed for TD) and the channels.

**The channels are distinguished, because they are different objects.**
Internal real (singlet `A+B`, production Γ kernel), external spin (triplet, the
coupled UCPHF kernel at `P/2, P/2` with `±ΔP`), external complex (`A−B`, the
projected trace-pairing exchange — the only kernel that survives on an
antisymmetric density), and unrestricted internal (per-spin blocks). UHF → GHF
is a typed `NotImplemented` naming noncollinear g-xTB, never a silent "stable by
omission". Reporting one number without saying which channel it came from would
be the same class of error as shipping a charge hardness under a spin label.

**The normalization is fixed by the energy, not chosen.** Rotating the
converged orbitals along an amplitude and expanding the SCF energy functional
gives `E(θ) + E(−θ) − 2E(0) = 2·f_max·λ·θ²`, and that identity is the gate:
for water and H₂ at 1.4 and 5.0 bohr, in both channels, the Davidson eigenvalue
is the second derivative of the production energy assembly under the rotation
its own eigenvector names (Richardson residual `2.4e-9 … 1.0e-12 Eh`, raw
residuals converging at ratio 4 so the remainder is truncation and not
disagreement). The energy route is validated first — the unrestricted assembly
at `(P/2, P/2)` reproduces the restricted SCF's electronic energy to
`<1e-10 Eh` — so the gate is not measuring a different functional. This pins
the sign (so "following the instability lowers the energy" is asserted rather
than asserted-about), the channel and the magnitude at once.

**Measured.** The g-xTB RHF H₂ **Coulson–Fischer point is bracketed by
`r ∈ [2.20, 2.60] bohr`** — the triplet eigenvalue runs `+4.951e-1 Eh` at
1.0 bohr to `−2.634e-1 Eh` at 6.0, one crossing, both ends resolvable by
`>1e4 ×` the verdict resolution, while the singlet stays positive throughout.
Water, methane, ethylene and benzene are stable in all three channels by
`>1e3 ×` the resolution and emit no warnings — benzene's lowest root coming out
as the expected degenerate `e1g → e2u` cluster combination
(`|amplitude| ≈ 1/√2`), which is what the Davidson block has to resolve instead
of picking one member of the pair. **SrTiO₃ `[1,1,1]`: `λ_min = −7.624e-2 Eh`,
Unstable**, and the CPHF refusal on the same reference reports a Rayleigh
quotient of `−1.138e-2 Eh` — the gate asserts the only relation the two routes
may have, `λ_min ≤ quotient < 0`, by parsing the number out of the refusal.

**A finding worth more than a feature.** `IndefiniteStrategy::Refuse` on a
restricted reference can only ever see the internal channel. A spin instability
is invisible to it — stretched H₂ has `λ_triplet = −2.35e-1 Eh` and its CPHF
polarizability solves perfectly happily at that saddle. The refusal message now
says so, alongside the refusing direction's Rayleigh quotient (an upper bound
on `λ_min`) and its dominant band pair.

**Two defects found in my own first cut, both by gates written to fail.**
(i) A Davidson Ritz value is only an upper bound, so "root 0 converged" is not
"root 0 is the minimum": with `n_roots = 1` the water triplet channel converged
`+6.487e-1 Eh` while the true lowest is `+6.417e-1 Eh` — a miss in exactly the
direction that turns an unstable reference into a clean `Stable`. Fixed by a
random-augmented guess block, a four-root floor, and `descend_rayleigh_quotient`
(locally optimal preconditioned descent) as an independent check whose Rayleigh
quotient is a variational upper bound; when it lands below the Davidson's root
the report carries the lower value with `converged = false` and says why. The
standing gate is that the reported lowest does not depend on `n_roots`.
(ii) The first FD bound could not separate truncation from disagreement;
replaced by Richardson with the `O(θ²)` rate asserted.

**Three-state verdict.** `Stable` / `Unstable` / `Indefinite`, at a resolution
that is refused when set below the Davidson tolerance — a verdict taken inside
the solver's own error bar is not a measurement. `Indefinite` is not
decorative: linear OH (`²Π`) has an exact zero mode in the open-shell internal
channel (the `β π_x ↔ π_y` rotation of the degenerate singly occupied `π`,
`λ = 0.0` measured), which a two-state verdict would have to call either stable
or unstable, and both are wrong.

An RKS → UKS instability raises `WARNING [stability]` saying three things — that
the restricted solution is a saddle with respect to spin polarization, the
eigenvalue, and the action (re-run unrestricted) — and states that every
quantity built on the reference is a derivative at a saddle. A Davidson that did
not converge reports `converged = false`, its warning and
`Provenance::Unconverged`, derived so that `converged = false` with
`Provenance::Analytic` stays unrepresentable.

The external-complex (`A − B`) channel is implemented on
`ExchangeAntisym::TracePairing` as §17.2 asks, and it is not vacuous — the
antisymmetric-exchange shift away from the bare `min Δε` is `−1.305e-1 Eh` on
water (17 % of the gap) and `−3.895e-2 Eh` on stretched H₂ (40 %). But its
kernel's global sign is an off-manifold modelling choice that design §8.2 gate
(iii) has not verified (the imaginary response and magnetizability), and the complex rotation is by a complex
generator, so the energy-level falsifier that pins the other channels cannot
reach it. A non-`Stable` verdict in that channel therefore carries a warning
saying so; the `Stable` verdicts measured do not turn on the sign.

**Not yet wired** (files owned by other tracks): `--stability` on the CLI,
`gxtb_rs.stability(...)`, ASE `get_stability()`, the registry row, and the
"run the internal channel first" hook in the phonon / elastic / DFPT refusals.

### design §11 (analytic NN parameter adjoints): the analytic parameter adjoint retires 8 of the 14 FD-over-Δp classes

`∂E/∂Δp` was a central difference of the fully re-converged SCF for every
class — `2 × n_slots` SCF solves each. `nn::adjoint_analytic` now produces it in
Closed form, from one converged SCF, for eight classes, and
`nn::energy_gradient_hybrid` takes the analytic column wherever it exists and
leaves the difference in place for the rest.

**How, and why it cannot drift.** The parameter derivative is the geometry
gradient's chain rule with `∂/∂R` replaced by `∂/∂p`, so it rides the same
production adjoint buffers rather than a second derivation of the model:
`EhtEnergyGradientResult::shell_level_adjoint` for the two H0 level classes,
`RepulsionEnergyGradient::{denergy_dalpha, denergy_dzeff}` for the two repulsion
classes, `aes_atomic_multipole_dipole_scale_adjoint` for the AES dipole scale.
Where the energy is exactly linear in the parameter vector — the third-order
`γ3` legs, the spin coupling — the derivative is the production energy
functional evaluated at `∂(parameter vector)/∂p`, which is exact for a linear
form and duplicates nothing; the linearity itself is certified by Euler's
identity in a test, so a future non-linear leg fails by name instead of being
silently mis-differentiated. Each class's remaining factor
(`∂level/∂ε = 1`, `∂level/∂k = −CN`, `∂α/∂α⁰ = α/α⁰`, `∂Z/∂Z⁰ = Z/Z⁰`,
`∂S_μ/∂s = √(CN+ε)−δ`, `γ3 = p·k`) is an exact algebraic property of the
production definition.

**Measured** (water, and a methyl-radical doublet for `spin_scale`, which is
exactly inert on a closed shell): every class agrees with the step-halving
Arbitrated central difference (`h`, `h/2`, `h/4`; ratio required in
`[3.5, 4.5]`, design §15(b)) at **≤1.02e-7 relative**, with measured ratios
3.83–4.15 and every class resolvably non-zero on its fixture. The residual is
the reference's, not the analytic route's: `increment`, whose adjoint is exactly
`dp/dx` by construction, shows the same 1.4e-8…6.0e-8 relative spread as every
other class. Two slots whose signal is at the difference's IEEE round-off floor
(`aes_dipole_scale` on CH₃ at 1.9e-10 Eh/raw, `hubbard_derivs` slot 2) are
carried by a derived absolute floor `1.5·8·|E|·ε/h` rather than the relative
bound, and their absolute residuals are 2.9e-16 and 1.3e-15 against a floor of
1.06e-14.

**`param_fit::finite_difference_gradient` now serves as the analytic NN parameter adjoints cross gate**
(design §15(a): an FD route is kept and reused, never deleted).
`tests/nn_parameter_adjoint.rs` relates the two through the exact loss chain
rule and finds **1.1e-14 … 6.5e-8** relative agreement on five per-element
arrays — two routes that share no code below the SCF, one per-atom and
analytic, one per-element and finite. **`param_fit` itself is unchanged and
still finite-difference in production** — it differentiates a dataset loss with
respect to arbitrary TSV entries, most of which no NN class covers; retiring
that is a separate ledger entry.

**`Δp = 0` stays bit-identical**, now also through this module's entry point
(which installs `Some(Arc<zeros>)` — a different `ShiftView` path from `None`):
total energy and all `3N` gradient components compare equal by `to_bits`, and
the analytic adjoint is still resolvably non-zero there, which is where every
training run starts.

**Not retired, and refused by name rather than answered with a zero**:
`qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi` (mechanism B — need
`−Tr(W ∂S/∂p)` plus the EEQ / q-vSZP chains) and `acp_projector_exponent`
(mechanism C — needs `∂H_op/∂p`); plus `hubbard`, `shell_hubbard` and
`fock_cscale`, whose Fock-level chains run through charge/exchange kernels whose
parameter adjoints are not published on the converged state. All seven stay on
`nn::adjoint`'s exact full-SCF difference, and `analytic_class` returns a typed
`NotImplemented{stage: "design §11 (analytic NN parameter adjoints) …"}` for them.

Three surfaces: **Rust only** for now (`gxtb_rs::nn::{analytic_energy_gradient,
analytic_energy_gradient_from_state, energy_gradient_hybrid, analytic_class,
ANALYTIC_CLASSES}`); Python and ASE wiring is not part of this change.

### Registry, stage codes and unit constants: five ways the tree could disagree with itself

Follow-up fixes from the audit and plan-compliance pair, applied in the main
session where a contributor's file set blocked it.

**A registry row could name a function that does not exist**.
`rust_entry_references_match_the_registry` proved `referenced ⊆ declared` — every
path written in the compile-checked list is a registry entry — but never the
reverse, so nothing forced a row into that list. **Twenty rows were never
compile-checked, including all four wired that day.** The reverse inclusion is
now asserted; the two rows naming a struct field (`CalculationResult::dipole`,
`GeneratedScfOptions::electric_field`), which has no path to take, are resolved
by a closure and listed in `FIELD_ENTRIES`, and an exemption that stops matching
a real row fails rather than lingering.

**Three stage codes named nothing.** design §15(h2) requires a refusal's stage to
be a real roadmap code, and `error.rs`'s audit checks only that the literal is
well formed. the imaginary response and magnetizability, NMR integral families and nuclear-moment perturbations and J coupling appeared **zero** times in the design notes while naming
about fourteen production refusals; §14 carried only the ranges "§8 molecular GIAO conventions through converse NMR" and
"§9.1–9.2 collinear spin response through hyperfine dipolar terms", which defines no individual code. §8 and §9 now carry stage
tables, and open-shell metallic DFPT — the stage three refusals name, whose molecular half
landed the same day — is defined in §3.

**Two surfaces disagreed with the crate about a unit.** `cli.rs` and
`python.rs` each carried a rounded literal `1715.3` where
`magnetic::TESLA_PER_ATOMIC_UNIT = 2.350517570e5 / c` gives 1715.26, so the
CLI's Tesla line and Python's `field_tesla` were **2.6e-5 off** from the
constant the crate derives. Both now use the derived value. (The prose "1 a.u.
= 1715.3 T" is correct to one decimal and stays.)

**The Hessian's measured antisymmetry now reaches all three surfaces.** Both
engines measure `max |H_ab − H_ba|` before `symmetrize()` destroys it; it
stopped at the Rust API. `VibrationalAnalysis::hessian_antisymmetry` carries it
through as an `Option` — `None` when the analysis was built from a bare matrix
and there was nothing to measure, because **`None` is unknown, not zero**, and
an unmeasured value must not read as a clean one.

**`check.sh`'s build gate was red on something no edit can fix.** A fresh
Windows release build emits `warning: output filename collision at
target/release/gxtb_rs.pdb`: rustc names the PDB after the crate name, so the
bin `gxtb-rs` normalises onto the lib `gxtb_rs`. Neither name can move —
`gxtb-rs` is the published CLI and `[project.scripts]`, `gxtb_rs` is the Python
import name. The counter now excludes that warning **by its exact text**, still
prints it, and pins the count at two, so a third colliding target still fails.
Verified against the real build log (2 collisions, 0 other warnings) and against
a synthetic `warning: unused variable`, which still counts.

**A lesson, from an error in this round's own work.** `magnetic/gradient.rs`
was added to `error::SOURCES` on the strength of `grep -c "NotImplemented"`
returning 2 — but both hits were doc comments, and the file constructs none, so
the stage audit went red. **Counting a type's name is not counting its
construction**; the scan the audit wants is for `stage: "` literals. Row removed.

### The metallic Hessian's symmetry, and two refusals that described physics the crate now has (compliance A)

Three findings, one theme: **evidence that was produced and then thrown away,
and refusal text that outlived the thing it refused.**

**The metallic Hessian symmetrised with no gate on the defect it
measured.** `hessian::relaxed_total` measured `max |H_ab − H_ba|` on the raw
`d²A/dR²` and then called `Matrix::symmetrize()`. Symmetrizing is right here —
`½(H + Hᵀ)` is the better estimator of a quantity known to be symmetric — but
the measured number stopped at the crate-internal `RelaxedDensityHessian` and
was asserted nowhere, so the one quantity that could reveal a defect in this
assembly was computed and destroyed in the same breath. The crate's only
`antisymmetry` assert was `tests/edge_cases.rs`'s CO₂ gate at **integer**
filling, and that evidence does not carry over: the metallic branch is a
Different assembly, writing theory (17.16) directly (`Tr(F^{(a)}_frozen P^b) −
Tr(S^{(a)} W^b)` with the full first derivatives, `δf` legs included) where the
integer branch writes the Scheme-A reorganisation. `H_ab = H_ba` is an identity
of neither one's arithmetic — it holds because both are the second derivative
of one variational functional — so it fails the moment a leg of (17.16) is
wired asymmetrically, which is precisely what `symmetrize()` then hides.

`HessianReport` now carries `antisymmetry: f64`, the pre-symmetrization defect,
filled by both engines from their own raw matrix (the analytic assembly's, and
the numerical engine's `O(h²)` truncation over `6N` independent displaced
gradients — measured before its `symmetrize()` too). Gated on **smeared**
fixtures in two places: `hessian::tests::
a_smeared_analytic_hessian_runs_closed_and_open_shell` and
`tests/electronic_temperature.rs::
the_smeared_hessian_reports_the_antisymmetry_its_symmetrization_removes`, which
drives the public `analytic_hessian_report`. Both spin channels, because
`MolecularSmearedState` (one `μ`) and `UnrestrictedSmearedState` (one per spin)
are two more different assemblies — the open-shell column contracts four
per-spin AO responses against two `F_R^σ` and one `S^{(a)}`.

**Measured**: water at 20 000 K, 8.004e-11 Eh/bohr² against `|H|_max` 3.111e-1
= **2.573e-10 relative**; the Li₃ doublet at 3000 K (`hessian::metallic`'s own
Open-shell metallic DFPT fixture), 1.082e-15 against 3.063e-3 = **3.531e-13 relative**. Water's
value is not round-off (that is ~1e-16) but `ResponseSolverConfig::tolerance =
1e-10`, the CG's own relative residual, propagating into the assembly at its own
order — so the bound is `1e-8 × |H|_max`: 39× above that floor and four decades
below the smallest structural defect it must catch (dropping the `δf` leg moves
the Hessian by >1e-4 Eh/bohr², >3e-4 relative on water and >4e-2 on Li₃). Two
non-vacuity legs, because `|H_ab − H_ba| ≤ tol` is satisfied by the zero matrix:
`|H|_max` above a per-fixture floor (the Li chain is soft, so its floor is taken
from it rather than carried over from water), and the FD engine's own
pre-symmetrization asymmetry (5.221e-6 and 1.947e-7 Eh/bohr²) must sit
resolvably above the analytic one — if the analytic number were a restatement of
`symmetrize()` rather than a measurement taken before it, both would read zero.

A hot **OH radical** was the first open-shell fixture and was rejected on
measurement: on a diatomic the numerical engine's Hessian also came out
symmetric to 5.0e-14, leaving the contrast leg nothing to stand on. A fixture
whose symmetry makes the defect vanish cannot test for the defect (development record §5,
the inversion-symmetry trap; the in-crate gate keeps OH because it is asserting
other things there too, and its `1.38e-14` relative passes the same bound).
Standing rule, sharpened: *assert, do not symmetrize; and where symmetrizing is
right, symmetrize but report what was removed.*

**Compliance A — two refusals still gave the opposite of the shipped physics as
their reason.** `hessian::metallic::UnrestrictedSmearedState` landed with **two separately conserved particle numbers, two constraints and
two multipliers `δμ_α ≠ δμ_β`** (its gate asserts `|μ_α − μ_β| > 1e-6`), and a
shared `δμ` is rejected there because it would let spin flow between the
channels at first order. Two sites still said "one chemical potential per spin
under a single joint particle-number constraint", and they are different
blockers, so each got its own reason rather than a shared correction:

* `response::solver::occupation_response` — the blocker is the shape of its own
  answer, not the physics. `OccupationResponse` holds one scalar `delta_mu` and
  (17.7) is solved there as one constraint summed over the spin channels, so the
  entry could only ever return a shared reservoir. The consumer waiting on it is
  the periodic open-shell metal, and whether its two channels are separately
  conserved is a property of a k-stacked unrestricted SCF that does not exist
  yet — `hessian::metallic` records that a periodic pair may legitimately share
  one reservoir, the opposite of the molecular answer — so the two-multiplier
  form is derived against that state rather than transplanted;
* `dfpt::solve_q` (a comment) — the periodic open-shell metal never reaches the
  occupation response at all: `QResponseSolver::new` refuses an open-shell k
  stack twenty lines earlier at Periodic open-shell response, for want of per-spin `KPair` blocks and a
  coupled per-spin q-phased kernel. The comment now says that, and says the
  molecular half of open-shell metallic DFPT has landed.

**L7 — a configuration statement typed as a roadmap gap.**
`spin::noncollinear::run_noncollinear_scf` refused `diis_size > 1` as
`NotImplemented` while its own message ended "Run with
`diis_size = 1`" — the tell. Under design §15(h2) `NotImplemented` is reserved for
an unimplemented thing a roadmap stage owns; this is a statement about the
Settings with a working alternative in the same sentence, and "not implemented"
was false twice over (the crate implements both mixers, per spin; what is
declined is running them in the `2n` spinor basis) while noncollinear g-xTB claimed an
ownership design §9.3's molecular noncollinear SCF does not have — its deliverable is the molecular
non-collinear SCF and gates (i)–(v), not a mixer window. Both it and the
`level_shift` refusal beside it — **judged the same shape and given the same
type** — are now `InvalidInput`, each naming the setting that works. The
module's remaining `NotImplemented` is `spiral_energy`'s rotating frame, which
really is a stage's deliverable. `tests/magnetic_spin_scaffolding.rs` moves the
two out of the deferral ledger into a new gate that asserts they are
`InvalidInput` **and that the working alternative appears in the message** —
that is what distinguishes an input statement from a gap — while the ledger's
`>= 15` coverage floor is now asserted over both lists together, so a
reclassification cannot quietly shrink the scaffolding.


### Gates that could not fail: `Φ⁽⁴⁾`'s missing coverage marker, `dε/dR`'s prose falsifier, three latent traps (these findings)

Six findings, one theme: **a gate that cannot fail, or a number that reads as
checked when nothing checked it.**

**The quartic block route measures its integrability.** The full `Φ⁽⁴⁾`
tensor's own doc calls the mixed-partial residual "the whole point of having
one", and the block route carried none — only an acoustic residual, so a
restricted request that had cross-checked nothing was indistinguishable from
one that had checked out. `QuarticForceConstantBlock` now carries an
`IntegrabilityCoverage`, computed by `probe::quartic_integrability_coverage`
over whichever exchanges the request contains: two entries `(c, c′)` and
`(c, c″)` sharing one first coordinate give
`Φ⁽⁴⁾(c, c′; c″, j) = Φ⁽⁴⁾(c, c″; c′, j)`, which swaps an index the finite
Difference produced for one the analytic hessian produced. The `(c, c′)`
symmetry, by contrast, is a stencil identity an arbitrarily wrong Hessian would
satisfy. A request that forms no such exchange reports `checked = 0` and
`value() == None`, never `Some(0.0)`.

The cubic sibling's audited bug — the double loop compared each probe with
Itself, so a one-probe request reported a passing identity that was never
evaluated — is excluded here by construction rather than by a special case: the
shared coordinate's two partners must differ, which is false for every way of
naming the same unordered pair twice (`(c, c′)` twice, `(c, c′)` with `(c′, c)`
— the symmetric stencil makes them one object — and a diagonal pair twice). Six
unit shapes assert `checked = 0` on those; two more assert the residual finds a
deliberately broken entry at its own size. The Rust side is complete; the
`quartic_force_constants_along` dict keys are the remaining wiring.

**`dε/dR`'s central claim was prose, and is now a number.**
`tests/obs_orbital_response.rs` asserted in doc text that a frozen-density
implementation "cannot pass" its gate, and that index 0 is "where the kernel
leg is small" while the HOMO is "where it is not". Nothing measured either, so
the test could not tell the implementation it defends from the one it calls
wrong. The kernel term's MO diagonal is now projected separately and returned
as `OrbitalEnergyGradients::kernel_gradients`, and
`OrbitalEnergyGradients::frozen_density_gradients()` — `gradients −
kernel_gradients`, exactly what a route that never solved the CPSCF returns —
is the falsifier seam, in the shape `hessian::metallic`'s occupation-response
switch established. It costs no second solve: the leg is an additive term in
the MO-diagonal identity, so the frozen answer is a subtraction, asserted
bitwise so the seam cannot quietly stop being the seam.

**L3 — the look-alike constructor, again.** The displaced-geometry helper
rebuilt through `Molecule::new(atoms, charge)`, which drops the multiplicity
And the cell. Harmless on water, and verbatim the pattern that produced a
Richardson-clean (ratio 4.0000) finite difference disagreeing with the analytic
derivative by 26–44 % on three open-shell fixtures while water passed at
1.2e-11. Replaced by the `metallic.rs` helper's shape, with the warning
attached — the point being that the next fixture must not inherit it.

**L4 — a bound described as a derivation that sat two decades off it.** The
quartic reversal gate said the reordering "shows at the `ulp/h²` level …, which
is the 1e-11 decade" and then used `1e-9 · magnitude`. The derivation is now
written out — the two runs sum the same four f64 matrices (the reversed probes
visit bit-identical geometries) in a different order, the largest intermediate
is a Hessian entry `H ~ 3e-1 Eh/bohr²`, so
`gap ≲ 4 ε_mach H · scale/(4h²) ≈ 8e-14 Eh/bohr⁴`, i.e. `~1e-12` relative — and
the bound follows it at one decade above, `1e-11 · magnitude`. That is a 100x
Tightening, not a relaxation.

**L5 — the cubic sign gate was a landmine.** `minus.to_bits()` against
`(-plus).to_bits()` fails on a structurally zero entry, because IEEE negation
maps `+0.0` to `-0.0` — the same number, different bits. The dense H₂-box
Hessian has no such entry, so it never fired. The bitwise claim is kept for
every non-zero entry; a zero entry is asserted to be exactly zero on both
sides, which is the entire content of `x = −x` there; and the count of bitwise
comparisons is asserted non-zero so the exemption cannot swallow the gate.

**L6 — a `pub fn` that could panic.** `DisplacementProbe::resolve` wrote
`direction[coordinate]` after checking only `coordinate < home_coordinates`, so
a `home_coordinates > supercell_dof` call indexed out of range. Now a typed
`DimensionMismatch`, with the consistent request still answering.

| gate | measured | bound / why |
|---|---|---|
| `Φ⁽⁴⁾` block integrability, the diagonal pair `(0,0)` against `(0,1)`, stretched H₂ box, `h = 2e-2` | **2.423996e-4** over 6 compared entries, on `\|Φ⁴\|max = 1.326399e0 Eh/bohr⁴` (relative **1.828e-4**); ASR 3.643e-11 | `INTEGRABILITY_WARNING_FRACTION · magnitude` = `1e-2 · magnitude` — the route's own warning threshold, so the gate asserts that a request the library would not warn about is in fact clean. 55x margin; the residual is the `O(h²)` gap between the three-point and four-corner stencils and is resolvably non-zero |
| a lone `Φ⁽⁴⁾` pair | `checked = 0`, `value() == None` | an unchecked residual is not a clean one |
| quartic reversal gap | **1.974e-15** on `\|Φ⁴\|max = 7.598083e-2` (relative **2.598e-14**) | `1e-11 · magnitude`, one decade above the `~1e-12` relative derived above. 385x margin. Was `1e-9` against a stated `1e-11` |
| cubic sign identity | 36 entries bit for bit, 0 zero-exempt | bitwise where it has content; the exemption is asserted not to have swallowed the gate |
| `dε/dR` vs the relaxed Richardson FD (orbital 0 / HOMO) | **1.688e-12** / **6.353e-13** Eh/bohr, ratios 3.9999 / 4.0000 | `1e-8` Eh/bohr, the SCF floor over `2h` at `h = 1e-3` |
| **the same gate with the kernel leg removed** | **8.904e-2** / **8.013e-2** Eh/bohr — 7 orders of magnitude outside, and the deep orbital's frozen answer (`−3.83e-4`) has the wrong sign | `> 100 × 1e-8` at every orbital tested. The falsifier |
| the `K[dP/dR]` leg's share of `∂ε_n/∂R` | **100.43 %** (orbital 0) and **165.52 %** (HOMO) | `> 1 %`, so the falsifier tests a mechanism and not a rounding correction |

The last row also **retracts a claim the file used to make**: index 0 was
described as "where the kernel leg is small relative to the frozen one". It is
not — the leg is 100.43 % of the total there and larger in absolute terms
(`8.90e-2`) than at the HOMO (`8.01e-2`), because the frozen part very nearly
cancels at the deep orbital. Both orbitals are still tested, for the reason the
sentence intended; the part of it that nothing had checked is gone.

### Finite-temperature conceptual-DFT descriptors's spin channel: `μ_S`, `η_SS`, `η_NS` and the spin Fukui functions (items 57-spin, 65, 66, 67)

`conceptual::spin_conceptual_descriptors` was a typed deferral. Its
prerequisites landed the same day — design §9.1's collinear spin response and
Metallic DFPT's `UnrestrictedSmearedState`, which already carries **one chemical
potential per spin under two separate particle-number constraints** — so this
completes finite-temperature conceptual-DFT descriptors.

**The convention is on the type, because there are two.** `N = N_α + N_β` and
`M = N_α − N_β`, **not** `M/2` and not `S_z`. Against a source that uses `S_z`
this `μ_S` is half and these second derivatives a quarter, and no sum rule
anywhere would notice the difference. Theory §18.1.

**Why the kernel is not optional here.** With frozen orbitals the two channels
fill independently, the per-spin Hessian `H_στ = ∂μ_σ/∂N_τ` is diagonal, and
`η_SS = η_NN` identically (theory (18.10)) — item 66 would have shipped as a
charge hardness wearing a spin label, which is exactly what the old deferral
text warned against. Everything that separates them lives in the off-diagonal,
i.e. in the coupled UHF kernel `ucphf_analytic_kernel_apply` that §9.1 and metallic DFPT
already use. The route builds it in band space, one column per kernel
application, solves `(I + ΘG)δf = Θ(δμ⊗1)` in the well-scaled form (`Θ⁻¹` is
never formed — `Θ` spans ~180 decades), and reports the kernel-free numbers
alongside as the known-wrong sibling.

**Item 67 is a Maxwell relation and is built twice.** `∂μ_S/∂N` comes from a
charge perturbation `δN = (½, ½)` and `∂μ_N/∂M` from a spin perturbation
`δN = (½, −½)` — two separate solves — and their difference is reported. `H`
is never symmetrised, and `G` is built asymmetrically (columns from kernel
applications, rows from MO projections) so its symmetry is a measurement of the
assembly.

Three routes, mirroring the charge module, and they are different objects:

| route | what it is | `η_NN` |
|---|---|---|
| grand-canonical (`kT > 0`) | the 2×2 constrained occupation response, `Provenance::Analytic` | reported |
| finite difference | up to seven SCFs on the integer `(N, M)` lattice, `Provenance::FiniteDifference` | **`None`** |
| frozen orbital (`kT → 0`) | per-spin frontier pairs; unit-step differences, because a kink has no curvature | reported |

Gates (water cation `H₂O⁺` and the CH₃ radical, `kT = 6.3336e-2 Eh`; a
closed-shell fixture makes every number here identically zero, so every gate
asserts `open_shell` and a resolvable scale first):

| gate | measured | bound |
|---|---|---|
| the four sum rules `Σ_A = 1, 0, 0, 1` (measured, never imposed) | 3.886e-16 (H₂O⁺ route 1), 7.425e-16 (CH₃), 5.551e-16 (integer lattice, six distinct q-vSZP bases), 3.331e-16 (frozen orbital) | 1e-10 |
| Maxwell `∂μ_S/∂N = ∂μ_N/∂M`, two separate solves | 8.882e-16 / 2.220e-16 Eh, on an `η_NS` of 5.219 / 1.064 | 1e-9 |
| `G` symmetric — asserted, not imposed | 4.441e-16 Eh on `\|G\| = 7.27e-1`; `\|H_αβ − H_βα\|` 9.44e-16 | 1e-12 |
| theory (18.14)'s two constraints, on the solved `δf` before condensation | 1.110e-16 | 1e-12 |
| kernel-free `η_NN` == the restricted charge route's `1/D_F` | **0.000e0 (bitwise), 5.611780801443e0 both** | 1e-12 rel |
| frozen-orbital `η_NN` == the charge route's frontier gap | exact, 7.906389611086e-1 both | 1e-14 rel |
| `S = ∂N/∂μ` vs a nonlinear-refill FD, Richardson (design §15(b)) | deviations 7.483e-5 / 1.871e-5 / 4.678e-6 / 1.169e-6, **ratios 4.000 / 4.000 / 4.000** | [3.5, 4.5] |
| `kT → 0`: `max_A |∂m_A/∂M − frozen orbital|` at 40000/20000/10000/6000 K | 4.560e-2 → 2.609e-2 → 1.787e-2 → 1.151e-2, monotone | decreasing |
| **the falsifier** — the kernel switched off | `η_SS − η_NN` **4.541e-1 → 0.000e0 exactly**; `η_SS` itself moves 5.197e-2 (5.2695 → 5.3215) | resolvable |
| the same, on the identities | sum rules 2.36e-16 / 2.22e-16 and Maxwell 2.67e-15 / 0.0 — **unchanged by the switch** | — |

Cross-route, through the public entry point (`tests/obs_conceptual_spin.rs`,
water cation) — the three routes are different objects and are printed, not
asserted equal:

| route | `μ_S` | `η_SS` | `η_NS` | `η_NN` |
|---|---|---|---|---|
| grand-canonical, 20000 K | 1.276e-1 | 5.2695 | 5.2190 | 5.7236 |
| integer `(N, M)` lattice | 1.756e-1 | 0.17559 | 0.18655 | **absent** |
| frozen orbital | 1.289e-1 | 0.58432 | 0.16185 | 0.58432 |

The three `μ_S` agree in sign and to 38 %, which is asserted (a route whose
`(N, M)` convention had drifted would show up as a factor of two or a sign);
the hardnesses are not, and asserting they were would be asserting something
false — `η_SS` at `kT > 0` diverges as `kT → 0` (measured 2.70e-1 → 3.90e7 over
40000 → 6000 K) while the frozen-orbital one is a unit-step difference of a
kinked energy.

That falsifier row is the point: a consistently restricted
variational space keeps every structural identity, so the sum rules and the
Maxwell relation cannot distinguish a working occupation channel from a broken
one. Only the value can, and the broken value is pinned to a closed form
(`(1/D_α + 1/D_β)/4`) rather than merely "different".

**Two negative results, recorded rather than worked around.**

1. **A Richardson ladder in `N` or `M` is not constructible.** `N` and `M` are
   both `N_α ± N_β`, so they share parity and live on an integer lattice: there
   is no step to halve, and the crate has no fractional-electron SCF. The
   arbitrated FD is therefore run in the conjugate variable `μ` (the only
   continuous handle the reference state has), where `S = ∂N/∂μ` is the inverse
   of the requested `∂μ/∂N`; the integer-lattice route stays as the design §15(a)
   cross gate and is not deleted. The same parity fact is why the
   finite-difference route reports `η_NN` as absent rather than as the
   `η_NN + η_SS` combination its four-corner stencil would give.
2. **The occupied–virtual orbital relaxation is not in this Hessian.** The
   response keeps the band-DIAGONAL occupation channel with the full kernel on
   it; the occ–virt block of `δP` (theory §17.5) feeds back through the same
   kernel and is the complete Z-vector solve design §16.2 names. This is stated on
   the result type, and the omission is bracketed by numbers the module also
   returns — the independent-particle limit below it and the integer-step
   finite difference (which carries relaxation, kernel and everything else)
   above it.

Two conventions the implementation settled and the theory section had to record
(§18.10): the `kT = 0` route's second-order quantities are unit-step
Differences and not curvatures (a kink scales as `1/h`, not `1/h²` — the first
draft produced half the shipped charge hardness), and the Parr–Pearson `η` of
`conceptual::finite_difference` is `∂²A/∂N_α²` rather than `∂²A/∂N²|_M`,
because its ions are ground states and `M` follows `N`. That second point is
why the spin descriptors are a separate result type: `η_SS` and `η` under one
`hardness` field is how a spin hardness gets read as a charge one.

Three surfaces (design §11c): Rust `conceptual::spin::spin_conceptual_report`,
Python `gxtb_rs.spin_conceptual_dft` (+ `.pyi`, `gxtb_native` wrapper), ASE
`GxTB.get_spin_conceptual_dft()`, registry row `spin-conceptual-dft`, README
table row, and a native-vs-ASE parity test on the CH₃ radical. Theory §18.


### Finite electronic temperature reaches the second derivative: metallic DFPT for the molecular analytic Hessian

`--etemp` filled the density with Fermi–Dirac occupations, and since the previous revision the Pulay term's energy-weighted density is the Fermi-weighted one,
so the force is `−dA/dR` of the Mermin free energy. The hessian was not: its
CPHF leg built its reference through `OccVirtResponsePropagator::from_converged_restricted`,
which **synthesises an aufbau filling at every temperature**. The two legs
therefore described different states and the matrix was the cold second
derivative wearing an analytic label — silently, because every structural
identity survives the omission (theory §17.6: the acoustic sum rule and
Hermiticity are both blind to a consistently restricted variational space).

`src/hessian/metallic.rs` implements the occupation response instead of
refusing it. The unknown is the band-pair density `δρ`, not the orbital
rotation `U`: a pair straddling the Fermi level has `g = f_n − f_m → 0`
together with `Δε → 0`, so `U = δρ/g` diverges while `δρ` stays finite. The
occupation response is then the diagonal of the same equation,
`(Θ⁻¹ + K̃)δρ + R = δμ·1_diag` on `Σ_n δρ_nn = 0`, with `δμ` the Lagrange
multiplier of that constraint. Both spin cases:

| gate | measured |
|---|---|
| gapped molecule at 300 K reproduces the integer Hessian | round-off on a matrix of scale 0.87: 5.6e-17 Eh/bohr² here, 1.2e-16 re-measured elsewhere. Bound 1e-12 |
| electron conservation `Σ_n δf_n` (against `max\|δf\| = 1.9e-2`) | round-off: −3.3e-18 here, +2.6e-18 re-measured |
| closed shell vs `d(dA/dR)/dR` — **with** `δf` | 2.17e-6 Eh/bohr² |
| the same **without** `δf` (falsifier) | 1.00e-2 — 4600x worse |
| open shell vs `d(dA/dR)/dR` — **with** `δf` | 3.49e-8 Eh/bohr² |
| the same **without** `δf` (falsifier) | 1.27e-4 — 3600x worse |

The open shell carries one chemical potential per spin: the unrestricted SCF
fills each channel against its own electron count, so `N_α` and `N_β` are
separately conserved and there are two constraints with two multipliers (on
Li₃ at 3000 K, `μ_α = −8.11e-2` against `μ_β = −1.16e-1 Eh`). A shared `δμ`
would let spin flow between the channels at first order.

**The falsifier is the load-bearing half.** Symmetry and the sum rules cannot
see the missing channel, so the gate is the value against a finite difference
of the analytic force, and the same comparison must miss when the channel is
switched off. `relaxed_density_hessian_fd_fr_with_occupation_response` is that
seam, and it exists for no other purpose.

### Every response route now refuses a smeared reference instead of returning the cold answer

The aufbau propagator was not the Hessian's problem alone, and the first
version of this section understated the scope. `OccVirtResponsePropagator::from_converged_*`
and `UcphfSystem::from_converged` synthesise an integer filling from the
converged Fock at every electronic temperature, so any route built on one
returns the cold response under an analytic label when `--etemp > 0`.

Five call sites were guarded on the first pass: the arbitrary-order Taylor
response (arbitrary-order response), the 2n+1 / 2n+2 assemblies (restricted and unrestricted), the
relaxed density derivative `dP/dR`, and the Z-vector / excited-state route.
**An audit and a compliance review then found, independently, four production
routes that had never been guarded at all**: the static polarizability
(restricted and UHF branches), the TD excitation spectrum, the second-order
field response `U^(FF)`, and the strain density response. Each is `Wired` on
all three surfaces, so `--etemp 5000 --polarizability` returned the cold α —
and, because α feeds the IR and Raman intensities, so did they. The sharpest
symptom was that β refused while its own lower-order parent α answered: two
routes disagreeing about whether the same missing physics mattered.

All nine now go through one shared guard, `hessian::cpscf::refuse_smeared_reference`,
a typed `NotImplemented` naming metallic DFPT.

The guard is **temporary by construction**. Its docs carry the four steps that
lift it for a route (build the reference with `MolecularSmearedState`, solve
in `δρ` with the diagonal unknowns and the `δN = 0` projector, carry the `δf`
legs into the assembly, delete the call).

**The census was rewritten, because the old one is what let those four hide.**
It carried four `include_str!` paths and asserted a call-site count per file,
so it measured the list rather than the tree and could not see a fifth file —
while its own doc claimed that "adding a new unguarded route is visible". The
replacement starts from the hazard instead: it walks `src/response`,
`src/hessian`, `src/spin` and `src/dfpt`, finds every call to either aufbau
constructor outside the file's `mod tests`, and requires each such file either
to call the guard or to be exempt with A reason. Four exemptions are recorded
(the shared open-shell builder, the integer-path branch that sits after the
metallic early return, `orbital_response`'s stricter own guard, and
`local_spin_susceptibility`'s entry refusal), and an exemption that stops
matching a real construction fails the test rather than lingering. The scanner
has a self-test on inputs whose answer is known — the lesson `error::SOURCES`
already recorded, which this census had cited as its model while omitting the
walking half.

Presence of a guard call is not proof that it fires, so the routes are also
checked by calling them: `the_previously_unguarded_routes_refuse_a_smeared_reference`
asks the public α and TD entry points for an answer on a 20000 K water state,
requires a typed refusal naming the route the caller asked for, and then makes
the same calls on the integer-filled state to show they still answer.

### `Φ⁽³⁾` and `Φ⁽⁴⁾` answer block and direction requests, not only the whole tensor

The full tensors cost `2 × 3N_p` and `1 + 2n + 4·binom(n,2)` analytic
supercell Hessians, and a three- or four-phonon solver wants neither: it wants
the coupling along one displacement pattern. That is **two** Hessians for the
cubic case and **four** for the quartic one, whatever the cell size, and the
saving is exact — the directional derivative of the analytic Hessian is the
contraction of the third derivative with the direction.

`periodic_cubic_force_constants_for` and `periodic_quartic_force_constants_for`
take `DisplacementProbe::{Coordinate, Direction}`; `Direction` runs over the
whole supercell, so a phonon eigenvector goes straight in. Both results carry
`contract()` for the remaining two indices, which is the fully mode-resolved
scalar a transport rate consumes.

| gate | measured |
|---|---|
| scaling the probe amplitude scales the result | **bitwise** (`to_bits`) |
| reversing the probe negates it | **bitwise** |
| reversing both quartic probes leaves the pair unchanged | 2.6e-14 relative (a four-corner reordering, not a physical change) |
| a coordinate probe vs the full tensor's row | **bitwise** |
| a direction probe vs the contracted full tensor | 4.58e-6 on a scale of 4.25e-2 (relative 1.08e-4 = the `O(h²)` difference between two stencils) |
| two diagonal quartic pairs share one centre | 5 Hessians, not 8 |

A restricted request also reports how much of the integrability check it could
perform: a lone direction probe pairs with nothing, and
`IntegrabilityCoverage::value()` returns `None` there rather than `0.0`,
because an unchecked residual and a clean one are not the same thing.

### The convergence verdict reaches the phonon stack

`ForceConstants` carries `converged` and `warnings`, and the supercell Hessian
comes from `analytic_hessian_report` rather than the verdict-dropping wrapper.
The verdict travels through the phonon grid, band, thermodynamics and quartic
reports to the Python dictionaries and the ASE warnings. The static dielectric
tensor's stopgap — which recovered the verdict by grepping warning strings for
`WARNING [cpscf]` — is replaced by the field.

### `dε/dR` has a numerical gate

Orbital-energy response shipped with no numerical gate at all, so its self-consistent `K[dP/dR]`
leg was unmeasured and a frozen-density implementation would have passed every
test in the crate. `tests/obs_orbital_response.rs` compares it against a
Richardson-arbitrated central difference of the converged orbital energies over
a real displaced SCF — a reference that relaxes the density and therefore
cannot be reproduced without the kernel leg.

| quantity | deviation | Richardson ratio |
|---|---|---|
| deep occupied orbital | 1.7e-12 Eh/bohr | 3.9999 |
| HOMO | 6.4e-13 Eh/bohr | 4.0000 |
| HOMO–LUMO gap | 2.0e-9 Eh/bohr | 3.9965 |

### design §18: the periodic-only observables, five of them landed

It was asked which PBC-specific properties (Grüneisen, piezoelectricity,
…) were still missing and for them to be planned and wired. design §18 is the
survey and the routes; four of its seven routes plus the transport export
landed the same day as library layers with identity gates, and all five now
reach the CLI, Python (`gxtb_native.*`) and ASE (`get_*()`) with registry
rows, README rows and `.pyi` stubs:

| route | flag / function | what it is |
|---|---|---|
| Phonon thermodynamics | `--phonon-thermo N1 N2 N3` / `phonon_thermodynamics` | ZPE, `F_vib`, `U_vib`, `S`, `C_v` per primitive cell, and the phonon DOS |
| Derived elastic quantities | `--elastic-moduli` / `elastic_moduli` | Born stability, Voigt/Reuss/Hill `B`, `G`, `E`, `ν`, Zener + universal anisotropy, Christoffel velocities, elastic Debye temperature |
| Static dielectric response and crystal IR | `--static-dielectric N1 N2 N3 --static-dielectric-epsilon X` / `static_dielectric` | `ε⁰ = ε∞ + (4π/V)Σ_m S^m/ω_m²` with the mode oscillator strengths |
| The equation of state | `--eos` / `equation_of_state` | `E(V)` fitted to Birch–Murnaghan and Vinet, with the two-form `B₀` spread as the error bar |
| Quasi-harmonic expansion and thermal transport | `--quartic-fc N1 N2 N3 --quartic-fc-save PATH` / `quartic_force_constants` | periodic `Φ⁽⁴⁾`, the four-phonon transport material, self-describing export |

Three of the decisions are worth more than the numbers:

- **The Γ acoustic branches are identified by projection onto the rigid
  translations, never by a frequency cut.** The first cut of phonon thermodynamics used a
  `|ω| < floor` cut and the first real fixture (H2 `[2,1,1]`) put an acoustic
  branch at **−43.9 cm⁻¹**: no defensible cut catches that without also
  eating a genuine soft mode, which is the one thing a thermodynamic table
  must never do. The projection uses the polarization vectors shipped the
  same day, reports how much of the translation subspace the three modes
  hold, and warns when they are mixed into the optical ones. Static dielectric response and crystal IR shares
  the routine, so the question is asked in one place.
- **The moduli are withheld for a Born-unstable cell.** The Reuss average
  returns a finite number for any tensor; on the Γ-only two-atom NaCl cell
  the criteria fail at **−66.3 GPa** against an FD asymmetry of 7.5e-13 —
  the known BZ-sampling error of that cell, now diagnosed instead of averaged
  into a bulk modulus. The same cell carries an imaginary optical mode at
  **−265.6 cm⁻¹**, so static dielectric response and crystal IR refuses it too; both refusals are recorded as
  tests.
- **The Lyddane–Sachs–Teller relation is a gate, not an output.** `ε⁰/ε∞`
  from the `Z*`/`ε∞` sum agrees with `(ω_LO/ω_TO)²` from the independently
  derived non-analytic splitting to 1e-10 relative on the cubic diatomic,
  with the splitting asserted ≥ 5 % so the relation cannot pass as `1 = 1`.

The equation of state found **three defects in its own first cut**, each caught by a gate
that could not have been satisfied otherwise: the Birch–Murnaghan normal
equations are singular in the raw `η = V^{−2/3}` basis (`η ≈ 0.02`, ten
orders across the cubic Vandermonde) and the Vinet `JᵀJ` in raw parameters
(`V₀ ≈ 300` against `B₀ ≈ 2.5e-3`) — both fixed by centring and scaling —
and **the Vinet energy carried the wrong sign inside its bracket** (`1 + ηu`
for `1 − ηu`), which makes `dE/du(0) = 2ηA ≠ 0` so that `V₀` is not the
minimum at all. Integrating the Vinet pressure back settles it; the
self-recovery gate then returns `V₀ = 299.999999999996`,
`B₀′ = 4.199999999999988`, residual 5.9e-16.

Band-derived quantities's cheap half also landed: `BandsDosReport` gains the direct gap with
its k point and the band-edge locations, gated by the identity direct ≥
indirect on a fixture built so they differ. The piezoelectric response (piezoelectricity) and the
rest of band-derived quantities are planned in §18 behind §6/§7. The transport solver stays out
of scope by; the export format is the crate's self-describing
one only, because emitting a solver's native layout is a claim this project
cannot verify.

Gates: 46 new identity gates across the five modules, all green;
`tests/pbc_derived_properties.rs` for the report paths.


### The 69-item property list: Exposing existing quantities, molecular multipoles and orbital-energy response reach the API

A 69-item property list was requested. The library layers of three of the
seven §16 tracks landed, were verified here, and are wired to
all three surfaces:

- Exposing existing quantities `electronic_structure` — items 11, 13, 14, 16, 17, 18, 21, 22:
  the overlap, `H0`, the density (per spin), the orbital energies,
  occupations and Fermi level per channel, the EEQ-BC charges the basis was
  built from, the Mulliken gross populations per AO / shell / atom, and the
  reference valence count, with every identity (`Tr(PS) = N`, the population
  sums) measured and folded into `converged`.
- Molecular multipoles `molecular_multipole` / `multipole_gradient` — items 43–47, 49:
  molecular multipoles to rank 8 in three explicit conventions, and the
  analytic `dM⁽ⁿ⁾/dR` by the APT's four-part construction (rank 1 agrees with
  the APT to 1.1e-16).
- Orbital-energy response `orbital_energy_gradients` / `frontier_gap_gradient` — items
  77, 78, 69: `dε_n/dR` with the degenerate blocks resolved rather than
  numbered, the `U^R` amplitudes, and the frontier-gap gradient.

**A real defect in molecular multipoles, and two facts it exposed.** Five of the contributor's
eight multipole tests were red, all from one cause: the SCF converges its
density against `S = S_raw + 1e-8·I` (`overlap_diagonal_shift`), the
multipole route takes its moments from the raw integrals `−Tr(P X⁽ⁿ⁾)`, and
`net_charge` was taken from the shifted `Tr(PS)`. Mixing the two metrics
breaks translational covariance by exactly `N_el · shift · |δ|` (7.94e-8 on
water for a 1 bohr shift, i.e. `8 × 1e-8`). `net_charge` is now taken in the
raw metric, so the route is exactly covariant (residuals 9e-16 / 3.6e-15),
and the leak `Tr(P·S) − Tr(P·X⁽⁰⁾)` is a reported field
(`metric_regularizer_leak`, 6.79e-8 e on water) from which the two-route
comparisons derive their bound instead of guessing one. Along the way:
`Tr(P·S)` equals `N` to machine precision (the orbitals are orthonormal
against that `S`), and the 5e-11 that remained is **`Σ Z_ref − N`: the
parameter tables' reference valence populations sum to `8 − 4.98e-11` for
water** — item 21 of exposing existing quantities is what exposes it, and the covariance test now
asserts `net − nominal = leak + reference rounding` with an identity defect
of exactly 0. The rank-1 gradient's Richardson ratio was −4.90 because the
displaced SCFs ran at the default tolerances (~1e-8 of noise in `μ`, 2.5e-6
in the difference quotient); at the phonon routes' tolerances it is 4.004.

Multipole polarizabilities, external point charges, finite-temperature conceptual-DFT descriptors and per-term derivative decomposition remain and §16 so they
cannot be forgotten again.


### Magnetic and spin scaffolding; arbitrary-order CPSCF

- **§8 / §9 scaffolding** (`src/magnetic/{giao,periodic,shielding,susceptibility}.rs`,
  `src/spin/{collinear,coupling,noncollinear}.rs`): the `Perturbation` rows
  for `B`, `SpinField` and `NuclearMoment`, the London/GIAO convention layer
  with the `T^mag` model extension declared as such, the `K₁[A]ᵀ` transpose
  in the antisymmetric exchange kernel, the SD operator's sign fixed by the
  Laplace identity, the 2×2 spin-block density with theory §15's two traps
  encoded as types, and every hole a stage-named typed refusal. The one zero
  the tracks return is the labelled time-reversal identity (orbital
  magnetization of a real-orbital state). 36 + 23 unit tests and 9
  integration tests; the antihermitian-silent set is derived from the term
  registry rather than listed.
- **§4b arbitrary-order response** (`src/response/{taylor_fock,taylor_response}.rs`): the
  orbital rotation as a truncated Taylor series in the perturbation
  parameters, one solve per multi-index on the same operator. **The 2n+1 and
  2n+2 theorems are the gates**: direct-Taylor `E⁽³⁾` against the 2n+1
  assembly to 1.1e-15 and `E⁽⁴⁾` against the 2n+2 assembly to 4.6e-15;
  n = 1 bit-identical to the first-order solve, n = 2 to the fixed-projector
  `U^{(ab)}` at 3.6e-15; Richardson ratios 4.0000/4.0000/3.9997/4.0004/
  4.0001/3.9998 for orders 1–6; strict bit-parity 5/5. Scope: molecular
  closed-shell field perturbations; `R`/`ε`/`Δp` directions are refused
  naming `FrozenJet::fock_p` (the mixed `(λ,P)` cross terms are the missing
  piece — a finding on design §4b, which claims the directions isomorphic).


### The periodic electric-field response family reaches all three surfaces

`ε∞`, the first-principles Born charges `Z*` and the Wilson-loop polarization
`P` have been in the library since the periodic electric-field response (`dfpt::field`, `dfpt::berry`) and
reachable from nowhere: no CLI flag, no `#[pyfunction]`, no ASE property.
`gxtb_rs::features` recorded all three as `NotWired`, and the reason it gave
was not "we forgot" — it was that the entry points take a converged BvK
**supercell** state plus its replication factors, not a primitive `Molecule`,
so a surface would have had to build and validate that state itself, three
times, in three languages. That is the drift design §11c forbids.

`src/dfpt/report.rs` is the missing layer: one driver per observable
(`dielectric_tensor_report`, `born_charges_dfpt_report`,
`berry_polarization_report`), each taking a primitive molecule, building the
supercell state, and returning a report that carries `converged`,
`provenance`, `messages` and `warnings` built through `ReportLog`. The CLI
(`--dielectric-tensor`, `--born-charges [--born-charges-source model|dfpt]`,
`--berry-polarization`, each with a `*-save` companion), the three
`#[pyfunction]`s and the ASE surface are thin wrappers over one function each.
The registry's `NotWired` census drops from 5 to 2.

Three decisions, each of which is the whole reason the rows were not wired
earlier, and none of which is silent:

**`ε∞` is not `--nac-epsilon`.** The phonon band path's non-analytic term
still takes `ε∞` as an input from the caller and does not consume the computed
tensor. Asking for `--dielectric-tensor` changes nothing about what `--nac`
uses. Connecting them is a separate decision that has not been taken, and the
CLI help, the rustdoc, both Python docstrings and the README all say so; a test
pins that `get_phonon_band` still has its `epsilon` parameter, so taking the
decision silently would have to break something.

**`--nac` still consumes `Z_model`.** The first-principles charges are a
Selectable source on the existing names — `--born-charges-source dfpt`,
`born_charges(source="dfpt")`, `get_born_charges(source="dfpt")` — beside the
unchanged default `model`. The ASE property `born_effective_charges` still
returns the model tensors, bit for bit; every result now carries a `source`
field so the two cannot be confused after the fact, and the two routes return
Different keys (`born`/`raw_tensors` vs `tensors`/`frozen`/`ionic`) because
they are different objects rather than two estimates of one number.

**`P` is multivalued, and the surface says so.** The Berry polarization is
defined only modulo the quantum `a_α/V`, so `total` never comes back without
`quantum`, `sampled` (which lattice directions carried a string at all) and
`determined` (which Cartesian components are complete) — asserted on the native
and ASE surfaces by tests whose failure message says why. There is deliberately
no "reduce to the first branch" convenience. It is also deliberately not the
ASE `polarization` property even though `polarization` is in this ASE's
`all_properties`: `calc.results` can hold only the 3-vector, and a branch of a
multivalued quantity under a plain name is worse than a method returning the
whole dict. `test_ase_wiring.py` asserts both halves of that decision — the
name is standard, and we do not claim it — so a future ASE release cannot
invalidate it quietly. `dielectric_tensor` is claimed as a property, because
`ε∞` is single-valued and a `(3, 3)` array carries it completely.

Provenance is propagated, not relabelled. Under PBC with the AES atomic-dipole
channel active the `d/dk` Born route's `F_R` columns are cell-preserving finite
differences (the periodic AES F_R ledger item), and every surface reports
`FiniteDifference { step: 1.0e-3 }` rather than "analytic" — the CLI prints a
line saying why.

Measured on H2 in a 3.2 Å cubic box (`conftest.hydrogen_cell`, the fixture the
Rust, Python and ASE surface tests share), `[1,1,1]` torus: `ε∞ =
diag(1.000000, 1.000000, 1.541247)` from `α^cell_zz = 9.524272 bohr³` and
`V = 221.1294 bohr³`, with `|ε − εᵀ| = 1.27e-18`, smallest eigenvalue
`1.000000` and `|Ω − Ωᴴ| = 2.22e-16`; `Z*` zero to `4.6e-14 e` (homonuclear, as
symmetry requires) with an acoustic-sum-rule residual of `5.27e-14 e` and a
zero grid residue. On `[3,1,1]` the Berry quantum is
`a₁/V = 2.7347e-2 e/bohr²`, the strings are `[3, 0, 0]` long, `sampled` and
`determined` are `[true, false, false]`, and the worst Wilson-loop link deficit
is `8.23e-2`. On a polar system the response term is not small: water in a
6.0×6.1×6.2 Å cell gives `ε∞ = diag(1.000196, 1.041236, 1.018834)`,
`Z*(O) = diag(−0.802, −0.487, −0.471) e`, `Z*(H) = diag(0.401, 0.244, 0.236) e`
with `Z*_yz(H) = ∓0.087 e`, an ASR residual of `1.39e-8 e`, and
`|Z* − Z*_frozen| = 1.46e-1 e` — the part an implementation without the solved
orbital response would silently omit.

Every new CLI companion is refused before the first SCF (`--dielectric-tensor-save`,
`--born-charges-save`, `--born-charges-source` and `--berry-polarization-save`
alone), and all three drivers refuse a molecule and a slab up front: each
normalizes by `1/V` over a 3D cell, which a vacuum axis does not provide.
`tests/cli_matrix.rs` classifies the seven new flags and found one thing nobody
had reached: `--dielectric-tensor --etemp` raises the library's typed
`NotImplemented` for the occupation response `∂f/∂ε` at a smeared filling
(roadmap the q-phased kernel and incommensurate q) — the guard existed, no surface could hit it, and it is now a
documented refusal.

The design §2.2 convergence contract reaches the end of each surface, gated on
`[2,1,1]` rather than `[1,1,1]`: on one cell H2's field solve reaches residual
`0` in one CG application, so `response_max_iterations=1` would be a vacuous
cap. On `[2,1,1]` the uncapped solve takes 7 operator applications (the control
asserts `> 3`, so a future speed-up fails the control instead of hollowing out
the gate) and the capped one comes back with `converged = false`, provenance
`Unconverged`, a residual of `4.36e-2` and three `WARNING [cpscf]` lines
verbatim on Rust, Python and ASE. The Berry route has no response solve at all,
so its `converged` is the SCC's, and it refuses `response_max_iterations`
rather than accepting and dropping it.

Cost, measured single-threaded on a 7 Å two-atom cell: `--dielectric-tensor`
0.19 s, `--berry-polarization 3 1 1` 0.29 s, `--born-charges` 2.0 s (model) and
2.2 s (dfpt) — all in the CLI matrix's default tier. A `[1,1,1]` torus cannot
carry a Wilson loop at all (three divisions are the minimum along a direction),
and that is a typed refusal rather than a zero: it is the default replication
on every surface, so it is the first thing a user of `--berry-polarization`
meets, and a probe keeps the refusal reachable in the matrix.


### Phonon polarization vectors are an output

`PhononGridReport` and `PhononBandReport` already solved for the eigenvectors
— `phonon::dynmat::modes` returns them, and the frequencies come out of the
same solve — but nothing exposed them, so the mode a frequency belongs to
could only be guessed. All three surfaces now carry them:
`--phonons-vectors-save PATH` writes a self-describing table, and the Python
`phonons()` / `phonon_band()` dicts and the ASE `get_phonons()` /
`get_phonon_band()` results gain `eigenvectors`, shaped
`(nq, 3N modes, 3N components, [re, im])`, plus `vectors_table`.

The vectors are MASS-WEIGHTED and normalized to `sum |e|² = 1`; the overall
phase is arbitrary, and within a degenerate multiplet only the span is
defined. That is stated in the file header, in the rustdoc and in both Python
docstrings, because a reader who compares a degenerate pair component by
component concludes the implementation is broken when it is not. The vectors
get their own table rather than extra columns on the frequency table: the
frequency file is a fixed-width format other tools already parse, and a vector
row is per atom while a frequency row is per q.

Gated by identities, not values (`tests/phonon.rs`): unit normalization,
pairwise orthogonality across every non-degenerate pair (skipped by frequency
splitting, so a real failure inside a multiplet is never excused by its own
symptom), and — the one that matters — the three acoustic branches at Γ
reproducing the rigid translations `√m_a ê_α` to 1e-6 of their norm. A
scrambled atom/axis map inside the emitter passes the first two and fails the
third.


### The gradient at a finite electronic temperature is the free-energy gradient

`hessian::hessian_energy_weighted_density` rebuilt the energy-weighted density
`W` from the converged Fock with the aufbau filling — the lowest `N/2` orbitals
at `f = 2` — at every electronic temperature, while at `kT > 0` the SCF had
filled the density `P` with `fermi_occupations`. `W` and `P` then carried
different occupation vectors, so the Pulay term `−Tr(W ∂S/∂R)` that closes the
variational gradient was the derivative of no functional at all. That single
`W` is the one route the Pulay force, the frozen-`(P, W)` Hessian and the
periodic stress all read, so the defect was never confined to the force.

`ElectronicState` now carries `electronic_kt`, set in `integrals::cycle_build`
where the options and the converged state meet, and `W` is built from the same
occupations the density has: `scf::fermi_energy_weighted_density` for the
restricted branch, `spin_fermi_energy_weighted_density` per spin at occupation
one for the unrestricted one. The temperature has to travel on the state
because the fill is not recoverable from the Fock — rediagonalizing returns the
spectrum, not the occupations — and every consumer of `W` takes only an
`ElectronicState`, exactly as `electric_field` and `solvation` do.

`kT = 0` branches to the aufbau builders unchanged, and the smeared builders
Refuse a non-positive temperature rather than reproducing the same numbers
through a different accumulation order. That is why the integer path is
bit-identical rather than merely equal.

Measured by `tests/metallic_gradient.rs`, which works from the outside — the
analytic gradient against the central difference of the two energies the run
itself reports, with no access to `W`:

| fixture | `−T·S_el` (Eh) | max \|F\| (Eh/bohr) | vs `−dA/dR` | vs `−dE/dR` |
|---|---|---|---|---|
| molecular Li4, restricted | −2.832e-4 | 6.518e-3 | **1.11e-8** | 1.674e-4 |
| periodic Li4, 20×16×16 bohr | −1.313e-2 | 4.206e-4 | **1.13e-8** | 1.691e-3 |
| molecular Li3 doublet, unrestricted | −1.426e-4 | 1.617e-4 | **2.19e-9** | 8.948e-5 |

The second column of numbers is what makes the first non-vacuous: differencing
the internal energy `E` instead of the Mermin free energy `A = E − T·S_el`
misses by 15 000× to 149 000× the agreement, so these fixtures can tell `A`
from `E`, and the entropy and force magnitudes are asserted for the same
reason. metallic DFPT's own gate 5, which measured the defect at `7.0e-3` Eh/bohr
on the dimerized-Li supercell, now reports the production force and the
Fermi-`W` force as the same number — `3.6e-8` against `−dA/dR` at
`kT = 0.005 Eh` and `4.999e-8` at `kT = 0.02`, on its coarser `2e-3` step — so
that gate has turned from measuring the defect into confirming the production
gradient is `−dA/dR`.

Two builders now compute this `W` — `dfpt::dynmat_q`'s, written for the `D(q)`
frozen leg, and `scf`'s — assembled differently (the first scales the whole
coefficient block, the second filters the empty orbitals out and reuses
`occupied_outer_product`). They are gated against each other rather than left
to drift; they currently agree to `0.000e0`. The `D(q)` route keeps installing
its own copy as `energy_weighted_density_override`, which is now redundant but
harmless, and leaving it means `tests/dfpt_metallic.rs` measures the route it
has always measured.

### The `NotImplemented` stage audit reads call sites only

`error.rs`'s scanner looked for the text `not_implemented(` anywhere in a
source, which is two occurrences too many: the doc comment of
`response::strain_response::sector_not_implemented` names that construction
shape in prose, and the helper's own `fn` signature repeats it. Starting the
parenthesis walk from either one runs it off the end of the construct, and the
last quoted literal it then lands on — a bare `"{:?}"` from an unrelated
`format!` — was reported as a malformed stage. The audit therefore failed on a
file whose four real refusals every one name their stage correctly
(the periodic open-shell response, the periodic electric-field response, the generic solvation value paths, strain response).

The scanner now walks back to the start of the identifier and skips the match
when it sits inside a `//` line comment, or when it is preceded by the whole
token `fn` (a helper whose name merely ends in `fn` is still a call). A scanner
self-test pins both shapes on a miniature source that reproduces them, rather
than trusting that the next helper of this form will be noticed. The existing
`fn not_implemented(` guard is unchanged and still needed for a different
reason: `periodic::reduced` defines a same-named helper whose first argument is
the feature, so its call sites are skipped in favour of the stage literal in
the helper's own struct expression.

### Per-axis periodicity: 2D slabs and 1D chains

A `Lattice` now carries a `Periodicity` mask — `pbc="T T F"` in the
extended-XYZ comment, `--pbc T T F` on the command line, `atoms.pbc` from ASE,
`pbc=` on `periodic_calculate`. Where the flag and the file disagree the run is
refused: the two spellings name different physical systems, so neither
overrides the other. `F F F` on a cell means "molecule" and drops the lattice,
as ASE does.

Everything real-space is exactly the reduced system. One function,
`periodic::lattice_translations_within`, is the sole image enumerator for
repulsion, CN, D4, EEQ-BC, the short-range halves of the γ2/AES splits, ACP,
H0-anisotropy, the band folds and the Hessian image walks, and it emits only
`n = 0` along a vacuum axis; `softmin_images_window_masked` likewise stops
wrapping there, so a pair separated along the vacuum keeps its true distance
instead of folding back. `T T T` is the bulk the crate has always computed, bit
for bit (strict bit-parity 5/5), and `F F F` is bit-identical to the same
molecule with no cell at all.

The electrostatics is not exact and says so. The Ewald evaluators deliberately
keep the 3D enumeration (`lattice_translations_within_bulk`): an Ewald split is
one identity whose two halves must run over the same lattice, and masking the
real-space half alone while the reciprocal half stays 3D produces an
`O(erfc(α L_vac))` quantity that is neither the stack nor the slab. So a slab
is computed as an infinite stack of slabs, and `periodic::reduced` measures
what that adds and refuses when it matters. Two terms: the tin-foil
depolarization `2π M_⊥²/V`, which decays only as `1/L_vac` and no practical
vacuum removes, and a rigorous bound on the remaining replica interaction — the
`G ≠ 0` in-plane Fourier tail `e^{−|G| L_vac}` for a slab, the `K_0` sum plus
the `1/L⁴` transverse-quadrupole tail of the log part for a chain, with the AES
multipoles folded in through `Q_eff(κ) = Σ|q| + κ Σ s|μ| + κ² Σ‖Θ‖`. Above
`1e-6` Eh per cell the first refuses as `NotImplemented` (the Ewald structure-factor route:
Yeh–Berkowitz, or a real 2D/1D Ewald sum) and the second as `InvalidInput`
naming the vacuum that would do. A charged cell is refused before the SCF — the
3D neutralising background would fill the vacuum, which is jellium-in-vacuum
and not a charged slab.

The gates are measurements, printed. A water monolayer swept over
`L = 8, 12, 16, 24, 40` bohr has residuals `5.74e-4 → 2.18e-8` against `E(40)`,
under the bound at every thickness (ratio 14.7, flat) and decaying at
`0.074, 0.079` against the leading in-plane exponential `e^{−2π·4/10} = 0.081`
— the exponential class, which `1/L²` or `1/L³` would fail. A chain over
`L = 16…80` follows `1/L⁴` (`r(40)/r(24) = 0.128` vs `0.123`). Both sweeps
first prove they are not vacuous: the slab's in-plane images shift the energy
by `1.47e-3` Eh against the isolated molecule. The sharpest gate runs two
different code paths on one physics — a `T T T` cell with a 200-bohr vacuum
against the same system declared `T T F` at 40 bohr — and they agree to
`5.2e-11` Eh, while `T T T` and `T T F` at the same 24 bohr differ by
`2.97e-6`, which is the interlayer coupling the bulk declaration keeps.

The polar-slab gate was calibrated rather than assumed. Fitting
`E(L) = E∞ + c/L + d/L²` over `L = 40, 60, 80, 120` recovers
`c = −2π M_⊥²/A` to 0.8% with AES off, where the model density is pure Mulliken
monopoles — sign, coefficient and identity confirmed. With AES on the fitted
coefficient is 0.837 of what the total cell dipole `Σ q r + Σ μ` predicts: the
periodic AES atomic-dipole channel does not carry the whole tin-foil surface
term the sum assumes, so the quoted number is an upper bound (1.19× on that
fixture), not the measured term. For a refusal gate that is the safe direction,
and the test asserts it in that direction — `2π M_⊥²/V ≥ |c|` — instead of
widening a tolerance. Deriving the AES surface term belongs to the same the Ewald structure-factor route
stage as the correction.

`--stress` on a slab is allowed and is the exact affine-strain derivative of
the energy computed (FD-gated to `1.1e-9` Eh/bohr³; forces to `6.1e-8`
Eh/bohr). It is not a full lattice property, and the report says so where the
number is read: the components along a vacuum axis are the affine virial there,
and `V` includes the vacuum, which rescales every component. What is refused is
treating a vacuum axis as a cell degree of freedom — `--cell-opt`, `--elastic`,
`--toec`, `--foec`, `--gruneisen` (strain response) — and `--nac`, because a slab's
non-analytic term vanishes linearly in `|q|` while the 3D dipole-dipole tensor
has a finite direction-dependent limit: the wrong limit, not a coarse one.
`--phonons` without `--nac` runs, on the same gated footing as the energy.

### Phonon polarization vectors

`phonon::dynmat::modes` returns `PhononMode { frequency_cm, eigenvector }` —
the complex mass-weighted polarization vector alongside each frequency — and
`frequencies_cm` is now a thin projection of it. One implementation rather than
two: the eigensolver produces the vectors anyway, so a second path would only
be somewhere for them to disagree. `PhononGridReport` and `PhononBandReport`
carry `eigenvectors[i][m]`, in the same order as `frequencies_cm[i]`.

The extraction follows from the real embedding `[[Re, −Im], [Im, Re]]` the
frequencies already used: a complex `v = x + iy` of `D(q)` appears there as the
real pair `(x, y)` and `(−y, x)` spanning one two-dimensional eigenspace, so a
single embedded vector carries the whole mode — top half `Re e`, bottom half
`Im e`. Fixing this exposed a latent fragility: the old code sorted the
eigenvalue vector alone and indexed the eigenvectors unsorted, which was
correct only while the solver happened to return ascending order. It now sorts
an index permutation, so values and vectors travel together; the frequencies
are unchanged bit for bit.

Two properties are documented on the type because neither is a defect and both
will otherwise be read as one: the overall phase is arbitrary (`e` and
`e^{iθ}e` are the same mode), and inside a degenerate multiplet only the span
is defined, so a degenerate set must be gated by projection and never by
comparing vectors one to one.

Three gates. The eigen-equation residual `‖D(q) e − λ e‖` is evaluated in
Complex arithmetic against the stored `real`/`imag` parts rather than against
the embedding the vectors came from — a swapped top/bottom half, a conjugated
imaginary part, or a vector paired with the wrong eigenvalue all leave the
vector normalized and the frequency real, and only the equation itself
notices. Orthonormality `⟨e_j, e_k⟩ = δ_jk`. And a physical identity rather
than a solver comparison: at `q = 0` the mass-weighted uniform translation
`e_{κβ} ∝ √m_κ δ_{βα}` must lie entirely in the acoustic span, stated as a
projection precisely because the acoustic modes are degenerate at zero. The
sweep runs `q = 0, 1/8, 1/4, 1/2` on a diatomic chain and asserts a genuinely
non-zero imaginary part at the two interior points: `q = 0` and the zone
boundary have phases `±1` and are structurally blind to a conjugation error,
which is the blind spot a Fourier-interpolation bug once shipped through here.

### The q-phased DFPT kernel: the q-phased response kernel `K_q` (Route B)

DFPT step 3. `dfpt::kernel_q` applies the self-consistent response kernel to a
q-modulated density image on the SCF's own k grid, and `dfpt::phased` is the
single owner of every `e^{±iq·T}` in the pipeline — row modulation, the
transposed partner, the column-cell phase of the AO map, and the fold to and
from the Bloch stack all live on `PhasedHomeRow` rather than being written out
four times. Every sector of the production Γ kernel is present (γ2, γ3
two-body and onsite, γ4, the first-order onsite switch, the repulsion charge
feedback, the D4 SCF charge channel, the periodic AES multipoles, and the
unified exchange with its MFX/BOCORR direct channel, OFX λ response and VSH
level shift); a sector that is on in the SCF options is on here, and a
configuration the stage does not own is a typed refusal rather than a zero.

Route B means the descriptor-space kernels are the *production supercell*
ones, phase-folded. The charge-sector Hessian `∂²E/∂q_s∂q_t` is extracted from
the production kernels by unit-shell-charge probes — they are shell-potential
maps of linear functionals of `δq`, so `nshell` probes recover the matrix
exactly, and a self-check against the production kernel on a random density is
a typed error if it does not agree. The exchange kernel keeps its intricate
onsite rules by calling the production helpers themselves on the home-cell
block. The one place the arithmetic genuinely differs is §3.1's split: the `S`
products run in complex Bloch space (`S(k+q)·X_q(k)·S(k)`) while the Hadamards
and onsite helpers stay in real space, so the `q = 0` agreement with
`cpscf_analytic_kernel_apply` is a rounding agreement and not bit-identity —
a complex GEMM cannot reproduce the real supercell product's accumulation
order. Measured 3.0e-17 on a scale of 1.03e-3, both in total and sector by
sector.

The other three gates: the phase-twist supercell identity at `q = ¼` on
`[4,1,1]` — applying the real supercell kernel to the real and imaginary parts
of the modulated supercell density separately and recombining, which is
legitimate only at the supercell level where the phase already sits in the
matrix — closes at 6.3e-17 absolute, 1.9e-14 relative, with the imaginary part
carrying 0.93 of the signal; self-adjointness of `D + K̃_q` in the signed
occupation metric is 1.4e-14 against `‖X‖‖Y‖ = 940` with positive curvature;
and real-linearity `K_q[iX] = i K_q[X]` holds exactly by construction, so its
non-vacuity is carried by the imaginary content of the probe instead. Nothing
is symmetrized or Hermitized anywhere.

`K_q` also states its own domain. A Hermitian perturbation's q-modulated
response lives in the complex-*symmetric* sector `b(−T)ᵀ = e^{−iq·T} b(T)`, and
because `D`, the Jacobi preconditioner and `K̃` all swap the two parities the
CG iterates stay there to round-off; the production kernels are defined on
symmetric densities, so `K_q` measures its input's q-symmetry defect and
refuses outside the sector.

One real defect surfaced, in a test rather than in the kernel. The gate
asserting that a real-phase `q` keeps a real probe real built its probe through
`q_partner` and demanded exact reality, but `e^{iπ}` in floating point is
`−1 + 1.22e-16 i`, so 1e-19 of rounding came along. The probe is now built from
the integer sign `(−1)^{2q·n}` with no trigonometry, and the gate additionally
asserts that the kernel's own trigonometric `e^{iq·T}` agrees with that sign to
1e-15 (0 at `q = 0`, 1.5e-18 relative at `q = ½`). No kernel code changed and
no tolerance was widened.

### The q-phased DFPT kernel the periodic open-shell response: `D(q)` with the `W(q)` metric term

DFPT steps 4–5 land. `dfpt::solve_q` drives the per-`(q, κ, β)` first-order
solve on the `(k+q, k)` Bloch stack; `dfpt::dynmat_q` assembles
`D(q) = E^{(āb)}_frozen + Σ_k tr[F^{(a)}_q(k)ᴴ P^b_q(k)] − Σ_k tr[S^{(a)}_q(k)ᴴ W^b_q(k)]`
with the energy-weighted
`W^b_q(k) = C(k+q)[U^b f ε(k) + f ε(k+q)(U^{(−q)}(k+q))ᴴ + f ε^b_q(k)]C(k)ᴴ`
of theory §5. The `−q` partner needs neither a second solve nor a
`C(−k) = conj(C(k))` gauge — `(U^{(−q)}(k+q))ᴴ` is the solver's antiresonant
block (`V_ov = −U^anti`, `V_oo = U_oo`), checked to `0.0` against
`QPairSystem::delta_density`; the `V(k) = U(−k−q)ᵀ` route would have been
gauge-dependent, since LAPACK promises no relation between `C(−k)` and
`conj(C(k))`.

Gates, none imposed: `q = 0` reduces to the Γ relaxed Hessian block at
1.03e-14 Eh/bohr² (theory §5's Scheme-A equivalence, an identity rather than a
tolerance); the supercell-folding cross gate closes at 4.81e-15 (`[2,1,1]`,
q = ½) and 2.53e-13 Eh/bohr² (`[4,1,1]`, q = ¼, phases ±i, imaginary part
2.6e-3 present in both routes) with 0.0000 cm⁻¹ frequency gaps on all six
branches; Hermiticity (1.7e-16) and time reversal `D(−q) = D(q)*` (6.9e-18,
q = ¾ and q = ¼ assembled independently) are asserted on the raw assembly; the
q = 0 acoustic sum rule removes 1.1e-9 Eh/bohr² and reports it. The
Hermiticity threshold is calibrated against the CG residual floor
(5.6e-14–1.4e-13 relative), leaving about six orders of headroom.

**Two corrections fell out of the first `q ≠ 0` solve this codebase has ever
run.** Theory §2's first-order right-hand side carries `ε` of the occupied
member of the band pair, so the antiresonant block takes `ε_m(k+q)` and not
`ε_n(k)`; §2 said the same equation holds on both blocks with no sign flips,
which is true of the operator and false of the multiplier. Two independent
checks fail on the flat reading: conjugating the antiresonant equation at Γ
reproduces the resonant one only with `ε_m`, and the right-hand side must be
symmetric under `k → −k−q` or `δP(U)` leaves the complex-symmetric sector and
the q-phased kernel refuses it mid-CG (measured relative defect 6.0e-1 at
q = ½). It could not surface earlier because the `q = 0` solver stores no
antiresonant block. Second: once that block exists the signed occupation
metric is indefinite, so the CG residual must be measured in the `|g|`-weighted
Euclidean norm — `√⟨r,r⟩_g` is a NaN. Both are now written into theory §2.

Scope stated rather than hidden: `E^{(āb)}_frozen` is still the supercell
frozen-`(P, W)` Hessian Fourier-transformed, as step 2 does for the
perturbation matrices, so the cross gate exercises the response legs — which is
where every phase lives — and not the frozen leg.

### The periodic Jet builder, `F^(ε)` and the six `U^ε`

- **The Jet matrix builder is periodic.** `SeededGeometry` carries the cell and
  Jet-valued image translations, so a strain seed deforms the images and a
  Cartesian seed does not. Two of the three missing matrix kinds landed:
  `MatrixKind::H0` — the per-image distance `δ = (r_l − r_r) − T` in the
  production operation order, a same-atom home pair short-circuiting to a
  constant `0` rather than `sqrt(0)`, and the home same-shell diagonal taking
  the CN-shifted shell level per the band builder's own rule — and
  `MatrixKind::AcpProjectorOverlap`. Nineteen gates: bit-identity against
  production, periodic fold values, periodic and molecular first derivatives,
  periodic second-derivative traces against the frozen-Hessian channels, the
  ACP second derivative against Richardson, and a strain seed reproducing the
  production strain routes.
- **The AES kind turned out to be the wrong shape, not merely missing.** The
  AES multipole interaction is an atom-multipole object — one energy plus
  `nat` charge, `3·nat` dipole and `9·nat` quadrupole potential Jets at fixed
  multipoles — not an `nao × nao` pair fold, so `MatrixKind::AesInteraction`
  now refuses with that explanation and points at `jet::builder::aes_interaction`,
  which is the API that fits. Forcing it into the matrix-kind mould would have
  produced a fold that nothing in production consumes. Periodic
  `MatrixKind::Moment` stays refused for the analogous reason recorded earlier:
  the AES moment blocks are built per pair at a pair-dependent gauge origin,
  two gauges at weight ½ per offsite pair, with their own image convention.
- **`F^(ε) = ∂F/∂ε|_P` exists at the matrix level** (`strain_fock_derivatives`),
  where before there was only the scalar virial `∂E/∂ε|_P`, and **the six `U^ε`
  solves run** (`strain_density_response`). The metric response is gated by an
  identity rather than a tolerance: `Tr(dP/dv_I · S) = −Tr(P · dS/dv_I)`, which
  is electron-count invariance under strain, holds to the CG tolerance.
- **`F^(ε)` refuses under default physics, by name**, because the AES sector is
  not covered — the refusal names the sector, the kernel that would cover it,
  and the stage (retiring the periodic finite-difference rows). It is analytic over the covered physics. This is the
  deliberate choice recorded when the stage opened: an `F^(ε)` spanning only
  the overlap-derived sectors yields a plausible, wrong `U^ε` and a plausible,
  wrong elastic tensor that passes every symmetry gate, so a partial tensor is
  never returned.
- **The next blocker is now named precisely.** `E^(εε)_frozen` (and its mixed
  sibling `E^(Rε)_frozen`) still refuse, and with them the analytic `Λ` and the
  analytic clamped-ion `C`: the Jet builder's strain seed is exact to order 1
  only. Its descriptor legs — the g-xTB and q-vSZP coordination numbers and the
  EEQ-BC basis charges — have first-order periodic strain tables; `d²CN/dε²`
  and `d²q_EEQ/dε²` exist in no table, and the periodic EEQ-BC assembly takes
  `f64` image translations. Every `|α| = 2` strain request is refused rather
  than approximated. That makes the remaining work concrete: the order-2 strain
  descriptor drivers (design §1.4(b)/(c)) and the periodic EEQ-BC second strain.

### CLI flag-combination matrix

`tests/cli_matrix.rs` now gates the command-line surface mechanically. All 90
flags the parser accepts are enumerated from `src/cli.rs` itself — the
`"--flag" =>` arms and the `print_usage` text — and classified in the test file
by arity, domain (any / molecular-only / periodic-only) and cost, with a test
that fails if the parser grows a flag the table does not carry or the help
advertises one the parser rejects. Every flag runs alone on four fixtures (H₂,
water, the CH₃ radical, a 7 Å two-atom cell) and every unordered pair runs
once: 3735 invocations in the default tier, 215 s, and 71 more in an
`#[ignore]`d heavy tier (287 s at 12 workers) for the seven multi-minute
drivers. Each run must exit 0 with a parseable, finite result or refuse with
the crate's own one-line reason drawn from a documented incompatibility list;
a panic, a backtrace hint, a silent non-zero exit, a timeout or an undocumented
reason fails — and so does a documented reason that nothing triggers any more,
so the list stays an accurate statement of which flags cannot combine rather than
a list of things that were once true.

Four defects that had reached users past a full unit-test suite now have named
regressions: a loose `--scf-density-tol` printing no energy at all, a
Fermi-smeared run exporting aufbau occupations, `--beta` printing a different
number than the library, and `--raman`'s help describing a route that had been
replaced. The `--beta` regression is an identity rather than a pinned literal —
it recomputes β through `response::static_hyperpolarizability` with exactly what
the CLI assembles by default and requires the printed components and the
selected `BetaRoute` to agree.

The last of those four was found by this matrix and fixed here. The `--raman`
help listed `--nn` among the analytic route's conditions under a sentence
promising a displaced-polarizability fallback "elsewhere" — but with `--nn`
there is no fallback: the CLI refuses, because the `d(shift)/dR` chain would be
missing on both routes. The new gate walks every branch of that sentence
(water → analytic with no fallback notice; open shell, `--efield` and `--alpb` →
the fallback, each matched against its own stated reason; `--nn` → the typed
refusal), and a `RegressionRun::refused()` helper keeps a refusal test from
passing on a panic.

The same matrix is run through the pip console script from a directory with no
checkout under it, no `data/parameters` and `GXTB_PARAMS` unset, and produces
the same 3735 outcomes invocation for invocation — the report diff is empty.
`cli_golden` is unchanged at 14/14: no golden case runs `--ir`/`--raman`/
`--hessian` on a molecule, so the Eckart-projection wording change touches no
recorded artifact.

### Third-party notices for the Rust dependency closure

- **The published artifacts were redistributing ~168 crates with no notice at
  all.** The `gxtb-rs` binary and the `gxtb_rs` extension module statically
  link their dependencies, so every wheel and every binary is a copy of a
  substantial portion of `faer`, `rayon`, `pyo3`, `numpy`, `serde`, `toml` and
  their transitive closure. MIT — the licence of most of that closure —
  requires that "the above copyright notice and this permission notice shall
  be included in all copies or substantial portions of the Software"; Apache-2.0
  §4 and the BSD licences say the same in their own words. The repository
  shipped `LICENSE` (its own GPL-3.0 text) and nothing else.
- New `THIRD_PARTY_NOTICES.md` reproduces those notices in full: 168 crates,
  77 distinct notice sets, grouped by identical text so a crate whose MIT
  copyright line differs is not folded into another's. It ships in the wheel
  (`license-files`, so it lands in `.dist-info/licenses/`) and in the sdist.
  Generated from the resolved graph by `scripts/gen_third_party_notices.py`,
  never by hand.
- **Correction, from an audit.** The sentence above was
  true only of a PEP 639-aware build backend, and `requires` said
  `maturin>=1.5`, which predates PEP 639: such a backend parses
  `license-files`, ignores it, and falls back to globbing `LICENSE*` /
  `COPYING*` / `NOTICE*` — none of which match `THIRD_PARTY_NOTICES.md`. A
  wheel built that way would have carried the 168 crates and none of their
  notices, and every gate would have stayed green, because the gates read the
  Repository and the obligation attaches to the artifact. The floor is now
  `maturin>=1.8`, pinned in one named constant that
  `the_build_backend_floor_can_honour_license_files` reads.
- **What the generator checks, rather than assumes.** It walks `cargo
  metadata` over normal and build edges — dev-only crates are not distributed
  and are excluded; build-time crates (proc macros, build scripts) are
  included and marked, because reproducing their notices costs nothing and
  deciding the question crate by crate does not. It then asks, per crate,
  whether the licences the manifest declares are actually carried by the files
  the files
  the tarball ships, matching on each licence's distinctive permission
  sentence rather than on a title — a stub that merely names a licence does
  not carry the grant. **Correction, from an audit**: as first written
  the fingerprints for Apache-2.0, MPL-2.0, CC0-1.0, BSL-1.0, NCSA and
  Unicode-3.0 were titles (`"apache license"`, `"mozilla public license"`,
  even bare `"unicode"`) — exactly the failure the paragraph claims to avoid,
  and the audit demonstrated it live: `shlex` ships a 565-byte
  `LICENSE-APACHE` that only points at a URL, and the generator judged
  Apache-2.0 covered by it. No notice was actually missing, because `shlex`
  is `MIT OR Apache-2.0` and does ship a real MIT file. The fingerprints are
  now the grant sentences themselves, matched against a whitespace-collapsed
  copy (every canonical grant is line-wrapped), `WITH` is treated as an and
  rather than a choice (`target-lexicon` is `Apache-2.0 WITH LLVM-exception`
  with no `OR` at all, and the old code printed a reassurance that its
  unfingerprinted ids were "choices only" without computing it), a real
  recursive-descent SPDX parser replaces the substring test for `OR`, and an
  undecidable id becomes an `Unresolved` row that fails the build. The
  generator gained a `--self-test` (9 checks) that the regeneration script
  runs first; the regenerated file is byte-identical to the committed one. For an `OR` expression, carrying any one alternative
  suffices. Where a declared licence has no text, the canonical text is
  supplied with the crate's manifest authors as the copyright holders and is
  labelled as canonical (15 crates).
- **Two things this found that an exact-name file scan would not.** `faer`
  declares MIT and ships no MIT file, but does ship the notices of the
  upstreams it vendors — Eigen (MPL-2.0), LAPACK (BSD) and SuiteSparse
  (BSD) — under `COPYING.EIGEN.MPL2`, `COPYING.LAPACK.BSD` and
  `COPYING.SUITE_SPARSE.*.BSD`. Those reach our binary, so they are reproduced
  too, and `faer` additionally gets the canonical MIT text. Every licence in
  the closure is GPL-3.0-compatible. Two copyleft licences appear and both
  are carried in full: Eigen's weak-copyleft MPL-2.0, reproduced through
  `faer`'s vendored `COPYING.EIGEN.MPL2`, and `LGPL-2.1-or-later`, which is
  one alternative of `r-efi`'s three-way choice whose MIT branch is what we
  take. (An earlier draft of this entry called LGPL "the only copyleft
  identifier" two sentences after naming MPL-2.0 itself.)
- `tests/attribution.rs` asks the general question instead of checking the
  crates that happened to be noticed: every `[[package]]` in `Cargo.lock`
  except the root must appear in the notices index (this crate declares no
  dev-dependencies, so that is exact); the file must carry real permission
  grants, not an index of SPDX identifiers; an "Unresolved" section — the
  generator's way of saying a human must decide — fails the build; and
  `pyproject.toml` must actually ship the file, because a notices file that
  stays in the repository does not discharge an obligation attached to the
  artifact. Four mutations were run — dropping a crate row, stripping the
  licence texts, introducing an unresolved crate, removing the file from
  `license-files` — each failing its own gate, with the suite green before
  and after.
- **Correction, from an audit.** That was reported here as "all five
  gates were mutation-checked", and it was not: the `license-files` mutation
  trips the first assertion of the wheel/sdist gate, so its second half — the
  sdist one — was never exercised, and it could not have failed anyway. It
  read `contains("path = ...format = \"sdist\"") || contains("THIRD_PARTY_NOTICES.md")`,
  whose second disjunct is implied by the `license-files` assertion eight
  lines above it — a tautology. It now parses the `[tool.maturin] include`
  array properly, has a parser self-test, and was mutation-proved: deleting
  either `format = "sdist"` entry fails it. The lesson is the one this file
  keeps relearning — a gate is worth what its mutation test proves, and "all
  N were checked" must mean N mutations, not N-1.
- Not addressed here, deliberately: the licensing of the data files under
  `data/parameters`. That is a separate question about parameter provenance
  and it remains open; the notices file and its gates say so explicitly rather
  than implying coverage they do not have.

### The strain frame, the analytic `S^(ε)`, and what still blocks analytic elastic constants

- **The Maxwell relation is now a two-route gate with its frame made explicit.**
  `∂(Vσ_ij)/∂R_κβ|_{cell fixed}` (a coordinate difference of the analytic
  stress) and `−∂F̃_κβ/∂ε_ij` (a strain difference of the AFFINE-frame force
  `F̃_κβ = Σ_γ (1+ε)_γβ F_κγ`) are compared to each other before either is
  compared to anything analytic, because a disagreement there is a frame bug,
  not a `Λ` bug. The two parameterisations differ by exactly `−δ_jβ F_κi`,
  which vanishes at equilibrium — so the fixture is deliberately pre-stressed
  and the gate asserts the frame term is non-vacuous (it prints `max |F|` and
  fails if the fixture cannot see the trap). `MixedDerivativeFrame` and
  `StrainBasis` (`CONV-VOIGT`, `voigt_strain_direction`) are the shared
  spellings; the Voigt weight of the correction follows the basis.
- **`S^(ε)` is analytic at the matrix level**: nine `∂S_Γ/∂ε_αβ` of the folded
  raw overlap, with both legs — the direct primitive one and the q-vSZP
  basis-coefficient chain (`dCN` + `dq_EEQ`). With the cold EEQ-BC basis the
  q-vSZP shells are a pure geometric functional, so this needs no converged
  density; the iterated-basis configuration is refused for the same reason
  `periodic_stress` refuses it (a cold rebuild would silently desynchronise
  from the converged basis). Gated against finite differences with a
  non-vacuity floor.
- **Internal strain and relaxed-ion elastic constants ship on the stress
  route** (`internal_strain_from_stress`, `force_strain_routes`,
  `relaxed_ion_elastic_constants`), each carrying `converged` + `warnings`
  from the solves behind it. Two complementary fixtures: rocksalt NaCl, where
  every atom sits on an inversion centre so the true `Λ` is exactly zero and
  `C^rel ≡ C^clamped` component by component — which turns the design §7
  `≤2e-5 Eh/bohr³` bound into a statement about the machinery (a transposed
  `Λ` index, a missing `1/V`, a surviving acoustic mode shows up against a
  Zero reference instead of hiding inside a finite one) — and a water cell
  where `Λ` is non-zero. Neither gate is sufficient alone.
- **Deferred with a typed refusal, deliberately, rather than shipped
  partially**: `strain_fock_derivatives` (`F^(ε)`), `analytic_internal_strain`
  and `analytic_clamped_ion_elastic_constants` return
  `NotImplemented { stage: "the periodic and strain Jet seeds periodic builder + retiring the periodic finite-difference rows …" }`. A `F^(ε)` covering
  only the overlap-derived sectors would produce a plausible, wrong `U^ε` and
  a plausible, wrong elastic tensor that passes every symmetry gate — which is
  why the partial tensor is not offered.
- **The blocker this pass identified, and it changes the dependency order**:
  the Jet matrix builder is MOLECULAR-ONLY (it refuses a cell by name), and
  `MatrixKind::{H0, AesInteraction, AcpProjectorOverlap}` are unimplemented
  even molecularly. So analytic `C` and `Λ` need a periodic seed for
  `jet::builder` plus those three kinds — the periodic and strain Jet seeds's genericisation of the periodic
  scalar layer is necessary but not sufficient. That work (call it the periodic Jet seed) is
  also the common prerequisite for retiring the periodic finite-difference rows, the retirement of the A-class periodic
  finite-difference Hessian rows.

### A compliance review: a loosely converged energy run no longer aborts

- Reproduced by the reviewer: `gxtb-rs --scf-density-tol 1e-3 data/water.xyz`
  (no `--molden`, no `--orbitals`) printed no energy at all — the Molden
  wiring called `orbital_report` unconditionally on the
  molecular path, and that function refused whenever the density rebuilt from
  the reported occupations differed from the SCF's by more than a fixed 1e-6.
  The deviation it measured was the SCF's own residual (the orbitals are
  eigenvectors of the stored Fock; the SCF density is the mixed one), which
  tracks whatever tolerance requested: 2.2e-9 at the default 2e-5
  RMS, 1.4e-6 at 1e-3, 7e-4 at 1e-2 — and the message named the electronic
  temperature of a `kt = 0` run.
- Fixed in three moves. (i) A density mismatch is a verdict on the report,
  not an error: `orbital_report` returns `converged = false`, the measured
  deviation, the tolerance it was judged against (`density_tolerance`, new
  field) and a warning naming both causes with the SCF residual first; the
  CLI prints it as `WARNING [orbitals] …` and still reports the energy and
  the frontier line. (ii) Refusal moved to where a wrong column does harm:
  `write_orbital_report_json` and the Molden writer refuse an unverified
  report (`OrbitalReport::density_verified`), before any file is created.
  (iii) The tolerance is the run's: new `orbital_report_for_run(state, kt,
  scf_density_tolerance)` judges against `max(1e-6, scf_density_tolerance)`
  (the Molden writer scales `MOLDEN_DENSITY_TOLERANCE` the same way from
  `options.scf.density_tolerance`), so a loose SCF exports and a filling
  mismatch at the default tolerance is still caught (8e-4 in the occupations
  at kt = 0.05 Eh against 2e-5). The CLI and the Python `write_molden` use
  the run-aware entry. Alongside: `OrbitalReport::converged` and
  `MoldenExport::converged` were hard-coded `true`; the former is now the
  density verdict, the latter the SCF's.
- Gates: `output::` 10/10 (the smeared-state test now asserts the report is
  Returned with `converged = false`, that the JSON export refuses it leaving
  no file, and that a tolerance of 1.0 accepts it — the trade made explicit);
  CLI at `--scf-density-tol 1e-3` and at 1e-2 prints the energy report with
  no warning; `--scf-density-tol 1e-3 --molden` writes the file; strict
  bit-parity 5/5.

### `unsafe` forbidden at the Cargo level

- User instruction. `src/lib.rs` has carried `#![forbid(unsafe_code)]` from
  the start, but a crate-root attribute governs one target: the library. The
  two binaries (`gxtb-rs`, `nn_train`), the examples and every integration
  test under `tests/` are separate crates that never saw it, and one
  `#![allow(unsafe_code)]` edit to `lib.rs` would have reopened the library
  as well. `Cargo.toml` now carries `[lints.rust] unsafe_code = "forbid"`,
  which cargo passes to rustc as `-F unsafe_code` for every target of the
  package; `forbid` cannot be relaxed from inside the source, so an
  `#[allow(unsafe_code)]` anywhere is itself a hard error. The `lib.rs`
  attribute stays as the line readers see first.
- `tests/unsafe_policy.rs` pins the manifest line (level must be `forbid`,
  not `deny`, which an in-source `allow` could override) and the `lib.rs`
  attribute, with a self-test that its tiny TOML reader cannot pass on a
  manifest that merely mentions the words. Verified by mutation in a scratch
  tree, never in the source tree: an `unsafe` block appended to
  `examples/scaling_probe.rs`, an `#![allow(unsafe_code)]` at the top of an
  integration test, an `unsafe fn` in the `nn_train` binary (checked with its `train` feature, without which cargo refuses the target before the lint runs) — each rejected
  by the compiler with the forbid diagnostic — and weakening the manifest to
  `"deny"` fails the policy test. `cargo check --release --all-targets` is
  clean on the unmutated tree, so no target in the package contained `unsafe`
  the attribute had been missing.
- Stated limit: dependencies compile with their own settings (`faer`,
  `rayon`, `pyo3`, `numpy` contain `unsafe` by necessity); auditing them is a
  separate tool's job (`cargo geiger` / `cargo deny`), not a manifest lint.

### Frequencies: rigid-body modes are projected out, not thresholded

- Normal modes no longer decide "this is a translation or a rotation" by testing
  whether a frequency is small. New `hessian::rigid_body` builds the Eckart
  subspace — translations `√m_i δ_αβ`, rotations `√m_i (ê_α × (R_i − R_cm))`
  about the centre of mass — orthonormalises it (Householder QR, `QᵀU = 0` to
  rounding), and diagonalises `H' = (1−P) A (1−P)` on the complement, so the
  rigid-body eigenvalues are exact `0.0` by construction and every remaining
  mode is a genuine vibration that is reported, imaginary ones included.
  `VibrationalMode::rigid_body` is the flag to filter on; counting the first
  six is the bug this replaces.
- The count is a rank question, not a threshold: `3 + rank(I)` — six
  nonlinear, five linear, three for a single atom, and three at Γ under PBC,
  where rigid rotation is not a symmetry at all (`rotations_available =
  false`, decided on symmetry, not rank). The rank is decided among the three
  principal moments with the cut `I_k > I_max·(N+8)·ε` (a single SVD of the
  3N×6 generators would compare `√amu` against `√amu·bohr` and make the answer
  depend on the length unit), and `RigidBodySubspace::rank_gap` reports
  `σ(kept)/σ(dropped)` so the decision is auditable: ∞ on every fixture here
  (water 6, CO 5 with third moment exactly 0, CO₂ 5, Ne/Ar 3, HF-in-a-cell 3 —
  the same HF without a cell gives 5), since the dropped moment is exactly zero.
- `RigidBodyProjection` reports what was removed and how well: `‖PAP‖_F` split
  into its translational (pure numerical error) and rotational (mostly residual
  gradient) blocks, the measured `max_k‖H' u_k‖_∞` (1.6e-17 water, 1.4e-17
  CO, 0 Ne against a derived `64·n·ε·‖A‖` floor), the Cartesian Hessian's
  translational sum rule, and the coupling block `‖(1−P)AP‖_F`, which by
  Weyl's inequality `|λ_k(A) − λ_k(blockdiag)| ≤ ‖(1−P)AP‖₂` bounds how far
  projecting can move any genuine frequency (a planted rank-one coupling
  `c(urᵀ + ruᵀ)` is recovered as exactly `|c| = 2.000000e-2`). The UNPROJECTED
  spectrum stays available as a diagnostic (`vibrational_analysis_with_hessian_treated`,
  `mass_weighted_frequencies_with` with `RigidBodyTreatment::Keep`) because
  `‖PAP‖` is only interpretable against it; that route reports `rigid_body:
  false` throughout, since it cannot tell.
- Why it matters, measured on water: at a relaxed geometry (gradient RMS
  4.5e-8) the raw rotations sit at 0.7–1.3 cm⁻¹ and a "smallest six" rule is
  accidentally right, but at an ordinary supplied geometry the same rotations
  are at 798/869/970 cm⁻¹ (CO: 144.6 cm⁻¹) — contamination is `O(gradient)`,
  so a threshold rule is wrong exactly where it is needed. With an 8 cm⁻¹
  vibration and a −350 cm⁻¹ imaginary mode planted there, the abolished rule
  keeps {868.81, 970.00, 2872.08} — it loses the soft real mode, loses the
  imaginary one, and promotes two rotations — while the projection returns
  all three vibrations exactly. Genuine frequencies do not move: 0.0000 cm⁻¹
  change (1602.82 / 3616.82 / 3673.08 both ways) against a measured Hessian
  noise of 0.0469 cm⁻¹ (analytic vs numerical engine, same geometry) and a
  0.0002 cm⁻¹ Weyl bound from the measured coupling block 1.9e-8; at the
  unrelaxed parity geometry the change is 0.51 cm⁻¹ with coupling 5.6e-3 —
  that is the Eckart correction, printed rather than gated.
- IR intensities and Raman activities are contracted from the projected
  eigenvectors and gated against a recomputation from the returned tensors
  (0.000e0 km/mol, 0.000e0 Å⁴/amu). `anharmonic::harmonic_reference` filters on
  the projection's flag; its `minimum_frequency_cm` survives as what it always
  should have been — a VPT2 divide-by-ω guard on genuine modes;
  `gruneisen::ACOUSTIC_SKIP_CM` likewise is re-documented as a divergence
  guard, not a classification. The periodic route imposes the acoustic sum
  rule on the force constants explicitly (`apply_acoustic_sum_rule_reported`,
  residual measured before and after, a 1e-3 residual producing a warning in
  the returned `warnings` while the acoustic modes stay bitwise `0.0`), and
  the Γ Hessian projection is gated to agree with it. No consumer re-derives
  "the first six" (`skip(6)`/`take(6)`/`[6..]` swept across `src/` and
  `tests/`). One such rule in `cli.rs` (`write_vibrational_spectrum` dropping
  sticks below 30 cm⁻¹) is fixed in the same change.
- Python: `vibrational_spectra` returns `rigid_body` (per-mode bool),
  `rigid_body_rank`, `rigid_body_rank_gap`, `projected_norm`, `coupling_norm`
  and `hessian_asr_residual`; the `frequencies` docstrings on all three
  surfaces no longer say "the ~6 near-zero entries".
- Gates: `cargo test --release --lib -- vibrational hessian:: phonon::
  anharmonic::` 220/220 (4 ignored), `pbc_hessian` + `edge_cases` 12/12,
  strict bit-parity 5/5, rustdoc `-D warnings` clean.

### The periodic electric-field response: PBC electric field through d/dk — ε∞, Born charges, Berry reference

`src/dfpt/{dk_sternheimer,field,berry}.rs` + k-stacked `Density`/`delta_density`
in `response/solver.rs`. The uniform field enters as the Bloch matrix element
`Ω(k) = CᴴX(k)C + iU^{k}` with the ket-cell position operator `X` (`CONV-POS`,
exact identity `∂_kS = i(Xᴴ−X)`, gated at 4.9e-15 — the Peierls `S·diag(R)`
misses it by 7.3) and the parallel-transport rotation; Hermiticity of `Ω`
(9.5e-13) and representative independence (ε∞ 4e-14, Z* 2e-15) pin its two
signs, and `s_F` is read off the production field Fock in the big-box limit.
The response runs on the full BvK k grid at once with the production Γ kernel
folded through `b(T) = Σ_k e^{−ik·T}δP(k)` (reality asserted, 1e-13);
tin-foil is certified in the SCF Fock, the kernel object and the field
operator by one `TinFoilCertificate`, so `G = 0` cannot be dropped on one
half of the self-consistent response and kept on the other. Outputs:
`ε∞ = 1 + 4πα^cell/V` (NaCl 12.04, Si 11.15 on the `[3,1,1]` fixture grid,
whose anisotropy the off-diagonals carry; big-box water `α_cell` → molecular
α to 7.7e-4) and `Z*` by the 3N displacement route (`Z* = Zδ −
f[⟨Ω,U^{(u)}⟩ − metric + frozen] − AES`, derivation in the module docs; the
3-solve interchange route that the reference implementation shipped and
withdrew is not shipped here), cross-gated against a Wilson-loop Berry
polarization with branch tracking: LiH chain Δ 4.6e-5 e, NaCl `Z*(Na)` 1.43
with ASR 4e-8 (closed-form part alone 1.03 — the response carries 0.40 e),
big-box APT 1.8e-4 e after `1/L³` extrapolation (ratio 2.83 vs 2.92).
**The homonuclear H4 falsifier** (true `Z*` zero only by cancellation of a
0.2 e response, so a response-free implementation cannot pass its ASR) first
Failed its N=4→6 drift bound at 3.3e-3 e. The size sweep settled it as a
convergence artefact rather than a defect, measured not argued: drifts
3.31e-3 → 1.80e-4 → 9.2e-6 e for N = 4→6→8→10, ratios 18.4 then 19.6 on
every atom (an algebraic tail gives ≤ 2.9; this is geometric convergence of
a trapezoidal sum, gap 0.371 Eh, ξ ≈ 5.9 bohr), each atom walking toward the
Berry `1/N²` limit at that one rate, with `Z*(N=8) − limit` equal to the
predicted tail `drift/(ratio−1) ≈ 1e-5`. The test now asserts the law
(drift-ratio ≥ 4) instead of assuming a fixed N, keeps the unchanged 5e-4
drift bound on 6→8 and the unchanged 1e-4 Berry agreement on N=8 (worst
1.06e-5 e); `falsifier_size_sweep` is the `#[ignore]` diagnostic. No
tolerance was widened; no physics code changed for it. Provenance under PBC
with AES active is `FiniteDifference` (the periodic AES F_R `F_R` rows, step 1e-3 — the
5.6e-7 LiH ASR residual is that truncation) until the finite-difference row retirement; open-shell k-stack
(the periodic open-shell response), q≠0 field (the q-phased kernel and incommensurate q), fractional occupation and time-reversal-reduced
grids (the operator is odd in k) are typed refusals. What periodic β/γ still
need on top: `U^{(FF)}` pair solves on the k-stack, the field derivative of
`Ω` itself (a `∂_k U^F` Sternheimer), supercell-folded third/fourth kernels
and the periodic 2n+1/2n+2 assembly. Gates: `cargo test --lib dfpt::` 20/20
(3 ignored), rustdoc `-D warnings` clean after two link fixes, bit-parity
5/5, `pbc_forces_stress`+`pbc_kscf` 29/29.

### Molden export writes the dynamic q-vSZP basis; orbital output

The q-vSZP contraction is a function of the converged charges and coordination
numbers, so a Molden file whose `[GTO]` block came from the parameter table —
or from the EEQ-BC first guess while the outer q-vSZP loop iterated — describes
a wavefunction that was never computed, and no self-consistency check notices:
`CᵀSC = I`, the density, Mulliken and the dipole are all green either way.
`write_molden_wavefunction_from_state` rebuilds the `[GTO]` block from the
converged state's own `basis_q_input`/`basis_cn_input` and proves it by
re-contracting the primitives it just wrote, building `S` from them and
comparing entrywise against the production overlap: water gives
max |ΔS| = 1.1e-16 for the dynamic basis against 1.4e-1 for the static
parameter table and 3.6e-2 for the first-guess basis under an iterating outer
loop, so the gate discriminates rather than merely passing. The stateless
`write_molden_wavefunction` keeps working and refuses those runs instead of
writing them; a refused export is deleted, never left on disk. The written
spherical order and signs are pinned against the solid-harmonic polynomials the
`[5D]`/`[7F]`/`[9G]` sequence names — transcribed from the format spec, not
from our own tables — and the `Ene`/`Occup`/coefficient correspondence is
checked by reading the file back and recomputing each column's Rayleigh
quotient (worst 1.5e-13 Eh). GTO remains the only and the default format;
there is no STO path to demote.

New `output::orbitals::orbital_report(state, kt)` returns energies,
occupations, coefficients, per-channel HOMO/LUMO/gap/Fermi level and the
electron count at the run's own electronic temperature, with
`write_orbital_report_json` for the file. `orbital_analysis` fills aufbau
whatever the temperature, and an aufbau `Occup` column on a Fermi-smeared SCF
carries the right electron count — to 1.6e-14, which is why no count check
ever caught it — while describing a different density: at `--etemp 20000` the
occupations were off by 4.3e-3 and at 40000 by 9.6e-2.

`--molden`, `--orbitals`, `--orbitals-save` and the Python `write_molden` now
take the state route, so a smeared run exports correctly instead of writing
aufbau occupations, and the CLI names the basis it used. The printed line
deliberately omits the measured deviation, which is parallel-reduction noise
at 1e-16: the export refuses rather than writing an unverified basis, so
success is the proof, and the number is printed only above 1e-12 where it
would be worth a reader's attention. The exported `water.molden` is unchanged
byte for byte; only the stdout line moved.

### ASE `results` namespace, `GXTB_PARAMS`, distribution name

- **Fatal, user-reported: a CLI/ASE geometry optimisation raised at its last
  step.** The convergence report was being recorded as
  `calc.results["warnings"]` / `calc.results["converged"]` (as the design §11c
  brief said to). `results` is a namespace ASE owns with a fixed vocabulary
  (`ase.calculators.calculator.all_properties`): every single-point test
  passes, and then `SinglePointCalculator(atoms, **calc.results)` — which
  trajectory writing, result copying and "save the optimised structure" all do
  at the end of a run — raises on the foreign key. The report now lives on the
  calculator as `calc.warnings` / `calc.converged` (reset at the top of every
  `calculate()`), `results` holds ASE properties only, and two regression
  gates pin it: `test_calc_results_holds_only_ase_properties` (`results ⊆
  all_properties` and the `SinglePointCalculator` round trip) and
  `test_an_optimisation_can_write_and_reread_its_trajectory`. design §11c
  carries the correction. Lesson recorded there: never put a private key in a
  namespace a framework owns — diagnostics go on your own attribute.
- The CLI never read `GXTB_PARAMS`, so the pip-installed `gxtb-rs` failed
  from any directory that did not happen to contain `data/parameters`.
  Resolution is now `--params` → `$GXTB_PARAMS` → CWD-relative default, the
  help text says so, and the CLI-parity pytest passes the variable to both
  subprocesses (`CLI_ENV`) so it no longer depends on the working directory.
- The three names are now what the README promises and tests enforce:
  distribution `gxtb-rs-python`, import `gxtb_rs`, console script `gxtb-rs`
  (`test_the_three_names_are_what_the_documentation_promises`,
  `test_no_source_advertises_a_different_distribution` — the latter excludes
  its own file, which is where the first draft matched itself). The
  ASE-missing hint says `pip install 'gxtb-rs-python[ase]'`.

### `HessianReport`, stage-named refusals, FD provenance on frozen rows

- `hessian::HessianReport { cartesian, converged, warnings }` from
  `analytic_hessian_report` / `numerical::numerical_hessian_report`;
  `analytic_hessian` / `numerical_hessian` stay as matrix-only wrappers.
  `vibrational_analysis_from_hessian_report` consumes it, which retires the
  `line.contains("[cpscf]")` string grep `vibrational.rs` had been using to
  recover a verdict the Hessian had already computed and thrown away.
 The numerical engine's `converged` is the and over
  its `6N` displaced SCFs.
- A compliance review: refusals that named no roadmap stage are now typed
  `NotImplemented { feature, stage }` — the triplet and open-shell excited-state
  gradients in `response/gradient.rs` (the excited-state Hessian), `--anharm` with ALPB in
  `anharmonic/mod.rs` (the generic solvation value paths, the ALPB analytic row retirement that removes the FD rows
  the refusal exists for). A source-text scan in `error.rs` (the `kink_audit`
  `SOURCES` idiom, three constructor shapes) asserts every `NotImplemented` in
  the crate carries a stage literal that matches a known pattern, so a
  free-form refusal cannot be added without failing the build. The DC
  periodic refusal stays `InvalidInput` deliberately: DC-periodic (plan the periodic torus partition)
  has no stage in the design order yet.
- A compliance review: `FrozenTermStatus` carries `provenance:
  Provenance` orthogonal to `state`, so a periodic semi-analytic FdRow is
  `WiredByConstruction` and `FiniteDifference { step }` at the type level
  instead of in prose; a strict "fully analytic" consumer filters on the field
  rather than parsing `note`. This is the precondition retiring the periodic finite-difference rows retires against.
- Gates: hessian / vibrational / response suites green after the change
  (191/191 in the affected modules), strict bit-parity 5/5.

### An audit patches; CRLF normalisation

- `registry.rs`: the `HCHANNEL` source scrape is bounded on both sides by the
  next top-level function (`restricted_h_trilinear`), not by the test module —
  a marker drifting into a neighbouring function or a doc comment marked no
  channel branch and passed the one-sided bound.
- `fourth_kernel.rs`: the `h[D,D,D]` vs `d/dP g[D,D]` step sweep asserts real
  decay on the first ratio and that the best error is not a step-independent
  plateau — the shape a missing channel takes, which a "small enough" check
  cannot tell from round-off.
- `assembly_2np1.rs`: a `debug_assert!` on a production path became a typed
  `InvalidInput` (a release build lets a re-slotted assembly through
  silently). `third_derivative.rs`: a silent skip when the unified-exchange
  kernel inputs were absent became a typed refusal, with a
  `unified_exchange_kernel_inputs` probe so the exchange leg cannot vanish
  unnoticed. `assembly_2np2.rs`: six helpers imported instead of re-declared.
- `--beta` help wording from the audit. Three sources that were still CRLF
  (`formula/charge.rs`, `formula/diatomic.rs`, `integrals/term_parameters.rs`)
  normalised to LF under the new `.gitattributes` (`* text=auto eol=lf`);
  `git diff --ignore-cr-at-eol` shows zero content lines for them.

### The Jet derivative engine the periodic and strain Jet seeds: lattice, Ewald, finite-q Ewald and softmin through Jets

`periodic::lattice` (`dot`/`cross`/`det`/`reciprocal`/fractional↔Cartesian
rows/`translation_rows`/`softmin_weights`/`softmin_images{,_window}`),
`periodic::ewald` (`EwaldSummationT<T>` with `lift`, `ReciprocalPhase::phase`),
`periodic::ewald_q` (`EwaldQT<T>`, `images_for`, `lift`) and the softmin pair
kernel value (`softmin_pair_kernel_value<T>`) are `Scalar`-generic; the f64
instantiation is the production path. Strain enters through the design §1.4(e)
seed (`r(ε) = (1+ε)r⁰`, `A(ε) = A⁰(1+ε)ᵀ`, `V(ε) = V⁰ det(1+ε)`, reciprocal
rows `(1+ε)^{-T}b⁰`) with a fixed α and a fixed image / G set, the same
convention the production stress already uses. `jet::periodic_slice` holds 20
gates, named for what they pin: gate1 bit identity of the lattice bodies, both
Ewald kernels and the finite-q kernel against the verbatim `mod legacy`;
gate2 Cartesian orders 1–3, strain first derivatives, the softmin second
derivative and the energy strain derivative against the hand-written routes
and the production stress (≤1e-12); gate3 Cartesian orders 3–4 and the second
strain derivative against Richardson with the [3.5, 4.5] ratio window; gate4
α invariance of the energy, its derivatives, and the finite-q kernel's real
And imaginary parts (a check of the energy alone does not see a sign error in the
fourth digit of `Im Φ_q`);
gate5 mixed second derivatives against two one-sided routes and rigid-rotation
invariance of the energy; gate6 mixed subsets against the nested-dual cross
engine; gate7 the reciprocal phase `G·r` is exactly strain-invariant under a
pure-strain seed but not under a mixed `(R, ε)` seed (design §1.4(e), now
a test rather than a sentence); gate8 the softmin `best` shift cancels in the
normalisation; gate9 softmin stays smooth across a wrap event; gate10/11 the
analytic lattice strain derivatives and the finite-q gradient with per-order
Hermiticity. This is the Jet layer §7 strain response (strain response) builds on.

### The Jet derivative engine the Jet matrix builder: Jet-valued matrix builder

`jet::builder` implements design §1.5: `JetDirections` (≤6 directions, order),
`SeededGeometry<J>` / `ShellCoefficients<J>` (positions, lattice, images, CN,
EEQ charges and q-vSZP coefficients as Jets), `MatrixKind`,
`JetElementBuilder`, `MaterializeMask`, `JetMatrixSet` / `JetTraceSet`,
`materialize` (|α| ≤ 2 only, a typed refusal above that which names the rule)
and `contract` (|α| ∈ {3, 4} streamed against `P`, `W` and their first-order
partners, never materialised), plus `CartesianOverlapSeed`. `Jet::taylor` and
`taylor_coefficients` are `pub(crate)` now: the only
public exit is `derivative(α) = α!·c_α`, `Coefficient` has a `Derivative`
constructor and deliberately no `Taylor` counterpart, so an assembly layer
cannot read a raw Taylor coefficient and re-introduce the a=b factor-of-two.
`response::perturbation` gained `JetFrozenAdapter` (a `FrozenJet` over the
builder) and `MixedFieldGeometry`; the `NotImplemented { stage: "second-order frozen Jet Fock" }`
refusals now sit only on the directions nuclear frozen-Fock derivatives still owns. Eleven gates in
`jet::builder::tests`: the f64 instantiation is bit-identical to production
(gate0a) and the Jet value component reproduces the production matrices
(gate0b); first derivatives against `overlap_derivatives` (gate1); second-
derivative traces `Tr(P ∂²S)` / `Tr(W ∂²S)` against the frozen-Hessian
overlap channel, raw and scaled (gate2/3); `materialize` refuses high
degrees and says which rule, `contract` reproduces materialise-then-trace,
and the streamed third and fourth orders match Richardson (gate4/4c);
unimplemented directions and kinds are typed refusals (gate5); the public
exit is derivative-normalised (gate6); the moment first derivative matches
the production block (gate7). The compile-time delta against the design §1.7
+25% ceiling was not re-measured after the generic overlap value path's +7.0% and is owed at the next
`--timings` pass.

### Raman fallback: the convergence verdict of the displaced solves

- A compliance review: the geometry-difference `dα/dR` route discarded the
  convergence of all `2·3N` displaced CPHF solves — it took `.tensor` and
  dropped `.converged` / `.warnings` — so `VibrationalAnalysis.converged`
  could be `true` with `6N` unconverged solves behind the tensor (the open
  shell, finite field and solvated Raman paths). Worse, those warnings were
  structurally uncapturable: the displaced solves run under `par_iter` and
  each emits on its own rayon worker, while `warning_sink::capture` is
  thread-local, so a capture around the call would collect nothing while the
  lines still reached stdout. New
  `dalpha_from_displaced_polarizabilities_reported` returns
  `DisplacedPolarizabilityDerivatives { dalpha_dr, converged, warnings,
  max_cg_residual }` built from the returned `Polarizability` values rather
  than from the sink, which is immune to the thread problem; the old name
  stays as a thin, documented wrapper for the tensor-only cross gates.
- `--beta` / `--beta-step` help no longer describes the field-difference route
  as the only one, and no longer asserts that the analytic `2n+1` assembly
  "is not implemented" — it has been the production default since the previous
  commit.

### The 2n+1/2n+2 assembly analytic γ: analytic γ (second hyperpolarizability) via 2n+2

New `response::{fourth_kernel, assembly_2np2, second_hyperpolarizability}`. `h = ∂³F/∂P³`
is native-trilinear over exactly the registry set `{density_polynomial_degree ≥ 4} ∪ {None}`
= `{charge.fourth, charge.first_onsite, dispersion.d4_scf}`; γ3/τ3 and the whole exchange
family are degree 3 and are proven zero by the degree argument, enforced by the new
`HCHANNEL` source scrape in `integrals::registry` (three-way: markers == literal list ==
registry set). The two non-polynomial fourth derivatives come from a single `Jet1x4`
evaluation of the S3-genericised production value paths (`first_order_switch`,
`d4srev_pairwise_reference_weight_values`) instead of hand-written `*_fourths` routines —
the same Jet reproduces the hand-written orders 1–3 to 5.6e-16 (switch) and 3.6e-15 (D4
weight). `assembly_2np2::fourth_derivative` implements theory §6 verbatim: the `|Λ| = 0`
Faà di Bruno line (`h[P^a,P^b,P^c,P^d]` + `Σ₆ ⟨P_UU, g⟩` + `Σ₃ ⟨P_UU, K[P_UU]⟩`) plus
`Σ₃ ρ^{(cd)}(x^{(ab)})` on the full variational variable `x = (U_{·o}, fε_o)`; every
`|Λ| ≥ 1` term and the entire constraint side are proven zeros for `(F,F,F,F)`, and a
non-field tuple is a typed `NotImplemented{stage:"second-order frozen Jet Fock"}`. `static_second_hyperpolarizability`
buys the whole 3⁴ tensor with 9 solves (3 `U^F` + 6 `U^{(FF)}`, `GAMMA.solve_count(n) = 9`
for any n) and refuses inapplicable configurations by stage — there is no finite-difference
fallback at fourth order. Gates: γ vs the field difference of the analytic β rel 6.578e-5
(water) / 1.728e-4 (H2S) with step-halving ratio 4.00 on both; γ_zzzz vs the Richardson-
arbitrated 4th central energy difference rel 9.601e-6 / 7.359e-5 (ratios 4.105 / 3.793);
Kleinman asymmetry 5.237e-16 / 1.070e-11 and pairing identity ρ^{(cd)}(x^{(ab)}) =
ρ^{(ab)}(x^{(cd)}) 2.683e-16 / 1.256e-11, both on a NON-symmetrically built tensor;
`U_vv := 0` invariance exactly 0.0 (bit-identical, with a non-vacuity assert that the
gauge noise reached the legs); `h` vs the density derivative of the production
`restricted_g_matrix` best 6.7e-10 relative (step-swept, round-off floor reported); the
exact trilinear polarization identity ~1e-15 relative per channel; ρ against
`assembly_2np1::third_derivative` on a variation leg 4.441e-16. Water γ_zzzz +2.018288e1,
γ_∥ +4.284554e0; H2S γ_zzzz −3.202587e2, γ_∥ −4.393297e2. Theory §6.1 was independently
re-derived during implementation and is confirmed correct. Strict bit-parity 5/5, no
existing number moved.

### Analytic β for open shell, solvation, finite field and NN

`static_hyperpolarizability` now takes the symmetric `2n+1` route for every
molecular input. The refusal set of `analytic_beta_applies` drops from five rows
to one — a periodic cell (the periodic electric-field response, design §6 (the periodic electric-field response)). **Open shell** is delivered
by `response::third_derivative::{unrestricted_g_matrix, unrestricted_g_bilinear}`
(the spin-resolved third-order kernel `∂²F_σ/∂P_τ∂P_υ` in closed form) and
`response::assembly_2np1::third_derivative_unrestricted` (theory §4 summed over
the two block-diagonal spin channels), still on three first-order field legs —
no `U^{(FF)}`, so the refused open-shell second-order field response is not on the
path. The kernel reduces channel by channel: the charge family and D4 fold into
the total direction and are spin-free; `E_spin = ½mᵀWm` is exactly quadratic so
the spin channel's third derivative is identically zero; the unified exchange
follows from the same affine-λ and pure-quadratic-VSH identities the restricted
build uses, polarized per spin with a shared λ-response block. **Implicit
solvation** (ALPB and CPCM-X) needed no new code: `G_solv = ½qᵀKq` with a
geometry-only `K` has no `∂³E/∂q³` channel, and the solvation potential was
already in the CPHF kernel through `SolvationState::charge_potential`. **A finite
applied field** works at the field-converged reference because the field operator
is linear in `F` and `P`-independent. **`--nn`** works because `Δp` is a pure
function of `(Z, R)` — `NnModel::forward` never sees a field — so `∂Δp/∂F ≡ 0`
and there is no chain to add. Every newly admitted configuration is gated against
the field-difference route with design §15(b) Richardson arbitration over a
`2h → h → h/2` sweep: both consecutive step-halving ratios inside `[3.5, 4.5]`
and the end-to-end `×4 ⇒ ×16` inside `[12.25, 20.25]` — measured 4.00/4.00 and
15.99–16.01 on all eight fixtures. Open-shell Kleinman asymmetry is 1.2e-17
(CH₃) and 1.9e-16 (NH₂) on a non-symmetrically built tensor; the unrestricted
path fed `P^α = P^β = P/2` reproduces the closed-shell tensor to 3.4e-16
relative. `unrestricted_g_matrix` sits below the roundoff floor of a second
central difference of the production per-spin Fock (best 1.3e-9 relative).
Closed-shell β is unchanged (water `β_zzz = −6.991214527`, H₂S `+35.53681056`).
**One negative result is gated**: on an orbitally degenerate open shell (no, ²Π)
the field-difference route is not a valid reference — the displaced SCFs land on
different symmetry-broken branches (`α_xx`/`α_yy` swap between `±h`), giving FD
`β_zxx = −4.2e2` against the analytic `−3.2` and an FD Kleinman asymmetry of
0.996 against the analytic 6.1e-17. Also: `Provenance::from_convergence_with`
makes design §2.2's "one mapping site" claim true, the truncation-attribution gate
is arbitrated rather than bounded by a factor of 2, and the closed-shell
cross-check is tightened to design §13's 1e-4.

### Surface parity closed

- **The Rust registry is now the single source of truth for all three
  surfaces** (design §11c, a compliance review + an audit).
  `gxtb_rs.feature_registry()` (a new `#[pyfunction]`, typed in the stub and
  registered as the `feature-registry` feature; `GxTB.feature_registry()` on
  the ASE side) returns the `FeatureSpec` rows verbatim, and `python/tests`
  iterates them instead of the hand-kept name lists that the surface-wiring backlog left behind —
  a feature added to `src/features.rs` is now covered on Python and ASE by
  construction. New rows: `feature-registry`, `cli` (`cli_main`, L8; ASE has
  no argv surface, recorded in `features::non_ase_features()` with the
  reason), `analytic-raman` (the 2n+1 assembly's 9-solve `dα/dR`, Wired through `ir-raman`'s
  surfaces) and `third-derivative-2n1` (`NotWired`: the 2n+1 assembler takes
  three arbitrary perturbation legs and is not an observable; the observables
  it backs are wired). NotWired census 1 → 2, both stated.
- **Surface parity extended from 5 assertions to every Wired feature**
  (`python/tests/test_surface_parity.py`): 32 of the 37 Wired ids have a
  native-vs-ASE numeric assertion at rtol 1e-10 above a per-array cancellation
  floor, the remaining 5 are `@slow` (`toec`, `foec`, `cubic-fc`, `gruneisen`)
  or have no numeric surface (`cli`, pinned by the CLI goldens instead);
  `test_every_wired_feature_is_claimed` fails if a new Wired feature is in
  neither list. Because ASE is eV/Å and the native API Hartree/Bohr, each
  assertion also pins the conversion.
- **design §2.2 convergence reporting now reaches Python and ASE.**
  `polarizability`, `hessian`, `frequencies`, `vibrational_spectra`,
  `hyperpolarizability`, `excitations`, `anharmonic` and `response_derivatives`
  ran the response solvers and returned their numbers with the `converged`
  flag and the `WARNING [cpscf]` lines dropped — an unconverged CPSCF was
  indistinguishable from a converged one on both surfaces. A shared
  `set_solve_report` in `src/python.rs` now puts `converged` / `max_residual` /
  `warnings` on every dict result (merged into the feature `ReportLog`, never
  replacing it) and raises each line as a real Python `UserWarning`, which is
  the only channel the array-returning `hessian`/`frequencies` have; the ASE
  calculator recorded them in `calc.results["warnings"]` / `["converged"]` and
  re-emits them — Superseded by the entry above: `results` is a
  namespace ASE owns, and that key broke every optimisation at its last step;
  the report now lives on `calc.warnings` / `calc.converged`. Three `gxtb_native` wrappers were rebuilding their result
  dicts field by field and silently dropping the new keys; they now carry them.
  The mandated artificial-non-convergence gate exists at the end of both
  surfaces (`python/tests/test_convergence_report.py`, `response_max_iterations
  = 1`), mirroring `response::polarizability`'s Rust gate.
- **CLI output is a checked-in golden** (`tests/cli_golden.rs`): The surface-wiring backlog's
  hand-run 25-artifact before/after diff became 13 cases / 24 artifacts under
  `tests/cli_golden/`, compared as (a) an exact line skeleton — Warning text,
  units, headers, column order — and (b) the numbers to rtol 1e-8 above a
  per-line cancellation floor, because a printed `-5.42e-17` beside `1e-3`
  entries is a parallel-reduction sign flip, not a regression. Eight cases run
  by default (~50 s); the phonon, Grüneisen, cubic-FC, TOEC and FOEC stencils
  are `#[ignore]`d with their measured cost. Regeneration is `GXTB_CLI_GOLDEN=
  regen` only.
- **`python/tests` is inside the standard gate**: `scripts/check.sh`
  gained a pytest stage that runs `maturin develop --release` + `pytest
  python/tests -q` when `GXTB_PYTEST_VENV` names a venv with maturin, with the
  exit code captured and a passed-count floor of 40 — and prints an explicit
  `pytest stage SKIPPED (...)` line otherwise. It exports `GXTB_RS_BIN` to the
  release binary, so the CLI cross-checks in that suite stop being skipped.
- **an audit**: `get_excitations`, `get_polarizability`,
  `get_vibrational_spectra`, `get_hessian`, `get_frequencies` — and
  `get_orbitals`, the same bug — accepted a periodic `Atoms` and silently
  dropped the cell, returning the isolated fragment's answer under the
  periodic system's name. All six now go through `_molecular_arrays` and raise
  `NotImplementedError` naming the feature. The five
  `(*args, **kwargs)` stubs in `gxtb_rs.pyi` are typed parameter-for-parameter
  against their `#[pyo3(signature = …)]`, and a Rust test scrapes both sides
  and compares the parameter lists so the stub cannot drift again.
- The README three-surface table now carries the registry `id` in its first
  column and lists all 39 rows, with a Rust test that fails when a Wired
  feature is missing from it. The `conftest` note claiming the response path
  "refuses" single-atom He is corrected — an empty occupied–virtual space is
  the trivial converged solve, and that is now asserted (exact zeros,
  `converged = True`). Raman documentation on all four Python/README surfaces
  corrected from "2*3N displaced CPHF polarizabilities" to the 2n+1 assembly analytic
  route with its stated fallback.
### Response framework the response-solver hygiene work: hygiene

- **Typed deferrals**: new
  `GxtbError::NotImplemented { feature, stage }` (`Display`: "<feature> is not
  implemented yet (roadmap stage <stage>)"). Every "not implemented in
  The perturbation abstraction/the unified response solver/second-order response … is stage X" refusal of `response::{perturbation, solver,
  second_order}` now rides on it — the `not_implemented` helper and the
  `FrozenJet` order-n seam (second-order frozen Jet Fock), the solver's anti-Hermitian sector and
  `IndefiniteStrategy::Minres` (the anti-Hermitian response sector), `require_molecular`'s Γ / `q ≠ 0` / `d/dk`
  refusals (the q-phased kernel, the periodic electric-field response) and the second-order field response's PBC /
  open-shell refusals (the periodic electric-field response, open-shell second-order response). The stage is a field, so the deferral
  ledger is a type query rather than a grep over prose, and the tests match the
  variant. Two things deliberately stay `InvalidInput`: an actual indefinite
  curvature (a statement about the reference state), and every branch of
  `response::raman::analytic_raman_applies` — that is a routing predicate whose
  `Err` selects the working geometry-difference route, so "not implemented"
  would be false about the crate (judgement recorded on the function).
- **`Provenance::Unconverged { residual, iterations }`** (design §2.2 report
  policy (c), §15(h)): added, refused by `require_analytic`, and produced from
  exactly one place (`Provenance::from_convergence`). `ResponseSolution`,
  `ResponseReport` and `SolveStatus` each expose `provenance()`; the 2n+1
  assembly's default refusal now reads the provenance instead of a parallel
  bool, and `RamanDerivatives::provenance` is derived from the same
  `SolveStatus` the assembly checked — `converged = false` with
  `Provenance::Analytic` is no longer representable. `SolveStatus` and
  `Polarizability` gained the iteration count the variant needs.
- **Name collision removed**: the perturbation-side
  `SpinChannel{Singlet, Triplet, PerSpin, SpinFlip}` is now `PerturbationSpin`;
  `response::SpinChannel` (the TD excitation manifold) keeps its name.
- **The 2n+1 assembly follow-ups**: the field-legs loop is one function
  (`second_order::field_first_order_legs_from_parts`) that both
  `second_order_field_responses_from_state` and
  `assembly_2np1::field_first_order_legs` call; `SecondOrderResponse` carries
  `fock_ab_bilinear_ao` = `g[P^a,P^b]`, which `second_order_pair_objects`
  reuses instead of rebuilding it (new gate: the carried block is `to_bits`
  identical to a fresh `restricted_g_bilinear` on all six field pairs — the
  ≤1e-9 β gates could not have seen a drift). `K[P^{(ab)}]` is still applied at
  both sites because the solve needs `P^{(ab)}_known` and the assembly the full
  `P^{(ab)}`; carrying the completed known Fock would not have been
  bit-identical.
- **An audit**: `ElectricField::first_order` no longer deep-clones
  `GeneratedSccPotential` once per axis; `field_coupling_fock_shared(&self, …)`
  reuses the AES moment-block memo (always present on a converged state) and
  builds a throwaway one otherwise, keeping `ResponseContext` shared as the design notes
  §2.1 requires; the `to_bits` gate against `field_coupling_operators` is
  unchanged. `alpha_pair`, `pair_kernel_value` (`formula::repulsion`),
  `log1pexp` (`coordination`) and `qvszp_cn_channel` (`formula::qvszp`) are
  `pub(crate)`, the one intra-doc link into them is plain code text
  ("crate-internal"), and `pair_kernel_value` carries
  `#[cfg_attr(not(test), allow(dead_code))]` with the reason (its only consumer
  today is the `#[cfg(test)]` `jet::first_slice`; retiring the legacy dual numbers makes it live).
- Numerics unchanged: build 0 warnings, clippy `--all-targets -D warnings`
  clean, `RUSTDOCFLAGS="-D warnings" cargo doc` clean, doctests 13/13,
  `--lib response::` 96, `--lib hessian::` 165, `--lib formula::repulsion` 17,
  `--lib formula::qvszp` 7, `--lib coordination` 19,
  `GXTB_BITPARITY=strict` 5/5, nextest (hyperpolarizability, td_polarizability,
  efield_dipole, edge_cases, pbc_hessian) 23/23.

### Vibrational and Raman: the convergence verdict rides with the tensors

- A compliance review: `VibrationalAnalysis` gained `converged` and
  `warnings`. The Hessian's and the analytic APT's solver lines exist only as
  sink emissions, so both are captured, re-emitted (stdout unchanged) and kept
  in the result; the analytic Raman route now hands over its whole
  `RamanDerivatives` instead of one field, so its `converged` / `warnings`
  survive; and the fallback notice goes through the warning sink rather than a
  bare `println!` (same line text, so the CLI is byte-identical). A `[cpscf]`
  line anywhere behind the tensors clears `converged`.
- The stale docs that still described `dα/dR` as "2·3N displaced CPHF
  polarizabilities" are corrected (`vibrational_analysis`, the `--raman` and
  `--vib-step` help), and the `--nn --raman` refusal now gives the real reason
  (the missing `d(shift)/dR` chain on both routes, not "Raman needs displaced
  polarizabilities"). `response::hyperpolarizability`'s header no longer claims
  the crate lacks `P^(2)`/`P^(3)`: it says what is true — the machinery landed
  in second-order response/the 2n+1 assembly and is gated, only the production wiring is outstanding.

### The 2n+1/2n+2 assembly analytic production β: analytic β in production, Raman interchange

- `response::static_hyperpolarizability` — the entry point behind `--beta`, the
  Python `hyperpolarizability` and the ASE `get_hyperpolarizability` — now
  routes internally like `vibrational.rs` routes Raman: where the new
  `analytic_beta_applies` predicate holds (closed shell, zero applied field, no
  `--nn` shifts, no solvation, molecular) it evaluates the design §13 `BETA` row,
  i.e. the symmetric `2n+1` form of theory §4 on three first-order field legs,
  and everywhere else it falls back to the previous six-displaced-SCF field
  difference, printing the routing reason through the warning sink. The
  registry entry is unchanged. Cost drops from 6 SCFs + 18 CPHF solves to one
  SCF + 3 CPHF solves.
- **The production number moves, by the finite-difference route's own `O(h²)`
  truncation and no more**: water `β_zzz` −6.991253 → −6.991215 (1.2e-5
  relative), H₂S +35.53549 → +35.53681 (3.7e-5), the CLI water fixture
  `|β|max` 4.391945 → 4.391946 (4.9e-6). The step sweep halves the deviation by
  exactly 4.00 on every fixture (and ×4 on the step gives ×16), which is what
  makes the attribution to truncation a measurement rather than a claim.
  Kleinman asymmetry, which was the field-difference route's error bar, is now
  1.7e-16.
- `Hyperpolarizability` gained `route`, `converged`, `warnings`, `solve_count`
  and `provenance`; the assembly refuses an unconverged response by default
  (`BetaOptions::assembly.allow_unconverged` to continue). The field-difference
  route stays as `response::field_difference_hyperpolarizability`, both as the
  fallback and as the cross gate — and second-order response's gate (c) was re-pointed at it, since
  routing would otherwise have made that comparison analytic-vs-analytic and
  silently retired the only finite-difference check on `P^{(FF)}`.
- For Raman, `RamanDerivatives` now reports the catalogue row it was assembled
  from, so the Hellmann–Feynman index assignment (`R`, 9 solves for any atom
  count) is stated rather than implied, and a new gate builds `dα/dR` a second,
  independent way — the symmetric `2n+1` form with all `3N` `U^R` solved and no
  `U^{(FF)}` — agreeing with the production tensor to 3.3e-16 relative on water
  (21 solves across the two routes). The strict design §15(c) interchange
  (Hellmann–Feynman index on an `F` slot) still needs the mixed pair `U^{(RF)}`,
  which the Jet frozen channel refuses at order 2 until second-order frozen Jet Fock; the gate's
  documentation records exactly what is missing and what it would cost
  (39 solves for water).
- Four panics on the 2n+1 assembly library path retired in passing:
  `ThirdOrderFrozen::field_triple` returns `Result` with typed proven-zero
  checks (it is production-reachable now, from the β route), the
  Hellmann–Feynman assembly's `F^{(c)}` lookup and Raman's two pair lookups are
  typed refusals, and `SolveStatus::and` is `#[must_use]`. The CLI banner is
  route-dependent, so a field step is never printed on the analytic path.

### The Jet derivative engine the generic overlap value path: overlap/moment kernels and the diatomic projectors through Jets

- `formula::overlap`'s value path is generic over `Scalar` under the same names
  (`overlap_1d<T>`, `moment_1d<T>`, `gaussian_moment<T>`,
  `cartesian_primitive_normalization<T>`, `primitive_{overlap,moment}_raw<T>`,
  `primitive_{overlap,moment}<T>`, `{overlap,moment}_cgto<T>` over the new
  `ContractedGaussianT<T>` / `CartesianGaussianPrimitiveT<T>`, with the old
  names as `f64` aliases; design §1.3 (the generic overlap value path)). Exponents and centers are generic, so
  the same bodies carry geometry and (for the parameter-direction Jet seed) parameter directions. New
  generic `channel_projectors_value<T>` and the projector sandwich
  `scaled_block_value_projector_form<T>`; the `Trio2` route stays untouched as
  the order-1/2 gate reference until retiring the legacy dual numbers. Every call site keeps `T = f64` and
  is bit-identical (`mod legacy` + a 1040-point / 178 240-comparison `to_bits`
  grid spanning exponents 0.05-50, distances 0-12 bohr and all l <= 3 pairs,
  strict bitparity 5/5). New `#[cfg(test)] src/jet/overlap_slice.rs`: orders
  1-2 <= 2.7e-15 vs `primitive_overlap_deriv{,2}_center`,
  `primitive_moment_second_derivatives`, `scaled_block_center_hessian` and
  `diatomic_frame_scaled_overlap_derivs` (and, on a real O-p x Fe-d table pair,
  vs `raw_block_deriv2_wrt_centers_from_functions`), orders 3-4 <= 2.9e-9 /
  1.0e-6 vs Richardson-arbitrated differences (ratios 3.938-4.000), all 16
  mixed subsets <= 1.4e-15 vs the nested dual, translation invariance
  `∂_A + ∂_B = 0` exactly zero over 1632 coefficients, p-p Wigner covariance
  <= 4.0e-15, and the axis-parallel projector value path vs a ratio-arbitrated
  FD on an exactly-axis-parallel and a 1e-9-off-axis bond. `Matrix::mul`'s
  `aik == 0.0` skip is deliberately not carried into the generic sandwich (it
  would drop the derivative coefficients of a Jet entry whose value vanishes);
  dropping it is bit-neutral at `f64`. The kink audit gained the three the generic overlap value path
  modules, a `SOURCES` sync test, and a fix for its `impl<T: Scalar>` blind
  spot — mutation-proved: before the fix an injected guard in
  `SeededPositions::translation` was invisible while `jet/seed.rs` was still
  asserted clean; the walk needed a block-boundary check the first sketch
  lacked, without which it reached into `seed.rs`'s test module and produced
  seven false positives. Audit now 27 sites / 23 entries / 14 modules.
  Test-unit compile time +7.0 % CPU (the first version was at the +25 % cap;
  moving the two-centre Jet from `Jet6x4` to `Jet6x3` and taking 4th order from
  `Jet3x4`/`Jet4x4` bought the margin back).
### Response framework the 2n+1 assembly: generic 2n+1 assembly, beta three ways, analytic Raman

- The 2n+1 assembly (design §5 (the 2n+1/2n+2 assembly), §13): generic 2n+1 third-order assembly
  (`response::assembly_2np1` — symmetric and Hellmann–Feynman forms,
  `ε^{(ab)}_o` and the full `W^{(ab)}`), the observable catalogue as data
  (`response::observables`: `ObservableSpec{tuple, order,
  second_order_pairs, hf_index_policy}`, `solve_count` doctested — β 3,
  Raman 9 for any N), the native kernel-geometry bilinear
  (`kernel_geometry::coupling_geometry_bilinear`, diagonal untouched) and
  fully analytic Raman `dα/dR` (`response::raman`, 9 solves, no `U^R`),
  routed from `vibrational.rs` on the closed-shell zero-field non-NN
  unsolvated path (typed refusals elsewhere, FD route kept as the cross
  gate; water Raman activities change by 2.13e-5 rel and the `dα/dR` tensor
  itself by 3.27e-5 — an audit re-measured both, the ≤ 2.1e-5 first
  written here was the activity figure rounded the wrong way). Gates: β three
  ways ≤ 8.7e-11, `U_vv` gauge 0, permutation 5.7e-17, Raman vs Richardson FD
  ≤ 6e-7 element-wise (Richardson ratios 3.987–4.000), sum rule ≤ 7e-15,
  `F^{(FR)}` 4.4e-13,
  bilinear polarisation ≤ 4e-18. The `W^{(ab)}` closed-form gate caught a
  real `(Uε)ᵀ` vs `(εU)ᵀ` transposition that β cannot see (`S^{(F)}=0`).
  Unconverged responses are refused by default (`AssemblyOptions
  { allow_unconverged }`) and otherwise propagate `converged=false` plus
  the `WARNING [cpscf]` lines (design §2.2).

### The Jet derivative engine the generic charge value paths: charge/thirdorder/D4/BOCORR/H0 value kernels genericized, γ2 derivative gate, kink audit

- **The generic charge value paths genericization** (design §1.3 (the generic charge value paths)): the `γ4` onsite forms, the first-order
  charge switch, the AES damping, the EEQ-BC pair capacitance, the D4 CN-Gaussian
  and tanh-`ζ` weights, the `γ3`/`τ3` onsite+offsite kernels, the Casimir–Polder
  integral, the BOCORR kernel and the H0 `shell_polynomial`/`h0_shell_level`/
  `eht_prefactor` are now `pub fn f<T: Scalar>(…) -> T` under their existing
  names; the D4 reference weights (normalization included), the screened two-body
  damping, the screened ATM edge damping and the screened ATM triple energy over
  its nine Cartesian coordinates got generic value-path twins next to the
  untouched `Dual9`/`Trio2` gate references. Every `f64` instantiation is
  bit-identical (1000-point `to_bits` grids in each module's `mod legacy`;
  `GXTB_BITPARITY=strict` 5/5, `pbc_forces_stress` 25/25).
- **`jet::charge_slice`** (13 tests): orders 1–2 vs the hand-written derivatives
  ≤6.2e-13 rel (worst: `d4_reference_weights_values` at order 2; most kernels
  are at or below 3e-15, and the gate's own tolerance is 1e-12 — an audit
  found the ≤3.1e-15 first written here to be the fourth-largest result rather
  than the bound) — including a compliance-review fix, the `γ2` leg of the first Jet slice against
  `gxtb_effective_coulomb_gamma_second_derivatives` over the full `(r, η_i, η_j)`
  set and `gxtb_effective_coulomb_eta_deriv2_cn`; order 3 vs `d3switch` /
  `d4_d3zeta_tanh_dx3` / `d4srev_pairwise_reference_weight_thirds` ≤2.4e-14;
  orders 3–4 vs arbitrated Richardson (ratios 3.845–4.148 over 3040
  arbitrations, worst 1.3e-10 / 1.0e-8); the ATM triple's whole 9×9 Hessian vs
  the `Trio2` route 6.6e-14; `Σ_A W^A = 1` on every Taylor coefficient; mixed
  4th partials vs the nested `Dual4` engine 3.4e-17; and the `γ2` radial closed
  form of design §1.4(a) 2.1e-15. Two vacuous fixtures were caught while writing
  the gates (shared D4 reference constants cancel the charge dependence exactly;
  the CN midpoint hides `∂²W/∂CN²`) and are documented in the fixture.
- **`jet::kink_audit`** (design §1.2 item 5): a grep audit over the
  eleven genericized modules that re-derives every `.abs()` / `.max_f64(` /
  `.min_f64(` / value-guarded branch inside a `<T: Scalar>` body and matches it
  against a 21-entry allow-list carrying a reason per site ("numerical guard,
  zero derivative" / "model kink, C¹" / "not a kink"). 26 sites today; a new one
  fails with its `file:line`, a stale entry fails too.

### Response framework the unified response solver: one response solver, bit-identical migration

- `response::solver` (design §2.2, theory §2): `BandBlock`/`KPair`/`AmpBlock`/
  `Amplitude`/`Rotation`/`ResponseSystem`, the signed occupation-difference
  metric (`SignedOccupationMetric::{inner, bilinear}`), a Jacobi-PCG `solve`
  whose update sequence is op-for-op the legacy `solve_cphf` loop (and the
  unpreconditioned legacy UHF loop under `SpinLayout::Unrestricted`), the
  degeneracy screen over every pair with nonzero occupation difference,
  `IndefiniteStrategy::Refuse`, and typed anti-Hermitian response sector/the q-phased kernel refusals for the
  anti-Hermitian and `q ≠ 0` cases. The relaxed Hessian (RHF/UHF), the
  polarizability, `dP/dR` and the Z-vector gradient now run on it; the legacy
  loops are `#[cfg(test)]` references. Gated by `U == legacy` (`to_bits`, 18
  right-hand sides over water and CH3; metric ratio measured exactly 2¹) and a
  544-value end-to-end bit dump (543 identical, one 1-ulp difference in the
  reported Z-vector residual diagnostic); the conformance test asserts
  self-adjointness (2.6e-15) and positivity.
- **Convergence-report policy** (standing solves that do
  not reach `accept_residual` or hit the iteration cap return their result
  with `converged = false` and a `WARNING [cpscf] <perturbation>: …` line
  naming the residual and iteration count; loose convergence between
  `tolerance` and `accept_residual` warns and continues; only non-finite or
  diverging solves are typed errors. `RelaxedDensityHessian`, `Polarizability`,
  `ExcitedStateGradient` carry `converged`/`warnings`; `dP/dR` gains a
  `_with_report` sibling; `diagnostics::warning_sink` prints to stdout by
  default and can be captured. Verified with an artificial `max_iterations = 1`
  run end to end.

### The Jet derivative engine the generic EEQ-BC value path: EEQ-BC charges through Jets — `JetLinearSolve`

- `formula::eeqbc`'s value path is generic over `Scalar` under the same names
  (`erf_count<T>`, `cpair<T>`, the new `screened_coulomb_value<T>` for the
  solve's `erf((r·r·s).sqrt())/r`, and the extracted `eeqbc_cn_qloc<T>` /
  `assemble_eeqbc_system<T>` / `periodic_eeqbc_cn_qloc<T>` /
  `assemble_periodic_eeqbc_system<T>`, design §1.3 (the generic EEQ-BC value path)). `eeqbc2025_solve` is now
  `assemble::<f64>` + the untouched `solve_dense`; `fold_periodic_eeqbc` stays
  the single owner of the fold convention and the image set
  (`eeqbc_periodic_images`); bit-identical (`mod legacy`, 1395-point kernel
  grid + 406 assembly `to_bits` comparisons, strict bitparity 5/5,
  pbc_forces_stress 25/25). `erf_count` is `coordination::d4_erf_count` bit
  for bit (reconciliation gate). New `src/jet/linear.rs::JetLinearSolve`
  (design §1.4(c)): one `lu_factor(A_0)` then the binomial-free Taylor recursion
  `A_0 q_α = b_α − Σ_{β<α} A_{α−β} q_β` (69 back-solves for `Jet4x4`), `q0`
  copied verbatim so the value coefficients cannot drift. New
  `#[cfg(test)] src/jet/eeq_slice.rs`: orders 1–2 ≤ 6.7e-16 vs the
  hand-written implicit differentiation (molecular and periodic), orders 3–4
  ≤ 2.9e-9 / 1.9e-6 vs Richardson-arbitrated differences (ratios
  3.9894–4.0222), the (1,1,1,1) coefficient ≤ 6.7e-16 vs the nested dual, and
  charge conservation ≤ 2.2e-16 on every one of the 70 Taylor coefficients;
  a binomial-weight mutation of the recursion fails six gates. Test-unit
  compile time +9.1 %.

### A compliance review fixes

- `antihermitian_silent_terms` now includes the density-independent operator
  terms (`p_dependence == None`: H0, H0 anisotropy, ACP, increment, classical
  repulsion, geometric dispersion) — 19 registry rows, matching design §2.1
  as amended (their `Tr(A·H)` vanishes for real symmetric H just as the
  population terms do); the count assert follows.
- `scripts/check.sh`: the doctest stage moved outside the
  `GXTB_CHECK_SKIP_LINTS` guard (doctests are tests, not lints).
- Theory corrections: §14 GIAO first-order phase sign (bra conjugation),
  `⟨L⟩ = −i ε r ∂`; §12 tin-foil applied/total labels; §6 wording (the
  withdrawn E⁽⁴⁾ form cancelled the pairing term rather than double-counting);
  §11 n=6 self-term prefactor confirmed by independent re-derivation.

### PERF: Scaling measurement gate and baseline

- `examples/scaling_probe.rs` sweeps self-generated fixtures (water clusters;
  NaCl rocksalt supercells, primitive or conventional) over size and fits
  `log(t) = a + p·log(N)`, reporting the empirical exponent, fit residual, CPU
  time and per-stage peak RSS (`VmHWM` reset via `/proc/self/clear_refs`,
  Linux-only, graceful elsewhere) for the scf / gradient / stress /
  polarizability / hessian stages, with a calibrated `nao²` derivative-buffer
  budget that skips a size with a printed estimate rather than inviting the
  OOM killer. `tests/scaling_smoke.rs` gates the harness structurally plus the
  physical invariant that E_scf per water monomer converges (4.1e-6).
  Baseline in `docs/perf/` (loaded box, exponents are the
  durable part): molecular scf p=1.75, gradient p=2.19, hessian p=3.80; PBC Γ
  supercell scf p=1.00, gradient p=1.09, stress p=0.98 (16→54 atoms) — but
  derivative-buffer memory p≈2.6, which skips the 255-atom gradient at an
  estimated 23.7 GiB: the measured case for design §12 (the primitive-cell Fock) and response caching and streaming(iv).

### Response framework second-order response: second-order response U^(ab)

- `src/response/{parallel_transport,second_order}.rs` (design §4, theory §3):
  `ParallelTransport::{first_order, second_order, second_order_occupied}` is
  the single owner of the normalization `T^{(ab)} = 𝔰^{(ab)} + U^{aᴴ}𝔰^b +
  𝔰^bU^a + U^{bᴴ}𝔰^a + 𝔰^aU^b + U^{aᴴ}U^b + U^{bᴴ}U^a`, `U^{(ab)}_oo =
  −½T^{(ab)}_oo` (both `U^{aᴴ}𝔰^a` and `𝔰^aU^a` kept — adjoints, not equals).
  `SecondOrderRhs::fixed_projector` implements theory §3.3 literally (the
  only form built); `FirstOrderLeg` computes `ε^a_o` after the first-order
  solve from the full `𝔉^a`; `second_order_field_responses` returns all six
  `(F_α, F_β)` pairs through the unified response solver (same operator, same signed
  metric, same convergence-report policy). **β is now analytic**:
  `β_{γαβ} = −Tr(P^{(F_αF_β)} h^{F_γ})`. Nuclear-coordinate pairs propagate
  the `FrozenJet` "second-order frozen Jet Fock" refusal instead of stubbing zeros; open shell
  is a typed open-shell second-order CPSCF refusal.
- Native bilinear `g[X,Y]` (`restricted_g_bilinear`): every channel
  polarized in closed form; the diagonal `restricted_g_matrix` is unchanged
  and `g[X,X]` reproduces it to 0 ulp.
- Gates: element-wise `P^{(F_αF_β)}` vs Richardson-arbitrated finite-field
  differences of `P^{(F_α)}` (≤ 1.8e-8 against a 2.6e-6 bound, ratios
  3.91–4.02, water + distorted water); `U^{(ab)}_vo = U^{(ba)}_vo` ≤ 1.1e-16
  with a non-symmetric RHS; β vs the FD-α route rel ≤ 1.4e-5 and Kleinman
  ≤ 5.2e-12; the per-channel polarization identity ≤ 6.5e-18;
  `[(1+U)ᴴ𝔰(1+U)]_oo = 1` through second order (6.9e-18); a capped pair solve
  returns `converged = false` with a `WARNING [cpscf] second-order (F(x), F(x))`
  line. Strict bitparity 5/5.

### Response framework the perturbation abstraction

- **`Perturbation` abstraction and the `FrozenJet` contract**
  (`src/response/{scalar,perturbation}.rs`, design §2.1): `ResponseScalar`
  (`f64` / `faer::c64` with `conj`/`re`/`im`/`zero`/`from_f64` and the
  `CONV-METRIC` element `Re(conj(X)Y)`) is the field the unified response solver is generic
  over; `OperatorParity`, `ScalarKind`, `SpinChannel`, `KCoupling`,
  `Provenance`, `KernelSectors`, `AoBlocks` (`Molecular`/`HomeRow`/`Bloch`
  with `shape_check`), `FirstOrderOperator`, `Tagged<T>`, `PerturbationId`
  and `ResponseContext` write down what the solver branches on. The
  `NuclearDisplacement` (Γ) and `ElectricField` (molecular) adapters forward
  the existing analytic objects (`analytic_fock_geometry_derivatives_for`,
  `overlap_derivatives`, `field_coupling_fock`) and the tests assert
  element-by-element `to_bits` equality — the perturbation abstraction adds a contract, no numerics.
  Strain, NN shifts, GIAO magnetic fields, spin fields, nuclear moments, the
  `q ≠ 0` phonon and `FrozenJet` order ≥ 2 are typed refusals naming their
  stage (their owning design sections), never silent zeros.
- **Anti-Hermitian selection rule derived from the registry**
  (`antihermitian_silent_terms`, design §2.1): the terms whose first-order
  response to an antisymmetric `δP` vanishes are read off
  `TermDescriptor::p_dependence` (`SymmetricDualPopulation`/`SpinPopulation`,
  plus the density-independent operators) instead of a hand list; the test
  asserts the exchange family is absent and every charge/AES/solvation/spin/
  field/D4 term present, row by row.

### Jet foundation (entry added afterwards)

- **`src/jet`** (design §1.1, §1.2, §1.6): truncated multivariate Taylor
  polynomials `Jet<D, ORDER, N>` (`N = binom(D+ORDER, ORDER)` as a separate
  const checked by an associated-const assert — no `generic_const_exprs`),
  aliases `Jet1x4…Jet6x4`, `Jet3x2`, compile-time index/product/factorial
  tables, Taylor-normalized coefficients with the `derivative(α) = α!·c_α`
  read-out and the `Normalization` marker (`Jet::taylor` stays public for the
  engine and tests until the Jet matrix builder lands). The `Scalar` trait (19
  methods) whose `f64` impl is pure forwarding — bit-identical on a
  1000-point grid for every method — and the nilpotent-Horner elementary
  functions (exp/ln/ln_1p/sqrt/cbrt/powf/powi/recip/erf/erfc/tanh/cosh/
  sinh/sin/cos; erf through the Hermite derivative table). A nested-dual
  cross engine (`#[cfg(test)]`) and `richardson_arbitrated`, which refuses
  kinks (convergence ratio outside [3.5, 4.5]) and NaN. 12 gates: elementary
  functions vs independent closed forms 5.7e-16, composites vs the nested
  dual 2.1e-15 on all 16 subset partials, directional `|r|` seed 2.2e-16;
  compile-time cost of the tables +1.1 % on the lib unit.
- **An audit hygiene**: `Jet::powi`'s falling factorial in `i128`
  (an `i32` exponent could wrap `i64`), the `Scalar::abs` `-0.0` note, the
  registry non-vacuity floor, `third_order_kernel_channels` as
  `#[cfg(test)]`.

### Dev gate

- `scripts/check.sh` runs `cargo test --doc` as its own stage (exit code
  captured, count floor 10): cargo-nextest does not execute doctests, so the
  convention registry's numeric examples (`src/response/conventions.rs`) and
  the jet table/gate examples were inert under the standing gate.

### Registry sync test: channels scraped from source

- The third-order kernel channel list is no longer checked against a second
  hand-written list: every branch of `restricted_g_matrix` /
  `charge_d2v_vectors` carries a `GCHANNEL:` marker naming its registry id,
  and the registry test scrapes those markers out of
  `src/response/third_derivative.rs` (`include_str!`) and asserts
  scraped == literal == `{degree ≥ 3} ∪ {non-polynomial}` pairwise, with a
  placement guard so a marker in the module header is not counted. Adding a
  channel to the kernel without registering it now fails `cargo test`
  (an audit / a compliance review; mutation-checked both ways).

### The Jet derivative engine the generic q-vSZP value path: q-vSZP dynamic coefficients through Jets

- `formula::qvszp`'s value path is generic over `Scalar` under the same names
  (`qvszp_cn_channel<T>`, `qvszp_qeff_value<T>`, new `qvszp_raw_coefficients<T>`,
  `normalize_with_metric<T>` and the one-call chain `qvszp_coefficients_jet<J>`,
  design §1.3 (the generic q-vSZP value path) / §1.4(d)); every call site keeps `T = f64` and is bit-identical
  (`mod legacy` + a 1353-point `to_bits` grid, strict bitparity 5/5). The
  hand-written derivative routes are untouched and are now the gate reference.
  New `#[cfg(test)] src/jet/qvszp_slice.rs`: orders 1–2 ≤ 7.7e-13 relative vs
  the hand-written derivatives and `dynamic_basis`, orders 3–4 ≤ 1.4e-9 /
  1.4e-7 vs Richardson-arbitrated differences (ratios 3.9995–4.0025),
  `∂⁴/∂q²∂CN²` ≤ 7.2e-15 vs the nested dual, `cᵀMc = 1` to 8.9e-16 on every
  Taylor coefficient. The CN-channel guard is an explicit value branch (a
  `max_f64(0)` would hand `sqrt` a zero base point and NaN derivatives).
  `primitive_metric` stays `f64` (same-center ⇒ translation-invariant).
  Test-unit compile time +8.1 %.

### The Jet derivative engine: first Jet slice — repulsion, coordination numbers, γ2

- Value paths of `alpha_pair`, `repulsion_scaled_{alpha,zeff}`, the new
  `pair_kernel_value`, `logistic_coordination`, `d4_erf_count`,
  `cut_coordination_number`, `log1pexp`, `harmonic_hubbard_average`,
  `gxtb_effective_coulomb_{eta,gamma}` and `effective_charge_gamma` are
  generic over `Scalar` under their old names and live in production at
  `T = f64` — bit-identical (verbatim `legacy` modules + 1000-point `to_bits`
  grids, strict bitparity 5/5 before, during and after). `jet::seed`
  (Cartesian/strain seeding, `r(ε) = (1+ε)r⁰`, `A(ε) = A⁰(1+ε)ᵀ`, Jet-valued
  image translations) and `#[cfg(test)] jet::first_slice`: one `Jet4x4` of
  the image-summed repulsion energy with CN chains on rotated water and a
  distorted CsCl-NaCl cell — degree 1 vs the analytic gradient ≤ 2.6e-15,
  degree 2 vs the analytic Hessian route ≤ 4.6e-15, degrees 3–4 vs
  Richardson-arbitrated differences ≤ 4.3e-10 / 4.3e-8 (ratios [3.78, 4.32]),
  all 15 mixed subsets vs the nested dual ≤ 3.1e-14, the strain direction vs
  `repulsion_stress_images` ≤ 3.5e-15 and its Richardson second derivative
  ≤ 5.4e-13, the §1.4(a) radial closed form ≤ 1.5e-15. Parameter-only f64
  arithmetic was hoisted into non-generic helpers (the `LhsOps` pitfall,
  design §1.2). No measurable release compile-time change.

### Three-surface wiring

design §11c made executable: **every implemented feature is now reachable from
the Rust library API, the Python native module and the ASE calculator**, and a
test fails if one of the three regresses. The CLI is a thin wrapper over the
library — its text output is byte-identical to before this change.

- **Feature registry** (`src/features.rs`, declared in `src/lib.rs`):
  `FeatureSpec{id, rust_entry, python_name, ase_name, status}` +
  `WiringStatus::{Wired, NotWired{reason}}` + `feature_registry()`, covering
  35 features. Its `#[cfg(test)]` suite reads `src/python.rs` and
  `python/gxtb_rs/gxtb_ase.py` as compiled-in text (the `integrals::registry`
  technique) and asserts that every declared `python_name` is a registered
  `#[pyfunction]` and every `ase_name` is an ASE property or a `GxTB` method.
  The `NotWired` census is printed by `report_not_wired_census`; one entry
  remains — `dielectric-tensor`, because v0.4.0 has no first-principles
  `ε∞` (the band path takes it as an input, `--nac-epsilon`; the d/dk-DFPT
  route is design §6/the periodic electric-field response), so an ASE `dielectric_tensor` property would hand the
  caller their own input back under a first-principles name.
  `ReportLog` (same module) is the shared mechanism: `warn()` writes to both
  `messages` and `warnings`, so a threshold verdict cannot exist on one surface
  and not another.
- **Decision logic moved out of `cli.rs` into library result types.** The
  judgement calls that used to be reachable only by reading CLI stdout are now
  fields and warnings every surface receives:
  `phonon::band::{PhononGridReport, PhononBandReport}` (new module; the
  translation-invariance/ASR residuals, the dipole-model R², the ε∞ warning,
  the Z sum-rule and imaginary-residue checks, and the **D^NA withhold rule**
  — a non-positive fitted amplitude withholds the Γ LO–to term and says so,
  `nonanalytic_added = false`), `elastic::third_order::{ThirdOrderElasticReport,
  FourthOrderElasticReport}` (permutation/Maxwell and torque bounds),
  `phonon::cubic::CubicForceConstantReport` (mixed-partial and acoustic
  bounds), `phonon::gruneisen::GruneisenReport` (+ `ThermalExpansionTable`),
  `periodic::band_report::BandsDosReport` (band path/DOS arrays, the indirect
  negative-gap diagnosis, the Fourier-resolution and DOS-broadening caveats),
  `anharmonic::AnharmonicReport` (the VPT2 resonance verdict),
  `response::derivatives::ResponseDerivatives` (U^F, dP/dF, dP/dR and the two
  reasons dP/dR is withheld) and `dc::DcReport` (partition warnings, the
  smooth-partition over-binding bias, the non-variational-gradient note).
  `phonon::band::{parse_band_path, parse_born_charge_file}`,
  `dc::parse_partition_kind` and `output::molden::write_molden_wavefunction`
  moved to the library so the CLI parsers are shared, not duplicated.
  Verified: `--phonons`/`--phonons-band` (both `--nac` modes),
  `--toec`, `--foec`, `--cubic-fc`, `--gruneisen`, `--elastic`,
  `--bands`/`--dos`, `--beta`, `--anharm`, `--dc`, `--molden`,
  `--response-save` and `--hyperfine` produce byte-identical output before and
  after.
- **Python native** (`src/python.rs`): 16 new `#[pyfunction]`s —
  `hyperpolarizability`, `anharmonic`, `elastic_constants`,
  `third_order_elastic_constants`, `fourth_order_elastic_constants`,
  `phonons`, `phonon_band`, `born_charges`, `cubic_force_constants`,
  `gruneisen`, `hyperfine`, `bands`, `dos`, `write_molden`,
  `response_derivatives`, `divide_conquer` — each taking the same
  charge/uhf/params/SCF/solvent plumbing as `calculate`, returning dicts of
  numpy arrays plus `messages`/`warnings`. Matching wrappers in
  `python/gxtb_rs/gxtb_native.py`, typed signatures in `gxtb_rs.pyi`.
- **ASE** (`python/gxtb_rs/gxtb_ase.py`): `implemented_properties` gains
  `polarizability` (Å³ — the ASE unit system; `get_polarizability()` keeps
  returning the same tensor in atomic units and both say so) and
  `born_effective_charges` (`Z_model`, ASR-projected, computed only when
  requested); `get_hyperpolarizability`, `get_anharmonic`,
  `get_elastic_constants`, `get_third_order_elastic_constants`,
  `get_fourth_order_elastic_constants`, `get_phonons`, `get_phonon_band`,
  `get_born_charges`, `get_cubic_force_constants`, `get_gruneisen`,
  `get_hyperfine`, `get_bands`, `get_dos`, `write_molden`,
  `get_response_derivatives` and `get_divide_conquer` delegate with
  `Atoms` → (numbers, Bohr positions, Bohr cell) conversion. A periodic
  feature given a molecule (and a molecular feature given a cell) raises
  `NotImplementedError` naming the feature. New `phonon_replication` /
  `born_replication` constructor keywords carry the BvK grids, kept separate
  from `kpts` because they mean different things.
- **Bug the wiring gate caught**: `gxtb_native.single_point` /
  `periodic_single_point` never forwarded `free_energy` (nor
  `free_energy_per_cell` / `electronic_entropy`), while `GxTB.calculate` read
  it — so **every** `atoms.get_potential_energy()` through the ASE calculator
  raised `KeyError: 'free_energy'`. The Rust side had the key and the ASE side
  asked for it; only the wrapper between them was missing, which is precisely
  the failure mode a per-surface test cannot see. Forwarded, and pinned by
  `test_energy_and_free_energy_survive_the_native_hop` /
  `test_periodic_energy_and_forces_survive_the_native_hop`.
- **Registry self-audit**: the `dc` row named
  `dc::run_dc` while both surfaces call `dc::dc_report` — the bare calculation
  rather than the report type that carries the partition warnings and the
  non-variational-gradient note. Corrected, and the gap that hid it closed:
  `rust_entries_resolve` only proved the paths exist (it referenced both), so
  `rust_entry_references_match_the_registry` now scrapes the `let _ =
  crate::…;` references back out of that test's own source and fails on any
  that no `FeatureSpec` names. Separately, `py.typed` and `gxtb_rs.pyi` were
  shipped but never verified; `test_the_typing_marker_and_stub_ship_with_the_package`
  checks both through `importlib.resources` (i.e. in the installed package, so
  a `[tool.maturin] exclude` typo cannot silently untype the wheel) and that
  the stub covers the new entry points.
- **Tests**: `python/tests/test_api_wiring.py` and
  `python/tests/test_ase_wiring.py` run each feature on water / CH3 / a
  1-atom He cell / an H2 cell, check shapes, assert the native and ASE
  surfaces agree bit-for-bit, and cross-check β and elastic `C11` against the
  CLI when `GXTB_RS_BIN` is set. The 73/244-stress-SCF elastic stencils are
  behind `GXTB_API_SLOW=1`.

### Response framework the response-framework foundation

- **`ResponseSolverConfig`** (`src/response/solver_config.rs`, design §2.2):
  the CPHF/UCPHF iteration cap, convergence tolerance, acceptance residual,
  divergence factor, degeneracy screen and preconditioner floor now come
  from one validated struct. The four scattered constant pairs (analytic
  Hessian, polarizability, `dP/dR`, Z-vector), both solver divergence
  guards, `MIN_ORBITAL_GAP` and the DFPT `MINIMUM_DENOMINATOR` read it, with
  every number unchanged — the strict bit-parity snapshots and the response
  outputs are byte-identical.
- **Term registry: density degree and P-dependence**
  (`src/integrals/registry.rs`, design §5.2 / §2.1 the registry-derived kernel classes): every
  `TermDescriptor` now carries `density_polynomial_degree` and
  `p_dependence` (`SymmetricDualPopulation` / `SpinPopulation` /
  `DensityBilinear` / `None`, defined in the enum doc). Registry sync tests
  assert that the `restricted_g_matrix` channel list equals
  `{degree ≥ 3} ∪ {non-polynomial}`, tie the kernel-membership classes to
  `p_dependence`, and record two audits — `charge.first_offsite` is linear
  in `P` (constant shell potential; the design notes's provisional 2 superseded) and AES
  is quadratic (moments linear in `P`, damping density-independent), so AES
  is not a third-order kernel channel.
- **Executable convention registry** (`src/response/conventions.rs`,
  `src/response/strain_frame.rs`, design §0.4): `CONV-BLOCH / ROWMOD /
  COLPHASE / POS / metric / VOIGT / TAYLOR / DERIV / frame` are constants
  whose doctests each pin a numerical example (Bloch sign, the `e^{+iq·T}`
  partner and column phases, `∂_kS = i(X†−X)`, `g·Δε > 0` on both blocks,
  the 2/4× tensor-vs-engineering factor, `α!` normalization, `½X^{(aa)}`,
  the `−δ_jβF_κi` force correction per basis). `StrainBasis` and
  `MixedDerivativeFrame` are the types the elastic and strain-response
  tracks share; the engineering default is asserted against
  `elastic::voigt_strain`.
- **DFPT layout** (design §3): `phonon::dfpt` → `dfpt::ground_state` and
  `phonon::dfpt_perturbation` → `dfpt::perturbation_supercell`, with `pub use`
  shims under the old names. No behaviour change; the intra-doc links now
  point at the new home.
- **Test hygiene**: the public analytic-vs-numerical Hessian gate now really
  uses the numerical route (was analytic-vs-analytic since the default method
  became Analytic) and asserts non-vacuity.

### Phonons, elastics, magnetics: the phonon, elastic and point-value surface

- **`--phonons N1 N2 N3`**: frequencies on the commensurate q grid of a BvK
  supercell from one fully-analytic supercell Hessian (translation-invariance
  measured, ASR projected with the removed asymmetry recorded, `D(q)`
  Hermiticity asserted). `--phonons-save` writes the table. Two latent
  periodic-Hessian defects were root-caused and fixed on the way (the
  molecular-form MFX `d²γ̄` — 100.4 → 0.001 cm⁻¹ on NaCl — and the
  home-cell-only repulsion-feedback `F_R` image sum — 1.0e-2 → 3.3e-9), each
  with a permanent part-level gate.
- **`--phonons-band the design notes`** with **`--nac report|replace:FILE|approx-mulliken`**
  and `--nac-epsilon`: Gonze–Lee dipole–dipole split interpolation between
  grid points (naive Fourier interpolation of polar force constants stays
  refused). `report` builds the model Born charges `Z_model` (static Mulliken
  + supercell-CPHF charge flow, gated as the exact Mulliken-cell-dipole
  derivative); `replace:FILE` takes external `(Z*, ε)`; the non-analytic
  `D^NA(q̂)` is added at Γ along the path direction in the non-report modes.
- **`--elastic`** (with `--elastic-relax-ions`, `--elastic-strain-step`):
  second-order elastic constants from strain differences of the analytic
  stress; cubic-symmetry, bulk-modulus cross and Cauchy/Zener diagnostics.
- **`--gruneisen N1 N2 N3`** (`--gruneisen-bulk-modulus`): mode Grüneisen
  parameters with eigenvector-overlap mode tracking, plus QHA thermal
  expansion when a bulk modulus is supplied.
- **`--toec` / `--foec`** (`--toec-step`, `--toec-save`, `--foec-save`):
  third/fourth-order elastic constants as strain differences of the
  Symmetric probe `T̃ = (1/V₀)∂E/∂ε` (raw-stress differencing provably
  breaks permutation symmetry at a pre-stressed reference — the module
  derives the transformation); the torque residual of `G = V·σ·(1+ε)⁻¹` is
  measured per probe (machine-precision rotational invariance).
  Engineering-strain convention, not Brugger constants — documented.
- **`--hyperfine`**: Fermi-contact A_iso per atom (MHz) from the UHF spin
  density; dipolar part deferred with a typed placeholder.
- **`--cubic-fc N1 N2 N3 --cubic-fc-save`**: periodic cubic force constants
  (three-phonon input) by central differences of the analytic supercell
  Hessian over home-cell displacements; mixed-partial integrability and
  post-differentiation ASR residuals reported. [experimental]

### DFPT: per-q linear response, steps 1–2

- **`src/phonon/dfpt.rs`** — the Bloch-space ground state a per-q response
  stands on: real-space `F(T)`/`S(T)` from a converged BvK state, the
  generalized Hermitian solve at any q, the `k → k+q` map (incommensurate q
  refused, never rounded), and the minimum-denominator screen taken over
  Every band pair with a nonzero occupation difference — both directions,
  because the antiresonant half is half the orbital-relaxation term. Gated by
  the ground-state folding identity (Bloch spectra vs the supercell spectrum,
  1.2e-14 Eh), which pins the block extraction, the phase convention, the k
  grid and the eigensolver in one comparison.
- **`src/phonon/dfpt_perturbation.rs`** — the phased phonon perturbation
  `Σ_T e^{iqT} F_R[(T,κ,β)]`, inheriting the four-case block-phase rule from
  the already-gated `F_R` columns rather than re-deriving it. Two gates: the
  real-phase collapse (q = 0 → column sum, q = ½ → column difference, both
  exact) and the complex-phase inversion identity on a `[4,1,1]` torus
  (`(1/N)Σ_q e^{−iqT'} ∂F(q) = F_R[(T',κ,β)]`, 1.4e-17) — the second exists
  because a conjugated phase is structurally invisible where every phase is
  ±1, the same blind spot that hid the Nyquist bug.
- Both stages record that they inherit the periodic AES `F_R` FD
  rows (the periodic AES F_R ledger item) and that the primitive-cell builder is the real
  destination.

### Phonon interpolation: per-pair Wigner–Seitz images and a fitted split

- **Per-pair Wigner–Seitz images.** The Fourier interpolation of the
  short-ranged remainder now assigns each `(Δ, κ, κ')` block to its
  minimum-distance torus images with tie weights, instead of splitting an
  even-`N` Nyquist shell evenly by cell index — correct only for a monatomic
  lattice. Exact on the grid by construction; measured to cut every route's
  interpolation error on the NaCl cross-diagnostic (raw 262 → 244 cm⁻¹).
- **Fitted split amplitude.** The dipole–dipole subtraction's overall
  amplitude is now obtained by closed-form least squares against the
  off-site force constants instead of guessed from `(Z, ε)`, and the fit's
  R² is reported: it says whether splitting can help on a given system at
  all. On g-xTB NaCl it measures **0.088 with a negative amplitude** — no
  resolvable dipole tail at that cell size — so the CLI warns rather than
  claiming a benefit. The Γ non-analytic (LO–to) term is deliberately not
  scaled by that fit: it is physics from the supplied `(Z*, ε)`, and a
  negative amplitude would invert the splitting.

### Dev gate

- `scripts/check.sh` now runs clippy (`--all-targets -D warnings`) and
  rustdoc (`-D warnings`) as part of the pre-commit gate, gates on build
  warnings, and — the important one — captures the strict bit-parity stage's
  Exit code instead of piping it away, which had let a bit-parity failure
  print and still reach "all green".

### No finite differences on production paths — batch 1

- **Analytic APT** (`dμ/dR`, IR intensities): the 6-SCF field-difference
  route is replaced by the exact four-term assembly (static charge, Mulliken
  charge flow from the CPHF `dP/dR`, frozen and density-response AES atomic
  dipoles). Step-sensitivity arbitration shows the old route converging to
  the new one at exactly O(h²); it remains as the open-shell/finite-field/NN
  fallback and as the cross-gate.
- **Analytic H0-anisotropy strain virial** (the analytic H0-anisotropy strain): the last inner FD in the
  production periodic stress is gone; every consumer (`--stress`,
  `--cell-opt`, `--elastic`, `--toec`, Python/ASE) now differentiates a
  fully analytic stress. FD probe kept as a test reference; sweeps contract
  at exactly 4.00× per step halving onto the analytic value.
- **Analytic ALPB shape-descriptor gradient** (charged solutes): adjugate
  contraction replaces the central difference; net-force, rotational
  covariance and single-atom invariance gates added.
- **Axis-parallel diatomic-frame derivative**: the FD fallback was
  unreachable production dead code and divergent had it been reached; it is
  now a typed refusal, with rotational-covariance gates (≤9e-16) pinning the
  gauge-free projector route that production actually uses.
- Nine stale FD-related doc claims corrected; `fock_geometry` now carries an
  accurate ledger of the two remaining production FD rows (solvation response
  row; periodic AES response rows) with their roadmap entries.
- `scripts/check.sh` gained a cargo-nextest path (cross-binary parallel test
  execution with a test-count floor and a plain-cargo fallback).

### Analytic periodic stress: two short-bond strain legs fixed

- **The analytic stress now matches the 12-SCF FD reference at full default
  physics on short-bond cells.** On the compact sheared water fixture the
  deviation was `1.39e-5 Eh/bohr³` with a `Σ_bonds d⊗d` fingerprint — hidden
  under every per-sector 2e-5 gate and under the heavy displaced-AgCl 1e-7
  gate (no bond shorter than ~4.2 bohr there). Two independent missing legs,
  localized by frozen-density strain probes (FD of one sector's explicit
  `∂E/∂ε` at frozen density with selective ingredient freezing — the probes
  ship as `#[ignore]` tests in `calculator::periodic_stress`):
  1. the **AES moment basis-coefficient response**
     (`aes_moment_basis_strain_stress_periodic`) is wired as AES leg (5) —
     the earlier the AES basis-response leg "double count" refutation was a misread (on AgCl the
     leg is σ≈3e-8, below that gate's floor, so it never could arbitrate);
  2. the **γ2-reference η(CN) chain**: the runtime shell hardness is
     CN-dependent even at default options, and the reference term's
     asymmetric `q ⊗ ref` weight needs its own chain —
     `periodic_second_order_gamma2_strain_derivatives` now carries the η(CN)
     chain and the value builder's `shell_active` mask (complete `dγ2/dε`).
  The Cartesian force path always had both responses; only the strain-only
  builders had drifted. ★The two defects partially cancelled on AgCl, so the
  old 8.5e-8 "floor" there was two errors shadowing each other.
- Gates tightened from the round 2e-5/5e-5 tolerances to measured-floor-based
  values so a regression of either leg (σ 1.7e-6 / 4.6e-6) fails loudly; the
  full-default-physics FD-vs-analytic gate on the short-bond water cell is the
  decisive end-to-end pin.

### Field, wavefunction and response output

- **External-field analytic Hessian completed**: the two frozen field blocks
  (charge and AES-dipole channels) are now assembled into the frozen-density
  total — they existed and were unit-gated but silently unwired. Gates: the
  field gradient FD covers all 3N components; the field Hessian is compared
  full-matrix against the numerical reference on water RHF and the OH radical
  UHF (baseline-calibrated absolute layer + a 5e-6 Eh/bohr² gate on the
  field-INDUCED shift); a zero-vector field is verified inert.
- **`--molden PATH`**: converged wavefunction export (spherical
  `[5D][7F][9G]`, both spin channels, the q-vSZP dynamic contraction written
  per shell at unit radial norm with the compensating MO scale). Roundtrip
  gates rebuild the overlap (CᵀSC = I ≤ 1e-10), Mulliken populations and the
  dipole from the file alone. An external-viewer smoke test remains a
  RECOMMENDED manual check (plan the manual viewer check): the roundtrip cannot detect a
  symmetric m-order/sign mistake shared by writer and reader.
- **`--orbitals-save PATH`** (self-describing JSON: energies, occupations,
  HOMO/LUMO, coefficients, per-AO labels) and **`--response-save PREFIX`**
  (`U^F`, `dP/dF` for both spin cases; `dP/dR` closed-shell, FD-gated at
  5e-6). Deferred loudly, not silently: `dP/dR` under `--nn` (would omit the
  d(shift)/dR chain) and for open shells (UCPHF geometry export) prints the
  reason; `--response-save` refuses periodic input like `--polarizability`.
- **Deferred and recorded**: a Python-side runtime test of the NN
  `single_point(nn_model=…, gradient=True)` path (needs a small GXNN fixture;
  the key-parity invariant is currently guarded by code comment + review) —
  planned alongside the F-stage packaging work.

### Naming and packaging

- **The crate is now `gxtb-rs`** (library `gxtb_rs`, binary `gxtb-rs`) and the
  Python distribution is **`gxtb-rs-python`** (import name unchanged:
  `gxtb_rs`). One mechanical rename; no numerical change (strict bit-parity
  fixtures unchanged).
- **The CLI ships with the wheel.** `pip install gxtb-rs-python` puts a
  `gxtb-rs` command on path that is the same code as the native binary — the
  argument parser moved into the library (`gxtb_rs::cli::run_cli`) and both
  entry points call it, so there is one parser and one help text. The Python
  wrapper additionally defaults `--params` to the wheel-bundled parameter set.
- `scripts/check.sh` now fails when zero test suites ran: a test-phase compile
  failure used to look exactly like success (nothing ran, so nothing failed),
  and reported "all green" over a broken build once.

### Divide and conquer (DC-g-xTB)

- **`--dc`**: the SCF's density step solved on overlapping subsystems sharing
  One chemical potential (Pracht *et al.*, DC-g-xTB), with per-atom
  central-region weights reassembling the density. Implemented as a
  substitution for the density step inside the production SCF — not a parallel
  loop — so gradients, charges and every downstream consumer see the DC
  density with no extra wiring, and the single-subsystem limit runs the same
  code path (gated: free energy to 1.8e-15 Eh, gradient exactly equal to the
  production analytic gradient). RHF and UHF (per-spin Fermi levels — one
  shared level would silently constrain the magnetization). The energy is the
  Mermin free energy `A = E − T·S_el` with CENTRAL-REGION-WEIGHTED entropy.
  `--dc-cent`, `--dc-buf`, `--dc-smooth becke:K|erf:SIGMA`, `--dc-preset
  conservative|delocalized`. Not implemented: periodic DC, DC stress; DC
  forces carry the Yang–Lee non-variational residual (measured 1.1e-5 Eh/bohr
  against the plan's 2e-3 budget) and the report says so.

### Neural-network parameters (NN-xTB)

- **`--nn PATH`**: per-atom shifts to fifteen g-xTB parameter classes
  (mechanisms A/B/C — Fock-level, basis-affecting and integral-operator) from
  an equivariant message-passing network (Xia *et al.*, NN-xTB), through a
  class registry that the network head, the checkpoint, the injection and the
  training gradient all enumerate. Bounded parameterization
  `s·tanh(c·x/s)` with identity initialization; positivity-required classes
  are multiplicative so a sign flip is structurally impossible. An absent or
  untrained model is BIT-IDENTICAL to baseline g-xTB (gated on energy and
  gradient bits). D4S parameters are excluded by design with no injection
  hook. Forces under `--nn` are consistent with the NN energy on the
  single-point and `--opt` paths (CLI, Python `nn_model=` + `gradient=True`,
  ASE forces; `--opt` re-predicts the shifts per trial geometry):
  `nn::consistent_calculate` adds the `(∂E/∂Δp)(dΔp/dR)` chain (full-SCF
  parameter adjoint + the network's position VJP; FD-gated at 1e-7 Eh/bohr),
  at a cost of 2×(shift slots) extra SCF solves per force evaluation.
  `--hessian-analytic`, `--hessian-numerical`, `--ir`, `--raman`, `--molden`,
  `--dc`, `--anharm` and periodic inputs are refused with typed errors that
  name their reasons; ASE derived helpers (`get_hessian`, excited states)
  refuse `nn_model=`.
- `GXNN` checkpoints (bit-exact round trip), `∂E/∂Δp` training adjoint with
  per-class bound-scaled steps; the `increment` class rides an analytic
  closed form gated against the full-SCF difference.
- `nn_train` (TOML-driven) with energy / force / dipole losses (extxyz
  columns 5–7 as forces in Eh/bohr, `dipole="x y z"` tags); the force loss
  trains the FIXED-SHIFT force component — the `(∂E/∂Δp)(dΔp/dR)` chain's
  own θ-dependence would need the double backward (deferred, documented on
  `TrainOptions::force_weight`). Python/ASE wiring included.

### CPCM-X electrostatic core

- **`--cpcmx SOLVENT|eps:VALUE`**: CPCM electrostatics on a smooth Gaussian
  (SWIG) cavity — energy, analytic gradient and analytic hessian, closed and
  open shell, molecular only. The cavity constants are calibrated against the
  exact conductor capacity of a sphere (the Born ion is an identity gate at
  1e-8, not an accuracy hope), the fixed-charge gradient is
  finite-difference-gated through the switching seam, and the full-chain
  gates hold at ≤5e-6 Eh/bohr (forces, RHF+UHF) and ≤5e-6 Eh/bohr² (Hessian
  vs a 2.5e-3-bohr numerical reference whose own truncation was measured and
  subtracted from the attribution). Shares the ALPB Fock-coupling / charge-response /
  CPSCF-kernel path through a `SolvationState` dispatch.
- Not implemented (deferred, reported): the COSMO-RS restoring free energy of
  full CPCM-X — absolute solvation free energies from the electrostatic core
  alone are incomplete, and the CLI prints exactly that.

### Periodic boundary conditions

- **Γ-point analytic Hessian.** Full default physics, matching a
  Richardson-extrapolated finite-difference reference at **2.9e-6 Eh/bohr²**.
  `analytic_hessian` now accepts closed-shell periodic cells; open-shell
  periodic cells are refused with a typed error (the UCPHF response is not
  periodized) and routed to `--hessian-numerical`.
  - Periodized: the band `d²S_Γ`/`d²S̃_Γ`/`d²H0_Γ` channels, repulsion, γ₂ with
    its Ewald `∇∇Γ_per`, τ₃, all three coordination numbers, the EEQ-BC charge
    second derivatives, D4 (two-body, ATM, and its `F_R` charge channel), and
    the BOCORR softmin kernel. Exchange was measured already correct.
  - AES, ACP and H0 anisotropy take the plan's semi-analytic `FdRow`: the outer
    difference of an ANALYTIC PERIODIC frozen-`P` gradient row.
  - New: the softmin pair kernel's Cartesian second derivative, exact in the
    molecular limit and finite-difference-gated on an exact image tie.
  - New gate: the analytic acoustic sum rule on NaCl (reference-free — a rigid
    translation cannot change the energy).
- **Electronic temperature and the Mermin free energy.** `--etemp KELVIN`,
  `ScfOptions::electronic_kt`. `EnergyBreakdown` gains `electronic_entropy`
  (holding `−T·S_el`) and `free_energy()`. At a finite temperature the
  variational quantity is `A = E − T·S_el`, and the report says so.
- **Band structure and density of states.** `--bands`, `--bands-points`,
  `--bands-save`, `--dos`, `--dos-broadening`, `--dos-points`, `--dos-save`.
  Bands are Fourier-interpolated from the converged torus blocks; the
  resolution is the k grid's, and both the docs and the CLI say so.
  `KscfBands` now carries the Fermi level and VBM/CBM/gap accessors.
- **Time-reversal k reduction** (`--kpoints-symmetry`, opt-in), with a weighted
  Fermi solver for non-uniform k weights.

### Implicit solvation

- **ALPB** (Ehlert *et al.*, JCTC 2021, 17, 4250): `--alpb SOLVENT` for 25
  shipped solvents, `--alpb-params PATH` for a custom parameter file. Energy,
  Fock coupling, analytic forces and the analytic relaxed Hessian.
  Molecular only; a periodic cell is refused.
  `[EXPERIMENTAL]` with g-xTB: the functional form is the published one, but
  the parameters were fitted for GFN2 Mulliken charges.

### SCF

- **ADIIS→CDIIS hybrid mixer is the default** for closed-shell SCF (`--mixer`,
  Python `mixer=`). The open-shell default stays `legacy`, which reproduces the
  reference trajectory.

### Internals

- A `TermDescriptor` registry with four compile-checked sync tests, a
  `DispersionModel` trait (DFT-D5 readiness), and a `ScfAccelerator` trait.
- New sync test: every production charge channel must be covered by the
  analytic CPSCF kernel or declared exempt with a reason.

### Packaging and provenance

- Parameters ship inside the wheel; `gxtb_rs._paramdir` resolves them with
  `importlib.resources` instead of the build-time `CARGO_MANIFEST_DIR` path,
  which named the build machine's crate root and was meaningless in an
  installed wheel.
- `--version` / `-V`, `gxtb_rs.__version__`, and the Cargo manifest all read
  one source.
- Provenance wording is fact-based: an independent implementation from the
  published specification, verified against reference outputs. GPL-3.0-or-later
  is unchanged. A permanent audit test refuses language claiming derivation
  from a distributed binary.

## [0.3.6]

Baseline for the 0.4.0 work: molecular ground state reproducing the reference
program to ~1e-7 Eh, analytic gradients and relaxed Hessian, TD-g-xTB excited
states, IR/Raman, and the Γ-point / k-point periodic path with analytic forces
and stress.

## [0.4.8] — 2026-10-08

This release revises numerical response and relaxation behavior and adds executable substance cohorts. The calculation ledger in `validation/final-v048` records the executable hash, commands, raw output, refusals and time limits. A returned exit code alone is not a convergence or accuracy certificate.

- Exhausted Armijo searches retain the accepted geometry and refresh evaluator caches. Nonfinite trials are rejected. Geometry drivers bound trial displacements; recognized SCF nonconvergence at a trial causes backtracking. Oversized lattice-image enumerations return a diagnostic instead of requesting unbounded memory.
- `--cell-opt` output paths no longer implicitly start a preceding fixed-cell optimization. Cell trajectories now observe the variable-cell driver. CLI periodic atomic relaxation uses the physical maximum-force criterion; variable-cell relaxation uses separate force and stress criteria.
- Projected molecular rigid modes have zero IR and Raman transition weights. Raw property derivatives remain available for tensor transformations.
- The orbital-Zeeman/SOC g correction divides by the Gaussian-unit Bohr magneton, `mu_B=1/(2c)`. The previous expression missed a factor of `c`, not `2c`.
- Molecular doublets with a frontier electron or hole in a 2–6 orbital manifold can use a frozen active-space SOC diagonalization and Kramers-pair Zeeman projection. The selected spin-channel Fock supplies the common active operator. Remote-orbital response, self-consistent manifold relaxation and correlation are omitted. More general spin manifolds require a multistate spin Hamiltonian. The method and manifold gap are exposed in Rust, Python and CLI results.
- Frozen-orbital conceptual descriptors use normalized equal-weight projectors within degenerate frontier blocks. This explicitly chooses an ensemble convention and removes dependence on the eigenvectors selected inside the block.
- The VPT2 resonance diagnostic checks all three difference factors in the cubic denominator, including a sum resonance whose largest frequency has the last mode index. Potential-only VPT2 still omits Coriolis and variational polyad treatment.
- Projected TDA amplitude response resolves symmetry-zero right-hand sides at an explicit floating-point roundoff scale, avoiding a curvature failure on numerical noise.
- Relevant Rust/Python docstrings and CLI help describe the current routing and limits. Experimental reference data distinguish harmonic from fundamental frequencies and preserve units and source links. Earlier Markdown records are retained; release notes are appended.

### Additional periodic and optimizer corrections

- Periodic optimization carries density only from accepted geometries. Force and analytic stress share one converged electronic state. Recognized failures in an otherwise valid trial cause backtracking, with a cold SCF retry after a failed density continuation.
- L-BFGS curvature acceptance uses a norm-scaled roundoff criterion instead of an absolute curvature cutoff, retaining useful history on shallow energy surfaces. A trial outside the exchange-image window is rejected without aborting optimization from a valid initial point.
- Band interpolation uses unaliased Gaussian overlap blocks and checks their equality to the converged overlap on every original SCF grid point. Raw-only block construction and image pruning avoid redundant matrix allocations.
- Off-grid finite Berry links use endpoint-metric polar transport. This preserves the model's infinitesimal field connection and avoids changing metric eigenvalues to conceal a failed eigensolve. Geometry DFPT retains its matched overlap/derivative family; that derivative path has not been replaced by off-grid transport.
- Seven real crystal phases were tested in atomic and cell relaxation modes. Local coordination, nearest distances and inversion symmetry are audited independently of numerical convergence. Gamma-point phase departure and incomplete calculations remain recorded rather than certified as experimentally correct.

- Chern/Wannier drivers allow internal occupied degeneracies but refuse a gap closing across the occupation boundary, ambiguous half-quantum/principal-branch phases and disagreement between winding and plaquette results. Berry-dipole tensors outside the finite-step flux-resolution criterion are refused. These checks do not introduce a general nodal-metal response model.
- Time-unlimited LiF 222 relaxation ended with cell/atom convergence in 8 iterations; fixed-cell relaxation reached its 60-iteration limit without force convergence. The cell result retains FCC angles but compresses the experimental nearest distance by about 9%, so experimental accuracy is not certified.

### Final cause corrections and performance validation (2026-10-09)

- Fractional ROKS retains occupation-scaled preconditioning and updates occupations through joint convergence. A small exact residual Newton solve handles near-stationary fractional references without relaxing the requested criteria.
- Metallic Gamma response uses real occupation unknowns and checked independent-triangle Hermitian density congruences. The deformation-potential and metallic free-energy regressions now pass with the original response guards.
- Positive SASA accessibility is no longer truncated at 1e-6. The local ALPB derivative regression distinguishes physical C1 boundaries from a differentiable local stencil.
- Off-grid bands interpolate the Hamiltonian in symmetric orthogonal AO coordinates and differentiate the same matched pencil through matrix-root Sylvester equations. This removes the artificial ionic gap closure and half-quantum branch seen in earlier verification.
- Anharmonic quadruple assembly reuses identical scalar inputs within each quadruple and intensity assembly reuses the same harmonic reference. Five full reports are numerically identical with scalar reuse disabled; measured speedups are 1.87 to 2.95.
- Leading equilibrium J=0 Coriolis corrections and the potential ground-state perturbation are included. The earlier potential-only description above is historical. Full rotational/variational polyad treatment remains outside this implementation.
- Chemical-potential solves balance thermal electron/hole tails in logarithmic arithmetic, including wide gaps whose electron counts round to integers.
- Validation source references are relative to `tests/../src`, native parameter fallbacks are relative, and release builds remap local source/home paths. The ZIP packaging helper remains outside the distributed codebase.

- Hermitian k derivatives pair real-space adjoint images before cancellation. Matrix-root derivatives use checked independent-triangle congruences and adjoint product-rule pairs instead of independent opposing accumulations.
- The orthogonal interpolation grid reconstructs the Hermitian pencil from the validated SCF eigensystem and metric, retaining the existing grid-fidelity thresholds for a changed periodic representative.
- Opposite-image lookup uses an O(image count) index with the original roundoff fallback. The image sum order and physical terms are unchanged.
- All eight Python packaging tests pass with NumPy 2.3.5 present, including the optional ASE-absence branch that was skipped in the earlier environment.
