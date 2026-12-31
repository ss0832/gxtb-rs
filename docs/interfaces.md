# Command line, Python and ASE

How to call `gxtb-rs` from the shell, from native Python (atomic units) and through the ASE calculator (eV / Angstrom), followed by the feature matrix that lists every feature on all three surfaces. The exhaustive generated signatures are in [reference.md](reference.md).

Contents:

- [Rust single points](#rust-single-points)
- [Command-line usage](#command-line-usage)
- [Python API (native, atomic units)](#python-api-native-atomic-units)
- [ASE calculator (eV / Angstrom)](#ase-calculator-ev--angstrom)
- [API reference: every feature, on all three surfaces](#api-reference-every-feature-on-all-three-surfaces)

## Rust single points

Set `GeneratedScfOptions::include_derivative_buffers` to `false` for a
generated-SCF energy request. The result still provides the energy
breakdown and any assembled shell potential.
`CalculationResult::cartesian_gradient()` returns `None` in this mode
and the gradient vector is empty. When gradients are requested, the
method returns one three-component Cartesian gradient per atom in
hartree/bohr.

## Command-line usage

Every observable the crate computes has a command-line flag where one makes
sense: the `id` column of the feature matrix in the [README](../README.md) is
that flag name, and `gxtb-rs --help` prints the complete list. This page
documents the core flag families and what each one changes. The complete
`--help`, every subcommand's `--help` and `--help-all` are captured in the
generated [reference/cli.md](reference.md#command-line-reference); the `roks` and `mrsf`
commands are explained in [mrsf.md](excited-states-and-magnetism.md#mrsf-g-xtb-and-ro-g-xtb).

```sh
cargo build --release
target/release/gxtb-rs --params data/parameters [--charge N] [--uhf N] \
    [--efield Ex,Ey,Ez] [--opt] [--opt-output final.xyz] \
    [--opt-traj path.traj] [--hessian|--hessian-analytic|--hessian-numerical] \
    [--hessian-save PATH] \
    [--td N] [--polarizability] [--ir] [--raman] \
    [--kpoints n1 n2 n3] [--stress] [--cell-opt] \
    [--orbitals] \
    [--scf-max-cycles N] [--scf-energy-tol X] [--scf-density-tol X] \
    [--scf-residual-tol X] \
    [--set-param NAME[IDX]=VALUE] [--scale-term NAME=FACTOR] molecule.xyz
```

A periodic run is triggered by a `Lattice="…"` in the extended-XYZ comment
line (see [periodic.md](periodic.md)); `--kpoints`, `--stress`, and
`--cell-opt` then apply, and `--td` runs the periodic (velocity-gauge) TD.

Input coordinates are Angstrom; the output reports the per-term energy
decomposition (Hartree), the molecular dipole moment (a.u. and Debye), and
the analytic gradient (Hartree/Bohr).

**The dipole line is molecular only.** For a cell, `dipole_au` says so and
names what to use instead, rather than printing a number: `Σ_A q_A r_A` is
built from the position operator, which on the Born–von-Kármán torus is
`i ∂/∂k`. Translating one basis atom by a lattice vector maps the crystal
onto itself and changes the sum — measured on rock-salt NaCl at `a = 5.6 Å`,
`|μ| = 8.460008` a.u. with Cl at `a/2(1,1,1)` against `4.884388` a.u. with Cl
at `a/2(1,1,1) − a₁`, while the total energy agrees to all twelve printed
digits (`−622.499456566967` Eh) and the pressure to every digit of
`25.480301` GPa. The periodic objects that exist are `--berry-polarization`
(modulo its quantum) and `--born-charges`; a slab's vacuum-axis dipole and the
tin-foil term it feeds are in the stack report under `--scf-verbose`.

Additional modes:

- `--efield Ex,Ey,Ez` applies a uniform external electric field (atomic
  units); it polarizes the SCF density and adds `E = -F . mu` with consistent
  analytic forces (validated: `dE/dF = -mu` and force finite differences).
- `--opt` runs the built-in L-BFGS geometry optimization on the analytic
  gradient (the minimal path when ASE is not available) and writes
  `<input>.opt.xyz`.
- `--opt-output PATH` overrides the final optimized XYZ path.
- `--opt-traj PATH` streams accepted optimization frames directly to a
  multi-frame XYZ trajectory file (one frame at a time; coordinates are not
  retained in memory).
- `--hessian` computes the Hessian and prints harmonic frequencies; combine
  with `--opt` for frequencies at the optimized geometry. Analytic by default
  (the fully-analytic relaxed Hessian, one SCF — same as `--hessian-analytic`);
  `--hessian-numerical` selects the central-difference reference path instead
  (2·3N analytic-gradient evaluations, in parallel). Both engines cover
  closed- and open-shell input, molecular and periodic (Γ point).
- `--hessian-analytic` names the default engine explicitly, the **analytic
  relaxed Hessian**: the
  frozen-density Hessian of every g-xTB term plus the coupled-perturbed
  SCF density relaxation (CPHF closed-shell / coupled UCPHF open-shell, routed
  automatically), with fully-analytic Fock geometry derivatives `dF/dR|_P` for
  every production channel (H0, all charge orders, repulsion/D4 charge, ACP,
  MFX/OFX/VSH exchange, AES multipoles, external field; per-spin for UHF). It
  runs one SCF instead of `2*3N`, and is validated against the numerical Hessian
  at ~1e-5 absolute (~2e-7 vs Richardson-extrapolated references) on the
  acceptance suite. The same engine is available in the library as
  `analytic_hessian(...)` / `HessianOptions { method: HessianMethod::Analytic }`
  and in both Python APIs via `method="analytic"`. It is **fully closed-form**:
  every term — the frozen-density blocks (AES, unified λ-RI / MFX / BOCORR
  exchange for RHF and UHF, H0 anisotropy, scaled-overlap PP), the EEQ-BC charge
  first and second response (exact implicit differentiation), the q-vSZP
  dynamic-basis `d²coeff/dR²` chain, the full `d²S/dR²` (PP+PC+CC), the ACP
  projector-overlap derivatives, the D4 two-body/ATM geometry Hessian, and the
  CPHF/UCPHF density relaxation — is analytic, with no finite differences on the
  analytic path (the numerical Hessian remains available as a cross-check). The
  frozen-density term blocks and the CPHF metric contraction are rayon-parallel,
  and the coupled-perturbed metric response is contracted on the fly (peak
  memory scales as the Hessian size, not the per-coordinate density responses).
- `--hessian-save PATH` writes the raw Cartesian Hessian matrix
  (Hartree/Bohr^2) to `PATH`: a `# header` comment line followed by `3N` rows of
  whitespace-separated `%.12e` values, directly loadable with `numpy.loadtxt`.
  Combine it with `--hessian` or `--hessian-analytic` to keep the matrix for
  offline normal-mode / thermochemistry post-processing without recomputing it.
- `--orbitals` prints the converged SCC electronic state (orbital energies,
  occupations, HOMO/LUMO and the HOMO–LUMO gap; restricted or per-spin). The
  HOMO/LUMO/gap summary is printed on every run.
- `--scf-max-cycles N` / `--scf-energy-tol X` / `--scf-density-tol X` /
  `--scf-residual-tol X` override the SCC convergence controls. The defaults
  reproduce the official g-xTB v2.0.1 criteria; these flags are for tightening
  or loosening convergence, not part of the reference behaviour.
- `--scale-term name=factor` applies a per-term model correction (energy and
  the term's gradient contribution together); see
  `CalculationOptions::term_scales` for the key list.
- `--td N` computes the `N` lowest TD-g-xTB excited states (block-Davidson
  linear response on the exact g-xTB kernel; TDA by default) and prints a
  spectrum table (Eh / eV / nm, length- and velocity-gauge oscillator
  strengths, dominant single-orbital transitions). Closed-shell references
  give spin-adapted singlets (`--td-triplets` for triplets); open-shell
  references (`--uhf N`) give M_s-conserving UHF-TDA states.
- `--td-full` switches to full RPA (Casida). By default the exchange acts on
  the symmetric part of the transition density alone, `(A−B)` is diagonal, and
  RPA is solved in Casida's Hermitian `Ω = Δ^½(A+B)Δ^½` form. RPA instabilities
  (`ω² ≤ 0`) are reported as explicit errors.
- `--diffuse` with `--td` (`diffuse=True` in `excitations` and
  `GxTB.get_excitations`) adds diffuse functions to the space of the excited
  electron, without two-electron integrals. It gives energies, strengths and,
  with `--td-state K` (`gradient_state=K`), the analytic gradient of isolated
  closed-shell molecules of H, C, N and O. They are likely wrong, and every run
  warns so. `--excitation-shifts` and `--shift-derivatives-save`
  (`excitation_shifts=`) add per-shell corrections and give the derivatives
  with respect to them ([model](diffuse-response.md#excitation-energies)).
- `--time-odd-exchange` with `--td` (`time_odd_exchange=True` in
  `excitations`, `td_ecd`, `GxTB.get_excitations` and `GxTB.get_td_ecd`) lets
  the exchange act on the antisymmetric part too. TDA then holds the whole
  electron–hole attraction instead of one half, and valence energies move down
  by electronvolts. Static polarizabilities do not change. It serves TDA and
  RPA, singlets and triplets, closed and open shells, energies and strengths;
  `--td-hessian` refuses it, and so does `--td-state` without `--diffuse`. The
  energies have not been compared with reference data and are likely wrong;
  every run warns so.
- `--td-state K` (1-based, with `--td`) also computes the **analytic
  excited-state gradient** of state `K` (Furche-type Z-vector; singlets,
  triplets and open shells, TDA and RPA, molecules and cells) and prints `dω/dR` plus the total excited-state gradient. Every
  response quantity — the third-derivative kernel `g[D,D]`, the
  kernel-geometry term `∂𝒦/∂R`, the field coupling — is closed-form analytic
  (validated against finite differences at ≤1e-5 Eh/bohr, most channels to
  ~1e-13).
- `--td-hessian K` (1-based, with `--td`) also computes the **analytic
  excited-state Hessian** `d²E/dR²` of state `K` plus its projected
  excited-state frequencies. The report prints `omega` (Eh), the permutation
  asymmetry `|H_ab − H_ba| / max |H|` (measured, never symmetrized), the
  Brillouin residual and amplitude orthogonality, the projected frequencies in
  cm⁻¹, and the design §2.2 verdict. It takes every isolated root of a closed
  shell (singlet, or triplet with `--td-triplets`) and of an open shell
  (`--uhf N`, collinear UHF), TDA and RPA (`--td-full`), of a molecule or a
  periodic cell. A root degenerate with another has no Cartesian Hessian of
  its own, except the lowest restricted TDA doublet when one branch stays
  lowest for all displacements.

  In a cell the excitations are those of the Γ point, and with
  `--kpoints N1 N2 N3` those of the Born–von Kármán supercell, whose atoms the
  gradient and Hessian then list with the `a1` translation slowest. The
  Hessian of a cell costs far more than its gradient, because every pair of
  coordinates repeats the lattice sums.
- `--multipole-rank N` caps the Cartesian multipoles printed per single point
  (rank 2 = quadrupole through N; default 4 = hexadecapole, maximum 8).
  Molecular only.
- `--td-ecd` (with `--td N`, molecular only) adds the **ECD rotatory
  strengths** `R_n = Im(⟨0|μ|n⟩·⟨n|m|0⟩)` of every TD state, in both gauges
  (design §8 magnetic follow-up, ECD rotatory strengths). The operators are `μ = −e r = −r`
  and `m = −L/2c`, and the angular momentum is referred to one global gauge
  origin at `(0, 0, 0)` bohr — the same point the position operator uses. The
  table prints `E/eV`, `nm`, `R(length)` and `R(velocity)` in **10⁻⁴⁰ esu² cm²**
  (the unit other programs print; `1` a.u. of this module's `R` = `64604.7 ×
  10⁻⁴⁰` cgs — the literature's `471.44` is the same physical conversion in the
  `c`-free atomic convention, `471.443 × c`), the length-gauge `f`, and the
  `vel/len` ratio.
  - `R(velocity)` is **origin invariant structurally** (`w·(e×w) ≡ 0`);
    `R(length)` shifts by the closed form `+(1/2c)·d·(e×w)` under `O → O + e`,
    and that shift is a MEASURE of basis incompleteness rather than a knob.
  - The `vel/len` ratio is `[experimental]`: the two gauges agree only in a
    complete basis. Its SIGN is a convention check, its magnitude a basis
    diagnostic.
  - `--td-ecd-giao` computes the length-gauge London residue of a
    field-free molecular reference with integer occupations. It uses
    pair-midpoint London orbitals and an RPA with both parity sectors of the
    Fock kernel. The reference can be a restricted singlet or a
    spin-conserving collinear open shell. `--td-ecd-giao-full-phase` places
    the magnetic phase inside the AO operator integrals, and
    `--td-ecd-giao-tda` uses the Tamm-Dancoff excitations. Use `--td N` to
    request a different number of states from the default of five. A crystal
    gives its vertical excitations per primitive cell on the `--kpoints` mesh.
  - Triplets (`--td-triplets`) give exact zeros — `r` and `L` are spin-free,
    so the transition moments vanish by SPIN selection, not by deferral.
    `--td-ecd` contracts moments about one origin and refuses a crystal; use
    `--td-ecd-giao` there. `--td-ecd` without `--td N` is refused BEFORE the SCF.
- `--td-spectrum PATH` writes a stick + Gaussian-broadened spectrum data file
  (`--td-broadening EV` sets sigma, default 0.4 eV). With `--td-ecd` it gains
  two stick columns (`R_length`, `R_velocity` in 10⁻⁴⁰ cgs) and two grid
  columns. **Broadening convention**: every curve, absorption and ECD alike, is
  the unit-height Gaussian sum `I(E) = Σ_n A_n exp(−(E − E_n)²/(2σ²))` with
  `A_n = f_n` or `A_n = R_n`. It is an `R`-weighted Gaussian, **not** the molar
  `Δε` in L mol⁻¹ cm⁻¹ (that needs the `1/(2.296e-39 √π Δ)` prefactor, an
  `E_n` weight and a cm⁻¹ abscissa), and the file header says so.
- `--polarizability` prints the static dipole polarizability tensor (a.u.)
  from CPHF/UCPHF linear response. At positive electronic temperature it includes
  the equilibrium occupation and Fermi-level response at fixed particle number.
  See [isothermal polarizability and its measured scope](molecular-response-numerics.md#static-polarizability-with-fractional-occupations).
- `--beta` prints the static first hyperpolarizability `β` (a.u.), the
  symmetric `2n+1` assembly on three field solves. The printed
  `permutation asymmetry` is the error bar: `β` is exactly index-symmetric and
  nothing in the assembly enforces it. `--beta-process P --beta-omega W[,W2]`
  reports the same object at a set of frequency arguments instead, in the
  standard `β(−ω_σ; ω₁, ω₂)` notation: `shg` (second-harmonic generation
  `β(−2ω; ω, ω)`), `eope` (the electro-optic Pockels effect `β(−ω; ω, 0)`),
  `or` (optical rectification `β(0; ω, −ω)`), `sfg` (`β(−(ω₁+ω₂); ω₁, ω₂)`) and
  `dfg` (`β(−(ω₁−ω₂); ω₁, −ω₂)`); `static` is the default and is `--beta`
  itself. `ω` is a magnitude in Hartree — the process fixes the signs — and a
  named process without one, or `static` with one, is refused before the SCF.
  An undamped finite-frequency process uses the `2n+1` assembly on three first-order
  paired legs per `|ω|` group and no second-order pair (six solves for
  shg / eope / or, nine for sfg / dfg). Closed and collinear open shells are supported, with each leg tested
  against the lowest RPA excitation before any solve. The three printed
  permutation numbers mean three things: the input-leg residual is a gate,
  the output-leg residual is measured (with the count saying whether the
  arguments gave anything to compare), and the Kleinman residual is
  dispersion at finite frequency. A positive `--beta-damping G` or `--gamma-damping G`
  solves the complex density response and reports both Cartesian tensors. The width
  is in Hartree per incident field. [Frequency and damping conventions](damped-nonlinear-response.md).
- `--gamma` prints the static second hyperpolarizability `γ`
  (a.u., `e⁴a₀⁴Eh⁻³`), the analytic `2n+2` assembly: three first-order field
  legs and six second-order field pairs, **nine response solves for all 81
  components and independently of the atom count**. `gamma_iso` is the fluid
  average `1/15 Σ_ab [γ_aabb + γ_abab + γ_abba]`. The printed
  `pairing asymmetry` is the error bar the assembly measures on itself — the
  two sides of `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` are built from
  different arithmetic. The molecular response supports closed and collinear open
  shells. It includes a static field bias, fixed-geometry NN parameter shifts and
  the quadratic charge response of ALPB or electrostatic CPCM. Full CPCM-X
  requires the higher derivatives of its nonlinear restoring free energy.
- `--hyper-raman` prints `∂β/∂R` (a.u. per bohr) for every Cartesian
  coordinate — the mixed `2n+2` engine on one nuclear slot and three field
  slots. Expensive: all 27 field-index orders are assembled in their own slot
  order per coordinate, so the Kleinman asymmetry is measured rather than
  hidden.
- `--multipole-gradient N` prints the analytic coordinate derivative
  `dM^(N)/dR` of the molecular multipole, the CLI surface of
  `multipole::molecular_multipole_gradient` (which the Python and ASE surfaces
  already had). Two things it does deliberately:
  - the origin is the **centre of mass**, like the printed multipole block, so
    the derivative is not a function of where the molecule sits in the file;
  - the translational sum rule is reported as a residual against its **analytic
    value** `n·sym[ê_a ⊗ M^(n−1)]`, not against zero. Only the rank-1 moment of
    a neutral system has a vanishing sum, so checking every rank against zero
    would flag correct higher moments as broken.
  `--multipole-gradient-convention` selects the moment (default `cartesian`;
  rank 1 is identical in all three). The raw Cartesian rank 2 and every rank
  above 2 are typed refusals that name the missing ingredient. A periodic cell
  is refused by the library itself: `Σ q rⁿ` is built from the position
  operator, which is not defined on the Born–von-Kármán torus — use
  `--berry-polarization` and `--born-charges` there.
- `--nmr-spectrum PATH` writes the stick list and a **Lorentzian**-broadened
  NMR spectrum, one column per element on a common ppm axis (implies
  `--nmr-shielding`). Two things the header states and this text repeats
  because they are the two ways such a file is misread:
  - **without `--nmr-reference` the axis is the absolute shielding `σ`, not a
    chemical shift.** A shift needs a reference compound computed at the same
    level; a literature TMS number would silently mix two levels of theory, so
    none is invented. `--nmr-reference EL=SIGMA_PPM` converts that element's
    axis to `δ = σ_ref − σ`, and giving one for any element then REQUIRES one
    for every element present.
  - **the intensity is one unit-area line per nucleus.** Natural abundance,
    relaxation and the nuclear Overhauser effect are not modelled, so the curve
    is a density of computed nuclei, not an experimental intensity.
  The line shape is Lorentzian because an NMR line is the Fourier transform of
  an exponentially decaying FID; `--nmr-broadening` is therefore a FWHM
  (default 0.01 ppm), not the Gaussian `σ` that `--vib-broadening` takes.
- `--unrestricted` runs the unrestricted SCF on a closed-shell singlet
  (`Nα = Nβ = N/2`, the broken-symmetry `M_s = 0` basin). Restricted is the
  default and stays bit-identical; this is what lets a singlet reach a lower
  UHF solution. It is always your choice: `--stab-follow` never switches a
  restricted run to UHF (it reports an RHF → UHF instability and follows only
  internal channels); `--unrestricted --stab-follow` follows the UHF's own
  internal instability into the broken-symmetry basin. Refused with a
  multiplicity other than 1, with an odd electron count and with `--kpoints`.
- `--ir` computes per-mode **IR intensities** (km/mol) by contracting the
  atomic polar tensor `dμ/dR` with mass-weighted normal modes. The analytic
  molecular tensor includes the occupation and chemical-potential response at
  positive `--etemp`. The Hessian is analytic by default. The
  `--hessian-numerical` switch selects a difference of gradients.
- `--raman` computes per-mode **Raman activities** (Å⁴/amu) through
  `45a'² + 7γ'²`, and depolarization ratios from `dα/dR` (bohr²).
  Analytic fixed-basis molecular Raman supports a static electric bias and
  positive electronic temperature. The closed-shell gas-phase and ALPB routes
  use three field responses and six field pairs. The thermal gas-phase
  open-shell route uses the same nine coupled solves at fixed spin populations.
  The integer-occupation gas-phase open-shell route uses `3N + 3` coupled
  UCPHF solves. CPCM-X, solvated open shells, and iterated basis charges use
  central differences of the applicable static polarizability where available.
  The report gives the reason and derivative provenance for that route.
  `--vib-step` sets the displacement in bohr (default 0.005).
  `--diffuse` takes `dα/dR`, and the tensor of `--polarizability`, from a
  response with added diffuse functions ([model, elements and
  accuracy](diffuse-response.md)); `--diffuse-memory-limit MIB` bounds its
  matrices.
  [Porezag and Pederson](https://doi.org/10.1103/PhysRevB.54.7830) ·
  [Mermin](https://doi.org/10.1103/PhysRev.137.A1441)
- `--ir-spectrum PATH` / `--raman-spectrum PATH` write stick + Gaussian-
  broadened spectrum data files on a cm⁻¹ grid (`--vib-broadening` sets
  sigma, default 10 cm⁻¹); they imply `--ir`/`--raman`.
- `--apt-save PATH` / `--dalphadr-save PATH` save the **raw tensors**:
  `dμ/dR` as 3N×3 and `dα/dR` as 3N×9 (row-major 3×3) text in atomic units,
  `numpy.loadtxt`-loadable.
- `--elastic` prints the Voigt 6×6 elastic tensor `C_IJ` (Eh/bohr³ and GPa),
  the Voigt bulk modulus and the Cauchy/Zener diagnostics. Since design §7
  (strain response) the default route is **analytic**: the `2n+1` second derivative
  `V·C_IJ = E^{(εε)}_frozen + Tr[F^{(ε_I)}P^{(ε_J)}] − Tr[S^{(ε_I)}W^{(ε_J)}]`
  over the six Voigt strain CPHF solves — one SCF, one frozen-functional Jet
  pass, six solves, and no finite difference in the value, so
  `--elastic-strain-step` is inert on it. The run also prints the measured
  interchange asymmetry `max |C_IJ − C_JI|`, which the assembly never
  symmetrizes away. `--elastic-relax-ions` gives the relaxed-ion tensor
  `C^rel = C − (1/V)ΛᵀΦ⁺Λ` from the analytic internal-strain tensor and one
  Γ Hessian (instead of 13 L-BFGS relaxations), and additionally prints
  `max |Λ|`, its acoustic-sum-rule residual and how many Hessian modes the
  pseudo-inverse kept.
- `--elastic-fd` selects the **finite-difference cross gate** instead: central
  differences of the analytic stress over the six Voigt probes (12 stress
  SCFs, 13 with `--elastic-relax-ions`). design §15(a) keeps it; it is also the
  route for everything the analytic one refuses by name — an open shell,
  `--efield`, `--alpb`/`--cpcmx`, a finite `--etemp`, the iterated q-vSZP
  basis — which `--elastic` falls back to with the reason printed on stdout,
  never silently.
- `--elastic-moduli` prints the Born stability verdict and, when it passes, the
  Voigt/Reuss/Hill bulk and shear moduli, Young's modulus, the Poisson ratio,
  the Zener (cubic only) and universal anisotropy indices, the isotropic sound
  velocities and the elastic Debye temperature. It builds its own tensor, on
  the same route `--elastic` and `--christoffel` take — analytic `2n+1` by
  default, the finite-difference cross gate under `--elastic-fd` or when the
  analytic route is blocked — and **prints which one on a `source:` line**,
  because the two are different objects away from a stress-free reference (see
  the bullet below). Until it took the finite-difference route
  unconditionally, so `--elastic --elastic-moduli` in one command line printed
  an analytic `C` and then a Born verdict computed from the finite-difference
  `B`: on Γ-only NaCl at `a = 5.6 Å` that was `C44 = +1.198` GPa beside
  `B44 = −11.542` GPa, i.e. a shear instability the energy Hessian does not
  have. Passing both flags still builds the tensor twice; pass only the one you
  need if the cost matters.
- **The two routes agree only at a stress-free cell.** The analytic route is
  the energy second derivative `C_IJ = (1/V₀)∂²E/∂v_I∂v_J` (symmetric); the
  finite-difference route is the stress–strain coefficient `B_IJ = ∂σ_I/∂v_J`,
  and `B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J` with `σ` the reference stress and
  `ε^J` the unit Voigt probe. At a cell that is not at its equilibrium volume
  the off-diagonal and shear entries therefore differ at the size of the
  stress (a He cell far from equilibrium: `C12` −3.49e-4 on `--elastic-fd`,
  −2.95e-5 on `--elastic`, with `C11` identical) — that is a definition, not
  a disagreement, and a test asserts the identity. Relax the cell
  (`--cell-opt`) before reading elastic constants as material properties.

### Crystal lattice IR, `ε(ω)` and reflectivity (`--crystal-ir N1 N2 N3`)

```text
  ε_αβ(ω) = ε∞_αβ + (4π/V) Σ_m S^m_αβ / (ω_m² − ω² − iγω)
  R_α(ω)  = |(√ε_αα(ω) − 1)/(√ε_αα(ω) + 1)|²
```

- **`γ` is an input and is never modelled.** It stands for anharmonic decay,
  isotope and defect scattering and instrumental width, none of which a
  harmonic spectrum contains. `--crystal-ir-damping` is required, the value is
  echoed in the report and in the spectrum file's header, and `γ ≤ 0` is
  refused (at `γ = 0` the dielectric function has a real pole and `R(ω_m)` is
  not a number). `ε∞` is an input too and is equally required.
- **The spectrum must be the transverse one.** `ε(ω)` sums the ionic response
  to the macroscopic field, which the LO–to splitting has already put into an
  LO-split spectrum — using it counts the field twice. The module cannot check
  which it was given, so the declaration is the caller's and is echoed
  everywhere; the Python/ASE surfaces accept `declaration="lo-split"` purely
  so that it can be refused by name.
- **Two gates run on every call and refuse rather than report.** The
  Lyddane–Sachs–Teller identity `ε(0)/ε∞ = Π_m (ω_LO/ω_TO)²`, with the LO
  spectrum obtained by adding the Ewald-split dipole–dipole kernel's
  non-analytic term to the Γ dynamical matrix — an independent assembly, so
  the gate falsifies the prefactor, mass-weighting and volume conventions (not
  `Z*` itself, and the report says so). And the acoustic branches carrying
  Zero oscillator strength, asserted on their computed mode effective charge
  rather than by skipping them: a rigid translation's charge is the acoustic
  sum of the Born charges, so asserting it is zero checks the charges, while
  stepping over the mode checks nothing.
- **The numerically hostile part is handled and measured.** `ω_m² − ω²` is
  computed as `(ω_m − ω)(ω_m + ω)`, never as a difference of two squares; the
  complex division is Smith's algorithm, so `ε(ω = 0)` is bit-identical to the
  static tensor and a lightly damped mode far from resonance cannot overflow
  the `a² + b²` of the textbook form; and the conditioning of the signed mode
  sum, `max Σ|term| / |Σ term|`, is reported rather than assumed benign.

### Electron-phonon coupling, `α²F(ω)`, `λ` and `T_c` (`--elph N1 N2 N3`)

```text
  g^b_mn(k,q) = 𝔉^b_q(k)_mn − ½(ε_m(k+q) + ε_n(k)) 𝔰^b_q(k)_mn
  g^ν_mn(k,q) = Σ_b e^ν_b g^b_mn / √(2 M_b ω_qν)
  α²F(ω)      = (1/N(E_F)) Σ_qν w_q Σ_kmn w_k |g^ν_mn|²
                δ_σF(ε_n(k) − E_F) δ_σF(ε_m(k+q) − E_F) δ_σph(ω − ω_qν)
  λ           = 2 ∫ α²F(ω)/ω dω,   ω_log = exp[(2/λ) ∫ (α²F/ω) ln ω dω]
  T_c         = (ω_log/1.2) exp[−1.04(1 + λ)/(λ − μ*(1 + 0.62λ))]
```

In a collinear calculation, solve the nuclear response for α and β jointly
with the SCC kernel and retain their separate screened Fock derivatives.
The Cartesian vertex is in Eh/bohr. Its zero-point-amplitude projection uses
the mass-weighted phonon eigenvector and masses in electron masses, giving
Eh. The SCF fixes each spin population. Both Fermi factors of a transition
refer to that spin channel's chemical potential. The spectral file includes
the spin columns as well as the aggregate
`(N_α α²F_α + N_β α²F_β)/(N_α + N_β)`. The combined DOS is per primitive
cell and the individual DOS is per spin per primitive cell, in Eh⁻¹. When
both spins coincide, the aggregate reduces to the restricted result. The
aggregate is an electron–phonon spectral function, and no Allen–Dynes
pairing temperature is assigned to it. The restricted path retains its
per-spin DOS and Allen–Dynes fit. The open-shell vertex is available as
`dfpt::elph::cartesian_spin_vertices_at_q` in Rust. The CLI, Python and
ASE use the same Rust spectral driver. [de Gironcoli (1995)](https://doi.org/10.1103/PhysRevB.51.6773), [Savrasov and Savrasov (1996)](https://doi.org/10.1103/PhysRevB.54.16487), [Moseni, Wilson and Coh (2024)](https://doi.org/10.1103/PhysRevMaterials.8.114425)

- **What g-xTB can and cannot say about `λ`.** g-xTB is a semiempirical,
  minimal-valence, tight-binding-like model whose parameters were fitted to
  energies, geometries and a few response properties — never to a deformation
  potential, which is exactly what `g` is. The minimal basis has no on-site
  polarization channels to relax with, and the screening inside `g` is the
  model's own SCC kernel rather than a first-principles `δV_H + δV_xc`. So the
  `λ` here is **internally consistent** with the bands and phonons this crate
  reports, and relative trends between similar systems computed the same way
  may mean something — but it is **not a predicted material `λ`**, and the
  `T_c` built on it is a number about the model. Every surface prints that
  sentence.
- **`T_c` is a fit formula.** Allen and Dynes fitted the expression above to
  numerical solutions of the isotropic Eliashberg equations. It is not a
  solution of them, it carries their assumptions, and it is known to
  underestimate `T_c` for `λ ≳ 1.5`. The imaginary-axis Eliashberg solver is a
  typed `NotImplemented` (the Eliashberg solver) naming the Matsubara grid, the
  self-consistent `Z`/`Δ` iteration and the `T_c` bisection that are missing;
  the report prints that refusal too, so the fit can never be mistaken for the
  thing it fits.
- **Two smearings, on two scales, both inputs.** `--elph-smearing` is `σ_F`,
  the electronic width of the Fermi-surface double delta (and the width
  `N(E_F)` is computed with, on the same k grid, so the `1/N(E_F)` and the
  deltas cannot come from different conventions). `--elph-phonon-smearing` is
  `σ_ph`, the width of `δ(ω − ω_qν)`, four orders of magnitude below. One
  number cannot serve both: on a chain whose highest branch is 261 cm⁻¹, the
  electronic `σ` of 0.01 Eh is a 2195 cm⁻¹ Gaussian and the resulting `ω_log`
  describes the Gaussian. Both are required, both are echoed, and the report
  prints `σ_ph/ω_max` and warns above 0.1.
- **`μ*` is an input and `λ` is never quoted without its sweep.**
  `--elph-mu-star` is required and is echoed beside every `T_c`.
  `--elph-smearing-ladder` sweeps `σ_F` at fixed `σ_ph` (so the curve shows
  One convergence) and defaults to `2σ_F, σ_F, σ_F/2` rather than to nothing.
- **Acoustic and imaginary branches are excluded and named.** The mode vertex
  carries `1/√(2Mω)`, which has no limit at `ω → 0`; a coupling there would be
  an artefact of whatever floor produced it. `--elph-acoustic-cutoff` (default
  10 cm⁻¹) sets the line and every excluded branch is printed with its
  frequency.
- **A metal, or a refusal — and "smeared" is not the same as "metallic".** The
  Fermi-surface double delta needs a smeared ground state; on an integer-filled
  one the route refuses rather than integrating a Gaussian against nothing.
  But a positive electronic temperature does not make a gapped cell a metal, so
  the report also prints **how far the nearest band on the k grid is from
  `E_F`, in units of `σ_F`**, and warns above 3: past that, `N(E_F)` is the
  Tail of the Gaussian rather than a density of states, and every `λ` divided
  by it is a statement about the smearing. It is reported and not refused,
  because a coarse k grid can make a real metal look gapped and the threshold
  would be a number nobody chose. (On a stretched Li chain the CLI reports
  4.808 `σ_F` and `N(E_F) = 3.0e-4 Eh⁻¹`; the `λ` there is 0 for that reason
  and not because the coupling was computed to be small.)
- **A hole in the mesh blocks `λ` entirely.** Each `q` factor must divide the
  BvK replication (an off-torus `q` has no commensurate `k+q`). If any `q` of
  the mesh is refused by the DFPT route, the per-`q` frequencies are still
  printed but `λ`, `ω_log` and `T_c` are not produced at all, and `--elph-save`
  writes nothing: a Brillouin-zone average with a hole in it is a wrong
  average, not a smaller one.
- **What it costs, measured.** The `DynmatQInputs` build dominates: 48.3 s at
  `[2,1,1]` and 239.0 s at `[4,1,1]` on a dimerized Li chain (16.6–27.2 s when
  the release binary is warm), against 0.02–0.16 s for all `3N` solves at one
  `q`. The driver runs those solves twice per `q` — once for the frequencies
  and eigenvectors, once for the vertex — a deliberate 2× on 0.05 % of the
  total, because fusing them would mean a second assembly path for `D(q)`.
  design §12 (the heavy-gate backlog) carries the numbers.

### Electrostriction and higher-order piezoelectricity (`--electrostriction`, `--piezo-higher`)

```text
  M_ijkl        = (1/4pi) d eps_inf_ij / d eps_kl                        (E.1)
  d e_aI / d F_b = M_ab,I + chi_ab tr(eps^(I))                           (H.3)
  s_aIJ         = d e_aI / d v_J + e_aI tr(eps^(J))                      (H.4)
```

- **Both are labelled finite differences, and the analytic routes are typed
  refusals that name what is missing.** design §13's row gives the `(ε,F,F)`
  tuple's second-order requirement as `−`: the `2n+1` theorem needs only `U^ε`
  and `U^F`, and this crate has both. It cannot use them together, and the
  obstruction is structural rather than unfinished work: the analytic field
  slot is MOLECULAR-ONLY (`response::raman` and `response::hyperpolarizability`
  both refuse `molecule.cell().is_some()`, because under PBC the uniform field
  is a `d/dk` perturbation), the strain slot requires a cell
  (`elastic::strained_molecule`), and a finite applied field under PBC is
  refused at the SCF itself. So `--electrostriction-route analytic` names two
  concrete missing objects — `F^{(F ε)}_frozen` under PBC (the strain
  derivative of the Bloch field coupling `Ω(k) = CᴴX(k)C + iU^k`, whose `X(k)`
  is the `CONV-POS` ket-cell position operator, so its strain derivative mixes
  the cell metric into the `∂_k` leg) and a strain perturbation on the BvK k
  stack — and `--piezo-higher-route analytic` adds a third, the second-order
  strain response `U^{(εε)}` that the fourth-order elastic route already names
  as absent.
- **Proper `∂e/∂F` at fixed Cartesian field** is assembled from the
  electrostriction tensor `M = ∂χ/∂v` and two geometric terms. With `B`
  the unit strain deformation, the result is `M + χ tr(B) − Bχ`. The
  volume term scales the cell polarization and the last term transports the
  polarization vector. The native Python and ASE field reports include the
  three contributions, and `convention_residual` measures their reconstruction.
  [Vanderbilt (2000)](https://doi.org/10.1016/S0022-3697(99)00273-5)
- **The Maxwell relation needed correcting, and the correction is measured.**
  `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I` is false: the proper tensor carries a `1/V`
  that is re-evaluated at every corner, so the symmetric object is (H.4).
  Measured on the LiH chain: the naive residual is `4.476e-4` on a tensor
  scale of `4.300e-4` — a relative `1.041`, i.e. 100 % wrong — and (H.4) takes
  it to `1.937e-6`, relative `4.5e-3`, a factor of 231. Only commuting
  (normal-strain) pairs are compared: for two shears the affine
  parameterizations do not commute and (H.4) is not the whole relation.
- **Two independent assemblies of `∂e/∂ε`.** The proper tensor directly (19.6)
  and `improper − convective` (19.3) are differenced on the same corners:
  `2.644e-6` apart, relative `6.1e-3`. They are not asserted bitwise and the
  report says why — they sum different products in different orders.
- **The outer step is an order of magnitude coarser than any other strain step
  in this crate, and that is measured, not chosen.** This stencil differences a
  quantity that is itself a central difference, so `e` carries a step-like
  floor that the outer difference divides by `2h`. On the LiH chain the
  step-halving ratio for `∂e_x/∂v_xx` is `−0.4463` at `8e-3`, `−1.9099` at
  `1.6e-2`, `+5.4339` at `3.2e-2` and `+3.7700` at `6.4e-2` — it degrades as
  `h` shrinks, which is a floor reached from above and not a kink. Two
  controls rule out the obvious causes: tightening the SCF by 1000× leaves
  every difference identical to nine significant figures, and removing the
  vacuum (a dense polar tetragonal cell) does not restore the window either.
  An outer step below `4×` the inner one is refused outright. Where the ratio
  cannot be reached the route says so per component (`status_census`,
  `ratio_windows`) and keeps the finest central difference; the convergence
  criterion that remains, and that the gate asserts, is that **the value does
  not move when the outer step is halved** — measured at `5.6e-3` of the
  tensor scale.
- **Clamped and relaxed ion are separate and are never summed.** The
  relaxed-ion value is the measurable one. `--piezo-higher-relax-ions` relaxes
  the positions at fixed cell at every strained corner first, because
  `∂u/∂v = −Φ⁺Λ` is an equilibrium identity and a strained corner is not at
  equilibrium until it has been relaxed; the report says how many corners were
  relaxed and how far the ions moved.
- **What it costs, measured.** One `ε∞` solve is 0.20 s on the LiH chain at
  `[3,1,1]`, so a full six-column `M` is 37 solves ≈ 7.4 s. One piezoelectric
  tensor is 1.21 s there, and one outer direction is six of them; the whole
  `∂e/∂ε` gate with two directions and its halved-step partner is 45 s. On a
  Dense polar cell at `[3,3,1]` one tensor is 49.1 s and one two-direction run
  is 449 s — the same arithmetic, a very different coefficient. design §12 (the heavy-gate backlog)
  carries the numbers.

### Quasi-harmonic thermal expansion (`--qha N1 N2 N3`)

`F(V, T) = E_static(V) + F_vib(V, T)` minimized over volume at each
temperature, giving `V(T)`, the volume expansion coefficient `α_V(T)`, the
isothermal bulk modulus `B_T(T)`, `C_v`, `C_p` and **`C_p − C_v` on its own
line**. That difference is identically zero in the harmonic approximation, so
printing it separately is the point: it is the whole of what the
quasi-harmonic treatment adds.

- **The cost is one analytic supercell Hessian per sampled volume** on the
  `N1×N2×N3` BvK torus. Five volumes by default, so five spectra.
- **`α_V` is an identity, not a difference.** At the minimum `∂F/∂V = 0` for
  every `T`; differentiating that condition gives
  `α_V = (∂S/∂V)_T / B_T`, both of them V-derivatives at fixed `T`. `B_T` is
  the analytic curvature of the fitted equation of state and `(∂S/∂V)_T` the
  analytic derivative of the fitted entropy. Birch–Murnaghan uses the same
  cubic Eulerian-strain basis for free energy, entropy and heat capacity.
  The Vinet route fits entropy as a quadratic in volume and linearly
  interpolates heat capacity between adjacent volumes. The free-energy and
  entropy fit residuals are reported.
- **The grid and the fit are stated** (`--qha-scales`, `--qha-form`), because
  `V(T)` and `B_T(T)` are read off a fit and are only as good as it was.
- **Each volume has a convergence verdict.** The report lists child messages,
  warnings and refusal reasons in `volume_diagnostics`. Static-energy and
  phonon solves must converge for a volume to enter any fit. Imaginary optical
  frequencies are carried in `refused_volumes`. Overall `converged` means
  every sampled volume supplied usable thermodynamics. If fewer than five
  volumes survive, the run reports all refusal reasons and stops.
- **No extrapolation.** A temperature whose fitted minimum falls outside the
  sampled volume range is refused with that reason rather than reported. This
  is the failure mode that makes published QHA expansion curves diverge at
  high `T`.

### Direction-resolved acoustic changes (`--christoffel`)

The incremental acoustic matrix in the current cell, its three branches with
their polarizations, the solid-angle averages and the anisotropic Debye
temperature. Closed-form algebra on one elastic tensor, so the cost is the
tensor's.

- **Quasi-longitudinal is measured.** Each branch carries `|p̂·n̂|`, and the
  branch with the largest one is the quasi-longitudinal branch — not the one
  with the largest eigenvalue. Off a symmetry axis the two can differ, and the
  report says so when they do. Inside a degenerate multiplet the polarizations
  span a plane and the split between its members is an eigensolver artefact;
  the report says that too.
- **An unstable direction is reported, never clamped.** A non-positive
  Christoffel eigenvalue means the crystal lowers its energy under that
  acoustic wave: the branch prints `UNSTABLE` instead of a velocity, the
  negative stiffness is kept so its size is readable, and the solid-angle
  averages are withheld for the whole sphere.
- **Every run says which `C` it used** — the route (analytic `2n+1` by
  default, the finite-difference cross gate under `--christoffel-fd`, with any
  fallback reason printed), clamped or relaxed ion, and the base stress as a
  fraction of `max |C|`. The acoustic operator includes the reference Cauchy stress.
- `--christoffel-strain` applies the six engineering strain components (xx,
  yy, zz, yz, xz, xy) to both the cell and atomic coordinates. The stress,
  tangent and density are evaluated at the deformed configuration.
- This three-dimensional wave equation requires a bulk cell. The native and
  ASE reports give the stiffness in Hartree/bohr³ and wave velocities in m/s.
  [Shams, Destrade and Ogden (2011)](https://doi.org/10.1016/j.wavemoti.2011.04.004)
- `--christoffel-grid N` sets the polar sample count (azimuthal `2N`, default
  24, minimum 4). The quadrature's own error is measured against a half grid
  and printed, rather than assumed.

### Third- and fourth-order elastic constants (`--toec`, `--foec`)

`C⁽³⁾_αβγ = (1/V₀)∂³E/∂ε_α∂ε_β∂ε_γ` and `C⁽⁴⁾` likewise, with `ε` the
Engineering Voigt strain applied additively about the reference cell. These
are **not** the Brugger (Lagrangian-strain) constants of the standard TOEC
tables; the ε↔η conversion mixes in lower-order constants and is left to the
caller. Clamped-ion, `[experimental]`.

- `--toec-route analytic` takes the **`2n+1` third derivative on three strain
  legs**: the six strain response strain CPHF solves (the ones `--elastic` already runs)
  plus one order-3 six-variable frozen-functional pass per evaluated triple,
  with **no strain step anywhere in the value**. All `6³ = 216` ordered
  triples are assembled independently — nothing is scattered from a canonical
  ordering — so the printed permutation (Maxwell) asymmetry compares two
  independent assemblies of the same constant rather than a stencil against
  itself. The strain carriers are analytic in every sector, so the provenance
  is `Analytic` (unlike the Cartesian `F_R` of `--cubic-fc`, whose periodic
  AES rows are the periodic AES F_R ledger item). `rotational_residual` is then reported as not
  Measured: this route builds no `G = V·σ·(1+ε)⁻¹`, and "not measured" is not
  the same as "measured zero". **It is expensive and the report says so before
  it starts**: one order-3 six-variable frozen-functional pass per triple,
  Measured at `903.7 s` of single-thread CPU on a two-atom NaCl Γ cell
  (`143.2 s` fixed for the SCF and the six strain legs), so the full tensor is
  `~2.0e5 s` of CPU there and grows with the cell (design §12 (the heavy-gate backlog)).
- `--toec-route stress-differences` (the default) keeps the stencil route:
  strain second differences of the symmetric probe `T̃ = (1/V₀)∂E/∂ε` built
  per point from the analytic stress, 73 cached stress SCFs. design §15(a)
  keeps it as the cross gate of the analytic route, which is held to it under
  Richardson arbitration (`tests/analytic_toec.rs`).
- `--toec-step` is the amplitude of the stencil route only and is **refused**
  together with `--toec-route`/`--foec-route analytic` — the same rule
  `--cubic-fc-step` follows. A step the analytic route would silently ignore
  is a number the flag does not describe.
- **Both routes are CLAMPED-ION**, and that is refused rather than assumed:
  `--elastic-relax-ions` with `--toec`/`--foec` and nothing that owns the flag
  raises a typed error naming relaxed-ion higher-order elastic constants. A relaxed-ion third-order tensor
  needs the internal-strain relaxation differentiated a third time (analytic
  route) or a position relaxation at every one of the 73/244 probes (stencil
  route); neither exists. With `--elastic` present the flag has an owner and
  the combined run is allowed, with the higher-order tensor clamped-ion.
- `--foec-route analytic` computes the full analytic `C⁽⁴⁾` (analytic fourth-order elastic constants,
  the full tensor since the previous revision): the `2n+2` engine over the 126 unordered
  Voigt quadruples in one call, the 21 distinct strain pairs solved once
  (each pair two frozen-kernel Jet calls plus a second-order strain CPHF),
  the permutation asymmetry measured on independently assembled reversed
  orderings and never imposed. It is expensive — design §12 (the heavy-gate backlog) entry 6 carries
  the measured cost — and the report says which route ran; `--foec` on the
  default (stress-difference) route is unchanged. A molecule is refused
  before any SCF (strain needs a cell).

See also: [periodic.md](periodic.md) for the periodic flags (Lattice=, --kpoints,
--stress, --cell-opt, --pbc), [fitting.md](guide.md#parameter-adjustment-and-fitting) for --set-param /
--scale-term and the param_fit binary, and [examples.md](guide.md#worked-examples) for
end-to-end recipes.
- `--hyperfine` prints the isotropic Fermi-contact hyperfine coupling
  `A_iso` per nucleus in MHz — `(8π/3) g_e μ_B g_N μ_N ρ_spin(R_N)/(2⟨S_z⟩)`,
  the UHF spin density `ρ_α − ρ_β` evaluated at the nucleus and divided by
  `2⟨S_z⟩ = N_α − N_β` — for an open-shell run (`--uhf`; a closed shell prints
  exact zeros), plus the traceless spin-dipole tensor `A_dip` per nucleus
  (Computed for a molecule, NMR integral families; a periodic cell is refused before the
  SCF). Every line names the isotope and the nuclear g-factor `g_N = μ/(Iμ_N)`
  the number refers to: the most abundant magnetic isotope per element, or
  the EPR-active minor one (`13C`, `17O`, `29Si`, `33S`) where the abundant
  isotope has `I = 0`; an element with no tabulated magnetic isotope is a
  typed skip, never a zero. The report states its known bias on its own
  header: the cuspless valence-only q-vSZP basis OVERSHOOTS the contact
  density by about 1.5× (H atom: 2162 MHz vs 1420.4 MHz exact), there is no
  core polarization and no relativistic term, and the values are printed as
  is — **[experimental]**.
- `--g-tensor` (with `--uhf N` and a `ζ` source, `--soc-zeta PATH` or
  `--soc-model NAME`) prints the electronic `g`-TENSOR (the g-tensor):
  `g = g_e 1 + Δg`, `Δg_lk = (2/S) E^{(B_l, λ_k)}`, the coupled
  orbital-Zeeman / spin–orbit cross term — by `2n+1` one contraction of the
  per-spin London first-order density of the magnetizability with
  `Im(ζ L_k/2)` of `H_SO`, so exactly linear in `ζ` — with rows = field and
  columns = spin axis, the principal values and the antisymmetry measured.
  Not included, and said in the printout: the relativistic mass and
  diamagnetic gauge corrections. A closed shell is refused by name (no spin
  to define `g` on). Gated on NH `³Σ⁻` (no parallel shift, degenerate
  perpendicular pair, rotation covariance, translation invariance) and
  against the finite-`B` London-UHF derivative of `⟨H_SO⟩`.
- `--magnetoelectric` (with `--uhf N` and a `ζ` source) prints the linear
  Magnetoelectric response (the magnetoelectric response): `α^{ME}_{ab,k} = ∂μ_a/∂B_b =
  −E^{(F_a, B_b, λ_k)}`, the electric dipole a magnetic field induces on the
  collinear open-shell reference to first order in the spin–orbit coupling —
  by `2n+1` one contraction of the per-spin mixed magnetic × electric
  second-order density of the open-shell Cotton–Mouton assembly (open-shell Cotton-Mouton) with `Im(ζ L_k/2)` of `H_SO`, so exactly linear in `ζ`; one `3 × 3`
  block per spin axis `k` (rows = electric field, columns = magnetic field),
  in atomic units. A centrosymmetric radical gives a structural zero and a
  closed shell is refused by name. Not included, and said in the printout:
  the relativistic mass and diamagnetic gauge corrections and every nuclear
  contribution. Gated on the water cation against the electric-field
  derivative of the `g`-tensor's contraction, on O₂, on linearity in `ζ` and
  on rotation covariance.
- `--optical-activity W1[,W2,...]` [`--optical-activity-origin X,Y,Z`] prints
  the optical-activity tensor `G′(ω)` (optical activity) at each frequency in
  hartree: `G′_ab = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩)/(ω_n² − ω²)` (`μ = −r`,
  `m = −L/2c`, `L` about the gauge origin), computed without eigenstates from
  the paired Casida response — the odd half `D = ωΔ⁻¹Z` contracted with `L`
  (theory §26) — and cross-gated against the complete-manifold sum over
  states. The report gives the 3×3 tensor (rows electric, columns magnetic),
  its isotropic part, `G′/ω`, the electric polarizability and the
  electric-dipole–quadrupole tensor `A_{a,bc}(ω)`. The reported gauge origin
  affects finite-basis results. Molecular RHF and collinear UHF references
  use the same length-gauge operators. Frequencies must lie below the
  lowest RPA excitation and outside the near-resonance window.
- `--roa W` prints the Raman optical activity (theory §27)
  at the laser frequency `W` in hartree: `∂α/∂R`, `∂G′/∂R` and `∂A/∂R`
  from the `(R, F(ω))` second order with its odd sector, contracted with the
  exact `r` at the coordinate origin and the traceless quadrupole and `L`
  at `--optical-activity-origin` (default the coordinate origin), projected on
  the analytic Hessian's modes; per vibration a table of the Raman
  activity `45α² + 7β(α)²`, `β(G′)²`, `β(A)²` and the CIDs `Δ(180°)`,
  `Δ(0°)`, `Δ_x(90°)`, `Δ_z(90°)` (dimensionless). Molecular RHF and
  collinear UHF references use the length-gauge route, whose results depend
  on the origin in a finite basis. `W` must lie below the lowest RPA
  excitation and outside the near-resonance window. The calculation uses
  `3N` static solves, `9N` dynamic mixed solves, and the analytic Hessian.
- `--moke W1[,W2,...]` (with `--uhf N` and a `ζ` source) prints the
  MAGNETO-OPTICAL response (the magneto-optical response) at each frequency in hartree:
  `α^{MO}_{ab,k}(ω)`, the `a↔b`-odd part of `∂α_ab(ω)/∂λ_k` on the collinear
  open-shell reference — the antisymmetric dynamic polarizability behind the
  Faraday rotation and the magneto-optical Kerr effect, to first order in the
  spin–orbit coupling (`½[α_ab − α_ba] = i α^{MO}`) — one `3 × 3` block per
  spin axis with the Faraday/Kerr pseudo-vector `½ε_abc α_ab` beside it. It
  is the antisymmetric DC second-order density of the two fields at `−ω`/`+ω`
  (bilinear in `Z` and the odd half `D = ωΔ⁻¹Z` of the Casida response, which
  the `Z`-only dynamic legs drop; algebraic under the TD convention
  `A − B = Δ`, theory §33.7) contracted with `Im(ζ L_k/2)`. Every frequency is
  validated against the lowest UHF-RPA excitation before any solve.
  ORACLE-GATED by the spinor dynamic polarizability: the Richardson `ζ`-difference of the
  antisymmetric `α(ω)` of the spin–orbit spinor state (`--spinor-alpha`, on
  the same TD-convention functional) reproduces it to `5.2e-10` on `2.665e-3`
  on the water cation; the structural gates — zero at `ω = 0`, odd in `a↔b`,
  zero on a closed shell, linear in `ζ`, covariant, the `O(ω)` law — hold and
  the printout says so.
- `--spinor-alpha W1[,W2,...]` (with a `ζ` source) prints the dynamic
  polarizability of the spin–orbit spinor state (the spinor dynamic polarizability, theory §32) at
  each frequency in hartree (negative allowed: `α(−ω) = α(ω)*`): the spinor SCF
  of the TD-convention functional `E[Π_s P]` with `H_SO` in its Fock, then the
  linear response of its `2N` spinors (complex `X, Y`, field operator
  `h ⊗ 1₂`). `Re α`, `Im α` and the antisymmetric part `Im α^A`
  (`α^A = ½(α − αᵀ)`, the Faraday/Kerr tensor at finite `ζ`) per frequency,
  with the measured Hermiticity defect. On a magnetized state the response
  operator has one precession root below every other root, so the solve is
  preconditioned MINRES and the request carries an inertia certificate at
  `max|ω| + 0.01` Eh (the lowest eigenvalues of `Λ − ωΔ_m` are printed) and a
  Precession certificate at `min|ω| − 0.01` Eh: the precession root is a pole
  of the formulation too (for `S = ½` a mean-field artifact), so every nonzero
  frequency must lie a window above it — `0 < |ω| ≤ 0.01` Eh is refused,
  `ω = 0` is allowed. A failed certificate is refused. Molecules or a Γ cell; a `k`-point stack is
  refused. Cost: a damping-only spinor SCF, three MINRES solves per frequency
  (two kernel applications per product) and one Davidson certificate.
- `--heisenberg A:B` (with `--uhf N`, `N ≥ 2`, the HIGH-SPIN state) prints the
  BROKEN-SYMMETRY exchange coupling between two spin sites (broken-symmetry exchange coupling,
  theory §28), `H = −2J Ŝ_A·Ŝ_B` (`J < 0` antiferromagnetic). `A` and `B` are
  1-based atom lists (`1,2:5-7`). The broken-symmetry determinant flips the
  site with fewer unpaired electrons, starting from the HS spin densities with
  that site's AO block exchanged between the channels; `--heisenberg-unpaired
  NA,NB` states the site counts (default: the HS Mulliken site spin
  populations, refused when they do not round unambiguously). Printed: both
  determinants (`2S+1`, energy, `<S**2>`, site spins), whether the BS SCF kept
  the flip, and `J` by the Yamaguchi mapping (the headline), Noodleman (weak
  overlap; valid for a localized BS only) and Bencini (strong overlap), in Eh
  and cm⁻¹. It is an interpretation of two g-xTB SCF energies (theory §28.7);
  a periodic cell is refused (periodic broken-symmetry exchange).
- `--spin-orbit (--soc-zeta PATH | --soc-model unscreened-hydrogenic)` puts
  spin–orbit coupling in the spinor Fock (spin-orbit coupling in the spinor Fock, design §8.7 / §9.3):
  `H_SO = Σ_A Σ_l ζ_{Z_A,l} L⃗·S⃗` on the AO ⊗ spin basis, added to the spinor
  Fock at every cycle, and reports the spin–orbit energy
  `E_el(ζ) − E_el(0)` between two spinor SCFs on one code path (a zero-`ζ`
  spinor SCF is the reference, not the production restricted energy). The
  `ζ` provenance and limitation are printed first; then the first-order term
  `⟨H_SO⟩₀` (exactly zero for a real collinear reference — `L_z` is
  imaginary against a real density), the relaxation, `⟨H_SO⟩` at the
  converged density, and the spinor levels beside the zero-`ζ` ones. `ζ` is
  a required input with no default: `--soc-zeta PATH` is a table of
  `Z l ζ` rows (Hartree) with a mandatory `# provenance:` line, and every
  `l ≥ 1` shell present needs an entry (`p` on the second row, `p` and `d`
  from the third; hydrogen has only `s`) — a missing one is refused per
  element, never zeroed;
  `--soc-model unscreened-hydrogenic` is the one derivable model, selected by
  name, which states that its magnitudes are badly too large and refuses a
  polarization shell whose principal number it cannot assign. Molecular or a
  Γ cell; a `k`-point stack is refused naming k-point spin-orbit coupling.
- `--spin-spiral F1,F2,F3 --spiral-factors N1 N2 N3 [--spiral-cone DEG]` prints
  `E(q_s)` of a commensurate lab-frame spin spiral (design §9.3 (the commensurate lab-frame spin spiral), the
  symmetry-projected spinor SCF): the input is a primitive cell, the run
  replicates it into the Born–von-Kármán torus of the factors and converges
  the torus at Γ (`--uhf` is the primitive cell's unpaired count and scales
  with the replicas); `q_s` is given as fractions of the primitive reciprocal
  lattice and must be commensurate with the torus. Printed: `E(q_s)` on the
  torus and per cell, the atom moments, the generalized-translation residual
  and `max |P^{αβ}|`. With `--dmi` and a `ζ` source (`--soc-zeta` /
  `--soc-model`) the Dzyaloshinskii–Moriya energy follows (the Dzyaloshinskii-Moriya interaction):
  the ODD-in-`q_s` part `½[E(+q_s) − E(−q_s)]` per cell, first order as
  `⟨H_SO⟩` on the projected spiral states (exactly linear in `ζ`) and
  self-consistently from the unconstrained spinor SCF with `H_SO`, which
  reports whether it stayed in the spiral sector; the odd part without `H_SO`
  is printed as the structural zero it is.
- `--anisotropy "x,y,z;x,y,z;…"` with a `ζ` source prints the magnetic
  anisotropy energy (magnetic anisotropy) over the listed moment directions: the
  unconstrained self-consistent spinor SCF (the deliverable where the printed
  moment deviation is small; the moment is free to turn) beside the force
  theorem (the collinear reference rotated to each axis, one spinor
  diagonalization with `H_SO`, the Aufbau band-energy difference — the
  non-self-consistent second order; on NH a third of the self-consistent
  value, both `∝ ζ²`). Energies relative to the first axis; the reference
  band-energy spread over the axes is the SU(2) structural zero, printed.
- `--magnon` prints the transverse (spin-flip) magnon susceptibility
  `χ⁺⁻(q = 0)` of a molecular reference (design §9.3 magnon DFPT, the molecular magnon steps): the atom-resolved response of `m⁺ = m_x + i m_y` to a transverse
  shell field (`E = −h·m_x`), from the spin-flip operator `D + K̃` — the
  transverse `W` (the same coupling as the collinear spin term, by rotational
  invariance) plus the spin-flip exchange on the off-diagonal spin density;
  the charge legs are silent — solved DEFLATED against the Goldstone mode. A
  uniform rotation of the moment costs nothing, so `χ⁺⁻(0)` diverges along
  it; the report names that component instead of regularizing it. Printed
  beside the numbers, all measured: the Goldstone residual `(D+K̃)U_rot`
  (gate 1e-8), the Hermiticity residual (asserted, never symmetrized) and the
  uniform-field sum rule `max_l |Σ_l' χ(l,l')|` (the uniform field is the
  Goldstone vector). Closed shell (the triplet response, `χ⁺⁻ = −χ_spin` of
  `--spin-susceptibility` by rotational invariance) or `--uhf`. A periodic
  cell is refused before the SCF naming the commensurate lab-frame spin spiral (the commensurate-`q`
  pattern on the Born-von-Karman torus is not landed). **[experimental]**:
  g-xTB's spin term is a mean-field quadratic form.
- `--pauli-susceptibility` prints the **uniform** (Pauli) spin susceptibility
  `χ = dM/dh` at finite electronic temperature — design §9.1's deferred item,
  living in design §19.3's `B^spin_z`, `q = 0`, Fermi-smeared cell. It is one
  number, not the atom-resolved `χ(A,A')` of `--spin-susceptibility`, and the
  two differ by the **particle constraint** rather than by resolution. Holding
  `N_α` and `N_β` separately — which is what the unrestricted SCF converges
  under — lets the two Fermi levels absorb the Zeeman shift completely, and
  `χ` is then exactly zero; the Pauli question holds only the **total** `N`
  with one shared level, so electrons flow between the channels. The bare
  kernel-free value is printed beside the coupled one, so the kernel's share
  is a measurement rather than a claim, and `δμ` is printed because its
  vanishing (by the α↔β antisymmetry on a restricted reference) is an
  observation, not an assumption. Needs a restricted reference — an
  unrestricted one is refused, since it is not stationary in the
  magnetization — and `--etemp` to be non-zero: at `kT = 0` there are no
  diagonal unknowns and `χ` is **exactly** zero with no solve at all, which
  the report says in those words rather than printing a small number. Unlike
  its neighbours a Γ-point **cell is admitted** (the uniform Zeeman operator
  is a `q = 0` object); a k-point stack is refused by name.
- `--cotton-mouton` prints the Cotton–Mouton hypermagnetizability
  `η_{αβγδ} = −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ` in atomic units — all 81 components as
  `F×F` blocks per magnetic pair — and the anisotropy
  `Δη = (1/15)Σ(3η_{αβαβ} − η_{ααββ})` a Cotton–Mouton experiment measures
  (design §13, theory §33; the Cotton-Mouton hypermagnetizability, landed). It is analytic: the
  `2n+2` assembly of theory §6.1 — the first-order-only rows with every
  second-order density its `_UU` block, plus the three pairing terms of §6.3
  written out for legs that carry a metric (`S^{(B)} = iΣ`), which the
  four-field pairing functional cannot do — with the exchange charge chain
  `λ(q)` included exactly and consistently. On water the second field
  difference of the analytic `χ` (Richardson-arbitrated, ratio 4.01–4.05)
  reproduces the components it pins to `1.5e-7`, `1.8e-7` and `1.1e-9`
  relative. Printed beside the numbers, all measured rather than imposed: the
  pairing identity `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` (`8e-17` on
  water), both index symmetries (`2e-17`, `2e-19` — the assembly is not
  symmetric row by row, so these test its hand-derived signs), and the
  affinity of the exchange charge chain in the shell charges (`4e-12`), on
  which the chain's exact two-point terms rest. Molecular: a closed shell,
  or a collinear open shell (`--uhf N`) assembled per spin channel (open-shell Cotton-Mouton, landed — theory §33.5: per-channel propagators, the
  pair-local kernels coupled across the channels, the exchange kernels per
  channel, the OFX chain on the total charges; gated in the closed-shell
  limit against the restricted assembly and against the second field
  difference of the unrestricted `χ` on the water cation, with a
  `MODEL [cm-3]` line in the output). A cell is refused up front with the
  other molecular-only response routes.
- `--cotton-mouton-temperature T` (with `--cotton-mouton`) also prints the
  molar Cotton–Mouton constant at `T` kelvin — the scalar an experiment
  reports — in the Buckingham–Pople form `_mC = (2πN_A/27)[Δη + (2/(15kT))
  Δ(αχ)]` with `Δ(αχ) = ½Σ(3α_abχ_ab − α_aaχ_bb)` the Langevin (orientational)
  term from the static polarizability and the magnetizability of the same
  state, the bracket in a.u. and `_mC` in cm³ G⁻² mol⁻¹. The two isotropic
  contractions are gated against an exact `SO(3)` quadrature and the scalar
  against a rigid rotation of the molecule; the Langevin term is exactly
  `1/T` and dominates on a molecule at room temperature. No default
  temperature: the Langevin term is the temperature dependence.
- `--mcd` prints the isotropic Faraday coefficients of
  spin-conserving TDA or RPA with the pair-midpoint London phase.
  Use `--td-full` for RPA. The reference can be restricted or collinear
  unrestricted, with a resolved orbital gap and integer spin occupations.
  `--td N` includes every band
  through root `N`, with five roots requested by default. The output
  gives energy in hartree, band degeneracy and coefficients per Gaussian
  atomic unit of field. `A` is absent for an isolated excited state.
  `C` vanishes for a nondegenerate ground state or a purely spin-degenerate
  ground multiplet of this orbital model. The profile derivative
  convention is `−A f′ + B f` (theory §22.2). A periodic insulator gives
  its vertical excitations per primitive cell on the `--kpoints` mesh; see
  [crystals in a uniform field](excited-states-and-magnetism.md#crystals-in-a-uniform-field).
- `--ionic-mcd-curie N [--ionic-mcd-temperature K]` gives the ground-level
  population contribution for Fr, Ra⁺, or Lr¹⁶⁺ with one active electron.
  It uses the atom's frozen ionic-core spin–orbit multiplets. Select the
  physical charge and doublet multiplicity, and use the `--ionic-*` basis
  options to converge the radial space. `K` defaults to 300 kelvin.
  Python `ionic_mcd_curie` and ASE `get_ionic_mcd_curie` use the same Rust
  calculation and report atomic units. See the [atomic Faraday C
  convention and validation](theory.md#atomic-faraday-c-term).
- `--molecular-mcd-curie N --mcd-guide-charge Q --mcd-active-orbitals A`
  gives the weak-field ground-population term for complete bands of a frozen
  molecular active-space CI. Supply `--soc-zeta PATH` or select
  `--soc-model unscreened-hydrogenic`. The guide charge specifies a separate
  even-electron restricted g-xTB calculation at the input geometry. Set the
  number of closed orbitals below the window with `--mcd-frozen-orbitals F`
  and the Gibbs temperature with `--mcd-temperature K`. Python
  `molecular_mcd_curie` and ASE `get_molecular_mcd_curie` return the same
  complete bands and diagnostics. See the [molecular population
  model](theory.md#molecular-faraday-c-in-a-correlated-active-space).
- `--stab` reports the wavefunction stability analysis (design §17 STAB): the
  lowest electronic-Hessian eigenvalue per channel
  (`internal-real`/`external-spin`/`external-complex` on a restricted
  reference, `unrestricted-internal`/`external-complex`/`external-generalized`
  on UHF) with its verdict
  (`STABLE`/`UNSTABLE`/`INDEFINITE`), dominant excitation and design §2.2
  provenance. Report-only; molecular and Γ-point cells.
  `external-generalized` rotates the α into the β orbitals (UHF → GHF). A
  uniform rotation of all spins costs no energy and is removed from it.
- `--stab-follow` runs `--stab`, then descends every unstable internal
  channel (`internal-real` on RHF, `unrestricted-internal` on UHF: the
  stability of the coupled-perturbed equations of the reference you asked
  for) into its basin (occupied-orbital rotation along the eigenvector +
  re-converged SCF, electronic-energy drop enforced per step, both rotation
  signs tried) and reports the trajectory. The descent runs before every
  other property, which are all computed on the stabilized reference. The
  reference class is never switched: an external instability
  (`external-spin`, `external-complex`, `external-generalized`) is reported
  with a warning and not followed; add `--unrestricted` yourself to go to the broken-symmetry UHF.
  `--stab-max-descents N` caps the descents (default 3). Opt-in: without it
  nothing re-converges.
- `--stab-follow-external` does the same and then follows the lowest external
  instability of the final reference: it rotates the orbitals along the
  eigenvector and minimizes the energy of the complex noncollinear spinor
  determinant from there. It prints the energy, `⟨S²⟩` and atomic spin vectors
  of that solution beside the collinear reference, which every other property
  still uses. Python: `stability(..., follow_external=True)`, returned as
  `generalized`.
- `--hypermagnetizability` computes the pure orbital fourth magnetic derivative
  `X(B,B,B,B) = -d4E/dB4` on a zero-field reference, per primitive cell for a
  periodic insulator on the `--kpoints` mesh. It prints all
  81 entries in Gaussian magnetic atomic units, the orientation average and
  response/reconstruction diagnostics. Restricted and collinear unrestricted
  integer occupations are supported. See [the analytic derivation, sources
  and validation](excited-states-and-magnetism.md#hypermagnetizability).
- `--magnetizability` computes the static magnetizability `chi = -d2E/dB2`
  (printed in a.u. and, isotropically, in cm^3/mol) through the imaginary
  CPSCF on the pair-midpoint London Hamiltonian with the declared `T^mag`
  model extension — the same Hamiltonian `--bfield` converges. The report
  carries the gauge origin (gate N1 is a statement about that choice) and the
  symmetry residual `|chi_ab - chi_ba|`, which is measured, never symmetrized
  away. A periodic insulator gives the response per primitive cell on the
  `--kpoints` mesh. Closed shell, or a collinear open shell (`--uhf`), where
  the imaginary CPSCF is solved per spin channel — the two channels decouple
  in this sector (the charge, spin and OFX-lambda kernels are first-order
  silent; only each channel's own direct exchange acts) — and the
  spin-Zeeman block is excluded (at fixed `N_alpha - N_beta` it is a
  permanent moment linear in `|B|`, not a susceptibility; the uniform spin
  susceptibility is the deferred occupation response of design §9.1). The
  report prints a `reference:` line naming which. **[experimental]**: g-xTB
  is not parameterized for magnetic response.
- `--magnetizability-gradient` prints the analytic nuclear derivative
  `dchi/dR` of that tensor in atomic units per bohr, one row per Cartesian
  coordinate, for the same references. In a crystal an atom moves together
  with its lattice images and the value is per primitive cell.
- `--quantum-hall N1 N2 N3` with `--quantum-hall-field B` prints the
  **Quantized HALL conductance** at a finite `B` under periodic boundary
  conditions (design §8.8 (the commensurate-flux magnetic supercell) + §8.9 the Hall conductance). A uniform
  `B` has `A(r) = ½ B × r`, which is not lattice periodic, so at a general
  field there is no Bloch problem at all. The obstruction disappears on a
  measure-zero set that is exactly the interesting one: when the flux per cell
  is `Φ_cell/Φ₀ = p/q` with `p, q` coprime, the magnetic translations commute
  and a supercell of `q` primitive cells is an ordinary Bravais cell carrying
  the same Peierls/London pair phase the molecular route applies. An
  **Incommensurate field is refused by name**, and the refusal lists the
  nearest admissible fields, the fraction each one is, and the `q` each one
  would cost — nothing is ever snapped silently, because a field the caller did
  not ask for reported under the name of the one they did is worse than an
  error. The report prints, for every filling of the magnetic supercell, the
  Indirect gap, the TKNN Chern integer and `σ_xy = C e²/h` (in `e²/h` and in
  siemens), plus the sum rule — a full band manifold has `C = 0`, measured, not
  assumed. The integer comes from the Fukui–Hatsugai–Suzuki lattice
  construction of `dfpt::hall`, which is exact on any mesh that keeps every
  plaquette phase inside `(−π, π]`; what a coarse mesh costs is validity, not
  accuracy, and the worst plaquette phase and link deficit are printed so that
  is visible. **The bands are the Peierls spectrum of the converged ZERO-FIELD
  Hamiltonian**: the density is not re-converged in the field, which is a
  separate stage (the self-consistent periodic magnetic SCF) and is refused by name in the library.
  Closed-shell or collinear open-shell 3D bulk; for an open shell the orbital
  coupling acts per channel and the spin-Zeeman term is the exact rigid shift
  the collinear basis makes it (it moves every eigenvalue of a channel by one
  constant and no eigenvector at all, so the Chern numbers do not depend on it
  while the filling does). Options: `--quantum-hall-field B` (required; atomic
  units, or a number followed by `T` for tesla), `--quantum-hall-plane A B`
  (the two lattice axes the flux threads, default `1 2`),
  `--quantum-hall-max-q Q` (the magnetic-supercell budget, default 64),
  `--quantum-hall-mesh M` (k divisions per plane axis, default 12, minimum 3),
  `--quantum-hall-spin alpha|beta` (which channel of an open-shell reference
  the bands come from, default `alpha`; the two channels have different Fock
  blocks and therefore different magnetic spectra and different Chern numbers,
  and the report names the one it used) and `--quantum-hall-save PATH`. **[experimental]**: g-xTB is not
  parameterized for magnetic response.
- `--wannier-flow N1 N2 N3` prints the hybrid WANNIER charge centres and
  their flow (Wannier charge centres): the eigenphases of the Wilson loop of the
  occupied manifold along one reciprocal axis, as a function of a transverse
  one, in `[0, 1)` and in units of the lattice vector along the loop axis —
  the same sign convention the crystal polarization uses. The winding of their
  sum is the CHERN number of that plane, and the report also prints the same
  integer through the Fukui–Hatsugai–Suzuki plaquette sum: a genuinely
  different algorithm, on the same occupied manifold and the same link
  overlaps, so the two agreeing is worth more than either alone and a
  disagreement is a defect rather than a tolerance. The plaquette algebra is
  not touched. The Chern sign is minus the forward winding of the total phase
  — lattice Stokes, since the plaquette sum telescopes to a backward
  difference — and the raw winding is printed so the convention stays visible.
  Unlike the plaquette sum this construction is not exact on a finite mesh, so
  the worst branch-corrected phase step is reported: past half a quantum per
  step the winding lands on a different integer with no other symptom.
  Options: `--wannier-flow-axes A B` (loop axis then flow axis, default `1 2`),
  `--wannier-flow-loop L` (default 24), `--wannier-flow-points P` (default 48),
  `--wannier-flow-offset O` (the third axis, default 0),
  `--wannier-flow-spin alpha|beta` and `--wannier-flow-save PATH`.
- `--transport N1 N2 N3` with `--transport-temperature T1[,T2,...]` prints
  Electronic Boltzmann transport in the constant relaxation time approximation
  (electronic Boltzmann transport): `σ/τ`, the Seebeck tensor in μV/K, `κ_e/τ` and the
  Lorenz number, from the analytic band velocities of band-derived quantities.
  **This is not the phonon Boltzmann solver**, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out
  of scope by name — that is a different theory that consumes the
  force-constant tensors. `σ` and `κ_e` are reported divided by the relaxation
  time, because CRTA makes `τ` an input and nothing in a ground-state
  calculation determines a scattering time; the Seebeck coefficient and the
  Lorenz number are `τ`-free and are reported outright. The temperature has no
  default and `--transport` alone is refused: every tensor here is a function
  Of temperature. Options: `--transport-mesh M | M1,M2,M3` (the Γ-centered
  transport mesh, default `12 12 12`; the Fermi window is about `10 kT` wide,
  so a low temperature needs a fine mesh or the integrals sample noise),
  `--transport-doping D` (electrons added per primitive cell) or
  `--transport-mu MU` (the chemical potential in Eh, replacing the
  carrier-count solve — the two are mutually exclusive), and
  `--transport-save PATH`. On an open shell both spin channels are summed
  under one chemical potential, so there is no channel to select.
- `--berry-dipole N1 N2 N3` with `--berry-dipole-temperature T` prints the
  BERRY curvature dipole `D_ab = Σ_n ∫[dk] f_0 ∂_a Ω^n_b` (the Berry curvature dipole), the
  intrinsic time-reversal-even second-order Hall coefficient, in its
  Fermi-surface form: the exact band velocities of band-derived quantities times the per-band
  Fukui–Hatsugai–Suzuki plaquette curvature, under the same Fermi window and
  chemical potential `--transport` uses. A pseudotensor (zero in a
  centrosymmetric crystal; only `D_xy = −D_yx` in a polar `C_4v` one) and a
  Fermi-surface quantity (zero in a gapped crystal at `T → 0`, and the
  printout says when nothing was inside the window), so the temperature has
  no default and `--berry-dipole` alone is refused. Options:
  `--berry-dipole-mesh M | M1,M2,M3` (default `12 12 12`, half-shifted off Γ
  so no mesh point sits on a symmetry line), `--berry-dipole-doping D` or
  `--berry-dipole-mu MU` (mutually exclusive) and `--berry-dipole-unshifted`
  (a Γ-centred mesh). Units 1/bohr; the sign follows the Chern-number
  convention of `--quantum-hall`. The second-order Hall conductivity needs a
  relaxation time no ground state supplies, so `D` is printed and `χ_abc` is
  not.
- `--effective-mass N1 N2 N3` prints band group velocities `∂ε_n/∂k_α` and the
  Effective mass tensor `∂²ε_n/∂k_α∂k_β` at one `k` (design §18.2 (band-derived quantities)), from
  the analytic `k` derivatives of the converged BvK Fock — no finite
  differences. Atomic units throughout (`ħ = m_e = 1`), so the curvature is an
  inverse mass and `m* = 1/curvature` in electron masses.
  A **degenerate multiplet has no per-band 3×3 mass tensor**: the `|D|×|D|`
  mass matrices `M^{αβ}` do not generally commute, so no basis inside the
  multiplet diagonalizes the mass along every direction at once. Such a
  multiplet is reported as the `|D|` eigenvalues of `M^{αα}` along each
  Cartesian axis — the mass diagonalized within the multiplet — together with
  the measured commutator defect, which sits at round-off exactly when the
  three axes do share an eigenbasis. An axis along which the multiplet splits
  at first order has no second-order mass at all (the dispersion is linear
  there, as at a Dirac point) and the value is withheld with the splitting
  named. Options: `--effective-mass-k K1,K2,K3` (fractional, default `0,0,0`),
  `--effective-mass-tolerance T` (the multiplet grouping window in Eh, default
  `1e-6` — the same floor below which the band-by-band route refuses to
  differentiate an eigenvector), `--effective-mass-spin alpha|beta` and
  `--effective-mass-save PATH`. The bands are the Fourier interpolant of the
  supercell Fock, so the resolution is set by `N1 N2 N3` and never by `k`.
- `--dielectric-q N1 N2 N3 --dielectric-q-point Q1,Q2,Q3` returns the
  longitudinal test-charge dielectric function at a finite commensurate q.
  The inverse dielectric head is 1 + (4π/|q|²)χ, where χ is the induced charge
  density per unit external potential. The macroscopic dielectric function is
  its reciprocal. The report includes the charge response per total macroscopic
  potential, the projected induced shell potential, and the model and bare
  kernel heads. The calculation requires 3D bulk and a fractional q on the
  selected torus away from Γ. Collinear open-shell calculations use integer
  occupations and resolved spin-channel gaps. For Γ use `--dielectric-tensor`.
- `--periodic-beta N1 N2 N3` prints the periodic first hyperpolarizability
  `β^cell = −∂³E/∂F∂F∂F` per primitive cell (a.u.) by the symmetric 2n+1
  form on the Bloch `k` stack (theory §23, periodic β): the three `d/dk`
  field legs of `--dielectric-tensor`, the crystal-only covariant `i∂_k` leg
  in closed form, six third-kernel evaluations on the supercell, no
  second-order solve. Beside the 27 components it prints the covariant leg,
  the permutation asymmetry and the interchange residue (theory (23.15)): the
  exact difference between this tensor and its Hellmann–Feynman partner on
  this grid, a quadrature residue of the BvK torus that vanishes on every
  diagonal component and in the dense-`k` limit — `β^cell` is converged in
  `N1 N2 N3` only when it is small (warning above 1e-2 of `max |β|`). The
  molecular `β` stays `--beta`. 3D bulk; the reference decides the route: a
  collinear open-shell cell runs the per-spin assembly on the periodic open-shell response `k`
  stack with the coupled UCPHF kernels (`dfpt::field_beta_unrestricted`,
  open-shell periodic β), a closed-shell one the restricted assembly, and the first
  line of the report says which.
- `--periodic-raman N1 N2 N3` prints the periodic Raman tensor
  `∂α^cell_ab/∂u_(atom,γ)` per primitive cell (bohr², every image of the atom
  moved; theory §30, periodic Raman). The displacement is the Hellmann–Feynman
  index of the `d/dk` field response — the three field legs of
  `--dielectric-tensor` and six second-order pair solves, 9 solves for any
  atom count, every displacement through frozen contractions — so the tensor
  is analytic. Beside the `3N × 9` components it prints the crystal-only
  covariant piece, the `(a, b)` asymmetry, the acoustic sum rule (exact on any
  grid) and the grid residue (theory (30.6*)): the tensor is the trapezoidal
  discretization of the dense-`k` identity and differs from the displacement
  derivative of `α^cell` on this grid by a grid sum of total `k` derivatives
  (theory (30.13)), so it is converged in `N1 N2 N3` only when that number is
  small (warning above 1e-2 of `max |∂α/∂u|`). `--periodic-raman-modes` adds
  the Γ modes of the folded `N1 × N2 × N3` supercell analytic Hessian with
  their Raman activities (Å⁴/amu per primitive cell) and depolarization
  ratios; the activities carry the periodic Hessian's FiniteDifference
  provenance (its frozen FdRows, the periodic finite-difference rows) and the line naming it. 3D
  bulk, closed or collinear open shell, routed on the reference. `--ir` /
  `--raman` stay molecular-only.
- `--dielectric-tensor`, `--born-charges --born-charges-source dfpt` and
  `--berry-polarization` route on the reference, not on a flag: a converged
  Collinear OPEN-SHELL cell goes through the per-spin `k` stack and the coupled
  UCPHF kernel of periodic open-shell response (`dfpt::field_unrestricted`), a closed-shell one
  through the restricted stack, and the report's first line says which. The
  open-shell Berry polarization is one Wilson loop per spin channel with
  `f = 1` each, plus the single valence-ion and AES atomic-dipole terms.

### The molecular analytic third and fourth nuclear derivatives

Six flags reach the molecular `2n+1` / `2n+2` engines
(`response::cubic_force`, `response::quartic_force`) — every one of them
closed or open shell, the open-shell frozen-kernel engine branch chosen inside the library from the
converged reference, and every one of them with the same function on the
Python native and ASE surfaces (see [api.md](#api-reference-every-feature-on-all-three-surfaces)'s three-surface table).
Solvation is carried on all of them: `--alpb SOLVENT` and `--cpcmx solvent
[--cpcmx-mode scf|post-scf|electrostatic]`. The CPCM-X constants are
transplanted from CPCM-X's own `gtb`/`xtb` sets and were never fitted to
g-xTB — see [solvation.md](solvation.md).

In Python every function with `solvent=` also has `cpcmx=` and `cpcmx_mode=`,
and the ASE methods pass the two keywords of
the calculator on. A result that describes the conductor density in the
`post-scf` mode comes with a warning that starts with
`MODEL [CPCM-X post-SCF]`. The command line prints the same line once, with
the options that it concerns.

- `--cubic-tensor --cubic-tensor-save PATH` — the full Cartesian tensor
  `Φ_abc` (Eh/bohr³) over every unordered coordinate triple. Prints the
  narrated report (evaluations, `max |Φ|`, the measured permutation
  asymmetry, the translational sum rule, the pair-cache statistics) and
  Writes the tensor: `(3N)³` doubles is 8 MB at ten atoms and 8 GB at a
  hundred, so the save path is mandatory rather than optional. The export is
  `a b c value` under a self-describing header carrying both residuals.
- `--cubic-along I,J,K:...` / `--quartic-along I,J,K,L:...` — the
  Directional route: `Φ` on normal modes (1-based) or, with
  `--patterns FILE`, on the displacement patterns of a multi-frame XYZ. A
  mass-weighted normal mode gives the constant in the units VPT2 uses.
- `--cubic-block A,B,...` / `--quartic-block A,B,...` — the block route:
  every triple/quadruple within the named atoms' coordinates. The quartic one
  is refused above 9 coordinates because it prints its values (the library's
  `analytic_quartic_force_constants_block` has no ceiling).
- `--quartic-cartesian A,B,C,D:...` — `Φ_abcd` on explicit 1-based Cartesian
  coordinate quadruples, the coordinate entry point `--quartic-block` reaches
  through whole atoms and `--quartic-along` through modes.

### Anharmonic intensities, excited-state geometries and the vibronic band

- `--anharm-intensities` — IR intensities beyond the double-harmonic
  approximation. Two effects, switchable and named on every band: mechanical
  anharmonicity (the first-order vibrational wavefunction in the cubic force
  field) and electrical anharmonicity (`∂²μ/∂q∂q`, the analytic `(R,R,F)`
  engine). Fundamentals, overtones and combination bands are printed
  separately, each beside its double-harmonic value — exactly `0` for the two
  forbidden kinds. `--anharm-intensities-raman` adds the Raman activities
  (`∂²α/∂q∂q`, six `2n+2` quadruples per mode pair — expensive);
  `--anharm-intensities-mu3` adds the third dipole derivative. The third
  Polarizability derivative is a fifth energy derivative and is a typed
  refusal naming fifth-order energy derivatives, never a dropped term. The truncation (first order
  in the wavefunction, property surface at second order — not the complete
  VPT2 term list) is printed on every run.
- `--opt-excited K` — optimize the geometry of excited state `K` (1-based) on
  the analytic excited-state gradient. Needs `--td N` with `N ≥ K`. In a
  periodic cell the atoms relax at fixed lattice, with `--kpoints` those of the
  supercell. The root
  is tracked by normalized AO transition-density overlap. A crossing is reported and the gradient
  re-solved at the followed root, and a character change is reported rather
  than followed silently. `--opt` optimizes the ground state first. The
  adiabatic excitation energy is available once both optimizations and their
  electronic reference calculations have converged.
- `--fc-spectrum PATH` — the Franck–Condon vibronic band of that state: the
  Duschinsky rotation and displacement between the ground and followed
  excited geometries (Eckart-aligned, with `JᵀJ = 1` measured), then the multidimensional FC
  factors. `--fc-max-quanta` / `--fc-max-total` set the truncation and appear
  in the file header beside the achieved sum rule — the fraction of the band
  the truncation captured. `--fc-broadening` is the Gaussian width. The
  header identifies the absolute or relative wavenumber axis and records the
  status of the geometry optimizations and Hessian solves. The absolute 0–0
  origin uses the adiabatic electronic gap and zero-point energy difference.
  The header
  also states what the intensity is not: not a cross-section, no frequency
  factor, no Herzberg–Teller term, no temperature.

Analytic Hessian reports carry the convergence of the reference SCF and the coordinate-response solves. A mode-differenced anharmonic calculation carries the warnings and worst failed residual from its reference and displaced Hessians into the force field and VPT2 report. The Hessian still exposes its coordinate-response residual separately from the failed SCF residual.

On the analytic route, `--anharm` projects the `2n+1` cubic tensor
onto the normal modes and evaluates the `2n+2` quartics on those patterns.
`--anharm-route analytic|mode-differenced` selects the requested route.
The returned route identifies the provenance of the force constants.
Mode differences of analytic Hessians support `--nn` and open-shell
CPCM-X references. At a finite field, the anharmonic energy requires a
linear molecule aligned with the field at an internal stationary minimum.
The test on the internal gradient is 2×10⁻⁵ Eh/bohr. After removing the
center of mass, the Cartesian kinetic energy includes the two librations.
If the geometry has a finite axial rotation, the model requires a coupled
rotational-librational kinetic operator.
The finite-field paths have independent Hessian-stencil checks on
gas-phase HF and the collinear open-shell ion H₂⁺.

The Rust report, CLI, native Python `anharmonic` and ASE
`get_anharmonic` include connected Fermi and Darling–Dennison polyads.
The variational matrix retains direct cubic and quartic couplings and
second-order virtual cubic couplings through states outside each polyad.
Python's `resonant_quartic` provides the selected additional derivatives
as four sorted, zero-based mode indices and a value in Eh/(amu²·bohr⁴).
`polyads` gives the harmonic occupations, mixed amplitudes and excitation
energies in cm⁻¹. The equilibrium Watson contribution shifts the absolute
nonlinear-molecule ZPE by `watson_zero_point_cm`. The separate linear
bending Hamiltonian and higher-order rotational corrections require
additional terms. [Rosnik and Polik](https://doi.org/10.1080/00268976.2013.808386), [Watson](https://doi.org/10.1080/00268976800101381)

Harmonic modes in a uniform fixed electric field retain the physical
librations transverse to the field. The projection removes three translations
and the axial rotation when it produces a nuclear displacement. For a
field-aligned linear molecule there is no axial rotation to remove. This
applies to `--hessian`, native `frequencies` and ASE `get_frequencies`.
[Friedrich and Herschbach](https://doi.org/10.1038/353412a0)

### X-ray absorption

The ionic-core orbital extension uses `--ionic-virtuals`, Python `ionic_virtual_orbitals`, or ASE `get_ionic_virtual_orbitals` for fixed-geometry attachment levels in hartree. It returns the occupied-spin projection diagnostics and the augmented orbital coefficients through both Python interfaces. [Ionic-core virtual orbitals](ionic-virtual-orbitals.md)

The `excited` command accepts `--ionic-parent-excitations N` and `--ionic-attachment-excitations N`. The Python functions `ionic_parent_excitations` and `ionic_attachment_excitations` and ASE methods `get_ionic_parent_excitations` and `get_ionic_attachment_excitations` expose excitation energies, transition dipoles and oscillator strengths. [Initial states and conventions](ionic-virtual-orbitals.md#optical-excitations)

The localized-core NEXAFS extension computes absolute near-edge spectra for C,
N and O K edges. The common Rust calculation is available through
`--nexafs`, `gxtb_native.nexafs` and ASE's `get_nexafs`. The model,
options, energy origin and validation are described in [NEXAFS](nexafs.md).

The generic `--xanes` flag returns the explanation of the valence-only model's
missing core basis and edge reference. Use `--nexafs` to request a localized
1s state and its explicit energy reference on C, N or O.

`--exafs` computes `χ(k)` from a SINGLE-SCATTERING
path expansion, plus its Hanning-windowed transform to `R`. There is no `E₀`
here either, so the abscissa is `k` and never the photon energy.

Four inputs are required and none of them has a default:

- `--exafs-absorber N` — the absorbing site, 1-based. The spectrum belongs to
  one atom; picking atom 1 for the caller would answer a question nobody asked.
- `--exafs-s02 X` — the amplitude reduction factor `S₀²`. A many-body
  (intrinsic-loss) factor this ground-state model does not compute.
  Defaulting it to a habitual `0.9` would put an unattributed fitted number in
  the amplitude of every shell.
- `--exafs-mfp A` — the photoelectron mean free path in Å. An INELASTIC loss
  length, not a ground-state property, so it is never modelled here.
- `--exafs-scattering FILE` — the `|F(k)|` / `φ(k)` table. These come from a
  relativistic atomic potential with a self-energy, which is the same
  core-level physics this model does not have. **The file must carry a
  `# provenance:` line**; one without it is refused at the boundary, and every
  provenance string is echoed in the report and written into the spectrum
  header. No table ships with the crate, because none could be justified for
  This model — the same obligation the CPCM-X constants carry.

The table format is four whitespace-separated columns, `Z  k/Å⁻¹
|F(k)|/Å  φ(k)/rad`, one block per element, with nonnegative amplitudes,
strictly increasing `k`, and comment lines beginning `#`. Each file has one
provenance declaration for all its rows. Repeating the same declaration is
allowed. A conflicting declaration is a line-numbered input error.

The Debye–Waller factor is the part a standalone EXAFS code cannot supply.
Without `--exafs-sigma2`, `σ²` comes from this crate's analytic Hessian: the
mean-square relative displacement projected on each bond direction, summed
over the Eckart-projected genuine modes at `--exafs-temperature` (default
300 K). It is **never defaulted to zero** — `σ² = 0` is the physical claim of
a rigid lattice at `T = 0` and would silently raise every shell amplitude —
so a run with neither a Hessian nor a supplied `σ²` is refused by name.
`--exafs-sigma2 S1,S2,...` supplies one variance per individual path or per coordination shell, and the
report says which of the two produced every number.

Both molecular and periodic inputs work, because the periodic path list is the
lattice image sum the crate already does. In a crystal `σ²` is an integral over
the phonon Brillouin zone. `--exafs-qgrid N1 N2 N3` (`qgrid=` in Python and
ASE) sums it over the phonons of that commensurate q grid, from one analytic
Hessian of the `N1×N2×N3` supercell at Γ, without the three uniform
translations. Converge `σ²` in the grid. A path that reaches beyond half of
that supercell is named in a warning. A periodic cell with neither the grid
nor `--exafs-sigma2` is an input error before the scattering file is opened,
and an imaginary phonon is an error, because it has no thermal amplitude.

`--exafs-rpath` is the half-path cutoff (default 6 Å), `--exafs-krange
KMIN,KMAX,KSTEP` the `k` window (default `3,12,0.05`), `--exafs-kweight` the
`kⁿ` weighting (default 2) and `--exafs-window` the Hanning taper at each end
(default 1 Å⁻¹; a taper wider than half the window is refused, because the
transform amplitude would then be set by the taper rather than by the data).
`--exafs-save PATH` writes the spectrum (default `<input>.exafs.dat`), whose
header states the `k` window, the taper, the `k`-weight, the `σ²` source and
temperature, every provenance line, and what the numbers are not: `χ(k)` is
not an absorption coefficient, and `R` is conjugate to `2k` and is not a bond
length — the peak sits below the true half-path distance by `dφ/dk`, which is
not removed here.

Every one of these rules is checked before the optimizer, the SCF and the
Hessian, so an incomplete command line costs about 20 ms rather than a
Hessian.

```
gxtb-rs --exafs --exafs-absorber 1 --exafs-s02 0.9 --exafs-mfp 8.0 \
        --exafs-scattering scattering.dat --exafs-save water.exafs.dat water.xyz
```

### Signed CD spectra and NMR widths

`--vcd-spectrum PATH` computes analytic harmonic VCD and writes a continuous
curve; `--ecd-spectrum PATH --td N` writes continuous ECD in both gauges.
`--cd-fwhm` is a full width in cm^-1 (VCD) or eV (ECD), with unit-area
Gaussian/Lorentzian profiles selected by `--cd-profile`. See
[circular dichroism](excited-states-and-magnetism.md#circular-dichroism) for physical units and model scope.

NMR uses `--nmr-fwhm PPM` (alias `--nmr-broadening PPM`), with automatic
width-resolving sampling. `--nmr-element EL`, `--nmr-range LOW,HIGH` and
`--nmr-points N` control selection and sampling; coarse grids refuse. See
[NMR width and sampling](excited-states-and-magnetism.md#nmr-spectra).

## Python API (native, atomic units)

There are two Python entry points in `python/`, kept in separate files:

- **`gxtb_native`** (atomic units) - the low-level, unit-faithful API. Positions
  in **Bohr**; energies in Hartree; gradient in Hartree/Bohr; dipole in e*Bohr;
  Hessian in Hartree/Bohr^2. It wraps the compiled `gxtb_rs` PyO3 extension.
- **`gxtb_ase`** (eV / Angstrom) - an [ASE](https://wiki.fysik.dtu.dk/ase/)
  `Calculator` built on top of `gxtb_native`, using ASE's unit conventions.

This page is a guided tour. Every `gxtb_native` function with its full
signature and docstring is in the generated
[reference/python.md](reference.md#python-native-api-reference); RO-g-xTB (`roks`) and MRSF-g-xTB
(`mrsf`) have their own guide, [mrsf.md](excited-states-and-magnetism.md#mrsf-g-xtb-and-ro-g-xtb).

Three names are involved, and they are deliberately different:

| what | name |
|---|---|
| distribution (what `pip` installs) | `gxtb-rs-python` |
| import name | `gxtb_rs` |
| console scripts | `gxtb-rs`, `gxtb-rs-train` |

```sh
pip install gxtb-rs-python           # or 'gxtb-rs-python[ase]' for the ASE calculator
```

The wheel bundles the parameter set, inference and training, so both commands
and the API work with no checkout. Source installation uses
[maturin](https://github.com/PyO3/maturin) automatically through pip:

```sh
python -m pip install -e .
gxtb-rs --help
gxtb-rs-train --help
```

Source builds automatically use one Cargo job and the standard release profile
with 64 codegen units and LTO disabled. Both wheel and editable installation
use these settings; inference and training remain included. See
[release build memory](development.md#v046-release-build-memory) for the measured memory budget.

### Several processes

Calculations run in the processes of `multiprocessing` with every start method.
A process made by `fork` starts threads of its own for calculations on its main
thread; call from its other threads only with the `spawn` or `forkserver`
method. Each process uses all physical cores unless `RAYON_NUM_THREADS` names a
smaller number, so set it when several processes share a machine.

### Native (atomic units)

```python
import numpy as np
from gxtb_rs import gxtb_native

numbers = np.array([8, 1, 1], dtype=np.int64)
positions_bohr = np.array([[0.0, 0.0, 0.0],            # BOHR (atomic units)
                           [1.4335, 0.0, 0.9530],
                           [-1.4335, 0.0, 0.9530]])

res = gxtb_native.single_point(
    numbers, positions_bohr,
    charge=0, uhf=0,
    params="data/parameters",  # or set the GXTB_PARAMS environment variable
    gradient=False,            # analytic gradient off by default (built only when asked)
    efield=None,               # optional [Ex, Ey, Ez] external field (a.u.)
    orbitals=False,            # also return the SCC electronic state (below)
    # SCC convergence overrides (None keeps the official g-xTB v2.0.1 defaults):
    scf_max_cycles=None, scf_energy_tol=None,
    scf_density_tol=None, scf_residual_tol=None,
)
res["energy"]            # total energy, Hartree (float)
res["gradient"]          # (N, 3) dE/dR, Hartree/Bohr, or None when gradient=False
res["charges"]           # (N,) Mulliken atomic charges (e)
res["dipole"]            # (3,) dipole moment, e*Bohr -- MOLECULAR only; None for
                         # any cell (the position operator is i d/dk under PBC;
                         # use berry_polarization / born_charges there)
res["energy_breakdown"]  # dict of every energy term, Hartree
res["orbitals"]          # None, or the SCC electronic state (below)

# With orbitals=True, res["orbitals"] holds the converged molecular orbitals
# (all in atomic units / Hartree). It has "restricted"/"alpha"/"beta" entries
# (each None when the channel is absent) plus an overall "homo_lumo_gap":
orb = res["orbitals"]["restricted"]   # or ["alpha"] / ["beta"] for open shell
orb["energies"]      # (nmo,) orbital energies, Hartree
orb["coefficients"]  # (nao, nmo) MO coefficients
orb["occupations"]   # (nmo,) occupation numbers -- the filling THIS run used,
                     # so with etemp= they are FRACTIONAL near the gap and
                     # match the CLI's --orbitals column
orb["homo"], orb["lumo"]                 # MO indices (or None)
orb["homo_energy"], orb["lumo_energy"]   # Hartree (or None)
orb["homo_lumo_gap"]                     # Hartree (or None)

# Cartesian Hessian, Hartree/Bohr^2. method="analytic" (DEFAULT; the
# fully-analytic relaxed Hessian, ONE SCF + CPHF/UCPHF response) or
# method="numerical" (central FD of the analytic gradient, 2*3N SCF -- the
# cross-gate reference). The same SCC-override kwargs are accepted here and
# by frequencies():
H = gxtb_native.hessian(numbers, positions_bohr, params="data/parameters")  # (3N, 3N)
H = gxtb_native.hessian(numbers, positions_bohr, params="data/parameters",
                        method="analytic")

# Harmonic vibrational frequencies, cm^-1 (builds the Hessian internally;
# same method= keyword):
w = gxtb_native.frequencies(numbers, positions_bohr, params="data/parameters")  # (3N,)

# TD-g-xTB excited states (TDA default; method="rpa" for full RPA,
# triplets=True for closed-shell triplets; open shell via uhf=N). Same SCC
# override kwargs as calculate():
td = gxtb_native.excitations(numbers, positions_bohr, params="data/parameters",
                             n_states=5, method="tda")
td["energies"], td["energies_ev"]        # (n,) excitation energies, Eh / eV
td["oscillator_strengths"]               # (n,) length gauge
td["oscillator_strengths_velocity"]      # (n,) velocity gauge (diagnostic)
td["transition_dipoles"]                 # (n, 3) e*Bohr (length gauge)
td["dominant"]                           # per state: [{from, to, amplitude, channel}]
# gradient_state=1 (1-based) adds the analytic excited-state gradient:
td = gxtb_native.excitations(numbers, positions_bohr, params="data/parameters",
                             n_states=3, gradient_state=1)
td["excited_gradient"]["excitation_gradient"]  # (natoms, 3) d(omega)/dR, Eh/Bohr
td["excited_gradient"]["total_gradient"]       # (natoms, 3) d(E0+omega)/dR
# hessian_state=1 (1-based) adds the analytic excited-state Hessian d2E/dR2
# for every isolated root: singlet, triplet and open shell, TDA and RPA,
# molecule or cell (cell=, optionally with kpoints=):
td = gxtb_native.excitations(numbers, positions_bohr, params="data/parameters",
                             n_states=3, method="rpa", hessian_state=1)
td["excited_hessian"]["omega_hessian"]   # (3N, 3N) d2(omega)/dR2, Eh/Bohr^2
td["excited_hessian"]["total_hessian"]   # (3N, 3N) d2(E0+omega)/dR2
td["excited_hessian"]["projected_cm"]      # (3N-6,) Eckart-projected cm^-1

# ECD rotatory strengths of the TD states, BOTH gauges (design §8 magnetic
# follow-up, ECD rotatory strengths). R = Im(<0|mu|n>.<n|m|0>) with mu = -r and
# m = -L/2c, about ONE global gauge origin (`origin`, in BOHR, default the
# coordinate origin). Molecules only: a crystal has no such origin. Use
# td_ecd_giao with `cell` and `kpoints` there:
ecd = gxtb_native.td_ecd(numbers, positions_bohr, params="data/parameters",
                         n_states=5, origin=(0.0, 0.0, 0.0))
ecd["omega"], ecd["omega_ev"]              # (n,) Eh / eV
ecd["rotatory_length"], ecd["rotatory_velocity"]          # (n,) atomic units
ecd["rotatory_length_cgs"], ecd["rotatory_velocity_cgs"]  # (n,) 1e-40 esu^2 cm^2
ecd["electric_dipole"]                     # (n, 3) <0|r|n>, a.u. (no charge)
ecd["magnetic_dipole"]                     # (n, 3) IMAGINARY part of <n|m|0>
ecd["velocity_dipole"]                     # (n, 3) w; <0|p|n> = +i w
ecd["gauge_ratio"]                         # list of float|None (velocity/length)
ecd["au_to_cgs_1e40"]                      # 64604.7 = 471.443 * c, derived
# Restricted singlet RPA on a field-free molecule with integer occupations.
london = gxtb_native.td_ecd_giao(numbers, positions_bohr, n_states=4)
london["states"][0]["rotatory_length_giao"]  # (e bohr)^2
london["states"][0]["rotatory_length_giao_cgs"]  # 1e-40 esu^2 cm^2
ecd["sum_rotatory_length"], ecd["manifold_complete"]      # the Condon sum rule
ecd["converged"], ecd["max_residual"], ecd["warnings"]    # design §2.2, propagated
# rotatory_velocity does NOT depend on `origin` (w.(e x w) == 0 identically);
# rotatory_length shifts by +(1/2c) d.(e x w), which MEASURES the basis
# incompleteness rather than being a knob. The gauge_ratio column is
# [experimental]: the two gauges agree only in a complete basis. Triplets
# (triplets=True) are exact SPIN-selection zeros, not a deferral.

# Static dipole polarizability from CPHF/UCPHF linear response, a.u. (Bohr^3):
alpha = gxtb_native.polarizability(numbers, positions_bohr, params="data/parameters")
alpha["tensor"]     # (3, 3)
alpha["isotropic"]  # tr/3

# IR / Raman: harmonic modes + intensities. dalpha/dR is ANALYTIC at zero
# field without --nn: closed shell (9 response solves; gas phase or ALPB) and
# open shell (3N+3 coupled UCPHF solves; gas phase), no displaced geometries;
# every other configuration falls back to 2*3N displaced CPHF/UCPHF
# polarizabilities and says so in vib["warnings"]:
vib = gxtb_native.vibrational_spectra(numbers, positions_bohr,
                                      params="data/parameters", ir=True, raman=True)
vib["frequencies_cm"]        # (3N,) cm^-1 ascending; trans/rot rows are EXACT 0.0
vib["rigid_body"]            # (3N,) bool: True on the projected trans/rot rows
                             # (Eckart projection; 6 nonlinear / 5 linear / 3 atom)
vib["ir_intensities"]        # (3N,) km/mol
vib["raman_activities"]      # (3N,) A^4/amu (45a'^2 + 7gamma'^2)
vib["raman_depolarization"]  # (3N,) rho (0.75 = depolarized limit)
vib["apt"]                   # (3N, 3) raw dmu/dR, a.u.
vib["dalpha_dr"]             # (3N, 3, 3) raw dalpha/dR, a.u.
vib["modes"], vib["hessian"] # mass-weighted eigenvectors / Eh/Bohr^2
```

```python
# Hyperfine couplings (open shell, molecular): the ISOTROPIC Fermi-contact
# A_iso per nucleus in MHz, (8pi/3) g_e mu_B g_N mu_N rho_spin(R_N)/(2<Sz>),
# from the UHF spin density evaluated AT the nucleus. Each atom entry names
# the isotope and the nuclear g-factor g_N it refers to (the most abundant
# magnetic isotope; 13C/17O/29Si/33S where the abundant one has I = 0); no
# tabulated isotope -> isotope=None, a_iso_mhz=None (a typed skip, never 0).
# [experimental]: the cuspless q-vSZP basis OVERSHOOTS the contact density
# (~1.5x; H atom 2162 vs 1420.4 MHz exact) and the values are not corrected.
hf = gxtb_native.hyperfine(numbers_ch3, positions_ch3, uhf=1, params="data/parameters")
hf["two_s_z"]                     # N_alpha - N_beta, the normalization
hf["atoms"][0]["isotope"]         # "13C"
hf["atoms"][0]["g_factor"]        # g_N = +1.404824 for 13C
hf["atoms"][0]["a_iso_mhz"]       # MHz
hf["dipolar"]                     # A_dip per atom (molecular: computed, NMR integral families)
```

```python
# Static magnetizability chi = -d2E/dB2 (a.u.), molecular: the imaginary CPSCF
# on the pair-midpoint London Hamiltonian with the declared T^mag extension.
# Closed shell, or a collinear open shell (uhf >= 1): there the CPSCF is solved
# per spin channel and the spin-Zeeman block is excluded (a permanent moment,
# not a susceptibility). [experimental] -- the functional form is verified by
# identities (gauge translation, the symmetry residual, the one-centre Langevin
# closed form, the finite-B complex-SCF oracle), the absolute numbers are not
# claimed to match experiment.
chi = gxtb_native.magnetizability(numbers, positions_bohr, params="data/parameters")
chi["chi"]                 # (3, 3) a.u.
chi["chi_isotropic_cgs"]   # cm^3/mol
chi["symmetry_residual"]   # |chi_ab - chi_ba|, measured (never symmetrized)
chi["gauge_origin"]        # bohr; gate N1 is a statement ABOUT this choice
chi["reference"]           # "Restricted" or "Unrestricted { alpha_electrons, beta_electrons }"
radical = gxtb_native.magnetizability(numbers_ch3, positions_ch3, uhf=1, params="data/parameters")
slope = gxtb_native.magnetizability_gradient(numbers, positions_bohr, params="data/parameters")
slope["derivative"]        # (N, 3, 3, 3): atom, axis, then dchi_ab/dR in a.u. per bohr

# Transverse (spin-flip) magnon susceptibility chi+-(q = 0), molecular (design §9.3
# magnon DFPT, the molecular magnon steps): the shell x shell response of m+ = m_x + i m_y to
# a transverse shell field (E = -h.m_x), deflated against the Goldstone mode.
# Closed shell (the triplet response) or uhf >= 1; a cell is a typed commensurate lab-frame spin spiral
# refusal on the CLI/library surfaces. Every identity is MEASURED:
mag = gxtb_native.magnon(numbers_ch3, positions_ch3, uhf=1, params="data/parameters")
mag["chi"], mag["chi_atoms"]          # shells x shells (real part), atoms x atoms
mag["goldstone_residual"]             # (D+K)[U_rot], gate 1e-8: a uniform rotation costs 0
mag["hermiticity_residual"]           # asserted, never symmetrized
mag["sum_rule_residual"]              # max_l |sum_l' chi|: the uniform field IS U_rot
mag["goldstone_note"]                 # names the divergent uniform component
gxtb_native.magnon(numbers_ch3, positions_ch3, uhf=1, zeeman_gap=0.05)  # gapped operator

# Wavefunction stability eigenvalues per channel (design §17 STAB), report-only
# by default; follow_unstable=True descends the INTERNAL channels (RHF -> RHF,
# UHF -> UHF) into the stable basin. The reference class is never switched:
# an external RHF -> UHF instability is reported, not followed (the
# broken-symmetry UHF is your choice: single_point(..., unrestricted=True,
# stabilize=True)):
stab = gxtb_native.stability(numbers, positions_bohr, params="data/parameters")
stab["stable"]                        # bool: stable in every channel run
stab["channels"][0]["channel"]        # 'internal-real' / 'external-spin' / ...
stab["channels"][0]["lowest"]         # Eh; "verdict": stable/unstable/indefinite
stab["channels"][0]["dominant"]       # [{from, to, amplitude}]
followed = gxtb_native.stability(numbers, positions_bohr, params="data/parameters",
                                 follow_unstable=True, max_descents=3, step_angle=0.3)
followed["stabilized"]                # bool
followed["descents"]                  # [{channel, eigenvalue, theta,
                                      #   energy_before, energy_after}]

# The Cotton-Mouton hypermagnetizability eta(B,B,F,F) = -d^4E/dB dB dF dF and
# its anisotropy (design §13, theory 33; the Cotton-Mouton hypermagnetizability, landed): analytic, gated
# against the second field difference of the analytic chi, with the
# identities that certify it returned beside the numbers (all MEASURED).
cm = gxtb_native.cotton_mouton(numbers, positions_bohr, params="data/parameters")
cm["eta"]                         # (3, 3, 3, 3) nested lists, a.u., [B_a][B_b][F_c][F_d]
cm["anisotropy"]                  # (1/15) sum(3 eta_abab - eta_aabb), a.u.
cm["pairing_asymmetry"]           # rho^(cd)(x^(ab)) = rho^(ab)(x^(cd)), relative
cm["index_symmetry_magnetic"]     # eta_abcd = eta_bacd, relative (not imposed)
cm["index_symmetry_field"]        # eta_abcd = eta_abdc, relative
cm["charge_chain_nonlinearity"]   # the exchange lambda(q) chain's affinity
# A collinear open shell raises NotImplementedError naming open-shell Cotton-Mouton.

# Isotropic Faraday coefficients for complete spin-conserving TDA bands.
mcd_result = gxtb_native.mcd(numbers, positions_bohr, n_states=5, params="data/parameters")
mcd_result["states"]            # omega in Eh, degeneracy, faraday_a/b/c
```

The raw `gxtb_rs` extension (`gxtb_rs.calculate`, `gxtb_rs.hessian`) is also
importable directly if you prefer; it uses the same atomic-unit convention.

### <a id="response-solver-keywords"></a>The response-solver keywords

Every entry point that runs a CPSCF / CPHF / UCPHF linear response takes the
six design §2.2 solver controls as optional keywords. **Omitting one keeps its
default bit-for-bit** — `response_solver_config` in `src/python.rs` writes only
the fields you passed, so the default path is unaffected by their existence.

| keyword | unit | default | what it guards |
|---|---|---|---|
| `response_max_iterations` | — | 500 | the conjugate-gradient iteration cap |
| `response_tolerance` | — | 1e-10 | the CG **stop**: the loop ends when the relative residual `‖r‖/‖b‖` falls below it |
| `response_accept_residual` | — | 1e-6 | the largest relative residual a caller will **use** rather than refuse. A policy on the finished solve, not an input to it: it does not change a single iteration, it decides what to do with the answer |
| `response_divergence_factor` | — | 1e6 | the non-SPD / divergence guard. CG on an operator that is not SPD in this configuration **diverges** rather than stalling, and a NaN residual passes every `residual > tol` check silently; this is the check that catches both |
| `response_min_denominator` | E_h | 1e-3 | the degeneracy screen. The smallest `\|ε_m − ε_n\|` over the band pairs with a nonzero occupation difference that a solve accepts before iterating — metals and accidental crossings are **refused**, not solved badly |
| `response_preconditioner_floor` | E_h | 1e-10 | the Jacobi preconditioner floor in `z = r / max(\|Δε\|, floor)`, and the propagator's degenerate-pair cutoff below which an occ–virt pair is left at zero response |

An `response_accept_residual` **tighter** than `response_tolerance` would refuse
every converged solve, so the pair is rejected by
`ResponseSolverConfig::validate` and reaches you as a `ValueError` carrying the
library's own message. So are non-finite and non-positive values, and
`response_max_iterations=0`.

**The two thresholds are coupled.** `response_accept_residual` must not be
tighter than `response_tolerance` — an acceptance below the convergence
threshold would refuse every converged solve — so **loosening `tolerance`
requires raising `accept_residual` with it**:

```python
gxtb_native.polarizability(numbers, positions_bohr,
                           response_tolerance=1.0e-2,
                           response_accept_residual=1.0e-1)   # both, or neither
```

Lowering `response_max_iterations` is how design §2.2's convergence report is
exercised from Python: at `1` the result is still returned, `converged` is
`False`, and every `WARNING [cpscf]` line is in `warnings` **and** raised as a
Python `UserWarning`. **A capped or loosened solve is a deliberately wrong
number** — do not use one for production values.

```python
alpha = gxtb_native.polarizability(
    numbers, positions_bohr,
    response_max_iterations=500,
    response_tolerance=1.0e-10,
    response_accept_residual=1.0e-6,
    response_divergence_factor=1.0e6,
    response_min_denominator=1.0e-3,
    response_preconditioner_floor=1.0e-10,
)
```

The same six are `GxTB(...)` constructor options on the ASE side — see
[ase.md](#the-response-solver-options).

### The Hessian with its convergence verdict

The Hessian and frequency entry points accept `cell` in bohr and `pbc`
as three flags on its lattice vectors. Supplying a cell alone selects bulk
periodicity. ASE passes the actual flags for slabs and chains. A periodic
cell has three rigid translations at Gamma. Its rotations remain among the
physical modes. Non-Gamma electronic grids require a separate response route.

The native frequencies, frequency report and molecular vibrational spectra
accept per-atom `masses` in amu. ASE passes explicitly assigned masses from
`Atoms.set_masses`. The same masses enter the centre of mass, the Eckart
basis, the Hessian weighting, and the dipole and polarizability derivatives
with respect to each normal coordinate. The Cartesian electronic Hessian is
independent of the isotope labels.

`gxtb_native.hessian` and `gxtb_native.frequencies` return **bare arrays**, so
there is nowhere on the result to put design §2.2's `converged`. They keep that
shape (it is published API) and raise the `WARNING [cpscf]` lines as Python
warnings; `hessian_report` / `frequencies_report` are the same computation
returning a dict, so a programmatic caller can *check* rather than catch:

```python
report = gxtb_native.hessian_report(numbers, positions_bohr)
report["hessian"]       # (3N, 3N) Hartree/Bohr^2 -- identical to hessian()
report["converged"]     # every CPHF/UCPHF coordinate solve converged (analytic),
                        # or every one of the 6N displaced SCFs did (numerical)
report["max_residual"]  # worst relative CG residual, or (numerical engine) worst
                        # final SCF residual -- a DIFFERENT quantity per engine;
                        # `provenance` says which one ran
report["antisymmetry"]  # max |H_ab - H_ba| MEASURED before the engine symmetrized.
                        # `hessian` is symmetric by construction, so this is the
                        # only surviving evidence about the assembly
report["provenance"]    # "Analytic" / "FiniteDifference" / "Unconverged { .. }"

freq = gxtb_native.frequencies_report(numbers, positions_bohr)
freq["frequencies_cm"]  # (3N,) -- identical to frequencies()
# The diagonalization adds no solve of its own, so every report key above is
# the HESSIAN's verdict.
```

### Attribute access on results

Every dict a native wrapper returns is a `ResultDict` — a `dict` **subclass**
whose keys are also readable as attributes:

```python
res = gxtb_native.polarizability(numbers, positions_bohr)
res.isotropic is res["isotropic"]     # the same object
res.orbitals.restricted.homo          # nested dicts are wrapped too
```

**The dict form remains the contract.** `isinstance(res, dict)` is `True`,
`**res` unpacks, `json.dumps` serialises it, and every example in this document
uses subscripts. Nothing in the package requires the attribute form.

Two rules:

* a name that is **not** a key raises `AttributeError` (not `KeyError`), and
  the message lists the keys that do exist — so `hasattr` and
  `getattr(res, name, default)` behave as usual;
* **the collision rule.** `__getattr__` runs only after normal attribute lookup
  has *failed*, so a key whose name is also a `dict` method — `keys`, `values`,
  `items`, `get`, `copy`, `update`, `pop` — is **shadowed by the method**.
  There is exactly one such key in the native surface today:
  `analytic_quartic_force_constants(...)["values"]` (and the nested
  `["dos"]["values"]` of `bands` / `dos`). There, `res.values` is the bound
  `dict.values` method and the array is only at `res["values"]`. The key is
  published API on three surfaces and is not renamed to dodge a Python-level
  shadow; `python/tests/test_result_attributes.py` enumerates every key the
  native module can return, straight out of the `set_item` literals in
  `src/python.rs`, and fails if a **new** collision appears.

### Elastic constants: which route ran

`gxtb_rs.elastic_constants(numbers, positions, cell, ...)` has two routes and
the result says which one it took in `route`:

```python
res = gxtb_rs.elastic_constants(numbers, positions, cell)
res["route"]                   # "analytic-2n+1" (default) or "finite-difference"
res["route_reason"]            # None, or why the analytic route was unavailable
res["voigt"]                   # (6, 6) Eh/bohr**3, engineering-shear Voigt
res["interchange_asymmetry"]   # analytic route: max |C_IJ - C_JI|, MEASURED
res["converged"], res["warnings"], res["provenance"]
```

The default is the analytic `2n+1` tensor of design §7 (six Voigt strain CPHF
solves; no finite difference in the value, so `strain_step` is inert on it),
with the `clamped` / `frozen` / `response` blocks beside it.
`relax_ions=True` adds `internal_strain` (3N, 6), its
`internal_strain_correction`, the acoustic residuals and `modes_kept`.
`finite_difference=True` takes the stress-difference cross gate instead — and
so does any configuration the analytic route refuses by name (an open shell, an
external field, solvation, a finite `etemp`, the iterated q-vSZP basis), with
the reason in `route_reason` rather than silently.

The two routes return the same tensor only at a stress-free cell: the analytic
one is `C_IJ = (1/V0) d2E/dv_I dv_J`, the finite-difference one is
`B_IJ = dsigma_I/dv_J`, and `B_IJ = C_IJ + [sigma.eps^J]_I - sigma_I tr eps^J`
(`base_stress` is the `sigma`). Relax the cell before reading either as a
material property.

### Reading messages and warnings

Results that carry a judgement come back with `messages` (what the CLI prints,
in order) and `warnings` (the subset that crossed a threshold). **Read
`warnings`.** They are the same verdicts the CLI prints, and some of them
change what the numbers beside them mean — `phonon_band` can withhold the Γ
LO–to term entirely (`nonanalytic_added` is then `False`), `anharmonic` reports
near-resonant Fermi couplings and the occupation-basis eigenvectors in `polyads`, and
`third_order_elastic_constants` can tell you the analytic stress is not
integrable.

See also: [ase.md](#ase-calculator-ev--angstrom) for the ASE calculator, [periodic.md](periodic.md)
for periodic_single_point, and the feature matrix in the
[README](../README.md) for the native name of every feature.

### VCD, continuous ECD and NMR spectra

`gxtb_native.vcd` returns analytic harmonic VCD sticks, APT/AAT tensors and
a continuous spectrum in cm^-1. `gxtb_native.ecd_spectrum` broadens an
existing `td_ecd` result in eV without repeating its electronic calculation.
Widths are FWHM, and the signed continuous curves include molar differential
extinction. See [CD conventions](excited-states-and-magnetism.md#circular-dichroism).

`gxtb_native.nmr_spectrum` broadens existing `nmr_shieldings` with
`fwhm_ppm`, a width-resolving grid, element selection and consistent reference
shieldings. See [NMR widths](excited-states-and-magnetism.md#nmr-spectra).

## ASE calculator (eV / Angstrom)

ASE result energies use eV, Cartesian derivatives use eV/Åⁿ, stress and
elastic moduli use eV/Å³, electric dipoles use e·Å, and polarizability volumes
use Å³. This includes the polarizability getter and property, TD excited-state
derivatives and noncollinear GKS. Converted report fields identify their units
in `ase_units`. Fields whose names carried the native unit (for example,
`parent_energy_hartree`) use the corresponding ASE name (`parent_energy_ev`).
The native Python interface continues to expose the original atomic units.
Spectroscopy uses the indicated conventional units, such as cm⁻¹, ppm and Hz.
Specialized response inputs and diagnostics follow their individual documented
conventions.


With `GxTB(uhf=2, roks=True)`, `get_hessian()`, `get_hessian_report()`,
`get_frequencies()` and the IR part of `get_vibrational_spectra()` use the
analytic RO-g-xTB Hessian of the molecule or cell. The reports name the
`ROKS` reference and carry its orbital-response residual and the antisymmetry
of the computed matrix. The matrix is in eV/Angstrom². The theory, the scope
and the independent derivative checks are described in
[the ROKS and MRSF notes](excited-states-and-magnetism.md).

The gxtb_ase module provides an [ASE](https://wiki.fysik.dtu.dk/ase/)
`Calculator` built on top of `gxtb_native`, using ASE unit conventions. Install
it with `pip install gxtb-rs-python[ase]`; [python.md](#python-api-native-atomic-units) documents the
unit-faithful layer underneath. Every method and keyword of `GxTB` with its
docstring is in the generated [reference/ase.md](reference.md#ase-calculator-reference);
`GxTB(roks=True)` and `get_mrsf` are explained in [mrsf.md](excited-states-and-magnetism.md#mrsf-g-xtb-and-ro-g-xtb).

```python
from ase.build import molecule
from gxtb_rs.gxtb_ase import GxTB

atoms = molecule("H2O")
atoms.calc = GxTB(params="data/parameters", charge=0, uhf=0)  # + efield=(...)
# hessian_method="analytic" (default) uses the fully-analytic relaxed Hessian
# (one SCF); "numerical" switches get_hessian/get_frequencies to central FD.
# SCC convergence can be tuned (defaults reproduce official g-xTB v2.0.1):
#   GxTB(..., scf_max_cycles=500, scf_energy_tol=1e-9, scf_density_tol=1e-7,
#             scf_residual_tol=1e-7)
atoms.get_potential_energy()   # eV        (energy only; forces NOT computed)
atoms.get_forces()             # eV/Angstrom (adds the analytic gradient)
atoms.get_charges()            # e
atoms.get_dipole_moment()      # e*Angstrom
atoms.calc.get_hessian()       # eV/Angstrom^2, (3N, 3N), computed on demand
atoms.calc.get_frequencies()   # cm^-1, (3N,), computed on demand
atoms.calc.get_orbitals()      # SCC electronic state; MO energies in eV
atoms.calc.energy_breakdown    # per-term decomposition, Hartree

# TD-g-xTB excited states / response properties:
atoms.calc.get_excitations(n_states=5)          # energies in eV (+ f, dipoles, ...)
atoms.calc.get_excitations(method="rpa", triplets=True)
atoms.calc.get_polarizability()                 # (3, 3) static alpha, a.u. (Bohr^3)
atoms.calc.get_dynamic_polarizability(omegas=[0.0, 0.05])  # alpha(omega), a.u.;
                                                # omega in HARTREE, one dict per
                                                # frequency; omega = 0 reproduces
                                                # get_polarizability() bit for bit
atoms.calc.get_vibrational_spectra(ir=True, raman=True)  # cm^-1 + km/mol + A^4/amu
atoms.calc.get_spin_susceptibility()            # chi(A,A') a.u. + the MEASURED
                                                # sum rule and symmetry residuals
atoms.calc.get_magnon()                         # uhf>=1 or closed shell: chi+-(0),
                                                # the transverse (spin-flip) response
                                                # deflated against the Goldstone
                                                # mode; Goldstone / Hermiticity /
                                                # sum-rule residuals MEASURED
atoms.calc.get_stability()                      # design §17: per-channel lowest
                                                # eigenvalues with verdicts;
                                                # follow_unstable=True descends
                                                # into the stable basin
atoms.calc.get_fermi_contact_couplings()        # K^FC (a.u.) and the FC channel
                                                # alone in Hz — NOT J (SD/PSO/DSO
                                                # are deferred, so j_hz is None)
atoms.calc.get_hyperfine()                      # uhf>=1: isotropic Fermi-contact
                                                # A_iso per nucleus (MHz) from the
                                                # UHF spin density AT the nucleus,
                                                # each entry naming its isotope
                                                # and g_N; 'dipolar' = A_dip.
                                                # [experimental]: the cuspless
                                                # basis overshoots ~1.5x (H atom
                                                # 2162 vs 1420.4 MHz exact)
atoms.calc.get_magnetizability()                # chi = -d2E/dB2 (a.u.), closed
                                                # shell or uhf>=1 (per-spin CPSCF,
                                                # spin-Zeeman excluded); the
                                                # 'reference' key names which
atoms.calc.get_magnetizability_gradient()       # dchi/dR (a.u. per bohr)
atoms.calc.get_hypermagnetizability()           # pure orbital X = -d4E/dB4, Gaussian a.u.
atoms.calc.get_td_ecd(n_states=4)               # ECD in the global-origin length and
                                                # the origin-invariant velocity gauge
atoms.calc.get_cotton_mouton()                  # eta(B,B,F,F) (3,3,3,3) a.u. and its
                                                # anisotropy, with the pairing identity,
                                                # both index symmetries and the exchange
                                                # charge-chain affinity MEASURED beside them
                                                # (the Cotton-Mouton hypermagnetizability, landed; open shell -> open-shell Cotton-Mouton)
atoms.calc.get_mcd(n_states=5, method="rpa")    # restricted singlet RPA Faraday bands
atoms.calc.get_td_ecd_giao(n_states=4)          # restricted singlet London ECD
atoms.calc.save_orbitals("water.orbitals.json") # the CLI's --orbitals-save file,
                                                # from the same library writer

# Excited-state PES: energy/forces become E0 + omega_K of state K (1-based),
# using the analytic excited-state gradient — S1 optimization, vibrations and
# NEB work through the normal ASE machinery:
atoms.calc = GxTB(params="data/parameters", excited_state=1)   # + td_method="rpa"
atoms.get_potential_energy()   # eV, E0 + omega_1
atoms.get_potential_energy(force_consistent=True)  # eV, A0 + omega_1
atoms.get_forces()             # eV/Angstrom, analytic -d(A0+omega_1)/dR
# The selected TD surface currently requires zero electronic temperature,
# where A0 = E0. The native TD solver reports a finite-temperature refusal.
# The analytic excited-state Hessian (every isolated root, TDA and RPA,
# molecule or bulk cell) with projected frequencies, in eV/Angstrom^2 and cm^-1:
atoms.calc.get_excitations(n_states=3, hessian_state=1)["excited_hessian"]
# Solvated analytic third/fourth derivatives keep their solvent: unlike most
# derived properties (which refuse solvent= loudly), get_analytic_cubic_force_
# constants[_along|_block], get_analytic_quartic_force_constants[_block] and
# get_anharmonic forward solvent=/cpcmx= to the library's solvated routes.
# Which (model x order) cells answer and which refuse by stage is the table in
# `src/solvation/mod.rs`; the CPCM-X constants are CPCM-X's own gtb/xtb sets,
# never fitted to g-xTB (docs/solvation.md).
atoms.calc.get_analytic_quartic_force_constants_block([0, 1])["values"]
# get_anharmonic(route="analytic"|"mode-differenced") chooses the force field
# and result["route"] is the one that RAN -- which is also the statement of
# whether the semi-diagonal result["quartic"] VPT2 consumed is the ANALYTIC
# 2n+2 FOURTH nuclear derivative or a second difference of analytic Hessians.
```

`get_orbitals()` returns the converged molecular orbitals in ASE units — MO
energies and the HOMO–LUMO gap in **eV**, with dimensionless coefficients and
occupations — in the same `restricted`/`alpha`/`beta` structure as the native
API.

Only what is requested is computed: the expensive analytic gradient runs only
when forces are requested, and the Hessian only when `get_hessian()`
is called. The calculator supports any ASE workflow that needs energies/forces
(optimizations, vibrations, molecular dynamics). Open-shell systems are selected
with `uhf` (number of unpaired electrons).

### <a id="the-response-solver-options"></a>The response-solver options

The six design §2.2 CPSCF/CPHF solver controls are `GxTB(...)` **constructor**
options. Set once, they are inherited by every response getter —
`get_polarizability`, `get_hessian`, `get_frequencies`,
`get_dynamic_polarizability`, `get_spin_susceptibility`,
`get_fermi_contact_couplings`, `get_orbital_energy_gradients`, the analytic
force-constant tensors, the periodic DFPT family, and the `polarizability` /
`born_effective_charges` / `dielectric_tensor` properties. `None` (the default)
keeps the library value **bit-for-bit**.

| option | unit | default | what it guards |
|---|---|---|---|
| `response_max_iterations` | — | 500 | the conjugate-gradient iteration cap |
| `response_tolerance` | — | 1e-10 | the CG **stop**: `‖r‖/‖b‖ < tolerance` ends the loop |
| `response_accept_residual` | — | 1e-6 | the largest relative residual a caller will **use** rather than refuse. A policy on the finished solve; it changes no iteration |
| `response_divergence_factor` | — | 1e6 | the non-SPD / divergence guard (CG on a non-SPD operator diverges rather than stalling, and a NaN residual passes every `residual > tol` check) |
| `response_min_denominator` | E_h | 1e-3 | the degeneracy screen on `\|ε_m − ε_n\|` — metals and accidental crossings are **refused**, not solved badly |
| `response_preconditioner_floor` | E_h | 1e-10 | the Jacobi floor in `z = r / max(\|Δε\|, floor)`, and the propagator's degenerate-pair cutoff |

```python
calc = GxTB(response_tolerance=1.0e-8, response_min_denominator=5.0e-4)
calc.get_polarizability(atoms)        # uses both
calc.get_hessian(atoms)               # so does the CPHF behind the Hessian
```

The getters that already took a per-call `response_max_iterations` keep it, and
accept the other five the same way; a per-call value overrides the constructor
value **for that call only**:

```python
calc.get_polarizability(atoms, response_max_iterations=1)   # this call only
```

An `response_accept_residual` tighter than `response_tolerance` is refused with
the library's own message, as are non-finite, non-positive and zero values —
so **loosening `response_tolerance` means raising `response_accept_residual`
with it**, e.g. `GxTB(response_tolerance=1e-2, response_accept_residual=1e-1)`.
Lowering `response_max_iterations` is how the design §2.2 convergence report is
exercised from ASE: at `1` the numbers still come back, `calc.converged` is
`False`, and every `WARNING [cpscf]` line is in `calc.warnings`. **A capped or
loosened solve is a deliberately wrong number.**

### The convergence report after a Hessian

`get_hessian()` and `get_frequencies()` keep their documented return types
(`(3N, 3N)` eV/Å² and `(3N,)` cm⁻¹) and now go through the **reported** native
entry points, so afterwards `calc.converged` and `calc.warnings` describe the
Hessian you just built. Before they called the bare-array native
`hessian` / `frequencies`, which the calculator's `_record` ignored because
they are not dicts — so `calc.converged` kept whatever the previous call had
left it at, and a Hessian built on a stalled CPHF read as converged.

`get_hessian_report()` / `get_frequencies_report()` return the whole report
instead of only filing it:

```python
report = calc.get_hessian_report(atoms)
report["hessian"]       # (3N, 3N) eV/Angstrom^2 -- what get_hessian() returns
report["converged"]     # the CPHF/UCPHF verdict (or, with
                        # hessian_method="numerical", the 6N displaced SCFs')
report["max_residual"]
report["antisymmetry"]  # Hartree/Bohr^2, MEASURED before symmetrization and
                        # deliberately NOT converted: it is evidence about the
                        # raw assembly, not a property of the returned matrix
report["provenance"]    # "Analytic" / "FiniteDifference" / "Unconverged { .. }"
report["warnings"], report["messages"]
```

The report lives on calculator **attributes**, never in `calc.results`:
`results` is ASE's closed namespace, and a foreign key there makes
`SinglePointCalculator(atoms, **calc.results)` raise at the end of a structure
optimisation.

Results that carry a judgement come back with `messages` and `warnings` here
too — see [python.md](#reading-messages-and-warnings). Every result
dict also supports attribute access (`report.converged`); the dict form remains
the contract — see [python.md](#attribute-access-on-results) for the
collision rule.

### Elastic constants

`calc.get_elastic_constants(atoms)` returns the Voigt 6×6 tensor in
`voigt` (Eh/bohr³) and `voigt_gpa` (GPa). The default route is the **analytic**
`2n+1` tensor of design §7 — six Voigt strain CPHF solves, no finite difference
in the value — so `strain_step=` is inert on it and the result carries the
Measured `interchange_asymmetry` (`max |C_IJ − C_JI|`, never symmetrized away)
beside `converged`, `warnings` and `provenance`.

```python
res = calc.get_elastic_constants(atoms)
res["route"]                 # "analytic-2n+1" or "finite-difference"
res["route_reason"]          # None, or why the analytic route was unavailable
res["interchange_asymmetry"]
```

`relax_ions=True` gives `C^rel = C − (1/V)ΛᵀΦ⁺Λ` from the analytic
internal-strain tensor and one Γ Hessian, adding `internal_strain`,
`internal_strain_correction`, the acoustic residuals and `modes_kept`.
`finite_difference=True` takes the stress-difference cross gate instead, and so
does any configuration the analytic route refuses by name (an open shell, an
external field, solvation, a finite `etemp`) — with the reason in
`route_reason`, never silently. The two routes agree only at a stress-free
cell (`B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J`, see
[cli.md](#command-line-usage)); relax the cell before reading either as a material
property.

See also: [periodic.md](periodic.md) for `pbc` dispatch, `kpts=` and
`get_stress()`, and [examples.md](guide.md#worked-examples) for worked recipes.

### CD spectra and NMR widths

`calc.get_vcd(atoms=atoms, fwhm=10)` returns analytic harmonic VCD and its
continuous curve in cm^-1. `calc.get_ecd_spectrum(atoms=atoms, n_states=20,
fwhm=0.4)` returns a continuous ECD curve in eV from one TD calculation.
Both expose signed rotatory density and differential molar extinction;
widths are FWHM. See [CD response and scope](excited-states-and-magnetism.md#circular-dichroism).

`calc.get_nmr_spectrum(atoms=atoms, fwhm_ppm=0.01, element=1)` uses an
automatic width-resolving Lorentzian grid. Element selection and reference
mappings use atomic numbers. See [NMR widths](excited-states-and-magnetism.md#nmr-spectra).

## API reference: every feature, on all three surfaces

Nothing is CLI-only. Each row below is a `FeatureSpec` in
[`../src/features.rs`](../src/features.rs) — the single source of truth — and Rust
tests fail if the Python or ASE name it declares stops existing, **or if this
table stops listing a registered feature**. The `id` column is the registry id
(the CLI flag, where there is one).

### Every feature, on all three surfaces

| id | what it is | native (atomic units) | ASE (eV / Å) |
|---|---|---|---|
| `ecd-spectrum` | normalized signed continuous ECD; FWHM in eV; molar differential extinction | `gxtb_native.ecd_spectrum(sticks, ...)` | `get_ecd_spectrum()` |
| `vcd` | analytic harmonic VCD, orbital common-origin AAT and continuous curve; FWHM in cm^-1 | `gxtb_native.vcd(...)` | `get_vcd()` |
| `nmr-spectrum` | width-resolved unit-area NMR Lorentzians; FWHM in ppm | `gxtb_native.nmr_spectrum(sticks, ...)` | `get_nmr_spectrum()` |
| `energy` | total energy | `gxtb_native.single_point` | `energy` property |
| `free-energy` | Mermin free energy `A = E − T·S_el` | `gxtb_native.single_point` | `free_energy` property |
| `gradient` | analytic nuclear gradient | `gxtb_native.single_point(gradient=True)` | `forces` property |
| `charges` | Mulliken atomic charges | `gxtb_native.single_point` | `charges` property |
| `dipole` | dipole moment, **molecular only**. `None` (and absent from the ASE `results`, so `atoms.get_dipole_moment()` raises ASE's own `PropertyNotImplementedError`) for any cell: `Σ_A q_A r_A` is the position operator, which on the BvK torus is `i ∂/∂k`. Translating one basis atom by a lattice vector maps the crystal onto itself and changes that sum — measured on rock-salt NaCl at `a = 5.6 Å`, `\|μ\| = 8.460008` a.u. with Cl at `a/2(1,1,1)` against `4.884388` a.u. with Cl at `a/2(1,1,1) − a₁`, while the energy agrees to all twelve printed digits and the pressure to every digit of `25.480301` GPa. Under PBC use `berry_polarization` (modulo its quantum) and `born_charges` | `gxtb_native.single_point` | `dipole` property |
| `orbitals` | converged SCC electronic state | `gxtb_native.single_point(orbitals=True)` | `get_orbitals()` |
| `periodic-energy` | 3D periodic (BvK / k-point) energy | `gxtb_native.periodic_single_point` | `energy` property on a `pbc` cell |
| `stress` | analytic periodic stress tensor | `gxtb_native.periodic_single_point(stress=True)` | `stress` property |
| `periodicity-mask` | per-axis periodicity: `pbc="T T F"` slabs / `T F F` chains (real-space lattice sums masked exactly; the 3D-Ewald stack electrostatics is measured and gated after the SCF — see "Slabs and chains" below) | `gxtb_native.periodic_single_point(pbc=...)` | `energy` property on a mixed-`pbc` cell |
| `hessian` | Cartesian Hessian (analytic or FD) | `gxtb_native.hessian` | `get_hessian()` |
| `frequencies` | harmonic frequencies | `gxtb_native.frequencies` | `get_frequencies()` |
| `hessian-report` | the Hessian **with** its design §2.2 verdict — `converged`, `max_residual`, `antisymmetry` (measured before symmetrization), `provenance`, `warnings`. `hessian` returns a bare array, which has nowhere to put a flag; this is what `get_hessian()` calls internally so `calc.converged` is right afterwards | `gxtb_native.hessian_report` | `get_hessian_report()` |
| `periodic-hessian` | Γ Cartesian Hessian and harmonic modes for a periodic cell. The cell vectors and per-axis periodic mask reach the same Rust driver. The Hessian uses Hartree/bohr² in native Python and eV/Å² in ASE. Both frequency interfaces use cm⁻¹, accept isotope masses, and project out the three rigid translations. | `hessian`, `hessian_report`, `frequencies`, `frequencies_report` with `cell=` and `pbc=` | Hessian and frequency getters on periodic `Atoms` |
| `frequencies-report` | the harmonic frequencies with the same verdict (the diagonalization adds no solve, so the verdict is the Hessian's) | `gxtb_native.frequencies_report` | `get_frequencies_report()` |
| `ir-raman` | IR intensities + Raman activities | `gxtb_native.vibrational_spectra` | `get_vibrational_spectra()` |
| `analytic-raman` | the analytic dα/dR behind `ir-raman` (closed shell: 9 solves; open shell: 3N+3 solves; no displacements either way; falls back with a stated reason under an applied field, CPCM-X, or a solvated open shell) | `gxtb_native.vibrational_spectra(raman=True)` | `get_vibrational_spectra(raman=True)` |
| `polarizability` | static molecular polarizability, including the isothermal occupation and chemical-potential response at positive electronic temperature | `gxtb_native.polarizability` | `polarizability` property (Å³), `get_polarizability()` (a.u.) |
| `dynamic-polarizability` | α(ω) in bohr³ for real frequencies in Hartree. Zero frequency without damping gives the isothermal derivative. Collisionless response uses the converged occupations, including fractional occupations. `--alpha-damping` or `damping=` supplies a positive retarded width in Hartree and returns an imaginary tensor. `--time-odd-exchange` or `time_odd_exchange=True` adds the time-odd exchange kernel of the complex g-xTB Hamiltonian ([numerics](molecular-response-numerics.md#time-odd-exchange-in-the-dynamic-response)). [Kubo](https://doi.org/10.1143/JPSJ.12.570) | `gxtb_native.dynamic_polarizability` | `get_dynamic_polarizability()` |
| `lanczos-spectrum` | the coupled polarizability tensor and the absorption cross section at every frequency from one Krylov space, with its poles and weights (`--lanczos-spectrum FILE`, `--lanczos-range FROM TO STEP`, `--lanczos-width`, `--lanczos-vectors`, `--lanczos-tolerance`; [numerics](molecular-response-numerics.md#lanczos-spectrum)). Closed and collinear open shells at integer occupations | `gxtb_native.lanczos_spectrum` | `get_lanczos_spectrum()` |
| `excitations` | TD-g-xTB excited states (TDA / RPA) | `gxtb_native.excitations` | `get_excitations()` |
| `td-state-gradient` | analytic excited-state gradient | `gxtb_native.excitations(gradient_state=K)` | `get_excitations(gradient_state=K)`, `GxTB(excited_state=K)` |
| `td-hessian` | analytic excited-state Hessian d2E/dR2 and projected excited-state frequencies of every isolated root: closed-shell singlets and triplets and collinear UHF, TDA and RPA/Casida, molecules and periodic cells. Checked against Richardson differences of the analytic gradients in `tests/excited_state_derivatives.rs` and `tests/excited_state_periodic.rs` | `gxtb_native.excitations(hessian_state=K)` | `get_excitations(hessian_state=K)` |
| `roks` | the ROKS (restricted open-shell) reference of an open-shell molecule — integer high-spin, or the restricted Mermin functional at `--etemp` — with its analytic nuclear gradient (theory §31.2, §31.2a, §31.9; `W = C·½(ε + εᵀ)·Cᵀ`) and dipole moment; also in an electric field, in ALPB or CPCM-X, and under an NN model, whose shifts the gradient follows | `gxtb_native.roks(...)` | `get_roks()`; `GxTB(roks=True)` |
| `roks-hessian` | the analytic ROKS Hessian (theory §31.10, §31.10a: the frozen-(P, W) Hessian at the ROKS densities plus the orbital-response legs on the exact ROKS second variation), reported as computed with its permutation asymmetry, with the harmonic frequencies. A molecule adds the static polarizability, the atomic polar tensors and the IR intensities of the same response. Integer or thermal occupations, field, ALPB and both CPCM-X modes; an NN model is a typed refusal | `gxtb_native.roks(hessian=True)` | `get_roks(hessian=True)`; `get_hessian()`, `get_frequencies()`, `get_vibrational_spectra()` with `GxTB(roks=True)` |
| `periodic-roks` | the ROKS reference of a cell on a Γ-centred k mesh (theory §31.2b): energy, analytic gradient, stress (`--roks-stress`) and the Hessian of cell-periodic displacements, per primitive cell, at integer or thermal occupations | `gxtb_native.roks(cell=..., kpoints=..., stress=True)` | `get_roks(stress=True)` on periodic `Atoms`; `GxTB(roks=True, kpts=...)` |
| `mrsf` | MRSF-TDA (mixed-reference spin-flip TDA) on the ROKS triplet (theory §31): singlet and triplet channels, `<S²>`, the dominant configurations, ω with and without the antisymmetric exchange, oscillator strengths S0→Sn; kernel `covariant` (default) or `exchange`, coupling `mrsf` (published, default) or `ci` (union-space CI). Molecules, also in an electric field, in ALPB or in CPCM-X, and cells at Γ; k meshes, DC, `kT > 0` and quintets are typed refusals | `gxtb_native.mrsf(...)` | `get_mrsf()` |
| `mrsf-state` | the analytic nuclear gradient of one MRSF state (theory §31.9: the energy expansion, the Z-vector on the exact ROKS Hessian with `g_SF`, both halves of the kernel geometry), in the same environments as the states; NN shifts are a typed refusal in Python and ASE | `gxtb_native.mrsf(gradient_state="S1")` | `get_mrsf(gradient_state="S1")` |
| `mrsf-hessian` | the analytic nuclear Hessian of one MRSF state (theory §31.10: the 2n+1 form `D²Φ[T_a, T_b] + 2(A^{[a]}v)ᵀv^b` on the ROKS orbital legs, the amplitude response by projected MINRES, the multiplier responses cancelling exactly), reported as computed with its permutation asymmetry and three internal-route checks; CLI adds the projected harmonic frequencies. A root within 1e-6 Eh of another root of its channel is a typed refusal | `gxtb_native.mrsf(hessian_state="S1")` | `get_mrsf(hessian_state="S1")` |
| `stability` | wavefunction stability eigenvalues per channel (design §17) with verdicts, plus two opt-in follow-into-the-basin mechanisms, report-only by default: `follow_unstable` / `--stab-follow` descends the internal channels and never switches the reference class, `follow_external` / `--stab-follow-external` then follows the lowest external instability into the noncollinear spinor SCF. Molecular and Γ-point cells, closed and open shell | `gxtb_native.stability` | `get_stability()` |
| `td-ecd` | ECD rotatory strengths `R_n` of every TD state in both gauges (design §8 magnetic follow-up): `R = Im(⟨0|μ|n⟩·⟨n|m|0⟩)` with `μ = −r` and `m = −L/2c`, about one global gauge origin. `R(velocity)` is origin invariant structurally (`w·(e×w) ≡ 0`); `R(length)` shifts by the closed form `+(1/2c)·d·(e×w)`, which is a measure of basis incompleteness rather than a knob. Reported in a.u. and in 10⁻⁴⁰ esu² cm² (the unit other programs print); the velocity/length ratio rides along as an `[experimental]` basis diagnostic, never a gate. Closed and open shell; triplets are an exact SPIN-selection zero; a periodic input is a typed PBC orbital magnetization refusal | `gxtb_native.td_ecd` | `get_td_ecd()` |
| `td-ecd-giao` | London length-gauge rotatory strengths for the restricted or collinear spin-conserving RPA or TDA of a molecule or, per primitive cell, of a periodic insulator. Select the operator-valued phase with `--td-ecd-giao-full-phase`. Each line includes the excitation energy, oscillator strength, transition moments and rotatory strength in atomic and cgs units. | `gxtb_native.td_ecd_giao(phase_model=...)` | `get_td_ecd_giao(phase_model=...)` |
| `cotton-mouton` | the Cotton–Mouton hypermagnetizability `η_{αβγδ} = −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ` (a.u., `(3,3,3,3)`) and its anisotropy `Δη = (1/15)Σ(3η_{αβαβ} − η_{ααββ})` (design §13, theory §33) — **the Cotton-Mouton hypermagnetizability, landed**. Analytic: the `2n+2` assembly of theory §6.1 with the pairing functional of §6.3 written out for metric-carrying legs, the exchange charge chain `λ(q)` included exactly (an affine chain, its two-point terms identities rather than quotients, the affinity measured). Gated against the second field difference of the analytic `χ` — `1.5e-7`, `1.8e-7`, `1.1e-9` relative on the components the oracle pins for water — beside five identities at machine precision that share no objects with the oracle. The result carries them: `pairing_asymmetry` (§6.4 ii), `index_symmetry_magnetic` / `index_symmetry_field` (not symmetric row by row, so a measurement of the assembly's signs), `charge_chain_nonlinearity`. Molecular; a closed shell, or a collinear open shell assembled per spin channel (open-shell Cotton-Mouton, landed; theory §33.5), gated in the closed-shell limit against the restricted assembly and against the second field difference of the unrestricted `χ` on the water cation | `gxtb_native.cotton_mouton` | `get_cotton_mouton` |
| `mcd` | Isotropic Faraday coefficients of a restricted singlet or collinear unrestricted reference, for a molecule or for the vertical excitations of a periodic insulator per primitive cell, with the pair-midpoint London phase and spin-conserving transitions. Use `method="rpa"` or `--td-full` for the full response. The default is TDA. Each complete resolved band gives the energy (Eh), degeneracy and Faraday coefficients in Gaussian atomic units of field. The orbital model gives zero population `C` for a nondegenerate or purely spin-degenerate ground state. | `gxtb_native.mcd` | `get_mcd()` |
| `molecular-mcd-curie` | Molecular active-space CI Faraday C with explicit SOC and orbital plus spin Zeeman coupling. The result carries conditional ground-multiplet slopes, the active-CI Gibbs population, complete final bands, and the guide and SOC provenance. | `gxtb_native.molecular_mcd_curie` | `get_molecular_mcd_curie()` |
| `beta` | Molecular first hyperpolarizability β in atomic units. The static, SHG, EOPE, OR, SFG and DFG processes fix the signs of the input frequencies. The undamped analytic response supports closed and collinear open shells. A positive `damping` in Hartree per incident field returns real and imaginary 3×3×3 tensors. `--time-odd-exchange` or `time_odd_exchange=True` adds the time-odd exchange kernel for undamped zero-temperature references. [Equations and independent comparisons](damped-nonlinear-response.md). | `gxtb_native.hyperpolarizability` | `get_hyperpolarizability()` |
| `dynamic-beta` | the FREQUENCY-DEPENDENT first hyperpolarizability `β(−ω_σ; ω₁,ω₂)` — the `beta` row above at a named `process=` (`shg`, `eope`, `or`, `sfg`, `dfg`): one object with the static tensor, reached through the same entry points, so this registry row names the same three surfaces. Six / nine first-order solves, no second-order pair, closed or collinear open shell (the open shell per spin: each leg one coupled two-spin solve, its odd half per channel — open-shell dynamic response, theory §24.11, gated in the closed-shell limit to 1.2e-12 and by the electro-optic oracle on a doublet and a triplet), resonance-tested before any solve; the static arguments are the static route bit for bit. Every leg enters through its signed response `U(±ω) = Z ± ωΔ⁻¹Z` (theory §24.10, signed dynamic-response legs). Measured on water: the electro-optic `β(−ω;ω,0)` against the field difference of the analytic `α(ω)` at ω = 0 / 0.005 / 0.01 / 0.02 / 0.04 agrees to the static floor at every ω (before signed dynamic-response legs it drifted as `ω²` — the recorded verdict: the defect of theory §24.9 lived in the legs' rotation factors) | `gxtb_native.hyperpolarizability` (`process=`) | `get_hyperpolarizability(process=...)` |
| `gamma` | Molecular second hyperpolarizability γ in atomic units for static, THG, optical Kerr and dc-Kerr processes. Closed and collinear open shells use the analytic undamped response, with the open-shell zero-frequency limit taken through the static engine. A positive `damping` in Hartree per incident field returns real and imaginary 3×3×3×3 tensors. The result reports solver residuals, permutation diagnostics and the field frequencies. `--time-odd-exchange` or `time_odd_exchange=True` adds the time-odd exchange kernel for undamped zero-temperature references. [Damping, environment and independent comparisons](damped-nonlinear-response.md). | `gxtb_native.second_hyperpolarizability` | `get_second_hyperpolarizability()` |
| `anharm` | cubic force field + VPT2 | `gxtb_native.anharmonic` | `get_anharmonic()` |
| `response-save` | `U^F`, `dP/dF`, `dP/dR` | `gxtb_native.response_derivatives` | `get_response_derivatives()` |
| `hyperfine` | hyperfine `A_iso` (Fermi contact, MHz) **plus the traceless spin-dipole tensor `A_dip` per atom** (NMR integral families, `dipolar`); an element with no tabulated magnetic isotope is a typed skip, never a zero | `gxtb_native.hyperfine` | `get_hyperfine()` |
| `spin-susceptibility` | local spin susceptibility `χ(A,A') = ∂m_A/∂h_{A'}` (design §9.1), shell- and atom-resolved. The sum rule `max_A \|Σ_{A'} χ(A,A')\|` and the symmetry residual come back as measured numbers beside the scale `max \|χ\|` — the first is exactly zero in exact arithmetic because summing the local spin fields rebuilds the uniform one, and the second is a Maxwell relation asserted, not imposed (the matrix is built asymmetrically). Molecular, `kT = 0` | `gxtb_native.spin_susceptibility` | `get_spin_susceptibility()` |
| `pauli-spin-susceptibility` | the uniform (Pauli) spin susceptibility `χ = dM/dh` at finite electronic temperature (design §9.1's deferred item; §19.3's `B^spin_z`, `q = 0`, Fermi-smeared cell). One number, not the atom-resolved `χ(A,A')` of the row above — the two differ by the particle constraint rather than by resolution. Holding `N_α` and `N_β` separately, which is what the unrestricted SCF converges under, lets the two Fermi levels absorb the Zeeman shift completely and `χ` is then exactly zero; the Pauli question holds only the total `N` with one shared multiplier, so electrons flow between the channels. `independent_particle` (the same solve with the coupled kernel off) comes back beside it so the kernel's share is a measurement rather than a claim, and `delta_mu` because its vanishing by the α↔β antisymmetry is an observation, not an assumption. Needs a restricted reference and `etemp > 0`; at `kT = 0` there are no diagonal unknowns and `χ` is exactly `0.0`, reported as such rather than as a small number. A Γ cell is admitted by the Rust entry point; a k-point stack is refused by name | `gxtb_native.pauli_susceptibility` | `get_pauli_susceptibility()` |
| `fermi-contact-couplings` | the **Fermi-contact channel** of the indirect nuclear spin–spin coupling (design §9.2): `K^FC` in a.u. and the FC channel alone in Hz, per ordered pair, with the isotope used. **This is not `J`** — the result carries the FC channel only (SD, PSO and DSO are typed `Deferred` in it), so `j_hz` is `None` for every pair and the accurate partial number is `fc_j_hz`; the four-channel `J` is `spin-spin-couplings`. Molecular, `kT = 0`, closed or open shell | `gxtb_native.fermi_contact_couplings` | `get_fermi_contact_couplings()` |
| `spin-spin-couplings` | Molecular indirect nuclear coupling for restricted and collinear UHF references at zero electronic temperature. Each ordered distinct pair carries the FC, SD, PSO and DSO tensors in a.u., the FC–SD cross term, `k_total` and `j_hz`. UHF holds the total spin direction along Cartesian z at fixed spin populations. `dso_grid` records quadrature convergence and the electron count. **Experimental** because the contact density uses a minimal valence basis (`CLI: --j-couplings`). | `gxtb_native.spin_spin_couplings` | `get_spin_spin_couplings()` |
| `nmr-shielding` | Orbital shielding tensors `σ_ab = ∂²E/∂B_a∂m_b` in ppm for restricted and collinear UHF references at zero electronic temperature, of a molecule or of the nuclei of one primitive cell of a bulk insulator on the k mesh. The analytic field response includes PSO, pair-midpoint DSO and the GIAO cross term on the London Hamiltonian with `T^mag`. UHF uses fixed spin populations. Absolute values are experimental because the model lacks core shells. See the translation, one-centre and finite-`B` checks in the shielding module (`CLI: --nmr-shielding`). | `gxtb_native.nmr_shieldings` | `get_nmr_shieldings()` |
| `opt-fixed-cell` | **periodic relaxation, mode (i)**: the atoms relax under the analytic periodic gradient inside the input cell, which is carried through bit-identical. Converged on `max\|F\| ≤ 1e-4 Eh/bohr` (the default) — not on an RMS, because the variable-cell sibling's DOF vector mixes positions with scaled strains and an RMS over it is a statement about neither quantity. No stress is evaluated, so the reported `max_stress` is 0 | `gxtb_native.optimize_periodic(..., relax_cell=False)` | `optimize_periodic(relax_cell=False)` |
| `cell-opt` | **periodic relaxation, mode (ii)**: atoms and cell, through the unit-cell filter (one L-BFGS over `[3N unstrained positions; 6 Voigt strains]`, the same construction as ASE's `UnitCellFilter`/`FrechetCellFilter`), driven by the analytic gradient and the analytic stress. Converged on `max\|F\| ≤ 1e-4 Eh/bohr` **and** `max\|σ\| ≤ 1e-5 Eh/bohr³`. A finite `etemp` is a typed refusal on both modes: the occupation response of a smeared reference is in neither the force nor the stress | `gxtb_native.optimize_periodic(..., relax_cell=True)` | `optimize_periodic(relax_cell=True)` |
| `elastic` | elastic constants `C_IJ`, **analytic** (design §7 (strain response)): the `2n+1` second derivative `V·C_IJ = E^{(εε)}_frozen + Tr[F^{(ε_I)}P^{(ε_J)}] − Tr[S^{(ε_I)}W^{(ε_J)}]` over the six Voigt strain CPHF solves — one SCF, one frozen-functional Jet pass, six solves, and **no finite difference in the value**, so `interchange_asymmetry` (`max \|C_IJ − C_JI\|` on the unsymmetrised assembly) is a machine-precision measurement rather than a truncation error. `relax_ions` gives `C^rel = C − (1/V)ΛᵀΦ⁺Λ` from the analytic internal-strain tensor and one Γ Hessian instead of 13 L-BFGS relaxations. Gas phase, cold EEQ-BC basis, no field and no `etemp`, and a closed shell or (v0.6.0) an unrestricted open-shell cell, whose tensor sums the per-spin response blocks; every other configuration falls back to the finite-difference cross gate (`--elastic-fd`, `finite_difference=True`) with the reason in `route_reason` — never silently | `gxtb_native.elastic_constants` | `get_elastic_constants()` |
| `elastic-fd` | the finite-difference cross gate of `elastic` (central FD of the analytic stress, 12 SCFs): the reference the analytic route is held to and the only route for refused configurations | `gxtb_native.elastic_constants(..., finite_difference=True)` | `get_elastic_constants()` |
| `mixed-derivatives` | mixed **analytic** third or fourth derivatives over pattern, strain and field slots (v0.6.0), molecular or periodic (Γ), closed or open shell: `--mixed-derivatives "c0,c3,e0;c3,c3,e1"` (`c<i>` Cartesian coordinate `3·atom+axis`, `p<i>` a row of a caller pattern table, `e<v>` engineering Voigt strain in the `--elastic` convention, `f<a>` a unit field). Three slots per tuple give the `2n+1` third derivative, four the `2n+2` fourth derivative; values in Eh per unit of each slot variable, in the slot order given, never symmetrized. An unrestricted cell carries up to two strain slots per tuple, and a warning names the strains whose values have not been compared with finite differences; a field slot on a cell, and every tuple the engines do not carry, is refused by name | `gxtb_native.analytic_mixed_derivatives` | `get_analytic_mixed_derivatives()` |
| `toec` | third-order elastic constants `C⁽³⁾_αβγ = (1/V₀)∂³E/∂ε_α∂ε_β∂ε_γ` (engineering strain, **not** Brugger), stress-difference route: strain second differences of the symmetric probe `T̃ = (1/V₀)∂E/∂ε` built from the analytic stress, 73 stress SCFs. Kept as the cross gate of `toec-analytic` | `gxtb_native.third_order_elastic_constants` | `get_third_order_elastic_constants()` |
| `toec-analytic` | the **analytic** third-order elastic constants (`--toec-route analytic`, `route="analytic"`): the `2n+1` third derivative on three strain legs — the six strain response strain CPHF solves plus one order-3 six-variable frozen-functional pass per evaluated triple, **no strain step anywhere in the value**. All 216 ordered triples are assembled independently, so `permutation_asymmetry` compares two independent assemblies instead of a stencil against itself; `rotational_residual` is `None` (not measured — the analytic route builds no `G = V·σ·(1+ε)⁻¹`). `strain_step` is refused on this route. **Cost**: measured at `903.7 s` of single-thread CPU per triple on a two-atom NaCl Γ cell (`143.2 s` fixed), i.e. `~2.0e5 s` CPU for the full tensor — design §12 (the heavy-gate backlog); for a few components use the Rust entry `elastic::third_order::analytic_third_order_components` | `gxtb_native.third_order_elastic_constants(..., route="analytic")` | `get_third_order_elastic_constants(route="analytic")` |
| `foec` | fourth-order elastic constants: the stress-difference stencil by default, and `route="analytic"` the full analytic `C⁽⁴⁾` (analytic fourth-order elastic constants, the full tensor since the previous revision — the `2n+2` engine over the 126 unordered Voigt quadruples with the 21 strain pairs solved once, permutation asymmetry measured on reversed orderings; expensive, design §12 (the heavy-gate backlog) entry 6 carries the cost) | `gxtb_native.fourth_order_elastic_constants` | `get_fourth_order_elastic_constants` |
| `piezoelectric-tensor` | the proper piezoelectric tensor `e_{α,I}` (the piezoelectric response, theory §19): the strain derivative of the reduced Berry phase with the prefactor held at the unstrained cell, **plus the AES atomic-dipole leg** — both legs are returned separately, because a route that drops the AES leg still passes every symmetry gate. The improper tensor, the convective term between them, and `max \|clamped − (improper − convective)\|` come back as measured numbers. **Read `column_determined` (3, 6)**: a Wilson-loop string needs at least three BvK divisions along its lattice direction, and an undetermined entry is left at zero, indistinguishable from a symmetry zero unless the mask is read. `e` in e/bohr² and C/m²; `relax_ions=True` adds the internal-strain correction (and refuses a geometry off internal equilibrium), `strain_charge=True` also builds `d = e·C⁻¹` in pC/N | `gxtb_native.piezoelectric_tensor` | `get_piezoelectric_tensor()` |
| `phonons` | phonons on the BvK grid | `gxtb_native.phonons` | `get_phonons()` |
| `phonons-band` | phonon band path (Gonze–Lee split) | `gxtb_native.phonon_band` | `get_phonon_band()` |
| `born-charges` | Born charges `Z_model` (the model route, `source="model"` — the default everywhere, and what `--nac` consumes) | `gxtb_native.born_charges` | `born_effective_charges` property, `get_born_charges()` |
| `born-charges-dfpt` | Born charges `Z*` from first principles (the d/dk-DFPT route of design §6, one response solve per primitive DOF). A selectable source on the same names — `--born-charges-source dfpt`, `source="dfpt"` — so the default of every existing name is unchanged; every result says which route produced it in `source`. Its `provenance` is `Analytic` under PBC too since the periodic AES F_R ledger item closed, reported, not relabelled | `gxtb_native.born_charges(source="dfpt")` | `get_born_charges(source="dfpt")` |
| `dielectric-tensor` | high-frequency ε∞ from first principles (d/dk-DFPT, design §6). **Unrelated to `--nac-epsilon`**: the phonon band path takes ε∞ as an input and does not consume this tensor | `gxtb_native.dielectric_tensor` | `dielectric_tensor` property, `get_dielectric_tensor()` |
| `quantum-metric` | the quantum metric of the occupied bands and their Berry curvature on a k grid, and the conductivity of the transitions between the bands, whose inverse moment is the metric ([numerics](molecular-response-numerics.md#quantum-metric)). Bulk insulators, closed or collinear open shell | `gxtb_native.quantum_metric` | `get_quantum_metric()` |
| `periodic-beta` | the periodic first hyperpolarizability `β^cell = −∂³E/∂F∂F∂F` per primitive cell (a.u.), symmetric 2n+1 on the Bloch `k` stack with the crystal-only covariant `i∂_k` leg in closed form (theory §23, periodic β): the three `d/dk` field legs of `dielectric-tensor`, six third-kernel evaluations, no second-order solve. Reports the interchange residue (theory (23.15)) — the exact difference to its Hellmann–Feynman partner on the same grid, a quadrature residue of the BvK torus that vanishes on every diagonal component and in the dense-`k` limit — as the number `β^cell` converges in `replication` by (warning above 1e-2 of `max |β|`). 3D bulk, closed or collinear open shell — the reference decides the route (per-spin `k` stack with the coupled UCPHF kernels, `dfpt::field_beta_unrestricted`, open-shell periodic β; gated on the closed-shell limit and the big-box limit against the molecular open-shell `β`) | `gxtb_native.periodic_hyperpolarizability` | `get_periodic_hyperpolarizability()` |
| `periodic-raman` | the periodic Raman tensor `∂α^cell_ab/∂u_κγ` per primitive cell (bohr², `(3N, 3, 3)`, every image of atom `κ` moved), the displacement as the Hellmann–Feynman index of the `d/dk` field response (theory §30, periodic Raman): the three field legs of `dielectric-tensor` and six second-order pair solves — 9 solves for any atom count, every displacement through frozen contractions (the `F_R` columns, `∂S/∂R`, the displacement derivative of the ket-cell position operator, the periodic AES map derivative, the frozen-kernel Jet). Analytic. Reports the grid residue (theory (30.6*)) the tensor converges in `replication` by — it is the trapezoidal discretization of the dense-`k` identity and differs from the displacement derivative of `α^cell` on the same grid by a grid sum of total `k` derivatives (theory (30.13), gated against the FD of `α^cell`) — with a warning above 1e-2 of `max |∂α/∂u|`; the acoustic sum rule (exact on any grid), the `(a, b)` asymmetry and the crystal-only covariant piece. `modes` adds the Γ modes of the folded supercell analytic Hessian with Raman activities (Å⁴/amu per cell) whose provenance is the periodic Hessian's FiniteDifference (the periodic finite-difference rows). 3D bulk, closed or collinear open shell (routed on the reference, theory §30.7). A periodic state handed to `response::raman::analytic_raman_tensor{,_unrestricted}` takes the same engine on its own Γ torus | `gxtb_native.periodic_raman` | `get_periodic_raman()` |
| `dielectric-q` | Macroscopic longitudinal dielectric function from the reciprocal of the inverse dielectric head, induced charge response, and shell-model induced potential at finite commensurate q (theory §25). Restricted 3D bulk and collinear 3D bulk with integer occupations and resolved spin gaps. | `gxtb_native.dielectric_at_q` | `get_dielectric_at_q()` |
| `berry-polarization` | Berry-phase (Wilson-loop) macroscopic polarization. **Defined only modulo the quantum `a_α/V`** — meaningful as a difference along an adiabatic path, reduced to the nearest quantum — so `total` never comes back without `quantum`, `sampled` and `determined`, and there is no "reduce to the first branch" convenience. Deliberately not the ASE `polarization` property (a bare 3-vector in `results` has nowhere to say which branch it is) | `gxtb_native.berry_polarization` | `get_polarization()` |
| `wannier-flow` | Hybrid WANNIER charge centres and their flow (Wannier charge centres): the eigenphases of the Wilson loop of the occupied manifold along one reciprocal axis, as a function of a transverse one, in the same sign convention `dfpt::berry` uses for the polarization. The winding of their sum is the Chern number — and the report carries that integer computed a second way, through the Fukui–Hatsugai–Suzuki plaquette sum of `dfpt::hall`, which is a genuinely different algorithm (a discrete winding of a 1D flow against a lattice field-strength sum). Both run on the same `OccupiedManifold` and the same link overlaps; the plaquette algebra is not touched. The two agree on the whole Hofstadter staircase `−1, −2, 0, +2, +1` at `φ_plaquette = 1/3`. The Chern sign is minus the forward winding of the total phase, which lattice Stokes derives (the plaquette sum telescopes to a backward difference) rather than fits. Gauge invariance under a `k`-dependent unitary mixing of the occupied bands is gated at 1.110e-16. Unlike the plaquette sum this is not exact on a finite mesh, so `worst_phase_step` is what says whether the flow was resolved. Deliberately a method and not a property: the answer is a curve plus two integers | `gxtb_native.wannier_flow` | `get_wannier_flow()` |
| `berry-dipole` | the BERRY curvature dipole `D_ab = Σ_n ∫[dk] f_0 ∂_a Ω^n_b` (the Berry curvature dipole), the intrinsic time-reversal-even second-order Hall coefficient, in its Fermi-surface form: the exact band velocities of band-derived quantities times the per-band Fukui–Hatsugai–Suzuki plaquette curvature (four plaquettes averaged around each mesh point, the three plane fluxes solved for the Cartesian vector), under the same Fermi window and chemical potential the Boltzmann transport uses. A PSEUDOTENSOR — zero in a centrosymmetric crystal, only `D_xy = −D_yx` in a polar `C_4v` crystal — and a FERMI-SURFACE quantity (zero in a gapped crystal at `T → 0`; dope it or place `μ` in a band, and `active_states = 0` says when nothing was there). Gated on rocksalt: the inversion zero, the `C_4v` selection rule, rigid-rotation covariance and mesh convergence. The second-order Hall conductivity needs a relaxation time no ground state supplies, so `D` (1/bohr) is reported and `χ_abc` is not; the sign follows the crate's Chern-number convention. Deliberately a method: a temperature and a filling are named per call | `gxtb_native.berry_curvature_dipole` | `get_berry_curvature_dipole()` |
| `boltzmann-transport` | Electronic BOLTZMANN transport in the constant relaxation time approximation (electronic Boltzmann transport): `σ/τ`, the Seebeck tensor and the electronic thermal conductivity from the analytic band velocities of band-derived quantities, over a temperature ladder. **Not the phonon Boltzmann solver**, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope by name — that is a different theory consuming force-constant tensors. `σ` and `κ_e` come back divided by `τ` because CRTA makes `τ` an input and no ground-state calculation determines one; the Seebeck coefficient and the Lorenz number are `τ`-FREE and come back outright. The transport distribution uses `tr_D(V_α V_β)` over band multiplets, not the band-diagonal `v_α v_β`: inside a degenerate multiplet the band-diagonal velocity is basis-dependent, and the diagonal-only form gave a 0.9% conductivity anisotropy on an `O_h` crystal where the point group forbids any. `σ` is pseudo-inverted on its conducting subspace, so a vacuum direction gets no thermopower rather than a floored division. Gated against the Wiedemann–Franz constant `π²/3` (2.7e-4 relative) and the Mott thermopower (1.000225, Richardson-arbitrated). Deliberately a method and not a property: the answer is a temperature ladder | `gxtb_native.boltzmann_transport` | `get_boltzmann_transport()` |
| `effective-mass` | Band group velocities and the effective mass tensor at one `k` (design §18.2 (band-derived quantities)): `∂ε_n/∂k_α` and `∂²ε_n/∂k_α∂k_β` from the analytic `k` derivatives of the converged BvK Fock, no finite differences. Atomic units, so the curvature is an inverse mass and `m* = 1/curvature` in electron masses. A degenerate multiplet — which is where band edges live — has no per-band 3×3 tensor, because the `M^{αβ}` do not generally commute; it is reported as the `|D|` eigenvalues of `M^{αα}` along each Cartesian axis, i.e. diagonalized within the multiplet, plus the measured commutator defect that says whether the three axes share an eigenbasis. An axis along which the multiplet splits at first order carries no second-order mass and is withheld with the splitting named. One second-order degenerate-perturbation code path covers both cases and reduces exactly to `dk_sternheimer`'s band-by-band Hessian at `|D| = 1` (gated at 4.4e-16 on a scale of 0.97). Deliberately a method and not a property: the answer is per multiplet at one `k`, and a degenerate multiplet has no tensor to store | `gxtb_native.effective_mass` | `get_effective_mass()` |
| `hall-conductivity` | Insulating Hall sheet in S at an explicit reciprocal plane, offset and mesh, with a two-slice stack estimate in S/m for the supplied layer repeat. [Theory and inputs](hall-transport.md). | `gxtb_native.hall_conductivity` | `get_hall_conductivity()` |
| `quantum-hall` | Quantized HALL conductance at a finite `B` under PBC (design §8.8 (the commensurate-flux magnetic supercell) + §8.9 the Hall conductance): the magnetic supercell at a commensurate flux `Φ_cell/Φ₀ = p/q`, handed band by band to the TKNN integer of `dfpt::hall`. An incommensurate field is refused by name and the refusal lists the nearest admissible fields and the `q` each costs — nothing is snapped silently. Returns a staircase (one plateau per filling, with the fillings that carry no isolated manifold marked as such), `σ_xy = C e²/h`, and the sum rule (a full band manifold has `C = 0`) measured. The bands are the Peierls spectrum of the converged ZERO-FIELD Hamiltonian; the density is not re-converged in the field (the self-consistent periodic magnetic SCF, refused by name). Deliberately a method and not a property: a single number in `calc.results` would have to pick one filling silently. **experimental**: g-xTB is not parameterized for magnetic response | `gxtb_native.quantum_hall` | `get_quantum_hall()` |
| `cubic-fc` | periodic cubic force constants on a BvK supercell — Analytic by default (2n+1 on the supercell, closed- And open-shell cells, the latter since periodic open-shell response on the per-spin engine; `provenance` is `Analytic` under PBC too since the periodic AES F_R ledger item closed), `route="hessian-differences"` / `--cubic-fc-route hessian-differences` for the cross-gate route | `gxtb_native.cubic_force_constants` | `get_cubic_force_constants()` |
| `spin-orbit` | spin–orbit coupling in the spinor Fock (spin-orbit coupling in the spinor Fock, design §8.7 / §9.3): `H_SO = Σ_A Σ_l ζ_{Z_A,l} L⃗·S⃗` on the AO ⊗ spin basis, added to the spinor Fock at every cycle; the spin–orbit energy is `E_el(ζ) − E_el(0)` between two spinor SCFs on one code path (a zero-`ζ` spinor SCF is the reference). `ζ` is a required input with no default — a table `{(Z, l): ζ}` with a `provenance` string, or `model="unscreened-hydrogenic"` selected by name (it states that its magnitudes are badly too large and only the ordering is meaningful) — and a missing `(Z, l)` for a shell that is present refuses per element, never a silent zero (the basis carries `p` on the second row, `p` and `d` from the third, and only `s` on hydrogen). Gated on the production SCF: a full shell is inert and its six `p` spinor levels split by the Landé rule (`4 × +ζ/2`, `2 × −ζ`), the energy of a real reference is second order in `ζ` (`first_order` is exactly zero, the shift quadruples when `ζ` doubles, `⟨H_SO⟩/shift → 2`), `ζ ≡ 0` is the zero-field spinor SCF bit for bit, a rigid rotation leaves `E(ζ)` invariant. Molecular or a Γ cell; a `k` stack is k-point spin-orbit coupling | `gxtb_native.spin_orbit` | `get_spin_orbit()` |
| `g-tensor` | the electronic `g`-TENSOR (the g-tensor): `g = g_e 1 + Δg`, `Δg_lk = (2/S) E^{(B_l, λ_k)}` — the coupled orbital-Zeeman / spin–orbit cross term of a collinear open-shell reference, by `2n+1` one contraction of the per-spin London first-order density of the magnetizability with `Im(ζ L_k/2)` of `H_SO` (no frozen cross term: `H_SO` carries no London phase, `S` no `ζ`), so exactly linear in `ζ`. Rows = field, columns = spin axis; the principal values and the antisymmetry measured. Not included, and said in the warnings: the relativistic mass and diamagnetic gauge corrections. Gated on NH `³Σ⁻`: the parallel shift is a structural zero, the perpendicular pair degenerate, rotation covariance, translation invariance, and the oracle — the finite-`B` London-UHF derivative of `⟨H_SO⟩`, Richardson-arbitrated — reproduces the contraction. A closed shell is refused (no spin to define `g` on); `ζ` as in `spin-orbit` | `gxtb_native.g_tensor` | `get_g_tensor(zeta=...)` |
| `magnetoelectric` | the linear magnetoelectric response (the magnetoelectric response): `α^{ME}_{ab,k} = ∂μ_a/∂B_b = −E^{(F_a, B_b, λ_k)}`, the electric dipole a magnetic field induces on a collinear open-shell reference, to first order in the spin–orbit coupling — by `2n+1` one contraction of the per-spin mixed magnetic × electric second-order density of the open-shell Cotton–Mouton assembly (open-shell Cotton-Mouton) with `Im(ζ L_k/2)` of `H_SO` (no frozen term: `H_SO` is on-site, unphased, field-free). Exactly linear in `ζ`; a centrosymmetric radical is a structural zero (`F` is odd under inversion). `[F axis][B axis][spin axis]`, with the `k = z` slice beside it. Not included, and said in the warnings: the relativistic mass and diamagnetic gauge corrections and every nuclear contribution. Gated on the water cation against the Richardson-arbitrated electric-field derivative of the `g`-tensor contraction, on O₂ (zero), on linearity in `ζ` and on rotation covariance | `gxtb_native.magnetoelectric` | `get_magnetoelectric()` |
| `broken-symmetry-exchange` | the BROKEN-SYMMETRY exchange coupling `J` between two spin sites (broken-symmetry exchange coupling, theory §28), `H = −2J Ŝ_A·Ŝ_B`: the high-spin determinant (the request) and the flipped `M_s = |S_A − S_B|` determinant from a guess built on the HS spin densities, both at one geometry; `J` by the Yamaguchi mapping (the headline, right in both overlap limits) beside Noodleman (weak overlap) and Bencini (strong overlap), in Eh and cm⁻¹, with both `⟨Ŝ²⟩`, the Mulliken site spin populations and whether the BS SCF kept the flip (`localized`). Gated: the localized limit on H···H, the collapse identity on H₂ against an independent restricted singlet, site-swap invariance, the typed refusals. An interpretation of two g-xTB SCF energies; molecules only (periodic broken-symmetry exchange refuses a cell) | `gxtb_native.broken_symmetry_exchange` | `get_broken_symmetry_exchange()` |
| `magneto-optical` | the MAGNETO-OPTICAL response (the magneto-optical response): `α^{MO}_{ab,k}(ω)`, the `a↔b`-odd part of `∂α_ab(ω)/∂λ_k` on a collinear open-shell reference — the antisymmetric dynamic polarizability behind the Faraday rotation and the magneto-optical Kerr effect, to first order in the spin–orbit coupling (`½[α_ab − α_ba] = i α^{MO}`). By the quasienergy Hellmann–Feynman theorem in `λ` it is the antisymmetric DC second-order density of the two fields at `−ω`/`+ω` — bilinear in `Z` and the odd half `D = ωΔ⁻¹Z` of the Casida response, algebraic under the TD convention `A − B = Δ` (theory §33.7) — contracted with `Im(ζ L_k/2)`. One entry per frequency, each validated against the lowest UHF-RPA excitation before any solve; the Faraday/Kerr pseudo-vector `½ε_abc α_ab` per spin axis beside it. Structurally gated (zero at `ω = 0`, odd in `a↔b` measured, zero on a closed shell, linear in `ζ`, covariant, the `O(ω)` law with ratio 4); ORACLE-GATED by the spinor dynamic polarizability: the Richardson `ζ`-difference of the antisymmetric `α(ω)` of the spin–orbit spinor state (`spinor-polarizability`, the same TD-convention functional) reproduces it to `5.2e-10` on `2.665e-3` on the water cation. Not included: the relativistic mass and diamagnetic gauge corrections, nuclear and local-field terms, the bulk conversion to a rotation angle | `gxtb_native.magneto_optical` | `get_magneto_optical()` |
| `spinor-polarizability` | the dynamic polarizability `α_ab(ω)` of the spin–orbit spinor state (the spinor dynamic polarizability, theory §32): the spinor SCF of the TD-convention functional `E[Π_s P]` (every density functional reads the AO-symmetric part of each spin block — `A − B = Δ` as one functional, governing the reference too) with `H_SO` in its Fock, then the linear response of its `2N` spinors (complex `X, Y`, field operator `h ⊗ 1₂`, the complex-linear extension of the exact kernel). `Re α`, `Im α` and `Im α^A` (`α^A = ½(α − αᵀ)`, the Faraday/Kerr tensor at finite `ζ`) per frequency, negative frequencies allowed (`α(−ω) = α(ω)*`). On a magnetized state `Λ − ωΔ_m` is Hermitian and indefinite (one precession root below every other root), so the solve is preconditioned MINRES and every request carries an inertia certificate at `max|ω| + w` in place of the lowest-root test, and a second one at `min|ω| − w` keeping every nonzero frequency a window above the precession root (itself a pole; for `S = ½` a mean-field artifact); its `ζ`-difference is the oracle of `magneto-optical` | `gxtb_native.spinor_dynamic_polarizability` | `get_spinor_dynamic_polarizability()` |
| `optical-activity` | Paired Casida response for restricted and collinear UHF molecules with integer occupations. Each frequency below the lowest RPA excitation gives `G′`, the length-gauge dipole polarizability `alpha_length`, and the electric-dipole–quadrupole tensor `dipole_quadrupole` in atomic units. The printed gauge origin sets the angular momentum and quadrupole operators. Their tensors are origin dependent in a finite basis. The trace of `G′` is a pseudoscalar and vanishes on achiral molecules. The response route is checked against the complete RPA state sum. | `gxtb_native.optical_activity` | `get_optical_activity()` |
| `roa` | Raman optical activity (Raman optical activity, theory §27): `∂α/∂R`, `∂G′/∂R` and `∂A/∂R` at the laser frequency from the `(R, F(ω))` second order with its odd sector — the closed-form sin equation (27.7) and the `O(ω²)` source line (27.8) the frequency-shifted static route lacks — contracted with the exact `r`, the traceless quadrupole and `L` about the gauge origin (integral geometry derivatives with the q-vSZP coefficient response), projected on the analytic Hessian's Eckart modes; per mode Barron's invariants `α²`, `β(α)²`, `αG′`, `β(G′)²`, `β(A)²` and the CIDs `Δ(0°)`, `Δ(180°)`, `Δ_x(90°)`, `Δ_z(90°)`. Gated against Richardson differences of `optical_activity` along nuclear coordinates of H₂O₂ (every component: `∂α` 3.7e-10 / 1.9e-10, `∂G′` 1.1e-9 / 2.8e-9, `∂A` 6.7e-10 / 1.6e-9 relative), the achiral zero on water (αG′ ~1e-16, β(G′)² ~2e-16, β(A)² ~3e-18), the AO-contraction identity (at the level of two independent PCG solves, ~1e-10 of the scale); the origin dependence of `Δ(180°)` for a 1-bohr shift is measured (1.0e-7). Length gauge for molecular RHF and collinear UHF references. Uses the analytic Hessian with `3N` static and `9N` dynamic mixed solves | `gxtb_native.roa` | `get_roa()` |
| `lab-frame-spin-spiral` | `E(q_s)` of a commensurate lab-frame spin spiral on the Born–von-Kármán torus (design §9.3 (the commensurate lab-frame spin spiral), the symmetry-projected spinor SCF). The surfaces take the primitive cell, the replication `factors` and `q` as fractions of the primitive reciprocal lattice, build the torus and converge it at Γ; an incommensurate `q` is refused naming the rotating frame it would need. `projected=False` runs the unconstrained SCF and reports whether it left the sector (`spiral_residual`) — on a saddle it does, and the energy is then that of the state it relaxed into | `gxtb_native.spin_spiral` | `get_spin_spiral(q=, factors=)` |
| `dmi` | the Dzyaloshinskii–Moriya energy (the Dzyaloshinskii-Moriya interaction): the ODD-in-`q_s` part `½[E(+q_s) − E(−q_s)]` per cell of the spin–orbit energy of the spiral above. `d_first_order` is `⟨H_SO⟩` on the projected spiral states converged without `H_SO` — exactly linear in `ζ`, the deliverable; `d_self_consistent` is the odd part of the unconstrained spinor SCF with `H_SO`, with `self_consistent_in_sector` saying whether both runs stayed in the spiral sector. `reference_odd_part` (without `H_SO`) is a structural zero, measured. Gated: a carbon chain with pendant hydrogens (no inversion centre) has a first-order DMI exactly linear in `ζ`; a monatomic boron chain has none while its spin–orbit energy is not zero (Moriya's rule). `ζ` as in `spin-orbit` | `gxtb_native.dmi` | `get_dmi(q=, factors=, zeta=...)` |
| `magnetic-anisotropy` | the magnetic anisotropy energy under `H_SO` (magnetic anisotropy): the unconstrained self-consistent spinor SCF from the rotated collinear guess (the deliverable where the reported `moment_deviation` is small; the moment is free to turn) beside the force theorem — the collinear reference rotated to each axis, one spinor diagonalization with `H_SO`, the Aufbau band-energy difference — the NON-self-consistent second order. Anisotropies relative to the first axis; `reference_band_spread` is the SU(2) structural zero, measured. Gated on the NH `³Σ⁻` triplet: the perpendicular axes degenerate, the parallel one not, both anisotropies second order in `ζ` (ratios 3.99 / 3.97 on doubling), and the self-consistent one measured at 3.0 times the force theorem — the relaxation of the spin density under `H_SO` is not a small correction in this model. `ζ` as in `spin-orbit` | `gxtb_native.magnetic_anisotropy` | `get_magnetic_anisotropy(axes=, zeta=...)` |
| `magnon` | the transverse (spin-flip) magnon susceptibility `χ⁺⁻(q = 0)` of a molecular reference (design §9.3 magnon DFPT, the molecular magnon steps): the shell × shell response of `m⁺ = m_x + i m_y` to a transverse shell field (`E = −h·m_x`) from the spin-flip operator `D + K̃` (the transverse `W` plus the spin-flip exchange on the off-diagonal spin density; the charge legs are silent), solved DEFLATED against the Goldstone mode — a uniform rotation costs nothing, so `χ⁺⁻(0)` diverges along it and the divergent component is named, never regularized. Gates, all measured: the Goldstone identity `(D+K̃)U_rot = 0` (3.5e-13 on the water cation, with both legs 3.3e-1), self-adjointness in the signed metric and positivity on the Goldstone complement, Hermiticity asserted, the uniform-field sum rule (the uniform field is the Goldstone vector), rotational invariance on a singlet (`χ⁺⁻ = −χ_spin`), and the finite-transverse-field NON-COLLINEAR SCF oracle with a Zeeman gap (Richardson window). Closed shell (the triplet response) or `--uhf`; a periodic cell is a typed commensurate lab-frame spin spiral refusal (the commensurate-q magnon step, commensurate `q` on the BvK torus) on every surface. `[experimental]`: a mean-field quadratic form | `gxtb_native.magnon` | `get_magnon()` |
| `hypermagnetizability` | analytic pure orbital `X(B,B,B,B) = -d4E/dB4`, all 81 Cartesian entries in Gaussian magnetic atomic units; restricted and collinear unrestricted integer occupations of a molecule or, per primitive cell on the k mesh, a periodic insulator, with response and independent directional reconstruction diagnostics. See [definition, sources and validation](excited-states-and-magnetism.md#hypermagnetizability) | `gxtb_native.hypermagnetizability` | `get_hypermagnetizability()` |
| `magnetizability` | static `chi = -d2E/dB2` (a.u. and cm^3/mol) through the imaginary CPSCF on the pair-midpoint London Hamiltonian with the declared `T^mag` extension — the same Hamiltonian `bfield` converges, so the two are statements about one model. The exchange operator of the antisymmetric sector was selected by a finite-`B` complex-SCF oracle, not assumed. A molecule, or a periodic insulator per primitive cell on the k mesh; closed shell, or a collinear open shell (`--uhf`), where the imaginary CPSCF is solved per spin (the channels decouple in this sector) and the spin-Zeeman block is excluded (a permanent moment linear in `\|B\|`, not a susceptibility) — the result names its `reference`. Open-shell gates: the unrestricted engine at `(P/2, P/2)` reproduces the restricted `chi` to 1e-10, N1 translation invariance on the OH and CH₃ doublets, symmetry asserted, and the finite-`B` complex UHF SCF oracle with Richardson arbitration. **experimental**: the functional form is verified by identities (gauge translation, the symmetry residual, the one-centre Langevin closed form); absolute accuracy is not claimed | `gxtb_native.magnetizability` | `get_magnetizability()` |
| `magnetizability-gradient` | analytic nuclear derivative `dchi/dR` of `magnetizability` in atomic units per bohr, with the same Hamiltonian and references. Three first-order and six second-order field solves; no response to the nuclei. In a crystal an atom moves together with its lattice images and the value is per primitive cell. Checked against Richardson differences of the tensor | `gxtb_native.magnetizability_gradient` | `get_magnetizability_gradient()` |
| `bfield` | Complex molecular SCF in a uniform magnetic field. Returns `E(B)` and `E(B) − E(0)` in hartree. The field uses Gaussian atomic units (1 a.u. = 1715.3 T). `--bfield-full-phase` evaluates the operator-valued London integrals, including generated H0 anisotropy and AES, for both restricted and collinear unrestricted references. `--bfield-no-tmag` switches off the declared magnetic kinetic extension. | `gxtb_native.magnetic_field` | `get_magnetic_field_state()` |
| `bfield-gradient` | Analytic `dE(B)/dR` of a restricted or collinear open-shell state with the pair-midpoint London phase and zero electronic temperature in the complex SCF. The returned diagnostics include the London phase, ACP, magnetic kinetic, exchange and spin-Zeeman terms. The explicit and Pulay spin-Zeeman terms cancel. Gated against Richardson-extrapolated differences of the same energy. | `gxtb_native.magnetic_field_gradient` | `get_magnetic_field_gradient()` |
| `conceptual-dft` | conceptual-DFT descriptors (items 51–70): μ, χ, η, S, ω, IP/EA and the condensed Fukui functions with the dual descriptor and local softness. Three routes, and the result says which was taken — grand-canonical (analytic, needs `--etemp`; its `η = 1/D_F` diverges as the temperature falls on a gapped molecule, and the route is refused below the Fermi-DOS floor rather than dividing by a finite `1e-178`), N±1 finite difference, and the Koopmans approximation to it. On water the last two disagree by 47 % on the electron affinity and `μ` changes sign, because the anion is unbound. `Σ_A f_A = 1` is measured, never imposed | `gxtb_native.conceptual_dft` | `get_conceptual_dft()` |
| `spin-conceptual-dft` | the spin channel of the conceptual-DFT descriptors (items 57 spin, 65 the spin chemical potential, 66 the spin hardness, 67 the charge-spin coupling), from the 2x2 constrained occupation response with two particle-number constraints and two chemical potentials (theory §18). Convention: `M = N_alpha - N_beta`, not `M/2` and not `S_z` — a source using `S_z` reports mu_S twice this and the second derivatives four times, and no sum rule would notice. Three routes as in the charge channel, and `eta_NN` is absent on the finite-difference one because N and M share parity so the integer lattice has no dN step at fixed M. A CLOSED-SHELL reference makes every number here identically zero (`open_shell` says so). Item 67 is built twice from two separate solves and their difference is reported as the Maxwell residual; the four sum rules (1, 0, 0, 1) are measured, never imposed | `gxtb_native.spin_conceptual_dft` | `get_spin_conceptual_dft()` |
| `cubic-fc-along` | `Φ⁽³⁾` contracted on its first index with arbitrary displacement probes — Two analytic supercell Hessians per probe instead of the full tensor's `2·3·N_p`, exact for the entries returned. Pass a phonon eigenvector to get that mode's three-phonon coupling. Reports `integrability_residual = None` when the request could not check the mixed-partial identity, because unchecked and clean are different things | `gxtb_native.cubic_force_constants_along` | `get_cubic_force_constants_along()` |
| `quartic-fc-along` | `Φ⁽⁴⁾` contracted on its first two indices with probe pairs — four Hessians per distinct pair, two plus a shared centre per equal one. Reports `integrability_residual`, which is `None` rather than `0.0` when the request could not check it: the identity needs two entries sharing a first coordinate, and an unchecked residual is not a clean one | `gxtb_native.quartic_force_constants_along` | `get_quartic_force_constants_along()` |
| `gruneisen` | mode Grüneisen + QHA α(T) | `gxtb_native.gruneisen` | `get_gruneisen()` |
| `phonon-thermo` | ZPE, F/U/S/C_v and the phonon DOS | `gxtb_native.phonon_thermodynamics` | `get_phonon_thermodynamics()` |
| `elastic-moduli` | Born stability, V/R/H moduli, sound velocities | `gxtb_native.elastic_moduli` | `get_elastic_moduli()` |
| `crystal-ir` | crystal lattice IR: the mode oscillator strengths, the complex `ε(ω) = ε∞ + (4π/V)Σ_m S^m/(ω_m² − ω² − iγω)` and the normal-incidence reflectivity, with a spectrum file whose header states the axis, the line shape and what the intensity is and is not. **`γ` is an input and is never modelled** (anharmonic decay, isotope and defect scattering, instrumental width); so is `ε∞`. The spectrum must be the transverse one — the module cannot check that, so the caller declares it and the declaration is echoed; `declaration="lo-split"` is a typed refusal. Two gates run on every call and refuse rather than report: the Lyddane–Sachs–Teller identity, with the LO spectrum from the Ewald-split dipole-dipole kernel (an independent assembly), and the acoustic branches carrying zero oscillator strength, asserted on their computed value rather than by skipping them | `gxtb_native.crystal_ir` | `get_crystal_ir()` |
| `electron-phonon` | electron-phonon coupling on a BvK torus: the vertex `g^b_mn(k,q) = 𝔉^b_mn − ½(ε_m(k+q) + ε_n(k)) 𝔰^b_mn` (the symmetric Löwdin Pulay choice, which reduces on the band diagonal exactly — bit for bit — to the crate's own `δε_n = 𝔉_nn − ε_n 𝔰_nn`), the mode vertex `g^ν`, the Eliashberg function `α²F(ω)`, `λ`, `ω_log` and the Allen–Dynes `T_c`. **g-xTB is semiempirical and minimal-valence and its parameters never saw a deformation potential: the `λ` is internally consistent with this crate's bands and phonons, not a predicted material `λ`**, and the sentence is returned as `caveat`. **`T_c` is a fit formula** — Allen–Dynes fitted to numerical solutions of the isotropic Eliashberg equations, not a solution of them; the imaginary-axis solver is a typed `NotImplemented` (the Eliashberg solver). `σ_F` (electronic) and `σ_ph` (phonon) are separate inputs on separate energy scales and `μ*` is an input; none is defaulted, and `λ` is never reported without its `σ_F` sweep. Acoustic and imaginary branches are excluded and named (`1/√(2Mω)` has no limit there), an integer-filled state is refused (no Fermi surface), and any `q` the DFPT route refuses leaves `coupling_lambda`/`omega_log`/`tc_kelvin` as `None` with `blocked` saying why — a Brillouin-zone average with a hole in it is a wrong average, not a smaller one | `gxtb_native.electron_phonon` | `get_electron_phonon()` |
| `electrostriction` | electrostriction `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl`: the strain derivative of the CLAMPED-ION high-frequency dielectric tensor, as a Richardson-arbitrated central difference of the analytic `ε∞`. **A labelled finite difference** — exactly one of the three derivatives of the `(ε, F, F)` tuple is numerical — and `route="analytic"` is a typed refusal naming what is missing: the analytic field slot is molecular-only because under PBC the uniform field is a `d/dk` perturbation, the strain slot requires a cell, and a finite field under PBC is refused at the SCF, so the two slots have mutually exclusive preconditions. Conventions on every result: the affine `A → A(1+ε)ᵀ` with fractional coordinates fixed, `CONV-VOIGT` engineering shears, `ε∞` and never `ε⁰`, and the `(1/4π) ∂ε/∂ε` convention rather than the fixed-volume polarizability one (`polarizability_convention` is the exact conversion, a pure trace term). `minor_symmetry` is exactly zero by construction and is reported rather than asserted; `rotation_probe` is the antisymmetric-deformation measurement that makes it non-vacuous | `gxtb_native.electrostriction` | `get_electrostriction()` |
| `piezo-higher` | higher-order piezoelectricity: `∂e/∂ε` as Richardson-arbitrated differences of the proper piezoelectric tensor. With an electrostriction grid, the proper `∂e/∂F` at fixed Cartesian field includes the electrostriction, volume and polarization transport terms, with their reconstruction error in `convention_residual`. **The naive Maxwell statement `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I` is false** — `e` carries a `1/V` re-evaluated at every corner — and the symmetric object is `s_{α,IJ} = ∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})`; both residuals are reported, and on the LiH chain the correction takes the relative residual from `1.041` to `4.5e-3`. Clamped and relaxed ion are separate keys and are never summed; with `relax_ions` every strained corner is relaxed at fixed cell first, because `∂u/∂v = −Φ⁺Λ` is an equilibrium identity | `gxtb_native.piezo_higher` | `get_piezo_higher()` |
| `quasi-harmonic` | Quasi-harmonic thermal expansion from the minimum of `F(V,T)`. Each temperature reports equilibrium volume, isothermal bulk modulus, volumetric expansion, `C_v`, `C_p`, their difference and the free-energy and entropy fit residuals. Each sampled volume carries child convergence and diagnostics. Only converged, dynamically stable volumes enter the fits. | `gxtb_native.quasi_harmonic` | `get_quasi_harmonic()` |
| `christoffel` | Directional acoustic velocities and polarizations, anisotropic Debye velocity and temperature. The Birch wave operator includes the reference Cauchy stress. An optional engineering strain deforms the cell before recalculating its stress, elastic tangent and density. | `gxtb_native.christoffel_velocities` | `get_christoffel_velocities()` |
| `equation-of-state` | E(V) fitted to Birch–Murnaghan and Vinet | `gxtb_native.equation_of_state` | `get_equation_of_state()` |
| `quartic-fc` | periodic quartic force constants on a BvK supercell with all cell quartets. The text export fixes one home coordinate and spans the supercell in all three other coordinates, including four distinct cells. The Rust report can translate arbitrary coordinates back to the stored layout through `component`. Analytic by default (2n+2 on the supercell, closed-shell cells the periodic frozen-kernel Jet, open-shell cells periodic open-shell response on the per-spin engine; `provenance` is `Analytic` under PBC too since the periodic AES F_R ledger item closed), `route="hessian-differences"` / `--quartic-fc-route hessian-differences` for the cross-gate route | `gxtb_native.quartic_force_constants` | `get_quartic_force_constants()` |
| `static-dielectric` | ε₀ from the Γ spectrum and Born charges | `gxtb_native.static_dielectric` | `get_static_dielectric()` |
| `electronic-structure` | S, H0, P, occupations, Fermi level, EEQ charges, Mulliken populations (exposing existing quantities) | `gxtb_native.electronic_structure` | `get_electronic_structure()` |
| `molecular-multipole` | molecular multipoles to rank 8, three conventions (molecular multipoles) | `gxtb_native.molecular_multipole` | `get_molecular_multipole()` |
| `multipole-gradient` | analytic dM⁽ⁿ⁾/dR (molecular multipoles item 49) | `gxtb_native.multipole_gradient` | `get_multipole_gradient()` |
| `orbital-energy-gradients` | dε_n/dR with degenerate-block handling, and U^R (orbital-energy response) | `gxtb_native.orbital_energy_gradients` | `get_orbital_energy_gradients()` |
| `frontier-gap-gradient` | d(ε_LUMO − ε_HOMO)/dR (orbital-energy response item 69) | `gxtb_native.frontier_gap_gradient` | `get_frontier_gap_gradient()` |
| `bands` | band structure along a k-path; an open shell reports alpha and holds beta under `beta` | `gxtb_native.bands` | `get_bands()` |
| `dos` | density of states; an open shell reports alpha and holds beta under `beta` | `gxtb_native.dos` | `get_dos()` |
| `molden` | Molden wavefunction export | `gxtb_native.write_molden` | `write_molden()` |
| `orbitals-save` | the JSON export of the temperature-aware orbital report — the Fermi levels, the `kt` the occupations were filled at, the frontier indices and the measured report-vs-SCF density deviation, plus the writer's refusal to create a file whose occupation column does not reproduce the SCF density. One writer (`output::orbitals::write_orbital_report_json`) behind all three surfaces, so the files are byte-identical; re-serialising what `orbitals` returns would carry neither the provenance nor the refusal | `gxtb_native.save_orbitals` | `save_orbitals()` |
| `dc` | DC-g-xTB (divide & conquer), molecular (`CLI: --dc`, which prints the DC report instead of the standard one and returns there — so it refuses every property flag by name rather than dropping it) | `gxtb_native.divide_conquer` | `get_divide_conquer()` |
| `periodic-dc` | DC-g-xTB on a cell at Γ (the divide-and-conquer track) — the torus partition (minimum-image distances) on the folded Γ Fock. A separate entry point from `dc`, not a keyword of it: an explicit k-point grid is refused here toward the Born–von-Kármán supercell (the two are the same calculation by the folding identity), and a structure without a cell is refused rather than answered with molecular numbers | `gxtb_native.periodic_dc` | `get_periodic_dc()` |
| `dc-stress` | the stress tensor of a periodic DC run (Eh/bohr³) — the production strain path with the DC solver installed. Exact in the single-subsystem limit, and carrying the same Yang–Lee residual the DC gradient does on a real partition (`warnings` says which). Deliberately not the `stress` ASE property: that name is the production periodic tensor (`CLI: --dc --stress`, the one partner `--dc` supports rather than refuses) | `gxtb_native.dc_stress` | `get_dc_stress()` |
| `hyper-raman` | analytic hyper-Raman derivatives ∂β/∂R (a.u. per bohr) — the mixed 2n+2 engine on one nuclear and three field slots, no finite differences. All 27 field-index orders are assembled in their own slot order, so the Kleinman asymmetry is measured (`field_permutation_asymmetry`), never symmetrized away | `gxtb_native.hyper_raman` | `get_hyper_raman()` |
| `analytic-quartic-fc` | Molecular analytic quartic force constants Φ_abcd (2n+2), on Cartesian coordinates or on caller displacement patterns (`patterns=`, e.g. mass-weighted normal modes). Not `quartic-fc`, which is the periodic finite-difference-of-Hessian tensor | `gxtb_native.analytic_quartic_force_constants` | `get_analytic_quartic_force_constants()` |
| `analytic-cubic-fc` | Molecular analytic cubic force constants Φ_abc (2n+1), closed and open shell (the open-shell frozen-kernel engine branch routes automatically). Read `translation_residual` and `permutation_asymmetry` first — both are identities of the exact tensor, so they measure the assembly. Not `cubic-fc`, which is the periodic tensor | `gxtb_native.analytic_cubic_force_constants` | `get_analytic_cubic_force_constants()` |
| `analytic-cubic-fc-along` | Molecular analytic cubic force constants on caller displacement patterns (directional 3rd order, same 2n+1 engine, no full tensor) | `gxtb_native.analytic_cubic_force_constants_along` | `get_analytic_cubic_force_constants_along()` |
| `analytic-cubic-fc-block` | Molecular analytic cubic force constants on a coordinate block (unit patterns, same engine) | `gxtb_native.analytic_cubic_force_constants_block` | `get_analytic_cubic_force_constants_block()` |
| `analytic-quartic-fc-block` | Molecular analytic quartic force constants on a coordinate block: every `a<=b<=c<=d` quadruple within the named coordinates, same 2n+2 engine, closed and open shell | `gxtb_native.analytic_quartic_force_constants_block` | `get_analytic_quartic_force_constants_block()` |
| `analytic-quartic-fc-tensor` | Molecular analytic quartic force constants as the full Cartesian tensor Φ_abcd `(3N, 3N, 3N, 3N)`: every unordered quadruple of the `3N` coordinates assembled once by the same 2n+2 engine and written into all its orderings (CLI `--quartic-tensor`), closed and open shell; a cell is refused (the periodic tensor is `quartic-fc`). Read `permutation_asymmetry` (0 samples = not measured) and `translation_residual` first — both are identities of the exact tensor. Expensive: `C(3N+3, 4)` quadruples | `gxtb_native.analytic_quartic_force_constants_tensor` | `get_analytic_quartic_force_constants_tensor()` |
| `anharmonic-intensities` | IR (and optionally Raman) intensities beyond the double-harmonic approximation: mechanical anharmonicity (first-order wavefunction in `Φ_ijk`) and electrical anharmonicity (`∂²μ/∂q∂q` from the analytic `(R,R,F)` engine, `∂²α/∂q∂q` from `(R,R,F,F)`). Fundamentals, overtones and combination bands, each beside its double-harmonic value and each labelled with what it contains | `gxtb_native.anharmonic_intensities` | `get_anharmonic_intensities()` |
| `excited-optimization` | EXCITED-STATE geometry optimization on the analytic excited-state gradient, of a molecule or of the atoms of a fixed cell, with the root selected by normalized AO transition-density overlap. Crossings and character changes are reported | `gxtb_native.optimize_excited_state` | `get_optimized_excited_state()` |
| `franck-condon` | Duschinsky rotation + displacement between two optimized geometries (Eckart-aligned, orthogonality measured) and the multidimensional Franck–Condon factors by the Doktorov recursion, with the truncation and the achieved sum rule stated. Python carries the ground Hessian status, the excited Hessian flag and their combined convergence. A fixed electric field retains transverse librations and restricts the alignment to rotations around the field axis | `gxtb_native.franck_condon` | `get_franck_condon()` |
| `vibronic-absorption` | Thermal populations, Condon or linear Herzberg–Teller transition moments, per-line oscillator strengths and absorption cross sections | `gxtb_native.vibronic_absorption` | `get_vibronic_absorption()` |
| `exafs` | EXAFS `χ(k)` from a single-scattering path expansion (molecular and periodic — the periodic path list is the lattice image sum) and its Hanning-windowed transform to `R`. `S₀²` and the mean free path are inputs this model does not compute; the scattering amplitude and phase table is an input that must carry a `# provenance:` line, echoed on every surface. `σ²` comes from the crate's own analytic Hessian (mean-square relative displacement over the Eckart-projected modes of a molecule, or over the phonons of a crystal on `qgrid`) unless supplied, and is never defaulted to zero. No `E₀`, no energy axis. Hessian-derived Debye–Waller factors carry the Hessian convergence, residual and provenance | `gxtb_native.exafs` | `get_exafs()` |
| `xanes-refusal` | XANES, which always refuses and is registered here so that the reason is reachable from all three surfaces. g-xTB is VALENCE-ONLY: it carries no core shells, so the initial state of a core-level transition does not exist in the model. A model limitation, not unimplemented work — no flag, function or getter produces a curve under this name | `gxtb_native.xanes` | `get_xanes()` |
| `efield` | uniform external electric field. The ASE anharmonic-intensity, excited-state optimization and Franck–Condon methods pass the field through to their electronic and nuclear response calculations | `efield=` keyword | `GxTB(efield=…)` |
| `solvent` | ALPB implicit solvation | `solvent=` keyword | `GxTB(solvent=…)` |
| `cpcmx` | CPCM-X implicit solvation, complete: conductor-limit CPCM on a Lange-Herbert SWIG Gaussian cavity + the COSMO-RS restoring free energy + the SMD/CDS term + ring, standard-state, thermostatic and shift corrections, with energy, analytic gradient and analytic Hessian, closed and open shell, in two modes (`cpcmx_mode=`): `scf` (default) puts the restoring term in the SCF — a variational variant, not the reference method — and `post-scf` is the reference method with the electronic charge response carried through the derivatives; `electrostatic` keeps the CPCM core alone. **Provisional parameters**: no constant was fitted to g-xTB (CPCM-X's `gtb`/`xtb` sets, transferred as shipped); the banner says so on every run | `cpcmx=`, `cpcmx_mode=` keywords | `GxTB(cpcmx=…, cpcmx_mode=…)` |
| `nn_model` | NN correction model: molecules and cells (energy, forces, stress, relaxation; `docs/nn-xtb.md` §11.3) | `nn_model=` keyword of `single_point`, `periodic_single_point`, `optimize_periodic` | `GxTB(nn_model=…)` |
| `nn-periodic` | NN-xTB forces, stress and relaxation of cells, the shifts following the atoms and the cell (`docs/nn-xtb.md` §11.3). Closed shell; an open-shell cell has energy and stress | `gxtb_native.periodic_calculate(nn_model=)`, `optimize_periodic(nn_model=)` | `GxTB(nn_model=…)` with energy, forces, stress; `optimize_periodic()` |
| `nn-hessian` | the analytic NN-xTB Hessian, full `3N × 3N` with the network chain (the path form of the paper's Eq. 25: frozen part on atom-pair Jets carrying the network's second-order parameter increments, `3N` CPHF solves on the path Fock; `docs/nn-xtb.md` §11.2). Molecular, closed shell; a cell, an open shell, a smeared reference, a field, solvation and a numerical method are refused by name. Cost `O(nat²)` frozen pair evaluations (caffeine 440–777 s at 4 threads) | `gxtb_native.hessian_report(nn_model=)` | `GxTB(nn_model=…).get_hessian()` |
| `nn-spectra` | IR and Raman spectra on the NN-xTB energy: modes of the NN-xTB Hessian, property derivatives with the shifts following the atoms (`docs/nn-xtb.md` §11.2). Molecular, closed shell | `gxtb_native.vibrational_spectra(nn_model=)` | `GxTB(nn_model=…).get_vibrational_spectra()` |
| `unrestricted` | forced UHF on a multiplicity-1 closed shell (broken-symmetry `M_s = 0`, `Na = Nb = N/2`); restricted stays the default and bit-identical. Single-point only: the derived-property entry points build their own restricted reference and refuse this keyword rather than answer from one, and a periodic cell is refused (the library does not accept forced UHF with a k-point grid) | `unrestricted=` keyword of `single_point` | `GxTB(unrestricted=…)` |
| `response_max_iterations` | CPSCF/CPHF conjugate-gradient iteration cap (default 500) | `response_max_iterations=` keyword | `GxTB(response_max_iterations=…)` |
| `response_tolerance` | CG stop, relative residual ‖r‖/‖b‖ (default 1e-10) | `response_tolerance=` keyword | `GxTB(response_tolerance=…)` |
| `response_accept_residual` | largest relative residual a caller will use rather than refuse (default 1e-6); tighter than `response_tolerance` is rejected | `response_accept_residual=` keyword | `GxTB(response_accept_residual=…)` |
| `response_divergence_factor` | non-SPD / divergence guard (default 1e6): CG on a non-SPD operator diverges rather than stalls | `response_divergence_factor=` keyword | `GxTB(response_divergence_factor=…)` |
| `response_min_denominator` | degeneracy screen on \|ε_m − ε_n\| in E_h (default 1e-3): metals and accidental crossings are refused, not solved badly | `response_min_denominator=` keyword | `GxTB(response_min_denominator=…)` |
| `response_preconditioner_floor` | Jacobi floor in `z = r / max(\|Δε\|, floor)` in E_h (default 1e-10), and the propagator's degenerate-pair cutoff | `response_preconditioner_floor=` keyword | `GxTB(response_preconditioner_floor=…)` |
| `feature-registry` | this table, as data | `gxtb_rs.feature_registry()` | `GxTB.feature_registry()` |
| `cli` | the `gxtb-rs` console script | `gxtb_rs.cli_main(argv)` | — (an argv/exit-code entry point has no `Atoms` property) |
| `occupation-response` | Equilibrium band occupations and particle counts for supplied eigenvalue, temperature and reservoir perturbations. [Request schema](response-diagnostics.md#occupation-response) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `generalized-spectral-propagator` | Uniform equilibrium or frequency-dependent bare density response on a supplied spectrum. [Request schema](response-diagnostics.md#bare-spectral-and-screened-density) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `generalized-spectral-finite-q` | One `(k+q,k)` block of the bare density response on supplied band windows. [Request schema](response-diagnostics.md#bare-spectral-and-screened-density) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `generalized-screened-response` | Screened density and convergence with a supplied spectrum and complex kernel. [Request schema](response-diagnostics.md#bare-spectral-and-screened-density) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `pbc-magnetism-verification` | Orbital magnetization and Chern number of the synthetic Haldane model. [Request schema](response-diagnostics.md#synthetic-orbital-magnetization) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `converse-nmr-shielding` | Periodic projected valence orbital shielding in ppm for an insulating bulk reference. The report includes the primitive-cell volume, momentum mesh and response residual. [Converse request schema and conventions](response-diagnostics.md#periodic-converse-nmr) | `gxtb_native.converse_nmr_shieldings` | `get_converse_nmr_shieldings()` |
| `commensurate-magnetic-gamma-scf` | Paired or collinear open-shell orbital magnetic SCF of a bulk crystal at a commensurate flux through a lattice plane or through the three cell faces, on a mesh of magnetic momenta, with optional ACP, multipole and finite-temperature terms. The report provides complex density and overlap, reduced flux, convergence and electronic energy per magnetic and primitive cell. [Request and model](response-diagnostics.md) | `gxtb_native.periodic_magnetic_gamma_scf` | `get_periodic_magnetic_gamma_scf()` |
| `projected-direct-nmr-shielding` | Direct adjoint periodic valence orbital shielding in ppm for an insulating bulk reference. Reports the SCF grid, primitive volume, and adjoint residual. [Request and model](response-diagnostics.md#projected-direct-nmr) | `gxtb_native.projected_direct_nmr_shieldings` | `get_projected_direct_nmr_shieldings()` |
| `taylor-response` | Graded Taylor coefficients and derivatives of the g-xTB energy along selected fields or one nuclear pattern. [Request schema](response-diagnostics.md#taylor-coefficients-of-the-g-xtb-energy) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `third-derivative-2n1` | All 27 restricted molecular energy derivatives with respect to three uniform fields in the symmetric 2n+1 assembly. [Request schema](response-diagnostics.md#third-field-derivative-and-streamed-gradients) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `streamed-gradient` | Explicit adjoint streaming for the analytic g-xTB gradient of eligible molecules and Γ cells, with the actual assembly legs and derivative families. [Request schema](response-diagnostics.md#third-field-derivative-and-streamed-gradients) | `gxtb_native.response_diagnostic` | `get_response_diagnostic()` |
| `gks` | Molecular generalized Kohn–Sham spinor SCF with spin and charge densities and convergence diagnostics. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks` | `get_gks()` |
| `gks-gradient` | Molecular nuclear gradient from the stationary spinor energy or free energy under the supported reference conditions. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(order=1)` | `get_gks(order=1)` |
| `gks-hessian` | Molecular analytic spinor nuclear Hessian with the derivative-model and convergence diagnostics. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(order=2)` | `get_gks(order=2)` |
| `gks-spin-weights` | Weights of the determinant or fixed-particle-number Fermi sector in total-spin multiplets. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(spin_weights=True)` | `get_gks(spin_weights=True)` |
| `gks-soc` | Molecular spinor SCF with explicit on-site spin–orbit coupling and its declared model provenance. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(soc_zeta=…, soc_provenance=…)` | `get_gks(soc_zeta=…, soc_provenance=…)` |
| `periodic-gks` | Periodic spinor SCF with electronic `k` sampling, primitive-cell energy and complex Bloch bands. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(cell=…, kpoints=…)` | `get_gks()` |
| `gks-stress` | The analytic stress of a periodic spinor reference, with or without spin–orbit coupling and thermal occupations (CLI `--gks-stress`). [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks(cell=..., stress=True)` | `get_gks(stress=True)` on periodic `Atoms` |
| `periodic-gks-orbital-magnetization` | Projected orbital moment per primitive volume for a gapped spinor crystal at zero electronic temperature. [Spinor model](molecular-spinor-gxtb.md) | `gxtb_native.gks_orbital_magnetization` | `get_gks_orbital_magnetization()` |
| `floquet-spectrum` | Frozen electronic Floquet quasienergies and harmonic dipoles for a monochromatic drive, for a restricted singlet or per spin channel of an unrestricted reference. [Floquet model](floquet-validation.md) | `gxtb_native.floquet_spectrum` | `get_floquet_spectrum()` |
| `floquet-multitone` | Frozen Floquet response to commensurate drive tones and an optional static bias. [Floquet model](floquet-validation.md) | `gxtb_native.floquet_multitone` | `get_floquet_multitone()` |
| `floquet-dynamics` | Time propagation of the frozen electronic reference in the specified drive, with the selected population and bath model. [Floquet model](floquet-validation.md) | `gxtb_native.floquet_dynamics` | `get_floquet_dynamics()` |
| `floquet-geometry` | Quasienergy derivatives of a tracked Floquet branch for supported geometries and derivative directions. [Floquet conditions](floquet-validation.md) | `gxtb_native.floquet_geometry` | `get_floquet_geometry()` |
| `floquet-scc` | Time-periodic self-consistent charge response in the supported Floquet geometries, with residuals. [Floquet conditions](floquet-validation.md) | `gxtb_native.floquet_scc` | `get_floquet_scc()` |
| `ionic-virtual-orbitals` | Pure Rust frozen-ion virtual orbital spectrum in a projected diffuse Gaussian basis. [Model and supported elements](extended-excitations.md) | `gxtb_native.ionic_virtual_orbitals` | `get_ionic_virtual_orbitals()` |
| `ionic-attachment-excitations` | One-electron attachment transitions and strengths in the frozen ionic potential. [Excitation conditions](extended-excitations.md) | `gxtb_native.ionic_attachment_excitations` | `get_ionic_attachment_excitations()` |
| `ionic-parent-excitations` | Excitation gaps and optical strengths referenced to the g-xTB parent by the frozen ion-core model. [Excitation conditions](extended-excitations.md) | `gxtb_native.ionic_parent_excitations` | `get_ionic_parent_excitations()` |
| `ionic-energy-gradient` | Analytic gradients for the parent, ion and selected frozen-ion excited state and gap, under the model’s occupation conditions. [Derivative model](extended-excitations.md) | `gxtb_native.ionic_energy_gradient` | `get_ionic_energy_gradient()` |
| `ionic-energy-hessian` | Analytic Hessians for the parent, ion and isolated frozen-ion excitation under the supported basis and reference conditions. [Derivative model](extended-excitations.md) | `gxtb_native.ionic_energy_hessian` | `get_ionic_energy_hessian()` |
| `ionic-spin-orbit-excitations` | Atomic frozen-ion spinor multiplets and transition strengths for the supported ECP atoms and ions. [Atomic models](extended-excitations.md) | `gxtb_native.ionic_spin_orbit_excitations` | `get_ionic_spin_orbit_excitations()` |
| `ionic-two-component-excitations` | Two-component attachment levels and absorption lines of a molecule with Fr, Ra or Lr spin-orbit cores (CLI `--ionic-two-component-excitations N`). [Molecular two-component levels](ionic-effective-cores.md#molecular-two-component-attachment-levels) | `gxtb_native.ionic_two_component_excitations` | `get_ionic_two_component_excitations()` |
| `ionic-mcd-curie` | Faraday C terms and low-field thermal slopes of a thermally isolated atomic spinor multiplet. [Atomic models](extended-excitations.md) | `gxtb_native.ionic_mcd_curie` | `get_ionic_mcd_curie()` |
| `extended-excitations` | Self-consistent diffuse-basis TDA/RPA excitation energies and oscillator strengths from the embedded electronic functional. [Model and scope](extended-excitations.md) | `gxtb_native.extended_excitations` | `get_extended_excitations()` |
| `extended-energy-gradient` | Analytic nuclear gradient of the augmented ground state or isolated selected TDA/RPA excitation. [Derivative model](extended-excitations.md) | `gxtb_native.extended_energy_gradient` | `get_extended_energy_gradient()` |
| `extended-energy-hessian` | Analytic nuclear Hessian of the augmented ground state or isolated selected TDA/RPA excitation in the supported derivative model. [Derivative model](extended-excitations.md) | `gxtb_native.extended_energy_hessian` | `get_extended_energy_hessian()` |
| `nexafs` | Experimental K-edge absorption for C, N and O in molecules and eligible periodic supercells, with poles and polarization-resolved strengths. [Model, units and finite-size validation](nexafs.md) | `gxtb_native.nexafs` | `get_nexafs()` |

For spinor dynamic polarizability, each frequency row carries `reference_converged`, `response_converged` and `overall_converged`. The row's `converged` is the conjunction of its common reference SCF and its response solve. The relative response residual remains associated with that frequency. [Paige and Saunders on MINRES](https://doi.org/10.1137/0712047).

### Per-API input/output types

Types below are the `gxtb_native` (atomic units: Bohr, Hartree) signatures as
checked by `features::tests::pyi_signatures_match_the_pyo3_signatures` against
`python/gxtb_rs/gxtb_rs.pyi`. `numbers: (N,) int64`, `positions: (N, 3)
float64` (Bohr), `cell: (3, 3) float64` (Bohr, lattice row vectors).
Every entry point takes the **standard SCF kwargs** (`charge: int`,
`uhf: int`, `params: str | None`, `scf_max_cycles`, `scf_energy_tol`,
`scf_density_tol`, `scf_residual_tol`, `mixer: str | None` (`hybrid`,
`legacy`, `cdiis`, `adiis`, or the direct minimizers of theory §29: `gdm`,
`soscf`, `adiis-cdiis-soscf`, `adiis-gdm`), `etemp: float |
None`) and returns `converged: bool | None`, `max_residual: float | None`,
`warnings: list[str]` (design §2.2 verdict) unless noted; only the distinctive
inputs and outputs are listed per function. ASE getters (`docs/interfaces.md`) take
the same keywords (Angstrom/eV) and return the same keys converted.

#### Energy, gradient, optimization

- `single_point(numbers, positions, gradient: bool, efield: (3,) | None, orbitals: bool, unrestricted: bool, solvent, solvent_params, cpcmx, cpcmx_mode, nn_model)` → `energy, free_energy, electronic_entropy: float`; `gradient: (N, 3) | None`; `charges: (N,)`; `dipole: (3,) | None`; `energy_breakdown: dict[str, float]`; `orbitals: dict | None`

  **`dipole` is `None` under a cell** (`CalculationResult::dipole` is an
  `Option`, and `src/python.rs` hands back `None` rather than an array). The
  molecular dipole is the position-operator expectation `Σ q·r`, which is
  gauge-dependent on the Born–von-Kármán torus — it depends on where the atoms
  sit in the cell rather than on the state — so a number here would be
  meaningless rather than merely approximate. The periodic observables are the
  Berry-phase polarization (`berry_polarization`) and its coordinate
  derivative, the Born effective charges. Documented as an unconditional
  `(3)` until, which made `np.asarray(result["dipole"])` on a
  periodic result yield a 0-d object array instead of a shape-(3,) one.
- `periodic_calculate(numbers, positions, cell, gradient: bool, stress: bool, kpoints, strain_step, pbc, ...)` → `energy, free_energy, energy_per_cell, free_energy_per_cell, cells: float`; `gradient: (N, 3)`; `stress: (3, 3)`; `charges: (N,)`; `pbc, cell`; `vacuum_potential_step: float` (slab)
- `optimize_periodic(numbers, positions, cell, relax_cell: bool, max_force, max_stress, max_iterations, initial_step, cell_factor, ...)` → `energy: float`; `converged: bool`; `iterations: int`; `positions, cell, gradient, stress: (N, 3)/(3, 3)`; `history`

#### Hessian and vibrations

- `hessian(numbers, positions, step_bohr, efield, method: 'analytic'|'numerical', solvent/cpcmx...)` → `(3N, 3N) float64` (Hartree/Bohr²)
- `frequencies(...)` (same kwargs) → `(3N,) float64` (cm⁻¹, negatives are imaginary)
- `hessian_report(...)` (+ `response_*` solver kwargs) → `HessianReport`: `hessian: (3N, 3N)`, `antisymmetry, max_cg_residual: float`, `converged`, `provenance: str`
- `frequencies_report(...)` → `FrequenciesReport`: `frequencies_cm: (3N,)`, same verdict keys
- `vibrational_spectra(..., ir: bool, raman: bool, step_bohr, field_step, method, ...)` → `frequencies_cm: (3N,)`; `rigid_body: (3N,) bool`; `ir_intensities: (3N,)` (km/mol); `raman_activities, raman_depolarization: (3N,)`; `apt: (3N, 3)`; `dalpha_dr: (3N, 3, 3)`; `modes, hessian`

#### Excited states

- `excitations(numbers, positions, n_states: int, method: 'tda'|'rpa', triplets: bool, tolerance, gradient_state: int | None, hessian_state: int | None, efield, cell, solvent, solvent_params)` → `energies, energies_ev, oscillator_strengths, oscillator_strengths_velocity: (n,)`; `transition_dipoles: (n, 3)`; `dominant: list`; `method, spin: str`; `unrestricted: bool`; `n_occupied, n_virtual, ...: int`; `excited_gradient: None | {state: int, excitation_gradient: (N, 3), total_gradient: (N, 3), z_residual: float}`; `excited_hessian: None | {state: int, omega_hessian: (3N, 3N), total_hessian: (3N, 3N), permutation_asymmetry: float, frequencies_cm: (3N,), projected_cm: (3N-6,), converged: bool, max_residual: float}`. `gradient_state`/`hessian_state` are 1-based and molecular-only (triplet / higher-root / open-shell Hessian are typed stage-named refusals; periodic is `the excited-state Hessian: periodic cells`)
- `td_ecd(..., n_states, method, triplets, tolerance, origin: (3,))` → `omega, omega_ev, wavelength_nm, rotatory_length(_cgs), rotatory_velocity(_cgs), oscillator_strength(_velocity): (n,)`; `electric_dipole, magnetic_dipole, velocity_dipole: (n, 3)`; `gauge_ratio: list`; `sum_rotatory_length, manifold_complete`
- `cotton_mouton(..., tmag, temperature=None)` → `eta: (3, 3, 3, 3)` nested lists; `anisotropy, pairing_asymmetry, index_symmetry_magnetic, index_symmetry_field, charge_chain_nonlinearity: float`; `converged: bool`; `warnings`; `constant: dict | None` — with `temperature=T` (kelvin) the molar Cotton–Mouton constant `_mC = (2πN_A/27)[Δη + (2/(15kT))Δ(αχ)]` (Buckingham–Pople; `Δ(αχ) = ½Σ(3α_abχ_ab − α_aaχ_bb)`) as `temperature, kt, delta_eta, delta_alpha_chi, langevin, bracket` (a.u.), `molar_constant_cgs` (cm³ G⁻² mol⁻¹), `eta_au_to_cm3_per_gauss2`, `polarizability, magnetizability: (3, 3)` of the same state. Raises `NotImplementedError` naming open-shell Cotton-Mouton on a collinear open shell
- `mcd(..., n_states)` → `states` with `omega`, `degeneracy`, `faraday_a`, `faraday_b`, `faraday_c` per band, plus `converged`, `max_residual`, and `warnings`
- `td_ecd_giao` requires integer occupations and a field-free molecular gas-phase reference. The `phase_model` values are `"pair-midpoint"` and `"full-operator"`.

#### Static response

- `polarizability(..., efield, response_*...)` → `tensor: (3, 3)`; `isotropic: float` (a.u./Bohr³)
- `dynamic_polarizability(..., omegas: list[float] (Hartree), near_resonance_window, ...)` → `list[{omega, tensor, ...}]`, one entry per frequency
- The Cartesian molecular `vector_z` uses `sum_a(beta_zaa + beta_aza + beta_aaz)/3` for both static and dynamic beta, including the imaginary part. It reduces to `sum_a beta_zaa` at zero frequency. Calculate the orientational weighting separately for EFISH observables. [Levine and Bethea (1975)](https://doi.org/10.1063/1.431660)
- `hyperpolarizability(..., field_step, process: "static"|"shg"|"eope"|"or"|"sfg"|"dfg", omega: float | None (Hartree, a MAGNITUDE), omega_2: float | None (sfg / dfg only), damping: float | None, efield, nn_model, ...)` → `tensor: (3,3,3)`; `process, label: str` (the standard `β(−ω_σ; ω₁,ω₂)` notation with the numbers in it); `input_frequencies, leg_frequencies: list[float]`; `omega_sigma, max_abs, vector_z, kleinman_dispersion, max_cg_residual: float`; `permutation_asymmetry: float` (static arguments only); `intrinsic_asymmetry, overall_permutation_residual: float` and `intrinsic_comparisons, overall_comparisons: int` (a finite-frequency process only); `lowest_excitation, resonance_margin: float | None`; `field_step: float`; `solve_count: int`; `route, provenance: str`
- `second_hyperpolarizability(..., process: "static"|"thg"|"kerr"|"dc-kerr", omega: float | None (Hartree, a MAGNITUDE), damping: float | None, efield, ...)` → `tensor: (3,3,3,3)`; `process, label: str` (the standard `γ(−ω_σ; ω₁,ω₂,ω₃)` notation with the numbers in it); `input_frequencies, leg_frequencies, pair_frequencies: list[float]`; `omega_sigma, max_abs, isotropic_average, intrinsic_asymmetry, overall_permutation_residual, kleinman_dispersion: float`; `lowest_excitation, resonance_margin: float | None`; `solve_count: int`; `provenance: str`
- `hyper_raman(..., coordinates: list[int], response_*, allow_unconverged, ...)` → `dbeta_dr`; `max_abs, field_permutation_asymmetry: float`; `leg_solves, pair_solves: int`; `provenance: str`

#### Anharmonic and high-order derivatives

- `anharmonic(..., mode_step, richardson: bool, minimum_frequency_cm, include_quartic: bool | None, efield, solvent/cpcmx...)` → `frequencies_cm, harmonic_cm, fundamental_cm: (M,)`; `cubic: (M,M,M)`; `quartic: (M,)` (semi-diagonal); `modes`; `max_abs_cubic, permutation_asymmetry, zero_point_cm: float`; `x_matrix`; `resonances`; `messages`
- `analytic_cubic_force_constants(..., permutation_samples: int, response_*, allow_unconverged: bool, solvent/cpcmx...)` → `cartesian: (3N,3N,3N)`; `max_abs, permutation_asymmetry, translation_residual: float`; `evaluations, solve_count: int`; `open_shell: bool`; `provenance: str`
- `analytic_cubic_force_constants_along(..., patterns: (P,N,3), triples: (T,3), ...)` → `triples`; `values: (T,)` (Eh/Bohr³); `max_abs, permutation_asymmetry: float`; `evaluations, solve_count`
- `analytic_cubic_force_constants_block(..., coordinates: list[int], ...)` → same keys as `_along`
- `analytic_quartic_force_constants(..., quadruples: (Q,4), patterns: (P,N,3) | None, ...)` → `quadruples`; `values: (Q,)` (Eh/Bohr⁴); `along_patterns`; `max_abs: float`; `leg_solves, pair_solves: int`; `provenance: str`

#### Periodic response

- `elastic_constants(..., cell, relax_ions: bool, strain_step, finite_difference: bool, ...)` → `voigt, voigt_gpa, clamped, frozen, response: (6, 6)`; `bulk_modulus(_gpa), symmetry_deviation, cauchy_violation, zener_ratio, interchange_asymmetry: float`; `route, route_reason: str | None`; `internal_strain: (3N, 6)`; `base_stress`
- `third_order_elastic_constants / fourth_order_elastic_constants(..., cell, strain_step, ...)` → `voigt`; `permutation_asymmetry, rotational_residual: float`; `table`; `stress_evaluations, strain_step`
- `phonons(..., cell, replication, ...)` → `q_points`; `frequencies_cm`; `translation_invariance, asr_removed: float/bool`; `table`; `eigenvectors, vectors_table`
- `phonon_band(..., cell, path, replication, points_per_segment: int, nac, epsilon, ...)` → `grid, distances: (...,)`; `frequencies_cm`; `eigenvectors`; `born_charges`; `nonanalytic_added: bool`; `imaginary_residue, charge_conservation_residual: float`
- `born_charges(..., cell, replication, source: 'model'|'dfpt', response_*...)` → `source: str`; `born`; `static_charges: (N,)`; `charge_conservation_residual, sum_rule_residual, grid_residue: float`; `provenance: str`
- `dielectric_tensor(..., cell, replication, response_*...)` → `epsilon_infinity: (3, 3)`; `polarizability`; `volume: float`; `asymmetry, minimum_eigenvalue, operator_hermiticity: float`; `boundary: str`; `provenance: str`
- `periodic_hyperpolarizability(..., cell, replication, response_*...)` → `tensor: (3, 3, 3)` (`[a][b][c]`); `covariant: (3, 3, 3)`; `polarizability: (3, 3)`; `volume, max_abs, covariant_max_abs, kleinman_asymmetry, interchange_residue, covariant_imaginary, real_space_imaginary, operator_hermiticity, interpolant_defect: float`; `boundary, provenance: str`
- `dielectric_at_q(..., cell, q, replication, response_*...)` → `epsilon, epsilon_inverse, test_charge_epsilon_inverse, polarizability_total, model_induced_potential, kernel_head, chi: (re, im)`; `induced_charges, induced_shell_charges, induced_shell_potentials: list of (re, im)`; `q_fractional, q_cartesian: (3,)`; `q_norm, volume, coulomb_head, imaginary_fraction: float`; `provenance: str`
- `berry_polarization(..., cell, replication, ...)` → `total, electronic, ionic, atomic_dipole, quantum, phase, sampled, determined`; `worst_link_deficit, volume: float`; `provenance: str`
- `wannier_flow(..., cell, replication, loop_axis, flow_axis, offset, loop_divisions, flow_points, spin, ...)` → `replication, loop_axis, flow_axis, offset, loop_divisions, flow_divisions, bands`; `centres: list[list[float]]` (one row per flow point, ascending within each); `total_phase: list[float]`; `chern_winding: int`; `total_phase_winding: float` (the raw forward winding); `plaquette_chern: int | None` (the same integer through a different algorithm); `worst_phase_step, worst_unitarity_defect, worst_sum_defect` (all measured); `open_shell: bool`; `channel: str`
- `berry_curvature_dipole(..., cell, temperature, replication, mesh, doping, mu, shifted, ...)` → `replication, mesh, shifted, volume`; `open_shell: bool`; `electrons_per_cell, doping_per_cell, temperature, kt, chemical_potential, carriers_per_cell, carrier_residual`; `dipole: (3, 3)` (1/bohr; row = velocity index, column = curvature index); `antisymmetric_vector: (3,)` (the polar vector dual to the antisymmetric part); `symmetric_traceless: (3, 3)`; `trace: float`; `active_states: int` (zero means nothing is on the Fermi surface); `worst_link_deficit, worst_plaquette_phase_over_pi, worst_velocity_imaginary`. `temperature` is required
- `boltzmann_transport(..., cell, temperatures, replication, mesh, doping, mu, ...)` → `replication, mesh, volume`; `open_shell: bool`; `electrons_per_cell, doping_per_cell`; `rows: list[dict]` (`temperature, kt, chemical_potential, carriers_per_cell, carrier_residual, sigma_over_tau, kappa_over_tau, seebeck_microvolt_per_kelvin, lorenz, lorenz_average | None, sigma_principal, conducting_directions, onsager_defect, range_defect, dos_at_mu, degenerate_fraction, warnings`). `temperatures` is required

For both transport reports, the carrier solver keeps the requested signed
doping separate from the neutral filling. It balances the Fermi electron
and hole tails in logarithmic form. `carriers_per_cell` is the rounded
total population and `carrier_residual` is the absolute carrier-balance
error in electrons per cell. Tiny dopings can shift `chemical_potential`
even when the rounded population equals the neutral count. The transport
moment convention follows [Madsen and Singh (2006)](https://arxiv.org/abs/cond-mat/0602203).

- `effective_mass(..., cell, replication, k, tolerance, spin, ...)` → `k_fractional, k_cartesian, replication, occupied_bands, degeneracy_tolerance`; `open_shell: bool`; `channel: str`; `worst_gradient_imaginary, worst_hermiticity_defect` (both measured); `multiplets: list[dict]` (`bands, degeneracy, energy, energy_spread, occupied, velocity, linear_splitting, curvature | None, principal_curvature | None, principal_axes | None, axial_curvature, axial_mass, commutator_defect, warnings`)
- `quantum_hall(..., cell, field | flux, replication, plane, max_q, mesh, spin, ...)` → `flux: dict`; `plateaus: list[dict]` (`filling, indirect_gap, chern | None, sigma_xy_si, deviation, worst_plaquette_phase_over_pi, worst_link_deficit, refusal`); `full_manifold_chern: int`; `bands: int`; `mesh, plane, replication`; `open_shell: bool`; `channel: str` (`spin='alpha'|'beta'` selects it on an open shell); `zeeman_shift: list[float] | None`
- `cubic_force_constants / quartic_force_constants(..., cell, replication, step, route, threshold, ...)` → `constants/magnitude`; `route, provenance`; `step: float`; `permutation_residual, acoustic_residual: float`; `hessian_evaluations`
- `cubic_force_constants_along(..., cell, probes, ...)` / `quartic_force_constants_along(..., cell, pairs, ...)` → `blocks`; `integrability_residual: float | None`; `integrability_checked: bool`; `acoustic_residual: float`; `hessian_evaluations: int`
- `gruneisen(..., cell, replication, bulk_modulus_gpa, ...)` → `q_points`; `volume: float`; `thermal_expansion`
- `phonon_thermodynamics(..., cell, replication, temperatures: list[float], imaginary, dos, dos_bins, dos_smearing_cm, ...)` → `temperatures`; `zero_point_energy, free_energy, internal_energy, entropy, heat_capacity`; `modes_total, modes_used: int`; `acoustic_excluded, imaginary_excluded: bool`; `frequencies_cm, dos`
- `elastic_moduli(..., cell, relax_ions, strain_step, finite_difference,...)` → `stable: bool`; `stability_eigenvalues`; `symmetry_deviation: float`; `voigt`; `route: str`; `moduli: dict`; `zener_anisotropy, universal_anisotropy, pugh_ratio: float`; `acoustic`. **`route` is part of the answer.** The default is the analytic `2n+1` second derivative `C_IJ = (1/V) ∂²E/∂ε_I∂ε_J`, the same route `elastic_constants` and `christoffel_velocities` take; `finite_difference=True` (and a blocked analytic route, with the blocker named) takes the cross gate `B_IJ = ∂σ_I/∂ε_J` instead. Away from a stress-free reference they are different objects, `B_IJ = C_IJ + [σ·ε^J]_I − σ_I·tr ε^J`: measured on Γ-only NaCl at `a = 5.6 Å` (base stress `−25.5 GPa`) the analytic route gives `C44 = +1.198` GPa and the finite-difference one `B44 = −11.542` GPa — a shear instability the energy Hessian does not have. Before this surface took the finite-difference route unconditionally while `elastic_constants` took the analytic one, and neither said so
- `equation_of_state(..., cell, scales: list[float], ...)` → `volumes, energies`; `birch_murnaghan, vinet: dict`; `b0_spread, b0_spread_gpa: float`
- `static_dielectric(..., cell, epsilon_infinity: (3,3), replication, born, ...)` → `epsilon_static, epsilon_infinity, ionic`; `born_source: str`; `lst_ratio: float`; `acoustic_modes, modes`
- `piezoelectric_tensor(..., cell, replication, strain_step, relax_ions: bool, strain_charge: bool, columns, ...)` → `clamped(_c_per_m2), relaxed(_c_per_m2), improper, convective`; `phase_leg, aes_leg`; `route_deviation, ionic_phase_drift: float`; `strain_charge(_pc_per_n)`; `determined, column_determined`; `polarization(_quantum)`; `basis, frame: str`; `provenance: str`
- `bands / dos(..., cell, path/kpoints, points_per_segment, ...)` → `kpoints_fractional`; `kpoint_weights: (K,)`; `scf_band_energies`; `band_gap, fermi_level: float`; `dos`
- `optimize_periodic` → see Energy section; `periodic_dc(..., preset, central_angstrom, buffer_angstrom, smooth, ...)` → `energy, free_energy, entropy_term, fermi_level: float`; `gradient: (N, 3)`; `subsystems`; `central_radius_angstrom, buffer_radius_angstrom: float`; `dc_stress(..., strain_step, ...)` → `stress: (3, 3)`; `pressure, volume: float`

#### Magnetic and spin

`get_magnetizability()` uses the configured molecular `efield` in atomic
units when it builds the reference SCF. Its magnetic derivatives use the
same field-polarized reference. Periodic single points, `get_bands()` and
`get_dos()` use the periodic zero-field SCF and reject a configured
static `efield`. Periodic field response uses the Berry-phase operators.

- `magnetic_field(..., field: (3,) (a.u.; 1 a.u. = 1715.3 T), full_phase: bool, tmag: bool, zero_field_reference: bool, spin_zeeman: bool, ...)` → `field, field_tesla: (3,)`; `model, phase_model: str`; `total, zero_field_total, magnetic, h0, acp, exchange, tmag, spin, spin_zeeman, charge_terms: float`; `orbital_energies`; `cycles: int`; `residual, energy_delta, hermiticity_defect, peierls_defect: float`
- `magnetic_field_gradient(...)` (same field kwargs) → `energy: float`; `gradient, forces: (N, 3)`; `phase_leg, acp_phase_leg, tmag_leg, *_correction, zeeman_*_leg`; `tmag_energy, spin_zeeman_energy, ...: float`; `open_shell: bool`; `provenance: str`
- `hyperfine(...)` → `two_s_z: int`; `atoms: [{isotope: str | None, g_factor: float | None, a_iso_mhz: float | None}]`; `dipolar`; `dipolar_deferred_reason: str | None`
- `hypermagnetizability(..., tmag=True, ...)` → `tensor: (3, 3, 3, 3)`; `isotropic_average, max_abs, reconstruction_residual, max_cg_residual: float`; `magnetizability: (3, 3)`; `solve_count: int`; `model, reference, route, units: str`; `converged: bool`; `warnings: list[str]`
- `magnetizability(..., tmag: bool, response_*...)` → `chi: (3, 3)`; `chi_isotropic, chi_isotropic_cgs, symmetry_residual: float`; `gauge_origin: (3,)`; `model, exchange_antisym, reference: str`
- `magnetizability_gradient(..., tmag: bool, ...)` → `derivative: (N, 3, 3, 3)`; `isotropic: (N, 3)`; `translation_residual, stationarity_residual, max_residual: float`; `solve_count: int`; `model, reference, route: str`; `converged: bool`; `warnings: list[str]`
- `spin_orbit(..., zeta: Mapping[(Z, l), float] | None (Hartree), provenance: str | None, model: str | None, ...)` → `energy_shift, first_order, relaxation, expectation, energy_reference, energy_with_soc, hermiticity_residual, max_abs: float`; `orbital_energies, orbital_energies_reference: list[float]` (the `2n` spinor levels); `magnetization` (per shell, `[x, y, z]`); `shells: list[{atom, atomic_number, l, ao_offset, zeta}]`; `zeta_provenance, zeta_limitation: str`; `cycles, cycles_reference: int`
- `g_tensor(numbers, positions, zeta, provenance, model, tmag, ...)` → `g, delta_g: (3, 3)` (row = field, column = spin axis); `delta_g_isotropic, asymmetry, spin: float`; `principal: (3,)`; `alpha_electrons, beta_electrons: int`; `magnetizability: (3, 3)`; `shells: list[dict]`; `zeta_provenance, zeta_limitation, magnetic_model: str`
- `magnetoelectric(numbers, positions, zeta, provenance, model, tmag, ...)` → `tensor: (3, 3, 3)` (`[F axis][B axis][spin axis]`); `along_spin_axis: (3, 3)`; `scale, spin, multiplier_form_gap, energy_weighted_gap: float`; `alpha_electrons, beta_electrons: int`; `shells: list[dict]`; `zeta_provenance, zeta_limitation, magnetic_model: str`
- `broken_symmetry_exchange(numbers, positions, site_a, site_b, uhf, unpaired, ...)` → `j_yamaguchi, j_noodleman, j_bencini` (Eh) and their `*_cm`; `convention, unpaired_source, flipped_site: str`; `site_a, site_b, unpaired: list[int]`; `localized: bool`; `high_spin`, `broken_symmetry`: `{multiplicity, energy, spin_squared, site_spin}`
- `magneto_optical(numbers, positions, omegas, near_resonance_window, zeta, provenance, model, ...)` → a list, one per `ω`: `omega, scale, antisymmetry_defect, lowest_excitation, spin: float`; `tensor: (3, 3, 3)` (`[F axis][F axis][spin axis]`); `vector: (3, 3)`; `alpha_electrons, beta_electrons: int`; `zeta_provenance, zeta_limitation: str`
- `optical_activity(numbers, positions, omegas, origin, near_resonance_window, ...)` → a list, one per `ω`: `omega, isotropic, isotropic_over_omega, lowest_excitation: float`; `g_prime: (3, 3)` (`[electric][magnetic]`); `alpha_length: (3, 3)`; `origin: (3,)`
- `spin_spiral(numbers, positions, cell, q_fractional: (f1, f2, f3), factors: (n1, n2, n3), cone_angle: float = π/2, projected: bool = True, ...)` → `energy, energy_per_cell, moment_magnitude, spiral_residual, transverse_density_max_abs: float`; `cells, cycles: int`; `q_cartesian, q_fractional: list[float]`; `atom_magnetization: (N, 3)`; `collinear_branch, projected: bool`; `provenance: str`
- `dmi(numbers, positions, cell, q_fractional, factors, cone_angle, zeta, provenance, model, ...)` → `d_first_order, first_order_plus, first_order_minus, symmetric_first_order, reference_odd_part, reference_energy_plus, reference_energy_minus, d_self_consistent, self_consistent_energy_plus, self_consistent_energy_minus, spiral_residual_plus, spiral_residual_minus, moment_magnitude: float`; `self_consistent_in_sector: bool`; `cells: int`; `zeta_provenance, zeta_limitation: str`
- `magnetic_anisotropy(numbers, positions, axes: list[(x, y, z)], zeta, provenance, model, ...)` → per axis `band_energy_reference, band_energy, force_theorem_shift, force_theorem_anisotropy, self_consistent_energy, self_consistent_shift, self_consistent_anisotropy: list[float]`, `moment_deviation: list[float | None]` (`None` where the relaxed moment collapsed), `moment: (n, 3)`, `cycles: list[int]`; `reference_energy, reference_band_spread: float`; `zeta_provenance, zeta_limitation: str`
- `magnon(..., zeeman_gap: float | None, ...)` → `chi, chi_im, chi_atoms`; `shell_atoms`; `goldstone_residual, hermiticity_residual, sum_rule_residual, max_abs: float`; `goldstone_note: str`; `zeeman_gap: float | None`; `q`; `provenance: str`
  The overall convergence flag requires both the SCF polish and the transverse solve to converge. The result reports the reference RMS stationarity residual, the maximum relative response residual, and their iteration counts separately. Native Python and ASE accept independent positive limits through `polish_max_cycles` and `response_max_iterations`. The CLI prints both stages. [Transverse susceptibility and the Goldstone mode](https://doi.org/10.1103/PhysRevB.84.174418).
  The molecular spin-flip operator checks the natural spin occupations from the AO-metric eigenproblem. An occupation farther than 10⁻⁹ from both zero and one requires a fractional-occupation response. The check uses the converged density and also applies when the total population of each spin is an integer. [Löwdin on natural spin orbitals](https://doi.org/10.1103/PhysRev.97.1474).
- `stability(..., efield, cell, follow_unstable: bool, max_descents: int | None, step_angle: float | None, tolerance: float | None, ...)` → `stable, unrestricted, stabilized: bool`; `channels: [{channel: str, lowest: float, verdict: str, resolution: float, dominant: [{from, to, amplitude}], converged: bool, max_residual: float, warnings}]`; `descents: [{channel, eigenvalue, theta, energy_before, energy_after}]`; `converged: bool | None`; `max_residual, warnings`
- `spin_susceptibility(..., response_*...)` → `chi, chi_atoms: (N, N)`; `shell_atoms`; `reference`; `sum_rule_residual, symmetry_residual, max_abs: float`; `provenance: str`
- `fermi_contact_couplings(..., response_*...)` → `pairs: [{atoms: (int, int), isotopes, k_fc_au: float, j_fc_hz: float | None}]`; `reference`; `fermi_contact_symmetry_residual, fermi_contact_scale, symmetry_residual: float`; `provenance: str`
- `spin_spin_couplings(..., response_*...)` → `pairs: [{atoms, isotopes, fc, sd, pso, dso: float (reduced K, a.u.), k_total: float, j_hz: float | None}]`; `reference`; `symmetry_residual: float`; `dso_grid: {levels, max_change_au, scale_au} | None`; `provenance: str`
- `nmr_shieldings(..., tmag: bool, response_*...)` → `atoms: [{atom_index: int, atomic_number: int, sigma_ppm: (3, 3), sigma_iso_ppm, anisotropy_ppm: float, diamagnetic_ppm, giao_cross_ppm, paramagnetic_ppm: (3, 3)}]`; `model: str`; `gauge_origin: (3,)`; `provenance: str`

#### Observables, multipoles, misc

- `electronic_structure(...)` → `overlap, core_hamiltonian, density, alpha_density, beta_density: (nao, nao)`; `orbital_energies, occupations`; `fermi_level, electronic_kt: float`; `eeq_charges, mulliken`; `molecular_charge, electron_count: float`; `identities`
- `molecular_multipole(..., order: int, convention: str, origin: (3,))` → `order: int`; `convention: str`; `origin: (3,)`; `tensor`; `nuclear, electronic`; `net_charge, metric_regularizer_leak, symmetry_deviation: float`
- `multipole_gradient(...)` (same multipole kwargs) → `derivatives`; `provenance: str`
- `orbital_energy_gradients(..., response_*...)` → `orbital_energies`; `gradients`; `occupied, virtuals`; `degenerate_blocks, degenerate_block_derivatives`; `has_degeneracy: bool`; `amplitudes`; `provenance: str`
- `frontier_gap_gradient(...)` → `homo, lumo: int`; `gap: float`; `gradient, homo_gradient, lumo_gradient: (N, 3)`; `frontier_degenerate: bool`; `provenance: str`
- `conceptual_dft(..., route, cation_multiplicity: int, anion_multiplicity: int, ...)` → `route: str`; `chemical_potential, electronegativity, hardness: float`; `f_plus, f_minus, f_zero, dual, local_softness_*: (N,)`; `sum_rules, identities`; `electron_count: int`; `provenance: str`
- `spin_conceptual_dft(..., route, kernel_coupling, ...)` → `chemical_potential_alpha/beta, chemical_potential, spin_chemical_potential: float`; `charge_fukui, spin_fukui, charge_response_to_spin, magnetization_fukui, local_spin_softness`; `sum_rules`; `occupation`; `magnetization`; `open_shell: bool`
- `response_derivatives(..., save_prefix: str | None, nn_model, ...)` → `polarizability: (3, 3)`; `isotropic: float`; `dp_dfield, dp_dr`; `written`
- `divide_conquer(..., preset, central_angstrom, buffer_angstrom, smooth, ...)` → `energy, free_energy, entropy_term, fermi_level: float`; `gradient: (N, 3)`; `subsystems, subsystem_orbital_counts`; `ao_count: int`
- `write_molden(..., path: str, ...)` / `save_orbitals(..., path: str, ...)` → `str` (the path written)
- `feature_registry()` → `list[{id, what, rust_entry, python_name, ase_name, status}]`; `cli_main(argv: list[str]) -> int` (exit code)

#### ASE surface

`GxTB(...)` keywords mirror the native kwargs above (Angstrom/eV): `params, charge, uhf, efield, unrestricted, solvent, solvent_params, cpcmx, cpcmx_mode, td_method, td_tolerance, hessian_method, scf_*`, `response_*`. Properties convert units: `energy` (eV), `forces` (eV/Å), `dipole` (e·Å), `polarizability` (Å³), Hessian getters (eV/Å²), frequencies (cm⁻¹). `get_excitations(..., gradient_state, hessian_state)` returns energies in eV and Cartesian derivatives in eV/Åⁿ. `get_spin_spin_couplings()` returns the four channels (`fc, sd, pso, dso`, reduced K in a.u.) with `k_total` and `j_hz`; `get_fermi_contact_couplings()` the FC channel alone. Solvated analytic third/fourth derivatives accept `solvent=`/`cpcmx=` through `get_analytic_cubic_force_constants[_along|_block]`, `get_analytic_quartic_force_constants`, `get_anharmonic`.

#### CLI surface

`gxtb-rs --help` prints the grouped synopsis (input/scf/opt/ground-state response/high-order derivatives/excited states/periodic response/magnetic+spin/output); every parser flag is documented there (guarded by `cli_matrix::the_help_text_and_the_parser_agree`). Reports print measured residuals beside every number; refusals name their stage. New since v0.4.0 changes: `--td-hessian K` (analytic excited-state Hessian + Eckart frequencies; `--td-triplet` documents the singular spelling, the plural alias is accepted), `--multipole-rank N`, `--td-triplet` alias handling.

**Cross-flag contract.** A flag the CLI accepts is either honoured or refused by name; it is never accepted and ignored. Two paths had made that false, both because they leave the driver chain early. `--dc` prints the DC report and returns before every driver below it, so `gxtb-rs --gamma --dc h2.xyz` exited 0 in 0.036 s having printed no gamma at all — while the drivers above the return ran with no DC solver installed, so `--dc --ir` printed an ordinary full-system IR table under a DC banner and `--dc --opt` optimised on the ordinary gradient. `--static-state` skips the whole generated-SCF branch, and every cross-flag rule the CLI has lived inside it, so every pair exited 0 with the report of a bare `--static-state` run — including `--static-state --charge 1`, which printed `charge = 1` above the neutral total, and a periodic input, which printed `periodic = true` above the isolated energy.

Both now refuse, each reason named: for `--dc`, the orbital/response family (DC never forms the full-system MOs — its subsystem eigenvalues pool into a density of states) and the derivative family (those legs re-enter the calculator without the solver, and the Yang–Lee residual on the DC gradient is ungated, so a second derivative of it has no accuracy statement to make); for `--static-state`, the reference state, the properties, the SCC knobs and the cell. Each path carries the short list of what it can honour and refuses the rest, so a flag the parser grows later is refused there until it is classified rather than joining the silence. `--dc --stress` is the one combination wired instead of refused, through `dc::dc_stress_report`. The refusals are pinned in `tests/cli_matrix.rs::EXPECTED`.

### Molecular periodic optical fields

The restricted zero-temperature molecular reference supports the following optical calculations. Frequencies, fields, quasienergies and time use atomic units. The ASE methods use the same native operators as the Rust solvers.

| Python entry point | Observable |
| --- | --- |
| `floquet_spectrum` | Monochromatic dressed states, field-free orbital and photon-sector populations, electronic dipole harmonics and rectification. |
| `floquet_multitone` | Stationary harmonics of commensurate frequencies and a static bias. |
| `floquet_dynamics` | Populations and dipoles evolving from the specified initial occupation under pulses, arbitrary frequencies and optional relaxation. |
| `floquet_nonlinear` | Frozen-Fock coefficients for linear response, optical rectification, SHG, Kerr and THG from multiple field strengths. |
| `floquet_geometry`, `floquet_hessian` | Frozen-orbital quasienergy nuclear gradients and Hessians, geometry derivatives of projected α, SHG β and THG γ, and the nuclear curvature of the anchored frozen molecular total energy. |
| `floquet_branch_overlap`, `floquet_path`, `floquet_surface`, `optimize_floquet` | Follow the occupied periodic states between geometries and evaluate or optimize a single frozen orbital, the frozen molecular total energy or the self-consistent many-electron action. The native units are atomic. The ASE surface and optimizer return eV, Å, eV/Å and eV/Å². |
| `floquet_scc` | Ground-state-connected periodic solution under the full-complex or real-symmetric density kernel. Returns the many-electron action, off-grid residual and optional independent real-time verification. Request `nuclear_gradient` or `nuclear_hessian` for relaxed Cartesian derivatives. |

The stationary occupied-state projector gives time-averaged orbital mixing. A time-dependent excitation population requires an initial state and a propagation interval. The CLI accepts `--floquet OMEGA,FIELD` for the molecular monochromatic analysis. See the [Floquet validation results](floquet-validation.md) for the branch, phase and response conventions.

For a nuclear Hessian on a single chosen surface, use `floquet_surface`. Its `frozen_total` option differentiates the occupied trace and permits internal degeneracies. Its `orbital` option requires the requested orbital to be isolated. The `scc_total` option relaxes the periodic electronic density and returns derivatives of the many-electron action. The combined `floquet_hessian` operation requests individual derivatives of every occupied frozen orbital as well as projected optical derivatives, so each requested orbital must be resolved.
