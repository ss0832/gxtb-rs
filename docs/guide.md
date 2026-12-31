# User guide

Worked examples, calling recipes, parameter fitting, the supported scope with its numerical conventions, and the known numerical test failures.

Contents:

- [Worked examples](#worked-examples)
- [Usage recipes for the remaining entry points](#usage-recipes-for-the-remaining-entry-points)
- [Parameter adjustment and fitting](#parameter-adjustment-and-fitting)
- [Notes: scope, validation and conventions](#notes-scope-validation-and-conventions)
- [Known numerical test failures](#known-numerical-test-failures)

## Worked examples

End-to-end recipes stitching the CLI, native and ASE pieces into real
workflows. The Python recipes use the installed package and its standard
parameters. The CLI examples show how to select the checkout's parameter
directory explicitly.

### CLI: single point, then a Hessian you can reload

```sh
# energy + per-term breakdown + analytic gradient + dipole
target/release/gxtb-rs --params data/parameters water.xyz

# optimize, then the analytic Hessian at the minimum, saving the raw matrix
target/release/gxtb-rs --params data/parameters --opt --opt-output water.opt.xyz \
    --hessian-analytic --hessian-save water.hess.txt water.xyz
```

```python
# reload the saved Hessian (Hartree/Bohr^2) and get harmonic frequencies
import numpy as np
H = np.loadtxt("water.hess.txt")          # (3N, 3N)
# (project out translations/rotations + mass-weight for physical frequencies)
```

### CLI: excited states, a UV-Vis data file, and an excited-state gradient

```sh
# 8 lowest RPA states + a Gaussian-broadened spectrum (sticks + grid in the file)
target/release/gxtb-rs --params data/parameters --td 8 --td-full \
    --td-spectrum water.uvvis.dat --td-broadening 0.3 water.xyz

# TDA states + the analytic gradient of S1 (d omega/dR and d(E0+omega)/dR)
target/release/gxtb-rs --params data/parameters --td 3 --td-state 1 water.xyz

# static polarizability tensor
target/release/gxtb-rs --params data/parameters --polarizability water.xyz

# alpha(omega) at several frequencies (HARTREE). omega_1 is printed once and
# every frequency is validated against it BEFORE any solve; omega = 0
# reproduces --polarizability bit for bit
target/release/gxtb-rs --params data/parameters --alpha-omega 0,0.05,0.0774 water.xyz

# the design section 9 spin response: chi(A,A') with its sum rule, and the
# FERMI-CONTACT channel of the nuclear spin-spin coupling (NOT J)
target/release/gxtb-rs --params data/parameters \
    --spin-susceptibility --spin-couplings water.xyz
```

### CLI: IR and Raman spectra with raw tensors

```sh
# optimize, then IR + Raman at the minimum: mode table (freq / km/mol /
# A^4/amu / depolarization), broadened spectrum data files, raw tensors
target/release/gxtb-rs --params data/parameters --opt \
    --ir --raman --ir-spectrum water.ir.dat --raman-spectrum water.raman.dat \
    --apt-save water.apt.txt --dalphadr-save water.dadr.txt water.xyz
```

```python
import numpy as np
apt = np.loadtxt("water.apt.txt")                        # (3N, 3) dmu/dR, a.u.
dadr = np.loadtxt("water.dadr.txt").reshape(-1, 3, 3)    # (3N, 3, 3) dalpha/dR
```

### Python (native, atomic units): energy, gradient, analytic frequencies

```python
import numpy as np
from gxtb_rs import gxtb_native

numbers = np.array([8, 1, 1], dtype=np.int64)
positions_bohr = np.array([[0.0, 0.0, 0.0],
                           [1.4335, 0.0, 0.9530],
                           [-1.4335, 0.0, 0.9530]])

res = gxtb_native.single_point(numbers, positions_bohr, gradient=True)
print(res["energy"])                       # Hartree
print(res["gradient"])                      # (N, 3) Hartree/Bohr
print(res["charges"], res["dipole"])        # Mulliken e ; dipole e*Bohr
                                            # (dipole is MOLECULAR only and is
                                            # None for a cell: the position
                                            # operator is i d/dk under PBC --
                                            # use berry_polarization there)

# fully-analytic relaxed Hessian -> harmonic frequencies (cm^-1)
w = gxtb_native.frequencies(numbers, positions_bohr, method="analytic")
print(np.sort(w))
```

### Python (ASE, eV / Angstrom): optimize then vibrational frequencies

```python
from ase.build import molecule
from ase.optimize import BFGS
from gxtb_rs.gxtb_ase import GxTB

atoms = molecule("H2O")
atoms.calc = GxTB(charge=0, uhf=0)

BFGS(atoms).run(fmax=0.01)                  # forces = analytic g-xTB gradient
print(atoms.get_potential_energy())         # eV

w = atoms.calc.get_frequencies(atoms)       # cm^-1 (analytic relaxed Hessian)
print(sorted(w)[:6])
```

### Python (ASE): a short molecular-dynamics run

```python
from ase.build import molecule
from ase.md.langevin import Langevin
from ase import units
from gxtb_rs.gxtb_ase import GxTB

atoms = molecule("CH4")
atoms.calc = GxTB()                          # each step: one g-xTB SCF + gradient

dyn = Langevin(atoms, timestep=0.5 * units.fs, temperature_K=300, friction=0.01)
dyn.attach(lambda: print(f"{atoms.get_potential_energy():.4f} eV"), interval=10)
dyn.run(200)
```

Tip: optimize the starting geometry with g-xTB (`--opt`, or an ASE optimizer)
before launching MD — a strained or foreign input geometry can send the
dynamics to unphysically high temperatures.

## Usage recipes for the remaining entry points

The guides ([python.md](interfaces.md#python-api-native-atomic-units), [ase.md](interfaces.md#ase-calculator-ev--angstrom), [cli.md](interfaces.md#command-line-usage),
[periodic.md](periodic.md), [mrsf.md](excited-states-and-magnetism.md#mrsf-g-xtb-and-ro-g-xtb)) walk through the single
point, the Hessian, excited states and the response properties. This page
gives a working call for each entry point they do not walk through: what to
pass, what comes back, and which key to read first. Every signature with its
full docstring is in the generated reference ([reference/python.md](reference.md#python-native-api-reference),
[reference/ase.md](reference.md#ase-calculator-reference), [reference/cli.md](reference.md#command-line-reference)).

Conventions on this page:

- The native functions (`gxtb_native.*`) take positions and cells in **bohr**
  and return **atomic units** unless a key says otherwise (`*_cm`, `*_gpa`,
  `*_ev`).
- The ASE method of the same name (`atoms.calc.get_<name>(atoms, ...)`) takes
  the same keywords, reads the geometry from the `Atoms` passed first
  (Angstrom), and returns the same dictionary; its docstring states the units
  of that method.
- Every result carries `warnings` (and most carry `messages`). Read them: a
  refusal or an approximation is always stated there, never hidden.
- A row marked "Python / ASE only" has no command-line flag.

### Shared setup

The snippets share this setup (water, a rock-salt NaCl primitive cell and
its 2x2x2 supercell):

```python
import numpy as np
from gxtb_rs import gxtb_native

ANGSTROM = 1.8897261246257702          # bohr per Angstrom
water_z = np.array([8, 1, 1])
water = np.array([[0.0, 0.0, 0.117],
                  [0.0, 0.757, -0.469],
                  [0.0, -0.757, -0.469]]) * ANGSTROM

a = 5.64                               # rock-salt lattice constant, Angstrom
nacl_z = np.array([11, 17])
nacl_cell = np.array([[0.0, a / 2, a / 2],
                      [a / 2, 0.0, a / 2],
                      [a / 2, a / 2, 0.0]]) * ANGSTROM
nacl = np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, a / 2]]) * ANGSTROM

# A k grid (kpoints=) is the Gamma point of the replicated supercell (the
# folding identity). The single point, bands, DOS and every energy / strain /
# relaxation entry point take kpoints= directly (0.4.1); the q = 0 response
# properties take it as their `replication`; phonon-type properties have
# their own `replication` supercell. On the 2-atom cell at Gamma alone E(V)
# has no minimum between a = 4.9 and 6.6 Angstrom. The explicit 2x2x2
# supercell below is the same calculation as kpoints=(2, 2, 2).
shifts = [i * nacl_cell[0] + j * nacl_cell[1] + k * nacl_cell[2]
          for i in range(2) for j in range(2) for k in range(2)]
nacl16_z = np.tile(nacl_z, 8)
nacl16 = np.vstack([nacl + shift for shift in shifts])
nacl16_cell = 2.0 * nacl_cell
```

### Using the ASE calculator

On the ASE calculator every entry point below is the method
`get_<name>` (`write_molden` and `optimize_periodic` keep their names), with
the same keywords and the geometry taken from the `Atoms` you pass (an ASE
calculator holds no atoms until its first calculation):

```python
from ase.build import bulk, molecule
from gxtb_rs.gxtb_ase import GxTB

h2o = molecule("H2O")
h2o.calc = GxTB()
h2o.calc.get_electronic_structure(h2o)["identities"]
h2o.calc.get_conceptual_dft(h2o)["hardness"]         # route="finite-difference"

salt = bulk("NaCl", "rocksalt", a=5.64)
salt.calc = GxTB(kpts=(2, 2, 2))    # the k grid of every periodic helper that has one
salt.get_potential_energy()         # eV per primitive cell, on the 2x2x2 k grid
```

```python
# expensive: the following 16-atom calculations exceeded the 60 s normal-use target.
from ase.build import bulk
from gxtb_rs.gxtb_ase import GxTB
salt = bulk("NaCl", "rocksalt", a=5.64)
salt.calc = GxTB(kpts=(2, 2, 2))
salt.calc.get_elastic_moduli(salt)["stable"]
eos = salt.calc.get_equation_of_state(salt, scales=np.linspace(0.93, 1.01, 9))
eos["b0_spread_gpa"], eos["kpoints"], eos["cells"]   # volumes/energies per primitive cell
```

How the calculator's `kpts` reaches a periodic helper (0.4.1):

| helpers | the grid |
|---|---|
| energy, forces, stress; `get_bands`, `get_dos`; `get_equation_of_state`, `get_elastic_constants`, `get_elastic_moduli`, `get_third_/fourth_order_elastic_constants`, `get_christoffel_velocities`, `optimize_periodic`, `get_periodic_dc`, `get_dc_stress`, `get_stability` | used: the supercell at Gamma, results per primitive cell (the dict carries `kpoints` and `cells`) |
| `get_dielectric_tensor`, `get_born_charges`, `get_polarization`, `get_periodic_raman`, `get_periodic_hyperpolarizability`, `get_piezoelectric_tensor`, `get_effective_mass`, `get_wannier_flow`, `get_quantum_hall`, `get_boltzmann_transport`, `get_berry_curvature_dipole`, `get_crystal_ir`, `get_static_dielectric`, `get_electrostriction`, `get_piezo_higher` | the default `replication` (their torus is their k grid); an explicit `replication=` or a non-Gamma `dfpt_/born_/phonon_replication` wins, and the unused `kpts` is named |
| `get_phonons`, `get_phonon_band`, `get_phonon_thermodynamics`, `get_gruneisen`, `get_quasi_harmonic`, the cubic/quartic force constants, `get_electron_phonon`, `get_spin_spiral`, `get_dmi` | refused by name: their own supercell fixes the q grid as well; set `replication=` |

### Electronic structure of one geometry

| what | Python | ASE | CLI |
|---|---|---|---|
| S, H0, P, orbital energies, occupations, EEQ and Mulliken charges | `electronic_structure` | `get_electronic_structure` | Python / ASE only |
| a molecular multipole of any rank, in a named convention | `molecular_multipole` | `get_molecular_multipole` | `--multipole-rank N` prints ranks up to N |
| its analytic geometry derivative dM/dR | `multipole_gradient` | `get_multipole_gradient` | `--multipole-gradient N` |
| every orbital energy's gradient d(eps_n)/dR | `orbital_energy_gradients` | `get_orbital_energy_gradients` | Python / ASE only |
| the HOMO-LUMO gap gradient | `frontier_gap_gradient` | `get_frontier_gap_gradient` | Python / ASE only |
| a Molden file for external viewers | `write_molden` | `write_molden` | `--molden PATH` |

```python
es = gxtb_native.electronic_structure(water_z, water)
es["identities"]                  # MEASURED residuals (Tr(PS) - N, population sums)
es["orbital_energies"]["restricted"]   # 'alpha' / 'beta' for an open shell
es["mulliken"], es["eeq_charges"]

quad = gxtb_native.molecular_multipole(water_z, water, 2, convention="detraced")
quad["tensor"]                    # (3, 3) traceless quadrupole, e*bohr^2
quad["metric_regularizer_leak"]   # the bound to expect against the production dipole

apt = gxtb_native.multipole_gradient(water_z, water, 1)
np.asarray(apt["derivatives"]).shape   # (3N, 3): rank 1 is the atomic polar tensor

oeg = gxtb_native.orbital_energy_gradients(water_z, water)
oeg["has_degeneracy"]             # read FIRST: inside a degenerate block use
                                  # 'degenerate_block_derivatives' instead
np.asarray(oeg["gradients"]).shape     # (norb, 3N)

gap = gxtb_native.frontier_gap_gradient(water_z, water)
gap["gap"], gap["frontier_degenerate"]

gxtb_native.write_molden(water_z, water, "water.molden")
```

`multipole_gradient`, `orbital_energy_gradients` and `frontier_gap_gradient`
are closed-shell, field-free and solvent-free; anything else is refused by
name.

### Reactivity: conceptual DFT

| what | Python | ASE | CLI |
|---|---|---|---|
| mu, chi, eta, S, omega, IP/EA, condensed Fukui functions, dual descriptor | `conceptual_dft` | `get_conceptual_dft` | Python / ASE only |
| the spin channel (spin potential, spin Fukui functions) | `spin_conceptual_dft` | `get_spin_conceptual_dft` | Python / ASE only |

```python
cdft = gxtb_native.conceptual_dft(water_z, water, route="finite-difference")
cdft["route"]                     # the route that RAN
cdft["chemical_potential"], cdft["hardness"]
cdft["f_plus"], cdft["f_minus"]   # condensed Fukui functions, one value per atom
cdft["sum_rules"]                 # measured, e.g. sum f = 1

hydroxyl = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]) * ANGSTROM
# OH is GAPPED in both spin channels (0.79 Eh in alpha): the default
# grand-canonical route is refused by name there at any ordinary etemp, so
# a molecule takes the finite-difference route
spin = gxtb_native.spin_conceptual_dft(np.array([8, 1]), hydroxyl, uhf=1,
                                       route="finite-difference")
spin["open_shell"]                # False on a closed shell: every spin descriptor is 0
spin["spin_chemical_potential"], spin["spin_fukui"]
spin["sum_rules"]                 # 1, 0, 0, 1: measured, never imposed
```

The three `route`s are different objects: `finite-difference` (extra SCFs
at neighbouring electron counts; the default of `conceptual_dft`),
`grand-canonical` (analytic; the default of `spin_conceptual_dft`) and
`frozen-orbital` (a Koopmans approximation to the finite-difference one).
`grand-canonical` needs `etemp > 0` and a Fermi-level density of states in
every channel it differentiates: below the floor of 1e-12 per Eh (a frontier
gap of more than roughly 70 kT at 300 K; OH has 829 kT in alpha) the channel
is refused by name rather than divided by an underflowed density of states. It is the route for small-gap and metallic
systems; a gapped molecule takes `finite-difference` or `frozen-orbital`.
The spin descriptors use `M = N_alpha - N_beta`, not `S_z`: a source in `S_z`
reports a spin chemical potential twice this one. Pass `uhf` for an open
shell; the default `uhf=0` gives explicit zeros, not a changed state.

### Nonlinear optics and the raw response

| what | Python | ASE | CLI |
|---|---|---|---|
| first hyperpolarizability beta (static, SHG, EOPE, OR, ...) | `hyperpolarizability` | `get_hyperpolarizability` | `--beta` |
| second hyperpolarizability gamma (static, THG, Kerr, dc-Kerr) | `second_hyperpolarizability` | `get_second_hyperpolarizability` | `--gamma` |
| hyper-Raman derivatives dbeta/dR | `hyper_raman` | `get_hyper_raman` | `--hyper-raman` |
| U^F, dP/dF, dP/dR (for your own post-processing) | `response_derivatives` | `get_response_derivatives` | `--response-save PREFIX` |

```python
beta = gxtb_native.hyperpolarizability(water_z, water)
beta["tensor"]                    # (3, 3, 3), a.u.; the crate's sign: beta = -d3E/dF3
beta["permutation_asymmetry"]     # ~1e-16: the analytic route's own residual

shg = gxtb_native.hyperpolarizability(water_z, water, process="shg", omega=0.0428)
shg["label"], shg["resonance_margin"]

gam = gxtb_native.second_hyperpolarizability(water_z, water)   # process="static"
gam["isotropic_average"]

hr = gxtb_native.hyper_raman(water_z, water, coordinates=[2])  # one coordinate: 3*atom + axis
np.asarray(hr["dbeta_dr"]).shape

resp = gxtb_native.response_derivatives(water_z, water)
resp["polarizability"], np.asarray(resp["dp_dfield"]).shape
```

`hyper_raman` assembles all 27 field orders per requested coordinate; restrict
`coordinates` unless you need all 3N. `response_derivatives` withholds `dp_dr`
(with the reason in `messages`) for open shells.

### A molecule in a magnetic field

```python
state = gxtb_native.magnetic_field(water_z, water, (0.0, 0.0, 0.01))  # B in a.u.
state["total"], state["zero_field_total"], state["hermiticity_defect"]
```

1 a.u. of field is 1715.3 T, so a laboratory 10 T is about 5.8e-3 a.u. The
CLI flag is `--bfield Bx,By,Bz`; it replaces the field-free energy and
gradient of that run by E(B) and dE(B)/dR. The ASE method is
`get_magnetic_field_state`.

Combine `--bfield Bx,By,Bz` with `--polarizability` to obtain the
electric tensor in bohr³ at fixed B. In Python, pass
`magnetic_field=(Bx, By, Bz)` to `gxtb_native.polarizability` or
`GxTB.get_polarizability`. The orbital and occupation responses use the
complex London metric, and the electronic temperature supplied to Python
sets the occupations of the magnetic SCF. The real orbital-amplitude
export is defined for field-free orbitals.
[Coupled Hartree–Fock response](https://pubs.aip.org/aip/jcp/article-abstract/43/10/S34/83749/Electric-Dipole-Polarizability-of-Atoms-by-the) ·
[Finite-temperature variational principle](https://doi.org/10.1103/PhysRev.137.A1441)

### Anharmonicity of a molecule

| what | Python | ASE | CLI |
|---|---|---|---|
| cubic and quartic force constants and variational VPT2 fundamentals | `anharmonic` | `get_anharmonic` | `--anharm` |
| the full analytic Cartesian cubic tensor `d3E/dR3` | `analytic_cubic_force_constants` | `get_analytic_cubic_force_constants` | `gxtb-rs cubic IN.xyz --cubic-tensor-save PATH` |
| the full analytic Cartesian quartic tensor `d4E/dR4` | `analytic_quartic_force_constants_tensor` | `get_analytic_quartic_force_constants_tensor` | `gxtb-rs quartic IN.xyz --quartic-tensor-save PATH` |
| a cubic sub-tensor on chosen coordinates | `analytic_cubic_force_constants_block` | `get_analytic_cubic_force_constants_block` | `--cubic-block A,...` (whole atoms) |
| a quartic sub-tensor on chosen coordinates | `analytic_quartic_force_constants_block` | `get_analytic_quartic_force_constants_block` | `--quartic-block A,...` (whole atoms, up to 9 coordinates) |
| chosen quartic constants (Cartesian quadruples or displacement patterns) | `analytic_quartic_force_constants` | `get_analytic_quartic_force_constants` | `--quartic-cartesian A,B,C,D:...`, `--quartic-along I,J,K,L:...` |
| cubic constants along normal modes or patterns | `analytic_cubic_force_constants_along` | `get_analytic_cubic_force_constants_along` | `--cubic-along I,J,K:...` |

The molecular analytic route uses the `2n+1` cubic and `2n+2` quartic
assemblies. The VPT2 report identifies whether it used this route or
displaced analytic Hessians. The periodic tensors are
`cubic_force_constants` and `quartic_force_constants`
(`--cubic-fc` and `--quartic-fc`). The full tensors are written in every slot
order; an entry at or below 1e-12 in absolute value is omitted from the text
export and read as 0 (the header says how many), which at a symmetric
geometry is the symmetry zeros.

```python
vpt2 = gxtb_native.anharmonic(water_z, water)
vpt2["route"]                     # 'analytic' unless you asked otherwise
vpt2["harmonic_cm"], vpt2["fundamental_cm"]
vpt2["resonances"], vpt2["polyads"]  # transfer rules and mixed occupation states
vpt2["resonant_quartic"]             # selected extra quartics in Eh/(amu^2 bohr^4)
vpt2["watson_zero_point_cm"]         # nonlinear equilibrium contribution in cm^-1

block = gxtb_native.analytic_cubic_force_constants_block(water_z, water, [0, 1, 2])
block["triples"], block["values"]   # Eh/bohr^3
```

```python
# expensive: the full tensors (water: 165 cubic triples; H2: 126 quartic
# quadruples, each ~30 frozen-functional evaluations of orders 3-4)
phi3 = gxtb_native.analytic_cubic_force_constants(water_z, water, permutation_samples=4)
phi3["cartesian"].shape, phi3["permutation_asymmetry"], phi3["translation_residual"]

h2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]) * ANGSTROM
phi4 = gxtb_native.analytic_quartic_force_constants_tensor(np.array([1, 1]), h2)
phi4["cartesian"].shape           # (6, 6, 6, 6), Eh/bohr^4, every slot order
phi4["permutation_asymmetry"], phi4["translation_residual"]   # READ THESE FIRST
```

### Large molecules: divide and conquer (experimental)

```python
dc = gxtb_native.divide_conquer(water_z, water, preset="conservative")
dc["free_energy"]                 # THE DC energy, A = E - T*S_el
dc["subsystems"], dc["warnings"]
```

CLI: `--dc` with `--dc-preset conservative|delocalized` or `--dc-cent A`,
`--dc-buf A`, `--dc-smooth becke:K|erf:SIGMA`. `--dc` prints its own report
and refuses every orbital, response and derivative flag (the full-system MOs
do not exist). `periodic_dc(numbers, positions, cell, ...)` is the same at the
Gamma point of a cell (Python / ASE only; `--dc` on a periodic input from the
CLI). Smooth partitioning over-binds, and the DC gradient is approximate
because the Yang-Lee energy is not variational: both are stated in
`warnings`.

### Periodic: bands and density of states

| what | Python | ASE | CLI |
|---|---|---|---|
| bands along a k path | `bands` | `get_bands` | `--bands PATH --kpoints N1 N2 N3` |
| density of states | `dos` | `get_dos` | `--dos --kpoints N1 N2 N3` |

```python
bs = gxtb_native.bands(nacl_z, nacl, nacl_cell, "G:0.5,0,0.5:0.5,0.5,0.5:G",
                       kpoints=(2, 2, 2))
bs["band_gap"]                    # Sampled excitation gap, zero for a metal
bs["signed_indirect_gap"]         # Negative for overlapping bands
path = bs["band_path"]
path["distances"], path["energies"], path["ticks"]   # ticks: [{index, label}]

d = gxtb_native.dos(nacl_z, nacl, nacl_cell, kpoints=(2, 2, 2), broadening_ev=0.1)
d["dos"]["energies"], d["dos"]["values"], d["fermi_level"]
```

The 2x2x2 grid keeps this demonstration small; it is not a k-point
convergence claim. Increase the grid for quantitative work.

Path vertices are fractional coordinates of the primitive reciprocal lattice;
only `G` is accepted as a name (X, L, M depend on the Bravais lattice and are
refused rather than guessed). The bands are a Fourier interpolation on the
SCF torus, so their resolution is the k grid's; the DOS is broadened from the
SCF k points only. `--bands-save`, `--dos-save` write text tables.

### Periodic: phonons and what is built on them

| what | Python | ASE | CLI |
|---|---|---|---|
| frequencies on the commensurate q grid of a BvK supercell | `phonons` | `get_phonons` | `--phonons N1 N2 N3` |
| an interpolated dispersion along a q path | `phonon_band` | `get_phonon_band` | `--phonons 1 1 1 --phonons-band 0,0,0:0.5,0,0` |
| ZPE, F, U, S, C_v and the phonon DOS | `phonon_thermodynamics` | `get_phonon_thermodynamics` | `--phonon-thermo N1 N2 N3` |
| mode Grueneisen parameters (+ QHA thermal expansion) | `gruneisen` | `get_gruneisen` | `--gruneisen N1 N2 N3` |
| static dielectric tensor from the Gamma spectrum | `static_dielectric` | `get_static_dielectric` | `--static-dielectric N1 N2 N3 --static-dielectric-epsilon X` |

When the nonanalytic dipole correction is active, directions meeting at Γ can
have different limiting frequencies. The band report retains both samples at
their shared distance. Split the arrays at `path_breaks` (zero-based indices of
the outgoing samples) when plotting. The saved band table separates these
limits with a blank line. [Gonze and Lee, Phys. Rev. B 55, 10355 (1997)](https://doi.org/10.1103/PhysRevB.55.10355).

```python
# expensive: each call below uses a 16-atom Hessian and exceeded 900 s
# on the v0.4.1 profiling PC; run explicitly, outside the normal smoke suite.
ph = gxtb_native.phonons(nacl_z, nacl, nacl_cell, replication=(2, 2, 2))
ph["q_points"], ph["frequencies_cm"]          # (nq, 3), (nq, 3*nat)
ph["translation_invariance"], ph["asr_removed"]

band = gxtb_native.phonon_band(nacl_z, nacl, nacl_cell, "0,0,0:0.5,0,0.5",
                               replication=(2, 2, 2))
band["frequencies_cm"], band["nonanalytic_added"], band["warnings"]

th = gxtb_native.phonon_thermodynamics(nacl_z, nacl, nacl_cell, replication=(2, 2, 2),
                                       temperatures=[100.0, 298.15])
th["zero_point_energy"], th["free_energy"], th["heat_capacity"]   # Eh, Eh/K per cell

gr = gxtb_native.gruneisen(nacl_z, nacl, nacl_cell, replication=(2, 2, 2))
gr["q_points"]                    # per mode: 'gruneisen' or None with 'skip_reason'

eps0 = gxtb_native.static_dielectric(nacl_z, nacl, nacl_cell, 2.3, replication=(2, 2, 2))
eps0["epsilon_static"], eps0["lst_ratio"]
```

Each call builds its own supercell Hessian (three for `gruneisen`);
these separate API calls do not share a cached Hessian. With the default
(geometry-only EEQ) basis the frozen-density AES, ACP and H0-anisotropy
rows of the periodic Hessian are analytic (check `provenance` in the report);
supplied basis charges or a nonzero H0-anisotropy override fall back to
central differences of the analytic frozen-density gradient rows for AES, ACP
and H0 anisotropy, labelled `FiniteDifference`. The supercell represents the commensurate q grid without
interpolation. These calls accept periodic input only, closed or open shell. An imaginary mode is refused by `phonon_thermodynamics` (pass
`imaginary="exclude"` to exclude it by name) and by `static_dielectric`,
because neither quantity exists for an unstable structure. `phonon_band`
refuses naive interpolation: the Gonze-Lee split is always used, and a
non-positive `fitted_amplitude` withholds the LO-TO term in
`approx-mulliken` mode. With `replace:FILE`, the external Born charges
and dielectric tensor determine the correction and the fit is diagnostic. In
`static_dielectric`, `epsilon_infinity` is your input
(`dielectric_tensor(...)` computes it from first principles).

### Periodic: elasticity, equation of state, relaxation

| what | Python | ASE | CLI |
|---|---|---|---|
| Born stability, Voigt/Reuss/Hill moduli, sound velocities, Debye T | `elastic_moduli` | `get_elastic_moduli` | `--elastic-moduli` |
| E(V) with Birch-Murnaghan and Vinet fits | `equation_of_state` | `get_equation_of_state` | `--eos` |
| third- and fourth-order elastic constants (experimental) | `third_order_elastic_constants`, `fourth_order_elastic_constants` | `get_third_order_elastic_constants`, `get_fourth_order_elastic_constants` | `--toec`, `--foec` |
| relax atoms, or atoms and cell | `optimize_periodic` | `optimize_periodic` | `--opt` / `--cell-opt` |

```python
# expensive: measured elastic/EOS calls took minutes; relaxation exceeded 900 s.
mod = gxtb_native.elastic_moduli(nacl16_z, nacl16, nacl16_cell)
mod["stable"]                     # CHECK FIRST: when False, 'moduli' and 'acoustic' are None
mod["moduli"]["bulk_hill_gpa"], mod["moduli"]["shear_hill_gpa"]
mod["acoustic"]["debye_temperature"]

# on this sampling the model's E(V) minimum sits near a = 5.43 Angstrom, a
# linear scale of 0.963 on the setup's 5.64. Centre the scan on the minimum.
# Check the warnings before interpreting either fitted modulus.
eos = gxtb_native.equation_of_state(nacl16_z, nacl16, nacl16_cell,
                                    scales=np.linspace(0.93, 1.01, 9))
eos["birch_murnaghan"]["b0_gpa"], eos["vinet"]["b0_gpa"]
eos["b0_spread_gpa"]              # fit-form sensitivity, meaningful only if both fits converge

relaxed = gxtb_native.optimize_periodic(nacl16_z, nacl16, nacl16_cell, relax_cell=True)
relaxed["converged"], relaxed["cell"]          # bohr
```

Choose scales that sample both sides of the energy minimum. The fit rejects
a curve with no physical minimum and warns when the Birch-Murnaghan minimum
lies outside the sampled range. The Vinet fit uses an analytic Jacobian and
evaluates very small line-search steps from the change in the least-squares
objective. [Birch (1947)](https://doi.org/10.1103/PhysRev.71.809) and
[Vinet et al. (1986)](https://doi.org/10.1088/0022-3719/19/20/001).

```python
# expensive: 73 (TOEC) and 244 (FOEC) stress SCFs on the default route
c3 = gxtb_native.third_order_elastic_constants(nacl16_z, nacl16, nacl16_cell)
c3["voigt_gpa"], c3["permutation_asymmetry"]
c4 = gxtb_native.fourth_order_elastic_constants(nacl16_z, nacl16, nacl16_cell)
c4["voigt"]
```

The TOEC are in engineering strain, not Brugger constants, and are clamped-ion.
A TOEC permutation asymmetry above 3e-3 Eh/bohr^3 is an integrability
violation of the stress, not noise; the FOEC third difference amplifies the
stress floor by 1/h^3, so its values are structure-level.

### Periodic: third- and fourth-order force constants (experimental)

| what | Python | ASE | CLI |
|---|---|---|---|
| the cubic tensor Phi3 on a BvK supercell | `cubic_force_constants` | `get_cubic_force_constants` | `--cubic-fc N1 N2 N3 --cubic-fc-save PATH` |
| Phi3 contracted with chosen probes (e.g. one phonon mode) | `cubic_force_constants_along` | `get_cubic_force_constants_along` | Python / ASE only |
| the quartic tensor Phi4 | `quartic_force_constants` | `get_quartic_force_constants` | `--quartic-fc N1 N2 N3` |
| Phi4 contracted with probe pairs | `quartic_force_constants_along` | `get_quartic_force_constants_along` | Python / ASE only |

```python
# expensive: CPHF legs on the whole supercell
phi3 = gxtb_native.cubic_force_constants(nacl_z, nacl, nacl_cell, replication=(2, 2, 2))
phi3["provenance"], phi3["permutation_residual"], phi3["acoustic_residual"]

along = gxtb_native.cubic_force_constants_along(nacl_z, nacl, nacl_cell, [0, 3],
                                                replication=(2, 2, 2))
along["blocks"], along["integrability_residual"]   # None = NOT checked, not zero

phi4 = gxtb_native.quartic_force_constants(nacl_z, nacl, nacl_cell, replication=(2, 2, 2))
phi4["provenance"], phi4["magnitude"], phi4["permutation_residual"]
pairs = gxtb_native.quartic_force_constants_along(nacl_z, nacl, nacl_cell,
                                                  [[0, 0], [0, 3]], replication=(2, 2, 2))
pairs["blocks"], pairs["integrability_checked"]
```

A probe is a home-cell coordinate `3*atom + axis` or a full `3*N_super`
displacement pattern (pass a phonon eigenvector for that mode's coupling).
Restricting the request is exact: the entries are the same numbers the full
tensor carries.

### Asking the build what it can do

```python
from gxtb_rs import gxtb_rs as extension
from gxtb_rs.gxtb_ase import GxTB

rows = extension.feature_registry()     # the same list as GxTB.feature_registry()
[r["id"] for r in rows if r["status"] == "wired" and r["ase_name"] is None]
```

Every row names the Rust entry point, the Python and ASE names and the
status; the README feature matrix is rendered from the same rows.
`extension.cli_main(["--help"])` runs the command line in-process and returns
its exit code (the `gxtb-rs` console script is this call).

## Parameter adjustment and fitting

All model parameters live in `data/parameters/*.tsv`
(`name\tkind\tindex0\tvalue`); every float entry can be adjusted:

- One-off overrides on any run:
  `gxtb-rs --set-param "pa_increment[7]=-69.4324" ... molecule.xyz`
  (repeatable; the name accepts the same aliases as the TSV loader).
- Numerical-derivative fitting of any parameter subset with the `param_fit`
  binary: it minimizes a weighted least-squares loss over reference energies
  (and optionally reference gradients) using central finite differences and
  Adam, with the per-parameter difference evaluations running in parallel.

```sh
cargo build --release --bin param_fit
target/release/param_fit --config fit.cfg --params data/parameters --out fitted.tsv
```

```text
# fit.cfg — whitespace-separated key=value tokens
case data/water.xyz ref_energy=-76.43250 charge=0 uhf=0 weight=1.0
case refs/no2.xyz   ref_energy=-217.123  uhf=1 ref_gradient=refs/no2.grad grad_weight=0.1
param pa_increment index=7 step=1e-5
param d4srev_s8 index=0
param pa_hubbard_parameter all=true      # every entry of the array
option max_iterations=40 learning_rate=0.002
```

The fitted values are written in the standard TSV layout, so they can be
applied by dropping the file into a parameter directory as a later-sorted file
(e.g. `zz_fitted.tsv`; later files override earlier entries at the same index).

### `param_fit` versus `gxtb-rs-train`

The two adjust different things, and are independent:

| | what it changes | granularity | output |
|---|---|---|---|
| `param_fit` | the g-xTB parameter TSVs themselves | per element | a `.tsv` you drop into a parameter directory |
| `gxtb-rs-train` | a neural network that shifts those parameters | per atom, from its environment | a `.gxnn` checkpoint you pass to `gxtb-rs --nn` |

`param_fit` produces a new baseline: one number per element, for every carbon
in every molecule. `gxtb-rs-train` trains the NN-xTB network that moves away
from whatever baseline is loaded, per atom — which is the entire point of the
method, since a carbonyl carbon and a methyl carbon should not share a
hardness.

A consequence worth stating: a checkpoint trained against the shipped
parameters is not valid against a refitted set, because it learned shifts
relative to a different baseline. Training is documented in
[nn-training.md](nn-xtb.md#nn-xtb-training).

## Notes: scope, validation and conventions

### What the crate computes

A Rust reimplementation of the g-xTB general-purpose extended tight-binding
model: total energies, analytic gradients, Mulliken charges, dipoles, a
closed-form analytic Hessian with harmonic frequencies, and the SCC orbital
state. With its default settings it reproduces the official g-xTB reference
program (release **v2.0.1**); across a 72-structure validation matrix total
energies agree to ~1e-7 Hartree and analytic gradients to ~1e-8..1e-5
Hartree/Bohr. The analytic gradient and Hessian are additions on top of the
reference behaviour and do not change any single-point result.

### What is validated against the reference, and what is not

This distinction matters — read it before trusting a number:

- **Reproduces the official g-xTB.** Molecular ground-state
  single points (energy, Mulliken charges, dipole) match the reference
  program to ~1e-7 Hartree with the default settings. This is the only part
  with an external ground truth. Two default steps can move an open-shell
  state away from the one the reference program reaches. (1) Settling a
  degenerate shell reaches a lower state for some molecules (measured on the
  `validation/oracle` structures: NdCl3 -0.129 Eh, FmCl3 -3.1e-3 Eh, PmCl3,
  DyCl3, HoCl3 about -1.5e-3 Eh, CuCl2 -6.4e-4 Eh, PrCl3 and the benzene
  cation about -6e-5 Eh); `--keep-degenerate-state`
  (`keep_degenerate_state=True`) keeps the SCF's own state, which matches the
  reference program within 2e-7 Eh for these. (2) Where the default mixer
  does not converge, the SCF is retried with a direct minimiser and a
  `RESULT MAY DIFFER FROM THE REFERENCE PROGRAM` line is printed.
- **Saddles of the SCF.** A converged SCF can sit on a saddle of the energy
  in the orbital rotations, and the reference program stops on the same
  saddles. For molecules with a d- or f-block element the lowest eigenvalue
  of the electronic Hessian is computed and a saddle is reported with a
  `RESULT LIKELY WRONG` line on the energy and on every derivative; the
  state is kept, so the energy is still the reference program's. In the 487
  official records, 17 of the 158 with such an element were saddles, none of
  the 44 with main-group metals only, and one of the 285 organic ones (the
  benzene cation). `--saddle-check all|off` (`saddle_check=`) widens or
  switches off the probe; `--descend-saddle` (`descend_saddle=True`) takes the
  lower state. Periodic Gamma cells are always probed (one SCF from a turned
  start) and descended. Not checked: linear cells, k-point stacks, smeared
  references and runs in a field.
- **Analytic extensions on the molecular ground state (internally validated).**
  The analytic gradient, analytic relaxed Hessian, and their derived
  quantities are checked against finite differences of the (oracle-matching)
  energy to machine precision. They add capability without changing any
  single-point result.
- **Excited states / response (approximate method, internally validated).**
  TD-g-xTB, polarizabilities, IR/Raman are the exact adiabatic linear
  response of the ground-state-parameterized Hamiltonian — machine-precision
  self-consistent, but not spectroscopy-calibrated (see the caveat below).
- **Periodic / PBC (Not well tested).** The official g-xTB program is molecular
  only, so the 3D periodic path ([periodic.md](periodic.md)) has no external reference at all. It
  is validated exclusively by internal machine-precision consistency gates.
  Treat periodic *physics* with the caution due any tight-binding model.

On top of the ground state, the crate adds **TD-g-xTB linear-response excited
states** (TDA and full RPA/Casida, singlet/triplet, open-shell UHF-TDA,
oscillator strengths in length and velocity gauge, fully-ANALYTIC excited-state
gradients via the Z-vector method), **static dipole polarizabilities**
(CPHF/UCPHF), and **IR + Raman spectra** (per-mode IR intensities from the
atomic polar tensor, Raman activities + depolarization ratios from `dα/dR`;
raw tensors and broadened spectrum files both available).
⚠ Accuracy caveat: these excitations are the exact adiabatic
linear response of the ground-state-parameterized g-xTB Hamiltonian (the
TD-DFTB philosophy) — internally validated to machine precision, but not a
spectroscopy-calibrated method (contrast sTDA-xTB, which re-fits a dedicated
response kernel). Treat absolute excitation energies as qualitative: e.g.
water S1 ≈ 19.5 eV (Rydberg states are absent in the minimal q-vSZP basis),
H2CO n→π* ≈ 7.0 eV (exp ≈ 4), ethylene π→π* ≈ 11.5 eV (exp ≈ 7.7); state
CHARACTERS and selection rules come out correctly. Conventions and theory
notes live in `src/response/THEORY.md`.

Version 0.3.0 adds **3D periodic boundary conditions** (crystals / bulk):
Γ-point Born–von-Kármán SCF with every g-xTB term periodized (Ewald monopole
electrostatics, AES multipole Ewald, image-folded overlap / H0 / ACP /
anisotropy, minimum-image exchange, real-space repulsion / CN / D4 lattice
sums), Γ-centered **k-point sampling** through an exact BvK supercell engine,
**analytic forces** (validated against finite differences at 2.5e-7
Eh/bohr), an **analytic stress tensor** (single SCF + per-term strain virials,
validated against the 12-SCF finite-difference reference; an automatic FD
fallback covers only the rare open-shell partial-exchange case), combined
**geometry + cell relaxation**, and **Γ-point periodic TD excited states**
(velocity gauge).
⚠ There is no oracle for the periodic path — the official g-xTB program is
molecular only — so it is validated exclusively by internal machine-precision
consistency gates: the NaCl Madelung constant vs the analytic 1.747565,
supercell size-extensivity, molecular limits in large boxes, k-grid ↔
supercell folding identities, analytic-vs-FD forces, and mirror / symmetry
covariance. Converge your k-grid; Γ-only sampling of a small cell carries a
large band-sampling error. See [periodic.md](periodic.md) and
`src/periodic/THEORY.md`.

### Which derivatives are analytic

The crate's rule is that a production number is not allowed to come from a
finite difference: differences stay as cross-gates against the analytic route,
never as the route itself. Where an analytic route does not exist yet, the
fallback is named in the output rather than taken silently. This table is what
that rule has reached.

| observable | closed shell | open shell (UHF) | periodic |
|---|---|---|---|
| gradient | analytic | analytic | analytic |
| Hessian | analytic | analytic | analytic (Γ) |
| IR intensities (`dμ/dR`) | analytic | field differences, reason printed | — |
| Raman (`dα/dR`) | analytic, 9 solves | analytic, `3N+3` solves | — |
| `β` (first hyperpolarizability) | analytic, 3 solves | analytic, 3 solves | refused |
| `γ` (second hyperpolarizability) | analytic, 9 solves | — | refused |
| cubic force constants | analytic | analytic | displaced Hessians |
| quartic force constants, hyper-Raman | analytic | analytic | refused |
| elastic constants `C_IJ` | — | — | analytic (the `2n+1` form over six strain CPHF solves); the stress difference is the cross gate. Open-shell cells take the analytic route too, clamped-ion and relaxed-ion, since v0.6.0 |
| TOEC, FOEC | — | — | strain differences of the analytic stress |
| phonons `D(q)` | — | — | analytic (DFPT and the BvK supercell) |
| `ε∞`, Born charges | — | — | analytic (d/dk) |
| magnetizability `χ` | analytic | refused by name | refused |
| NMR `σ`, `J` couplings | partly (Fermi contact) | partly | refused |
| NN-xTB `∂E/∂Δp` | analytic, all 15 classes | analytic | refused |
| NN-xTB `∂²E/∂Δp∂R` (fixed-shift force loss) | analytic, all 15 classes | analytic, including `spin_scale` | refused |

"Refused" means a typed error that names the stage which will lift it, never a
zero and never a silently different number. All fifteen NN parameter classes
have analytic energy and mixed parameter/geometry derivatives, including
`hubbard`, `fock_cscale`, `aes_dipole_scale` and `spin_scale`. This coverage
describes derivatives of `E(R, p)` with independent parameter slots. The
current force-loss objective uses `-∂E/∂R|p`; inference additionally includes
`-(∂E/∂p)(∂p/∂R)`. Differentiating that additional term with respect to the
network weights is a separate, still missing training chain. Parameter-point
guards and non-energy/force loss terms can still select finite differences;
they do not mean a parameter class lacks an analytic mixed derivative.

Two caveats worth reading before trusting a number from the right-hand
columns: the magnetic and NMR rows are `[experimental]` — g-xTB is not
parameterized for magnetic response, so their form is verified by identities
(gauge invariance, sum rules, closed forms in exactly solvable limits) while
their absolute accuracy is not claimed. The old `cn_covalent_radius` /
`eeqbc_chi` geometry-Fock visibility defect has been fixed: the exclusion list
is empty and a regression test checks every affected shifted reference. This
does not supply the extra NN geometry-chain derivatives needed for a full
NN Hessian or the full NN-dependent force-loss weight derivative.

### Conventions and model limits

- Parameters: the build embeds the standard tables from `data/parameters`.
  An explicit `--params` or `params=` overrides `GXTB_PARAMS`. Standard
  calculations use the embedded tables when neither override is given.
  The Python `parameter_directory()` helper locates readable TSV files
  for inspection and modification.
- SCF states: g-xTB is a non-variational, self-consistent model; for a few
  open-shell d/f systems multiple SCF fixed points exist within ~1e-5 Hartree
  and the converged state can depend on the initial guess.
- q-vSZP basis charges: g-xTB takes the basis charges from the geometry-only
  EEQ-BC model (no density input) — that is how the q-vSZP `q_input` charges
  are defined, and g-xTB has no basis-charge iteration and therefore no
  coupled basis-charge/density response. `DIAG_ITERATE_QVSZP_BASIS=1`
  (`iterate_qvszp_basis_charges`) is an experimental option outside g-xTB: it
  iterates the basis charges to the SCF Mulliken charges, which gives a
  different model point (not a finite-size or convergence variant). Measured
  at tight SCF: water ΔE = +1.3e-3 Eh with ~20% force change,
  the NaCl dimer ΔE = +2.1e-4 Eh with a 4x force change, the same in a
  30-bohr box as for the isolated molecule; 16–29 outer cycles of ~6 SCF
  cycles each. The periodic large-cell limit agrees with the molecule in both
  modes. Nothing computed with it is a g-xTB result. Derivatives under this
  option: the molecular gradient takes the coupled basis-charge response
  (`response::basis_charge_response`, gated against Richardson differences of
  the iterated energy to 3e-11); the periodic gradient, `dP/dR`, the analytic
  Hessian, the periodic stress and the strain Jet builders refuse it by name;
  the numerical Hessian works. See the CHANGELOG `[Unreleased]` entry.
- Provenance and attribution for the implementation are documented in the
  `src/lib.rs` module documentation.

### Version history

A condensed summary of the user-visible changes. The complete and
authoritative history, including every entry after 0.3.5, is
[../CHANGELOG.md](../CHANGELOG.md).

- **0.3.5** — Python packaging: the native (`gxtb_native`) and ASE (`gxtb_ase`)
  bindings now find the parameters automatically. When `params=` is omitted and
  `GXTB_PARAMS` is unset they fall back to the absolute `data/parameters` path
  baked into the extension at build time, so imported code runs from any working
  directory (previously the Python bindings raised unless `params=` or
  `GXTB_PARAMS` was given). Explicit `params=` / `GXTB_PARAMS` still override. No
  numerical changes.
- **0.3.4** — the periodic **stress tensor is now analytic** (a single converged
  SCF + per-term strain virials), replacing the 12-SCF central finite difference.
  It covers closed- And open-shell cells (the open-shell unified exchange folds
  the α/β densities on the total-charge λ) and reproduces the FD reference to
  `< 5e-5`. Every front-end routes through it — CLI `--stress` / `--cell-opt`
  (cell relaxation no longer pays 12 SCFs per optimizer evaluation), native
  `periodic_single_point(..., stress=True)`, and ASE `atoms.get_stress()`; a
  finite-difference fallback fires only for open-shell cells with a *partial*
  exchange kernel (MFX on but BOCORR + OFX not both enabled). The strain-virial
  loops are parallelized (rayon) and the per-sector Mulliken charge-responses are
  summed into a single Pulay pass, giving ~2.4× on a benzene-dimer cell. No
  molecular result changes (the molecular code paths are bit-identical).
- **0.3.3** — internal performance only: the periodic D4 three-body (ATM)
  dispersion and the AES multipole evaluation are faster for molecular
  crystals. No result changes — molecular outputs are bit-identical and
  periodic outputs are unchanged to machine precision.
- **0.3.2** — two bug fixes.
  (1) The analytic periodic gradient produced a spurious force
  (~1e-2 Eh/bohr) at high-symmetry crystal sites (e.g. diamond Si,
  rocksalt) where the minimum-image exchange ties several neighbours at the
  same distance and the derivative picked one tied image; it now averages
  the tied minimum-image directions, so the analytic force vanishes as
  symmetry requires. The FD force (`periodic_numerical_forces`) and all
  energies were already correct; tie-free systems and molecules are
  unchanged.
  (2) Passing `--charge` or `--multiplicity` together with a periodic
  (`Lattice=`) input used to drop the cell, so a plain periodic single point
  silently returned the molecular (isolated) energy and `--kpoints` /
  `--stress` / `--cell-opt` wrongly reported "requires a periodic input"; the
  CLI now preserves the cell across the charge/multiplicity override, which
  also enables open-shell periodic single points, gradients, and stress.
- **0.3.1** — bug fix: a periodic AES single point on a cell whose
  half-diagonal exceeds the AES moment image cutoff (e.g. a `--kpoints 2 2 2`
  BvK supercell of an ~8-Å cell, a ~30-bohr cube) previously errored with
  "periodic AES moment pair has no images within the cutoff"; the moment
  cache now falls back to the (negligible) nearest-image block instead of
  erroring. No change to any result that already worked.
- **0.3.0** — 3D periodic boundary conditions: Γ-point BvK SCF, k-point
  sampling (BvK supercell engine), analytic forces, FD stress, cell
  optimization, and Γ-point periodic TD (velocity gauge). CLI `--kpoints` /
  `--stress` / `--cell-opt`; PyO3 `periodic_calculate` + `excitations(cell=)`;
  ASE `pbc` dispatch with `stress` and `kpts`. No molecular result changes
  (the molecular code paths are bit-identical).
- **0.2.0** — TD-g-xTB excited states (TDA/RPA, analytic excited-state
  gradient), static polarizabilities, IR/Raman spectra.
- **0.1.x** — molecular ground state (oracle parity), analytic gradient,
  numerical then fully-analytic relaxed Hessian, geometry optimization,
  external electric field, Python/ASE APIs.

## Implementation scope

The tables describe the gxtb-rs 0.5.0 calculation paths and the evidence for
their stated domains. Use the linked method pages for units, invocation,
fixtures, convergence settings and primary references. Feature registry
entries also include diagnostics and internal response components exposed
for validation.

| Area | Implemented and verified scope | Remaining limits |
| --- | --- | --- |
| Ground-state and periodic calculations | The default molecular g-xTB model, analytic Cartesian gradients and Hessians, harmonic modes, and periodic calculations through the Rust, CLI, Python and ASE interfaces. Periodic tests include full and reduced periodicity, tilted cells, large-cell Ewald sums and commensurate finite-q nuclear and electron–phonon response for tested collinear references. Christoffel velocities include the initial stress in the supported clamped-ion and relaxed-ion paths. | The proposed fixed-fragment and switching EEQ-BC modes and a change to the default charge initialization are deferred. The verified finite-q cases use a wave vector commensurate with the Born–von Kármán torus. Electric-field derivatives of electrostriction and higher proper piezoelectric coefficients retain the documented finite-difference paths. [Periodic methods](periodic.md) |
| Molecular electric and vibrational response | Fixed-basis collinear molecular static and frequency-dependent response includes finite-temperature occupations, positive damping, and the specified off-resonant lossless processes. Analytic APT and nonresonant Raman support finite electronic temperature and static electric bias in the verified models. Analytic force constants, VPT2 polyads and vibronic intensities have separate numerical domains. | Iterated basis charges have a coupled static polarizability path. Their higher and nonzero-frequency response needs additional basis-charge derivatives. NN-shift geometry response, mixed high-order solvent derivatives, thermally occupied anharmonic force constants and supported analytic vibrational routes vary by method. The reported provenance identifies applicable finite differences. [Molecular response](molecular-response-numerics.md) · [Damped response](damped-nonlinear-response.md) · [Vibronic spectra](vibronic-absorption.md) |
| Implicit solvation | Both CPCM-X modes cover energy, gradient, Hessian, dipole moment, IR and Raman intensities and static and frequency-dependent α, β and γ of closed and collinear open shells, at integer and thermal occupation, and the Hessians of spinor, ROKS and MRSF references. | Iterated basis charges have no β, γ or analytic Raman tensor. The time-odd exchange kernel excludes the post-SCF mode. Convergence to the continuous cavity remains open. [Solvation](solvation.md) |
| Spin and molecular magnetism | Noncollinear GKS supplies energy, analytic Cartesian gradient, Hessian and stress for documented molecular and periodic inputs, with fixed electron count at finite temperature, optional on-site SOC, and total-spin mixture weights where applicable. Molecular verification covers London/GIAO ECD, MCD A/B and selected nonzero Curie C, open-shell NMR shielding and full J coupling, and open-shell optical rotation and ROA. | The GKS Cartesian derivatives hold the lattice fixed. All GKS derivatives apply the documented reference, SOC and stability conditions. The MCD Curie calculation uses a finite active space. The complete analytic nuclear derivative of the molecular magnetizability remains unimplemented. [Spinor model](molecular-spinor-gxtb.md) · [Magnetic response](excited-states-and-magnetism.md) |
| Periodic magnetism | The periodic projected orbital magnetization and projected direct/converse NMR use the supported electronic references. Self-consistent finite magnetic flux is available at magnetic Γ for zero-temperature fixed-basis restricted and collinear unrestricted references. The open-shell solver preserves each spin population. | General magnetic k-point sampling, finite-temperature magnetic SCF, and the excluded integral interactions require separate implementation. Full periodic NMR, static magnetizability and higher magnetic susceptibility remain open. [Scope and validation](periodic.md#self-consistent-orbital-response-at-magnetic-γ) |
| Excited states and diffuse orbitals | The frozen ionic-core model and the self-consistent augmented-space TDA/RPA model use distinct operators. The documented molecular routes include excitation energies, oscillator strengths and analytic Cartesian derivatives in their supported domains. The scalar core partition spans H–Lr. Validation includes state-character assignment, ethylene, and small closed- and open-shell molecules. | Basis convergence is system dependent. The atomic SOC extension is restricted to its stated ions and states. The scalar molecular derivatives and square-integrable diffuse basis do not supply general spin–orbit-resolved excitation surfaces or continua. [Ionic virtual orbitals](ionic-virtual-orbitals.md) · [Extended TDA/RPA](extended-excitations.md) |
| Molecular Floquet response | Frozen and self-consistent field-periodic molecular response, quasienergies, optical harmonics and branch tracking share the same Rust solver across the published interfaces. Frozen and SCC scalar surfaces have analytic nuclear gradients and Hessians in their documented models, with independently reconverged water and H₂ checks. | The dense SCC Hessian requires a restricted singlet, monochromatic time-reversal-symmetric solution and at most 256 combined response variables. Crystal Floquet and general strong-field continuum physics remain outside the supported model. [Floquet methods](floquet-validation.md) |
| Core spectra and periodic FC4 | Localized-core 1s NEXAFS supports C, N and O in molecules and compatible periodic cells. Periodic fourth-order force-constant reports store one home coordinate and three supercell coordinates. Exact model tests exercise quartets in four distinct cells. | NEXAFS peak positions and intensities retain finite-cell and model errors. Peak stability and full spectral convergence are separate criteria. The full physical periodic FC4 tensor, including its multi-cell numerical verification, remains pending. [NEXAFS evidence](nexafs.md) · [Force constant interfaces](interfaces.md) |
| Packaging and documentation | Standard parameters are built from a canonical source tree and are usable without an external data directory. A standalone Rust CLI and the Python extension use the same core without a native integral-library dependency. The repository includes the Sphinx and Read the Docs build configuration. | Release artifacts describe their tested platform and source digest. Repository and registry publication are separate operations. [Parameter provenance](../PARAMETER_NOTICES.md) · [Documentation site](sphinx-site.md) |

### Reference convergence for two open-shell properties

Unrestricted periodic analytic Cartesian Hessians and unrestricted molecular
London length-gauge ECD use commutator DIIS (CDIIS) when no mixer is specified.
This applies to both London phase models. An explicit mixer selects the
requested algorithm. An ECD calculation supplied with a stationary reference
state uses that state directly. [Pulay (1980)](https://doi.org/10.1016/0009-2614(80)80396-4).

### Finite-temperature post-SCF Hessian

The post-SCF path differentiates the restoration free energy with the
fixed-spin-number conductor density of the finite-temperature reference.
At 20,000 K with the 110-point water cavity, all 81 Cartesian components
agreed with four-step differences of independently reconverged gradients
to 3.64 × 10⁻⁸ Eh/bohr² for water and 4.78 × 10⁻¹⁰ Eh/bohr² for amidogen.
Both calculations passed symmetry and translation checks. A CO⁺
bond-axis component agreed to 6.5 × 10⁻¹¹ Eh/bohr². At the default
230-point setting both water and amidogen passed comparisons of all
components, units, convergence and analytic provenance across PyO3,
Python, ASE and the shared CLI reached through the Python extension.
[Solvation](solvation.md)

### Analytic fourth-order elasticity

The full clamped-ion, pure-strain tensor is available for the restricted
periodic reference through the 2n+2 route. The analytic report gives zero
displaced stress evaluations. The existing physical comparisons cover
individual components. The full tensor entails 126 unordered components
and independent ordering probes. The unrestricted strain response remains
outside this route's scope. [Periodic properties](periodic.md)

### Pre-release test records

The local pre-release test record identifies the tested input and records
failures, skips, and artifact checks. See the [testing policy](testing.md)
for the release procedure and the method pages above for physical
reference comparisons.

The SCF snapshots of closed-shell water, a water crystal and cobaltocene were
taken again for 0.6.0-alpha.5. The files they replace came from 0.4.x, and
0.5.0 changed the convergence path. The atomic charges had moved by
6 × 10⁻¹⁰, 5 × 10⁻¹⁰ and 4.4 × 10⁻⁵ e. In each case the earlier file was the
less converged one. An SCF with thresholds of 10⁻¹¹ gives water charges
9.7 × 10⁻¹⁰ e from the earlier file and 3.3 × 10⁻¹⁰ e from the present default
(8.2 and 3.6 × 10⁻¹⁰ e in the crystal). For cobaltocene the largest asymmetry
of F P S was 9.2 × 10⁻⁶ and is now 5.9 × 10⁻⁷, and an SCF restarted from the
earlier state ends in the present one. The snapshots with the other mixer and
with k points still agree within 10⁻¹⁰, so the energy expression is the same.
`tests/bitparity_snapshots.rs` repeats these checks; its tolerance is
unchanged.

The default open-shell SCF of cobaltocene ends in the solution of the
reference program (3 × 10⁻⁷ Eh from its energy). A lower solution exists: the
second-order mixer `adiis-cdiis-soscf` finds it 0.27 Eh below.

Archived GXNN checkpoint reproducibility is described separately
in the [NN-xTB guide](nn-xtb.md).

## Known numerical test failures

These are six unresolved failures from the frozen v0.4.3
full release-mode nextest run. That run completed with 2,629 passes, 10 failures
and 210 intentionally skipped tests; all 18 doctests passed. Four failed cases
have since passed targeted retests: the typed-deferral source audit, cubic
overlap-cache comparison, frozen-Jet adapter comparison and periodic TDA smoke
test. The updated full suite has not been rerun.

The remaining failures are retained as failures. Their acceptance thresholds
have not been loosened, and computed quantities are not rescaled to match a
reference. Observed failure mechanisms and unconfirmed causes are separated
below. This page will be included with the planned v0.4.4 source distribution;
its existence does not mean that release or model qualification is complete.

### KI-001: tight smeared ROKS reference does not converge

- Test: `integrals::roks::tests::the_roks_gradient_is_the_derivative_of_the_roks_energy`.
- Code: [ROKS minimization](../src/integrals/roks.rs).
- Trigger: displaced twisted ethylene, triplet, electronic `kT = 0.02 Eh`,
  requested orbital-gradient and occupation-change tolerance `1e-10`.
- Observation: after 300 cycles, the displaced reference has
  `max |g| = 1.589e-10` and `max |delta_f| = 9.400e-11`. The integer-reference
  derivative checks pass, but the smeared reference is correctly rejected
  before its force/energy derivative can be compared.
- Confirmed reason for failure: the reference does not meet the requested
  stationarity criterion. Diagnostic histories show a plateau/oscillation
  near `1e-10`, rather than continued convergence, while the printed free
  energy is stable. The optimizer's precise source of this floor remains
  unresolved. Occupation freezing was investigated as a possible cause;
  continuing occupation updates below the threshold still failed with
  `max |g| = 7.901e-10`, and that trial was reverted.
- Scope: tight finite-temperature ROKS reference and derivative calculations.
  The BH9 force-training implementation uses integer-occupation UHF and a
  coupled UCPHF response, a separate route; it does not use this smeared ROKS
  optimizer. This distinction does not resolve the ROKS failure.
- Next investigation: record occupation and orbital residuals separately and
  inspect the coupled update and trust-region decisions near convergence.
  Do not accept an unconverged reference or weaken the derivative gate.

```bash
cargo nextest run --release --locked --all-features --lib \
  -E 'test(integrals::roks::tests::the_roks_gradient_is_the_derivative_of_the_roks_energy)'
```

### KI-002: ALPB cubic constant disagrees with triple energy differences

- Test: `anharmonic::the_solvated_cubic_constants_match_a_triple_energy_difference`.
- Code: [the solvated cubic gate](../tests/anharmonic.rs).
- Trigger: water with ALPB water solvation; Hessian-based cubic constants
  compared with a five-point third energy difference at `h = 0.08`, `h/2`
  and `h/4` along a mass-weighted normal mode.
- Observation for `Phi_111`: Hessian-based value `0.6975860`; energy-based
  values `0.7095547`, `0.6993317`, `0.6884360`. Relative discrepancies are
  `1.716e-2`, `2.502e-3`, `1.312e-2`. The coarsest-step error exceeds the
  unchanged `1.5e-2` gate. The energy-side convergence ratio is `0.938`,
  rather than the approximately four expected for smooth second-order
  stencil convergence.
- Confirmed reason for failure: the reference step sweep does not establish
  a stable third derivative, and the coarse-reference comparison fails.
  The existing solvated surface has a C1 floor from SASA smoothing, already
  identified in the test's comments as a limitation for higher derivatives.
  The measured nonmonotonic step sweep is consistent with nonsmoothness or
  cancellation/SCF error, but their contributions have not been isolated.
  The observation does not establish that either numerical route is correct.
- Scope: high-order derivatives on the affected solvated surface. Other
  solvated derivative tests passing does not remove this discrepancy.
- Next investigation: isolate the SASA contribution, sweep stencil locations
  and sizes with tight SCF references, and identify the smoothness floor
  before selecting a reference. Do not raise the error bar to absorb it.

```bash
cargo nextest run --release --locked --all-features --test anharmonic \
  -E 'test(the_solvated_cubic_constants_match_a_triple_energy_difference)'
```

### KI-003: three metallic DFPT cases fail the q-symmetry guard

Affected tests in [dfpt_metallic.rs](../tests/dfpt_metallic.rs):

1. `the_fermi_level_shift_is_fixed_by_electron_conservation_at_gamma_and_is_zero_off_gamma`
2. `the_metallic_identities_close_and_the_falsifier_breaks_the_free_energy_identity`
3. `the_metallic_operator_is_self_adjoint_and_positive_in_the_plain_metric`

All three fail in the density-sector guard in
[RouteBKernel::apply_home_row](../src/dfpt/kernel_q.rs), before completing their
respective identity/operator checks. The input has magnitude `1.685e-11` and
relative q-symmetry defect `2.704e-6`, corresponding to an absolute defect
of about `4.56e-17`. The unchanged relative threshold is `1e-8`.

The required sector is `b(-T)^T = exp(-i q.T) b(T)`. The confirmed failure
mechanism is that dividing the defect by the nearly zero density magnitude
triggers this guard. Cancellation and roundoff are plausible contributors,
but a genuine sector error in density construction has not been excluded.
The existing perturbation-scaled zero-density shortcut in
[the q solver](../src/dfpt/solve_q.rs) does not prevent these failures.

Affected scope: the tested metallic DFPT response/identity cases. The tiny
absolute defect alone is insufficient grounds to bypass the sector check.
Trace the density before and after Bloch/home-row transformation and compare
against an independent construction with a justified absolute error bound.
No symmetrization, response truncation or guard relaxation has been added.

```bash
cargo nextest run --release --locked --all-features --test dfpt_metallic
```

### KI-004: band-diagonal electron-phonon vertex is refused before comparison

- Test: `elph::the_band_diagonal_vertex_is_exactly_the_deformation_potential`.
- Code: [the vertex gate](../tests/elph.rs) and the same
  [q-symmetry guard](../src/dfpt/kernel_q.rs) as KI-003.
- Trigger: the `q = 0` vertex calculation constructs a nearly zero density
  image. Its magnitude is `9.628e-13`, relative defect `5.049e-6`, and implied
  absolute defect about `4.86e-18`, against the unchanged relative `1e-8` guard.
- Confirmed reason for failure: the kernel refuses this density sector.
  The test therefore never reaches its vertex/deformation-potential equality
  assertion; a vertex normalization error has not been demonstrated. The
  origin of the density defect remains unresolved, as in KI-003.
- Scope and next investigation: audit the density construction and its
  cancellation scale at Gamma, then rerun the actual vertex comparison.
  Do not rescale the vertex to force agreement or suppress the refusal.

```bash
cargo nextest run --release --locked --all-features --test elph \
  -E 'test(the_band_diagonal_vertex_is_exactly_the_deformation_potential)'
```

The frozen full-run log and additional ROKS diagnostics are retained in local
test artifacts outside distributed source. Current fixes, retests and release
completion conditions are recorded in [the v0.4.4 plan](nn-xtb.md#v044-release-record).

### KI-005: one BH9 force frame is refused in the matched baseline evaluation

The uncorrected g-xTB evaluation using the `force_energy_mean` routes refuses
`BH9_forces/validation/frames.xyz#frame47` because its tight materialized SCF
does not converge at the configured 200-cycle limit. The deployed-force route
requires energy tolerance at most 1e-12 and density/residual tolerances at
most 1e-10. These thresholds are unchanged. All 1,554 energy references
remain evaluable, but only 273 of the intended 274 force references converge.
The full-reference baseline helper therefore refuses qualification instead
of treating the missing force frame as a successful result.

The confirmed failure is SCF nonconvergence under this route; its underlying
stalling mechanism has not yet been established. A read-only uncorrected
single-frame probe also failed at 500 cycles with unchanged thresholds.
The structure has five atoms, neutral charge and doublet multiplicity;
raising the iteration cap alone did not resolve this refusal.
Original stationary-force labels are retained and no force/prediction
rescaling was introduced. Both production runs are now stopped. A comparison must use
the same validated reference population; the historical baseline's looser
evaluation and a reduced new evaluation must not be silently compared.

Train-only weakness screening also refuses ten original BH9 training frames
at the same force tolerances and a 500-cycle limit: indices 125, 341, 451,
456, 644, 726, 811, 840, 885 and 899. These are unrestricted SCF refusals,
not measured force residuals. Energy-only evaluation at tolerance 1e-8
converges for all 502 training forward/reaction energy references; that does
not establish convergence at the tighter force requirements. The screened
training set excludes these ten force frames with recorded reasons while
preserving the original files. Every original validation/test reference,
including the previously refused validation frame, remains unchanged.

## v0.4.8 numerical behavior and validation

The reproducible runner is `tools/scripts/validate_properties.py`; invoke it with `--binary`, `--output`, and a group such as `molecular`, `radicals`, `anharmonic`, `periodic`, `pbc-box`, `pbc-fixed` or `cell-opt`. Each cohort pins an immutable executable and records its SHA-256. Raw logs and per-case JSON distinguish a calculation that returned from a refusal or timeout. Inspect convergence and warnings inside each result; neither a finite tensor nor an exit status establishes agreement with experiment.

Use `--opt` for fixed-cell atomic relaxation and `--cell-opt` for joint atom/cell relaxation. `--opt-output` and `--opt-traj` specify output for the selected mode. Adding those paths to `--cell-opt` no longer requests a preceding atomic relaxation. An explicit `--opt --cell-opt` still selects both. Atomic trial displacement defaults to a 1 bohr Euclidean bound; the variable-cell driver defaults to 0.2 in its scaled coordinates. Library callers can set `LbfgsOptions.max_step_norm`. The generic vector optimizer leaves this bound unset by default. Physical force/stress convergence is independent of whether a line search stalls.

For g tensors, the nondegenerate collinear result uses `Delta g=E^(B,lambda)/(mu_B S)`, with `mu_B=1/(2c)` in the magnetic field convention of this project. A partially filled pi manifold can be degenerate even if its broken-symmetry spin-channel HOMO/LUMO gap is large: the uniformly filled partner channel is also inspected. The active-space result is the positive symmetric tensor that reproduces Zeeman splitting of an isolated lowest Kramers pair. Its columns refer to an effective pseudospin, and its shift from `g_e I` is not generally linear in SOC. The result includes `method`, `manifold_dimension` and `manifold_gap`. Collinear magnetizability is unavailable on this route and is represented by NaN in that result field. This is a frozen model with supplied SOC constants; it is not a correlated multireference calculation. Higher-spin and nonisolated manifolds need a specified multistate Hamiltonian.

Degenerate frozen-orbital conceptual frontiers use a normalized equal-weight block projector separately on the occupied and virtual sides. This is an ensemble definition, not a prediction of a unique pure frontier state. Per-orbital energy gradients within a degenerate block remain basis-dependent; use the returned block splittings or block sum.

Finite-temperature metallic DFPT already uses the Fermi occupation divided difference and its finite degenerate limit. That does not make all molecular response paths available at finite temperature: their own applicability diagnostics remain binding. The built-in optimizers require the supported zero-temperature energy objective.

Reference values and comparison conventions are in `docs/data/v0.4.8-experimental-references.json`. A model harmonic frequency must be compared with an experimental harmonic frequency, while a VPT2 fundamental can be compared with a measured fundamental subject to the stated resonance and rotational limits. The earlier record's N2 2359 cm^-1 and HF 4138 cm^-1 values are harmonic values. The CCCBDB water polarizability used here is 1.501 angstrom^3. Unconverged geometry, electronic instability and insufficient k sampling are reported before interpreting an experimental discrepancy as a Hamiltonian limitation.

### Final report audit and resolved historical refusals (2026-10-09)

This update supersedes the unresolved status of KI-001 through KI-004 above for the tested fixtures. Earlier failure logs are retained as history. It does not certify untested references or resolve KI-005's distinct BH9 unrestricted training/evaluation refusals.

- KI-001: fractional ROKS orbital steps now retain occupation-dependent curvature scales. Near stationarity, a bounded residual Newton solve uses the exact orbital Hessian, checks its adjoint relation and accepts a trial only when the exact residual decreases within the energy roundoff bound. Occupations continue updating until joint convergence. The twisted-ethylene reference and twelve displaced structures converge at the original 1e-10 orbital criterion in 49 cycles. Two independent free-energy force checks have halving ratios 4.00010 and 4.00001. See `validation/release-final-gates-v048/roks_tight048.log`.
- KI-002: the positive SASA accessibility cutoff is removed. The physical smoothing remains piecewise C1. A local ALPB cubic derivative agrees with force and energy differences; force error decreases by a factor of four on halving a local step. The historical 0.08-bohr energy stencil crosses a physical smoothing boundary and is not a local third-derivative oracle. The original regression retains that sweep and uses a separately checked local stencil, with its relative gate tightened to 1e-3. See `validation/solvation-local-v048` and `validation/release-final-solvation-v048`.
- KI-003 and KI-004: real Fermi-occupation variations and independent-triangle Hermitian congruences remove the erroneous Gamma density sector. The relative kernel guard remains unchanged. Six metallic DFPT tests and eight electron-phonon tests pass, including an independent free-energy difference, nonzero complex-q phases and the band-diagonal deformation-potential identity. See `validation/fractional-final-v048`.
- Five molecular magnetic responses agree with finite-field energies for the same LondonPhasePlusTmag complex Hamiltonian, with relative errors below 2.23e-7. Peierls and LondonPhasePlusTmag specify different approximate magnetic operators. Agreement with their own energy derivatives does not establish experimental magnetic accuracy or supply absent core response. See `validation/release-final-gates-v048/magnetic_report_audit048.log`.

The matched orthogonal Hamiltonian interpolant removes the artificial LiF/NaCl off-grid gap closure. Five ionic crystals have consistent zero winding and plaquette Chern numbers, and retain the SCF pencil on its grid. Geometry DFPT retains its own matched energy/force/stress family. The interpolation change is not a change to the geometry optimization objective.

Anharmonic scalar reuse retains all terms and their addition order. The five measured v0.4.8 reports had identical harmonic, cubic, quartic, fundamental and zero-point values with reuse enabled or disabled, with measured speedups from 1.87 to 2.95. The measured model included leading equilibrium J=0 Coriolis and the perturbative potential ground energy. Excluded soft-mode frequencies are retained in the result. See `validation/anharmonic-performance-v048` and `tests/report_regressions048.rs`.

Finite-temperature chemical potentials balance electron and hole tails in logarithmic arithmetic rather than stopping on an integer-rounded electron count. A wide-gap result on a mesh containing only stationary band points does not validate thermopower: inspect the conductivity and mesh before interpreting a ratio of response moments. No conductivity or band-gap floor is applied.

### Hermitian k derivatives and final distribution checks (2026-10-09)

Hermitian Bloch derivatives validate the real-space adjoint relation before cancellation, pair opposite images and assemble only independent entries. Matrix-root Sylvester derivatives and derivative product rules likewise use checked Hermitian congruences and explicit adjoint pairs. A symmetry-zero derivative therefore does not inherit a spurious asymmetry from separately accumulated matrix products. The non-Hermitian position/connection derivative retains its general path.

The orthogonal interpolation grid is constructed from the already validated SCF eigensystem and its metric. This retains the Hermitian pencil that the SCF solver defines even when home-row translation invariance has a small SCF residual. It does not increase the existing ground-state or grid-fidelity tolerances. Five ionic crystals pass the 33-by-33 gap scan, independent first/second k differences and periodic representative test; the largest grid-pencil discrepancy in the final spectral reconstruction is 5.28e-13 Eh, below the unchanged 1e-10 gate.

Opposite-image lookup indexes exact floating-point lattice negatives and falls back to the existing roundoff match for externally supplied coordinates. The index is local to an evaluation and uses O(number of images) storage; it replaces the usual quadratic coordinate search without reordering matrix sums. Inputs with nonfinite coordinates are refused.

The Python packaging checks also pass with Python 3.12.14 and NumPy 2.3.5, with all eight tests executed and no NumPy skip. This includes importing the optional ASE adapter when NumPy is available and ASE is deliberately absent, and its actionable construction error. It is a packaging/optional-dependency check, not a substitute for native-extension numerical tests.

The indexed lookup's final five-crystal transport, effective-mass and Berry-dipole cohorts retain identical complete scientific output before and after the lookup change (15 calculations). Records and binary identities are in `validation/matched-properties-indexed-v048/lookup-comparison.json`. The final derivative/fallback and Berry regressions are in `validation/release-indexed-images-v048`.

### Transport arithmetic resolution in v0.4.8

Transport output retains the raw conductivity and exposes `sigma_roundoff_bound`, an estimate of arithmetic error in velocity contractions and conductivity summation. Conductivity directions used for moment ratios must be resolved against this estimate and normalized eigensolver roundoff; a fixed absolute or relative conductivity cutoff is not used. `CONDUCTION_FLOOR` remains a legacy public constant for source compatibility and is not used to select these directions.

Seebeck, Lorenz and open-circuit thermal conductivity are evaluated in the resolved conductivity subspace. If no direction is resolved, their tensors are NaN and the Lorenz average is absent; the CLI prints unavailable ratios. A nonzero raw conductivity alone does not establish a resolved ratio. Common moment scaling preserves ratios for uniformly tiny or subnormal conductivities without overflowing an inverse. Representable logistic thermal tails are retained beyond the former cutoff of 700.

The error estimate covers AO-to-band contractions, subtraction, velocity products and moment summation. It does not bound SCF, interpolation, model-parameter or Brillouin-zone sampling error. Refine the mesh and test the relevant physical regime before interpreting a finite ratio as a material prediction. Five ionic crystal tests distinguish stationary-point mesh noise from numerically resolved activated transport; those tests do not establish experimental accuracy.

### Installed Python parameter assets

In 0.4.8, Python and ASE used the installed package's parameter directory by
default. The locator resolved paths at runtime from the package or source
layout. Explicit paths and `GXTB_PARAMS` took precedence. The current
calculation and file-inspection paths are described under
[Conventions and model limits](#conventions-and-model-limits).
