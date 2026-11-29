# Scalar effective cores for ionic attachment

The unchanged `qvszp/ecpq` is the file `q-vSZP_basis/ecpq` from commit
`f4c55d0aa8549bbb5afc7c264c3914f09ca223f7` of the Grimme group’s qvSZP
distribution. Its SHA-256 is
`ebe39d9a8cd8d33f91cc209b51b95a3db32aed4f4e3c027113b555fba5b497e6`.
The upstream GPLv3 text is preserved in `qvszp/LICENSE` (SHA-256
`3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`).
The published collection includes previously developed ECPs. The q-vSZP
paper describes the construction and identifies its original ECP sources.
[Upstream source and license](https://github.com/grimme-lab/qvSZP/tree/f4c55d0aa8549bbb5afc7c264c3914f09ca223f7)
and [q-vSZP paper](https://doi.org/10.1063/5.0172373).

In atomic units the residual point attraction equals `-(Z-ncore)/r`.
The upper angular momentum designates the local potential. A channel
labelled `s-d`, for example, gives the s-channel difference from the
local d potential. Each triple is coefficient, radial power n and exponent
in `coefficient * r^(n-2) * exp(-exponent*r²)`. Spin-orbit terms are outside
this scalar data set. H and He use their bare nuclear charges. Li–Ne retain
the variational all-electron 1s² cores described in the model documentation.

| Elements | g-xTB implicit electrons | ECP electrons | Additional frozen occupied shells |
| --- | ---: | ---: | --- |
| Na–Ar | 10 | 10 | None |
| K–Cu | 18 | 18 | None |
| Zn–Kr | 28 | 28 | None |
| Rb–Ag | 36 | 36 | None |
| Cd–Xe | 46 | 46 | None |
| Cs–La | 54 | 54 | None |
| Ce–Lu | 54 | 28 | 4s, 4p, 4d, 5s, 5p |
| Hf–Au | 68 | 68 | None |
| Hg–Rn | 78 | 78 | None |
| Fr–Ra | 86 | 78 | 6s, 6p |
| Ac–Lr | 86 | 60 | 5s, 5p, 5d, 6s, 6p |

`semicore.tsv` contains project-generated finite-basis atomic RHF results for
the 31 elements requiring explicit semicore orbitals. The calculation uses
the same scalar ECP as the attachment operator and the filled shells in the
table. The first four columns give atomic number, angular momentum, total
closed-core RHF energy in hartree and spatial orbital eigenvalue in hartree.
The remaining pairs are normalized Gaussian exponents in bohr⁻² and
contraction coefficients. For each occupied radial function the complete
set of 2l+1 angular functions participates in the molecular determinant.
All electrons outside the ECP enter Coulomb, exchange, spin counting and
occupied-space projection exactly once. No numerical quantities in the
standard g-xTB parameter store are modified.

Regeneration reproduced SHA-256
`1d3a3164bc81a17bb8087035fb43be23152db3058d0021befbd02e7bf92ea586`.
For each closed core the generator explicitly checks the occupied-to-virtual
block of the converged Fock matrix in the MO basis. Its maximum absolute
entry must be below 10⁻⁷ hartree.

The finite radial basis matters most for the contracted deep shells. When
refining from 19 to 23 primitives per angular momentum at fixed end
exponents, the largest occupied eigenvalue changes (hartree) were
2.43 × 10⁻⁷ for Fr, 1.04 × 10⁻⁷ for Ra, 3.28 × 10⁻⁵ for Ce,
1.45 × 10⁻⁴ for U and 4.47 × 10⁻³ for Yb. For Lr the change from 15
to 19 was 2.71 × 10⁻² hartree. The legacy 23-primitive calculation
subtracted two AO total energies near −905 hartree and oscillated at
about 10⁻⁹ hartree even as its orbital gradient approached 10⁻⁸ hartree.
The smallest radial overlap eigenvalue is 1.14248 × 10⁻⁸. Both the
ill-conditioned AO density contraction and cancellation in successive
absolute energies affect the stopping tests. These values describe discretization of the
frozen atomic core. Excitation energies also depend on the separate
molecular attachment space. Examples with successive diffuse basis
sizes are in [the effective-core validation](../../docs/ionic-effective-cores.md).

The native radial SCF contracts the magnetic sublevels into radial
Coulomb–exchange matrices before solving in canonical orthonormal
coordinates. The exact quadratic HF energy step is
`Σ_l (2l+1) Tr[(F_l,new+F_l,old)(P_l,new−P_l,old)]/2`.
The original 2 × 10⁻¹² hartree energy-step and 5 × 10⁻⁹ hartree
orbital-gradient tests apply together. The gradient norm includes
every occupied–virtual component across all magnetic sublevels.
The native 23-primitive Lr reference converged after eight cycles at
−905.111895176310 hartree, energy step 1.71234 × 10⁻¹³ hartree, and
orbital-gradient norm 4.81650 × 10⁻⁹ hartree. An independent
orthogonal radial contraction of PySCF 2.15.1 integrals gives
−905.111895175728 hartree, within 5.82 × 10⁻¹⁰ hartree. It reached the
same stopping thresholds in nine iterations.
[Roothaan RHF](https://doi.org/10.1103/RevModPhys.23.69),
[Pulay DIIS](https://doi.org/10.1016/0009-2614(80)80396-4).

The native Lr convergence histories below use hartree for both the
signed energy step and the full orbital-gradient norm.

| Iteration | 23 energy step | 23 gradient | 27 energy step | 27 gradient |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −1.0823 × 10¹ | 7.9856 | −1.0617 × 10¹ | 8.3339 |
| 2 | −6.8362 | 3.6520 × 10⁻¹ | −7.3937 | 3.7671 × 10⁻¹ |
| 3 | −9.9668 × 10⁻³ | 4.1397 × 10⁻² | −1.0578 × 10⁻² | 4.2890 × 10⁻² |
| 4 | −2.0855 × 10⁻⁴ | 2.1120 × 10⁻³ | −2.2404 × 10⁻⁴ | 2.3051 × 10⁻³ |
| 5 | −6.3330 × 10⁻⁷ | 5.8581 × 10⁻⁵ | −7.5648 × 10⁻⁷ | 6.8052 × 10⁻⁵ |
| 6 | −3.8255 × 10⁻¹⁰ | 7.6494 × 10⁻⁶ | −5.1536 × 10⁻¹⁰ | 9.1406 × 10⁻⁶ |
| 7 | −7.5593 × 10⁻¹² | 1.1076 × 10⁻⁷ | −9.4362 × 10⁻¹² | 1.3303 × 10⁻⁷ |
| 8 | 1.7123 × 10⁻¹³ | 4.8165 × 10⁻⁹ | 2.1772 × 10⁻¹³ | 5.7911 × 10⁻⁹ |
| 9 | | | 5.1334 × 10⁻¹⁵ | 5.0456 × 10⁻¹¹ |

To regenerate an atom's supplemental core with native integrals:

```sh
cargo run --offline --release --example ionic_semicore -- 23 103 > semicore_Lr_23.tsv
```

The native example prints the orbitals on standard output and the full
convergence history on standard error. The input mesh is geometric
from 160 to 0.025 bohr⁻², independent of the element. The shipped
nineteen-primitive table also has an optional PySCF 2.15.1 reproduction.
Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, then run
`python tools/generate_ionic_semicore.py data/ionic_core/semicore.tsv`.
The optional `--radial-size` changes this numerical basis for convergence
comparisons. The generator checks the original ECP hash before running.
The Rust library reads the two embedded local inputs without a Python
runtime dependency. The matrix oracle can be regenerated with
`python tools/reference_ionic_ecp.py`. [PySCF](https://doi.org/10.1063/5.0006074)

## Two-component atomic potentials

`spin_orbit.tsv` transcribes the spin-orbit coefficients for Fr and Ra
from `pyscf/gto/basis/soecp/ECPDS78MDFSO.dat` and for Lr from
`pyscf/gto/basis/soecp/ECPDS60MWBSO.dat` in the Apache-2.0 PySCF
2.15.1 distribution. The original files give the DIRAC library provenance
and the research references. The SHA-256 digests of the upstream files
are respectively
`ba9cb575098f23c4db81f4eb0f863d81cd854fceb70e63ce0f42f2fa78caad68`
and `87296055a722426d16e8d9fa672149b8358b9b7120ec282e74bcb36080c4168a`.
The embedded TSV has SHA-256
`860ebc41cfd9d2fad81a9e107ad57d25aef767c2f4dd8fae57a14b5772388533`.
The corresponding scalar coefficients agree with q-vSZP at its published
rounding. The scalar q-vSZP table supplies all scalar components.
[PySCF source](https://github.com/pyscf/pyscf/tree/v2.15.1/pyscf/gto/basis/soecp),
[Apache-2.0 text](../../third_party/licenses/axtb-0.2.0/APACHE-2.0.txt).

The columns give atomic number, angular momentum, integer radial power
`n`, primitive exponent in bohr⁻², and the coefficient of
`r^(n−2) exp(−exponent*r²) L·S` in atomic units. The Pauli matrix is twice
the spin operator. The native radial eigenproblem uses the spin operator.
Fr and Ra replace 78 electrons. The Lr potential replaces 60.
[Fr](https://doi.org/10.1063/1.1856451),
[Ra](https://doi.org/10.1063/1.2148945),
[Lr core](https://doi.org/10.1063/1.466847),
[Lr basis](https://doi.org/10.1016/j.theochem.2003.12.015).

