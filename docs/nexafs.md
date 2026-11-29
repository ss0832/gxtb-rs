# Localized-core K-edge absorption

The NEXAFS extension calculates dipole-allowed transitions from a localized 1s orbital on a selected carbon, nitrogen or oxygen atom into the g-xTB valence space. The ground-state SCF, Gaussian moment integrals and symmetric eigensolver run within the Rust library. The model uses a frozen valence Hamiltonian and a statically screened direct electron–hole coupling. It omits multiplet interactions, continuum states, relaxation beyond this screening, and relativistic corrections.

## Core orbital and energy origin

For a neutral first-row 1s shell, Slater assigned 0.30 screening units to the other 1s electron. The model represents the core by one normalized spherical Gaussian. Minimizing the hydrogenic energy of this Gaussian, `3α/2 − 2(Z−0.30)√(2α/π)`, gives `α = 8(Z−0.30)²/(9π)` in bohr⁻². This width determines the core overlap and transition dipoles. [Slater, Physical Review 36, 57 (1930)](https://doi.org/10.1103/PhysRev.36.57)

Absolute energy uses the lowest neutral free-atom K ionization threshold. The measured scalar values below are independent of the structures used for validation. The implementation uses eV directly and the existing g-xTB hartree conversion constant. The physical constants and references are recorded here so each input number can be checked. No molecular or crystalline peak was used to fit these values.

| Element | Threshold in eV | Measurement |
| --- | ---: | --- |
| C | 296.2 | [Bisgaard et al., Measurement of Free-Atom K-Shell Binding Energies of Light Elements](https://doi.org/10.1088/0031-8949/17/2/001) |
| N | 409.64 | [Sant'Anna et al., K-Shell X-Ray Spectroscopy of Atomic Nitrogen](https://doi.org/10.1103/PhysRevLett.107.033001) |
| O | 544.02 | [Stolte et al., The K-shell Auger decay of atomic oxygen](https://oasis.library.unlv.edu/hrc_fac_articles/41/) |

## Hamiltonian and dipoles

The ground-state SCF counts the ordinary valence electrons. The extra 1s orbital enters only the excitation calculation. For each spin, the canonical valence states satisfy `Cᵀ S C = I`. At absorber A the integral engine evaluates `gᵢ = ⟨i|c⟩` and `dᵢ = ⟨i|r−R_A|c⟩`. Removing the local core projection from all valence states leaves the metric `I−ggᵀ`. The symmetric inverse square root restores orthonormality. The transition moments are `(I−ggᵀ)^(−1/2)d`, since the centered spherical 1s orbital has zero permanent dipole. This transformation keeps the entire occupied and unoccupied manifold mutually orthogonal. The g-xTB electronic Hamiltonian acts on this orthonormalized representation with its original orbital energies.

The core-hole charge uses the screened g-xTB charge kernel of the first occupied-reference s shell on A. Its potential on a parametrized shell s is `W_s = γ₂(s,A)`. Polarization shells have no independent charge hardness. An electron on one of these shells sees the neutral-occupation-weighted average of the parametrized shell potentials on the same atom. The valence ground-state charge shift of the binding energy is `Σ_s W_s q_s`. In the original valence AO representation the screened attraction operator has matrix elements `V_ij = (W_i + W_j) S_ij / 2`. This is the symmetric Mulliken monopole approximation. The excitation Hamiltonian for an unoccupied channel is

```
H_ab = (B_atom + Σ W′_s q_s + ε_a) δ_ab
       − √(1−n_a) (Cᵀ V′ C)_ab √(1−n_b).
```

Here orbital occupations are per spin. The same vacancy factors multiply the dipoles. Each eigenvector produces a dipole vector D. For incident polarization e the dimensionless oscillator strength is `2 E |e·D|²` per spin, with E in hartree. Paired channels have a multiplicity of two. An isotropic measurement is the mean of the three Cartesian strengths. The reported relative energy starts at the lowest computed state for each site, including dipole-forbidden states. Equivalent sites add incoherently. The Gaussian envelope integrates to the sum of the discrete strengths over the full energy axis. Its width parameter is FWHM in eV.

## Boundary conditions

For a neutral periodic primitive cell, replication `N1 N2 N3` constructs a Born–von Karman supercell. The extended valence basis at supercell Γ represents the full commensurate primitive k grid with uniform weight `1/(N1 N2 N3)`. Local transition integrals include translated AO images and the Γ core normalization. Primitive k components can mix in the localized-hole potential. The normalized supercell orbitals already carry the weights for a local excitation on one primitive site. Summing that excitation over supercell replica sites would multiply the spectrum incorrectly.

The Ewald γ₂ evaluates the periodic electron–hole attraction. The cell's point-charge self-image potential is subtracted from the shell interaction before assembling the neutral excitation, `W′ = W − E_image`, with the same replacement in `V′`. In a molecule `W′ = W`. For a neutral, integer-filled periodic state this gives the two half self-image corrections of the opposite unit charges. For fractional occupation the same neutral convention cancels a common shift of `W` and `E_image` before the vacancy projection. The earlier scalar energy correction left a term `n_a E_image` in the fractional state. The remaining dependence on cell shape, hole images and the discrete conduction space needs an explicit replication study. The code reports the actual replication and its uniform k weight. The SCF and SCC convergence flag refers to the electronic calculation at that replication. Energies in a periodic cell inherit the g-xTB bulk electrostatic reference. [Makov and Payne (1995)](https://doi.org/10.1103/PhysRevB.51.4014), [Taillefumier et al. (2002)](https://doi.org/10.1103/PhysRevB.66.195107)

The mathematical image sum here applies to three-dimensional bulk crystals. A prebuilt cell-major torus with an SCF k grid uses the same primitive absorber convention as direct replication. In ASE the calculator's `kpts` selects the replication when the caller supplies no explicit mesh.

A neutral periodic CO example (1.13 Å bond, cubic 7 Å lattice) checked the two CLI routes. `--nexafs-cell 2 1 1` and `--kpoints 2 1 1` both gave weight 0.5 and took 11 SCF cycles. Across the unpolarized C spectrum on a 260–325 eV grid at 0.5 eV spacing, the maximum absolute discrepancy divided by the maximum intensity was 2.33 × 10⁻¹².

## Interfaces

Rust uses `nexafs::nexafs_spectrum` with a zero-based primitive site. The CLI, Python and ASE accept one-based absorber indices. The Rust and native Python coordinate interfaces use bohr. ASE accepts an ordinary Atoms geometry in Å.

```sh
gxtb-rs molecule.xyz --nexafs --nexafs-element C --nexafs-range 275,310 --nexafs-width 0.6
gxtb-rs crystal.xyz --nexafs --nexafs-absorber 2 --nexafs-polarization 0,0,1 --nexafs-cell 2 2 2
```

```python
result = calc.get_nexafs(atoms, element="O", polarization=[0, 0, 1], energy_range=[520, 560])
```

The `lines` output carries the site, spin channel, energy, relative energy, dipole, Cartesian strengths and selected polarization strength. The broadened intensity is in oscillator strength per eV. Standard EXAFS uses the separate scattering-table path. The std2 core-excitation method uses a different Hamiltonian and basis. Its reported accuracy is not a performance estimate for this extension. [std2 near-edge spectroscopy](https://doi.org/10.1021/acs.jpclett.5c03411)

## Independent molecular evaluation

The evaluation used all C/N/O entries for the first six geometries in the published XABOOM ordering. This small set contains eleven reference lines. The script selects the lowest intense π* manifold using its transverse polarization without consulting the reference energy. For linear molecules it aggregates degenerate states before resolving the direction. The energy origin and model parameters were fixed before computing the evaluation spectra. All eleven computations and the separate N₂ run converged. [XABOOM article](https://doi.org/10.1021/acs.jctc.0c01082) and [supporting data](https://doi.org/10.1021/acs.jctc.0c01082.s001)

| Molecule | Site | Predicted eV | Isotropic strength per predicted member |
| --- | --- | ---: | ---: |
| HCN | C | 288.087 | 0.02022 |
| HCN | N | 399.200 | 0.01715 |
| HNC | C | 286.648 | 0.02194 |
| HNC | N | 400.746 | 0.01362 |
| CO | C | 285.865 | 0.02320 |
| CO | O | 531.456 | 0.01236 |
| Ethene | C | 287.104 | 0.01784 |
| Formaldehyde | C | 286.041 | 0.02235 |
| Formaldehyde | O | 529.082 | 0.01350 |
| Nitroxyl | N | 396.244 | 0.01985 |
| Nitroxyl | O | 527.756 | 0.01479 |

| Element | Lines | Absolute energy MAE (eV) | Pairwise chemical shift MAE (eV) | Pairwise strength-order agreement |
| --- | ---: | ---: | ---: | ---: |
| C | 5 | 0.986 | 1.656 | 5/10 |
| N | 3 | 1.581 | 1.622 | 3/3 |
| O | 3 | 3.226 | 0.585 | 3/3 |

Intensities in the table refer to a single selected absorber. The published benchmark and an experiment may measure unresolved transitions from several equivalent sites. The machine-readable output also gives the sum within a degenerate group. A single transverse polarization carried half the summed strength of the linear π* doublets and all the strength of the planar out-of-plane transitions. The low O energies and weak predicted oscillator strengths limit quantitative use of this minimal core model.

The corresponding independent gas-phase peaks were 287.40 eV (CO C), 534.20 eV (CO O), and 401.10 eV (N₂ N). Absolute deviations were 1.535, 2.744, and 2.427 eV, respectively. The N₂ calculation used a 1.098 Å bond. These comparisons use an electronic vertical transition against an experimental band that has vibrational structure. [CO gas-phase measurement](https://doi.org/10.1103/PhysRevA.40.652) and [gas-phase nitrogen calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC10702182/)

## Independent bulk evaluation

The comparison used normal cubic diamond (3.567 Å), zincblende BN (3.615 Å), AA′ hexagonal BN (2.504 Å, 6.661 Å along c), and rocksalt MgO (4.212 Å). Each spectrum contains one absorber. The model uses an isotropic average and 1.5 eV Gaussian FWHM. The measured references are core-loss EELS, which probes related transitions in the dipole limit and depends on the experimental collection geometry. The comparison retains each experimental energy axis. The tabulated peak is the first resolved maximum in the specified near-edge window. It can lie above the first bright transition.

| Phase and edge | Measured peak (eV) | Γ (eV) | 2×2×2 (eV) | 3×3×2 (eV) | Last mesh change (eV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diamond C | 292.50 | 302.45 | 293.38 | 294.12 | +0.74 |
| Cubic BN N | 409.20 | 410.97 | 403.26 | 404.01 | +0.76 |
| Hexagonal BN N | 404.50 | 410.66 | 401.02 | 403.19 | +2.18 |
| MgO O | 536.50 | 547.98 | 537.23 | 533.68 | −3.55 |

The four SCFs converged on each of these three meshes. The finite 3×3×2 predictions have first-peak absolute errors of 1.62 eV for C, 3.25 eV averaged over the two N phases, and 2.82 eV for O. The measured cBN–hBN N shift is 4.70 eV and the prediction is 0.82 eV. Large changes with replication and differences in peak heights limit interpretation of single-mesh spectra. The torus sets both the separation of hole images and the commensurate k mesh.

| Phase | Measured energies (eV) and relative heights | Calculated energies (eV) and relative heights on 3×3×2 |
| --- | --- | --- |
| Diamond | 292.50 (1.00), 305.90 (0.66) | 294.12 (0.92), 298.11 (1.00), 303.60 (0.79) |
| Cubic BN | 409.20 (1.00), 424.20 (0.26) | 404.01 (0.27), 408.31 (1.00), 413.51 (0.69) |
| Hexagonal BN | 404.50 (0.33), 411.00 (1.00), 418.00 (0.95) | 403.19 (0.36), 406.59 (0.41), 412.19 (0.43) |
| MgO | 536.50 (1.00), 544.50 (0.45), 555.50 (0.72) | 533.68 (0.17), 535.48 (0.31), 538.27 (1.00) |

Heights are normalized to the largest peak in the analysis window. The table shows the first three resolved maxima above 5% of that height, separated by at least 1.5 eV. C, N and O all have errors in detailed peak order or relative intensity. At Γ and 2×2×2 the first bright manifold in all three cubic crystals has equal summed x, y, and z strengths. In hBN the same sum is polarized along the c axis on all three meshes. An anisotropic 3×3×2 mesh splits the cubic manifolds and gives the lowest component an artificial preferred axis. The EELS powder spectra supply no polarization-resolved experimental intensities.

On restoring the third grid direction to 3×3×3, all four SCFs converged. The first peaks were 292.929 eV in diamond, 404.378 eV in cBN, 403.188 eV in hBN and 533.861 eV in MgO. This gives first-peak MAEs of 0.427 eV (C), 3.067 eV (N) and 2.639 eV (O). The cBN–hBN phase shift is 1.190 eV. All three cubic systems recovered equal Cartesian first-manifold strengths, while the hBN first manifold retained its c-axis polarization. The hBN first peak changed by 0.005 eV on increasing the third dimension alone.

| Phase | Largest mesh tested | Predicted energies (eV) and relative heights | First-peak change from preceding mesh (eV) |
| --- | --- | --- | ---: |
| Diamond | 4×4×4 | 294.00 (1.00), 295.80 (0.71), 300.60 (0.78) | +1.071 from 3×3×3 |
| Cubic BN | 4×4×4 | 405.03 (0.29), 407.53 (1.00), 411.12 (0.71) | +0.656 from 3×3×3 |
| Hexagonal BN | 4×4×2 | 402.41 (0.45), 407.00 (0.86), 411.49 (0.71) | −0.781 from 3×3×2 |
| MgO | 4×4×4 | 533.87 (0.35), 536.87 (0.76), 539.57 (1.00) | +0.005 from 3×3×3 |

All four calculations in this final refinement converged electronically. Only the MgO first peak stabilized to 0.01 eV over the final refinement. Its peak heights still changed appreciably. The first-peak MAEs on the largest tested meshes were 1.498 eV (C), 3.127 eV (N) and 2.634 eV (O). The cBN–hBN chemical shift was 2.621 eV, an absolute error of 2.079 eV. Cubic isotropy and the hBN first-manifold c-axis polarization persisted. The retained mesh uncertainty in diamond and both BN phases prevents interpreting the individual peak positions at sub-eV precision.

Measured spectra were smoothed with a 0.5 eV standard deviation. The pre-edge power-law fit windows were 268–280 eV in diamond, 377–393 eV in hBN, and 505–525 eV in MgO. The cBN signal contains positive and negative pre-edge channels, so the 382–395 eV mean gives the residual background. The diamond window starts at 288 eV to exclude the 285 eV sp² grain-boundary contribution identified by the measurement authors. The independent spectra, and the originally cited studies of these edges, provide the measurement context. [EELS database methodology](https://doi.org/10.1017/S1431927616000179), [Jaouen et al., cBN EELS and XAS](https://doi.org/10.1051/mmm:1995113), [The near edge structure of cubic boron nitride](https://www.sciencedirect.com/science/article/pii/S0968432811001132), [Tait et al., diamond and MgO](https://doi.org/10.1088/0953-8984/28/19/195202).

## Reproduction

Unpack the XABOOM SI in a local validation directory. Its archive SHA-256 is `67d19615c108e40af1283bb0ad632383b8396a112768d9afd16e7f79738edea4`. The benchmark reads the coordinates and columns M and N of the `benchmark_set` sheet in place. The upstream SI carries a CC BY-NC 4.0 notice. Evaluation inputs stay external to the distributed Rust model. [Archive record](https://api.figshare.com/v2/articles/13717801)

Place the experimental EMSA spectra in a separate directory as `diamond.msa`, `cBN.msa`, `hBN.msa`, and `MgO.msa`. The deposited measurement records credit V. Serin et al., *Proceedings of the Fifth International Symposium on Diamond Materials*, pp. 126–141 (1998), for diamond and Jaouen et al. (1995) for cubic BN. They credit J. Verbeeck, S. Van Aert and G. Bertoni, *Ultramicroscopy* 106, 976–980 (2006), for hBN and G. Bertoni and J. Verbeeck for MgO. [Diamond](https://eelsdb.eu/spectra/diamond/), [cubic BN](https://eelsdb.eu/spectra/cubic-boron-nitride-2/), [hexagonal BN](https://eelsdb.eu/spectra/hexagonal-boron-nitride-2/), [MgO](https://eelsdb.eu/spectra/magnesium-oxide-2/)

```sh
python3 tools/scripts/validate_nexafs.py --binary target/release/gxtb-rs \
  --xaboom /path/to/unpacked-xaboom --eels /path/to/measured-spectra \
  --mesh 1,1,1 2,2,2 3,3,2 3,3,3
python3 tools/scripts/validate_nexafs.py --binary target/release/gxtb-rs \
  --eels /path/to/measured-spectra --materials diamond cBN MgO --mesh 4,4,4
python3 tools/scripts/validate_nexafs.py --binary target/release/gxtb-rs \
  --eels /path/to/measured-spectra --materials hBN --mesh 4,4,2
```

The validation script uses Python, NumPy and the project CLI. SHA-256 fingerprints of the measured input files were:

| File | SHA-256 |
| --- | --- |
| diamond.msa | `3c0519f98989dc007442a901dfcc9d0cc241150340ea47781feae9b3ecb4fa4a` |
| cBN.msa | `1c2618294181957ce7d9eff0fa665e4a0ec57d4885d517992423c22dd7aa5acd` |
| hBN.msa | `27e5898add81ae9036010ef2eeb3987fd2394cb037e0f7f52cc791100a95f12e` |
| MgO.msa | `8cf16726592a89cf01ef9302b625d7ec34c8c1a685e2d84ede651cf2197d2b15` |

Only the validation tool reads the external electronic-structure and experimental data. The Rust production calculation requires the g-xTB parameter directory and input geometry.

For a mesh comparison, the script now uses one absolute energy window for
each material across all mesh sizes and a fixed 0.05 eV display grid by
default. The FWHM stays at 1.5 eV unless supplied explicitly. The validation
records the lowest bright pole, the low bright poles and their Cartesian
strengths, the first-manifold polarization fractions, and integrated discrete
strength per selected absorber alongside the broadened peak heights. The
earlier tables used an onset-relative window on the calculated side.

The cubic series uses equal replication factors. For hBN, compare
`2×2×2, 3×3×2, 4×4×2, 5×5×2, 6×6×2, 7×7×2, 8×8×2, 9×9×2, 10×10×2`
for an in-plane refinement, and
`4×4×2, 4×4×3, 4×4×4` for a separate axial refinement. Each replication
changes the hole-image separation and folded valence k sampling together.
The two sources of mesh dependence cannot be isolated by a replication
series in the present implementation. A calculation at fixed hole-image
separation would require additional k sampling of the same core-hole
superlattice, with consistent complex AO overlaps, transition dipoles and k
weights.

The validation script accepts `--include-periodic-grid` to retain the full
Gaussian-broadened grid and all discrete oscillator strengths in each
converged periodic result. Use the same absolute energy grid and broadening
when comparing two stored spectra.

| hBN mesh | First bright pole (eV) | Three broadened peaks (eV, relative height) | Total discrete strength per N absorber | Peak RSS (KiB) |
| --- | ---: | --- | ---: | ---: |
| 3×3×2 | 403.164769 | 403.15 (0.359), 406.60 (0.409), 412.20 (0.431) | 0.0741140 | 87,656 |
| 4×4×2 | 402.369538 | 402.35 (0.454), 407.05 (0.864), 411.45 (0.708) | 0.0745406 | 182,724 |
| 5×5×2 | 402.684709 | 402.70 (0.558), 405.00 (0.111), 407.35 (1.000) | 0.0744985 | 386,032 |
| 6×6×2 | 402.715172 | 402.70 (0.527), 407.45 (1.000), 410.75 (0.463) | 0.0745319 | 790,164 |
| 7×7×2 | 402.735378 | 402.75 (0.506), 407.60 (1.000), 410.65 (0.366) | 0.0745334 | 1,407,320 |
| 8×8×2 | 402.759169 | 402.75 (0.501), 407.60 (1.000), 409.35 (0.374) | 0.0745340 | 2,309,160 |
| 9×9×2 | 402.769378 | 402.75 (0.497), 407.60 (1.000), 412.90 (0.365) | 0.0745350 | 3,619,536 |
| 10×10×2 | 402.777874 | 402.80 (0.496), 407.60 (1.000), 409.30 (0.362) | 0.0745353 | 5,058,404 |

All eight tabulated meshes use the same absolute 396–422 eV peak window and
have converged SCF references. The first allowed manifold has c-axis
polarization at all sizes. The first pole rises by 0.02021, 0.02379, 0.01021
and 0.00850 eV across the last four refinements. The strongest broadened
maximum remains at 407.60 eV from 7×7×2 onward. The first maximum moves by
one 0.05 eV grid step at 10×10×2. The third selected maximum appears at
410.65, 409.35, 412.90 and 409.30 eV on these four meshes. This column
orders selected local maxima by energy. It does not follow individual
transitions between meshes. The first and strongest maxima of the
800-atom cell lie 1.70 and 3.40 eV below the measured maxima. The total
discrete strength per absorber increases by 0.00049% at the last step.
The 800-atom cell took 2,855 s with two Rayon threads alongside other
validation jobs. Its SCF residual is `3.7904e-8`.

The 9×9×2 and 10×10×2 spectra were compared at all 521 points from 396 to
422 eV on the same 0.05 eV grid with 1.5 eV FWHM. The integrated relative
L² difference uses the 9×9×2 spectrum as the reference. The isotropic window integral
decreases from 0.06805768 to 0.06709168 per absorber, and its centroid shifts
by −0.15550 eV. The in-plane shape remains sensitive to cell size.

| Polarization | Maximum absolute difference (oscillator strength per eV) | Relative L² difference | Centroid shift (eV) |
| --- | ---: | ---: | ---: |
| Isotropic | 0.00216242 | 19.38% | −0.15550 |
| x | 0.00324428 | 21.42% | −0.16256 |
| y | 0.00324428 | 21.42% | −0.16256 |
| c | 0.00036047 | 2.68% | +0.00357 |

| hBN axial mesh | First bright pole (eV) | Three broadened peaks (eV, relative height) | Total discrete strength per N absorber | Peak RSS (KiB) |
| --- | ---: | --- | ---: | ---: |
| 4×4×2 | 402.369538 | 402.35 (0.454), 407.05 (0.864), 411.45 (0.708) | 0.0745406 | 182,724 |
| 4×4×3 | 402.369827 | 402.35 (0.454), 407.05 (0.863), 411.45 (0.708) | 0.0745405 | 354,304 |
| 4×4×4 | 402.370330 | 402.35 (0.454), 407.05 (0.863), 411.45 (0.709) | 0.0745405 | 638,924 |

The same 396–422 eV window and 1.5 eV FWHM apply to the axial series.
The first pole shifts by +0.000289 eV and +0.000503 eV. The sampled peak
positions stay the same and the first bright manifold stays c-polarized.
The maximum residual of the two new SCFs is 7.85 × 10⁻⁸. The small axial
dependence holds for the four-cell in-plane mesh. The in-plane peak
positions still require their own convergence check.

For diamond at 2×2×2, the first allowed multiplets of the two equivalent
C absorbers agree to 4.55 × 10⁻¹³ eV. They give dimensionless strength of
0.03427790682804 per Cartesian direction and absorber, with uniform folded
k weight 1/8.

| Diamond mesh | First bright pole (eV) | Three broadened peaks (eV, relative height) | Total discrete strength per C absorber | Peak RSS (KiB) |
| --- | ---: | --- | ---: | ---: |
| 3×3×3 | 292.941367 | 292.95 (0.889), 296.65 (0.689), 298.50 (0.870) | 0.0938799 | 63,740 |
| 4×4×4 | 293.970930 | 294.00 (1.000), 295.80 (0.707), 300.60 (0.782) | 0.0944419 | 170,088 |
| 5×5×5 | 294.450093 | 294.45 (1.000), 296.70 (0.596), 300.05 (0.454) | 0.0946063 | 581,424 |
| 6×6×6 | 294.624589 | 294.65 (1.000), 299.85 (0.341), 303.00 (0.192) | 0.0946523 | 1,619,200 |
| 7×7×7 | 294.748865 | 294.75 (1.000), 297.05 (0.334), 300.40 (0.266) | 0.0946661 | 3,648,084 |
| 8×8×8 | 294.800913 | 294.80 (1.000), 297.00 (0.310), 300.10 (0.253) | 0.0946707 | 7,541,332 |

These meshes use the same 288–312 eV window, 0.05 eV spacing and
1.5 eV FWHM. All reference SCFs converged. The lowest bright multiplet
remains isotropic. The first broadened peak increases successively by
1.05 eV, 0.45 eV, 0.20 eV, 0.10 eV and 0.05 eV. The latest pole moves by
0.05205 eV. In the 1,024-atom cell the first calculated maximum is 2.298 eV
above the measured maximum at 292.501648 eV. The last cell increases the
total discrete strength by 0.00479%, while the third broadened peak
moves by 0.30 eV. The reference SCF residual is `2.61e-7`. The
`8×8×8` run took 5,092.57 s including a recorded 209 s pause, with
two Rayon threads. The spectrum retains finite-size dependence.
[Experimental diamond EELS](https://eelsdb.eu/spectra/diamond/)

| Cubic BN mesh | First bright pole (eV) | Three broadened peaks (eV, relative height) | Total discrete strength per N absorber | Peak RSS (KiB) |
| --- | ---: | --- | ---: | ---: |
| 3×3×3 | 404.184549 | 404.35 (0.346), 407.95 (1.000), 411.70 (0.794) | 0.0707259 | 63,640 |
| 4×4×4 | 404.951181 | 405.00 (0.294), 407.55 (1.000), 411.10 (0.715) | 0.0713688 | 175,896 |
| 5×5×5 | 405.413625 | 405.55 (0.472), 407.60 (1.000), 410.50 (0.668) | 0.0715177 | 584,800 |
| 6×6×6 | 405.649651 | 405.80 (0.625), 407.70 (1.000), 409.90 (0.552) | 0.0715513 | 1,655,196 |
| 7×7×7 | 405.760976 | 405.85 (0.742), 407.80 (1.000), 411.15 (0.442) | 0.0715598 | 3,984,892 |
| 8×8×8 | 405.812290 | 405.90 (0.783), 407.90 (1.000), 411.25 (0.470) | 0.0715622 | 7,446,944 |

The 398–425 eV window, 0.05 eV spacing and 1.5 eV FWHM are fixed
throughout this series. All reference SCFs converged. The lowest bright
multiplet remains isotropic. The first bright pole moves by 0.111325 eV
at 7×7×7 and by 0.051314 eV at 8×8×8. The last step shifts the three
broadened maxima by +0.05, +0.10 and +0.10 eV, and increases the total
discrete strength by 0.00337%. The measured first and strongest peak is at
409.20 eV, 3.30 eV above the calculated first maximum and 1.30 eV above the
calculated strongest peak of the largest spectrum. The 1,024-atom
reference SCF residual is `1.482e-7`. This cell took 7,050 s with two
Rayon threads alongside other validation jobs. The relative peak heights
remain sensitive to cell size.
[Experimental cubic BN EELS](https://eelsdb.eu/spectra/cubic-boron-nitride-2/)

On the 4×4×4 cubic BN cell, the explicit supercell and the folded Bloch
input both converge in seven SCF iterations. Across the two spectra, all
256 pole energies match at the CLI's eight-decimal eV precision. The
largest difference in the summed Cartesian strength of 108 multiplets
is `5.0e-13`. Across 621 broadened points from 396 to 427 eV, the
maximum difference divided by the largest intensity is `6.75e-11`.
An isolated two-thread Rust run of the NEXAFS API uses 164,772 KiB for
the explicit supercell and 165,716 KiB for the Bloch input. It takes
166.02 s and 184.43 s, respectively, with over 99% of the time in the
ground-state SCF construction for both routes.

As a control for the neutral Ewald convention, a periodic CO molecule with
a 2.14 bohr bond in a 12 bohr cubic lattice gave the same three C poles at
zero temperature before and after the change, to 0.00000001 eV at the CLI's
output precision. The same structure at 60,000 K gave eight transitions
with a maximum pole change of 6.40912173 eV. This hot calculation exercises
the vacancy-dependent Ewald term under fractional occupations.

