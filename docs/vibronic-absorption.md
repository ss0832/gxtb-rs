# Molecular vibronic absorption

## Physical model and numerical checks

G. Herzberg and E. Teller, *Zeitschrift für Physikalische Chemie* **21B**, 410–446 (1933), derived the vibronic contribution of a nuclear-coordinate-dependent electronic transition moment. E. V. Doktorov, I. A. Malkin and V. I. Man'ko, *Journal of Molecular Spectroscopy* **64**, 302–326 (1977), gave the multidimensional harmonic overlap in terms of Hermite polynomials of twice the number of modes. These are the sources for the transition-moment expansion and the harmonic generating function. [Herzberg and Teller](https://doi.org/10.1515/zpch-1933-2136) · [Doktorov, Malkin and Man'ko](https://doi.org/10.1016/0022-2852(77)90269-7).

The implementation differentiates its own g-xTB TDA amplitudes and AO dipole operators. It evaluates the first-order coordinate insertion by differentiating the joint initial/final Gaussian generating function. This fixes the phase convention and enforces coherent interference of the constant and linear amplitudes. The single-root validity check compares the adjacent energy gap with the sum of two Ritz residual bounds and a floating-point margin. This numerical rule and the associated scope belong to this implementation.

Independent checks in `tests/vibronic_absorption.rs` use harmonic-oscillator ladder matrix elements, direct real-space integration of rotated and displaced two-dimensional oscillator wavefunctions, and finite displacements of distorted water along each of its three normal modes. For water, the largest error over nine signed dipole slopes at steps 0.001, 0.0005 and 0.00025 √amu·bohr was 2.473×10⁻⁵, 6.182×10⁻⁶ and 1.546×10⁻⁶, respectively. The two finer steps gave a Richardson error of 4.54×10⁻¹¹. The real-space check compares 36 overlap amplitudes and 108 dipole components, including sign.

## Public inputs and outputs

The Rust function `vibronic::molecular_vibronic_absorption` takes a ground geometry, an excited geometry and an absolute 0–0 wavenumber in cm⁻¹. Its two analytic Hessians determine the modes of the harmonic surfaces. Equilibrium geometries give the adiabatic harmonic model. With supplied nonequilibrium geometries, the result describes harmonic expansions at those points. Native Python coordinates are in bohr. ASE coordinates are in ångström.

The default electronic transition moment is constant across the band. Setting `herzberg_teller=True` adds its analytic Cartesian gradient, projected on the retained ground-state normal modes. The gradient units are electric-dipole atomic units per √amu·bohr. The present molecular gradient covers the lowest isolated closed-shell TDA singlet. A degenerate electronic root requires coupled electronic surfaces and an explicit choice of basis for their dipole matrix.

For ground and excited vibrational occupations `n` and `m`, the signed transition moment is

```text
M_nm = μ₀ ⟨n|m⟩ + Σᵢ (∂μ/∂Qᵢ)₀ ⟨n|Qᵢ|m⟩ .
ν_nm = ν₀₀ + Σⱼ mⱼ νₑⱼ − Σᵢ nᵢ νgᵢ .
f_nm = (2/3) (hc ν_nm / E_h) |M_nm|² .
```

All three Cartesian components contribute to the isotropic oscillator strength. The signs of the two amplitudes determine their interference. Electronic eigenvector phase can reverse all dipoles simultaneously. The line strength is invariant. Positive wavenumbers are included in absorption. `integrated_cross_section_cm` is the integral over wavenumber of the molecular absorption cross section. For each line it equals `π rₑ pₙ f_nm`, in cm/molecule. The optional Gaussian curve has unit area per line shape, width given as a **standard deviation** in cm⁻¹ and cross section in cm²/molecule. [NIST classical electron radius](https://physics.nist.gov/cgi-bin/cuu/Value?re) and [NIST spectral line strengths](https://www.nist.gov/pml/wavenumbers-calibration-ir-spectrometers/wavenumbers-calibration-ir-spectrometers-description).

The numerical cross-section constant uses the 2022 CODATA classical electron radius, 2.8179403205×10⁻¹³ cm. Integrating over wavenumber gives the area πrₑpₙfₙₘ in cm per molecule. Integration over frequency in Hz carries an additional factor of the speed of light in cm/s. [CODATA 2022, *Rev. Mod. Phys.* **97**, 025002 (2025)](https://doi.org/10.1103/RevModPhys.97.025002).

At finite temperature, each initial level uses its Boltzmann population from the full partition function of the retained harmonic modes. `retained_population` measures the fraction included by both initial occupation cutoffs. `captured_overlap_probability` sums the population-weighted squared overlaps over retained initial and final states. Increase the cutoffs until both measures and the line areas of interest converge. The program counts each initial and final occupation space before enumeration and rejects a space with more than one million occupations. Reduce the per-mode or total quantum cutoff if either space exceeds the limit.

```python
import numpy as np
from gxtb_rs import gxtb_native

numbers = np.array([1, 1])
ground = np.array([[0.0, 0.0, -0.70], [0.0, 0.0, 0.70]])
excited = np.array([[0.0, 0.0, -0.76], [0.0, 0.0, 0.76]])
band = gxtb_native.vibronic_absorption(
    numbers, ground, excited, 80000.0,
    temperature_kelvin=600.0, herzberg_teller=True,
    grid_cm=np.linspace(76000.0, 89000.0, 261), broadening_cm=100.0,
)
```

Python root indices start at one. `state` selects the electronic transition at the ground geometry and `excited_state` selects the Hessian root at the excited geometry. The latter defaults to `state`. Pass `n_states` large enough to include both selected roots. ASE provides `calc.get_vibronic_absorption(excited_atoms, origin_cm, atoms=ground_atoms, ...)`. The returned report includes convergence, residuals and warnings of the electronic and vibrational solves.

On the CLI, use `--td N --opt-excited K --vibronic-absorption band.dat`. With `--opt`, both geometry optimizations and both analytic Hessians must converge before the CLI can compute an absolute origin. The calculated origin is the adiabatic electronic gap plus the harmonic zero-point energy difference. A supplied `--vibronic-origin CM` defines the absolute axis directly. The spectrum file carries the convergence status of its calculated surfaces. If either optimized energy or the zero-point difference is unavailable, `--fc-spectrum` can still report a relative progression where the harmonic analysis is defined. `--herzberg-teller`, `--vibronic-temperature K`, `--vibronic-initial-quanta N` and `--vibronic-initial-total N` control the transition moment and the initial ensemble. The final occupation cutoffs and Gaussian width use `--fc-max-quanta`, `--fc-max-total` and `--fc-broadening`. Pass `--vibronic-grid MIN MAX STEP` to append a cross-section grid. The program reuses the two Hessians, the followed excited root and the input-geometry electronic transition dipole when both `--fc-spectrum` and `--vibronic-absorption` are selected.

The equilibrium geometries and separate harmonic expansions follow the adiabatic framework in [Santoro et al., J. Chem. Phys. 126, 184102 (2007)](https://doi.org/10.1063/1.2721539).
