// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Complete command-line option reference.

pub(super) fn print_usage() {
    eprintln!(
        "\
Usage:
  gxtb-rs [options] molecule.xyz
  gxtb-rs --response-diagnostic REQUEST.toml
input: [--params PATH] [--charge INT] [--multiplicity INT|--uhf INT] [--unrestricted] [--set-param NAME[IDX]=VALUE]... [--scale-term NAME=FACTOR]... [--angstrom|--bohr] [--pbc T|F T|F T|F] [--kpoints N1 N2 N3]
scf: [--scf-verbose] [--static-state] [--scf-max-cycles N] [--scf-energy-tol X] [--scf-density-tol X] [--scf-residual-tol X] [--mixer hybrid|legacy|cdiis|adiis|gdm|soscf|adiis-cdiis-soscf|adiis-gdm] [--etemp KELVIN] [--alpb SOLVENT|--cpcmx SOLVENT|eps:VALUE [--cpcmx-mode scf|post-scf|electrostatic]]
opt: [--opt [--opt-output PATH] [--opt-traj PATH]] [--opt-max-iterations N] [--stress] [--cell-opt [--cell-opt-fmax X] [--cell-opt-smax X]]
ground-state response: [--hessian|--hessian-analytic|--hessian-numerical] [--hessian-save PATH] [--multipole-rank N] [--polarizability] [--ir] [--raman] [--diffuse [--diffuse-memory-limit MIB]] [--vcd [--vcd-spectrum PATH]] [--ecd-spectrum PATH] [--ir-spectrum PATH] [--raman-spectrum PATH] [--vib-broadening CM] [--vib-step X] [--apt-save PATH] [--dalphadr-save PATH] [--alpha-omega W1[,W2,...] [--alpha-damping G]] [--lanczos-spectrum PATH [--lanczos-range FROM TO STEP] [--lanczos-width G] [--lanczos-vectors N] [--lanczos-tolerance X]] [--time-odd-exchange] [--gamma [--gamma-process static|thg|kerr|dc-kerr] [--gamma-omega W] [--gamma-damping G]] [--beta [--beta-process static|shg|eope|or|sfg|dfg] [--beta-omega W[,W2]] [--beta-damping G]] [--hyper-raman]
high-order derivatives: [--mixed-derivatives SLOTS] [--cubic-fc N1 N2 N3 --cubic-fc-save PATH [--cubic-fc-route analytic|hessian-differences [--cubic-fc-step X]]] [--quartic-fc N1 N2 N3 --quartic-fc-save PATH [--quartic-fc-route analytic|hessian-differences [--quartic-fc-step X]]]
excited states: [--td N [--td-full] [--td-triplet] [--td-tol X] [--time-odd-exchange] [--diffuse [--excitation-shifts PATH] [--shift-derivatives-save PATH]] [--td-state K] [--td-hessian K] [--td-ecd] [--td-spectrum PATH] [--td-broadening EV]] [--opt-excited K] [--roks [--roks-hessian] [--roks-stress]] [--mrsf N [--mrsf-state S<k>|T<k>] [--mrsf-kernel covariant|exchange] [--mrsf-coupling mrsf|ci] [--mrsf-hessian S<k>|T<k>]]
noncollinear spin (molecular or periodic): [--gks | --gks-gradient | --gks-hessian] [--gks-spin X,Y,Z,ANGLE_DEGREES for each atom] [--gks-spin-weights] [--gks-stress] [--gks-follow-instabilities]
  [--etemp K] [--gks-soc --soc-zeta PATH | --gks-soc --soc-model unscreened-hydrogenic]
periodic response: [--elastic [--elastic-fd] [--elastic-relax-ions] [--elastic-strain-step X]] [--toec [--toec-route analytic|stress-differences] [--toec-save PATH]] [--foec [--foec-route analytic|stress-differences] [--foec-save PATH]] [--toec-step X] [--phonons N1 N2 N3 [--phonons-save PATH] [--phonons-vectors-save PATH] [--phonons-band PATH [--phonons-band-points N] [--phonons-band-save PATH] [--nac report|replace:FILE|approx-mulliken] [--nac-epsilon X]]] [--gruneisen N1 N2 N3 [--gruneisen-bulk-modulus B_GPA]] [--phonon-thermo N1 N2 N3 [--phonon-thermo-exclude-imaginary]] [--elastic-moduli] [--crystal-ir N1 N2 N3 --crystal-ir-epsilon X --crystal-ir-damping X [--crystal-ir-save PATH] [--crystal-ir-points N] [--crystal-ir-stop X] [--crystal-ir-born model|dfpt]] [--elph N1 N2 N3 --elph-smearing X --elph-phonon-smearing X --elph-mu-star X [--elph-q-mesh N1 N2 N3] [--elph-smearing-ladder S1,..,Sn] [--elph-points N] [--elph-acoustic-cutoff X] [--elph-save PATH]] [--electrostriction N1 N2 N3 [--electrostriction-route strain-differences|analytic] [--electrostriction-step X] [--electrostriction-columns xx,yy,zz,yz,xz,xy] [--electrostriction-rotation-probe yz|xz|xy]] [--piezo-higher N1 N2 N3 [--piezo-higher-route strain-differences|analytic] [--piezo-higher-inner-step X] [--piezo-higher-outer-step X] [--piezo-higher-columns xx,yy,zz,yz,xz,xy] [--piezo-higher-directions xx,yy,zz,yz,xz,xy] [--piezo-higher-relax-ions]] [--qha N1 N2 N3 [--qha-scales S1,..,S5] [--qha-temperatures T1,..,Tn] [--qha-form birch-murnaghan|vinet]] [--christoffel [--christoffel-fd] [--christoffel-grid N] [--christoffel-direction X,Y,Z] [--christoffel-strain E1,..,E6]] [--eos] [--static-dielectric N1 N2 N3 --static-dielectric-epsilon X] [--dielectric-tensor N1 N2 N3 [--dielectric-tensor-save PATH]] [--quantum-metric N1 N2 N3 [--quantum-metric-save PATH]] [--periodic-beta N1 N2 N3] [--periodic-raman N1 N2 N3 [--periodic-raman-modes]] [--dielectric-q N1 N2 N3 --dielectric-q-point Q1,Q2,Q3] [--born-charges N1 N2 N3 [--born-charges-source model|dfpt] [--born-charges-save PATH]] [--berry-polarization N1 N2 N3 [--berry-polarization-save PATH]] [--piezo N1 N2 N3 [--piezo-step X] [--piezo-columns xx,yy,zz,yz,xz,xy] [--piezo-relax-ions] [--piezo-strain-charge] [--piezo-save PATH]] [--quantum-hall N1 N2 N3 (--quantum-hall-flux P/Q | --quantum-hall-field B) [--quantum-hall-spin alpha|beta] [--quantum-hall-plane A B] [--quantum-hall-max-q Q] [--quantum-hall-mesh M] [--quantum-hall-save PATH]] [--effective-mass N1 N2 N3 [--effective-mass-k K1,K2,K3] [--effective-mass-tolerance T] [--effective-mass-spin alpha|beta] [--effective-mass-save PATH]] [--wannier-flow N1 N2 N3 [--wannier-flow-axes A B] [--wannier-flow-loop L] [--wannier-flow-points P] [--wannier-flow-offset O] [--wannier-flow-spin alpha|beta] [--wannier-flow-save PATH]] [--transport N1 N2 N3 --transport-temperature T1[,T2,...] [--transport-mesh M] [--transport-doping D | --transport-mu MU] [--transport-save PATH]] [--berry-dipole N1 N2 N3 --berry-dipole-temperature T [--berry-dipole-mesh M] [--berry-dipole-doping D | --berry-dipole-mu MU] [--berry-dipole-unshifted]]
magnetic/spin: [--hyperfine] [--magnetizability] [--magnetizability-gradient] [--hypermagnetizability] [--cotton-mouton [--cotton-mouton-temperature T]] [--mcd] [--td-ecd-giao] [--magnon] [--spin-orbit (--soc-zeta PATH | --soc-model NAME)] [--g-tensor] [--magnetoelectric] [--moke W1[,W2,...]] [--spinor-alpha W1[,W2,...]] [--heisenberg A:B [--heisenberg-unpaired NA,NB]] [--optical-activity W1[,W2,...] [--optical-activity-origin X,Y,Z]] [--roa W] [--spin-spiral F1,F2,F3 --spiral-factors N1 N2 N3 [--spiral-cone DEG] [--dmi]] [--anisotropy AXES] [--spin-susceptibility] [--pauli-susceptibility] [--spin-couplings] [--nmr-shielding] [--j-couplings] [--keep-degenerate-state] [--saddle-check transition-metals|all|off] [--descend-saddle] [--stab] [--stab-follow | --stab-follow-external [--stab-max-descents N]] [--nmr-shielding [--nmr-spectrum PATH] [--nmr-broadening PPM] [--nmr-reference EL=SIGMA_PPM]...]
vibronic / anharmonic intensities: [--anharm-intensities [--anharm-intensities-raman] [--anharm-intensities-mu3]] [--fc-spectrum PATH [--fc-max-quanta N] [--fc-max-total N] [--fc-broadening CM]] [--vibronic-absorption PATH]
periodic optical drive: [--floquet OMEGA,FIELD] [--floquet-polarization X,Y,Z] [--floquet-cutoff M] [--floquet-harmonics N] [--floquet-phase RAD] [--floquet-ramp-steps N]
near-edge absorption: [--nexafs [--nexafs-absorber N] [--nexafs-element C|N|O] [--nexafs-polarization X,Y,Z] [--nexafs-range MIN,MAX] [--nexafs-width EV] [--nexafs-step EV] [--nexafs-cell N1 N2 N3] [--nexafs-save FILE]]
x-ray absorption: [--xanes (always refuses: no core basis)] [--exafs --exafs-absorber N --exafs-s02 X --exafs-mfp ANGSTROM --exafs-scattering FILE [--exafs-save PATH] [--exafs-rpath X] [--exafs-krange KMIN,KMAX,KSTEP] [--exafs-kweight N] [--exafs-window X] [--exafs-temperature K] [--exafs-sigma2 S1,S2,... | --exafs-qgrid N1 N2 N3]]
output: [--orbitals] [--orbitals-save PATH] [--molden PATH] [--response-save PREFIX]
Defaults:
  --angstrom
  generated SCF path enabled
  --static-state     turn the generated SCF OFF: ONE non-self-consistent pass at
                     the NEUTRAL reference state. There is no SCC iteration, no
                     converged density, no orbital analysis and no SCF state, so
                     everything downstream of the SCF is REFUSED rather than
                     ignored — every property and export flag, every flag that
                     configures the solve (--scf-*, --mixer, --etemp,
                     --alpb/--cpcmx*, --kpoints*, --nn, --dc*, --efield,
                     --bfield*), a periodic input, and any charge or spin state
                     other than the neutral singlet. Use it to read the
                     reference-state energy, not as a faster SCF
  --hessian          Hessian + harmonic frequencies. ANALYTIC by default (the
                     fully-analytic relaxed Hessian, one SCF) — same as
                     --hessian-analytic
  --hessian-analytic fully-analytic relaxed Hessian (one SCF) + frequencies
  --hessian-numerical
                     central FD of the analytic gradient (2*3N SCF); the
                     reference method
  --hessian-save PATH save the raw Cartesian Hessian (3N x 3N, Eh/bohr^2 text; numpy
                     np.loadtxt) so modes/thermochemistry can be post-processed
                     without recomputing -- pair with --hessian or --hessian-analytic
  --td N             N lowest excited states (linear-response TD-g-xTB, TDA;
                     closed shell: spin-adapted, open shell: UHF-TDA).
                     Energies are the exact adiabatic response of the ground-state
                     parameterization -- treat absolute values as qualitative
  --td-full          full RPA (Casida) instead of TDA
  --td-triplet       triplet excitations (closed-shell reference only; the
                      plural alias --td-triplets is also accepted)
  --td-tol X         Davidson residual threshold (default 1e-6)
  --time-odd-exchange
                     with --td: keep the whole electron-hole attraction. The
                     default lets the exchange act on the symmetric part of
                     the transition density alone, so TDA holds one half of
                     the attraction. TDA and RPA, closed and open shells,
                     excitation energies and strengths. These are likely
                     wrong (not compared with reference data); each run
                     warns. Off by default.
   --td-state K       also compute the ANALYTIC excited-state gradient of state K
                      (1-based): singlets, triplets and open shells, TDA and
                      RPA, of a molecule or a cell
   --td-hessian K     also compute the ANALYTIC excited-state Hessian d2E/dR2 of
                      state K (1-based) with its projected excited-state
                      frequencies, for every isolated root of the same
                      references [experimental]. In a cell both take the
                      excitations at the Gamma point; with --kpoints those of
                      the supercell, and the arrays list all its atoms
  --roks             the ROKS (restricted open-shell) reference of an open-shell
                     input (high-spin; restricted Mermin at --etemp) and its
                     ANALYTIC nuclear gradient; a closed shell needs
                     --unrestricted. Molecules (also in --efield, ALPB, CPCM-X)
                     and cells, with --kpoints on the full mesh and per
                     primitive cell. With --opt the optimizer runs on the ROKS
                     surface (RO-g-xTB), with --nn on the NN-consistent one
  --roks-hessian     also the ANALYTIC ROKS Hessian with its projected harmonic
                     frequencies; for a molecule also the dipole moment, the
                     static polarizability, the polar tensors and IR intensities
  --roks-stress      also the ANALYTIC ROKS stress of a cell
  --gks              molecular or periodic noncollinear spinor g-xTB energy
  --gks-gradient     GKS energy and analytic Cartesian gradient at fixed lattice
  --gks-hessian      GKS energy, gradient, and analytic Cartesian Hessian at fixed lattice
  --gks-stress       analytic stress of a periodic GKS state
  --gks-follow-instabilities  after convergence, follow each instability against
                     complex spinor rotations to a lower stationary point
  --gks-orbital-magnetization  projected orbital magnetization of a periodic spinor insulator
  --gks-orbital-mu EH  in-gap chemical potential for orbital magnetization (default: midpoint)
  --gks-spin X,Y,Z,A assign one initial axis-angle spin rotation per atom
                     in input order (angle A in degrees)
  --gks-spin-weights report rotation-invariant total-spin multiplet weights
  --gks-soc          include on-site spin–orbit coupling with an explicit zeta source
  --mrsf N           MRSF-TDA (mixed-reference spin-flip TDA) from the M_s = 1
                     ROKS TRIPLET of the input's electron count: N singlet and
                     N triplet states with <S^2>, f from S0 and omega without
                     the antisymmetric exchange [experimental]. The input is a
                     SINGLET (closed shell, the default: its ground state is
                     S0) or the triplet (--multiplicity 3); odd electron
                     counts (doublets, quartets) are outside MRSF. Molecules
                     (also in --efield, ALPB, CPCM-X) and cells at Gamma, on
                     the integer triplet reference
  --mrsf-state L     also the ANALYTIC gradient of MRSF state L = S<k> or T<k>
                     (0-based within the channel; S0 = the lowest singlet), in
                     the same environments; an NN model is refused for it
  --mrsf-kernel K    covariant (default; exact Goldstone identity) or exchange
  --mrsf-coupling C  mrsf (default; the published MRSF) or ci (union-space CI)
  --mrsf-hessian L   also the ANALYTIC Hessian of MRSF state L (theory
                     §31.10) with its projected harmonic frequencies; refused
                     with an NN model and within 1e-6 Eh of another root of
                     its channel
  --td-ecd           ECD rotatory strengths R_n of every TD state, BOTH gauges
                     (requires --td N; molecular only). R in 10^-40 esu^2 cm^2
                     about a single global gauge origin at (0, 0, 0) bohr;
                     R(velocity) is origin invariant, R(length) is not, and
                     the printed vel/len ratio is a BASIS diagnostic. Adds two
                     stick and two grid columns to --td-spectrum
  --td-spectrum PATH write a stick + Gaussian-broadened spectrum data file
  --td-broadening EV Gaussian sigma for --td-spectrum (default 0.4 eV)
  --polarizability   static molecular dipole polarizability (bohr^3). At positive
                     --etemp the isothermal response includes occupation and Fermi-level
                     shifts at fixed electron count in each SCF spin channel
  --ir               IR intensities (km/mol) per harmonic mode: analytic APT
                     dmu/dR includes the occupation response at positive --etemp.
                     The Hessian is analytic by default (--hessian-numerical selects FD)
  --raman            Raman activities (A^4/amu) + depolarization ratios:
                     analytic dalpha/dR includes --efield and the isothermal
                     occupation response at positive --etemp. Closed shells and
                     thermal references use 9 solves, open shells at integer
                     occupation 3N+3. --alpb and both --cpcmx modes are
                     included. A reference without an analytic route (iterated
                     q-vSZP basis charges, with --hessian-numerical) uses
                     displaced polarizabilities with the reason printed.
                     Under --nn both derivatives follow the network
  --diffuse          take --polarizability, --raman and --td from a response with
                     added diffuse functions (no two-electron integrals; the
                     ground state, the frequencies and --ir do not change).
                     Isolated closed-shell molecules of H, C, N and O in the
                     gas phase [experimental]. With --td: energies and
                     strengths of singlets and triplets, TDA and RPA. These
                     are likely wrong (the parameters were fitted to static
                     polarizabilities); each run warns. --td-state takes it too,
                     without --excitation-shifts and --nn
  --diffuse-memory-limit MIB
                     largest memory for the matrices of --diffuse (default:
                     the memory that the system reports as available)
  --excitation-shifts PATH
                     with --td N --diffuse: add numbers per shell (Eh) to the
                     levels of the particle and the hole and to the
                     interaction, from a TOML file with any of the lists
                     particle, hole, added, singlet and triplet
  --shift-derivatives-save PATH
                     with --td N --diffuse: write the derivatives of the
                     energies with respect to these numbers (TOML)
  --vib-step X       displacement (bohr) for dalpha/dR on the fallback route
                     only (default 5e-3; the analytic route has no step)
  --ir-spectrum PATH / --raman-spectrum PATH
                     stick + Gaussian-broadened vibrational spectrum data file
                     (implies --ir / --raman)
  --vib-broadening CM Gaussian sigma for the vibrational spectra (default 10 cm^-1)
  --apt-save PATH    save the raw APT dmu/dR (3N x 3 text, a.u.; implies --ir)
  --dalphadr-save PATH save the raw dalpha/dR (3N x 9 text, a.u.; implies --raman)
  --orbitals         also print the full MO table (energies + occupations)
  --orbitals-save PATH
                     write energies/occupations/HOMO-LUMO/MO coefficients (all
                     spin channels) as self-describing JSON; the AO convention
                     is spelled out inside the file
  --elastic          elastic constants: Voigt 6x6 C_IJ (Eh/bohr^3 + GPa),
                     clamped-ion by default; also the Voigt bulk modulus and
                     the Cauchy/Zener diagnostics. Gamma sampling, periodic
                     input only. DEFAULT ROUTE: the ANALYTIC 2n+1 second
                     derivative (design §7 (strain response)) -- one SCF, one frozen-functional
                     Jet pass and 6 strain CPHF solves, no finite difference
                     in the value; it also prints the measured interchange
                     asymmetry |C_IJ - C_JI|. Closed or open shell, gas phase,
                     cold EEQ-BC basis, no external field: any other
                     configuration (--efield, --alpb/--cpcmx, --etemp) prints
                     the reason and falls back to the FD route below
  --elastic-response-iterations N   maximum analytic strain-response solver iterations
  --elastic-fd       take the finite-difference CROSS GATE explicitly: central
                     FD of the analytic stress over the 6 Voigt strains (12
                     stress SCFs, 13 with --elastic-relax-ions). Kept as the
                     reference of the analytic route (design §15(a)) and the only
                     route for the configurations it refuses
  --elastic-relax-ions
                     relaxed-ion spec. Analytic route: relax the reference
                     positions once (fixed cell, the FD route's L-BFGS), then
                     C^rel = C - (1/V) Lambda^T Phi^+ Lambda from the analytic
                     internal-strain tensor and ONE Gamma Hessian. FD route:
                     relax atomic positions (fixed cell) at the reference and
                     at every strained probe
  --elastic-strain-step X
                     FD strain amplitude (default 1e-3; engineering shear).
                     --elastic-fd / the fallback route only -- the analytic
                     route has no step
  --phonons N1 N2 N3 phonon frequencies on the commensurate q grid of an
                     N1 x N2 x N3 BvK supercell: ONE analytic supercell
                     Hessian, force-constant extraction (translation-
                     invariance measured), ASR projection, D(q) at every grid
                     q. Exact ON the grid; between grid points use
                     --phonons-band (the Gonze-Lee dipole-dipole split --
                     naive interpolation is refused because it silently
                     distorts polar branches near Γ). Periodic input only
  --phonons-save PATH
                     write the per-q frequency table (loadtxt-able text)
  --phonons-vectors-save PATH
                     write the complex MASS-WEIGHTED polarization vectors, one
                     row per (q, mode, atom). Normalized to sum |e|^2 = 1; the
                     overall phase is arbitrary and a degenerate multiplet is
                     defined only up to its span, so compare such a set by
                     projection rather than vector by vector
  --phonons-band PATH
                     interpolated band path 'q1,q2,q3:q4,q5,q6:...'
                     (fractional vertices, for example 0,0,0:0.5,0,0).
                     Subtract the dipole-dipole
                     kernel D^DD(q; Z, ε, Λ) on the grid, Fourier the
                     short-ranged remainder to any q, re-add D^DD
                     analytically. Exact on grid points for ANY (Z, ε);
                     their quality only affects interpolation. Needs
                     --phonons
  --phonons-band-points N
                     intervals per path segment (default 20)
  --phonons-band-save PATH
                     write the band table (s, q, frequencies; loadtxt-able).
                     A blank line separates distinct directional Γ limits.
  --nac MODE         polar Γ handling on the band path. report (default):
                     print the split ingredients, no D^NA at Γ; replace:FILE
                     read (Z*, ε) from FILE ('epsilon S|9 values' + one
                     'born 9 values' line per atom) and add D^NA(q̂) at Γ
                     along the path direction; approx-mulliken: isotropic
                     Mulliken Z (model-external approximation, warned) with
                     D^NA(q̂) at Γ
  --nac-epsilon X    scalar ε∞ for the non-file modes (default 1.0). In
                     report/approx-mulliken the overall dipole amplitude is
                     FITTED to the force constants (closed-form least squares
                     on the off-site remainder), so this only shapes an
                     anisotropic screening; replace:FILE uses its (Z*, eps)
                     as given and only reports what the fit would suggest.
                     This is an INPUT and is UNRELATED to --dielectric-tensor:
                     the band path does not consume the first-principles ε∞,
                     and --dielectric-tensor does not change what --nac uses.
                     Likewise --nac consumes Z_model, not
                     --born-charges-source dfpt
  --cubic-fc N1 N2 N3
                     periodic cubic force constants (3-phonon input) on
                     the N1xN2xN3 BvK supercell. Default: ANALYTIC (2n+1,
                     3N_super CPHF legs + one frozen functional per triple
                     touching the home cell, no displacement; closed-shell
                     cells). The legs are analytic under PBC too (the AES
                     F_R rows since the periodic AES F_R ledger item closed); the report states
                     its provenance.
                     Permutation + acoustic residuals reported.
                     Requires --cubic-fc-save. [experimental]
  --cubic-fc-save PATH
                     write the thresholded c/i/j/value tensor (Eh/bohr^3)
  --cubic-fc-route analytic|hessian-differences
                     hessian-differences = the cross-gate route: central
                     differences of the analytic supercell Hessian over
                     home-cell displacements (2*3*nat Hessians)
  --cubic-fc-step X  displacement in bohr of the hessian-differences
                     route (default 5e-3); refused on the analytic route
  --toec             third-order elastic constants
                     C3_abc = (1/V0) d3E/de_a de_b de_c, CLAMPED-ION on both
                     routes: --elastic-relax-ions with --toec/--foec and
                     nothing that owns it is a typed refusal (relaxed-ion higher-order elastic constants),
                     never a silently clamped-ion answer.
                     ENGINEERING-strain convention, not Brugger — the docs
                     carry the conversion warning. [experimental]
  --toec-route analytic|stress-differences
                     analytic = the 2n+1 third derivative on six strain CPHF
                     legs, no strain step: all 216 ordered triples assembled
                     independently so the permutation (Maxwell) residual is
                     MEASURED, not imposed. stress-differences (default) =
                     strain second differences of the symmetric probe
                     T = (1/V0) dE/de obtained per point from the analytic
                     stress (73 stress SCFs), kept as the cross gate
  --toec-save PATH   write the 56 independent third-order elastic constants (GPa)
  --toec-step X      strain step of the stress-differences route (default
                     4e-3); refused with --toec-route/--foec-route analytic
  --foec             fourth-order constants
                     C4_abcd = (1/V0) d4E/de_a de_b de_c de_d, by strain third
                     differences of the same symmetric probe --toec uses
                     (244 stress SCFs; 1/h^3 noise amplification — the output
                     warns that values are structure-level) [experimental]
  --foec-route analytic|stress-differences
                     stress-differences (default) is the only route that
                     runs the FULL tensor: analytic is a TYPED REFUSAL on
                     COST, not on a missing object (the heavy-gate backlog) — the
                     components are reachable one at a time through
                     elastic::third_order::analytic_fourth_order_components
                     since analytic fourth-order elastic constants, at 2 frozen-kernel Jet calls per
                     distinct strain pair — never a silent fall-back
  --foec-save PATH   write the full 126-component C4 table (GPa)
  --gruneisen N1 N2 N3
                     mode Grüneisen parameters γ = −(V/ω)dω/dV on the
                     commensurate q grid of an N1 x N2 x N3 BvK supercell:
                     THREE analytic supercell Hessians (uniform dilation
                     −e/0/+e), eigenvector-overlap mode tracking across
                     degenerate/crossing branches (refuses when ambiguous,
                     plan the mode tracking); acoustic/imaginary modes skipped with the
                     reason printed. Periodic input only
  --gruneisen-bulk-modulus B
                     bulk modulus in GPa: adds the QHA linear thermal
                     expansion α(T) table (1/K; Einstein c_v per mode)
  --phonon-thermo N1 N2 N3
                     harmonic phonon thermodynamics per PRIMITIVE CELL on that
                     BvK torus: zero-point energy, F_vib, U_vib, S and C_v at
                     100/200/298.15/400/500 K, plus the phonon DOS. ONE
                     analytic supercell Hessian; the sums are closed forms.
                     The Γ acoustic branches are identified by PROJECTION onto
                     the rigid translations, never by a frequency cut — the
                     acoustic sum rule leaves them small but NOT zero
                     (measured −43.9 cm⁻¹ on H2 [2,1,1]), so any cut wide
                     enough to catch them also swallows a real soft mode. An
                     IMAGINARY mode is REFUSED: an unstable structure has no
                     harmonic free energy. Periodic input only
  --phonon-thermo-exclude-imaginary
                     exclude imaginary modes from the sums instead of
                     refusing, naming every one of them in a WARNING. The
                     table then describes a system that does not exist at
                     those temperatures — deliberate use only
  --elastic-moduli   Born stability, the Voigt/Reuss/Hill bulk and shear
                     moduli, Young's modulus, the Poisson ratio, the Zener
                     (cubic only) and universal anisotropy indices, the
                     isotropic sound velocities and the elastic Debye
                     temperature. Closed-form algebra on a Voigt tensor it
                     computes itself, on the SAME route --elastic and
                     --christoffel take: the ANALYTIC 2n+1 second derivative
                     C_IJ = (1/V) d^2E/deps_I deps_J by default, the
                     finite-difference stress cross gate B_IJ = dsigma_I/deps_J
                     under --elastic-fd or when the analytic route is blocked.
                     The route is PRINTED on a `source:` line, because B and C
                     differ by the base stress and are different objects at a
                     cell that is not relaxed (measured on the Γ-only 2-atom
                     NaCl cell at a = 5.6 A, base stress −25.5 GPa: analytic
                     C44 = +1.198 GPa, finite-difference B44 = −11.542 GPa).
                     It honours --elastic-relax-ions and --elastic-strain-step
                     (the latter is inert on the analytic route). THE MODULI
                     ARE WITHHELD when the Born criteria fail: an unstable
                     cell lowers its energy under some strain, so the averages
                     would be numbers without a referent (measured: the Γ-only
                     2-atom NaCl cell fails at −40.9 GPa on the analytic
                     route, −66.3 GPa on the finite-difference one)
  --crystal-ir N1 N2 N3
                     CRYSTAL LATTICE IR: the mode oscillator strengths, the
                     complex dielectric function eps(omega) and the
                     normal-incidence reflectivity R(omega) on the N1xN2xN3
                     BvK torus.
                       eps_ab(w) = eps_inf_ab
                                 + (4 pi/V) sum_m S^m_ab/(w_m^2 - w^2 - i g w)
                     The damping g is an INPUT and is never modelled (see
                     --crystal-ir-damping). Two gates run on every call and
                     REFUSE rather than report: the Lyddane-Sachs-Teller
                     identity eps(0)/eps_inf = prod (w_LO/w_TO)^2, with the LO
                     spectrum from the Ewald-split dipole-dipole kernel (an
                     independent assembly, so the gate falsifies the
                     prefactor/mass-weighting/volume conventions), and the
                     acoustic branches carrying ZERO oscillator strength,
                     ASSERTED on their computed value rather than by skipping
                     them. The spectrum handed in must be the TRANSVERSE one;
                     that is a statement the module cannot check, so it is
                     declared by the caller and echoed in the report and the
                     file header
  --crystal-ir-epsilon X
                     eps_infinity (REQUIRED; compute one with
                     --dielectric-tensor). There is no default: it is an
                     input, not a model
  --crystal-ir-damping X
                     gamma in cm^-1 (REQUIRED). It stands for anharmonic
                     decay, isotope and defect scattering and instrumental
                     width -- none of which a harmonic spectrum knows about --
                     so it is an INPUT, it is echoed in the file header, and
                     there is no default that would let a width be quoted
                     without one
  --crystal-ir-save PATH
                     write the spectrum file: the source, the line shape, what
                     the intensity is and is NOT, the LST residual, the mode
                     sticks, then freq / Re eps / Im eps / R per axis
  --crystal-ir-points N
                     grid points (default 1000)
  --crystal-ir-stop X
                     upper frequency in cm^-1 (default 1.5x the highest mode)
  --crystal-ir-born model|dfpt
                     which Born charges (default model)
  --elph N1 N2 N3    ELECTRON-PHONON coupling on the N1xN2xN3 BvK torus: the
                     Cartesian vertex g_mn^b(k,q) = F^b_mn - (eps_m + eps_n)/2 s^b_mn
                     (the symmetric Loewdin Pulay choice, which reduces on the
                     band diagonal EXACTLY to the crate's own deformation
                     potential), the Eliashberg function alpha^2 F(w), lambda,
                     omega_log, and the restricted Allen-Dynes T_c. Needs a SMEARED
                     (metallic) ground state -- on an integer-filled state
                     there is no Fermi surface and the route refuses.
                     A collinear reference supplies both spin vertices
                     and their DOS-weighted Eliashberg spectrum. Each spin
                     uses its own SCF chemical potential.
                     g-xTB is semiempirical and minimal-valence and its
                     parameters never saw a deformation potential: the lambda
                     is INTERNALLY CONSISTENT with this crate's bands and
                     phonons, NOT a predicted material lambda, and every
                     surface says so. Any q of the mesh that the DFPT route
                     refuses blocks lambda entirely -- a Brillouin-zone
                     average with a hole in it is a wrong average, not a
                     smaller one. [experimental]
  --elph-q-mesh N1 N2 N3
                     q mesh (default: the --elph replication). Each factor
                     must DIVIDE the replication; an off-torus q has no
                     commensurate k+q and is refused, never interpolated
  --elph-smearing X  sigma_F in Hartree: the ELECTRONIC width of the two
                     Fermi-surface deltas, and the width N(E_F) is computed
                     with. REQUIRED -- an INPUT with no defensible default
  --elph-phonon-smearing X
                     sigma_ph in Hartree: the width of delta(w - w_qv), on the
                     PHONON scale. REQUIRED and SEPARATE from --elph-smearing;
                     one number cannot serve two energy scales
  --elph-mu-star X   the Coulomb pseudopotential mu* of the Allen-Dynes FIT
                     FORMULA. REQUIRED, echoed beside every T_c, never
                     modelled. Allen-Dynes is a fit to numerical solutions of
                     the isotropic Eliashberg equations, not a solution of
                     them; the imaginary-axis solver is a typed deferral
  --elph-smearing-ladder S1,..,Sn
                     sigma_F ladder for the convergence sweep (default
                     2*sigma_F, sigma_F, sigma_F/2). sigma_ph is held fixed,
                     so the curve shows ONE convergence
  --elph-points N    alpha^2 F grid points (default 512)
  --elph-acoustic-cutoff X
                     cm^-1 below which a branch is EXCLUDED and NAMED (default
                     10). The mode vertex carries 1/sqrt(2 M w), which has no
                     limit at w -> 0, so acoustic and imaginary branches are
                     excluded rather than damped
  --elph-save PATH   write the alpha^2 F spectrum file (header: both
                     smearings, sigma_ph/omega_max, lambda, omega_log, the
                     provenance and the semiempirical caveat; then
                     omega/Eh, omega/cm^-1, alpha^2 F and available spin
                     spectra). An incomplete mesh has no spectrum file
  --electrostriction N1 N2 N3
                     ELECTROSTRICTION M_ijkl = (1/4pi) d eps_inf_ij / d eps_kl
                     on the N1xN2xN3 BvK torus: the strain derivative of the
                     CLAMPED-ION high-frequency dielectric tensor, as a
                     Richardson-arbitrated central difference of the analytic
                     eps_inf. Exactly one of the three derivatives is
                     numerical, so the result is LABELLED FiniteDifference.
                     Conventions printed on every run: the affine strain
                     A -> A(1+eps)^T with FRACTIONAL coordinates fixed,
                     CONV-VOIGT engineering shears, eps_inf (not eps_0), and
                     the (1/4pi) d eps / d eps convention rather than the
                     fixed-volume polarizability one -- the two differ by a
                     pure trace term of size (eps_inf-1)/4pi on every normal
                     column. With --piezo-higher, the proper field
                     derivative also includes polarization transport.
                     [experimental]
  --electrostriction-route strain-differences|analytic
                     analytic is a TYPED REFUSAL naming what is missing: the
                     analytic field slot is molecular-only (under PBC the
                     uniform field is a d/dk perturbation), the strain slot
                     requires a cell, and a finite field under PBC is refused
                     at the SCF -- mutually exclusive preconditions, so the
                     field leg must be rebuilt on the d/dk side first
  --electrostriction-step X
                     the COARSEST Voigt amplitude (default 4e-3); h/2 and h/4
                     are also evaluated, so a column costs six eps_inf solves
  --electrostriction-columns xx,yy,zz,yz,xz,xy
                     which Voigt columns to probe (default all six)
  --electrostriction-rotation-probe yz|xz|xy
                     the measurement that makes M_ijkl = M_ijlk NON-VACUOUS:
                     the symmetric Voigt probe cannot resolve the
                     kl-antisymmetric part at all, so this applies the
                     ANTISYMMETRIC deformation of that index pair and compares
                     the response with the commutator [omega, eps_inf] it must
                     equal. Two extra eps_inf solves
  --piezo-higher N1 N2 N3
                     HIGHER-ORDER PIEZOELECTRICITY: d e / d eps, the (F,eps,eps)
                     third derivative, as Richardson-arbitrated central
                     differences of the PROPER piezoelectric tensor over each
                     Voigt direction. Reports TWO independent assemblies (the
                     proper tensor directly, and improper - convective) and
                     the volume-adjusted Maxwell relation. With
                     --electrostriction, report the proper d e / d F at fixed
                     Cartesian field, including volume and polarization
                     transport. [experimental]
  --piezo-higher-route strain-differences|analytic
                     analytic is a TYPED REFUSAL: blocked by the periodic
                     field leg AND by the second strain slot, which needs the
                     second-order strain response U^(eps eps)
  --piezo-higher-inner-step X
                     the strain step INSIDE each piezoelectric tensor
                     (default 1e-3)
  --piezo-higher-outer-step X
                     the COARSEST outer amplitude (default 6.4e-2 -- an order
                     of magnitude coarser than every other strain step in this
                     crate, and MEASURED to be so: this stencil differences a
                     quantity that is itself a central difference, so e
                     carries a step-like floor that the outer difference
                     divides by 2h. On the LiH chain the ratio is -0.4463 at
                     8e-3 and +3.7700 at 6.4e-2, i.e. it degrades as h
                     SHRINKS, which is a floor reached from above and not a
                     kink). An outer step below 4x the inner one is REFUSED
  --piezo-higher-columns xx,yy,zz,yz,xz,xy
                     which Voigt columns I of e to carry (default all six)
  --piezo-higher-directions xx,yy,zz,yz,xz,xy
                     which Voigt directions J to differentiate along
                     (default all six)
  --piezo-higher-relax-ions
                     also report the RELAXED-ION derivative, SEPARATELY and
                     never summed with the clamped one. Every strained corner
                     is first relaxed at FIXED CELL, because d u / d v = -Phi^+
                     Lambda is an equilibrium identity and a strained corner
                     is not at equilibrium until it has been relaxed. The
                     relaxed-ion value is the measurable one
  --qha N1 N2 N3     QUASI-HARMONIC thermal expansion: minimize
                     F(V,T) = E_static(V) + F_vib(V,T) over volume at each
                     temperature and report V(T), the volume expansion
                     coefficient alpha_V(T), the isothermal bulk modulus
                     B_T(T), C_v, C_p and C_p - C_v SEPARATELY (that
                     difference is identically zero in the harmonic
                     approximation and is what the quasi-harmonic treatment
                     buys). One analytic supercell Hessian PER SAMPLED
                     VOLUME on the N1xN2xN3 BvK torus -- that is the cost.
                     alpha_V is the identity (dS/dV)_T / B_T, not a
                     temperature difference of V(T). A volume whose spectrum
                     has an imaginary branch is REFUSED and its frequencies
                     named -- the mode is never discarded; and a temperature
                     whose minimum falls outside the sampled volume range is
                     refused rather than extrapolated
  --qha-scales S1,..,S5
                     linear cell scale factors of the volume grid (at least
                     five, default 0.97,0.985,1.0,1.015,1.03)
  --qha-temperatures T1,..,Tn
                     temperatures in K (default 0,100,...,600)
  --qha-form birch-murnaghan|vinet
                     which equation of state is fitted to F(V,T); V(T) and
                     B_T(T) are its minimum and curvature, and the fit
                     residual is reported beside them (default vinet)
  --christoffel      direction-resolved acoustic changes: the Christoffel
                     acoustic matrix in the current cell, its three branches
                     with their POLARIZATIONS, the solid-angle averages and
                     the anisotropic Debye temperature. Quasi-longitudinal
                     and quasi-transverse are decided by the MEASURED |p.n|,
                     not by taking the largest eigenvalue, and the report
                     says when the two disagree or when a degenerate pair
                     makes the split an eigensolver artefact. A non-positive
                     Christoffel eigenvalue is REPORTED as an instability
                     along that direction and the averages are withheld --
                     never clamped. Every run prints WHICH C it used (route,
                     clamped/relaxed ion and the reference Cauchy stress).
                     The wave operator includes the Birch initial-stress correction.
  --christoffel-fd   take the finite-difference cross-gate C instead of the
                     analytic 2n+1 one (the analytic route is the default and
                     falls back with its reason printed, never silently)
  --christoffel-grid N
                     polar sample count of the solid-angle average, azimuthal
                     is 2N (default 24, minimum 4); the quadrature's own error
                     is measured against a half grid and reported
  --christoffel-direction X,Y,Z
                     resolve an extra propagation direction (repeatable); the
                     [100], [010], [110] and [111] rows are always printed
  --christoffel-strain E1,..,E6
                     apply the finite engineering strain (xx, yy, zz, yz, xz,
                     xy) to the cell and atom positions. Recalculate stress,
                     elastic tangent and density in the deformed configuration.
  --eos              equation of state: an isotropic E(V) scan (±3 % in
                     length) fitted to the third-order Birch–Murnaghan form
                     (exact linear least squares) and to Vinet (Gauss–Newton,
                     reporting its own convergence). ENERGIES ONLY, so this is
                     the cheapest periodic route and an INDEPENDENT second
                     opinion on --elastic's bulk modulus. Quote the B0 SPREAD
                     between the two forms as the error bar, not either fit's
                     residual; warns when the fitted V0 falls outside the
                     sampled window
  --mixed-derivatives SLOTS
                     mixed ANALYTIC third or fourth derivatives over pattern,
                     strain and field slots, molecular or periodic (Gamma),
                     closed or open shell. SLOTS: tuples separated by ';',
                     slots by ','; c<i> = Cartesian coordinate 3*atom+axis,
                     e<v> = engineering Voigt strain (v = 0..5: xx yy zz yz
                     xz xy, the --elastic convention), f<a> = unit field
                     along axis a. Three slots give third derivatives, four
                     give fourth; one order per call, e.g.
                     c0,c3,e0;c3,c3,e1 (quoted in the shell). Values in Eh per unit of each slot,
                     in the slot order given (not symmetrized). An open-shell
                     cell carries up to two strain slots per tuple; a warning
                     names the strains whose values have not been compared
                     with finite differences. Anything the engines do not
                     carry is refused by name
  --quartic-fc N1 N2 N3
                     periodic FOURTH-order force constants Φ⁽⁴⁾ — the material
                     a four-phonon transport solver consumes. Default:
                     ANALYTIC (2n+2 on the BvK supercell) for restricted and
                     collinear open-shell references in the supported SCF model.
                     The export fixes one home coordinate and covers the three
                     other coordinates throughout the supercell. The report
                     gives provenance, slot-order asymmetry, and the acoustic
                     sum-rule defect relative to the tensor scale. Expensive.
  --quartic-fc-save PATH
                     REQUIRED with --quartic-fc: the self-describing export
                     (DOF layout, supercell, stencil, step, threshold and both
                     residuals in the header). A tensor whose conventions are
                     not in the file is not a material
  --quartic-fc-route analytic|hessian-differences
                     hessian-differences = the cross-gate route: SECOND
                     central differences of the analytic supercell Hessian.
                     For H home and D supercell degrees of freedom it uses
                     1 + 2*H^2 + 4*H*(D-H) Hessians (217 for a two-atom
                     primitive cell replicated twice). Reports integrability.
                     The second difference amplifies Hessian noise by the
                     inverse square of the displacement.
  --quartic-fc-step X
                     displacement for the second difference in bohr of the
                     hessian-differences route (default 1.5e-2, larger than
                     the cubic route's because the noise amplification is 1/h²
                     rather than 1/h); refused on the analytic route
  --static-dielectric N1 N2 N3
                     STATIC dielectric tensor ε⁰ = ε∞ + (4π/V)Σ_m S^m/ω_m²
                     from the Γ spectrum and the model Born charges, with the
                     mode oscillator strengths. The sum runs over the OPTICAL
                     branches (the acoustic ones are removed by projection)
                     and uses the TRANSVERSE frequencies — the Γ spectrum
                     WITHOUT the non-analytic term, which is what this flag
                     computes. An imaginary or sub-1 cm⁻¹ optical mode is
                     REFUSED: S/ω² diverges, so such a structure has no static
                     dielectric constant
  --static-dielectric-epsilon X
                     REQUIRED with --static-dielectric: the high-frequency
                     ε∞ to screen with, as a scalar. It is an INPUT here.
                     --dielectric-tensor computes ε∞ from first principles,
                     but nothing feeds it to this flag — which ε∞ to use is
                     your decision, and substituting one silently would change
                     the number without saying so
  --dielectric-tensor N1 N2 N3
                     FIRST-PRINCIPLES high-frequency dielectric tensor ε∞ by
                     the d/dk-DFPT route (design §6): three field response solves
                     on the k-stacked Sternheimer system give α^cell, and
                     ε∞ = 1 + (4π/V)α^cell. Reports the symmetry residual
                     |ε − εᵀ|, the smallest eigenvalue of the symmetrized ε∞
                     and the operator Hermiticity, each with a WARNING
                     threshold. ε∞ converges to its dense-k limit in N1 N2 N3,
                     not in --kpoints (measured on NaCl: 95 at 1 1 1, 12 at
                     3 1 1). UNRELATED TO --nac-epsilon: the phonon band path
                     takes ε∞ as an INPUT from you and does NOT consume this
                     tensor — nothing here feeds it there. Closed-shell 3D bulk
  --dielectric-tensor-save PATH
                     write ε∞ and α^cell as loadtxt-able text (6 rows x 3)
  --quantum-metric N1 N2 N3
                     the quantum metric of the occupied bands on the k grid of
                     that torus, the spread of the electrons that it fixes,
                     and the Berry curvature at each k point. 3D bulk
                     insulators, closed or collinear open shell
  --quantum-metric-save PATH
                     write the conductivity of the transitions between the
                     bands and both sides of the sum rule
                     int Re sigma/w dw = (pi/V) metric
  --dielectric-q N1 N2 N3
                     the longitudinal test-charge dielectric function at finite q.
                     Its inverse is 1 + (4π/|q|²) χ(q), where χ(q) is the induced
                     charge density per unit external plane-wave potential. Reports
                     the model's induced shell potential and kernel head alongside
                     the bare test-charge response (theory §25).
                     N1 N2 N3 is the BvK torus of the solve; the q of
                     --dielectric-q-point must be commensurate with it.
                     Three-dimensional bulk with restricted or integer-filled
                     collinear spin. Use --dielectric-tensor on the Γ lattice.
  --dielectric-q-point Q1,Q2,Q3
                     REQUIRED with --dielectric-q: the fractional q (primitive
                     reciprocal units), e.g. 0.5,0,0 on a 2 1 1 torus
  --periodic-beta N1 N2 N3
                     the PERIODIC first hyperpolarizability β^cell per
                     primitive cell (a.u.) by the symmetric 2n+1 form on the
                     Bloch k stack (theory §23, periodic β): the three d/dk
                     field legs of --dielectric-tensor, the crystal-only
                     covariant i∂_k leg in closed form, six third-kernel
                     evaluations on the supercell, no second-order solve.
                     Prints the 27 components, the covariant leg, the
                     permutation asymmetry and the INTERCHANGE RESIDUE
                     (theory 23.15): the exact difference between this tensor
                     and its Hellmann–Feynman partner on this grid, a
                     quadrature residue of the BvK torus that vanishes in the
                     dense-k limit — β^cell is converged in N1 N2 N3 only when
                     it is small (WARNING above 1e-2 of max |β|). The
                     molecular β is --beta. 3D bulk; routes on the REFERENCE:
                     a collinear open-shell cell runs the per-spin assembly
                     on the periodic open-shell response k stack with the coupled UCPHF kernels
                     (open-shell periodic β), a closed-shell one the restricted assembly,
                     and the first line says which
  --periodic-raman N1 N2 N3
                     the PERIODIC Raman tensor dα^cell_ab/du_(atom,γ) per
                     primitive cell (bohr^2), every image of the atom moved
                     (theory §30, periodic Raman): the displacement is the
                     Hellmann–Feynman index of the d/dk field response — the
                     three field legs of --dielectric-tensor and the six
                     second-order pair solves of --periodic-beta's route (9
                     solves for any atom count), every displacement through
                     frozen contractions. ANALYTIC. Prints the tensor, the
                     crystal-only covariant piece, the acoustic sum rule and
                     the GRID RESIDUE (theory 30.6*): the tensor is the
                     trapezoidal discretization of the dense-k identity and
                     differs from the displacement derivative of alpha^cell on
                     this grid by a grid sum of total k derivatives (theory
                     30.13), so it is converged in N1 N2 N3 only when that
                     number is small (WARNING above 1e-2 of max |dα/du|). 3D
                     bulk, closed or collinear open shell (routed on the
                     reference)
  --periodic-raman-modes
                     with --periodic-raman: the Gamma modes of the folded
                     N1 x N2 x N3 supercell analytic Hessian and their Raman
                     activities (Å^4/amu per primitive cell, depolarization
                     ratio). The activities carry the periodic Hessian's
                     actual ingredient provenance; any difference fallback
                     is named in the report
  --born-charges N1 N2 N3
                     Born effective charges of the primitive cell on an
                     N1 x N2 x N3 BvK torus. See --born-charges-source
  --born-charges-source model|dfpt
                     which Z*. 'model' (DEFAULT, unchanged): Z_model, the
                     static Mulliken charges plus the supercell-CPHF charge
                     flow — the object --nac consumes. 'dfpt': the
                     FIRST-PRINCIPLES d/dk response of design §6, one response
                     solve per primitive degree of freedom, reporting the
                     acoustic sum rule |Σ_κ Z*_κ|, the k-grid residue and the
                     size of the solved response |Z* − Z*_frozen|. They are
                     DIFFERENT OBJECTS, not two estimates of one number, and
                     the provenance is printed: under PBC with the AES
                     atomic-dipole channel active the dfpt route legitimately
                     reports FiniteDifference (its F_R columns are
                     cell-preserving FD rows) and says so
  --born-charges-save PATH
                     write the charges as loadtxt-able text (3*nat rows x 3);
                     the header names the source and the provenance
  --berry-polarization N1 N2 N3
                     Berry-phase (Wilson-loop) macroscopic polarization P:
                     electronic string phases + valence-ion term + the AES
                     atomic-dipole channel. P IS DEFINED ONLY MODULO THE
                     POLARIZATION QUANTUM a_α/V — the absolute value is
                     meaningful only as a DIFFERENCE along an adiabatic path,
                     reduced to the nearest quantum. The report prints the
                     quantum, which lattice directions carried a string
                     (a direction with fewer than three BvK divisions carries
                     NONE) and which Cartesian components are determined,
                     beside the total; there is deliberately no
                     'reduce to the first branch' option. Closed-shell 3D bulk
  --berry-polarization-save PATH
                     write the electronic/ionic/atomic-dipole/total vectors and
                     the three quanta as loadtxt-able text (7 rows x 3)
  --quantum-hall N1 N2 N3
                     QUANTIZED HALL CONDUCTANCE at a finite B under PBC
                     (design §8.8 (the commensurate-flux magnetic supercell) + 8.9 the Hall conductance). A uniform B
                     breaks lattice translation at a general flux, so the field
                     is admitted ONLY at a COMMENSURATE flux, Phi_cell/Phi_0 =
                     p/q with p, q coprime; at such a field a supercell of q
                     cells is an ordinary Bloch problem with the same
                     Peierls/London pair phase the molecular route applies.
                     An INCOMMENSURATE request is REFUSED BY NAME and the
                     refusal lists the nearest admissible fields and the q each
                     one costs — nothing is ever snapped silently. Prints, for
                     every filling of the magnetic supercell, the indirect gap,
                     the TKNN Chern integer and sigma_xy = C e^2/h, plus the
                     sum rule (a full band manifold has C = 0). The bands are
                     the PEIERLS spectrum of the converged ZERO-FIELD
                     Hamiltonian: the density is not re-converged in the field.
                     Closed- or open-shell 3D bulk
  --quantum-hall-flux P/Q
                     the flux per cell as an EXACT fraction of the flux
                     quantum (e.g. 1/3). One of this and --quantum-hall-field
                     is REQUIRED with --quantum-hall; a fraction cannot be
                     incommensurate by construction, so only the supercell
                     budget can refuse it
  --quantum-hall-field B
                     the field normal to the flux plane, in atomic units, or a
                     number followed by 'T' for tesla (e.g. 4.9e5T) — the
                     alternative spelling of --quantum-hall-flux, checked
                     against the admissible set. There is no default, because
                     a flux nobody asked for is the silent snap design §8.8
                     forbids
  --quantum-hall-spin alpha|beta
                     which channel of a COLLINEAR OPEN-SHELL reference to take
                     the bands from (default alpha). The two channels have
                     different Fock blocks and therefore different magnetic
                     spectra and different Chern numbers; the report names the
                     one it used. Refused on a closed-shell reference, which
                     has only one channel
  --quantum-hall-plane A B
                     the two lattice axes (1, 2 or 3) the flux threads;
                     default 1 2
  --quantum-hall-max-q Q
                     the magnetic-supercell budget: the largest flux
                     denominator q that will be accepted (default 64). The
                     magnetic cell is q x the primitive basis, so this is a
                     cost knob and the refusal names it
  --quantum-hall-mesh M
                     k divisions along each plane axis for the
                     Fukui-Hatsugai-Suzuki plaquette sum (default 12, minimum
                     3). The sum is an EXACT integer on any mesh that keeps
                     every plaquette phase inside (-pi, pi]; what a coarse mesh
                     costs is VALIDITY, not accuracy, and the report prints the
                     worst plaquette phase and link deficit so that is visible
  --quantum-hall-save PATH
                     write the staircase as loadtxt-able text, one row per
                     filling (a filling with no isolated manifold writes nan)
  --effective-mass N1 N2 N3
                     band group velocities and the EFFECTIVE MASS TENSOR at one
                     k (band-derived quantities), from the converged BvK Fock's analytic k
                     derivatives. Atomic units: d2E/dk2 IS an inverse mass, so
                     m* = 1/curvature in electron masses. A DEGENERATE
                     multiplet has no per-band 3x3 tensor, so its mass is
                     reported as the eigenvalues of M^aa diagonalized WITHIN
                     the multiplet, one set per Cartesian axis, with the
                     measured commutator defect that says whether the three
                     axes share an eigenbasis. A multiplet that splits at
                     FIRST order along an axis has no second-order mass there
                     and the value is withheld, with the splitting named
  --effective-mass-k K1,K2,K3
                     the FRACTIONAL k point (primitive reciprocal units,
                     default 0,0,0 = Gamma)
  --effective-mass-tolerance T
                     the energy window (Eh) grouping bands into one degenerate
                     multiplet (default 1e-6, the same floor the band-by-band
                     k-derivative route refuses below)
  --effective-mass-spin alpha|beta
                     which collinear channel to report (open shell only; the
                     two channels have different Fock blocks and therefore
                     different bands). Default alpha
  --effective-mass-save PATH
                     write the multiplet table as loadtxt-able text
  --wannier-flow N1 N2 N3
                     HYBRID WANNIER CHARGE CENTRES and their flow (Wannier charge centres): the eigenphases of the Wilson loop of the
                     occupied manifold along one reciprocal axis, as a
                     function of a transverse one. The winding of their sum is
                     the CHERN NUMBER, and the report ALSO prints the same
                     integer through the Fukui-Hatsugai-Suzuki plaquette sum,
                     which is a genuinely different algorithm -- two routes
                     agreeing is worth more than either alone. The plaquette
                     algebra is not touched
  --wannier-flow-axes A B
                     the lattice axis the Wilson LOOP runs along, then the one
                     the FLOW is parameterized by (1, 2 or 3; default 1 2)
  --wannier-flow-loop L
                     Wilson-loop divisions (default 24, minimum 2)
  --wannier-flow-points P
                     flow points across the zone (default 48, minimum 3)
  --wannier-flow-offset O
                     fractional coordinate of the THIRD axis (default 0)
  --wannier-flow-spin alpha|beta
                     which collinear channel to follow (open shell only)
  --wannier-flow-save PATH
                     write the flow as loadtxt-able text, one row per flow
                     point
  --transport N1 N2 N3
                     ELECTRONIC Boltzmann transport in the constant relaxation
                     time approximation (electronic Boltzmann transport): the conductivity,
                     Seebeck and electronic thermal conductivity tensors from
                     the analytic band velocities. This is NOT the phonon
                     Boltzmann solver, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope
                     by name. sigma and kappa_e come back DIVIDED BY the
                     relaxation time, because CRTA makes tau an input and no
                     ground-state calculation determines one; the Seebeck
                     coefficient and the Lorenz number are tau-FREE and come
                     back outright. On an open shell both spin channels are
                     summed under ONE chemical potential, so there is no
                     channel to select
  --transport-temperature T1[,T2,...]
                     REQUIRED: the temperatures in kelvin. There is no
                     default, because every tensor reported is a function OF
                     temperature
  --transport-mesh M | M1,M2,M3
                     the Gamma-centered transport k mesh (default 12 12 12).
                     The Fermi window is about 10 kT wide, so a low
                     temperature needs a fine mesh or the integrals sample
                     noise
  --transport-doping D
                     electrons ADDED per primitive cell (negative removes
                     them); mutually exclusive with --transport-mu
  --transport-mu MU  the chemical potential in Eh, REPLACING the carrier-count
                     solve; mutually exclusive with --transport-doping
  --transport-save PATH
                     write the temperature ladder as loadtxt-able text
  --berry-dipole N1 N2 N3
                     the BERRY CURVATURE DIPOLE D_ab = sum_n int f_0 d_a
                     Omega^n_b (the Berry curvature dipole), the intrinsic time-reversal-even
                     second-order Hall coefficient, in its Fermi-surface form
                     from the exact band velocities and the per-band
                     Fukui-Hatsugai-Suzuki plaquette curvature. A pseudotensor
                     (zero in a centrosymmetric crystal) and a Fermi-surface
                     quantity (zero in a gapped crystal at T -> 0): dope it or
                     place mu inside a band. Units 1/bohr; the sign follows the
                     Chern-number convention of --quantum-hall. The
                     second-order Hall conductivity needs a relaxation time no
                     ground state supplies, so D is printed and chi_abc is not
  --berry-dipole-temperature T
                     REQUIRED: the temperature in kelvin whose Fermi window
                     the dipole is integrated over. There is no default
  --berry-dipole-mesh M | M1,M2,M3
                     the dipole k mesh (default 12 12 12), half-shifted off
                     Gamma so no mesh point sits on a symmetry line where the
                     one-band curvature is undefined
  --berry-dipole-doping D
                     electrons ADDED per primitive cell (negative removes
                     them); mutually exclusive with --berry-dipole-mu
  --berry-dipole-mu MU
                     the chemical potential in Eh, REPLACING the carrier-count
                     solve; mutually exclusive with --berry-dipole-doping
  --berry-dipole-unshifted
                     a Gamma-centred mesh instead of the half-shifted one
  --piezo N1 N2 N3   PROPER piezoelectric tensor e_[alpha,I] (the piezoelectric response):
                     the strain derivative of the REDUCED Berry phase with the
                     prefactor held at the unstrained cell, PLUS the AES
                     atomic-dipole leg. Both legs are printed separately,
                     because a route that DROPS the AES leg still passes every
                     symmetry gate. Also printed: the improper tensor, the
                     convective term between them, and
                     max |clamped - (improper - convective)| as a measured
                     number. N1 N2 N3 is the BvK torus the strings run on
                     (a direction with fewer than three divisions carries NO
                     string) — READ the column_determined mask: an
                     undetermined entry is left at ZERO and is not a symmetry
                     zero. Units e/bohr^2 and C/m^2. Closed-shell 3D bulk
  --piezo-step X     Voigt strain amplitude for the central difference
                     (dimensionless, default 1e-3 — the same stencil width as
                     --elastic and the internal-strain route)
  --piezo-relax-ions add the internal-strain (relaxed-ion) correction: needs
                     the first-principles Born charges, Lambda and the Gamma
                     Hessian, and REFUSES a geometry that is not at internal
                     equilibrium (largest residual force above 1e-4 Eh/bohr)
  --piezo-columns LIST
                     comma-separated Voigt columns to probe, from
                     xx,yy,zz,yz,xz,xy (default: all six). A column left out
                     costs no SCF, stays zero, and is reported as NOT
                     determined — so 'not asked for' and 'not determined' are
                     one statement rather than two indistinguishable zeros.
                     Named rather than a 0/1 mask, because a mask read in the
                     wrong order yields a plausible tensor
  --piezo-strain-charge
                     also build d = e*C^-1 (pC/N), which costs the elastic
                     constants as well (13 more stress evaluations)
  --piezo-save PATH  write every tensor block as loadtxt-able text (3 rows x 6
                     Voigt columns per block) with the determination mask and
                     the warnings in the header
  --hyper-raman      hyper-Raman derivatives dbeta_abc/dR (a.u. per bohr) of
                     every Cartesian coordinate, ANALYTIC (the mixed 2n+2
                     engine: one nuclear and three field slots, all 27 field
                     orders assembled in their own order). Prints the
                     Kleinman-unique components per atom and axis, the
                     measured field-permutation asymmetry and the
                     translational sum rule. Molecular; heavy (3N columns).
  --hyperfine        hyperfine couplings: the ISOTROPIC Fermi-contact A_iso
                     per nucleus in MHz, (8pi/3) g_e mu_B g_N mu_N
                     rho_spin(R_N)/(2<Sz>), from the UHF spin density
                     evaluated AT the nucleus (closed shell prints exact
                     zeros), plus the traceless spin-dipole tensor A_dip per
                     nucleus (NMR integral families; computed for a molecule, a typed
                     deferral for a cell). Every line names the isotope and
                     the nuclear g-factor it refers to (the most abundant
                     magnetic isotope per element from the default_isotope
                     table; 13C/17O/29Si/33S where the abundant one has
                     I = 0); an element with no tabulated magnetic isotope is
                     a typed skip, never a zero. [experimental]: the point
                     evaluation on the cuspless q-vSZP basis OVERSHOOTS the
                     contact density (H atom 2162 vs 1420.4 MHz exact) and is
                     printed as is
  --magnetizability  static magnetizability chi = -d2E/dB2 (a.u. and cm^3/mol)
                     through the imaginary CPSCF on the pair-midpoint London
                     Hamiltonian with the declared T^mag extension - the same
                     Hamiltonian --bfield converges (design §8.2 (the imaginary response and magnetizability)).
                     A periodic insulator gives chi per primitive cell on
                     the --kpoints mesh. Closed shell, or a collinear open shell
                     (--uhf), where the imaginary CPSCF is solved per spin
                     and the spin-Zeeman block is excluded (a permanent
                     moment, not a susceptibility). [experimental]: g-xTB is
                     not parameterized for magnetic response, so the
                     functional form is verified by identities (gauge
                     translation, symmetry, the one-centre closed form, the
                     finite-B complex-SCF oracle) while absolute accuracy is
                     not claimed
  --magnetizability-gradient
                     analytic nuclear derivative dchi/dR (a.u. per bohr) of
                     the --magnetizability tensor, one row per Cartesian
                     coordinate. Molecules, and periodic insulators per
                     primitive cell on the --kpoints mesh, where an atom
                     moves with its lattice images; closed or collinear open
                     shell with integer occupations
  --hypermagnetizability
                     pure magnetic X(B,B,B,B) = -d^4E/dB^4, all 81 components
                     in Gaussian magnetic atomic units. Analytic stationary
                     Taylor energy with imaginary first-order and real
                     second-order CPSCF; directional reconstruction and
                     convergence reported. Restricted or collinear
                     unrestricted integer occupations of a molecule, or of a
                     periodic insulator per primitive cell on the --kpoints
                     mesh; spin-Zeeman excluded.
                     Uses the pair-midpoint London Hamiltonian plus T^mag.
                     Absolute magnetic accuracy remains experimental
  --vcd             analytic harmonic VCD sticks: production APT and orbital
                    common-origin AAT, closed or collinear open shell (experimental).
  --vcd-origin X,Y,Z
                    fixed common origin in bohr; default reference centre of mass.
  --vcd-spectrum PATH
                    VCD continuous CSV; implies --vcd. Axis: cm^-1, default
                    Lorentzian FWHM 10 cm^-1; positive genuine modes only.
  --ecd-spectrum PATH
                    continuous ECD CSV in both gauges; implies --td-ecd and
                    requires --td N. Axis: eV, default Gaussian FWHM 0.4 eV.
  --cd-fwhm WIDTH / --cd-profile gaussian|lorentzian / --cd-points N
                    unit-area profiles; signed rotatory density and molar
                    Delta-epsilon (L/mol/cm). Width is FWHM, in the axis unit.
  --cd-range START,STOP
                    inclusive grid range in eV (ECD) or cm^-1 (VCD).
  --cotton-mouton    the Cotton-Mouton hypermagnetizability eta(B,B,F,F) =
                     -d^4E/dB dB dF dF in atomic units, all 81 components and
                     the anisotropy delta_eta = (1/15) sum(3 eta_abab -
                     eta_aabb) a Cotton-Mouton experiment measures (the design notes
                     section 13, theory section 33). Analytic: the 2n+2
                     assembly of theory 6.1 with the pairing functional of 6.3
                     written out for legs that carry a metric, gated against
                     the second field difference of the analytic chi to 1e-7
                     on water. Printed beside it, all MEASURED: the pairing
                     identity, both index symmetries, and the exchange
                     charge-chain affinity the exact chain terms rest on.
                     Molecular; closed shell, or a collinear open shell
                     (--uhf N) assembled per spin channel (open-shell Cotton-Mouton)
  --cotton-mouton-response-iterations N
                     maximum iterations per Cotton-Mouton response solve
  --cotton-mouton-temperature T
                     with --cotton-mouton: also print the molar Cotton-Mouton
                     CONSTANT at T kelvin (Buckingham-Pople), _mC = (2 pi N_A
                     / 27)[delta_eta + (2/(15 kT)) Delta(alpha chi)] with
                     Delta(alpha chi) = 1/2 sum(3 alpha_ab chi_ab - alpha_aa
                     chi_bb) the Langevin (orientational) term from the
                     static polarizability and the magnetizability of the
                     SAME state, in cm^3 G^-2 mol^-1 beside the a.u. bracket.
                     No default temperature: the Langevin term IS the
                     temperature dependence
  --mcd              isotropic Faraday A/B/C coefficients for
                     spin-conserving TD with the pair-midpoint London
                     phase. A crystal gives its vertical excitations per
                     primitive cell on the --kpoints mesh. Select full RPA with --td-full. Returns
                     complete excited bands through --td N (default 5).
                     A is absent for an isolated excitation. The orbital model
                     holds spin populations fixed. Field in Gaussian a.u.
  --td-ecd-giao      pair-midpoint London length-gauge ECD for field-free
                     spin-conserving RPA with integer occupations.
                     Restricted and collinear open-shell references are supported.
                     A crystal gives its vertical excitations per primitive
                     cell on the --kpoints mesh.
                     Reports excitation energies, transition moments, rotatory
                     strengths and the RPA residual. Use --td N to select the
                     state count (default 5).
  --td-ecd-giao-full-phase
                     London length-gauge ECD with operator-valued magnetic
                     derivatives of the molecular Gaussian integrals.
  --td-ecd-giao-tda  the same strengths from the Tamm-Dancoff excitations.
  --magnon           the transverse (spin-flip) susceptibility chi+-(q = 0)
                     of a molecular reference (design §9.3 magnon DFPT, The molecular magnon step/the shell-resolved magnon step): the response of the shell magnetization m+ to a
                     transverse shell field, shell x shell and atom-resolved,
                     from the spin-flip operator D + K (transverse W plus
                     spin-flip exchange) solved DEFLATED against the Goldstone
                     mode (a uniform rotation costs nothing, so chi+-(0)
                     diverges along it; the divergent component is named,
                     never regularized). Prints the Goldstone residual, the
                     Hermiticity and uniform-field sum-rule residuals
                     (measured, never imposed). Closed shell (the triplet
                     response, equal to --spin-susceptibility by rotational
                     invariance) or --uhf. A periodic cell is refused BEFORE
                     the SCF naming the commensurate lab-frame spin spiral (the commensurate-q magnon step, commensurate q on the BvK
                     torus). [experimental]: a mean-field quadratic form
  --spin-orbit       EXPERIMENTAL: spin-orbit coupling IN the spinor Fock
                     (spin-orbit coupling in the spinor Fock): H_SO = sum_A sum_l zeta(Z_A, l) L.S on the
                     AO x spin basis, added to the spinor Fock at every cycle,
                     the spin-orbit energy reported as E_el(zeta) - E_el(0)
                     between two spinor SCFs on ONE code path (a zero-zeta
                     spinor SCF is the reference). Prints the zeta provenance
                     and limitation FIRST, the first-order term (exactly zero
                     for a real collinear reference), the relaxation, <H_SO>
                     at the converged density and the spinor levels beside
                     the zero-zeta ones. zeta is a REQUIRED input: exactly one
                     of --soc-zeta / --soc-model. Molecular or a Gamma cell;
                     a k-point stack is refused naming k-point spin-orbit coupling.
  --g-tensor         EXPERIMENTAL: the electronic g-tensor (the g-tensor), g =
                     g_e 1 + Delta g with Delta g_lk = E^(B_l, lambda_k)/(mu_B S)
                     -- the COUPLED orbital-Zeeman / spin-orbit cross term
                     (2n+1: the per-spin London first-order density of the
                     magnetizability contracted with Im(zeta L_k / 2) of
                     H_SO). Needs a spin-polarized reference (--uhf N) and a
                     zeta source (--soc-zeta / --soc-model). This collinear
                     route is first order in zeta. Near-degenerate molecular
                     doublets with one frontier electron or hole instead use
                     an SOC active-space diagonalization and a Kramers-pair
                     Zeeman projection. Its positive g gives field splitting;
                     remote-orbital response is omitted. Higher-spin manifolds
                     require a multistate spin Hamiltonian. Relativistic mass
                     and diamagnetic gauge corrections are omitted.
  --magnetoelectric  EXPERIMENTAL: the linear MAGNETOELECTRIC response (The magnetoelectric response), alpha^ME_ab,k = d mu_a / d B_b = -E^(F_a, B_b,
                     lambda_k) -- the electric dipole a magnetic field induces
                     on the collinear open-shell reference, to first order in
                     the spin-orbit coupling (2n+1: the per-spin MIXED
                     magnetic x electric second-order density of the
                     open-shell Cotton-Mouton assembly, contracted
                     with Im(zeta L_k / 2) of H_SO). Needs a spin-polarized
                     reference (--uhf N) and a zeta source; EXACTLY linear in
                     zeta; a centrosymmetric radical gives a structural zero.
                     OMITTED: the relativistic mass and diamagnetic gauge
                     corrections and every nuclear contribution
  --optical-activity W1[,W2,...]
                     EXPERIMENTAL: the optical-activity tensor G'(ω) (Optical activity): the electric-dipole–magnetic-dipole polarizability
                     G'_ab = −2ω Σ_n Im(⟨0|μ_a|n⟩⟨n|m_b|0⟩)/(ω_n² − ω²) at each
                     frequency in HARTREE, computed WITHOUT eigenstates from
                     the paired Casida response (the odd half D = ωΔ⁻¹Z
                     contracted with L about the gauge origin) and cross-gated
                     against the complete-manifold sum over states. Prints the
                     3x3 tensor, its isotropic part (the optical rotation of a
                     fluid) and G'/ω. Length gauge, origin dependent in a
                     finite basis (the origin is printed). Restricted or
                     collinear UHF molecules at integer occupations.
                     Frequencies below the lowest RPA excitation. Prints
                     the length-gauge dipole and dipole-quadrupole response
                     tensors in atomic units. For ROA intensities use --roa W
  --optical-activity-origin X,Y,Z
                     the gauge origin O (bohr) of L and of the quadrupole for
                     --optical-activity and --roa (default 0,0,0)
  --roa W            EXPERIMENTAL: Raman optical activity at the
                     laser frequency W in HARTREE: dα/dR, dG'/dR and the
                     electric-dipole-quadrupole dA/dR from the (R, F(ω))
                     second order WITH its odd sector (theory 27), contracted
                     with the exact r at the coordinate origin and the
                     traceless quadrupole and L at the gauge origin, then
                     projected on the analytic Hessian's modes;
                     per mode the Barron invariants (α², β(α)², αG', β(G')²,
                     β(A)²) and the CIDs Δ(0°), Δ(180°), Δx(90°), Δz(90°).
                     Length gauge (origin dependent in a finite basis).
                     Molecular RHF and collinear UHF references. W must be
                     below the lowest RPA excitation. Cost: 3N static + 9N
                     dynamic solves + the analytic Hessian
  --moke W1[,W2,...] EXPERIMENTAL: the MAGNETO-OPTICAL response (the magneto-optical response)
                     at each comma-separated frequency in HARTREE: the
                     a<->b-odd part of d alpha_ab(omega)/d lambda_k on the
                     collinear open-shell reference, i.e. the antisymmetric
                     dynamic polarizability behind the Faraday rotation and
                     the magneto-optical Kerr effect, to first order in the
                     spin-orbit coupling (1/2 [alpha_ab - alpha_ba] = i
                     alpha^MO). Built from the paired Casida legs of both
                     channels and the ODD half D = omega Delta^-1 Z of the
                     response; algebraic under the TD convention A - B =
                     Delta. Needs --uhf N and a zeta source; each frequency is
                     validated against the lowest UHF-RPA excitation BEFORE
                     any solve. ORACLE-GATED by the spinor dynamic polarizability (--spinor-alpha:
                     the zeta-difference of the spinor state's antisymmetric
                     alpha(omega), 5.2e-10 on 2.665e-3 on the water cation);
                     its structural gates are printed
  --spinor-alpha W1[,W2,...]
                     EXPERIMENTAL: the dynamic polarizability alpha_ab(omega)
                     of the SPIN-ORBIT SPINOR state (the spinor dynamic polarizability) at each
                     comma-separated frequency in HARTREE (negative allowed:
                     alpha(-omega) = alpha(omega)*): the spinor SCF with H_SO
                     on the TD-convention functional E[Pi_s P], then the
                     linear response of its 2N spinors (complex X, Y). Prints
                     Re and Im alpha and the antisymmetric (Faraday/Kerr)
                     part at FINITE zeta. On a magnetized state the response
                     operator has one precession root below every other one,
                     so the solve is MINRES and each request carries an
                     inertia certificate at max|omega| + 0.01 Eh and a
                     precession certificate at min|omega| - 0.01 Eh (the
                     precession root is a pole too: 0 < |omega| <= 0.01 is
                     refused; omega = 0 is allowed). Needs a zeta source
                     (--soc-zeta or --soc-model)
  --heisenberg A:B   the BROKEN-SYMMETRY exchange coupling J between two spin
                     sites (broken-symmetry exchange coupling, theory 28), H = -2 J S_A.S_B: the
                     input multiplicity (--uhf N, N >= 2) is the HIGH-SPIN
                     state; the BS determinant flips the smaller site from
                     a guess built on the HS spin densities. A and B are
                     1-based atom lists ('1,2:5-7'). Prints J by the
                     Yamaguchi mapping (headline), Noodleman (weak overlap)
                     and Bencini (strong overlap) in Eh and cm^-1, both
                     <S**2>, the site spin populations and whether the BS
                     SCF kept the flip. Molecules only (a cell is refused,
                     periodic broken-symmetry exchange). An interpretation of two g-xTB energies
  --heisenberg-unpaired NA,NB
                     the unpaired electrons of the two sites (default: read
                     off the high-spin site spin populations, refused when
                     they do not round unambiguously)
  --soc-zeta PATH    a zeta table: rows `Z l zeta` (Z a nuclear charge or a
                     symbol, l one of s p d f or 0..3, zeta in HARTREE),
                     `#` comments, and a REQUIRED `# provenance: ...` line
                     naming the source, the method it was fitted for and the
                     basis. Every l >= 1 shell PRESENT needs an entry (p on
                     the second row, p and d from the third; hydrogen has
                     only s); a missing one is refused per element, never
                     zeroed.
  --soc-model NAME   the one derivable model, unscreened-hydrogenic, selected
                     BY NAME: zeta = alpha^2 Z^4 / [2 n^3 l (l+1/2)(l+1)] with
                     the bare nuclear charge. Its magnitudes are badly too
                     large (no screening) and only the ordering between
                     elements is meaningful; it says so in its own output. It
                     refuses an empty polarization shell whose principal
                     number it cannot assign rather than clamping it
  --spin-spiral F1,F2,F3
                     EXPERIMENTAL: E(q_s) of a COMMENSURATE lab-frame spin
                     spiral (design §9.3 (the commensurate lab-frame spin spiral), the symmetry-projected spinor
                     SCF). The input is a PRIMITIVE cell; the run replicates
                     it into the Born-von-Karman torus of --spiral-factors and
                     converges the torus at Gamma (--uhf is the primitive
                     cell's unpaired count and scales with the replicas).
                     F1,F2,F3 are fractions of the primitive reciprocal
                     lattice (b_i with a_i.b_j = 2 pi delta_ij); q_s must be
                     commensurate with the torus, or it is refused naming the
                     rotating frame it would need. Prints E(q_s) on the torus
                     and per cell, the atom moments, the generalized-translation
                     residual and |P^ab|. Refused with --kpoints (the torus is
                     the grid). [experimental]: a mean-field quadratic form
  --spiral-factors N1 N2 N3
                     the Born-von-Karman replication of the primitive cell;
                     REQUIRED by --spin-spiral (no default torus)
  --spiral-cone DEG  the cone half-angle out of z (default 90: a planar spiral,
                     the texture whose S_i x S_j is largest)
  --dmi              EXPERIMENTAL: with --spin-spiral and a zeta source, the
                     Dzyaloshinskii-Moriya energy (the Dzyaloshinskii-Moriya interaction): the
                     ODD-in-q_s part (E(+q_s) - E(-q_s))/2 per cell, first
                     order in zeta as <H_SO> on the projected spiral states
                     (the deliverable, exactly linear in zeta) and
                     self-consistently from the unconstrained spinor SCF with
                     H_SO, which REPORTS whether it stayed in the spiral
                     sector. The odd part WITHOUT H_SO is printed as the
                     structural zero it is. Mapping onto a D vector is a model
                     statement left to the reader, with the moment beside it
  --anisotropy AXES  EXPERIMENTAL: with a zeta source, the magnetic anisotropy
                     energy (magnetic anisotropy) over the moment directions
                     x,y,z;x,y,z;... (semicolon-separated, normalized): the
                     unconstrained self-consistent spinor SCF (the deliverable
                     where the reported moment deviation is small) beside the
                     force theorem (the collinear reference rotated to each
                     axis, ONE spinor diagonalization with H_SO, the Aufbau
                     band-energy difference -- the NON-self-consistent second
                     order; measured on NH: a third of the self-consistent
                     value, both scaling as zeta^2).
                     Energies relative to the first axis. Molecular or a Gamma
                     cell; the reference band-energy spread over the axes is
                     printed as the SU(2) structural zero it is

  --spin-susceptibility
                     local spin susceptibility chi(A,A') = dm_A/dh_A' (the design notes
                     section 9.1), printed atom-resolved, with the sum rule
                     max_A |sum_A' chi(A,A')| and the symmetry residual as
                     MEASURED numbers beside the scale max |chi|. A closed
                     shell uses the degenerate triplet (one s_z solve); an
                     open shell solves the alpha and beta channels
                     independently. Molecular, kT = 0
  --pauli-susceptibility
                     the UNIFORM (Pauli) spin susceptibility chi = dM/dh at
                     finite electronic temperature (design section 9.1's
                     deferred item; section 19.3's B^spin_z, q = 0,
                     Fermi-smeared cell). ONE number, not the atom-resolved
                     chi(A,A') of --spin-susceptibility, and the difference
                     is the particle constraint: holding N_alpha and N_beta
                     separately -- what the unrestricted SCF converges under
                     -- lets the two Fermi levels absorb the Zeeman shift
                     entirely and chi is EXACTLY zero, so the Pauli question
                     holds only the TOTAL N with one shared level and lets
                     electrons flow between the channels. The bare
                     kernel-free value is printed beside the coupled one, so
                     the kernel's share is measured rather than claimed, and
                     delta_mu is printed because its vanishing is an
                     observation, not an assumption. Needs a RESTRICTED
                     reference (an unrestricted one is not stationary in the
                     magnetization) and kT > 0 to be non-zero; a Gamma cell
                     is admitted, a k-point stack is refused by name
  --spin-couplings   the FERMI-CONTACT CHANNEL of the indirect nuclear
                     spin-spin coupling (design section 9.2): K^FC in a.u. and
                     the Fermi-contact channel ALONE in Hz, per ordered pair,
                     with the isotope used. This is NOT J (see --j-couplings
                     for the four-channel J) — SD, PSO and DSO are deferred
                     here, so no J is printed in this table; it also runs on
                     an open shell. The MODEL [j fc] line printed with every
                     run states the contact-density limitation of the minimal
                     valence basis.
                     Molecular, kT = 0
  --nmr-shielding    Orbital NMR shielding tensors sigma (ppm) per nucleus.
                     Analytic PSO, pair-midpoint DSO and GIAO cross terms on
                     the London Hamiltonian with T^mag. Restricted
                     or collinear UHF, at zero electronic temperature. UHF
                     uses fixed spin populations. A bulk insulator gives the
                     nuclei of one primitive cell on the --kpoints mesh.
                     [experimental] The model lacks core shells
  --j-couplings      the FULL indirect spin-spin coupling J (design §9.2, Nuclear-moment perturbations and J coupling) per ordered pair, with the FOUR CHANNELS REPORTED
                     SEPARATELY as well as the total: FC and SD (triplet
                     responses), PSO (the imaginary/anti-Hermitian response,
                     three solves per nucleus) and DSO (a frozen Tr[P0 h] by
                     Becke quadrature, with its grid convergence printed).
                     Reduced K in a.u.; J and the anisotropy dJ = J_33 -
                     (J_11 + J_22)/2 of the symmetric part in HERTZ. The
                     full Cartesian tensors include the FC-SD cross term.
                     Molecular, restricted or collinear UHF at zero
                     electronic temperature. UHF fixes the total spin
                     direction along Cartesian z. [experimental]
                     the FC channel is a MINIMAL-VALENCE-BASIS contact
                     density with no nuclear cusp, and the MODEL [j fc] line
                     printed with every run says so
  --alpha-omega W1[,W2,...]
                     molecular dipole polarizability at nonnegative frequencies
                     in Hartree. Without damping, positive frequencies must
                     lie at least 1e-2 Eh below the lowest response pole.
                     Zero frequency reproduces the isothermal --polarizability.
                     At finite electronic temperature the positive-frequency
                     response retains the converged fractional occupations.
                     With post-SCF CPCM-X the restoring part is the
                     quasi-energy derivative on the driven conductor density.
  --lanczos-spectrum PATH
                     the coupled polarizability tensor and the absorption
                     cross section over a whole range of frequencies from ONE
                     Krylov space, written as a table; prints the poles with
                     their strengths. Molecules, closed and open shells
  --lanczos-range FROM TO STEP
                     its frequencies in Hartree (default 0 1.5 0.005)
  --lanczos-width G  its half width in Hartree (default 0.01)
  --lanczos-vectors N / --lanczos-tolerance X
                     stop at N vectors (default 600) or once the relative
                     residual of every frequency is below X (default 1e-6)
  --alpha-damping G  positive retarded width G in Hartree for --alpha-omega.
                     Reports real and imaginary tensors in atomic units.
                     The reference ensemble remains fixed, including at
                     zero real frequency.
  --time-odd-exchange
                     include the time-odd exchange kernel in --alpha-omega,
                     --beta and --gamma: (A-B) = Delta + K^-, the response of
                     the complex g-xTB Hamiltonian that the full_complex
                     Floquet solver uses. Off by default. Closed and
                     collinear open shells of a gapped molecular reference
                     at zero electronic temperature, undamped; damping,
                     smeared occupations, iterated basis charges and
                     post-SCF CPCM-X are refused with the reason. The
                     lowest paired root moves down, so the resonance windows
                     narrow. --beta static then runs the dynamic driver at
                     the static arguments.
  --gamma            EXPERIMENTAL: the second hyperpolarizability gamma, from
                     the analytic 2n+2 assembly (no finite differences). Every
                     leg enters through its SIGNED response U(+-w) and every
                     pair with its odd sector (theory 24.10, signed dynamic-response legs):
                     against an independent alpha(w) field-difference oracle
                     the finite-frequency tensor agrees to the static floor.
                     Printed in the standard gamma(-w_sigma; w1, w2, w3)
                     notation, because third-harmonic generation, the optical
                     Kerr effect and the static tensor are ONE object at
                     different arguments. A closed shell or a collinear open
                     shell (per spin, open-shell dynamic response, theory 24.11). MOLECULAR
                     ONLY, for the same position-operator reason
                     --polarizability and --beta are.
                     With post-SCF CPCM-X, real collinear states include
                     the restoring free energy: its static derivatives
                     without a frequency or width, and its quasi-energy
                     derivative with one.
  --gamma-process P  which set of arguments: static (the default,
                     gamma(0; 0, 0, 0)), thg (gamma(-3w; w, w, w)), kerr (the
                     optical Kerr effect gamma(-w; w, w, -w)) or dc-kerr (the
                     electro-optical gamma(-w; w, 0, 0)). Anything but static
                     needs --gamma-omega; static refuses one, because a static
                     request carrying a frequency is two halves that disagree
  --gamma-omega W    the frequency MAGNITUDE in HARTREE; the process fixes the
                     signs. THG has THREE resonance conditions (w_I, w_I/2,
                     w_I/3) and the lowest is the three-photon one, so the
                     admissible window is roughly a third of --alpha-omega's;
                     every leg and pair frequency is tested against the lowest
                     RPA excitation BEFORE any response solve, and one inside
                     the near-resonant window is REFUSED by name rather than
                     returned as a large number
  --gamma-damping G   positive adiabatic width in Hartree per incident field.
                     Reports real and imaginary gamma tensor components.
                     The lossless collisionless limit preserves the density
                     eigenvalues even when a signed frequency sum is zero.
                     An undamped static request follows thermal equilibrium
                     at fixed electron count in each spin channel.
  --keep-degenerate-state
                     keep an open-shell state that filled one component of a
                     degenerate shell where the SCF stopped. By default such a
                     state (the pi shell of a nearly linear radical; CH3O,
                     C5H5, CH4+, ... that break a discrete symmetry of their
                     geometry) is converged tightly and put on the lowest of
                     its symmetry-equivalent orientations, so the energy,
                     forces, Hessian and responses do not depend on where the
                     SCF started. For some f-block molecules (NdCl3, PmCl3,
                     DyCl3, FmCl3, ...) this settling reaches a lower state
                     than the reference g-xTB program does; this flag keeps
                     the SCF's own state, which is the reference program's
  --saddle-check transition-metals|all|off
                     which molecules are checked for an SCF state that is a
                     saddle of the energy in the orbital rotations (by the
                     lowest eigenvalue of the electronic Hessian): molecules
                     with a d- or f-block element (default), every
                     molecule, or none. A saddle is
                     reported with a RESULT LIKELY WRONG warning on the energy
                     and every derivative; the state is kept, as the reference
                     g-xTB program leaves it. Periodic Gamma cells are always
                     checked
  --descend-saddle   follow a molecule's saddle down its lowest mode to a
                     minimum. The result is then no longer the reference
                     program's state
  --stab             wavefunction stability analysis (design §17 STAB): the
                     lowest electronic-Hessian eigenvalues per channel
                     (internal-real / external-spin / external-complex on a
                     restricted reference; unrestricted-internal /
                     external-complex / external-generalized on UHF),
                     each with its verdict (STABLE / UNSTABLE / INDEFINITE),
                     dominant excitation and design §2.2 provenance.
                     Report-only; the SCF path is untouched. Molecular and
                     Γ-point cells
  --stab-follow      --stab, then descend every unstable INTERNAL channel
                     (RHF -> RHF, UHF -> UHF: the stability of the CP
                     equations of the reference you asked for) into its
                     basin (occupied-orbital rotation along the eigenvector +
                     re-converged SCF, energy drop enforced per step) and
                     report the trajectory. The descent runs BEFORE every
                     other property, which are then all computed on the
                     stabilized reference. The reference class is never
                     switched: an external instability (RHF -> UHF triplet,
                     complex, noncollinear) is reported with a WARNING, not
                     followed; to go to the broken-symmetry UHF, add
                     --unrestricted yourself (its internal channel then
                     carries it). Opt-in: without it nothing re-converges
  --stab-follow-external
                     --stab-follow, then follow the lowest external
                     instability of the final reference into the complex
                     noncollinear spinor SCF. Prints its energy, <S²> and
                     atomic spin vectors beside the collinear reference,
                     which every other property still uses
  --stab-max-descents N
                     the cap on --stab-follow's descents (default 3; each is
                     followed by one stability analysis); reaching it while
                     still unstable is reported as a WARNING
  --molden PATH      write the converged wavefunction ([Atoms]/[GTO]/[MO],
                     spherical [5D][7F][9G], both spins where unrestricted) for
                     external viewers; the q-vSZP dynamic contraction is
                     written per shell. Molecular only
  --response-save PREFIX
                      write the first-order response as loadtxt-able text with
                      self-describing headers: PREFIX.uf.txt (U^F amplitudes,
                      both spins where unrestricted), PREFIX.dpdf.txt (dP/dF),
                      PREFIX.dpdr.txt (dP/dR; closed shell)
   --multipole-gradient N
                      analytic dM^(N)/dR of the molecular moment about the
                      CENTRE OF MASS, with the translational sum-rule residual
                      against its analytic value n*sym[e_a x M^(n-1)] (which is
                      zero only for the rank-1 moment of a neutral system).
                      Rank 1 in any convention and rank 2 in the traceless
                      conventions; the raw Cartesian rank 2 and every rank above
                      2 are typed refusals naming what is missing
   --multipole-gradient-convention cartesian|detraced|buckingham
                      which moment --multipole-gradient differentiates
                      (default cartesian; rank 1 is the same in all three)
   --nmr-spectrum PATH
                      stick list + LORENTZIAN-broadened NMR spectrum, one
                      column per element on a common ppm axis. Implies
                      --nmr-shielding. WITHOUT --nmr-reference the axis is the
                      ABSOLUTE SHIELDING sigma, not a chemical shift: a shift
                      needs a reference compound at the same level, and no
                      literature value is invented here
   --nmr-fwhm PPM / --nmr-broadening PPM
                      Lorentzian FULL WIDTH AT HALF MAXIMUM of --nmr-spectrum
                      (default 0.01 ppm). An NMR line is the Fourier transform
                      of an exponentially decaying FID, so the shape is
                      Lorentzian and the width is an FWHM, not a sigma
   --nmr-range LOW,HIGH / --nmr-points N / --nmr-element EL
                     restrict the ppm axis or one element; auto grid uses at least
                     32 intervals per FWHM. A coarser explicit grid is refused.
  --nmr-reference EL=SIGMA_PPM
                      reference shielding for one element, turning that
                      element's axis into delta = sigma_ref - sigma. Repeatable.
                      Given for ANY element it is REQUIRED for every element
                      present, because one abscissa cannot carry delta for one
                      element and sigma for another
   --unrestricted
                      run the UNRESTRICTED SCF on a closed-shell singlet
                      (Na = Nb = N/2, the broken-symmetry M_s = 0 basin).
                      Restricted is the default and stays bit-identical;
                      this flag is what lets a singlet reach a lower UHF
                      solution (see --stab; --stab-follow never switches to
                      UHF on its own, --unrestricted --stab-follow follows
                      the UHF's internal instability). Refused with a
                      multiplicity other than 1, with an odd electron count,
                      and with --kpoints
   --multipole-rank N
                      highest Cartesian multipole printed per single point
                      (rank 2 = quadrupole through N; default 4 = hexadecapole,
                      maximum 8). Molecular only
  --scf-*            override SCC convergence (defaults reproduce official g-xTB v2.0.1)
  --scale-term NAME=FACTOR
                     scale one energy term (its gradient contribution scales
                     with it); repeatable. Keys: CalculationOptions::term_scales
  --mixer NAME       SCC mixer: hybrid = ADIIS->CDIIS, legacy = the pre-v0.4.0
                     Fock-difference DIIS (reproduces the historical SCF
                     trajectory digit-exact), cdiis, adiis. Direct
                     minimization of the SCF energy (theory 29): gdm (geometric
                     direct minimization, L-BFGS over orbital rotations), soscf
                     (trust-region Newton with the exact Hessian action),
                     adiis-cdiis-soscf and adiis-gdm (the DIIS phase until the
                     commutator residual falls below 1e-3, then the minimizer).
                     Default: automatic (hybrid for closed shell; legacy for
                     open shell, where the hybrid can select a different,
                     lower-energy SCF basin than the reference program on
                     transition-metal systems)
  --cpcmx SOLVENT|eps:VALUE
                     Molecular CPCM-X implicit solvation (Stahn et al. 2023).
                     A named solvent, for example water, selects the full
                     model with conductor-limit
                     electrostatics on a smooth Gaussian cavity, the COSMO-RS
                     restoring free energy, the SMD/CDS term and the ring,
                     standard-state, thermostatic and shift corrections --
                     with energy, analytic gradient and analytic Hessian,
                     closed and open shell. eps:VALUE selects the plain CPCM
                     electrostatic core at that dielectric constant instead.
                     Molecular only; not combinable with --alpb.
                     [EXPERIMENTAL] PROVISIONAL PARAMETERS: no CPCM-X
                     constant was fitted to g-xTB. The COSMO-RS constants,
                     the solvent sigma-surfaces and the SMD/CDS tensions are
                     CPCM-X's own sets, transferred as shipped (gtb default,
                     xtb alternative); the banner says so on every run and
                     docs/solvation.md records the file-by-file provenance.
  --cpcmx-mode MODE  scf (default): the restoring free energy enters the SCF
                     through its charge derivative -- a VARIATIONAL variant of
                     CPCM-X, not the reference method; the density relaxes in
                     its presence and the derivatives use the charge kernel.
                     Fixed-geometry beta and gamma include the third and
                     fourth charge derivatives of the restoring free energy.
                     post-scf: the reference method -- conductor SCF, then the
                     non-electrostatic half on the converged charges, with the
                     electronic charge response carried through the analytic
                     gradient and Hessian (3N first-order response solves and
                     one more for the restoring potential). The dipole moment,
                     IR and Raman intensities, the hyperpolarizabilities,
                     --magnetizability and --nmr-shielding are derivatives of
                     the same total energy. Options that describe the density
                     of the conductor SCF (excitations, orbitals, spin
                     properties, optical activity) are named in the output.
                     electrostatic: the CPCM core alone at the solvent's
                     dielectric constant, without restoration or CDS.
                     Requires --cpcmx; eps:VALUE admits electrostatic only.

  --alpb SOLVENT     ALPB implicit solvation (Ehlert et al. JCTC 2021, 17, 4250).
                     Solvents: acetone, acetonitrile, aniline, benzaldehyde,
                     benzene, ch2cl2, chcl3, cs2, dioxane, dmf, dmso, ethanol,
                     ether, ethylacetate, furane, hexadecane, hexane, methanol,
                     nitromethane, octanol, phenol, thf, toluene, water,
                     woctanol. Aliases and punctuation are accepted ('DCM',
                     'Ethyl Acetate'). MOLECULAR ONLY.
                     [EXPERIMENTAL with g-xTB]: the functional form is the
                     published one, but the parameters were fitted for GFN2
                     Mulliken charges. Read absolute solvation free energies as
                     indicative (water in water comes out near -12 kcal/mol
                     against an experimental -6.3).
  --alpb-params PATH same model with your own solvent parameter TSV, for a
                     solvent outside the shipped set. Mutually exclusive with
                     --alpb.
  --beta             EXPERIMENTAL: static first hyperpolarizability. MOLECULAR
                     ONLY - beta differentiates the polarizability, which needs
                     the position operator, and that is ill-defined under PBC
                     (the same reason --polarizability refuses a cell); a
                     periodic input is refused, it does not fall back.
                     Analytic 2n+1 uses three CPHF solves for an integer-
                     occupied closed shell or a collinear open shell.
                     For a real collinear reference, static post-SCF CPCM-X
                     uses analytic Taylor derivatives of restoring free energy,
                     including thermal occupations; a frequency or width
                     selects its quasi-energy derivative. The result prints the route and permutation
                     asymmetry.
  --beta-step X      field step in atomic units for the field-difference route,
                     which the library keeps as the analytic route's cross gate.
                     No CLI input selects it today - the one condition that
                     would (a cell) is refused first - so this configures a
                     route the command line cannot currently reach
                     (default 2e-3; the analytic route takes no step)
  --beta-process P   EXPERIMENTAL: which set of frequency ARGUMENTS --beta
                     reports. static (the default) is beta(0; 0, 0) on the
                     static route above; shg is second-harmonic generation
                     beta(-2w; w, w); eope the electro-optic Pockels effect
                     beta(-w; w, 0); or optical rectification beta(0; w, -w);
                     sfg beta(-(w1+w2); w1, w2); dfg beta(-(w1-w2); w1, -w2).
                     ONE object at six sets of arguments, which is why there is
                     one driver. Anything but static needs --beta-omega; static
                     refuses one. A named process is the analytic 2n+1 assembly
                     on three FIRST-ORDER legs per |w| group and NO second-order
                     pair: six solves for shg / eope / or, nine for sfg / dfg.
                     A closed shell or a collinear open shell (per spin: every
                     leg one coupled two-spin solve, open-shell dynamic response, theory
                     24.11); every leg is tested against the
                     lowest RPA excitation BEFORE any solve, and a resonant
                     request is refused, never regularized. The finite-frequency
                     value is EXACT for the leg constructor it shares with
                     --gamma: the electro-optic oracle (beta(-w; w, 0) against
                     the field difference of the analytic alpha(w)) is what
                     measured it, and the verdict travels in the printed lines.
  --beta-omega W[,W2] the frequency MAGNITUDE(S) in HARTREE; the process fixes
                     the signs. One value for shg / eope / or, two for sfg / dfg
  --beta-damping G   positive adiabatic width in Hartree per incident field.
                     Reports real and imaginary beta tensor components.
                     The lossless collisionless limit preserves the density
                     eigenvalues even when a signed frequency sum is zero.
                     An undamped static request follows thermal equilibrium
                     at fixed electron count in each spin channel.
  --anharm           EXPERIMENTAL: cubic and quartic force constants + variational VPT2.
                     TWO routes. The library picks one from the input and PRINTS
                     which it took:
                     (a) ANALYTIC - no --nn, closed or open shell. With
                         --efield, a linear molecule must be aligned at its
                         internal minimum. The 2n+1 cubic tensor projected onto
                         the normal modes plus the 2n+2 quartic engine on the
                         mode patterns. Both CPCM-X modes use analytic
                         nuclear Taylor polarization for integer-occupied
                         closed and collinear open shells.
                     (b) MODE-DIFFERENCED - --nn or another unsupported
                         analytic reference. Displaces along each normal
                         mode and re-evaluates the ANALYTIC Hessian, so it is
                         a FIRST difference of an exact second derivative for
                         Phi_ijk and a SECOND difference for Phi_iijj - not
                         an analytic fourth derivative, which is the whole
                         difference from route (a) as far as VPT2 is
                         concerned. Costs 2*N_modes analytic Hessians,
                         4*N_modes with --anharm-richardson. Measured 1 s for
                         --alpb water on water.
                     Molecular only. ALPB, CPCM and CPCM-X are on route (a)
                     for a closed shell: the solvent is a joint
                     geometry/density Jet at every order, so the analytic
                     third and fourth derivatives carry it. Prints the route
                     it took and the tensor permutation residual. Reports
                     variational Fermi and Darling-Dennison polyads, their
                     additional non-diagonal quartics in Eh/amu^2/bohr^4, and
                     the nonlinear-molecule Watson ZPE contribution in cm^-1.
                     A residual axial rotation in a fixed field requires
                     rotational-librational kinetics outside this model.
  --cubic-along I,J,K:...
                     directional cubic force constants on normal modes
                     (Eh per unit normal-coordinate^3, 1-based mode indices,
                     colon-separated triples). Same analytic engines as
                     --anharm route (a) without the full tensor. Molecular only.
                     With --patterns FILE the triples index the file's
                     displacement patterns instead of the modes.
  --quartic-along I,J,K,L:...
                     directional quartic force constants on normal modes
                     (Eh per unit normal-coordinate^4). Molecular only.
                     With --patterns FILE the quadruples index the file's
                     patterns instead.
  --patterns FILE    multi-frame XYZ displacement patterns (one pattern per
                     frame, in the input's own units) for --cubic-along /
                     --quartic-along. Configures them; refused alone.
  --cubic-block A,B,...
                     cubic sub-tensor over the atoms' coordinates
                     (Eh/bohr^3, 1-based atom indices). Molecular only.
  --quartic-block A,B,...
                     quartic quadruples within the atoms' coordinates
                     (Eh/bohr^4); refused above 9 coordinates. Molecular only.
  --cubic-tensor     the FULL molecular Cartesian third-order tensor
                     Phi_abc (Eh/bohr^3, the 2n+1 engine over every
                     unordered coordinate triple). Prints the narrated
                     report - evaluations, max |Phi|, the MEASURED
                     permutation asymmetry and the translational sum rule -
                     and WRITES the tensor. Requires --cubic-tensor-save.
                     (3N)^3 doubles: 8 MB at ten atoms. Molecular only;
                     the periodic route is --cubic-fc. Closed AND open
                     shell (the open-shell frozen-kernel engine branch is chosen inside the library).
  --cubic-tensor-save PATH
                     REQUIRED with --cubic-tensor: a self-describing
                     'a b c value' export with the residuals in its header.
  --quartic-tensor   the FULL molecular Cartesian fourth-order tensor
                     Phi_abcd (Eh/bohr^4): the 2n+2 engine on every
                     unordered coordinate quadruple, C(3N+3, 4) of them (126
                     for H2, 495 for water, 5985 at six atoms), each ~30
                     frozen-functional evaluations of orders 3-4 on top of
                     the 3N legs and the pair solves - EXPENSIVE, the count
                     is printed before the run. Prints the narrated report
                     (the MEASURED permutation asymmetry of re-assembled
                     quadruples and the translational sum rule) and WRITES
                     the tensor. Requires --quartic-tensor-save. Molecular
                     only (the periodic route is --quartic-fc). Closed AND
                     open shell.
  --quartic-tensor-save PATH
                     REQUIRED with --quartic-tensor: 'a b c d value' for every
                     ordered entry above 1e-12, residuals and the omitted
                     count in its header.
  --quartic-cartesian A,B,C,D:...
                     quartic force constants on explicit CARTESIAN
                     coordinate quadruples (Eh/bohr^4, 1-based 3*atom+axis
                     counted from 1, colon-separated). The coordinate entry
                     point of the same 2n+2 engine --quartic-block reaches
                     through whole atoms and --quartic-along through modes.
                     Molecular only. Closed AND open shell.
  --anharm-step X    normal-mode displacement in amu^0.5 bohr for route (b)
                     (default 0.01). Route (a) displaces nothing, so a non-
                     default step is IGNORED there and says so in a warning.
  --anharm-richardson  Richardson-extrapolate route (b) from X and X/2 (doubles
                     its cost). Route (a) takes no step, so this is IGNORED
                     there, with a warning.
  --anharm-intensities
                     IR intensities BEYOND the double-harmonic approximation:
                     MECHANICAL anharmonicity (the first-order vibrational
                     wavefunction in the cubic force field) and ELECTRICAL
                     anharmonicity (the second dipole derivative
                     d2(mu)/dq dq, the ANALYTIC (R,R,F) engine). Reports
                     fundamentals, OVERTONES and COMBINATION bands
                     separately, each beside its double-harmonic value
                     (exactly 0 for the forbidden ones), and states which
                     anharmonicity each number contains and which force-field
                     route produced it. Molecular only. TRUNCATION: first
                     order in the wavefunction, property surface at 2nd order
                     - NOT the complete VPT2 intensity term list.
  --anharm-intensities-raman
                     also the Raman activities. IMPLIES --anharm-intensities.
                     EXPENSIVE: d2(alpha)/dq dq is 6 quadruples of the 2n+2
                     engine per unordered mode pair. The THIRD polarizability
                     derivative does not exist at any cost (a fifth energy
                     derivative) and is a typed refusal, never a dropped term.
  --anharm-intensities-mu3
                     also the THIRD dipole derivative d3(mu)/dq dq dq, the
                     (R,R,R,F) route on the 2n+2 engine. IMPLIES
                     --anharm-intensities. EXPENSIVE and off by default.
  --opt-excited K    optimize the geometry of EXCITED state K (1-based) on the
                     ANALYTIC excited-state gradient. Requires --td N with
                     N >= K; solving extra roots is what makes a crossing
                     visible. The root is TRACKED by its amplitude vector, not
                     by its index: a crossing is reported and the gradient
                     re-solved at the followed root, and a character change is
                     reported rather than followed silently. With --opt,
                     the ground state is optimized first. The adiabatic
                     excitation energy requires both converged optimizations.
                     Writes
                     <input>.opt-excited.xyz and, with --opt-traj, a separate
                     .excited.xyz trajectory. In a
                     cell the atoms relax at fixed lattice, with --kpoints
                     those of the supercell.
  --fc-spectrum PATH Franck-Condon vibronic band of the state --opt-excited
                     located: the Duschinsky rotation J and displacement K
                     between the two OPTIMIZED geometries (Eckart-aligned,
                     with J's orthogonality MEASURED), then the
                     multidimensional FC factors by the Doktorov recursion.
                     Needs --opt-excited K and --td N. Writes a
                     self-describing stick + broadened spectrum whose header
                     states the axis, convergence, truncation and sum rule.
                     The absolute axis requires two converged optimizations
                     and two converged analytic Hessians. Otherwise the
                     available harmonic progression uses a relative axis.
  --fc-max-quanta N  largest quanta in any single mode (default 4)
  --fc-max-total N   largest TOTAL quanta over all modes (default 6). Both
                     appear in the spectrum header, and the sum rule reports
                     what fraction of the band the truncation captured.
  --fc-broadening CM Gaussian width of the written vibronic spectrum
                     (default 100 cm^-1)
  --hall-conductivity N1 N2 N3 A,B OFFSET NU,NV D
                     insulating Hall conductance on oriented reciprocal axes A,B (1..3),
                     transverse fractional OFFSET, plane mesh NU,NV and layer repeat D in bohr;
                     report the spin-summed sheet in S and the checked stack conversion in S/m
  --hall-spin S      optional alpha/beta channel on an unrestricted Hall reference
  --vibronic-absorption PATH   absolute molecular absorption lines from the two FC geometries
  --vibronic-origin CM         supplied absolute 0-0 wavenumber; otherwise requires converged optimizations and Hessians
  --vibronic-temperature K     initial harmonic populations (default 0 K)
  --herzberg-teller            include the analytic electric dipole gradient, lowest isolated TDA singlet
  --vibronic-initial-quanta N  maximum initial quanta per mode (default 4)
  --vibronic-initial-total N   maximum total initial quanta (default 6)
  --vibronic-grid MIN MAX STEP Gaussian absorption cross section in cm^2/molecule on a cm^-1 grid
                               --fc-max-quanta, --fc-max-total and --fc-broadening select final states and width
  --floquet OMEGA,FIELD    fixed molecular Hamiltonian in a monochromatic field (atomic units)
                           (restricted singlet, or one frozen problem per spin channel for --uhf)
  --floquet-polarization X,Y,Z   linear polarization direction (default 0,0,1)
  --floquet-cutoff M       photon sectors -M through +M (default 4)
  --floquet-harmonics N    highest electronic dipole harmonic (default 3)
  --floquet-phase RAD      field phase (default 0)
  --floquet-ramp-steps N   amplitude increments used to follow occupied branches (default 6)
  --ionic-parent-excitations N      parent-to-ion attachment gaps (Eh), dipoles (e bohr), and strengths
  --ionic-parent-gradient K         analytic nuclear gradient of parent-orthogonal root K (1-based)
  --ionic-attachment-gradient K     analytic nuclear gradient of frozen-core attachment root K (1-based)
  --ionic-parent-hessian K          analytic Cartesian Hessian of parent-orthogonal root K (1-based)
  --ionic-attachment-hessian K      analytic Cartesian Hessian of frozen-core attachment root K (1-based)
  --extended-ground-gradient        analytic Cartesian gradient of the self-consistent augmented ground state
  --extended-tda-gradient K         analytic Cartesian gradient of augmented TDA root K (1-based)
  --extended-rpa-gradient K         analytic Cartesian gradient of augmented full RPA root K (1-based)
  --extended-ground-hessian         analytic Cartesian Hessian of the self-consistent augmented ground state
  --extended-tda-hessian K          analytic Cartesian Hessian of augmented TDA root K (1-based)
  --extended-rpa-hessian K          analytic Cartesian Hessian of augmented full RPA root K (1-based)
  --ionic-spin-orbit-excitations N  atomic Fr, Ra+ and Lr16+ spin-orbit gaps and strengths
  --ionic-two-component-excitations N  molecular two-component attachment levels and lines with
                     Fr, Ra or Lr spin-orbit cores (doublet parent, closed-shell ion)
  --ionic-mcd-curie N  Faraday C for N atomic spin-orbit multiplets of Fr, Ra+ or Lr16+
  --ionic-mcd-temperature K  ground-multiplet population temperature (default 300 K)
  --molecular-mcd-curie N  weak-field population contribution of N complete CI bands
                     Includes active-electron Coulomb, SOC and orbital plus spin Zeeman.
                     Requires --mcd-guide-charge, --mcd-active-orbitals and a SOC source.
  --mcd-guide-charge Q     charge of the even-electron restricted g-xTB guide
  --mcd-active-orbitals N  consecutive spatial orbitals retained for CI, up to six
  --mcd-frozen-orbitals N  doubly occupied orbitals frozen below the window (default 0)
  --mcd-temperature K     molecular ground-multiplet population temperature (default 300 K)
  --extended-tda N                   self-consistent augmented g-xTB/HF TDA absorption
  --extended-rpa N                   self-consistent augmented g-xTB/HF full RPA absorption
  --ionic-attachment-excitations N  absorption from the lowest bound attachment manifold
  --ionic-virtuals   frozen ionic-core attachment levels in Hartree
  --ionic-shells N   even-tempered radial functions per atom and angular momentum (default 4)
  --ionic-exponent A  largest added exponent in inverse square bohr (default 0.25)
  --ionic-ratio B    successive Gaussian exponent divisor (default 3)
  --ionic-max-l L    largest added angular momentum, 0 through 2 (default 1)
  --ionic-multiplicity M  spin multiplicity of the ion after removal of one electron
  --ionic-metric-cutoff T  relative overlap rank threshold (default 1e-9)
  --ionic-memory-limit MIB  largest memory for the dense arrays of the ionic and extended
                     models (default: the memory that the system reports as available)
  --nexafs           calculate site-resolved C, N and O K-edge absorption
  --nexafs-absorber N  select one primitive atom (1-based; default all C/N/O sites)
  --nexafs-element C|N|O  select all absorbers of this element
  --nexafs-polarization X,Y,Z  incident linear polarization (default isotropic)
  --nexafs-range LO,HI  absolute energy grid endpoints in eV
  --nexafs-step EV   maximum grid spacing in eV (default 0.1)
  --nexafs-width EV  Gaussian FWHM in eV (default 1.0)
  --nexafs-cell N1 N2 N3  neutral supercell and commensurate k grid
  --nexafs-save FILE  save discrete lines, broadened spectrum and model description
  --xanes            ALWAYS REFUSES, by design. g-xTB is a VALENCE-ONLY
                     model: it carries no core shells, so the initial state
                     of a core-level transition does not exist in it.
                     Use --nexafs for the localized-core C, N and O model.
  --exafs            EXAFS chi(k) from a single-scattering path expansion,
                     plus its windowed transform to R space. Molecular and
                     periodic (the periodic path list is the lattice image
                     sum). Requires --exafs-absorber, --exafs-s02,
                     --exafs-mfp and --exafs-scattering; every one of those
                     is refused by name if missing, BEFORE anything runs.
                     There is no E0 and no energy axis: the abscissa is k.
  --exafs-absorber N the absorbing atom, 1-based. No default: the spectrum
                     belongs to one site.
  --exafs-s02 X      the amplitude reduction factor S0^2. A REQUIRED INPUT —
                     a many-body intrinsic-loss factor this ground-state
                     model does not compute, and never defaulted.
  --exafs-mfp A      the photoelectron mean free path in Angstrom. A
                     REQUIRED INPUT — an inelastic loss length, not a
                     ground-state property, and never modelled here.
  --exafs-scattering FILE
                     the |F(k)| and phi(k) table, one block per element. The
                     file MUST carry a '# provenance:' line; a table without
                     one is refused, because numbers whose origin is 'a table
                     I found' cannot be reported next to this crate's own.
  --exafs-save PATH  spectrum file (default <input>.exafs.dat). Header states
                     the k window, the Hanning taper, the k-weight, where
                     sigma^2 came from, every scattering provenance line, and
                     what the R axis is NOT.
  --exafs-rpath X    longest half-path kept, Angstrom (default 6)
  --exafs-krange KMIN,KMAX,KSTEP
                     the k window in Angstrom^-1 (default 3,12,0.05)
  --exafs-kweight N  k^N weighting of the transform (default 2)
  --exafs-window X   Hanning taper at each end of the k window, Angstrom^-1
                     (default 1). Refused if wider than half the window.
  --exafs-temperature K
                     temperature of the computed sigma^2 (default 300)
  --exafs-sigma2 S1,S2,...
                     supply sigma^2 per path or coordination shell in Angstrom^2 instead of
                     computing it. Without this flag sigma^2 comes from this
                     crate's OWN analytic Hessian — the mean-square RELATIVE
                     displacement over the Eckart-projected modes — which is
                     the connection a standalone EXAFS code cannot make. It
                     is never defaulted to zero: sigma^2 = 0 is the physical
                     claim of a rigid lattice at T = 0.
  --exafs-qgrid N1 N2 N3
                     the commensurate phonon q grid of a PERIODIC cell, whose
                     sigma^2 is a sum over the Brillouin zone (one analytic
                     Hessian of the N1 x N2 x N3 supercell). A periodic cell
                     takes this flag or --exafs-sigma2; converge sigma^2 in it.
  --anharm-route analytic|mode-differenced
                     which route --anharm takes. analytic (the default) uses
                     route (a) wherever it applies and falls back to route (b)
                     with the reason printed; mode-differenced forces route
                     (b). The run PRINTS the route it took and, with it,
                     whether the Phi_iijj that VPT2 reads are the ANALYTIC
                     2n+2 fourth nuclear derivative (route a) or a second
                     difference of the analytic Hessian (route b).
  --etemp KELVIN     electronic temperature for the Fermi filling (default 0 =
                     integer aufbau filling, which is what reproduces g-xTB
                     v2.0.1). At a finite temperature the variational quantity
                     is the Mermin FREE energy A = E - T*S_el, so the report
                     adds electronic_entropy and free_energy lines. Forces and
                     the stress ARE -dA/dR of the smeared run (the
                     energy-weighted density is built from the same Fermi
                     occupations as the density; measured to
                     3.6e-8 Eh/bohr against a finite difference of A).
                     The unified Fermi-Dirac response uses occupation and
                     chemical-potential derivatives, including the finite
                     degenerate limit. Support is property-specific: metallic
                     DFPT is available, while routes that require an integer
                     reference (including the built-in optimizers) refuse
                     finite temperature. Read the property diagnostics.

Neural-network parameters (EXPERIMENTAL; NN-xTB, Nat. Commun. 17:7302 (2026)):
  --nn PATH          load a GXNN checkpoint and shift g-xTB's parameters PER ATOM
                     from each atom's environment, so two carbons in different
                     groups no longer share a hardness. The functional form is
                     unchanged; only where the numbers come from changes.
                     WITHOUT a checkpoint nothing changes, and an untrained
                     checkpoint is bit-identical to no checkpoint.
                     The forces, --opt, --stress, --cell-opt, --hessian, --ir
                     and --raman differentiate the NN energy itself: the shifts
                     follow the atoms and the cell, for closed and open shells.
                     So do --anharm, --phonons, --elastic, --eos, --toec,
                     --cubic-fc, --born-charges, --piezo and their relatives.
                     Refused: --molden, --dc, --td-state, --td-hessian, MRSF,
                     --magnetizability-gradient, --roa, --vibronic-absorption,
                     and --ir / --raman of a cell (--crystal-ir runs).
                     This flag is INFERENCE; `gxtb-rs-train` produces
                     checkpoints (docs/nn-xtb.md).

Divide-and-conquer (EXPERIMENTAL; DC-g-xTB, ChemRxiv 10.26434/chemrxiv.15007156/v1):
  --dc               solve the SCF on overlapping subsystems sharing ONE chemical
                     potential, instead of diagonalizing the whole molecule. The
                     reported energy is the ELECTRONIC Mermin free energy
                     A = E - T*S_el at a default 300 K, over ALL terms (the
                     single-subsystem limit reproduces the production total
                     exactly). A gradient is reported with it, and the report
                     says why it is approximate: the Yang-Lee DC energy is not
                     variational, so the ordinary assembly evaluated at the DC
                     density carries a residual nothing removes.
                     --dc prints the DC report INSTEAD of the standard energy
                     report, so it REFUSES every property flag rather than
                     dropping it. Two reasons, each named by its own refusal:
                     the orbital and response family (--polarizability,
                     --alpha-omega, --beta, --gamma, --td*, --opt-excited,
                     --fc-spectrum, --magnetizability, --hyperfine,
                     --nmr-shielding, --j-couplings, --spin-susceptibility,
                     --spin-couplings, --magnon,
                     --stab*, --orbitals*, --molden, --response-save, --bands,
                     --dos) because DC never forms the full-system MOs those
                     are properties of -- the subsystem eigenvalues pool into a
                     density of states, and the MO coefficients are the cubic
                     step DC exists to remove; and the derivative family
                     (--opt*, --cell-opt, --hessian*, --ir, --raman, --anharm*,
                     --exafs, --elastic*, --eos, --toec, --foec, --*-fc,
                     --cubic-along, --cubic-block, --cubic-tensor,
                     --quartic-along, --quartic-block, --quartic-tensor,
                     --quartic-cartesian, --phonons, --gruneisen,
                     --phonon-thermo, --*-dielectric*, --born-charges,
                     --berry-polarization, --piezo) because those legs re-enter
                     the calculator with no DC solver installed, and because a
                     second derivative of an ungated residual has no accuracy
                     statement to make.
                     --stress IS supported: --dc --stress takes the DC stress on
                     the run's OWN partition and electronic temperature through
                     dc_stress_report. Periodic input; exact in the
                     single-subsystem limit (it reproduces the production Gamma
                     tensor, gated in tests/dc_periodic.rs) and carrying the
                     same Yang-Lee residual on a real partition.
  --dc-cent A        central-region radius in Angstrom (default 7)
  --dc-buf A         buffer thickness in Angstrom (default 5)
  --dc-smooth SCHEME smooth partition weights, 'becke:K' or 'erf:SIGMA_ANGSTROM'
                     (for example becke:3), instead of the default hard assignment. A convergence aid
                     for delocalized systems ONLY: it over-binds, the bias does
                     not cancel between a complex and its fragments, and it is
                     unsuitable for NVE dynamics.
  --dc-preset NAME   'conservative' (7/6 A, hard) or 'delocalized' (8/5 A, Becke
                     k=3, 3000 K unless --etemp says otherwise)

Periodic (3D bulk, 2D slabs, 1D chains; NO official oracle -- validated by internal
machine-precision gates only, see src/periodic/THEORY.md):
  input              extended-XYZ with Lattice=\"ax ay az bx by bz cx cy cz\"
                     (ASE row vectors, same unit as the coordinates) enables the
                     periodic Γ-point BvK single point (energy + analytic forces);
                     an optional pbc=\"T T F\" on the same line sets the per-axis
                     periodicity (absent = T T T; F F F = a molecule, the
                     Lattice is dropped as ASE does)
  --pbc T|F T|F T|F  per-axis periodicity of the three lattice vectors, e.g.
                     --pbc T T F for a slab periodic along a1 and a2 with a3
                     spanning the vacuum, --pbc T F F for a chain along a1.
                     Accepted when the file has a Lattice= and no pbc=, or
                     agrees with the file's pbc=; a disagreement is an error
                     (the two spell different systems), and so is --pbc with a
                     periodic flag on a file without a Lattice=.
                     WHAT IS EXACT: every real-space lattice sum (overlap/H0
                     folds, repulsion, CN, D4, EEQ-BC, the short-range halves
                     of the Coulomb/AES splits, the softmin exchange window,
                     ACP, H0-anisotropy) images ONLY the periodic axes, so the
                     slab is a slab and a chain a chain there; T T T is the
                     historical bulk, bit for bit.
                     WHAT IS APPROXIMATE AND GATED: the electrostatics stays on
                     the 3D Ewald sum over the vacuum-padded cell, i.e. the
                     energy of an infinite STACK of copies. For a slab the sum
                     contains the slab dipole term (Yeh-Berkowitz), which
                     removes the uniform field between the copies in the
                     energy, the orbital energies and every derivative: a
                     polar slab is computed like any other, and orbital
                     energies are measured from the middle of the two vacuum
                     levels. After the SCF the run evaluates (a) that term
                     (for a chain the estimate 2*pi*M_perp^2/V, which is NOT
                     in the energy), (b) a rigorous bound on the remaining
                     replica interaction (exponential in the vacuum for slabs,
                     1/L_vac^4 for chains) and, for a slab, (c) the step of
                     the electrostatic potential from one side to the other,
                     prints them, and REFUSES the run when the bound exceeds
                     1e-6 Eh per cell (invalid input naming the vacuum that
                     would do) or when a chain has a dipole across it (not
                     implemented; roadmap the Ewald structure-factor route).
                     A charged slab/chain is refused before the SCF (the
                     neutralizing background would fill the vacuum).
                     --stress on a slab/chain is the affine-strain derivative
                     (1/V) dE/deps of the computed energy, all nine components,
                     FD-gated: the components along a vacuum axis are the
                     affine virial there (NOT a lattice property) and V
                     includes the vacuum. --cell-opt, --elastic, --toec,
                     --foec and --gruneisen are refused for slabs/chains
                     (roadmap strain response), and so are --dielectric-tensor,
                     --born-charges and --berry-polarization: each normalizes
                     by 1/V over a 3D cell (ε∞ = 1 + 4πα/V, the polarization
                     quantum a/V), which a vacuum axis does not provide.
                     --kpoints must be 1 along a vacuum axis;
                     --bands paths must stay in the periodic reciprocal
                     subspace. --phonons works (its force constants are the
                     masked real-space ones), but --nac is refused: the
                     non-analytic LO-TO term is a DIFFERENT q->0 limit in 2D
                     and 1D, not an approximation the vacuum converges
                     (roadmap the Ewald structure-factor route).
  --kpoints N1 N2 N3 Γ-centered k-grid via the BvK supercell engine (energies and
                     forces are per SUPERCELL = N1*N2*N3 primitive cells).
                     With --uhf N the unpaired electrons are per primitive
                     cell, parallel in all cells, and each spin channel has its
                     own Fermi level
  --kpoints-symmetry fold the k grid onto its time-reversal irreducible set
                     (H(-k) = H(k)*, so k and -k contribute identically to the
                     real-space density). Saves about half the eigensolves on a
                     grid with genuine +/-k pairs; a grid of only TRIM points
                     (e.g. 2x1x1 = Gamma + zone boundary) reduces to itself.
                     Opt-in: the reduced path fills through the WEIGHTED Fermi
                     solver, which is mathematically but not bit-wise identical
                     to the count-conserving one used by default.
  --bands PATH       band structure along a k path, e.g. 'G:0.5,0,0:M=0.5,0.5,0:G'.
                     Vertices are FRACTIONAL coordinates of the PRIMITIVE
                     reciprocal lattice, separated by ':', optionally labelled
                     LABEL=f1,f2,f3. Only G (Gamma) is accepted as a bare name:
                     X/M/K/L mean different coordinates on different Bravais
                     lattices, so they are refused rather than guessed.
                     Requires --kpoints. The bands are a Fourier interpolation
                     on the torus, so their resolution is the k GRID's -- a
                     denser path smooths the curve without adding information.
  --bands-points N   points per path segment (default 41)
  --bands-save PATH  write the band structure as a text table
  --dos              density of states, Gaussian-broadened over the SCF k grid
                     (states/Eh per primitive cell). Requires --kpoints. An
                     open shell reports alpha, then beta, as does --bands
  --dos-broadening X Gaussian sigma in eV (default 0.1)
  --dos-points N     energy grid points (default 2001)
  --dos-save PATH    write the density of states as a text table
  --stress           stress tensor sigma = (1/V) dE/deps (analytic, single SCF)
                     + pressure in GPa
  --cell-opt         combined geometry + cell relaxation (analytic forces +
                     analytic stress for supported references, FD fallback
                     otherwise; writes extended-XYZ with the relaxed Lattice=)
  --bfield Bx,By,Bz  UNIFORM EXTERNAL MAGNETIC FIELD (a.u.; 1 a.u. = 1715.3 T).
                     Converges the SCF IN the field with GIAO London phases and
                     a COMPLEX Fock, and prints E(B), E(B)-E(0) and the
                     measured Hermiticity defect. The pair-midpoint model
                     also gives analytic nuclear gradients at integer
                     occupations. Restricted and collinear open-shell
                     molecular references are supported. Open shell adds
                     the spin-Zeeman term.
  --bfield-full-phase  evaluate the London phase as the full OPERATOR inside
                     the molecular integrals, including generated H0
                     anisotropy and the AES multipoles. Available for
                     restricted and collinear open-shell SCF energies.
                     Use --polarizability for the static electric response
                     on the same finite-field state.
                     The analytic finite-field nuclear gradient requires
                     the pair-midpoint model.
  --bfield-no-tmag   drop the T^mag kinetic extension. It is a DECLARED model
                     extension, not a consequence of the phase, and this is
                     how you measure what it contributes
  note: --efield is rejected under PBC because a FINITE applied field is not in
        the periodic SCF -- not because of the position operator, which is a
        different obstruction. --polarizability/--ir/--raman are molecular; the
        PERIODIC dielectric response exists and is reached by
        --dielectric-tensor / --static-dielectric / --born-charges, built on the
        d/dk covariant derivative. --td runs under PBC in the VELOCITY gauge
        (the length-gauge f column is zero there; read f_vel)
"
    );
}
