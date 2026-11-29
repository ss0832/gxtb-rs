// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Bloch diagonalization of the self-consistent BvK spinor Fock.
//!
//! The full Γ-centered mesh is the finite Fourier representation of the
//! Born–von Kármán cell. The use of translation eigenstates follows
//! [Bloch](https://doi.org/10.1007/BF01339455), with the lattice, image and
//! phase conventions in `periodic/THEORY.md`.

use faer::{Mat, c64};

use super::{
    ComplexBlock, SpinBlockDensity, SpinBlockOperator, SpinorBands, SpinorOrbitals, SpinorSolution,
    fill_thermal_spinors,
};
use crate::error::{GxtbError, Result};
use crate::integrals::kscf::{
    KpointSpec, SpinorImageOperator, extract_home_row_blocks, spinor_bloch_matrix,
};
use crate::matrix::Matrix;
use crate::molecule::{Molecule, dot};
use crate::periodic::complex::{ComplexMetric, unit_phase};

/// The translation group and geometry-fixed complex metrics of a spinor grid.
pub(crate) struct BlochPencil {
    spec: KpointSpec,
    metric: Vec<ComplexMetric>,
    /// k-major forward Fourier phases divided by sqrt(number of cells).
    coefficients: Vec<Vec<c64>>,
}

impl BlochPencil {
    pub(crate) fn new(
        torus: &Molecule,
        factors: [usize; 3],
        overlap: &Matrix,
        ao_shell: &[usize],
        shell_atoms: &[usize],
    ) -> Result<Self> {
        let lattice = torus
            .cell()
            .ok_or_else(|| invalid("a periodic lattice is required"))?;
        let spec = KpointSpec::from_supercell(lattice, factors, overlap.nrows())?;
        spec.validate_ao_layout(ao_shell, shell_atoms, torus.len())?;
        let images = extract_home_row_blocks(overlap, spec.nao_prim, spec.n_cells());
        require_circulant(&spec, overlap, &images)?;
        let overlap_images = SpinorImageOperator::from_collinear(&images, &images)?;
        let metric = spec
            .kpoints
            .iter()
            .map(|k| {
                let s = spinor_bloch_matrix(&overlap_images, &spec.translations, k.cartesian)?;
                ComplexMetric::new(&s)
            })
            .collect::<Result<Vec<_>>>()?;
        let weight = 1.0 / spec.n_cells() as f64;
        if spec.kpoints.len() != spec.n_cells()
            || spec
                .kpoints
                .iter()
                .any(|k| (k.weight - weight).abs() > 1e-14)
        {
            return Err(invalid(
                "the spinor grid must contain all equally weighted BvK sectors",
            ));
        }
        let coefficients = spec
            .kpoints
            .iter()
            .map(|k| {
                spec.translations
                    .iter()
                    .map(|&t| unit_phase(dot(k.cartesian, t)) * weight.sqrt())
                    .collect()
            })
            .collect();
        Ok(Self {
            spec,
            metric,
            coefficients,
        })
    }

    pub(super) fn translation_average(&self, density: &SpinBlockDensity) -> SpinBlockDensity {
        let average = |block: &ComplexBlock| ComplexBlock {
            re: average_matrix(&self.spec, &block.re),
            im: average_matrix(&self.spec, &block.im),
        };
        SpinBlockDensity {
            aa: average(&density.aa),
            ab: average(&density.ab),
            ba: average(&density.ba),
            bb: average(&density.bb),
        }
    }

    fn fock_images(&self, fock: &SpinBlockOperator) -> Result<SpinorImageOperator> {
        let spec = &self.spec;
        let n = spec.nao_prim;
        let cells = spec.n_cells();
        let extract = |block: &ComplexBlock| -> Result<Vec<ComplexBlock>> {
            let re = extract_home_row_blocks(&block.re, n, cells);
            let im = extract_home_row_blocks(&block.im, n, cells);
            require_circulant(spec, &block.re, &re)?;
            require_circulant(spec, &block.im, &im)?;
            Ok(re
                .into_iter()
                .zip(im)
                .map(|(re, im)| ComplexBlock { re, im })
                .collect())
        };
        Ok(SpinorImageOperator {
            blocks: [
                [extract(&fock.aa)?, extract(&fock.ab)?],
                [extract(&fock.ba)?, extract(&fock.bb)?],
            ],
        })
    }

    /// The actual SCF Fock on each BvK sector, in spin-major AO order.
    pub(crate) fn fock_stack(&self, fock: &SpinBlockOperator) -> Result<Vec<Mat<c64>>> {
        let spec = &self.spec;
        let images = self.fock_images(fock)?;
        spec.kpoints
            .iter()
            .map(|k| spinor_bloch_matrix(&images, &spec.translations, k.cartesian))
            .collect()
    }

    pub(super) fn solve(
        &self,
        fock: &SpinBlockOperator,
        electrons: usize,
        kt: f64,
    ) -> Result<SpinorSolution> {
        let spec = &self.spec;
        let n = spec.nao_prim;
        let cells = spec.n_cells();
        let n_super = n * cells;
        let spin_dim = 2 * n_super;
        if electrons > spin_dim {
            return Err(invalid("electron count exceeds the spinor grid capacity"));
        }
        let images = self.fock_images(fock)?;
        let states = spec
            .kpoints
            .iter()
            .zip(&self.metric)
            .map(|(k, metric)| {
                let matrix = spinor_bloch_matrix(&images, &spec.translations, k.cartesian)?;
                metric.solve(&matrix)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut levels: Vec<_> = states
            .iter()
            .enumerate()
            .flat_map(|(ik, eigen)| {
                eigen
                    .values
                    .iter()
                    .enumerate()
                    .map(move |(band, &energy)| (energy, ik, band))
            })
            .collect();
        levels.sort_by(|a, b| a.0.total_cmp(&b.0));
        let energies: Vec<f64> = levels.iter().map(|level| level.0).collect();
        if energies.iter().any(|energy| !energy.is_finite()) {
            return Err(invalid("a periodic spinor eigenvalue is nonfinite"));
        }
        if kt == 0.0
            && electrons > 0
            && electrons < spin_dim
            && energies[electrons] - energies[electrons - 1] <= 1.0e-10
        {
            return Err(invalid(
                "a zero-temperature Bloch spinor occupation crosses degenerate bands; use a finite electronic temperature",
            ));
        }
        let thermal = if kt > 0.0 {
            // The full grid has equal weights, so the fixed supercell electron
            // count and the primitive weighted count are the same equation.
            Some(fill_thermal_spinors(&energies, electrons, kt)?)
        } else {
            None
        };
        let mut re = Matrix::zeros(spin_dim, spin_dim);
        let mut im = Matrix::zeros(spin_dim, spin_dim);
        let mut band_occupations = vec![vec![0.0; 2 * n]; cells];
        for (column, &(_, k, band)) in levels.iter().enumerate() {
            band_occupations[k][band] = match &thermal {
                Some(state) => state.occupations[column],
                None => f64::from(column < electrons),
            };
            // Undo the Bloch decomposition in the same laboratory spin
            // gauge. All real-space density blocks follow from these columns.
            for spin in 0..2 {
                for cell in 0..cells {
                    let phase = self.coefficients[k][cell];
                    for ao in 0..n {
                        let value = phase * states[k].vectors[(spin * n + ao, band)];
                        let row = spin * n_super + cell * n + ao;
                        re[(row, column)] = value.re;
                        im[(row, column)] = value.im;
                    }
                }
            }
        }
        let orbitals = SpinorOrbitals {
            re,
            im,
            occupied: (0..electrons).collect(),
        };
        let density = match &thermal {
            Some(state) => orbitals.density_with_occupations(&state.occupations),
            None => orbitals.density(),
        };
        let bands = Some(SpinorBands {
            kpoints: spec.kpoints.clone(),
            energies: states.into_iter().map(|eigen| eigen.values).collect(),
            occupations: band_occupations,
        });
        Ok(SpinorSolution {
            energies,
            density,
            orbitals,
            thermal,
            bands,
        })
    }
}

fn average_matrix(spec: &KpointSpec, matrix: &Matrix) -> Matrix {
    let n = spec.nao_prim;
    let cells = spec.n_cells();
    let mut images = vec![Matrix::zeros(n, n); cells];
    for row_cell in 0..cells {
        for col_cell in 0..cells {
            let image = spec.torus_difference(row_cell, col_cell);
            for i in 0..n {
                for j in 0..n {
                    images[image][(i, j)] +=
                        matrix[(row_cell * n + i, col_cell * n + j)] / cells as f64;
                }
            }
        }
    }
    let mut average = Matrix::zeros(n * cells, n * cells);
    for row_cell in 0..cells {
        for col_cell in 0..cells {
            let image = spec.torus_difference(row_cell, col_cell);
            for i in 0..n {
                for j in 0..n {
                    average[(row_cell * n + i, col_cell * n + j)] = images[image][(i, j)];
                }
            }
        }
    }
    average
}

fn require_circulant(spec: &KpointSpec, matrix: &Matrix, images: &[Matrix]) -> Result<()> {
    let n = spec.nao_prim;
    let cells = spec.n_cells();
    let mut residual = 0.0_f64;
    for row_cell in 0..cells {
        for col_cell in 0..cells {
            let image = spec.torus_difference(row_cell, col_cell);
            for i in 0..n {
                for j in 0..n {
                    residual = residual.max(
                        (matrix[(row_cell * n + i, col_cell * n + j)] - images[image][(i, j)])
                            .abs(),
                    );
                }
            }
        }
    }
    if residual > 1e-9 * matrix.max_abs().max(1.0) {
        return Err(invalid(format!(
            "the primitive translation residual is {residual:.3e}"
        )));
    }
    Ok(())
}

fn invalid(message: impl std::fmt::Display) -> GxtbError {
    GxtbError::InvalidInput(format!("periodic spinor g-xTB: {message}"))
}
