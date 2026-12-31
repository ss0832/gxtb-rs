# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""X-ray absorption methods of the ASE calculator."""

from __future__ import annotations

from . import gxtb_native
from ._ase_context import CalculatorContext


class XrayMethods:
    """Access to X-ray spectra on an ASE structure."""

    def get_exafs(
        self: CalculatorContext,
        absorber,
        s02,
        mean_free_path,
        atoms=None,
        scattering=None,
        scattering_path=None,
        sigma_squared=None,
        path_cutoff=6.0,
        path_merge_tolerance=0.02,
        k_min=3.0,
        k_max=12.0,
        k_step=0.05,
        k_weight=2,
        window_taper=1.0,
        r_max=6.0,
        r_step=0.02,
        temperature=300.0,
        minimum_frequency_cm=50.0,
        qgrid=None,
    ):
        """EXAFS chi(k) and its windowed transform to R. Molecular AND periodic.

        EXAFS uses a k axis. The separate get_nexafs method computes C, N and O
        K-edge near-edge spectra on an energy axis.

        ``absorber`` is 1-based. ``s02`` and ``mean_free_path`` (Angstrom) are
        REQUIRED INPUTS this model does not compute, and so is the scattering
        table: pass EITHER ``scattering`` (the table text) or
        ``scattering_path`` (a file), never both, and the table must carry a
        ``# provenance:`` line that comes back in
        ``result["scattering_provenance"]``.

        Without ``sigma_squared`` the Debye-Waller factor comes from THIS
        calculator's own analytic Hessian at ``temperature`` -- the
        mean-square RELATIVE displacement over the Eckart-projected modes --
        which is the connection a standalone EXAFS code cannot make. It is
        never defaulted to zero. A periodic cell takes ``sigma_squared`` or
        ``qgrid=(n1, n2, n3)``, the commensurate phonon q grid over which its
        sigma^2 is summed (one analytic supercell Hessian). Converge the
        result in the grid.

        The analytic Hessian used for Debye-Waller factors contributes its
        convergence and provenance to the report. ``result["hessian"]`` is
        ``None`` with ``sigma_squared`` and for a cell.

        ``result["r"]`` is the transform coordinate, NOT a bond length.
        """
        atoms = self._resolve_atoms(atoms)
        periodic = bool(atoms.pbc.any())
        if sigma_squared is None:
            self._require_element_masses(atoms, "get_exafs with Hessian Debye-Waller factors")
        extra = {}
        if periodic:
            numbers, positions, cell = self._periodic_arrays(atoms, "get_exafs")
            extra["cell"] = cell
        else:
            numbers, positions = self._molecular_arrays(atoms, "get_exafs")
        if scattering is not None:
            extra["scattering"] = str(scattering)
        if scattering_path is not None:
            extra["scattering_path"] = str(scattering_path)
        if sigma_squared is not None:
            extra["sigma_squared"] = [float(value) for value in sigma_squared]
        if qgrid is not None:
            if self._kpoints_argument() is not None:
                raise ValueError(
                    "get_exafs: kpts= cannot be combined with qgrid=. The supercell of "
                    "the phonon q grid is itself the electronic k sampling"
                )
            extra["qgrid"] = [int(n) for n in qgrid]
        return self._record(gxtb_native.exafs(
            numbers,
            positions,
            int(absorber),
            float(s02),
            float(mean_free_path),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            path_cutoff=float(path_cutoff),
            path_merge_tolerance=float(path_merge_tolerance),
            k_min=float(k_min),
            k_max=float(k_max),
            k_step=float(k_step),
            k_weight=int(k_weight),
            window_taper=float(window_taper),
            r_max=float(r_max),
            r_step=float(r_step),
            temperature=float(temperature),
            minimum_frequency_cm=float(minimum_frequency_cm),
            **extra,
            **self._scf_conditions(periodic=periodic, derived="get_exafs"),
            **self._response_conditions(),
        ))

    def get_nexafs(self: CalculatorContext, atoms=None, absorber=None, **kwargs):
        """Calculate site-resolved K-edge absorption. The optional absorber is 1-based."""
        atoms = self._resolve_atoms(atoms)
        periodic = bool(atoms.pbc.any())
        if periodic:
            numbers, positions, cell = self._periodic_arrays(atoms, "get_nexafs")
            kwargs["cell"] = cell
            kwargs["replication"] = self._grid_for("get_nexafs", kwargs.get("replication"), (1, 1, 1))
        else:
            numbers, positions = self._molecular_arrays(atoms, "get_nexafs")
        return self._record(gxtb_native.nexafs(
            numbers, positions, absorber=absorber, charge=self.charge, uhf=self.uhf,
            params=self.params, **self._scf_conditions(periodic=periodic, derived="get_nexafs"),
            **kwargs,
        ))

    def get_xanes(self: CalculatorContext, atoms=None, **_kwargs):
        """ALWAYS RAISES NotImplementedError, by design.

        The valence-only g-xTB basis has no initial core state. Use
        get_nexafs to add a localized 1s state and calculate C, N and O
        K-edge spectra.
        """
        del atoms
        return gxtb_native.xanes()
