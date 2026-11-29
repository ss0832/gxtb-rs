#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Check water's perpendicular polarizability in its actual molecular frame.

Tolerance is fixed here before execution. This checks internal consistency,
not agreement of the minimal-basis model with experimental polarizabilities.
"""
import json
import numpy as np
from gxtb_rs import gxtb_native as gx

z = np.array([8, 1, 1])
r = np.array([[0., 0., .117], [0., .757, -.469], [0., -.757, -.469]]) * 1.8897261246257702
normal = np.cross(r[1]-r[0], r[2]-r[0])
normal /= np.linalg.norm(normal)
settings = dict(scf_energy_tol=1e-12, scf_density_tol=1e-12, scf_residual_tol=1e-12)
response = gx.polarizability(z, r, **settings)
assert response['converged'], response
tensor = np.asarray(response['tensor'])
alpha = float(normal @ tensor @ normal)
differences = []
for step in (1e-3, 5e-4, 2.5e-4):
    plus = gx.single_point(z, r, efield=step*normal, **settings)
    minus = gx.single_point(z, r, efield=-step*normal, **settings)
    differences.append(float(normal @ (np.asarray(plus['dipole']) - np.asarray(minus['dipole'])) / (2*step)))
richardson = (4*differences[-1]-differences[-2])/3
# Cyclic axis permutation: the normal is no longer the original x axis.
rotation = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
rotated = gx.polarizability(z, r @ rotation.T, **settings)
assert rotated['converged'], rotated
covariance_error = float(np.max(np.abs(np.asarray(rotated['tensor'])-rotation@tensor@rotation.T)))
report = dict(normal=normal.tolist(), tensor=tensor.tolist(), alpha_perpendicular=alpha,
              field_steps=[1e-3,5e-4,2.5e-4], dipole_differences=differences,
              richardson=richardson, absolute_error=abs(alpha-richardson),
              covariance_error=covariance_error, warnings=response['warnings'],
              tolerance=dict(absolute=2e-6, relative=1e-4, covariance=1e-7))
print(json.dumps(report, indent=2), flush=True)
assert abs(alpha-richardson) <= 2e-6 + 1e-4*abs(richardson)
assert covariance_error <= 1e-7
