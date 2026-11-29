// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! 9-component dual numbers for the exact ATM triple gradients.

use super::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dual9 {
    pub(crate) value: f64,
    pub(crate) deriv: [f64; 9],
}

impl Dual9 {
    pub(crate) fn constant(value: f64) -> Self {
        Self {
            value,
            deriv: [0.0; 9],
        }
    }

    pub(crate) fn variable(value: f64, idx: usize) -> Self {
        let mut deriv = [0.0; 9];
        deriv[idx] = 1.0;
        Self { value, deriv }
    }

    pub(crate) fn sqrt(self) -> Self {
        let value = self.value.sqrt();
        let scale = 0.5 / value;
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = self.deriv[idx] * scale;
        }
        Self { value, deriv }
    }

    pub(crate) fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        let value = self.value.powi(n);
        let scale = f64::from(n) * self.value.powi(n - 1);
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = scale * self.deriv[idx];
        }
        Self { value, deriv }
    }

    pub(crate) fn erf(self) -> Self {
        let value = erf(self.value);
        let scale = 2.0 * (-self.value * self.value).exp() / std::f64::consts::PI.sqrt();
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = scale * self.deriv[idx];
        }
        Self { value, deriv }
    }
}

impl Add for Dual9 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = self.deriv[idx] + rhs.deriv[idx];
        }
        Self {
            value: self.value + rhs.value,
            deriv,
        }
    }
}

impl Sub for Dual9 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = self.deriv[idx] - rhs.deriv[idx];
        }
        Self {
            value: self.value - rhs.value,
            deriv,
        }
    }
}

impl Mul for Dual9 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = self.deriv[idx] * rhs.value + self.value * rhs.deriv[idx];
        }
        Self {
            value: self.value * rhs.value,
            deriv,
        }
    }
}

impl Div for Dual9 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        let denom = rhs.value * rhs.value;
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = (self.deriv[idx] * rhs.value - self.value * rhs.deriv[idx]) / denom;
        }
        Self {
            value: self.value / rhs.value,
            deriv,
        }
    }
}

impl Neg for Dual9 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        let mut deriv = [0.0; 9];
        for (idx, d) in deriv.iter_mut().enumerate() {
            *d = -self.deriv[idx];
        }
        Self {
            value: -self.value,
            deriv,
        }
    }
}

pub(crate) fn dual_positions(coords: [[f64; 3]; 3]) -> [[Dual9; 3]; 3] {
    let mut out = [[Dual9::constant(0.0); 3]; 3];
    for atom in 0..3 {
        for axis in 0..3 {
            out[atom][axis] = Dual9::variable(coords[atom][axis], 3 * atom + axis);
        }
    }
    out
}

pub(crate) fn dual_vec_sub(lhs: [Dual9; 3], rhs: [Dual9; 3]) -> [Dual9; 3] {
    [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
}

pub(crate) fn dual_vec_neg(value: [Dual9; 3]) -> [Dual9; 3] {
    [-value[0], -value[1], -value[2]]
}

pub(crate) fn dual_dot(lhs: [Dual9; 3], rhs: [Dual9; 3]) -> Dual9 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

pub(crate) fn dual_norm(value: [Dual9; 3]) -> Dual9 {
    dual_dot(value, value).sqrt()
}
