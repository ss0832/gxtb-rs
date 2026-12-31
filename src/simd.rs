// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The instruction set of the vectorized loops, chosen at run time.
//!
//! The crate is compiled for the baseline of its target (SSE2 on x86-64), so
//! one binary runs everywhere. Loops written on [`Lanes`] and started through
//! [`dispatch`] are compiled a second time for AVX2, and the second copy runs
//! where the CPU offers it.
//!
//! # The instruction set does not enter a result
//!
//! [`Lanes`] always holds [`LANES`] numbers, whatever the width of a register,
//! and every operation on it is one IEEE operation per number. No operation is
//! fused (`a · b + c` rounds twice on both routes), and a sum over lanes has a
//! fixed order. The two copies therefore give the same bits, and a result does
//! not depend on the machine through these loops.
//!
//! # Choosing the route
//!
//! `GXTB_RS_SIMD=baseline` in the environment keeps the baseline copies;
//! `avx2` and `auto` (the default) use AVX2 where it is supported.

use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::atomic::{AtomicU8, Ordering};

use pulp::{Arch, Simd, WithSimd};

/// Name of the environment variable that chooses the route.
pub const SIMD_ENV: &str = "GXTB_RS_SIMD";

/// The instruction set a vectorized loop runs with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionSet {
    /// What the target guarantees: SSE2 on x86-64, NEON on 64-bit Arm.
    Baseline,
    /// AVX2 with the companions of x86-64-v3.
    Avx2,
}

impl InstructionSet {
    pub fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Avx2 => "avx2",
        }
    }

    /// Whether this CPU can run it.
    pub fn is_supported(self) -> bool {
        self.arch().is_some()
    }

    fn arch(self) -> Option<Arch> {
        match self {
            Self::Baseline => Some(Arch::Scalar),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => {
                static DETECTED: std::sync::OnceLock<Option<Arch>> = std::sync::OnceLock::new();
                *DETECTED.get_or_init(|| pulp::x86::V3::try_new().map(Arch::V3))
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            Self::Avx2 => None,
        }
    }

    /// The route for a request of [`SIMD_ENV`]; anything unknown or
    /// unsupported falls back to a route that runs.
    fn requested(request: Option<&str>) -> Self {
        match request.map(str::trim) {
            Some(name) if name.eq_ignore_ascii_case("baseline") => Self::Baseline,
            _ if Self::Avx2.is_supported() => Self::Avx2,
            _ => Self::Baseline,
        }
    }
}

const UNSET: u8 = 0;
const BASELINE: u8 = 1;
const AVX2: u8 = 2;

static ROUTE: AtomicU8 = AtomicU8::new(UNSET);

/// The route of the vectorized loops of this process.
pub fn instruction_set() -> InstructionSet {
    match ROUTE.load(Ordering::Relaxed) {
        BASELINE => InstructionSet::Baseline,
        AVX2 => InstructionSet::Avx2,
        _ => {
            let request = std::env::var(SIMD_ENV).ok();
            let route = InstructionSet::requested(request.as_deref());
            store(route);
            route
        }
    }
}

/// Fixes the route for the whole process; `false`, and no change, when the CPU
/// does not support it. Results do not depend on it (see the
/// [module documentation](self)), so it may change while others compute.
pub fn set_instruction_set(route: InstructionSet) -> bool {
    let supported = route.is_supported();
    if supported {
        store(route);
    }
    supported
}

fn store(route: InstructionSet) {
    let code = match route {
        InstructionSet::Baseline => BASELINE,
        InstructionSet::Avx2 => AVX2,
    };
    ROUTE.store(code, Ordering::Relaxed);
}

/// Runs `body` compiled for the chosen instruction set. Everything `body`
/// calls has to be `#[inline(always)]` to be compiled with it.
#[inline(always)]
pub(crate) fn dispatch<T>(body: impl VectorLoop<Output = T>) -> T {
    struct Run<B>(B);
    impl<B: VectorLoop> WithSimd for Run<B> {
        type Output = B::Output;

        #[inline(always)]
        fn with_simd<S: Simd>(self, _: S) -> B::Output {
            self.0.run()
        }
    }
    instruction_set().arch().unwrap_or(Arch::Scalar).dispatch(Run(body))
}

/// A loop for [`dispatch`]. `run` must be `#[inline(always)]`.
pub(crate) trait VectorLoop {
    type Output;
    fn run(self) -> Self::Output;
}

/// Numbers in a [`Lanes`].
pub(crate) const LANES: usize = 8;

/// Eight numbers that are computed together, on the registers the instruction
/// set has.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(align(64))]
pub(crate) struct Lanes(pub [f64; LANES]);

impl Lanes {
    pub(crate) const ZERO: Self = Self([0.0; LANES]);

    #[inline(always)]
    pub(crate) fn splat(x: f64) -> Self {
        Self([x; LANES])
    }

    /// The first [`LANES`] numbers of `source`, `fill` where it is shorter.
    #[inline(always)]
    pub(crate) fn load(source: &[f64], fill: f64) -> Self {
        let mut out = Self::splat(fill);
        for (lane, &value) in out.0.iter_mut().zip(source) {
            *lane = value;
        }
        out
    }

    #[inline(always)]
    pub(crate) fn map(mut self, f: impl Fn(f64) -> f64) -> Self {
        for lane in &mut self.0 {
            *lane = f(*lane);
        }
        self
    }

    #[inline(always)]
    fn zip(mut self, other: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        for (lane, other) in self.0.iter_mut().zip(other.0) {
            *lane = f(*lane, other);
        }
        self
    }

    /// The sum of the lanes, in a fixed order.
    #[inline(always)]
    pub(crate) fn sum(self) -> f64 {
        let [a, b, c, d, e, f, g, h] = self.0;
        ((a + e) + (c + g)) + ((b + f) + (d + h))
    }
}

impl Add for Lanes {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, |a, b| a + b)
    }
}

impl Sub for Lanes {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, |a, b| a - b)
    }
}

impl Mul for Lanes {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.zip(other, |a, b| a * b)
    }
}

impl Div for Lanes {
    type Output = Self;
    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self.zip(other, |a, b| a / b)
    }
}

impl Neg for Lanes {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.map(|a| -a)
    }
}

/// `eˣ` without a branch or a library call: `x = k ln 2 + r`, a Taylor
/// polynomial of degree 13 in `r`, times `2ᵏ`. Within 2 ulp for `|x| ≤ 708`,
/// clamped outside; NaN stays NaN.
#[inline(always)]
pub(crate) fn exp(x: Lanes) -> Lanes {
    x.map(crate::nn::simd::exp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `f` on every route this CPU has.
    fn on_every_route(mut f: impl FnMut(InstructionSet)) {
        for route in [InstructionSet::Baseline, InstructionSet::Avx2] {
            if route.is_supported() {
                assert!(set_instruction_set(route));
                f(route);
            }
        }
    }

    struct Everything<'a>(&'a [f64], &'a mut Vec<f64>);
    impl VectorLoop for Everything<'_> {
        type Output = f64;
        #[inline(always)]
        fn run(self) -> f64 {
            let mut total = Lanes::ZERO;
            for chunk in self.0.chunks(LANES) {
                let x = Lanes::load(chunk, 0.25);
                let y = exp(-(x * x)) * x + Lanes::splat(1.0 / 3.0) - x.map(f64::sqrt);
                self.1.extend(y.0);
                total = total + y;
            }
            total.sum()
        }
    }

    #[test]
    fn every_route_gives_the_same_bits() {
        let x: Vec<f64> = (0..1003).map(|k| 0.0137 * k as f64).collect();
        let mut seen: Vec<Vec<u64>> = Vec::new();
        on_every_route(|_| {
            let mut out = Vec::new();
            let total = dispatch(Everything(&x, &mut out));
            out.push(total);
            seen.push(out.iter().map(|v| v.to_bits()).collect());
        });
        // Against plain scalar arithmetic, so that one route alone is a test.
        for (index, &word) in seen[0].iter().take(x.len()).enumerate() {
            let x = x[index];
            let expected = crate::nn::simd::exp(-(x * x)) * x + 1.0 / 3.0 - x.sqrt();
            assert_eq!(word, expected.to_bits(), "{x}");
        }
        assert!(seen.iter().all(|other| *other == seen[0]));
    }

    #[test]
    fn requests_name_a_route_that_runs() {
        let best = if InstructionSet::Avx2.is_supported() {
            InstructionSet::Avx2
        } else {
            InstructionSet::Baseline
        };
        for (request, route) in [
            (None, best),
            (Some("auto"), best),
            (Some("AVX2"), best),
            (Some("something"), best),
            (Some(" Baseline "), InstructionSet::Baseline),
        ] {
            assert_eq!(InstructionSet::requested(request), route, "{request:?}");
        }
        on_every_route(|route| assert_eq!(instruction_set(), route));
        assert!(InstructionSet::Baseline.is_supported());
    }

    #[test]
    fn lanes_sum_and_load() {
        let source: Vec<f64> = (1..=11).map(f64::from).collect();
        assert_eq!(Lanes::load(&source, 0.0).sum(), 36.0);
        assert_eq!(Lanes::load(&source[8..], 100.0).0, [9.0, 10.0, 11.0, 100.0, 100.0, 100.0, 100.0, 100.0]);
        assert_eq!(Lanes::load(&[], 2.0), Lanes::splat(2.0));
    }
}
