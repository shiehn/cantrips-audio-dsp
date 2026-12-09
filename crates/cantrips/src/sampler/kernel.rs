//! The windowed-sinc kernel and the prefilters, built by const evaluation.
//!
//! `h(t) = sinc(t) · I0(β·√(1 − (t/16)²)) / I0(β)` for |t| < 16, else 0,
//! with β = 8.6. Values below 1e-8 in magnitude are stored as 0.
//!
//! **[`ROWS`]** (64 KB). Row `ip` holds `h(15 − k + ip/512)` for k in 0..32,
//! for ip in 0..=512.
//! - The unit kernel (steps up to 1) reads rows `ip` and `ip + 1` whole and
//!   interpolates between them.
//! - The kernel stretched by 2 (steps of 2 and above) is two such rows,
//!   interleaved.
//!
//! **[`PRE`]** (16.6 KB). Row `b`, for b in 1..=64, is the kernel stretched by
//! `s_b = 2^(b/64)` and sampled at whole frames: `h(t / s_b) / s_b` for
//! t = k − 31, k in 0..64.
//! - These are the fixed prefilters for steps between 1 and 2.
//! - Row 0 is the identity.
//!
//! **[`BAND_FX`].** `s_b` in 32.32 fixed point, rounded down. Band `b` serves
//! every step whose fixed-point value is at most `BAND_FX[b]`.
//!
//! **Determinism.** Only IEEE basic arithmetic is used, in const evaluation,
//! so every table has the same bits on every platform.

pub(crate) const PHASES: usize = 512;
pub(crate) const TAPS: usize = 32;
const HALF: usize = TAPS / 2;
/// The index of the window's edge, where `h(16) = 0`.
const EDGE: usize = HALF * PHASES;
/// Bands of the prefilter.
pub(crate) const BANDS: usize = 64;
/// Taps of a prefilter.
pub(crate) const PRE_TAPS: usize = 64;
/// The prefilter tap at offset 0.
const PRE_CENTER: usize = 31;
const BETA: f64 = 8.6;
const PI: f64 = core::f64::consts::PI;

/// sin(π·f) for f in [0, 1], by a Taylor series (error below 1e-16).
const fn sin_pi(f: f64) -> f64 {
    let g = if f > 0.5 { 1.0 - f } else { f };
    let x = PI * g;
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut n = 1u32;
    while n < 13 {
        term = -term * x2 / ((2 * n) * (2 * n + 1)) as f64;
        sum += term;
        n += 1;
    }
    sum
}

/// Square root for 0 ≤ v ≤ 1, by Newton's method from above.
const fn sqrt01(v: f64) -> f64 {
    if v <= 0.0 {
        return 0.0;
    }
    let mut y = 1.0;
    loop {
        let next = 0.5 * (y + v / y);
        if next >= y {
            return y;
        }
        y = next;
    }
}

/// Square root for v ≥ 1, by Newton's method from above.
const fn sqrt_ge1(v: f64) -> f64 {
    let mut y = v;
    loop {
        let next = 0.5 * (y + v / y);
        if next >= y {
            return y;
        }
        y = next;
    }
}

/// The modified Bessel function I0, by its power series.
const fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while term > sum * 1e-18 {
        term = term * q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// `h(x)` for any real x. `i0b` is `I0(β)`.
const fn h_at(x: f64, i0b: f64) -> f64 {
    let a = if x < 0.0 { -x } else { x };
    if a == 0.0 {
        return 1.0;
    }
    if a >= HALF as f64 {
        return 0.0;
    }
    let n = a as u64;
    let f = a - n as f64;
    // sin(π(n + f)) = (−1)^n · sin(πf)
    let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    let r = a / HALF as f64;
    let w = bessel_i0(BETA * sqrt01(1.0 - r * r)) / i0b;
    sign * sin_pi(f) / (PI * a) * w
}

/// `h(j / PHASES)` for j in 0..=EDGE, and a zero after it.
const fn build_h1() -> [f32; EDGE + 2] {
    let i0b = bessel_i0(BETA);
    let mut out = [0.0f32; EDGE + 2];
    out[0] = 1.0;
    let mut j = 1;
    while j < EDGE {
        let r = j as f64 / EDGE as f64;
        let w = bessel_i0(BETA * sqrt01(1.0 - r * r)) / i0b;
        let n = j / PHASES;
        let s = sin_pi((j % PHASES) as f64 / PHASES as f64);
        let t = j as f64 / PHASES as f64;
        // sin(π(n + f)) = (−1)^n · sin(πf)
        let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let hf = (sign * s / (PI * t) * w) as f32;
        let mag = if hf < 0.0 { -hf } else { hf };
        out[j] = if mag < 1e-8 { 0.0 } else { hf };
        j += 1;
    }
    // out[EDGE] = 0 is the window's edge, and out[EDGE + 1] = 0 is padding.
    out
}

/// The polyphase rows, copied from `h1`.
const fn build_rows(h1: &[f32; EDGE + 2]) -> [[f32; TAPS]; PHASES + 1] {
    let mut out = [[0.0f32; TAPS]; PHASES + 1];
    let mut ip = 0;
    while ip <= PHASES {
        let mut k = 0;
        while k < TAPS {
            let j = (HALF as i64 - 1 - k as i64) * PHASES as i64 + ip as i64;
            let ja = if j < 0 { (-j) as usize } else { j as usize };
            out[ip][k] = if ja <= EDGE { h1[ja] } else { 0.0 };
            k += 1;
        }
        ip += 1;
    }
    out
}

/// `2^(b/64)` for b in 0..=BANDS, exactly 1 and 2 at the ends.
const fn band_steps() -> [f64; BANDS + 1] {
    let mut r = 2.0;
    let mut i = 0;
    while i < 6 {
        r = sqrt_ge1(r);
        i += 1;
    }
    let mut out = [1.0f64; BANDS + 1];
    let mut b = 1;
    while b < BANDS {
        out[b] = out[b - 1] * r;
        b += 1;
    }
    out[BANDS] = 2.0;
    out
}

const BAND_STEPS: [f64; BANDS + 1] = band_steps();

const fn build_band_fx() -> [u64; BANDS + 1] {
    let mut out = [0u64; BANDS + 1];
    let mut b = 0;
    while b <= BANDS {
        out[b] = (BAND_STEPS[b] * 4_294_967_296.0) as u64;
        b += 1;
    }
    out
}

const fn build_pre() -> [[f32; PRE_TAPS]; BANDS + 1] {
    let i0b = bessel_i0(BETA);
    let mut out = [[0.0f32; PRE_TAPS]; BANDS + 1];
    out[0][PRE_CENTER] = 1.0;
    let mut b = 1;
    while b <= BANDS {
        let s = BAND_STEPS[b];
        let mut k = 0;
        while k < PRE_TAPS {
            let t = k as f64 - PRE_CENTER as f64;
            let v = (h_at(t / s, i0b) / s) as f32;
            let mag = if v < 0.0 { -v } else { v };
            out[b][k] = if mag < 1e-8 { 0.0 } else { v };
            k += 1;
        }
        b += 1;
    }
    out
}

#[allow(long_running_const_eval)]
#[allow(clippy::large_const_arrays)]
const H1_VALUES: [f32; EDGE + 2] = build_h1();

/// `ROWS[ip][k] = h(15 − k + ip/512)` for ip in 0..=512. 64 KB.
#[allow(long_running_const_eval)]
pub(crate) static ROWS: [[f32; TAPS]; PHASES + 1] = build_rows(&H1_VALUES);

/// `PRE[b][k] = h((k − 31) / s_b) / s_b`, with `s_b = 2^(b/64)`. 16.6 KB.
#[allow(long_running_const_eval)]
pub(crate) static PRE: [[f32; PRE_TAPS]; BANDS + 1] = build_pre();

/// `s_b` in 32.32 fixed point, rounded down. Increasing.
pub(crate) static BAND_FX: [u64; BANDS + 1] = build_band_fx();
