//! The raw linear numbers of a block or of a whole signal.
//!
//! Nothing here replaces a sample: a NaN is passed over by the peak (`f32::max`
//! keeps the other value) but makes a sum NaN, and an infinite sample is kept.
//! Callers that want NaN, infinite or very small samples to count as 0 replace
//! them first.

/// The largest magnitude in `x`, or 0 for an empty slice.
///
/// Folds `max(|x|)` from 0 in order. Since `f32::max` ignores NaN, the result
/// is the same however the signal is split into blocks.
#[must_use]
#[inline]
pub fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0_f32, |p, v| p.max(v.abs()))
}

/// The peak and the mean square of one channel's block; `(0, 0)` for an empty
/// slice.
///
/// The mean square is `Σx² / N` in single precision, summed in order with a
/// fused multiply-add (`x.mul_add(x, sum)`), so the same block always gives the
/// same bits on every platform.
#[must_use]
#[inline]
pub fn peak_and_mean_square(x: &[f32]) -> (f32, f32) {
    let mut p = 0.0_f32;
    let mut sum = 0.0_f32;
    for &v in x {
        p = p.max(v.abs());
        sum = v.mul_add(v, sum);
    }
    let ms = if x.is_empty() {
        0.0
    } else {
        sum / x.len() as f32
    };
    (p, ms)
}

/// The peak and RMS of a whole signal, added a block or a sample at a time.
///
/// Squares are taken and summed in double precision (`f64::from(x)²`), so a
/// long render does not lose its quiet parts to rounding. No allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WholeLevel {
    peak: f32,
    sum_squares: f64,
    count: u64,
}

impl WholeLevel {
    /// Nothing measured yet.
    #[must_use]
    pub const fn new() -> Self {
        WholeLevel {
            peak: 0.0,
            sum_squares: 0.0,
            count: 0,
        }
    }

    /// Adds one sample.
    #[inline]
    pub fn push(&mut self, x: f32) {
        self.peak = self.peak.max(x.abs());
        let d = f64::from(x);
        self.sum_squares += d * d;
        self.count += 1;
    }

    /// Adds every sample of `x`, in order.
    #[inline]
    pub fn add(&mut self, x: &[f32]) {
        for &v in x {
            self.push(v);
        }
    }

    /// The largest magnitude so far, or 0.
    #[must_use]
    pub fn peak(&self) -> f32 {
        self.peak
    }

    /// The sum of the squares so far.
    #[must_use]
    pub fn sum_squares(&self) -> f64 {
        self.sum_squares
    }

    /// How many samples were added.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The RMS so far, `√(Σx² / N)` rounded to single precision, or 0 before
    /// any sample.
    #[must_use]
    pub fn rms(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.sum_squares / self.count as f64).sqrt() as f32
        }
    }
}
