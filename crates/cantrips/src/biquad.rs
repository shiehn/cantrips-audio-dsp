//! Zero-allocation RBJ biquad parametric EQ / filter primitive (`#![deny(unsafe_code)]`).

use core::f64::consts::TAU;

/// Filter topology for [`Biquad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BiquadMode {
    /// 12 dB/oct resonant low-pass filter.
    LowPass,
    /// 12 dB/oct resonant high-pass filter.
    HighPass,
    /// Constant-0 dB-peak band-pass filter.
    BandPass,
    /// Parametric peaking EQ (`gain_db` at `freq_hz`).
    Peak {
        /// Boost/cut in decibels.
        gain_db: f64,
    },
    /// Low-shelf EQ (`gain_db` below `freq_hz`).
    LowShelf {
        /// Boost/cut in decibels.
        gain_db: f64,
    },
    /// High-shelf EQ (`gain_db` above `freq_hz`).
    HighShelf {
        /// Boost/cut in decibels.
        gain_db: f64,
    },
}

/// Parameters for configuring a [`Biquad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadConfig {
    /// Filter mode.
    pub mode: BiquadMode,
    /// Cutoff or center frequency in Hz (clamped to `[10.0, 0.49 * sample_rate]`).
    pub freq_hz: f64,
    /// Quality factor `Q` (clamped to `[0.1, 20.0]`).
    pub q: f64,
}

/// Single-channel Direct Form II Transposed biquad filter with zero heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    /// Designs a biquad filter for `sample_rate` and `config`.
    pub fn new(sample_rate: f64, config: BiquadConfig) -> Self {
        let mut s = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_config(sample_rate, config);
        s
    }

    /// Updates filter coefficients without resetting delay state (click-free slow changes).
    pub fn set_config(&mut self, sample_rate: f64, config: BiquadConfig) {
        let sr = if sample_rate.is_finite() && sample_rate >= 1000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let freq = if config.freq_hz.is_finite() {
            config.freq_hz.clamp(10.0, sr * 0.49)
        } else {
            1000.0
        };
        let q = if config.q.is_finite() {
            config.q.clamp(0.1, 20.0)
        } else {
            core::f64::consts::FRAC_1_SQRT_2
        };

        let w0 = TAU * freq / sr;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match config.mode {
            BiquadMode::LowPass => {
                let b1 = 1.0 - cos_w0;
                let b0 = b1 * 0.5;
                (b0, b1, b0, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha)
            }
            BiquadMode::HighPass => {
                let b1 = -(1.0 + cos_w0);
                let b0 = (1.0 + cos_w0) * 0.5;
                (b0, b1, b0, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha)
            }
            BiquadMode::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha),
            BiquadMode::Peak { gain_db } => {
                let a = libm::pow(10.0, gain_db.clamp(-48.0, 48.0) / 40.0);
                (
                    1.0 + alpha * a,
                    -2.0 * cos_w0,
                    1.0 - alpha * a,
                    1.0 + alpha / a,
                    -2.0 * cos_w0,
                    1.0 - alpha / a,
                )
            }
            BiquadMode::LowShelf { gain_db } => {
                let a = libm::pow(10.0, gain_db.clamp(-48.0, 48.0) / 40.0);
                let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0),
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha),
                    (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0),
                    (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha,
                )
            }
            BiquadMode::HighShelf { gain_db } => {
                let a = libm::pow(10.0, gain_db.clamp(-48.0, 48.0) / 40.0);
                let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha),
                    (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
                    (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha,
                )
            }
        };

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    /// Clears internal filter state to zero.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes a single sample (treating non-finite inputs as `0.0`).
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = if input.is_finite() {
            f64::from(input)
        } else {
            0.0
        };
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y + self.z2;
        let z2 = self.b2 * x - self.a2 * y;
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        y as f32
    }

    /// Processes a mono buffer in-place with zero allocations.
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(buf: &[f32]) -> f32 {
        let sum: f64 = buf.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum / buf.len() as f64).sqrt() as f32
    }

    #[test]
    fn lowpass_attenuates_high_frequency_and_passes_low_frequency() {
        let sr = 48_000.0;
        let cfg = BiquadConfig {
            mode: BiquadMode::LowPass,
            freq_hz: 1_000.0,
            q: core::f64::consts::FRAC_1_SQRT_2,
        };

        let mut lp_low = Biquad::new(sr, cfg);
        let mut low: Vec<f32> = (0..4_096)
            .map(|i| (i as f64 * 100.0 / sr * TAU).sin() as f32)
            .collect();
        lp_low.process_block(&mut low);
        assert!(rms(&low[1_024..]) > 0.65);

        let mut lp_high = Biquad::new(sr, cfg);
        let mut high: Vec<f32> = (0..4_096)
            .map(|i| (i as f64 * 12_000.0 / sr * TAU).sin() as f32)
            .collect();
        lp_high.process_block(&mut high);
        assert!(rms(&high[1_024..]) < 0.02);
    }

    #[test]
    fn peak_eq_zero_db_is_unity_and_positive_db_boosts() {
        let sr = 48_000.0;
        let mut flat = Biquad::new(
            sr,
            BiquadConfig {
                mode: BiquadMode::Peak { gain_db: 0.0 },
                freq_hz: 1_000.0,
                q: 1.0,
            },
        );
        let src: Vec<f32> = (0..1_024)
            .map(|i| 0.5 * (i as f64 * 1_000.0 / sr * TAU).sin() as f32)
            .collect();
        let mut out = src.clone();
        flat.process_block(&mut out);
        let max_diff = src
            .iter()
            .zip(&out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "0 dB peak EQ diff {max_diff}");

        let mut boost = Biquad::new(
            sr,
            BiquadConfig {
                mode: BiquadMode::Peak { gain_db: 6.0 },
                freq_hz: 1_000.0,
                q: 1.0,
            },
        );
        let mut boosted = src.clone();
        boost.process_block(&mut boosted);
        assert!(rms(&boosted[512..]) > rms(&src[512..]) * 1.8);
    }

    #[test]
    fn non_finite_input_does_not_poison_state_and_reset_clears() {
        let mut eq = Biquad::new(
            48_000.0,
            BiquadConfig {
                mode: BiquadMode::HighPass,
                freq_hz: 200.0,
                q: 0.707,
            },
        );
        let mut buf = [0.5f32, f32::NAN, f32::INFINITY, -0.5, 0.25];
        eq.process_block(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
        eq.reset();
        assert_eq!(eq.process_sample(0.0), 0.0);
    }
}
