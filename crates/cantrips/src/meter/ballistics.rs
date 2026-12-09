//! A display meter's motion: a falling peak, a peak hold, a smoothed RMS and a
//! clip count, one block at a time.

use crate::math::{exp, pow};

/// How a [`Ballistics`] meter moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BallisticsConfig {
    /// How fast the shown peak falls, in dB per second.
    pub decay_db_per_s: f32,
    /// How long the held peak stays before it follows the falling peak, in
    /// seconds.
    pub hold_s: f32,
    /// The RMS smoothing time constant, in seconds.
    pub rms_tau_s: f32,
}

impl BallisticsConfig {
    /// 20 dB per second, a 1.5 second hold and 300 ms RMS smoothing.
    pub const DEFAULT: BallisticsConfig = BallisticsConfig {
        decay_db_per_s: 20.0,
        hold_s: 1.5,
        rms_tau_s: 0.3,
    };
}

impl Default for BallisticsConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The per-block factors of a [`BallisticsConfig`] at one sample rate and
/// block length. They cost a power and an exponential, so keep them and make
/// new ones only when the rate or the block length changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
    /// The shown peak's factor per block, `10^(-D·N / (20·rate))`.
    pub peak_decay: f32,
    /// The RMS smoothing per block, `1 - e^(-N / (τ·rate))`.
    pub rms_smoothing: f32,
    /// The hold in frames, `hold · rate`, rounded.
    pub hold_frames: u32,
    /// The block length `N`, in frames.
    pub frames: u32,
}

impl Coefficients {
    /// The factors for blocks of `frames` frames at `sample_rate` frames per
    /// second. A rate below 1 counts as 1.
    #[must_use]
    pub fn new(config: &BallisticsConfig, sample_rate: f64, frames: u32) -> Coefficients {
        let n = f64::from(frames);
        let rate = sample_rate.max(1.0);
        Coefficients {
            peak_decay: pow(10.0, -f64::from(config.decay_db_per_s) * n / (20.0 * rate)) as f32,
            rms_smoothing: (1.0 - exp(-n / (f64::from(config.rms_tau_s) * rate))) as f32,
            hold_frames: (f64::from(config.hold_s) * rate).round() as u32,
            frames,
        }
    }
}

/// What a [`Ballistics`] meter shows after a block, for each of `N` channels.
/// Levels are linear.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading<const N: usize> {
    /// The falling peak.
    pub peak: [f32; N],
    /// The held peak.
    pub hold: [f32; N],
    /// The smoothed RMS.
    pub rms: [f32; N],
    /// Blocks so far whose peak reached full scale (1.0) on any channel. It
    /// wraps around after `u32::MAX`.
    pub clips: u32,
}

/// A display meter over `N` channels, fed each block's peak and mean square
/// (from [`peak_and_mean_square`](super::peak_and_mean_square), say).
///
/// Per channel and block, with `p` the block peak and `m` the block mean
/// square:
/// - the shown peak is `max(p, previous · peak_decay)`;
/// - the hold takes `p` when `p` reaches it; otherwise, once `hold_frames`
///   have passed since it was set, it follows the shown peak;
/// - the RMS is the square root of `ms += rms_smoothing · (m - ms)`.
///
/// No allocation; the state is a few numbers per channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ballistics<const N: usize> {
    peak: [f32; N],
    hold: [f32; N],
    since_hold: [u32; N],
    mean_square: [f32; N],
    clips: u32,
}

impl<const N: usize> Default for Ballistics<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Ballistics<N> {
    /// A meter at rest: everything 0.
    #[must_use]
    pub const fn new() -> Self {
        Ballistics {
            peak: [0.0; N],
            hold: [0.0; N],
            since_hold: [0; N],
            mean_square: [0.0; N],
            clips: 0,
        }
    }

    /// Moves the meter by one block and returns what to show.
    #[inline]
    pub fn process(
        &mut self,
        block_peak: [f32; N],
        block_mean_square: [f32; N],
        c: &Coefficients,
    ) -> Reading<N> {
        let mut out = Reading {
            peak: [0.0; N],
            hold: [0.0; N],
            rms: [0.0; N],
            clips: 0,
        };
        for ch in 0..N {
            let p = block_peak[ch];
            let peak = p.max(self.peak[ch] * c.peak_decay);
            self.peak[ch] = peak;
            if p >= self.hold[ch] {
                self.hold[ch] = p;
                self.since_hold[ch] = 0;
            } else {
                self.since_hold[ch] = self.since_hold[ch].saturating_add(c.frames);
                if self.since_hold[ch] >= c.hold_frames {
                    self.hold[ch] = peak;
                }
            }
            let m = self.mean_square[ch]
                + c.rms_smoothing * (block_mean_square[ch] - self.mean_square[ch]);
            self.mean_square[ch] = m;
            out.peak[ch] = peak;
            out.hold[ch] = self.hold[ch];
            out.rms[ch] = m.max(0.0).sqrt();
        }
        if block_peak.iter().any(|&p| p >= 1.0) {
            self.clips = self.clips.wrapping_add(1);
        }
        out.clips = self.clips;
        out
    }

    /// Back to rest.
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}
