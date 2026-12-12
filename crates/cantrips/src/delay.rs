//! Zero-allocation stereo send delay with feedback and one-pole damping (`#![deny(unsafe_code)]`).

/// Parameters for [`StereoDelay`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayConfig {
    /// Delay time in samples (clamped to `1..=max_delay_samples`).
    pub delay_samples: usize,
    /// Feedback amount (`0.0..=0.95`, clamped for guaranteed stability).
    pub feedback: f32,
    /// High-frequency feedback damping (`0.0..=0.99`; `0.0` = bright, `0.9` = dark).
    pub damping: f32,
    /// Wet/dry mix (`0.0` = 100% dry, `1.0` = 100% wet).
    pub mix: f32,
}

/// Pre-allocated stereo delay line with zero heap allocations on the audio thread.
#[derive(Clone, Debug)]
pub struct StereoDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_pos: usize,
    delay_samples: usize,
    feedback: f32,
    damping: f32,
    mix: f32,
    lp_l: f32,
    lp_r: f32,
}

impl StereoDelay {
    /// Allocates a stereo delay line supporting up to `max_delay_samples` (minimum 1).
    pub fn new(max_delay_samples: usize, config: DelayConfig) -> Self {
        let cap = max_delay_samples.max(1) + 1;
        let mut s = Self {
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            write_pos: 0,
            delay_samples: 1,
            feedback: 0.0,
            damping: 0.0,
            mix: 0.5,
            lp_l: 0.0,
            lp_r: 0.0,
        };
        s.set_config(config);
        s
    }

    /// Updates delay parameters without reallocating.
    pub fn set_config(&mut self, config: DelayConfig) {
        let max_d = self.buf_l.len().saturating_sub(1).max(1);
        self.delay_samples = config.delay_samples.clamp(1, max_d);
        self.feedback = if config.feedback.is_finite() {
            config.feedback.clamp(0.0, 0.95)
        } else {
            0.0
        };
        self.damping = if config.damping.is_finite() {
            config.damping.clamp(0.0, 0.99)
        } else {
            0.0
        };
        self.mix = if config.mix.is_finite() {
            config.mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Clears delay buffers and damping state to zero.
    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_pos = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    /// Processes one stereo sample pair with zero allocations.
    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let xl = if in_l.is_finite() { in_l } else { 0.0 };
        let xr = if in_r.is_finite() { in_r } else { 0.0 };
        let cap = self.buf_l.len();
        let read_pos = (self.write_pos + cap - self.delay_samples) % cap;

        let wet_l = self.buf_l[read_pos];
        let wet_r = self.buf_r[read_pos];

        // One-pole low-pass damping in the feedback path
        let one_minus_d = 1.0 - self.damping;
        self.lp_l = one_minus_d * wet_l + self.damping * self.lp_l;
        self.lp_r = one_minus_d * wet_r + self.damping * self.lp_r;
        if self.lp_l.abs() < 1e-24 {
            self.lp_l = 0.0;
        }
        if self.lp_r.abs() < 1e-24 {
            self.lp_r = 0.0;
        }

        self.buf_l[self.write_pos] = xl + self.lp_l * self.feedback;
        self.buf_r[self.write_pos] = xr + self.lp_r * self.feedback;
        self.write_pos = (self.write_pos + 1) % cap;

        let dry = 1.0 - self.mix;
        (dry * xl + self.mix * wet_l, dry * xr + self.mix * wet_r)
    }

    /// Processes stereo buffers in-place with zero allocations.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(left[i], right[i]);
            left[i] = ol;
            right[i] = or;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_places_impulse_at_exact_offset_and_decays_with_feedback() {
        let mut d = StereoDelay::new(
            64,
            DelayConfig {
                delay_samples: 16,
                feedback: 0.5,
                damping: 0.0,
                mix: 1.0,
            },
        );
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        l[0] = 1.0;
        r[0] = -1.0;

        d.process_block(&mut l, &mut r);
        assert_eq!(l[0], 0.0);
        assert!((l[16] - 1.0).abs() < 1e-6);
        assert!((r[16] + 1.0).abs() < 1e-6);
        assert!((l[32] - 0.5).abs() < 1e-6);
        assert!((l[48] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn delay_wraparound_and_non_finite_guard_with_zero_runtime_alloc() {
        let mut d = StereoDelay::new(
            16,
            DelayConfig {
                delay_samples: 8,
                feedback: 0.7,
                damping: 0.5,
                mix: 0.5,
            },
        );
        let cap_l = d.buf_l.capacity();
        let cap_r = d.buf_r.capacity();

        let mut l = vec![0.25f32; 64];
        let mut r = vec![-0.25f32; 64];
        l[5] = f32::NAN;
        r[12] = f32::INFINITY;
        d.process_block(&mut l, &mut r);

        assert!(l.iter().all(|s| s.is_finite()));
        assert!(r.iter().all(|s| s.is_finite()));
        assert_eq!(d.buf_l.capacity(), cap_l);
        assert_eq!(d.buf_r.capacity(), cap_r);

        d.reset();
        let (zl, zr) = d.process_sample(0.0, 0.0);
        assert_eq!((zl, zr), (0.0, 0.0));
    }
}
