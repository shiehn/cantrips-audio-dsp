//! Peak limiter with one gain for all channels and optional look-ahead.
//!
//! Background reading:
//! - Giannoulis, Massberg, Reiss, "Digital Dynamic Range Compressor Design: A
//!   Tutorial and Analysis", JAES 60(6), 2012.
//! - Hämäläinen, "Smoothing of the Control Signal Without Clipped Output in
//!   Digital Peak Limiters", DAFx-02, 2002.
//! - Lemire, "Streaming Maximum-Minimum Filter Using No More than Three
//!   Comparisons per Element", Nordic Journal of Computing 13(4), 2006.
//! - Hogenauer, "An Economical Class of Digital Filters for Decimation and
//!   Interpolation", IEEE Trans. ASSP 29(2), 1981.

use crate::math;
use std::fmt;

/// Frames handled per pass. Does not affect the output.
const CHUNK: usize = 64;
/// Lowest envelope value. Must stay below the lowest ceiling (0.063).
const FLOOR: f32 = 0.05;
/// The gain goes no lower than 1 / MAX_RATIO (-60 dB).
const MAX_RATIO: f64 = 1000.0;
const CEILING_RAMP_MS: f64 = 20.0;
/// Largest `f32` below 1. A gain of exactly 1 means "copy the sample", so a
/// reducing gain must never round up to it.
const BELOW_ONE: f32 = 1.0 - f32::EPSILON / 2.0;
/// Unity gain in the look-ahead smoother's fixed-point format.
const UNITY: u32 = 1 << 30;

// Magnitudes are compared as integers, which keeps slow subnormal floats out
// of the arithmetic. Non-negative floats sort the same way as their bits.
const INFINITY_BITS: i32 = 0x7f80_0000;
/// Bits of 2^-100. Smaller samples become 0 while the gain is reduced.
const TINY_BITS: i32 = 0x0d80_0000;

/// Limiter settings. Out-of-range values are brought into range, and NaN
/// becomes the [`SAFETY`](Self::SAFETY) value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimiterConfig {
    /// Highest output level, -24 to 0 dBFS.
    pub ceiling_db: f32,
    /// After a peak, how long the gain stays put before it starts to
    /// recover, 0 to 50 ms. 0 means no hold.
    pub hold_ms: f32,
    /// Time for the gain to recover by 10 dB, 10 to 1000 ms, not counting
    /// the hold.
    pub release_ms: f32,
    /// 0 to 10 ms, rounded to the nearest frame. Fixed at creation.
    pub look_ahead_ms: f32,
}

impl LimiterConfig {
    /// -3 dBFS, 15 ms hold, 50 ms release, no look-ahead. The hold keeps the gain
    /// steady on tones down to about 33 Hz.
    pub const SAFETY: Self = Self {
        ceiling_db: -3.0,
        hold_ms: 15.0,
        release_ms: 50.0,
        look_ahead_ms: 0.0,
    };
}

impl Default for LimiterConfig {
    fn default() -> Self {
        Self::SAFETY
    }
}

/// Why a call failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimiterError {
    /// The channel count given to `new` was not 1 to 8.
    ChannelCount,
    /// `process` got the wrong number of channels, or unequal lengths.
    /// Every supplied buffer has been silenced.
    BufferShape,
}

impl fmt::Display for LimiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ChannelCount => "channel count must be 1 to 8",
            Self::BufferShape => "buffer has the wrong channel count or uneven lengths",
        })
    }
}

impl std::error::Error for LimiterError {}

/// Keeps every output sample at or below a ceiling.
///
/// Audio below the ceiling passes through bit for bit unless the limiter is
/// recovering from a peak.
pub struct Limiter {
    sample_rate: u32,
    ceiling_db: f32,
    hold_ms: f32,
    release_ms: f32,

    /// Ceiling used by the detector. Moves towards `target` during a ramp.
    ceiling: f32,
    target: f32,
    ramp_from: f32,
    ramp_left: u32,
    ramp_frames: u32,
    /// Ceiling that applied to the last output frame.
    applied: f32,

    envelope: f64,
    /// Envelope multiplier per frame during release.
    decay: f64,
    hold_frames: u32,
    hold_left: u32,

    /// Lowest gain in the latest `process` call.
    lowest_gain: f32,
    latency: usize,
    look_ahead: Option<LookAhead>,
    /// One per channel, each `latency` frames long.
    delays: Vec<Ring<f32>>,
}

impl Limiter {
    /// Allocates everything. `sample_rate` is clamped to 8_000..=192_000 Hz.
    pub fn new(
        sample_rate: u32,
        channels: usize,
        config: LimiterConfig,
    ) -> Result<Self, LimiterError> {
        if !(1..=8).contains(&channels) {
            return Err(LimiterError::ChannelCount);
        }
        let safe = LimiterConfig::SAFETY;
        let sample_rate = sample_rate.clamp(8_000, 192_000);
        let ceiling_db = ceiling_in_range(config.ceiling_db, safe.ceiling_db);
        let hold_ms = hold_in_range(config.hold_ms, safe.hold_ms);
        let release_ms = release_in_range(config.release_ms, safe.release_ms);
        let look_ahead_ms = in_range(config.look_ahead_ms, 0.0, 10.0, safe.look_ahead_ms);

        let latency = frames(look_ahead_ms as f64, sample_rate) as usize;
        let ceiling = linear_ceiling(ceiling_db);
        Ok(Self {
            sample_rate,
            ceiling_db,
            hold_ms,
            release_ms,
            ceiling,
            target: ceiling,
            ramp_from: ceiling,
            ramp_left: 0,
            ramp_frames: frames(CEILING_RAMP_MS, sample_rate),
            applied: ceiling,
            envelope: FLOOR as f64,
            decay: release_decay(release_ms, sample_rate),
            hold_frames: frames(hold_ms as f64, sample_rate),
            hold_left: 0,
            lowest_gain: 1.0,
            latency,
            look_ahead: (latency > 0).then(|| LookAhead::new(latency, ceiling)),
            delays: (0..channels).map(|_| Ring::new(latency, 0.0)).collect(),
        })
    }

    /// Limits the buffers in place. Any length, including 0.
    ///
    /// NaN and infinite samples are treated as 0. After an error, the
    /// limiter's state is as it was before the call.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) -> Result<(), LimiterError> {
        let total = channels.first().map_or(0, |c| c.len());
        if channels.len() != self.delays.len() || channels.iter().any(|c| c.len() != total) {
            for channel in channels.iter_mut() {
                channel.fill(0.0);
            }
            return Err(LimiterError::BufferShape);
        }

        self.lowest_gain = 1.0;
        let mut start = 0;
        while start < total {
            let count = (total - start).min(CHUNK);
            let range = start..start + count;

            let mut peaks = [FLOOR.to_bits() as i32; CHUNK];
            for channel in channels.iter() {
                if let Some(block) = channel.get(range.clone()) {
                    for (peak, &x) in peaks.iter_mut().zip(block) {
                        let m = magnitude_bits(x);
                        let m = if m < INFINITY_BITS { m } else { 0 };
                        *peak = if m > *peak { m } else { *peak };
                    }
                }
            }

            let mut gains = [1.0_f32; CHUNK];
            let mut ceilings = [0.0_f32; CHUNK];
            self.compute_gains(count, &peaks, &mut gains, &mut ceilings);

            for (channel, delay) in channels.iter_mut().zip(self.delays.iter_mut()) {
                if let Some(block) = channel.get_mut(range.clone()) {
                    if self.latency > 0 {
                        for x in block.iter_mut() {
                            *x = delay.push(*x);
                        }
                    }
                    for ((x, &gain), &ceiling) in block.iter_mut().zip(&gains).zip(&ceilings) {
                        *x = apply(*x, gain, ceiling);
                    }
                }
            }
            start += count;
        }
        Ok(())
    }

    /// Fills in the gain and the clamping ceiling for `count` frames.
    fn compute_gains(
        &mut self,
        count: usize,
        peaks: &[i32; CHUNK],
        gains: &mut [f32; CHUNK],
        ceilings: &mut [f32; CHUNK],
    ) {
        let decay = self.decay;
        let hold_frames = self.hold_frames;
        let mut envelope = self.envelope;
        let mut hold_left = self.hold_left;
        let mut lowest = self.lowest_gain;
        let mut applied = self.applied;
        let mut ceiling = self.ceiling as f64;
        let mut cap = ceiling * MAX_RATIO;

        let frames = peaks.iter().zip(gains.iter_mut()).zip(ceilings.iter_mut());
        for ((&bits, gain_out), ceiling_out) in frames.take(count) {
            if self.ramp_left > 0 {
                self.step_ramp();
                ceiling = self.ceiling as f64;
                cap = ceiling * MAX_RATIO;
                envelope = if envelope > cap { cap } else { envelope };
            }

            let mut peak = f32::from_bits(bits as u32);
            if let Some(look) = &mut self.look_ahead {
                peak = look.window.push(peak);
            }
            let peak = peak as f64;
            let peak = if peak > cap { cap } else { peak };

            // Instant attack, then hold, then a constant fall in dB.
            let factor = if hold_left > 0 { 1.0 } else { decay };
            hold_left = if peak >= envelope {
                hold_frames
            } else {
                hold_left.saturating_sub(1)
            };
            let fallen = envelope * factor;
            envelope = if peak > fallen { peak } else { fallen };

            let gain = match &mut self.look_ahead {
                None => {
                    applied = self.ceiling;
                    if envelope <= ceiling {
                        1.0
                    } else {
                        ((ceiling / envelope) as f32).min(BELOW_ONE)
                    }
                }
                Some(look) => {
                    // The delayed audio was measured against every ceiling
                    // from `latency` frames ago until now.
                    applied = self.ceiling.max(look.ceilings.push(self.ceiling));
                    // Rounding down keeps any reduction below UNITY.
                    look.smooth(if envelope <= ceiling {
                        UNITY
                    } else {
                        (ceiling / envelope * UNITY as f64) as u32
                    })
                }
            };

            lowest = if gain < lowest { gain } else { lowest };
            *gain_out = gain;
            *ceiling_out = applied;
        }

        self.envelope = envelope;
        self.hold_left = hold_left;
        self.lowest_gain = lowest;
        self.applied = applied;
    }

    fn step_ramp(&mut self) {
        self.ramp_left = self.ramp_left.saturating_sub(1);
        self.ceiling = if self.ramp_left == 0 {
            self.target
        } else {
            let (from, to) = (self.ramp_from as f64, self.target as f64);
            let remaining = self.ramp_left as f64 / self.ramp_frames as f64;
            (from + (to - from) * (1.0 - remaining)) as f32
        };
    }

    /// Clears audio history and keeps the current settings. A ceiling change
    /// in progress is completed.
    pub fn reset(&mut self) {
        self.ceiling = self.target;
        self.applied = self.target;
        self.ramp_left = 0;
        self.envelope = FLOOR as f64;
        self.hold_left = 0;
        self.lowest_gain = 1.0;
        if let Some(look) = &mut self.look_ahead {
            look.reset(self.target);
        }
        for delay in &mut self.delays {
            delay.reset(0.0);
        }
    }

    /// Reaches the new ceiling 20 ms plus the latency later. NaN is ignored.
    pub fn set_ceiling_db(&mut self, db: f32) {
        let db = ceiling_in_range(db, self.ceiling_db);
        if db != self.ceiling_db {
            self.ceiling_db = db;
            self.target = linear_ceiling(db);
            self.ramp_from = self.ceiling;
            self.ramp_left = self.ramp_frames;
        }
    }

    /// A shorter hold also shortens one in progress. A longer hold starts
    /// with the next peak. NaN is ignored.
    pub fn set_hold_ms(&mut self, ms: f32) {
        self.hold_ms = hold_in_range(ms, self.hold_ms);
        self.hold_frames = frames(self.hold_ms as f64, self.sample_rate);
        self.hold_left = self.hold_left.min(self.hold_frames);
    }

    /// Takes effect on the next frame. NaN is ignored.
    pub fn set_release_ms(&mut self, ms: f32) {
        self.release_ms = release_in_range(ms, self.release_ms);
        self.decay = release_decay(self.release_ms, self.sample_rate);
    }

    /// The ceiling setting after clamping.
    pub fn ceiling_db(&self) -> f32 {
        self.ceiling_db
    }

    /// The hold setting after clamping.
    pub fn hold_ms(&self) -> f32 {
        self.hold_ms
    }

    /// The release setting after clamping.
    pub fn release_ms(&self) -> f32 {
        self.release_ms
    }

    /// Linear ceiling that applied to the last output frame, or that will
    /// apply to the first one after `new` or `reset`.
    #[allow(clippy::misnamed_getters)] // the ceiling a caller sees is the applied one
    pub fn ceiling(&self) -> f32 {
        self.applied
    }

    /// Largest gain reduction in the latest `process` call, 0 to 60 dB.
    pub fn gain_reduction_db(&self) -> f32 {
        if self.lowest_gain >= 1.0 {
            return 0.0;
        }
        // 20 / ln(10)
        (-8.685_89 * math::lnf(self.lowest_gain)).clamp(0.0, 60.0)
    }

    /// Delay from input to output. 0 unless look-ahead is on.
    pub fn latency_frames(&self) -> usize {
        self.latency
    }

    /// The channel count given to `new`.
    pub fn channels(&self) -> usize {
        self.delays.len()
    }

    /// The sample rate after clamping.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

/// Peak hold and gain smoothing.
///
/// The two moving averages together span `latency + 1` frames, the same as
/// the peak hold, so the full reduction is in place when a peak comes out.
struct LookAhead {
    window: SlidingMax,
    ceilings: Ring<f32>,
    gains: Ring<u32>,
    /// Sum of `gains`.
    sum: u64,
    sums: Ring<u64>,
    /// Sum of `sums`. At most 2^50, so it converts to `f64` exactly.
    total: u64,
    /// `total` when every gain is unity.
    unity_total: u64,
    scale: f64,
}

impl LookAhead {
    fn new(latency: usize, ceiling: f32) -> Self {
        let first = (latency + 2) / 2;
        let second = latency + 2 - first;
        let unity_sum = first as u64 * UNITY as u64;
        let unity_total = second as u64 * unity_sum;
        Self {
            window: SlidingMax::new(latency + 1),
            ceilings: Ring::new(latency, ceiling),
            gains: Ring::new(first, UNITY),
            sum: unity_sum,
            sums: Ring::new(second, unity_sum),
            total: unity_total,
            unity_total,
            scale: 1.0 / unity_total as f64,
        }
    }

    fn reset(&mut self, ceiling: f32) {
        let unity_sum = self.gains.data.len() as u64 * UNITY as u64;
        self.window.reset();
        self.ceilings.reset(ceiling);
        self.gains.reset(UNITY);
        self.sum = unity_sum;
        self.sums.reset(unity_sum);
        self.total = self.unity_total;
    }

    /// Returns exactly 1 only when every gain in the span is unity.
    fn smooth(&mut self, gain: u32) -> f32 {
        let old = self.gains.push(gain);
        self.sum = self.sum.wrapping_add(gain as u64).wrapping_sub(old as u64);
        let old = self.sums.push(self.sum);
        self.total = self.total.wrapping_add(self.sum).wrapping_sub(old);
        if self.total == self.unity_total {
            1.0
        } else {
            ((self.total as i64 as f64 * self.scale) as f32).min(BELOW_ONE)
        }
    }
}

/// Largest of the last `slots.len()` values.
///
/// A queue of (value, time) pairs whose values decrease from front to back.
struct SlidingMax {
    slots: Vec<(f32, u32)>,
    head: usize,
    len: usize,
    now: u32,
}

impl SlidingMax {
    fn new(span: usize) -> Self {
        Self {
            slots: vec![(0.0, 0); span],
            head: 0,
            len: 0,
            now: 0,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.now = 0;
    }

    /// Position of the entry `offset` places behind the front.
    fn slot(&self, offset: usize) -> usize {
        let i = self.head + offset;
        if i >= self.slots.len() {
            i - self.slots.len()
        } else {
            i
        }
    }

    fn push(&mut self, value: f32) -> f32 {
        self.now = self.now.wrapping_add(1);
        // Times are distinct, so at most one entry expires per frame.
        if let Some(&(_, time)) = self.slots.get(self.head)
            && self.len > 0
            && self.now.wrapping_sub(time) >= self.slots.len() as u32
        {
            self.head = self.slot(1);
            self.len -= 1;
        }
        while self.len > 0 {
            match self.slots.get(self.slot(self.len - 1)) {
                Some(&(last, _)) if last <= value => self.len -= 1,
                _ => break,
            }
        }
        let back = self.slot(self.len);
        if let Some(slot) = self.slots.get_mut(back) {
            *slot = (value, self.now);
            self.len += 1;
        }
        self.slots.get(self.head).map_or(value, |slot| slot.0)
    }
}

/// Fixed delay. A length of 0 passes values straight through.
struct Ring<T> {
    data: Vec<T>,
    pos: usize,
}

impl<T: Copy> Ring<T> {
    fn new(len: usize, value: T) -> Self {
        Self {
            data: vec![value; len],
            pos: 0,
        }
    }

    fn reset(&mut self, value: T) {
        self.data.fill(value);
        self.pos = 0;
    }

    /// Stores `new` and returns the value pushed `len` calls ago.
    fn push(&mut self, new: T) -> T {
        match self.data.get_mut(self.pos) {
            Some(slot) => {
                let old = core::mem::replace(slot, new);
                self.pos += 1;
                if self.pos >= self.data.len() {
                    self.pos = 0;
                }
                old
            }
            None => new,
        }
    }
}

#[inline(always)]
fn magnitude_bits(x: f32) -> i32 {
    (x.to_bits() & 0x7fff_ffff) as i32
}

/// Written without branches so that it can be vectorised.
#[inline(always)]
fn apply(x: f32, gain: f32, ceiling: f32) -> f32 {
    let m = magnitude_bits(x);
    let finite = if m < INFINITY_BITS { x } else { 0.0 };
    let audible = if m >= TINY_BITS { finite } else { 0.0 };
    let y = audible * gain;
    let y = if y > ceiling { ceiling } else { y };
    let y = if y < -ceiling { -ceiling } else { y };
    if gain == 1.0 { finite } else { y }
}

fn in_range(value: f32, low: f32, high: f32, if_nan: f32) -> f32 {
    if value.is_nan() {
        if_nan
    } else {
        value.max(low).min(high)
    }
}

fn ceiling_in_range(db: f32, if_nan: f32) -> f32 {
    in_range(db, -24.0, 0.0, if_nan)
}

fn hold_in_range(ms: f32, if_nan: f32) -> f32 {
    in_range(ms, 0.0, 50.0, if_nan)
}

fn release_in_range(ms: f32, if_nan: f32) -> f32 {
    in_range(ms, 10.0, 1000.0, if_nan)
}

/// Milliseconds to the nearest whole frame.
fn frames(ms: f64, sample_rate: u32) -> u32 {
    (ms * sample_rate as f64 / 1000.0 + 0.5) as u32
}

/// Envelope multiplier that falls 10 dB in `ms`.
fn release_decay(ms: f32, sample_rate: u32) -> f64 {
    math::exp10(-0.5 / (ms as f64 / 1000.0 * sample_rate as f64))
}

/// dB to linear, rounded down so that the `f32` never exceeds the dB value.
fn linear_ceiling(db: f32) -> f32 {
    if db >= 0.0 {
        return 1.0;
    }
    let exact = math::exp10(db as f64 / 20.0);
    let nearest = exact as f32;
    if nearest as f64 > exact {
        f32::from_bits(nearest.to_bits() - 1)
    } else {
        nearest
    }
}
