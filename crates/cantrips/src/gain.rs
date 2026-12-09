//! Click-free gain, constant-power pan and stereo balance.
//!
//! Everything works on plain `f32` slices and owns no heap memory.
//! A setting takes effect at the next processed frame. Before the first frame
//! it applies at once; after that the sound glides to it.

use crate::math::{exp10, lnf};
use core::fmt;

/// The lowest level in dB. It means silence.
pub const MIN_DB: f32 = -100.0;
/// The highest level in dB.
pub const MAX_DB: f32 = 24.0;
/// The default glide time in milliseconds.
pub const DEFAULT_GLIDE_MS: f32 = 10.0;
/// The longest glide time in milliseconds.
pub const MAX_GLIDE_MS: f32 = 1000.0;

/// Converts a level in dB to a gain factor.
///
/// 0 dB is exactly 1. NaN and levels at or below [`MIN_DB`] give exactly 0.
/// Levels above [`MAX_DB`] are limited to it.
pub fn db_to_gain(db: f32) -> f32 {
    if db.is_nan() || db <= MIN_DB {
        0.0
    } else if db == 0.0 {
        1.0
    } else {
        exp10(f64::from(db.min(MAX_DB)) / 20.0) as f32
    }
}

/// Converts a gain factor to a level in dB.
///
/// NaN, negative numbers and gains up to 0.00001 give [`MIN_DB`]. There is no
/// upper limit, so this also suits meters. Infinity counts as `f32::MAX`.
pub fn gain_to_db(gain: f32) -> f32 {
    if gain.is_nan() || gain <= 1e-5 {
        return MIN_DB;
    }
    // 20 / ln(10)
    (lnf(gain.min(f32::MAX)) * 8.68589).max(MIN_DB)
}

/// What can go wrong when creating or running a processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GainError {
    /// The sample rate is not within 8000 to 192000 Hz.
    SampleRate(u32),
    /// The channel count asked for at creation is not within 1 to 8.
    UnsupportedChannels(usize),
    /// `process` was given a different channel count than at creation.
    ChannelCount {
        /// The count chosen at creation.
        expected: usize,
        /// The count given to `process`.
        actual: usize,
    },
    /// The buffers do not all have the same length.
    UnevenLengths,
}

impl fmt::Display for GainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SampleRate(rate) => {
                write!(f, "sample rate {rate} Hz is not within 8000 to 192000 Hz")
            }
            Self::UnsupportedChannels(count) => {
                write!(f, "channel count {count} is not within 1 to 8")
            }
            Self::ChannelCount { expected, actual } => {
                write!(f, "expected {expected} channels, got {actual}")
            }
            Self::UnevenLengths => write!(f, "buffers have different lengths"),
        }
    }
}

impl core::error::Error for GainError {}

fn check_rate(sample_rate: u32) -> Result<(), GainError> {
    if (8_000..=192_000).contains(&sample_rate) {
        Ok(())
    } else {
        Err(GainError::SampleRate(sample_rate))
    }
}

/// Brings a setting into range. NaN keeps `current`.
fn setting(value: f32, current: f32, min: f32, max: f32) -> f32 {
    if value.is_nan() {
        current
    } else {
        value.clamp(min, max)
    }
}

// ---------------------------------------------------------------- samples

const ABS_MASK: u32 = 0x7fff_ffff;
const INFINITY_BITS: u32 = 0x7f80_0000;
/// 2^-50. Scaling only samples above this keeps subnormals out of the maths.
const QUIET_BITS: u32 = 0x2680_0000;

/// Passes finite samples bit for bit. The test is on integers, so it costs
/// the same for subnormal samples in every floating-point mode.
#[inline(always)]
fn clean(sample: f32) -> f32 {
    if sample.to_bits() & ABS_MASK < INFINITY_BITS {
        sample
    } else {
        0.0
    }
}

#[inline(always)]
fn scaled(sample: f32, gain: f32) -> f32 {
    let magnitude = sample.to_bits() & ABS_MASK;
    // One comparison for "at least 2^-50 and finite".
    let usable = magnitude.wrapping_sub(QUIET_BITS) < INFINITY_BITS - QUIET_BITS;
    let product = if usable { sample } else { 0.0 } * gain;
    product.clamp(-f32::MAX, f32::MAX)
}

/// Applies one gain per frame.
fn scale(samples: &mut [f32], gains: &[f32]) {
    for (sample, gain) in samples.iter_mut().zip(gains) {
        *sample = scaled(*sample, *gain);
    }
}

/// Applies one gain to all frames.
fn hold(samples: &mut [f32], gain: f32) {
    if gain == 1.0 {
        for sample in samples {
            *sample = clean(*sample);
        }
    } else if gain == 0.0 {
        samples.fill(0.0);
    } else {
        for sample in samples {
            *sample = scaled(*sample, gain);
        }
    }
}

// ------------------------------------------------------------------ glide

/// Frames computed at a time while something moves.
const CHUNK: usize = 64;
/// Values this small (-240 dB) become 0, to keep subnormals out of the maths.
const NEGLIGIBLE: f64 = 1e-12;

/// A value that moves smoothly to its target and arrives at an exact frame.
///
/// When a new target arrives, the movement under way brakes to a stop
/// (`start` to `rest`, a parabola) while a smoothstep crossfades from it to
/// the target. Value and slope are continuous, and nothing overshoots.
#[derive(Debug, Clone)]
struct Glide {
    sample_rate: u32,
    time_ms: f32,
    wanted: f32,
    target: f32,
    start: f64,
    rest: f64,
    /// 1 / braking time in frames, or 0 if there is nothing to brake.
    brake: f64,
    length: i32,
    remaining: i32,
    started: bool,
}

impl Glide {
    fn new(sample_rate: u32, time_ms: f32, value: f32) -> Self {
        let mut glide = Self {
            sample_rate,
            time_ms: DEFAULT_GLIDE_MS,
            wanted: 0.0,
            target: 0.0,
            start: 0.0,
            rest: 0.0,
            brake: 0.0,
            length: 0,
            remaining: 0,
            started: false,
        };
        glide.set_time(time_ms);
        glide.set(value);
        glide
    }

    fn set_time(&mut self, time_ms: f32) {
        self.time_ms = setting(time_ms, self.time_ms, 0.0, MAX_GLIDE_MS);
    }

    fn set(&mut self, value: f32) {
        let negligible = f64::from(value).abs() < NEGLIGIBLE;
        self.wanted = if negligible { 0.0 } else { value };
    }

    fn is_moving(&self) -> bool {
        self.remaining > 0 || (self.started && self.wanted != self.target)
    }

    /// The value at the last processed frame.
    fn current(&self) -> f32 {
        if self.started {
            self.motion().0 as f32
        } else {
            self.wanted
        }
    }

    /// Value, and change per frame, at the last processed frame.
    fn motion(&self) -> (f64, f64) {
        let target = f64::from(self.target);
        if self.remaining == 0 {
            return (target, 0.0);
        }
        let length = f64::from(self.length);
        let r = f64::from(self.remaining) / length;
        let k = r * r * (3.0 - 2.0 * r);
        let k_slope = -6.0 * r * (1.0 - r) / length;
        let w = (1.0 - f64::from(self.length - self.remaining) * self.brake).max(0.0);
        let span = self.start - self.rest;
        let old = self.rest + span * w * w;
        let old_slope = -2.0 * span * w * self.brake;
        (
            target + k * (old - target),
            k_slope * (old - target) + k * old_slope,
        )
    }

    /// Takes up a new setting. Call it when at least one frame follows.
    fn begin(&mut self) {
        if self.started && self.wanted == self.target {
            return;
        }
        let frames = f64::from(self.time_ms) * f64::from(self.sample_rate) / 1000.0;
        let length = (frames + 0.5) as i32;
        if !self.started || length == 0 {
            self.started = true;
            self.target = self.wanted;
            self.remaining = 0;
            return;
        }

        let (mut value, slope) = self.motion();
        if value.abs() < NEGLIGIBLE {
            value = 0.0;
        }
        // The old movement may coast no further than where it was heading.
        let old_target = f64::from(self.target);
        let limit = if slope > 0.0 {
            self.rest.max(old_target)
        } else {
            self.rest.min(old_target)
        };
        let room = limit - value;
        let (mut rest, mut brake) = (value, 0.0);
        if slope * room > 0.0 {
            let braking = (2.0 * room / slope).min(f64::from(length));
            let travel = 0.5 * slope * braking;
            if travel.abs() > NEGLIGIBLE {
                rest = value + travel;
                brake = 1.0 / braking;
            }
        }
        self.start = value;
        self.rest = rest;
        self.brake = brake;
        self.target = self.wanted;
        self.length = length;
        self.remaining = length;
    }

    /// Writes the next moving values: up to `frames`, a chunk, or the end of
    /// the glide, whichever comes first.
    fn fill<'a>(&mut self, buffer: &'a mut [f32; CHUNK], frames: usize) -> &'a [f32] {
        let count = frames.min(CHUNK).min(self.remaining as usize);
        let values = &mut buffer[..count];
        let first = self.remaining - 1;
        let length = self.length as f32;
        let per_frame = 1.0 / length;
        let target = self.target;
        let rest = self.rest as f32;
        let span = (self.start - self.rest) as f32;
        let brake = self.brake as f32;
        for (i, value) in values.iter_mut().enumerate() {
            let left = (first - i as i32) as f32;
            let r = left * per_frame;
            let k = r * r * (3.0 - 2.0 * r);
            let k = if k < 1.0 { k } else { 1.0 };
            let w = 1.0 - (length - left) * brake;
            let w = if w > 0.0 { w } else { 0.0 };
            let old = rest + span * w * w;
            *value = target + k * (old - target);
        }
        self.remaining -= count as i32;
        values
    }
}

/// Applies a gliding gain to channels that all hold `frames` frames.
fn run(glide: &mut Glide, channels: &mut [&mut [f32]], frames: usize) {
    if frames == 0 {
        return;
    }
    glide.begin();
    let mut buffer = [0.0; CHUNK];
    let mut done = 0;
    while glide.remaining > 0 && done < frames {
        let gains = glide.fill(&mut buffer, frames - done);
        let end = done + gains.len();
        for channel in channels.iter_mut() {
            scale(&mut channel[done..end], gains);
        }
        done = end;
    }
    for channel in channels.iter_mut() {
        hold(&mut channel[done..], glide.target);
    }
}

// ------------------------------------------------------------------- gain

/// Starting settings for [`Gain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GainConfig {
    /// Level in dB, [`MIN_DB`] (silence) to [`MAX_DB`]. NaN means 0 dB.
    pub level_db: f32,
    /// Glide time in milliseconds, 0 to 1000. NaN means 10.
    pub glide_ms: f32,
}

impl GainConfig {
    /// 0 dB with a 10 ms glide.
    pub const DEFAULT: Self = Self {
        level_db: 0.0,
        glide_ms: DEFAULT_GLIDE_MS,
    };
}

impl Default for GainConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A volume control for 1 to 8 channels that glides to each new level.
///
/// At 0 dB and not moving, finite samples pass bit for bit.
#[derive(Debug, Clone)]
pub struct Gain {
    sample_rate: u32,
    channels: usize,
    config: GainConfig,
    level_db: f32,
    glide: Glide,
}

impl Gain {
    /// Creates a gain for a sample rate in Hz and a number of channels.
    pub fn new(sample_rate: u32, channels: usize, config: GainConfig) -> Result<Self, GainError> {
        check_rate(sample_rate)?;
        if !(1..=8).contains(&channels) {
            return Err(GainError::UnsupportedChannels(channels));
        }
        Ok(Self::build(sample_rate, channels, config))
    }

    fn build(sample_rate: u32, channels: usize, config: GainConfig) -> Self {
        let level_db = setting(config.level_db, 0.0, MIN_DB, MAX_DB);
        Self {
            sample_rate,
            channels,
            config,
            level_db,
            glide: Glide::new(sample_rate, config.glide_ms, db_to_gain(level_db)),
        }
    }

    /// Applies the gain in place. On an error nothing changes.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) -> Result<(), GainError> {
        if channels.len() != self.channels {
            return Err(GainError::ChannelCount {
                expected: self.channels,
                actual: channels.len(),
            });
        }
        let frames = channels.first().map_or(0, |channel| channel.len());
        if channels.iter().any(|channel| channel.len() != frames) {
            return Err(GainError::UnevenLengths);
        }
        run(&mut self.glide, channels, frames);
        Ok(())
    }

    /// Sets the level in dB. [`MIN_DB`] or less is silence. NaN is ignored.
    pub fn set_level_db(&mut self, level_db: f32) {
        self.level_db = setting(level_db, self.level_db, MIN_DB, MAX_DB);
        self.config.level_db = self.level_db;
        self.glide.set(db_to_gain(self.level_db));
    }

    /// Sets the glide time for later changes, 0 to 1000 ms. NaN is ignored.
    pub fn set_glide_ms(&mut self, glide_ms: f32) {
        self.glide.set_time(glide_ms);
        self.config.glide_ms = setting(glide_ms, self.config.glide_ms, 0.0, 1000.0);
    }

    /// The level that was set, in dB.
    pub fn level_db(&self) -> f32 {
        self.level_db
    }

    /// The gain factor at the last processed frame.
    pub fn current_gain(&self) -> f32 {
        self.glide.current()
    }

    /// Whether the gain is still on its way to the level that was set.
    pub fn is_moving(&self) -> bool {
        self.glide.is_moving()
    }

    /// Returns to a fresh state. The settings are kept, and a move in progress is completed.
    pub fn reset(&mut self) {
        *self = Self::build(self.sample_rate, self.channels, self.config);
    }
}

// -------------------------------------------------------------------- pan

const fn narrow(v: [f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

// Taylor series of cos(pi x / 4) / sqrt(2) and sin(pi x / 4) / (x sqrt(2)) in
// y = x^2, each minus 1/2 and divided by (1 - y). The error is below 3e-7.
const EVEN: [f32; 3] = narrow([0.207106781187, -0.01098272505, 0.0002279892739]);
const ODD: [f32; 3] = narrow([0.0553603672698, -0.001735331949, 0.0000256429395]);

/// Left and right gains. Exact at both ends, and mirrored exactly.
#[inline(always)]
fn pan_gains(x: f32) -> (f32, f32) {
    let y = x * x;
    let z = 1.0 - y;
    let even = 0.5 + z * (EVEN[0] + y * (EVEN[1] + y * EVEN[2]));
    let odd = x * (0.5 + z * (ODD[0] + y * (ODD[1] + y * ODD[2])));
    (even - odd, even + odd)
}

/// Starting settings for [`Pan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanConfig {
    /// Position, -1 (left) to 1 (right). NaN means the centre.
    pub position: f32,
    /// Glide time in milliseconds, 0 to 1000. NaN means 10.
    pub glide_ms: f32,
}

impl PanConfig {
    /// The centre with a 10 ms glide.
    pub const DEFAULT: Self = Self {
        position: 0.0,
        glide_ms: DEFAULT_GLIDE_MS,
    };
}

impl Default for PanConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Places a mono signal between left and right at constant power.
///
/// The centre is -3.01 dB on both sides.
#[derive(Debug, Clone)]
pub struct Pan {
    sample_rate: u32,
    config: PanConfig,
    position: f32,
    glide: Glide,
}

impl Pan {
    /// Creates a pan for a sample rate in Hz.
    pub fn new(sample_rate: u32, config: PanConfig) -> Result<Self, GainError> {
        check_rate(sample_rate)?;
        Ok(Self::build(sample_rate, config))
    }

    fn build(sample_rate: u32, config: PanConfig) -> Self {
        let position = setting(config.position, 0.0, -1.0, 1.0);
        Self {
            sample_rate,
            config,
            position,
            glide: Glide::new(sample_rate, config.glide_ms, position),
        }
    }

    /// Writes `input` to `left` and `right`. On an error nothing changes.
    pub fn process(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> Result<(), GainError> {
        let frames = input.len();
        if left.len() != frames || right.len() != frames {
            return Err(GainError::UnevenLengths);
        }
        if frames == 0 {
            return Ok(());
        }
        left.copy_from_slice(input);
        right.copy_from_slice(input);

        self.glide.begin();
        let mut buffer = [0.0; CHUNK];
        let mut lefts = [0.0; CHUNK];
        let mut rights = [0.0; CHUNK];
        let mut done = 0;
        while self.glide.remaining > 0 && done < frames {
            let positions = self.glide.fill(&mut buffer, frames - done);
            for ((x, l), r) in positions.iter().zip(&mut lefts).zip(&mut rights) {
                (*l, *r) = pan_gains(*x);
            }
            let end = done + positions.len();
            scale(&mut left[done..end], &lefts);
            scale(&mut right[done..end], &rights);
            done = end;
        }
        let (l, r) = pan_gains(self.glide.target);
        hold(&mut left[done..], l);
        hold(&mut right[done..], r);
        Ok(())
    }

    /// Sets the position, -1 (left) to 1 (right). NaN is ignored.
    pub fn set_position(&mut self, position: f32) {
        self.position = setting(position, self.position, -1.0, 1.0);
        self.config.position = self.position;
        self.glide.set(self.position);
    }

    /// Sets the glide time for later changes, 0 to 1000 ms. NaN is ignored.
    pub fn set_glide_ms(&mut self, glide_ms: f32) {
        self.glide.set_time(glide_ms);
        self.config.glide_ms = setting(glide_ms, self.config.glide_ms, 0.0, 1000.0);
    }

    /// The position that was set.
    pub fn position(&self) -> f32 {
        self.position
    }

    /// Whether the sound is still on its way to the position that was set.
    pub fn is_moving(&self) -> bool {
        self.glide.is_moving()
    }

    /// Returns to a fresh state. The settings are kept, and a move in progress is completed.
    pub fn reset(&mut self) {
        *self = Self::build(self.sample_rate, self.config);
    }
}

// ---------------------------------------------------------------- balance

/// How [`Balance`] changes the two sides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BalanceLaw {
    /// The side moved towards stays as it is. The other falls in a straight
    /// line to 0.
    #[default]
    Cut,
    /// The side moved towards rises in a straight line to twice its level.
    /// The other falls in a straight line to 0.
    Linear,
}

impl BalanceLaw {
    fn gains(self, x: f32) -> (f32, f32) {
        let (left, right) = (1.0 - x, 1.0 + x);
        match self {
            Self::Cut => (left.min(1.0), right.min(1.0)),
            Self::Linear => (left, right),
        }
    }
}

/// Starting settings for [`Balance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalanceConfig {
    /// The law, fixed at creation.
    pub law: BalanceLaw,
    /// Position, -1 (left) to 1 (right). NaN means the centre.
    pub position: f32,
    /// Glide time in milliseconds, 0 to 1000. NaN means 10.
    pub glide_ms: f32,
}

impl BalanceConfig {
    /// [`BalanceLaw::Cut`] at the centre with a 10 ms glide.
    pub const DEFAULT: Self = Self {
        law: BalanceLaw::Cut,
        position: 0.0,
        glide_ms: DEFAULT_GLIDE_MS,
    };
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Shifts a stereo signal to one side without mixing left and right.
///
/// At the centre and not moving, finite samples pass bit for bit. During a
/// move each side's gain glides by itself, so neither has a corner when the
/// position crosses the centre.
#[derive(Debug, Clone)]
pub struct Balance {
    sample_rate: u32,
    config: BalanceConfig,
    position: f32,
    left: Glide,
    right: Glide,
}

impl Balance {
    /// Creates a balance for a sample rate in Hz.
    pub fn new(sample_rate: u32, config: BalanceConfig) -> Result<Self, GainError> {
        check_rate(sample_rate)?;
        Ok(Self::build(sample_rate, config))
    }

    fn build(sample_rate: u32, config: BalanceConfig) -> Self {
        let position = setting(config.position, 0.0, -1.0, 1.0);
        let (left, right) = config.law.gains(position);
        Self {
            sample_rate,
            config,
            position,
            left: Glide::new(sample_rate, config.glide_ms, left),
            right: Glide::new(sample_rate, config.glide_ms, right),
        }
    }

    /// Applies the balance in place. On an error nothing changes.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<(), GainError> {
        let frames = left.len();
        if right.len() != frames {
            return Err(GainError::UnevenLengths);
        }
        run(&mut self.left, &mut [left], frames);
        run(&mut self.right, &mut [right], frames);
        Ok(())
    }

    /// Sets the position, -1 (left) to 1 (right). NaN is ignored.
    pub fn set_position(&mut self, position: f32) {
        self.position = setting(position, self.position, -1.0, 1.0);
        self.config.position = self.position;
        let (left, right) = self.config.law.gains(self.position);
        self.left.set(left);
        self.right.set(right);
    }

    /// Sets the glide time for later changes, 0 to 1000 ms. NaN is ignored.
    pub fn set_glide_ms(&mut self, glide_ms: f32) {
        self.left.set_time(glide_ms);
        self.right.set_time(glide_ms);
        self.config.glide_ms = setting(glide_ms, self.config.glide_ms, 0.0, 1000.0);
    }

    /// The position that was set.
    pub fn position(&self) -> f32 {
        self.position
    }

    /// Whether either side is still on its way to the position that was set.
    pub fn is_moving(&self) -> bool {
        self.left.is_moving() || self.right.is_moving()
    }

    /// Returns to a fresh state. The settings are kept, and a move in progress is completed.
    pub fn reset(&mut self) {
        *self = Self::build(self.sample_rate, self.config);
    }
}

#[cfg(test)]
mod tests;
