//! Meters: level (sample peak and RMS), true peak, and loudness.
//!
//! The three meters are separate, so you only pay for what you use. They read
//! plain `f32` channel slices and never change them. Memory is allocated only
//! when a meter is created; processing, settings and readings are safe on an
//! audio thread.
//!
//! NaN and infinite samples count as 0, and so do samples below 1e-25
//! (-500 dBFS). A level of nothing reads as negative infinity.
//!
//! Two lower-level pieces are for callers that keep their own meter state, as a
//! display or a renderer does:
//!
//! - [`peak`], [`peak_and_mean_square`] and [`WholeLevel`]: the raw linear
//!   numbers of a block or of a whole signal, with no sample replaced.
//! - [`Ballistics`]: a display meter's motion over those numbers: a peak that
//!   falls at a set rate, a peak hold, an exponentially smoothed RMS and a
//!   clip count.

use crate::math::{cosf, exp10, lnf, powf, sinf};

mod ballistics;
mod block;

pub use ballistics::{Ballistics, BallisticsConfig, Coefficients, Reading};
pub use block::{WholeLevel, peak, peak_and_mean_square};
use std::f64::consts::{LOG10_2, LOG10_E, PI};
use std::fmt;

/// The most channels a meter accepts.
pub const MAX_CHANNELS: usize = 8;

const MIN_RATE: u32 = 8_000;
const MAX_RATE: u32 = 192_000;

/// Samples handled side by side, so the compiler can use vector instructions.
const LANES: usize = 8;

/// Smaller samples count as 0. Products with filter taps then stay far above
/// the subnormal range, where some processors are very slow.
const QUIETEST: f32 = 1e-25;

/// Why a meter could not be created, or could not process a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeterError {
    /// The sample rate is outside 8 to 192 kHz.
    SampleRate(u32),
    /// A meter needs 1 to [`MAX_CHANNELS`] channels.
    Channels(usize),
    /// A loudness meter with more than two channels needs
    /// [`LoudnessMeter::with_layout`].
    LayoutNeeded(usize),
    /// The block has a different number of channels than the meter.
    ChannelCount {
        /// Channels the meter was created with.
        expected: usize,
        /// Channels in the block.
        found: usize,
    },
    /// The channels in the block have different lengths.
    UnevenLengths,
}

impl fmt::Display for MeterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SampleRate(rate) => {
                write!(f, "sample rate {rate} Hz is outside 8000 to 192000 Hz")
            }
            Self::Channels(count) => {
                write!(f, "{count} channels, but a meter takes 1 to {MAX_CHANNELS}")
            }
            Self::LayoutNeeded(count) => {
                write!(f, "{count} channels need a layout to measure loudness")
            }
            Self::ChannelCount { expected, found } => {
                write!(f, "expected {expected} channels, found {found}")
            }
            Self::UnevenLengths => write!(f, "channels have different lengths"),
        }
    }
}

impl std::error::Error for MeterError {}

// ---------------------------------------------------------------- shared parts

fn check_setup(sample_rate: u32, channels: usize) -> Result<(), MeterError> {
    if !(MIN_RATE..=MAX_RATE).contains(&sample_rate) {
        return Err(MeterError::SampleRate(sample_rate));
    }
    if !(1..=MAX_CHANNELS).contains(&channels) {
        return Err(MeterError::Channels(channels));
    }
    Ok(())
}

/// Checks a block and returns its length in frames.
fn check_block(block: &[&[f32]], expected: usize) -> Result<usize, MeterError> {
    if block.len() != expected {
        return Err(MeterError::ChannelCount {
            expected,
            found: block.len(),
        });
    }
    let frames = block.first().map_or(0, |channel| channel.len());
    if block.iter().any(|channel| channel.len() != frames) {
        return Err(MeterError::UnevenLengths);
    }
    Ok(frames)
}

/// Replaces NaN, infinite and extremely small samples with 0.
#[inline(always)]
fn clean(x: f32) -> f32 {
    let size = x.abs();
    let finite = if size <= f32::MAX { x } else { 0.0 };
    if size >= QUIETEST { finite } else { 0.0 }
}

#[inline(always)]
fn larger(a: f32, b: f32) -> f32 {
    if b > a { b } else { a }
}

/// `10 log10(power)`. The exponent is split off first, so the `f32` logarithm
/// only sees 1 to 2 and the whole `f64` range works.
fn power_to_db(power: f64) -> f64 {
    if power < f64::MIN_POSITIVE {
        return f64::NEG_INFINITY;
    }
    let bits = power.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    10.0 * (LOG10_2 * f64::from(exponent) + LOG10_E * f64::from(lnf(mantissa as f32)))
}

fn amplitude_to_db(amplitude: f64) -> f32 {
    power_to_db(amplitude * amplitude) as f32
}

/// Divides a period of frames into `count` steps that differ by at most one
/// frame. Any `count` steps in a row cover exactly one period.
#[derive(Clone, Debug)]
struct Steps {
    period: usize,
    count: usize,
    index: usize,
    len: usize,
    done: usize,
}

impl Steps {
    fn new(period: usize, count: usize) -> Self {
        Self {
            period,
            count,
            index: 0,
            len: period / count,
            done: 0,
        }
    }

    fn restart(&mut self) {
        *self = Self::new(self.period, self.count);
    }

    /// Frames left in the current step; always at least 1.
    fn left(&self) -> usize {
        self.len - self.done
    }

    /// Moves on by at most `left()` frames. Returns the step's index if that
    /// finished it.
    fn advance(&mut self, frames: usize) -> Option<usize> {
        self.done += frames;
        if self.done < self.len {
            return None;
        }
        let finished = self.index;
        self.done = 0;
        self.index = (finished + 1) % self.count;
        let start = self.index * self.period / self.count;
        let end = (self.index + 1) * self.period / self.count;
        self.len = end - start;
        Some(finished)
    }
}

// ----------------------------------------------------------------------- level

/// RMS steps per second: each step is at most 5 ms.
const RMS_STEPS_PER_SECOND: usize = 200;

/// Settings for a [`LevelMeter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelConfig {
    /// Length of the RMS window in milliseconds, 10 to 1000. Values outside
    /// are brought into range, and NaN means the default.
    pub rms_window_ms: f32,
}

impl LevelConfig {
    /// A 300 ms RMS window.
    pub const DEFAULT: Self = Self {
        rms_window_ms: 300.0,
    };
}

impl Default for LevelConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Debug)]
struct LevelChannel {
    /// Energy of the current step. A sample's lane depends only on its place
    /// in the step, so block sizes do not affect rounding.
    lanes: [f64; LANES],
    /// Energy of finished steps.
    steps: Vec<f64>,
    peak: f32,
    highest: f32,
}

impl LevelChannel {
    fn new() -> Self {
        Self {
            lanes: [0.0; LANES],
            steps: vec![0.0; RMS_STEPS_PER_SECOND],
            peak: 0.0,
            highest: 0.0,
        }
    }

    fn clear_rms(&mut self) {
        self.lanes = [0.0; LANES];
        self.steps.fill(0.0);
    }

    fn run(&mut self, position: usize, input: &[f32]) {
        let lane = position % LANES;
        let (head, rest) = input.split_at(((LANES - lane) % LANES).min(input.len()));
        let (chunks, tail) = rest.as_chunks::<LANES>();

        let mut peaks = [0.0_f32; LANES];
        add_samples(&mut self.lanes[lane..], &mut peaks[lane..], head);
        let mut lanes = self.lanes;
        for chunk in chunks {
            let x = chunk.map(clean);
            for (peak, &x) in peaks.iter_mut().zip(&x) {
                *peak = larger(*peak, x.abs());
            }
            for (sum, &x) in lanes.iter_mut().zip(&x) {
                let x = f64::from(x);
                *sum += x * x;
            }
        }
        add_samples(&mut lanes, &mut peaks, tail);
        self.lanes = lanes;

        self.peak = peaks.into_iter().fold(self.peak, larger);
        self.highest = larger(self.highest, self.peak);
    }

    fn finish_step(&mut self, index: usize) {
        self.steps[index] = self.lanes.iter().sum();
        self.lanes = [0.0; LANES];
    }
}

fn add_samples(sums: &mut [f64], peaks: &mut [f32], input: &[f32]) {
    for ((sum, peak), &x) in sums.iter_mut().zip(peaks).zip(input) {
        let x = clean(x);
        *peak = larger(*peak, x.abs());
        let x = f64::from(x);
        *sum += x * x;
    }
}

/// Sample peak and RMS for each channel.
///
/// RMS uses a sliding rectangular window that moves in steps of at most 5 ms.
/// Until the window has filled, the missing part counts as silence. A
/// full-scale sine reads -3.01 dBFS.
#[derive(Clone, Debug)]
pub struct LevelMeter {
    sample_rate: u32,
    steps: Steps,
    channels: Vec<LevelChannel>,
}

impl LevelMeter {
    /// Creates a meter for 8 to 192 kHz and 1 to 8 channels.
    ///
    /// # Errors
    /// If the sample rate or the channel count is out of range.
    pub fn new(sample_rate: u32, channels: usize, config: LevelConfig) -> Result<Self, MeterError> {
        check_setup(sample_rate, channels)?;
        let ms = if config.rms_window_ms.is_nan() {
            LevelConfig::DEFAULT.rms_window_ms
        } else {
            config.rms_window_ms
        };
        Ok(Self {
            sample_rate,
            steps: rms_steps(sample_rate, ms),
            channels: (0..channels).map(|_| LevelChannel::new()).collect(),
        })
    }

    /// Reads a block of any length, one slice per channel.
    ///
    /// # Errors
    /// If the channel count is wrong or the lengths differ. The meter is then
    /// unchanged.
    pub fn process(&mut self, block: &[&[f32]]) -> Result<(), MeterError> {
        let frames = check_block(block, self.channels.len())?;
        let mut start = 0;
        while start < frames {
            let len = self.steps.left().min(frames - start);
            for (channel, input) in self.channels.iter_mut().zip(block) {
                channel.run(self.steps.done, &input[start..start + len]);
            }
            start += len;
            if let Some(index) = self.steps.advance(len) {
                for channel in &mut self.channels {
                    channel.finish_step(index);
                }
            }
        }
        Ok(())
    }

    /// Changes the RMS window, 10 to 1000 ms. Values outside are brought into
    /// range and NaN is ignored. A new length restarts the RMS from silence;
    /// the peaks are kept.
    pub fn set_rms_window_ms(&mut self, ms: f32) {
        if ms.is_nan() {
            return;
        }
        let steps = rms_steps(self.sample_rate, ms);
        if steps.period != self.steps.period {
            self.steps = steps;
            for channel in &mut self.channels {
                channel.clear_rms();
            }
        }
    }

    /// The channel's highest sample since the last call, in dBFS. Starts a new
    /// peak. A channel that does not exist reads as negative infinity.
    pub fn take_peak_db(&mut self, channel: usize) -> f32 {
        self.channels
            .get_mut(channel)
            .map_or(f32::NEG_INFINITY, |channel| {
                amplitude_to_db(f64::from(std::mem::take(&mut channel.peak)))
            })
    }

    /// The channel's highest sample since [`reset`](Self::reset), in dBFS. A
    /// channel that does not exist reads as negative infinity.
    pub fn max_peak_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(f32::NEG_INFINITY, |channel| {
                amplitude_to_db(f64::from(channel.highest))
            })
    }

    /// The channel's RMS over the window, in dBFS. A channel that does not
    /// exist reads as negative infinity.
    pub fn rms_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(f32::NEG_INFINITY, |channel| {
                let energy: f64 = channel.steps.iter().take(self.steps.count).sum();
                power_to_db(energy / self.steps.period as f64) as f32
            })
    }

    /// Forgets all sound. The RMS window length is kept.
    pub fn reset(&mut self) {
        self.steps.restart();
        for channel in &mut self.channels {
            channel.clear_rms();
            channel.peak = 0.0;
            channel.highest = 0.0;
        }
    }
}

fn rms_steps(sample_rate: u32, ms: f32) -> Steps {
    let ms = f64::from(ms.clamp(10.0, 1000.0));
    let frames = (ms * f64::from(sample_rate) / 1000.0 + 0.5) as usize;
    // At most RMS_STEPS_PER_SECOND, because the window is at most a second.
    let count = (frames * RMS_STEPS_PER_SECOND).div_ceil(sample_rate as usize);
    Steps::new(frames, count)
}

// ------------------------------------------------------------------- true peak

const TAPS: usize = 16;
const HISTORY: usize = TAPS - 1;
const CHUNK: usize = 64;
/// Input needed for `LANES` outputs.
const SPAN: usize = HISTORY + LANES;
const KAISER_BETA: f64 = 4.0;
/// Taps are scaled down so that full-range `f32` input cannot overflow: their
/// magnitudes add up to less than 4 before scaling.
const TAP_SCALE: f64 = 0.25;

/// Interpolates at `offset` (between 0 and 1) after the eighth of 16 samples,
/// with a Kaiser-windowed sinc.
fn interpolator(offset: f64) -> [f32; TAPS] {
    let half = (TAPS / 2) as f64;
    let mut taps = [0.0_f64; TAPS];
    for (i, tap) in taps.iter_mut().enumerate() {
        let t = i as f64 - (half - 1.0) - offset;
        let u = t / half;
        // sin(pi t) only changes sign from tap to tap; its size cancels out
        // when the taps are scaled to a sum of 1.
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *tap = sign * bessel_i0(KAISER_BETA * KAISER_BETA * (1.0 - u * u)) / t;
    }
    let sum: f64 = taps.iter().sum();
    taps.map(|tap| (TAP_SCALE * tap / sum) as f32)
}

/// The modified Bessel function I0, from the square of its argument. Accurate
/// for the small arguments used here.
fn bessel_i0(square: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=20 {
        let k = f64::from(k);
        term *= square / (4.0 * k * k);
        sum += term;
    }
    sum
}

#[inline(always)]
fn interpolate(taps: &[f32; TAPS], span: &[f32]) -> [f32; LANES] {
    let mut out = [0.0_f32; LANES];
    for (&tap, inputs) in taps.iter().zip(span.windows(LANES)) {
        for (y, &x) in out.iter_mut().zip(inputs) {
            *y += tap * x;
        }
    }
    out
}

#[derive(Clone, Debug)]
struct TruePeakChannel {
    /// The last `HISTORY` samples, then room for a chunk.
    buffer: [f32; HISTORY + CHUNK],
    peak: f64,
    highest: f64,
}

impl TruePeakChannel {
    const FRESH: Self = Self {
        buffer: [0.0; HISTORY + CHUNK],
        peak: 0.0,
        highest: 0.0,
    };

    fn run(&mut self, phases: &[[f32; TAPS]], input: &[f32]) {
        let mut sample_peak = 0.0_f32;
        let mut between = [0.0_f32; LANES];
        for chunk in input.chunks(CHUNK) {
            for (slot, &x) in self.buffer[HISTORY..].iter_mut().zip(chunk) {
                let x = clean(x);
                *slot = x;
                sample_peak = larger(sample_peak, x.abs());
            }
            if phases.is_empty() {
                continue;
            }
            for start in (0..chunk.len()).step_by(LANES) {
                let span = &self.buffer[start..start + SPAN];
                let wanted = (chunk.len() - start).min(LANES);
                for taps in phases {
                    let mut out = interpolate(taps, span);
                    // Lanes past the end of the chunk hold old samples.
                    out[wanted..].fill(0.0);
                    for (peak, &y) in between.iter_mut().zip(&out) {
                        *peak = larger(*peak, y.abs());
                    }
                }
            }
            self.buffer
                .copy_within(chunk.len()..chunk.len() + HISTORY, 0);
        }
        let between = f64::from(between.into_iter().fold(0.0, larger)) / TAP_SCALE;
        self.peak = self.peak.max(between).max(f64::from(sample_peak));
        self.highest = self.highest.max(self.peak);
    }
}

/// True peak for each channel: the peak of the waveform between the samples,
/// after ITU-R BS.1770-5 Annex 2.
///
/// Oversamples 4 times below 96 kHz and 2 times from 96 kHz. At 192 kHz it
/// reads the samples themselves. A reading is never below the sample peak.
///
/// Measured on tones up to 20 kHz at 44.1, 48 and 96 kHz, it reads at most
/// 0.4 dB low and 0.12 dB high. The lowest readings come from tones at a simple
/// fraction of the sample rate, such as a third or two fifths.
#[derive(Clone, Debug)]
pub struct TruePeakMeter {
    phases: [[f32; TAPS]; 3],
    phase_count: usize,
    channels: Vec<TruePeakChannel>,
}

impl TruePeakMeter {
    /// Peaks between samples are seen this many frames late. At the end of a
    /// file, process this many frames of silence to include the last ones.
    pub const LATENCY_FRAMES: usize = TAPS / 2;

    /// Creates a meter for 8 to 192 kHz and 1 to 8 channels.
    ///
    /// # Errors
    /// If the sample rate or the channel count is out of range.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, MeterError> {
        check_setup(sample_rate, channels)?;
        Ok(Self {
            // The halfway point comes first: it is the only one used at 2x.
            phases: [interpolator(0.5), interpolator(0.25), interpolator(0.75)],
            phase_count: match sample_rate {
                0..96_000 => 3,
                96_000..192_000 => 1,
                _ => 0,
            },
            channels: vec![TruePeakChannel::FRESH; channels],
        })
    }

    /// Reads a block of any length, one slice per channel.
    ///
    /// # Errors
    /// If the channel count is wrong or the lengths differ. The meter is then
    /// unchanged.
    pub fn process(&mut self, block: &[&[f32]]) -> Result<(), MeterError> {
        check_block(block, self.channels.len())?;
        let phases = &self.phases[..self.phase_count];
        for (channel, input) in self.channels.iter_mut().zip(block) {
            channel.run(phases, input);
        }
        Ok(())
    }

    /// The channel's true peak since the last call, in dBTP. Starts a new
    /// peak. A channel that does not exist reads as negative infinity.
    pub fn take_peak_db(&mut self, channel: usize) -> f32 {
        self.channels
            .get_mut(channel)
            .map_or(f32::NEG_INFINITY, |channel| {
                amplitude_to_db(std::mem::take(&mut channel.peak))
            })
    }

    /// The channel's true peak since [`reset`](Self::reset), in dBTP. A
    /// channel that does not exist reads as negative infinity.
    pub fn max_peak_db(&self, channel: usize) -> f32 {
        self.channels
            .get(channel)
            .map_or(f32::NEG_INFINITY, |channel| {
                amplitude_to_db(channel.highest)
            })
    }

    /// Forgets all sound.
    pub fn reset(&mut self) {
        self.channels.fill(TruePeakChannel::FRESH);
    }
}

// -------------------------------------------------------------------- loudness

/// Loudness windows move in steps of 10 ms.
const STEPS_PER_SECOND: usize = 100;
const MOMENTARY_STEPS: usize = 40;
const SHORT_TERM_STEPS: usize = 300;
/// Gated blocks and range values are taken every 100 ms.
const BLOCK_STEPS: u64 = 10;

const LOUDNESS_OFFSET: f64 = -0.691;
const ABSOLUTE_GATE: f64 = -70.0;

const BIN_LU: f64 = 0.05;
/// Covers -70 to +30 LUFS. Louder blocks go in the last bin.
const BINS: usize = 2000;

/// Filter memory below this becomes 0 at the end of each step, long before it
/// can decay into slow subnormal numbers.
const STATE_FLOOR: f64 = 1e-30;

const TABLE_RATE: f64 = 48_000.0;

const SHELF: Biquad = Biquad {
    b0: 1.53512485958697,
    b1: -2.69169618940638,
    b2: 1.19839281085285,
    a1: -1.69065929318241,
    a2: 0.73248077421585,
};

const HIGH_PASS: Biquad = Biquad {
    b0: 1.0,
    b1: -2.0,
    b2: 1.0,
    a1: -1.99004745483398,
    a2: 0.99007225036621,
};

/// Angle of the `SHELF` poles at 48 kHz, in radians: acos(-a1 / (2 sqrt(a2))).
const SHELF_POLE_ANGLE: f64 = 0.15696244;

/// Where the shelf is matched between 0 Hz and Nyquist: on its slope.
const SHELF_MATCH_HZ: f64 = 1500.0;

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    /// Moves a 48 kHz filter to another rate: undoes the bilinear transform,
    /// then applies it again. Exact at low frequencies.
    fn remapped(self, sample_rate: f64) -> Self {
        let k = sample_rate / TABLE_RATE;
        let remap = |c0: f64, c1: f64, c2: f64| {
            let p2 = (c0 - c1 + c2) * k * k;
            let p1 = 2.0 * (c0 - c2) * k;
            let p0 = c0 + c1 + c2;
            [p2 + p1 + p0, 2.0 * (p0 - p2), p2 - p1 + p0]
        };
        let [b0, b1, b2] = remap(self.b0, self.b1, self.b2);
        let [a0, a1, a2] = remap(1.0, self.a1, self.a2);
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }

    /// Squared gain where sin^2(half the angular frequency) is `s`.
    fn squared_gain(self, s: f64) -> f64 {
        squared_size([self.b0, self.b1, self.b2], s) / squared_size([1.0, self.a1, self.a2], s)
    }
}

/// |c0 + c1/z + c2/z^2|^2 on the unit circle, where sin^2(w/2) is `s`.
fn squared_size([c0, c1, c2]: [f64; 3], s: f64) -> f64 {
    let at_zero = c0 + c1 + c2;
    let at_nyquist = c0 - c1 + c2;
    at_zero * at_zero * (1.0 - s) + at_nyquist * at_nyquist * s - 16.0 * c0 * c2 * s * (1.0 - s)
}

/// sin^2(w/2) for a frequency at a sample rate.
fn half_angle(frequency: f64, sample_rate: f64) -> f64 {
    let sine = f64::from(sinf((PI * frequency / sample_rate) as f32));
    sine * sine
}

/// The shelf for rates below 48 kHz, where remapping would bend it too much.
/// The poles keep their frequency and decay time. The zeros are solved so that
/// the gain equals the 48 kHz gain at 0 Hz, 1500 Hz and Nyquist.
fn shelf_for_low_rate(sample_rate: f64) -> Biquad {
    let ratio = TABLE_RATE / sample_rate;
    let a2 = f64::from(powf(SHELF.a2 as f32, ratio as f32));
    let radius = f64::from(powf(SHELF.a2 as f32, (0.5 * ratio) as f32));
    let a1 = -2.0 * radius * f64::from(cosf((SHELF_POLE_ANGLE * ratio) as f32));

    // The numerator's size at 0 Hz (where the gain is 1) and at Nyquist.
    let at_zero = 1.0 + a1 + a2;
    let nyquist_gain = SHELF.squared_gain(half_angle(0.5 * sample_rate, TABLE_RATE));
    let at_nyquist = (1.0 - a1 + a2) * f64::from(powf(nyquist_gain as f32, 0.5));

    // -4 b0 b2, from the squared size wanted at the matching frequency.
    let s = half_angle(SHELF_MATCH_HZ, sample_rate);
    let wanted =
        SHELF.squared_gain(half_angle(SHELF_MATCH_HZ, TABLE_RATE)) * squared_size([1.0, a1, a2], s);
    let product = (wanted - at_zero * at_zero * (1.0 - s) - at_nyquist * at_nyquist * s)
        / (4.0 * s * (1.0 - s));

    // b0 and b2 from their sum and difference.
    let sum = 0.5 * (at_zero + at_nyquist);
    let difference = f64::from(powf((sum * sum + product) as f32, 0.5));
    Biquad {
        b0: 0.5 * (sum + difference),
        b1: 0.5 * (at_zero - at_nyquist),
        b2: 0.5 * (sum - difference),
        a1,
        a2,
    }
}

fn k_weighting(sample_rate: u32) -> [Biquad; 2] {
    let rate = f64::from(sample_rate);
    match sample_rate {
        48_000 => [SHELF, HIGH_PASS],
        0..48_000 => [shelf_for_low_rate(rate), HIGH_PASS.remapped(rate)],
        _ => [SHELF.remapped(rate), HIGH_PASS.remapped(rate)],
    }
}

/// What a channel carries, which decides its weight in the loudness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// Front left, weight 1.
    Left,
    /// Front right, weight 1.
    Right,
    /// Front centre, weight 1.
    Centre,
    /// Left surround, weight 1.41.
    LeftSurround,
    /// Right surround, weight 1.41.
    RightSurround,
    /// Low-frequency effects, not measured.
    Lfe,
    /// Any other speaker, such as rear or height, weight 1.
    Other,
}

impl Channel {
    fn weight(self) -> f64 {
        match self {
            Self::Left | Self::Right | Self::Centre | Self::Other => 1.0,
            Self::LeftSurround | Self::RightSurround => 1.41,
            Self::Lfe => 0.0,
        }
    }
}

#[derive(Clone, Debug)]
struct WeightedChannel {
    weight: f64,
    state: [f64; 4],
    /// Energy in the current step.
    energy: f64,
}

impl WeightedChannel {
    fn run(&mut self, [shelf, high_pass]: &[Biquad; 2], input: &[f32]) {
        let [mut s1, mut s2, mut t1, mut t2] = self.state;
        let mut energy = self.energy;
        for &x in input {
            let x = f64::from(clean(x));
            let y = shelf.b0 * x + s1;
            s1 = shelf.b1 * x + s2 - shelf.a1 * y;
            s2 = shelf.b2 * x - shelf.a2 * y;
            let z = high_pass.b0 * y + t1;
            t1 = high_pass.b1 * y + t2 - high_pass.a1 * z;
            t2 = high_pass.b2 * y - high_pass.a2 * z;
            energy += z * z;
        }
        self.state = [s1, s2, t1, t2];
        self.energy = energy;
    }

    /// Ends a step and returns its weighted energy.
    fn finish_step(&mut self) -> f64 {
        for value in &mut self.state {
            if value.abs() < STATE_FLOOR {
                *value = 0.0;
            }
        }
        self.weight * std::mem::take(&mut self.energy)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Bin {
    count: u64,
    power: f64,
}

impl Bin {
    fn mean(self) -> f64 {
        self.power / self.count as f64
    }
}

/// Block powers sorted by loudness. Each bin keeps its exact total power, so
/// only the position of a relative gate is rounded, by less than one bin.
#[derive(Clone, Debug)]
struct Histogram {
    bins: Vec<Bin>,
    total: Bin,
}

impl Histogram {
    fn new() -> Self {
        Self {
            bins: vec![Bin::default(); BINS],
            total: Bin::default(),
        }
    }

    fn clear(&mut self) {
        self.bins.fill(Bin::default());
        self.total = Bin::default();
    }

    fn add(&mut self, power: f64) {
        let above_gate = loudness(power) - ABSOLUTE_GATE;
        let index = ((above_gate / BIN_LU) as usize).min(BINS - 1);
        for bin in [&mut self.bins[index], &mut self.total] {
            bin.count += 1;
            bin.power += power;
        }
    }

    fn filled(&self) -> impl Iterator<Item = Bin> + '_ {
        self.bins.iter().copied().filter(|bin| bin.count > 0)
    }

    /// Mean power of the blocks above the second gate, which is 10 LU below the
    /// average.
    fn gated_power(&self) -> f64 {
        if self.total.count == 0 {
            return 0.0;
        }
        let gate = self.total.mean() * 0.1;
        let mut kept = Bin::default();
        for bin in self.filled().filter(|bin| bin.mean() > gate) {
            kept.count += bin.count;
            kept.power += bin.power;
        }
        if kept.count == 0 { 0.0 } else { kept.mean() }
    }

    /// Distance between the 10th and 95th percentiles, in LU.
    fn range(&self) -> f64 {
        if self.total.count == 0 {
            return 0.0;
        }
        let gate = self.total.mean() * 0.01;
        let kept = || self.filled().filter(|bin| bin.mean() >= gate);
        let count: u64 = kept().map(|bin| bin.count).sum();
        // round((count - 1) * percent / 100 + 1), in whole numbers.
        let at_percent = |percent: u64| {
            let number = (count.saturating_sub(1) * percent + 50) / 100 + 1;
            let mut passed = 0;
            kept()
                .find(|bin| {
                    passed += bin.count;
                    passed >= number
                })
                .map(|bin| power_to_db(bin.mean()))
        };
        match (at_percent(10), at_percent(95)) {
            (Some(low), Some(high)) => high - low,
            _ => 0.0,
        }
    }
}

fn loudness(power: f64) -> f64 {
    power_to_db(power) + LOUDNESS_OFFSET
}

/// Loudness of all channels together, after ITU-R BS.1770-5 Annex 1, EBU Tech
/// 3341 and EBU Tech 3342.
///
/// Windows move in steps of 10 ms. Until the momentary or short-term window
/// has filled, the missing part counts as silence, so the reading rises to its
/// value. Memory is fixed, whatever the length of the programme.
///
/// Sound above 24 kHz in a high-rate file counts too. Some tools convert to
/// 48 kHz first, which removes it, so they read lower on such files.
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    sample_rate: f64,
    filters: [Biquad; 2],
    channels: Vec<WeightedChannel>,
    steps: Steps,
    /// Weighted energy of the last 3 s, one value per step.
    energies: Vec<f64>,
    next: usize,
    momentary: f64,
    short_term: f64,
    max_momentary: f64,
    max_short_term: f64,
    absolute_gate: f64,
    blocks: Histogram,
    short_terms: Histogram,
    paused: bool,
    /// Whether any of the current step was heard while paused.
    step_paused: bool,
    /// Whole steps since the start or the last pause.
    running_steps: u64,
}

impl LoudnessMeter {
    /// Creates a mono or stereo meter for 8 to 192 kHz. Mono counts as one
    /// channel. For more channels, use [`with_layout`](Self::with_layout).
    ///
    /// # Errors
    /// If the sample rate is out of range, or there are not 1 or 2 channels.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, MeterError> {
        check_setup(sample_rate, channels)?;
        match channels {
            1 => Self::with_layout(sample_rate, &[Channel::Centre]),
            2 => Self::with_layout(sample_rate, &[Channel::Left, Channel::Right]),
            _ => Err(MeterError::LayoutNeeded(channels)),
        }
    }

    /// Creates a meter for 1 to 8 named channels, in the order in which
    /// [`process`](Self::process) will receive them.
    ///
    /// # Errors
    /// If the sample rate or the channel count is out of range.
    pub fn with_layout(sample_rate: u32, layout: &[Channel]) -> Result<Self, MeterError> {
        check_setup(sample_rate, layout.len())?;
        Ok(Self {
            sample_rate: f64::from(sample_rate),
            filters: k_weighting(sample_rate),
            channels: layout
                .iter()
                .map(|channel| WeightedChannel {
                    weight: channel.weight(),
                    state: [0.0; 4],
                    energy: 0.0,
                })
                .collect(),
            steps: Steps::new(sample_rate as usize, STEPS_PER_SECOND),
            energies: vec![0.0; SHORT_TERM_STEPS],
            next: 0,
            momentary: 0.0,
            short_term: 0.0,
            max_momentary: 0.0,
            max_short_term: 0.0,
            absolute_gate: exp10((ABSOLUTE_GATE - LOUDNESS_OFFSET) / 10.0),
            blocks: Histogram::new(),
            short_terms: Histogram::new(),
            paused: false,
            step_paused: false,
            running_steps: 0,
        })
    }

    /// Reads a block of any length, one slice per channel.
    ///
    /// # Errors
    /// If the channel count is wrong or the lengths differ. The meter is then
    /// unchanged.
    pub fn process(&mut self, block: &[&[f32]]) -> Result<(), MeterError> {
        let frames = check_block(block, self.channels.len())?;
        let mut start = 0;
        while start < frames {
            let len = self.steps.left().min(frames - start);
            for (channel, input) in self.channels.iter_mut().zip(block) {
                if channel.weight > 0.0 {
                    channel.run(&self.filters, &input[start..start + len]);
                }
            }
            self.step_paused |= self.paused;
            start += len;
            if self.steps.advance(len).is_some() {
                self.finish_step();
            }
        }
        Ok(())
    }

    fn finish_step(&mut self) {
        let mut energy = 0.0;
        for channel in &mut self.channels {
            energy += channel.finish_step();
        }
        self.energies[self.next] = energy;
        self.next = (self.next + 1) % SHORT_TERM_STEPS;

        // Added up afresh every time, so rounding errors cannot build up.
        let step_frames = self.sample_rate / STEPS_PER_SECOND as f64;
        let oldest = self.next + SHORT_TERM_STEPS - MOMENTARY_STEPS;
        let momentary: f64 = (oldest..oldest + MOMENTARY_STEPS)
            .map(|i| self.energies[i % SHORT_TERM_STEPS])
            .sum();
        let short_term: f64 = self.energies.iter().sum();
        self.momentary = momentary / (step_frames * MOMENTARY_STEPS as f64);
        self.short_term = short_term / (step_frames * SHORT_TERM_STEPS as f64);
        self.max_momentary = self.max_momentary.max(self.momentary);
        self.max_short_term = self.max_short_term.max(self.short_term);

        if std::mem::take(&mut self.step_paused) {
            self.running_steps = 0;
            return;
        }
        self.running_steps += 1;
        if !self.running_steps.is_multiple_of(BLOCK_STEPS) {
            return;
        }
        if self.running_steps >= MOMENTARY_STEPS as u64 && self.momentary > self.absolute_gate {
            self.blocks.add(self.momentary);
        }
        if self.running_steps >= SHORT_TERM_STEPS as u64 && self.short_term >= self.absolute_gate {
            self.short_terms.add(self.short_term);
        }
    }

    /// Loudness of the last 400 ms, in LUFS, not gated.
    pub fn momentary_lufs(&self) -> f32 {
        loudness(self.momentary) as f32
    }

    /// Loudness of the last 3 s, in LUFS, not gated.
    pub fn short_term_lufs(&self) -> f32 {
        loudness(self.short_term) as f32
    }

    /// Highest momentary loudness since [`reset`](Self::reset), in LUFS.
    pub fn max_momentary_lufs(&self) -> f32 {
        loudness(self.max_momentary) as f32
    }

    /// Highest short-term loudness since [`reset`](Self::reset), in LUFS.
    pub fn max_short_term_lufs(&self) -> f32 {
        loudness(self.max_short_term) as f32
    }

    /// Gated loudness since [`reset`](Self::reset), in LUFS. Negative infinity
    /// until a 400 ms block has been louder than -70 LUFS.
    ///
    /// Scans a 2000-bin histogram, so read it at display rate and not for
    /// every block of audio.
    pub fn integrated_lufs(&self) -> f32 {
        loudness(self.blocks.gated_power()) as f32
    }

    /// Loudness range since [`reset`](Self::reset), in LU. It is 0 until there
    /// have been 3 s of sound. Costs a few times as much to read as
    /// [`integrated_lufs`](Self::integrated_lufs).
    pub fn range_lu(&self) -> f32 {
        self.short_terms.range() as f32
    }

    /// Pauses integrated loudness and loudness range. The momentary and
    /// short-term readings, and their highest values, carry on.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Continues after [`pause`](Self::pause). Blocks never span a pause: new
    /// ones start at the next 10 ms step.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Whether the integrated measurement is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Forgets all sound, and ends a pause.
    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.state = [0.0; 4];
            channel.energy = 0.0;
        }
        self.steps.restart();
        self.energies.fill(0.0);
        self.next = 0;
        self.momentary = 0.0;
        self.short_term = 0.0;
        self.max_momentary = 0.0;
        self.max_short_term = 0.0;
        self.blocks.clear();
        self.short_terms.clear();
        self.paused = false;
        self.step_paused = false;
        self.running_steps = 0;
    }
}
