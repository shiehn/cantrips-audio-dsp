//! A feed-forward compressor with a soft knee, hold and side-chain, and a
//! choice of two gain curves and two detectors.
//!
//! The default curve, [`CurveMode::Decibel`], and its smoothing in decibels
//! follow D. Giannoulis, M. Massberg and J. D. Reiss, "Digital Dynamic Range
//! Compressor Design: A Tutorial and Analysis", J. Audio Eng. Soc. 60(6),
//! 2012.
//!
//! - **Level** is the sample peak: 0 dBFS is a magnitude of 1.0.
//! - **Attack** is the time for the gain reduction, in dB, to cover 63.2 % of
//!   its change after a step up in level.
//! - **Release** is the same measure after a step down, timed from the end of
//!   the hold.
//! - **Key gain** scales the side-chain level before detection, so it moves
//!   the effective threshold for the side-chain by its amount. It has no
//!   effect without a side-chain.
//!
//! The second curve, [`CurveMode::LinearExcess`], keeps a fraction of the
//! excess over the threshold in linear terms and reads a rectified-average
//! detector instead of the peak; see [`CurveMode`]. Threshold, attack,
//! release, hold, output gain, mix and the key work the same way in both.
//!
//! Either curve can instead read a threshold-gated detector, chosen with
//! [`DetectorMode::ThresholdGated`]: a one-pole pre-stage, then a one-pole
//! follower whose attack or release is chosen by whether the pre-stage is
//! above the threshold. Its attack and release are 99 % times and it has no
//! hold; see [`DetectorMode`]. The default, [`DetectorMode::Standard`], is
//! each curve's own detector, bit-identical to 0.3.1.
//!
//! The audio path uses only basic arithmetic. Its logarithm is the inverse
//! hyperbolic tangent series and its exponential is the Taylor series, both
//! after splitting off the power of two (M. Abramowitz and I. A. Stegun,
//! "Handbook of Mathematical Functions", 1964, sections 4.1 and 4.2).

use crate::math;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2, LN_2, LOG2_10, LOG10_2, LOG10_E};
use std::fmt;

const MAX_CHANNELS: usize = 8;

const THRESHOLD_DB: (f32, f32) = (-60.0, 0.0);
const RATIO: (f32, f32) = (1.0, 20.0);
const KNEE_DB: (f32, f32) = (0.0, 24.0);
const ATTACK_MS: (f32, f32) = (0.05, 200.0);
const RELEASE_MS: (f32, f32) = (0.5, 2000.0);
const HOLD_MS: (f32, f32) = (0.0, 50.0);
const OUTPUT_GAIN_DB: (f32, f32) = (-24.0, 24.0);
const MIX_PERCENT: (f32, f32) = (0.0, 100.0);
const KEY_GAIN_DB: (f32, f32) = (-24.0, 24.0);
const KEPT_FRACTION: (f32, f32) = (0.0, 1.0);
/// The pre-stage coefficient of the threshold-gated detector. It must be
/// above 0, so the smallest value kept is 1e-6.
const PRE_COEFFICIENT: (f32, f32) = (1e-6, 1.0);

/// Frames handled per pass. This has no effect on the output.
const CHUNK: usize = 64;
/// Full buckets in the peak hold.
const BUCKETS: usize = 8;
/// The detector reads at most +40 dBFS.
const MAX_PEAK: f32 = 100.0;
/// -100 dBFS, which is below the knee at every setting.
const MIN_PEAK: f32 = 1e-5;
/// With no overshoot, a smoothed value below this many dB becomes 0. The
/// rectified average uses the same bound as a level.
const SNAP_DB: f64 = 1e-5;

/// How long the rectified average's trend and mean estimates average over,
/// in ms. Their ripple stays inside the motion band for steady tones from
/// about 42 Hz up.
const FOLLOW_MS: f64 = 10.0;
/// The trend must pass this share of the level to count as a rise or fall.
const MOTION_BAND: f64 = 0.125;
/// A rise or fall is over once the trend is within this share of the level
/// and the level is within the same share of the mean.
const SETTLED_BAND: f64 = MOTION_BAND / 8.0;
/// Smaller trends and means count as 0, so they never become subnormal. The
/// threshold-gated detector uses the same bound for its two levels.
const TINY: f64 = 1e-30;
/// Release settings below this many ms are short for the rectified average.
/// Under them, while a rise may be starting, it moves at the slower of the
/// attack and this time instead of the release.
const WATCH_MS: f32 = 10.0;
/// The rectified average's attack is never shorter than this many ms.
const DETECTOR_ATTACK_FLOOR_MS: f32 = 0.1;

/// Every bit of an `f32` except the sign.
const MAGNITUDE_BITS: u32 = 0x7fff_ffff;
/// The bits of infinity. Finite magnitudes are below this.
const INFINITY_BITS: u32 = 0x7f80_0000;
/// The bits of 1e-30. Smaller magnitudes count as silence.
const TINY_BITS: u32 = 0x0da2_4260;
/// The bits of the square root of 0.5.
const SQRT_HALF_BITS: u32 = 0x3f35_04f3;

/// Octaves per decibel.
const LOG2_PER_DB: f64 = LOG2_10 / 20.0;
/// Decibels per octave.
const DB_PER_OCTAVE: f32 = (20.0 * LOG10_2) as f32;

/// Scale of the logarithm series: `2 * atanh(z)` in decibels.
const ATANH_DB: f64 = 40.0 * LOG10_E;
const LOG_SERIES: [f32; 4] = [
    ATANH_DB as f32,
    (ATANH_DB / 3.0) as f32,
    (ATANH_DB / 5.0) as f32,
    (ATANH_DB / 7.0) as f32,
];

/// Taylor series of `2^x` after its first term, which is 1.
const EXP_SERIES: [f32; 6] = [
    LN_2 as f32,
    (LN_2 * LN_2 / 2.0) as f32,
    (LN_2 * LN_2 * LN_2 / 6.0) as f32,
    (LN_2 * LN_2 * LN_2 * LN_2 / 24.0) as f32,
    (LN_2 * LN_2 * LN_2 * LN_2 * LN_2 / 120.0) as f32,
    (LN_2 * LN_2 * LN_2 * LN_2 * LN_2 * LN_2 / 720.0) as f32,
];
/// 1.5 * 2^23. Adding it to a small `f32` rounds that to a whole number, which
/// is then in the low bits of the sum.
const ROUND: f32 = 12_582_912.0;

/// Which gain curve and detector a [`Compressor`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CurveMode {
    /// A ratio in decibels with a soft knee, read from the held sample peak.
    /// The default, and the only curve before 0.3.0. Its output is
    /// bit-identical to 0.2.0.
    ///
    /// With [`DetectorMode::ThresholdGated`], the knee and ratio read that
    /// detector's level instead, with no hold and no smoothing in decibels.
    #[default]
    Decibel,
    /// Keeps a fraction of the excess over the threshold, in linear terms,
    /// read from a rectified average.
    ///
    /// With the detector level `d` and the threshold `T` as linear
    /// amplitudes (1.0 is full scale), the gain is 1 when `d <= T` and
    /// `(T + k * (d - T)) / d` above it, where `k` is the kept fraction
    /// (see [`CompressorConfig::kept_fraction`]). In decibels this is a
    /// ratio of about `1 / k` just above the threshold, tending to 1:1 far
    /// above it. The ratio and knee settings are not used.
    ///
    /// The rest of this section describes the curve's own detector, used
    /// with [`DetectorMode::Standard`]. With
    /// [`DetectorMode::ThresholdGated`], `d` is that detector's level.
    ///
    /// The detector reads the frame's level (the largest magnitude across
    /// the channels it reads, as with the default curve). It also keeps the
    /// trend and the mean of that level, each averaged over 10 ms. While the
    /// trend shows a rise of more than an eighth of the detector level, the
    /// detector follows the frame level as a plain average at the attack
    /// time; at other times it does so at the release time, except as
    /// described below for short releases. The rise ends once the trend has
    /// settled and the detector has reached the mean. Each stretch is a
    /// linear average of the magnitude, so for a steady signal the detector
    /// settles at the mean magnitude whatever the attack and release:
    /// `2 / pi` of the peak for a sine. With a release of 10 ms or more,
    /// changes smaller than an eighth of the level move at the release time.
    ///
    /// **Short releases.** A release under 10 ms can be as short as the
    /// period of the signal, and an average at that time would chase the
    /// waveform before a rise could be recognised. So with a release
    /// setting under 10 ms, while the trend shows a rise of more than a
    /// sixty-fourth of the level and the level is less than an eighth above
    /// the mean, the detector moves at the slower of the attack and 10 ms
    /// instead of at the release time. A rise is then recognised as it is
    /// with a 10 ms release and followed at the attack time, whatever the
    /// release. Rises smaller than an eighth of the level move at the slower
    /// of the attack and 10 ms. Falls move at the release time from their
    /// start. For tones below a few hundred hertz, the trend can pass a
    /// sixty-fourth of the level within each cycle at these release
    /// settings, and the steady level may then settle slightly off the mean
    /// magnitude.
    ///
    /// **Short attacks.** The detector's attack is never shorter than
    /// 0.1 ms. Under this curve, attack settings below 0.1 ms act as 0.1 ms.
    /// At such times an average follows each half-cycle of a tone rather
    /// than its level, and on a 1 kHz tone it can rise more slowly than at
    /// 0.1 ms.
    ///
    /// An average follows the waveform more closely the shorter its time.
    /// At attack or release times near or below the period of the signal,
    /// the detector level, and with it the gain, ripples about the mean
    /// magnitude while that time is in use. The average of the level is
    /// still the mean magnitude.
    ///
    /// When a fall of more than an eighth is recognised (within about
    /// 1.5 ms for a large fall), the detector stays where it is until the
    /// hold time, rounded up to whole frames, has passed since the fall
    /// began. The release then starts from there.
    LinearExcess,
}

/// Which detector a [`Compressor`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DetectorMode {
    /// Each curve's own detector: the held sample peak smoothed in decibels
    /// for [`CurveMode::Decibel`], the rectified average for
    /// [`CurveMode::LinearExcess`]. The default, and the only detector
    /// before 0.4.0. Its output is bit-identical to 0.3.1.
    #[default]
    Standard,
    /// A threshold-gated detector, the same for both curves.
    ///
    /// Each frame, with `a` the frame's level (the largest magnitude across
    /// the channels it reads, after key gain, at most +40 dBFS, as for the
    /// standard detector), `T` the threshold as a linear amplitude and `k`
    /// the pre coefficient ([`CompressorConfig::pre_coefficient`]):
    ///
    /// ```text
    /// p = p + k * (a - p)
    /// c = c_attack if p > T else c_release
    /// e = e + c * (p - e)
    /// ```
    ///
    /// `k` is a per-frame coefficient, not scaled by the sample rate; 1
    /// removes the pre-stage. For an attack or release setting of `n`
    /// frames, the coefficient is `1 - 10^(-2 / n)`, so the setting is the
    /// time for `e` to cover 99 % of a step (not 63.2 % as with the standard
    /// detector). Attack and release settings are used as given down to
    /// their floors of 0.05 and 0.5 ms.
    ///
    /// Which coefficient is used depends on whether `p` is above the
    /// threshold, not on whether `e` is rising or falling: a fall that stays
    /// above the threshold moves at the attack rate, and one that goes below
    /// it moves at the release rate once `p` is below. The threshold in the
    /// gate is the one the curve uses, including its 20 ms ramp after a
    /// change.
    ///
    /// `e` drives the chosen curve. Under [`CurveMode::LinearExcess`] it is
    /// the detector level `d`. Under [`CurveMode::Decibel`] it is the level
    /// read by the knee and ratio, and the gain follows it with no further
    /// smoothing. The hold setting has no effect.
    ///
    /// `p` and `e` start at 0 after [`Compressor::new`] and
    /// [`Compressor::reset`], and values below 1e-30 become 0. Changes of
    /// attack, release and `k` apply from the next frame without changing
    /// `p` or `e`. Switching to this detector while playing starts `p` and
    /// `e` from an estimate of the mean magnitude taken from the standard
    /// detector.
    ThresholdGated,
}

/// Settings for a [`Compressor`].
///
/// Start from [`CompressorConfig::new`] (or [`Default::default`], which is
/// the same) and assign the fields you need. Settings may be added in later
/// versions, so the struct cannot be built with a literal outside this crate.
///
/// Out-of-range values are brought into range. NaN becomes the default.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct CompressorConfig {
    /// Level where compression starts, -60 to 0 dBFS. Default -18.
    pub threshold_db: f32,
    /// Input change per 1 dB of output change, 1 to 20. Default 4, for 4:1.
    /// Not used by [`CurveMode::LinearExcess`].
    pub ratio: f32,
    /// Full width of the knee, 0 (hard) to 24 dB. Default 6. Not used by
    /// [`CurveMode::LinearExcess`].
    pub knee_db: f32,
    /// Attack time, 0.05 to 200 ms. Default 10. Under
    /// [`CurveMode::LinearExcess`] with the standard detector, settings
    /// below 0.1 ms act as 0.1 ms. Under [`DetectorMode::ThresholdGated`]
    /// it is a 99 % time.
    pub attack_ms: f32,
    /// Release time, 0.5 to 2000 ms. Default 100. Under
    /// [`DetectorMode::ThresholdGated`] it is a 99 % time.
    pub release_ms: f32,
    /// How long a peak is held before release starts, 0 to 50 ms. Default 10.
    ///
    /// The hold keeps the gain steady between the peaks of a low tone: 10 ms
    /// covers tones from 50 Hz up, and 25 ms covers tones from 20 Hz up. It
    /// can last up to an eighth longer than set, plus 9 frames. Under
    /// [`CurveMode::LinearExcess`] it delays the release after a fall; see
    /// there. It has no effect with [`DetectorMode::ThresholdGated`].
    pub hold_ms: f32,
    /// Gain applied to the whole output, -24 to 24 dB. Default 0.
    pub output_gain_db: f32,
    /// Share of compressed sound, 0 to 100 %. Default 100.
    pub mix_percent: f32,
    /// Gain applied to the side-chain level before detection, -24 to 24 dB.
    /// Default 0.
    ///
    /// A key at level L with key gain G compresses as a key at L + G with
    /// key gain 0. It has no effect on [`Compressor::process`].
    pub key_gain_db: f32,
    /// The gain curve and detector. Default [`CurveMode::Decibel`].
    pub curve: CurveMode,
    /// Share of the excess over the threshold that is kept, 0 (nothing: a
    /// limiter) to 1 (all: no compression). Default 0.5. Read only by
    /// [`CurveMode::LinearExcess`].
    pub kept_fraction: f32,
    /// The detector. Default [`DetectorMode::Standard`].
    pub detector: DetectorMode,
    /// The per-frame coefficient of the threshold-gated detector's
    /// pre-stage, above 0 and up to 1. Default 0.1. 1 removes the
    /// pre-stage. It is not scaled by the sample rate. Values below 1e-6,
    /// including 0 and negative values, become 1e-6. Read only by
    /// [`DetectorMode::ThresholdGated`].
    pub pre_coefficient: f32,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CompressorConfig {
    /// The default settings.
    pub const fn new() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            hold_ms: 10.0,
            output_gain_db: 0.0,
            mix_percent: 100.0,
            key_gain_db: 0.0,
            curve: CurveMode::Decibel,
            kept_fraction: 0.5,
            detector: DetectorMode::Standard,
            pre_coefficient: 0.1,
        }
    }

    fn into_range(self) -> Self {
        let d = Self::new();
        Self {
            threshold_db: in_range(self.threshold_db, THRESHOLD_DB, d.threshold_db),
            ratio: in_range(self.ratio, RATIO, d.ratio),
            knee_db: in_range(self.knee_db, KNEE_DB, d.knee_db),
            attack_ms: in_range(self.attack_ms, ATTACK_MS, d.attack_ms),
            release_ms: in_range(self.release_ms, RELEASE_MS, d.release_ms),
            hold_ms: in_range(self.hold_ms, HOLD_MS, d.hold_ms),
            output_gain_db: in_range(self.output_gain_db, OUTPUT_GAIN_DB, d.output_gain_db),
            mix_percent: in_range(self.mix_percent, MIX_PERCENT, d.mix_percent),
            key_gain_db: in_range(self.key_gain_db, KEY_GAIN_DB, d.key_gain_db),
            curve: self.curve,
            kept_fraction: in_range(self.kept_fraction, KEPT_FRACTION, d.kept_fraction),
            detector: self.detector,
            pre_coefficient: in_range(self.pre_coefficient, PRE_COEFFICIENT, d.pre_coefficient),
        }
    }
}

/// Why a [`Compressor`] could not be created or could not process a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressorError {
    /// The sample rate is not 8,000 to 192,000 Hz.
    SampleRate,
    /// The channel count given to [`Compressor::new`] is not 1 to 8.
    ChannelCount,
    /// The main buffer has the wrong number of channels, the side-chain does
    /// not have 1 to 8 channels, or the slices differ in length.
    BufferShape,
}

impl fmt::Display for CompressorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SampleRate => "sample rate must be 8000 to 192000 Hz",
            Self::ChannelCount => "channel count must be 1 to 8",
            Self::BufferShape => "buffer has the wrong channel count or uneven lengths",
        })
    }
}

impl std::error::Error for CompressorError {}

/// A compressor that applies one shared gain to 1 to 8 channels.
///
/// Processing, setters and [`reset`](Self::reset) do not allocate. Changes to
/// threshold, ratio, knee, key gain, output gain and mix ramp over 20 ms.
/// Changes to attack, release, hold and the pre coefficient apply at once
/// without moving the current gain. A change of curve, of detector, or of
/// the kept fraction under [`CurveMode::LinearExcess`], moves the gain
/// reduction from its current value to the new one at the attack rate as it
/// grows and the release rate as it shrinks. Before the first frame after
/// `new` or `reset`, every change applies at once.
#[derive(Clone, Debug)]
pub struct Compressor {
    config: CompressorConfig,
    sample_rate: u32,
    channels: usize,

    threshold: Ramp,
    /// Reduction per dB of overshoot: `1 - 1 / ratio`.
    slope: Ramp,
    knee: Ramp,
    output_db: Ramp,
    mix: Ramp,
    /// Gain on the side-chain level in dB.
    key_gain: Ramp,
    /// Frames until every ramp has landed.
    ramp_left: u32,
    /// Whether any frame was processed since `new` or `reset`.
    started: bool,

    /// The ramped settings at the current frame, ready for use.
    curve: Curve,
    hold: PeakHold,
    smoother: Smoother,
    /// Smoothed overshoot in dB.
    smoothed: f64,

    /// The linear-excess curve at the current frame.
    linear: LinearCurve,
    /// The detector of the linear-excess curve.
    detector: RectifiedAverage,
    /// The move of the gain reduction after a change of curve.
    handover: Handover,

    /// The threshold-gated detector.
    gated: GatedDetector,
}

impl Compressor {
    /// Creates a compressor for 8,000 to 192,000 Hz and 1 to 8 channels.
    ///
    /// # Errors
    ///
    /// Returns [`CompressorError::SampleRate`] or
    /// [`CompressorError::ChannelCount`] if that value is not supported.
    pub fn new(
        sample_rate: u32,
        channels: usize,
        config: CompressorConfig,
    ) -> Result<Self, CompressorError> {
        if !(8_000..=192_000).contains(&sample_rate) {
            return Err(CompressorError::SampleRate);
        }
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(CompressorError::ChannelCount);
        }
        let mut compressor = Self {
            config: config.into_range(),
            sample_rate,
            channels,
            threshold: Ramp::default(),
            slope: Ramp::default(),
            knee: Ramp::default(),
            output_db: Ramp::default(),
            mix: Ramp::default(),
            key_gain: Ramp::default(),
            ramp_left: 0,
            started: false,
            curve: Curve::default(),
            hold: PeakHold::default(),
            smoother: Smoother::default(),
            smoothed: 0.0,
            linear: LinearCurve::default(),
            detector: RectifiedAverage::default(),
            handover: Handover::default(),
            gated: GatedDetector::default(),
        };
        compressor.update_times();
        compressor.reset();
        Ok(compressor)
    }

    /// Compresses the channels in place. Zero frames is valid.
    ///
    /// Each frame, the detector reads the largest sample magnitude across
    /// the main channels, with NaN, infinite and magnitudes below 1e-30
    /// counted as 0. Key gain is not applied.
    ///
    /// # Errors
    ///
    /// Returns [`CompressorError::BufferShape`] if the channel count differs
    /// from the one given to [`new`](Self::new) or the slices differ in
    /// length. Audio and state are then unchanged.
    pub fn process(&mut self, channels: &mut [&mut [f32]]) -> Result<(), CompressorError> {
        self.run(channels, None)
    }

    /// Compresses the channels in place, with the gain controlled only by
    /// `sidechain`, the key. Zero frames is valid.
    ///
    /// The key has 1 to 8 channels, whatever the main channel count: it may
    /// have more channels than the main signal, fewer, or the same number.
    /// Each frame, the key is reduced to one detector level as follows:
    ///
    /// 1. Each key sample is taken as its magnitude. NaN, infinite samples
    ///    and magnitudes below 1e-30 count as 0.
    /// 2. The level of the frame is the largest of these magnitudes across
    ///    all key channels. The order and sign of the key channels do not
    ///    matter, a silent key channel has no effect, and nothing is summed
    ///    or averaged. The main signal is not read.
    /// 3. That level is multiplied by the key gain (see
    ///    [`set_key_gain_db`](Self::set_key_gain_db)).
    ///
    /// The level then goes through the detector, the gain curve and the
    /// smoothing exactly as in [`process`](Self::process), which reads above
    /// +40 dBFS as +40 dBFS, and the one resulting gain is applied to every
    /// main channel. The detector state is shared with `process`, so keyed
    /// and unkeyed blocks may alternate without a jump in gain.
    ///
    /// # Errors
    ///
    /// Returns [`CompressorError::BufferShape`] if either channel count is
    /// wrong or any slices differ in length. Audio and state are then
    /// unchanged.
    pub fn process_with_sidechain(
        &mut self,
        channels: &mut [&mut [f32]],
        sidechain: &[&[f32]],
    ) -> Result<(), CompressorError> {
        self.run(channels, Some(sidechain))
    }

    /// Clears the audio state and finishes any ramps. Settings are kept.
    pub fn reset(&mut self) {
        self.hold.clear();
        self.smoothed = 0.0;
        self.detector.clear();
        self.gated.clear();
        self.handover = Handover::default();
        self.started = false;
        self.update_targets();
    }

    /// Sets the threshold, -60 to 0 dBFS. NaN is ignored.
    pub fn set_threshold_db(&mut self, db: f32) {
        self.config.threshold_db = in_range(db, THRESHOLD_DB, self.config.threshold_db);
        self.update_targets();
    }

    /// Sets the ratio, 1 to 20. For example, 4 means 4:1. NaN is ignored.
    /// Not used by [`CurveMode::LinearExcess`].
    pub fn set_ratio(&mut self, ratio: f32) {
        self.config.ratio = in_range(ratio, RATIO, self.config.ratio);
        self.update_targets();
    }

    /// Sets the full knee width, 0 to 24 dB. NaN is ignored. Not used by
    /// [`CurveMode::LinearExcess`].
    pub fn set_knee_db(&mut self, db: f32) {
        self.config.knee_db = in_range(db, KNEE_DB, self.config.knee_db);
        self.update_targets();
    }

    /// Sets the attack time, 0.05 to 200 ms. NaN is ignored. Under
    /// [`CurveMode::LinearExcess`] with the standard detector, settings
    /// below 0.1 ms act as 0.1 ms. Under [`DetectorMode::ThresholdGated`]
    /// it is a 99 % time.
    pub fn set_attack_ms(&mut self, ms: f32) {
        self.config.attack_ms = in_range(ms, ATTACK_MS, self.config.attack_ms);
        self.update_times();
    }

    /// Sets the release time, 0.5 to 2000 ms. NaN is ignored. Under
    /// [`DetectorMode::ThresholdGated`] it is a 99 % time.
    pub fn set_release_ms(&mut self, ms: f32) {
        self.config.release_ms = in_range(ms, RELEASE_MS, self.config.release_ms);
        self.update_times();
    }

    /// Sets the hold time, 0 to 50 ms. NaN is ignored. It has no effect
    /// with [`DetectorMode::ThresholdGated`].
    pub fn set_hold_ms(&mut self, ms: f32) {
        self.config.hold_ms = in_range(ms, HOLD_MS, self.config.hold_ms);
        self.update_times();
    }

    /// Sets the gain of the whole output, -24 to 24 dB. NaN is ignored.
    pub fn set_output_gain_db(&mut self, db: f32) {
        self.config.output_gain_db = in_range(db, OUTPUT_GAIN_DB, self.config.output_gain_db);
        self.update_targets();
    }

    /// Sets the share of compressed sound, 0 to 100 %. NaN is ignored.
    pub fn set_mix_percent(&mut self, percent: f32) {
        self.config.mix_percent = in_range(percent, MIX_PERCENT, self.config.mix_percent);
        self.update_targets();
    }

    /// Sets the gain on the side-chain level before detection, -24 to 24 dB.
    /// NaN is ignored.
    ///
    /// A key at level L with key gain G compresses as a key at L + G with
    /// key gain 0. It has no effect on [`process`](Self::process).
    pub fn set_key_gain_db(&mut self, db: f32) {
        self.config.key_gain_db = in_range(db, KEY_GAIN_DB, self.config.key_gain_db);
        self.update_targets();
    }

    /// Chooses the gain curve and detector.
    ///
    /// While audio is playing, the gain reduction moves from its current
    /// value to the new curve's at the attack rate as it grows and the
    /// release rate as it shrinks, so the switch does not click. With the
    /// standard detector, the new curve's detector starts from an estimate
    /// taken from the old one. With [`DetectorMode::ThresholdGated`], the
    /// detector keeps its state and only the curve changes.
    pub fn set_curve(&mut self, curve: CurveMode) {
        if curve == self.config.curve {
            return;
        }
        let applied = self.reduction_db();
        self.config.curve = curve;
        if self.started {
            if self.config.detector == DetectorMode::Standard {
                match curve {
                    CurveMode::Decibel => self.seed_smoothed(),
                    CurveMode::LinearExcess => self.seed_detector(),
                }
            }
            self.start_handover(applied);
        }
    }

    /// Sets the share of the excess over the threshold that is kept, 0 to
    /// 1. NaN is ignored. Read only by [`CurveMode::LinearExcess`].
    ///
    /// Under that curve, while audio is playing, the gain reduction moves to
    /// the new value at the attack rate as it grows and the release rate as
    /// it shrinks.
    pub fn set_kept_fraction(&mut self, fraction: f32) {
        let fraction = in_range(fraction, KEPT_FRACTION, self.config.kept_fraction);
        if fraction == self.config.kept_fraction {
            return;
        }
        let applied = self.reduction_db();
        self.config.kept_fraction = fraction;
        self.update_curve();
        if self.started && self.config.curve == CurveMode::LinearExcess {
            self.start_handover(applied);
        }
    }

    /// Chooses the detector.
    ///
    /// While audio is playing, the new detector starts from an estimate
    /// taken from the old one, and the gain reduction moves from its current
    /// value to the new detector's at the attack rate as it grows and the
    /// release rate as it shrinks, so the switch does not click.
    pub fn set_detector(&mut self, detector: DetectorMode) {
        if detector == self.config.detector {
            return;
        }
        let applied = self.reduction_db();
        self.config.detector = detector;
        if self.started {
            match detector {
                DetectorMode::ThresholdGated => {
                    let level = match self.config.curve {
                        CurveMode::Decibel => self.mean_from_smoothed(),
                        CurveMode::LinearExcess => self.detector.level,
                    };
                    self.gated.seed(level);
                }
                DetectorMode::Standard => {
                    let level = self.gated.level;
                    match self.config.curve {
                        CurveMode::Decibel => self.seed_smoothed_from(level),
                        CurveMode::LinearExcess => self.detector.seed(level),
                    }
                }
            }
            self.start_handover(applied);
        }
    }

    /// Sets the per-frame pre-stage coefficient of the threshold-gated
    /// detector, above 0 and up to 1. Values below 1e-6 become 1e-6. NaN is
    /// ignored. Read only by [`DetectorMode::ThresholdGated`]. It applies
    /// from the next frame without changing the detector state.
    pub fn set_pre_coefficient(&mut self, coefficient: f32) {
        self.config.pre_coefficient =
            in_range(coefficient, PRE_COEFFICIENT, self.config.pre_coefficient);
        self.update_gated_times();
    }

    /// The threshold setting in dBFS.
    pub fn threshold_db(&self) -> f32 {
        self.config.threshold_db
    }

    /// The ratio setting.
    pub fn ratio(&self) -> f32 {
        self.config.ratio
    }

    /// The knee width setting in dB.
    pub fn knee_db(&self) -> f32 {
        self.config.knee_db
    }

    /// The attack setting in milliseconds.
    pub fn attack_ms(&self) -> f32 {
        self.config.attack_ms
    }

    /// The release setting in milliseconds.
    pub fn release_ms(&self) -> f32 {
        self.config.release_ms
    }

    /// The hold setting in milliseconds.
    pub fn hold_ms(&self) -> f32 {
        self.config.hold_ms
    }

    /// The output gain setting in dB.
    pub fn output_gain_db(&self) -> f32 {
        self.config.output_gain_db
    }

    /// The mix setting in percent.
    pub fn mix_percent(&self) -> f32 {
        self.config.mix_percent
    }

    /// The key gain setting in dB.
    pub fn key_gain_db(&self) -> f32 {
        self.config.key_gain_db
    }

    /// The curve setting.
    pub fn curve(&self) -> CurveMode {
        self.config.curve
    }

    /// The kept fraction setting.
    pub fn kept_fraction(&self) -> f32 {
        self.config.kept_fraction
    }

    /// The detector setting.
    pub fn detector(&self) -> DetectorMode {
        self.config.detector
    }

    /// The pre-stage coefficient setting.
    pub fn pre_coefficient(&self) -> f32 {
        self.config.pre_coefficient
    }

    /// Gain reduction at the last processed frame, in dB, before mix and
    /// output gain. It is 0 or positive.
    pub fn gain_reduction_db(&self) -> f32 {
        self.reduction_db() as f32
    }

    /// The added delay in frames, which is always 0.
    pub fn latency_frames(&self) -> usize {
        0
    }

    /// The number of channels chosen at creation.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The sample rate chosen at creation, in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn run(
        &mut self,
        channels: &mut [&mut [f32]],
        sidechain: Option<&[&[f32]]>,
    ) -> Result<(), CompressorError> {
        let frames = channels.first().map_or(0, |c| c.len());
        let bad_main =
            channels.len() != self.channels || channels.iter().any(|c| c.len() != frames);
        let bad_sidechain = sidechain.is_some_and(|key| {
            !(1..=MAX_CHANNELS).contains(&key.len()) || key.iter().any(|c| c.len() != frames)
        });
        if bad_main || bad_sidechain {
            return Err(CompressorError::BufferShape);
        }

        // Every slice has `frames` samples, so the ranges below always fit.
        let mut start = 0;
        while start < frames {
            let end = frames.min(start + CHUNK);
            // Holds the peak of each frame, then its gain.
            let mut work = [0.0f32; CHUNK];
            match sidechain {
                Some(key) => {
                    for channel in key {
                        raise_peaks(&mut work, &channel[start..end]);
                    }
                    self.apply_key_gain(&mut work[..end - start]);
                }
                None => {
                    for channel in channels.iter() {
                        raise_peaks(&mut work, &channel[start..end]);
                    }
                }
            }
            if self.config.detector == DetectorMode::ThresholdGated {
                self.gated_to_gains(&mut work[..end - start]);
            } else {
                match self.config.curve {
                    CurveMode::Decibel if !self.handover.active => {
                        self.peaks_to_gains(&mut work[..end - start]);
                    }
                    CurveMode::Decibel => {
                        self.peaks_to_gains_handing_over(&mut work[..end - start]);
                    }
                    CurveMode::LinearExcess => self.levels_to_gains(&mut work[..end - start]),
                }
            }
            for channel in channels.iter_mut() {
                apply_gains(&mut channel[start..end], &work);
            }
            self.started = true;
            start = end;
        }
        Ok(())
    }

    /// Multiplies the key's peak of each frame by the key gain.
    ///
    /// At a steady 0 dB the peaks are left untouched. While the key gain
    /// ramps, a copy of its ramp is stepped here frame by frame; the ramp
    /// itself moves on by the same frames, with the others, in
    /// [`peaks_to_gains`](Self::peaks_to_gains) (or the other per-frame
    /// paths), which then takes its frame-by-frame branch because
    /// `ramp_left` is not 0. Peaks may become infinite here; the level is
    /// limited to +40 dBFS afterwards.
    fn apply_key_gain(&self, peaks: &mut [f32]) {
        if self.key_gain.left == 0 {
            let scale = db_to_scale(self.key_gain.current);
            if scale != 1.0 {
                for peak in peaks.iter_mut() {
                    *peak *= scale;
                }
            }
        } else {
            let mut ramp = self.key_gain;
            for peak in peaks.iter_mut() {
                ramp.advance();
                *peak *= db_to_scale(ramp.current);
            }
        }
    }

    /// Replaces the peak of each frame with its gain.
    ///
    /// Both branches do the same arithmetic on each frame, so the output does
    /// not depend on where a chunk starts.
    fn peaks_to_gains(&mut self, work: &mut [f32]) {
        self.hold.run(work);
        if self.ramp_left > 0 {
            for value in work.iter_mut() {
                self.advance_ramps();
                let over = self.curve.overshoot_db(*value);
                self.smoothed = self.smoother.next(self.smoothed, over);
                *value = self.curve.gain(self.smoothed as f32);
            }
        } else {
            // Only the middle loop has to run one frame at a time. The
            // compiler can vectorise the other two.
            let curve = self.curve;
            for value in work.iter_mut() {
                *value = curve.overshoot_db(*value);
            }
            let smoother = self.smoother;
            let mut smoothed = self.smoothed;
            for value in work.iter_mut() {
                smoothed = smoother.next(smoothed, *value);
                *value = smoothed as f32;
            }
            self.smoothed = smoothed;
            for value in work.iter_mut() {
                *value = curve.gain(*value);
            }
        }
    }

    /// [`peaks_to_gains`](Self::peaks_to_gains) while the gain reduction is
    /// still moving over from another curve. Once it has arrived, the frame
    /// is done exactly as there.
    fn peaks_to_gains_handing_over(&mut self, work: &mut [f32]) {
        self.hold.run(work);
        for value in work.iter_mut() {
            if self.ramp_left > 0 {
                self.advance_ramps();
            }
            let over = self.curve.overshoot_db(*value);
            self.smoothed = self.smoother.next(self.smoothed, over);
            *value = if self.handover.active {
                let reduction = self.hand_over(self.slope.current * self.smoothed);
                self.curve.mixed(db_to_scale(-reduction))
            } else {
                self.curve.gain(self.smoothed as f32)
            };
        }
    }

    /// Replaces the level of each frame with its gain on the linear-excess
    /// curve.
    ///
    /// Both branches do the same arithmetic on each frame, so the output does
    /// not depend on where a chunk starts.
    fn levels_to_gains(&mut self, work: &mut [f32]) {
        if self.ramp_left > 0 || self.handover.active {
            for value in work.iter_mut() {
                if self.ramp_left > 0 {
                    self.advance_ramps();
                }
                let level = self.detector.next(*value) as f32;
                *value = if self.handover.active {
                    let reduction = self.hand_over(self.linear.reduction_db(level));
                    self.linear.mixed(db_to_scale(-reduction))
                } else {
                    self.linear.gain(level)
                };
            }
        } else {
            // Only the detector has to run one frame at a time. The compiler
            // can vectorise the gains.
            let mut detector = self.detector;
            for value in work.iter_mut() {
                *value = detector.next(*value) as f32;
            }
            self.detector = detector;
            let curve = self.linear;
            for value in work.iter_mut() {
                *value = curve.gain(*value);
            }
        }
    }

    /// Replaces the level of each frame with its gain, read through the
    /// threshold-gated detector, on the current curve. One frame at a time,
    /// so the output does not depend on where a chunk starts.
    fn gated_to_gains(&mut self, work: &mut [f32]) {
        let decibel = self.config.curve == CurveMode::Decibel;
        for value in work.iter_mut() {
            if self.ramp_left > 0 {
                self.advance_ramps();
            }
            let level = self.gated.next(*value, self.linear.threshold) as f32;
            *value = if self.handover.active {
                let reduction = self.hand_over(self.gated_reduction_db(level));
                self.curve.mixed(db_to_scale(-reduction))
            } else if decibel {
                self.curve.gain(self.curve.overshoot_db(level))
            } else {
                self.linear.gain(level)
            };
        }
    }

    /// The current curve's gain reduction in dB for a level of the
    /// threshold-gated detector.
    fn gated_reduction_db(&self, level: f32) -> f64 {
        match self.config.curve {
            CurveMode::Decibel => self.slope.current * f64::from(self.curve.overshoot_db(level)),
            CurveMode::LinearExcess => self.linear.reduction_db(level),
        }
    }

    /// One frame of the move to the current curve's gain reduction,
    /// `target` in dB. Returns the reduction to apply.
    ///
    /// The applied reduction follows the target through the attack and
    /// release smoothing. The move ends when the two meet: when they are
    /// within `SNAP_DB`, or when the target crosses the applied value, which
    /// then moves by no more than the target moved in that frame.
    fn hand_over(&mut self, target: f64) -> f64 {
        let handover = &mut self.handover;
        let before = target - handover.applied;
        if before * handover.gap < 0.0 || (before < SNAP_DB && before > -SNAP_DB) {
            handover.active = false;
            return target;
        }
        handover.applied = self.smoother.next(handover.applied, target as f32);
        handover.gap = target - handover.applied;
        handover.applied
    }

    fn start_handover(&mut self, applied: f64) {
        self.handover = Handover {
            active: true,
            applied,
            gap: 0.0,
        };
    }

    /// The gain reduction now applied, in dB.
    fn reduction_db(&self) -> f64 {
        if self.handover.active {
            return self.handover.applied;
        }
        if self.config.detector == DetectorMode::ThresholdGated {
            return self.gated_reduction_db(self.gated.level as f32);
        }
        match self.config.curve {
            CurveMode::Decibel => self.slope.current * self.smoothed,
            CurveMode::LinearExcess => self.linear.reduction_db(self.detector.level as f32),
        }
    }

    /// The mean magnitude implied by the smoothed overshoot, taken as a
    /// sine's peak.
    fn mean_from_smoothed(&self) -> f64 {
        if self.smoothed > 0.0 {
            let peak = smaller(
                db_to_scale(self.threshold.current + self.smoothed),
                MAX_PEAK,
            );
            f64::from(peak) * FRAC_2_PI
        } else {
            0.0
        }
    }

    /// Starts the rectified average from the peak level implied by the
    /// smoothed overshoot, taken as a sine's peak.
    fn seed_detector(&mut self) {
        let level = self.mean_from_smoothed();
        self.detector.seed(level);
    }

    /// Starts the smoothed overshoot from the rectified average, taken as a
    /// sine's mean magnitude. The peak hold, unused by the other curve, is
    /// cleared.
    fn seed_smoothed(&mut self) {
        self.seed_smoothed_from(self.detector.level);
    }

    /// Starts the smoothed overshoot from `level`, taken as a sine's mean
    /// magnitude, and clears the peak hold.
    fn seed_smoothed_from(&mut self, level: f64) {
        let peak = smaller((level * FRAC_PI_2) as f32, MAX_PEAK);
        self.smoothed = f64::from(self.curve.overshoot_db(peak));
        self.hold.clear();
    }

    /// Moves the ramps on by one frame. Finished ramps stay where they are.
    fn advance_ramps(&mut self) {
        self.ramp_left = self.ramp_left.saturating_sub(1);
        self.threshold.advance();
        self.slope.advance();
        self.knee.advance();
        self.output_db.advance();
        self.mix.advance();
        self.key_gain.advance();
        self.update_curve();
    }

    fn update_curve(&mut self) {
        let knee = self.knee.current as f32;
        let mix = self.mix.current as f32;
        let output = exp2((self.output_db.current * LOG2_PER_DB) as f32);
        self.curve = Curve {
            threshold: self.threshold.current as f32,
            knee,
            half_knee: knee * 0.5,
            knee_scale: if knee > 0.0 { 0.5 / knee } else { 0.0 },
            octaves_per_db: (-self.slope.current * LOG2_PER_DB) as f32,
            dry: 1.0 - mix,
            mix,
            output,
        };
        self.linear = LinearCurve {
            threshold: db_to_scale(self.threshold.current),
            cut: 1.0 - self.config.kept_fraction,
            dry: 1.0 - mix,
            mix,
            output,
        };
    }

    /// Sends the ramped settings towards `config`, or straight there if no
    /// audio has been processed yet.
    fn update_targets(&mut self) {
        let frames = if self.started {
            self.sample_rate / 50
        } else {
            0
        };
        let c = self.config;
        self.threshold.retarget(f64::from(c.threshold_db), frames);
        self.slope.retarget(1.0 - 1.0 / f64::from(c.ratio), frames);
        self.knee.retarget(f64::from(c.knee_db), frames);
        self.output_db.retarget(f64::from(c.output_gain_db), frames);
        self.mix.retarget(f64::from(c.mix_percent) / 100.0, frames);
        self.key_gain.retarget(f64::from(c.key_gain_db), frames);
        self.ramp_left = self
            .threshold
            .left
            .max(self.slope.left)
            .max(self.knee.left)
            .max(self.output_db.left)
            .max(self.mix.left)
            .max(self.key_gain.left);
        self.update_curve();
    }

    fn update_times(&mut self) {
        let frames_per_ms = f64::from(self.sample_rate) / 1000.0;
        let attack_ms = self.config.attack_ms;
        self.smoother = Smoother {
            attack: OnePole::new(f64::from(attack_ms) * frames_per_ms),
            release: OnePole::new(f64::from(self.config.release_ms) * frames_per_ms),
        };
        let hold = f64::from(self.config.hold_ms) * frames_per_ms;
        self.hold.set_frames(hold);
        // At 0.1 ms and more this is the same arithmetic as the smoother's
        // attack, so the coefficient is identical.
        let detector_attack =
            OnePole::new(f64::from(attack_ms.max(DETECTOR_ATTACK_FLOOR_MS)) * frames_per_ms);
        self.detector.set_times(
            detector_attack,
            self.smoother.release,
            OnePole::new(f64::from(attack_ms.max(WATCH_MS)) * frames_per_ms),
            OnePole::new(FOLLOW_MS * frames_per_ms),
            whole_frames_up(hold),
            self.config.release_ms < WATCH_MS,
        );
        self.update_gated_times();
    }

    /// Sets the coefficients of the threshold-gated detector. Its state is
    /// kept.
    fn update_gated_times(&mut self) {
        let frames_per_ms = f64::from(self.sample_rate) / 1000.0;
        let k = f64::from(self.config.pre_coefficient);
        self.gated.set_times(
            OnePole {
                keep: 1.0 - k,
                take: k,
            },
            OnePole::reaching_99(f64::from(self.config.attack_ms) * frames_per_ms),
            OnePole::reaching_99(f64::from(self.config.release_ms) * frames_per_ms),
        );
    }
}

/// The gain curve, mix and output gain, without branches.
#[derive(Clone, Copy, Debug, Default)]
struct Curve {
    threshold: f32,
    knee: f32,
    half_knee: f32,
    /// `1 / (2 * knee)`, or 0 for a hard knee.
    knee_scale: f32,
    /// Gain change in octaves per dB of overshoot. 0 or negative.
    octaves_per_db: f32,
    /// `1 - mix`.
    dry: f32,
    mix: f32,
    output: f32,
}

impl Curve {
    /// How far `peak` is above the threshold in dB, after the knee.
    #[inline(always)]
    fn overshoot_db(&self, peak: f32) -> f32 {
        let above = level_db(peak) - self.threshold;
        let into_knee = smaller(larger(above + self.half_knee, 0.0), self.knee);
        let past_knee = larger(above - self.half_knee, 0.0);
        into_knee * into_knee * self.knee_scale + past_knee
    }

    /// The whole gain for a smoothed overshoot in dB.
    ///
    /// `dry + mix` always rounds to exactly 1, so an overshoot of 0 gives
    /// exactly `output` at any mix.
    #[inline(always)]
    fn gain(&self, over: f32) -> f32 {
        let compressed = exp2(over * self.octaves_per_db);
        self.output * (self.dry + self.mix * compressed)
    }

    /// The whole gain for a compressed gain given as a factor.
    #[inline(always)]
    fn mixed(&self, compressed: f32) -> f32 {
        self.output * (self.dry + self.mix * compressed)
    }
}

/// The linear-excess curve, mix and output gain, without branches.
#[derive(Clone, Copy, Debug, Default)]
struct LinearCurve {
    /// The threshold as a linear amplitude.
    threshold: f32,
    /// `1 - kept fraction`: the share of the excess that is removed.
    cut: f32,
    /// `1 - mix`.
    dry: f32,
    mix: f32,
    output: f32,
}

impl LinearCurve {
    /// The gain before mix and output gain for a detector level.
    ///
    /// Written as `1 - cut * (d - T) / d`, which equals
    /// `(T + k * (d - T)) / d`. It is exactly 1 at or below the threshold
    /// and with a kept fraction of 1. The level is at least `MIN_PEAK` in
    /// the division, so a silent detector gives 0 over a positive number.
    #[inline(always)]
    fn compressed(&self, level: f32) -> f32 {
        let excess = larger(level - self.threshold, 0.0);
        1.0 - self.cut * (excess / larger(level, MIN_PEAK))
    }

    /// The whole gain for a detector level. Exactly `output` at or below
    /// the threshold.
    #[inline(always)]
    fn gain(&self, level: f32) -> f32 {
        self.mixed(self.compressed(level))
    }

    #[inline(always)]
    fn mixed(&self, compressed: f32) -> f32 {
        self.output * (self.dry + self.mix * compressed)
    }

    /// The gain reduction in dB for a detector level, 0 or positive.
    #[inline(always)]
    fn reduction_db(&self, level: f32) -> f64 {
        f64::from(0.0 - level_db(self.compressed(level)))
    }
}

/// Which way the rectified average is moving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Motion {
    /// No rise or fall beyond the band: release time (but see
    /// `RectifiedAverage::watch`).
    #[default]
    Steady,
    /// A rise beyond the band: attack time.
    Rising,
    /// A fall beyond the band: hold, then release time.
    Falling,
}

/// The detector of the linear-excess curve.
///
/// Within each motion the level is a plain one-pole average of the frame
/// level, whose fixed point for a steady periodic input is the input's mean.
/// The coefficient changes only when the motion changes, and the motion is
/// decided from 10 ms averages with a band wider than their ripple, so it
/// does not follow the waveform. Hence the level settles at the mean
/// magnitude whatever the attack and release.
///
/// Under a short release (below `WATCH_MS`), a release-time average chases
/// the waveform, so the trend could not build up to the band and a rise
/// would be followed at the release time. There, while the trend shows a
/// possible rise (beyond the settled band) and the level is not already well
/// above the mean, the level moves at the `watch` coefficient instead: the
/// slower of the attack and `WATCH_MS`. The trend then builds as it does
/// under a release of `WATCH_MS`, and the rise is recognised and followed at
/// the attack time. A steady tone's trend stays inside the settled band (for
/// tones from a few hundred hertz up), so its level is still a plain
/// release-time average. Also under a short release, the stored trend is
/// kept from going below the band after a fall, so that a rise soon after a
/// fall is recognised as quickly as one from a steady level.
#[derive(Clone, Copy, Debug, Default)]
struct RectifiedAverage {
    /// The level the curve reads.
    level: f64,
    /// The frame level averaged over `FOLLOW_MS`.
    mean: f64,
    /// The frame level less `level`, averaged over `FOLLOW_MS`.
    trend: f64,
    motion: Motion,
    /// Frames in a row, up to this one, with a negative trend.
    falling_for: u32,
    /// Frames left before a recognised fall may release.
    hold_left: u32,

    attack: OnePole,
    release: OnePole,
    /// Used instead of `release` under a short release while a rise may be
    /// starting.
    watch: OnePole,
    follow: OnePole,
    hold_frames: u32,
    /// Whether the release setting is below `WATCH_MS`.
    short_release: bool,
}

impl RectifiedAverage {
    fn clear(&mut self) {
        *self = Self {
            attack: self.attack,
            release: self.release,
            watch: self.watch,
            follow: self.follow,
            hold_frames: self.hold_frames,
            short_release: self.short_release,
            ..Self::default()
        };
    }

    fn seed(&mut self, level: f64) {
        self.level = level;
        self.mean = level;
        self.trend = 0.0;
        self.motion = Motion::Steady;
        self.falling_for = 0;
        self.hold_left = 0;
    }

    fn set_times(
        &mut self,
        attack: OnePole,
        release: OnePole,
        watch: OnePole,
        follow: OnePole,
        hold_frames: u32,
        short_release: bool,
    ) {
        self.attack = attack;
        self.release = release;
        self.watch = watch;
        self.follow = follow;
        self.hold_frames = hold_frames;
        self.short_release = short_release;
        self.hold_left = self.hold_left.min(hold_frames);
    }

    /// Takes the frame level and returns the detector level.
    #[inline(always)]
    fn next(&mut self, level: f32) -> f64 {
        let input = f64::from(smaller(level, MAX_PEAK));
        let current = self.level;
        let follow = self.follow;

        let trend = self.trend * follow.keep + (input - current) * follow.take;
        let trend = if trend < TINY && trend > -TINY {
            0.0
        } else {
            trend
        };
        let mean = self.mean * follow.keep + input * follow.take;
        let mean = if mean < TINY { 0.0 } else { mean };
        self.mean = mean;
        self.falling_for = if trend < 0.0 {
            self.falling_for.saturating_add(1)
        } else {
            0
        };

        let band = MOTION_BAND * current;
        let settled = SETTLED_BAND * current;
        // With a release of `WATCH_MS` or more, the stored trend is exactly
        // the computed one, as before 0.3.1.
        self.trend = if self.short_release && trend < -band {
            -band
        } else {
            trend
        };
        let motion = match self.motion {
            Motion::Steady if trend > band => Motion::Rising,
            Motion::Steady if trend < -band => Motion::Falling,
            Motion::Rising if trend < -band => Motion::Falling,
            Motion::Rising if trend <= settled && current + settled >= mean => Motion::Steady,
            Motion::Falling if trend > band => Motion::Rising,
            Motion::Falling if trend >= -settled && current - settled <= mean => Motion::Steady,
            same => same,
        };
        if motion != Motion::Falling {
            self.hold_left = 0;
        } else if self.motion != Motion::Falling {
            // The fall began `falling_for - 1` frames before this one; the
            // hold is timed from there.
            let since = self.falling_for.saturating_sub(1);
            self.hold_left = self.hold_frames.saturating_sub(since);
        }
        self.motion = motion;

        let next = if motion == Motion::Rising {
            current * self.attack.keep + input * self.attack.take
        } else if self.hold_left > 0 {
            self.hold_left -= 1;
            current
        } else if self.short_release && trend > settled && current < mean + band {
            current * self.watch.keep + input * self.watch.take
        } else {
            current * self.release.keep + input * self.release.take
        };
        let next = if input == 0.0 && next < SNAP_DB {
            0.0
        } else {
            next
        };
        self.level = next;
        next
    }
}

/// The threshold-gated detector: a one-pole pre-stage, then a one-pole
/// follower at the attack coefficient while the pre-stage is above the
/// threshold and the release coefficient otherwise.
#[derive(Clone, Copy, Debug, Default)]
struct GatedDetector {
    /// The pre-stage level, `p`.
    pre: f64,
    /// The level the curve reads, `e`.
    level: f64,
    /// The pre-stage coefficient, per frame.
    pre_pole: OnePole,
    attack: OnePole,
    release: OnePole,
}

impl GatedDetector {
    fn clear(&mut self) {
        self.pre = 0.0;
        self.level = 0.0;
    }

    fn seed(&mut self, level: f64) {
        self.pre = level;
        self.level = level;
    }

    fn set_times(&mut self, pre_pole: OnePole, attack: OnePole, release: OnePole) {
        self.pre_pole = pre_pole;
        self.attack = attack;
        self.release = release;
    }

    /// Takes the frame level and the threshold as a linear amplitude, and
    /// returns the detector level. Levels below `TINY` become 0, so they
    /// never become subnormal.
    #[inline(always)]
    fn next(&mut self, level: f32, threshold: f32) -> f64 {
        let input = f64::from(smaller(level, MAX_PEAK));
        let pre = self.pre * self.pre_pole.keep + input * self.pre_pole.take;
        let pre = if pre < TINY { 0.0 } else { pre };
        self.pre = pre;
        let pole = if pre > f64::from(threshold) {
            self.attack
        } else {
            self.release
        };
        let next = self.level * pole.keep + pre * pole.take;
        let next = if next < TINY { 0.0 } else { next };
        self.level = next;
        next
    }
}

/// The gain reduction while it moves over to a new curve.
#[derive(Clone, Copy, Debug, Default)]
struct Handover {
    active: bool,
    /// The reduction applied at the last frame, in dB.
    applied: f64,
    /// The target less the applied reduction at the last frame. 0 at the
    /// start of a move.
    gap: f64,
}

/// Coefficients of a one-pole filter.
#[derive(Clone, Copy, Debug, Default)]
struct OnePole {
    keep: f64,
    take: f64,
}

impl OnePole {
    /// Covers 63.2 % of a step in `frames` frames.
    fn new(frames: f64) -> Self {
        let keep = math::exp10(-LOG10_E / frames);
        Self {
            keep,
            take: 1.0 - keep,
        }
    }

    /// Covers 99 % of a step in `frames` frames.
    fn reaching_99(frames: f64) -> Self {
        let keep = math::exp10(-2.0 / frames);
        Self {
            keep,
            take: 1.0 - keep,
        }
    }
}

/// Attack and release smoothing.
#[derive(Clone, Copy, Debug, Default)]
struct Smoother {
    attack: OnePole,
    release: OnePole,
}

impl Smoother {
    /// Works out both results and then picks one, so that the next frame
    /// waits for only one multiply, one add and the choice.
    #[inline(always)]
    fn next(&self, smoothed: f64, over: f32) -> f64 {
        let over = f64::from(over);
        let rising = smoothed * self.attack.keep + over * self.attack.take;
        let falling = smoothed * self.release.keep + over * self.release.take;
        let next = if over > smoothed { rising } else { falling };
        if over == 0.0 && smoothed < SNAP_DB {
            0.0
        } else {
            next
        }
    }
}

/// A value that moves in a straight line and lands exactly on its target.
#[derive(Clone, Copy, Debug, Default)]
struct Ramp {
    current: f64,
    target: f64,
    step: f64,
    left: u32,
}

impl Ramp {
    fn retarget(&mut self, target: f64, frames: u32) {
        if frames == 0 {
            *self = Self {
                current: target,
                target,
                step: 0.0,
                left: 0,
            };
        } else if target != self.target {
            self.target = target;
            self.step = (target - self.current) / f64::from(frames);
            self.left = frames;
        }
    }

    fn advance(&mut self) {
        if self.left > 0 {
            self.left -= 1;
            self.current = if self.left == 0 {
                self.target
            } else {
                self.current + self.step
            };
        }
    }
}

/// The largest recent peak, from eight full buckets and one being filled.
#[derive(Clone, Debug, Default)]
struct PeakHold {
    buckets: [f32; BUCKETS],
    oldest: usize,
    full_max: f32,
    filling: f32,
    filled: u32,
    /// Frames per bucket. 0 turns the hold off.
    bucket_len: u32,
}

impl PeakHold {
    fn set_frames(&mut self, frames: f64) {
        let exact = frames / BUCKETS as f64;
        let whole = exact as u32;
        // Round up, so that the hold is never shorter than requested.
        self.bucket_len = whole + u32::from(f64::from(whole) < exact);
        if self.bucket_len == 0 {
            self.clear();
        }
    }

    fn clear(&mut self) {
        *self = Self {
            bucket_len: self.bucket_len,
            ..Self::default()
        };
    }

    /// Replaces each peak with the held peak, one bucket at a time.
    fn run(&mut self, peaks: &mut [f32]) {
        if self.bucket_len == 0 {
            return;
        }
        let mut rest = peaks;
        while !rest.is_empty() {
            // A shorter hold setting can leave the bucket already overfull.
            let room = self.bucket_len.saturating_sub(self.filled).max(1) as usize;
            let count = room.min(rest.len());
            let (now, later) = rest.split_at_mut(count);

            let full_max = self.full_max;
            let mut filling = self.filling;
            for peak in now.iter_mut() {
                filling = larger(filling, *peak);
                *peak = larger(filling, full_max);
            }
            self.filling = filling;
            self.filled += count as u32;

            if self.filled >= self.bucket_len {
                self.buckets[self.oldest % BUCKETS] = self.filling;
                self.oldest = (self.oldest + 1) % BUCKETS;
                self.full_max = self.buckets.iter().copied().fold(0.0, larger);
                self.filling = 0.0;
                self.filled = 0;
            }
            rest = later;
        }
    }
}

fn in_range(value: f32, (low, high): (f32, f32), if_nan: f32) -> f32 {
    if value.is_nan() {
        if_nan
    } else {
        value.clamp(low, high)
    }
}

/// `frames` rounded up to a whole number of frames.
fn whole_frames_up(frames: f64) -> u32 {
    let whole = frames as u32;
    whole + u32::from(f64::from(whole) < frames)
}

#[inline(always)]
fn larger(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn smaller(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// The level of `peak` in dBFS, limited to -100 to +40.
#[inline(always)]
fn level_db(peak: f32) -> f32 {
    let bits = smaller(larger(peak, MIN_PEAK), MAX_PEAK).to_bits();
    // Split into 2^octave * m, with m from sqrt(0.5) to sqrt(2).
    let octave = (bits.wrapping_sub(SQRT_HALF_BITS) as i32) >> 23;
    let m = f32::from_bits(bits.wrapping_sub((octave << 23) as u32));
    // ln(m) = 2 * atanh(z)
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let [a, b, c, d] = LOG_SERIES;
    octave as f32 * DB_PER_OCTAVE + z * (a + z2 * (b + z2 * (c + z2 * d)))
}

/// A gain in dB as a factor. Exactly 1 at 0 dB.
#[inline(always)]
fn db_to_scale(db: f64) -> f32 {
    exp2((db * LOG2_PER_DB) as f32)
}

/// `2^x` for `x` from -126 to 127. Exactly 1 at 0.
#[inline(always)]
fn exp2(x: f32) -> f32 {
    let shifted = x + ROUND;
    let part = x - (shifted - ROUND);
    // The shift drops everything except the whole number plus 127, which
    // becomes the exponent of the scale.
    let scale = f32::from_bits(shifted.to_bits().wrapping_add(127) << 23);
    let [a, b, c, d, e, f] = EXP_SERIES;
    let series = 1.0 + part * (a + part * (b + part * (c + part * (d + part * (e + part * f)))));
    series * scale
}

/// Raises each peak to the sample's magnitude. Non-finite and tiny samples
/// count as 0. Integer tests avoid slow subnormal arithmetic.
fn raise_peaks(peaks: &mut [f32; CHUNK], samples: &[f32]) {
    for (peak, sample) in peaks.iter_mut().zip(samples) {
        let bits = sample.to_bits() & MAGNITUDE_BITS;
        let usable = (TINY_BITS..INFINITY_BITS).contains(&bits);
        let magnitude = f32::from_bits(if usable { bits } else { 0 });
        *peak = larger(magnitude, *peak);
    }
}

/// Multiplies samples by gains. A gain of exactly 1 keeps the bits of every
/// finite sample. Non-finite samples become 0.
fn apply_gains(samples: &mut [f32], gains: &[f32; CHUNK]) {
    for (sample, &gain) in samples.iter_mut().zip(gains) {
        let bits = sample.to_bits();
        let magnitude = bits & MAGNITUDE_BITS;
        let finite = if magnitude < INFINITY_BITS { bits } else { 0 };
        let audible = if magnitude < TINY_BITS { 0 } else { finite };
        let scaled = (f32::from_bits(audible) * gain).clamp(-f32::MAX, f32::MAX);
        *sample = if gain == 1.0 {
            f32::from_bits(finite)
        } else {
            scaled
        };
    }
}
