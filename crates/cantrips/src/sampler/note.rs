//! Note settings and fade settings.

/// Brings a setting into `lo..=hi`. NaN gives `default`.
pub(crate) fn setting(x: f32, default: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() { default } else { x.clamp(lo, hi) }
}

/// The interpolation method, chosen per note.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Two-point linear. Cheap, with no anti-aliasing.
    Linear,
    /// Kaiser-windowed sinc. Aliasing and imaging are at least 80 dB down for
    /// steps up to 2 (see the module docs).
    #[default]
    Sinc,
}

/// How velocity becomes gain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VelocityCurve {
    /// gain = v
    Linear,
    /// gain = v², which is 40·log₁₀(v) dB: the square-law curve of General
    /// MIDI and DLS.
    #[default]
    Square,
    /// gain = 1, whatever the velocity.
    Fixed,
}

impl VelocityCurve {
    /// The gain for a velocity. The velocity is clamped to 0–1, and NaN
    /// counts as 1.
    pub fn gain(self, velocity: f32) -> f32 {
        let v = setting(velocity, 1.0, 0.0, 1.0);
        match self {
            Self::Linear => v,
            Self::Square => v * v,
            Self::Fixed => 1.0,
        }
    }
}

/// The frames of the sound to play, in frames of the sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The first frame.
    pub start: usize,
    /// One past the last frame. `None` means the end of the sound.
    pub end: Option<usize>,
}

impl Region {
    /// The whole sound.
    pub const WHOLE: Region = Region {
        start: 0,
        end: None,
    };
}

impl Default for Region {
    fn default() -> Self {
        Self::WHOLE
    }
}

/// Attack, hold, decay, sustain and release.
///
/// Times are in milliseconds, clamped to 0–10 000, and a NaN time counts as 0.
/// `sustain` is a linear amplitude, clamped to 0–1, and NaN counts as 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Envelope {
    /// Linear rise from 0 to 1. 0 starts at full level.
    pub attack_ms: f32,
    /// Time held at full level.
    pub hold_ms: f32,
    /// Exponential fall to `sustain`: the distance falls 80 dB over this time.
    pub decay_ms: f32,
    /// The level held while the key is down.
    pub sustain: f32,
    /// Exponential fall from the current level: 80 dB over this time, then 0.
    pub release_ms: f32,
}

impl Envelope {
    /// Instant attack, sustain 1, and the shortest release the minimum ramp
    /// allows.
    pub const GATE: Envelope = Envelope {
        attack_ms: 0.0,
        hold_ms: 0.0,
        decay_ms: 0.0,
        sustain: 1.0,
        release_ms: 0.0,
    };

    /// This envelope with every field brought into range.
    pub(crate) fn sanitized(self) -> Envelope {
        let t = |x: f32| setting(x, 0.0, 0.0, 10_000.0);
        Envelope {
            attack_ms: t(self.attack_ms),
            hold_ms: t(self.hold_ms),
            decay_ms: t(self.decay_ms),
            sustain: setting(self.sustain, 1.0, 0.0, 1.0),
            release_ms: t(self.release_ms),
        }
    }
}

impl Default for Envelope {
    fn default() -> Self {
        Self::GATE
    }
}

/// When a loop runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LoopMode {
    /// The loop runs until note off, then the sound plays on to the region
    /// end.
    ///
    /// If the note is released inside the crossfade, or shortly before it,
    /// the current pass completes. The exit is decided up to 94 sound frames
    /// ahead of the play position.
    #[default]
    WhileHeld,
    /// The loop runs through the release as well.
    Always,
}

/// The shape of a loop crossfade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CrossfadeShape {
    /// Linear gains that sum to 1, for correlated material.
    EqualGain,
    /// Sine and cosine gains whose squares sum to 1, for uncorrelated
    /// material.
    #[default]
    EqualPower,
}

/// A loop between two frames of the sound.
///
/// **Clamping.**
///
/// - The loop is clamped to the region.
/// - A loop that ends up empty is ignored.
/// - The crossfade is clamped to the loop length and to `start`, because it
///   reads the frames just before `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    /// The first looped frame.
    pub start: usize,
    /// One past the last looped frame.
    pub end: usize,
    /// The crossfade length in sound frames. 0 means a plain jump.
    pub crossfade: usize,
    /// The crossfade shape.
    pub shape: CrossfadeShape,
    /// When the loop runs.
    pub mode: LoopMode,
}

/// Everything about one note. A NaN field takes its value from
/// [`Note::DEFAULT`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// The played key in semitones (MIDI numbering, fractions allowed).
    pub key: f32,
    /// The key at which the sound plays at its own pitch.
    pub root_key: f32,
    /// Fine tuning in cents.
    pub cents: f32,
    /// Velocity from 0 to 1. 0 starts nothing, as in MIDI.
    pub velocity: f32,
    /// How velocity becomes gain.
    pub velocity_curve: VelocityCurve,
    /// A linear gain factor from 0 to 4.
    pub gain: f32,
    /// Pan from −1 (left) to +1 (right).
    ///
    /// The left gain is min(1, 1 − pan) and the right gain is min(1, 1 + pan),
    /// on a mono sound and as a balance on a stereo one. At 0 both are exactly
    /// 1.
    pub pan: f32,
    /// An optional choke group. Starting a note in a group fades out the
    /// pool's other notes in that group.
    pub choke: Option<u8>,
    /// The frames of the sound to play.
    pub region: Region,
    /// The level envelope.
    pub envelope: Envelope,
    /// An optional loop. One-shots ignore it.
    pub looping: Option<Loop>,
    /// Ignore note off and play the region to its end.
    pub one_shot: bool,
    /// The interpolation method.
    pub interpolation: Interpolation,
}

impl Note {
    /// Key = root = 60, velocity 1 on the square curve, gain 1, pan 0, no
    /// choke group, the whole sound, [`Envelope::GATE`], no loop, sinc.
    pub const DEFAULT: Note = Note {
        key: 60.0,
        root_key: 60.0,
        cents: 0.0,
        velocity: 1.0,
        velocity_curve: VelocityCurve::Square,
        gain: 1.0,
        pan: 0.0,
        choke: None,
        region: Region::WHOLE,
        envelope: Envelope::GATE,
        looping: None,
        one_shot: false,
        interpolation: Interpolation::Sinc,
    };

    /// The velocity, with NaN as 1, clamped to 0–1.
    pub(crate) fn clean_velocity(&self) -> f32 {
        setting(self.velocity, 1.0, 0.0, 1.0)
    }
}

impl Default for Note {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Fade settings shared by voices and pools.
///
/// Values are clamped to 0–100 ms. A NaN value keeps the previous setting, or
/// the default at creation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    /// The fade at a region edge that cuts into the sound, in output time at
    /// the note's starting pitch.
    pub edge_fade_ms: f32,
    /// The fade for stolen, replaced and choked notes, and for
    /// `all_sound_off`.
    pub steal_fade_ms: f32,
    /// After a note's first frame, a full-scale change of envelope level takes
    /// at least this long. 0 disables the limit.
    pub min_ramp_ms: f32,
}

impl SamplerConfig {
    /// A 1 ms edge fade, a 5 ms steal fade and a 1 ms minimum ramp.
    pub const DEFAULT: SamplerConfig = SamplerConfig {
        edge_fade_ms: 1.0,
        steal_fade_ms: 5.0,
        min_ramp_ms: 1.0,
    };

    /// `self` brought into range, keeping `prev` for NaN fields.
    pub(crate) fn sanitized(self, prev: SamplerConfig) -> SamplerConfig {
        SamplerConfig {
            edge_fade_ms: setting(self.edge_fade_ms, prev.edge_fade_ms, 0.0, 100.0),
            steal_fade_ms: setting(self.steal_fade_ms, prev.steal_fade_ms, 0.0, 100.0),
            min_ramp_ms: setting(self.min_ramp_ms, prev.min_ramp_ms, 0.0, 100.0),
        }
    }
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}
