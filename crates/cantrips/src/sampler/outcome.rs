//! Errors and the results of starting a note.

use core::fmt;

/// An error from the sampler. A call that returns one changes nothing.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerError {
    /// The number of output slices was not 2.
    ChannelCount {
        /// Slices the call needs.
        expected: usize,
        /// Slices it was given.
        found: usize,
    },
    /// The output slices had different lengths.
    UnevenLengths,
    /// The source had a channel count other than 1 or 2.
    SourceChannels {
        /// Channels the source reported.
        found: usize,
    },
    /// The region was empty after clamping to the sound.
    EmptyRegion,
    /// Starting the note needed a parking place for a finished source, and
    /// every place was taken. Call `collect_finished` off the audio thread.
    ParkingFull,
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChannelCount { expected, found } => {
                write!(f, "expected {expected} output channels, found {found}")
            }
            Self::UnevenLengths => f.write_str("output channels have different lengths"),
            Self::SourceChannels { found } => {
                write!(f, "a source needs 1 or 2 channels, found {found}")
            }
            Self::EmptyRegion => f.write_str("the region is empty"),
            Self::ParkingFull => f.write_str("every parking place is taken; call collect_finished"),
        }
    }
}

impl std::error::Error for SamplerError {}

/// A note that was not started. The source comes back unchanged.
pub struct Rejected<S> {
    /// The source that was passed in.
    pub source: S,
    /// Why the note was not started.
    pub error: SamplerError,
}

impl<S> fmt::Debug for Rejected<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rejected")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<S> fmt::Display for Rejected<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "note not started: {}", self.error)
    }
}

impl<S> std::error::Error for Rejected<S> {}

impl<S> From<Rejected<S>> for SamplerError {
    /// Keeps the error and **drops the source** where this runs. Do not use
    /// it on the audio thread with a source whose drop frees memory.
    fn from(rejected: Rejected<S>) -> Self {
        rejected.error
    }
}

/// A caller-chosen note identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NoteId(pub u64);

/// How a started note found its voice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allocation {
    /// The voice had no sounding or pending note.
    Free,
    /// A standalone [`Voice`](super::Voice) was busy. Its note moved to the
    /// tail and fades out.
    Replaced,
    /// This pool note was stolen and fades out. It may have the same id as
    /// the new note.
    Stolen(NoteId),
}

/// The result of a start that was not an error.
#[must_use = "a silent note hands its source back"]
#[derive(Debug, PartialEq, Eq)]
pub enum NoteOn<S> {
    /// The note is scheduled.
    Started(Allocation),
    /// The velocity was 0, so nothing was started. Here is the source.
    Silent(S),
}

impl<S> NoteOn<S> {
    /// Whether a note was scheduled.
    pub fn is_started(&self) -> bool {
        matches!(self, Self::Started(_))
    }

    /// How the voice was found, if a note was scheduled.
    pub fn allocation(&self) -> Option<Allocation> {
        match self {
            Self::Started(a) => Some(*a),
            Self::Silent(_) => None,
        }
    }

    /// The handed-back source of a silent note.
    pub fn into_source(self) -> Option<S> {
        match self {
            Self::Started(_) => None,
            Self::Silent(s) => Some(s),
        }
    }
}
