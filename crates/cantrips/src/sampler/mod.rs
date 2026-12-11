//! Sample playback from caller-owned buffers.
//!
//! - A [`Voice`] plays one note of a [`Source`] into a stereo pair of buffers.
//! - A [`Pool`] holds 1 to 256 voices, assigns notes to them by [`NoteId`] and
//!   mixes them.
//!
//! Nothing here touches an audio device, a thread, a file or a clock. Time is
//! counted in frames of the `process` calls.
//!
//! ```
//! use cantrips::sampler::{Note, NoteId, NoteOn, Pool, SamplerConfig};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let sound: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
//! let mut pool = Pool::new(48_000, 64, SamplerConfig::DEFAULT);
//! let note = Note { key: 64.0, ..Note::DEFAULT };
//! let started = pool.note_on(NoteId(1), &sound[..], &note, 37).map_err(|r| r.error)?;
//! assert!(matches!(started, NoteOn::Started(_)));
//! let (mut left, mut right) = (vec![0.0; 128], vec![0.0; 128]);
//! pool.process(&mut [&mut left[..], &mut right[..]])?;
//! # Ok(()) }
//! ```
//!
//! # Sounds
//!
//! A voice reads its sound through [`Source`]: planar `f32` slices of one or
//! two channels, with an optional sample rate.
//!
//! - `[f32]`, `Vec<f32>`, `[T; 1]` and `[T; 2]` (with `T: AsRef<[f32]>`)
//!   implement it.
//! - So do references, `Box`, `Rc` and `Arc` of any source, and
//!   [`WithRate`], which gives any source a rate.
//! - Mono sounds play equally on both outputs.
//!
//! A voice holds its source **by value**. `note_on` moves the caller's `S`
//! into a slot that was allocated with the voice, so starting a note allocates
//! nothing. With a reference-counted handle the caller passes a clone.
//!
//! A shared sample store whose handle the crate cannot name is wrapped in a
//! newtype:
//!
//! ```ignore
//! struct Sample(scriptorium_store::Handle);
//! impl cantrips::sampler::Source for Sample {
//!     fn channel_count(&self) -> usize { self.0.channel_count() }
//!     fn channel(&self, index: usize) -> Option<&[f32]> { self.0.channel(index) }
//!     fn frames(&self) -> usize { self.0.frames() }
//!     fn rate(&self) -> Option<f64> { Some(self.0.rate()) }
//! }
//! let mut pool: Pool<Sample> = Pool::new(48_000, 64, SamplerConfig::DEFAULT);
//! pool.note_on(NoteId(7), Sample(handle.clone()), &Note::DEFAULT, 0)?;
//! ```
//!
//! # Sources are never dropped on the audio thread
//!
//! A finished, stolen or replaced source is **parked**, never dropped.
//!
//! - **Where sources are parked.** Each voice has two player slots (the
//!   current note and its fading tail) and [`PARKING`] parking places, all
//!   allocated with the voice.
//! - **Collecting.** [`Voice::collect_finished`] and
//!   [`Pool::collect_finished`] drop everything parked, together with sources
//!   whose notes have ended, and return how many were dropped. Call them off
//!   the audio thread, or use `drain_finished` to move the sources somewhere
//!   else without dropping them.
//!   On the audio thread, use `try_drain_finished` to move them into a bounded
//!   queue. A source the queue refuses goes back to its place, and draining
//!   stops until the next call.
//! - **When parking is full.** A start that would need a parking place is
//!   refused with [`SamplerError::ParkingFull`] and the source is handed back.
//!   A pool first tries every other voice.
//! - **What never drops.** `process`, `mix`, `note_on`, `note_off`, `start`,
//!   `release`, [`Voice::fade_out`], [`Pool::fade_out`], `set_bend`,
//!   `all_notes_off`, `all_sound_off`, `try_drain_finished` and the readings
//!   never drop a source.
//! - **What may drop.** `reset` and converting a [`Rejected`] into a
//!   [`SamplerError`] may drop.
//!
//! # Pitch and quality
//!
//! **Step.** The step is the number of sound frames per output frame:
//!
//! `step = (sound rate / output rate) · 2^((key − root_key + cents/100 + bend) / 12)`
//!
//! The key offset (including bend) is clamped to ±60 semitones.
//!
//! **Read position.** The read position is a whole frame plus a 32-bit
//! fraction. The step is held in the same 32.32 fixed point, so pitch
//! resolution is 2⁻³² frame per frame.
//!
//! **[`Interpolation::Linear`].** Two-point linear interpolation, with no
//! anti-aliasing (Laakso, Välimäki, Karjalainen & Laine, "Splitting the unit
//! delay", IEEE SP Magazine, 1996).
//!
//! **[`Interpolation::Sinc`].** Band-limited interpolation with a windowed
//! sinc (Smith & Gossett, ICASSP 1984; J. O. Smith, *Digital Audio Resampling
//! Home Page*, CCRMA).
//!
//! - **The kernel.** A Kaiser window (Kaiser 1974), β = 8.6, 32 taps, stored
//!   as 512 phases per zero crossing and linearly interpolated between phases.
//! - **Step up to 1.** The kernel is used as it is.
//! - **Step between 1 and 2.** Two stages (Crochiere & Rabiner, *Multirate
//!   Digital Signal Processing*, 1983):
//!   1. The sound is low-passed by a fixed 64-tap filter: the kernel
//!      stretched by 2^(b/64) and sampled at whole frames. There are 64
//!      bands, and the smallest one is used whose step is at least the
//!      current step and, during a glide, its target.
//!   2. The result is interpolated with the kernel as it is.
//!
//!   The filter follows a pitch change at once. Its passband edge lies at
//!   most 1.1 % below that of a kernel stretched by the exact step.
//! - **Step 2 and above.** The kernel is stretched by 2, giving 64 taps.
//! - **Guarantee.** For **step ≤ 2**, every image and alias of a tone below
//!   0.40 × min(sound rate, sound rate / step) is at least 80 dB below the tone.
//! - **Limits within that range.**
//!   - Content between 0.40 and 0.50 of the sound's rate lies in the
//!     transition band. When pitched down its images may be less attenuated.
//!   - When pitched up, aliases of that content can land above 0.40 × the
//!     output rate.
//! - **Above step 2.** The kernel stays at its step-2 width, so the cost stays
//!   bounded. Content between 0.29 × the sound rate and the sound's Nyquist
//!   then folds back.
//!
//! **The bit-exact path.** When all of the following hold, a voice copies the
//! sound bit for bit:
//!
//! - the step is exactly 1,
//! - the read position is on a frame,
//! - the envelope is exactly 1,
//! - velocity gain, note gain and pan gains are all 1,
//! - no fade is active.
//!
//! Samples that are not finite, or are subnormal, become 0. Every finite
//! normal sample, and both zeros, pass unchanged.
//!
//! **Tiny samples.** Both interpolating paths also count samples below 2⁻⁹⁰
//! in magnitude as 0. This keeps every product in a filter out of the
//! subnormal range, so quiet tails cost no more than ordinary sound. The copy
//! path does not do this.
//!
//! # Envelope
//!
//! | Stage | Shape |
//! |---|---|
//! | Attack | Linear from 0 to 1. A time of 0 starts at full level. |
//! | Hold | Constant 1. |
//! | Decay | Exponential toward `sustain`. The remaining distance falls 80 dB over the decay time, then the level is set to `sustain` exactly. |
//! | Sustain | Constant, as a linear amplitude. |
//! | Release | Exponential from the level at note off, falling 80 dB over the release time, then 0. |
//!
//! After a note's first frame, no change of level can be faster than one full
//! scale per [`SamplerConfig::min_ramp_ms`]. This applies to a decay or
//! release of 0, and to a release during the attack.
//!
//! **Velocity.** Velocity maps to gain through [`VelocityCurve`]: linear
//! (`v`), square law (`v²`, 40·log₁₀ v dB, as General MIDI and DLS), or
//! fixed.
//!
//! # Fades
//!
//! All fades are smoothstep, 3t² − 2t³.
//!
//! - **Edge fade.** A region edge that cuts into the sound fades in or out
//!   over `edge_fade_ms` of output time at the note's starting pitch.
//! - **Steal fade.** Stolen, replaced, choked and faded-out notes fade over
//!   `steal_fade_ms`, and so does `all_sound_off`.
//! - **Loop crossfade.** A loop may crossfade the frames just before its end
//!   with the frames just before its start: linear for correlated material,
//!   sine and cosine for uncorrelated material.
//!
//! # Many notes
//!
//! **Stealing rule.** A new note takes the first voice in this order:
//!
//! 1. A free voice.
//! 2. The quietest releasing or fading voice.
//! 3. The oldest held or pending note.
//!
//! Within a class, a voice with a free tail comes first, then the lowest
//! index.
//!
//! - **Duplicate id.** A `note_on` with an id that is already sounding steals
//!   that note.
//! - **Choke group.** A note in a choke group fades out, at its own start
//!   frame, every other sounding note of the pool in the same group.
//!
//! # Timing
//!
//! **Offsets.** Note starts, note offs and fades take a frame offset into the
//! next `process` call. Offsets past that block carry into later blocks.
//!
//! **Calls without an offset.** Calls that take no offset act at the start of
//! the next block: `set_bend`, `all_notes_off` and `all_sound_off`.
//!
//! **Block size.** Output does not depend on the block size, apart from the
//! sign of exact zeros. This holds as long as the same calls are made at the
//! same frames. A pool's stealing choice depends on which voices are free when
//! `note_on` is called.

mod envelope;
mod kernel;
mod note;
mod outcome;
mod player;
mod pool;
mod source;
mod voice;

pub use note::{
    CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, Region, SamplerConfig,
    VelocityCurve,
};
pub use outcome::{Allocation, NoteId, NoteOn, Rejected, SamplerError};
pub use pool::Pool;
pub use source::{Source, WithRate};
pub use voice::{PARKING, Voice, VoiceState};
