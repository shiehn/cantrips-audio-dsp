//! A voice: one current note, one fading tail, and parking places for
//! sources that must not be dropped on the audio thread.

use super::envelope::ms_to_frames;
use super::note::{Note, SamplerConfig, setting};
use super::outcome::{Allocation, NoteId, NoteOn, Rejected, SamplerError};
use super::player::{Phase, Player, Prepared, prepare};
use super::source::Source;

/// Parking places per voice for finished, stolen or replaced sources.
///
/// - A fresh voice needs no parking place for its first two notes.
/// - Each later start needs at most one.
///
/// So a voice accepts at least `PARKING + 2` notes between calls to
/// `collect_finished`.
pub const PARKING: usize = 8;

/// What a voice is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceState {
    /// Silent and free for reuse.
    Idle,
    /// Started, waiting for its offset.
    Pending,
    /// Sounding with the key down.
    Held,
    /// Sounding after its note off took effect. A one-shot counts as
    /// releasing once its note off has arrived.
    Releasing,
    /// Fading out after a steal, a replacement, a choke or `fade_out`, or
    /// only a fading tail is left.
    Fading,
}

/// Splits outputs into two equal-length channels.
pub(crate) fn split_outputs<'a>(
    outputs: &'a mut [&mut [f32]],
) -> Result<(&'a mut [f32], &'a mut [f32]), SamplerError> {
    let found = outputs.len();
    match outputs {
        [l, r] => {
            if l.len() == r.len() {
                Ok((&mut **l, &mut **r))
            } else {
                Err(SamplerError::UnevenLengths)
            }
        }
        _ => Err(SamplerError::ChannelCount { expected: 2, found }),
    }
}

/// One playing note, with a fade-out tail for retriggers.
///
/// A voice owns no heap memory. Its two note slots, its ring buffers and its
/// [`PARKING`] places are all inside the struct, so `start` allocates
/// nothing, and no call made on the audio thread drops a source.
///
/// ```
/// use cantrips::sampler::{Note, SamplerConfig, Voice};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sound = vec![0.25f32; 4800];
/// let mut voice = Voice::new(48_000, SamplerConfig::DEFAULT);       // output rate, settings
/// let _ = voice.start(&sound[..], &Note::DEFAULT, 10).map_err(|r| r.error)?;             // 10 frames into the block
/// let (mut left, mut right) = (vec![0.0; 128], vec![0.0; 128]);
/// voice.process(&mut [&mut left[..], &mut right[..]])?;             // writes the block
/// assert_eq!(left[10], 0.25);
/// # Ok(()) }
/// ```
pub struct Voice<S> {
    rate: f64,
    config: SamplerConfig,
    players: [Player<S>; 2],
    cur: usize,
    parked: [Option<S>; PARKING],
    order: u64,
}

impl<S: Source> Voice<S> {
    /// Creates an idle voice. `output_rate` is clamped to 8 000–192 000.
    pub fn new(output_rate: u32, config: SamplerConfig) -> Self {
        Voice {
            rate: f64::from(output_rate.clamp(8_000, 192_000)),
            config: config.sanitized(SamplerConfig::DEFAULT),
            players: [Player::EMPTY, Player::EMPTY],
            cur: 0,
            parked: [const { None }; PARKING],
            order: 0,
        }
    }

    /// Starts a note `offset` frames into the next block.
    ///
    /// - A note already sounding moves to the tail and fades over the steal
    ///   fade from `offset`. This gives [`Allocation::Replaced`].
    /// - Velocity 0 starts nothing and returns [`NoteOn::Silent`] with the
    ///   source.
    /// - On an error the source comes back in [`Rejected`] and nothing
    ///   changes. [`SamplerError::ParkingFull`] means a finished source had
    ///   nowhere to go: call [`collect_finished`](Self::collect_finished).
    ///
    /// Nothing is allocated or dropped.
    pub fn start(
        &mut self,
        source: S,
        note: &Note,
        offset: usize,
    ) -> Result<NoteOn<S>, Rejected<S>> {
        if note.clean_velocity() == 0.0 {
            return Ok(NoteOn::Silent(source));
        }
        let prepared = match prepare(&source, note, self.rate, &self.config) {
            Ok(p) => p,
            Err(error) => return Err(Rejected { source, error }),
        };
        if !self.can_accept() {
            return Err(Rejected {
                source,
                error: SamplerError::ParkingFull,
            });
        }
        self.order += 1;
        let order = self.order;
        Ok(NoteOn::Started(
            self.install(source, &prepared, offset, None, order),
        ))
    }

    /// Releases the note `offset` frames into the next block.
    ///
    /// One-shots ignore it, but count as releasing for the stealing rule.
    pub fn release(&mut self, offset: usize) {
        self.players[self.cur].schedule_release(offset as u64);
    }

    /// Fades the note out over the steal fade, from `offset` frames into the
    /// next block.
    ///
    /// A pending note that would fade before it starts never sounds.
    pub fn fade_out(&mut self, offset: usize) {
        let len = self.steal_frames();
        self.players[self.cur].schedule_fade(offset as u64, len);
    }

    /// Glides the note to a pitch offset in semitones, over `glide_ms` of
    /// sounding time, linearly in semitones.
    ///
    /// The glide starts at the next block. A NaN offset is ignored, and a NaN
    /// time counts as 0.
    pub fn set_bend(&mut self, semitones: f32, glide_ms: f32) {
        if semitones.is_nan() {
            return;
        }
        let frames = ms_to_frames(setting(glide_ms, 0.0, 0.0, 10_000.0), self.rate);
        self.players[self.cur].set_bend(f64::from(semitones), frames);
    }

    /// Changes the fade settings for later fades and notes.
    ///
    /// A NaN field keeps its previous value.
    pub fn set_config(&mut self, config: SamplerConfig) {
        self.config = config.sanitized(self.config);
    }

    /// Writes the next block into two equal-length outputs.
    ///
    /// Silence is written as −0.0, which compares equal to 0.0 and lets a
    /// single voice pass ±0 through exactly.
    pub fn process(&mut self, outputs: &mut [&mut [f32]]) -> Result<(), SamplerError> {
        let (l, r) = split_outputs(outputs)?;
        l.fill(-0.0);
        r.fill(-0.0);
        self.render_into(l, r);
        Ok(())
    }

    /// Adds the next block into two equal-length outputs.
    pub fn mix(&mut self, outputs: &mut [&mut [f32]]) -> Result<(), SamplerError> {
        let (l, r) = split_outputs(outputs)?;
        self.render_into(l, r);
        Ok(())
    }

    /// What the voice is doing. `Idle` means silent and reusable.
    pub fn state(&self) -> VoiceState {
        let p = &self.players[self.cur];
        match p.phase {
            Phase::Pending if p.is_fading() => VoiceState::Fading,
            Phase::Pending => VoiceState::Pending,
            Phase::Playing if p.is_fading() => VoiceState::Fading,
            Phase::Playing if p.is_released() => VoiceState::Releasing,
            Phase::Playing => VoiceState::Held,
            Phase::Empty | Phase::Finished => {
                if self.players[1 - self.cur].is_active() {
                    VoiceState::Fading
                } else {
                    VoiceState::Idle
                }
            }
        }
    }

    /// The current note's level: envelope × velocity gain × note gain × fade.
    pub fn level(&self) -> f32 {
        self.players[self.cur].level()
    }

    /// Drops every parked source, and the sources of notes that have ended,
    /// and returns how many were dropped.
    ///
    /// Not for the audio thread.
    pub fn collect_finished(&mut self) -> usize {
        self.drain_finished(drop)
    }

    /// Moves every parked source, and the sources of notes that have ended,
    /// into `f`, and returns how many.
    ///
    /// Nothing is dropped here. On the audio thread, `f` can push the sources
    /// into a preallocated queue for another thread to drop.
    /// For a queue that can be full, see
    /// [`try_drain_finished`](Self::try_drain_finished).
    pub fn drain_finished(&mut self, mut f: impl FnMut(S)) -> usize {
        self.try_drain_finished(|s| {
            f(s);
            Ok(())
        })
    }

    /// Offers every parked source, and the sources of notes that have ended, to
    /// `f`, one at a time, and returns how many `f` took.
    ///
    /// For the audio thread: `f` can push the sources into a bounded queue for
    /// another thread to drop.
    ///
    /// - The order is that of [`drain_finished`](Self::drain_finished).
    /// - If `f` returns `Err` with the source, the source goes back to the
    ///   place it came from and draining stops. The voice is then as if that
    ///   source and the later ones had never been offered.
    /// - Nothing is allocated or dropped here, whatever `f` returns.
    ///
    /// ```
    /// use cantrips::sampler::{Note, SamplerConfig, Voice};
    /// # struct Ring<T> { items: Vec<T>, room: usize }
    /// # impl<T> Ring<T> {
    /// #     fn push(&mut self, value: T) -> Result<(), T> {
    /// #         if self.items.len() == self.room { return Err(value); }
    /// #         self.items.push(value);
    /// #         Ok(())
    /// #     }
    /// # }
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let sound = vec![0.25f32; 100];
    /// # let mut ring = Ring { items: Vec::with_capacity(1), room: 1 };
    /// let mut voice = Voice::new(48_000, SamplerConfig::DEFAULT);
    /// for _ in 0..2 {
    ///     let _ = voice.start(&sound[..], &Note::DEFAULT, 0).map_err(|r| r.error)?;
    /// }
    /// let (mut left, mut right) = (vec![0.0; 512], vec![0.0; 512]);
    /// voice.process(&mut [&mut left[..], &mut right[..]])?;
    ///
    /// // On the audio thread, once per block (the ring's push returns the value when full):
    /// let moved = voice.try_drain_finished(|s| ring.push(s));
    /// assert_eq!(moved, 1);                                             // the ring is full
    /// # ring.items.clear();
    /// // Once the other thread has emptied the ring:
    /// assert_eq!(voice.try_drain_finished(|s| ring.push(s)), 1);
    /// # Ok(()) }
    /// ```
    pub fn try_drain_finished(&mut self, f: impl FnMut(S) -> Result<(), S>) -> usize {
        self.try_drain(f).0
    }

    /// Returns to the fresh state. This **drops** every source the voice
    /// holds, so it is not for the audio thread.
    pub fn reset(&mut self) {
        for slot in &mut self.parked {
            *slot = None;
        }
        for p in &mut self.players {
            drop(p.take_source());
        }
        self.cur = 0;
        self.order = 0;
    }

    // ---- for the pool ----

    /// Adds both slots into `l` and `r`, in slot order.
    pub(crate) fn render_into(&mut self, l: &mut [f32], r: &mut [f32]) {
        for p in &mut self.players {
            if p.is_active() {
                p.render(l, r);
            }
        }
    }

    /// Offers finished sources to `f` until it refuses one, which goes back to
    /// its place. Returns how many `f` took, and whether it refused one.
    pub(crate) fn try_drain(&mut self, mut f: impl FnMut(S) -> Result<(), S>) -> (usize, bool) {
        let mut n = 0;
        for slot in &mut self.parked {
            if let Some(s) = slot.take() {
                if let Err(s) = f(s) {
                    *slot = Some(s);
                    return (n, true);
                }
                n += 1;
            }
        }
        for p in &mut self.players {
            if !p.is_active()
                && let Some(s) = p.take_source()
            {
                if let Err(s) = f(s) {
                    // The slot goes back to what it was: an ended note.
                    p.source = Some(s);
                    p.phase = Phase::Finished;
                    return (n, true);
                }
                n += 1;
            }
        }
        (n, false)
    }

    /// The current note slot.
    pub(crate) fn current(&self) -> &Player<S> {
        &self.players[self.cur]
    }

    /// Whether the tail is still sounding.
    pub(crate) fn tail_busy(&self) -> bool {
        self.players[1 - self.cur].is_active()
    }

    /// Whether the current note is pool note `id`.
    pub(crate) fn owns(&self, id: NoteId) -> bool {
        let p = self.current();
        p.is_active() && !p.detached && p.id == Some(id)
    }

    /// Marks the current note as no longer answering to its id.
    pub(crate) fn detach(&mut self) {
        self.players[self.cur].detached = true;
    }

    /// Fades every sounding note of this voice in choke group `group`.
    pub(crate) fn choke(&mut self, group: u8, offset: usize) {
        let len = self.steal_frames();
        for p in &mut self.players {
            if p.is_active() && p.choke == Some(group) {
                p.schedule_fade(offset as u64, len);
            }
        }
    }

    /// Whether a start would find the parking places it needs.
    pub(crate) fn can_accept(&self) -> bool {
        self.needs() <= self.parked.iter().filter(|s| s.is_none()).count()
    }

    /// Parking places a start would need: one when both slots hold sources.
    fn needs(&self) -> usize {
        let cur = &self.players[self.cur];
        let tail = &self.players[1 - self.cur];
        let holds = cur.is_active() || cur.source.is_some();
        usize::from(holds && tail.source.is_some())
    }

    /// Starts a prepared note. Call only after `can_accept`.
    pub(crate) fn install(
        &mut self,
        source: S,
        p: &Prepared,
        offset: usize,
        id: Option<NoteId>,
        order: u64,
    ) -> Allocation {
        let offset = offset as u64;
        let cur = self.cur;
        let other = 1 - cur;
        let allocation = if self.players[cur].is_active() {
            // The sounding note becomes the tail. The old tail is parked.
            if let Some(s) = self.players[other].take_source() {
                self.park(s);
            }
            let len = self.steal_frames();
            self.players[cur].schedule_fade(offset, len);
            self.cur = other;
            Allocation::Replaced
        } else {
            if self.players[cur].source.is_some() {
                if self.players[other].source.is_none() {
                    // The finished note waits in the tail slot.
                    self.cur = other;
                } else if let Some(s) = self.players[cur].take_source() {
                    self.park(s);
                }
            }
            Allocation::Free
        };
        let slot = self.cur;
        self.players[slot].begin(source, p, offset, id, order);
        allocation
    }

    fn park(&mut self, s: S) {
        if let Some(slot) = self.parked.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(s);
        } else {
            // Unreachable: `install` runs only after `can_accept`. Leaking is
            // the only choice that neither drops on the audio thread nor
            // panics.
            core::mem::forget(s);
        }
    }

    fn steal_frames(&self) -> u64 {
        ms_to_frames(self.config.steal_fade_ms, self.rate)
    }
}
