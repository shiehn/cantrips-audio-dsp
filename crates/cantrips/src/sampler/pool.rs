//! A fixed set of voices, addressed by note id and mixed into one stereo pair.

use super::note::{Note, SamplerConfig};
use super::outcome::{Allocation, NoteId, NoteOn, Rejected, SamplerError};
use super::player::prepare;
use super::source::Source;
use super::voice::{Voice, VoiceState, split_outputs};

/// A fixed set of 1–256 voices mixed into one stereo pair.
///
/// All memory is allocated by [`Pool::new`]. Starting, stopping and mixing
/// notes allocate nothing, and no call made on the audio thread drops a
/// source.
///
/// **Stealing rule.** A new note takes the first voice in this order:
///
/// 1. a free voice;
/// 2. the quietest releasing or fading voice;
/// 3. the oldest held or pending note.
///
/// Within a class, a voice with a free tail comes first, then the lowest
/// index. Voices whose parking places are full are passed over.
///
/// ```
/// use cantrips::sampler::{Note, NoteId, Pool, SamplerConfig};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let kick = vec![0.5f32; 2400];
/// let mut pool = Pool::new(48_000, 64, SamplerConfig::DEFAULT);           // rate, voices, settings
/// let _ = pool.note_on(NoteId(36), &kick[..], &Note::DEFAULT, 0).map_err(|r| r.error)?;        // at frame 0
/// let (mut left, mut right) = (vec![0.0; 128], vec![0.0; 128]);
/// pool.process(&mut [&mut left[..], &mut right[..]])?;                    // writes the mix
/// let finished = pool.collect_finished();                                 // off the audio thread
/// # let _ = finished; Ok(()) }
/// ```
pub struct Pool<S> {
    voices: Box<[Voice<S>]>,
    rate: f64,
    config: SamplerConfig,
    order: u64,
}

impl<S: Source> Pool<S> {
    /// Allocates `voices` voices, clamped to 1–256. `output_rate` is clamped
    /// to 8 000–192 000.
    pub fn new(output_rate: u32, voices: usize, config: SamplerConfig) -> Self {
        let config = config.sanitized(SamplerConfig::DEFAULT);
        let voices: Vec<Voice<S>> = (0..voices.clamp(1, 256))
            .map(|_| Voice::new(output_rate, config))
            .collect();
        Pool {
            voices: voices.into_boxed_slice(),
            rate: f64::from(output_rate.clamp(8_000, 192_000)),
            config,
            order: 0,
        }
    }

    /// Starts note `id` `offset` frames into the next block, stealing a
    /// voice if needed.
    ///
    /// - **Duplicate id.** A note already sounding with this id is stolen and
    ///   fades from `offset`.
    /// - **Choke group.** If the note names a choke group, every other
    ///   sounding note in that group fades from `offset`.
    /// - **Velocity 0.** Starts nothing, releases nothing, and returns
    ///   [`NoteOn::Silent`] with the source.
    /// - **Errors.** On an error the source comes back in [`Rejected`] and
    ///   nothing changes. [`SamplerError::ParkingFull`] means no voice had a
    ///   free parking place: call [`collect_finished`](Self::collect_finished).
    ///   The pool accepts at least `capacity() × (PARKING + 2)` notes between
    ///   collects.
    pub fn note_on(
        &mut self,
        id: NoteId,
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
        let dup = self.find(id);
        let (index, allocation) = match dup {
            Some(d) if self.voices[d].can_accept() => (d, Allocation::Stolen(id)),
            _ => match self.choose() {
                Some(found) => found,
                None => {
                    return Err(Rejected {
                        source,
                        error: SamplerError::ParkingFull,
                    });
                }
            },
        };
        // Nothing has changed up to here.
        if let Some(d) = dup
            && d != index
        {
            self.voices[d].fade_out(offset);
            self.voices[d].detach();
        }
        if let Some(group) = prepared.choke {
            for v in self.voices.iter_mut() {
                v.choke(group, offset);
            }
        }
        self.order += 1;
        self.voices[index].install(source, &prepared, offset, Some(id), self.order);
        Ok(NoteOn::Started(allocation))
    }

    /// Releases note `id` `offset` frames into the next block.
    ///
    /// Returns `false` and does nothing if `id` is not pending or sounding.
    /// One-shots ignore the release.
    pub fn note_off(&mut self, id: NoteId, offset: usize) -> bool {
        match self.find(id) {
            Some(k) => {
                self.voices[k].release(offset);
                true
            }
            None => false,
        }
    }

    /// Fades note `id` out over the steal fade, from `offset` frames into the
    /// next block.
    ///
    /// - It works on one-shots, which ignore [`note_off`](Self::note_off).
    /// - A pending note that would fade before it starts, or as it starts,
    ///   never sounds.
    /// - While it fades, the note counts as fading for the stealing rule. Then
    ///   its source can be collected, like that of any note that has ended.
    ///
    /// Returns `false` and does nothing if `id` is not pending or sounding.
    /// Nothing is allocated or dropped.
    ///
    /// ```
    /// use cantrips::sampler::{Note, NoteId, Pool, SamplerConfig};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let hit = vec![0.5f32; 48_000];
    /// let note = Note { one_shot: true, ..Note::DEFAULT };
    /// let mut pool = Pool::new(48_000, 64, SamplerConfig::DEFAULT);
    /// let _ = pool.note_on(NoteId(1), &hit[..], &note, 0).map_err(|r| r.error)?;
    /// assert!(pool.fade_out(NoteId(1), 100));                                 // from frame 100
    /// let (mut left, mut right) = (vec![0.0; 512], vec![0.0; 512]);
    /// pool.process(&mut [&mut left[..], &mut right[..]])?;
    /// assert_eq!(left[99], 0.5);
    /// assert_eq!(left[340], 0.0);                                             // 5 ms later
    /// assert!(!pool.fade_out(NoteId(1), 0));                                  // it has ended
    /// # Ok(()) }
    /// ```
    pub fn fade_out(&mut self, id: NoteId, offset: usize) -> bool {
        match self.find(id) {
            Some(k) => {
                self.voices[k].fade_out(offset);
                true
            }
            None => false,
        }
    }

    /// Glides note `id` to a pitch offset in semitones over `glide_ms`,
    /// starting at the next block.
    ///
    /// Returns `false` if `id` is not pending or sounding.
    pub fn set_bend(&mut self, id: NoteId, semitones: f32, glide_ms: f32) -> bool {
        match self.find(id) {
            Some(k) => {
                self.voices[k].set_bend(semitones, glide_ms);
                true
            }
            None => false,
        }
    }

    /// Releases every held note at the start of the next block. One-shots
    /// play on.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.release(0);
        }
    }

    /// Fades every note out over the steal fade, from the start of the next
    /// block.
    pub fn all_sound_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.fade_out(0);
        }
    }

    /// Changes the fade settings for later fades and notes.
    ///
    /// A NaN field keeps its previous value.
    pub fn set_config(&mut self, config: SamplerConfig) {
        self.config = config.sanitized(self.config);
        for v in self.voices.iter_mut() {
            v.set_config(self.config);
        }
    }

    /// Writes the mix of all voices into two equal-length outputs.
    ///
    /// Silence is written as −0.0, which compares equal to 0.0.
    pub fn process(&mut self, outputs: &mut [&mut [f32]]) -> Result<(), SamplerError> {
        let (l, r) = split_outputs(outputs)?;
        l.fill(-0.0);
        r.fill(-0.0);
        for v in self.voices.iter_mut() {
            v.render_into(l, r);
        }
        Ok(())
    }

    /// The number of voices.
    pub fn capacity(&self) -> usize {
        self.voices.len()
    }

    /// Voices that are not [`VoiceState::Idle`].
    pub fn active_voices(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.state() != VoiceState::Idle)
            .count()
    }

    /// Whether note `id` is pending or sounding.
    pub fn is_sounding(&self, id: NoteId) -> bool {
        self.find(id).is_some()
    }

    /// Drops every parked source, and the sources of notes that have ended,
    /// and returns how many were dropped.
    ///
    /// Not for the audio thread.
    pub fn collect_finished(&mut self) -> usize {
        self.voices.iter_mut().map(Voice::collect_finished).sum()
    }

    /// Moves every parked source, and the sources of notes that have ended,
    /// into `f`, and returns how many.
    ///
    /// Nothing is dropped here.
    pub fn drain_finished(&mut self, mut f: impl FnMut(S)) -> usize {
        self.voices
            .iter_mut()
            .map(|v| v.drain_finished(&mut f))
            .sum()
    }

    /// Offers every parked source, and the sources of notes that have ended, to
    /// `f`, one at a time, and returns how many `f` took.
    ///
    /// For the audio thread: `f` can push the sources into a bounded queue for
    /// another thread to drop.
    ///
    /// - The order is that of [`drain_finished`](Self::drain_finished).
    /// - If `f` returns `Err` with the source, the source goes back to the
    ///   place it came from and draining stops, in every voice. The pool is
    ///   then as if that source and the later ones had never been offered.
    /// - Nothing is allocated or dropped here, whatever `f` returns.
    ///
    /// ```
    /// use cantrips::sampler::{Note, NoteId, Pool, SamplerConfig};
    /// # struct Ring<T> { items: Vec<T>, room: usize }
    /// # impl<T> Ring<T> {
    /// #     fn push(&mut self, value: T) -> Result<(), T> {
    /// #         if self.items.len() == self.room { return Err(value); }
    /// #         self.items.push(value);
    /// #         Ok(())
    /// #     }
    /// # }
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let click = vec![0.5f32; 100];
    /// # let mut ring = Ring { items: Vec::with_capacity(2), room: 2 };
    /// let mut pool = Pool::new(48_000, 64, SamplerConfig::DEFAULT);
    /// for id in 0..3 {
    ///     let _ = pool.note_on(NoteId(id), &click[..], &Note::DEFAULT, 0).map_err(|r| r.error)?;
    /// }
    /// let (mut left, mut right) = (vec![0.0; 512], vec![0.0; 512]);
    /// pool.process(&mut [&mut left[..], &mut right[..]])?;
    ///
    /// // On the audio thread, once per block (the ring's push returns the value when full):
    /// let moved = pool.try_drain_finished(|s| ring.push(s));
    /// assert_eq!(moved, 2);                                                   // the ring is full
    /// # ring.items.clear();
    /// // Once the other thread has emptied the ring:
    /// assert_eq!(pool.try_drain_finished(|s| ring.push(s)), 1);
    /// # Ok(()) }
    /// ```
    pub fn try_drain_finished(&mut self, mut f: impl FnMut(S) -> Result<(), S>) -> usize {
        let mut n = 0;
        for v in self.voices.iter_mut() {
            let (moved, refused) = v.try_drain(&mut f);
            n += moved;
            if refused {
                break;
            }
        }
        n
    }

    /// Returns every voice to the fresh state. This **drops** every source,
    /// so it is not for the audio thread.
    pub fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.reset();
        }
        self.order = 0;
    }

    fn find(&self, id: NoteId) -> Option<usize> {
        self.voices.iter().position(|v| v.owns(id))
    }

    /// Applies the stealing rule among voices that can accept a note.
    fn choose(&self) -> Option<(usize, Allocation)> {
        let mut best: Option<(usize, (u8, bool, f64))> = None;
        for (k, v) in self.voices.iter().enumerate() {
            if !v.can_accept() {
                continue;
            }
            let p = v.current();
            let key = if !p.is_active() {
                (0u8, v.tail_busy(), 0.0)
            } else if p.is_going() {
                (1, v.tail_busy(), f64::from(p.level()))
            } else {
                (2, v.tail_busy(), p.order as f64)
            };
            if best.as_ref().is_none_or(|(_, b)| key < *b) {
                best = Some((k, key));
            }
        }
        best.map(|(k, (class, _, _))| {
            let allocation = if class == 0 {
                Allocation::Free
            } else {
                self.voices[k]
                    .current()
                    .id
                    .map_or(Allocation::Free, Allocation::Stolen)
            };
            (k, allocation)
        })
    }
}
