//! Helpers shared by the sampler test files.

#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};

use cantrips::sampler::{Allocation, Note, NoteId, NoteOn, Pool, Source, Voice};

/// The output rate most tests use.
pub const RATE: u32 = 48_000;

/// A small deterministic generator.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    /// Uniform in [−1, 1), exactly representable.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/// A constant sound.
pub fn dc(frames: usize, value: f32) -> Vec<f32> {
    vec![value; frames]
}

/// `amp · sin(2π · cycles · i + phase)`, with `cycles` per frame.
pub fn sine(frames: usize, cycles: f64, amp: f64, phase: f64) -> Vec<f32> {
    (0..frames)
        .map(|i| (amp * (std::f64::consts::TAU * cycles * i as f64 + phase).sin()) as f32)
        .collect()
}

/// White noise in [−amp, amp).
pub fn noise(frames: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut g = Lcg(seed);
    (0..frames).map(|_| g.next_f32() * amp).collect()
}

/// Random finite normal floats over the whole exponent range, with ±0,
/// ±MAX, ±MIN_POSITIVE and ±1 sprinkled in.
pub fn random_normals(frames: usize, seed: u64) -> Vec<f32> {
    let mut g = Lcg(seed);
    let mut v: Vec<f32> = (0..frames)
        .map(|_| {
            let a = g.next_u32();
            let b = g.next_u32();
            let exponent = 1 + ((a >> 23) & 0xff) % 254;
            f32::from_bits((a & 0x8000_0000) | (exponent << 23) | (b & 0x007f_ffff))
        })
        .collect();
    let specials = [
        0.0,
        -0.0,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
    ];
    for (slot, s) in v.iter_mut().skip(1).step_by(97).zip(specials) {
        *slot = s;
    }
    v
}

/// Calls `f` on consecutive blocks of `block` frames and returns the output.
pub fn render(
    frames: usize,
    block: usize,
    mut f: impl FnMut(&mut [f32], &mut [f32]),
) -> (Vec<f32>, Vec<f32>) {
    let mut l = vec![0.0f32; frames];
    let mut r = vec![0.0f32; frames];
    let block = block.max(1);
    for (lc, rc) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
        f(lc, rc);
    }
    (l, r)
}

/// The next `frames` frames of a voice, in blocks of `block`.
pub fn voice_out<S: Source>(
    voice: &mut Voice<S>,
    frames: usize,
    block: usize,
) -> (Vec<f32>, Vec<f32>) {
    render(frames, block, |l, r| {
        voice.process(&mut [l, r]).expect("process")
    })
}

/// The next `frames` frames of a pool, in blocks of `block`.
pub fn pool_out<S: Source>(
    pool: &mut Pool<S>,
    frames: usize,
    block: usize,
) -> (Vec<f32>, Vec<f32>) {
    render(frames, block, |l, r| {
        pool.process(&mut [l, r]).expect("process")
    })
}

/// The largest |x[n] − x[n−1]|, with x[−1] = `prev`, and where it is.
pub fn max_step(prev: f32, x: &[f32]) -> (f32, usize) {
    let mut last = prev;
    let mut best = (0.0f32, 0usize);
    for (n, &v) in x.iter().enumerate() {
        let d = (v - last).abs();
        if d > best.0 {
            best = (d, n);
        }
        last = v;
    }
    best
}

/// Starts a note on a voice and panics unless it started.
pub fn start<S: Source>(voice: &mut Voice<S>, source: S, note: &Note, offset: usize) -> Allocation {
    match voice.start(source, note, offset) {
        Ok(NoteOn::Started(a)) => a,
        Ok(NoteOn::Silent(_)) => panic!("the note was silent"),
        Err(rejected) => panic!("the note was rejected: {rejected}"),
    }
}

/// Starts a pool note and panics unless it started.
pub fn on<S: Source>(
    pool: &mut Pool<S>,
    id: u64,
    source: S,
    note: &Note,
    offset: usize,
) -> Allocation {
    match pool.note_on(NoteId(id), source, note, offset) {
        Ok(NoteOn::Started(a)) => a,
        Ok(NoteOn::Silent(_)) => panic!("note {id} was silent"),
        Err(rejected) => panic!("note {id} was rejected: {rejected}"),
    }
}

/// 3t² − 2t³, as the library computes it.
pub fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// 20 · log₁₀(x).
pub fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

/// A fresh drop counter that lives for the whole test run.
pub fn counter() -> &'static AtomicUsize {
    Box::leak(Box::new(AtomicUsize::new(0)))
}

/// The value of a drop counter.
pub fn count(c: &AtomicUsize) -> usize {
    c.load(Ordering::Relaxed)
}

/// Sample data that lives for the whole test run.
pub fn leak(v: Vec<f32>) -> &'static [f32] {
    Box::leak(v.into_boxed_slice())
}

/// A source that counts its own drops.
pub struct Tracked {
    pub left: &'static [f32],
    pub right: Option<&'static [f32]>,
    drops: &'static AtomicUsize,
}

impl Tracked {
    pub fn mono(left: &'static [f32], drops: &'static AtomicUsize) -> Self {
        Tracked {
            left,
            right: None,
            drops,
        }
    }

    pub fn stereo(
        left: &'static [f32],
        right: &'static [f32],
        drops: &'static AtomicUsize,
    ) -> Self {
        Tracked {
            left,
            right: Some(right),
            drops,
        }
    }
}

impl Source for Tracked {
    fn channel_count(&self) -> usize {
        if self.right.is_some() { 2 } else { 1 }
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        match index {
            0 => Some(self.left),
            1 => self.right,
            _ => None,
        }
    }
    fn frames(&self) -> usize {
        self.left.len()
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}
