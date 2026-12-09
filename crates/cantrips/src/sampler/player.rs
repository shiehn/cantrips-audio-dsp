//! One note's playback: the virtual stream, its ring buffers, interpolation,
//! envelope, fades and frame-exact events.
//!
//! **The virtual stream.** A note reads a stream of frames numbered from 0 at
//! the region start.
//!
//! - The stream already includes the loop, the loop crossfade, the edge fades
//!   and the cleaning of bad samples.
//! - Frames before 0 and after the region end are 0.
//! - Each frame is made once, in order, by [`Stream`]. It is written into a
//!   256-frame ring per channel, stored twice so that every window is one
//!   contiguous slice.
//! - The stream runs at most [`LEAD`] frames ahead of the read position.
//!   Sinc fills keep [`FILL_BACK`] frames behind it.
//! - At high steps, frames that no kernel will touch are skipped, not made.
//!
//! **Position.** The read position is a whole stream frame and a 32-bit
//! fraction, and the step is the same 32.32 fixed point.
//!
//! **Sinc, by step.**
//! - **Up to 1.** The unit kernel, from contiguous table rows.
//! - **Strictly between 1 and 2.** The stream is low-passed by a fixed
//!   prefilter band (see `kernel::PRE`) into a second ring, [`Pre`], which is
//!   then read with the unit kernel.
//!   - Prefiltered frames are made up to 48 frames ahead.
//!   - When a pitch change needs a higher band, the frames in use are made
//!     again.
//! - **2 and above.** The kernel stretched by 2: two unit rows, interleaved.
//!
//! No path gathers coefficients at scattered table positions.
//!
//! **Dot products.** Sixteen partial sums, combined in a fixed tree, with no
//! fused multiply-add.
//!
//! **Tiny samples.**
//! - The ring holds exact cleaned values, and the stream records the last
//!   frame that may hold a value below 2⁻⁹⁰ in magnitude.
//! - A window that reaches that frame is flushed before use.
//! - Prefiltered values below 2⁻⁹⁰ are stored as 0.
//!
//! **Determinism.** Everything that changes the output happens at a counted
//! frame: when a frame is made, when a prefiltered frame is made, when a loop
//! exit is decided, and when an event fires. The output therefore does not
//! depend on how frames are split into blocks.

use core::f64::consts::LOG10_2;

use super::envelope::{Env, EnvParams, ms_to_frames};
use super::kernel::{BAND_FX, BANDS, PRE, PRE_TAPS, ROWS, TAPS};
use super::note::{CrossfadeShape, Interpolation, LoopMode, Note, SamplerConfig, setting};
use super::outcome::{NoteId, SamplerError};
use super::source::Source;

/// Frames per channel in the ring.
const RING: usize = 256;
/// The furthest the stream runs ahead of the read position, in frames.
const LEAD: u64 = 94;
/// Taps of the stretched kernel.
const WIDE: usize = 2 * TAPS;
/// Frames every sinc fill keeps behind the read position.
const FILL_BACK: u64 = 47;
/// Frames a sinc window can reach behind the read position, for the tiny
/// flush.
const SINC_BACK: u64 = 31;
/// The sinc refill trigger: frames the window reaches ahead.
const SINC_REACH: u64 = 32;
/// A note has finished once its read position is this far past its content.
const END_REACH: u64 = 48;
/// Frames per channel in the prefiltered ring.
const PRE_RING: usize = 128;
/// Added to virtual frames on the prefiltered stream, so that the frames just
/// before 0 are positive.
const BIAS: u64 = 64;
/// The first prefiltered frame a window reads, relative to the read position
/// (biased).
const PRE_LO: u64 = BIAS - 15;
/// The last prefiltered frame a window reads, relative to the read position
/// (biased).
const PRE_NEED: u64 = BIAS + 16;
/// One past the last prefiltered frame made, relative to the read position
/// (biased).
const PRE_HI: u64 = BIAS + 49;
/// Raw frames needed to make prefiltered frames up to `PRE_HI`.
const PRE_RAW: u64 = 81;
/// Frames whose gains are computed together.
const CHUNK: usize = 64;
/// The largest pitch offset, in semitones, either way.
const MAX_SEMIS: f64 = 60.0;
/// One frame in 32.32 fixed point.
const ONE: u64 = 1 << 32;
/// The bits of 2⁻⁹⁰.
const TINY_BITS: u32 = 0x1280_0000;
/// Samples below this magnitude count as 0 on the interpolating path.
const TINY: f32 = f32::from_bits(TINY_BITS);

static ZERO32: [f32; TAPS] = [0.0; TAPS];
static ZERO64: [f32; WIDE] = [0.0; WIDE];

/// 3t² − 2t³ for t in [0, 1].
#[inline(always)]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// sin(π·t/2) for t in [0, 1], by its Taylor series (error below 1e-7).
fn sin_half_pi(t: f32) -> f32 {
    let x = t * core::f32::consts::FRAC_PI_2;
    let x2 = x * x;
    x * (1.0
        + x2 * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5_040.0 + x2 * (1.0 / 362_880.0 - x2 / 39_916_800.0)))))
}

/// The gain of a steal fade at frame `pos` of `len`.
#[inline(always)]
fn fade_gain(pos: u64, len: u64) -> f32 {
    if pos >= len {
        0.0
    } else {
        1.0 - smooth((pos + 1) as f32 / (len + 1) as f32)
    }
}

/// Cleans a sample: NaN, ±∞ and subnormals become +0, while finite normal
/// values and ±0 pass unchanged. Also reports whether the result is a
/// nonzero value below 2⁻⁹⁰ in magnitude. Branch-free, so it vectorises.
#[inline(always)]
fn clean_tiny(v: f32) -> (f32, bool) {
    let bits = v.to_bits() & 0x7fff_ffff;
    let normal = bits.wrapping_sub(0x0080_0000) < 0x7f00_0000;
    let keep = normal || bits == 0;
    (if keep { v } else { 0.0 }, normal && bits < TINY_BITS)
}

/// A cleaned sample, or 0 past the end of the slice.
#[inline(always)]
fn sample(s: &[f32], i: usize) -> f32 {
    clean_tiny(s.get(i).copied().unwrap_or(0.0)).0
}

/// 0 for |v| < 2⁻⁹⁰, else `v`.
#[inline(always)]
fn flush_tiny(v: f32) -> f32 {
    if v.abs() < TINY { 0.0 } else { v }
}

/// Two channels of 256 frames, each stored twice.
struct Ring {
    buf: [[f32; 2 * RING]; 2],
}

impl Ring {
    const ZERO: Ring = Ring {
        buf: [[0.0; 2 * RING]; 2],
    };

    /// The ring slot of virtual frame `w`. Negative frames arrive wrapped,
    /// which is still correct because 2⁶⁴ is a multiple of `RING`.
    #[inline(always)]
    fn slot(w: u64) -> usize {
        (w % RING as u64) as usize
    }

    #[inline(always)]
    fn put(&mut self, ch: usize, w: u64, v: f32) {
        let k = Self::slot(w);
        let b = &mut self.buf[ch];
        b[k] = v;
        b[k + RING] = v;
    }

    #[inline(always)]
    fn get(&self, ch: usize, w: u64) -> f32 {
        self.buf[ch][Self::slot(w)]
    }

    #[inline(always)]
    fn win32(&self, ch: usize, first: u64) -> &[f32; TAPS] {
        let k = Self::slot(first);
        self.buf[ch]
            .get(k..k + TAPS)
            .and_then(|s| s.try_into().ok())
            .unwrap_or(&ZERO32)
    }

    #[inline(always)]
    fn win64(&self, ch: usize, first: u64) -> &[f32; WIDE] {
        let k = Self::slot(first);
        self.buf[ch]
            .get(k..k + WIDE)
            .and_then(|s| s.try_into().ok())
            .unwrap_or(&ZERO64)
    }
}

/// The prefiltered stream for steps between 1 and 2, indexed by biased
/// virtual frame.
///
/// - Every frame from `end − PRE_RING` up to `end` that was made since the
///   last restart is valid.
/// - `band` is the band of the frames made last. Between restarts the bands
///   never rise, so it is the lowest band in the ring.
struct Pre {
    buf: [[f32; 2 * PRE_RING]; 2],
    /// One past the last biased frame made. 0 means nothing is made.
    end: u64,
    /// The band of the frames made last.
    band: usize,
    /// The band must be checked at the next frame on this path.
    recheck: bool,
}

impl Pre {
    const EMPTY: Pre = Pre {
        buf: [[0.0; 2 * PRE_RING]; 2],
        end: 0,
        band: 0,
        recheck: false,
    };

    #[inline(always)]
    fn win(&self, ch: usize, first: u64) -> &[f32; TAPS] {
        let k = (first % PRE_RING as u64) as usize;
        self.buf[ch]
            .get(k..k + TAPS)
            .and_then(|s| s.try_into().ok())
            .unwrap_or(&ZERO32)
    }
}

/// Writes cleaned `s[i0..i0 + n]` (0 past the end of `s`) into one doubled
/// ring channel, starting at virtual frame `w`. Returns whether any written
/// value is tiny.
fn put_run(buf: &mut [f32; 2 * RING], w: u64, s: &[f32], i0: usize, n: usize) -> bool {
    let s = s.get(i0..).unwrap_or(&[]);
    let (lo, hi) = buf.split_at_mut(RING);
    let mut tiny = 0u32;
    let mut k = Ring::slot(w);
    let mut done = 0;
    while done < n {
        let piece = (n - done).min(RING - k);
        let (Some(a), Some(b)) = (lo.get_mut(k..k + piece), hi.get_mut(k..k + piece)) else {
            break;
        };
        let sp = s.get(done..).unwrap_or(&[]);
        let avail = sp.len().min(piece);
        for ((x, y), &v) in a.iter_mut().zip(b.iter_mut()).zip(&sp[..avail]) {
            let (c, t) = clean_tiny(v);
            *x = c;
            *y = c;
            tiny |= u32::from(t);
        }
        if let Some(rest) = a.get_mut(avail..) {
            rest.fill(0.0);
        }
        if let Some(rest) = b.get_mut(avail..) {
            rest.fill(0.0);
        }
        done += piece;
        k = 0;
    }
    tiny != 0
}

/// The sound slices for one chunk, and whether the note is released.
struct Src<'a> {
    c0: &'a [f32],
    c1: &'a [f32],
    stereo: bool,
    released: bool,
}

/// A loop in region frames.
#[derive(Clone, Copy, Debug)]
struct LoopGeom {
    /// First looped frame.
    ls: u64,
    /// One past the last looped frame.
    le: u64,
    /// Crossfade length.
    x: u64,
    /// Where each pass decides whether to loop again: no later than the
    /// crossfade start or the end-fade start.
    cd: u64,
    shape: CrossfadeShape,
    always: bool,
}

/// The stream generator.
///
/// `c` is the content cursor in region frames. `w` is the virtual index of
/// the next frame made.
#[derive(Clone, Copy, Debug)]
struct Stream {
    base: usize,
    len: u64,
    lp: Option<LoopGeom>,
    /// Edge fade-in length, counted in made frames. 0 for none.
    fade_in: u64,
    /// Start of the end fade (equal to `len` for none).
    fs: u64,
    c: u64,
    w: u64,
    /// This pass has made its loop decision.
    decided: bool,
    /// This pass will wrap at the loop end.
    looping: bool,
    /// The loop has been left for good.
    exited: bool,
    /// The virtual index of the first frame past the content, once known.
    end_w: Option<u64>,
    /// Every frame that may hold a tiny value lies below this index.
    tiny_end: u64,
}

impl Stream {
    const EMPTY: Stream = Stream {
        base: 0,
        len: 0,
        lp: None,
        fade_in: 0,
        fs: 0,
        c: 0,
        w: 0,
        decided: false,
        looping: false,
        exited: false,
        end_w: Some(0),
        tiny_end: 0,
    };

    fn straight(&self) -> bool {
        self.lp.is_none() || self.exited
    }

    /// Takes loop decisions and wraps that fall at the cursor.
    fn events(&mut self, released: bool) {
        if let Some(g) = self.lp {
            while !self.exited {
                if !self.decided && self.c == g.cd {
                    self.decided = true;
                    self.looping = g.always || !released;
                    if !self.looping {
                        self.exited = true;
                        break;
                    }
                }
                if self.looping && self.c == g.le {
                    self.c = g.ls;
                    self.decided = false;
                    self.looping = false;
                    continue;
                }
                break;
            }
        }
        if self.end_w.is_none() && self.c >= self.len && self.straight() {
            self.end_w = Some(self.w - (self.c - self.len));
        }
    }

    /// The refill for read position `i`: kept out of line so that the
    /// per-frame loops stay small.
    #[inline(never)]
    fn refill(&mut self, ring: &mut Ring, src: &Src<'_>, i: u64, back: u64) {
        self.fill(ring, src, i.saturating_sub(back), i + LEAD + 1);
    }

    /// Makes frames so that every frame in `lo..hi` is in the ring.
    fn fill(&mut self, ring: &mut Ring, src: &Src<'_>, lo: u64, hi: u64) {
        if self.w < lo {
            self.skip(lo - self.w, src.released);
        }
        while self.w < hi {
            self.events(src.released);
            let rem = hi - self.w;
            if self.c >= self.len {
                for w in self.w..hi {
                    ring.put(0, w, 0.0);
                    if src.stereo {
                        ring.put(1, w, 0.0);
                    }
                }
                self.c = self.c.saturating_add(rem);
                self.w = hi;
                break;
            }
            let run = self.plain_run(rem);
            if run > 0 {
                self.copy(ring, src, run);
            } else {
                self.slow(ring, src);
            }
        }
    }

    /// Frames from the cursor that need no gain, crossfade, decision or wrap.
    fn plain_run(&self, rem: u64) -> u64 {
        if self.w < self.fade_in {
            return 0;
        }
        let lim = match self.lp {
            Some(g) if !self.exited => {
                if self.decided {
                    g.le - g.x
                } else {
                    g.cd
                }
            }
            _ => self.fs,
        };
        lim.min(self.len).saturating_sub(self.c).min(rem)
    }

    fn copy(&mut self, ring: &mut Ring, src: &Src<'_>, run: u64) {
        let i0 = self.base + self.c as usize;
        let n = run as usize;
        let [b0, b1] = &mut ring.buf;
        let mut tiny = put_run(b0, self.w, src.c0, i0, n);
        if src.stereo {
            tiny |= put_run(b1, self.w, src.c1, i0, n);
        }
        self.c += run;
        self.w += run;
        if tiny {
            self.tiny_end = self.w;
        }
    }

    /// Makes one frame with crossfade and edge-fade gains.
    fn slow(&mut self, ring: &mut Ring, src: &Src<'_>) {
        let c = self.c;
        let idx = self.base + c as usize;
        let mut v0 = sample(src.c0, idx);
        let mut v1 = if src.stereo { sample(src.c1, idx) } else { 0.0 };
        if let Some(g) = self.lp
            && self.looping
            && g.x > 0
            && c >= g.le - g.x
        {
            let j = c - (g.le - g.x);
            let t = (j + 1) as f32 / (g.x + 1) as f32;
            let (gout, gin) = match g.shape {
                CrossfadeShape::EqualGain => (1.0 - t, t),
                CrossfadeShape::EqualPower => (sin_half_pi(1.0 - t), sin_half_pi(t)),
            };
            let other = idx
                .checked_sub((g.le - g.ls) as usize)
                .unwrap_or(usize::MAX);
            v0 = v0 * gout + sample(src.c0, other) * gin;
            if src.stereo {
                v1 = v1 * gout + sample(src.c1, other) * gin;
            }
        }
        let mut gain = 1.0f32;
        if self.straight() && c >= self.fs {
            gain *= smooth((self.len - c) as f32 / (self.len - self.fs + 1) as f32);
        }
        if self.w < self.fade_in {
            gain *= smooth((self.w + 1) as f32 / (self.fade_in + 1) as f32);
        }
        // A gain times a quiet sample can be subnormal; keep it out of the ring.
        let (a, mut tiny) = clean_tiny(v0 * gain);
        ring.put(0, self.w, a);
        if src.stereo {
            let (b, t) = clean_tiny(v1 * gain);
            ring.put(1, self.w, b);
            tiny |= t;
        }
        self.c += 1;
        self.w += 1;
        if tiny {
            self.tiny_end = self.w;
        }
    }

    /// Advances `k` frames without making them, taking every decision and
    /// wrap on the way.
    fn skip(&mut self, mut k: u64, released: bool) {
        while k > 0 {
            self.events(released);
            if self.c >= self.len {
                self.c = self.c.saturating_add(k);
                self.w += k;
                return;
            }
            let next = match self.lp {
                Some(g) if !self.exited => {
                    if self.decided {
                        g.le
                    } else {
                        g.cd
                    }
                }
                _ => self.len,
            };
            let s = (next - self.c).min(k);
            self.c += s;
            self.w += s;
            k -= s;
            // While every pass will loop again, whole passes can be dropped.
            if let Some(g) = self.lp
                && self.looping
                && self.c == g.le
                && (g.always || !released)
            {
                let period = g.le - g.ls;
                let whole = k / period * period;
                self.w += whole;
                k -= whole;
            }
        }
    }
}

/// A step in 32.32 fixed point, rounded.
#[inline(always)]
fn to_fx(step: f64) -> u64 {
    (step * 4_294_967_296.0 + 0.5) as i64 as u64
}

/// The playback rate and its glide.
#[derive(Clone, Copy, Debug)]
struct Pitch {
    ratio: f64,
    base: f64,
    /// The pitch offset when no glide runs.
    semis: f64,
    step: f64,
    step_fx: u64,
    target_semis: f64,
    target_step: f64,
    target_fx: u64,
    inc: f64,
    q: f64,
    left: u64,
}

impl Pitch {
    const IDLE: Pitch = Pitch {
        ratio: 1.0,
        base: 0.0,
        semis: 0.0,
        step: 1.0,
        step_fx: ONE,
        target_semis: 0.0,
        target_step: 1.0,
        target_fx: ONE,
        inc: 0.0,
        q: 1.0,
        left: 0,
    };

    /// `ratio · 2^(semis/12)`, exactly `ratio` at 0 semitones.
    fn step_for(ratio: f64, semis: f64) -> f64 {
        if semis == 0.0 {
            ratio
        } else {
            ratio * crate::math::exp10(semis * (LOG10_2 / 12.0))
        }
    }

    fn new(ratio: f64, base: f64) -> Pitch {
        let semis = base.clamp(-MAX_SEMIS, MAX_SEMIS);
        let step = Self::step_for(ratio, semis);
        let fx = to_fx(step);
        Pitch {
            ratio,
            base,
            semis,
            step,
            step_fx: fx,
            target_semis: semis,
            target_step: step,
            target_fx: fx,
            inc: 0.0,
            q: 1.0,
            left: 0,
        }
    }

    /// Glides to `base + bend` over `frames`, linearly in semitones, from
    /// wherever a running glide has got to.
    fn bend(&mut self, bend: f64, frames: u64) {
        let target = (self.base + bend.clamp(-2.0 * MAX_SEMIS, 2.0 * MAX_SEMIS))
            .clamp(-MAX_SEMIS, MAX_SEMIS);
        let now = if self.left > 0 {
            self.target_semis - self.inc * self.left as f64
        } else {
            self.semis
        };
        self.semis = now;
        self.target_semis = target;
        self.target_step = Self::step_for(self.ratio, target);
        self.target_fx = to_fx(self.target_step);
        if frames == 0 || target == now {
            self.semis = target;
            self.step = self.target_step;
            self.step_fx = self.target_fx;
            self.left = 0;
            return;
        }
        self.inc = (target - now) / frames as f64;
        self.q = crate::math::exp10(self.inc * (LOG10_2 / 12.0));
        self.left = frames;
    }

    #[inline(always)]
    fn advance(&mut self) {
        if self.left > 0 {
            self.left -= 1;
            if self.left == 0 {
                self.step = self.target_step;
                self.step_fx = self.target_fx;
                self.semis = self.target_semis;
            } else {
                self.step *= self.q;
                self.step_fx = to_fx(self.step);
            }
        }
    }

    /// The prefilter band for the current step and, during a glide, its
    /// target: the smallest band whose step is at least both.
    fn band(&self) -> usize {
        let fx = if self.left > 0 {
            self.step_fx.max(self.target_fx)
        } else {
            self.step_fx
        };
        BAND_FX.partition_point(|&t| t < fx).clamp(1, BANDS)
    }
}

/// The read position and pitch.
#[derive(Clone, Copy, Debug)]
struct Motion {
    ipos: u64,
    frac: u32,
    pitch: Pitch,
}

impl Motion {
    #[inline(always)]
    fn advance(&mut self) {
        let f = u64::from(self.frac) + self.pitch.step_fx;
        self.ipos += f >> 32;
        self.frac = f as u32;
        self.pitch.advance();
    }

    /// On a frame, at unison, with no glide: the bit-exact path.
    #[inline(always)]
    fn on_frame(&self) -> bool {
        self.frac == 0 && self.pitch.step_fx == ONE && self.pitch.left == 0
    }
}

/// The parts of a note that `run` works on.
struct Engine {
    stream: Stream,
    motion: Motion,
    ring: Ring,
    pre: Pre,
}

/// Left and right gains of a chunk's frames.
trait Gain {
    fn at(&self, k: usize) -> (f32, f32);
}

/// The same gains for every frame.
#[derive(Clone, Copy)]
struct Flat {
    l: f32,
    r: f32,
}

impl Gain for Flat {
    #[inline(always)]
    fn at(&self, _k: usize) -> (f32, f32) {
        (self.l, self.r)
    }
}

/// Gains frame by frame.
struct Ramp {
    l: [f32; CHUNK],
    r: [f32; CHUNK],
}

impl Gain for Ramp {
    #[inline(always)]
    fn at(&self, k: usize) -> (f32, f32) {
        let k = k % CHUNK;
        (self.l[k], self.r[k])
    }
}

/// The last coefficient sets, keyed by fraction.
struct Coefs {
    unit_key: Option<u32>,
    wide_key: Option<u32>,
    unit: [f32; TAPS],
    wide: [f32; WIDE],
}

impl Coefs {
    const EMPTY: Coefs = Coefs {
        unit_key: None,
        wide_key: None,
        unit: [0.0; TAPS],
        wide: [0.0; WIDE],
    };

    #[inline(always)]
    fn unit_for(&mut self, frac: u32) -> &[f32; TAPS] {
        if self.unit_key != Some(frac) {
            self.unit_key = Some(frac);
            unit_coefs(frac, &mut self.unit);
        }
        &self.unit
    }

    #[inline(always)]
    fn wide_for(&mut self, frac: u32) -> &[f32; WIDE] {
        if self.wide_key != Some(frac) {
            self.wide_key = Some(frac);
            wide_coefs(frac, &mut self.wide);
        }
        &self.wide
    }
}

/// A dot product in sixteen partial sums, combined in a fixed tree, with no
/// fused multiply-add. `N` is a multiple of 16.
#[inline(always)]
fn sum16<const N: usize>(h: &[f32; N], x: &[f32; N]) -> f32 {
    let mut a = [0.0f32; 16];
    for (hc, xc) in h.as_chunks::<16>().0.iter().zip(x.as_chunks::<16>().0) {
        for ((acc, hv), xv) in a.iter_mut().zip(hc).zip(xc) {
            *acc += *hv * *xv;
        }
    }
    let s = |i: usize| (a[i] + a[i + 4]) + (a[i + 8] + a[i + 12]);
    (s(0) + s(1)) + (s(2) + s(3))
}

/// `sum16`, with tiny samples flushed first when `flush` is set.
#[inline(always)]
fn dot<const N: usize>(h: &[f32; N], x: &[f32; N], flush: bool) -> f32 {
    if flush {
        let mut y = [0.0f32; N];
        for (y, &v) in y.iter_mut().zip(x) {
            *y = flush_tiny(v);
        }
        sum16(h, &y)
    } else {
        sum16(h, x)
    }
}

/// The unit kernel at a fraction: `h(15 − k + frac)`, interpolated between
/// two table rows.
#[inline(always)]
fn unit_coefs(frac: u32, h: &mut [f32; TAPS]) {
    let ip = (frac >> 23) as usize;
    let a = (frac & 0x007f_ffff) as f32 * (1.0 / 8_388_608.0);
    let c = &ROWS[ip];
    let n = &ROWS[ip + 1];
    for ((h, c), n) in h.iter_mut().zip(c).zip(n) {
        *h = *c + a * (*n - *c);
    }
}

/// The kernel stretched by 2 at a fraction: `h(t/2)` for `t = frac + 31 − k`,
/// without the factor 1/2.
///
/// With `m = 31 − k`:
/// - **Even k** (odd m): `t/2 = (15 − k/2) + (1 + frac)/2`, which is entry
///   k/2 of the unit row at `(1 + frac)/2`.
/// - **Odd k** (even m): `t/2 = (15 − (k−1)/2) + frac/2`, which is entry
///   (k−1)/2 of the unit row at `frac/2`.
#[inline(always)]
fn wide_coefs(frac: u32, h: &mut [f32; WIDE]) {
    let half = frac >> 1;
    let mut odd = [0.0f32; TAPS];
    let mut even = [0.0f32; TAPS];
    unit_coefs(half, &mut odd);
    unit_coefs(half | 0x8000_0000, &mut even);
    for ((pair, e), o) in h.as_chunks_mut::<2>().0.iter_mut().zip(&even).zip(&odd) {
        *pair = [*e, *o];
    }
}

#[inline(always)]
fn linear<const STEREO: bool>(ring: &Ring, i: u64, frac: u32, flush: bool) -> (f32, f32) {
    let f = (frac >> 8) as f32 * (1.0 / 16_777_216.0);
    let k = Ring::slot(i);
    let lerp = |b: &[f32; 2 * RING]| {
        let (mut a, mut c) = (b[k], b[k + 1]);
        if flush {
            a = flush_tiny(a);
            c = flush_tiny(c);
        }
        a + f * (c - a)
    };
    let l = lerp(&ring.buf[0]);
    let r = if STEREO { lerp(&ring.buf[1]) } else { l };
    (l, r)
}

/// Sinc from the raw ring: the unit kernel up to step 1, the kernel stretched
/// by 2 from step 2.
#[inline(always)]
fn sinc<const STEREO: bool>(
    ring: &Ring,
    i: u64,
    mo: &Motion,
    flush: bool,
    co: &mut Coefs,
) -> (f32, f32) {
    if mo.pitch.step_fx <= ONE {
        // Frames i−15 ..= i+16.
        let h = co.unit_for(mo.frac);
        let first = i.wrapping_sub(15);
        let l = dot(h, ring.win32(0, first), flush);
        let r = if STEREO {
            dot(h, ring.win32(1, first), flush)
        } else {
            l
        };
        (l, r)
    } else {
        // Frames i−31 ..= i+32, with the factor 1/2.
        let h = co.wide_for(mo.frac);
        let first = i.wrapping_sub(31);
        let l = dot(h, ring.win64(0, first), flush) * 0.5;
        let r = if STEREO {
            dot(h, ring.win64(1, first), flush) * 0.5
        } else {
            l
        };
        (l, r)
    }
}

/// Sinc from the prefiltered ring, for steps between 1 and 2: the unit kernel
/// over prefiltered frames i−15 ..= i+16.
#[inline(always)]
fn pre_sinc<const STEREO: bool>(pre: &Pre, i: u64, frac: u32, co: &mut Coefs) -> (f32, f32) {
    let h = co.unit_for(frac);
    let first = i + PRE_LO;
    let l = sum16(h, pre.win(0, first));
    let r = if STEREO {
        sum16(h, pre.win(1, first))
    } else {
        l
    };
    (l, r)
}

/// Makes prefiltered frames so that the window at read position `i` is
/// ready, with a band no lower than the pitch needs. Restarts the
/// prefiltered stream when the band in use is too low, or when it has fallen
/// behind.
#[inline(never)]
fn pre_update<const STEREO: bool>(
    pre: &mut Pre,
    st: &mut Stream,
    ring: &mut Ring,
    src: &Src<'_>,
    pitch: &Pitch,
    i: u64,
) {
    pre.recheck = false;
    let need = pitch.band();
    let lo = i + PRE_LO;
    let start = if pre.end < lo || need > pre.band {
        lo
    } else if pre.end <= i + PRE_NEED {
        pre.end
    } else {
        return;
    };
    let hi = i + PRE_HI;
    if st.w < i + PRE_RAW {
        st.refill(ring, src, i, FILL_BACK);
    }
    pre.band = need;
    let row: &[f32; PRE_TAPS] = &PRE[need];
    // A raw window reaches back 31 frames from its centre, at bb − BIAS.
    let tiny = st.tiny_end + BIAS + 31;
    let [p0, p1] = &mut pre.buf;
    for bb in start..hi {
        let first = bb.wrapping_sub(BIAS + 31);
        let flush = bb < tiny;
        let k = (bb % PRE_RING as u64) as usize;
        let v = flush_tiny(dot(row, ring.win64(0, first), flush));
        p0[k] = v;
        p0[k + PRE_RING] = v;
        if STEREO {
            let v = flush_tiny(dot(row, ring.win64(1, first), flush));
            p1[k] = v;
            p1[k + PRE_RING] = v;
        }
    }
    pre.end = hi;
}

/// Plays one chunk, adding into `l` and `r`.
#[inline(always)]
fn run<const STEREO: bool, const SINC: bool, G: Gain>(
    eng: &mut Engine,
    src: &Src<'_>,
    l: &mut [f32],
    r: &mut [f32],
    g: &G,
) {
    let (reach, back) = if SINC {
        (SINC_REACH, FILL_BACK)
    } else {
        (1, 0)
    };
    let Engine {
        stream: st,
        motion: mo,
        ring,
        pre,
    } = eng;
    let n = l.len().min(r.len());

    if mo.on_frame() {
        // The bit-exact path. Nothing can change it before the chunk ends, and
        // the position moves one frame per frame. Copy in runs between the
        // frames where a frame-by-frame loop would refill.
        pre.recheck = true;
        let mut k = 0;
        while k < n {
            let i = mo.ipos;
            if st.w <= i + reach {
                st.refill(ring, src, i, back);
            }
            let m = ((st.w - reach - i) as usize).min(n - k);
            let s = Ring::slot(i);
            let x0 = ring.buf[0].get(s..s + m).unwrap_or(&[]);
            let x1 = if STEREO {
                ring.buf[1].get(s..s + m).unwrap_or(&[])
            } else {
                x0
            };
            let outs = l[k..k + m].iter_mut().zip(r[k..k + m].iter_mut());
            for (j, ((yl, yr), (a, b))) in outs.zip(x0.iter().zip(x1)).enumerate() {
                let (gl, gr) = g.at(k + j);
                *yl += *a * gl;
                *yr += *b * gr;
            }
            mo.ipos += m as u64;
            k += m;
        }
        return;
    }

    let mut co = Coefs::EMPTY;
    for (k, (yl, yr)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
        let i = mo.ipos;
        let fx = mo.pitch.step_fx;
        let (xl, xr) = if SINC && fx > ONE && fx < 2 * ONE {
            if pre.recheck || pre.end <= i + PRE_NEED {
                pre_update::<STEREO>(pre, st, ring, src, &mo.pitch, i);
            }
            pre_sinc::<STEREO>(pre, i, mo.frac, &mut co)
        } else {
            if SINC {
                pre.recheck = true;
            }
            if st.w <= i + reach {
                st.refill(ring, src, i, back);
            }
            if mo.on_frame() {
                // A glide has just ended on a frame at unison.
                let xl = ring.get(0, i);
                (xl, if STEREO { ring.get(1, i) } else { xl })
            } else if SINC {
                let flush = i.saturating_sub(SINC_BACK) < st.tiny_end;
                sinc::<STEREO>(ring, i, mo, flush, &mut co)
            } else {
                linear::<STEREO>(ring, i, mo.frac, i < st.tiny_end)
            }
        };
        let (gl, gr) = g.at(k);
        *yl += xl * gl;
        *yr += xr * gr;
        mo.advance();
    }
}

#[inline(always)]
fn dispatch<G: Gain>(
    eng: &mut Engine,
    stereo: bool,
    interp: Interpolation,
    src: &Src<'_>,
    l: &mut [f32],
    r: &mut [f32],
    g: &G,
) {
    match (stereo, interp) {
        (false, Interpolation::Linear) => run::<false, false, G>(eng, src, l, r, g),
        (false, Interpolation::Sinc) => run::<false, true, G>(eng, src, l, r, g),
        (true, Interpolation::Linear) => run::<true, false, G>(eng, src, l, r, g),
        (true, Interpolation::Sinc) => run::<true, true, G>(eng, src, l, r, g),
    }
}

/// A note checked and converted, ready to start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prepared {
    stereo: bool,
    stream: Stream,
    pitch: Pitch,
    env: EnvParams,
    amp: f32,
    amp_l: f32,
    amp_r: f32,
    one_shot: bool,
    interp: Interpolation,
    /// The note's choke group.
    pub(crate) choke: Option<u8>,
}

/// Checks a source and note and converts them. Calls `exp10` a few times.
pub(crate) fn prepare<S: Source + ?Sized>(
    source: &S,
    note: &Note,
    rate: f64,
    config: &SamplerConfig,
) -> Result<Prepared, SamplerError> {
    let chans = source.channel_count();
    if !(1..=2).contains(&chans) {
        return Err(SamplerError::SourceChannels { found: chans });
    }
    let mut frames = source.frames();
    for ch in 0..chans {
        frames = frames.min(source.channel(ch).map_or(0, <[f32]>::len));
    }
    let start = note.region.start.min(frames);
    let end = note.region.end.unwrap_or(frames).min(frames);
    if end <= start {
        return Err(SamplerError::EmptyRegion);
    }
    let len = (end - start) as u64;

    let sound_rate = source
        .rate()
        .filter(|r| r.is_finite())
        .map(|r| r.clamp(8_000.0, 192_000.0));
    let ratio = match sound_rate {
        Some(r) if r != rate => r / rate,
        _ => 1.0,
    };
    let key = setting(note.key, 60.0, -1_000.0, 1_000.0);
    let root = setting(note.root_key, 60.0, -1_000.0, 1_000.0);
    let cents = setting(note.cents, 0.0, -100_000.0, 100_000.0);
    let base = (f64::from(key) - f64::from(root)) + f64::from(cents) / 100.0;
    let pitch = Pitch::new(ratio, base);

    // Edge fades: at least `edge_fade_ms` of sound time, and at least that
    // much output time at the starting step.
    let edge_out = ms_to_frames(config.edge_fade_ms, rate);
    let edge_snd = ms_to_frames(config.edge_fade_ms, sound_rate.unwrap_or(rate));
    let edge = edge_snd
        .max((edge_out as f64 * pitch.step).ceil() as u64)
        .min(len);
    let fade_in = if start > 0 { edge } else { 0 };
    let mut fs = if end < frames { len - edge } else { len };

    let mut lp = None;
    if !note.one_shot
        && let Some(l) = note.looping
    {
        let ls = (l.start.clamp(start, end) - start) as u64;
        let le = (l.end.clamp(start, end) - start) as u64;
        if le > ls {
            // The crossfade reads the frames before the loop start in the sound.
            let x = (l.crossfade as u64).min(le - ls).min(start as u64 + ls);
            fs = fs.max(ls);
            let cd = (le - x).min(fs);
            lp = Some(LoopGeom {
                ls,
                le,
                x,
                cd,
                shape: l.shape,
                always: l.mode == LoopMode::Always,
            });
        }
    }

    let amp = note.velocity_curve.gain(note.velocity) * setting(note.gain, 1.0, 0.0, 4.0);
    let pan = setting(note.pan, 0.0, -1.0, 1.0);
    Ok(Prepared {
        stereo: chans == 2,
        stream: Stream {
            base: start,
            len,
            lp,
            fade_in,
            fs,
            c: 0,
            w: 0,
            decided: false,
            looping: false,
            exited: false,
            end_w: None,
            tiny_end: 0,
        },
        pitch,
        env: EnvParams::new(&note.envelope.sanitized(), rate, config.min_ramp_ms),
        amp,
        amp_l: amp * (1.0 - pan).min(1.0),
        amp_r: amp * (1.0 + pan).min(1.0),
        one_shot: note.one_shot,
        interp: note.interpolation,
        choke: note.choke,
    })
}

/// What a player slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// No source.
    Empty,
    /// Started, waiting for its frame.
    Pending,
    /// Sounding.
    Playing,
    /// Silent for good. The source is still held, waiting for collection.
    Finished,
}

/// One note slot. Never drops its source except through `take_source`.
pub(crate) struct Player<S> {
    pub(crate) source: Option<S>,
    pub(crate) phase: Phase,
    pub(crate) id: Option<NoteId>,
    /// The id now belongs to a newer note elsewhere.
    pub(crate) detached: bool,
    pub(crate) choke: Option<u8>,
    pub(crate) order: u64,
    off: bool,
    one_shot: bool,
    stereo: bool,
    interp: Interpolation,
    start_at: u64,
    release_at: Option<u64>,
    fade_at: Option<u64>,
    fade_len: u64,
    fade_pos: u64,
    fading: bool,
    amp: f32,
    amp_l: f32,
    amp_r: f32,
    env: Env,
    eng: Engine,
}

impl<S> Player<S> {
    pub(crate) const EMPTY: Self = Player {
        source: None,
        phase: Phase::Empty,
        id: None,
        detached: false,
        choke: None,
        order: 0,
        off: false,
        one_shot: false,
        stereo: false,
        interp: Interpolation::Sinc,
        start_at: 0,
        release_at: None,
        fade_at: None,
        fade_len: 0,
        fade_pos: 0,
        fading: false,
        amp: 0.0,
        amp_l: 0.0,
        amp_r: 0.0,
        env: Env::IDLE,
        eng: Engine {
            stream: Stream::EMPTY,
            motion: Motion {
                ipos: 0,
                frac: 0,
                pitch: Pitch::IDLE,
            },
            ring: Ring::ZERO,
            pre: Pre::EMPTY,
        },
    };

    /// Pending or playing.
    pub(crate) fn is_active(&self) -> bool {
        matches!(self.phase, Phase::Pending | Phase::Playing)
    }

    /// Fading, or a fade is scheduled.
    pub(crate) fn is_fading(&self) -> bool {
        self.is_active() && (self.fading || self.fade_at.is_some())
    }

    /// The release has taken effect, or a one-shot has had its note off.
    pub(crate) fn is_released(&self) -> bool {
        self.is_active() && (self.env.released() || (self.one_shot && self.off))
    }

    /// Releasing or fading: the stealing rule's second class.
    pub(crate) fn is_going(&self) -> bool {
        self.is_fading() || self.is_released()
    }

    /// Envelope × note gain × fade gain.
    pub(crate) fn level(&self) -> f32 {
        if !self.is_active() {
            return 0.0;
        }
        let f = if self.fading {
            fade_gain(self.fade_pos, self.fade_len)
        } else {
            1.0
        };
        self.env.level() as f32 * self.amp * f
    }

    /// Moves the source out and empties the slot.
    pub(crate) fn take_source(&mut self) -> Option<S> {
        self.phase = Phase::Empty;
        self.fading = false;
        self.release_at = None;
        self.fade_at = None;
        self.source.take()
    }

    /// Starts a note in an empty slot.
    pub(crate) fn begin(
        &mut self,
        source: S,
        p: &Prepared,
        offset: u64,
        id: Option<NoteId>,
        order: u64,
    ) {
        debug_assert!(self.source.is_none(), "a slot must be emptied before reuse");
        self.source = Some(source);
        self.phase = Phase::Pending;
        self.id = id;
        self.detached = false;
        self.choke = p.choke;
        self.order = order;
        self.off = false;
        self.one_shot = p.one_shot;
        self.stereo = p.stereo;
        self.interp = p.interp;
        self.start_at = offset;
        self.release_at = None;
        self.fade_at = None;
        self.fade_len = 0;
        self.fade_pos = 0;
        self.fading = false;
        self.amp = p.amp;
        self.amp_l = p.amp_l;
        self.amp_r = p.amp_r;
        self.env = Env::start(p.env);
        self.eng.motion = Motion {
            ipos: 0,
            frac: 0,
            pitch: p.pitch,
        };
        self.eng.stream = p.stream;
        self.eng.ring = Ring::ZERO;
        // Every prefiltered frame is made before it is read, so the buffer
        // needs no clearing.
        self.eng.pre.end = 0;
        self.eng.pre.band = 0;
        self.eng.pre.recheck = false;
    }

    /// Schedules a release `offset` frames into the next block. One-shots
    /// only note that it arrived.
    pub(crate) fn schedule_release(&mut self, offset: u64) {
        if !self.is_active() {
            return;
        }
        self.off = true;
        if !self.one_shot {
            self.release_at = Some(self.release_at.map_or(offset, |r| r.min(offset)));
        }
    }

    /// Schedules a fade of `len` frames, `offset` frames into the next block.
    /// A pending note that would fade before it starts is finished now.
    pub(crate) fn schedule_fade(&mut self, offset: u64, len: u64) {
        match self.phase {
            Phase::Pending if offset <= self.start_at => self.finish(),
            Phase::Pending | Phase::Playing => {
                if !self.fading && self.fade_at.is_none_or(|f| offset < f) {
                    self.fade_at = Some(offset);
                    self.fade_len = len;
                }
            }
            Phase::Empty | Phase::Finished => {}
        }
    }

    /// Glides the pitch over `frames` sounding frames.
    pub(crate) fn set_bend(&mut self, semitones: f64, frames: u64) {
        if self.is_active() {
            self.eng.motion.pitch.bend(semitones, frames);
            // A rising pitch may need a higher prefilter band.
            self.eng.pre.recheck = true;
        }
    }

    fn finish(&mut self) {
        self.phase = Phase::Finished;
        self.fading = false;
        self.release_at = None;
        self.fade_at = None;
    }

    fn begin_fade(&mut self) {
        if !self.fading {
            self.fading = true;
            self.fade_pos = 0;
            if self.fade_len == 0 {
                self.finish();
            }
        }
    }

    fn exhausted(&self) -> bool {
        self.eng
            .stream
            .end_w
            .is_some_and(|e| self.eng.motion.ipos >= e.saturating_add(END_REACH))
            || self.env.finished()
    }
}

impl<S: Source> Player<S> {
    /// Adds the next `l.len()` frames into `l` and `r`, firing events at
    /// their frames.
    pub(crate) fn render(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len()) as u64;
        if n == 0 {
            return;
        }
        let mut t = 0u64;
        while self.is_active() {
            if self.phase == Phase::Pending {
                if self.start_at >= n {
                    break;
                }
                t = t.max(self.start_at);
                self.phase = Phase::Playing;
            }
            if let Some(at) = self.release_at
                && at <= t
            {
                self.release_at = None;
                self.env.release();
            }
            if let Some(at) = self.fade_at
                && at <= t
            {
                self.fade_at = None;
                self.begin_fade();
                if !self.is_active() {
                    break;
                }
            }
            if t >= n {
                break;
            }
            let mut next = n;
            if let Some(at) = self.release_at {
                next = next.min(at);
            }
            if let Some(at) = self.fade_at {
                next = next.min(at);
            }
            let (a, b) = (t as usize, next as usize);
            if self.play(&mut l[a..b], &mut r[a..b]) {
                self.finish();
                break;
            }
            t = next;
        }
        self.start_at = self.start_at.saturating_sub(n);
        self.release_at = self.release_at.map(|x| x.saturating_sub(n));
        self.fade_at = self.fade_at.map(|x| x.saturating_sub(n));
    }

    /// Plays frames with no event inside. Returns whether the note finished.
    fn play(&mut self, l: &mut [f32], r: &mut [f32]) -> bool {
        let Some(source) = self.source.as_ref() else {
            return true;
        };
        let c0 = source.channel(0).unwrap_or(&[]);
        let c1 = if self.stereo {
            source.channel(1).unwrap_or(&[])
        } else {
            &[]
        };
        let total = l.len().min(r.len());
        let mut done = 0;
        while done < total {
            if self.exhausted() {
                return true;
            }
            let m = (total - done).min(CHUNK);
            let mut env = [0.0f32; CHUNK];
            let flat = self.env.render(&mut env[..m]);
            let src = Src {
                c0,
                c1,
                stereo: self.stereo,
                released: self.env.released(),
            };
            let lo = &mut l[done..done + m];
            let ro = &mut r[done..done + m];
            match flat {
                Some(e) if !self.fading => {
                    let g = Flat {
                        l: e * self.amp_l,
                        r: e * self.amp_r,
                    };
                    dispatch(&mut self.eng, self.stereo, self.interp, &src, lo, ro, &g);
                }
                _ => {
                    let mut g = Ramp {
                        l: [0.0; CHUNK],
                        r: [0.0; CHUNK],
                    };
                    let gains = g.l.iter_mut().zip(g.r.iter_mut()).zip(&env).take(m);
                    for (k, ((gl, gr), e)) in gains.enumerate() {
                        let f = if self.fading {
                            fade_gain(self.fade_pos + k as u64, self.fade_len)
                        } else {
                            1.0
                        };
                        let v = flat.unwrap_or(*e) * f;
                        *gl = v * self.amp_l;
                        *gr = v * self.amp_r;
                    }
                    dispatch(&mut self.eng, self.stereo, self.interp, &src, lo, ro, &g);
                }
            }
            if self.fading {
                self.fade_pos += m as u64;
            }
            done += m;
            if self.fading && self.fade_pos >= self.fade_len {
                return true;
            }
        }
        false
    }
}
