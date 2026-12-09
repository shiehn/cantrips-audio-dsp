//! Speed of the sampler, to be run by hand on the speed machine (Intel Core
//! i7-7700, 3.6 GHz, 4.2 GHz boost):
//!
//! ```text
//! cargo test --release --test sampler_speed -- --ignored --nocapture
//! ```
//!
//! **Setup.**
//! - 64 voices in one pool, 48 kHz output, 128-frame blocks.
//! - Each voice plays a stereo white-noise sound at its own region start, so
//!   the voices do not share cache lines.
//!
//! **"While the pitch moves".** Every 8 blocks, each note starts a 25 ms
//! glide between its base pitch and 0.1 semitone below it.
//! - Each glide outlasts the 8 blocks, so the pitch never stops moving.
//! - The step never exceeds the named value.
//! - The read position is never on a frame.
//!
//! **Measure.**
//! - The best of 7 runs of 2 s of output each, after 64 warm-up blocks.
//! - The time includes the `set_bend` calls and the whole of
//!   `Pool::process`: clearing, every voice, and mixing.
//!
//! **Budgets.**
//! - Linear: 4 ns.
//! - Sinc: 15 ns for steps up to 1, 81 ns at step 2.
//! - 64 sinc voices: at most 25 % of one core.

mod sampler_util;

use std::hint::black_box;
use std::time::{Duration, Instant};

use cantrips::sampler::{Interpolation, Note, NoteId, Pool, Region, SamplerConfig};
use sampler_util::{RATE, noise};

const VOICES: usize = 64;
const BLOCK: usize = 128;
const WARM: usize = 64;
const BLOCKS: usize = 750; // 2 s at 48 kHz
const SPACING: usize = 3_000;
const SOUND: usize = 420_000;
const RUNS: usize = 7;

struct Case {
    method: Interpolation,
    step: f64,
    moving: bool,
    budget_ns: f64,
}

/// The best time per voice and output frame, in ns.
fn ns_per_voice_frame(sound: [&[f32]; 2], case: &Case) -> f64 {
    let base = (12.0 * case.step.log2()) as f32;
    let mut best = f64::INFINITY;
    for _ in 0..RUNS {
        let mut pool: Pool<[&[f32]; 2]> = Pool::new(RATE, VOICES, SamplerConfig::DEFAULT);
        for k in 0..VOICES {
            let note = Note {
                key: 60.0 + base,
                interpolation: case.method,
                region: Region {
                    start: k * SPACING,
                    end: None,
                },
                ..Note::DEFAULT
            };
            let started = pool
                .note_on(NoteId(k as u64), sound, &note, 0)
                .expect("start");
            assert!(started.is_started());
        }
        let (mut l, mut r) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let mut sink = 0.0f32;
        let mut elapsed = Duration::ZERO;
        for b in 0..WARM + BLOCKS {
            let t = Instant::now();
            if case.moving && b % 8 == 0 {
                let bend = if (b / 8) % 2 == 0 { -0.1 } else { 0.0 };
                for k in 0..VOICES {
                    let _ = pool.set_bend(NoteId(k as u64), bend, 25.0);
                }
            }
            pool.process(&mut [&mut l[..], &mut r[..]])
                .expect("process");
            if b >= WARM {
                elapsed += t.elapsed();
            }
            sink += l[b % BLOCK] + r[(b * 7) % BLOCK];
        }
        black_box(sink);
        assert_eq!(
            pool.active_voices(),
            VOICES,
            "every voice sounded to the end"
        );
        let frames = (VOICES * BLOCKS * BLOCK) as f64;
        best = best.min(elapsed.as_secs_f64() * 1e9 / frames);
    }
    best
}

/// The share of one core that 64 voices at 48 kHz take, in percent.
fn core_share(ns: f64) -> f64 {
    ns * 1e-9 * VOICES as f64 * f64::from(RATE) * 100.0
}

#[test]
#[ignore = "a measurement: run by hand in release mode"]
fn speed_per_voice_and_frame() {
    if cfg!(debug_assertions) {
        println!("warning: not a release build, so these numbers mean nothing");
    }
    let left = noise(SOUND, 0.5, 1);
    let right = noise(SOUND, 0.5, 2);
    let sound = [&left[..], &right[..]];
    let case = |method, step, moving, budget_ns| Case {
        method,
        step,
        moving,
        budget_ns,
    };
    let cases = [
        case(Interpolation::Linear, 0.5, true, 4.0),
        case(Interpolation::Linear, 1.0, true, 4.0),
        case(Interpolation::Linear, 2.0, true, 4.0),
        case(Interpolation::Sinc, 0.5, true, 15.0),
        case(Interpolation::Sinc, 1.0, true, 15.0),
        case(Interpolation::Sinc, 2.0, true, 81.0),
        case(Interpolation::Sinc, 1.0, false, 15.0), // the bit-exact copy
    ];
    println!(
        "{:<7} {:>5} {:<7} {:>12} {:>8} {:>12}",
        "method", "step", "pitch", "ns/voice-fr", "budget", "64 voices"
    );
    let mut worst_sinc: f64 = 0.0;
    for c in &cases {
        let ns = ns_per_voice_frame(sound, c);
        if c.method == Interpolation::Sinc {
            worst_sinc = worst_sinc.max(ns);
        }
        println!(
            "{:<7} {:>5} {:<7} {:>12.2} {:>8.1} {:>11.1}% {}",
            format!("{:?}", c.method),
            c.step,
            if c.moving { "moving" } else { "still" },
            ns,
            c.budget_ns,
            core_share(ns),
            if ns <= c.budget_ns { "ok" } else { "OVER" }
        );
    }
    let share = core_share(worst_sinc);
    println!(
        "64 sinc voices, worst case: {share:.1}% of one core (budget 25%) {}",
        if share <= 25.0 { "ok" } else { "OVER" }
    );
}
