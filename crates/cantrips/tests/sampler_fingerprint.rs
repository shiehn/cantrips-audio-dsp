//! A fingerprint of the sampler's output bits, for `portable-math` builds.
//!
//! **What it plays.** A fixed scenario at two output rates, 48 kHz and
//! 44.1 kHz, in 128-frame blocks:
//!
//! - both interpolation methods;
//! - steps from about 0.25 to above 2, sound rates of 44.1, 48 and 96 kHz;
//! - a looped stereo note with an equal-power crossfade and the full envelope;
//! - glides and an instant bend, region edges, pan and gain;
//! - a choke group, a one-shot and a duplicate id;
//! - all notes off and all sound off.
//!
//! **What it computes.** It hashes every output sample with 64-bit FNV-1a.
//! Both zeros hash the same. The test sounds come from basic arithmetic
//! only (a generator and a "magic circle" oscillator), not from `std` maths
//! functions, so they are the same bits everywhere too.
//!
//! **Recording the value.** Run
//! `cargo test --features portable-math --test sampler_fingerprint -- --nocapture`
//! on one machine. Write the printed value into [`EXPECTED`]. Every platform
//! must then print the same value.

#![cfg(feature = "portable-math")]
#![allow(clippy::float_cmp)]

mod sampler_util;

use cantrips::sampler::{
    CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, NoteId, Pool, Region,
    SamplerConfig, Source, VelocityCurve,
};
use sampler_util::{noise, on};

/// The recorded fingerprint. `None` until it is recorded.
const EXPECTED: Option<u64> = Some(0x72f28f33eb565168);

const BLOCK: usize = 128;
const BLOCKS: usize = 190;

/// A sound of one or two channels with an optional rate.
struct Snd {
    chans: Vec<Vec<f32>>,
    rate: Option<f64>,
}

impl Source for Snd {
    fn channel_count(&self) -> usize {
        self.chans.len()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.chans.get(index).map(Vec::as_slice)
    }
    fn rate(&self) -> Option<f64> {
        self.rate
    }
}

/// A sine from basic arithmetic only: x += e·y; y −= e·x.
fn osc(frames: usize, e: f32, amp: f32) -> Vec<f32> {
    let (mut x, mut y) = (0.0f32, amp);
    (0..frames)
        .map(|_| {
            x += e * y;
            y -= e * x;
            x
        })
        .collect()
}

fn sounds() -> [Snd; 3] {
    [
        Snd {
            chans: vec![noise(60_000, 0.4, 11), osc(60_000, 0.031, 0.5)],
            rate: Some(44_100.0),
        },
        Snd {
            chans: vec![osc(40_000, 0.02, 0.6)],
            rate: None,
        },
        Snd {
            chans: vec![noise(120_000, 0.3, 12)],
            rate: Some(96_000.0),
        },
    ]
}

/// Plays the scenario at `rate` and returns both output channels.
fn scenario(rate: u32, sounds: &[Snd; 3]) -> (Vec<f32>, Vec<f32>) {
    let [a, b, c] = sounds;
    let pad = Note {
        key: 48.0,
        velocity: 0.9,
        velocity_curve: VelocityCurve::Square,
        envelope: Envelope {
            attack_ms: 20.0,
            hold_ms: 5.0,
            decay_ms: 80.0,
            sustain: 0.6,
            release_ms: 120.0,
        },
        looping: Some(Loop {
            start: 8_000,
            end: 20_000,
            crossfade: 600,
            shape: CrossfadeShape::EqualPower,
            mode: LoopMode::Always,
        }),
        ..Note::DEFAULT
    };
    let pluck = Note {
        cents: 37.0,
        interpolation: Interpolation::Linear,
        pan: -0.7,
        envelope: Envelope {
            release_ms: 60.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let bright = Note {
        region: Region {
            start: 1_000,
            end: Some(100_000),
        },
        pan: 0.4,
        gain: 1.7,
        envelope: Envelope {
            attack_ms: 1.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let hat = Note {
        key: 67.0,
        velocity: 0.6,
        velocity_curve: VelocityCurve::Linear,
        choke: Some(2),
        one_shot: true,
        ..Note::DEFAULT
    };
    let closed = Note {
        key: 70.0,
        gain: 0.8,
        choke: Some(2),
        interpolation: Interpolation::Linear,
        region: Region {
            start: 500,
            end: Some(20_000),
        },
        ..Note::DEFAULT
    };

    let mut pool: Pool<&Snd> = Pool::new(rate, 8, SamplerConfig::DEFAULT);
    let (mut l, mut r) = (vec![0.0f32; BLOCKS * BLOCK], vec![0.0f32; BLOCKS * BLOCK]);
    for (k, (lc, rc)) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)).enumerate() {
        match k {
            0 => {
                on(&mut pool, 1, a, &pad, 0);
                on(&mut pool, 2, b, &pluck, 50);
                on(&mut pool, 3, c, &bright, 0);
                on(&mut pool, 4, b, &hat, 90);
                assert!(pool.set_bend(NoteId(1), 7.0, 150.0));
            }
            40 => {
                on(&mut pool, 5, b, &closed, 33); // chokes note 4
                assert!(pool.note_off(NoteId(2), 100));
            }
            80 => assert!(pool.set_bend(NoteId(3), -24.0, 0.0)),
            100 => pool.all_notes_off(),
            150 => {
                on(&mut pool, 1, a, &Note { key: 72.0, ..pad }, 77);
            }
            170 => pool.all_sound_off(),
            _ => {}
        }
        pool.process(&mut [lc, rc]).expect("process");
    }
    (l, r)
}

/// 64-bit FNV-1a over the bits of a sample, with both zeros as +0.
fn fnv(hash: &mut u64, x: f32) {
    let bits = if x == 0.0 { 0 } else { x.to_bits() };
    for byte in bits.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fingerprint(sounds: &[Snd; 3]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for rate in [48_000u32, 44_100] {
        let (l, r) = scenario(rate, sounds);
        assert!(
            l.iter().chain(&r).all(|x| x.is_finite()),
            "rate {rate}: not finite"
        );
        assert!(
            l.iter().chain(&r).any(|x| x.abs() > 0.05),
            "rate {rate}: silent"
        );
        let mut part = 0xcbf2_9ce4_8422_2325u64;
        for (x, y) in l.iter().zip(&r) {
            fnv(&mut hash, *x);
            fnv(&mut hash, *y);
            fnv(&mut part, *x);
            fnv(&mut part, *y);
        }
        println!("rate {rate}: 0x{part:016x}");
    }
    hash
}

#[test]
fn output_bits_match_the_recorded_fingerprint() {
    let sounds = sounds();
    let hash = fingerprint(&sounds);
    assert_eq!(fingerprint(&sounds), hash, "two runs on one machine differ");
    println!("sampler fingerprint: 0x{hash:016x}");
    match EXPECTED {
        Some(want) => assert_eq!(
            hash, want,
            "the output bits differ from the recorded fingerprint 0x{want:016x}"
        ),
        None => println!("no fingerprint recorded yet: set EXPECTED to Some(0x{hash:016x})"),
    }
}
