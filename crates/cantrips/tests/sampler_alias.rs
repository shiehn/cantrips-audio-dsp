//! Aliasing and imaging of the sinc interpolator, measured with a stepped
//! sine sweep and a DFT.
//!
//! **Method.** Each tone in the sweep is played through a voice, and
//! 16 384 output frames are windowed (4-term Blackman–Harris, sidelobes at
//! −92 dB) and transformed. The strongest bin must be the tone at its
//! expected pitch. Every bin more than 10 bins from it must be at least 80 dB
//! down.
//!
//! **The guarantee being tested.** It holds for tones below
//! 0.40 × min(sound rate, sound rate / step). The sweep goes up to 0.395 ×
//! that limit.
//!
//! **Step 2 is measured at 1.99.**
//! - At exactly 2, every image of a tone falls on the tone itself, where no
//!   DFT can see it.
//! - At 1.99 the nearest image lies 0.01 cycles per frame away, which is 164
//!   bins.

#![allow(clippy::needless_range_loop)]

mod sampler_util;

use std::f64::consts::TAU;

use cantrips::sampler::{Interpolation, Note, SamplerConfig, Voice, WithRate};
use sampler_util::{RATE, db, sine, start, voice_out};

/// DFT length in output frames.
const N: usize = 16_384;
/// Output frames skipped at the note's onset.
const SKIP: usize = 256;
/// Bins on each side of the tone left out of the measurement.
const GUARD: usize = 10;
/// Tones per sweep.
const TONES: usize = 16;

/// One playback condition.
struct Case {
    name: &'static str,
    /// The sound's sample rate.
    rate: f64,
    /// The played key, with the root at 60.
    key: f32,
    /// After 37 frames, bend back to step 1 with no glide. This leaves a
    /// fractional read position at a step of exactly 1.
    unity_bend: bool,
    /// The step once playing settles.
    step: f64,
}

/// An in-place radix-2 FFT. `re.len()` must be a power of two.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -TAU / len as f64;
        let half = len / 2;
        for first in (0..n).step_by(len) {
            for k in 0..half {
                let (s, c) = (angle * k as f64).sin_cos();
                let (a, b) = (first + k, first + k + half);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len *= 2;
    }
}

/// The 4-term Blackman–Harris window.
fn window(n: usize) -> f64 {
    let x = TAU * n as f64 / N as f64;
    0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
}

/// The strongest bin, and the strongest other bin in dB relative to it.
fn spectrum(signal: &[f32]) -> (usize, f64) {
    assert_eq!(signal.len(), N);
    let mut re: Vec<f64> = signal
        .iter()
        .enumerate()
        .map(|(n, &x)| f64::from(x) * window(n))
        .collect();
    let mut im = vec![0.0; N];
    fft(&mut re, &mut im);
    let power: Vec<f64> = (0..=N / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
    let (peak, &top) = power
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a non-empty spectrum");
    let worst = power
        .iter()
        .enumerate()
        .filter(|(k, _)| k.abs_diff(peak) > GUARD)
        .map(|(_, &p)| p)
        .fold(0.0, f64::max);
    (peak, db((worst / top).sqrt()))
}

/// Plays a sine of `cycles` per sound frame and returns the measured frames.
fn play(case: &Case, cycles: f64, interpolation: Interpolation) -> Vec<f32> {
    let frames = ((N + SKIP + 64) as f64 * case.step.max(1.0) * 1.1).ceil() as usize + 256;
    let wave = sine(frames, cycles, 0.5, 0.0);
    let mut v = Voice::new(RATE, SamplerConfig::DEFAULT);
    let note = Note {
        key: case.key,
        interpolation,
        ..Note::DEFAULT
    };
    start(
        &mut v,
        WithRate {
            source: &wave[..],
            rate: case.rate,
        },
        &note,
        0,
    );
    let mut out = Vec::with_capacity(N + SKIP);
    if case.unity_bend {
        let (l, _) = voice_out(&mut v, 37, 37);
        out.extend(l);
        v.set_bend(60.0 - case.key, 0.0);
    }
    let (l, _) = voice_out(&mut v, N + SKIP - out.len(), 128);
    out.extend(l);
    out.split_off(SKIP)
}

/// Sweeps tones up to 0.395 × the guaranteed limit. Returns the worst
/// spurious level and the tone where it occurred.
fn sweep(case: &Case, interpolation: Interpolation) -> (f64, f64) {
    let limit = 0.395 * (1.0 / case.step).min(1.0);
    let mut worst = (f64::NEG_INFINITY, 0.0);
    for k in 0..TONES {
        let cycles = limit * (0.03 + 0.97 * k as f64 / (TONES - 1) as f64);
        let out = play(case, cycles, interpolation);
        let (peak, spurious) = spectrum(&out);
        let expected = (cycles * case.step * N as f64).round() as usize;
        assert!(
            peak.abs_diff(expected) <= 2,
            "{}: tone {cycles:.4} peaks at bin {peak}, expected {expected}",
            case.name
        );
        println!(
            "{}: tone {cycles:.4} cycles/frame, worst {spurious:.1} dB",
            case.name
        );
        if spurious > worst.0 {
            worst = (spurious, cycles);
        }
    }
    worst
}

#[test]
fn sinc_aliasing_and_imaging_near_step_1_stay_below_minus_80_db() {
    let semitone = 2f64.powf(1.0 / 12.0);
    let cases = [
        Case {
            name: "step 1 with a fractional position",
            rate: 48_000.0,
            key: 61.0,
            unity_bend: true,
            step: 1.0,
        },
        Case {
            name: "one semitone down",
            rate: 48_000.0,
            key: 59.0,
            unity_bend: false,
            step: 1.0 / semitone,
        },
        Case {
            name: "one semitone up",
            rate: 48_000.0,
            key: 61.0,
            unity_bend: false,
            step: semitone,
        },
        Case {
            name: "44.1 kHz on 48 kHz",
            rate: 44_100.0,
            key: 60.0,
            unity_bend: false,
            step: 44_100.0 / 48_000.0,
        },
        Case {
            name: "an octave down",
            rate: 24_000.0,
            key: 60.0,
            unity_bend: false,
            step: 0.5,
        },
    ];
    for case in &cases {
        let (worst, at) = sweep(case, Interpolation::Sinc);
        assert!(
            worst <= -80.0,
            "{}: {worst:.1} dB at tone {at:.4}",
            case.name
        );
    }
}

#[test]
fn sinc_aliasing_at_step_2_stays_below_minus_80_db() {
    let cases = [
        Case {
            name: "step 1.5",
            rate: 72_000.0,
            key: 60.0,
            unity_bend: false,
            step: 1.5,
        },
        Case {
            name: "step 1.99",
            rate: 95_520.0,
            key: 60.0,
            unity_bend: false,
            step: 1.99,
        },
    ];
    for case in &cases {
        let (worst, at) = sweep(case, Interpolation::Sinc);
        assert!(
            worst <= -80.0,
            "{}: {worst:.1} dB at tone {at:.4}",
            case.name
        );
    }
}

#[test]
fn the_measure_sees_the_aliasing_of_linear_interpolation() {
    let case = Case {
        name: "linear at step 1.99",
        rate: 95_520.0,
        key: 60.0,
        unity_bend: false,
        step: 1.99,
    };
    let out = play(&case, 0.18, Interpolation::Linear);
    let (_, spurious) = spectrum(&out);
    // Linear interpolation passes the image at 0.82 at about −27 dB.
    assert!(spurious > -60.0, "{}: only {spurious:.1} dB", case.name);
}
