//! No clicks: the largest sample-to-sample step stays near what the sound
//! itself does, at every place the brief names.
//!
//! Each bound is made of two parts:
//!
//! - the sound's own largest step at the played pitch, with a margin;
//! - the steepest fade or envelope slope that applies there.
//!
//! A click would be a step near the sound's amplitude. One test checks that
//! the measure does see such a step.

#![allow(clippy::float_cmp)]

mod sampler_util;

use std::f64::consts::TAU;

use cantrips::sampler::{
    Allocation, CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, NoteId, Pool,
    Region, SamplerConfig, Voice,
};
use sampler_util::{RATE, dc, max_step, on, pool_out, sine, start, voice_out};

const DEFAULT: SamplerConfig = SamplerConfig::DEFAULT;
const METHODS: [Interpolation; 2] = [Interpolation::Sinc, Interpolation::Linear];

/// The largest step of a sine of `amp` at `cycles` per sound frame, played
/// at `step` sound frames per output frame.
fn slope(amp: f64, cycles: f64, step: f64) -> f32 {
    (amp * TAU * cycles * step) as f32
}

/// The step of a key, with the root at 60 and equal rates.
fn step_of(key: f32) -> f64 {
    2f64.powf((f64::from(key) - 60.0) / 12.0)
}

/// Asserts that no step of `x` (after `prev`) exceeds `bound`.
fn check(what: &str, prev: f32, x: &[f32], bound: f32) {
    let (d, at) = max_step(prev, x);
    assert!(
        d <= bound,
        "{what}: a step of {d} at frame {at}, bound {bound}"
    );
}

#[test]
fn a_start_at_an_offset_does_not_click() {
    let wave = sine(20_000, 0.01, 0.5, 0.0); // starts at a zero
    let flat = dc(20_000, 0.8); // starts at full level
    let attack = Envelope {
        attack_ms: 2.0,
        ..Envelope::GATE
    };
    for interpolation in METHODS {
        for key in [60.0f32, 65.0, 53.0] {
            for offset in [0usize, 37, 127, 128, 300] {
                let what = format!("{interpolation:?}, key {key}, offset {offset}");

                let mut v = Voice::new(RATE, DEFAULT);
                start(
                    &mut v,
                    &wave[..],
                    &Note {
                        key,
                        interpolation,
                        ..Note::DEFAULT
                    },
                    offset,
                );
                let (l, r) = voice_out(&mut v, 3_000, 128);
                assert!(
                    l[..offset].iter().chain(&r[..offset]).all(|&x| x == 0.0),
                    "{what}: sound before the offset"
                );
                let bound = 1.5 * slope(0.5, 0.01, step_of(key));
                check(&what, 0.0, &l, bound);
                check(&what, 0.0, &r, bound);

                // A sound that starts loud needs an attack. With one, the
                // start at the offset is a ramp.
                let mut v = Voice::new(RATE, DEFAULT);
                let note = Note {
                    key,
                    interpolation,
                    envelope: attack,
                    ..Note::DEFAULT
                };
                start(&mut v, &flat[..], &note, offset);
                let (l, _) = voice_out(&mut v, 3_000, 128);
                assert!(
                    l[offset] > 0.0 && l[offset] < 0.02,
                    "{what}: the attack starts at the offset"
                );
                check(&format!("{what}, 2 ms attack"), 0.0, &l, 3.0 * 0.8 / 96.0);
            }
        }
    }
}

#[test]
fn region_edges_inside_the_sound_do_not_click() {
    // At 0.01 cycles per frame, frame 1_025 is a peak and 10_025 is a peak.
    let wave = sine(20_000, 0.01, 0.5, 0.0);
    let regions = [
        Region {
            start: 1_025,
            end: None,
        },
        Region {
            start: 0,
            end: Some(10_025),
        },
        Region {
            start: 1_025,
            end: Some(5_050),
        },
        Region {
            start: 3_337,
            end: Some(9_999),
        },
    ];
    for interpolation in METHODS {
        for key in [60.0f32, 67.0, 48.0] {
            let step = step_of(key);
            for region in regions {
                let what = format!("{interpolation:?}, key {key}, {region:?}");
                let mut v = Voice::new(RATE, DEFAULT);
                start(
                    &mut v,
                    &wave[..],
                    &Note {
                        key,
                        interpolation,
                        region,
                        ..Note::DEFAULT
                    },
                    64,
                );
                let (l, _) = voice_out(&mut v, 25_000, 128);
                // The sine's own step, plus a 1 ms smoothstep (slope 1.5/49).
                let bound = 1.25 * slope(0.5, 0.01, step) + 0.5 * 1.6 / 48.0;
                check(&what, 0.0, &l, bound);
            }

            // Constant sound: only the edge fades can move the level.
            let flat = dc(20_000, 0.8);
            let region = Region {
                start: 1_000,
                end: Some(12_000),
            };
            let mut v = Voice::new(RATE, DEFAULT);
            start(
                &mut v,
                &flat[..],
                &Note {
                    key,
                    interpolation,
                    region,
                    ..Note::DEFAULT
                },
                64,
            );
            let (l, _) = voice_out(&mut v, 30_000, 128);
            assert!(
                l.iter().any(|&x| x > 0.79),
                "{interpolation:?}, key {key}: reaches full level"
            );
            assert_eq!(l[29_999], 0.0, "{interpolation:?}, key {key}: ends");
            check(
                &format!("{interpolation:?}, key {key}, constant"),
                0.0,
                &l,
                0.8 * 1.6 / 48.0 + 1e-4,
            );
        }
    }
}

#[test]
fn a_release_from_any_level_does_not_click() {
    let flat = dc(48_000, 1.0);
    for release_ms in [0.0f32, 30.0, 300.0] {
        let envelope = Envelope {
            attack_ms: 10.0,
            hold_ms: 5.0,
            decay_ms: 50.0,
            sustain: 0.5,
            release_ms,
        };
        // In the attack, at its end, in the hold, in the decay, in the sustain.
        for at in [1usize, 100, 479, 480, 600, 900, 3_000, 10_000] {
            let mut v = Voice::new(RATE, DEFAULT);
            start(
                &mut v,
                &flat[..],
                &Note {
                    envelope,
                    ..Note::DEFAULT
                },
                0,
            );
            v.release(at);
            let (l, _) = voice_out(&mut v, 30_000, 128);
            assert_eq!(l[29_999], 0.0, "release {release_ms} ms at {at}: ends");
            // The minimum ramp allows at most 1/48 of full scale per frame.
            check(
                &format!("release {release_ms} ms at frame {at}"),
                0.0,
                &l,
                1.0 / 48.0 + 1e-6,
            );
        }
    }

    // A pitched sine released near a peak, with an instant release.
    let wave = sine(96_000, 0.01, 0.5, 0.0);
    for interpolation in METHODS {
        for key in [60.0f32, 67.0] {
            let mut v = Voice::new(RATE, DEFAULT);
            start(
                &mut v,
                &wave[..],
                &Note {
                    key,
                    interpolation,
                    ..Note::DEFAULT
                },
                0,
            );
            v.release(2_025);
            let (l, _) = voice_out(&mut v, 3_000, 128);
            let bound = 1.2 * slope(0.5, 0.01, step_of(key)) + 0.5 / 48.0 + 1e-6;
            check(
                &format!("{interpolation:?}, key {key}, sine release"),
                0.0,
                &l,
                bound,
            );
        }
    }
}

#[test]
fn a_loop_join_with_a_crossfade_does_not_click() {
    let (amp, f) = (0.5, 0.01);
    let wave = sine(4_000, f, amp, 0.0);
    // 1_337 frames is 13.37 periods, so a plain jump lands at the wrong phase.
    let lp = |crossfade, shape| Loop {
        start: 1_000,
        end: 2_337,
        crossfade,
        shape,
        mode: LoopMode::WhileHeld,
    };
    for shape in [CrossfadeShape::EqualGain, CrossfadeShape::EqualPower] {
        for interpolation in METHODS {
            for key in [60.0f32, 65.0] {
                let what = format!("{shape:?}, {interpolation:?}, key {key}");
                let step = step_of(key);
                let note = Note {
                    key,
                    interpolation,
                    looping: Some(lp(200, shape)),
                    ..Note::DEFAULT
                };
                let mut v = Voice::new(RATE, DEFAULT);
                start(&mut v, &wave[..], &note, 0);
                let (l, _) = voice_out(&mut v, 20_000, 128);
                assert!(
                    l[19_000..].iter().any(|x| x.abs() > 0.4),
                    "{what}: still looping"
                );
                // The blend of two sines, up to √2 louder, plus the
                // crossfade's own slope (two gains, 1/201 per frame each).
                let bound = (step * (1.6 * amp * TAU * f + 4.0 * amp / 201.0)) as f32;
                check(&what, 0.0, &l, bound);
            }
        }
    }

    // Without a crossfade the same loop clicks, so the measure can see one.
    let mut v = Voice::new(RATE, DEFAULT);
    let note = Note {
        looping: Some(lp(0, CrossfadeShape::EqualGain)),
        ..Note::DEFAULT
    };
    start(&mut v, &wave[..], &note, 0);
    let (l, _) = voice_out(&mut v, 5_000, 128);
    assert!(
        max_step(0.0, &l).0 > 0.3,
        "a plain jump at the wrong phase is a click"
    );
}

#[test]
fn a_stolen_note_fades_instead_of_cutting() {
    let held = dc(96_000, 0.25);
    let soft = Envelope {
        attack_ms: 5.0,
        ..Envelope::GATE
    };
    // Two fades (0.25 · 1.5/241) and two attacks (0.25/240) at once, at most.
    let bound = 2.0 * 0.25 * 1.5 / 241.0 + 2.0 * 0.25 / 240.0 + 1e-4;
    for interpolation in METHODS {
        let note = Note {
            interpolation,
            key: 62.0,
            envelope: soft,
            ..Note::DEFAULT
        };
        let mut p = Pool::new(RATE, 2, DEFAULT);
        on(&mut p, 1, &held[..], &note, 0);
        on(&mut p, 2, &held[..], &note, 50);
        let (a, _) = pool_out(&mut p, 1_000, 128);
        check(&format!("{interpolation:?}, onsets"), 0.0, &a, bound);

        // The pool is full: note 1, the oldest, is stolen at frame 77.
        assert_eq!(
            on(&mut p, 3, &held[..], &note, 77),
            Allocation::Stolen(NoteId(1))
        );
        // A duplicate id steals note 2 at frame 500.
        assert_eq!(
            on(&mut p, 2, &held[..], &note, 500),
            Allocation::Stolen(NoteId(2))
        );
        let (b, r) = pool_out(&mut p, 2_000, 128);
        check(&format!("{interpolation:?}, steals"), a[999], &b, bound);
        assert_eq!(b, r);
        assert!(
            b[100] > 0.4,
            "{interpolation:?}: the stolen note is still fading"
        );
        assert!(
            (b[1_500] - 0.5).abs() < 1e-3,
            "{interpolation:?}: two notes remain"
        );
    }
}

#[test]
fn a_choke_fades_instead_of_cutting() {
    let open = dc(96_000, 0.5);
    let closed = dc(96_000, 0.25);
    let soft = Envelope {
        attack_ms: 5.0,
        ..Envelope::GATE
    };
    for interpolation in METHODS {
        let note = Note {
            interpolation,
            key: 63.0,
            choke: Some(4),
            envelope: soft,
            ..Note::DEFAULT
        };
        let mut p = Pool::new(RATE, 8, DEFAULT);
        on(&mut p, 1, &open[..], &note, 0);
        let (a, _) = pool_out(&mut p, 1_000, 128);
        on(&mut p, 2, &closed[..], &note, 333);
        let (b, _) = pool_out(&mut p, 1_000, 128);
        let bound = 0.5 * 1.5 / 241.0 + 0.25 / 240.0 + 1e-4;
        check(&format!("{interpolation:?}, choke"), a[999], &b, bound);
        assert!(!p.is_sounding(NoteId(1)));
        assert!(
            (b[999] - 0.25).abs() < 1e-3,
            "{interpolation:?}: only the closed note is left"
        );
    }
}

#[test]
fn all_sound_off_fades_every_note_without_a_click() {
    let held = dc(96_000, 0.1);
    let mut p = Pool::new(RATE, 8, DEFAULT);
    for id in 0..8u64 {
        let note = Note {
            key: 55.0 + 2.0 * id as f32,
            interpolation: METHODS[id as usize % 2],
            envelope: Envelope {
                attack_ms: 5.0,
                ..Envelope::GATE
            },
            ..Note::DEFAULT
        };
        on(&mut p, id, &held[..], &note, 10 * id as usize);
    }
    let (a, _) = pool_out(&mut p, 2_000, 128);
    assert!((a[1_999] - 0.8).abs() < 1e-3);
    p.all_sound_off();
    let (b, _) = pool_out(&mut p, 1_000, 128);
    check("all sound off", a[1_999], &b, 0.8 * 1.6 / 240.0 + 1e-4);
    assert!(b[240..].iter().all(|&x| x == 0.0));
    assert_eq!(p.active_voices(), 0);
}

#[test]
fn moving_the_pitch_does_not_click() {
    let (amp, f) = (0.5, 0.005);
    let wave = sine(60_000, f, amp, 0.0);
    // (bend, glide in ms, frames, the largest step in the segment)
    let segments = [
        (None, 0.0f32, 500usize, 1.0f64),
        (Some(12.0f32), 0.0, 500, 2.0),  // an instant octave up
        (Some(0.0), 30.0, 2_000, 2.0),   // a glide back
        (Some(24.0), 100.0, 6_000, 4.0), // a glide up two octaves
        (Some(-24.0), 0.0, 2_000, 4.0),  // an instant fall of four octaves
    ];
    for interpolation in METHODS {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            &wave[..],
            &Note {
                interpolation,
                ..Note::DEFAULT
            },
            0,
        );
        let mut prev = 0.0f32;
        for (k, (bend, glide, frames, top)) in segments.into_iter().enumerate() {
            if let Some(b) = bend {
                v.set_bend(b, glide);
            }
            let (l, _) = voice_out(&mut v, frames, 128);
            // The read position is continuous, so only the sine's slope at
            // the fastest step in the segment can show.
            check(
                &format!("{interpolation:?}, segment {k}"),
                prev,
                &l,
                1.1 * slope(amp, f, top),
            );
            prev = l[frames - 1];
        }
    }
}
