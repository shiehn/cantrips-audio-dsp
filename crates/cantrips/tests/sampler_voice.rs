//! Voice tests: the bit-exact path, bad samples, pitch, the envelope,
//! velocity, gain and pan, loops, one-shots, errors, bad settings,
//! retriggers, velocity 0, parking and memory.

#![allow(clippy::float_cmp, clippy::needless_range_loop)]

mod sampler_util;

use cantrips::sampler::{
    Allocation, CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, NoteOn, PARKING,
    Pool, Region, SamplerConfig, SamplerError, Source, VelocityCurve, Voice, VoiceState, WithRate,
};
use sampler_util::{
    RATE, Tracked, count, counter, dc, leak, max_step, noise, random_normals, sine, start,
    voice_out,
};

const DEFAULT: SamplerConfig = SamplerConfig::DEFAULT;

#[test]
fn unity_playback_copies_the_sound_bit_for_bit() {
    let mono = random_normals(5_000, 1);
    let stereo = [random_normals(5_000, 2), random_normals(5_000, 3)];
    for interpolation in [Interpolation::Sinc, Interpolation::Linear] {
        let note = Note {
            interpolation,
            ..Note::DEFAULT
        };

        let mut v = Voice::new(RATE, DEFAULT);
        start(&mut v, &mono[..], &note, 13);
        let (l, r) = voice_out(&mut v, 5_300, 100);
        assert!(l[..13].iter().chain(&r[..13]).all(|&x| x == 0.0));
        for (i, s) in mono.iter().enumerate() {
            assert_eq!(l[13 + i].to_bits(), s.to_bits(), "mono left, frame {i}");
            assert_eq!(r[13 + i].to_bits(), s.to_bits(), "mono right, frame {i}");
        }
        assert_eq!(v.state(), VoiceState::Idle, "the end is reported");

        let mut v = Voice::new(RATE, DEFAULT);
        start(&mut v, &stereo, &note, 13);
        let (l, r) = voice_out(&mut v, 5_300, 100);
        for i in 0..5_000 {
            assert_eq!(
                l[13 + i].to_bits(),
                stereo[0][i].to_bits(),
                "stereo left, frame {i}"
            );
            assert_eq!(
                r[13 + i].to_bits(),
                stereo[1][i].to_bits(),
                "stereo right, frame {i}"
            );
        }
        assert_eq!(v.state(), VoiceState::Idle);
    }
}

#[test]
fn bad_samples_count_as_zero_and_leave_no_trace() {
    let sub = f32::from_bits(0x0000_1234);
    let spots = [
        (100, f32::NAN),
        (101, f32::INFINITY),
        (102, f32::NEG_INFINITY),
        (103, sub),
        (104, -sub),
        (105, f32::from_bits(1)),
    ];

    // Unity: the bad frames become 0 and every other frame passes exactly.
    let mut bad = random_normals(2_000, 6);
    for &(i, x) in &spots {
        bad[i] = x;
    }
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &bad[..], &Note::DEFAULT, 0);
    let (l, _) = voice_out(&mut v, 2_100, 128);
    for i in 0..2_000 {
        if spots.iter().any(|&(k, _)| k == i) {
            assert_eq!(l[i], 0.0, "frame {i}");
        } else {
            assert_eq!(l[i].to_bits(), bad[i].to_bits(), "frame {i}");
        }
    }

    // Pitched: the output is exactly that of the sound with zeros in place.
    let mut noisy = noise(4_000, 0.9, 7);
    let mut zeroed = noisy.clone();
    for &(i, x) in &spots {
        noisy[i] = x;
        zeroed[i] = 0.0;
    }
    for interpolation in [Interpolation::Sinc, Interpolation::Linear] {
        for key in [55.0, 61.0, 72.0, 80.0] {
            let note = Note {
                key,
                interpolation,
                ..Note::DEFAULT
            };
            let mut a = Voice::new(RATE, DEFAULT);
            let mut b = Voice::new(RATE, DEFAULT);
            start(&mut a, &noisy[..], &note, 0);
            start(&mut b, &zeroed[..], &note, 0);
            let (al, ar) = voice_out(&mut a, 3_000, 128);
            let (bl, _) = voice_out(&mut b, 3_000, 128);
            for n in 0..3_000 {
                assert!(al[n].is_finite(), "{interpolation:?} key {key} frame {n}");
                assert_eq!(
                    al[n].to_bits(),
                    bl[n].to_bits(),
                    "{interpolation:?} key {key} frame {n}"
                );
                assert_eq!(
                    al[n].to_bits(),
                    ar[n].to_bits(),
                    "a mono sound plays equally on both outputs"
                );
            }
        }
    }
}

#[test]
fn the_sound_rate_sets_the_step() {
    let ramp: Vec<f32> = (0..20_000).map(|i| i as f32 * 1e-4).collect();
    let note = Note {
        interpolation: Interpolation::Linear,
        ..Note::DEFAULT
    };
    for (rate, k) in [
        (96_000.0, 2usize),
        (1.0e6, 4), // clamped to 192 kHz
        (f64::NAN, 1),
        (f64::INFINITY, 1),
        (48_000.0, 1),
    ] {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            WithRate {
                source: &ramp[..],
                rate,
            },
            &note,
            0,
        );
        let (l, _) = voice_out(&mut v, 4_000, 128);
        for n in 0..4_000 {
            assert_eq!(
                l[n].to_bits(),
                ramp[k * n].to_bits(),
                "rate {rate}, frame {n}"
            );
        }
    }
}

#[test]
fn pitch_reaches_four_octaves_each_way_and_clamps_at_five() {
    let ramp: Vec<f32> = (0..40_000).map(|i| i as f32 * 1e-4).collect();
    for (key, step) in [
        (108.0f32, 16.0f64),
        (12.0, 1.0 / 16.0),
        (200.0, 32.0),
        (-100.0, 1.0 / 32.0),
    ] {
        let note = Note {
            key,
            interpolation: Interpolation::Linear,
            ..Note::DEFAULT
        };
        let mut v = Voice::new(RATE, DEFAULT);
        start(&mut v, &ramp[..], &note, 0);
        let (l, _) = voice_out(&mut v, 1_000, 128);
        for n in 0..1_000 {
            let want = n as f64 * step * 1e-4;
            assert!(
                (f64::from(l[n]) - want).abs() < 2e-6,
                "key {key}, frame {n}: {} vs {want}",
                l[n]
            );
        }
    }
    // Sinc stays bounded at the extremes.
    let sound = noise(40_000, 0.5, 3);
    for key in [108.0, 12.0, 200.0] {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            &sound[..],
            &Note {
                key,
                ..Note::DEFAULT
            },
            0,
        );
        let (l, _) = voice_out(&mut v, 1_000, 128);
        assert!(
            l.iter().all(|x| x.is_finite() && x.abs() < 1.0),
            "key {key}"
        );
    }
}

#[test]
fn a_glide_moves_the_step_smoothly_without_zipper() {
    // A ramp read with linear interpolation: the first difference of the
    // output is the step × 1e-4, and its change per frame is the glide.
    let sound: Vec<f32> = (0..4_000).map(|i| (i as f32 - 600.0) * 1e-4).collect();
    let mut v = Voice::new(RATE, DEFAULT);
    start(
        &mut v,
        &sound[..],
        &Note {
            interpolation: Interpolation::Linear,
            ..Note::DEFAULT
        },
        0,
    );
    v.set_bend(12.0, 10.0); // one octave over 480 frames
    let (l, _) = voice_out(&mut v, 1_000, 64);
    let d: Vec<f64> = l
        .windows(2)
        .map(|w| f64::from(w[1]) - f64::from(w[0]))
        .collect();
    let q = 2f64.powf(1.0 / 480.0);
    let bound = 2.0 * (q - 1.0) * 1e-4 + 6e-8;
    for k in 1..d.len() {
        let change = d[k] - d[k - 1];
        assert!(
            change.abs() <= bound,
            "frame {k}: the step changed by {change}"
        );
        assert!(change > -6e-8, "frame {k}: a rising glide fell");
    }
    assert!((d[0] - 1e-4).abs() < 1e-7, "starts at step 1");
    assert!((d[700] - 2e-4).abs() < 1e-7, "ends at step 2");

    // A NaN bend is ignored.
    let mut a = Voice::new(RATE, DEFAULT);
    let mut b = Voice::new(RATE, DEFAULT);
    start(&mut a, &sound[..], &Note::DEFAULT, 0);
    start(&mut b, &sound[..], &Note::DEFAULT, 0);
    a.set_bend(f32::NAN, 5.0);
    assert_eq!(voice_out(&mut a, 500, 64), voice_out(&mut b, 500, 64));
}

#[test]
fn milliseconds_mean_the_same_at_every_rate() {
    for (asked, rate) in [
        (8_000u32, 8_000usize),
        (44_100, 44_100),
        (96_000, 96_000),
        (192_000, 192_000),
        (1_000, 8_000),
        (1_000_000, 192_000),
    ] {
        let attack = rate / 100; // 10 ms
        let sound = dc(3 * attack, 1.0);
        let mut v = Voice::new(asked, DEFAULT);
        let note = Note {
            envelope: Envelope {
                attack_ms: 10.0,
                ..Envelope::GATE
            },
            ..Note::DEFAULT
        };
        start(&mut v, &sound[..], &note, 0);
        let (l, _) = voice_out(&mut v, 2 * attack, 128);
        for k in [0, attack / 4, attack / 2, attack - 2] {
            let want = (k + 1) as f32 / attack as f32;
            assert!(
                (l[k] - want).abs() < 1e-5,
                "rate {asked}, frame {k}: {} vs {want}",
                l[k]
            );
        }
        assert_eq!(l[attack - 1], 1.0, "rate {asked}");
    }
}

#[test]
fn velocity_curves_set_the_level() {
    let sound = dc(1_000, 1.0);
    for (curve, want) in [
        (VelocityCurve::Linear, 0.5),
        (VelocityCurve::Square, 0.25),
        (VelocityCurve::Fixed, 1.0),
    ] {
        let mut v = Voice::new(RATE, DEFAULT);
        let note = Note {
            velocity: 0.5,
            velocity_curve: curve,
            ..Note::DEFAULT
        };
        start(&mut v, &sound[..], &note, 0);
        let (l, r) = voice_out(&mut v, 64, 64);
        assert_eq!((l[10], r[10]), (want, want), "{curve:?}");
    }
    assert_eq!(VelocityCurve::Square.gain(0.5), 0.25);
    assert_eq!(VelocityCurve::Square.gain(f32::NAN), 1.0);
    assert_eq!(VelocityCurve::Linear.gain(3.0), 1.0);
    assert_eq!(VelocityCurve::Linear.gain(-1.0), 0.0);
    assert_eq!(VelocityCurve::Fixed.gain(0.1), 1.0);
}

#[test]
fn mix_adds_and_level_reads_the_gain() {
    let sound = dc(1_000, 0.25);
    let mut v = Voice::new(RATE, DEFAULT);
    let note = Note {
        velocity: 0.5,
        velocity_curve: VelocityCurve::Linear,
        gain: 2.0,
        ..Note::DEFAULT
    };
    start(&mut v, &sound[..], &note, 0);
    let (mut l, mut r) = ([1.0f32; 64], [1.0f32; 64]);
    v.mix(&mut [&mut l[..], &mut r[..]]).expect("mix");
    assert!(l.iter().chain(&r).all(|&x| x == 1.25));
    assert_eq!(v.level(), 1.0);
    assert_eq!(v.state(), VoiceState::Held);
}

#[test]
fn attack_is_linear_and_a_zero_attack_is_instant() {
    let sound = dc(10_000, 1.0);
    let note = Note {
        envelope: Envelope {
            attack_ms: 10.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &note, 0);
    let (l, _) = voice_out(&mut v, 2_000, 128);
    for k in 0..479 {
        let want = (k + 1) as f32 / 480.0;
        assert!((l[k] - want).abs() < 1e-6, "frame {k}");
    }
    assert!(l[478] < 1.0);
    assert!(l[479..].iter().all(|&x| x == 1.0));

    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &Note::DEFAULT, 5);
    let (l, _) = voice_out(&mut v, 64, 64);
    assert_eq!(l[4], 0.0);
    assert_eq!(l[5], 1.0, "an attack of 0 is instant");
}

#[test]
fn hold_decay_and_sustain_have_their_shapes() {
    let sound = dc(20_000, 1.0);
    let note = Note {
        envelope: Envelope {
            attack_ms: 0.0,
            hold_ms: 10.0,
            decay_ms: 100.0,
            sustain: 0.25,
            release_ms: 0.0,
        },
        ..Note::DEFAULT
    };
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &note, 0);
    let (l, _) = voice_out(&mut v, 8_000, 128);
    assert!(l[..480].iter().all(|&x| x == 1.0), "hold");
    assert!(l[480] < 1.0, "decay starts after the hold");
    let c = 10f64.powf(-4.0 / 4_800.0);
    for j in [0usize, 1_199, 2_399, 4_798, 4_799] {
        let want = 0.25 + 0.75 * c.powi(j as i32 + 1);
        assert!(
            (f64::from(l[480 + j]) - want).abs() < 1e-5,
            "decay frame {j}"
        );
    }
    // 80 dB of the distance over the decay time, then exactly the sustain.
    assert!(l[5_280..].iter().all(|&x| x == 0.25));
}

#[test]
fn release_starts_from_the_current_level_and_the_voice_ends() {
    let sound = dc(20_000, 1.0);
    let note = Note {
        envelope: Envelope {
            sustain: 0.5,
            release_ms: 100.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &note, 0);
    v.release(1_000); // carried over several blocks
    let (l, _) = voice_out(&mut v, 7_000, 128);
    assert_eq!(l[999], 0.5);
    let c = 10f64.powf(-4.0 / 4_800.0);
    for j in [0usize, 2_399, 4_799] {
        let want = 0.5 * c.powi(j as i32 + 1);
        assert!(
            (f64::from(l[1_000 + j]) - want).abs() < 1e-6,
            "release frame {j}"
        );
    }
    assert!(l[5_800..].iter().all(|&x| x == 0.0));
    assert_eq!(v.state(), VoiceState::Idle);
}

#[test]
fn a_release_during_the_attack_does_not_jump() {
    let sound = dc(20_000, 1.0);
    let note = Note {
        envelope: Envelope {
            attack_ms: 10.0,
            release_ms: 200.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &note, 0);
    v.release(100);
    let (l, _) = voice_out(&mut v, 2_000, 128);
    assert!((l[99] - 100.0 / 480.0).abs() < 1e-6);
    assert!(l[100] < l[99] && l[100] > 0.99 * l[99]);
    assert!(max_step(0.0, &l).0 <= 1.0 / 480.0 + 1e-6);
}

#[test]
fn the_minimum_ramp_limits_an_instant_release() {
    let sound = dc(10_000, 0.8);
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &Note::DEFAULT, 0);
    v.release(500);
    let (l, _) = voice_out(&mut v, 1_000, 128);
    assert_eq!(l[499], 0.8);
    for k in 0..48 {
        let want = 0.8 * (1.0 - (k + 1) as f32 / 48.0);
        assert!((l[500 + k] - want).abs() < 1e-6, "frame {k}");
    }
    assert!(l[548..].iter().all(|&x| x == 0.0));
    assert!(max_step(l[0], &l[1..]).0 <= 0.8 / 48.0 + 1e-6);

    // A minimum ramp of 0 allows a cut.
    let mut v = Voice::new(
        RATE,
        SamplerConfig {
            min_ramp_ms: 0.0,
            ..DEFAULT
        },
    );
    start(&mut v, &sound[..], &Note::DEFAULT, 0);
    v.release(500);
    let (l, _) = voice_out(&mut v, 1_000, 128);
    assert_eq!(l[499], 0.8);
    assert_eq!(l[500], 0.0);
}

#[test]
fn pan_and_gain_follow_the_law() {
    let mono = dc(1_000, 0.5);
    let mono_cases = [
        (-0.5f32, 1.0f32, 0.5f32, 0.25f32),
        (0.5, 1.0, 0.25, 0.5),
        (1.0, 1.0, 0.0, 0.5),
        (-1.0, 1.0, 0.5, 0.0),
        (3.0, 1.0, 0.0, 0.5),
        (f32::NAN, 1.0, 0.5, 0.5),
        (0.0, 2.0, 1.0, 1.0),
        (0.0, 10.0, 2.0, 2.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, f32::NAN, 0.5, 0.5),
        (-0.0, 1.0, 0.5, 0.5),
    ];
    for (pan, gain, want_l, want_r) in mono_cases {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            &mono[..],
            &Note {
                pan,
                gain,
                ..Note::DEFAULT
            },
            0,
        );
        let (l, r) = voice_out(&mut v, 64, 64);
        assert_eq!(
            (l[10], r[10]),
            (want_l, want_r),
            "mono, pan {pan}, gain {gain}"
        );
    }

    let stereo = [dc(1_000, 0.5), dc(1_000, 0.25)];
    for (pan, want_l, want_r) in [
        (0.5f32, 0.25f32, 0.25f32),
        (-0.5, 0.5, 0.125),
        (0.0, 0.5, 0.25),
    ] {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            &stereo,
            &Note {
                pan,
                ..Note::DEFAULT
            },
            0,
        );
        let (l, r) = voice_out(&mut v, 64, 64);
        assert_eq!((l[10], r[10]), (want_l, want_r), "stereo, pan {pan}");
    }

    // Pan 0 keeps the copy bit-exact.
    let sound = random_normals(1_000, 8);
    let mut v = Voice::new(RATE, DEFAULT);
    start(
        &mut v,
        &sound[..],
        &Note {
            pan: 0.0,
            ..Note::DEFAULT
        },
        0,
    );
    let (l, r) = voice_out(&mut v, 1_000, 128);
    for i in 0..1_000 {
        assert_eq!(l[i].to_bits(), sound[i].to_bits());
        assert_eq!(r[i].to_bits(), sound[i].to_bits());
    }
}

#[test]
fn loops_run_while_held_or_always() {
    let sound = dc(4_000, 0.5);
    for mode in [LoopMode::WhileHeld, LoopMode::Always] {
        let note = Note {
            envelope: Envelope {
                release_ms: 1_000.0,
                ..Envelope::GATE
            },
            looping: Some(Loop {
                start: 1_000,
                end: 2_000,
                crossfade: 100,
                shape: CrossfadeShape::EqualPower,
                mode,
            }),
            ..Note::DEFAULT
        };
        let mut v = Voice::new(RATE, DEFAULT);
        start(&mut v, &sound[..], &note, 0);
        let (l, _) = voice_out(&mut v, 20_000, 128);
        assert!(
            l[19_999] > 0.4,
            "{mode:?}: the loop keeps a 4000-frame sound going"
        );
        assert_eq!(v.state(), VoiceState::Held);
        v.release(0);
        let (l, _) = voice_out(&mut v, 6_000, 128);
        match mode {
            LoopMode::WhileHeld => {
                assert_eq!(v.state(), VoiceState::Idle, "plays on to the end and stops");
                assert_eq!(l[5_999], 0.0);
            }
            LoopMode::Always => {
                assert_eq!(
                    v.state(),
                    VoiceState::Releasing,
                    "still looping in the release"
                );
                assert!(l[5_999] > 0.05);
            }
        }
    }
}

#[test]
fn a_one_shot_ignores_release_and_loop() {
    let sound = dc(3_000, 0.5);
    let note = Note {
        one_shot: true,
        looping: Some(Loop {
            start: 1_000,
            end: 2_000,
            crossfade: 0,
            shape: CrossfadeShape::EqualGain,
            mode: LoopMode::Always,
        }),
        ..Note::DEFAULT
    };
    let mut v = Voice::new(RATE, DEFAULT);
    start(&mut v, &sound[..], &note, 0);
    v.release(100);
    let (first, _) = voice_out(&mut v, 1_000, 128);
    assert_eq!(v.state(), VoiceState::Releasing);
    let (rest, _) = voice_out(&mut v, 3_000, 128);
    let l: Vec<f32> = first.into_iter().chain(rest).collect();
    assert!(l[..3_000].iter().all(|&x| x == 0.5));
    assert!(l[3_000..].iter().all(|&x| x == 0.0));
    assert_eq!(v.state(), VoiceState::Idle);
}

#[test]
fn sinc_is_accurate_where_linear_is_not() {
    let f = 0.05;
    let sound = sine(20_000, f, 0.5, 0.0);
    let step = 2f64.powf(1.0 / 12.0);
    let mut worst = [0.0f64; 2];
    for (slot, interpolation) in [Interpolation::Sinc, Interpolation::Linear]
        .into_iter()
        .enumerate()
    {
        let mut v = Voice::new(RATE, DEFAULT);
        start(
            &mut v,
            &sound[..],
            &Note {
                key: 61.0,
                interpolation,
                ..Note::DEFAULT
            },
            0,
        );
        let (l, _) = voice_out(&mut v, 2_000, 128);
        for n in 64..2_000 {
            let ideal = 0.5 * (std::f64::consts::TAU * f * n as f64 * step).sin();
            worst[slot] = worst[slot].max((f64::from(l[n]) - ideal).abs());
        }
    }
    assert!(worst[0] < 2e-4, "sinc error {}", worst[0]);
    assert!(worst[1] > 2e-3, "linear error {}", worst[1]);
}

struct Channels(usize, Vec<f32>);

impl Source for Channels {
    fn channel_count(&self) -> usize {
        self.0
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (index < self.0).then_some(self.1.as_slice())
    }
}

#[test]
fn errors_hand_the_source_back_and_change_nothing() {
    let empty: Vec<f32> = Vec::new();
    let sound = noise(4_000, 0.5, 9);
    let note = Note {
        key: 62.0,
        ..Note::DEFAULT
    };
    let mut a = Voice::new(RATE, DEFAULT);
    let mut b = Voice::new(RATE, DEFAULT);
    start(&mut a, &sound[..], &note, 3);
    start(&mut b, &sound[..], &note, 3);
    assert_eq!(voice_out(&mut a, 100, 100), voice_out(&mut b, 100, 100));

    // Output errors leave the outputs and the voice alone.
    let mut one = [7.0f32; 16];
    let (mut x, mut y, mut z) = ([7.0f32; 16], [7.0f32; 16], [7.0f32; 16]);
    let mut short = [7.0f32; 15];
    let count_err = |found| Err(SamplerError::ChannelCount { expected: 2, found });
    assert_eq!(a.process(&mut [&mut one[..]]), count_err(1));
    assert_eq!(a.mix(&mut [&mut one[..]]), count_err(1));
    assert_eq!(
        a.process(&mut [&mut x[..], &mut y[..], &mut z[..]]),
        count_err(3)
    );
    assert_eq!(a.process(&mut []), count_err(0));
    assert_eq!(
        a.process(&mut [&mut x[..], &mut short[..]]),
        Err(SamplerError::UnevenLengths)
    );
    assert_eq!(
        a.mix(&mut [&mut x[..], &mut short[..]]),
        Err(SamplerError::UnevenLengths)
    );
    assert!(
        one.iter()
            .chain(&x)
            .chain(&y)
            .chain(&z)
            .chain(&short)
            .all(|&s| s == 7.0)
    );

    // A block of 0 frames is fine and changes nothing.
    let (mut e0, mut e1) = ([0.0f32; 0], [0.0f32; 0]);
    assert_eq!(a.process(&mut [&mut e0[..], &mut e1[..]]), Ok(()));

    // Bad regions on a busy voice.
    for region in [
        Region {
            start: 100,
            end: Some(100),
        },
        Region {
            start: 9_000,
            end: None,
        },
        Region {
            start: 300,
            end: Some(200),
        },
    ] {
        let Err(rejected) = a.start(&sound[..], &Note { region, ..note }, 0) else {
            panic!("{region:?} was accepted");
        };
        assert_eq!(rejected.error, SamplerError::EmptyRegion);
        assert!(std::ptr::eq(rejected.source, &sound[..]));
    }
    let Err(rejected) = a.start(&empty[..], &note, 0) else {
        panic!("an empty sound was accepted");
    };
    assert_eq!(rejected.error, SamplerError::EmptyRegion);

    // The voice that saw every bad call matches the one that saw none.
    let (al, ar) = voice_out(&mut a, 3_000, 128);
    let (bl, br) = voice_out(&mut b, 3_000, 128);
    for n in 0..3_000 {
        assert_eq!(al[n].to_bits(), bl[n].to_bits(), "frame {n}");
        assert_eq!(ar[n].to_bits(), br[n].to_bits(), "frame {n}");
    }

    // Channel counts other than 1 and 2.
    let mut c: Voice<Channels> = Voice::new(RATE, DEFAULT);
    for chans in [0usize, 3] {
        let Err(rejected) = c.start(Channels(chans, vec![0.5; 100]), &note, 0) else {
            panic!("{chans} channels were accepted");
        };
        assert_eq!(
            rejected.error,
            SamplerError::SourceChannels { found: chans }
        );
        assert_eq!(rejected.source.1.len(), 100);
        assert_eq!(c.state(), VoiceState::Idle);
    }
}

#[test]
fn nan_settings_are_ignored() {
    let sound = noise(6_000, 0.5, 11);
    let flat = dc(10_000, 1.0);
    let region = Region {
        start: 100,
        end: Some(5_000),
    };
    let nan_note = Note {
        key: f32::NAN,
        root_key: f32::NAN,
        cents: f32::NAN,
        gain: f32::NAN,
        pan: f32::NAN,
        envelope: Envelope {
            attack_ms: f32::NAN,
            hold_ms: f32::NAN,
            decay_ms: f32::NAN,
            sustain: f32::NAN,
            release_ms: f32::NAN,
        },
        region,
        ..Note::DEFAULT
    };
    let plain = Note {
        region,
        ..Note::DEFAULT
    };
    let nan_config = SamplerConfig {
        edge_fade_ms: f32::NAN,
        steal_fade_ms: f32::NAN,
        min_ramp_ms: f32::NAN,
    };
    let mut a = Voice::new(RATE, nan_config);
    let mut b = Voice::new(RATE, DEFAULT);
    start(&mut a, &sound[..], &nan_note, 0);
    start(&mut b, &sound[..], &plain, 0);
    a.set_bend(f32::NAN, 5.0);
    a.release(2_000);
    b.release(2_000);
    assert_eq!(voice_out(&mut a, 3_000, 128), voice_out(&mut b, 3_000, 128));

    // `set_config` with NaN fields keeps the previous values: a 20 ms fade.
    let mut c = Voice::new(
        RATE,
        SamplerConfig {
            steal_fade_ms: 20.0,
            ..DEFAULT
        },
    );
    c.set_config(nan_config);
    start(&mut c, &flat[..], &Note::DEFAULT, 0);
    c.fade_out(100);
    let (l, _) = voice_out(&mut c, 2_000, 128);
    assert!(l[1_000] > 0.0);
    assert!(l[1_059] > 0.0);
    assert!(l[1_060..].iter().all(|&x| x == 0.0));
}

#[test]
fn a_retrigger_moves_the_old_note_to_a_fading_tail() {
    let loud = dc(20_000, 0.5);
    let soft = dc(20_000, 0.25);
    let mut v = Voice::new(RATE, DEFAULT);
    assert_eq!(
        start(&mut v, &loud[..], &Note::DEFAULT, 0),
        Allocation::Free
    );
    let (before, _) = voice_out(&mut v, 1_000, 128);
    let soft_note = Note {
        envelope: Envelope {
            attack_ms: 5.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    assert_eq!(
        start(&mut v, &soft[..], &soft_note, 100),
        Allocation::Replaced
    );
    let (l, _) = voice_out(&mut v, 1_000, 128);
    assert_eq!(l[99], 0.5);
    assert!(l[100] > 0.49, "the old note is still sounding");
    assert!((l[340] - 0.25).abs() < 1e-6, "the old note has faded");
    assert!(max_step(before[999], &l).0 < 0.01);
}

#[test]
fn velocity_zero_starts_nothing_and_hands_the_source_back() {
    let sound = dc(1_000, 0.5);
    let mut v = Voice::new(RATE, DEFAULT);
    for velocity in [0.0f32, -0.0, -0.5] {
        match v.start(
            &sound[..],
            &Note {
                velocity,
                ..Note::DEFAULT
            },
            0,
        ) {
            Ok(NoteOn::Silent(s)) => assert!(std::ptr::eq(s, &sound[..])),
            Ok(NoteOn::Started(_)) => panic!("velocity {velocity} started a note"),
            Err(e) => panic!("{e}"),
        }
        assert_eq!(v.state(), VoiceState::Idle);
    }
    let (l, _) = voice_out(&mut v, 100, 100);
    assert!(l.iter().all(|&x| x == 0.0));
    // NaN velocity counts as 1.
    assert_eq!(
        start(
            &mut v,
            &sound[..],
            &Note {
                velocity: f32::NAN,
                ..Note::DEFAULT
            },
            0
        ),
        Allocation::Free
    );
    let (l, _) = voice_out(&mut v, 100, 100);
    assert_eq!(l[0], 0.5);
}

#[test]
fn a_voice_parks_sources_until_collected() {
    let drops = counter();
    let data = leak(dc(2_000, 0.5));
    let mut v: Voice<Tracked> = Voice::new(RATE, DEFAULT);
    for n in 0..PARKING + 2 {
        match v.start(Tracked::mono(data, drops), &Note::DEFAULT, 0) {
            Ok(started) => assert!(started.is_started(), "note {n}"),
            Err(e) => panic!("note {n}: {e}"),
        }
    }
    let Err(rejected) = v.start(Tracked::mono(data, drops), &Note::DEFAULT, 0) else {
        panic!("note {} was accepted", PARKING + 2);
    };
    assert_eq!(rejected.error, SamplerError::ParkingFull);
    assert!(std::ptr::eq(rejected.source.left, data));
    assert_eq!(count(drops), 0, "nothing dropped yet");
    assert_eq!(v.state(), VoiceState::Pending);

    assert_eq!(v.collect_finished(), PARKING + 1);
    assert_eq!(count(drops), PARKING + 1);
    assert_eq!(v.collect_finished(), 0);

    assert_eq!(
        start(&mut v, rejected.source, &Note::DEFAULT, 0),
        Allocation::Replaced
    );
    v.fade_out(0);
    let _ = voice_out(&mut v, 1_000, 128);
    assert_eq!(v.state(), VoiceState::Idle);
    assert_eq!(count(drops), PARKING + 1, "process dropped nothing");

    let mut moved = Vec::new();
    assert_eq!(v.drain_finished(|s| moved.push(s)), 2);
    assert_eq!(count(drops), PARKING + 1, "drain dropped nothing");
    drop(moved);
    assert_eq!(count(drops), PARKING + 3);

    start(&mut v, Tracked::mono(data, drops), &Note::DEFAULT, 0);
    v.reset();
    assert_eq!(count(drops), PARKING + 4, "reset drops");
    assert_eq!(v.state(), VoiceState::Idle);
}

#[test]
fn sixty_four_stereo_voices_fit_in_a_megabyte() {
    type Handle = std::sync::Arc<[Vec<f32>; 2]>;
    let handle = size_of::<Pool<Handle>>() + 64 * size_of::<Voice<Handle>>();
    let owned = size_of::<Pool<[Vec<f32>; 2]>>() + 64 * size_of::<Voice<[Vec<f32>; 2]>>();
    println!(
        "one voice: {} bytes; 64 voices: {handle} bytes",
        size_of::<Voice<Handle>>()
    );
    assert!(handle <= 1 << 20, "{handle} bytes");
    assert!(owned <= 1 << 20, "{owned} bytes");
}
