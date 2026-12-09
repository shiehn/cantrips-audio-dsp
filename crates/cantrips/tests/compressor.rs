//! Tests for each compressor requirement.

use cantrips::compressor::{Compressor, CompressorConfig, CompressorError};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

// ---------- helpers ----------

thread_local! { static ALLOCATOR_CALLS: Cell<usize> = const { Cell::new(0) }; }

struct Counting;

fn count() {
    let _ = ALLOCATOR_CALLS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: every call is passed unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count();
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// A 0 dBFS input gives 20 dB of overshoot and 15 dB of reduction.
fn base() -> CompressorConfig {
    CompressorConfig {
        threshold_db: -20.0,
        ratio: 4.0,
        knee_db: 0.0,
        attack_ms: 1.0,
        release_ms: 50.0,
        hold_ms: 10.0,
        output_gain_db: 0.0,
        mix_percent: 100.0,
    }
}

fn make(rate: u32, channels: usize, config: CompressorConfig) -> Compressor {
    Compressor::new(rate, channels, config).unwrap()
}

fn mono(c: &mut Compressor, mut x: Vec<f32>) -> Vec<f32> {
    c.process(&mut [&mut x[..]]).unwrap();
    x
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

fn amp(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The exact overshoot for a level `d` dB above the threshold.
fn exact_overshoot(d: f64, knee: f64) -> f64 {
    if d <= -knee / 2.0 {
        0.0
    } else if d < knee / 2.0 {
        (d + knee / 2.0).powi(2) / (2.0 * knee)
    } else {
        d
    }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Integer-generated noise, identical on every platform.
fn noise(frames: usize, mut seed: u32, peak: f32) -> Vec<f32> {
    (0..frames)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed as i32) >> 8) as f32 / 8_388_608.0 * peak
        })
        .collect()
}

// ---------- requirements shared with the limiter ----------

#[test]
fn one_to_eight_channels_share_one_gain() {
    for n in 1..=8usize {
        let source = noise(4800, 1, 1.0);
        // Power-of-two scaling is exact, so one shared gain keeps it exact.
        let mut data: Vec<Vec<f32>> = (0..n)
            .map(|i| source.iter().map(|x| x / (1u32 << i) as f32).collect())
            .collect();
        let mut c = make(48_000, n, base());
        let mut refs: Vec<&mut [f32]> = data.iter_mut().map(|v| v.as_mut_slice()).collect();
        c.process(&mut refs).unwrap();

        assert_eq!(c.channels(), n);
        assert!(c.gain_reduction_db() > 1.0);
        for (i, channel) in data.iter().enumerate() {
            let scaled: Vec<f32> = channel.iter().map(|x| x * (1u32 << i) as f32).collect();
            assert_eq!(bits(&scaled), bits(&data[0]), "channel {i} of {n}");
        }
    }
}

/// Includes a setting change, so that its ramp is split differently too.
#[test]
fn block_size_does_not_change_output() {
    let mut input = noise(10_000, 2, 1.0);
    input.extend(noise(10_000, 3, 0.2));

    for hold_ms in [0.0, 10.0] {
        let render = |size: usize| {
            let mut c = make(
                48_000,
                1,
                CompressorConfig {
                    knee_db: 6.0,
                    hold_ms,
                    ..base()
                },
            );
            let mut x = input.clone();
            let (first, second) = x.split_at_mut(10_000);
            for block in first.chunks_mut(size) {
                c.process(&mut [block]).unwrap();
            }
            c.set_threshold_db(-35.0);
            c.set_knee_db(0.0);
            c.set_output_gain_db(5.0);
            c.set_mix_percent(70.0);
            for block in second.chunks_mut(size) {
                c.process(&mut [block]).unwrap();
            }
            (bits(&x), c.gain_reduction_db())
        };
        let expected = render(10_000);
        for size in [1, 7, 64, 128, 1000] {
            assert!(
                render(size) == expected,
                "block size {size}, hold {hold_ms} ms"
            );
        }
    }
}

#[test]
fn attack_is_within_ten_percent_at_every_rate() {
    for rate in [8_000u32, 44_100, 48_000, 96_000, 192_000] {
        for ms in [0.1f32, 1.0, 10.0, 200.0] {
            let mut c = make(
                rate,
                1,
                CompressorConfig {
                    attack_ms: ms,
                    ..base()
                },
            );
            mono(&mut c, vec![0.01; 1000]);
            let frames = (rate as f64 * ms as f64 / 1000.0 * 2.0) as usize + 10;
            let out = mono(&mut c, vec![1.0; frames]);

            let covered = |y: f32| -db(y as f64) / 15.0;
            let i = out.iter().position(|&y| covered(y) >= 0.632).unwrap();
            // Correct for the crossing falling between two frames.
            let tau = (i + 1) as f64 / -(1.0 - covered(out[i])).ln();
            let measured = tau / rate as f64 * 1000.0;
            assert!(
                (measured / ms as f64 - 1.0).abs() < 0.1,
                "{rate} Hz: set {ms} ms, measured {measured} ms"
            );
        }
    }
}

#[test]
fn release_and_hold_are_correct_at_every_rate() {
    for rate in [8_000u32, 44_100, 48_000, 96_000, 192_000] {
        for ms in [10.0f32, 100.0, 2000.0] {
            let mut c = make(
                rate,
                1,
                CompressorConfig {
                    release_ms: ms,
                    ..base()
                },
            );
            mono(&mut c, vec![1.0; rate as usize / 10]);
            let frames = (rate as f64 * (ms as f64 * 1.5 + 30.0) / 1000.0) as usize;
            let out = mono(&mut c, vec![0.01; frames]);

            let gr = |y: f32| -db(y as f64 / 0.01f32 as f64);
            let start = out.iter().position(|&y| gr(y) < 15.0 - 1e-4).unwrap();
            let hold = rate as f64 * 0.010;
            assert!(start as f64 >= hold - 1.0, "{rate} Hz: hold {start} frames");
            assert!(
                start as f64 <= hold * 1.125 + 9.0,
                "{rate} Hz: hold {start} frames"
            );

            let i = out.iter().position(|&y| gr(y) <= 15.0 * 0.368).unwrap();
            let tau = (i - start + 1) as f64 / -(gr(out[i]) / 15.0).ln();
            let measured = tau / rate as f64 * 1000.0;
            assert!(
                (measured / ms as f64 - 1.0).abs() < 0.1,
                "{rate} Hz: set {ms} ms, measured {measured} ms"
            );
        }
    }
}

#[test]
fn zero_hold_releases_at_once() {
    let mut c = make(
        48_000,
        1,
        CompressorConfig {
            hold_ms: 0.0,
            ..base()
        },
    );
    mono(&mut c, vec![1.0; 4800]);
    let before = c.gain_reduction_db();
    mono(&mut c, vec![0.01; 1]);
    assert!(c.gain_reduction_db() < before);
}

#[test]
fn audio_thread_calls_do_not_allocate() {
    let mut c = make(48_000, 2, base());
    let (mut l, mut r) = (noise(512, 4, 1.0), noise(512, 5, 1.0));
    let key = noise(512, 6, 1.0);

    let before = ALLOCATOR_CALLS.with(|n| n.get());
    let a = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_threshold_db(-30.0);
    c.set_ratio(8.0);
    c.set_knee_db(12.0);
    c.set_attack_ms(5.0);
    c.set_release_ms(500.0);
    c.set_hold_ms(50.0);
    c.set_output_gain_db(3.0);
    c.set_mix_percent(50.0);
    let b = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]]);
    c.reset();
    let after = ALLOCATOR_CALLS.with(|n| n.get());

    assert!(a.is_ok() && b.is_ok());
    assert_eq!(before, after);
}

#[test]
fn wrong_shapes_are_errors_and_change_nothing() {
    for rate in [0, 7_999, 192_001] {
        assert!(matches!(
            Compressor::new(rate, 2, base()),
            Err(CompressorError::SampleRate)
        ));
    }
    for n in [0, 9] {
        assert!(matches!(
            Compressor::new(48_000, n, base()),
            Err(CompressorError::ChannelCount)
        ));
    }

    let shape = Err(CompressorError::BufferShape);
    let mut c = make(48_000, 2, base());
    let mut l = [1.0f32; 8];
    let mut r = [1.0f32; 8];
    let key = [1.0f32; 8];
    assert_eq!(c.process(&mut [&mut l[..]]), shape);
    assert_eq!(c.process(&mut [&mut l[..], &mut r[..7]]), shape);
    assert_eq!(
        c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[]),
        shape
    );
    assert_eq!(
        c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]; 9]),
        shape
    );
    assert_eq!(
        c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..3]]),
        shape
    );
    assert!(l.iter().chain(&r).all(|&x| x == 1.0));
    assert_eq!(c.gain_reduction_db(), 0.0);
    assert_eq!(c.process(&mut [&mut l[..0], &mut r[..0]]), Ok(()));

    // The state is unchanged too: the next audio matches a new compressor.
    c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
    let mut l2 = [1.0f32; 8];
    let mut r2 = [1.0f32; 8];
    make(48_000, 2, base())
        .process(&mut [&mut l2[..], &mut r2[..]])
        .unwrap();
    assert_eq!(bits(&l), bits(&l2));
}

#[test]
fn reset_matches_a_new_compressor() {
    let mut used = make(48_000, 1, base());
    mono(&mut used, noise(5000, 7, 1.0));
    used.set_threshold_db(-40.0);
    mono(&mut used, noise(100, 8, 1.0)); // stop part-way through the ramp
    used.reset();
    assert_eq!(used.gain_reduction_db(), 0.0);

    let mut fresh = make(
        48_000,
        1,
        CompressorConfig {
            threshold_db: -40.0,
            ..base()
        },
    );
    let x = noise(5000, 9, 1.0);
    assert_eq!(
        bits(&mono(&mut used, x.clone())),
        bits(&mono(&mut fresh, x))
    );
}

#[test]
fn settings_made_before_any_audio_apply_at_once() {
    let mut a = make(48_000, 1, CompressorConfig::default());
    a.set_threshold_db(-40.0);
    a.set_output_gain_db(6.0);
    let mut b = make(
        48_000,
        1,
        CompressorConfig {
            threshold_db: -40.0,
            output_gain_db: 6.0,
            ..CompressorConfig::default()
        },
    );
    let x = noise(2000, 10, 1.0);
    assert_eq!(bits(&mono(&mut a, x.clone())), bits(&mono(&mut b, x)));
}

/// With constant input, any click is a step between neighbouring outputs.
fn assert_no_step(name: &str, out: &[f32]) {
    let loudest = out[0].abs().max(out[out.len() - 1].abs());
    for (i, w) in out.windows(2).enumerate() {
        assert!(
            (w[1] - w[0]).abs() <= 0.01 * loudest,
            "{name}: step at frame {i}"
        );
    }
}

#[test]
fn changing_a_setting_does_not_click() {
    type Change = fn(&mut Compressor);
    let hard = CompressorConfig {
        threshold_db: -60.0,
        ratio: 20.0,
        attack_ms: 0.1,
        release_ms: 10.0,
        ..base()
    };
    let cases: [(&str, CompressorConfig, Change); 10] = [
        ("threshold up", hard, |c| c.set_threshold_db(0.0)),
        (
            "threshold down",
            CompressorConfig {
                threshold_db: 0.0,
                ..hard
            },
            |c| c.set_threshold_db(-60.0),
        ),
        ("ratio down", hard, |c| c.set_ratio(1.0)),
        ("ratio up", CompressorConfig { ratio: 1.0, ..hard }, |c| {
            c.set_ratio(20.0)
        }),
        (
            "knee",
            CompressorConfig {
                threshold_db: -1.0,
                ..hard
            },
            |c| c.set_knee_db(24.0),
        ),
        (
            "output gain",
            CompressorConfig {
                output_gain_db: -24.0,
                ..hard
            },
            |c| c.set_output_gain_db(24.0),
        ),
        (
            "mix",
            CompressorConfig {
                mix_percent: 0.0,
                ..hard
            },
            |c| c.set_mix_percent(100.0),
        ),
        ("attack", hard, |c| c.set_attack_ms(200.0)),
        ("release", hard, |c| c.set_release_ms(2000.0)),
        ("hold", hard, |c| c.set_hold_ms(50.0)),
    ];
    for (name, config, change) in cases {
        let mut c = make(48_000, 1, config);
        let mut out = mono(&mut c, vec![0.9; 24_000]).split_off(23_000);
        change(&mut c);
        out.extend(mono(&mut c, vec![0.9; 48_000]));
        assert_no_step(name, &out);
    }

    // Change release during recovery.
    let mut c = make(
        48_000,
        1,
        CompressorConfig {
            release_ms: 2000.0,
            ..base()
        },
    );
    mono(&mut c, vec![0.9; 4800]);
    let mut out = mono(&mut c, vec![0.09; 1000]);
    c.set_release_ms(10.0);
    out.extend(mono(&mut c, vec![0.09; 4800]));
    assert_no_step("release during recovery", &out);
}

#[test]
fn non_finite_input_acts_like_zero() {
    let clean = noise(6000, 11, 1.0);
    let (mut bad, mut zeroed) = (clean.clone(), clean.clone());
    for (i, v) in [
        (0, f32::NAN),
        (100, f32::INFINITY),
        (101, f32::NEG_INFINITY),
        (3000, f32::NAN),
    ] {
        bad[i] = v;
        zeroed[i] = 0.0;
    }
    let a = mono(&mut make(48_000, 1, base()), bad.clone());
    let b = mono(&mut make(48_000, 1, base()), zeroed.clone());
    assert!(a.iter().all(|x| x.is_finite()));
    assert_eq!(bits(&a), bits(&b));

    // Also at unity gain, where finite samples keep their bits.
    let unity = CompressorConfig {
        ratio: 1.0,
        ..base()
    };
    let a = mono(&mut make(48_000, 1, unity), bad.clone());
    assert_eq!(bits(&a), bits(&zeroed));

    // And in the side-chain.
    let (mut x, mut y) = (clean.clone(), clean);
    make(48_000, 1, base())
        .process_with_sidechain(&mut [&mut x[..]], &[&bad[..]])
        .unwrap();
    make(48_000, 1, base())
        .process_with_sidechain(&mut [&mut y[..]], &[&zeroed[..]])
        .unwrap();
    assert_eq!(bits(&x), bits(&y));
}

#[test]
fn huge_finite_input_stays_finite_and_recovers() {
    let mut c = make(
        48_000,
        1,
        CompressorConfig {
            output_gain_db: 24.0,
            ..base()
        },
    );
    let out = mono(&mut c, vec![f32::MAX, -f32::MAX, f32::MAX]);
    assert!(out.iter().all(|x| x.is_finite()));
    mono(&mut c, vec![0.01; 48_000]);
    assert_eq!(c.gain_reduction_db(), 0.0);
}

#[test]
fn settings_are_brought_into_range() {
    type Set = fn(&mut Compressor, f32);
    type Get = fn(&Compressor) -> f32;
    let settings: [(Set, Get, f32, f32); 8] = [
        (
            Compressor::set_threshold_db,
            Compressor::threshold_db,
            -60.0,
            0.0,
        ),
        (Compressor::set_ratio, Compressor::ratio, 1.0, 20.0),
        (Compressor::set_knee_db, Compressor::knee_db, 0.0, 24.0),
        (Compressor::set_attack_ms, Compressor::attack_ms, 0.1, 200.0),
        (
            Compressor::set_release_ms,
            Compressor::release_ms,
            10.0,
            2000.0,
        ),
        (Compressor::set_hold_ms, Compressor::hold_ms, 0.0, 50.0),
        (
            Compressor::set_output_gain_db,
            Compressor::output_gain_db,
            -24.0,
            24.0,
        ),
        (
            Compressor::set_mix_percent,
            Compressor::mix_percent,
            0.0,
            100.0,
        ),
    ];
    let mut c = make(48_000, 1, base());
    for (set, get, low, high) in settings {
        for v in [-1e9, f32::NEG_INFINITY] {
            set(&mut c, v);
            assert_eq!(get(&c), low);
        }
        for v in [1e9, f32::INFINITY] {
            set(&mut c, v);
            assert_eq!(get(&c), high);
        }
        set(&mut c, f32::NAN);
        assert_eq!(get(&c), high);
    }

    let c = make(
        48_000,
        1,
        CompressorConfig {
            ratio: 100.0,
            attack_ms: f32::NAN,
            ..base()
        },
    );
    assert_eq!(c.ratio(), 20.0);
    assert_eq!(c.attack_ms(), CompressorConfig::default().attack_ms);
}

#[test]
fn silence_settles_to_exact_zero() {
    let mut c = make(
        48_000,
        1,
        CompressorConfig {
            output_gain_db: -6.0,
            ..base()
        },
    );
    mono(&mut c, vec![1.0; 4800]);
    mono(&mut c, vec![0.0; 48_000]);
    assert_eq!(c.gain_reduction_db(), 0.0);
    // Subnormal input becomes zero, not slow arithmetic.
    assert!(mono(&mut c, vec![1e-40; 100]).iter().all(|&x| x == 0.0));
}

#[test]
fn meter_reads_reduction_before_mix_and_output_gain() {
    for (mix_percent, output_gain_db) in [(100.0, 0.0), (0.0, 0.0), (50.0, 12.0)] {
        let mut c = make(
            48_000,
            1,
            CompressorConfig {
                mix_percent,
                output_gain_db,
                ..base()
            },
        );
        assert_eq!(c.gain_reduction_db(), 0.0);
        mono(&mut c, vec![1.0; 4800]);
        assert!((c.gain_reduction_db() - 15.0).abs() < 0.01);
    }
}

#[test]
fn there_is_no_latency() {
    let mut c = make(48_000, 1, base());
    assert_eq!(c.latency_frames(), 0);
    let mut x = vec![0.0; 64];
    x[0] = 1.0;
    let out = mono(&mut c, x);
    assert!(out[0] > 0.5);
    assert!(out[1..].iter().all(|&y| y == 0.0));
}

// ---------- compressor requirements ----------

#[test]
fn steady_tone_is_within_a_tenth_of_a_db_of_the_sample_peak() {
    for (threshold_db, ratio, knee_db) in [
        (-30.0f32, 4.0f32, 0.0f32),
        (-20.0, 20.0, 12.0),
        (-60.0, 2.0, 24.0),
    ] {
        for (attack_ms, release_ms) in [(0.1, 10.0), (200.0, 10.0), (10.0, 100.0), (200.0, 2000.0)]
        {
            // With this phase, the 12 kHz samples miss the true peak by 3 dB.
            for hz in [50.0f64, 100.0, 997.0, 5000.0, 12_000.0] {
                let config = CompressorConfig {
                    threshold_db,
                    ratio,
                    knee_db,
                    attack_ms,
                    release_ms,
                    ..base()
                };
                let x: Vec<f32> = (0..144_000)
                    .map(|n| {
                        let turns = hz * n as f64 / 48_000.0 + 0.125;
                        (amp(-6.0) * (std::f64::consts::TAU * turns).sin()) as f32
                    })
                    .collect();
                let y = mono(&mut make(48_000, 1, config), x.clone());

                let (x, y) = (&x[x.len() - 4800..], &y[y.len() - 4800..]);
                let energy = |s: &[f32]| -> f64 { s.iter().map(|&v| (v as f64).powi(2)).sum() };
                let level = db(x.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64);
                let got = level + 10.0 * (energy(y) / energy(x)).log10();
                let t = threshold_db as f64;
                let want = t + (level - t) / ratio as f64;
                assert!(
                    (got - want).abs() < 0.1,
                    "{hz} Hz {config:?}: got {got}, want {want}"
                );
            }
        }
    }
}

#[test]
fn knee_follows_the_stated_curve() {
    for knee in [0.0f64, 6.0, 24.0] {
        for d in [-13.0f64, -6.0, -2.0, 0.0, 2.0, 6.0, 13.0] {
            let mut c = make(
                48_000,
                1,
                CompressorConfig {
                    knee_db: knee as f32,
                    ..base()
                },
            );
            mono(&mut c, vec![amp(-20.0 + d) as f32; 4800]);
            let got = c.gain_reduction_db() as f64;
            assert!(
                (got - 0.75 * exact_overshoot(d, knee)).abs() < 0.01,
                "knee {knee}, d {d}: {got}"
            );
        }
    }
}

/// Measures the applied gain at every level the detector can read, from -100
/// to +40 dBFS, which covers 0 to 95 dB of reduction.
#[test]
fn gain_is_within_a_thousandth_of_a_db() {
    // At 8 kHz with the fastest attack, 32 frames are 40 time constants.
    const STEP: usize = 32;
    let levels: Vec<f32> = (0..2799)
        .map(|i| amp(-100.0 + i as f64 * 0.05) as f32)
        .collect();
    let input: Vec<f32> = levels.iter().flat_map(|&v| [v; STEP]).collect();

    let mut worst = 0.0f64;
    for threshold_db in [-60.0f32, -23.0, 0.0] {
        for ratio in [1.5f32, 4.0, 20.0] {
            for knee_db in [0.0f32, 6.0, 24.0] {
                for (mix_percent, output_gain_db) in
                    [(100.0f32, 0.0f32), (100.0, 24.0), (30.0, -24.0)]
                {
                    let config = CompressorConfig {
                        threshold_db,
                        ratio,
                        knee_db,
                        attack_ms: 0.1,
                        release_ms: 10.0,
                        hold_ms: 0.0,
                        output_gain_db,
                        mix_percent,
                    };
                    let out = mono(&mut make(8_000, 1, config), input.clone());
                    for (&x, y) in levels.iter().zip(out.chunks(STEP)) {
                        let d = db(x as f64) - threshold_db as f64;
                        let over = exact_overshoot(d, knee_db as f64);
                        let compressed = amp(-over * (1.0 - 1.0 / ratio as f64));
                        let mixed = 1.0 - mix_percent as f64 / 100.0 * (1.0 - compressed);
                        let want = output_gain_db as f64 + db(mixed);
                        let got = db(y[STEP - 1] as f64 / x as f64);
                        let error = (got - want).abs();
                        assert!(error < 0.001, "input {x}, {config:?}: off by {error} dB");
                        worst = worst.max(error);
                    }
                }
            }
        }
    }

    // Every output gain, with nothing compressed.
    for i in 0..=480 {
        let output_gain_db = (i - 240) as f32 / 10.0;
        let config = CompressorConfig {
            output_gain_db,
            ..base()
        };
        let y = mono(&mut make(48_000, 1, config), vec![0.0625]);
        let error = (db(y[0] as f64 / 0.0625) - output_gain_db as f64).abs();
        assert!(
            error < 0.001,
            "output gain {output_gain_db}: off by {error} dB"
        );
        worst = worst.max(error);
    }
    println!("largest gain error: {worst:.7} dB");
}

#[test]
fn one_to_one_is_bit_exact() {
    let mut x = noise(10_000, 12, 4.0);
    x.extend([0.0, -0.0, 1e-40, -1e-40, f32::MAX, f32::MIN_POSITIVE]);
    for mix_percent in [0.0, 0.1, 37.0, 100.0] {
        let config = CompressorConfig {
            ratio: 1.0,
            mix_percent,
            ..base()
        };
        let y = mono(&mut make(48_000, 1, config), x.clone());
        assert_eq!(bits(&y), bits(&x));
    }

    // Changing to 1:1 does not wait for a long release.
    let mut c = make(
        48_000,
        1,
        CompressorConfig {
            release_ms: 2000.0,
            ..base()
        },
    );
    mono(&mut c, vec![1.0; 4800]);
    c.set_ratio(1.0);
    mono(&mut c, vec![1.0; 961]); // the 20 ms ramp
    assert_eq!(bits(&mono(&mut c, x.clone())), bits(&x));
}

#[test]
fn below_the_knee_is_bit_exact() {
    let x = noise(10_000, 13, 0.09); // below -20 dBFS
    assert_eq!(
        bits(&mono(&mut make(48_000, 1, base()), x.clone())),
        bits(&x)
    );
}

#[test]
fn mix_and_output_gain_follow_the_formula() {
    for (mix, gain) in [
        (100.0f64, 0.0f64),
        (50.0, 0.0),
        (0.0, 0.0),
        (50.0, 6.0),
        (100.0, -24.0),
        (0.0, 24.0),
    ] {
        let mut c = make(
            48_000,
            1,
            CompressorConfig {
                mix_percent: mix as f32,
                output_gain_db: gain as f32,
                ..base()
            },
        );
        let got = mono(&mut c, vec![1.0; 4800])[4799] as f64;
        let want = amp(gain) * (1.0 - mix / 100.0 * (1.0 - amp(-15.0)));
        assert!((db(got) - db(want)).abs() < 0.01, "mix {mix}, gain {gain}");
    }
}

#[test]
fn sidechain_replaces_the_main_signal_as_control() {
    // A loud mono key reduces quiet stereo audio.
    let mut c = make(48_000, 2, base());
    let mut l = [0.01f32; 4800];
    let mut r = [0.02f32; 4800];
    let key = [1.0f32; 4800];
    c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]])
        .unwrap();
    assert!((db(l[4799] as f64 / 0.01) + 15.0).abs() < 0.01);
    assert!((db(r[4799] as f64 / 0.02) + 15.0).abs() < 0.01);

    // A silent key leaves loud audio untouched.
    let x = noise(4800, 14, 1.0);
    let mut y = x.clone();
    make(48_000, 1, base())
        .process_with_sidechain(&mut [&mut y[..]], &[&[0.0f32; 4800][..]])
        .unwrap();
    assert_eq!(bits(&y), bits(&x));
}

// ---------- platforms and speed ----------

/// Record the value once with portable maths on, then run this test on every
/// platform with portable maths on.
#[cfg(feature = "portable-math")]
#[test]
fn output_is_identical_on_every_platform() {
    const EXPECTED: u64 = 0x96d9_b6d3_420e_2321;
    let config = CompressorConfig {
        knee_db: 12.0,
        output_gain_db: 5.0,
        mix_percent: 80.0,
        ..base()
    };
    let mut c = make(44_100, 1, config);
    let mut y = mono(&mut c, noise(20_000, 15, 1.0));
    c.set_threshold_db(-35.0);
    c.set_output_gain_db(-3.0);
    y.extend(mono(&mut c, noise(20_000, 16, 0.3)));
    // FNV-1a style hash over the sample bits.
    let hash = y.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3)
    });
    assert_eq!(hash, EXPECTED, "got {hash:#018x}");
}

/// The source length must be a multiple of 128.
fn ns_per_frame(c: &mut Compressor, source: Vec<f32>) -> f64 {
    let (mut l, mut r) = ([0.0f32; 128], [0.0f32; 128]);
    let mut best = f64::MAX;
    for _ in 0..20 {
        let start = Instant::now();
        for block in source.chunks(128) {
            l.copy_from_slice(block);
            r.copy_from_slice(block);
            c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
            black_box(&l);
            black_box(&r);
        }
        best = best.min(start.elapsed().as_nanos() as f64 / source.len() as f64);
    }
    best
}

/// `cargo test --release --test compressor speed -- --ignored --nocapture`
#[test]
#[ignore = "timing: run alone, in release"]
fn speed() {
    let config = CompressorConfig {
        output_gain_db: -6.0,
        ..base()
    };
    let tone: Vec<f32> = (0..480_000)
        .map(|n| (std::f64::consts::TAU * n as f64 / 48.0).sin() as f32)
        .collect();

    println!("target: 10 ns/frame on a 2017 Intel desktop");
    let loud = ns_per_frame(&mut make(48_000, 2, config), noise(480_000, 17, 1.0));
    println!("noise: {loud:.2} ns/frame");
    let steady = ns_per_frame(&mut make(48_000, 2, config), tone);
    println!("1 kHz tone: {steady:.2} ns/frame");
    for (name, v) in [("silence", 0.0f32), ("subnormal", 1e-40)] {
        let quiet = ns_per_frame(&mut make(48_000, 2, config), vec![v; 480_000]);
        println!("{name}: {quiet:.2} ns/frame");
        assert!(quiet < loud * 1.5, "{name} is slow");
    }
}
