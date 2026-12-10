//! Tests for each compressor requirement.

use cantrips::compressor::{Compressor, CompressorConfig, CompressorError, CurveMode};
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
    let mut s = CompressorConfig::new();
    s.threshold_db = -20.0;
    s.ratio = 4.0;
    s.knee_db = 0.0;
    s.attack_ms = 1.0;
    s.release_ms = 50.0;
    s.hold_ms = 10.0;
    s.output_gain_db = 0.0;
    s.mix_percent = 100.0;
    s.key_gain_db = 0.0;
    s
}

/// `config` with the changes made by `change`.
fn edit(
    mut config: CompressorConfig,
    change: impl FnOnce(&mut CompressorConfig),
) -> CompressorConfig {
    change(&mut config);
    config
}

/// [`base`] with the changes made by `change`.
fn with(change: impl FnOnce(&mut CompressorConfig)) -> CompressorConfig {
    edit(base(), change)
}

/// [`base`] on the linear-excess curve, with the changes made by `change`.
fn linear(change: impl FnOnce(&mut CompressorConfig)) -> CompressorConfig {
    with(move |s| {
        s.curve = CurveMode::LinearExcess;
        change(s);
    })
}

fn make(rate: u32, channels: usize, config: CompressorConfig) -> Compressor {
    Compressor::new(rate, channels, config).unwrap()
}

fn mono(c: &mut Compressor, mut x: Vec<f32>) -> Vec<f32> {
    c.process(&mut [&mut x[..]]).unwrap();
    x
}

fn keyed_mono(c: &mut Compressor, mut x: Vec<f32>, key: &[f32]) -> Vec<f32> {
    c.process_with_sidechain(&mut [&mut x[..]], &[key]).unwrap();
    x
}

/// Runs `main` with `key` through `c` in blocks of `block` frames.
fn keyed_blocks(
    c: &mut Compressor,
    mut main: Vec<Vec<f32>>,
    key: &[Vec<f32>],
    block: usize,
) -> Vec<Vec<f32>> {
    let frames = main[0].len();
    let mut at = 0;
    while at < frames {
        let end = (at + block).min(frames);
        let mut chans: Vec<&mut [f32]> = main.iter_mut().map(|ch| &mut ch[at..end]).collect();
        let keys: Vec<&[f32]> = key.iter().map(|ch| &ch[at..end]).collect();
        c.process_with_sidechain(&mut chans, &keys).unwrap();
        at = end;
    }
    main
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

fn all_bits(x: &[Vec<f32>]) -> Vec<Vec<u32>> {
    x.iter().map(|ch| bits(ch)).collect()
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

/// Noise in segments of `seg` frames, each at its own peak (the peaks repeat in order).
fn stepped(frames: usize, seed: u32, seg: usize, peaks: &[f32]) -> Vec<f32> {
    let n = noise(frames, seed, 1.0);
    n.iter()
        .enumerate()
        .map(|(i, x)| x * peaks[(i / seg) % peaks.len()])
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
                with(|s| {
                    s.knee_db = 6.0;
                    s.hold_ms = hold_ms;
                }),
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
            let mut c = make(rate, 1, with(|s| s.attack_ms = ms));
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
            let mut c = make(rate, 1, with(|s| s.release_ms = ms));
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
    let mut c = make(48_000, 1, with(|s| s.hold_ms = 0.0));
    mono(&mut c, vec![1.0; 4800]);
    let before = c.gain_reduction_db();
    mono(&mut c, vec![0.01; 1]);
    assert!(c.gain_reduction_db() < before);
}

/// Counts allocator calls; locks and system calls are not observed by this
/// check, but none of these calls take a lock or make a system call.
#[test]
fn audio_thread_calls_do_not_allocate() {
    let mut c = make(48_000, 2, base());
    let (mut l, mut r) = (noise(512, 4, 1.0), noise(512, 5, 1.0));
    let key = noise(512, 6, 1.0);
    let key2 = noise(512, 7, 0.5);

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
    // A key gain ramp, crossing keyed and unkeyed blocks, then steady.
    c.set_key_gain_db(12.0);
    let d = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..], &key2[..]]);
    let e = c.process(&mut [&mut l[..], &mut r[..]]);
    let f = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..], &key2[..]]);
    let g = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key2[..]]);
    let kept = c.key_gain_db();
    c.reset();
    let h = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]]);
    let after = ALLOCATOR_CALLS.with(|n| n.get());

    assert!(a.is_ok() && b.is_ok() && d.is_ok() && e.is_ok());
    assert!(f.is_ok() && g.is_ok() && h.is_ok());
    assert_eq!(kept, 12.0);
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

    let mut fresh = make(48_000, 1, with(|s| s.threshold_db = -40.0));
    let x = noise(5000, 9, 1.0);
    assert_eq!(
        bits(&mono(&mut used, x.clone())),
        bits(&mono(&mut fresh, x))
    );
}

#[test]
fn reset_keeps_key_gain() {
    let mut used = make(48_000, 1, base());
    used.set_key_gain_db(9.0);
    keyed_mono(&mut used, noise(5000, 70, 0.5), &noise(5000, 71, 0.5));
    used.set_key_gain_db(-3.0);
    keyed_mono(&mut used, noise(100, 72, 0.5), &noise(100, 73, 0.5)); // part-way through the ramp
    used.reset();
    assert_eq!(used.key_gain_db(), -3.0);
    assert_eq!(used.gain_reduction_db(), 0.0);

    let mut fresh = make(48_000, 1, with(|s| s.key_gain_db = -3.0));
    let (x, key) = (noise(5000, 74, 0.5), noise(5000, 75, 0.8));
    assert_eq!(
        bits(&keyed_mono(&mut used, x.clone(), &key)),
        bits(&keyed_mono(&mut fresh, x, &key))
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
        edit(CompressorConfig::default(), |s| {
            s.threshold_db = -40.0;
            s.output_gain_db = 6.0;
        }),
    );
    let x = noise(2000, 10, 1.0);
    assert_eq!(bits(&mono(&mut a, x.clone())), bits(&mono(&mut b, x)));

    // Key gain too.
    let mut a = make(48_000, 1, base());
    a.set_key_gain_db(10.0);
    let mut b = make(48_000, 1, with(|s| s.key_gain_db = 10.0));
    let (x, key) = (noise(2000, 11, 0.3), noise(2000, 12, 0.3));
    assert_eq!(
        bits(&keyed_mono(&mut a, x.clone(), &key)),
        bits(&keyed_mono(&mut b, x, &key))
    );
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

fn hard() -> CompressorConfig {
    with(|s| {
        s.threshold_db = -60.0;
        s.ratio = 20.0;
        s.attack_ms = 0.1;
        s.release_ms = 10.0;
    })
}

#[test]
fn changing_a_setting_does_not_click() {
    type Change = fn(&mut Compressor);
    let hard = hard();
    let cases: [(&str, CompressorConfig, Change); 10] = [
        ("threshold up", hard, |c| c.set_threshold_db(0.0)),
        (
            "threshold down",
            edit(hard, |s| s.threshold_db = 0.0),
            |c| c.set_threshold_db(-60.0),
        ),
        ("ratio down", hard, |c| c.set_ratio(1.0)),
        ("ratio up", edit(hard, |s| s.ratio = 1.0), |c| {
            c.set_ratio(20.0)
        }),
        ("knee", edit(hard, |s| s.threshold_db = -1.0), |c| {
            c.set_knee_db(24.0)
        }),
        (
            "output gain",
            edit(hard, |s| s.output_gain_db = -24.0),
            |c| c.set_output_gain_db(24.0),
        ),
        ("mix", edit(hard, |s| s.mix_percent = 0.0), |c| {
            c.set_mix_percent(100.0)
        }),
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
    let mut c = make(48_000, 1, with(|s| s.release_ms = 2000.0));
    mono(&mut c, vec![0.9; 4800]);
    let mut out = mono(&mut c, vec![0.09; 1000]);
    c.set_release_ms(10.0);
    out.extend(mono(&mut c, vec![0.09; 4800]));
    assert_no_step("release during recovery", &out);
}

#[test]
fn changing_key_gain_does_not_click() {
    let key = vec![0.9f32; 48_000];
    for (from, to) in [(-24.0f32, 24.0f32), (24.0, -24.0)] {
        let mut c = make(48_000, 1, edit(hard(), |s| s.key_gain_db = from));
        let mut out = keyed_mono(&mut c, vec![0.9; 24_000], &key[..24_000]).split_off(23_000);
        c.set_key_gain_db(to);
        out.extend(keyed_mono(&mut c, vec![0.9; 48_000], &key));
        assert_no_step(&format!("key gain {from} to {to}"), &out);
    }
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
    let unity = with(|s| s.ratio = 1.0);
    let a = mono(&mut make(48_000, 1, unity), bad.clone());
    assert_eq!(bits(&a), bits(&zeroed));

    // And in the side-chain, with and without key gain.
    for key_gain_db in [0.0f32, 24.0] {
        let config = with(|s| s.key_gain_db = key_gain_db);
        let (mut x, mut y) = (clean.clone(), clean.clone());
        make(48_000, 1, config)
            .process_with_sidechain(&mut [&mut x[..]], &[&bad[..]])
            .unwrap();
        make(48_000, 1, config)
            .process_with_sidechain(&mut [&mut y[..]], &[&zeroed[..]])
            .unwrap();
        assert!(x.iter().all(|v| v.is_finite()));
        assert_eq!(bits(&x), bits(&y));
    }
}

#[test]
fn huge_finite_input_stays_finite_and_recovers() {
    let mut c = make(48_000, 1, with(|s| s.output_gain_db = 24.0));
    let out = mono(&mut c, vec![f32::MAX, -f32::MAX, f32::MAX]);
    assert!(out.iter().all(|x| x.is_finite()));
    mono(&mut c, vec![0.01; 48_000]);
    assert_eq!(c.gain_reduction_db(), 0.0);

    // A huge key with the largest key gain.
    let mut c = make(48_000, 1, with(|s| s.key_gain_db = 24.0));
    let out = keyed_mono(&mut c, vec![0.5; 3], &[f32::MAX, -f32::MAX, f32::MAX]);
    assert!(out.iter().all(|x| x.is_finite() && *x > 0.0));
    keyed_mono(&mut c, vec![0.01; 48_000], &[0.0; 48_000]);
    assert_eq!(c.gain_reduction_db(), 0.0);
}

#[test]
fn settings_are_brought_into_range() {
    type Set = fn(&mut Compressor, f32);
    type Get = fn(&Compressor) -> f32;
    let settings: [(Set, Get, f32, f32); 9] = [
        (
            Compressor::set_threshold_db,
            Compressor::threshold_db,
            -60.0,
            0.0,
        ),
        (Compressor::set_ratio, Compressor::ratio, 1.0, 20.0),
        (Compressor::set_knee_db, Compressor::knee_db, 0.0, 24.0),
        (
            Compressor::set_attack_ms,
            Compressor::attack_ms,
            0.05,
            200.0,
        ),
        (
            Compressor::set_release_ms,
            Compressor::release_ms,
            0.5,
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
        (
            Compressor::set_key_gain_db,
            Compressor::key_gain_db,
            -24.0,
            24.0,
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
        with(|s| {
            s.ratio = 100.0;
            s.attack_ms = f32::NAN;
            s.key_gain_db = f32::NAN;
        }),
    );
    assert_eq!(c.ratio(), 20.0);
    assert_eq!(c.attack_ms(), CompressorConfig::default().attack_ms);
    assert_eq!(c.key_gain_db(), 0.0);
}

#[test]
fn key_gain_setter_clamps_and_ignores_nan() {
    assert_eq!(CompressorConfig::new().key_gain_db, 0.0);
    assert_eq!(CompressorConfig::default(), CompressorConfig::new());

    let mut c = make(48_000, 1, base());
    assert_eq!(c.key_gain_db(), 0.0);
    c.set_key_gain_db(5.5);
    assert_eq!(c.key_gain_db(), 5.5);
    c.set_key_gain_db(f32::NAN);
    assert_eq!(c.key_gain_db(), 5.5);

    for v in [-24.001, -1e9, f32::NEG_INFINITY] {
        c.set_key_gain_db(v);
        assert_eq!(c.key_gain_db(), -24.0);
    }
    c.set_key_gain_db(f32::NAN);
    assert_eq!(c.key_gain_db(), -24.0);
    for v in [24.001, 1e9, f32::INFINITY] {
        c.set_key_gain_db(v);
        assert_eq!(c.key_gain_db(), 24.0);
    }
    c.set_key_gain_db(f32::NAN);
    assert_eq!(c.key_gain_db(), 24.0);
    c.set_key_gain_db(-24.0);
    assert_eq!(c.key_gain_db(), -24.0);

    for (given, kept) in [(100.0f32, 24.0f32), (-100.0, -24.0), (7.25, 7.25)] {
        let c = make(48_000, 1, with(|s| s.key_gain_db = given));
        assert_eq!(c.key_gain_db(), kept);
    }
}

#[test]
fn silence_settles_to_exact_zero() {
    let mut c = make(48_000, 1, with(|s| s.output_gain_db = -6.0));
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
            with(|s| {
                s.mix_percent = mix_percent;
                s.output_gain_db = output_gain_db;
            }),
        );
        assert_eq!(c.gain_reduction_db(), 0.0);
        mono(&mut c, vec![1.0; 4800]);
        assert!((c.gain_reduction_db() - 15.0).abs() < 0.01);
    }
}

#[test]
fn meter_reads_the_applied_reduction_with_a_key() {
    // A -6 dBFS key with +6 dB of key gain reads as 0 dBFS: 15 dB of reduction.
    let mut c = make(48_000, 1, with(|s| s.key_gain_db = 6.0));
    let key = vec![amp(-6.0) as f32; 4800];
    let out = keyed_mono(&mut c, vec![0.1; 4800], &key);
    let meter = c.gain_reduction_db() as f64;
    assert!((meter - 15.0).abs() < 0.01, "meter {meter}");
    let applied = -db(out[4799] as f64 / 0.1f32 as f64);
    assert!(
        (applied - meter).abs() < 0.001,
        "applied {applied}, meter {meter}"
    );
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
                let config = with(|s| {
                    s.threshold_db = threshold_db;
                    s.ratio = ratio;
                    s.knee_db = knee_db;
                    s.attack_ms = attack_ms;
                    s.release_ms = release_ms;
                });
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
            let mut c = make(48_000, 1, with(|s| s.knee_db = knee as f32));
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
                    let config = with(|s| {
                        s.threshold_db = threshold_db;
                        s.ratio = ratio;
                        s.knee_db = knee_db;
                        s.attack_ms = 0.1;
                        s.release_ms = 10.0;
                        s.hold_ms = 0.0;
                        s.output_gain_db = output_gain_db;
                        s.mix_percent = mix_percent;
                    });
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
        let config = with(|s| s.output_gain_db = output_gain_db);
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
        let config = with(|s| {
            s.ratio = 1.0;
            s.mix_percent = mix_percent;
        });
        let y = mono(&mut make(48_000, 1, config), x.clone());
        assert_eq!(bits(&y), bits(&x));
    }

    // Changing to 1:1 does not wait for a long release.
    let mut c = make(48_000, 1, with(|s| s.release_ms = 2000.0));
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
            with(|s| {
                s.mix_percent = mix as f32;
                s.output_gain_db = gain as f32;
            }),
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

// ---------- key gain and the multi-channel key ----------

/// A key at level L with key gain G compresses as a key at L + G with key
/// gain 0. The tolerance, 1e-4 of the sample (under 0.001 dB), allows for
/// the rounding of the two routes to the same level.
#[test]
fn key_gain_moves_the_threshold_by_its_amount() {
    const F: usize = 24_000;
    let main = noise(F, 60, 0.5);
    let shape = stepped(F, 61, 3_000, &[0.0, 1.0, 0.25, 0.7]);
    let at = |level_db: f64| -> Vec<f32> {
        let a = amp(level_db) as f32;
        shape.iter().map(|x| x * a).collect()
    };
    let config = with(|s| s.knee_db = 6.0);
    for (level_db, gain_db) in [
        (-30.0f64, 24.0f64),
        (-18.0, 12.0),
        (-6.0, 6.0),
        (0.0, -6.0),
        (6.0, -12.0),
        (12.0, -24.0),
    ] {
        let mut c = make(48_000, 1, edit(config, |s| s.key_gain_db = gain_db as f32));
        let gained = keyed_mono(&mut c, main.clone(), &at(level_db));
        let moved = keyed_mono(
            &mut make(48_000, 1, config),
            main.clone(),
            &at(level_db + gain_db),
        );
        for (i, (a, b)) in gained.iter().zip(&moved).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * a.abs().max(b.abs()),
                "L {level_db}, G {gain_db}: frame {i}: {a} against {b}"
            );
        }
        // The key really compressed.
        assert!(
            gained
                .iter()
                .zip(&main)
                .any(|(y, x)| y.abs() < 0.9 * x.abs()),
            "L {level_db}, G {gain_db}: no compression"
        );
    }
}

#[test]
fn key_gain_does_not_touch_the_unkeyed_path() {
    let x = stepped(20_000, 110, 2_000, &[0.05, 1.0, 0.3]);
    let plain = mono(&mut make(48_000, 1, base()), x.clone());
    for key_gain_db in [-24.0f32, 24.0] {
        let set = mono(
            &mut make(48_000, 1, with(|s| s.key_gain_db = key_gain_db)),
            x.clone(),
        );
        assert_eq!(bits(&set), bits(&plain), "key gain {key_gain_db}");
    }

    // Changed mid-stream, so its ramp runs during unkeyed audio.
    let mut c = make(48_000, 1, base());
    let mut y = mono(&mut c, x[..10_000].to_vec());
    c.set_key_gain_db(-24.0);
    y.extend(mono(&mut c, x[10_000..].to_vec()));
    assert_eq!(bits(&y), bits(&plain));
}

/// Each frame's level for the documented rule: the largest magnitude across
/// the key channels, with NaN and infinite samples counted as 0.
fn loudest_each_frame(key: &[Vec<f32>]) -> Vec<f32> {
    (0..key[0].len())
        .map(|i| {
            key.iter()
                .map(|ch| {
                    let v = ch[i].abs();
                    if v.is_finite() { v } else { 0.0 }
                })
                .fold(0.0f32, f32::max)
        })
        .collect()
}

#[test]
fn a_multi_channel_key_is_read_as_its_loudest_channel_each_frame() {
    const F: usize = 24_000;
    // More key channels than main, fewer, and the same number.
    for (mains, keys) in [(2usize, 5usize), (1, 8), (4, 2), (8, 1), (3, 3)] {
        for key_gain_db in [0.0f32, 6.0] {
            let main: Vec<Vec<f32>> = (0..mains).map(|i| noise(F, 80 + i as u32, 0.3)).collect();
            let mut key: Vec<Vec<f32>> = (0..keys)
                .map(|i| stepped(F, 90 + i as u32, 1_000 + 700 * i, &[0.0, 1.0, 0.2, 0.6]))
                .collect();
            // Unusable samples in one channel count as 0.
            for (i, v) in [
                (100, f32::NAN),
                (2_000, f32::INFINITY),
                (3_000, f32::NEG_INFINITY),
                (4_000, 1e-35),
                (5_000, -1e-40),
            ] {
                key[0][i] = v;
            }
            let config = with(|s| {
                s.knee_db = 6.0;
                s.key_gain_db = key_gain_db;
            });
            let run = |key: &[Vec<f32>]| {
                keyed_blocks(&mut make(48_000, mains, config), main.clone(), key, 128)
            };
            let name = format!("{mains} main, {keys} key, key gain {key_gain_db}");

            let expected = all_bits(&run(&[loudest_each_frame(&key)]));
            assert_eq!(all_bits(&run(&key)), expected, "{name}");

            // Channel order and sign do not matter.
            let mut other = key.clone();
            other.reverse();
            for ch in other.iter_mut() {
                for v in ch.iter_mut() {
                    *v = -*v;
                }
            }
            assert_eq!(all_bits(&run(&other)), expected, "{name}, reordered");

            // A silent extra channel has no effect.
            if keys < 8 {
                let mut padded = key.clone();
                padded.push(vec![0.0; F]);
                assert_eq!(all_bits(&run(&padded)), expected, "{name}, padded");
            }
        }
    }
}

/// With the key equal to the main signal, keyed and unkeyed blocks see the
/// same detector input, so alternating them must match an unkeyed run bit
/// for bit. This holds only if every bit of detector state carries over.
#[test]
fn keyed_and_unkeyed_blocks_share_one_detector() {
    const F: usize = 30_000;
    let sizes = [100usize, 37, 480, 64, 1000, 7, 513];
    for channels in [1usize, 2] {
        let main: Vec<Vec<f32>> = (0..channels)
            .map(|i| stepped(F, 100 + i as u32, 2_500, &[0.05, 1.0, 0.3, 0.8]))
            .collect();
        let config = with(|s| s.knee_db = 6.0);

        let mut reference = main.clone();
        {
            let mut refs: Vec<&mut [f32]> =
                reference.iter_mut().map(|v| v.as_mut_slice()).collect();
            make(48_000, channels, config).process(&mut refs).unwrap();
        }

        let mut mixed = main.clone();
        let mut c = make(48_000, channels, config);
        let (mut at, mut keyed, mut n) = (0, false, 0);
        while at < F {
            let end = (at + sizes[n % sizes.len()]).min(F);
            let key: Vec<&[f32]> = main.iter().map(|ch| &ch[at..end]).collect();
            let mut chans: Vec<&mut [f32]> = mixed.iter_mut().map(|ch| &mut ch[at..end]).collect();
            if keyed {
                c.process_with_sidechain(&mut chans, &key).unwrap();
            } else {
                c.process(&mut chans).unwrap();
            }
            at = end;
            keyed = !keyed;
            n += 1;
        }
        assert_eq!(
            all_bits(&mixed),
            all_bits(&reference),
            "{channels} channels"
        );
    }
}

/// With a key at a different level, each frame's change in gain reduction
/// stays within what one step of the attack or release smoothing allows.
#[test]
fn switching_between_keyed_and_unkeyed_blocks_moves_the_gain_smoothly() {
    let rate = 48_000.0f64;
    let config = base();
    let take = |ms: f32| 1.0 - (-1.0 / (ms as f64 * rate / 1000.0)).exp();
    let slope = 1.0 - 1.0 / config.ratio as f64;
    // 0 dBFS, the loudest level used here, is 20 dB over the threshold.
    let largest_over = 20.0;
    // The slack covers the gain arithmetic, not a jump in state.
    let slack = 1e-3;
    let attack_step = slope * largest_over * take(config.attack_ms) + slack;
    let release_step = slope * largest_over * take(config.release_ms) + slack;

    let sizes = [100usize, 37, 480, 64, 1000, 7, 513];
    for (main_level, key_level) in [(0.5f32, 1.0f32), (1.0, 0.5)] {
        let mut c = make(48_000, 1, config);
        let key = vec![key_level; 1000];
        let (mut previous, mut frame, mut keyed) = (0.0f64, 0usize, false);
        for &size in sizes.iter().cycle().take(70) {
            let mut x = vec![main_level; size];
            if keyed {
                c.process_with_sidechain(&mut [&mut x[..]], &[&key[..size]])
                    .unwrap();
            } else {
                c.process(&mut [&mut x[..]]).unwrap();
            }
            for &y in &x {
                let gr = -db(y as f64 / main_level as f64);
                let step = gr - previous;
                assert!(
                    step <= attack_step && -step <= release_step,
                    "main {main_level}, key {key_level}: step of {step} dB at frame {frame}"
                );
                previous = gr;
                frame += 1;
            }
            keyed = !keyed;
        }
    }
}

// ---------- the linear-excess curve and rectified-average detector ----------

/// One row of the measured probe table.
struct Probe {
    /// Threshold as a linear amplitude.
    threshold: f64,
    kept: f64,
    input_dbfs: f64,
    gain_db: f64,
}

const PROBE_TABLE: &str = include_str!("data/linear-excess-probes.tsv");

fn read_probes() -> Vec<Probe> {
    PROBE_TABLE
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let v: Vec<f64> = line
                .split_whitespace()
                .map(|f| f.parse().unwrap())
                .collect();
            assert_eq!(v.len(), 4, "bad probe line: {line}");
            Probe {
                threshold: v[0],
                kept: v[1],
                input_dbfs: v[2],
                gain_db: v[3],
            }
        })
        .collect()
}

/// The steady gain of a 1 kHz stereo sine at 48 kHz: output energy over
/// input energy for the last 100 cycles, after eight of the slower of the
/// attack and release times (and at least 800 ms).
fn probe_gain_db(p: &Probe, cycle: &[f64; 48], attack_ms: f32, release_ms: f32) -> f64 {
    const MEASURE: usize = 4_800;
    let settle = ((8.0 * attack_ms.max(release_ms) as f64 * 48.0).ceil() as usize).max(38_400);
    let config = linear(|s| {
        s.threshold_db = (20.0 * p.threshold.log10()) as f32;
        s.kept_fraction = p.kept as f32;
        s.attack_ms = attack_ms;
        s.release_ms = release_ms;
        s.hold_ms = 0.0;
        s.output_gain_db = 0.0;
        s.mix_percent = 100.0;
        s.key_gain_db = 0.0;
    });
    let peak = amp(p.input_dbfs);
    let x: Vec<f32> = (0..settle + MEASURE)
        .map(|n| (peak * cycle[n % 48]) as f32)
        .collect();
    let (mut l, mut r) = (x.clone(), x.clone());
    make(48_000, 2, config)
        .process(&mut [&mut l[..], &mut r[..]])
        .unwrap();
    let energy = |s: &[f32]| -> f64 { s[settle..].iter().map(|&v| (v as f64).powi(2)).sum() };
    10.0 * ((energy(&l) + energy(&r)) / (2.0 * energy(&x))).log10()
}

/// Runs the whole probe table at each attack/release pair (ms) and fails
/// on any probe 0.1 dB or more from the table.
fn check_probes(times: &[(f32, f32)]) {
    let probes = read_probes();
    assert_eq!(probes.len(), 1608);
    let cycle: [f64; 48] = std::array::from_fn(|n| (std::f64::consts::TAU * n as f64 / 48.0).sin());
    let cycle = &cycle;
    let jobs: Vec<(f32, f32, &Probe)> = times
        .iter()
        .flat_map(|&(a, r)| probes.iter().map(move |p| (a, r, p)))
        .collect();
    // wasm32 has no threads (a spawn there aborts the program), so the web runs the jobs one after another.
    #[cfg(target_arch = "wasm32")]
    let measured: Vec<f64> = jobs
        .iter()
        .map(|&(a, r, p)| probe_gain_db(p, cycle, a, r))
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let measured: Vec<f64> = {
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 16);
        let per = jobs.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(per)
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&(a, r, p)| probe_gain_db(p, cycle, a, r))
                            .collect::<Vec<f64>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    };

    let mut worst = 0.0f64;
    let mut failures = Vec::new();
    for (&(a, r, p), got) in jobs.iter().zip(&measured) {
        let error = (got - p.gain_db).abs();
        worst = worst.max(error);
        if error.partial_cmp(&0.1) != Some(std::cmp::Ordering::Less) {
            failures.push(format!(
                "attack {a} ms, release {r} ms, threshold {}, kept {}, input {} dBFS: \
                 got {got:.4} dB, table {:.4} dB",
                p.threshold, p.kept, p.input_dbfs, p.gain_db
            ));
        }
    }
    println!("largest probe error: {worst:.4} dB");
    assert!(
        failures.is_empty(),
        "{} probes off by 0.1 dB or more:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn linear_excess_matches_the_measured_probes() {
    check_probes(&[(100.0, 100.0)]);
}

/// The steady level is the mean magnitude whatever the attack and release,
/// so the table holds at unequal times too. A detector whose coefficient
/// follows each frame's rise or fall settles off the mean here: at
/// 1/100 ms near 0.3 dB away for a -6 dBFS sine at threshold 0.1, kept 0.75.
#[test]
fn linear_excess_matches_the_measured_probes_at_unequal_times() {
    check_probes(&[
        (1.0, 100.0),
        (10.0, 300.0),
        (100.0, 10.0),
        (0.5, 50.0),
        (200.0, 20.0),
    ]);
}

/// The reduction of a 1 kHz sine at `peak` from frame `from`, one frame at
/// a time, as metered.
fn metered_sine(c: &mut Compressor, from: usize, frames: usize, peak: f64) -> Vec<f64> {
    (from..from + frames)
        .map(|n| {
            let mut x = [(peak * (std::f64::consts::TAU * n as f64 / 48.0).sin()) as f32];
            c.process(&mut [&mut x[..]]).unwrap();
            c.gain_reduction_db() as f64
        })
        .collect()
}

/// The formula's reduction for a sine at `peak`, with `d` its mean magnitude.
fn mean_reduction_db(peak: f64, threshold: f64, kept: f64) -> f64 {
    let d = peak * std::f64::consts::FRAC_2_PI;
    if d <= threshold {
        0.0
    } else {
        -db((threshold + kept * (d - threshold)) / d)
    }
}

/// A 1 kHz sine steps from -40 to -6 dBFS and back. The time to 63.2 % of
/// the reduction after the rise depends on the attack only, and after the
/// fall on the release only; the loud reduction is the formula's at the
/// mean magnitude for every pair.
#[test]
fn linear_excess_attack_and_release_are_independent() {
    let (quiet, loud) = (amp(-40.0), amp(-6.0));
    let want = mean_reduction_db(loud, 0.1, 0.75);
    let attacks = [0.5f32, 10.0, 100.0, 200.0];
    let releases = [10.0f32, 50.0, 300.0];
    let mut rise = vec![vec![0usize; releases.len()]; attacks.len()];
    let mut fall = vec![vec![0usize; releases.len()]; attacks.len()];
    for (i, &a) in attacks.iter().enumerate() {
        for (j, &r) in releases.iter().enumerate() {
            let config = linear(|s| {
                s.threshold_db = -20.0;
                s.kept_fraction = 0.75;
                s.attack_ms = a;
                s.release_ms = r;
                s.hold_ms = 0.0;
            });
            let mut c = make(48_000, 1, config);
            let before = 12_000;
            let during = (8.0 * a.max(r) * 48.0) as usize;
            let after = (4.0 * r * 48.0) as usize;
            let head = metered_sine(&mut c, 0, before, quiet);
            assert_eq!(*head.last().unwrap(), 0.0, "{a}/{r}: quiet compressed");
            let up = metered_sine(&mut c, before, during, loud);
            let down = metered_sine(&mut c, before + during, after, quiet);

            let loud_gr = *up.last().unwrap();
            assert!(
                (loud_gr - want).abs() < 0.02,
                "{a}/{r} ms: loud reduction {loud_gr:.4} dB, mean formula {want:.4} dB"
            );
            rise[i][j] = up.iter().position(|&g| g >= 0.632 * loud_gr).unwrap();
            fall[i][j] = down.iter().position(|&g| g <= 0.368 * loud_gr).unwrap();
        }
    }
    let flat = |v: &[usize]| {
        let (lo, hi) = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
        hi - lo <= 2usize.max(hi * 3 / 100)
    };
    for (i, &a) in attacks.iter().enumerate() {
        assert!(
            flat(&rise[i]),
            "attack {a} ms: rise frames {:?} move with release",
            rise[i]
        );
    }
    for (j, &r) in releases.iter().enumerate() {
        let column: Vec<usize> = fall.iter().map(|row| row[j]).collect();
        assert!(
            flat(&column),
            "release {r} ms: fall frames {column:?} move with attack"
        );
    }
    assert!(rise[0][0] < rise[3][0] && fall[0][0] < fall[0][2]);
}

/// The steady gain is the formula's at the mean magnitude at extreme
/// attack, release and hold settings.
#[test]
fn linear_excess_steady_level_is_the_mean_for_every_hold() {
    let peak = amp(-6.0);
    let want = -mean_reduction_db(peak, 0.1, 0.75);
    for (attack_ms, release_ms) in [(0.1f32, 300.0f32), (200.0, 10.0), (0.1, 10.0)] {
        for hold_ms in [0.0f32, 10.0, 50.0] {
            let config = linear(|s| {
                s.threshold_db = -20.0;
                s.kept_fraction = 0.75;
                s.attack_ms = attack_ms;
                s.release_ms = release_ms;
                s.hold_ms = hold_ms;
            });
            let settle = (8.0 * attack_ms.max(release_ms) * 48.0) as usize + 4_800;
            let x: Vec<f32> = (0..settle + 4_800)
                .map(|n| (peak * (std::f64::consts::TAU * n as f64 / 48.0).sin()) as f32)
                .collect();
            let mut c = make(48_000, 1, config);
            let mut y = x.clone();
            for block in y.chunks_mut(512) {
                c.process(&mut [block]).unwrap();
            }
            let energy =
                |s: &[f32]| -> f64 { s[settle..].iter().map(|&v| (v as f64).powi(2)).sum() };
            let got = 10.0 * (energy(&y) / energy(&x)).log10();
            assert!(
                (got - want).abs() < 0.05,
                "{attack_ms}/{release_ms} ms, hold {hold_ms} ms: {got:.4} dB, want {want:.4} dB"
            );
        }
    }
}

/// With kept fraction 0 the gain above the threshold is `T / d`, so the
/// output gives the detector level back.
#[test]
fn rectified_average_rises_with_attack_and_falls_with_release() {
    const T: f64 = 0.001; // -60 dBFS
    let level = |y: f32, x: f32| T * x as f64 / y as f64;

    for ms in [1.0f32, 10.0, 100.0] {
        let config = linear(|s| {
            s.threshold_db = -60.0;
            s.kept_fraction = 0.0;
            s.attack_ms = ms;
            s.release_ms = 10.0;
            s.hold_ms = 0.0;
        });
        let mut c = make(48_000, 1, config);
        mono(&mut c, vec![0.01; 48_000]);
        let out = mono(&mut c, vec![1.0; (48.0 * ms * 3.0) as usize + 10]);
        let covered = |y: f32| (level(y, 1.0) - 0.01) / 0.99;
        let i = out.iter().position(|&y| covered(y) >= 0.632).unwrap();
        let tau = (i + 1) as f64 / -(1.0 - covered(out[i])).ln();
        let measured = tau / 48.0;
        assert!(
            (measured / ms as f64 - 1.0).abs() < 0.02,
            "attack set {ms} ms, measured {measured} ms"
        );
    }

    for ms in [10.0f32, 100.0, 1000.0] {
        let config = linear(|s| {
            s.threshold_db = -60.0;
            s.kept_fraction = 0.0;
            s.attack_ms = 1.0;
            s.release_ms = ms;
            s.hold_ms = 0.0;
        });
        let mut c = make(48_000, 1, config);
        mono(&mut c, vec![1.0; 24_000]);
        let out = mono(&mut c, vec![0.01; (48.0 * ms * 3.0) as usize + 10]);
        let remaining = |y: f32| (level(y, 0.01) - 0.01) / 0.99;
        let i = out.iter().position(|&y| remaining(y) <= 0.368).unwrap();
        let tau = (i + 1) as f64 / -remaining(out[i]).ln();
        let measured = tau / 48.0;
        assert!(
            (measured / ms as f64 - 1.0).abs() < 0.02,
            "release set {ms} ms, measured {measured} ms"
        );
    }

    // A 10 ms hold: the fall is recognised within about 1.5 ms (moving at
    // the release rate meanwhile), then the level is held until 480 frames
    // after the fall began, and the release is timed from there.
    let config = linear(|s| {
        s.threshold_db = -60.0;
        s.kept_fraction = 0.0;
        s.attack_ms = 1.0;
        s.release_ms = 100.0;
        s.hold_ms = 10.0;
    });
    let mut c = make(48_000, 1, config);
    mono(&mut c, vec![1.0; 24_000]);
    let out = mono(&mut c, vec![0.01; 19_200]);
    assert!(level(out[100], 0.01) > 0.98, "fell too far before the hold");
    let start = (100..out.len()).find(|&i| out[i] != out[100]).unwrap();
    assert!((479..=481).contains(&start), "hold ends at frame {start}");
    let held = level(out[start - 1], 0.01);
    let remaining = |y: f32| (level(y, 0.01) - 0.01) / (held - 0.01);
    let i = (start..out.len())
        .find(|&i| remaining(out[i]) <= 0.368)
        .unwrap();
    let tau = (i - start + 1) as f64 / -remaining(out[i]).ln();
    let measured = tau / 48.0;
    assert!(
        (measured / 100.0 - 1.0).abs() < 0.02,
        "release after hold: measured {measured} ms"
    );
}

#[test]
fn linear_excess_reads_the_key_with_its_gain() {
    // T = 0.1 (-20 dBFS), kept 0.5: a level of 0.5 gives
    // (0.1 + 0.5 * 0.4) / 0.5 = 0.6.
    let config = linear(|s| {
        s.threshold_db = -20.0;
        s.kept_fraction = 0.5;
        s.attack_ms = 1.0;
        s.hold_ms = 0.0;
    });
    let want = 0.6;

    let mut c = make(48_000, 1, config);
    let out = keyed_mono(&mut c, vec![0.1; 9600], &vec![0.5; 9600]);
    let got = out[9599] as f64 / 0.1f32 as f64;
    assert!((got - want).abs() < 1e-4, "plain key: {got}");
    let meter = c.gain_reduction_db() as f64;
    assert!((meter + db(want)).abs() < 0.001, "meter {meter}");

    // A key at 0.25 with +6.02 dB of key gain reads as 0.5.
    let gained = edit(config, |s| s.key_gain_db = db(2.0) as f32);
    let out = keyed_mono(
        &mut make(48_000, 1, gained),
        vec![0.1; 9600],
        &vec![0.25; 9600],
    );
    let got = out[9599] as f64 / 0.1f32 as f64;
    assert!((got - want).abs() < 1e-4, "gained key: {got}");

    // Two key channels read as the larger magnitude each frame.
    let mut x = vec![0.1f32; 9600];
    make(48_000, 1, config)
        .process_with_sidechain(
            &mut [&mut x[..]],
            &[&vec![-0.5; 9600][..], &vec![0.2; 9600][..]],
        )
        .unwrap();
    let got = x[9599] as f64 / 0.1f32 as f64;
    assert!((got - want).abs() < 1e-4, "two-channel key: {got}");
}

#[test]
fn linear_excess_silent_detector_and_full_kept_fraction_never_compress() {
    let mut x = noise(20_000, 120, 4.0);
    x.extend([0.0, -0.0, 1e-40, -1e-40, f32::MAX, f32::MIN_POSITIVE]);
    let silent = vec![0.0f32; x.len()];

    // A silent key, at the lowest threshold and kept fraction 0, with and
    // without hold and key gain.
    for (hold_ms, key_gain_db) in [(0.0f32, 0.0f32), (10.0, 24.0)] {
        let config = linear(|s| {
            s.threshold_db = -60.0;
            s.kept_fraction = 0.0;
            s.hold_ms = hold_ms;
            s.key_gain_db = key_gain_db;
        });
        let mut c = make(48_000, 1, config);
        let y = keyed_mono(&mut c, x.clone(), &silent);
        assert_eq!(bits(&y), bits(&x), "hold {hold_ms}, key gain {key_gain_db}");
        assert_eq!(c.gain_reduction_db(), 0.0);
    }

    // Silent main input.
    let mut c = make(48_000, 1, linear(|s| s.threshold_db = -60.0));
    assert!(mono(&mut c, silent.clone()).iter().all(|&v| v == 0.0));
    assert_eq!(c.gain_reduction_db(), 0.0);

    // Kept fraction 1, unkeyed and with a loud key.
    let full = linear(|s| {
        s.threshold_db = -60.0;
        s.kept_fraction = 1.0;
    });
    let mut c = make(48_000, 1, full);
    assert_eq!(bits(&mono(&mut c, x.clone())), bits(&x));
    assert_eq!(c.gain_reduction_db(), 0.0);
    let loud = vec![100.0f32; x.len()];
    let mut c = make(48_000, 1, edit(full, |s| s.key_gain_db = 24.0));
    assert_eq!(bits(&keyed_mono(&mut c, x.clone(), &loud)), bits(&x));
}

#[test]
fn new_settings_are_brought_into_range() {
    let d = CompressorConfig::new();
    assert_eq!(d.curve, CurveMode::Decibel);
    assert_eq!(d.kept_fraction, 0.5);
    assert_eq!(CurveMode::default(), CurveMode::Decibel);

    let mut c = make(48_000, 1, base());
    assert_eq!(c.curve(), CurveMode::Decibel);
    assert_eq!(c.kept_fraction(), 0.5);
    c.set_curve(CurveMode::LinearExcess);
    assert_eq!(c.curve(), CurveMode::LinearExcess);

    c.set_kept_fraction(0.3);
    assert_eq!(c.kept_fraction(), 0.3);
    c.set_kept_fraction(f32::NAN);
    assert_eq!(c.kept_fraction(), 0.3);
    for v in [-0.001, -1e9, f32::NEG_INFINITY] {
        c.set_kept_fraction(v);
        assert_eq!(c.kept_fraction(), 0.0);
    }
    c.set_kept_fraction(f32::NAN);
    assert_eq!(c.kept_fraction(), 0.0);
    for v in [1.001, 1e9, f32::INFINITY] {
        c.set_kept_fraction(v);
        assert_eq!(c.kept_fraction(), 1.0);
    }
    c.set_kept_fraction(f32::NAN);
    assert_eq!(c.kept_fraction(), 1.0);

    for (given, kept) in [(7.0f32, 1.0f32), (-2.0, 0.0), (f32::NAN, 0.5), (0.25, 0.25)] {
        let c = make(48_000, 1, linear(|s| s.kept_fraction = given));
        assert_eq!(c.kept_fraction(), kept, "given {given}");
        assert_eq!(c.curve(), CurveMode::LinearExcess);
    }
}

/// The default curve is untouched by the new settings, so its output stays
/// bit-identical to 0.2.0 (see also the recorded hashes below).
#[test]
fn decibel_curve_ignores_the_new_settings() {
    let x = stepped(30_000, 130, 3_000, &[0.05, 1.0, 0.3, 0.8]);
    let key = stepped(30_000, 131, 2_000, &[1.0, 0.1, 0.6]);
    let plain = mono(&mut make(48_000, 1, base()), x.clone());
    let plain_keyed = keyed_mono(&mut make(48_000, 1, base()), x.clone(), &key);
    for kept in [0.0f32, 1.0] {
        let config = with(|s| s.kept_fraction = kept);
        assert_eq!(
            bits(&mono(&mut make(48_000, 1, config), x.clone())),
            bits(&plain)
        );
        assert_eq!(
            bits(&keyed_mono(&mut make(48_000, 1, config), x.clone(), &key)),
            bits(&plain_keyed)
        );
    }

    // Changed mid-stream.
    let mut c = make(48_000, 1, base());
    let mut y = mono(&mut c, x[..15_000].to_vec());
    c.set_kept_fraction(0.0);
    y.extend(mono(&mut c, x[15_000..].to_vec()));
    assert_eq!(bits(&y), bits(&plain));

    // A round trip through the other curve before any audio.
    let mut c = make(48_000, 1, base());
    c.set_curve(CurveMode::LinearExcess);
    c.set_curve(CurveMode::Decibel);
    assert_eq!(bits(&mono(&mut c, x.clone())), bits(&plain));

    // Built on the other curve, switched, then reset.
    let mut c = make(48_000, 1, linear(|_| {}));
    mono(&mut c, x[..5_000].to_vec());
    c.set_curve(CurveMode::Decibel);
    c.reset();
    assert_eq!(bits(&mono(&mut c, x.clone())), bits(&plain));
}

/// On a steady input, each frame's change in gain reduction after a switch
/// stays within one step of the attack (as it grows) or the release (as it
/// shrinks), and the gain settles where a fresh compressor would.
#[test]
fn switching_curve_or_kept_fraction_moves_the_gain_at_attack_and_release_rates() {
    type Change = fn(&mut Compressor);
    let start = with(|s| {
        s.threshold_db = -40.0;
        s.ratio = 20.0;
        s.knee_db = 0.0;
        s.attack_ms = 20.0;
        s.release_ms = 200.0;
        s.hold_ms = 10.0;
        s.kept_fraction = 0.5;
    });
    let lin = edit(start, |s| s.curve = CurveMode::LinearExcess);
    let gentle = edit(start, |s| {
        s.ratio = 1.5;
        s.kept_fraction = 0.0;
    });
    let cases: [(&str, CompressorConfig, Change, CompressorConfig); 6] = [
        (
            "decibel to linear",
            start,
            |c| c.set_curve(CurveMode::LinearExcess),
            lin,
        ),
        (
            "linear to decibel",
            lin,
            |c| c.set_curve(CurveMode::Decibel),
            start,
        ),
        (
            "gentle decibel to hard linear",
            gentle,
            |c| c.set_curve(CurveMode::LinearExcess),
            edit(gentle, |s| s.curve = CurveMode::LinearExcess),
        ),
        (
            "kept fraction down",
            edit(lin, |s| s.kept_fraction = 1.0),
            |c| c.set_kept_fraction(0.0),
            edit(lin, |s| s.kept_fraction = 0.0),
        ),
        (
            "kept fraction up",
            edit(lin, |s| s.kept_fraction = 0.0),
            |c| c.set_kept_fraction(1.0),
            edit(lin, |s| s.kept_fraction = 1.0),
        ),
        (
            "there and back",
            start,
            |c| {
                c.set_curve(CurveMode::LinearExcess);
                c.set_curve(CurveMode::Decibel);
            },
            start,
        ),
    ];

    let take = |ms: f64| 1.0 - (-1.0 / (ms * 48.0)).exp();
    // 0.5 is 34 dB over the threshold: no case reduces by more than that.
    let largest = 40.0;
    let rise = largest * take(20.0) + 1e-3;
    let fall = largest * take(200.0) + 1e-3;
    const BEFORE: usize = 24_000;
    const AFTER: usize = 192_000;

    for (name, config, change, last) in cases {
        let mut c = make(48_000, 1, config);
        let mut out = mono(&mut c, vec![0.5; BEFORE]).split_off(BEFORE - 1000);
        change(&mut c);
        out.extend(mono(&mut c, vec![0.5; AFTER]));

        assert_no_step(name, &out);
        let gr: Vec<f64> = out.iter().map(|&y| -db(y as f64 / 0.5)).collect();
        for (i, w) in gr.windows(2).enumerate() {
            let step = w[1] - w[0];
            assert!(
                step <= rise && -step <= fall,
                "{name}: step of {step} dB at frame {i}"
            );
        }

        let fresh = mono(&mut make(48_000, 1, last), vec![0.5; BEFORE + AFTER]);
        let off = db(*out.last().unwrap() as f64 / *fresh.last().unwrap() as f64);
        assert!(off.abs() < 0.05, "{name}: settled {off} dB away");
    }
}

/// Counts allocator calls; locks and system calls are not observed by this
/// check, but none of these calls take a lock or make a system call.
#[test]
fn linear_excess_calls_do_not_allocate() {
    let mut c = make(48_000, 2, base());
    let (mut l, mut r) = (noise(512, 140, 1.0), noise(512, 141, 1.0));
    let key = noise(512, 142, 1.0);
    let key2 = noise(512, 143, 0.5);

    let before = ALLOCATOR_CALLS.with(|n| n.get());
    let a = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_curve(CurveMode::LinearExcess);
    let b = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_kept_fraction(0.1);
    c.set_threshold_db(-30.0);
    let d = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]]);
    c.set_key_gain_db(6.0);
    let e = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..], &key2[..]]);
    c.set_hold_ms(0.0);
    c.set_attack_ms(3.0);
    c.set_release_ms(300.0);
    let f = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_curve(CurveMode::Decibel);
    let g = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_curve(CurveMode::LinearExcess);
    let meter = c.gain_reduction_db();
    c.reset();
    let h = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key2[..]]);
    let after = ALLOCATOR_CALLS.with(|n| n.get());

    assert!(a.is_ok() && b.is_ok() && d.is_ok() && e.is_ok());
    assert!(f.is_ok() && g.is_ok() && h.is_ok());
    assert!(meter >= 0.0);
    assert_eq!(before, after);
}

// ---------- the shorter attack and release floors ----------

const RATES: [u32; 5] = [8_000, 44_100, 48_000, 96_000, 192_000];
/// Every attack setting of the short-time table, in ms.
const SHORT_ATTACKS: [f32; 4] = [0.05, 0.1, 0.3, 1.0];
/// The attack settings whose timing and overshoot are bounded, in ms.
const TIMED_ATTACKS: [f32; 2] = [0.3, 1.0];
/// The release settings of the short-time table, in ms.
const SHORT_RELEASES: [f32; 5] = [0.5, 1.0, 2.0, 5.0, 10.0];
/// Frames in one cycle of the 1 kHz test tone at 48 kHz.
const CYCLE: usize = 48;

/// A time setting in frames at `rate`.
fn frames_of(ms: f32, rate: u32) -> f64 {
    ms as f64 * rate as f64 / 1000.0
}

/// Within 10 % of `want` frames, or within one frame where 10 % is less.
fn near_frames(got: f64, want: f64) -> bool {
    (got - want).abs() <= (0.1 * want).max(1.0)
}

#[test]
fn attack_and_release_have_the_new_floors() {
    let d = CompressorConfig::new();
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        for (given, kept) in [
            ((0.05f32, 0.5f32), (0.05f32, 0.5f32)),
            ((0.0499, 0.499), (0.05, 0.5)),
            ((0.0, 0.0), (0.05, 0.5)),
            ((-5.0, -5.0), (0.05, 0.5)),
            ((f32::NEG_INFINITY, f32::NEG_INFINITY), (0.05, 0.5)),
            ((0.07, 0.75), (0.07, 0.75)),
            ((0.1, 10.0), (0.1, 10.0)),
            ((1e9, f32::INFINITY), (200.0, 2000.0)),
            ((f32::NAN, f32::NAN), (d.attack_ms, d.release_ms)),
        ] {
            let c = make(
                48_000,
                1,
                with(|s| {
                    s.curve = curve;
                    s.attack_ms = given.0;
                    s.release_ms = given.1;
                }),
            );
            assert_eq!(
                (c.attack_ms(), c.release_ms()),
                kept,
                "{curve:?}, given {given:?}"
            );
        }

        let mut c = make(48_000, 1, with(|s| s.curve = curve));
        c.set_attack_ms(0.06);
        assert_eq!(c.attack_ms(), 0.06);
        c.set_attack_ms(f32::NAN);
        assert_eq!(c.attack_ms(), 0.06);
        for v in [0.0499, 0.0, -1e9, f32::NEG_INFINITY] {
            c.set_attack_ms(v);
            assert_eq!(c.attack_ms(), 0.05, "{curve:?}: attack {v}");
        }
        c.set_attack_ms(f32::NAN);
        assert_eq!(c.attack_ms(), 0.05);

        c.set_release_ms(0.6);
        assert_eq!(c.release_ms(), 0.6);
        c.set_release_ms(f32::NAN);
        assert_eq!(c.release_ms(), 0.6);
        for v in [0.499, 0.0, -1e9, f32::NEG_INFINITY] {
            c.set_release_ms(v);
            assert_eq!(c.release_ms(), 0.5, "{curve:?}: release {v}");
        }
        c.set_release_ms(f32::NAN);
        assert_eq!(c.release_ms(), 0.5);
    }
}

/// The short times take effect, keyed and unkeyed, and the keyed path with
/// the key equal to the main signal matches the unkeyed one bit for bit.
#[test]
fn short_times_apply_keyed_and_unkeyed() {
    let x = stepped(24_000, 160, 1_500, &[0.05, 1.0, 0.3, 0.8]);
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let short = with(|s| {
            s.curve = curve;
            s.attack_ms = 0.05;
            s.release_ms = 0.5;
            s.hold_ms = 0.0;
        });
        let plain = mono(&mut make(48_000, 1, short), x.clone());
        let keyed = keyed_mono(&mut make(48_000, 1, short), x.clone(), &x);
        assert_eq!(bits(&keyed), bits(&plain), "{curve:?}");

        let old_floors = edit(short, |s| {
            s.attack_ms = 0.1;
            s.release_ms = 10.0;
        });
        let old = mono(&mut make(48_000, 1, old_floors), x.clone());
        assert_ne!(
            bits(&old),
            bits(&plain),
            "{curve:?}: the short times had no effect"
        );
    }
}

/// Under the linear-excess curve, attack settings below 0.1 ms act as
/// 0.1 ms, at short and long releases. The setting still reads back as
/// given, and the decibel curve still uses it.
#[test]
fn linear_excess_attack_below_a_tenth_acts_as_a_tenth() {
    let x = stepped(24_000, 170, 1_500, &[0.05, 1.0, 0.3, 0.8]);
    for release_ms in [0.5f32, 10.0, 100.0] {
        let run = |curve: CurveMode, attack_ms: f32| {
            let config = with(|s| {
                s.curve = curve;
                s.attack_ms = attack_ms;
                s.release_ms = release_ms;
                s.hold_ms = 0.0;
            });
            let mut c = make(48_000, 1, config);
            assert_eq!(c.attack_ms(), attack_ms);
            mono(&mut c, x.clone())
        };
        let tenth = bits(&run(CurveMode::LinearExcess, 0.1));
        for a in [0.05f32, 0.07, 0.0999] {
            assert_eq!(
                bits(&run(CurveMode::LinearExcess, a)),
                tenth,
                "attack {a} ms, release {release_ms} ms"
            );
        }
        assert_ne!(
            bits(&run(CurveMode::Decibel, 0.05)),
            bits(&run(CurveMode::Decibel, 0.1)),
            "decibel curve, release {release_ms} ms"
        );
    }
}

#[test]
fn decibel_short_attack_and_release_are_honoured_at_every_rate() {
    for rate in RATES {
        for ms in [0.05f32, 0.07] {
            let mut c = make(rate, 1, with(|s| s.attack_ms = ms));
            mono(&mut c, vec![0.01; 1000]);
            let want = frames_of(ms, rate);
            let out = mono(&mut c, vec![1.0; (want * 2.0) as usize + 10]);

            let covered = |y: f32| -db(y as f64) / 15.0;
            let i = out.iter().position(|&y| covered(y) >= 0.632).unwrap();
            let tau = (i + 1) as f64 / -(1.0 - covered(out[i])).ln();
            assert!(
                near_frames(tau, want),
                "{rate} Hz: attack {ms} ms is {want} frames, measured {tau}"
            );
        }
        for ms in [0.5f32, 1.0, 2.0, 5.0] {
            let mut c = make(rate, 1, with(|s| s.release_ms = ms));
            mono(&mut c, vec![1.0; rate as usize / 10]);
            let want = frames_of(ms, rate);
            let frames = (rate as f64 * 0.03) as usize + (want * 3.0) as usize + 10;
            let out = mono(&mut c, vec![0.01; frames]);

            let gr = |y: f32| -db(y as f64 / 0.01f32 as f64);
            let start = out.iter().position(|&y| gr(y) < 15.0 - 1e-4).unwrap();
            let hold = rate as f64 * 0.010;
            assert!(
                start as f64 >= hold - 1.0 && start as f64 <= hold * 1.125 + 9.0,
                "{rate} Hz: release {ms} ms: hold {start} frames"
            );
            let i = out.iter().position(|&y| gr(y) <= 15.0 * 0.368).unwrap();
            let tau = (i - start + 1) as f64 / -(gr(out[i]) / 15.0).ln();
            assert!(
                near_frames(tau, want),
                "{rate} Hz: release {ms} ms is {want} frames, measured {tau}"
            );
        }
    }
}

/// With kept fraction 0 the gain above the threshold is `T / d`, so the
/// output gives the detector level back. On a steady input the rectified
/// average follows a 0.3 ms attack and the short releases as a one-pole
/// average. At 0.05 and 0.1 ms the level stays finite and reaches the input,
/// and the shorter setting is no slower.
#[test]
fn rectified_average_follows_short_times_on_a_steady_input() {
    const T: f64 = 0.001; // -60 dBFS
    let level = |y: f32, x: f32| T * x as f64 / y as f64;
    let covered = |y: f32| (level(y, 1.0) - 0.01) / 0.99;
    let rise = |ms: f32, frames: usize| {
        let config = linear(|s| {
            s.threshold_db = -60.0;
            s.kept_fraction = 0.0;
            s.attack_ms = ms;
            s.release_ms = 10.0;
            s.hold_ms = 0.0;
        });
        let mut c = make(48_000, 1, config);
        mono(&mut c, vec![0.01; 48_000]);
        mono(&mut c, vec![1.0; frames])
    };

    let ms = 0.3f32;
    let out = rise(ms, (48.0 * ms * 3.0) as usize + 10);
    let i = out.iter().position(|&y| covered(y) >= 0.632).unwrap();
    let tau = (i + 1) as f64 / -(1.0 - covered(out[i])).ln();
    let want = frames_of(ms, 48_000);
    assert!(
        (tau / want - 1.0).abs() < 0.02,
        "attack set {ms} ms ({want} frames), measured {tau} frames"
    );

    let mut reached = Vec::new();
    for ms in [0.05f32, 0.1] {
        let out = rise(ms, 4_800);
        assert!(
            out.iter().all(|y| y.is_finite() && *y > 0.0),
            "attack {ms} ms: not finite"
        );
        let i = out
            .iter()
            .position(|&y| covered(y) >= 0.632)
            .unwrap_or_else(|| panic!("attack {ms} ms: never reached 63 %"));
        let end = level(out[out.len() - 1], 1.0);
        assert!((end - 1.0).abs() < 0.01, "attack {ms} ms: ends at {end}");
        reached.push(i);
    }
    assert!(reached[0] <= reached[1], "rise frames {reached:?}");

    for ms in [0.5f32, 1.0, 2.0, 5.0] {
        let config = linear(|s| {
            s.threshold_db = -60.0;
            s.kept_fraction = 0.0;
            s.attack_ms = 1.0;
            s.release_ms = ms;
            s.hold_ms = 0.0;
        });
        let mut c = make(48_000, 1, config);
        mono(&mut c, vec![1.0; 24_000]);
        let out = mono(&mut c, vec![0.01; (48.0 * ms * 3.0) as usize + 10]);
        let remaining = |y: f32| (level(y, 0.01) - 0.01) / 0.99;
        let i = out.iter().position(|&y| remaining(y) <= 0.368).unwrap();
        let tau = (i + 1) as f64 / -remaining(out[i]).ln();
        let want = frames_of(ms, 48_000);
        assert!(
            (tau / want - 1.0).abs() < 0.02,
            "release set {ms} ms ({want} frames), measured {tau} frames"
        );
    }
}

/// Processes a 1 kHz sine at `peak` one frame at a time from frame `from`,
/// returning the input, the output and the metered reduction of each frame.
fn sine_frames(
    c: &mut Compressor,
    from: usize,
    frames: usize,
    peak: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f64>) {
    let mut input = Vec::with_capacity(frames);
    let mut output = Vec::with_capacity(frames);
    let mut meter = Vec::with_capacity(frames);
    for n in from..from + frames {
        let x = (peak * (std::f64::consts::TAU * n as f64 / 48.0).sin()) as f32;
        let mut y = [x];
        c.process(&mut [&mut y[..]]).unwrap();
        input.push(x);
        output.push(y[0]);
        meter.push(c.gain_reduction_db() as f64);
    }
    (input, output, meter)
}

/// Frames from a step until `values` first reaches `target`, interpolated
/// between frames. `values` holds one value per frame after the step (the
/// first after one frame); `start` is the value at the step.
fn frames_to(start: f64, values: &[f64], target: f64) -> f64 {
    let rising = target > start;
    let reached = |v: f64| if rising { v >= target } else { v <= target };
    let i = values
        .iter()
        .position(|&v| reached(v))
        .expect("the target is never reached");
    let before = if i == 0 { start } else { values[i - 1] };
    i as f64 + (target - before) / (values[i] - before)
}

/// The reduction in dB over a stretch, from output over input energy.
fn cycle_reduction_db(x: &[f32], y: &[f32]) -> f64 {
    let energy = |s: &[f32]| -> f64 { s.iter().map(|&v| (v as f64).powi(2)).sum() };
    -10.0 * (energy(y) / energy(x)).log10()
}

/// The largest reduction over any whole cycle within `x` and `y`.
fn largest_cycle_reduction_db(x: &[f32], y: &[f32]) -> f64 {
    (0..=x.len() - CYCLE)
        .map(|i| cycle_reduction_db(&x[i..i + CYCLE], &y[i..i + CYCLE]))
        .fold(f64::MIN, f64::max)
}

/// The linear-excess step test: threshold -20 dB, kept fraction 0.75, no
/// hold.
fn step_config(attack_ms: f32, release_ms: f32) -> CompressorConfig {
    linear(|s| {
        s.threshold_db = -20.0;
        s.kept_fraction = 0.75;
        s.attack_ms = attack_ms;
        s.release_ms = release_ms;
        s.hold_ms = 0.0;
    })
}

/// What a 1 kHz sine stepping from -40 to -6 dBFS and back does.
struct StepResponse {
    /// Frames to 63.2 % of the rise in metered reduction, in dB, towards
    /// the mean formula's value.
    rise: f64,
    /// Frames to 63.2 % of the fall in metered reduction, in dB, from its
    /// value at the step.
    fall: f64,
    /// The largest metered reduction, frame by frame, while loud and after.
    /// This includes the waveform ripple of short times.
    largest_db: f64,
    /// The largest reduction over any whole cycle while loud or after,
    /// from output over input energy.
    largest_cycle_db: f64,
    /// The reduction over the last whole cycle while loud.
    last_cycle_db: f64,
    /// Whether every output sample and meter reading was finite.
    finite: bool,
}

fn step_response(attack_ms: f32, release_ms: f32) -> StepResponse {
    let (quiet, loud) = (amp(-40.0), amp(-6.0));
    let mut c = make(48_000, 1, step_config(attack_ms, release_ms));
    let slower = attack_ms.max(release_ms) as f64;
    let before = ((8.0 * slower * 48.0) as usize).max(12_000).div_ceil(CYCLE) * CYCLE;
    let during = (((8.0 * slower * 48.0) as usize).max(19_200) + 4_800).div_ceil(CYCLE) * CYCLE;
    let after = ((8.0 * release_ms as f64 * 48.0) as usize).max(4_800);

    let (_, _, head) = sine_frames(&mut c, 0, before, quiet);
    assert_eq!(
        *head.last().unwrap(),
        0.0,
        "{attack_ms}/{release_ms} ms: quiet compressed"
    );
    let (x_up, y_up, up) = sine_frames(&mut c, before, during, loud);
    let (x_down, y_down, down) = sine_frames(&mut c, before + during, after, quiet);

    let finite = y_up.iter().chain(&y_down).all(|v| v.is_finite())
        && up.iter().chain(&down).all(|v| v.is_finite());
    let target = mean_reduction_db(loud, 0.1, 0.75);
    let at_fall = *up.last().unwrap();
    StepResponse {
        rise: frames_to(0.0, &up, 0.632 * target),
        fall: frames_to(at_fall, &down, 0.368 * at_fall),
        largest_db: up.iter().chain(&down).copied().fold(0.0, f64::max),
        largest_cycle_db: largest_cycle_reduction_db(&x_up, &y_up)
            .max(largest_cycle_reduction_db(&x_down, &y_down)),
        last_cycle_db: cycle_reduction_db(&x_up[during - CYCLE..], &y_up[during - CYCLE..]),
        finite,
    }
}

/// At attack 0.3 and 1 ms and every short release, the times to 63.2 %
/// follow the settings in the same proportion as at 100 ms, within 10 % or
/// one frame, and each column is flat across the other setting.
#[test]
fn linear_excess_short_times_follow_the_setting() {
    let reference = step_response(100.0, 100.0);
    let attack_multiple = reference.rise / frames_of(100.0, 48_000);
    let release_multiple = reference.fall / frames_of(100.0, 48_000);
    println!("at 100 ms: rise {attack_multiple:.4} x, fall {release_multiple:.4} x");

    let mut rise = [[0.0f64; SHORT_RELEASES.len()]; TIMED_ATTACKS.len()];
    let mut fall = [[0.0f64; SHORT_RELEASES.len()]; TIMED_ATTACKS.len()];
    let mut failures = Vec::new();
    for (i, &a) in TIMED_ATTACKS.iter().enumerate() {
        for (j, &r) in SHORT_RELEASES.iter().enumerate() {
            let s = step_response(a, r);
            rise[i][j] = s.rise;
            fall[i][j] = s.fall;
            let want_rise = attack_multiple * frames_of(a, 48_000);
            let want_fall = release_multiple * frames_of(r, 48_000);
            println!(
                "attack {a} ms, release {r} ms: rise {:.2} frames (want {want_rise:.2}), \
                 fall {:.2} frames (want {want_fall:.2})",
                s.rise, s.fall
            );
            if !near_frames(s.rise, want_rise) {
                failures.push(format!(
                    "attack {a} ms, release {r} ms: rise {:.2} frames, want {want_rise:.2}",
                    s.rise
                ));
            }
            if !near_frames(s.fall, want_fall) {
                failures.push(format!(
                    "attack {a} ms, release {r} ms: fall {:.2} frames, want {want_fall:.2}",
                    s.fall
                ));
            }
        }
    }

    let flat = |v: &[f64]| {
        let lo = v.iter().copied().fold(f64::MAX, f64::min);
        let hi = v.iter().copied().fold(f64::MIN, f64::max);
        hi - lo <= 2.0f64.max(0.03 * hi)
    };
    for (i, &a) in TIMED_ATTACKS.iter().enumerate() {
        if !flat(&rise[i]) {
            failures.push(format!(
                "attack {a} ms: rise frames {:?} move with release",
                rise[i]
            ));
        }
    }
    for (j, &r) in SHORT_RELEASES.iter().enumerate() {
        let column: Vec<f64> = fall.iter().map(|row| row[j]).collect();
        if !flat(&column) {
            failures.push(format!(
                "release {r} ms: fall frames {column:?} move with attack"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} timing failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// At attack 0.05 and 0.1 ms, at every short release: the output stays
/// finite, the loud level settles at the mean (no runaway), and a shorter
/// attack never rises more slowly (compared across 0.05, 0.1, 0.3 and 1 ms).
#[test]
fn linear_excess_shortest_attacks_are_stable_and_monotone() {
    let steady = mean_reduction_db(amp(-6.0), 0.1, 0.75);
    let mut failures = Vec::new();
    for r in SHORT_RELEASES {
        let mut rises = Vec::new();
        for a in SHORT_ATTACKS {
            let s = step_response(a, r);
            if !s.finite {
                failures.push(format!("attack {a} ms, release {r} ms: not finite"));
            }
            if (s.last_cycle_db - steady).abs() >= 0.05 {
                failures.push(format!(
                    "attack {a} ms, release {r} ms: settles at {:.4} dB, steady {steady:.4} dB",
                    s.last_cycle_db
                ));
            }
            rises.push(s.rise);
        }
        println!("release {r} ms: rise frames {rises:?} for attacks {SHORT_ATTACKS:?}");
        for k in 1..rises.len() {
            if rises[k - 1] > rises[k] {
                failures.push(format!(
                    "release {r} ms: attack {} ms rises in {:.2} frames, \
                     attack {} ms in {:.2}",
                    SHORT_ATTACKS[k - 1],
                    rises[k - 1],
                    SHORT_ATTACKS[k],
                    rises[k]
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The steady reduction at every pair of the short-time table, with and
/// without hold, is within 0.05 dB of the mean-magnitude formula.
#[test]
fn linear_excess_steady_level_at_short_times_is_the_mean() {
    const SETTLE: usize = 19_200;
    let peak = amp(-6.0);
    let want = mean_reduction_db(peak, 0.1, 0.75);
    let x: Vec<f32> = (0..SETTLE + 4_800)
        .map(|n| (peak * (std::f64::consts::TAU * n as f64 / 48.0).sin()) as f32)
        .collect();

    let mut failures = Vec::new();
    for a in SHORT_ATTACKS {
        for r in SHORT_RELEASES {
            for hold_ms in [0.0f32, 10.0] {
                let config = edit(step_config(a, r), |s| s.hold_ms = hold_ms);
                let mut c = make(48_000, 1, config);
                let mut y = x.clone();
                for block in y.chunks_mut(512) {
                    c.process(&mut [block]).unwrap();
                }
                let got = cycle_reduction_db(&x[SETTLE..], &y[SETTLE..]);
                if (got - want).abs().partial_cmp(&0.05) != Some(std::cmp::Ordering::Less) {
                    failures.push(format!(
                        "attack {a} ms, release {r} ms, hold {hold_ms} ms: \
                         {got:.4} dB, want {want:.4} dB"
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} steady levels off the mean:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// At attack 0.3 and 1 ms and every short release, the gain over any whole
/// cycle never passes the steady value by more than 0.1 dB. The largest
/// frame-by-frame meter reading, which includes the waveform ripple of
/// short times, is printed for information.
#[test]
fn linear_excess_short_times_do_not_overshoot() {
    let steady = mean_reduction_db(amp(-6.0), 0.1, 0.75);
    let mut failures = Vec::new();
    for a in TIMED_ATTACKS {
        for r in SHORT_RELEASES {
            let s = step_response(a, r);
            println!(
                "attack {a} ms, release {r} ms: largest cycle {:.4} dB, \
                 largest frame {:.4} dB, steady {steady:.4} dB",
                s.largest_cycle_db, s.largest_db
            );
            if s.largest_cycle_db > steady + 0.1 {
                failures.push(format!(
                    "attack {a} ms, release {r} ms: {:.4} dB over a cycle, steady {steady:.4} dB",
                    s.largest_cycle_db
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} overshoots:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// One row of the table of pairs the application requests.
struct RequestedPair {
    stored_attack_ms: f64,
    stored_release_ms: f64,
    attack_ms: f32,
    release_ms: f32,
    rise_ms: f64,
    fall_ms: f64,
}

const REQUESTED_PAIRS: &str = include_str!("data/requested-short-pairs.tsv");

fn read_requested_pairs() -> Vec<RequestedPair> {
    REQUESTED_PAIRS
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(f.len(), 6, "bad pair line: {line}");
            RequestedPair {
                stored_attack_ms: f[0].parse().unwrap(),
                stored_release_ms: f[1].parse().unwrap(),
                attack_ms: f[2].parse().unwrap(),
                release_ms: f[3].parse().unwrap(),
                rise_ms: f[4].parse().unwrap(),
                fall_ms: f[5].parse().unwrap(),
            }
        })
        .collect()
}

/// Stored attack times, in ms, whose rise is allowed 12 % instead of 10 %.
///
/// Their targets fall between two half-cycles of the 1 kHz test tone. There
/// the component's rise to 63 % jumps by half a period as the attack setting
/// changes, so no setting lands within 10 %.
const HALF_CYCLE_STEP_STORED_ATTACK_MS: (f64, f64) = (1.5, 2.5);

/// Within `share` of `want` frames, or within one frame where that is less.
fn near_frames_within(got: f64, want: f64, share: f64) -> bool {
    (got - want).abs() <= (share * want).max(1.0)
}

/// For each requested pair, under the step test, the rise and fall times to
/// 63.2 % of the reduction (in dB) are within 10 % of the row's targets, or
/// within one frame at 48 kHz. The one exception is the rise for a stored
/// attack of 1.5 to 2.5 ms, which may be within 12 %. Its target falls
/// between two half-cycles of the 1 kHz tone, where the component's rise
/// jumps by half a period.
#[test]
fn requested_pairs_rise_and_fall_on_target() {
    let pairs = read_requested_pairs();
    assert_eq!(pairs.len(), 72);
    let (band_low, band_high) = HALF_CYCLE_STEP_STORED_ATTACK_MS;
    let mut failures = Vec::new();
    for p in &pairs {
        let s = step_response(p.attack_ms, p.release_ms);
        assert!(
            s.finite,
            "set {}/{} ms: not finite",
            p.attack_ms, p.release_ms
        );
        let want_rise = p.rise_ms * 48.0;
        let want_fall = p.fall_ms * 48.0;
        let rise_share = if (band_low..=band_high).contains(&p.stored_attack_ms) {
            0.12
        } else {
            0.1
        };
        let name = format!(
            "stored {}/{} ms, set {}/{} ms",
            p.stored_attack_ms, p.stored_release_ms, p.attack_ms, p.release_ms
        );
        println!(
            "{name}: rise {:.2} frames (want {want_rise:.2}, {:+.1} %), \
             fall {:.2} frames (want {want_fall:.2}, {:+.1} %)",
            s.rise,
            (s.rise / want_rise - 1.0) * 100.0,
            s.fall,
            (s.fall / want_fall - 1.0) * 100.0
        );
        if !near_frames_within(s.rise, want_rise, rise_share) {
            failures.push(format!(
                "{name}: rise {:.2} frames, want {want_rise:.2} within {:.0} %",
                s.rise,
                rise_share * 100.0
            ));
        }
        if !near_frames(s.fall, want_fall) {
            failures.push(format!(
                "{name}: fall {:.2} frames, want {want_fall:.2} within 10 %",
                s.fall
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of 144 times off target:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A change of attack or release while playing, on constant levels.
struct Switch {
    name: &'static str,
    attack_ms: f32,
    release_ms: f32,
    /// Levels and frame counts before the change.
    before: &'static [(f32, usize)],
    change: fn(&mut Compressor),
    /// The level after the change.
    after: f32,
    /// Where the measure (reduction or level) ends, if known.
    end: Option<(f64, f64)>,
}

/// Runs `s` through a compressor built from `config`, with `frames` frames
/// after the change. Returns each frame's input and output, the index of the
/// first frame after the change, and the compressor.
fn run_switch(
    config: CompressorConfig,
    s: &Switch,
    frames: usize,
) -> (Vec<(f32, f32)>, usize, Compressor) {
    let mut c = make(48_000, 1, config);
    let mut trace = Vec::new();
    for &(level, n) in s.before {
        trace.extend(mono(&mut c, vec![level; n]).into_iter().map(|y| (level, y)));
    }
    let at = trace.len();
    (s.change)(&mut c);
    trace.extend(
        mono(&mut c, vec![s.after; frames])
            .into_iter()
            .map(|y| (s.after, y)),
    );
    (trace, at, c)
}

/// Each frame's change in gain reduction after the switch stays within one
/// step of the new attack (as it grows) or the new release (as it shrinks).
#[test]
fn decibel_switching_into_or_out_of_the_short_range_moves_at_the_new_rate() {
    let take = |ms: f32| 1.0 - (-1.0 / (ms as f64 * 48.0)).exp();
    let switches = [
        Switch {
            name: "release into the short range",
            attack_ms: 1.0,
            release_ms: 2000.0,
            before: &[(1.0, 4800), (0.01, 1000)],
            change: |c| c.set_release_ms(0.5),
            after: 0.01,
            end: Some((-1e-3, 1e-2)),
        },
        Switch {
            name: "release out of the short range",
            attack_ms: 1.0,
            release_ms: 0.5,
            before: &[(1.0, 4800), (0.01, 10)],
            change: |c| c.set_release_ms(2000.0),
            after: 0.01,
            end: Some((9.0, 10.0)),
        },
        Switch {
            name: "attack into the short range",
            attack_ms: 200.0,
            release_ms: 100.0,
            before: &[(0.01, 4800), (1.0, 100)],
            change: |c| c.set_attack_ms(0.05),
            after: 1.0,
            end: Some((14.99, 15.01)),
        },
        Switch {
            name: "attack out of the short range",
            attack_ms: 0.05,
            release_ms: 100.0,
            before: &[(0.01, 4800), (1.0, 2)],
            change: |c| c.set_attack_ms(200.0),
            after: 1.0,
            end: Some((10.5, 11.5)),
        },
    ];
    for s in &switches {
        let config = with(|cfg| {
            cfg.attack_ms = s.attack_ms;
            cfg.release_ms = s.release_ms;
            cfg.hold_ms = 0.0;
        });
        let (trace, at, c) = run_switch(config, s, 4_800);
        // 0 dBFS is 20 dB over the threshold: 15 dB of reduction.
        let rise = 15.0 * take(c.attack_ms()) + 1e-3;
        let fall = 15.0 * take(c.release_ms()) + 1e-3;
        let gr: Vec<f64> = trace
            .iter()
            .map(|&(x, y)| -db(y as f64 / x as f64))
            .collect();
        for k in at..gr.len() {
            let step = gr[k] - gr[k - 1];
            assert!(
                step <= rise && -step <= fall,
                "{}: step of {step} dB at frame {k}",
                s.name
            );
        }
        if let Some((lo, hi)) = s.end {
            let last = *gr.last().unwrap();
            assert!((lo..=hi).contains(&last), "{}: ends at {last} dB", s.name);
        }
    }
}

/// With kept fraction 0 the output gives the detector level back. After a
/// switch, each frame's move of the level towards the input is no more than
/// one step of the new release when falling, or of the faster of the new
/// attack and release when rising.
#[test]
fn linear_excess_switching_into_or_out_of_the_short_range_moves_at_the_new_rate() {
    const T: f64 = 0.1; // -20 dBFS
    let take = |ms: f32| 1.0 - (-1.0 / (ms as f64 * 48.0)).exp();
    let switches = [
        Switch {
            name: "release into the short range",
            attack_ms: 1.0,
            release_ms: 2000.0,
            before: &[(1.0, 9600), (0.2, 1000)],
            change: |c| c.set_release_ms(0.5),
            after: 0.2,
            end: Some((0.199, 0.201)),
        },
        Switch {
            name: "release out of the short range",
            attack_ms: 1.0,
            release_ms: 0.5,
            before: &[(1.0, 9600), (0.2, 10)],
            change: |c| c.set_release_ms(2000.0),
            after: 0.2,
            end: Some((0.65, 0.75)),
        },
        Switch {
            name: "attack into the short range",
            attack_ms: 200.0,
            release_ms: 100.0,
            before: &[(0.2, 9600), (1.0, 100)],
            change: |c| c.set_attack_ms(0.05),
            after: 1.0,
            end: Some((0.99, 1.001)),
        },
        Switch {
            name: "attack out of the short range",
            attack_ms: 0.05,
            release_ms: 100.0,
            before: &[(0.2, 9600), (1.0, 20)],
            change: |c| c.set_attack_ms(200.0),
            after: 1.0,
            end: None,
        },
    ];
    for s in &switches {
        let config = linear(|cfg| {
            cfg.threshold_db = -20.0;
            cfg.kept_fraction = 0.0;
            cfg.attack_ms = s.attack_ms;
            cfg.release_ms = s.release_ms;
            cfg.hold_ms = 0.0;
        });
        let (trace, at, c) = run_switch(config, s, 4_800);
        let falling = take(c.release_ms());
        let rising = take(c.attack_ms()).max(falling);
        let level: Vec<f64> = trace
            .iter()
            .map(|&(x, y)| T * x as f64 / y as f64)
            .collect();
        for k in at..level.len() {
            let x = trace[k].0 as f64;
            let gap = x - level[k - 1];
            let allowed = if gap < 0.0 { falling } else { rising } * gap.abs() * 1.001 + 1e-6;
            let moved = (level[k] - level[k - 1]).abs();
            assert!(
                moved <= allowed,
                "{}: level moved {moved} at frame {k}, allowed {allowed}",
                s.name
            );
        }
        if let Some((lo, hi)) = s.end {
            let last = *level.last().unwrap();
            assert!(
                (lo..=hi).contains(&last),
                "{}: level ends at {last}",
                s.name
            );
        }
    }
}

/// At the shortest settings, every rate, both curves, keyed and unkeyed:
/// no NaN or infinity in the output, and silence and subnormal input settle
/// the state to exact zeros.
#[test]
fn shortest_times_stay_finite_and_settle_to_exact_silence() {
    for rate in RATES {
        for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
            for hold_ms in [0.0f32, 10.0] {
                let config = with(|s| {
                    s.curve = curve;
                    s.knee_db = 6.0;
                    s.attack_ms = 0.0;
                    s.release_ms = 0.0;
                    s.hold_ms = hold_ms;
                    s.output_gain_db = -6.0;
                });
                let name = format!("{rate} Hz, {curve:?}, hold {hold_ms} ms");
                let mut c = make(rate, 2, config);
                assert_eq!((c.attack_ms(), c.release_ms()), (0.05, 0.5), "{name}");

                let frames = rate as usize / 10;
                let mut loud = noise(frames, 150, 4.0);
                loud[frames / 2] = f32::NAN;
                loud[frames / 2 + 1] = f32::INFINITY;
                loud[frames / 2 + 2] = f32::MAX;
                let (mut l, mut r) = (loud.clone(), noise(frames, 151, 1.0));
                c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
                assert!(l.iter().chain(&r).all(|v| v.is_finite()), "{name}: unkeyed");

                let key = stepped(frames, 152, frames / 7, &[0.0, 1.0, 1e-3, 100.0]);
                let (mut l, mut r) = (noise(frames, 153, 0.5), noise(frames, 154, 0.5));
                c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..], &loud[..]])
                    .unwrap();
                assert!(l.iter().chain(&r).all(|v| v.is_finite()), "{name}: keyed");
                let meter = c.gain_reduction_db();
                assert!(meter.is_finite() && meter >= 0.0, "{name}: meter {meter}");

                let (mut l, mut r) = (vec![0.0f32; frames], vec![1e-40f32; frames]);
                c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
                assert!(l.iter().chain(&r).all(|&v| v == 0.0), "{name}: silence");
                assert_eq!(c.gain_reduction_db(), 0.0, "{name}: silence");
            }
        }
    }
}

// ---------- platforms and speed ----------

/// Record the value once with portable maths on, then run this test on every
/// platform with portable maths on.
#[cfg(feature = "portable-math")]
#[test]
fn output_is_identical_on_every_platform() {
    const EXPECTED: u64 = 0x96d9_b6d3_420e_2321;
    let config = with(|s| {
        s.knee_db = 12.0;
        s.output_gain_db = 5.0;
        s.mix_percent = 80.0;
    });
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

/// Outputs of the previous release (0.1.0), recorded with portable maths
/// before key gain was added. The inputs, settings, channel counts and
/// blocks here must not change.
#[cfg(feature = "portable-math")]
mod previous_release {
    use super::*;

    const RATE: u32 = 48_000;
    const F: usize = 48_000;
    const PEAKS: [f32; 4] = [0.05, 1.0, 0.3, 0.8];

    /// FNV-1a style hash over the sample bits, channel after channel.
    fn hash(channels: &[Vec<f32>]) -> u64 {
        channels
            .iter()
            .flatten()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3)
            })
    }

    fn gentle() -> CompressorConfig {
        let mut s = CompressorConfig::new();
        s.threshold_db = -20.0;
        s.ratio = 4.0;
        s.knee_db = 6.0;
        s.attack_ms = 5.0;
        s.release_ms = 80.0;
        s.hold_ms = 10.0;
        s.output_gain_db = 0.0;
        s.mix_percent = 100.0;
        s.key_gain_db = 0.0;
        s
    }

    fn heavy() -> CompressorConfig {
        let mut s = CompressorConfig::new();
        s.threshold_db = -35.0;
        s.ratio = 12.0;
        s.knee_db = 0.0;
        s.attack_ms = 0.5;
        s.release_ms = 200.0;
        s.hold_ms = 0.0;
        s.output_gain_db = 6.0;
        s.mix_percent = 60.0;
        s.key_gain_db = 0.0;
        s
    }

    /// Runs `main` (and `key`, when given) in blocks of `block` frames.
    fn run(
        config: CompressorConfig,
        mut main: Vec<Vec<f32>>,
        key: Option<Vec<Vec<f32>>>,
        block: usize,
    ) -> Vec<Vec<f32>> {
        let mut c = Compressor::new(RATE, main.len(), config).unwrap();
        let frames = main[0].len();
        let mut at = 0;
        while at < frames {
            let end = (at + block).min(frames);
            let mut chans: Vec<&mut [f32]> = main.iter_mut().map(|ch| &mut ch[at..end]).collect();
            match &key {
                None => c.process(&mut chans).unwrap(),
                Some(k) => {
                    let keys: Vec<&[f32]> = k.iter().map(|ch| &ch[at..end]).collect();
                    c.process_with_sidechain(&mut chans, &keys).unwrap()
                }
            }
            at = end;
        }
        main
    }

    fn check(name: &str, got: u64, want: u64) {
        assert_eq!(got, want, "{name}: got {got:#018x}, want {want:#018x}");
    }

    #[test]
    fn unkeyed_path_matches_the_previous_release() {
        check(
            "U1 unkeyed stereo gentle block128",
            hash(&run(
                gentle(),
                vec![
                    stepped(F, 21, 12_000, &PEAKS),
                    stepped(F, 22, 12_000, &PEAKS),
                ],
                None,
                128,
            )),
            0x67d9_ad99_40d8_65f7,
        );
        check(
            "U2 unkeyed mono heavy block64",
            hash(&run(heavy(), vec![stepped(F, 23, 6_000, &PEAKS)], None, 64)),
            0xf16d_8a12_1990_08ce,
        );
    }

    #[test]
    fn keyed_path_at_zero_key_gain_matches_the_previous_release() {
        check(
            "K1 keyed stereo-main mono-key gentle block128",
            hash(&run(
                gentle(),
                vec![noise(F, 31, 0.2), noise(F, 32, 0.2)],
                Some(vec![stepped(F, 33, 4_000, &[0.0, 1.0, 0.1, 0.6])]),
                128,
            )),
            0xc8c3_3e0e_9c50_89f0,
        );
        check(
            "K2 keyed stereo-main 3ch-key heavy block512",
            hash(&run(
                heavy(),
                vec![noise(F, 41, 0.5), noise(F, 42, 0.5)],
                Some(vec![
                    stepped(F, 43, 3_000, &[0.0, 0.9]),
                    stepped(F, 44, 5_000, &[0.4, 0.0]),
                    stepped(F, 45, 7_000, &[0.1, 1.0]),
                ]),
                512,
            )),
            0x7815_c1c7_c655_58ff,
        );
        check(
            "K3 keyed mono-main stereo-key gentle block64",
            hash(&run(
                gentle(),
                vec![noise(F, 51, 0.3)],
                Some(vec![
                    stepped(F, 52, 2_400, &[1.0, 0.0]),
                    stepped(F, 53, 3_600, &[0.0, 0.7]),
                ]),
                64,
            )),
            0x617c_a9bb_67b4_3511,
        );
    }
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
    let config = with(|s| s.output_gain_db = -6.0);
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

/// Best time per frame over 20 passes, in blocks of `block` (at most 512)
/// frames, for a mono or stereo compressor. Keyed runs use a key with as
/// many channels as the main signal.
fn ns_per_frame_in_blocks(c: &mut Compressor, source: &[f32], block: usize, keyed: bool) -> f64 {
    assert!(block <= 512);
    let (mut l, mut r) = ([0.0f32; 512], [0.0f32; 512]);
    let stereo = c.channels() == 2;
    let frames = source.len() / block * block;
    let mut best = f64::MAX;
    for _ in 0..20 {
        let start = Instant::now();
        for chunk in source.chunks_exact(block) {
            l[..block].copy_from_slice(chunk);
            r[..block].copy_from_slice(chunk);
            let key = [chunk, chunk];
            let done = match (stereo, keyed) {
                (false, false) => c.process(&mut [&mut l[..block]]),
                (false, true) => c.process_with_sidechain(&mut [&mut l[..block]], &key[..1]),
                (true, false) => c.process(&mut [&mut l[..block], &mut r[..block]]),
                (true, true) => {
                    c.process_with_sidechain(&mut [&mut l[..block], &mut r[..block]], &key)
                }
            };
            done.unwrap();
            black_box(&l);
            black_box(&r);
        }
        best = best.min(start.elapsed().as_nanos() as f64 / frames as f64);
    }
    best
}

/// `cargo test --release --test compressor speed -- --ignored --nocapture`
///
/// The keyed path, with a nonzero key gain so its multiply runs, costs at
/// most 1.2 times the unkeyed path per frame. The unkeyed lines printed here
/// are the ones to compare with the previous release.
#[test]
#[ignore = "timing: run alone, in release"]
fn keyed_speed() {
    let config = with(|s| s.output_gain_db = -6.0);
    let source = noise(491_520, 18, 1.0);
    for channels in [1usize, 2] {
        for block in [64usize, 128, 512] {
            let unkeyed =
                ns_per_frame_in_blocks(&mut make(48_000, channels, config), &source, block, false);
            let keyed = ns_per_frame_in_blocks(
                &mut make(48_000, channels, edit(config, |s| s.key_gain_db = 6.0)),
                &source,
                block,
                true,
            );
            println!(
                "{channels} ch, block {block}: unkeyed {unkeyed:.2} ns/frame, keyed {keyed:.2} ns/frame"
            );
            assert!(
                keyed <= unkeyed * 1.2,
                "{channels} ch, block {block}: keyed {keyed:.2} against unkeyed {unkeyed:.2}"
            );
        }
    }
}

/// `cargo test --release --test compressor speed -- --ignored --nocapture`
///
/// The linear-excess curve costs at most 1.2 times the default curve per
/// frame, with the same hold and the same input.
#[test]
#[ignore = "timing: run alone, in release"]
fn linear_excess_speed() {
    let config = with(|s| s.output_gain_db = -6.0);
    let source = noise(491_520, 19, 1.0);
    for channels in [1usize, 2] {
        for block in [64usize, 128, 512] {
            let decibel =
                ns_per_frame_in_blocks(&mut make(48_000, channels, config), &source, block, false);
            let linear = ns_per_frame_in_blocks(
                &mut make(
                    48_000,
                    channels,
                    edit(config, |s| s.curve = CurveMode::LinearExcess),
                ),
                &source,
                block,
                false,
            );
            println!(
                "{channels} ch, block {block}: decibel {decibel:.2} ns/frame, linear excess {linear:.2} ns/frame"
            );
            assert!(
                linear <= decibel * 1.2,
                "{channels} ch, block {block}: linear excess {linear:.2} against decibel {decibel:.2}"
            );
        }
    }
}

/// `cargo test --release --test compressor speed -- --ignored --nocapture`
///
/// The shortest attack and release cost no more per frame than the default
/// times (within 1.2 times, for measurement noise), on noise, silence and
/// subnormal input, in both curves.
#[test]
#[ignore = "timing: run alone, in release"]
fn short_times_speed() {
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let config = with(|s| {
            s.output_gain_db = -6.0;
            s.curve = curve;
        });
        let short = edit(config, |s| {
            s.attack_ms = 0.05;
            s.release_ms = 0.5;
        });
        for (name, source) in [
            ("noise", noise(491_520, 20, 1.0)),
            ("silence", vec![0.0f32; 491_520]),
            ("subnormal", vec![1e-40f32; 491_520]),
        ] {
            let usual = ns_per_frame_in_blocks(&mut make(48_000, 2, config), &source, 128, false);
            let fast = ns_per_frame_in_blocks(&mut make(48_000, 2, short), &source, 128, false);
            println!(
                "{curve:?}, {name}: default times {usual:.2} ns/frame, shortest {fast:.2} ns/frame"
            );
            assert!(
                fast <= usual * 1.2,
                "{curve:?}, {name}: shortest {fast:.2} against default {usual:.2}"
            );
        }
    }
}
