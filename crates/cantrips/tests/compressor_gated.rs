//! Tests for the threshold-gated detector.

use cantrips::compressor::{Compressor, CompressorConfig, CurveMode, DetectorMode};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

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

fn edit(
    mut config: CompressorConfig,
    change: impl FnOnce(&mut CompressorConfig),
) -> CompressorConfig {
    change(&mut config);
    config
}

/// A general threshold-gated setup, with the changes made by `change`.
fn gated(change: impl FnOnce(&mut CompressorConfig)) -> CompressorConfig {
    let mut s = CompressorConfig::new();
    s.detector = DetectorMode::ThresholdGated;
    s.threshold_db = -30.0;
    s.ratio = 4.0;
    s.knee_db = 0.0;
    s.attack_ms = 1.0;
    s.release_ms = 50.0;
    s.hold_ms = 10.0;
    change(&mut s);
    s
}

/// The acceptance setup: threshold -40 dB, linear excess, kept fraction 0,
/// output 0 dB, mix 100 %.
fn acceptance(attack_ms: f32, release_ms: f32) -> CompressorConfig {
    let mut s = CompressorConfig::new();
    s.detector = DetectorMode::ThresholdGated;
    s.curve = CurveMode::LinearExcess;
    s.threshold_db = -40.0;
    s.kept_fraction = 0.0;
    s.attack_ms = attack_ms;
    s.release_ms = release_ms;
    s.output_gain_db = 0.0;
    s.mix_percent = 100.0;
    s.key_gain_db = 0.0;
    s
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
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

/// Noise in segments of `seg` frames, each at its own peak.
fn stepped(frames: usize, seed: u32, seg: usize, peaks: &[f32]) -> Vec<f32> {
    noise(frames, seed, 1.0)
        .iter()
        .enumerate()
        .map(|(i, x)| x * peaks[(i / seg) % peaks.len()])
        .collect()
}

fn assert_close(got: f64, want: f64, what: &str) {
    let rel = (got / want - 1.0).abs();
    assert!(rel <= 1e-4, "{what}: got {got:.6}, want {want:.6}");
}

/// The equations of the brief in f64, on DC input, linear excess.
struct Model {
    p: f64,
    e: f64,
    k: f64,
    attack: f64,
    release: f64,
    t: f64,
    kept: f64,
    rate: f64,
}

impl Model {
    fn new(rate: u32, config: &CompressorConfig) -> Self {
        let mut m = Model {
            p: 0.0,
            e: 0.0,
            k: 0.0,
            attack: 0.0,
            release: 0.0,
            t: 10f64.powf(f64::from(config.threshold_db) / 20.0),
            kept: f64::from(config.kept_fraction),
            rate: f64::from(rate),
        };
        m.set(config.attack_ms, config.release_ms, config.pre_coefficient);
        m
    }

    fn set(&mut self, attack_ms: f32, release_ms: f32, k: f32) {
        let c = |ms: f32| 1.0 - 10f64.powf(-2.0 / (f64::from(ms) * self.rate / 1000.0));
        self.attack = c(attack_ms);
        self.release = c(release_ms);
        self.k = f64::from(k);
    }

    /// One frame; returns the gain.
    fn step(&mut self, a: f64) -> f64 {
        self.p += self.k * (a - self.p);
        let c = if self.p > self.t {
            self.attack
        } else {
            self.release
        };
        self.e += c * (self.p - self.e);
        if self.e > self.t {
            (self.t + self.kept * (self.e - self.t)) / self.e
        } else {
            1.0
        }
    }
}

/// Gains (output over input) for `frames` frames after a step, having
/// settled 0.5 s at the first level.
fn step_gains(config: CompressorConfig, rate: u32, from: f32, to: f32, frames: usize) -> Vec<f64> {
    let mut c = make(rate, 1, config);
    mono(&mut c, vec![from; rate as usize / 2]);
    mono(&mut c, vec![to; frames])
        .iter()
        .map(|&y| f64::from(y) / f64::from(to))
        .collect()
}

fn model_gains(
    config: &CompressorConfig,
    rate: u32,
    from: f32,
    to: f32,
    frames: usize,
) -> Vec<f64> {
    let mut m = Model::new(rate, config);
    for _ in 0..rate / 2 {
        m.step(f64::from(from));
    }
    (0..frames).map(|_| m.step(f64::from(to))).collect()
}

// ---------- acceptance values ----------

const POINTS: [usize; 11] = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];

struct Case {
    name: &'static str,
    rate: u32,
    from: f32,
    to: f32,
    attack_ms: f32,
    release_ms: f32,
    gains: [f64; 11],
}

const CASES: [Case; 5] = [
    Case {
        name: "A",
        rate: 48_000,
        from: 0.02,
        to: 0.5,
        attack_ms: 10.0,
        release_ms: 100.0,
        gains: [
            0.488799, 0.468940, 0.443379, 0.356707, 0.241833, 0.132806, 0.056184, 0.033272,
            0.023608, 0.020173, 0.020001,
        ],
    },
    Case {
        name: "B",
        rate: 48_000,
        from: 0.02,
        to: 0.5,
        attack_ms: 0.3,
        release_ms: 100.0,
        gains: [
            0.301769, 0.183472, 0.123971, 0.059627, 0.034206, 0.023487, 0.020127, 0.020001,
            0.020000, 0.020000, 0.020000,
        ],
    },
    Case {
        name: "C",
        rate: 48_000,
        from: 0.5,
        to: 0.004,
        attack_ms: 10.0,
        release_ms: 100.0,
        gains: [
            0.020019, 0.020055, 0.020106, 0.020337, 0.020923, 0.022580, 0.027292, 0.028616,
            0.031461, 0.041778, 0.066810,
        ],
    },
    Case {
        name: "D",
        rate: 48_000,
        from: 0.5,
        to: 0.02,
        attack_ms: 10.0,
        release_ms: 100.0,
        gains: [
            0.020018, 0.020053, 0.020103, 0.020327, 0.020892, 0.022487, 0.029239, 0.045570,
            0.103722, 0.411575, 0.499115,
        ],
    },
    Case {
        name: "E",
        rate: 96_000,
        from: 0.02,
        to: 0.5,
        attack_ms: 10.0,
        release_ms: 100.0,
        gains: [
            0.494323, 0.483909, 0.469829, 0.415612, 0.323743, 0.205161, 0.093222, 0.052371,
            0.032393, 0.021996, 0.020166,
        ],
    },
];

#[test]
fn acceptance_values_are_reproduced() {
    for case in &CASES {
        let config = acceptance(case.attack_ms, case.release_ms);
        let got = step_gains(config, case.rate, case.from, case.to, 1001);
        for (&n, &want) in POINTS.iter().zip(&case.gains) {
            assert_close(got[n], want, &format!("case {} n = {n}", case.name));
        }
        // Every frame follows the equations, not only the table points.
        let model = model_gains(&config, case.rate, case.from, case.to, 1001);
        for (n, (&g, &m)) in got.iter().zip(&model).enumerate() {
            assert_close(g, m, &format!("case {} model, n = {n}", case.name));
        }
    }
}

#[test]
fn both_channels_equal_match_mono() {
    let case = &CASES[0];
    let config = acceptance(case.attack_ms, case.release_ms);
    let mono_out = {
        let mut c = make(48_000, 1, config);
        mono(&mut c, vec![case.from; 24_000]);
        mono(&mut c, vec![case.to; 1001])
    };
    let mut c = make(48_000, 2, config);
    let (mut l, mut r) = (vec![case.from; 24_000], vec![case.from; 24_000]);
    c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
    let (mut l, mut r) = (vec![case.to; 1001], vec![case.to; 1001]);
    c.process(&mut [&mut l[..], &mut r[..]]).unwrap();
    assert_eq!(bits(&l), bits(&mono_out));
    assert_eq!(bits(&r), bits(&mono_out));
}

/// Both cases fall, but D stays over the threshold and so falls at the
/// attack rate, while C goes under it and falls at the release rate.
#[test]
fn the_gate_chooses_the_rate_from_the_pre_stage() {
    let (c, d) = (&CASES[2], &CASES[3]);
    let fall_c = step_gains(acceptance(10.0, 100.0), 48_000, c.from, c.to, 1001);
    let fall_d = step_gains(acceptance(10.0, 100.0), 48_000, d.from, d.to, 1001);
    // While both pre-stages are over the threshold, both fall alike.
    assert!((fall_c[10] / fall_d[10] - 1.0).abs() < 0.01);
    // Detector levels are T / gain: D is much further down by n = 100.
    let level = |g: f64| 0.01 / g;
    assert!(level(fall_d[100]) < 0.7 * level(fall_c[100]));
    assert!(level(fall_d[1000]) < 0.025 && level(fall_c[1000]) > 0.1);
}

#[test]
fn pre_coefficient_one_removes_the_pre_stage() {
    for case in [&CASES[0], &CASES[2]] {
        let config = edit(acceptance(case.attack_ms, case.release_ms), |s| {
            s.pre_coefficient = 1.0
        });
        let got = step_gains(config, case.rate, case.from, case.to, 1001);
        let model = model_gains(&config, case.rate, case.from, case.to, 1001);
        for (n, (&g, &m)) in got.iter().zip(&model).enumerate() {
            assert_close(g, m, &format!("case {} k = 1, n = {n}", case.name));
        }
    }
    // Without the pre-stage, e moves by c * (0.5 - 0.02) at once:
    // gain 0.01 / 0.024583 = 0.4068 instead of 0.4888.
    let config = edit(acceptance(10.0, 100.0), |s| s.pre_coefficient = 1.0);
    let got = step_gains(config, 48_000, 0.02, 0.5, 1);
    assert_close(got[0], 0.406787, "k = 1, n = 0");
    assert!(CASES[0].gains[0] > 0.48);

    // An intermediate coefficient follows the equations too.
    let config = edit(acceptance(10.0, 100.0), |s| s.pre_coefficient = 0.5);
    let got = step_gains(config, 48_000, 0.5, 0.004, 2000);
    let model = model_gains(&config, 48_000, 0.5, 0.004, 2000);
    for (n, (&g, &m)) in got.iter().zip(&model).enumerate() {
        assert_close(g, m, &format!("k = 0.5, n = {n}"));
    }
}

/// Changes of attack, release and pre coefficient apply from the next block
/// and keep the state.
#[test]
fn parameter_changes_keep_the_state() {
    let config = acceptance(10.0, 100.0);
    let mut c = make(48_000, 1, config);
    let mut m = Model::new(48_000, &config);
    let run = |c: &mut Compressor, m: &mut Model, level: f32, frames: usize, what: &str| {
        let y = mono(c, vec![level; frames]);
        for (n, &v) in y.iter().enumerate() {
            let want = m.step(f64::from(level));
            assert_close(
                f64::from(v) / f64::from(level),
                want,
                &format!("{what}, n = {n}"),
            );
        }
    };
    run(&mut c, &mut m, 0.02, 24_000, "settle");
    run(&mut c, &mut m, 0.5, 300, "rise");
    c.set_attack_ms(0.3);
    c.set_release_ms(50.0);
    c.set_pre_coefficient(0.5);
    m.set(0.3, 50.0, 0.5);
    run(&mut c, &mut m, 0.004, 3000, "fall after change");
    c.set_release_ms(1000.0);
    c.set_pre_coefficient(1.0);
    m.set(0.3, 1000.0, 1.0);
    run(&mut c, &mut m, 0.3, 3000, "rise after change");
}

// ---------- the default and the other settings ----------

#[test]
fn the_standard_detector_is_the_default_and_unchanged() {
    let d = CompressorConfig::new();
    assert_eq!(d.detector, DetectorMode::Standard);
    assert_eq!(d.pre_coefficient, 0.1);
    assert_eq!(DetectorMode::default(), DetectorMode::Standard);
    assert_eq!(CompressorConfig::default(), d);

    let x = stepped(30_000, 130, 3_000, &[0.05, 1.0, 0.3, 0.8]);
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let base = edit(CompressorConfig::new(), |s| {
            s.curve = curve;
            s.threshold_db = -20.0;
        });
        let plain = mono(&mut make(48_000, 1, base), x.clone());
        assert_eq!(make(48_000, 1, base).detector(), DetectorMode::Standard);

        for k in [1e-6f32, 0.5, 1.0] {
            let config = edit(base, |s| s.pre_coefficient = k);
            assert_eq!(
                bits(&mono(&mut make(48_000, 1, config), x.clone())),
                bits(&plain),
                "{curve:?}, k {k}"
            );
        }

        // Changed mid-stream.
        let mut c = make(48_000, 1, base);
        let mut y = mono(&mut c, x[..15_000].to_vec());
        c.set_pre_coefficient(1.0);
        y.extend(mono(&mut c, x[15_000..].to_vec()));
        assert_eq!(bits(&y), bits(&plain), "{curve:?}, mid-stream");

        // A round trip before any audio.
        let mut c = make(48_000, 1, base);
        c.set_detector(DetectorMode::ThresholdGated);
        c.set_detector(DetectorMode::Standard);
        assert_eq!(bits(&mono(&mut c, x.clone())), bits(&plain), "{curve:?}");

        // Built gated, played, switched, then reset.
        let mut c = make(
            48_000,
            1,
            edit(base, |s| s.detector = DetectorMode::ThresholdGated),
        );
        mono(&mut c, x[..5_000].to_vec());
        c.set_detector(DetectorMode::Standard);
        c.reset();
        assert_eq!(bits(&mono(&mut c, x.clone())), bits(&plain), "{curve:?}");
    }
}

#[test]
fn pre_coefficient_is_brought_into_range() {
    for (given, kept) in [
        (0.25f32, 0.25f32),
        (1.0, 1.0),
        (0.0, 1e-6),
        (-1.0, 1e-6),
        (1e-7, 1e-6),
        (f32::NEG_INFINITY, 1e-6),
        (2.0, 1.0),
        (f32::INFINITY, 1.0),
        (f32::NAN, 0.1),
    ] {
        let c = make(48_000, 1, gated(|s| s.pre_coefficient = given));
        assert_eq!(c.pre_coefficient(), kept, "given {given}");
        assert_eq!(c.detector(), DetectorMode::ThresholdGated);
    }

    let mut c = make(48_000, 1, gated(|_| {}));
    c.set_pre_coefficient(0.3);
    assert_eq!(c.pre_coefficient(), 0.3);
    c.set_pre_coefficient(f32::NAN);
    assert_eq!(c.pre_coefficient(), 0.3);
    for v in [0.0, -1e9, f32::NEG_INFINITY] {
        c.set_pre_coefficient(v);
        assert_eq!(c.pre_coefficient(), 1e-6);
    }
    for v in [1.001, 1e9, f32::INFINITY] {
        c.set_pre_coefficient(v);
        assert_eq!(c.pre_coefficient(), 1.0);
    }
    c.set_detector(DetectorMode::Standard);
    assert_eq!(c.detector(), DetectorMode::Standard);
}

/// The attack and release floors are today's, and short settings are used
/// as given (no 0.1 ms attack floor in this mode).
#[test]
fn attack_and_release_keep_their_floors() {
    let c = make(
        48_000,
        1,
        gated(|s| {
            s.attack_ms = 0.0;
            s.release_ms = 0.0;
        }),
    );
    assert_eq!((c.attack_ms(), c.release_ms()), (0.05, 0.5));

    let x = stepped(24_000, 170, 1_500, &[0.05, 1.0, 0.3, 0.8]);
    let run = |attack_ms: f32| {
        let config = gated(|s| {
            s.curve = CurveMode::LinearExcess;
            s.attack_ms = attack_ms;
            s.release_ms = 0.5;
        });
        mono(&mut make(48_000, 1, config), x.clone())
    };
    let fast = run(0.05);
    assert!(fast.iter().all(|v| v.is_finite()));
    assert_ne!(bits(&fast), bits(&run(0.1)));
}

#[test]
fn hold_has_no_effect() {
    let x = stepped(24_000, 180, 1_500, &[0.05, 1.0, 0.3, 0.8]);
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let run = |hold_ms: f32| {
            let config = gated(|s| {
                s.curve = curve;
                s.hold_ms = hold_ms;
            });
            mono(&mut make(48_000, 1, config), x.clone())
        };
        let none = bits(&run(0.0));
        assert_eq!(bits(&run(50.0)), none, "{curve:?}");
        // Changed mid-stream too.
        let mut c = make(
            48_000,
            1,
            gated(|s| {
                s.curve = curve;
                s.hold_ms = 0.0;
            }),
        );
        let mut y = mono(&mut c, x[..9_000].to_vec());
        c.set_hold_ms(50.0);
        y.extend(mono(&mut c, x[9_000..].to_vec()));
        assert_eq!(bits(&y), none, "{curve:?}, mid-stream");
    }
}

#[test]
fn reset_returns_to_zero_state() {
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let config = gated(|s| s.curve = curve);
        let mut used = make(48_000, 1, config);
        mono(&mut used, noise(5000, 7, 1.0));
        used.reset();
        assert_eq!(used.gain_reduction_db(), 0.0);
        let x = noise(5000, 9, 1.0);
        assert_eq!(
            bits(&mono(&mut used, x.clone())),
            bits(&mono(&mut make(48_000, 1, config), x)),
            "{curve:?}"
        );
    }
}

#[test]
fn silence_settles_to_exact_zero() {
    let config = gated(|s| {
        s.curve = CurveMode::LinearExcess;
        s.threshold_db = -60.0;
        s.output_gain_db = -6.0;
    });
    let mut c = make(48_000, 1, config);
    mono(&mut c, vec![1.0; 4800]);
    assert!(c.gain_reduction_db() > 1.0);
    mono(&mut c, vec![0.0; 96_000]);
    assert_eq!(c.gain_reduction_db(), 0.0);
    assert!(mono(&mut c, vec![1e-40; 100]).iter().all(|&v| v == 0.0));
    // The state is exactly 0 again: the next audio matches a new compressor.
    let x = noise(5000, 10, 1.0);
    assert_eq!(
        bits(&mono(&mut c, x.clone())),
        bits(&mono(&mut make(48_000, 1, config), x))
    );
}

#[test]
fn block_size_does_not_change_output() {
    let input = stepped(20_000, 2, 1_500, &[0.05, 1.0, 0.3, 0.8]);
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let render = |size: usize| {
            let mut c = make(48_000, 1, gated(|s| s.curve = curve));
            let mut x = input.clone();
            let (first, second) = x.split_at_mut(10_000);
            for block in first.chunks_mut(size) {
                c.process(&mut [block]).unwrap();
            }
            c.set_threshold_db(-40.0);
            c.set_pre_coefficient(0.5);
            c.set_attack_ms(3.0);
            c.set_kept_fraction(0.2);
            for block in second.chunks_mut(size) {
                c.process(&mut [block]).unwrap();
            }
            bits(&x)
        };
        let expected = render(10_000);
        for size in [1, 7, 64, 1000] {
            assert!(render(size) == expected, "{curve:?}, block size {size}");
        }
    }
}

#[test]
fn the_key_is_read_with_its_gain() {
    let x = stepped(20_000, 110, 2_000, &[0.05, 1.0, 0.3]);
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let config = gated(|s| s.curve = curve);
        // A key equal to the main signal reads as the main signal.
        let plain = mono(&mut make(48_000, 1, config), x.clone());
        let keyed = keyed_mono(&mut make(48_000, 1, config), x.clone(), &x);
        assert_eq!(bits(&keyed), bits(&plain), "{curve:?}");

        // A key at half level with +6.02 dB of key gain reads as full level.
        let main = noise(20_000, 111, 0.2);
        let half: Vec<f32> = x.iter().map(|v| v * 0.5).collect();
        let gained = edit(config, |s| s.key_gain_db = db(2.0) as f32);
        let a = keyed_mono(&mut make(48_000, 1, gained), main.clone(), &half);
        let b = keyed_mono(&mut make(48_000, 1, config), main.clone(), &x);
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert!(
                (p - q).abs() <= 1e-4 * p.abs().max(q.abs()),
                "{curve:?}: frame {i}: {p} against {q}"
            );
        }
    }
}

#[test]
fn the_decibel_curve_reads_the_gated_level() {
    // DC 0.5 settles at e = 0.5: 13.98 dB over -20 dB, 4:1, hard knee.
    let config = gated(|s| {
        s.curve = CurveMode::Decibel;
        s.threshold_db = -20.0;
        s.ratio = 4.0;
        s.knee_db = 0.0;
    });
    let mut c = make(48_000, 1, config);
    let y = mono(&mut c, vec![0.5; 48_000]);
    let want = -0.75 * (db(0.5) + 20.0);
    let got = db(f64::from(y[47_999]) / 0.5);
    assert!((got - want).abs() < 0.01, "got {got}, want {want}");
    let meter = f64::from(c.gain_reduction_db());
    assert!((meter + want).abs() < 0.01, "meter {meter}");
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
fn switching_detector_while_playing_does_not_click() {
    for curve in [CurveMode::Decibel, CurveMode::LinearExcess] {
        let standard = edit(CompressorConfig::new(), |s| {
            s.curve = curve;
            s.threshold_db = -40.0;
            s.ratio = 20.0;
            s.knee_db = 0.0;
            s.attack_ms = 20.0;
            s.release_ms = 200.0;
            s.hold_ms = 10.0;
            s.kept_fraction = 0.5;
        });
        let gated = edit(standard, |s| s.detector = DetectorMode::ThresholdGated);
        for (from, to) in [(standard, gated), (gated, standard)] {
            let name = format!("{curve:?}: {:?} to {:?}", from.detector, to.detector);
            let mut c = make(48_000, 1, from);
            let mut out = mono(&mut c, vec![0.5; 24_000]).split_off(23_000);
            c.set_detector(to.detector);
            assert_eq!(c.detector(), to.detector);
            out.extend(mono(&mut c, vec![0.5; 192_000]));
            assert_no_step(&name, &out);
            let fresh = mono(&mut make(48_000, 1, to), vec![0.5; 216_000]);
            let off = db(f64::from(*out.last().unwrap()) / f64::from(*fresh.last().unwrap()));
            assert!(off.abs() < 0.05, "{name}: settled {off} dB away");
        }
    }
}

/// Counts allocator calls; locks and system calls are not observed by this
/// check, but none of these calls take a lock or make a system call.
#[test]
fn gated_calls_do_not_allocate() {
    let mut c = make(48_000, 2, gated(|_| {}));
    let (mut l, mut r) = (noise(512, 140, 1.0), noise(512, 141, 1.0));
    let key = noise(512, 142, 1.0);

    let before = ALLOCATOR_CALLS.with(|n| n.get());
    let a = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_pre_coefficient(0.5);
    c.set_threshold_db(-40.0);
    c.set_curve(CurveMode::LinearExcess);
    let b = c.process_with_sidechain(&mut [&mut l[..], &mut r[..]], &[&key[..]]);
    c.set_detector(DetectorMode::Standard);
    let d = c.process(&mut [&mut l[..], &mut r[..]]);
    c.set_detector(DetectorMode::ThresholdGated);
    c.set_attack_ms(0.05);
    c.set_release_ms(0.5);
    let e = c.process(&mut [&mut l[..], &mut r[..]]);
    let meter = c.gain_reduction_db();
    c.reset();
    let f = c.process(&mut [&mut l[..], &mut r[..]]);
    let after = ALLOCATOR_CALLS.with(|n| n.get());

    assert!(a.is_ok() && b.is_ok() && d.is_ok() && e.is_ok() && f.is_ok());
    assert!(meter >= 0.0);
    assert_eq!(before, after);
}
