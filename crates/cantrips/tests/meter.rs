use cantrips::meter::{Channel, LevelConfig, LevelMeter, LoudnessMeter, MeterError, TruePeakMeter};
use std::f64::consts::TAU;

const SILENCE: f64 = f64::NEG_INFINITY;

fn gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

#[track_caller]
fn near(actual: f32, expected: f64, tolerance: f64) {
    assert!(
        (f64::from(actual) - expected).abs() <= tolerance,
        "{actual} is not {expected} ±{tolerance}"
    );
}

/// Repeatable noise between -0.5 and 0.5, made without maths functions.
fn noise(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

/// Plays a sine with one level per channel, calling `after` every 10 ms.
fn play(
    meter: &mut LoudnessMeter,
    rate: u32,
    frequency: f64,
    seconds: f64,
    levels: &[f64],
    mut after: impl FnMut(&LoudnessMeter),
) {
    let total = (seconds * f64::from(rate)).round() as usize;
    let mut start = 0;
    while start < total {
        let len = (rate as usize / 100).min(total - start);
        let sine: Vec<f64> = (start..start + len)
            .map(|n| (TAU * frequency * n as f64 / f64::from(rate)).sin())
            .collect();
        let channels: Vec<Vec<f32>> = levels
            .iter()
            .map(|&db| sine.iter().map(|x| (x * gain(db)) as f32).collect())
            .collect();
        let block: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        meter.process(&block).unwrap();
        after(meter);
        start += len;
    }
}

/// Plays a stereo 1 kHz tone in (seconds, level) parts.
fn stereo(meter: &mut LoudnessMeter, rate: u32, parts: &[(f64, f64)]) {
    for &(seconds, db) in parts {
        play(meter, rate, 1000.0, seconds, &[db, db], |_| {});
    }
}

fn cases_1_to_5(rate: u32) {
    let mut meter = LoudnessMeter::new(rate, 2).unwrap();
    for level in [-23.0, -33.0] {
        meter.reset();
        stereo(&mut meter, rate, &[(20.0, level)]);
        near(meter.momentary_lufs(), level, 0.1);
        near(meter.short_term_lufs(), level, 0.1);
        near(meter.integrated_lufs(), level, 0.1);
    }
    let programmes: [&[(f64, f64)]; 3] = [
        &[(10.0, -36.0), (60.0, -23.0), (10.0, -36.0)],
        &[
            (10.0, -72.0),
            (10.0, -36.0),
            (60.0, -23.0),
            (10.0, -36.0),
            (10.0, -72.0),
        ],
        &[(20.0, -26.0), (20.1, -20.0), (20.0, -26.0)],
    ];
    for parts in programmes {
        meter.reset();
        stereo(&mut meter, rate, parts);
        near(meter.integrated_lufs(), -23.0, 0.1);
    }
}

#[test]
fn cases_1_to_5_at_44100() {
    cases_1_to_5(44_100);
}

#[test]
fn cases_1_to_5_at_48000() {
    cases_1_to_5(48_000);
}

#[test]
fn cases_1_to_5_at_96000() {
    cases_1_to_5(96_000);
}

#[test]
fn cases_1_to_5_at_192000() {
    cases_1_to_5(192_000);
}

#[test]
fn case_6_surround_and_lfe() {
    use Channel::{Centre, Left, LeftSurround, Lfe, Right, RightSurround};
    let layout = [Left, Right, Centre, LeftSurround, RightSurround];
    let mut meter = LoudnessMeter::with_layout(48_000, &layout).unwrap();
    let levels = [-28.0, -28.0, -24.0, -30.0, -30.0];
    play(&mut meter, 48_000, 1000.0, 20.0, &levels, |_| {});
    near(meter.integrated_lufs(), -23.0, 0.1);

    let mut meter = LoudnessMeter::with_layout(48_000, &[Left, Lfe]).unwrap();
    play(&mut meter, 48_000, 1000.0, 1.0, &[SILENCE, 0.0], |_| {});
    assert_eq!(meter.momentary_lufs(), f32::NEG_INFINITY);
}

#[test]
fn case_9_short_term_is_constant() {
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    let mut blocks = 0;
    for _ in 0..5 {
        for (seconds, db) in [(1.34, -20.0), (1.66, -30.0)] {
            play(&mut meter, 48_000, 1000.0, seconds, &[db, db], |meter| {
                blocks += 1;
                if blocks >= 300 {
                    near(meter.short_term_lufs(), -23.0, 0.1);
                }
            });
        }
    }
}

#[test]
fn case_12_momentary_is_constant() {
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    let mut blocks = 0;
    for _ in 0..25 {
        for (seconds, db) in [(0.18, -20.0), (0.22, -30.0)] {
            play(&mut meter, 48_000, 1000.0, seconds, &[db, db], |meter| {
                blocks += 1;
                if blocks >= 100 {
                    near(meter.momentary_lufs(), -23.0, 0.1);
                }
            });
        }
    }
}

#[test]
fn case_11_highest_short_term() {
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    for i in 0..20 {
        let (gap, level) = (f64::from(i) * 0.15, f64::from(i) - 38.0);
        let parts = [(gap, SILENCE), (3.0, level), (3.0 - gap, SILENCE)];
        stereo(&mut meter, 48_000, &parts);
        near(meter.max_short_term_lufs(), level, 0.1);
    }
}

#[test]
fn case_14_highest_momentary() {
    // The second run starts 5 ms off the meter's steps, the worst case.
    for shift in [0.0, 0.005] {
        let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
        stereo(&mut meter, 48_000, &[(shift, SILENCE)]);
        for i in 0..20 {
            let (gap, level) = (f64::from(i) * 0.02, f64::from(i) - 38.0);
            let parts = [(gap, SILENCE), (0.4, level), (0.4 - gap, SILENCE)];
            stereo(&mut meter, 48_000, &parts);
            near(meter.max_momentary_lufs(), level, 0.1);
        }
    }
}

#[test]
fn loudness_range_cases() {
    let cases: [(&[f64], f64); 4] = [
        (&[-20.0, -30.0], 10.0),
        (&[-20.0, -15.0], 5.0),
        (&[-40.0, -20.0], 20.0),
        (&[-50.0, -35.0, -20.0, -35.0, -50.0], 15.0),
    ];
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    for (levels, expected) in cases {
        meter.reset();
        for &level in levels {
            stereo(&mut meter, 48_000, &[(20.0, level)]);
        }
        near(meter.range_lu(), expected, 1.0);
    }
}

#[test]
fn full_scale_sine_in_one_channel() {
    let mut meter = LoudnessMeter::new(48_000, 1).unwrap();
    play(&mut meter, 48_000, 997.0, 5.0, &[0.0], |_| {});
    near(meter.integrated_lufs(), -3.01, 0.05);

    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    play(&mut meter, 48_000, 997.0, 5.0, &[0.0, SILENCE], |_| {});
    near(meter.integrated_lufs(), -3.01, 0.05);
}

#[test]
fn same_frequency_response_at_every_rate() {
    let read = |rate: u32, frequency: f64| {
        let mut meter = LoudnessMeter::new(rate, 1).unwrap();
        play(&mut meter, rate, frequency, 4.0, &[-10.0], |_| {});
        meter.short_term_lufs()
    };
    for frequency in [40.0, 100.0, 500.0, 1000.0, 2000.0, 3000.0, 7000.0, 10_000.0] {
        let expected = f64::from(read(48_000, frequency));
        for rate in [
            8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 96_000, 192_000,
        ] {
            if frequency < 0.45 * f64::from(rate) {
                near(read(rate, frequency), expected, 0.05);
            }
        }
    }
}

/// The gated result, worked out from a list of every block.
fn exact_integrated(powers: &[f64]) -> f64 {
    let mean = |list: &[f64]| list.iter().sum::<f64>() / list.len() as f64;
    let lufs = |power: f64| 10.0 * power.log10() - 0.691;
    let first: Vec<f64> = powers
        .iter()
        .copied()
        .filter(|&p| lufs(p) > -70.0)
        .collect();
    let gate = lufs(mean(&first)) - 10.0;
    let second: Vec<f64> = first.into_iter().filter(|&p| lufs(p) > gate).collect();
    lufs(mean(&second))
}

/// The range, worked out from a sorted list of short-term values.
fn exact_range(values: &[f64]) -> f64 {
    let mut kept: Vec<f64> = values.iter().copied().filter(|&v| v >= -70.0).collect();
    let power = kept.iter().map(|v| 10f64.powf(v / 10.0)).sum::<f64>() / kept.len() as f64;
    let gate = 10.0 * power.log10() - 20.0;
    kept.retain(|&v| v >= gate);
    kept.sort_by(f64::total_cmp);
    let pick = |part: f64| kept[((kept.len() - 1) as f64 * part + 1.0).round() as usize - 1];
    pick(0.95) - pick(0.10)
}

#[test]
fn histograms_match_exact_lists() {
    let mut meter = LoudnessMeter::new(8_000, 2).unwrap();
    let (mut powers, mut values, mut steps) = (Vec::new(), Vec::new(), 0);
    for wobble in noise(600, 77) {
        let db = -30.0 + 40.0 * f64::from(wobble);
        play(&mut meter, 8_000, 1000.0, 0.5, &[db, db], |meter| {
            steps += 1;
            if steps >= 40 && steps % 10 == 0 {
                let lufs = f64::from(meter.momentary_lufs());
                powers.push(10f64.powf((lufs + 0.691) / 10.0));
            }
            if steps >= 300 && steps % 10 == 0 {
                values.push(f64::from(meter.short_term_lufs()));
            }
        });
    }
    near(meter.integrated_lufs(), exact_integrated(&powers), 0.05);
    near(meter.range_lu(), exact_range(&values), 0.2);
}

#[test]
fn windows_fill_from_silence() {
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    assert_eq!(meter.momentary_lufs(), f32::NEG_INFINITY);
    assert_eq!(meter.integrated_lufs(), f32::NEG_INFINITY);
    assert_eq!(meter.range_lu(), 0.0);
    stereo(&mut meter, 48_000, &[(0.2, -20.0)]);
    near(meter.momentary_lufs(), -23.01, 0.1);
    stereo(&mut meter, 48_000, &[(0.19, -20.0)]);
    assert_eq!(meter.integrated_lufs(), f32::NEG_INFINITY);
    stereo(&mut meter, 48_000, &[(0.01, -20.0)]);
    near(meter.integrated_lufs(), -20.0, 0.1);
}

#[test]
fn pause_leaves_sound_out() {
    let mut meter = LoudnessMeter::new(48_000, 2).unwrap();
    stereo(&mut meter, 48_000, &[(5.003, -23.0)]);
    meter.pause();
    assert!(meter.is_paused());
    stereo(&mut meter, 48_000, &[(5.0, -6.0)]);
    near(meter.momentary_lufs(), -6.0, 0.1);
    stereo(&mut meter, 48_000, &[(1.0, SILENCE)]);
    meter.resume();
    stereo(&mut meter, 48_000, &[(5.0, -23.0)]);
    near(meter.integrated_lufs(), -23.0, 0.1);
    near(meter.range_lu(), 0.0, 0.2);
    near(meter.max_momentary_lufs(), -6.0, 0.1);
}

/// A sine at `rate / divisor`, with 10 ms fades.
fn faded_sine(rate: u32, divisor: f64, amplitude: f64, degrees: f64) -> Vec<f32> {
    let len = rate as usize / 2;
    let fade = f64::from(rate) / 100.0;
    (0..len)
        .map(|n| {
            let edge = (n.min(len - 1 - n) as f64 / fade).min(1.0);
            let angle = TAU * n as f64 / divisor + degrees.to_radians();
            (amplitude * edge * angle.sin()) as f32
        })
        .collect()
}

#[test]
fn true_peak_cases_15_to_19() {
    let cases = [
        (4.0, 0.50, 0.0, -6.0),
        (4.0, 0.50, 45.0, -6.0),
        (6.0, 0.50, 60.0, -6.0),
        (8.0, 0.50, 67.5, -6.0),
        (4.0, 1.41, 45.0, 3.0),
    ];
    for rate in [8_000, 44_100, 48_000, 96_000] {
        for (divisor, amplitude, degrees, expected) in cases {
            let mut meter = TruePeakMeter::new(rate, 1).unwrap();
            let sine = faded_sine(rate, divisor, amplitude, degrees);
            meter.process(&[&sine[..]]).unwrap();
            let peak = meter.max_peak_db(0);
            assert!(
                (expected - 0.4..=expected + 0.2).contains(&peak),
                "{rate} Hz / {divisor} at {degrees} degrees: {peak}"
            );
        }
    }
}

#[test]
fn true_peak_is_never_below_sample_peak() {
    for rate in [8_000, 48_000, 96_000, 192_000] {
        let mut level = LevelMeter::new(rate, 1, LevelConfig::DEFAULT).unwrap();
        let mut true_peak = TruePeakMeter::new(rate, 1).unwrap();
        for block in noise(20_000, 5).chunks(37) {
            level.process(&[block]).unwrap();
            true_peak.process(&[block]).unwrap();
            assert!(true_peak.take_peak_db(0) >= level.take_peak_db(0));
        }
        if rate == 192_000 {
            assert_eq!(true_peak.max_peak_db(0), level.max_peak_db(0));
        }
    }
}

#[test]
fn peak_is_kept_until_read() {
    let mut meter = LevelMeter::new(48_000, 2, LevelConfig::DEFAULT).unwrap();
    let mut spike = [0.0; 100];
    spike[41] = -0.5;
    meter.process(&[&spike, &[0.0; 100]]).unwrap();
    meter.process(&[&[0.1; 1000], &[0.0; 1000]]).unwrap();
    near(meter.take_peak_db(0), -6.0206, 0.001);
    assert_eq!(meter.take_peak_db(0), f32::NEG_INFINITY);
    near(meter.max_peak_db(0), -6.0206, 0.001);
    assert_eq!(meter.max_peak_db(1), f32::NEG_INFINITY);
    assert_eq!(meter.rms_db(99), f32::NEG_INFINITY);
}

#[test]
fn rms_of_full_scale_sine() {
    for rate in [8_000, 44_100, 48_000, 192_000] {
        let sine: Vec<f32> = (0..rate)
            .map(|n| (TAU * 997.0 * f64::from(n) / f64::from(rate)).sin() as f32)
            .collect();
        let mut meter = LevelMeter::new(rate, 1, LevelConfig::DEFAULT).unwrap();
        meter.process(&[&sine[..]]).unwrap();
        near(meter.rms_db(0), -3.0103, 0.01);
    }
}

#[test]
fn rms_matches_exact_window() {
    let samples = noise(96_000, 9);
    for (ms, window) in [(10.0, 480), (300.0, 14_400), (1000.0, 48_000)] {
        let config = LevelConfig { rms_window_ms: ms };
        let mut meter = LevelMeter::new(48_000, 1, config).unwrap();
        meter.process(&[&samples[..]]).unwrap();
        let energy: f64 = samples[96_000 - window..]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum();
        near(
            meter.rms_db(0),
            10.0 * (energy / window as f64).log10(),
            0.01,
        );
    }
}

#[test]
fn rms_does_not_drift() {
    // No running total is kept, so ten minutes shows the same as ten hours.
    let mut meter = LevelMeter::new(8_000, 1, LevelConfig::DEFAULT).unwrap();
    let second = noise(8_000, 3);
    for _ in 0..600 {
        meter.process(&[&second[..]]).unwrap();
    }
    meter.process(&[&[0.0; 2_480]]).unwrap();
    assert_eq!(meter.rms_db(0), f32::NEG_INFINITY);
}

#[test]
fn settings_are_brought_into_range() {
    let samples = noise(96_000, 4);
    let read = |meter: &mut LevelMeter| {
        meter.reset();
        meter.process(&[&samples[..]]).unwrap();
        meter.rms_db(0).to_bits()
    };
    let with = |ms| {
        let config = LevelConfig { rms_window_ms: ms };
        LevelMeter::new(48_000, 1, config).unwrap()
    };
    assert_eq!(read(&mut with(f32::NAN)), read(&mut with(300.0)));
    let mut meter = with(50.0);
    meter.set_rms_window_ms(f32::NAN);
    assert_eq!(read(&mut meter), read(&mut with(50.0)));
    meter.set_rms_window_ms(f32::INFINITY);
    assert_eq!(read(&mut meter), read(&mut with(1000.0)));
    meter.set_rms_window_ms(-5.0);
    assert_eq!(read(&mut meter), read(&mut with(10.0)));
}

struct All {
    level: LevelMeter,
    true_peak: TruePeakMeter,
    loudness: LoudnessMeter,
}

impl All {
    fn new(rate: u32) -> Self {
        Self {
            level: LevelMeter::new(rate, 2, LevelConfig::DEFAULT).unwrap(),
            true_peak: TruePeakMeter::new(rate, 2).unwrap(),
            loudness: LoudnessMeter::new(rate, 2).unwrap(),
        }
    }

    fn process(&mut self, left: &[f32], right: &[f32]) {
        self.level.process(&[left, right]).unwrap();
        self.true_peak.process(&[left, right]).unwrap();
        self.loudness.process(&[left, right]).unwrap();
    }

    fn reset(&mut self) {
        self.level.reset();
        self.true_peak.reset();
        self.loudness.reset();
    }

    /// Every reading, as bits.
    fn readings(&self) -> Vec<u32> {
        let mut values = vec![
            self.loudness.momentary_lufs(),
            self.loudness.short_term_lufs(),
            self.loudness.integrated_lufs(),
            self.loudness.range_lu(),
            self.loudness.max_momentary_lufs(),
            self.loudness.max_short_term_lufs(),
        ];
        for channel in 0..2 {
            values.push(self.level.rms_db(channel));
            values.push(self.level.max_peak_db(channel));
            values.push(self.level.clone().take_peak_db(channel));
            values.push(self.true_peak.max_peak_db(channel));
            values.push(self.true_peak.clone().take_peak_db(channel));
        }
        values.into_iter().map(f32::to_bits).collect()
    }
}

#[test]
fn block_size_does_not_matter() {
    for rate in [11_025, 44_100, 96_000] {
        let len = rate as usize * 4 + 123;
        let (left, right) = (noise(len, 1), noise(len, 2));
        let mut whole = All::new(rate);
        whole.process(&left, &right);
        let mut pieces = All::new(rate);
        let mut start = 0;
        for size in [0, 1, 7, 64, 128, 3, 1000, 4801].into_iter().cycle() {
            let end = (start + size).min(len);
            pieces.process(&left[start..end], &right[start..end]);
            start = end;
            if start == len {
                break;
            }
        }
        assert_eq!(whole.readings(), pieces.readings());
    }
}

#[test]
fn reset_gives_a_fresh_meter() {
    let (left, right) = (noise(200_123, 1), noise(200_123, 2));
    let mut used = All::new(44_100);
    used.process(&right, &left);
    used.loudness.pause();
    used.reset();
    assert_eq!(used.readings(), All::new(44_100).readings());
    let mut fresh = All::new(44_100);
    used.process(&left, &right);
    fresh.process(&left, &right);
    assert_eq!(used.readings(), fresh.readings());
}

#[test]
fn bad_samples_count_as_zero() {
    let (mut bad, right) = (noise(200_000, 1), noise(200_000, 2));
    let mut zeroed = bad.clone();
    for (i, value) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-40]
        .into_iter()
        .cycle()
        .take(400)
        .enumerate()
    {
        bad[i * 499] = value;
        zeroed[i * 499] = 0.0;
    }
    let (mut a, mut b) = (All::new(48_000), All::new(48_000));
    a.process(&bad, &right);
    b.process(&zeroed, &right);
    assert_eq!(a.readings(), b.readings());
}

#[test]
fn huge_samples_do_no_lasting_harm() {
    let mut all = All::new(48_000);
    let huge: Vec<f32> = (0..1000)
        .map(|n| if n % 3 == 0 { f32::MAX } else { f32::MIN })
        .collect();
    all.process(&huge, &huge);
    assert!(all.true_peak.max_peak_db(0).is_finite());
    assert!(all.level.max_peak_db(0).is_finite());
    let silence = vec![0.0; 48_000 * 5];
    all.process(&silence, &silence);
    assert!(all.loudness.integrated_lufs().is_finite());
    assert_eq!(all.loudness.short_term_lufs(), f32::NEG_INFINITY);
    assert_eq!(all.level.rms_db(0), f32::NEG_INFINITY);
    stereo(&mut all.loudness, 48_000, &[(4.0, -23.0)]);
    near(all.loudness.short_term_lufs(), -23.0, 0.1);
}

#[test]
fn errors_change_nothing() {
    let mut all = All::new(48_000);
    let sound = noise(30_000, 8);
    all.process(&sound, &sound);
    let before = all.readings();
    let wrong = MeterError::ChannelCount {
        expected: 2,
        found: 1,
    };
    let one: &[&[f32]] = &[&[1.0; 960]];
    let uneven: &[&[f32]] = &[&[1.0; 960], &[1.0; 959]];
    for (block, error) in [(one, wrong), (uneven, MeterError::UnevenLengths)] {
        assert_eq!(all.level.process(block), Err(error));
        assert_eq!(all.true_peak.process(block), Err(error));
        assert_eq!(all.loudness.process(block), Err(error));
    }
    assert_eq!(all.readings(), before);

    for rate in [0, 7_999, 192_001] {
        let error = MeterError::SampleRate(rate);
        assert_eq!(TruePeakMeter::new(rate, 2).unwrap_err(), error);
        assert_eq!(LoudnessMeter::new(rate, 2).unwrap_err(), error);
    }
    for count in [0, 9] {
        let error = MeterError::Channels(count);
        let level = LevelMeter::new(48_000, count, LevelConfig::DEFAULT);
        assert_eq!(level.unwrap_err(), error);
        assert_eq!(LoudnessMeter::new(48_000, count).unwrap_err(), error);
    }
    assert_eq!(
        LoudnessMeter::new(48_000, 6).unwrap_err(),
        MeterError::LayoutNeeded(6)
    );
}

/// The same bits on every platform.
#[cfg(feature = "portable-math")]
#[test]
fn fingerprint() {
    const EXPECTED: u64 = 0x9d6f_4606_a693_218c;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for rate in [8_000, 44_100, 48_000, 96_000, 192_000] {
        let len = rate as usize * 5;
        let mut all = All::new(rate);
        all.process(&noise(len, 1), &noise(len, 2));
        for byte in all.readings().into_iter().flat_map(u32::to_le_bytes) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    assert_eq!(hash, EXPECTED, "got {hash:#018x}");
}

/// cargo test --release --test meter speed -- --ignored --nocapture
#[test]
#[ignore = "prints timings; run in release mode"]
fn speed() {
    fn time(name: &str, limit: f64, input: &[f32], mut process: impl FnMut(&[&[f32]])) {
        const ROUNDS: usize = 200;
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            for _ in 0..ROUNDS {
                for block in input.chunks(128) {
                    process(std::hint::black_box(&[block, block]));
                }
            }
            let frames = (ROUNDS * input.len()) as f64;
            best = best.min(start.elapsed().as_secs_f64() * 1e9 / frames);
        }
        println!("  {name:<10} {best:6.2} ns per frame (limit {limit})");
    }

    let len = 128 * 375;
    for (name, input) in [
        ("noise", noise(len, 1)),
        ("silence", vec![0.0; len]),
        ("subnormal", vec![1e-40; len]),
    ] {
        println!("{name}");
        // Start with sound, so that decaying filters are timed too.
        let mut all = All::new(48_000);
        all.process(&noise(len, 2), &noise(len, 3));
        time("level", 3.0, &input, |block| {
            all.level.process(block).unwrap();
        });
        time("true peak", 30.0, &input, |block| {
            all.true_peak.process(block).unwrap();
        });
        time("loudness", 15.0, &input, |block| {
            all.loudness.process(block).unwrap();
        });
        std::hint::black_box(all.readings());
    }
}
