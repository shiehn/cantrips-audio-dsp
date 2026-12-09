use super::*;

const RATE: u32 = 48_000;

/// Repeatable noise, -1 to 1.
fn noise(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 8) as f32 / 8_388_608.0 - 1.0
}

fn gain_at(level_db: f32, glide_ms: f32) -> Gain {
    Gain::new(RATE, 1, GainConfig { level_db, glide_ms }).unwrap()
}

fn pan_at(position: f32) -> Pan {
    let config = PanConfig {
        position,
        ..PanConfig::DEFAULT
    };
    Pan::new(RATE, config).unwrap()
}

fn balance_at(law: BalanceLaw, position: f32) -> Balance {
    let config = BalanceConfig {
        law,
        position,
        ..BalanceConfig::DEFAULT
    };
    Balance::new(RATE, config).unwrap()
}

/// The gain at each frame, read by processing ones.
fn gains(gain: &mut Gain, frames: usize) -> Vec<f32> {
    let mut ones = vec![1.0; frames];
    gain.process(&mut [&mut ones[..]]).unwrap();
    ones
}

fn pan_sides(pan: &mut Pan, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut l, mut r) = (vec![9.0; frames], vec![9.0; frames]);
    pan.process(&vec![1.0; frames], &mut l, &mut r).unwrap();
    (l, r)
}

fn balance_sides(balance: &mut Balance, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut l, mut r) = (vec![1.0; frames], vec![1.0; frames]);
    balance.process(&mut l, &mut r).unwrap();
    (l, r)
}

fn power_db(l: f32, r: f32) -> f64 {
    10.0 * (f64::from(l).powi(2) + f64::from(r).powi(2)).log10()
}

/// The sharpest bend: the largest second difference.
fn sharpest_bend(values: &[f32]) -> f32 {
    values
        .windows(3)
        .map(|w| (w[0] - 2.0 * w[1] + w[2]).abs())
        .fold(0.0, f32::max)
}

/// For a 480-frame glide. A linear ramp from 1 to 0 bends 12 times as much.
const SMOOTH: f32 = 40.0 / (480.0 * 480.0);

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Pan, gain and balance in a row, all set again every 300 frames.
fn render(block: usize) -> Vec<f32> {
    let (mut audio_seed, mut setting_seed) = (1, 2);
    let source: Vec<f32> = (0..6000).map(|_| noise(&mut audio_seed)).collect();
    let mut pan = pan_at(0.3);
    let mut gain = Gain::new(RATE, 2, GainConfig::DEFAULT).unwrap();
    let mut balance = balance_at(BalanceLaw::Linear, -0.2);
    let mut output = Vec::new();
    for segment in source.chunks(300) {
        for part in segment.chunks(block) {
            let (mut l, mut r) = (vec![0.0; part.len()], vec![0.0; part.len()]);
            pan.process(part, &mut l, &mut r).unwrap();
            gain.process(&mut [&mut l[..], &mut r[..]]).unwrap();
            balance.process(&mut l, &mut r).unwrap();
            for (l, r) in l.iter().zip(&r) {
                output.extend([*l, *r]);
            }
            // Empty blocks change nothing.
            pan.process(&[], &mut [], &mut []).unwrap();
            let mut empty: [&mut [f32]; 2] = [&mut [], &mut []];
            gain.process(&mut empty).unwrap();
            balance.process(&mut [], &mut []).unwrap();
        }
        pan.set_position(noise(&mut setting_seed));
        gain.set_level_db(20.0 * noise(&mut setting_seed) - 10.0);
        balance.set_position(noise(&mut setting_seed));
    }
    output
}

#[test]
fn decibels_are_accurate() {
    for step in 1..=12_400 {
        let db = -100.0 + step as f32 * 0.01;
        let exact = 10f64.powf(f64::from(db) / 20.0);
        let error = 20.0 * (f64::from(db_to_gain(db)) / exact).log10();
        assert!(error.abs() < 1e-4, "{db} dB is off by {error}");
        let back = gain_to_db(exact as f32);
        assert!((back - db).abs() < 1e-4, "{db} dB came back as {back}");
    }
}

#[test]
fn decibel_edges() {
    assert_eq!(db_to_gain(0.0), 1.0);
    for db in [-100.0, -500.0, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(db_to_gain(db), 0.0);
    }
    assert_eq!(db_to_gain(f32::INFINITY), db_to_gain(24.0));
    assert_eq!(gain_to_db(1.0), 0.0);
    for gain in [0.0, -1.0, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(gain_to_db(gain), -100.0);
    }
    assert!(gain_to_db(f32::INFINITY).is_finite());
}

#[test]
fn glide_ends_at_the_same_time_at_every_rate() {
    for (rate, frames) in [(8_000, 80), (48_000, 480), (192_000, 1920)] {
        let mut gain = Gain::new(rate, 1, GainConfig::DEFAULT).unwrap();
        gains(&mut gain, 1);
        gain.set_level_db(-6.0);
        assert!(gain.is_moving());
        let moved = gains(&mut gain, frames);
        assert_ne!(moved[frames - 2], db_to_gain(-6.0));
        assert_eq!(moved[frames - 1], db_to_gain(-6.0));
        assert_eq!(gain.current_gain(), db_to_gain(-6.0));
        assert!(!gain.is_moving());
    }
}

#[test]
fn zero_time_and_first_setting_apply_at_once() {
    let mut gain = gain_at(0.0, 0.0);
    gains(&mut gain, 1);
    gain.set_level_db(-12.0);
    assert_eq!(gains(&mut gain, 1)[0], db_to_gain(-12.0));

    let mut gain = gain_at(0.0, 1000.0);
    gain.set_level_db(-12.0);
    assert_eq!(gain.current_gain(), db_to_gain(-12.0));
    assert_eq!(gains(&mut gain, 1)[0], db_to_gain(-12.0));
}

#[test]
fn interrupted_glides_are_smooth_and_never_overshoot() {
    for interval in [1, 5, 37, 128, 300, 479] {
        let mut seed = 7;
        let mut gain = gain_at(0.0, 10.0);
        let mut curve = gains(&mut gain, 1);
        for step in 0..500 {
            let silent = step % 5 == 0;
            let level = -20.0 - 20.0 * noise(&mut seed);
            gain.set_level_db(if silent { -100.0 } else { level });
            curve.extend(gains(&mut gain, interval));
        }
        let bend = sharpest_bend(&curve);
        assert!(bend < SMOOTH, "interval {interval}: bend {bend}");
        assert!(curve.iter().all(|g| (0.0..=1.000_001).contains(g)));
    }
}

#[test]
fn automation_once_per_block_is_smooth_and_one_way() {
    let mut gain = gain_at(0.0, 10.0);
    let mut curve = gains(&mut gain, 1);
    for block in 1..=375 {
        gain.set_level_db(gain_to_db(1.0 - block as f32 / 375.0));
        curve.extend(gains(&mut gain, 128));
    }
    assert!(sharpest_bend(&curve) < SMOOTH / 20.0);
    assert!(curve.windows(2).all(|w| w[1] <= w[0] + 1e-6));
}

#[test]
fn silence_is_real() {
    let mut gain = gain_at(0.0, 10.0);
    gains(&mut gain, 1);
    gain.set_level_db(-100.0);
    assert_eq!(gains(&mut gain, 480)[479], 0.0);
    assert!(gains(&mut gain, 100).iter().all(|g| *g == 0.0));
    gain.set_level_db(0.0);
    let up = gains(&mut gain, 480);
    assert!(up[0] < 0.001 && up[240] > 0.4);
    assert_eq!(up[479], 1.0);
}

#[test]
fn unity_passes_bit_for_bit() {
    let source = [
        0.0,
        -0.0,
        1e-45,
        -1e-40,
        f32::MIN_POSITIVE,
        0.1,
        -1.0,
        f32::MAX,
        f32::MIN,
    ];
    let mut gain = gain_at(-6.0, 10.0);
    gains(&mut gain, 1);
    gain.set_level_db(0.0);
    gains(&mut gain, 480);
    let mut audio = source;
    gain.process(&mut [&mut audio[..]]).unwrap();
    assert_eq!(bits(&audio), bits(&source));

    for law in [BalanceLaw::Cut, BalanceLaw::Linear] {
        let (mut l, mut r) = (source, source);
        balance_at(law, 0.0).process(&mut l, &mut r).unwrap();
        assert_eq!(bits(&l), bits(&source));
        assert_eq!(bits(&r), bits(&source));
    }

    let (mut l, mut r) = ([9.0; 9], [9.0; 9]);
    pan_at(-1.0).process(&source, &mut l, &mut r).unwrap();
    assert_eq!(bits(&l), bits(&source));
    assert_eq!(r, [0.0; 9]);
    pan_at(1.0).process(&source, &mut l, &mut r).unwrap();
    assert_eq!(l, [0.0; 9]);
    assert_eq!(bits(&r), bits(&source));
}

#[test]
fn bad_samples_count_as_zero() {
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    for level in [0.0, -6.0, 24.0] {
        let mut gain = gain_at(level, 10.0);
        let mut audio = bad;
        gain.process(&mut [&mut audio[..]]).unwrap();
        assert_eq!(audio, [0.0, 0.0, 0.0, db_to_gain(level)]);
        gain.set_level_db(-20.0);
        let mut audio = bad;
        gain.process(&mut [&mut audio[..]]).unwrap();
        assert_eq!(audio[..3], [0.0; 3]);
        assert!(audio[3].is_finite() && audio[3] > 0.0);
    }
    for position in [-1.0, 0.0, 0.5] {
        let (mut l, mut r) = ([9.0; 4], [9.0; 4]);
        pan_at(position).process(&bad, &mut l, &mut r).unwrap();
        assert_eq!((&l[..3], &r[..3]), (&[0.0; 3][..], &[0.0; 3][..]));
        let (mut l, mut r) = (bad, bad);
        let mut balance = balance_at(BalanceLaw::Linear, position);
        balance.process(&mut l, &mut r).unwrap();
        assert_eq!((&l[..3], &r[..3]), (&[0.0; 3][..], &[0.0; 3][..]));
    }
    let mut loud = [f32::MAX, f32::MIN];
    gain_at(24.0, 10.0).process(&mut [&mut loud[..]]).unwrap();
    assert_eq!(loud, [f32::MAX, f32::MIN]);
}

#[test]
fn bad_settings_are_limited_or_ignored() {
    let mut gain = gain_at(f32::NAN, f32::NAN);
    assert_eq!(gain.level_db(), 0.0);
    gains(&mut gain, 1);
    gain.set_glide_ms(f32::NAN);
    gain.set_level_db(99.0);
    assert_eq!(gain.level_db(), 24.0);
    gain.set_level_db(f32::NAN);
    assert_eq!(gain.level_db(), 24.0);
    assert_eq!(gains(&mut gain, 480)[479], db_to_gain(24.0));
    gain.set_level_db(f32::NEG_INFINITY);
    assert_eq!(gain.level_db(), -100.0);

    // Times are limited to 0 and 1000 ms.
    gain.set_glide_ms(-5.0);
    assert_eq!(gains(&mut gain, 1)[0], 0.0);
    gain.set_glide_ms(1e9);
    gain.set_level_db(0.0);
    let slow = gains(&mut gain, 48_000);
    assert!(slow[40_000] < 1.0);
    assert_eq!(slow[47_999], 1.0);

    let mut pan = pan_at(f32::NAN);
    assert_eq!(pan.position(), 0.0);
    pan.set_position(5.0);
    pan.set_position(f32::NAN);
    assert_eq!(pan.position(), 1.0);
    let mut balance = balance_at(BalanceLaw::Cut, f32::NAN);
    assert_eq!(balance.position(), 0.0);
    balance.set_position(f32::NEG_INFINITY);
    balance.set_position(f32::NAN);
    assert_eq!(balance.position(), -1.0);
}

#[test]
fn errors_change_nothing() {
    for rate in [0, 7_999, 192_001] {
        let error = GainError::SampleRate(rate);
        assert_eq!(Gain::new(rate, 1, GainConfig::DEFAULT).unwrap_err(), error);
        assert_eq!(Pan::new(rate, PanConfig::DEFAULT).unwrap_err(), error);
        assert_eq!(
            Balance::new(rate, BalanceConfig::DEFAULT).unwrap_err(),
            error
        );
    }
    for channels in [0, 9] {
        let error = Gain::new(RATE, channels, GainConfig::DEFAULT).unwrap_err();
        assert_eq!(error, GainError::UnsupportedChannels(channels));
    }

    let mut gain = Gain::new(RATE, 2, GainConfig::DEFAULT).unwrap();
    let (mut a, mut b) = ([1.0; 4], [1.0; 3]);
    let error = gain.process(&mut [&mut a[..]]).unwrap_err();
    assert_eq!(
        error,
        GainError::ChannelCount {
            expected: 2,
            actual: 1
        }
    );
    gain.set_level_db(-6.0);
    let error = gain.process(&mut [&mut a[..], &mut b[..]]).unwrap_err();
    assert_eq!(error, GainError::UnevenLengths);
    assert_eq!((a, b), ([1.0; 4], [1.0; 3]));
    // No frame has passed, so the setting still applies at once.
    assert_eq!(gain.current_gain(), db_to_gain(-6.0));

    let error = pan_at(0.0).process(&[1.0; 4], &mut a, &mut b).unwrap_err();
    assert_eq!(error, GainError::UnevenLengths);
    let error = balance_at(BalanceLaw::Cut, 1.0)
        .process(&mut a, &mut b)
        .unwrap_err();
    assert_eq!(error, GainError::UnevenLengths);
    assert_eq!((a, b), ([1.0; 4], [1.0; 3]));
}

#[test]
fn one_to_eight_channels_get_the_same_gain() {
    for count in 1..=8 {
        let mut gain = Gain::new(RATE, count, GainConfig::DEFAULT).unwrap();
        let mut audio = vec![vec![1.0; 600]; count];
        for level in [0.0, -9.0] {
            gain.set_level_db(level);
            let mut channels: Vec<&mut [f32]> = audio.iter_mut().map(|c| &mut c[..]).collect();
            gain.process(&mut channels).unwrap();
        }
        assert!(audio.iter().all(|channel| *channel == audio[0]));
        assert_eq!(audio[0][599], db_to_gain(-9.0));
    }
}

#[test]
fn block_size_does_not_matter() {
    let whole = bits(&render(300));
    for block in [1, 7, 63, 64, 65, 128] {
        assert!(bits(&render(block)) == whole, "block size {block} differs");
    }
}

#[test]
fn pan_has_constant_power_and_mirrors() {
    for step in 0..=1000 {
        let x = step as f32 / 1000.0;
        let (l, r) = pan_sides(&mut pan_at(x), 1);
        assert!(power_db(l[0], r[0]).abs() < 0.001, "position {x}");
        let (mirror_l, mirror_r) = pan_sides(&mut pan_at(-x), 1);
        assert_eq!((l, r), (mirror_r, mirror_l));
    }
    let (l, r) = pan_sides(&mut pan_at(0.0), 1);
    assert_eq!(l, r);
    assert!((20.0 * f64::from(l[0]).log10() + 3.0103).abs() < 0.001);
}

#[test]
fn moving_pan_is_smooth_and_keeps_power() {
    let (mut pan, mut mirror) = (pan_at(-1.0), pan_at(1.0));
    let (mut l, mut r) = pan_sides(&mut pan, 1);
    pan_sides(&mut mirror, 1);
    for (x, frames) in [(1.0, 200), (-0.5, 100), (0.2, 300), (1.0, 480)] {
        pan.set_position(x);
        mirror.set_position(-x);
        let (more_l, more_r) = pan_sides(&mut pan, frames);
        let (mirror_l, mirror_r) = pan_sides(&mut mirror, frames);
        assert_eq!((&more_l, &more_r), (&mirror_r, &mirror_l));
        l.extend(more_l);
        r.extend(more_r);
    }
    assert!(l.iter().zip(&r).all(|(l, r)| power_db(*l, *r).abs() < 0.1));
    assert!(sharpest_bend(&l) < SMOOTH && sharpest_bend(&r) < SMOOTH);
    assert_eq!((l.last(), r.last()), (Some(&0.0), Some(&1.0)));
    assert!(!pan.is_moving());
}

#[test]
fn balance_follows_its_law() {
    for step in 0..=100 {
        let x = step as f32 / 100.0;
        for (law, near) in [(BalanceLaw::Cut, 1.0), (BalanceLaw::Linear, 1.0 + x)] {
            let right = balance_sides(&mut balance_at(law, x), 1);
            assert_eq!(right, (vec![1.0 - x], vec![near]));
            let left = balance_sides(&mut balance_at(law, -x), 1);
            assert_eq!(left, (vec![near], vec![1.0 - x]));
        }
    }
    assert_eq!(BalanceConfig::default().law, BalanceLaw::Cut);
}

#[test]
fn balance_never_mixes_the_sides() {
    let mut balance = balance_at(BalanceLaw::Linear, 0.5);
    let (mut l, mut r) = ([0.0; 600], [1.0; 600]);
    balance.process(&mut l, &mut r).unwrap();
    balance.set_position(-0.5);
    balance.process(&mut l, &mut r).unwrap();
    assert_eq!(l, [0.0; 600]);
}

#[test]
fn moving_balance_is_smooth_across_the_centre() {
    for law in [BalanceLaw::Cut, BalanceLaw::Linear] {
        let mut balance = balance_at(law, -1.0);
        let (mut l, mut r) = balance_sides(&mut balance, 1);
        for (x, frames) in [(1.0, 480), (-1.0, 300), (1.0, 481)] {
            balance.set_position(x);
            let (more_l, more_r) = balance_sides(&mut balance, frames);
            l.extend(more_l);
            r.extend(more_r);
        }
        // Linear covers twice the range.
        assert!(sharpest_bend(&l) < 2.0 * SMOOTH && sharpest_bend(&r) < 2.0 * SMOOTH);
        assert_eq!(l.last(), Some(&0.0));
        assert!(!balance.is_moving());
    }
}

#[test]
fn reset_is_like_new_with_the_same_settings() {
    let mut gain = gain_at(-3.0, 10.0);
    gains(&mut gain, 10);
    gain.set_level_db(-50.0);
    gain.set_glide_ms(500.0);
    gains(&mut gain, 10);
    gain.reset();
    assert_eq!(format!("{gain:?}"), format!("{:?}", gain_at(-50.0, 500.0)));

    let mut pan = pan_at(0.5);
    pan_sides(&mut pan, 10);
    pan.set_position(-1.0);
    pan_sides(&mut pan, 10);
    pan.reset();
    assert_eq!(format!("{pan:?}"), format!("{:?}", pan_at(-1.0)));

    let mut balance = balance_at(BalanceLaw::Linear, 0.5);
    balance_sides(&mut balance, 10);
    balance.set_position(-1.0);
    balance_sides(&mut balance, 10);
    balance.reset();
    let fresh = balance_at(BalanceLaw::Linear, -1.0);
    assert_eq!(format!("{balance:?}"), format!("{fresh:?}"));
}

/// A type that owns heap memory needs dropping. These do not.
#[test]
fn processors_own_no_heap_memory() {
    assert!(!core::mem::needs_drop::<Gain>());
    assert!(!core::mem::needs_drop::<Pan>());
    assert!(!core::mem::needs_drop::<Balance>());
}

/// The same bits on every platform.
#[cfg(feature = "portable-math")]
#[test]
fn fingerprint() {
    const EXPECTED: u64 = 0xd6d4_9b61_aa93_a6f9;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64; // FNV-1a
    for byte in render(128).iter().flat_map(|v| v.to_bits().to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    assert_eq!(hash, EXPECTED, "got {hash:#018x}");
}

/// `cargo test --release gain::tests::speed -- --ignored --nocapture`
///
/// Times include copying fresh input into place for each block.
#[test]
#[ignore = "prints timings"]
fn speed() {
    use std::hint::black_box;
    use std::time::Instant;
    const FRAMES: usize = 128;
    const BLOCKS: usize = 20_000;

    fn time(name: &str, input: &[f32], mut work: impl FnMut(usize, &mut [f32], &mut [f32])) {
        let (mut l, mut r) = ([0.0; FRAMES], [0.0; FRAMES]);
        let mut best = f64::MAX;
        for _ in 0..10 {
            let start = Instant::now();
            for block in 0..BLOCKS {
                l.copy_from_slice(black_box(input));
                r.copy_from_slice(black_box(input));
                work(block, &mut l, &mut r);
                black_box((&mut l, &mut r));
            }
            best = best.min(start.elapsed().as_secs_f64());
        }
        let ns = best * 1e9 / (BLOCKS * FRAMES) as f64;
        println!("{name:<32} {ns:.3} ns per frame");
    }

    let mut seed = 3;
    let sound: Vec<f32> = (0..FRAMES).map(|_| noise(&mut seed)).collect();
    let inputs = [
        ("sound", sound),
        ("silence", vec![0.0; FRAMES]),
        ("subnormal", vec![1e-40; FRAMES]),
    ];
    for (kind, input) in &inputs {
        for moving in [false, true] {
            let state = if moving { "moving" } else { "still" };
            // Set again every block, so a 10 ms glide never finishes.
            let next = |block: usize| if moving && block % 2 == 1 { -0.7 } else { 0.4 };
            let mut gain = Gain::new(RATE, 2, GainConfig::DEFAULT).unwrap();
            let mut pan = pan_at(0.4);
            let mut balance = balance_at(BalanceLaw::Linear, 0.4);

            time(&format!("gain, {state}, {kind}"), input, |block, l, r| {
                gain.set_level_db(10.0 * next(block));
                gain.process(&mut [l, r]).unwrap();
            });
            time(&format!("pan, {state}, {kind}"), input, |block, l, r| {
                pan.set_position(next(block));
                pan.process(input, l, r).unwrap();
            });
            time(
                &format!("balance, {state}, {kind}"),
                input,
                |block, l, r| {
                    balance.set_position(next(block));
                    balance.process(l, r).unwrap();
                },
            );
            time(
                &format!("gain + balance, {state}, {kind}"),
                input,
                |block, l, r| {
                    gain.set_level_db(10.0 * next(block));
                    balance.set_position(next(block));
                    gain.process(&mut [&mut *l, &mut *r]).unwrap();
                    balance.process(l, r).unwrap();
                },
            );
        }
    }
}
