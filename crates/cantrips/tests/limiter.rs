use cantrips::limiter::{Limiter, LimiterConfig, LimiterError};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Exact on every platform, in [-1, 1).
    fn noise(&mut self) -> f32 {
        ((self.next() >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32
    }
}

fn noise(seed: u64, channels: usize, frames: usize, amp: f32) -> Vec<Vec<f32>> {
    let mut rng = Rng(seed);
    (0..channels)
        .map(|_| (0..frames).map(|_| rng.noise() * amp).collect())
        .collect()
}

/// No hold.
fn config(ceiling_db: f32, release_ms: f32, look_ahead_ms: f32) -> LimiterConfig {
    LimiterConfig {
        ceiling_db,
        hold_ms: 0.0,
        release_ms,
        look_ahead_ms,
    }
}

fn run(l: &mut Limiter, input: &[Vec<f32>], block: usize) -> Vec<Vec<f32>> {
    let mut out = input.to_vec();
    let frames = out[0].len();
    let mut at = 0;
    while at < frames {
        let end = (at + block).min(frames);
        let mut view: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[at..end]).collect();
        l.process(&mut view).unwrap();
        at = end;
    }
    out
}

fn bits(audio: &[Vec<f32>]) -> Vec<Vec<u32>> {
    audio
        .iter()
        .map(|c| c.iter().map(|s| s.to_bits()).collect())
        .collect()
}

// Real ceiling, any input, first sample, 1 to 8 channels, extreme rates.
#[test]
fn no_output_exceeds_the_ceiling() {
    let mut rng = Rng(1);
    for rate in [8_000, 48_000, 192_000] {
        for channels in 1..=8 {
            for look in [0.0, 1.0, 10.0] {
                for db in [-24.0_f32, -3.0, -0.1, 0.0] {
                    let mut l = Limiter::new(rate, channels, config(db, 10.0, look)).unwrap();
                    let c = l.ceiling();
                    let exact = 10f64.powf(db as f64 / 20.0);
                    assert!(c as f64 <= exact * (1.0 + 1e-15));
                    assert!(c as f64 >= exact * (1.0 - 2e-7));

                    // Random bit patterns: every magnitude, NaN and infinity.
                    let mut input: Vec<Vec<f32>> = (0..channels)
                        .map(|_| {
                            (0..4_000)
                                .map(|_| f32::from_bits(rng.next() as u32))
                                .collect()
                        })
                        .collect();
                    input[0][0] = f32::MAX;
                    for s in run(&mut l, &input, 128).iter().flatten() {
                        assert!(s.is_finite() && s.abs() <= c, "{s} above {c}");
                    }

                    // Moderate overloads, where rounding is the risk.
                    l.reset();
                    let input = noise(rng.next(), channels, 4_000, 3.0);
                    for s in run(&mut l, &input, 128).iter().flatten() {
                        assert!(s.abs() <= c);
                    }
                }
            }
        }
    }
}

// Peaks so close to the ceiling that the gain rounds to 1.
#[test]
fn a_peak_just_over_the_ceiling_is_limited() {
    for look in [0.0, 5.0] {
        for step in 1..5 {
            let mut l = Limiter::new(48_000, 1, config(-3.0, 50.0, look)).unwrap();
            let c = l.ceiling();
            let over = f32::from_bits(c.to_bits() + step);
            for s in &run(&mut l, &[vec![over; 1_000]], 128)[0] {
                assert!(*s <= c);
            }
        }
    }
}

// Bit for bit below (and at) the ceiling; latency.
#[test]
fn below_the_ceiling_is_untouched() {
    for (look, latency) in [(0.0, 0), (5.0, 240)] {
        for hold_ms in [0.0, 50.0] {
            let cfg = LimiterConfig {
                hold_ms,
                ..config(-3.0, 50.0, look)
            };
            let mut l = Limiter::new(48_000, 2, cfg).unwrap();
            assert_eq!(l.latency_frames(), latency);
            let c = l.ceiling();
            let mut input = noise(2, 2, 20_000, 0.7);
            input[0][..5].copy_from_slice(&[c, -c, -0.0, f32::from_bits(1), f32::MIN_POSITIVE]);
            let (inp, out) = (bits(&input), bits(&run(&mut l, &input, 128)));
            for ch in 0..2 {
                assert!(out[ch][..latency].iter().all(|&b| b == 0));
                assert_eq!(out[ch][latency..], inp[ch][..20_000 - latency]);
            }
            assert_eq!(l.gain_reduction_db(), 0.0);
        }
    }
}

// Release means the same at every rate, and recovery ends exactly.
#[test]
fn release_recovers_10_db_in_the_stated_time() {
    for rate in [8_000_u32, 44_100, 48_000, 192_000] {
        for ms in [10_u32, 50, 1000] {
            let mut l = Limiter::new(rate, 1, config(-3.0, ms as f32, 0.0)).unwrap();
            let t = (rate * ms / 1000) as usize;
            let mut input = vec![vec![0.05_f32; 2 * t + 100]];
            input[0][0] = l.ceiling() * 10.0; // 20 dB over
            let out = run(&mut l, &input, 128);
            let db = 20.0 * (out[0][t] / 0.05).log10();
            assert!((db + 10.0).abs() < 0.1, "{rate} Hz, {ms} ms: {db} dB");
            assert!(
                out[0][2 * t + 2..]
                    .iter()
                    .all(|s| s.to_bits() == 0.05_f32.to_bits())
            );
        }
    }
}

// The gain stays put for the hold, then recovers 10 dB in the release time.
// Recovery ends exactly, with and without look-ahead.
#[test]
fn hold_delays_the_release() {
    for rate in [8_000_u32, 48_000, 192_000] {
        for look in [0.0, 5.0] {
            for hold in [0_u32, 10, 50] {
                let cfg = LimiterConfig {
                    hold_ms: hold as f32,
                    ..config(-3.0, 50.0, look)
                };
                let mut l = Limiter::new(rate, 1, cfg).unwrap();
                let latency = l.latency_frames();
                let held = (rate * hold / 1000) as usize;
                let t = (rate * 50 / 1000) as usize;
                let done = latency + held + 2 * t + latency + 2;

                let mut input = vec![vec![0.05_f32; done + 100]];
                input[0][0] = l.ceiling() * 10.0; // 20 dB over
                let out = &run(&mut l, &input, 128)[0];

                for s in &out[latency + 1..=latency + held] {
                    assert!((20.0 * (s / 0.05).log10() + 20.0).abs() < 0.01);
                }
                if latency == 0 {
                    assert!(
                        out[held + 1] > 0.005 * 1.00005,
                        "release starts after the hold"
                    );
                    let db = 20.0 * (out[held + t] / 0.05).log10();
                    assert!(
                        (db + 10.0).abs() < 0.1,
                        "{rate} Hz, hold {hold} ms: {db} dB"
                    );
                }
                assert!(
                    out[done..]
                        .iter()
                        .all(|s| s.to_bits() == 0.05_f32.to_bits())
                );
            }
        }
    }
}

// Each equal peak restarts the hold, so a steady tone gets a steady gain.
#[test]
fn hold_keeps_the_gain_steady_on_a_tone() {
    let cfg = LimiterConfig {
        hold_ms: 10.0,
        ..LimiterConfig::SAFETY
    };
    let mut l = Limiter::new(48_000, 1, cfg).unwrap();
    let input: Vec<f32> = (0..10_000)
        .map(|n| 2.0 * ((n % 48) as f32 * std::f32::consts::TAU / 48.0).sin())
        .collect();
    let expected = l.ceiling() / 2.0;
    let out = run(&mut l, std::slice::from_ref(&input), 128);
    for (x, y) in input.iter().zip(&out[0]).skip(12) {
        assert!((y - x * expected).abs() < 1e-6);
    }
}

#[test]
fn shortening_the_hold_ends_one_in_progress() {
    let cfg = LimiterConfig {
        hold_ms: 50.0,
        ..LimiterConfig::SAFETY
    };
    let mut l = Limiter::new(48_000, 1, cfg).unwrap();
    let peak = l.ceiling() * 10.0;
    run(&mut l, &[vec![peak]], 1);
    l.set_hold_ms(0.0);
    let out = run(&mut l, &[vec![0.05; 5_000]], 128);
    assert!(
        out[0][4_802..]
            .iter()
            .all(|s| s.to_bits() == 0.05_f32.to_bits())
    );
}

// With look-ahead, the gain glides down and arrives on time.
#[test]
fn look_ahead_catches_peaks_cleanly() {
    let mut l = Limiter::new(48_000, 1, config(-3.0, 50.0, 5.0)).unwrap();
    let (c, latency) = (l.ceiling(), l.latency_frames());
    let mut input = vec![vec![0.5_f32; 4_000]];
    input[0][2_000..].fill(4.0);
    let out = run(&mut l, &input, 128);
    let gain: Vec<f32> = (latency..4_000)
        .map(|n| out[0][n] / input[0][n - latency])
        .collect();
    let largest_step = (1.0 - c / 4.0) / 121.0 * 1.01;
    for pair in gain.windows(2) {
        assert!((pair[1] - pair[0]).abs() <= largest_step);
    }
    let first_loud = out[0][2_000 + latency];
    assert!(first_loud <= c && first_loud >= c * (1.0 - 1e-5));
}

#[test]
fn block_size_does_not_change_the_output() {
    for look in [0.0, 3.0] {
        for hold_ms in [0.0, 2.0] {
            let input = noise(3, 2, 10_000, 2.0);
            let cfg = LimiterConfig {
                hold_ms,
                ..config(-3.0, 50.0, look)
            };
            let make = || Limiter::new(48_000, 2, cfg).unwrap();
            let whole = bits(&run(&mut make(), &input, 10_000));
            for block in [1, 7, 64, 128, 1_000] {
                assert!(
                    bits(&run(&mut make(), &input, block)) == whole,
                    "block {block}"
                );
            }
        }
    }
}

#[test]
fn all_channels_get_the_same_gain() {
    for look in [0.0, 3.0] {
        let mut input = noise(4, 1, 10_000, 4.0);
        let quiet = input[0].iter().map(|s| s * 0.25).collect();
        input.push(quiet);
        let mut l = Limiter::new(48_000, 2, config(-3.0, 50.0, look)).unwrap();
        let out = run(&mut l, &input, 128);
        for (a, b) in out[0].iter().zip(&out[1]) {
            assert!((a * 0.25 - b).abs() <= 1e-6);
        }
    }
}

// A bad sample acts exactly like a zero, so later audio is unharmed.
#[test]
fn non_finite_input_acts_like_zero() {
    for look in [0.0, 3.0] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut dirty = noise(5, 2, 5_000, 2.0);
            let mut clean = dirty.clone();
            for n in [0, 1_000, 1_001, 3_000] {
                dirty[0][n] = bad;
                clean[0][n] = 0.0;
            }
            let make = || Limiter::new(48_000, 2, config(-3.0, 50.0, look)).unwrap();
            let a = bits(&run(&mut make(), &dirty, 128));
            let b = bits(&run(&mut make(), &clean, 128));
            assert!(a == b);
        }
    }
}

#[test]
fn a_huge_peak_does_not_mute_the_track_for_long() {
    let mut l = Limiter::new(48_000, 1, LimiterConfig::SAFETY).unwrap();
    let mut input = vec![vec![0.05_f32; 20_000]];
    input[0][0] = 1e30;
    let out = run(&mut l, &input, 128);
    assert!(
        out[0][15_122..]
            .iter()
            .all(|s| s.to_bits() == 0.05_f32.to_bits())
    ); // 15 ms of hold, then 300 ms
}

#[test]
fn settings_are_brought_into_range() {
    let low = LimiterConfig {
        hold_ms: -1.0,
        ..config(-99.0, 1.0, -5.0)
    };
    let l = Limiter::new(1, 1, low).unwrap();
    assert_eq!(
        (l.ceiling_db(), l.hold_ms(), l.release_ms()),
        (-24.0, 0.0, 10.0)
    );
    assert_eq!((l.latency_frames(), l.sample_rate()), (0, 8_000));

    let high = LimiterConfig {
        hold_ms: 999.0,
        ..config(f32::INFINITY, 1e9, 50.0)
    };
    let l = Limiter::new(48_000, 1, high).unwrap();
    assert_eq!(
        (l.ceiling_db(), l.hold_ms(), l.release_ms()),
        (0.0, 50.0, 1000.0)
    );
    assert_eq!((l.latency_frames(), l.ceiling()), (480, 1.0));
    assert_eq!(
        Limiter::new(u32::MAX, 1, LimiterConfig::SAFETY)
            .unwrap()
            .sample_rate(),
        192_000
    );

    let nan = LimiterConfig {
        hold_ms: f32::NAN,
        ..config(f32::NAN, f32::NAN, f32::NAN)
    };
    let mut l = Limiter::new(48_000, 1, nan).unwrap();
    assert_eq!(
        (l.ceiling_db(), l.hold_ms(), l.release_ms()),
        (-3.0, 15.0, 50.0)
    );
    assert_eq!(l.latency_frames(), 0);
    l.set_hold_ms(20.0);
    l.set_ceiling_db(f32::NAN);
    l.set_hold_ms(f32::NAN);
    l.set_release_ms(f32::NAN);
    assert_eq!(
        (l.ceiling_db(), l.hold_ms(), l.release_ms()),
        (-3.0, 20.0, 50.0)
    );
    l.set_ceiling_db(9.0);
    l.set_hold_ms(51.0);
    l.set_release_ms(0.0);
    assert_eq!(
        (l.ceiling_db(), l.hold_ms(), l.release_ms()),
        (0.0, 50.0, 10.0)
    );
}

#[test]
fn wrong_shapes_are_errors_and_silent() {
    for channels in [0, 9] {
        let made = Limiter::new(48_000, channels, LimiterConfig::SAFETY);
        assert!(matches!(made, Err(LimiterError::ChannelCount)));
    }
    let mut l = Limiter::new(48_000, 2, LimiterConfig::SAFETY).unwrap();
    let (mut a, mut b) = ([9.0_f32; 8], [9.0_f32; 7]);
    assert_eq!(
        l.process(&mut [&mut a[..], &mut b[..]]),
        Err(LimiterError::BufferShape)
    );
    assert!(a.iter().chain(&b).all(|&s| s == 0.0));
    a.fill(9.0);
    assert_eq!(l.process(&mut [&mut a[..]]), Err(LimiterError::BufferShape));
    assert!(a.iter().all(|&s| s == 0.0));
    assert_eq!(l.process(&mut [&mut [], &mut []]), Ok(()));
}

// The ceiling in force always holds, and the new one arrives on time.
#[test]
fn ceiling_holds_while_it_moves() {
    for look in [0.0, 5.0] {
        let mut l = Limiter::new(48_000, 1, config(0.0, 50.0, look)).unwrap();
        let input = noise(6, 1, 4_000, 4.0);
        run(&mut l, &input, 128);
        for target in [-24.0, -6.0] {
            let old = l.ceiling();
            let new = Limiter::new(48_000, 1, config(target, 50.0, look))
                .unwrap()
                .ceiling();
            l.set_ceiling_db(target);
            for (n, &x) in input[0].iter().enumerate() {
                let mut s = [x];
                l.process(&mut [&mut s[..]]).unwrap();
                assert!(s[0].abs() <= l.ceiling());
                assert!(l.ceiling() >= old.min(new) && l.ceiling() <= old.max(new));
                if n > 960 + l.latency_frames() {
                    assert_eq!(l.ceiling(), new);
                }
            }
        }
    }
}

// A full-scale 1 kHz sine moves at most 0.131 per frame. A click moves more.
#[test]
fn changing_settings_makes_no_click() {
    for look in [0.0, 5.0] {
        for phase in 0..48 {
            let mut l = Limiter::new(48_000, 1, config(0.0, 1000.0, look)).unwrap();
            let mut previous = 0.0_f32;
            for n in 0..12_000 {
                if n == 2_000 + phase {
                    l.set_ceiling_db(-24.0)
                }
                if n == 3_500 + phase {
                    l.set_hold_ms(50.0)
                }
                if n == 5_000 + phase {
                    l.set_release_ms(10.0)
                }
                if n == 6_500 + phase {
                    l.set_hold_ms(0.0)
                }
                if n == 8_000 + phase {
                    l.set_ceiling_db(0.0)
                }
                let mut s = [(n as f32 * std::f32::consts::TAU / 48.0).sin()];
                l.process(&mut [&mut s[..]]).unwrap();
                assert!((s[0] - previous).abs() < 0.14, "frame {n}");
                previous = s[0];
            }
        }
    }
}

#[test]
fn reset_gives_a_fresh_limiter() {
    for look in [0.0, 5.0] {
        let input = noise(7, 2, 5_000, 2.0);
        let mut used = Limiter::new(48_000, 2, config(-3.0, 50.0, look)).unwrap();
        run(&mut used, &input, 128);
        used.set_ceiling_db(-12.0);
        used.set_hold_ms(2.0);
        used.set_release_ms(200.0);
        used.reset();
        assert_eq!(used.gain_reduction_db(), 0.0);
        let cfg = LimiterConfig {
            hold_ms: 2.0,
            ..config(-12.0, 200.0, look)
        };
        let mut fresh = Limiter::new(48_000, 2, cfg).unwrap();
        assert_eq!(used.ceiling(), fresh.ceiling());
        assert!(bits(&run(&mut used, &input, 128)) == bits(&run(&mut fresh, &input, 128)));
    }
}

#[test]
fn meter_reads_gain_reduction() {
    let mut l = Limiter::new(48_000, 1, LimiterConfig::SAFETY).unwrap();
    assert_eq!(l.gain_reduction_db(), 0.0);
    let loud = vec![vec![l.ceiling() * 4.0; 128]];
    run(&mut l, &loud, 128);
    assert!((l.gain_reduction_db() - 12.041).abs() < 0.01);
    run(&mut l, &[vec![0.0; 48_000]], 128);
    assert_eq!(l.gain_reduction_db(), 0.0);
}

// Run on every platform. Fails until GOLDEN is recorded from the first
// reviewed build; after that it must never change by accident.
#[cfg(feature = "portable-math")]
#[test]
fn output_is_identical_on_every_platform() {
    const GOLDEN: u64 = 0x3a86_9166_0f8b_ec47;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for look in [0.0, 5.0] {
        for hold_ms in [0.0, 2.0] {
            let cfg = LimiterConfig {
                hold_ms,
                ..config(-3.0, 50.0, look)
            };
            let mut l = Limiter::new(44_100, 2, cfg).unwrap();
            for s in run(&mut l, &noise(8, 2, 50_000, 2.0), 128).iter().flatten() {
                hash = (hash ^ s.to_bits() as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    assert_eq!(hash, GOLDEN, "got {hash:#x}");
}
