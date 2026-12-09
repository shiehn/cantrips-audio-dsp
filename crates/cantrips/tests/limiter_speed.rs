use cantrips::limiter::{Limiter, LimiterConfig};
use std::{hint::black_box, time::Instant};

/// Best of 20 runs, in ns per stereo frame, including a small buffer copy.
fn ns_per_frame(source: &[f32; 128], release_ms: f32, hold_ms: f32) -> f64 {
    let cfg = LimiterConfig {
        release_ms,
        hold_ms,
        ..LimiterConfig::SAFETY
    };
    let mut l = Limiter::new(48_000, 2, cfg).unwrap();
    let (mut a, mut b) = ([0.0_f32; 128], [0.0_f32; 128]);
    let mut best = f64::MAX;
    for _ in 0..20 {
        // Start each run 60 dB into reduction. At 1000 ms, recovery takes
        // 6 s, so all 2,000 blocks (5.3 s) are measured while reducing.
        a.fill(1e6);
        b.fill(1e6);
        l.process(&mut [&mut a[..], &mut b[..]]).unwrap();
        let start = Instant::now();
        for _ in 0..2_000 {
            a.copy_from_slice(black_box(source));
            b.copy_from_slice(black_box(source));
            l.process(&mut [&mut a[..], &mut b[..]]).unwrap();
            black_box((&a, &b));
        }
        best = best.min(start.elapsed().as_nanos() as f64 / (2_000.0 * 128.0));
    }
    best
}

fn loud() -> [f32; 128] {
    std::array::from_fn(|n| 2.0 * (n as f32 * 0.3).sin())
}

#[test]
#[ignore = "timing"]
fn limiter_is_fast() {
    for hold_ms in [0.0, 0.1, 10.0] {
        let ns = ns_per_frame(&loud(), 50.0, hold_ms);
        println!("hold {hold_ms} ms: {ns:.2} ns per frame");
        assert!(ns <= 10.0); // roomy: meant for a desktop computer
    }
}

#[test]
#[ignore = "timing"]
fn silence_is_not_slow() {
    let normal = ns_per_frame(&loud(), 1000.0, 0.0);
    for quiet in [0.0, f32::from_bits(1), 1e-40, 1e-37] {
        let ns = ns_per_frame(&[quiet; 128], 1000.0, 0.0);
        println!("{quiet:e}: {ns:.2} ns, normal {normal:.2} ns");
        assert!(ns <= normal * 2.0);
    }
}
