//! The raw block numbers and the display ballistics.

use cantrips::meter::{
    Ballistics, BallisticsConfig, Coefficients, WholeLevel, peak, peak_and_mean_square,
};

const RATE: f64 = 48_000.0;
const BLOCK: u32 = 480; // 10 ms

fn db(x: f32) -> f64 {
    20.0 * f64::from(x).log10()
}

/// A small deterministic generator, so failures repeat.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[test]
fn block_numbers_of_known_signals() {
    assert_eq!(peak_and_mean_square(&[]), (0.0, 0.0));
    assert_eq!(peak(&[]), 0.0);
    assert_eq!(
        peak_and_mean_square(&[0.5, -1.0, 0.25, 0.0]),
        (1.0, 0.328_125)
    );
    assert_eq!(peak(&[-0.75, 0.5]), 0.75);
    // A NaN is passed over by the peak and makes the mean square NaN: nothing is replaced.
    let (p, ms) = peak_and_mean_square(&[0.5, f32::NAN]);
    assert_eq!(p, 0.5);
    assert!(ms.is_nan());
    assert_eq!(peak(&[f32::NEG_INFINITY, 0.5]), f32::INFINITY);
}

#[test]
fn the_mean_square_is_a_fused_multiply_add_in_order() {
    let mut noise = Noise(0x5eed);
    for len in [1usize, 2, 3, 7, 64, 480, 4096] {
        let x: Vec<f32> = (0..len).map(|_| noise.next()).collect();
        let mut sum = 0.0f32;
        for &v in &x {
            sum = v.mul_add(v, sum);
        }
        let (_, ms) = peak_and_mean_square(&x);
        assert_eq!(ms.to_bits(), (sum / len as f32).to_bits(), "len {len}");
    }
    // A block where the fused sum and a rounded multiply then add differ, so the rule is observable.
    let x = [1.0 + f32::EPSILON, 1.0 - f32::EPSILON / 2.0];
    let fused = x[1].mul_add(x[1], x[0].mul_add(x[0], 0.0));
    let rounded = x[1] * x[1] + x[0] * x[0];
    assert_ne!(fused, rounded);
    assert_eq!(peak_and_mean_square(&x).1, fused / 2.0);
}

#[test]
fn the_peak_is_the_same_however_the_signal_is_split() {
    let mut noise = Noise(7);
    let x: Vec<f32> = (0..10_000).map(|_| noise.next()).collect();
    let whole = peak(&x);
    let split = x.chunks(333).map(peak).fold(0.0f32, f32::max);
    assert_eq!(whole.to_bits(), split.to_bits());
    assert_eq!(peak_and_mean_square(&x).0.to_bits(), whole.to_bits());
}

#[test]
fn a_whole_level_sums_squares_in_double_precision() {
    let mut noise = Noise(11);
    let x: Vec<f32> = (0..9_999).map(|_| noise.next() * 0.5).collect();
    let mut by_block = WholeLevel::new();
    for b in x.chunks(512) {
        by_block.add(b);
    }
    let mut by_sample = WholeLevel::new();
    let mut sum = 0.0f64;
    for &v in &x {
        by_sample.push(v);
        sum += f64::from(v) * f64::from(v);
    }
    assert_eq!(by_block, by_sample);
    assert_eq!(by_sample.count(), 9_999);
    assert_eq!(by_sample.sum_squares().to_bits(), sum.to_bits());
    assert_eq!(
        by_sample.rms().to_bits(),
        ((sum / 9_999.0).sqrt() as f32).to_bits()
    );
    assert_eq!(by_sample.peak().to_bits(), peak(&x).to_bits());
    assert_eq!(WholeLevel::new().rms(), 0.0);
    // A full-scale square wave reads exactly 1.
    let mut square = WholeLevel::new();
    square.add(&[1.0, -1.0, 1.0, -1.0]);
    assert_eq!((square.peak(), square.rms()), (1.0, 1.0));
}

#[test]
fn coefficients_follow_the_config() {
    let c = Coefficients::new(&BallisticsConfig::DEFAULT, RATE, BLOCK);
    // 20 dB/s over 10 ms is 0.2 dB per block.
    assert!(
        (db(c.peak_decay) + 0.2).abs() < 1e-5,
        "{}",
        db(c.peak_decay)
    );
    assert!((f64::from(c.rms_smoothing) - (1.0 - (-0.01f64 / 0.3).exp())).abs() < 1e-7);
    assert_eq!(c.hold_frames, 72_000);
    assert_eq!(c.frames, BLOCK);
    assert_eq!(BallisticsConfig::default(), BallisticsConfig::DEFAULT);
    // A rate below 1 counts as 1.
    assert_eq!(
        Coefficients::new(&BallisticsConfig::DEFAULT, 0.0, 1).hold_frames,
        2
    );
}

#[test]
fn the_peak_falls_at_the_set_rate_after_the_hold_ends() {
    let c = Coefficients::new(&BallisticsConfig::DEFAULT, RATE, BLOCK);
    let mut m = Ballistics::<2>::new();
    let r = m.process([0.5, 0.25], [0.0; 2], &c);
    assert_eq!((r.peak, r.hold), ([0.5, 0.25], [0.5, 0.25]));
    // One second of silence: the peak falls 20 dB; the hold stays until 1.5 s.
    let mut r = r;
    for _ in 0..100 {
        r = m.process([0.0; 2], [0.0; 2], &c);
    }
    assert!(
        (db(r.peak[0]) - (db(0.5) - 20.0)).abs() < 1e-3,
        "{}",
        db(r.peak[0])
    );
    assert_eq!(r.hold, [0.5, 0.25]);
    for _ in 0..49 {
        r = m.process([0.0; 2], [0.0; 2], &c);
    }
    assert_eq!(r.hold, [0.5, 0.25], "still held just before 1.5 s");
    r = m.process([0.0; 2], [0.0; 2], &c);
    assert_eq!(
        r.hold, r.peak,
        "the hold follows the falling peak from 1.5 s"
    );
    assert!(r.hold[0] < 0.5);
}

#[test]
fn a_new_peak_resets_the_hold() {
    let c = Coefficients::new(&BallisticsConfig::DEFAULT, RATE, BLOCK);
    let mut m = Ballistics::<1>::new();
    m.process([0.5], [0.0], &c);
    for _ in 0..140 {
        m.process([0.0], [0.0], &c);
    }
    // An equal peak counts as new and restarts the hold time.
    m.process([0.5], [0.0], &c);
    let mut r = m.process([0.0], [0.0], &c);
    for _ in 0..140 {
        r = m.process([0.0], [0.0], &c);
    }
    assert_eq!(r.hold, [0.5]);
}

#[test]
fn the_rms_settles_with_its_time_constant() {
    let config = BallisticsConfig::DEFAULT;
    let c = Coefficients::new(&config, RATE, BLOCK);
    let mut m = Ballistics::<1>::new();
    let mut r = m.process([0.0], [0.0], &c);
    // 30 blocks of 10 ms = one time constant: 1 - 1/e of the way to a mean square of 0.25.
    for _ in 0..30 {
        r = m.process([0.5], [0.25], &c);
    }
    let ms = f64::from(r.rms[0]).powi(2);
    assert!((ms - 0.25 * (1.0 - (-1.0f64).exp())).abs() < 2e-3, "{ms}");
    for _ in 0..1_000 {
        r = m.process([0.5], [0.25], &c);
    }
    assert!((r.rms[0] - 0.5).abs() < 1e-5);
}

#[test]
fn clips_count_blocks_that_reach_full_scale_on_any_channel() {
    let c = Coefficients::new(&BallisticsConfig::DEFAULT, RATE, BLOCK);
    let mut m = Ballistics::<2>::new();
    assert_eq!(m.process([0.999, 0.5], [0.0; 2], &c).clips, 0);
    assert_eq!(m.process([0.2, 1.0], [0.0; 2], &c).clips, 1);
    assert_eq!(m.process([1.5, 1.5], [0.0; 2], &c).clips, 2);
    assert_eq!(m.process([0.0, 0.0], [0.0; 2], &c).clips, 2);
    m.reset();
    assert_eq!(m, Ballistics::default());
}

#[test]
fn the_reading_is_a_pure_function_of_the_inputs() {
    let c = Coefficients::new(&BallisticsConfig::DEFAULT, 44_100.0, 256);
    let mut noise = Noise(99);
    let mut a = Ballistics::<2>::new();
    let mut b = Ballistics::<2>::new();
    for _ in 0..2_000 {
        let x: Vec<f32> = (0..256).map(|_| noise.next()).collect();
        let (p, ms) = peak_and_mean_square(&x);
        let ra = a.process([p, p * 0.5], [ms, ms * 0.25], &c);
        let rb = b.process([p, p * 0.5], [ms, ms * 0.25], &c);
        assert_eq!(ra, rb);
    }
}
