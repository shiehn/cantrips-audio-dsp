//! Prints the limiter's distortion on loud, steady, low tones for several hold times. Build with `--release`.

use cantrips::limiter::{Limiter, LimiterConfig, LimiterError};
use std::f64::consts::TAU;

const RATE: usize = 48_000;

/// Everything but the tone itself, as a percentage of the tone.
fn distortion(audio: &[f32], hz: usize) -> f64 {
    let (mut sin, mut cos, mut power) = (0.0, 0.0, 0.0);
    for (n, &x) in audio.iter().enumerate() {
        let (x, phase) = (f64::from(x), TAU * (hz * n) as f64 / RATE as f64);
        sin += x * phase.sin();
        cos += x * phase.cos();
        power += x * x;
    }
    let tone = 2.0 * (sin * sin + cos * cos) / audio.len() as f64;
    100.0 * ((power - tone).max(0.0) / tone).sqrt()
}

fn main() -> Result<(), LimiterError> {
    println!("Distortion in %, tones 6 dB over a -3 dBFS ceiling, 50 ms release");
    println!("   Hz   no hold     10 ms     15 ms     25 ms");
    for hz in [40, 50, 60, 80, 100] {
        print!("{hz:5}");
        for hold_ms in [0.0, 10.0, 15.0, 25.0] {
            let config = LimiterConfig {
                hold_ms,
                ..LimiterConfig::SAFETY
            };
            let mut limiter = Limiter::new(RATE as u32, 1, config)?;
            let level = 2.0 * f64::from(limiter.ceiling());
            let mut audio: Vec<f32> = (0..3 * RATE)
                .map(|n| (level * (TAU * (hz * n) as f64 / RATE as f64).sin()) as f32)
                .collect();
            limiter.process(&mut [&mut audio[..]])?;
            // The last second, once the gain has settled.
            print!("{:10.3}", distortion(&audio[2 * RATE..], hz));
        }
        println!();
    }
    Ok(())
}
