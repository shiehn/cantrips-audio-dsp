use cantrips::limiter::{Limiter, LimiterConfig, LimiterError};

fn main() -> Result<(), LimiterError> {
    // One second of a 440 Hz tone that jumps from quiet to far too loud.
    let mut left: Vec<f32> = (0..48_000)
        .map(|n| {
            let level = if n < 24_000 { 0.25 } else { 8.0 };
            level * (n as f32 * 440.0 / 48_000.0 * std::f32::consts::TAU).sin()
        })
        .collect();
    let mut right = left.clone();

    let mut limiter = Limiter::new(48_000, 2, LimiterConfig::SAFETY)?;
    limiter.process(&mut [&mut left[..], &mut right[..]])?;

    let peak = left.iter().fold(0.0_f32, |p, s| p.max(s.abs()));
    println!("peak {peak:.3}, ceiling {:.3}", limiter.ceiling());
    println!("gain reduction {:.1} dB", limiter.gain_reduction_db());
    Ok(())
}
