//! Compresses one second of loud stereo audio in place.

use cantrips::compressor::{Compressor, CompressorConfig, CompressorError};

fn main() -> Result<(), CompressorError> {
    let config = CompressorConfig {
        threshold_db: -20.0,
        ratio: 4.0,
        ..CompressorConfig::default()
    };
    let mut compressor = Compressor::new(48_000, 2, config)?;

    // A 240 Hz square wave.
    let mut left: Vec<f32> = (0..48_000)
        .map(|n| if (n / 100) % 2 == 0 { 0.9 } else { -0.9 })
        .collect();
    let mut right = left.clone();

    for (l, r) in left.chunks_mut(128).zip(right.chunks_mut(128)) {
        compressor.process(&mut [l, r])?;
    }

    println!("last sample: {:.3}", left[left.len() - 1]);
    println!("gain reduction: {:.1} dB", compressor.gain_reduction_db());
    Ok(())
}
