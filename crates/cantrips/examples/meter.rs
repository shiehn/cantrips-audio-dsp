//! Checks the loudness and true peak of a sound before publishing it.
use cantrips::meter::{LoudnessMeter, MeterError, TruePeakMeter};

fn main() -> Result<(), MeterError> {
    // Five seconds of a 440 Hz tone; use your decoded file here.
    let left: Vec<f32> = (0..48_000 * 5)
        .map(|n| 0.5 * (n as f32 * 440.0 / 48_000.0 * std::f32::consts::TAU).sin())
        .collect();
    let right = left.clone();

    let mut loudness = LoudnessMeter::new(48_000, 2)?;
    let mut true_peak = TruePeakMeter::new(48_000, 2)?;
    loudness.process(&[&left[..], &right[..]])?;
    true_peak.process(&[&left[..], &right[..]])?;

    // Let the meter see past the last sample.
    let end = [0.0; TruePeakMeter::LATENCY_FRAMES];
    true_peak.process(&[&end, &end])?;

    let peak = true_peak.max_peak_db(0).max(true_peak.max_peak_db(1));
    println!("Integrated: {:.1} LUFS", loudness.integrated_lufs());
    println!("Range:      {:.1} LU", loudness.range_lu());
    println!("True peak:  {peak:.1} dBTP");
    Ok(())
}
