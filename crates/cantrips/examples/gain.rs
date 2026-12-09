use cantrips::gain::{Gain, GainConfig, GainError, Pan, PanConfig};

fn main() -> Result<(), GainError> {
    let mut pan = Pan::new(48_000, PanConfig::DEFAULT)?;
    let mut fader = Gain::new(48_000, 2, GainConfig::DEFAULT)?;

    let mono = [0.5_f32; 128];
    let (mut left, mut right) = ([0.0_f32; 128], [0.0_f32; 128]);

    for block in 0..8 {
        if block == 2 {
            pan.set_position(0.5); // halfway to the right
            fader.set_level_db(-12.0); // both glide there in 10 ms
        }
        pan.process(&mono, &mut left, &mut right)?;
        fader.process(&mut [&mut left[..], &mut right[..]])?;
        println!(
            "block {block}: left {:.3}, right {:.3}",
            left[127], right[127]
        );
    }
    Ok(())
}
