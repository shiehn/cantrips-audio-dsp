//! Plays a three-note chord from one recorded tone into plain buffers.
//! Run with `cargo run --example sampler`.

use cantrips::sampler::{Envelope, Note, NoteId, Pool, SamplerConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rate = 48_000u32;
    // One second of A4 (440 Hz): the "recording".
    let tone: Vec<f32> = (0..rate)
        .map(|i| (i as f32 * 0.057_6).sin() * 0.3)
        .collect();
    let mut pool = Pool::new(rate, 8, SamplerConfig::DEFAULT); // rate, voices, settings
    let envelope = Envelope {
        attack_ms: 2.0,
        release_ms: 200.0,
        ..Envelope::GATE
    };
    let note = Note {
        root_key: 69.0,
        envelope,
        ..Note::DEFAULT
    };
    for (k, key) in [60.0, 64.0, 67.0].into_iter().enumerate() {
        let chord = Note { key, ..note };
        // A refused note hands its borrowed source back. Keep only the error.
        let _ = pool
            .note_on(NoteId(k as u64), &tone[..], &chord, 100 * k)
            .map_err(|r| r.error)?;
    }
    let (mut left, mut right) = (vec![0.0f32; 128], vec![0.0f32; 128]);
    let mut peak = 0.0f32;
    for block in 0..300 {
        if block == 150 {
            pool.all_notes_off(); // all three release, with 200 ms tails
        }
        pool.process(&mut [&mut left[..], &mut right[..]])?; // in place
        peak = left.iter().chain(&right).fold(peak, |p, x| p.max(x.abs()));
    }
    println!(
        "peak {peak:.3}, voices still sounding: {}",
        pool.active_voices()
    );
    Ok(())
}
