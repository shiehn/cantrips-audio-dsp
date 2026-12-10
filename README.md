![Cantrips](docs/images/audio-dsp.png)

# Cantrips

**Small audio processors that work on plain buffers: gain, pan, meters, a compressor, a limiter and a sampler.**

Cantrips is part of **Signals & Sorcery**, an ecosystem of Rust audio components for building high-performance audio
applications and DAWs.

**Status: early. Gain, pan, balance, meters, the compressor, the limiter and the sampler work.** It is not on crates.io, and the interface may change.

**Documentation:** [signalsandsorcery.com/components/cantrips-audio-dsp](https://signalsandsorcery.com/components/cantrips-audio-dsp/) · [all twelve components](https://signalsandsorcery.com/components/) · [for agents](https://signalsandsorcery.com/#for-agents) · [llms.txt](https://signalsandsorcery.com/llms.txt)

## Start

You need [Rust](https://rustup.rs) 1.99.1 or later. On a new Linux machine, also install a C linker (`sudo apt install
build-essential` on Ubuntu). Then, in your project's folder (`cargo new my-app` makes one):

```sh
cargo add cantrips --git https://github.com/shiehn/cantrips-audio-dsp
```

Each example below is a whole `src/main.rs`.

## Limit a buffer

```rust
use cantrips::limiter::{Limiter, LimiterConfig};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut left = vec![2.0_f32; 480];
    let mut right = vec![-0.5_f32; 480];

    let mut limiter = Limiter::new(48_000, 2, LimiterConfig::SAFETY)?;
    limiter.process(&mut [&mut left[..], &mut right[..]])?;

    let peak = left.iter().fold(0.0_f32, |p, x| p.max(x.abs()));
    println!("peak {peak:.3}, ceiling {:.3}", limiter.ceiling());
    Ok(())
}
```

From a clone, `cargo run -p cantrips --example limit_buffer` limits a tone that suddenly gets very loud.

## What the limiter does

- **A real ceiling.** No output sample is ever above it, from the first sample, whatever the input. While you move the
  ceiling, it slides to the new value over 20 ms.
- **Quiet audio is untouched.** Below the ceiling, finite samples pass bit for bit, unless the limiter is recovering from a
  peak.
- **No added delay,** unless you ask for up to 10 ms of look-ahead, which turns the gain down gradually before a peak.
- **1 to 8 channels** share one gain, so the stereo image stays put.
- **Safe on the audio thread.** `process` does not allocate, lock or make system calls. NaN and infinity become silence.
- **Any block size** gives the same output.

`LimiterConfig::SAFETY` has a -3 dBFS ceiling, a 15 ms hold and a 50 ms release. A limiter that reacts at once can distort
on sudden peaks. The ceiling is for samples, so a converter can still produce slightly higher peaks between them.

## Compress a buffer

```rust
use cantrips::compressor::{Compressor, CompressorConfig};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut left = vec![0.8_f32; 4800];
    let mut right = vec![0.8_f32; 4800];

    let mut config = CompressorConfig::new();
    config.threshold_db = -20.0;
    config.ratio = 4.0;
    let mut compressor = Compressor::new(48_000, 2, config)?;
    compressor.process(&mut [&mut left[..], &mut right[..]])?;

    println!("turned down by {:.1} dB", compressor.gain_reduction_db());
    Ok(())
}
```

- **Settings:** threshold, ratio, knee, attack, release, hold, output gain and mix. Changing one while playing makes no click.
- **Side-chain:** another signal can control the gain.
- **Accurate:** on a steady tone, the level above the knee is within 0.1 dB of what the threshold and ratio say. Level means the
  highest sample. The default 10 ms hold covers tones from 50 Hz up.
- **Transparent:** at 1:1 with no output gain, finite samples pass bit for bit.
- **No added delay,** 1 to 8 channels with one shared gain, any block size, and safe on the audio thread like the limiter.

It has no ceiling, so peaks can get through while it reacts. Put the limiter after it if that matters.

## Gain, pan and balance

```rust
use cantrips::gain::{Gain, GainConfig, Pan, PanConfig};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mono = [0.5_f32; 480];
    let (mut left, mut right) = ([0.0_f32; 480], [0.0_f32; 480]);

    let mut pan = Pan::new(48_000, PanConfig::default())?;
    pan.process(&mono, &mut left, &mut right)?;

    let mut gain = Gain::new(48_000, 2, GainConfig::default())?;
    gain.set_level_db(-6.0);
    gain.process(&mut [&mut left[..], &mut right[..]])?;

    println!("left {:.3}, right {:.3}", left[0], right[0]);
    Ok(())
}
```

- **No clicks.** A change glides to its new value in 10 ms, or any time up to a second, and ends exactly on it. At 0 ms it
  switches at once, which can click.
- **`Gain`** takes a level in dB. At 0 dB, finite samples pass bit for bit. At -100 dB or below, it is silent.
- **`Pan`** places a mono sound between two speakers at constant power: -3 dB on each side in the centre.
- **`Balance`** turns down one side of a stereo sound. With the `Linear` law, it also turns the other side up, to at most twice
  its level.

## Meters

```rust
use cantrips::meter::{LoudnessMeter, TruePeakMeter};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let sound = [0.1_f32; 48_000];
    let block = [&sound[..], &sound[..]];

    let mut loudness = LoudnessMeter::new(48_000, 2)?;
    let mut peak = TruePeakMeter::new(48_000, 2)?;
    loudness.process(&block)?;
    peak.process(&block)?;

    println!("{:.1} LUFS, {:.1} dBTP", loudness.integrated_lufs(), peak.max_peak_db(0));
    Ok(())
}
```

- **`LevelMeter`:** sample peak and RMS for each channel.
- **`TruePeakMeter`:** the peak between samples, from ITU-R BS.1770.
- **`LoudnessMeter`:** momentary, short-term and integrated loudness, and loudness range, from ITU-R BS.1770 and EBU Tech 3341
  and 3342. It uses the same small amount of memory for any length.
- **`Ballistics`:** a display meter's motion over each block's peak and mean square: a peak that falls at a set rate, a
  peak hold, a smoothed RMS and a clip count.
- **`peak`, `peak_and_mean_square` and `WholeLevel`:** the raw linear numbers of a block or a whole signal, with no sample replaced.

The tests include most of the EBU's synthetic test signals. EBU's own recordings have not been run, so this makes no claim of
"EBU Mode" compliance. On eight generated sounds at 44.1 and 48 kHz, loudness, range and true peak were within 0.1 of ffmpeg's
figures.

## Play samples

A pool of sampler voices plays recorded sounds at any pitch, with an envelope, loops, velocity, pan, choke groups and voice
stealing. It reads planar `f32` slices you own, or anything that implements `cantrips::sampler::Source`, such as a shared
sample store's handle wrapped in a type of your own.

```rust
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
```

- **Two kinds of interpolation:** `Linear`, which is cheap, and `Sinc`, a Kaiser-windowed sinc, the default. With `Sinc`,
  aliasing and imaging stay below −80 dB for tones below 0.40 of the sound's rate, up to one octave up.
- **Exact when it can be:** at the sound's own rate and pitch, at full level, a voice copies the samples bit for bit.
- **No clicks:** notes start, stop, loop, glide and are stolen with short fades.
- **On the audio thread** nothing allocates, locks or frees. A finished sound is kept until you call `collect_finished`
  elsewhere.

## Try it in a browser

[`crates/cantrips/examples/web`](crates/cantrips/examples/web) is a page that runs the compressor and the limiter in an
AudioWorklet, with sliders and meters. You build it and open it on your own computer.

## Measured

**Limiter distortion** on steady tones 6 dB over the ceiling, at 48 kHz with a 50 ms release and no look-ahead. Reproduce it with
`cargo run --release -p cantrips --example distortion`.

| Tone | No hold | 10 ms hold | 15 ms hold |
|---|---|---|---|
| 40 Hz | 6.5 % | 0.9 % | 0.0 % |
| 60 Hz | 4.7 % | 0.0 % | 0.0 % |
| 100 Hz | 3.0 % | 0.0 % | 0.0 % |

**Limiter speed** for stereo while limiting, in blocks of 128 frames, with no look-ahead:

| Where | Cost |
|---|---|
| Apple M4, macOS 26 | 3.1 to 4.8 ns per frame |
| Intel i7-7700, Linux | 5.0 to 5.3 ns per frame |
| WebAssembly in Node 22, on the same Intel machine | 0.07 % of one core at 48 kHz |

The first two rows come from
`cargo test --release -p cantrips --test limiter_speed -- --ignored --nocapture --test-threads=1`.

**Gain, pan and balance speed** on the same Intel machine: each takes 0.7 to 0.9 ns per stereo frame while still, and 1.7 to
2.5 while moving.

**Meter speed** on the same Intel machine, per stereo frame: 1.1 ns for level, 11 for true peak and 8 for loudness.

**Sampler speed** on the same Intel machine, per voice and frame in stereo, with the pitch moving: `Sinc` 19 to 20 ns up to the
sound's own pitch and 49 ns one octave up; `Linear` 5.8 to 7.3 ns; the exact copy 2 ns. So 64 `Sinc` voices take at most 15 %
of one core at 48 kHz. From `cargo test --release -p cantrips --test sampler_speed -- --ignored --nocapture`.

**Compressor speed** on the same Intel machine: 7.9 ns per stereo frame on noise while compressing, from
`cargo test --release -p cantrips --test compressor speed -- --ignored --nocapture`.

## Platforms

| Platform | State |
|---|---|
| macOS (Apple silicon), Linux and Windows (x86-64) | Tests pass |
| Web (wasm32) | Tests pass in headless Chrome |
| Android, iOS | Builds. Not run yet |

With [Node](https://nodejs.org) and Chrome, `node tools/web-test.mjs --lib --tests --features portable-math` runs the web
tests.

By default, macOS, Linux and Windows use the system's maths library. The `portable-math` feature uses the `libm` crate
instead, so every platform can give the same bits. Other platforms always use it.

## Not planned

Cantrips won't do synths, time-stretching or routing.

## The Signals & Sorcery components

Signals & Sorcery is an ecosystem of twelve Rust audio components ([signalsandsorcery.com](https://signalsandsorcery.com)). Each one is useful on its own, and together they
make a complete engine for audio applications and DAWs. Components meet at small published interfaces (traits, plain
data types, a wire protocol and documented file formats), never at each other's internals, so any one of them can be
replaced by another crate or by your own code.

| Component | Repository | Role | Status |
|---|---|---|---|
| [Runecraft](https://signalsandsorcery.com/components/runecraft-audio-core/) | [runecraft-audio-core](https://github.com/shiehn/runecraft-audio-core) | Shared contracts, realtime safety, process isolation and realtime-safe logging: the floor every other component stands on | Available (0.4, macOS) |
| [Orrery](https://signalsandsorcery.com/components/orrery-musical-time/) | [orrery-musical-time](https://github.com/shiehn/orrery-musical-time) | Tempo and meter, transports, bar, beat and sample maths, timed MIDI | Available (0.4, macOS) |
| [Summoner](https://signalsandsorcery.com/components/summoner-plugin-host/) | [summoner-plugin-host](https://github.com/shiehn/summoner-plugin-host) | Out-of-process VST3 and Audio Unit plugin hosting with crash isolation | Available (0.4, macOS) |
| [Aethergate](https://signalsandsorcery.com/components/aethergate-audio-platform/) | [aethergate-audio-platform](https://github.com/shiehn/aethergate-audio-platform) | Audio devices (cpal, CoreAudio, a fake device for tests) and shared-memory meters | Planned |
| [Leyline](https://signalsandsorcery.com/components/leyline-audio-graph/) | [leyline-audio-graph](https://github.com/shiehn/leyline-audio-graph) | A realtime audio graph with delay compensation, and a compiler from an edit model to a graph | Planned |
| [Cantrips](https://signalsandsorcery.com/components/cantrips-audio-dsp/) | [cantrips-audio-dsp](https://github.com/shiehn/cantrips-audio-dsp) | Small audio processors over plain buffers, such as gain, pan, meters, a compressor, a limiter and a sampler | Early: those six work |
| [Scriptorium](https://signalsandsorcery.com/components/scriptorium-audio-media/) | [scriptorium-audio-media](https://github.com/shiehn/scriptorium-audio-media) | Decode and encode, a sample store, streaming voices, crash-safe recording | Planned |
| [Tapestry](https://signalsandsorcery.com/components/tapestry-session-model/) | [tapestry-session-model](https://github.com/shiehn/tapestry-session-model) | Tracks, clips, lanes and scenes; edits with undo; a crash-safe project store | Planned |
| [Procession](https://signalsandsorcery.com/components/procession-timeline-engine/) | [procession-timeline-engine](https://github.com/shiehn/procession-timeline-engine) | What plays in each block: regions, notes, automation, launches | Planned |
| [Grimoire](https://signalsandsorcery.com/components/grimoire-daw-engine/) | [grimoire-daw-engine](https://github.com/shiehn/grimoire-daw-engine) | The assembled engine and its headless JSON-RPC protocol | Planned |
| [Familiar](https://signalsandsorcery.com/components/familiar-plugin-sdk/) | [familiar-plugin-sdk](https://github.com/shiehn/familiar-plugin-sdk) | An SDK for plugins and panels that extend a Signals & Sorcery engine | Planned |
| [Glyphwork](https://signalsandsorcery.com/components/glyphwork-audio-ui/) | [glyphwork-audio-ui](https://github.com/shiehn/glyphwork-audio-ui) | Audio UI widgets: meters, knobs, faders, waveforms | Planned |

Dependencies point down, never up. A component may depend on components in the rows below it, never on one above
it, and most need far less than everything below them.

```text
Extend and display   Familiar, Glyphwork
The engine           Grimoire
Musical structure    Tapestry, Procession
Signal flow          Leyline
Sound and devices    Cantrips, Scriptorium, Aethergate, Summoner
The floor            Runecraft, Orrery
```

## Licence

MIT. See [LICENSE](LICENSE).
