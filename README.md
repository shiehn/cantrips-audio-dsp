![Cantrips](docs/images/audio-dsp.png)

# Cantrips

**Built-in mixer DSP: sampler, fader, pan, meters, compressor.**

Cantrips is the component that provides the small set of processors every mixer needs, and is part of **Signals &
Sorcery**, an ecosystem of Rust audio components for building high-performance audio applications and DAWs.

**Status: Planned: no code yet. This repository holds the design.**

**Documentation:** [signalsandsorcery.com/components/cantrips-audio-dsp](https://signalsandsorcery.com/components/cantrips-audio-dsp/) · [all twelve components](https://signalsandsorcery.com/components/) · [for agents](https://signalsandsorcery.com/#for-agents) · [llms.txt](https://signalsandsorcery.com/llms.txt)

## What it does

A DAW doesn't need a huge DSP library to work. It needs a handful of units that are correct, cheap, click-free and
predictable, and it needs them on every track. Cantrips is that handful:

- **Sampler voice**: plays a region of a sample with start offset, fades, looping and pitch, at sample-accurate
  positions.
- **Clip player**: plays an audio clip with fade-in, fade-out and a short ramp on mute and stop, so nothing clicks.
- **Fader**: gain in decibels with smoothing, so automation and moves never zipper.
- **Pan**: a constant-power pan law for mono and stereo sources, with the law documented.
- **VCA and sum**: gain groups and bus summing.
- **Meter**: peak and RMS with defined ballistics, feeding
  [Aethergate](https://github.com/shiehn/aethergate-audio-platform)'s shared-memory meters.
- **Latency**: a delay line used by delay compensation.
- **Compressor**: a simple, transparent channel compressor with threshold, ratio, attack, release, knee and makeup.

Each unit is a plain Rust type with `prepare`, `process` and parameter methods. Each can also be used as a node in
[Leyline](https://github.com/shiehn/leyline-audio-graph)'s graph.

## How it will be used

```rust
// Illustrative sketch: planned, not final.
use cantrips::{Fader, Pan, PanLaw, Compressor};

let mut fader = Fader::new(48_000.0).smoothing_ms(10.0);
let mut pan = Pan::new(PanLaw::ConstantPower);
let mut comp = Compressor::new(48_000.0);
comp.set_threshold_db(-18.0);
comp.set_ratio(3.0);

// On the audio thread, per block:
fader.set_gain_db(-6.0);          // smoothed over the next few milliseconds
comp.process(&mut left, &mut right);
fader.process(&mut left, &mut right);
pan.process(0.25, &mut left, &mut right);
```

Used standalone, these are just functions on buffers. Used through Leyline, they are built-in nodes the graph
compiler places for you.

## Design principles

- **Realtime safety.** `process` never allocates, locks or blocks. Everything is sized in `prepare`.
- **Deterministic.** Same input, same parameters, same output, bit for bit, live or offline. Floating-point modes come
  from [Runecraft](https://github.com/shiehn/runecraft-audio-core)'s scopes so denormals never cost a spike.
- **Written from specifications.** Each unit has a short written spec (its law, its smoothing, its edge cases), and
  tests check the spec, not a recording of some other implementation.
- **No global state.** Every unit is a value you own.
- **Headless.** No user interface. Parameter ranges and units are data a user interface can read.
- **Platforms.** Pure Rust: macOS, Windows and Linux. A WebAssembly build for Web Audio worklets is a later
  exploration that fits this crate well.

## How it fits

Cantrips is in the "sound and devices" row of Signals & Sorcery. It depends only on
[Runecraft](https://github.com/shiehn/runecraft-audio-core). The sampler and clip player read plain sample buffers,
so they work with audio from [Scriptorium](https://github.com/shiehn/scriptorium-audio-media) or from anywhere else
without depending on it. Above it,
[Leyline](https://github.com/shiehn/leyline-audio-graph) uses these units as its built-in nodes, and
[Grimoire](https://github.com/shiehn/grimoire-daw-engine) assembles mixer channels from them.

What Cantrips deliberately doesn't do:

- **No synths, effects suites or creative DSP.** That is what plugins (through
  [Summoner](https://github.com/shiehn/summoner-plugin-host)) and crates such as fundsp are for.
- **No time-stretch or pitch-shift engine.** Those belong to specialist crates, used through
  [Scriptorium](https://github.com/shiehn/scriptorium-audio-media).
- **No routing.** Where a signal goes is the graph's decision.

## The Signals & Sorcery components

Signals & Sorcery is an ecosystem of twelve Rust audio components ([signalsandsorcery.com](https://signalsandsorcery.com)). Each one is useful on its own, and together they
make a complete engine for audio applications and DAWs. Components meet at small published interfaces (traits, plain
data types, a wire protocol and documented file formats), never at each other's internals, so any one of them can be
replaced by another crate or by your own code.

| Component | Repository | Role | Status |
|---|---|---|---|
| [Runecraft](https://signalsandsorcery.com/components/runecraft-audio-core/) | [runecraft-audio-core](https://github.com/shiehn/runecraft-audio-core) | Shared contracts, realtime safety, process isolation and realtime-safe logging: the floor every other component stands on | Available (0.3, macOS) |
| [Orrery](https://signalsandsorcery.com/components/orrery-musical-time/) | [orrery-musical-time](https://github.com/shiehn/orrery-musical-time) | Tempo and meter, transports, bar, beat and sample maths, timed MIDI | Available (0.3, macOS) |
| [Summoner](https://signalsandsorcery.com/components/summoner-plugin-host/) | [summoner-plugin-host](https://github.com/shiehn/summoner-plugin-host) | Out-of-process VST3 and Audio Unit plugin hosting with crash isolation | Available (0.3, macOS) |
| [Aethergate](https://signalsandsorcery.com/components/aethergate-audio-platform/) | [aethergate-audio-platform](https://github.com/shiehn/aethergate-audio-platform) | Audio devices (cpal, CoreAudio, a fake device for tests) and shared-memory meters | Planned |
| [Leyline](https://signalsandsorcery.com/components/leyline-audio-graph/) | [leyline-audio-graph](https://github.com/shiehn/leyline-audio-graph) | A realtime audio graph with delay compensation, and a compiler from an edit model to a graph | Planned |
| [Cantrips](https://signalsandsorcery.com/components/cantrips-audio-dsp/) | [cantrips-audio-dsp](https://github.com/shiehn/cantrips-audio-dsp) | Built-in mixer DSP: sampler, fader, pan, meters, compressor | Planned |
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
