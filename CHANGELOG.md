# Changelog

## 0.5.0

### Added

- `Pool::fade_out`, which fades one note out by its id over the steal fade,
  from a frame offset into the next block. It also stops a one-shot, which
  ignores `note_off`. It returns `false` and does nothing if the id is not
  pending or sounding.
- `Voice::try_drain_finished` and `Pool::try_drain_finished`, which offer
  finished sources one at a time, in the order of `drain_finished`, to a
  function that can refuse one. A refused source goes back to its place,
  draining stops, and the number moved so far is returned. Nothing is
  allocated or dropped, so the audio thread can move sources into a bounded
  queue that hands a value back when it is full.

Output of the existing calls is bit-identical to 0.4.0.

## 0.4.0

### Added

- A detector option for the compressor, chosen with
  `CompressorConfig::detector`, `Compressor::set_detector` and
  `Compressor::detector`, and the new `DetectorMode` enum
  (`#[non_exhaustive]`):
  - `DetectorMode::Standard`, each curve's own detector as in earlier
    releases, and the default;
  - `DetectorMode::ThresholdGated`, a one-pole pre-stage `p` followed by a
    one-pole follower `e`. The follower uses the attack coefficient while
    `p` is above the threshold and the release coefficient otherwise,
    whether `e` is rising or falling. Its attack and release settings are
    the times to 99 % of a step: the coefficient is
    `1 - 10^(-2 / frames)`. `e` drives either curve unchanged. Hold has no
    effect in this mode.
- The pre-stage coefficient: `CompressorConfig::pre_coefficient`,
  `Compressor::set_pre_coefficient` and `Compressor::pre_coefficient`, a
  per-frame coefficient (not scaled by the sample rate), 1e-6 to 1, default
  0.1. 1 removes the pre-stage. Out-of-range values clamp; NaN keeps the
  current value (the default in a config). Read only by the threshold-gated
  detector.

### Changed

- Switching the detector while playing moves the gain reduction from its
  current value to the new one at the attack rate as it grows and the
  release rate as it shrinks, as a change of curve does.

Output with the standard detector is bit-identical to 0.3.1 at every
setting, in both curves, keyed and unkeyed.

## 0.3.1

### Changed

- Lower floors for the compressor's attack and release, in both curves,
  keyed and unkeyed:
  - attack is now 0.05 to 200 ms (was 0.1 to 200 ms);
  - release is now 0.5 to 2,000 ms (was 10 to 2,000 ms).
- This applies to `CompressorConfig::attack_ms`,
  `CompressorConfig::release_ms`, `Compressor::set_attack_ms` and
  `Compressor::set_release_ms`.
- Values below the new floors clamp to them. NaN keeps the current value
  (the default in a config).
- A value between a new floor and the old one used to clamp up to the old
  floor. It is now kept as given.
- The test that pinned the old floors as clamp values now pins the new ones.
- Under the linear-excess curve, with a release setting under 10 ms, a rise
  is recognised and followed at the attack time whatever the release. While
  a rise may be starting, the detector moves at the slower of the attack and
  10 ms instead of at the short release. Falls still move at the release
  time from their start.
- Under the linear-excess curve, attack settings below 0.1 ms act as 0.1 ms.
  The setting still reads back as given, and the decibel curve uses it as
  given.

### Documented

- Under the linear-excess curve, at attack or release times near or below
  the period of the signal, the detector level, and with it the gain,
  ripples about the mean magnitude while that time is in use.
- Under the linear-excess curve with a release under 10 ms, the steady
  level of tones below a few hundred hertz may settle slightly off the mean
  magnitude.

Output at every setting inside the 0.3.0 ranges is bit-identical to 0.3.0,
in both curves, keyed and unkeyed.

## 0.3.0

### Added

- A second compressor curve, chosen with `CompressorConfig::curve`,
  `Compressor::set_curve` and `Compressor::curve`, and the new `CurveMode`
  enum (`#[non_exhaustive]`):
  - `CurveMode::Decibel`, the curve of earlier releases and the default;
  - `CurveMode::LinearExcess`, which keeps a fraction `k` of the excess over
    the threshold in linear terms: with detector level `d` and threshold `T`
    as amplitudes, the gain is 1 up to `T` and `(T + k * (d - T)) / d`
    above it. Its detector is a rectified average, which settles at a steady
    signal's mean magnitude (`2 / pi` of a sine's peak), rising with the
    attack and falling with the release. Ratio and knee are not used.
- The kept fraction `k`: `CompressorConfig::kept_fraction`,
  `Compressor::set_kept_fraction` and `Compressor::kept_fraction`, 0 to 1,
  default 0.5, read only by the linear-excess curve. Out-of-range values
  clamp; NaN keeps the current value (the default in a config).

### Changed

- Switching the curve while playing, or changing the kept fraction under the
  linear-excess curve, moves the gain reduction from its current value to the
  new one at the attack rate as it grows and the release rate as it shrinks.

Output with the default curve is bit-identical to 0.2.0, keyed and unkeyed.

## 0.2.0

### Added

- Compressor key gain: `CompressorConfig::key_gain_db`,
  `Compressor::set_key_gain_db` and `Compressor::key_gain_db`. It scales the
  side-chain level before detection, -24 to +24 dB, default 0, and ramps over
  20 ms like the other level settings. It has no effect on `process`.
- `CompressorConfig::new`, a `const` constructor returning the defaults.

### Changed

- **Breaking:** `CompressorConfig` is now `#[non_exhaustive]`. Outside the
  crate, build it with `CompressorConfig::new()` (or `Default::default()`)
  and assign the fields; struct literals and `..` updates no longer compile.
  Later settings can then be added without breaking again.

### Documented

- How `process_with_sidechain` reduces a multi-channel key to one detector
  level: each frame, the largest sample magnitude across all key channels,
  with NaN, infinite and magnitudes below 1e-30 counted as 0, then
  multiplied by the key gain. This is the behaviour of 0.1.0.

Output with key gain 0 is bit-identical to 0.1.0, keyed and unkeyed.

## 0.1.0

- First release.
