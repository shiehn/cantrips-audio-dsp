# Changelog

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
