# Changelog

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
