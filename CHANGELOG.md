# Changelog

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
  floor; it is now kept as given.
- The test that pinned the old floors as clamp values now pins the new ones.

### Documented

- Under the linear-excess curve, at attack or release times near or below
  the period of the signal, the detector level, and with it the gain,
  ripples about the mean magnitude while that time is in use.

Output at every setting inside the 0.3.0 ranges is bit-identical to 0.3.0,
in both curves, keyed and unkeyed.
