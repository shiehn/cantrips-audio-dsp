//! Small audio processors over plain `f32` buffers. They need no audio device, thread, clock or file.
//!
//! - [`gain::Gain`], [`gain::Pan`] and [`gain::Balance`]: volume and position controls that glide.
//! - [`limiter::Limiter`]: a peak limiter with a guaranteed ceiling.
//! - [`meter`]: level, true-peak and loudness meters.
//! - [`compressor::Compressor`]: a compressor with a soft knee and a side-chain.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod biquad;
pub mod compressor;
pub mod delay;
pub mod gain;
pub mod limiter;
pub mod math;
pub mod meter;
pub mod sampler;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Readme;
