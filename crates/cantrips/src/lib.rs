//! Small audio processors over plain `f32` buffers. They need no audio device, thread, clock or file.
//!
//! - [`limiter::Limiter`]: a peak limiter with a guaranteed ceiling.
//! - [`compressor::Compressor`]: a compressor with a soft knee and a side-chain.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod compressor;
pub mod limiter;
pub mod math;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Readme;
