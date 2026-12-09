//! Small audio processors over plain `f32` buffers. They need no audio device, thread, clock or file.
//!
//! So far there is one: [`limiter::Limiter`], a peak limiter with a guaranteed ceiling.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod limiter;
pub mod math;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Readme;
