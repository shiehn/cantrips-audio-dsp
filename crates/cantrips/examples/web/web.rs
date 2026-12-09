//! A compressor and then a limiter, behind plain exported functions for an AudioWorklet.

use cantrips::compressor::{Compressor, CompressorConfig};
use cantrips::limiter::{Limiter, LimiterConfig};
use std::cell::RefCell;

/// More than one AudioWorklet block, which is 128 frames.
const MAX_FRAMES: usize = 1024;

struct Chain {
    compressor: Compressor,
    limiter: Limiter,
    audio: [Vec<f32>; 2],
}

thread_local!(static CHAIN: RefCell<Option<Chain>> = const { RefCell::new(None) });

fn with<T>(f: impl FnOnce(&mut Chain) -> T) -> Option<T> {
    CHAIN.with_borrow_mut(|chain| chain.as_mut().map(f))
}

/// Creates the chain. Returns false if the sample rate is not supported.
#[unsafe(no_mangle)]
pub extern "C" fn start(sample_rate: u32) -> bool {
    let compressor = Compressor::new(sample_rate, 2, CompressorConfig::default());
    let limiter = Limiter::new(sample_rate, 2, LimiterConfig::SAFETY);
    let (Ok(compressor), Ok(limiter)) = (compressor, limiter) else {
        return false;
    };
    let audio = [vec![0.0; MAX_FRAMES], vec![0.0; MAX_FRAMES]];
    CHAIN.set(Some(Chain {
        compressor,
        limiter,
        audio,
    }));
    true
}

/// Where to write a channel's input and read its output. Null before `start`.
#[unsafe(no_mangle)]
pub extern "C" fn buffer(channel: usize) -> *mut f32 {
    with(|c| c.audio.get_mut(channel).map(|a| a.as_mut_ptr()))
        .flatten()
        .unwrap_or(std::ptr::null_mut())
}

/// Processes the first `frames` frames in place.
#[unsafe(no_mangle)]
pub extern "C" fn process(frames: usize, compress: bool, limit: bool) {
    with(|c| {
        let n = frames.min(MAX_FRAMES);
        let [left, right] = &mut c.audio;
        let channels = &mut [&mut left[..n], &mut right[..n]];
        // Both calls fail only for a wrong buffer shape, and this one is right.
        if compress {
            let _ = c.compressor.process(channels);
        }
        if limit {
            let _ = c.limiter.process(channels);
        }
    });
}

/// How far the compressor is turning the sound down, in dB.
#[unsafe(no_mangle)]
pub extern "C" fn compression() -> f32 {
    with(|c| c.compressor.gain_reduction_db()).unwrap_or(0.0)
}

/// How far the limiter is turning the sound down, in dB.
#[unsafe(no_mangle)]
pub extern "C" fn limiting() -> f32 {
    with(|c| c.limiter.gain_reduction_db()).unwrap_or(0.0)
}

/// Sets the compressor's threshold in dBFS, its ratio, and the limiter's ceiling in dBFS.
#[unsafe(no_mangle)]
pub extern "C" fn set(threshold: f32, ratio: f32, ceiling: f32) {
    with(|c| {
        c.compressor.set_threshold_db(threshold);
        c.compressor.set_ratio(ratio);
        c.limiter.set_ceiling_db(ceiling);
    });
}
