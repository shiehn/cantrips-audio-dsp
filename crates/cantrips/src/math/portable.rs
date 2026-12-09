//! The pinned `libm` crate: the same bits on every platform.

pub use libm::{cosf, exp, exp2f, expf, logf as lnf, pow, powf, sinf};

// Through the general power: `libm`'s own power of ten is up to 4 representable values off the desktop systems'.
pub fn exp10f(x: f32) -> f32 {
    libm::powf(10.0, x)
}

pub fn exp10(x: f64) -> f64 {
    libm::pow(10.0, x)
}
