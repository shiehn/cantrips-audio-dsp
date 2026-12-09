//! The system's maths library, through the standard library where it has the function.

pub fn expf(x: f32) -> f32 {
    x.exp()
}

pub fn lnf(x: f32) -> f32 {
    x.ln()
}

pub fn sinf(x: f32) -> f32 {
    x.sin()
}

pub fn cosf(x: f32) -> f32 {
    x.cos()
}

pub fn powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}

pub fn exp2f(x: f32) -> f32 {
    x.exp2()
}

pub fn exp(x: f64) -> f64 {
    x.exp()
}

pub fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod ten {
    // The system's own power of ten: its last bit can differ from a general power's.
    unsafe extern "C" {
        safe fn __exp10f(x: f32) -> f32;
        safe fn __exp10(x: f64) -> f64;
    }

    pub fn exp10f(x: f32) -> f32 {
        __exp10f(x)
    }

    pub fn exp10(x: f64) -> f64 {
        __exp10(x)
    }
}

#[cfg(not(target_os = "macos"))]
mod ten {
    pub fn exp10f(x: f32) -> f32 {
        10f32.powf(x)
    }

    pub fn exp10(x: f64) -> f64 {
        10f64.powf(x)
    }
}

pub use ten::{exp10, exp10f};
