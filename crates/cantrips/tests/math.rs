//! The seam gives each function, close to the pinned portable one on every platform and equal to it where that is
//! the source.

use cantrips::math;

const PORTABLE: bool = cfg!(any(
    feature = "portable-math",
    not(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "windows"
    ))
));

fn steps(a: f32, b: f32) -> u32 {
    if a == b {
        0
    } else {
        a.to_bits().abs_diff(b.to_bits())
    }
}

/// The furthest apart the two are, in representable values, over `count` even steps from `from` to `to`.
fn furthest(from: f32, to: f32, ours: fn(f32) -> f32, portable: fn(f32) -> f32) -> u32 {
    let count = 200_000;
    (0..=count)
        .map(|i| from + (to - from) * (i as f32 / count as f32))
        .map(|x| steps(ours(x), portable(x)))
        .max()
        .unwrap()
}

#[test]
fn exact_points() {
    assert_eq!(
        (
            math::expf(0.0),
            math::lnf(1.0),
            math::sinf(0.0),
            math::cosf(0.0)
        ),
        (1.0, 0.0, 0.0, 1.0)
    );
    assert_eq!((math::powf(3.0, 2.0), math::exp2f(5.0)), (9.0, 32.0));
    assert_eq!((math::exp10f(2.0), math::exp10(3.0)), (100.0, 1000.0));
}

#[test]
fn single_precision_is_close_to_the_portable_one() {
    type Row = (&'static str, f32, f32, fn(f32) -> f32, fn(f32) -> f32);
    let rows: [Row; 7] = [
        ("expf", -6.0, 1.0, math::expf, libm::expf),
        ("lnf", 0.001, 4.0, math::lnf, libm::logf),
        ("sinf", 0.0, 1.6, math::sinf, libm::sinf),
        ("cosf", 0.0, 1.5, math::cosf, libm::cosf),
        ("exp2f", -6.0, 6.0, math::exp2f, libm::exp2f),
        ("exp10f", -6.0, 2.0, math::exp10f, |x| libm::powf(10.0, x)),
        (
            "powf 5/6",
            0.0,
            1.0,
            |x| math::powf(x, 5.0 / 6.0),
            |x| libm::powf(x, 5.0 / 6.0),
        ),
    ];
    for (name, from, to, ours, portable) in rows {
        let apart = furthest(from, to, ours, portable);
        println!("{name}: {apart} apart at most");
        assert!(
            (0..=u8::from(!PORTABLE).into()).contains(&apart),
            "{name}: {apart}"
        );
    }
}

#[test]
fn double_precision_is_close_to_the_portable_one() {
    let apart = (0..=200_000)
        .map(|i| -6.0 + 8.0 * f64::from(i) / 200_000.0)
        .map(|x| {
            math::exp10(x)
                .to_bits()
                .abs_diff(libm::pow(10.0, x).to_bits())
        })
        .max()
        .unwrap();
    println!("exp10: {apart} apart at most");
    assert!((0..=u8::from(!PORTABLE).into()).contains(&apart), "{apart}");
}
