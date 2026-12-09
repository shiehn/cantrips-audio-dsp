//! Processing, settings and readings must not allocate.

use cantrips::meter::{
    Ballistics, BallisticsConfig, Coefficients, LevelConfig, LevelMeter, LoudnessMeter,
    TruePeakMeter, WholeLevel, peak, peak_and_mean_square,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the caller keeps the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the caller keeps the contract of `dealloc`.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn audio_thread_calls_do_not_allocate() {
    let sound = vec![0.25_f32; 48_000 * 4];
    let block = [&sound[..], &sound[..]];
    let mut level = LevelMeter::new(48_000, 2, LevelConfig::DEFAULT).unwrap();
    let mut true_peak = TruePeakMeter::new(48_000, 2).unwrap();
    let mut loudness = LoudnessMeter::new(48_000, 2).unwrap();
    let before = CALLS.with(Cell::get);

    let results = [
        level.process(&block),
        true_peak.process(&block),
        loudness.process(&block),
        loudness.process(&block[..1]),
    ];
    level.set_rms_window_ms(1000.0);
    loudness.pause();
    loudness.resume();
    let readings = [
        level.take_peak_db(0),
        level.max_peak_db(0),
        level.rms_db(0),
        true_peak.take_peak_db(0),
        true_peak.max_peak_db(0),
        loudness.momentary_lufs(),
        loudness.short_term_lufs(),
        loudness.integrated_lufs(),
        loudness.range_lu(),
        loudness.max_momentary_lufs(),
        loudness.max_short_term_lufs(),
    ];
    level.reset();
    true_peak.reset();
    loudness.reset();
    let coefficients = Coefficients::new(&BallisticsConfig::DEFAULT, 48_000.0, 512);
    let mut ballistics = Ballistics::<2>::new();
    let (p, ms) = peak_and_mean_square(&sound);
    let reading = ballistics.process([p, peak(&sound)], [ms, ms], &coefficients);
    ballistics.reset();
    let mut whole = WholeLevel::new();
    whole.add(&sound);
    whole.push(0.5);
    std::hint::black_box((reading, whole.rms(), whole.peak()));

    let after = CALLS.with(Cell::get);
    // The last call has one channel too few, which is an error.
    assert_eq!(results.map(|r| r.is_ok()), [true, true, true, false]);
    std::hint::black_box(readings);
    assert_eq!(after, before);
}
