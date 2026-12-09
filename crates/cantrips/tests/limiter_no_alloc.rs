use cantrips::limiter::{Limiter, LimiterConfig};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local!(static CALLS: Cell<usize> = const { Cell::new(0) });

struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = CALLS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = CALLS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn processing_never_allocates() {
    for look_ahead_ms in [0.0, 10.0] {
        let cfg = LimiterConfig {
            look_ahead_ms,
            ..LimiterConfig::SAFETY
        };
        let mut l = Limiter::new(48_000, 2, cfg).unwrap();
        let (mut a, mut b) = ([0.0_f32; 128], [0.0_f32; 128]);
        let before = CALLS.with(Cell::get);
        for i in 0..1_000 {
            a.fill(if i % 3 == 0 { 5.0 } else { 0.1 });
            b.fill(f32::NAN);
            l.process(&mut [&mut a[..], &mut b[..]]).unwrap();
            l.set_ceiling_db(-(i as f32 % 24.0));
            l.set_hold_ms(i as f32 % 50.0);
            l.set_release_ms(i as f32);
            std::hint::black_box(l.gain_reduction_db());
        }
        l.reset();
        assert_eq!(CALLS.with(Cell::get), before);
    }
}
