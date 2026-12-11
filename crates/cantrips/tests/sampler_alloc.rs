//! No allocation, no deallocation and no drop of a source on the audio
//! thread.
//!
//! A counting global allocator counts allocations and frees made by the
//! current thread while a flag is set. Every call made on the audio thread is
//! made inside that window, together with every path that hands a source
//! back:
//!
//! - processing, note on and off, stealing, duplicate ids and choke groups;
//! - velocity 0, errors and a full parking area;
//! - glides, the all-off calls and readings;
//! - fades by id;
//! - `drain_finished` into a preallocated vector, and `try_drain_finished`
//!   into one that fills up.
//!
//! Sources count their own drops.

#![allow(clippy::float_cmp)]

mod sampler_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::thread::LocalKey;

use cantrips::sampler::{
    CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, NoteId, NoteOn, PARKING, Pool,
    Region, Rejected, SamplerConfig, VelocityCurve, Voice,
};
use sampler_util::{Lcg, RATE, Tracked, count, counter, dc, leak, noise, sine};

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static FREES: Cell<usize> = const { Cell::new(0) };
}

fn bump(key: &'static LocalKey<Cell<usize>>) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = key.try_with(|c| c.set(c.get() + 1));
    }
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump(&ALLOCS);
        // SAFETY: the caller's guarantees are passed on unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump(&ALLOCS);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        bump(&FREES);
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump(&ALLOCS);
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `f` as if on the audio thread. Returns its result and the number of
/// allocations and frees this thread made meanwhile.
fn audio_thread<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    FREES.with(|c| c.set(0));
    ACTIVE.with(|a| a.set(true));
    let result = f();
    ACTIVE.with(|a| a.set(false));
    (result, ALLOCS.with(Cell::get), FREES.with(Cell::get))
}

/// Keeps a handed-back source without dropping it. Returns whether a note
/// started.
fn keep(result: Result<NoteOn<Tracked>, Rejected<Tracked>>, kept: &mut Vec<Tracked>) -> bool {
    match result {
        Ok(NoteOn::Started(_)) => true,
        Ok(NoteOn::Silent(source)) | Err(Rejected { source, .. }) => {
            kept.push(source);
            false
        }
    }
}

#[test]
fn the_counter_sees_allocations() {
    let ((), allocs, frees) = audio_thread(|| {
        let v = vec![1u8; 10];
        drop(std::hint::black_box(v));
    });
    assert!(allocs >= 1, "allocations: {allocs}");
    assert!(frees >= 1, "frees: {frees}");
}

#[test]
fn audio_thread_calls_neither_allocate_nor_drop() {
    // Everything allocated here, before the audio thread starts.
    let drops = counter();
    let mono = leak(noise(30_000, 0.5, 1));
    let left = leak(sine(30_000, 0.01, 0.5, 0.0));
    let right = leak(sine(30_000, 0.013, 0.5, 1.0));
    let mut bad = noise(30_000, 0.5, 2);
    bad[100] = f32::NAN;
    bad[101] = f32::INFINITY;
    bad[102] = f32::from_bits(7); // subnormal
    for x in &mut bad[5_000..9_000] {
        *x = f32::from_bits(0x0000_4000); // a long subnormal stretch
    }
    let bad = leak(bad);
    let short = leak(dc(300, 0.5));
    let flat = leak(dc(5_000, 0.5));

    let looped = Loop {
        start: 2_000,
        end: 6_000,
        crossfade: 300,
        shape: CrossfadeShape::EqualPower,
        mode: LoopMode::Always,
    };
    let notes = [
        Note::DEFAULT,
        Note {
            key: 67.0,
            cents: 13.0,
            interpolation: Interpolation::Linear,
            ..Note::DEFAULT
        },
        Note {
            key: 48.5,
            velocity: 0.7,
            gain: 2.5,
            pan: -0.4,
            envelope: Envelope {
                attack_ms: 3.0,
                hold_ms: 2.0,
                decay_ms: 30.0,
                sustain: 0.5,
                release_ms: 40.0,
            },
            looping: Some(looped),
            ..Note::DEFAULT
        },
        Note {
            key: 74.0,
            one_shot: true,
            choke: Some(1),
            region: Region {
                start: 500,
                end: Some(20_000),
            }, // empty on `short`
            ..Note::DEFAULT
        },
        Note {
            key: 79.0,
            choke: Some(1),
            velocity_curve: VelocityCurve::Linear,
            velocity: 0.3,
            ..Note::DEFAULT
        },
        Note {
            velocity: 0.0,
            ..Note::DEFAULT
        },
    ];

    let mut pool: Pool<Tracked> = Pool::new(RATE, 8, SamplerConfig::DEFAULT);
    let mut tiny: Pool<Tracked> = Pool::new(RATE, 1, SamplerConfig::DEFAULT);
    let mut voice: Voice<Tracked> = Voice::new(RATE, SamplerConfig::DEFAULT);
    let mut kept: Vec<Tracked> = Vec::with_capacity(256);
    let mut drained: Vec<Tracked> = Vec::with_capacity(256);
    let (mut l, mut r) = (vec![0.0f32; 1_000], vec![0.0f32; 1_000]);
    let mut g = Lcg(42);

    let ((created, started, tiny_started), allocs, frees) = audio_thread(|| {
        let (mut created, mut started, mut tiny_started) = (0usize, 0usize, 0usize);

        // A pool under a stream of notes, steals, chokes and all-offs.
        for round in 0..60usize {
            let k = g.next_u32();
            let source = match k % 4 {
                0 => Tracked::mono(mono, drops),
                1 => Tracked::stereo(left, right, drops),
                2 => Tracked::mono(bad, drops),
                _ => Tracked::mono(short, drops),
            };
            created += 1;
            let note = &notes[(k as usize / 4) % notes.len()];
            let id = NoteId(u64::from(k % 12)); // ids repeat
            let offset = (k as usize >> 8) % 300;
            if keep(pool.note_on(id, source, note, offset), &mut kept) {
                started += 1;
            }
            match round % 5 {
                0 => {
                    let _ = pool.note_off(NoteId(u64::from(g.next_u32() % 12)), 17);
                }
                1 => {
                    let _ = pool.set_bend(id, 7.0, 20.0);
                }
                2 => pool.all_notes_off(),
                3 if round % 15 == 3 => pool.all_sound_off(),
                _ => {}
            }
            if round % 10 == 4 {
                pool.set_config(SamplerConfig {
                    steal_fade_ms: f32::NAN,
                    ..SamplerConfig::DEFAULT
                });
            }
            let n = [0usize, 1, 7, 128, 1_000][round % 5];
            pool.process(&mut [&mut l[..n], &mut r[..n]])
                .expect("process");
            let _ = pool.process(&mut [&mut l[..10], &mut r[..9]]); // an error
            let _ = pool.process(&mut [&mut l[..]]); // an error
            let _ = (pool.active_voices(), pool.is_sounding(id), pool.capacity());
            if round % 20 == 19 {
                let _ = pool.drain_finished(|s| drained.push(s));
            }
        }

        // A one-voice pool filled past its parking places.
        for k in 0..PARKING + 3 {
            created += 1;
            let source = Tracked::mono(flat, drops);
            if keep(
                tiny.note_on(NoteId(k as u64), source, &Note::DEFAULT, 0),
                &mut kept,
            ) {
                tiny_started += 1;
            }
        }
        tiny.process(&mut [&mut l[..128], &mut r[..128]])
            .expect("process");

        // A standalone voice.
        for k in 0..12usize {
            created += 1;
            let note = &notes[k % notes.len()];
            if keep(
                voice.start(Tracked::mono(flat, drops), note, k * 50),
                &mut kept,
            ) {
                started += 1;
            }
            voice.set_bend(3.0, 10.0);
            voice.release(20);
            if k % 4 == 3 {
                voice.fade_out(5);
            }
            voice
                .process(&mut [&mut l[..128], &mut r[..128]])
                .expect("process");
            voice.mix(&mut [&mut l[..64], &mut r[..64]]).expect("mix");
            let _ = (voice.state(), voice.level());
            if k % 6 == 5 {
                let _ = voice.drain_finished(|s| drained.push(s));
            }
        }
        (created, started, tiny_started)
    });

    assert_eq!(allocs, 0, "allocations on the audio thread");
    assert_eq!(frees, 0, "frees on the audio thread");
    assert_eq!(count(drops), 0, "sources dropped on the audio thread");
    assert_eq!(
        tiny_started,
        PARKING + 2,
        "a one-voice pool takes PARKING + 2 notes"
    );
    assert!(started > 20, "only {started} notes started");
    assert!(
        !kept.is_empty(),
        "silent and refused notes hand their sources back"
    );
    assert!(!drained.is_empty(), "drain moved finished sources");

    // Off the audio thread: drop what was handed back, then collect.
    let handed = kept.len() + drained.len();
    drop(kept);
    drop(drained);
    assert_eq!(count(drops), handed);
    let collected = pool.collect_finished() + tiny.collect_finished() + voice.collect_finished();
    assert_eq!(count(drops), handed + collected);
    pool.reset();
    tiny.reset();
    voice.reset();
    assert_eq!(
        count(drops),
        created,
        "every source is dropped exactly once"
    );
}

#[test]
fn fades_by_id_and_refusing_drains_neither_allocate_nor_drop() {
    const ROOM: usize = 5;
    let drops = counter();
    let data = leak(dc(20_000, 0.5));
    let one_shot = Note {
        one_shot: true,
        ..Note::DEFAULT
    };
    let layers = [one_shot, Note::DEFAULT, Note::DEFAULT];
    let mut pool: Pool<Tracked> = Pool::new(RATE, 4, SamplerConfig::DEFAULT);
    let mut voice: Voice<Tracked> = Voice::new(RATE, SamplerConfig::DEFAULT);
    let mut queue: Vec<Tracked> = Vec::with_capacity(ROOM);
    let mut taken: Vec<Tracked> = Vec::with_capacity(256);
    let mut kept: Vec<Tracked> = Vec::with_capacity(256);
    let (mut l, mut r) = (vec![0.0f32; 500], vec![0.0f32; 500]);

    let ((created, faded, moved, refused), allocs, frees) = audio_thread(|| {
        let (mut created, mut faded, mut moved, mut refused) = (0usize, 0usize, 0usize, 0usize);
        for round in 0..9u64 {
            // Three layers, each faded out by its id.
            for (layer, note) in (0u64..).zip(&layers) {
                let id = NoteId(round * 3 + layer);
                created += 1;
                let result = pool.note_on(id, Tracked::mono(data, drops), note, 0);
                assert!(keep(result, &mut kept));
                faded += usize::from(pool.fade_out(id, 100));
            }
            assert!(!pool.fade_out(NoteId(9_999), 0));
            pool.process(&mut [&mut l[..], &mut r[..]])
                .expect("process");
            // The queue is emptied every third round only, so it fills up.
            moved += pool.try_drain_finished(|s| {
                if queue.len() < ROOM {
                    queue.push(s);
                    Ok(())
                } else {
                    refused += 1;
                    Err(s)
                }
            });
            if round % 3 == 2 {
                taken.append(&mut queue);
            }

            // A voice whose drain refuses in every other round.
            created += 1;
            let result = voice.start(Tracked::mono(data, drops), &one_shot, 0);
            assert!(keep(result, &mut kept));
            voice.fade_out(100);
            voice
                .process(&mut [&mut l[..], &mut r[..]])
                .expect("process");
            if round % 2 == 0 {
                assert_eq!(voice.try_drain_finished(Err), 0);
            } else {
                moved += voice.try_drain_finished(|s| {
                    taken.push(s);
                    Ok(())
                });
            }
        }
        (created, faded, moved, refused)
    });

    assert_eq!((allocs, frees), (0, 0));
    assert_eq!(count(drops), 0, "sources dropped on the audio thread");
    assert_eq!(faded, 27, "every layer fades, one-shots included");
    assert!(refused > 0, "the queue was never full");
    assert_eq!(moved, queue.len() + taken.len());

    // Off the audio thread.
    drop(queue);
    drop(taken);
    assert_eq!(count(drops), moved);
    pool.reset();
    voice.reset();
    assert_eq!(count(drops), created, "each source is dropped once");
}

#[test]
fn starting_on_a_fresh_pool_allocates_nothing() {
    let drops = counter();
    let data = leak(dc(2_000, 0.25));
    let mut pool: Pool<Tracked> = Pool::new(RATE, 64, SamplerConfig::DEFAULT);
    let (mut l, mut r) = (vec![0.0f32; 128], vec![0.0f32; 128]);
    let ((), allocs, frees) = audio_thread(|| {
        for id in 0..64u64 {
            let started = pool.note_on(NoteId(id), Tracked::mono(data, drops), &Note::DEFAULT, 0);
            assert!(matches!(started, Ok(NoteOn::Started(_))));
        }
        for _ in 0..40 {
            pool.process(&mut [&mut l[..], &mut r[..]])
                .expect("process");
        }
    });
    assert_eq!((allocs, frees), (0, 0));
    assert_eq!(count(drops), 0);
    assert_eq!(pool.active_voices(), 0, "every note has ended");
    assert_eq!(pool.collect_finished(), 64);
    assert_eq!(count(drops), 64);
}
