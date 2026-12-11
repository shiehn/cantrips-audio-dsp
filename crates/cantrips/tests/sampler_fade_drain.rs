//! Fading one pool note by its id, and drains that stop when a source is
//! refused.

#![allow(clippy::float_cmp, clippy::needless_range_loop)]

mod sampler_util;

use std::sync::atomic::AtomicUsize;

use cantrips::sampler::{
    Allocation, Envelope, Note, NoteId, PARKING, Pool, SamplerConfig, SamplerError, Source, Voice,
};
use sampler_util::{
    RATE, Tracked, count, counter, dc, leak, noise, on, pool_out, smooth, start, voice_out,
};

const DEFAULT: SamplerConfig = SamplerConfig::DEFAULT;

/// The steal fade in frames: 5 ms at 48 kHz.
const FADE: usize = 240;

const ONE_SHOT: Note = Note {
    one_shot: true,
    ..Note::DEFAULT
};

type Out = (Vec<f32>, Vec<f32>);

/// The gain of the steal fade at its frame `k`.
fn fade_gain(k: usize) -> f32 {
    1.0 - smooth((k + 1) as f32 / (FADE + 1) as f32)
}

/// Asserts silence up to `from`, then `level` up to `at`, then the steal
/// fade, then silence.
fn assert_fades(x: &[f32], from: usize, at: usize, level: f32) {
    assert!(x[..from].iter().all(|&v| v == 0.0), "before the note");
    assert!(x[from..at].iter().all(|&v| v == level), "before the fade");
    for (k, &v) in x[at..at + FADE].iter().enumerate() {
        assert!((v - level * fade_gain(k)).abs() < 1e-6, "fade frame {k}");
    }
    assert!(x[at + FADE..].iter().all(|&v| v == 0.0), "after the fade");
}

/// Asserts equal bits.
fn assert_bits(a: &Out, b: &Out, what: &str) {
    for (x, y) in [(&a.0, &b.0), (&a.1, &b.1)] {
        assert_eq!(x.len(), y.len(), "{what}");
        for (n, (p, q)) in x.iter().zip(y).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "{what}, frame {n}");
        }
    }
}

#[test]
fn fade_out_ends_a_held_note_and_a_one_shot() {
    let sound = dc(20_000, 0.5);
    for note in [Note::DEFAULT, ONE_SHOT] {
        let mut p = Pool::new(RATE, 4, DEFAULT);
        on(&mut p, 1, &sound[..], &note, 0);
        let _ = pool_out(&mut p, 128, 128);
        assert!(p.fade_out(NoteId(1), 300));
        assert!(p.is_sounding(NoteId(1)), "it sounds until it has faded");
        let (l, r) = pool_out(&mut p, 1_000, 128);
        assert_fades(&l, 0, 300, 0.5);
        assert_eq!(l, r);
        assert!(!p.is_sounding(NoteId(1)));
        assert_eq!(p.active_voices(), 0);
        assert_eq!(p.collect_finished(), 1, "its source can be collected");
    }
}

#[test]
fn fade_out_ends_a_releasing_note() {
    let sound = dc(20_000, 0.5);
    let note = Note {
        envelope: Envelope {
            release_ms: 2_000.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let mut p = Pool::new(RATE, 4, DEFAULT);
    let mut q = Pool::new(RATE, 4, DEFAULT);
    for pool in [&mut p, &mut q] {
        on(pool, 1, &sound[..], &note, 0);
        // Released once it sounds: a note off on its start frame silences it.
        let _ = pool_out(pool, 128, 128);
        assert!(pool.note_off(NoteId(1), 0));
        let _ = pool_out(pool, 500, 128);
    }
    assert!(p.fade_out(NoteId(1), 100));
    let (l, _) = pool_out(&mut p, 1_000, 128);
    let (plain, _) = pool_out(&mut q, 1_000, 128);
    assert!(plain.iter().all(|&x| x > 0.3), "the release is still long");
    assert_eq!(l[..100], plain[..100]);
    for k in 0..FADE {
        let want = plain[100 + k] * fade_gain(k);
        assert!((l[100 + k] - want).abs() < 1e-6, "fade frame {k}");
    }
    assert!(l[100 + FADE..].iter().all(|&x| x == 0.0));
    assert!(!p.is_sounding(NoteId(1)));
}

#[test]
fn fade_out_of_a_pending_note_follows_its_start() {
    let sound = dc(20_000, 0.5);
    // Before its start, or as it starts: it never sounds.
    for at in [100, 500] {
        let mut p = Pool::new(RATE, 4, DEFAULT);
        on(&mut p, 1, &sound[..], &ONE_SHOT, 500);
        assert!(p.fade_out(NoteId(1), at));
        assert!(!p.is_sounding(NoteId(1)), "fade at {at}");
        assert!(!p.fade_out(NoteId(1), at), "it has ended");
        let (l, _) = pool_out(&mut p, 1_000, 128);
        assert!(l.iter().all(|&x| x == 0.0), "fade at {at}");
        assert_eq!(p.collect_finished(), 1);
    }
    // After its start: it sounds, then fades.
    for at in [501, 600] {
        let mut p = Pool::new(RATE, 4, DEFAULT);
        on(&mut p, 1, &sound[..], &ONE_SHOT, 500);
        assert!(p.fade_out(NoteId(1), at));
        assert!(p.is_sounding(NoteId(1)), "fade at {at}");
        let (l, _) = pool_out(&mut p, 1_000, 128);
        assert_fades(&l, 500, at, 0.5);
        assert!(!p.is_sounding(NoteId(1)));
    }
}

#[test]
fn fade_out_of_an_unknown_or_ended_id_does_nothing() {
    let short = dc(100, 0.25);
    let long = noise(20_000, 0.5, 20);
    let mut p = Pool::new(RATE, 4, DEFAULT);
    let mut q = Pool::new(RATE, 4, DEFAULT);
    assert!(!p.fade_out(NoteId(1), 0), "an empty pool");
    for pool in [&mut p, &mut q] {
        on(pool, 1, &short[..], &Note::DEFAULT, 0);
        on(pool, 2, &long[..], &Note::DEFAULT, 0);
        let _ = pool_out(pool, 500, 128);
    }
    assert!(!p.fade_out(NoteId(1), 0), "an ended note");
    assert!(!p.fade_out(NoteId(77), 0), "an unknown id");
    let a = pool_out(&mut p, 1_000, 128);
    let b = pool_out(&mut q, 1_000, 128);
    assert_bits(&a, &b, "untouched");
    assert!(p.is_sounding(NoteId(2)));
}

#[test]
fn a_faded_note_counts_as_fading_for_the_stealing_rule() {
    let sound = dc(20_000, 0.1);
    let mut p = Pool::new(RATE, 2, DEFAULT);
    on(&mut p, 1, &sound[..], &Note::DEFAULT, 0);
    on(&mut p, 2, &sound[..], &Note::DEFAULT, 0);
    let _ = pool_out(&mut p, 64, 64);
    assert!(p.fade_out(NoteId(2), 0));
    let _ = pool_out(&mut p, 64, 64);
    assert_eq!(
        on(&mut p, 3, &sound[..], &Note::DEFAULT, 0),
        Allocation::Stolen(NoteId(2))
    );
    assert!(p.is_sounding(NoteId(1)), "the older held note plays on");
}

#[test]
fn fade_out_matches_all_sound_off() {
    let sound = noise(20_000, 0.5, 21);
    let pitched = Note {
        key: 63.0,
        ..Note::DEFAULT
    };
    for note in [pitched, ONE_SHOT] {
        let mut p = Pool::new(RATE, 4, DEFAULT);
        let mut q = Pool::new(RATE, 4, DEFAULT);
        for pool in [&mut p, &mut q] {
            on(pool, 1, &sound[..], &note, 0);
            let _ = pool_out(pool, 333, 128);
        }
        assert!(p.fade_out(NoteId(1), 0));
        q.all_sound_off();
        let a = pool_out(&mut p, 1_000, 128);
        let b = pool_out(&mut q, 1_000, 128);
        assert!(a.0[..200].iter().any(|x| x.abs() > 0.1));
        assert_bits(&a, &b, "fade_out and all_sound_off");
        assert!(!p.is_sounding(NoteId(1)));
    }
}

#[test]
fn fading_one_layer_leaves_the_others_alone() {
    const AT: usize = 50;
    let sounds = [22, 23, 24].map(|seed| noise(20_000, 0.3, seed));
    let note = Note {
        key: 64.0,
        ..Note::DEFAULT
    };
    for gone in 1..=3 {
        let mut p = Pool::new(RATE, 8, DEFAULT);
        let mut q = Pool::new(RATE, 8, DEFAULT);
        for (id, sound) in (1..).zip(&sounds) {
            on(&mut p, id, &sound[..], &note, 0);
            if id != gone {
                on(&mut q, id, &sound[..], &note, 0);
            }
        }
        assert!(p.fade_out(NoteId(gone), AT));
        let a = pool_out(&mut p, 2_000, 128);
        let b = pool_out(&mut q, 2_000, 128);
        assert_ne!(a.0[..AT], b.0[..AT], "layer {gone} sounds until its fade");
        for (x, y) in [(&a.0, &b.0), (&a.1, &b.1)] {
            for n in AT + FADE..2_000 {
                assert_eq!(x[n].to_bits(), y[n].to_bits(), "frame {n}");
            }
        }
        assert!(b.0[1_900..].iter().any(|x| x.abs() > 0.05));
        for id in 1..=3 {
            assert_eq!(p.is_sounding(NoteId(id)), id != gone, "layer {id}");
        }
    }
}

/// A source with a number, which counts its own drops.
struct Tagged {
    tag: u64,
    sound: Tracked,
}

impl Source for Tagged {
    fn channel_count(&self) -> usize {
        self.sound.channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.sound.channel(index)
    }
}

fn tagged(tag: u64, data: &'static [f32], drops: &'static AtomicUsize) -> Tagged {
    Tagged {
        tag,
        sound: Tracked::mono(data, drops),
    }
}

/// Takes `room` sources, refuses the next one, and would take any after it,
/// so that a drain that goes on after a refusal is seen.
struct Queue {
    room: usize,
    offered: Vec<u64>,
    taken: Vec<Tagged>,
}

impl Queue {
    fn new(room: usize) -> Self {
        Queue {
            room,
            offered: Vec::new(),
            taken: Vec::new(),
        }
    }

    fn push(&mut self, source: Tagged) -> Result<(), Tagged> {
        self.offered.push(source.tag);
        if self.offered.len() == self.room + 1 {
            return Err(source);
        }
        self.taken.push(source);
        Ok(())
    }

    fn tags(&self) -> Vec<u64> {
        self.taken.iter().map(|s| s.tag).collect()
    }
}

fn voice_tags(v: &mut Voice<Tagged>) -> Vec<u64> {
    let mut tags = Vec::new();
    let moved = v.drain_finished(|s| tags.push(s.tag));
    assert_eq!(moved, tags.len());
    tags
}

fn pool_tags(p: &mut Pool<Tagged>) -> Vec<u64> {
    let mut tags = Vec::new();
    let moved = p.drain_finished(|s| tags.push(s.tag));
    assert_eq!(moved, tags.len());
    tags
}

/// A voice with notes 0 to 2 parked and note 3 ended in a slot. Note 4 has
/// played 1000 frames of `sound` in the other slot.
fn loaded_voice(sound: &'static [f32], drops: &'static AtomicUsize) -> Voice<Tagged> {
    let mut v = Voice::new(RATE, DEFAULT);
    for tag in 0..5 {
        start(&mut v, tagged(tag, sound, drops), &Note::DEFAULT, 0);
    }
    let _ = voice_out(&mut v, 1_000, 128);
    v
}

/// A pool of three voices with six ended sources. Note 3, with tag 7, still
/// sounds.
fn loaded_pool(long: &'static [f32], drops: &'static AtomicUsize) -> Pool<Tagged> {
    let short = leak(dc(300, 0.5));
    let mut p = Pool::new(RATE, 3, DEFAULT);
    for (id, tag) in [(1, 1), (2, 2), (3, 3), (1, 4), (2, 5), (1, 6)] {
        on(&mut p, id, tagged(tag, short, drops), &Note::DEFAULT, 0);
    }
    on(&mut p, 3, tagged(7, long, drops), &Note::DEFAULT, 0);
    let _ = pool_out(&mut p, 1_000, 128);
    p
}

#[test]
fn a_voice_drain_stops_at_a_refusal_and_keeps_the_rest() {
    let drops = counter();
    let short = leak(dc(300, 0.5));
    let long = leak(noise(20_000, 0.5, 25));
    let ended: &[u64] = &[0, 1, 2, 4, 3];
    let playing: &[u64] = &[0, 1, 2, 3];
    for (sound, order) in [(short, ended), (long, playing)] {
        assert_eq!(voice_tags(&mut loaded_voice(sound, drops)), order);
        for k in 0..=order.len() {
            let mut v = loaded_voice(sound, drops);
            let mut twin = loaded_voice(sound, drops);
            let mut queue = Queue::new(k);
            let before = count(drops);
            assert_eq!(v.try_drain_finished(|s| queue.push(s)), k);
            assert_eq!(count(drops), before, "nothing is dropped");
            assert_eq!(queue.tags(), order[..k]);
            assert_eq!(queue.offered, order[..order.len().min(k + 1)]);
            assert_eq!((v.state(), v.level()), (twin.state(), twin.level()));
            let a = voice_out(&mut v, 500, 64);
            let b = voice_out(&mut twin, 500, 64);
            assert_bits(&a, &b, "a refused drain");
            assert_eq!(voice_tags(&mut v), order[k..]);
        }
    }
}

#[test]
fn a_pool_drain_stops_at_a_refusal_in_every_voice() {
    let drops = counter();
    let long = leak(noise(20_000, 0.5, 26));
    let order: [u64; 6] = [1, 6, 4, 2, 5, 3];
    assert_eq!(pool_tags(&mut loaded_pool(long, drops)), order);
    for k in 0..=order.len() {
        let mut p = loaded_pool(long, drops);
        let mut twin = loaded_pool(long, drops);
        let mut queue = Queue::new(k);
        let before = count(drops);
        assert_eq!(p.try_drain_finished(|s| queue.push(s)), k);
        assert_eq!(count(drops), before, "nothing is dropped");
        assert_eq!(queue.tags(), order[..k]);
        assert_eq!(queue.offered, order[..order.len().min(k + 1)]);
        assert_eq!(p.active_voices(), twin.active_voices());
        assert!(p.is_sounding(NoteId(3)));
        let a = pool_out(&mut p, 500, 64);
        let b = pool_out(&mut twin, 500, 64);
        assert_bits(&a, &b, "a refused drain");
        assert_eq!(pool_tags(&mut p), order[k..]);
    }
}

#[test]
fn a_refused_source_goes_back_to_its_own_place() {
    let drops = counter();
    let short = leak(dc(300, 0.5));

    // Parking place 0 is emptied and note 1 is refused, so it stays in place
    // 1. The next start parks note 4 in place 0.
    let mut v = loaded_voice(short, drops);
    let mut queue = Queue::new(1);
    assert_eq!(v.try_drain_finished(|s| queue.push(s)), 1);
    start(&mut v, tagged(5, short, drops), &Note::DEFAULT, 0);
    assert_eq!(voice_tags(&mut v), [4, 1, 2, 3]);

    // The only note has ended in its slot and is refused there. The next two
    // notes use the slots as if nothing had been offered.
    let play = |offer: bool| {
        let mut v = Voice::new(RATE, DEFAULT);
        start(&mut v, tagged(0, short, drops), &Note::DEFAULT, 0);
        let _ = voice_out(&mut v, 1_000, 128);
        if offer {
            assert_eq!(v.try_drain_finished(Err), 0);
        }
        for tag in 1..3 {
            start(&mut v, tagged(tag, short, drops), &Note::DEFAULT, 0);
        }
        let _ = voice_out(&mut v, 1_000, 128);
        voice_tags(&mut v)
    };
    assert_eq!(play(false), [0, 2, 1]);
    assert_eq!(play(true), [0, 2, 1]);
}

#[test]
fn a_full_pool_stays_full_while_drains_are_refused() {
    let drops = counter();
    let data = leak(dc(1_000, 0.5));
    let mut p: Pool<Tracked> = Pool::new(RATE, 2, DEFAULT);
    let limit = p.capacity() * (PARKING + 2);
    for id in 0..limit as u64 {
        assert_eq!(p.try_drain_finished(Err), 0);
        on(&mut p, id, Tracked::mono(data, drops), &Note::DEFAULT, 0);
    }
    let next = NoteId(limit as u64);
    let mut source = Tracked::mono(data, drops);
    for _ in 0..3 {
        assert_eq!(p.try_drain_finished(Err), 0);
        let Err(rejected) = p.note_on(next, source, &Note::DEFAULT, 0) else {
            panic!("a full pool accepted a note");
        };
        assert_eq!(rejected.error, SamplerError::ParkingFull);
        assert!(std::ptr::eq(rejected.source.left, data));
        source = rejected.source;
    }

    let mut moved = Vec::new();
    let n = p.try_drain_finished(|s| {
        moved.push(s);
        Ok(())
    });
    assert_eq!(n, limit - p.capacity(), "all but the two pending notes");
    assert_eq!(moved.len(), n);
    on(&mut p, next.0, source, &Note::DEFAULT, 0);
    assert!(p.is_sounding(next));
    assert_eq!(count(drops), 0);
}
