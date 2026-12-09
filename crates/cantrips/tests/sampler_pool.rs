//! Pool tests: the bit-exact path through a pool, stealing, duplicate ids,
//! choke groups, velocity 0, all notes off, all sound off, parking and
//! `collect_finished`.

#![allow(clippy::float_cmp, clippy::needless_range_loop)]

mod sampler_util;

use cantrips::sampler::{
    Allocation, Envelope, Note, NoteId, NoteOn, PARKING, Pool, SamplerConfig, SamplerError,
    WithRate,
};
use sampler_util::{
    RATE, Tracked, count, counter, dc, leak, max_step, on, pool_out, random_normals, smooth,
};

const DEFAULT: SamplerConfig = SamplerConfig::DEFAULT;

fn held_long() -> Note {
    Note {
        envelope: Envelope {
            release_ms: 2_000.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    }
}

#[test]
fn unity_playback_through_a_pool_is_bit_exact() {
    let mono = random_normals(3_000, 4);
    let stereo = [random_normals(3_000, 5), random_normals(3_000, 6)];

    let mut p = Pool::new(RATE, 8, DEFAULT);
    on(&mut p, 1, &mono[..], &Note::DEFAULT, 77);
    let (l, r) = pool_out(&mut p, 3_200, 64);
    for i in 0..3_000 {
        assert_eq!(l[77 + i].to_bits(), mono[i].to_bits(), "mono, frame {i}");
        assert_eq!(r[77 + i].to_bits(), mono[i].to_bits(), "mono, frame {i}");
    }

    let mut p = Pool::new(RATE, 8, DEFAULT);
    on(
        &mut p,
        1,
        WithRate {
            source: &stereo,
            rate: 48_000.0,
        },
        &Note::DEFAULT,
        77,
    );
    let (l, r) = pool_out(&mut p, 3_200, 64);
    for i in 0..3_000 {
        assert_eq!(
            l[77 + i].to_bits(),
            stereo[0][i].to_bits(),
            "stereo, frame {i}"
        );
        assert_eq!(
            r[77 + i].to_bits(),
            stereo[1][i].to_bits(),
            "stereo, frame {i}"
        );
    }
    assert_eq!(p.active_voices(), 0);
}

#[test]
fn stealing_takes_releasing_notes_before_the_oldest_held_one() {
    let sound = dc(96_000, 0.1);
    let note = held_long();
    let mut p = Pool::new(RATE, 4, DEFAULT);
    for id in 1..=4 {
        assert_eq!(on(&mut p, id, &sound[..], &note, 0), Allocation::Free);
    }
    let _ = pool_out(&mut p, 128, 128);
    assert_eq!(p.active_voices(), 4);

    // All held: the oldest goes.
    assert_eq!(
        on(&mut p, 5, &sound[..], &note, 0),
        Allocation::Stolen(NoteId(1))
    );
    assert!(!p.is_sounding(NoteId(1)));
    assert!(p.is_sounding(NoteId(5)));

    // A releasing note goes before older held notes.
    assert!(p.note_off(NoteId(3), 0));
    let _ = pool_out(&mut p, 128, 128);
    assert_eq!(
        on(&mut p, 6, &sound[..], &note, 0),
        Allocation::Stolen(NoteId(3))
    );
    let _ = pool_out(&mut p, 128, 128);

    // Nothing releasing: the oldest held note again.
    assert_eq!(
        on(&mut p, 7, &sound[..], &note, 0),
        Allocation::Stolen(NoteId(2))
    );
    assert_eq!(p.active_voices(), 4);
}

#[test]
fn the_quietest_releasing_voice_goes_first() {
    let sound = dc(96_000, 0.1);
    let mut p = Pool::new(RATE, 3, DEFAULT);
    for (id, velocity) in [(1, 1.0), (2, 0.5), (3, 0.8)] {
        on(
            &mut p,
            id,
            &sound[..],
            &Note {
                velocity,
                ..held_long()
            },
            0,
        );
    }
    let _ = pool_out(&mut p, 128, 128);
    for id in 1..=3 {
        assert!(p.note_off(NoteId(id), 0));
    }
    let _ = pool_out(&mut p, 128, 128);
    assert_eq!(
        on(&mut p, 4, &sound[..], &held_long(), 0),
        Allocation::Stolen(NoteId(2))
    );
}

#[test]
fn a_free_tail_comes_before_a_lower_level_within_a_class() {
    let sound = dc(96_000, 0.1);
    let mut p = Pool::new(RATE, 2, DEFAULT);
    on(&mut p, 1, &sound[..], &held_long(), 0);
    on(&mut p, 2, &sound[..], &held_long(), 0);
    let _ = pool_out(&mut p, 64, 64);
    // Note 3 steals note 1, whose fade keeps voice 0's tail busy for 240 frames.
    let quiet = Note {
        velocity: 0.5,
        ..held_long()
    };
    assert_eq!(
        on(&mut p, 3, &sound[..], &quiet, 0),
        Allocation::Stolen(NoteId(1))
    );
    let _ = pool_out(&mut p, 64, 64);
    assert!(p.note_off(NoteId(2), 0));
    assert!(p.note_off(NoteId(3), 0));
    let _ = pool_out(&mut p, 64, 64);
    // Both are releasing and note 3 is quieter, but voice 1's tail is free.
    assert_eq!(
        on(&mut p, 4, &sound[..], &held_long(), 0),
        Allocation::Stolen(NoteId(2))
    );
}

#[test]
fn a_finished_voice_is_free_again() {
    let long = dc(96_000, 0.1);
    let short = dc(100, 0.1);
    let mut p = Pool::new(RATE, 2, DEFAULT);
    assert_eq!(on(&mut p, 1, &long[..], &held_long(), 0), Allocation::Free);
    assert_eq!(
        on(&mut p, 2, &short[..], &Note::DEFAULT, 0),
        Allocation::Free
    );
    let _ = pool_out(&mut p, 500, 128);
    assert_eq!(p.active_voices(), 1);
    assert!(!p.is_sounding(NoteId(2)));
    assert_eq!(on(&mut p, 3, &long[..], &held_long(), 0), Allocation::Free);
}

#[test]
fn a_duplicate_id_steals_the_earlier_note() {
    let a = dc(48_000, 0.5);
    let b = dc(48_000, 0.25);
    let mut p = Pool::new(RATE, 4, DEFAULT);
    assert_eq!(on(&mut p, 9, &a[..], &Note::DEFAULT, 0), Allocation::Free);
    let _ = pool_out(&mut p, 128, 128);
    assert_eq!(
        on(&mut p, 9, &b[..], &Note::DEFAULT, 0),
        Allocation::Stolen(NoteId(9))
    );
    assert_eq!(p.active_voices(), 1, "the same voice, with a fading tail");
    let (l, _) = pool_out(&mut p, 400, 128);
    assert!(l[0] > 0.7, "the earlier note fades, it is not cut");
    assert_eq!(l[300], 0.25);
    assert!(p.note_off(NoteId(9), 0), "note off reaches the newer note");
    let (l, _) = pool_out(&mut p, 128, 128);
    assert_eq!(l[100], 0.0);
    assert!(!p.is_sounding(NoteId(9)));
}

#[test]
fn the_same_key_sounds_twice_and_unknown_ids_do_nothing() {
    let sound = dc(48_000, 0.5);
    let mut p = Pool::new(RATE, 4, DEFAULT);
    let mut q = Pool::new(RATE, 4, DEFAULT);
    for pool in [&mut p, &mut q] {
        on(pool, 1, &sound[..], &Note::DEFAULT, 0);
        on(pool, 2, &sound[..], &Note::DEFAULT, 0);
    }
    assert_eq!(p.active_voices(), 2);
    assert!(!p.note_off(NoteId(77), 0));
    assert!(!p.set_bend(NoteId(77), 3.0, 10.0));
    let (pl, pr) = pool_out(&mut p, 500, 128);
    let (ql, qr) = pool_out(&mut q, 500, 128);
    assert_eq!(pl[10], 1.0);
    for n in 0..500 {
        assert_eq!(pl[n].to_bits(), ql[n].to_bits());
        assert_eq!(pr[n].to_bits(), qr[n].to_bits());
    }
}

#[test]
fn a_choke_group_fades_the_others_at_the_new_start_frame() {
    let open = dc(48_000, 0.5);
    let other = dc(48_000, 0.25);
    let free = dc(48_000, 0.125);
    let silent = dc(48_000, 0.0);
    let mut p = Pool::new(RATE, 8, DEFAULT);
    on(
        &mut p,
        1,
        &open[..],
        &Note {
            choke: Some(1),
            ..Note::DEFAULT
        },
        0,
    );
    on(
        &mut p,
        2,
        &other[..],
        &Note {
            choke: Some(2),
            ..Note::DEFAULT
        },
        0,
    );
    on(&mut p, 3, &free[..], &Note::DEFAULT, 0);
    let _ = pool_out(&mut p, 1_000, 100);
    on(
        &mut p,
        4,
        &silent[..],
        &Note {
            choke: Some(1),
            ..Note::DEFAULT
        },
        300,
    );
    let (l, r) = pool_out(&mut p, 1_000, 100);
    for k in 0..300 {
        assert_eq!(l[k], 0.875, "frame {k}");
    }
    for k in 0..240 {
        let want = 0.5 * (1.0 - smooth((k + 1) as f32 / 241.0)) + 0.375;
        assert!((l[300 + k] - want).abs() < 1e-6, "fade frame {k}");
    }
    assert!(l[540..].iter().all(|&x| x == 0.375));
    assert_eq!(l, r);
    assert!(max_step(0.875, &l).0 < 0.004);
    assert!(!p.is_sounding(NoteId(1)));
    for id in 2..=4 {
        assert!(p.is_sounding(NoteId(id)), "note {id}");
    }
}

#[test]
fn a_choke_before_a_start_means_the_note_never_sounds() {
    let open = dc(48_000, 0.5);
    let silent = dc(48_000, 0.0);
    let choked = Note {
        choke: Some(1),
        ..Note::DEFAULT
    };
    let mut p = Pool::new(RATE, 4, DEFAULT);
    on(&mut p, 1, &open[..], &choked, 500);
    on(&mut p, 2, &silent[..], &choked, 100);
    assert!(!p.is_sounding(NoteId(1)));
    let (l, _) = pool_out(&mut p, 1_000, 128);
    assert!(l.iter().all(|&x| x == 0.0));

    // A choke after the start fades from the choking note's frame.
    on(&mut p, 3, &open[..], &choked, 100);
    on(&mut p, 4, &silent[..], &choked, 600);
    let (l, _) = pool_out(&mut p, 1_000, 128);
    assert_eq!(l[99], 0.0);
    assert!(l[100..600].iter().all(|&x| x == 0.5));
    assert!(l[840..].iter().all(|&x| x == 0.0));
}

#[test]
fn velocity_zero_starts_nothing_and_hands_the_source_back() {
    let sound = dc(48_000, 0.5);
    let quiet = Note {
        velocity: 0.0,
        ..Note::DEFAULT
    };
    let mut p = Pool::new(RATE, 4, DEFAULT);
    match p.note_on(NoteId(1), &sound[..], &quiet, 0) {
        Ok(NoteOn::Silent(s)) => assert!(std::ptr::eq(s, &sound[..])),
        other => panic!("{other:?}"),
    }
    assert_eq!(p.active_voices(), 0);

    // It does not release an earlier note with the same id.
    on(&mut p, 5, &sound[..], &Note::DEFAULT, 0);
    let back = p
        .note_on(NoteId(5), &sound[..], &quiet, 0)
        .expect("not an error");
    assert!(back.into_source().is_some());
    assert!(p.is_sounding(NoteId(5)));
    let (l, _) = pool_out(&mut p, 500, 128);
    assert!(l.iter().all(|&x| x == 0.5));
}

#[test]
fn all_notes_off_releases_and_all_sound_off_fades() {
    let held = dc(48_000, 0.5);
    let hit = dc(20_000, 0.25);
    let mut p = Pool::new(RATE, 4, DEFAULT);
    on(&mut p, 1, &held[..], &Note::DEFAULT, 0);
    on(
        &mut p,
        2,
        &hit[..],
        &Note {
            one_shot: true,
            ..Note::DEFAULT
        },
        0,
    );
    let (l, _) = pool_out(&mut p, 128, 128);
    assert_eq!(l[50], 0.75);

    p.all_notes_off();
    let (l, _) = pool_out(&mut p, 128, 128);
    assert_eq!(l[100], 0.25, "the one-shot plays on");
    assert!(!p.is_sounding(NoteId(1)));
    assert!(p.is_sounding(NoteId(2)));
    assert!(max_step(0.75, &l).0 <= 0.5 / 48.0 + 1e-6);

    p.all_sound_off();
    let (l, _) = pool_out(&mut p, 300, 128);
    assert!(l[240..].iter().all(|&x| x == 0.0));
    assert_eq!(p.active_voices(), 0);
    assert!(max_step(0.25, &l).0 <= 0.25 * 1.5 / 241.0 + 1e-6);
}

#[test]
fn capacity_is_clamped_to_1_through_256() {
    for (asked, got) in [(0, 1), (1, 1), (64, 64), (256, 256), (1_000, 256)] {
        let p: Pool<&[f32]> = Pool::new(RATE, asked, DEFAULT);
        assert_eq!(p.capacity(), got);
        assert_eq!(p.active_voices(), 0);
    }
}

#[test]
fn a_full_pool_refuses_until_collected() {
    let drops = counter();
    let data = leak(dc(1_000, 0.5));
    let mut p: Pool<Tracked> = Pool::new(RATE, 3, DEFAULT);
    let limit = (p.capacity() * (PARKING + 2)) as u64;
    for id in 0..limit {
        match p.note_on(NoteId(id), Tracked::mono(data, drops), &Note::DEFAULT, 0) {
            Ok(started) => assert!(started.is_started(), "note {id}"),
            Err(e) => panic!("note {id}: {e}"),
        }
    }
    let Err(rejected) = p.note_on(NoteId(limit), Tracked::mono(data, drops), &Note::DEFAULT, 0)
    else {
        panic!("note {limit} was accepted");
    };
    assert_eq!(rejected.error, SamplerError::ParkingFull);
    assert!(std::ptr::eq(rejected.source.left, data));
    assert_eq!(count(drops), 0);
    assert_eq!(p.active_voices(), 3);

    // Each voice holds 8 parked sources and one finished tail.
    assert_eq!(p.collect_finished(), 27);
    assert_eq!(count(drops), 27);
    assert_eq!(
        on(&mut p, limit, rejected.source, &Note::DEFAULT, 0),
        Allocation::Stolen(NoteId(27))
    );
    assert_eq!(p.collect_finished(), 1, "the stolen pending note");
    p.reset();
    assert_eq!(count(drops), 31, "reset drops the three that were active");
    assert_eq!(p.active_voices(), 0);
}

#[test]
fn processing_never_drops_a_source() {
    let drops = counter();
    let data = leak(dc(1_000, 0.5));
    let mut p: Pool<Tracked> = Pool::new(RATE, 4, DEFAULT);
    for id in 0..4 {
        on(&mut p, id, Tracked::mono(data, drops), &Note::DEFAULT, 0);
    }
    let _ = pool_out(&mut p, 5_000, 128);
    assert_eq!(p.active_voices(), 0);
    assert_eq!(count(drops), 0, "finished notes keep their sources");

    let mut moved = Vec::new();
    assert_eq!(p.drain_finished(|s| moved.push(s)), 4);
    assert_eq!(count(drops), 0, "drain moves, it does not drop");
    for id in 0..4 {
        on(
            &mut p,
            id,
            moved.pop().expect("a source"),
            &Note::DEFAULT,
            0,
        );
    }
    let _ = pool_out(&mut p, 5_000, 128);
    assert_eq!(count(drops), 0);
    assert_eq!(p.collect_finished(), 4);
    assert_eq!(count(drops), 4);
}

#[test]
fn output_errors_change_nothing() {
    let mut p: Pool<&[f32]> = Pool::new(RATE, 2, DEFAULT);
    let mut one = [1.0f32; 8];
    let (mut a, mut b) = ([1.0f32; 8], [1.0f32; 7]);
    assert_eq!(
        p.process(&mut [&mut one[..]]),
        Err(SamplerError::ChannelCount {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        p.process(&mut [&mut a[..], &mut b[..]]),
        Err(SamplerError::UnevenLengths)
    );
    assert!(one.iter().chain(&a).chain(&b).all(|&x| x == 1.0));
}
