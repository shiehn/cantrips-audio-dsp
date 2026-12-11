//! Block-size independence: the same calls at the same frames give the same
//! output for block sizes 1, 7, 128 and 1000, with 0-frame blocks mixed in.
//!
//! Outputs are compared bit for bit, except that +0.0 and −0.0 count as
//! equal. This is the module doc's promise ("apart from the sign of exact
//! zeros").

mod sampler_util;

use cantrips::sampler::{
    CrossfadeShape, Envelope, Interpolation, Loop, LoopMode, Note, NoteId, NoteOn, Pool, Region,
    SamplerConfig, Source, Voice,
};
use sampler_util::{RATE, noise, on, sine, start};

const BLOCKS: [usize; 3] = [7, 128, 1_000];

/// A sound of one or two channels with an optional rate.
struct Snd {
    chans: Vec<Vec<f32>>,
    rate: Option<f64>,
}

impl Source for Snd {
    fn channel_count(&self) -> usize {
        self.chans.len()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.chans.get(index).map(Vec::as_slice)
    }
    fn rate(&self) -> Option<f64> {
        self.rate
    }
}

/// Renders `frames` frames in blocks of `block`, with a 0-frame block
/// before every third block.
fn render_blocks(
    frames: usize,
    block: usize,
    mut f: impl FnMut(&mut [f32], &mut [f32]),
) -> (Vec<f32>, Vec<f32>) {
    let (mut l, mut r) = (vec![0.0f32; frames], vec![0.0f32; frames]);
    let (mut e0, mut e1) = ([0.0f32; 0], [0.0f32; 0]);
    for (k, (lc, rc)) in l.chunks_mut(block).zip(r.chunks_mut(block)).enumerate() {
        if k % 3 == 0 {
            f(&mut e0[..], &mut e1[..]);
        }
        f(lc, rc);
    }
    (l, r)
}

/// Asserts equal bits, with ±0 counted as equal.
fn assert_same(a: &(Vec<f32>, Vec<f32>), b: &(Vec<f32>, Vec<f32>), what: &str) {
    for (ch, (x, y)) in [(&a.0, &b.0), (&a.1, &b.1)].into_iter().enumerate() {
        assert_eq!(x.len(), y.len());
        for (n, (p, q)) in x.iter().zip(y).enumerate() {
            assert!(
                p.to_bits() == q.to_bits() || (*p == 0.0 && *q == 0.0),
                "{what}: channel {ch}, frame {n}: {p} vs {q}"
            );
        }
    }
}

fn busy(out: &(Vec<f32>, Vec<f32>)) -> bool {
    out.0.iter().chain(&out.1).any(|x| x.abs() > 0.05)
}

fn stereo_sound() -> Snd {
    Snd {
        chans: vec![noise(80_000, 0.4, 1), sine(80_000, 0.013, 0.4, 0.3)],
        rate: Some(44_100.0),
    }
}

#[test]
fn a_voice_does_not_depend_on_block_size() {
    const TOTAL: usize = 40_000;
    let sound = stereo_sound();
    let base = Note {
        key: 63.5,
        cents: 7.0,
        velocity: 0.8,
        gain: 1.5,
        pan: 0.3,
        region: Region {
            start: 500,
            end: Some(50_000),
        },
        envelope: Envelope {
            attack_ms: 12.0,
            hold_ms: 3.0,
            decay_ms: 40.0,
            sustain: 0.6,
            release_ms: 80.0,
        },
        looping: Some(Loop {
            start: 5_000,
            end: 9_000,
            crossfade: 400,
            shape: CrossfadeShape::EqualPower,
            mode: LoopMode::WhileHeld,
        }),
        ..Note::DEFAULT
    };
    for interpolation in [Interpolation::Sinc, Interpolation::Linear] {
        let note = Note {
            interpolation,
            ..base
        };
        let run = |block: usize| {
            let mut v = Voice::new(RATE, SamplerConfig::DEFAULT);
            start(&mut v, &sound, &note, 1_234); // carried over many blocks
            v.set_bend(-7.0, 300.0); // glides in sounding time
            v.release(25_000); // carried, and inside the loop
            render_blocks(TOTAL, block, |l, r| {
                v.process(&mut [l, r]).expect("process")
            })
        };
        let reference = run(1);
        assert!(
            busy(&reference),
            "{interpolation:?}: the reference is silent"
        );
        for block in BLOCKS {
            assert_same(
                &reference,
                &run(block),
                &format!("{interpolation:?}, block {block}"),
            );
        }
    }
}

#[test]
fn retriggers_and_fades_do_not_depend_on_block_size() {
    const TOTAL: usize = 12_000;
    let sound = stereo_sound();
    let mono = Snd {
        chans: vec![sine(30_000, 0.02, 0.5, 0.0)],
        rate: None,
    };
    let run = |block: usize| {
        let mut v: Voice<&Snd> = Voice::new(RATE, SamplerConfig::DEFAULT);
        start(
            &mut v,
            &sound,
            &Note {
                key: 58.0,
                ..Note::DEFAULT
            },
            100,
        );
        // Replaces the first note at frame 5_000, which then fades.
        let second = Note {
            key: 70.0,
            interpolation: Interpolation::Linear,
            ..Note::DEFAULT
        };
        start(&mut v, &mono, &second, 5_000);
        v.fade_out(9_000);
        render_blocks(TOTAL, block, |l, r| v.mix(&mut [l, r]).expect("mix"))
    };
    let reference = run(1);
    assert!(busy(&reference));
    for block in BLOCKS {
        assert_same(&reference, &run(block), &format!("block {block}"));
    }
}

#[test]
fn a_fade_by_id_does_not_depend_on_block_size() {
    const TOTAL: usize = 4_096;
    let sound = stereo_sound();
    let note = Note {
        key: 64.0,
        ..Note::DEFAULT
    };
    let one_shot = Note {
        one_shot: true,
        ..note
    };
    let run = |block: usize| {
        let mut pool: Pool<&Snd> = Pool::new(RATE, 4, SamplerConfig::DEFAULT);
        on(&mut pool, 1, &sound, &note, 0);
        on(&mut pool, 2, &sound, &one_shot, 90);
        on(&mut pool, 3, &sound, &one_shot, 0);
        // Carried over many blocks.
        assert!(pool.fade_out(NoteId(1), 1_500));
        assert!(pool.fade_out(NoteId(2), 700));
        let mut now = 0;
        render_blocks(TOTAL, block, |l, r| {
            if now == 1_024 && !l.is_empty() {
                assert!(pool.fade_out(NoteId(3), 300));
            }
            now += l.len();
            pool.process(&mut [l, r]).expect("process")
        })
    };
    let reference = run(1);
    assert!(busy(&reference), "the reference is silent");
    assert!(reference.0[1_740..].iter().all(|&x| x == 0.0));
    for block in [64, 512] {
        assert_same(&reference, &run(block), &format!("fade, block {block}"));
    }
}

/// A pool call made at a fixed frame.
#[derive(Clone, Copy)]
enum Ev {
    On {
        id: u64,
        sound: usize,
        note: Note,
        offset: usize,
    },
    Off {
        id: u64,
        offset: usize,
    },
    Bend {
        id: u64,
        semitones: f32,
        glide_ms: f32,
    },
    AllNotesOff,
    AllSoundOff,
}

fn apply<'a>(pool: &mut Pool<&'a Snd>, sounds: &'a [Snd], ev: &Ev) {
    match *ev {
        Ev::On {
            id,
            sound,
            ref note,
            offset,
        } => match pool.note_on(NoteId(id), &sounds[sound], note, offset) {
            Ok(NoteOn::Started(_) | NoteOn::Silent(_)) => {}
            Err(e) => panic!("note {id}: {e}"),
        },
        Ev::Off { id, offset } => {
            let _ = pool.note_off(NoteId(id), offset);
        }
        Ev::Bend {
            id,
            semitones,
            glide_ms,
        } => {
            let _ = pool.set_bend(NoteId(id), semitones, glide_ms);
        }
        Ev::AllNotesOff => pool.all_notes_off(),
        Ev::AllSoundOff => pool.all_sound_off(),
    }
}

const POOL_TOTAL: usize = 30_000;

/// Plays the events in blocks of at most `block`, splitting blocks only at
/// event frames, with 0-frame blocks mixed in.
fn run_pool(sounds: &[Snd], events: &[(usize, Ev)], block: usize) -> (Vec<f32>, Vec<f32>) {
    let mut pool: Pool<&Snd> = Pool::new(RATE, 4, SamplerConfig::DEFAULT);
    let (mut l, mut r) = (vec![0.0f32; POOL_TOTAL], vec![0.0f32; POOL_TOTAL]);
    let (mut e0, mut e1) = ([0.0f32; 0], [0.0f32; 0]);
    let (mut now, mut next, mut blocks) = (0usize, 0usize, 0usize);
    while now < POOL_TOTAL {
        while next < events.len() && events[next].0 == now {
            apply(&mut pool, sounds, &events[next].1);
            next += 1;
        }
        let limit = events.get(next).map_or(POOL_TOTAL, |e| e.0.min(POOL_TOTAL));
        let end = (now + block).min(limit);
        if blocks % 3 == 0 {
            pool.process(&mut [&mut e0[..], &mut e1[..]])
                .expect("empty block");
        }
        pool.process(&mut [&mut l[now..end], &mut r[now..end]])
            .expect("process");
        blocks += 1;
        now = end;
    }
    (l, r)
}

#[test]
fn a_pool_does_not_depend_on_block_size() {
    let sounds = vec![
        stereo_sound(),
        Snd {
            chans: vec![sine(30_000, 0.02, 0.5, 0.0)],
            rate: None,
        },
        Snd {
            chans: vec![noise(40_000, 0.3, 2)],
            rate: Some(96_000.0),
        },
    ];
    let looped = Note {
        key: 62.0,
        region: Region {
            start: 300,
            end: Some(70_000),
        },
        looping: Some(Loop {
            start: 10_000,
            end: 13_000,
            crossfade: 500,
            shape: CrossfadeShape::EqualGain,
            mode: LoopMode::Always,
        }),
        envelope: Envelope {
            attack_ms: 4.0,
            hold_ms: 0.0,
            decay_ms: 60.0,
            sustain: 0.7,
            release_ms: 120.0,
        },
        ..Note::DEFAULT
    };
    let plucked = Note {
        key: 55.0,
        interpolation: Interpolation::Linear,
        pan: -0.6,
        envelope: Envelope {
            release_ms: 50.0,
            ..Envelope::GATE
        },
        ..Note::DEFAULT
    };
    let hat = Note {
        key: 66.0,
        cents: -20.0,
        choke: Some(1),
        one_shot: true,
        velocity: 0.6,
        ..Note::DEFAULT
    };
    let silent = Note {
        velocity: 0.0,
        ..Note::DEFAULT
    };
    let on = |id, sound, note, offset| Ev::On {
        id,
        sound,
        note,
        offset,
    };
    let events = [
        (0, on(1, 0, looped, 0)),
        (0, on(2, 1, plucked, 333)),
        (0, on(3, 2, hat, 1_500)),
        (
            0,
            Ev::Off {
                id: 2,
                offset: 4_000,
            },
        ), // carried over many blocks
        (
            0,
            Ev::Bend {
                id: 1,
                semitones: 5.0,
                glide_ms: 200.0,
            },
        ),
        (
            2_000,
            on(
                4,
                1,
                Note {
                    one_shot: true,
                    ..plucked
                },
                10,
            ),
        ),
        (2_000, on(5, 0, looped, 2_500)), // steals the oldest held note
        (3_000, on(6, 2, hat, 77)),       // chokes note 3
        (3_000, on(2, 0, plucked, 900)),  // a duplicate id
        (
            5_000,
            Ev::Bend {
                id: 5,
                semitones: -12.0,
                glide_ms: 0.0,
            },
        ),
        (7_000, Ev::AllNotesOff),
        (9_000, on(7, 1, silent, 0)),
        (9_000, on(8, 1, plucked, 40)),
        (12_000, Ev::AllSoundOff),
        (12_500, on(9, 0, looped, 3_000)),
        (
            20_000,
            Ev::Off {
                id: 9,
                offset: 1_000,
            },
        ),
    ];
    let reference = run_pool(&sounds, &events, 1);
    assert!(busy(&reference), "the reference is silent");
    for block in BLOCKS {
        assert_same(
            &reference,
            &run_pool(&sounds, &events, block),
            &format!("pool, block {block}"),
        );
    }
}
