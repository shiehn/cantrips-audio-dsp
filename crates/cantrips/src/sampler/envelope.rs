//! The AHDSR envelope with a slew limit, run in f64 a stage at a time.

use super::note::Envelope;

/// Rounds milliseconds at `rate` to whole frames.
pub(crate) fn ms_to_frames(ms: f32, rate: f64) -> u64 {
    let x = f64::from(ms) * rate / 1000.0;
    if x > 0.0 { (x + 0.5) as u64 } else { 0 }
}

/// An envelope converted to frames, with its coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EnvParams {
    attack: u64,
    attack_inv: f64,
    hold: u64,
    decay: u64,
    decay_coef: f64,
    sustain: f64,
    release: u64,
    release_coef: f64,
    slew: f64,
}

impl EnvParams {
    pub(crate) const SILENT: EnvParams = EnvParams {
        attack: 0,
        attack_inv: 0.0,
        hold: 0,
        decay: 0,
        decay_coef: 0.0,
        sustain: 0.0,
        release: 0,
        release_coef: 0.0,
        slew: f64::INFINITY,
    };

    /// Converts a sanitized envelope. Calls `exp10` at most twice. Not for
    /// every frame.
    pub(crate) fn new(env: &Envelope, rate: f64, min_ramp_ms: f32) -> EnvParams {
        let attack = ms_to_frames(env.attack_ms, rate);
        let decay = ms_to_frames(env.decay_ms, rate);
        let release = ms_to_frames(env.release_ms, rate);
        let ramp = ms_to_frames(min_ramp_ms, rate);
        let coef = |n: u64| {
            if n > 0 {
                crate::math::exp10(-4.0 / n as f64)
            } else {
                0.0
            }
        };
        EnvParams {
            attack,
            attack_inv: if attack > 0 { 1.0 / attack as f64 } else { 0.0 },
            hold: ms_to_frames(env.hold_ms, rate),
            decay,
            decay_coef: coef(decay),
            sustain: f64::from(env.sustain),
            release,
            release_coef: coef(release),
            slew: if ramp > 0 {
                1.0 / ramp as f64
            } else {
                f64::INFINITY
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Attack,
    Hold,
    Decay,
    Sustain,
    Release,
    Done,
}

/// A running envelope.
///
/// `target` is the level the stage asks for in the coming frame. `out` is
/// that level after the slew limit, and is what the frame gets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Env {
    p: EnvParams,
    stage: Stage,
    left: u64,
    count: u64,
    target: f64,
    out: f64,
    first: bool,
}

impl Env {
    /// A finished, silent envelope.
    pub(crate) const IDLE: Env = Env {
        p: EnvParams::SILENT,
        stage: Stage::Done,
        left: 0,
        count: 0,
        target: 0.0,
        out: 0.0,
        first: false,
    };

    /// Starts a note. The first frame gets the first attack level, or 1 if
    /// the attack is 0.
    pub(crate) fn start(p: EnvParams) -> Env {
        let mut e = Env {
            p,
            stage: Stage::Attack,
            left: 0,
            count: 1,
            target: 0.0,
            out: 0.0,
            first: true,
        };
        if p.attack <= 1 {
            e.after_attack();
        } else {
            e.target = p.attack_inv;
        }
        e
    }

    fn after_attack(&mut self) {
        self.target = 1.0;
        if self.p.hold > 0 {
            self.stage = Stage::Hold;
            self.left = self.p.hold;
        } else {
            self.enter_decay();
        }
    }

    fn enter_decay(&mut self) {
        if self.p.decay == 0 || self.p.sustain >= 1.0 {
            self.stage = Stage::Sustain;
            self.target = self.p.sustain;
        } else {
            self.stage = Stage::Decay;
            self.left = self.p.decay;
            self.target = self.p.sustain + (self.target - self.p.sustain) * self.p.decay_coef;
        }
    }

    /// Starts the release from the current level.
    pub(crate) fn release(&mut self) {
        if matches!(self.stage, Stage::Release | Stage::Done) {
            return;
        }
        if self.p.release == 0 {
            self.target = 0.0;
            self.stage = Stage::Done;
        } else {
            self.stage = Stage::Release;
            self.left = self.p.release;
            self.target = self.out * self.p.release_coef;
        }
    }

    /// The level of the last frame.
    pub(crate) fn level(&self) -> f64 {
        self.out
    }

    /// Whether the release has started.
    pub(crate) fn released(&self) -> bool {
        matches!(self.stage, Stage::Release | Stage::Done)
    }

    /// Whether the envelope can make no more sound.
    pub(crate) fn finished(&self) -> bool {
        !self.first
            && self.out == 0.0
            && self.target == 0.0
            && (self.stage == Stage::Done
                || (self.stage == Stage::Sustain && self.p.sustain == 0.0))
    }

    /// Whether every coming frame has the level `out`.
    #[inline(always)]
    fn steady(&self) -> bool {
        !self.first && self.out == self.target && matches!(self.stage, Stage::Sustain | Stage::Done)
    }

    /// The target after the slew limit.
    #[inline(always)]
    fn slewed(&self) -> f64 {
        self.target
            .max(self.out - self.p.slew)
            .min(self.out + self.p.slew)
    }

    /// One frame, with every stage change.
    fn tick(&mut self) -> f64 {
        self.out = if self.first {
            self.first = false;
            self.target
        } else {
            self.slewed()
        };
        match self.stage {
            Stage::Attack => {
                self.count += 1;
                if self.count >= self.p.attack {
                    self.after_attack();
                } else {
                    self.target = self.count as f64 * self.p.attack_inv;
                }
            }
            Stage::Hold => {
                self.left = self.left.saturating_sub(1);
                if self.left == 0 {
                    self.enter_decay();
                }
            }
            Stage::Decay => {
                self.left = self.left.saturating_sub(1);
                if self.left == 0 {
                    self.target = self.p.sustain;
                    self.stage = Stage::Sustain;
                } else {
                    self.target =
                        self.p.sustain + (self.target - self.p.sustain) * self.p.decay_coef;
                }
            }
            Stage::Release => {
                self.left = self.left.saturating_sub(1);
                if self.left == 0 {
                    self.target = 0.0;
                    self.stage = Stage::Done;
                } else {
                    self.target *= self.p.release_coef;
                }
            }
            Stage::Sustain | Stage::Done => {}
        }
        self.out
    }

    /// Frames from now that stay inside the current stage, with no stage
    /// change. `tick` handles the frame that changes stage.
    fn quiet_frames(&self) -> u64 {
        if self.first {
            return 0;
        }
        match self.stage {
            Stage::Attack => self.p.attack.saturating_sub(self.count + 1),
            Stage::Hold | Stage::Decay | Stage::Release => self.left.saturating_sub(1),
            Stage::Sustain | Stage::Done => 0,
        }
    }

    /// Frames with no stage change, in one tight loop per stage. The
    /// arithmetic is that of `tick`, frame by frame.
    fn run_stage(&mut self, span: &mut [f32]) {
        let n = span.len() as u64;
        match self.stage {
            Stage::Attack => {
                let inv = self.p.attack_inv;
                for v in span.iter_mut() {
                    self.out = self.slewed();
                    *v = self.out as f32;
                    self.count += 1;
                    self.target = self.count as f64 * inv;
                }
            }
            Stage::Hold => {
                for v in span.iter_mut() {
                    self.out = self.slewed();
                    *v = self.out as f32;
                }
                self.left = self.left.saturating_sub(n);
            }
            Stage::Decay => {
                let (s, c) = (self.p.sustain, self.p.decay_coef);
                for v in span.iter_mut() {
                    self.out = self.slewed();
                    *v = self.out as f32;
                    self.target = s + (self.target - s) * c;
                }
                self.left = self.left.saturating_sub(n);
            }
            Stage::Release => {
                let c = self.p.release_coef;
                for v in span.iter_mut() {
                    self.out = self.slewed();
                    *v = self.out as f32;
                    self.target *= c;
                }
                self.left = self.left.saturating_sub(n);
            }
            Stage::Sustain | Stage::Done => {}
        }
    }

    /// The levels of the next `g.len()` frames.
    ///
    /// - **Steady.** If every level is the same from the first frame, returns
    ///   `Some(level)` and leaves `g` alone.
    /// - **Otherwise.** Writes every level into `g` and returns `None`.
    pub(crate) fn render(&mut self, g: &mut [f32]) -> Option<f32> {
        if self.steady() {
            return Some(self.out as f32);
        }
        let mut i = 0;
        while i < g.len() {
            if self.steady() {
                let v = self.out as f32;
                if let Some(rest) = g.get_mut(i..) {
                    rest.fill(v);
                }
                return None;
            }
            let n = self.quiet_frames().min((g.len() - i) as u64) as usize;
            if n == 0 {
                let v = self.tick() as f32;
                if let Some(slot) = g.get_mut(i) {
                    *slot = v;
                }
                i += 1;
            } else {
                if let Some(span) = g.get_mut(i..i + n) {
                    self.run_stage(span);
                }
                i += n;
            }
        }
        None
    }
}
