//! The `Source` trait: planar `f32` audio a voice can read.

use std::rc::Rc;
use std::sync::Arc;

/// Planar `f32` audio a voice can read.
///
/// Every method is called on the audio thread. None may allocate, lock or
/// block. Only sources with 1 or 2 channels are playable.
pub trait Source {
    /// The number of channels.
    fn channel_count(&self) -> usize;

    /// The samples of one channel, or `None` if `index` is out of range.
    fn channel(&self, index: usize) -> Option<&[f32]>;

    /// The length in frames. The default is the shortest channel.
    ///
    /// A voice never reads past the end of a channel slice, whatever this
    /// returns.
    fn frames(&self) -> usize {
        (0..self.channel_count())
            .map(|i| self.channel(i).map_or(0, <[f32]>::len))
            .min()
            .unwrap_or(0)
    }

    /// The sample rate in Hz.
    ///
    /// `None` means the same rate as the output. Values are clamped to
    /// 8 000–192 000, and a value that is not finite counts as `None`.
    fn rate(&self) -> Option<f64> {
        None
    }
}

impl Source for [f32] {
    fn channel_count(&self) -> usize {
        1
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (index == 0).then_some(self)
    }
    fn frames(&self) -> usize {
        self.len()
    }
}

impl Source for Vec<f32> {
    fn channel_count(&self) -> usize {
        1
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (index == 0).then_some(self.as_slice())
    }
    fn frames(&self) -> usize {
        self.len()
    }
}

impl<T: AsRef<[f32]>> Source for [T; 1] {
    fn channel_count(&self) -> usize {
        1
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.get(index).map(AsRef::as_ref)
    }
}

impl<T: AsRef<[f32]>> Source for [T; 2] {
    fn channel_count(&self) -> usize {
        2
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.get(index).map(AsRef::as_ref)
    }
}

impl<T: Source + ?Sized> Source for &T {
    fn channel_count(&self) -> usize {
        (**self).channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (**self).channel(index)
    }
    fn frames(&self) -> usize {
        (**self).frames()
    }
    fn rate(&self) -> Option<f64> {
        (**self).rate()
    }
}

impl<T: Source + ?Sized> Source for Box<T> {
    fn channel_count(&self) -> usize {
        (**self).channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (**self).channel(index)
    }
    fn frames(&self) -> usize {
        (**self).frames()
    }
    fn rate(&self) -> Option<f64> {
        (**self).rate()
    }
}

impl<T: Source + ?Sized> Source for Rc<T> {
    fn channel_count(&self) -> usize {
        (**self).channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (**self).channel(index)
    }
    fn frames(&self) -> usize {
        (**self).frames()
    }
    fn rate(&self) -> Option<f64> {
        (**self).rate()
    }
}

impl<T: Source + ?Sized> Source for Arc<T> {
    fn channel_count(&self) -> usize {
        (**self).channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        (**self).channel(index)
    }
    fn frames(&self) -> usize {
        (**self).frames()
    }
    fn rate(&self) -> Option<f64> {
        (**self).rate()
    }
}

/// Gives any source an explicit sample rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WithRate<S> {
    /// The wrapped source.
    pub source: S,
    /// Its sample rate in Hz.
    pub rate: f64,
}

impl<S: Source> Source for WithRate<S> {
    fn channel_count(&self) -> usize {
        self.source.channel_count()
    }
    fn channel(&self, index: usize) -> Option<&[f32]> {
        self.source.channel(index)
    }
    fn frames(&self) -> usize {
        self.source.frames()
    }
    fn rate(&self) -> Option<f64> {
        Some(self.rate)
    }
}
