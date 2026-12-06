//! The brain front end: a word's window to one word vector, through spatial attention on the sensors' positions, a
//! subject layer, dilated convolutions and an attention pool over time.
//!
//! ```text
//! [N, C, T] -> shift, gain (training) -> SpatialAttention -> [N, D1, T] -> mix (1x1) -> SubjectLayer
//!   -> DilatedBlock x n -> [N, D2, T] -> 1x1 to 2 D2, GELU -> AttentivePool over T -> Linear -> [N, d_w]
//! ```
//!
//! The spatial attention follows Défossez et al. (2023): 2D positions in the unit square, `K` Fourier frequencies per
//! axis, sensors dropped within a radius of one point per window. The dilated blocks follow the same paper with a
//! layer norm across channels in place of batch norm, so evaluation never depends on a batch. The attention pool over
//! time and the per-word decoding follow d'Ascoli et al. (2025). The unknown subject slot is this project's own: it
//! lets a subject never seen in training be decoded, and under leave-one-subject-out it is close to having no subject
//! layer at all.

mod augment;
mod block;
mod spatial;

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Int, Tensor, TensorData};

pub use block::DilatedBlock;
pub use spatial::{SpatialAttention, fourier_features, positions_2d};

use crate::blocks::AttentivePool;
use crate::config::BrainConfig;
use crate::dropout::{DropCx, Mode};
use crate::precision::{float_dtype, lin, linear_layer, matmul};

/// The dropout sites the front end draws at: the spatial dropout's points, the subject dropout, the time shift and
/// the gains.
pub const BRAIN_SITES: u32 = 4;

/// `[N, D1, T] -> [N, D1, T]`: `x + delta[s] x`, `s` each window's subject slot; `delta` starts at zero, so every slot
/// starts as the identity.
///
/// A window's slot comes from its class through a table the run sets with [`set_subjects`](Self::set_subjects);
/// without one, or for a class past its end, the window takes the unknown slot (the last). In training a share of
/// the windows is sent through the unknown slot, so it learns to serve a subject it never saw.
#[derive(Module, Debug)]
pub struct SubjectLayer {
  /// `[S + 1, D1, D1]`: each slot's change from the identity.
  pub delta: Param<Tensor<3>>,
  /// `[K]`: each class's slot; a constant in no weight file.
  pub(crate) table: Option<Tensor<1, Int>>,
  /// The share of training windows sent through the unknown slot.
  pub(crate) dropout: f64,
  /// The site of the subject dropout's draws.
  pub(crate) site: u32,
}

impl SubjectLayer {
  /// A layer of `slots` slots (the unknown one last) over `width` channels, dropping to the unknown slot at `dropout`
  /// at `site`.
  #[must_use]
  pub fn new(slots: usize, width: usize, dropout: f64, site: u32, device: &Device) -> Self {
    Self {
      delta: Param::from_tensor(Tensor::zeros([slots, width, width], device)),
      table: None,
      dropout,
      site,
    }
  }

  /// The slots the layer holds, the unknown one included.
  #[must_use]
  pub fn slots(&self) -> usize {
    self.delta.lazy_shape()[0]
  }

  /// Sets each class's subject slot: `slots[class]`, any value at or past the known slots meaning the unknown slot.
  pub fn set_subjects(&mut self, slots: &[u32]) {
    let unknown = self.slots() - 1;
    let device = self.delta.val().device();

    #[expect(clippy::cast_possible_wrap, reason = "a slot count is far below 2^63")]
    let values: Vec<i64> = slots.iter().map(|&slot| (slot as usize).min(unknown) as i64).collect();

    self.table = Some(Tensor::from_data(
      TensorData::new(values.clone(), [values.len()]),
      &device,
    ));
  }

  /// `[N]`: the slot of each window of class `class` `[N]`, the subject dropout applied in training.
  fn slot_of(&self, class: &Tensor<1, Int>, cx: &DropCx<'_>) -> Tensor<1, Int> {
    let [windows] = class.dims();
    let device = class.device();

    #[expect(clippy::cast_possible_wrap, reason = "a slot count is far below 2^63")]
    let unknown = (self.slots() - 1) as i64;

    let Some(table) = &self.table else {
      return Tensor::full([windows], unknown, &device);
    };

    #[expect(clippy::cast_possible_wrap, reason = "a class count is far below 2^63")]
    let classes = table.dims()[0] as i64;
    let known = class.clone().lower_elem(classes);
    let slot = table
      .clone()
      .select(0, class.clone().clamp(0, (classes - 1).max(0)))
      .mask_fill(known.bool_not(), unknown);

    if cx.mode == Mode::Evaluate || self.dropout == 0.0 {
      return slot;
    }

    let dropped = augment::uniform(cx, self.site, 1)
      .reshape([windows])
      .lower_elem(self.dropout);

    slot.mask_fill(dropped, unknown)
  }

  /// `[N, D1, T]`: the layer over `x`, each window of class `class`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, class: &Tensor<1, Int>, cx: &DropCx<'_>) -> Tensor<3> {
    let dtype = float_dtype(&x);
    let delta = self.delta.val().cast(dtype).select(0, self.slot_of(class, cx));

    x.clone() + matmul(delta, x)
  }
}

/// `[N, C, T] -> [N, d_w]`: the word vector of each window.
#[derive(Module, Debug)]
pub struct BrainFrontend {
  /// The attention over the sensors.
  pub spatial: SpatialAttention,
  /// The 1x1 convolution after it, as a map across the virtual channels.
  pub(crate) mix: Linear,
  /// The subject layer, when on.
  pub(crate) subjects: Option<SubjectLayer>,
  /// The dilated blocks.
  pub(crate) blocks: Vec<DilatedBlock>,
  /// The 1x1 convolution to twice the blocks' width.
  pub(crate) out: Linear,
  /// The attention pool over time.
  pub(crate) pool: AttentivePool,
  /// The map to the word width.
  pub(crate) to_words: Linear,
  /// The largest training time shift, in samples.
  pub(crate) shift: usize,
  /// The largest training change of a channel's gain.
  pub(crate) gain: f64,
  /// The first of the [`BRAIN_SITES`] sites.
  pub(crate) site: u32,
}

impl BrainFrontend {
  /// The front end `config` describes over sensors at `xyz`, into a word width of `words`, its sites from `site`;
  /// every learned value zero (norm scales one) until [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(config: &BrainConfig, xyz: &[[f64; 3]], words: usize, site: u32, device: &Device) -> Self {
    let virtual_channels = config.virtual_channels as usize;
    let width = config.width as usize;
    let points = positions_2d(xyz);
    let blocks = (0..config.blocks)
      .map(|index| {
        let inputs = if index == 0 { virtual_channels } else { width };

        DilatedBlock::new(index, inputs, width, device)
      })
      .collect();

    Self {
      spatial: SpatialAttention::new(
        &points,
        config.fourier as usize,
        virtual_channels,
        config.spatial_dropout,
        site,
        device,
      ),
      mix: linear_layer(virtual_channels, virtual_channels, device),
      subjects: config.subject_layer.then(|| {
        SubjectLayer::new(
          config.slots(),
          virtual_channels,
          config.subject_dropout,
          site + 1,
          device,
        )
      }),
      blocks,
      out: linear_layer(width, 2 * width, device),
      pool: AttentivePool::new(2 * width, device),
      to_words: linear_layer(2 * width, words, device),
      shift: config.shift as usize,
      gain: config.gain,
      site,
    }
  }

  /// The subject layer, when on.
  #[must_use]
  pub const fn subjects(&self) -> Option<&SubjectLayer> {
    self.subjects.as_ref()
  }

  /// The subject layer, when on, to change.
  pub const fn subjects_mut(&mut self) -> Option<&mut SubjectLayer> {
    self.subjects.as_mut()
  }

  /// Sets each class's subject slot (see [`SubjectLayer::set_subjects`]); nothing without a subject layer.
  pub fn set_subjects(&mut self, slots: &[u32]) {
    if let Some(layer) = &mut self.subjects {
      layer.set_subjects(slots);
    }
  }

  /// `[N, d_w]`: the word vector of each window of `x` `[N, C, T]` of class `class` `[N]`; the windows are the rows
  /// of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, class: &Tensor<1, Int>, cx: &DropCx<'_>) -> Tensor<2> {
    let x = if cx.mode == Mode::Train {
      let x = if self.shift > 0 {
        augment::shift(x, self.shift, cx, self.site + 2)
      } else {
        x
      };

      if self.gain > 0.0 {
        augment::gain(x, self.gain, cx, self.site + 3)
      } else {
        x
      }
    } else {
      x
    };

    let h = self.spatial.forward(x, cx);
    let h = lin(&self.mix, h.swap_dims(1, 2)).swap_dims(1, 2);
    let h = match &self.subjects {
      Some(layer) => layer.forward(h, class, cx),
      None => h,
    };
    let h = self.blocks.iter().fold(h, |h, block| block.forward(h));
    let h = gelu(lin(&self.out, h.swap_dims(1, 2)));
    let [windows, samples, _] = h.dims();
    // Every sample of a window counts: an additive mask of zeros.
    let all = Tensor::<4>::zeros([windows, 1, 1, samples], &h.device());

    lin(&self.to_words, self.pool.forward(h, &all))
  }
}
