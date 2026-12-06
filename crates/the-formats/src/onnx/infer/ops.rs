//! The inference rule of each operator: the output types and shapes from the inputs', or why they disagree.

use super::{BOOL, Ctx, INT64, MAX_RANK, Out, Ty, same_elem, shapes};
use crate::onnx::{Dim, OpType};

/// The outputs of the node in `c`.
pub(super) fn infer(op: OpType, c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  match op {
    OpType::Identity => {
      c.arity(1, 1)?;
      Ok(vec![(c.input(0)?.clone(), c.value(0).map(<[Dim]>::to_vec))])
    }
    OpType::Neg | OpType::Sqrt | OpType::Sin | OpType::Cos => {
      c.arity(1, 1)?;
      Ok(vec![(c.input(0)?.clone(), None)])
    }
    OpType::Gelu => {
      c.arity(1, 1)?;
      if let Some(mode) = c.str_attr("approximate")?
        && mode != "none"
        && mode != "tanh"
      {
        return Err(format!("`approximate` is `{mode}`, not `none` or `tanh`"));
      }

      Ok(vec![(c.input(0)?.clone(), None)])
    }
    OpType::Softmax => {
      c.arity(1, 1)?;
      let x = c.input(0)?;
      if let Some(dims) = &x.dims {
        axis(c.int("axis", -1)?, dims.len())?;
      }

      Ok(vec![(x.clone(), None)])
    }
    OpType::Cast => {
      c.arity(1, 1)?;
      let to = c.int("to", 0)?;
      if to == 0 {
        return Err("`to` is required".into());
      }

      let values = if to == INT64 {
        c.value(0).map(<[Dim]>::to_vec)
      } else {
        None
      };
      Ok(vec![(
        Ty {
          elem: to,
          dims: c.input(0)?.dims.clone(),
        },
        values,
      )])
    }
    OpType::Add | OpType::Sub | OpType::Mul | OpType::Div | OpType::Less => {
      c.arity(2, 2)?;
      let (a, b) = (c.input(0)?, c.input(1)?);
      same_elem(a, b)?;
      let elem = if op == OpType::Less { BOOL } else { a.elem.max(b.elem) };

      Ok(vec![(
        Ty {
          elem,
          dims: broadcast(&[a, b])?,
        },
        None,
      )])
    }
    OpType::Where => {
      c.arity(3, 3)?;
      let (condition, a, b) = (c.input(0)?, c.input(1)?, c.input(2)?);
      if condition.elem != 0 && condition.elem != BOOL {
        return Err("the condition is not bool".into());
      }

      same_elem(a, b)?;
      Ok(vec![(
        Ty {
          elem: a.elem.max(b.elem),
          dims: broadcast(&[condition, a, b])?,
        },
        None,
      )])
    }
    OpType::MatMul => matmul(c),
    OpType::Conv => conv(c),
    OpType::LayerNormalization => layer_norm(c),
    OpType::Gather => gather(c),
    OpType::Reshape => reshape(c),
    OpType::Transpose => transpose(c),
    OpType::Concat => shapes::concat(c),
    OpType::Split => shapes::split(c),
    OpType::Squeeze => shapes::squeeze(c),
    OpType::Unsqueeze => shapes::unsqueeze(c),
    OpType::Shape => shapes::shape(c),
    OpType::Range => shapes::range(c),
    OpType::ReduceSum => shapes::reduce_sum(c),
  }
}

/// `axis` normalised against `rank` (a negative axis counts from the end).
pub(super) fn axis(axis: i64, rank: usize) -> Result<usize, String> {
  let rank = i64::try_from(rank).unwrap_or(i64::MAX);
  let normal = if axis < 0 { axis + rank } else { axis };
  if !(0..rank).contains(&normal) {
    return Err(format!("axis {axis} is out of range for rank {rank}"));
  }

  Ok(usize::try_from(normal).unwrap_or(0))
}

/// The broadcast of two dimensions, or why they cannot broadcast.
fn broadcast_dim(a: &Dim, b: &Dim) -> Result<Dim, String> {
  Ok(match (a, b) {
    _ if a == b => a.clone(),
    (Dim::Fixed(1), other) | (other, Dim::Fixed(1)) => other.clone(),
    (Dim::Fixed(x), Dim::Fixed(y)) => return Err(format!("dimensions {x} and {y} do not broadcast")),
    (Dim::Fixed(n), _) | (_, Dim::Fixed(n)) => Dim::Fixed(*n),
    _ => Dim::Unknown,
  })
}

/// The multidirectional broadcast of several shapes; `None` when a rank is unknown.
fn broadcast(types: &[&Ty]) -> Result<Option<Vec<Dim>>, String> {
  let Some(shapes) = types.iter().map(|ty| ty.dims.as_ref()).collect::<Option<Vec<_>>>() else {
    return Ok(None);
  };
  let rank = shapes.iter().map(|dims| dims.len()).max().unwrap_or(0);

  let mut out = vec![Dim::Fixed(1); rank];
  for dims in shapes {
    let offset = rank - dims.len();
    for (index, dim) in dims.iter().enumerate() {
      out[offset + index] = broadcast_dim(&out[offset + index], dim)?;
    }
  }

  Ok(Some(out))
}

/// `MatMul`, with numpy's rules for 1-D operands and broadcast batch dimensions.
fn matmul(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 2)?;
  let (a, b) = (c.input(0)?, c.input(1)?);
  same_elem(a, b)?;
  let elem = a.elem.max(b.elem);
  let (Some(a_dims), Some(b_dims)) = (&a.dims, &b.dims) else {
    return Ok(vec![(Ty { elem, dims: None }, None)]);
  };
  if a_dims.is_empty() || b_dims.is_empty() {
    return Err("an operand is a scalar".into());
  }

  let mut left = a_dims.clone();
  let mut right = b_dims.clone();
  if left.len() == 1 {
    left.insert(0, Dim::Fixed(1));
  }

  if right.len() == 1 {
    right.push(Dim::Fixed(1));
  }

  let (rows, inner) = (&left[left.len() - 2], &left[left.len() - 1]);
  let (inner_right, columns) = (&right[right.len() - 2], &right[right.len() - 1]);
  if let (Dim::Fixed(one), Dim::Fixed(other)) = (inner, inner_right)
    && one != other
  {
    return Err(format!("inner dimensions {one} and {other} differ"));
  }

  let batch_a = Ty {
    elem,
    dims: Some(left[..left.len() - 2].to_vec()),
  };
  let batch_b = Ty {
    elem,
    dims: Some(right[..right.len() - 2].to_vec()),
  };
  let mut dims = broadcast(&[&batch_a, &batch_b])?.unwrap_or_default();
  if a_dims.len() > 1 {
    dims.push(rows.clone());
  }

  if b_dims.len() > 1 {
    dims.push(columns.clone());
  }

  Ok(vec![(Ty::new(elem, dims), None)])
}

/// `Conv` with explicit pads (`auto_pad` other than `NOTSET` is not inferred).
fn conv(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 3)?;
  let (x, w) = (c.input(0)?, c.input(1)?);
  same_elem(x, w)?;
  if c.str_attr("auto_pad")?.is_some_and(|pad| pad != "NOTSET") {
    return Err("only explicit `pads` are supported, not `auto_pad`".into());
  }

  let (Some(x_dims), Some(w_dims)) = (&x.dims, &w.dims) else {
    return Ok(vec![(
      Ty {
        elem: x.elem,
        dims: None,
      },
      None,
    )]);
  };
  if x_dims.len() < 3 || w_dims.len() != x_dims.len() {
    return Err(format!(
      "input rank {} and weight rank {} do not make a convolution",
      x_dims.len(),
      w_dims.len()
    ));
  }

  let spatial = x_dims.len() - 2;
  let group = c.int("group", 1)?;
  if let (Dim::Fixed(channels), Dim::Fixed(per_group)) = (&x_dims[1], &w_dims[1])
    && per_group.checked_mul(group) != Some(*channels)
  {
    return Err(format!(
      "{channels} input channels, but the weight takes {per_group} per group of {group}"
    ));
  }

  let kernel = match c.ints_attr("kernel_shape")? {
    Some(kernel) => kernel.into_iter().map(Dim::Fixed).collect(),
    None => w_dims[2..].to_vec(),
  };
  let strides = c.ints_attr("strides")?.unwrap_or_else(|| vec![1; spatial]);
  let dilations = c.ints_attr("dilations")?.unwrap_or_else(|| vec![1; spatial]);
  let pads = c.ints_attr("pads")?.unwrap_or_else(|| vec![0; 2 * spatial]);
  if kernel.len() != spatial || strides.len() != spatial || dilations.len() != spatial || pads.len() != 2 * spatial {
    return Err(format!(
      "`kernel_shape`, `strides`, `dilations` or `pads` does not fit {spatial} spatial axes"
    ));
  }

  let mut dims = vec![x_dims[0].clone(), w_dims[0].clone()];
  for axis in 0..spatial {
    let overflow = || format!("the pads, kernel or dilation of spatial axis {axis} overflow");
    let padding = Some(pads[axis].checked_add(pads[axis + spatial]).ok_or_else(overflow)?);
    let reach = match &kernel[axis] {
      Dim::Fixed(k) => Some(
        k.checked_sub(1)
          .and_then(|span| dilations[axis].checked_mul(span))
          .ok_or_else(overflow)?,
      ),
      _ => None,
    };
    let size = match (&x_dims[axis + 2], padding, reach) {
      (Dim::Fixed(size), Some(padding), Some(reach)) => {
        // (size + padding - reach - 1) / stride + 1, with every step checked.
        let out = size
          .checked_add(padding)
          .and_then(|padded| padded.checked_sub(reach))
          .and_then(|room| room.checked_sub(1))
          .and_then(|room| room.checked_div(strides[axis].max(1)))
          .and_then(|steps| steps.checked_add(1));
        match out {
          Some(out) if out >= 1 => Dim::Fixed(out),
          _ => return Err(format!("spatial axis {axis} of size {size} does not fit the kernel")),
        }
      }
      (named, Some(padding), Some(reach)) if strides[axis] == 1 && padding == reach => named.clone(),
      _ => Dim::Unknown,
    };
    dims.push(size);
  }

  Ok(vec![(Ty::new(x.elem, dims), None)])
}

/// `LayerNormalization`: the output has the input's type; the optional mean and inverse deviation keep the axes
/// before `axis` and are 1 after.
fn layer_norm(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 3)?;
  let x = c.input(0)?;
  same_elem(x, c.input(1)?)?;
  if !(1..=3).contains(&c.outputs()) {
    return Err(format!("{} outputs; the operator defines 1 to 3", c.outputs()));
  }

  let mut outs = vec![(x.clone(), None)];
  let stats = match &x.dims {
    Some(dims) => {
      let from = axis(c.int("axis", -1)?, dims.len())?;
      let mut kept = dims[..from].to_vec();
      kept.resize(dims.len(), Dim::Fixed(1));
      Ty::new(x.elem, kept)
    }
    None => x.clone(),
  };
  outs.extend((1..c.outputs()).map(|_| (stats.clone(), None)));

  Ok(outs)
}

/// `Gather` along `axis`; known values are gathered too.
fn gather(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 2)?;
  let (data, indices) = (c.input(0)?, c.input(1)?);
  let (Some(data_dims), Some(index_dims)) = (&data.dims, &indices.dims) else {
    return Ok(vec![(
      Ty {
        elem: data.elem,
        dims: None,
      },
      None,
    )]);
  };

  let at = axis(c.int("axis", 0)?, data_dims.len())?;
  let mut dims = data_dims[..at].to_vec();
  dims.extend(index_dims.iter().cloned());
  dims.extend(data_dims[at + 1..].iter().cloned());

  let values = match (c.value(0), c.ints(1)) {
    (Some(values), Some(picks)) if data_dims.len() == 1 => {
      let len = i64::try_from(values.len()).unwrap_or(i64::MAX);
      picks
        .iter()
        .map(|&pick| {
          usize::try_from(if pick < 0 { pick + len } else { pick })
            .ok()
            .and_then(|at| values.get(at).cloned())
        })
        .collect()
    }
    _ => None,
  };

  Ok(vec![(Ty::new(data.elem, dims), values)])
}

/// `Reshape` to a shape whose values are known (`0` copies, `-1` is solved when the sizes allow it).
fn reshape(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 2)?;
  let (x, shape) = (c.input(0)?, c.input(1)?);
  let Some(target) = c.value(1) else {
    let dims = match shape.dims.as_deref() {
      Some([Dim::Fixed(rank)]) => usize::try_from(*rank)
        .ok()
        .filter(|&rank| rank <= MAX_RANK)
        .map(|rank| vec![Dim::Unknown; rank]),
      _ => None,
    };
    return Ok(vec![(Ty { elem: x.elem, dims }, None)]);
  };

  let allow_zero = c.int("allowzero", 0)? != 0;
  let mut dims = Vec::with_capacity(target.len());
  let mut solve = None;
  for (index, dim) in target.iter().enumerate() {
    dims.push(match dim {
      Dim::Fixed(0) if !allow_zero => x
        .dims
        .as_ref()
        .and_then(|dims| dims.get(index).cloned())
        .unwrap_or(Dim::Unknown),
      Dim::Fixed(-1) if solve.is_none() => {
        solve = Some(index);
        Dim::Unknown
      }
      Dim::Fixed(size) if *size < 0 => return Err(format!("target dimension {size}")),
      other => other.clone(),
    });
  }

  if let (Some(index), Some(input)) = (solve, &x.dims) {
    dims[index] = solve_reshape(input, &dims, index);
  }

  Ok(vec![(Ty::new(x.elem, dims), None)])
}

/// The size of the `-1` dimension at `index`: the input's fixed product over the others', or the one named axis
/// left over when every other cancels; unknown otherwise.
fn solve_reshape(input: &[Dim], output: &[Dim], index: usize) -> Dim {
  let mut named: Vec<&str> = Vec::new();
  let mut fixed = 1_i64;
  for dim in input {
    match dim {
      Dim::Fixed(size) => fixed = fixed.saturating_mul(*size),
      Dim::Param(name) => named.push(name),
      Dim::Unknown => return Dim::Unknown,
    }
  }

  let mut divisor = 1_i64;
  for dim in output
    .iter()
    .enumerate()
    .filter(|(at, _)| *at != index)
    .map(|(_, dim)| dim)
  {
    match dim {
      Dim::Fixed(size) => divisor = divisor.saturating_mul(*size),
      Dim::Param(name) => match named.iter().position(|left| left == name) {
        Some(found) => {
          named.swap_remove(found);
        }
        None => return Dim::Unknown,
      },
      Dim::Unknown => return Dim::Unknown,
    }
  }

  match named.as_slice() {
    [] if divisor != 0 && fixed % divisor == 0 => Dim::Fixed(fixed / divisor),
    [name] if fixed == divisor => Dim::Param((*name).to_owned()),
    _ => Dim::Unknown,
  }
}

/// `Transpose` by `perm` (reversed when absent).
fn transpose(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, 1)?;
  let x = c.input(0)?;
  let Some(dims) = &x.dims else {
    return Ok(vec![(x.clone(), None)]);
  };

  let perm = c
    .ints_attr("perm")?
    .unwrap_or_else(|| (0..dims.len()).rev().map(|at| i64::try_from(at).unwrap_or(0)).collect());
  let mut seen = vec![false; dims.len()];
  let mut out = Vec::with_capacity(dims.len());
  for &at in &perm {
    let at = usize::try_from(at).ok().filter(|&at| at < dims.len() && !seen[at]);
    let at = at.ok_or_else(|| format!("`perm` {perm:?} is not a permutation of rank {}", dims.len()))?;
    seen[at] = true;
    out.push(dims[at].clone());
  }

  if out.len() != dims.len() {
    return Err(format!("`perm` {perm:?} is not a permutation of rank {}", dims.len()));
  }

  Ok(vec![(Ty::new(x.elem, out), None)])
}
