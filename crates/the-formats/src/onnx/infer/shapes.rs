//! The inference rules of the operators that join, split, add or remove axes, or compute shape vectors.

use super::ops::axis;
use super::{Ctx, INT64, Out, Ty, same_elem};
use crate::onnx::Dim;

/// `Concat` along `axis`; known 1-D values are joined too.
pub(super) fn concat(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, usize::MAX)?;
  let inputs = (0..c.node.inputs.len())
    .map(|index| c.input(index))
    .collect::<Result<Vec<_>, _>>()?;
  for pair in inputs.windows(2) {
    same_elem(pair[0], pair[1])?;
  }

  let elem = inputs.iter().map(|ty| ty.elem).max().unwrap_or(0);
  let Some(shapes) = inputs.iter().map(|ty| ty.dims.as_ref()).collect::<Option<Vec<_>>>() else {
    return Ok(vec![(Ty { elem, dims: None }, None)]);
  };

  let rank = shapes[0].len();
  if shapes.iter().any(|dims| dims.len() != rank) {
    return Err("the inputs' ranks differ".into());
  }

  let along = axis(
    c.int("axis", i64::MAX)
      .map_err(|reason| format!("{reason}; `axis` is required"))?,
    rank,
  )?;
  let mut dims = Vec::with_capacity(rank);
  for at in 0..rank {
    let mut column = shapes.iter().map(|dims| &dims[at]);
    dims.push(if at == along {
      column
        .try_fold(0_i64, |total, dim| match dim {
          Dim::Fixed(size) => total.checked_add(*size),
          _ => None,
        })
        .map_or(Dim::Unknown, Dim::Fixed)
    } else {
      let mut merged = Dim::Unknown;
      for dim in column {
        match (&merged, dim) {
          (Dim::Fixed(a), Dim::Fixed(b)) if a != b => {
            return Err(format!("dimension {at} is {a} in one input and {b} in another"));
          }
          (Dim::Unknown, known) => merged = known.clone(),
          _ => {}
        }
      }
      merged
    });
  }

  let values = if rank == 1 {
    (0..inputs.len())
      .map(|index| c.value(index))
      .collect::<Option<Vec<_>>>()
      .map(|parts| parts.concat())
  } else {
    None
  };

  Ok(vec![(Ty::new(elem, dims), values)])
}

/// `Split` along `axis` into as many outputs as the node declares, by the `split` input, `num_outputs`, or evenly.
pub(super) fn split(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, 2)?;
  let x = c.input(0)?;
  let parts = c.outputs();
  let Some(dims) = &x.dims else {
    return Ok(vec![(x.clone(), None); parts]);
  };

  let along = axis(c.int("axis", 0)?, dims.len())?;
  if c.node.attribute("num_outputs").is_some() {
    let count = c.int("num_outputs", 0)?;
    if usize::try_from(count).ok() != Some(parts) {
      return Err(format!("`num_outputs` is {count} but the node has {parts} outputs"));
    }
  }

  let sizes: Vec<Dim> = if c.opt(1).is_some() {
    match c.ints(1) {
      Some(sizes) if sizes.len() != parts => {
        return Err(format!("`split` has {} sizes for {parts} outputs", sizes.len()));
      }
      Some(sizes) => {
        if let Dim::Fixed(total) = dims[along]
          && sizes.iter().try_fold(0_i64, |sum, &size| sum.checked_add(size)) != Some(total)
        {
          return Err(format!("`split` sizes {sizes:?} do not add up to {total}"));
        }

        sizes.into_iter().map(Dim::Fixed).collect()
      }
      None => vec![Dim::Unknown; parts],
    }
  } else if let Dim::Fixed(total) = dims[along] {
    let parts = i64::try_from(parts).unwrap_or(i64::MAX).max(1);
    let chunk = total.checked_add(parts - 1).map(|padded| padded / parts);
    let last = chunk
      .and_then(|chunk| chunk.checked_mul(parts - 1))
      .and_then(|taken| total.checked_sub(taken));
    let (Some(chunk), Some(last)) = (chunk, last.filter(|&last| last >= 0)) else {
      return Err(format!("{total} cannot be split into {parts} parts"));
    };

    (0..parts)
      .map(|part| Dim::Fixed(if part + 1 == parts { last } else { chunk }))
      .collect()
  } else {
    vec![Dim::Unknown; parts]
  };

  Ok(
    sizes
      .into_iter()
      .map(|size| {
        let mut out = dims.clone();
        out[along] = size;
        (Ty::new(x.elem, out), None)
      })
      .collect(),
  )
}

/// `Squeeze` of the `axes` input, or of every dimension of size 1 when it is absent.
pub(super) fn squeeze(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, 2)?;
  let x = c.input(0)?;
  let values = c.value(0).map(<[Dim]>::to_vec);
  let Some(dims) = &x.dims else {
    return Ok(vec![(x.clone(), values)]);
  };

  let axes = match (c.opt(1).is_some(), c.ints(1)) {
    (true, Some(axes)) => axes
      .iter()
      .map(|&at| axis(at, dims.len()))
      .collect::<Result<Vec<_>, _>>()?,
    (true, None) => {
      return Ok(vec![(
        Ty {
          elem: x.elem,
          dims: None,
        },
        values,
      )]);
    }
    (false, _) if dims.iter().any(|dim| !matches!(dim, Dim::Fixed(_))) => {
      return Ok(vec![(
        Ty {
          elem: x.elem,
          dims: None,
        },
        values,
      )]);
    }
    (false, _) => (0..dims.len()).filter(|&at| dims[at] == Dim::Fixed(1)).collect(),
  };

  let mut out = Vec::with_capacity(dims.len());
  for (at, dim) in dims.iter().enumerate() {
    if !axes.contains(&at) {
      out.push(dim.clone());
    } else if let Dim::Fixed(size) = dim
      && *size != 1
    {
      return Err(format!("axis {at} has size {size}, not 1"));
    }
  }

  Ok(vec![(Ty::new(x.elem, out), values)])
}

/// `Unsqueeze`: a dimension of size 1 at each of the `axes`, counted in the output's rank.
pub(super) fn unsqueeze(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(2, 2)?;
  let x = c.input(0)?;
  let values = c.value(0).map(<[Dim]>::to_vec);
  let (Some(dims), Some(axes)) = (&x.dims, c.ints(1)) else {
    return Ok(vec![(
      Ty {
        elem: x.elem,
        dims: None,
      },
      values,
    )]);
  };

  let rank = dims.len() + axes.len();
  let mut at = axes.iter().map(|&at| axis(at, rank)).collect::<Result<Vec<_>, _>>()?;
  at.sort_unstable();
  if at.windows(2).any(|pair| pair[0] == pair[1]) {
    return Err(format!("`axes` {axes:?} repeats an axis"));
  }

  let mut rest = dims.iter();
  let out = (0..rank)
    .map(|index| {
      if at.contains(&index) {
        Dim::Fixed(1)
      } else {
        rest.next().cloned().unwrap_or(Dim::Unknown)
      }
    })
    .collect();

  Ok(vec![(Ty::new(x.elem, out), values)])
}

/// `Shape` between `start` and `end`; its values are the input's dimensions.
pub(super) fn shape(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, 1)?;
  let Some(dims) = &c.input(0)?.dims else {
    return Ok(vec![(Ty::new(INT64, vec![Dim::Unknown]), None)]);
  };

  let rank = i64::try_from(dims.len()).unwrap_or(i64::MAX);
  let clamp = |at: i64| usize::try_from((if at < 0 { at + rank } else { at }).clamp(0, rank)).unwrap_or(0);
  let (start, end) = (clamp(c.int("start", 0)?), clamp(c.int("end", rank)?));
  let values = dims.get(start..end.max(start)).unwrap_or_default().to_vec();
  let len = i64::try_from(values.len()).unwrap_or(i64::MAX);

  Ok(vec![(Ty::new(INT64, vec![Dim::Fixed(len)]), Some(values))])
}

/// `Range`: its length from known scalar values, or the named axis of `Range(0, axis, 1)`.
pub(super) fn range(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(3, 3)?;
  let (start, limit, delta) = (c.input(0)?, c.input(1)?, c.input(2)?);
  same_elem(start, limit)?;
  same_elem(start, delta)?;
  for ty in [start, limit, delta] {
    if ty.dims.as_ref().is_some_and(|dims| !dims.is_empty()) {
      return Err("start, limit and delta must be scalars".into());
    }
  }

  let scalar = |index| c.value(index).and_then(|values| values.first().cloned());
  let len = match (scalar(0), scalar(1), scalar(2)) {
    (_, _, Some(Dim::Fixed(0))) => return Err("delta is 0".into()),
    (Some(Dim::Fixed(start)), Some(Dim::Fixed(limit)), Some(Dim::Fixed(delta))) => {
      // ceil((limit - start) / delta), or unknown when a step of the sum overflows.
      let span = limit.checked_sub(start);
      let whole = span.and_then(|span| span.checked_div(delta));
      let rest = span.and_then(|span| span.checked_rem(delta));
      match (span, whole, rest) {
        (Some(span), Some(whole), Some(rest)) => {
          let up = i64::from(rest != 0 && (span < 0) == (delta < 0));
          whole
            .checked_add(up)
            .map_or(Dim::Unknown, |steps| Dim::Fixed(steps.max(0)))
        }
        _ => Dim::Unknown,
      }
    }
    (Some(Dim::Fixed(0)), Some(Dim::Param(name)), Some(Dim::Fixed(1))) => Dim::Param(name),
    _ => Dim::Unknown,
  };

  Ok(vec![(Ty::new(start.elem, vec![len]), None)])
}

/// `ReduceSum` over the `axes` input (every axis when absent, unless `noop_with_empty_axes`).
pub(super) fn reduce_sum(c: &Ctx<'_>) -> Result<Vec<Out>, String> {
  c.arity(1, 2)?;
  let x = c.input(0)?;
  let keep = c.int("keepdims", 1)? != 0;
  let Some(dims) = &x.dims else {
    return Ok(vec![(x.clone(), None)]);
  };

  let axes: Vec<usize> = match (c.opt(1).is_some(), c.ints(1)) {
    (true, Some(axes)) => axes.iter().map(|&at| axis(at, dims.len())).collect::<Result<_, _>>()?,
    (true, None) if keep => return Ok(vec![(Ty::new(x.elem, vec![Dim::Unknown; dims.len()]), None)]),
    (true, None) => {
      return Ok(vec![(
        Ty {
          elem: x.elem,
          dims: None,
        },
        None,
      )]);
    }
    (false, _) if c.int("noop_with_empty_axes", 0)? != 0 => return Ok(vec![(x.clone(), None)]),
    (false, _) => (0..dims.len()).collect(),
  };

  let mut out = Vec::with_capacity(dims.len());
  for (at, dim) in dims.iter().enumerate() {
    if !axes.contains(&at) {
      out.push(dim.clone());
    } else if keep {
      out.push(Dim::Fixed(1));
    }
  }

  Ok(vec![(Ty::new(x.elem, out), None)])
}
