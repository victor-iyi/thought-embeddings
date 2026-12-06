//! Reading the attributes the derives look at: their own, and the serde ones whose names they follow.

use syn::meta::ParseNestedMeta;
use syn::{Attribute, LitStr, Token};

/// Steps over the value of a nested meta the derive does not read: `= expr`, `(...)`, or nothing.
///
/// # Errors
///
/// The value is not an expression or a parenthesised group.
pub(crate) fn skip(meta: &ParseNestedMeta<'_>) -> syn::Result<()> {
  if meta.input.peek(Token![=]) {
    meta.value()?.parse::<syn::Expr>()?;
  } else if meta.input.peek(syn::token::Paren) {
    meta.input.parse::<proc_macro2::Group>()?;
  }

  Ok(())
}

/// A serde name that may be split by direction: `= "name"`, or `(serialize = "name", deserialize = "other")`.
///
/// The serialised spelling is the one returned, since that is what a name must equal; `None` when only
/// `deserialize` is given.
///
/// # Errors
///
/// The value is neither form.
pub(crate) fn serde_name(meta: &ParseNestedMeta<'_>) -> syn::Result<Option<LitStr>> {
  if meta.input.peek(Token![=]) {
    return Ok(Some(meta.value()?.parse()?));
  }

  let mut serialized = None;

  meta.parse_nested_meta(|inner| {
    if inner.path.is_ident("serialize") {
      serialized = Some(inner.value()?.parse()?);
    } else {
      skip(&inner)?;
    }

    Ok(())
  })?;

  Ok(serialized)
}

/// Runs `each` on every nested meta of every attribute named `name` (`serde`, `closed`, `id`).
///
/// # Errors
///
/// What `each` returns, or an attribute that is not a list.
pub(crate) fn for_each(
  attrs: &[Attribute],
  name: &str,
  mut each: impl FnMut(&ParseNestedMeta<'_>) -> syn::Result<()>,
) -> syn::Result<()> {
  for attr in attrs.iter().filter(|attr| attr.path().is_ident(name)) {
    attr.parse_nested_meta(|meta| each(&meta))?;
  }

  Ok(())
}

/// The error for a nested meta the derive does not know, listing the ones it does.
pub(crate) fn unknown(meta: &ParseNestedMeta<'_>, attribute: &str, known: &str) -> syn::Error {
  let name = meta
    .path
    .get_ident()
    .map_or_else(|| "this".to_owned(), ToString::to_string);

  meta.error(format!(
    "unknown #[{attribute}] option `{name}`; expected one of: {known}"
  ))
}
