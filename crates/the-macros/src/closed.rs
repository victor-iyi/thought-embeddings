//! `#[derive(Closed)]`: the names of a fieldless enum, its `ALL` and `NAMES`, and the impls that read and write them.

use std::collections::BTreeMap;

use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Expr, ExprLit, Fields, Ident, Lit, LitStr, Type};

use crate::attrs::{self, serde_name, skip, unknown};
use crate::case::{Case, words};

/// The options `#[closed(...)]` takes on the enum.
const ENUM_OPTIONS: &str = "rename_all, kind, code, no_display, no_from_str";

/// The options `#[closed(...)]` takes on a variant.
const VARIANT_OPTIONS: &str = "rename, alias";

/// The integer types `#[closed(code)]` reads from `#[repr(...)]`.
const REPRS: [&str; 3] = ["u8", "u16", "u32"];

/// What the enum's own attributes say.
#[derive(Default)]
struct EnumOptions {
  /// `#[closed(rename_all)]`: names follow this rule, not serde's.
  closed_case: Option<Case>,
  /// `#[serde(rename_all)]`, serialised direction.
  serde_case: Option<Case>,
  /// `#[closed(kind)]`, else the type's name in words.
  kind: Option<LitStr>,
  /// `#[closed(code)]` or `#[closed(code = T)]` was given.
  code: bool,
  /// The `T` of `#[closed(code = T)]`.
  code_type: Option<Type>,
  /// The `#[repr(...)]` integer, when it is one of [`REPRS`].
  repr: Option<Ident>,
  /// `#[closed(no_display)]`.
  no_display: bool,
  /// `#[closed(no_from_str)]`.
  no_from_str: bool,
}

/// One variant: its identifier, its name, the other spellings `from_name` takes, and its code.
struct Variant {
  /// The identifier.
  ident: Ident,
  /// The name `name()` returns.
  name: String,
  /// Further spellings `from_name` accepts.
  aliases: Vec<String>,
  /// Its discriminant, when `#[closed(code)]` asks for one.
  code: Option<u128>,
  /// The first paragraph of its doc comment, on one line; empty when it has none.
  help: String,
}

/// Reads a rename rule from a string literal, failing at its span.
fn case_of(lit: &LitStr) -> syn::Result<Case> {
  Case::parse(&lit.value()).map_err(|message| syn::Error::new(lit.span(), message))
}

/// Reads the enum's `#[closed]`, `#[serde]` and `#[repr]` attributes.
fn enum_options(input: &DeriveInput) -> syn::Result<EnumOptions> {
  let mut options = EnumOptions::default();

  attrs::for_each(&input.attrs, "closed", |meta| {
    if meta.path.is_ident("rename_all") {
      options.closed_case = Some(case_of(&meta.value()?.parse()?)?);
    } else if meta.path.is_ident("kind") {
      options.kind = Some(meta.value()?.parse()?);
    } else if meta.path.is_ident("code") {
      options.code = true;

      if meta.input.peek(syn::Token![=]) {
        options.code_type = Some(meta.value()?.parse()?);
      }
    } else if meta.path.is_ident("no_display") {
      options.no_display = true;
    } else if meta.path.is_ident("no_from_str") {
      options.no_from_str = true;
    } else {
      return Err(unknown(meta, "closed", ENUM_OPTIONS));
    }

    Ok(())
  })?;

  attrs::for_each(&input.attrs, "serde", |meta| {
    if meta.path.is_ident("rename_all") {
      if let Some(lit) = serde_name(meta)? {
        options.serde_case = Some(case_of(&lit)?);
      }
    } else {
      skip(meta)?;
    }

    Ok(())
  })?;

  attrs::for_each(&input.attrs, "repr", |meta| {
    if let Some(ident) = meta.path.get_ident()
      && REPRS.iter().any(|repr| ident == repr)
    {
      options.repr = Some(ident.clone());
    } else {
      skip(meta)?;
    }

    Ok(())
  })?;

  Ok(options)
}

/// The identifier as serde sees it: without a leading `r#`.
fn unraw(ident: &Ident) -> String {
  let text = ident.to_string();

  text.strip_prefix("r#").map(str::to_owned).unwrap_or(text)
}

/// Reads one variant: refuses fields, then works out its name, aliases and code.
fn variant(options: &EnumOptions, variant: &syn::Variant, next_code: u128) -> syn::Result<Variant> {
  if !matches!(variant.fields, Fields::Unit) {
    return Err(syn::Error::new(
      variant.fields.span(),
      "#[derive(Closed)] is for fieldless enums: this variant carries data",
    ));
  }

  let (mut closed_rename, mut closed_aliases) = (None, Vec::new());

  attrs::for_each(&variant.attrs, "closed", |meta| {
    if meta.path.is_ident("rename") {
      closed_rename = Some(meta.value()?.parse::<LitStr>()?.value());
    } else if meta.path.is_ident("alias") {
      closed_aliases.push(meta.value()?.parse::<LitStr>()?.value());
    } else {
      return Err(unknown(meta, "closed", VARIANT_OPTIONS));
    }

    Ok(())
  })?;

  let (mut serde_rename, mut serde_aliases) = (None, Vec::new());

  attrs::for_each(&variant.attrs, "serde", |meta| {
    if meta.path.is_ident("rename") {
      serde_rename = serde_name(meta)?.map(|lit| lit.value());
    } else if meta.path.is_ident("alias") {
      serde_aliases.push(meta.value()?.parse::<LitStr>()?.value());
    } else {
      skip(meta)?;
    }

    Ok(())
  })?;

  let ident = unraw(&variant.ident);

  // `#[closed]` names win over serde's; once the enum gives its own rule, serde's names (and its aliases, which are
  // spellings of those names) no longer apply.
  let follows_serde = closed_rename.is_none() && options.closed_case.is_none();

  // The first that applies: the variant's own name, the enum's own rule, serde's name, serde's rule.
  let rule = options
    .closed_case
    .or(options.serde_case.filter(|_| serde_rename.is_none()));

  let name = match (closed_rename, rule, serde_rename) {
    (Some(name), ..) | (None, None, Some(name)) => name,
    (None, Some(case), _) => case.apply(&ident),
    (None, None, None) => ident,
  };

  let mut aliases = closed_aliases;

  if follows_serde {
    aliases.extend(serde_aliases);
  }

  let code = if options.code {
    Some(match &variant.discriminant {
      None => next_code,
      Some((_, Expr::Lit(ExprLit { lit: Lit::Int(int), .. }))) => int.base10_parse()?,
      Some((_, other)) => {
        return Err(syn::Error::new(
          other.span(),
          "#[closed(code)] reads codes from integer literals: write the discriminant as one",
        ));
      }
    })
  } else {
    None
  };

  Ok(Variant {
    ident: variant.ident.clone(),
    name,
    aliases,
    code,
    help: doc_summary(&variant.attrs),
  })
}

/// The first paragraph of the doc comment in `attrs`, its lines trimmed and joined by spaces.
fn doc_summary(attrs: &[syn::Attribute]) -> String {
  let mut lines = Vec::new();

  for attr in attrs.iter().filter(|attr| attr.path().is_ident("doc")) {
    let syn::Meta::NameValue(meta) = &attr.meta else {
      continue;
    };
    let Expr::Lit(ExprLit {
      lit: Lit::Str(text), ..
    }) = &meta.value
    else {
      continue;
    };

    let value = text.value();

    // A blank `///` line is its own attribute with an empty value, which has no lines to iterate.
    for line in value
      .lines()
      .chain(value.trim().is_empty().then_some(""))
      .map(str::trim)
    {
      if line.is_empty() {
        if !lines.is_empty() {
          return lines.join(" ");
        }
      } else {
        lines.push(line.to_owned());
      }
    }
  }

  lines.join(" ")
}

/// Refuses two variants that `from_name` could not tell apart.
fn refuse_clashes(variants: &[Variant]) -> syn::Result<()> {
  let mut seen: BTreeMap<&str, &Ident> = BTreeMap::new();

  for variant in variants {
    for spelling in std::iter::once(&variant.name).chain(&variant.aliases) {
      if let Some(first) = seen.insert(spelling, &variant.ident)
        && first != &variant.ident
      {
        return Err(syn::Error::new(
          variant.ident.span(),
          format!("`{first}` and `{}` are both named \"{spelling}\"", variant.ident),
        ));
      }
    }
  }

  Ok(())
}

/// `code()` and `from_code()`, and the check that the codes are `0..N` in declaration order.
fn code_items(input: &DeriveInput, options: &EnumOptions, variants: &[Variant]) -> syn::Result<TokenStream> {
  if !options.code {
    return Ok(TokenStream::new());
  }

  let code_type = match (&options.code_type, &options.repr) {
    (Some(named), _) => quote!(#named),
    (None, Some(repr)) => quote!(#repr),
    (None, None) => {
      return Err(syn::Error::new(
        input.ident.span(),
        "#[closed(code)] needs #[repr(u8)], #[repr(u16)] or #[repr(u32)], or the code type named: \
         #[closed(code = i64)]",
      ));
    }
  };

  for (at, variant) in variants.iter().enumerate() {
    if variant.code != Some(at as u128) {
      return Err(syn::Error::new(
        variant.ident.span(),
        format!(
          "#[closed(code)] needs the codes 0, 1, 2, ... in declaration order, so `ALL[code]` is the variant with that \
           code; `{}` is at {at}",
          variant.ident
        ),
      ));
    }
  }

  let idents = variants.iter().map(|variant| &variant.ident);
  let codes = (0..variants.len()).map(proc_macro2::Literal::usize_unsuffixed);

  Ok(quote! {
    /// The code stored for this variant: its discriminant, which is also its index in `ALL`.
    #[must_use]
    pub const fn code(self) -> #code_type {
      self as #code_type
    }

    /// The variant with this code, or `None` for a code no variant has.
    #[must_use]
    pub const fn from_code(code: #code_type) -> ::core::option::Option<Self> {
      match code {
        #(#codes => ::core::option::Option::Some(Self::#idents),)*
        _ => ::core::option::Option::None,
      }
    }
  })
}

/// Expands `#[derive(Closed)]`.
pub(crate) fn derive(input: &DeriveInput) -> syn::Result<TokenStream> {
  let Data::Enum(data) = &input.data else {
    return Err(syn::Error::new(
      input.ident.span(),
      "#[derive(Closed)] is for fieldless enums",
    ));
  };

  if !input.generics.params.is_empty() {
    return Err(syn::Error::new(
      input.generics.span(),
      "#[derive(Closed)] takes no generic parameters",
    ));
  }

  if data.variants.is_empty() {
    return Err(syn::Error::new(
      input.ident.span(),
      "#[derive(Closed)] needs at least one variant",
    ));
  }

  let options = enum_options(input)?;
  let mut variants = Vec::with_capacity(data.variants.len());

  for item in &data.variants {
    let next = variants
      .last()
      .and_then(|last: &Variant| last.code)
      .map_or(0, |code| code + 1);

    variants.push(variant(&options, item, next)?);
  }

  refuse_clashes(&variants)?;

  let ty = &input.ident;
  let count = variants.len();
  let idents: Vec<&Ident> = variants.iter().map(|variant| &variant.ident).collect();
  let names: Vec<&str> = variants.iter().map(|variant| variant.name.as_str()).collect();

  let spellings = variants.iter().map(|variant| {
    let all = std::iter::once(&variant.name).chain(&variant.aliases);

    quote!(#(#all)|*)
  });

  let kind = options.kind.as_ref().map_or_else(|| words(&unraw(ty)), LitStr::value);

  let helps = variants.iter().map(|variant| variant.help.as_str());

  let codes = code_items(input, &options, &variants)?;
  let all_doc = format!("Every `{ty}`, in declaration order.");
  let names_doc = format!("The name of every `{ty}`, in the order of `ALL`.");

  let display = (!options.no_display).then(|| {
    quote! {
      #[automatically_derived]
      impl ::core::fmt::Display for #ty {
        fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
          f.pad(self.name())
        }
      }
    }
  });

  let from_str = (!options.no_from_str).then(|| {
    quote! {
      #[automatically_derived]
      impl ::core::str::FromStr for #ty {
        type Err = ::the_store::UnknownName;

        fn from_str(name: &str) -> ::core::result::Result<Self, Self::Err> {
          Self::from_name(name).ok_or_else(|| ::the_store::UnknownName::new::<Self>(name))
        }
      }
    }
  });

  Ok(quote! {
    impl #ty {
      #[doc = #all_doc]
      pub const ALL: [Self; #count] = [#(Self::#idents),*];

      #[doc = #names_doc]
      pub const NAMES: [&'static str; #count] = [#(#names),*];

      /// The variant's name: what it is written as, and read back from.
      #[must_use]
      pub const fn name(self) -> &'static str {
        match self {
          #(Self::#idents => #names,)*
        }
      }

      /// The variant with this name or one of its aliases, or `None`; names are matched exactly.
      #[must_use]
      pub fn from_name(name: &str) -> ::core::option::Option<Self> {
        match name {
          #(#spellings => ::core::option::Option::Some(Self::#idents),)*
          _ => ::core::option::Option::None,
        }
      }

      #codes
    }

    #[automatically_derived]
    impl ::the_store::Closed for #ty {
      const ALL: &'static [Self] = &#ty::ALL;
      const NAMES: &'static [&'static str] = &#ty::NAMES;
      const KIND: &'static str = #kind;
      const HELP: &'static [&'static str] = &[#(#helps),*];

      fn name(self) -> &'static str {
        #ty::name(self)
      }

      fn from_name(name: &str) -> ::core::option::Option<Self> {
        #ty::from_name(name)
      }
    }

    #display
    #from_str
  })
}
