//! `#[derive(Id)]`: a one-field newtype over text, read through its validator and borrowed as a `str`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Fields, GenericArgument, Ident, Path, PathArguments, Type};

use crate::attrs::{self, unknown};
use crate::case::words;

/// The options `#[id(...)]` takes.
const OPTIONS: &str = "validate";

// Only the inner types an identifier uses today; another is added with the first identifier that needs it.
/// The text type an identifier wraps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inner {
  /// `String`.
  String,
  /// `Cow<'static, str>`.
  Cow,
}

/// Whether `ty` is the path `str`.
fn is_str(ty: &Type) -> bool {
  matches!(ty, Type::Path(path) if path.qself.is_none() && path.path.is_ident("str"))
}

/// Which text type `ty` is, or `None` for any other type.
fn inner(ty: &Type) -> Option<Inner> {
  let Type::Path(path) = ty else {
    return None;
  };

  if path.qself.is_some() {
    return None;
  }

  let last = path.path.segments.last()?;

  let arguments: Vec<&GenericArgument> = match &last.arguments {
    PathArguments::None => Vec::new(),
    PathArguments::AngleBracketed(angled) => angled.args.iter().collect(),
    PathArguments::Parenthesized(_) => return None,
  };

  match (last.ident.to_string().as_str(), arguments.as_slice()) {
    ("String", []) => Some(Inner::String),
    ("Cow", [GenericArgument::Lifetime(lifetime), GenericArgument::Type(ty)])
      if lifetime.ident == "static" && is_str(ty) =>
    {
      Some(Inner::Cow)
    }
    _ => None,
  }
}

/// What `#[id(...)]` says.
#[derive(Default)]
struct Options {
  /// `validate = path`: a `fn(&str) -> Result<(), &'static str>` every constructor runs.
  validate: Option<Path>,
}

/// Reads `#[id(...)]`.
fn options(input: &DeriveInput) -> syn::Result<Options> {
  let mut options = Options::default();

  attrs::for_each(&input.attrs, "id", |meta| {
    if meta.path.is_ident("validate") {
      options.validate = Some(meta.value()?.parse()?);
    } else {
      return Err(unknown(meta, "id", OPTIONS));
    }

    Ok(())
  })?;

  Ok(options)
}

/// What a shape error says.
const SHAPE: &str = "#[derive(Id)] is for a one-field tuple struct over String or Cow<'static, str>";

/// The struct's one field and its text type, or the error that says what shape is expected.
fn field(input: &DeriveInput) -> syn::Result<(&Type, Inner)> {
  let Data::Struct(data) = &input.data else {
    return Err(syn::Error::new(input.ident.span(), SHAPE));
  };

  let field = match &data.fields {
    Fields::Unnamed(fields) if fields.unnamed.len() == 1 => &fields.unnamed[0],
    other => return Err(syn::Error::new(other.span(), SHAPE)),
  };

  let Some(inner) = inner(&field.ty) else {
    return Err(syn::Error::new(field.ty.span(), SHAPE));
  };

  if !input.generics.params.is_empty() {
    return Err(syn::Error::new(
      input.generics.span(),
      "#[derive(Id)] takes no generic parameters",
    ));
  }

  Ok((&field.ty, inner))
}

/// `as_str` and every impl that reads the text: formatting, borrowing, comparing, and the conversions out.
fn text_impls(ty: &Ident, field_ty: &Type, inner: Inner) -> TokenStream {
  let private = quote!(::the_store::__private);

  let to_string = match inner {
    Inner::String => quote!(id.0),
    Inner::Cow => quote!(id.0.into_owned()),
  };

  let into_inner = (inner == Inner::Cow).then(|| {
    quote! {
      #[automatically_derived]
      impl ::core::convert::From<#ty> for #field_ty {
        fn from(id: #ty) -> Self {
          id.0
        }
      }
    }
  });

  quote! {
    impl #ty {
      /// The identifier's text.
      #[must_use]
      pub fn as_str(&self) -> &str {
        &self.0
      }
    }

    #[automatically_derived]
    impl ::core::fmt::Display for #ty {
      fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        f.pad(self.as_str())
      }
    }

    #[automatically_derived]
    impl ::core::convert::AsRef<str> for #ty {
      fn as_ref(&self) -> &str {
        self.as_str()
      }
    }

    #[automatically_derived]
    impl ::core::borrow::Borrow<str> for #ty {
      fn borrow(&self) -> &str {
        self.as_str()
      }
    }

    #[automatically_derived]
    impl ::core::ops::Deref for #ty {
      type Target = str;

      fn deref(&self) -> &str {
        self.as_str()
      }
    }

    #[automatically_derived]
    impl ::core::cmp::PartialEq<str> for #ty {
      fn eq(&self, other: &str) -> bool {
        self.as_str() == other
      }
    }

    #[automatically_derived]
    impl ::core::cmp::PartialEq<&str> for #ty {
      fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
      }
    }

    #[automatically_derived]
    impl ::core::cmp::PartialEq<#ty> for str {
      fn eq(&self, other: &#ty) -> bool {
        self == other.as_str()
      }
    }

    #[automatically_derived]
    impl ::core::cmp::PartialEq<#ty> for &str {
      fn eq(&self, other: &#ty) -> bool {
        *self == other.as_str()
      }
    }

    #[automatically_derived]
    impl ::core::convert::From<#ty> for #private::String {
      fn from(id: #ty) -> Self {
        #to_string
      }
    }

    #into_inner
  }
}

/// The ways in: `TryFrom` and `FromStr`, each running `check` (the validator's call, if any) on the text first.
fn constructors(ty: &Ident, inner: Inner, check: Option<&TokenStream>) -> TokenStream {
  let private = quote!(::the_store::__private);

  // How each constructor turns checked text into the field, without a copy where the text is already owned.
  let (from_borrowed, from_owned) = match inner {
    Inner::String => (quote!(#private::ToOwned::to_owned(text)), quote!(text)),
    Inner::Cow => (
      quote!(#private::Cow::Owned(#private::ToOwned::to_owned(text))),
      quote!(#private::Cow::Owned(text)),
    ),
  };

  let check_owned = check.map(|check| {
    quote! {
      {
        let text: &str = &text;

        #check
      }
    }
  });

  quote! {
    #[automatically_derived]
    impl ::core::convert::TryFrom<&str> for #ty {
      type Error = ::the_store::InvalidId;

      fn try_from(text: &str) -> ::core::result::Result<Self, Self::Error> {
        #check

        ::core::result::Result::Ok(Self(#from_borrowed))
      }
    }

    #[automatically_derived]
    impl ::core::convert::TryFrom<#private::String> for #ty {
      type Error = ::the_store::InvalidId;

      fn try_from(text: #private::String) -> ::core::result::Result<Self, Self::Error> {
        #check_owned

        ::core::result::Result::Ok(Self(#from_owned))
      }
    }

    #[automatically_derived]
    impl ::core::str::FromStr for #ty {
      type Err = ::the_store::InvalidId;

      fn from_str(text: &str) -> ::core::result::Result<Self, Self::Err> {
        <Self as ::core::convert::TryFrom<&str>>::try_from(text)
      }
    }
  }
}

/// Expands `#[derive(Id)]`.
pub(crate) fn derive(input: &DeriveInput) -> syn::Result<TokenStream> {
  let (field_ty, inner) = field(input)?;
  let options = options(input)?;

  let ty = &input.ident;
  let kind = words(&ty.to_string());

  let check = options.validate.as_ref().map(|validate| {
    quote! {
      if let ::core::result::Result::Err(reason) = #validate(text) {
        return ::core::result::Result::Err(::the_store::InvalidId::new(#kind, text, reason));
      }
    }
  });

  let text = text_impls(ty, field_ty, inner);
  let constructors = constructors(ty, inner, check.as_ref());

  Ok(quote! {
    #text
    #constructors
  })
}
