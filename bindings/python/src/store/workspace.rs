//! The warning for a store opened outside its workspace's `res/` folder.
//!
//! # Examples
//!
//! Shown in use by
//! `tests/store/test_native_store.py::test_a_store_inside_a_workspace_but_outside_its_res_is_warned_about`.

use std::ffi::CString;
use std::path::Path;

/// Why `root` is a surprising place for a store, if it is: inside a workspace but outside its `res/` folder.
///
/// Everything the system writes belongs under the workspace's `res/`; a store opened beside the code (a relative
/// `res/store` typed from a sub-folder, say) fills up unseen. A store outside any workspace is the caller's choice.
///
/// `root` need not exist yet. A relative root is read against the working directory, as opening it will.
///
/// Returns the warning's text, or `None` when the root is under `res/`, outside every workspace, or cannot be made
/// absolute or written as a C string.
pub(super) fn outside_res(root: &Path) -> Option<CString> {
  let root = std::path::absolute(root).ok()?;
  let workspace = the::store::find_workspace(&root)?;
  let res = workspace.join(the::store::RES_DIR);

  if root.starts_with(&res) {
    return None;
  }

  CString::new(format!(
    "the store {} is inside the workspace {} but outside {}: a store there is easy to lose track of",
    root.display(),
    workspace.display(),
    res.display(),
  ))
  .ok()
}
