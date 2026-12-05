//! Claims on a directory tier: `claims/<name>.json`, made by exclusive create, taken over by renaming a stale one
//! away, renewed by rewriting it, with `claims/<name>.request` for a request left to its holder.
//!
//! This file holds the moves between claimers, each file call on the tier's mount; `file` holds what reads and
//! writes one claim file.

mod file;

use std::fs;
use std::path::{Path, PathBuf};

pub(super) use file::exclusive_create_works;
use file::{claim_in, create_new, parse_claim, put_back, read_claim, read_settled, request_path, wait_for_claim};

use super::mount::{LIST, MKDIR, READ, REMOVE, RENAME, STAT, WRITE};
use super::{Claim, Claimed, DirTier};
use crate::error::{StoreError, io, json};
use crate::store::{is_pin_name, now_unix_ms, unique_suffix, write_aside};

/// The tier's folder of claims.
pub(super) const CLAIMS: &str = "claims";

/// The extension of a claim a takeover moved aside.
const STALE: &str = "stale";

/// The extension of a claim its owner moved aside to release it.
const RELEASED: &str = "released";

/// The extension of a claim its owner moved aside to renew it.
const RENEWING: &str = "renewing";

/// How many times a claim is tried before the answer is the claim found last: each round lost means another claimer
/// moved the file in between.
const ATTEMPTS: usize = 8;

// The empty owner is how a claim file reads whose creator has not written it yet. A claimer that used it would match
// that file as its own claim, and overwrite or renew what another claimer is making.
/// Refuses an empty `owner` for a claim on `name`.
///
/// # Errors
///
/// [`StoreError::EmptyClaimOwner`].
fn named_owner(name: &str, owner: &str) -> Result<(), StoreError> {
  if owner.is_empty() {
    return Err(StoreError::EmptyClaimOwner { name: name.to_owned() });
  }

  Ok(())
}

impl DirTier {
  // Stricter than a pin name by one clause: in a mounted folder a dot file is a file browser's or this tier's own
  // probe, never a claim, and a listing of `claims/` must be able to tell them apart by name.
  /// Where the claim on `name` is kept: `claims/<name>.json`, for a pin name that does not start with a dot.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for any other name.
  fn claim_path(&self, name: &str) -> Result<PathBuf, StoreError> {
    if !is_pin_name(name) || name.starts_with('.') {
      return Err(StoreError::InvalidPinName(name.to_owned()));
    }

    Ok(self.root.join(CLAIMS).join(format!("{name}.json")))
  }

  // On a drive that dropped away every file is missing. A missing claim file says "no one holds the name" only
  // while the folder that would hold it is there; otherwise it is the tier that failed, and a caller must never take
  // that for an answer about the name.
  /// The claim at `path`; `None` when there is none and `claims/` is still a folder.
  ///
  /// # Errors
  ///
  /// As [`read_claim`], and [`StoreError::Io`] naming `claims/` when the claim is missing because that folder is
  /// gone or is no longer one.
  fn held(&self, path: &Path) -> Result<Option<Claim>, StoreError> {
    if let Some(held) = read_claim(path)? {
      return Ok(Some(held));
    }

    let dir = self.root.join(CLAIMS);

    match self.mount(STAT, || fs::metadata(&dir)) {
      Ok(found) if found.is_dir() => Ok(None),
      Ok(_) => Err(StoreError::Io {
        path: dir,
        source: std::io::ErrorKind::NotADirectory.into(),
      }),
      Err(source) => Err(StoreError::Io { path: dir, source }),
    }
  }

  /// [`Tier::claim`](super::Tier::claim) on this tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::claim`](super::Tier::claim).
  pub(super) fn claim_name(&self, name: &str, mine: &Claim) -> Result<Claimed, StoreError> {
    if !self.keeps_claims() {
      return Ok(Claimed::Unsupported);
    }

    let path = self.claim_path(name)?;
    named_owner(name, &mine.owner)?;

    let bytes = serde_json::to_vec(mine).map_err(json(&path))?;
    let mut last = None;

    for _ in 0..ATTEMPTS {
      match create_new(&path, &bytes) {
        Ok(()) => {
          return Ok(match self.adopt(name)? {
            Some(from) => Claimed::TakenOver { from },
            None => Claimed::Mine,
          });
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(source) => return Err(StoreError::Io { path, source }),
      }

      // Gone between the create and this read: a release, or a takeover between its rename and its create. A
      // takeover's claim appears at once; only a name that stays empty is free, and the create is tried again.
      let held = match read_claim(&path)? {
        Some(held) => held,
        None => match wait_for_claim(&path)? {
          Some(held) => held,
          None => continue,
        },
      };

      // Its own claim, perhaps lapsed: replaced the way a renewal replaces it, so a takeover made between the read
      // and the write is never written over. Lost to one, the name is looked at again.
      if held.owner == mine.owner {
        match self.rewrite_own(name, &path, mine) {
          Ok(()) => return Ok(Claimed::Mine),
          Err(StoreError::ClaimLost { .. }) => continue,
          Err(error) => return Err(error),
        }
      }

      if held.expires_unix_ms > now_unix_ms() {
        return Ok(Claimed::Theirs(held));
      }

      if let Some(claimed) = self.take_over(name, &path, &held, &bytes)? {
        return Ok(claimed);
      }

      last = Some(held);
    }

    // Every round lost to another claimer: report the claim found last, or the one held now.
    match read_claim(&path)?.or(last) {
      Some(held) => Ok(Claimed::Theirs(held)),
      None => Err(StoreError::Io {
        path,
        source: std::io::Error::other("the claim kept changing while it was tried"),
      }),
    }
  }

  // The stale file is renamed away first, so of two takers that read the same expired claim only one rename finds
  // it, and the winner's claim goes in at once: the name is empty only between those two calls. Then the winner
  // checks that what it moved is the claim it read; one renewed or replaced in the meantime goes back in place of its
  // own, and the caller reads again. The loser waits a moment for the winner's claim to appear rather than claim the
  // name as if it had been released, so the winner is the one handed the note.
  /// Takes over `seen`, an expired claim on `name` at `path`, with the claim serialised as `bytes`; `None` when the
  /// round was lost and the caller should look again.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the claim cannot be moved, read, created or put back.
  fn take_over(&self, name: &str, path: &Path, seen: &Claim, bytes: &[u8]) -> Result<Option<Claimed>, StoreError> {
    let Some(aside) = self.move_aside(name, path, STALE)? else {
      let held = wait_for_claim(path)?;

      return Ok(
        held
          .filter(|held| held.expires_unix_ms > now_unix_ms())
          .map(Claimed::Theirs),
      );
    };

    match create_new(path, bytes) {
      Ok(()) => {}
      // A claimer that found the name free in between holds it now. The moved claim stays aside: that claimer
      // adopts it as the claim it replaced, note included.
      Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(None),
      Err(source) => {
        if let Ok(moved) = read_settled(&aside) {
          put_back(path, &aside, &moved)?;
        }

        return Err(StoreError::Io {
          path: path.to_owned(),
          source,
        });
      }
    }

    // What was moved may be a claim another claimer created after the stale one went and has not written yet.
    let moved = read_settled(&aside)?;

    if claim_in(&aside, &moved) != *seen {
      // A live claim was moved by mistake: it goes back, and this claimer's own claim makes way for it.
      self.mount(REMOVE, || fs::remove_file(path)).map_err(io(path))?;
      put_back(path, &aside, &moved)?;

      return Ok(None);
    }

    let _ = self.mount(REMOVE, || fs::remove_file(&aside));
    tracing::info!(name, from = %seen.owner, "took over an expired claim");

    Ok(Some(Claimed::TakenOver { from: seen.clone() }))
  }

  /// Renames the claim at `path` to a name of its own in `claims/`, `<name>.<suffix>.<extension>`, and returns that
  /// name; `None` when there was none to move.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the rename fails for a reason other than the file being gone.
  fn move_aside(&self, name: &str, path: &Path, extension: &str) -> Result<Option<PathBuf>, StoreError> {
    let aside = self
      .root
      .join(CLAIMS)
      .join(format!("{name}.{}.{extension}", unique_suffix()));

    match self.mount(RENAME, || fs::rename(path, &aside)) {
      Ok(()) => Ok(Some(aside)),
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
      Err(source) => Err(StoreError::Io {
        path: path.to_owned(),
        source,
      }),
    }
  }

  // A takeover renames the stale claim away and then creates its own; a claimer whose create lands between the two
  // holds the name, and the takeover's create fails. The stale claim is still aside then, and the claimer that holds
  // the name now is the one that replaced it, so it takes the stale claim's note with it. Only an expired claim is
  // adopted: a live one moved aside by mistake is its taker's to put back.
  /// The expired claim on `name` a takeover left aside, removed and returned; `None` when there is none.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `claims/` cannot be listed.
  fn adopt(&self, name: &str) -> Result<Option<Claim>, StoreError> {
    let dir = self.root.join(CLAIMS);
    let mut adopted = None;

    // One after another: `claims/` holds a few small files.
    let entries = self.mount(LIST, || fs::read_dir(&dir)?.collect::<Result<Vec<_>, _>>());

    for entry in entries.map_err(io(&dir))? {
      let file = entry.file_name().to_string_lossy().into_owned();

      let ours = file
        .strip_suffix(&format!(".{STALE}"))
        .and_then(|stem| stem.rsplit_once('.'))
        .is_some_and(|(of, _suffix)| of == name);

      if !ours {
        continue;
      }

      let Ok(bytes) = self.mount(READ, || fs::read(entry.path())) else {
        continue;
      };
      let claim = claim_in(&entry.path(), &bytes);

      if claim.expires_unix_ms <= now_unix_ms() && self.mount(REMOVE, || fs::remove_file(entry.path())).is_ok() {
        adopted = Some(claim);
      }
    }

    Ok(adopted)
  }

  /// Replaces the file at `path` with `bytes`, written aside in the tier's `tmp/`, synced and renamed into place, so
  /// a reader meets the old file or the new one, never half of one.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be written or renamed.
  pub(super) fn replace(&self, name: &str, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let folder = self.root.join("tmp");
    let temp = folder.join(format!("{name}-{}", unique_suffix()));

    match self.mount(WRITE, || write_aside(&temp, path, bytes, true)) {
      // `tmp/` is made by its first write: this may be it. Its root is never made again, so a tier removed under a
      // live claim fails here instead of coming back as a bare folder.
      Err(StoreError::Io { path: failed, source })
        if failed == temp && source.kind() == std::io::ErrorKind::NotFound =>
      {
        self
          .mount(MKDIR, || match fs::create_dir(&folder) {
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
            made => made,
          })
          .map_err(io(&folder))?;
        self.mount(WRITE, || write_aside(&temp, path, bytes, true))
      }
      written => written,
    }
  }

  /// [`Tier::renew`](super::Tier::renew) on this tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::renew`](super::Tier::renew).
  pub(super) fn renew_claim(&self, name: &str, mine: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    if !self.keeps_claims() {
      return Ok(None);
    }

    let path = self.claim_path(name)?;
    named_owner(name, &mine.owner)?;

    let held = self.held(&path)?;

    // The tier answered, and the name is not this owner's: a typed answer, so a caller never takes it for a mount
    // that failed.
    if held.as_ref().is_none_or(|held| held.owner != mine.owner) {
      return Err(StoreError::ClaimLost {
        name: name.to_owned(),
        owner: mine.owner.clone(),
        holder: held.map(|held| held.owner),
      });
    }

    self.rewrite_own(name, &path, mine)?;

    // Taken by a rename, so a request left while it is read goes to the next renewal rather than being lost.
    let request = request_path(&path);
    let taken = self.root.join(CLAIMS).join(format!("{name}.{}.taken", unique_suffix()));

    match self.mount(RENAME, || fs::rename(&request, &taken)) {
      Ok(()) => {}
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      Err(source) => return Err(StoreError::Io { path: request, source }),
    }

    let left = self.mount(READ, || fs::read(&taken)).map_err(io(&taken))?;
    let _ = self.mount(REMOVE, || fs::remove_file(&taken));

    Ok(Some(left))
  }

  // Read, then rename over, would replace a claim another claimer took over between the two. The claim is moved
  // aside instead, as a release does, so only this owner's claim is ever replaced. The name is empty between the move
  // and the create; a claimer that creates it then holds it, and the renewal is lost, never shared.
  /// Replaces `mine.owner`'s claim on `name`, at `path`, with `mine`.
  ///
  /// # Errors
  ///
  /// [`StoreError::ClaimLost`] when no claim was there to move, the claim moved aside is another owner's (it is put
  /// back), or another claimer created the name in between; [`StoreError::Json`] if `mine` cannot be serialised, and
  /// [`StoreError::Io`] if the claim cannot be moved, read, created or put back.
  fn rewrite_own(&self, name: &str, path: &Path, mine: &Claim) -> Result<(), StoreError> {
    let bytes = serde_json::to_vec(mine).map_err(json(path))?;

    let lost = |holder: Option<String>| StoreError::ClaimLost {
      name: name.to_owned(),
      owner: mine.owner.clone(),
      holder,
    };

    let Some(aside) = self.move_aside(name, path, RENEWING)? else {
      return Err(lost(None));
    };

    let moved = read_settled(&aside)?;
    let moved_owner = parse_claim(&moved).map(|held| held.owner);

    if moved_owner.as_deref() != Some(mine.owner.as_str()) {
      put_back(path, &aside, &moved)?;
      return Err(lost(moved_owner));
    }

    match create_new(path, &bytes) {
      Ok(()) => {
        let _ = self.mount(REMOVE, || fs::remove_file(&aside));
        Ok(())
      }
      Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
        let _ = self.mount(REMOVE, || fs::remove_file(&aside));
        Err(lost(read_claim(path).ok().flatten().map(|held| held.owner)))
      }
      Err(source) => {
        put_back(path, &aside, &moved)?;

        Err(StoreError::Io {
          path: path.to_owned(),
          source,
        })
      }
    }
  }

  /// [`Tier::release`](super::Tier::release) on this tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::release`](super::Tier::release).
  pub(super) fn release_claim(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    if !self.keeps_claims() {
      return Ok(());
    }

    let path = self.claim_path(name)?;
    named_owner(name, owner)?;

    if self.held(&path)?.is_none_or(|held| held.owner != owner) {
      return Ok(());
    }

    // Moved aside before it is removed, so a claim another owner made since is put back, never deleted.
    let Some(aside) = self.move_aside(name, &path, RELEASED)? else {
      return Ok(());
    };

    // A claim another claimer has created and not yet written is waited for, so the one put back is whole.
    let moved = read_settled(&aside)?;

    if parse_claim(&moved).is_none_or(|held| held.owner != owner) {
      return put_back(&path, &aside, &moved);
    }

    let _ = self.mount(REMOVE, || fs::remove_file(&aside));
    let _ = self.mount(REMOVE, || fs::remove_file(request_path(&path)));

    Ok(())
  }

  /// [`Tier::claims`](super::Tier::claims) on this tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::claims`](super::Tier::claims).
  pub(super) fn list_claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    if !self.keeps_claims() {
      return Ok(Vec::new());
    }

    let dir = self.root.join(CLAIMS);
    let mut out = Vec::new();

    // One after another: a tier holds a claim per worker or per run, a handful of small files.
    let entries = self.mount(LIST, || fs::read_dir(&dir)?.collect::<Result<Vec<_>, _>>());

    for entry in entries.map_err(io(&dir))? {
      let file = entry.file_name().to_string_lossy().into_owned();

      let Some(name) = file.strip_suffix(".json") else {
        continue;
      };

      if self.claim_path(name).is_err() {
        continue;
      }

      if let Some(claim) = read_claim(&entry.path())? {
        out.push((name.to_owned(), claim));
      }
    }

    out.sort_by(|a, b| a.0.cmp(&b.0));

    Ok(out)
  }

  /// [`Tier::request`](super::Tier::request) on this tier.
  ///
  /// # Errors
  ///
  /// As [`Tier::request`](super::Tier::request).
  pub(super) fn leave_request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    if !self.keeps_claims() {
      return Ok(false);
    }

    let path = self.claim_path(name)?;

    if self.held(&path)?.is_none() {
      return Ok(false);
    }

    // A newer request replaces one the holder has not taken yet.
    self.replace(&format!("claim-{name}"), &request_path(&path), request)?;

    Ok(true)
  }
}
