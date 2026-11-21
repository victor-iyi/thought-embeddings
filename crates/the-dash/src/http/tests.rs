//! The server's parts on their own: the URL token, the listener's sockets and count, the heavy reads' permits and
//! pools, and the fallback of a refused compute pool.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::serve::Listener as _;
use the_io::IoError;
use the_store::io::{LONG_CALLS, Lane, on_runtime, pool};
use the_store::{Cancel, Store};

use super::handler::{api_read, run_heavy, settled};
use super::request::parse_head;
use super::response::Response;
use super::server::Gates;
use super::{DashOptions, HostInfo, Limits, Shared, shared, url_token};

/// What every test here returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

/// What a server over `store` with `limits` shares, bound nowhere.
fn shared_with(store: &Store, limits: Limits) -> Result<Arc<Shared>, Box<dyn std::error::Error>> {
  let options = DashOptions {
    port: 0,
    limits: Limits {
      disk_every: None,
      ..limits
    },
    ..DashOptions::default()
  };

  Ok(Arc::new(shared(
    store,
    HostInfo::default(),
    &options,
    "127.0.0.1:0".parse()?,
  )?))
}

/// A read that answers 200 at once.
fn answer(_: &Cancel) -> Response {
  Response::new(200, "text/plain", b"read".to_vec())
}

#[test]
fn off_loopback_a_url_token_is_always_made_and_on_loopback_only_when_given() -> Checked {
  let away: SocketAddr = "192.0.2.7:7878".parse()?;
  let unspecified: SocketAddr = "0.0.0.0:7878".parse()?;
  let here: SocketAddr = "127.0.0.1:7878".parse()?;

  assert_eq!(
    url_token(away, None)?.map(|token| token.len()),
    Some(32),
    "128 bits as hex"
  );
  assert!(url_token(unspecified, None)?.is_some(), "every address is not loopback");
  assert_eq!(url_token(here, None)?, None);
  assert_eq!(url_token(here, Some("given"))?.as_deref(), Some("given"));

  Ok(())
}

#[test]
fn an_accepted_socket_has_nodelay_set() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_with(&store, Limits::default())?;

  let checked = the_io::block_on(
    async move {
      let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
      let address = listener.local_addr()?;
      let mut gates = Gates {
        listener,
        shared: Arc::clone(&shared),
      };

      let client = tokio::net::TcpStream::connect(address).await?;
      let (gate, _) = gates.accept().await;

      let nodelay = gate.socket().ok_or("a socket")?.nodelay()?;
      let counted = shared.connections.load(Ordering::SeqCst);

      drop(gate);
      drop(client);

      Ok::<_, Box<dyn std::error::Error + Send + Sync>>((nodelay, counted, shared.connections.load(Ordering::SeqCst)))
    },
    &Cancel::new(),
  )?;
  let (nodelay, counted, after) = checked.map_err(|error| error.to_string())?;

  assert!(nodelay, "TCP_NODELAY on the accepted socket");
  assert_eq!(counted, 1, "the open connection is counted");
  assert_eq!(after, 0, "and uncounted when its I/O is dropped");

  Ok(())
}

#[test]
fn heavy_reads_hold_at_most_the_permit_count() -> Checked {
  /// Heavy reads asked at once.
  const ASKED: usize = 8;
  /// The permits.
  const PERMITS: usize = 2;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_with(
    &store,
    Limits {
      workers: PERMITS,
      ..Limits::default()
    },
  )?;
  let (in_flight, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
  let every_permit_held = Arc::new(AtomicBool::new(false));

  let reads = (0..ASKED).map(|_| {
    let (shared, in_flight, most) = (Arc::clone(&shared), Arc::clone(&in_flight), Arc::clone(&most));
    let every_permit_held = Arc::clone(&every_permit_held);

    async move {
      let permits = Arc::clone(&shared);

      run_heavy(&shared, || {
        let (in_flight, most, permits) = (Arc::clone(&in_flight), Arc::clone(&most), Arc::clone(&permits));
        let every_permit_held = Arc::clone(&every_permit_held);

        move |cancel: &Cancel| {
          let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
          most.fetch_max(now, Ordering::SeqCst);

          // Read under load: with eight asked, the other permit is taken by a read queued or running.
          std::thread::sleep(Duration::from_millis(30));
          if permits.heavy.try_acquire().is_none() {
            every_permit_held.store(true, Ordering::SeqCst);
          }

          in_flight.fetch_sub(1, Ordering::SeqCst);

          answer(cancel)
        }
      })
      .await
    }
  });
  let answers = the_io::block_on(futures_util::future::join_all(reads), &Cancel::new())?;

  assert_eq!(answers.len(), ASKED);
  assert!(answers.iter().all(|answer| answer.status == 200));
  // As many run at once as the permits and the global pool's threads allow, never more than the permits.
  assert!(
    (1..=PERMITS).contains(&most.load(Ordering::SeqCst)),
    "{} reads at once",
    most.load(Ordering::SeqCst)
  );
  assert!(
    every_permit_held.load(Ordering::SeqCst),
    "every permit was taken under load"
  );
  assert_eq!(shared.heavy.count(), PERMITS);
  assert!(shared.heavy.try_acquire().is_some(), "every permit is back");

  Ok(())
}

#[test]
fn a_heavy_read_runs_on_the_global_pool_not_the_call_lane() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_with(&store, Limits::default())?;
  let (on_lane, on_runtime_thread) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(true)));

  let read = {
    let (on_lane, on_runtime_thread) = (Arc::clone(&on_lane), Arc::clone(&on_runtime_thread));

    async move {
      run_heavy(&shared, || {
        let (on_lane, on_runtime_thread) = (Arc::clone(&on_lane), Arc::clone(&on_runtime_thread));

        move |cancel: &Cancel| {
          on_lane.store(pool(Lane::Call).current_thread_index().is_some(), Ordering::SeqCst);
          on_runtime_thread.store(on_runtime(), Ordering::SeqCst);

          answer(cancel)
        }
      })
      .await
    }
  };
  let answered = the_io::block_on(read, &Cancel::new())?;

  assert_eq!(answered.status, 200);
  assert!(!on_lane.load(Ordering::SeqCst), "not on the call lane");
  assert!(!on_runtime_thread.load(Ordering::SeqCst), "not on the runtime");

  Ok(())
}

#[test]
fn a_refused_compute_runs_the_heavy_read_on_the_call_lane_under_a_long_calls_permit() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shared = shared_with(&store, Limits::default())?;
  let request = Arc::new(parse_head(
    b"GET /api/runs/nothing/lineage HTTP/1.1\r\nHost: 127.0.0.1:0\r\n\r\n",
  )?);
  let cancel = Cancel::new();

  // Where the fallback runs, and how many long-call permits it leaves free.
  let probed = {
    let (sender, receiver) = std::sync::mpsc::channel();
    let owned = cancel.clone();
    let probe = async move {
      settled(
        Err(IoError::Forked),
        &owned,
        move |cancel: &Cancel| {
          let on_lane = pool(Lane::Call).current_thread_index().is_some();
          let taken: Vec<_> = (0..LONG_CALLS.count())
            .filter_map(|_| LONG_CALLS.try_acquire())
            .collect();
          let _ = sender.send((on_lane, taken.len()));
          drop(taken);

          answer(cancel)
        },
        |error| super::failed(&error),
      )
      .await
    };

    let answered = the_io::block_on(probe, &cancel)?;
    let (on_lane, free) = receiver.recv_timeout(Duration::from_secs(30))?;

    (answered, on_lane, free)
  };

  assert_eq!(probed.0.status, 200);
  assert!(probed.1, "the read ran on the call lane");
  assert_eq!(probed.2, LONG_CALLS.count() - 1, "while one long-call permit was held");

  let fallback = {
    let (owned, read) = (cancel.clone(), api_read(Arc::clone(&shared), Arc::clone(&request)));

    the_io::block_on(
      async move { settled(Err(IoError::Forked), &owned, read, |error| super::failed(&error)).await },
      &cancel,
    )?
  };
  let direct = crate::api::get(&shared, &["runs", "nothing", "lineage"], &request);

  assert_eq!(fallback, direct, "the same answer, byte for byte");
  assert_eq!(fallback.status, 404);

  Ok(())
}
