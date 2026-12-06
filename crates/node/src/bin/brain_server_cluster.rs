//! HTTP-based `RemoteTransport` impl for §18.12 step 3.
//!
//! Lives in the brain_server binary tree (not the brain crate) so the
//! brain crate stays HTTP-client-free.  The brain crate defines the
//! `RemoteTransport` trait (`crates/brain/src/store/neuron_store.rs`);
//! this module supplies the production impl using reqwest's blocking
//! client.
//!
//! # Wire format
//!
//! Mirrors the shard endpoints defined in brain_server.rs:
//! - Fetch:  `GET  http://{peer}/shard/neuron/{pool_id}/{neuron_id}`
//!           → `application/octet-stream` body = bincode(Neuron)
//! - Put:    `POST http://{peer}/shard/put_neuron`
//!           → JSON `{ pool_id, neuron_b64 }`
//!           → JSON `{ inserted: bool }`

use base64::Engine as _;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use w1z4rd_brain::neuron::{Neuron, NeuronId, PoolId};
use w1z4rd_brain::store::RemoteTransport;

enum TransportOp {
    Fetch {
        pool: PoolId,
        id: NeuronId,
        reply: mpsc::SyncSender<Option<Neuron>>,
    },
    Put {
        pool: PoolId,
        neuron: Neuron,
        reply: mpsc::SyncSender<bool>,
    },
}

/// Sync HTTP-backed `RemoteTransport` serviced by a dedicated OS worker thread.
///
/// Why a dedicated OS worker thread + `.no_proxy()`:
/// Axum `/brain/*` handlers (`h_consolidate`, `h_sleep`, `h_pretrain_bindings`)
/// invoke `Pool` methods while running on async Tokio runtime threads. Calling
/// `reqwest::blocking::Client::send` directly on a Tokio worker thread blocks
/// the reactor and triggers 5-second request timeouts under burst shard writes,
/// and Windows automatic proxy lookup adds needless LAN latency. Routing every
/// sync `RemoteTransport` operation over an `mpsc` channel to a dedicated plain
/// OS thread keeps Tokio worker threads 100% non-blocking on blocking-pool
/// internals while preserving the sync `RemoteTransport` trait signature.
pub struct HttpRemoteTransport {
    tx: mpsc::Sender<TransportOp>,
    base_url: String,
}

impl HttpRemoteTransport {
    /// Construct against a peer's base URL like
    /// `http://10.0.0.2:39106`. Strips trailing slash for cleanliness.
    pub fn new(base_url: impl Into<String>) -> Self {
        let mut url = base_url.into();
        while url.ends_with('/') {
            url.pop();
        }
        let worker_url = url.clone();
        let (tx, rx) = mpsc::channel::<TransportOp>();
        std::thread::Builder::new()
            .name(format!("w1z-remote-shard-{}", worker_url))
            .spawn(move || {
                let client = reqwest::blocking::Client::builder()
                    .no_proxy()
                    .tcp_nodelay(true)
                    .pool_max_idle_per_host(4)
                    .timeout(Duration::from_secs(10))
                    .connect_timeout(Duration::from_secs(2))
                    .build()
                    .expect("reqwest blocking client construction");
                while let Ok(op) = rx.recv() {
                    match op {
                        TransportOp::Fetch { pool, id, reply } => {
                            let res = Self::exec_fetch(&client, &worker_url, pool, id);
                            let _ = reply.send(res);
                        }
                        TransportOp::Put {
                            pool,
                            neuron,
                            reply,
                        } => {
                            let res = Self::exec_put(&client, &worker_url, pool, neuron);
                            let _ = reply.send(res);
                        }
                    }
                }
            })
            .expect("spawn w1z-remote-shard worker thread");
        Self { tx, base_url: url }
    }

    /// The peer's base URL. For diagnostics + logging.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn exec_fetch(
        client: &reqwest::blocking::Client,
        base_url: &str,
        pool: PoolId,
        id: NeuronId,
    ) -> Option<Neuron> {
        let url = format!("{}/shard/neuron/{}/{}", base_url, pool, id);
        let resp = match client.get(&url).send() {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::fetch_neuron({} {}) network error: {}",
                    pool,
                    id,
                    e,
                );
                return None;
            }
        };
        if !resp.status().is_success() {
            if resp.status() != reqwest::StatusCode::NOT_FOUND {
                tracing::warn!(
                    "HttpRemoteTransport::fetch_neuron({} {}) status {}",
                    pool,
                    id,
                    resp.status(),
                );
            }
            return None;
        }
        let body = match resp.bytes() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::fetch_neuron({} {}) body read: {}",
                    pool,
                    id,
                    e,
                );
                return None;
            }
        };
        match bincode::deserialize::<Neuron>(&body) {
            Ok(n) => Some(n),
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::fetch_neuron({} {}) bincode: {}",
                    pool,
                    id,
                    e,
                );
                None
            }
        }
    }

    fn exec_put(
        client: &reqwest::blocking::Client,
        base_url: &str,
        pool: PoolId,
        neuron: Neuron,
    ) -> bool {
        let body_bytes = match bincode::serialize(&neuron) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::put_neuron({} {}) bincode: {}",
                    pool,
                    neuron.id,
                    e,
                );
                return false;
            }
        };
        let neuron_b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&body_bytes);
        let url = format!("{}/shard/put_neuron", base_url);
        #[derive(serde::Serialize)]
        struct Req {
            pool_id: PoolId,
            neuron_b64: String,
        }
        let req = Req {
            pool_id: pool,
            neuron_b64,
        };
        let resp = match client.post(&url).json(&req).send() {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::put_neuron({} {}) network: {}",
                    pool,
                    neuron.id,
                    e,
                );
                return false;
            }
        };
        if !resp.status().is_success() {
            tracing::warn!(
                "HttpRemoteTransport::put_neuron({} {}) status {}",
                pool,
                neuron.id,
                resp.status(),
            );
            return false;
        }
        #[derive(serde::Deserialize)]
        struct Ack {
            inserted: bool,
        }
        match resp.json::<Ack>() {
            Ok(a) => a.inserted,
            Err(e) => {
                tracing::warn!(
                    "HttpRemoteTransport::put_neuron({} {}) ack parse: {}",
                    pool,
                    neuron.id,
                    e,
                );
                false
            }
        }
    }
}

impl RemoteTransport for HttpRemoteTransport {
    fn fetch_neuron(&self, pool: PoolId, id: NeuronId) -> Option<Neuron> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if self
            .tx
            .send(TransportOp::Fetch {
                pool,
                id,
                reply: reply_tx,
            })
            .is_err()
        {
            return None;
        }
        reply_rx.recv().ok().flatten()
    }

    fn put_neuron(&self, pool: PoolId, neuron: Neuron) -> bool {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if self
            .tx
            .send(TransportOp::Put {
                pool,
                neuron,
                reply: reply_tx,
            })
            .is_err()
        {
            return false;
        }
        reply_rx.recv().unwrap_or(false)
    }
}

/// Convenience: wrap an `HttpRemoteTransport` in `Arc<dyn RemoteTransport>`
/// for use with `RemoteNodeStore::new`.
pub fn arc_transport(base_url: impl Into<String>) -> Arc<dyn RemoteTransport> {
    Arc::new(HttpRemoteTransport::new(base_url))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_url_trailing_slashes_are_stripped() {
        let t = HttpRemoteTransport::new("http://localhost:8095///");
        assert_eq!(t.base_url(), "http://localhost:8095");
    }

    // The HTTP round-trip is exercised by the integration test in
    // crates/brain/tests/cluster_primitives.rs and by the end-to-end
    // brain_server validation; this file's unit tests are limited to
    // URL handling + sanity.
}

#[allow(dead_code)]
fn main() {}
