//! Bounded, reviewed append-only experience exchange for same-lineage pools.
use super::AppState;
use axum::{extract::{Path, Query, State}, http::{HeaderMap, StatusCode}, Json};
use base64::{engine::general_purpose::STANDARD, Engine};
use bincode::Options;
use blake2::{Blake2s256, Digest};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, time::Duration};
use w1z4rd_brain::{Brain, Neuron, Pool, PoolId};

const MAX_PREFIX: usize = 16_384;
const MAX_PAGE: usize = 128;
const MAX_BYTES: usize = 512 * 1024;
const MAX_RESPONSE: usize = 740 * 1024;
const TOKEN_HEADER: &str = "x-w1z4rd-experience-token";
type Failure = (StatusCode, String);

fn fail(status: StatusCode, message: &str) -> Failure {
    (status, message.into())
}

fn token(headers: &HeaderMap) -> Result<String, Failure> {
    let token = std::env::var("W1Z4RD_EXPERIENCE_TOKEN").unwrap_or_default();
    let supplied = headers.get(TOKEN_HEADER).map_or(&[][..], |value| value.as_bytes());
    if token.len() < 32 || token.len() != supplied.len()
        || token.bytes().zip(supplied).fold(0, |diff, (a, b)| diff | (a ^ b)) != 0 {
        return Err(fail(StatusCode::UNAUTHORIZED, "Experience exchange authentication required."));
    }
    Ok(token)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Blake2s256::digest(bytes))
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, Failure> {
    bincode::serialize(value)
        .map_err(|_| fail(StatusCode::UNPROCESSABLE_ENTITY, "Pool snapshot could not be encoded."))
}

fn schema(pool: &Pool) -> Result<String, Failure> {
    Ok(digest(&encode(&pool.config)?))
}

fn prefix(pool: &Pool, count: usize) -> Result<String, Failure> {
    if count > MAX_PREFIX {
        return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "Prefix exceeds the bounded review limit."));
    }
    let mut hash = Blake2s256::new();
    for index in 0..count {
        let neuron = pool.neuron_body_snapshot(index as u32).ok_or_else(||
            fail(StatusCode::CONFLICT, "Pool prefix contains an unavailable neuron."))?;
        let bytes = encode(&neuron)?;
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Deserialize)]
pub(super) struct ExportQuery {
    start: usize,
}

#[derive(Deserialize, Serialize)]
pub(super) struct ExportPage {
    slots: usize,
    tick: u64,
    persistent: bool,
    schema: String,
    prefix: Option<String>,
    page: String,
}

pub(super) async fn export(
    State(state): State<AppState>, Path(pool_id): Path<PoolId>,
    Query(query): Query<ExportQuery>, headers: HeaderMap,
) -> Result<Json<ExportPage>, Failure> {
    token(&headers)?;
    if std::env::var("W1Z4RD_EXPERIENCE_EXPORT").as_deref() != Ok("1") {
        return Err(fail(StatusCode::FORBIDDEN, "This node has not enabled experience export."));
    }
    let brain = state.brain.lock().await;
    let pool = brain.fabric().pool(pool_id)
        .ok_or_else(|| fail(StatusCode::NOT_FOUND, "Peer does not have the requested pool."))?;
    let pool = pool.read();
    let slots = pool.neuron_count();
    let mut page = Vec::new();
    let mut size = 8usize;
    let checkpoint = if query.start <= slots {
        let checkpoint = prefix(&pool, query.start)?;
        for index in query.start..slots.min(query.start.saturating_add(MAX_PAGE)) {
            let neuron = pool.neuron_body_snapshot(index as u32).ok_or_else(||
                fail(StatusCode::CONFLICT, "Peer page contains an unavailable neuron."))?;
            size += encode(&neuron)?.len();
            if size > MAX_BYTES {
                if page.is_empty() {
                    return Err(fail(StatusCode::PAYLOAD_TOO_LARGE, "One neuron exceeds the bounded page size."));
                }
                break;
            }
            page.push(neuron);
        }
        Some(checkpoint)
    } else {
        None
    };
    Ok(Json(ExportPage {
        slots, tick: brain.fabric().current_tick(), persistent: pool.has_wbrain_store(),
        schema: schema(&pool)?, prefix: checkpoint, page: STANDARD.encode(encode(&page)?),
    }))
}

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
pub(super) struct Review {
    decision: String,
    reason: String,
    local_slots: usize,
    peer_slots: usize,
    peer_tick: u64,
    proposed_neurons: usize,
    payload_bytes: usize,
    local_prefix: String,
    peer_prefix: Option<String>,
    schema: String,
    digest: String,
}

#[derive(Deserialize)]
pub(super) struct InspectRequest {
    peer_url: String,
    expected: Option<Review>,
}

#[derive(Serialize)]
pub(super) struct InspectResponse {
    evidence: Review,
    inserted: usize,
}

async fn fetch_page(peer: &str, pool_id: PoolId, start: usize, token: &str) -> Result<ExportPage, Failure> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(45)).build()
        .map_err(|_| fail(StatusCode::INTERNAL_SERVER_ERROR, "Peer HTTP client setup failed."))?;
    let mut res = client.get(format!("{peer}/cluster/experience/{pool_id}"))
        .query(&[("start", start)]).header(TOKEN_HEADER, token)
        .send().await.map_err(|_| fail(StatusCode::BAD_GATEWAY, "Configured peer did not respond."))?;
    if !res.status().is_success() {
        return Err((StatusCode::BAD_GATEWAY, format!("Peer declined the bounded export (HTTP {}).",res.status())));
    }
    let mut buffer = Vec::new();
    while let Some(bytes) = res.chunk().await
        .map_err(|_| fail(StatusCode::BAD_GATEWAY, "Peer export could not be read."))? {
        if bytes.len() > MAX_RESPONSE.saturating_sub(buffer.len()) {
            return Err(fail(StatusCode::PAYLOAD_TOO_LARGE, "Peer export exceeded the response limit."));
        }
        buffer.extend_from_slice(&bytes);
    }
    serde_json::from_slice(&buffer)
        .map_err(|_| fail(StatusCode::BAD_GATEWAY, "Peer returned an invalid experience page."))
}

fn valid_append(pool_id: PoolId, pool: &Pool, start: usize, neurons: &[Neuron]) -> bool {
    let end = start + neurons.len();
    let mut labels = HashSet::new();
    // A cross-pool reference needs its own lineage proof. A single-pool request
    // cannot establish that another pool's numeric IDs mean the same things.
    neurons.iter().enumerate().all(|(offset, neuron)| {
        neuron.id as usize == start + offset && !neuron.label.is_empty()
            && labels.insert(neuron.label.as_str()) && pool.label_to_id(&neuron.label).is_none()
            && neuron.members.iter().all(|r| r.pool == pool_id && (r.neuron as usize) < end)
            && neuron.terminals.iter().all(|t| {
                t.target.pool == pool_id && (t.target.neuron as usize) < end && t.weight.is_finite()
            })
    })
}

pub(super) async fn inspect_or_apply(
    State(state): State<AppState>, Path(pool_id): Path<PoolId>, headers: HeaderMap,
    Json(request): Json<InspectRequest>,
) -> Result<Json<InspectResponse>, Failure> {
    let secret = token(&headers)?;
    let peer = request.peer_url.trim_end_matches('/');
    let configured = std::env::var("W1Z4RD_EXPERIENCE_PEERS").unwrap_or_default();
    let parsed = reqwest::Url::parse(peer)
        .map_err(|_| fail(StatusCode::BAD_REQUEST, "Invalid configured peer address."))?;
    if !configured.split(',').any(|entry| entry.trim().trim_end_matches('/') == peer)
        || !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none()
        || !parsed.username().is_empty() || parsed.password().is_some()
        || parsed.path() != "/" || parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(fail(StatusCode::FORBIDDEN, "Peer origin is not in this node's exchange allowlist."));
    }
    let start = {
        let brain = state.brain.lock().await;
        let pool = brain.fabric().pool(pool_id)
            .ok_or_else(|| fail(StatusCode::NOT_FOUND, "The selected pool does not exist locally."))?;
        let slots = pool.read().neuron_count();
        if slots > MAX_PREFIX {
            return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "Local pool exceeds the bounded prefix review limit."));
        }
        slots
    };
    let page = fetch_page(peer, pool_id, start, &secret).await?;
    let raw = STANDARD.decode(&page.page)
        .map_err(|_| fail(StatusCode::BAD_GATEWAY, "Peer payload is not valid base64."))?;
    if raw.len() > MAX_BYTES || raw.len() < 8 {
        return Err(fail(StatusCode::PAYLOAD_TOO_LARGE, "Peer payload has an invalid size."));
    }
    let count = u64::from_le_bytes(raw[..8].try_into().unwrap());
    if count > MAX_PAGE as u64 {
        return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "Peer page contains too many neurons."));
    }
    let neurons: Vec<Neuron> = bincode::DefaultOptions::new().with_fixint_encoding()
        .with_limit(MAX_BYTES as u64).reject_trailing_bytes().deserialize(&raw)
        .map_err(|_| fail(StatusCode::UNPROCESSABLE_ENTITY, "Peer payload is not a neuron page."))?;

    let mut brain = state.brain.lock().await;
    let pool = brain.fabric().pool(pool_id)
        .ok_or_else(|| fail(StatusCode::CONFLICT, "Local pool was removed during review."))?;
    let review = {
        let pool = pool.read();
        if pool.neuron_count() != start {
            return Err(fail(StatusCode::CONFLICT, "Local pool changed while checking the peer."));
        }
        let local_prefix = prefix(&pool, start)?;
        let local_schema = schema(&pool)?;
        let (decision, reason) = if !pool.has_wbrain_store() || !page.persistent {
            ("anomaly", "Both pools must use .wbrain storage.")
        } else if page.schema != local_schema {
            ("anomaly", "Pool configuration fingerprints differ.")
        } else if page.slots < start {
            ("anomaly", "Peer is behind the local pool; its prefix is not comparable.")
        } else if page.prefix.as_ref() != Some(&local_prefix) {
            ("anomaly", "Existing neuron histories diverge.")
        } else if start + neurons.len() > page.slots || !valid_append(pool_id, &pool, start, &neurons) {
            ("anomaly", "Page has an invalid ID, duplicate label, or unresolved reference.")
        } else if neurons.is_empty() && page.slots == start {
            ("duplicate", "The peer has the same prefix and no new neurons.")
        } else if neurons.is_empty() {
            ("anomaly", "The peer advertised new neurons but returned an empty page.")
        } else {
            ("compatible", "Pool configurations and existing histories match; the new page is contiguous.")
        };
        Review {
            decision: decision.into(), reason: reason.into(), local_slots: start,
            peer_slots: page.slots, peer_tick: page.tick, proposed_neurons: neurons.len(),
            payload_bytes: raw.len(), local_prefix, peer_prefix: page.prefix,
            schema: local_schema, digest: digest(&raw),
        }
    };
    let Some(expected) = request.expected else {
        return Ok(Json(InspectResponse { evidence: review, inserted: 0 }));
    };
    // Tick is informational; the hashes and inventory, not background time,
    // decide whether the reviewed page still represents the same operation.
    let mut expected = expected;
    expected.peer_tick = review.peer_tick;
    if expected != review || review.decision != "compatible" {
        return Err(fail(StatusCode::CONFLICT, "Approval needs fresh evidence; no page was imported."));
    }
    let inserted = brain.cluster_merge_pool(pool_id, neurons);
    if inserted != review.proposed_neurons {
        return Err(fail(StatusCode::INTERNAL_SERVER_ERROR, "The page was partially applied; inspect the brain before retrying."));
    }
    persist(&mut brain, &state)?;
    Ok(Json(InspectResponse { evidence: review, inserted }))
}

fn persist(brain: &mut Brain, state: &AppState) -> Result<(), Failure> {
    brain.serialize_all_neurons_for_idle().map(|_| ())
        .map_err(|error| {
            tracing::error!(path=%state.checkpoint_path.display(), %error, "Peer page was applied but checkpoint failed");
            fail(StatusCode::INTERNAL_SERVER_ERROR, "Page applied in memory; durability failed. Review before retrying.")
        })
}

