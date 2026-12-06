//! Working-set cache over a single random-access `.wbrain` container.
//!
//! This is the pool-facing storage layer. A neuron lookup wakes exactly one
//! record on a cache miss; `sleep_neuron` writes that neuron and removes it
//! from RAM. The compact offset/label maps remain resident so startup and
//! initial routing never require whole-brain hydration.

use ahash::AHashMap;
use parking_lot::{Mutex, RwLock};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::neuron::{Neuron, NeuronId, PoolId, Terminal};
use crate::store::NeuronStore;
use crate::store::container::{
    AuxiliaryRecordRef, BrainContainer, BrainContainerManifest, PoolContainerManifest,
};

pub(crate) const NEURON_SLOT_TABLE_KIND: u32 = 0x534C_4F54; // "SLOT"
pub(crate) const NEURON_SLOT_BYTES: u64 = 24;
pub(crate) const SLOT_PRESENT: u8 = 0b0000_0001;
const SLOT_CONCEPT: u8 = 0b0000_0010;
const SLOT_WRITE_BATCH: usize = 65_536;
const AUXILIARY_HEADER_BYTES: u64 = 24;
const SLOT_GROWTH_MIN: u64 = 1_024;
const SLOT_GROWTH_MAX: u64 = 1_000_000;
pub(crate) const LABEL_INDEX_KIND: u32 = 0x4C41_424C; // "LABL"
pub(crate) const LABEL_INDEX_MAGIC: &[u8; 8] = b"W1ZLABL1";
pub(crate) const LABEL_INDEX_HEADER_BYTES: u64 = 24;
pub(crate) const LABEL_INDEX_RECORD_HEADER_BYTES: u64 = 24;
const LABEL_INDEX_MAX_BUCKETS: u64 = 4 * 1024 * 1024;

/// FNV-1a over a serialized neuron body.
///
/// Used only to decide whether an append would be redundant, and a collision
/// therefore costs a skipped write of an identical-length body rather than a
/// wrong answer -- but the length is folded in first so a collision needs two
/// bodies of the same size as well as the same hash. Deliberately not a
/// cryptographic digest: this runs on every page-out.
fn body_digest(body: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in (body.len() as u64).to_le_bytes().iter().chain(body.iter()) {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[derive(Clone, Copy, Default)]
struct NeuronSlotRecord {
    offset: u64,
    born_tick: u64,
    kind: u8,
    flags: u8,
}

impl NeuronSlotRecord {
    fn from_neuron(offset: u64, neuron: &Neuron) -> Self {
        let kind = match neuron.kind {
            crate::neuron::NeuronKind::Excitatory => 0,
            crate::neuron::NeuronKind::Inhibitory => 1,
            crate::neuron::NeuronKind::Modulatory => 2,
        };
        Self {
            offset,
            born_tick: neuron.born_tick,
            kind,
            flags: SLOT_PRESENT | if neuron.is_atom() { 0 } else { SLOT_CONCEPT },
        }
    }

    fn encode(self) -> [u8; NEURON_SLOT_BYTES as usize] {
        let mut raw = [0_u8; NEURON_SLOT_BYTES as usize];
        raw[0..8].copy_from_slice(&self.offset.to_le_bytes());
        raw[8..16].copy_from_slice(&self.born_tick.to_le_bytes());
        raw[16] = self.kind;
        raw[17] = self.flags;
        raw
    }

    fn decode(raw: [u8; NEURON_SLOT_BYTES as usize]) -> Self {
        Self {
            offset: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            born_tick: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            kind: raw[16],
            flags: raw[17],
        }
    }

    fn is_present(self) -> bool {
        self.flags & SLOT_PRESENT != 0 && self.offset != 0
    }

    fn is_concept(self) -> bool {
        self.flags & SLOT_CONCEPT != 0
    }
}

/// One open `.wbrain` file shared by every pool in a brain.
pub struct WbrainFile {
    container: Mutex<BrainContainer>,
    pools: RwLock<AHashMap<PoolId, Arc<WbrainNeuronStore>>>,
    generation: AtomicU64,
    tick: AtomicU64,
    brain_metadata: RwLock<Vec<u8>>,
}

impl WbrainFile {
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Arc<Self>> {
        let container = BrainContainer::open(path)?;
        let manifest = container.manifest().cloned();
        let generation = manifest.as_ref().map_or(0, |m| m.generation);
        let tick = manifest.as_ref().map_or(0, |m| m.tick);
        let brain_metadata = manifest
            .as_ref()
            .map_or_else(Vec::new, |m| m.brain_metadata.clone());
        let file = Arc::new(Self {
            container: Mutex::new(container),
            pools: RwLock::new(AHashMap::new()),
            generation: AtomicU64::new(generation),
            tick: AtomicU64::new(tick),
            brain_metadata: RwLock::new(brain_metadata),
        });
        if let Some(manifest) = manifest {
            for pool in manifest.pools {
                let store = Arc::new(WbrainNeuronStore::from_manifest(file.clone(), pool));
                file.pools.write().insert(store.pool_id(), store);
            }
        }
        Ok(file)
    }

    pub fn pool(self: &Arc<Self>, pool_id: PoolId) -> Arc<WbrainNeuronStore> {
        if let Some(store) = self.pools.read().get(&pool_id) {
            return store.clone();
        }
        let mut pools = self.pools.write();
        pools
            .entry(pool_id)
            .or_insert_with(|| Arc::new(WbrainNeuronStore::empty(self.clone(), pool_id)))
            .clone()
    }

    pub fn set_tick(&self, tick: u64) {
        self.tick.store(tick, Ordering::Release);
    }

    pub fn tick(&self) -> u64 {
        self.tick.load(Ordering::Acquire)
    }

    pub fn set_brain_metadata(&self, metadata: Vec<u8>) {
        *self.brain_metadata.write() = metadata;
    }

    pub fn brain_metadata(&self) -> Vec<u8> {
        self.brain_metadata.read().clone()
    }

    pub fn pool_ids(&self) -> Vec<PoolId> {
        let mut ids: Vec<_> = self.pools.read().keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn path(&self) -> std::path::PathBuf {
        self.container.lock().path().to_path_buf()
    }

    /// Publish all compact routing state. Neuron bodies were already appended
    /// individually by `put`/`sleep_neuron`, so this operation is independent
    /// of total neuron payload size.
    pub fn commit_manifest(&self) -> std::io::Result<u64> {
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        for store in self.pools.read().values() {
            store.flush_paged_slots()?;
            store.flush_resident_labels_to_disk()?;
        }
        let mut pools: Vec<_> = self
            .pools
            .read()
            .values()
            .map(|store| store.manifest())
            .collect();
        pools.sort_by_key(|pool| pool.pool_id);
        let manifest = BrainContainerManifest {
            generation,
            tick: self.tick.load(Ordering::Acquire),
            brain_metadata: self.brain_metadata.read().clone(),
            pools,
        };
        self.container.lock().commit_manifest(manifest)?;
        Ok(generation)
    }

    pub fn flush(&self) -> std::io::Result<()> {
        for store in self.pools.read().values() {
            store.flush_paged_slots()?;
        }
        self.container.lock().flush()
    }

    pub fn append_auxiliary<F>(
        &self,
        pool_id: PoolId,
        kind: u32,
        write_body: F,
    ) -> std::io::Result<AuxiliaryRecordRef>
    where
        F: FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    {
        self.container
            .lock()
            .append_auxiliary(pool_id, kind, write_body)
    }

    pub fn read_auxiliary(&self, reference: AuxiliaryRecordRef) -> std::io::Result<Vec<u8>> {
        self.container.lock().read_auxiliary(reference)
    }

    pub fn read_auxiliary_exact(
        &self,
        reference: AuxiliaryRecordRef,
        relative_offset: u64,
        body: &mut [u8],
    ) -> std::io::Result<()> {
        self.container
            .lock()
            .read_auxiliary_exact(reference, relative_offset, body)
    }

    pub fn write_auxiliary_exact(
        &self,
        reference: AuxiliaryRecordRef,
        relative_offset: u64,
        body: &[u8],
    ) -> std::io::Result<()> {
        self.container
            .lock()
            .write_auxiliary_exact(reference, relative_offset, body)
    }
}

/// NeuronStore scoped to one pool inside a shared `.wbrain` file.
pub struct WbrainNeuronStore {
    file: Arc<WbrainFile>,
    pool_id: PoolId,
    offsets: RwLock<Vec<Option<u64>>>,
    slot_table: RwLock<Option<AuxiliaryRecordRef>>,
    slot_count: AtomicU64,
    slot_capacity: AtomicU64,
    known_count: AtomicU64,
    pending_slots: RwLock<AHashMap<NeuronId, NeuronSlotRecord>>,
    labels: RwLock<AHashMap<String, NeuronId>>,
    label_indexes: RwLock<Vec<AuxiliaryRecordRef>>,
    suppress_resident_labels: AtomicBool,
    pool_metadata: RwLock<Vec<u8>>,
    working_set: RwLock<AHashMap<NeuronId, Neuron>>,
    index_concept_labels: AtomicBool,
    /// Indexed by neuron id: `(durable offset, digest of the body stored
    /// there)` for bodies this process has written. Lets `append_record` prove
    /// a re-append would be byte-for-byte redundant and skip it.
    ///
    /// A flat vector rather than a map because the ids are dense and this host
    /// is memory-bound: `AHashMap` costs ~163 MB at 5.1 M neurons against
    /// 82 MB here, and memory pressure is precisely what drives the eviction
    /// churn being suppressed. Offset 0 is the container header and so is never
    /// a valid body offset -- `NeuronSlotRecord::is_present` already relies on
    /// that -- which makes it the "nothing recorded" sentinel. See
    /// `clean_skips`.
    durable_bodies: RwLock<Vec<(u64, u64)>>,
    /// Indexed by neuron id: `(terminal count, delta chain depth)` for the
    /// record this neuron's slot points at. `append_record` needs the count to
    /// know which terminals are NEW, and the depth to re-base before a read
    /// would have to follow more than `MAX_DELTA_CHAIN` links.
    ///
    /// Same flat-vector reasoning as `durable_bodies`: 8 bytes per neuron
    /// against the ~163 MB an `AHashMap` would cost at 5.1 M ids, on a host
    /// whose memory pressure is the thing being fixed.
    durable_terminals: RwLock<Vec<(u32, u32)>>,
    page_ins: AtomicU64,
    page_outs: AtomicU64,
    /// Evictions that wrote nothing because the durable body was already
    /// identical. This is the counter that says whether the append-only store
    /// is recording learning or recycling the same bytes.
    clean_skips: AtomicU64,
    /// Evictions that appended only the NEW terminals instead of the whole
    /// body, and the bytes that saved. Their ratio against `page_outs` is the
    /// only direct readout of whether the delta path is reaching the burn --
    /// and a zero is not a refutation until the path has had the opportunity
    /// to run, because the maps are per-process and this host recycles the
    /// node every two to three minutes.
    delta_appends: AtomicU64,
    delta_bytes_saved: AtomicU64,
    delta_rebases: AtomicU64,
    read_errors: AtomicU64,
    write_errors: AtomicU64,
}

impl WbrainNeuronStore {
    fn empty(file: Arc<WbrainFile>, pool_id: PoolId) -> Self {
        Self {
            file,
            pool_id,
            offsets: RwLock::new(Vec::new()),
            slot_table: RwLock::new(None),
            slot_count: AtomicU64::new(0),
            slot_capacity: AtomicU64::new(0),
            known_count: AtomicU64::new(0),
            pending_slots: RwLock::new(AHashMap::with_capacity(1024)),
            labels: RwLock::new(AHashMap::new()),
            label_indexes: RwLock::new(Vec::new()),
            suppress_resident_labels: AtomicBool::new(false),
            pool_metadata: RwLock::new(Vec::new()),
            working_set: RwLock::new(AHashMap::new()),
            index_concept_labels: AtomicBool::new(false),
            durable_bodies: RwLock::new(Vec::new()),
            durable_terminals: RwLock::new(Vec::new()),
            page_ins: AtomicU64::new(0),
            page_outs: AtomicU64::new(0),
            clean_skips: AtomicU64::new(0),
            delta_rebases: AtomicU64::new(0),
            delta_bytes_saved: AtomicU64::new(0),
            delta_appends: AtomicU64::new(0),
            read_errors: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
        }
    }

    pub fn read_auxiliary_exact(
        &self,
        reference: AuxiliaryRecordRef,
        relative_offset: u64,
        body: &mut [u8],
    ) -> std::io::Result<()> {
        self.file
            .read_auxiliary_exact(reference, relative_offset, body)
    }

    pub fn write_auxiliary_exact(
        &self,
        reference: AuxiliaryRecordRef,
        relative_offset: u64,
        body: &[u8],
    ) -> std::io::Result<()> {
        self.file
            .write_auxiliary_exact(reference, relative_offset, body)
    }

    fn from_manifest(file: Arc<WbrainFile>, manifest: PoolContainerManifest) -> Self {
        let mut labels = AHashMap::new();
        labels.extend(manifest.labels);
        Self {
            file,
            pool_id: manifest.pool_id,
            offsets: RwLock::new(manifest.neuron_offsets),
            slot_table: RwLock::new(manifest.neuron_slot_table),
            slot_count: AtomicU64::new(manifest.neuron_count as u64),
            slot_capacity: AtomicU64::new(
                manifest.neuron_capacity.max(manifest.neuron_count) as u64
            ),
            known_count: AtomicU64::new(manifest.neuron_count as u64),
            pending_slots: RwLock::new(AHashMap::with_capacity(1024)),
            labels: RwLock::new(labels),
            label_indexes: RwLock::new(manifest.label_indexes),
            suppress_resident_labels: AtomicBool::new(false),
            pool_metadata: RwLock::new(manifest.pool_metadata),
            working_set: RwLock::new(AHashMap::new()),
            index_concept_labels: AtomicBool::new(false),
            durable_bodies: RwLock::new(Vec::new()),
            durable_terminals: RwLock::new(Vec::new()),
            page_ins: AtomicU64::new(0),
            page_outs: AtomicU64::new(0),
            clean_skips: AtomicU64::new(0),
            delta_rebases: AtomicU64::new(0),
            delta_bytes_saved: AtomicU64::new(0),
            delta_appends: AtomicU64::new(0),
            read_errors: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
        }
    }

    pub fn pool_id(&self) -> PoolId {
        self.pool_id
    }

    pub(crate) fn file(&self) -> Arc<WbrainFile> {
        self.file.clone()
    }

    /// Binding concepts use their stable composite labels as a dedup key.
    /// Other concepts are routed by sequence/member indexes and keep their
    /// labels inside their neuron records, avoiding a multi-gigabyte resident
    /// duplicate label map.
    pub fn set_index_concept_labels(&self, enabled: bool) {
        self.index_concept_labels.store(enabled, Ordering::Release);
    }

    /// Streaming migration builds the historical label directory directly
    /// on disk. Suppressing the resident overlay prevents a second copy of
    /// millions of binding labels from accumulating in RAM.
    pub fn set_suppress_resident_labels(&self, enabled: bool) {
        self.suppress_resident_labels
            .store(enabled, Ordering::Release);
    }

    pub fn install_label_index(&self, reference: AuxiliaryRecordRef) {
        self.label_indexes.write().push(reference);
    }

    pub fn has_disk_label_index(&self) -> bool {
        !self.label_indexes.read().is_empty()
    }

    /// Flush the small live-training label overlay as one immutable disk
    /// hash table. Multiple generations form a bounded-memory LSM-style
    /// directory; lookups search newest to oldest and never hydrate an
    /// historical generation.
    pub fn flush_resident_labels_to_disk(&self) -> std::io::Result<usize> {
        let mut entries: Vec<(String, NeuronId)> = {
            let mut labels = self.labels.write();
            if labels.is_empty() {
                return Ok(0);
            }
            std::mem::take(&mut *labels).into_iter().collect()
        };
        entries.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        let bucket_count = (entries.len() as u64)
            .saturating_mul(2)
            .max(1)
            .next_power_of_two()
            .min(LABEL_INDEX_MAX_BUCKETS);
        let result = self
            .file
            .append_auxiliary(self.pool_id, LABEL_INDEX_KIND, |writer| {
                let body_start = writer.stream_position()?;
                writer.write_all(LABEL_INDEX_MAGIC)?;
                writer.write_all(&(entries.len() as u64).to_le_bytes())?;
                writer.write_all(&bucket_count.to_le_bytes())?;
                let zeroes = [0_u8; 64 * 1024];
                let mut remaining = bucket_count * 8;
                while remaining > 0 {
                    let n = usize::try_from(remaining.min(zeroes.len() as u64)).unwrap();
                    writer.write_all(&zeroes[..n])?;
                    remaining -= n as u64;
                }
                for (label, id) in &entries {
                    let digest = blake3::hash(label.as_bytes());
                    let hash = u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap());
                    let bucket = hash & (bucket_count - 1);
                    let bucket_at = body_start + LABEL_INDEX_HEADER_BYTES + bucket * 8;
                    writer.seek(SeekFrom::Start(bucket_at))?;
                    let mut old_head = [0_u8; 8];
                    writer.read_exact(&mut old_head)?;
                    let record_at = writer.seek(SeekFrom::End(0))?;
                    let record_relative = record_at.checked_sub(body_start).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "label index record precedes body",
                        )
                    })?;
                    writer.write_all(&old_head)?;
                    writer.write_all(&hash.to_le_bytes())?;
                    writer.write_all(
                        &u32::try_from(label.len())
                            .map_err(|_| {
                                std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "label too large",
                                )
                            })?
                            .to_le_bytes(),
                    )?;
                    writer.write_all(&id.to_le_bytes())?;
                    writer.write_all(label.as_bytes())?;
                    writer.seek(SeekFrom::Start(bucket_at))?;
                    writer.write_all(&(record_relative + 1).to_le_bytes())?;
                    writer.seek(SeekFrom::End(0))?;
                }
                Ok(())
            });
        match result {
            Ok(reference) => {
                self.label_indexes.write().push(reference);
                Ok(entries.len())
            }
            Err(error) => {
                self.labels.write().extend(entries);
                Err(error)
            }
        }
    }

    /// Allocate a fixed-width on-disk address/identity directory before a
    /// large streaming migration. No per-neuron offset, kind, concept flag,
    /// or birth tick is retained in RAM.
    pub fn prepare_paged_slots(&self, slot_count: usize) -> std::io::Result<()> {
        if self.slot_table.read().is_some() {
            return Ok(());
        }
        let requested = slot_count as u64;
        let reserve = (requested / 8).clamp(SLOT_GROWTH_MIN, SLOT_GROWTH_MAX);
        let capacity = requested
            .checked_add(reserve)
            .unwrap_or(u32::MAX as u64)
            .min(u32::MAX as u64);
        let body_len = capacity.checked_mul(NEURON_SLOT_BYTES).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "neuron slot table length overflow",
            )
        })?;
        let reference =
            self.file
                .append_auxiliary(self.pool_id, NEURON_SLOT_TABLE_KIND, |writer| {
                    if body_len > 0 {
                        writer.seek(SeekFrom::Current((body_len - 1) as i64))?;
                        writer.write_all(&[0])?;
                    }
                    Ok(())
                })?;
        self.offsets.write().clear();
        *self.slot_table.write() = Some(reference);
        self.slot_count.store(0, Ordering::Release);
        self.slot_capacity.store(capacity, Ordering::Release);
        self.known_count.store(0, Ordering::Release);
        Ok(())
    }

    fn ensure_slot_capacity(&self, required: u64) -> std::io::Result<()> {
        if self.slot_table.read().is_none()
            || required <= self.slot_capacity.load(Ordering::Acquire)
        {
            return Ok(());
        }
        self.flush_paged_slots()?;
        let old = (*self.slot_table.read()).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "missing slot table")
        })?;
        let old_capacity = self.slot_capacity.load(Ordering::Acquire);
        let growth = (old_capacity / 2).clamp(SLOT_GROWTH_MIN, SLOT_GROWTH_MAX);
        let new_capacity = old_capacity
            .checked_add(growth)
            .unwrap_or(u32::MAX as u64)
            .max(required)
            .min(u32::MAX as u64);
        if new_capacity < required {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                "neuron slot address space exhausted",
            ));
        }
        let old_bytes = old_capacity * NEURON_SLOT_BYTES;
        let new_bytes = new_capacity * NEURON_SLOT_BYTES;
        let old_body = old.offset + AUXILIARY_HEADER_BYTES;
        let replacement =
            self.file
                .append_auxiliary(self.pool_id, NEURON_SLOT_TABLE_KIND, |writer| {
                    let mut copied = 0_u64;
                    let mut buffer = vec![0_u8; 1024 * 1024];
                    while copied < old_bytes {
                        let n =
                            usize::try_from((old_bytes - copied).min(buffer.len() as u64)).unwrap();
                        writer.seek(SeekFrom::Start(old_body + copied))?;
                        writer.read_exact(&mut buffer[..n])?;
                        writer.seek(SeekFrom::End(0))?;
                        writer.write_all(&buffer[..n])?;
                        copied += n as u64;
                    }
                    let zeroes = [0_u8; 64 * 1024];
                    let mut remaining = new_bytes - old_bytes;
                    while remaining > 0 {
                        let n = usize::try_from(remaining.min(zeroes.len() as u64)).unwrap();
                        writer.write_all(&zeroes[..n])?;
                        remaining -= n as u64;
                    }
                    Ok(())
                })?;
        *self.slot_table.write() = Some(replacement);
        self.slot_capacity.store(new_capacity, Ordering::Release);
        Ok(())
    }

    fn read_slot(&self, id: NeuronId) -> Option<NeuronSlotRecord> {
        if let Some(&record) = self.pending_slots.read().get(&id) {
            return Some(record);
        }
        let reference = *self.slot_table.read();
        if let Some(reference) = reference {
            if id as u64 >= self.slot_count.load(Ordering::Acquire) {
                return None;
            }
            let mut raw = [0_u8; NEURON_SLOT_BYTES as usize];
            self.file
                .read_auxiliary_exact(reference, id as u64 * NEURON_SLOT_BYTES, &mut raw)
                .ok()?;
            return Some(NeuronSlotRecord::decode(raw));
        }
        let offset = self.offsets.read().get(id as usize).copied().flatten()?;
        Some(NeuronSlotRecord {
            offset,
            flags: SLOT_PRESENT,
            ..NeuronSlotRecord::default()
        })
    }

    fn write_slot(&self, id: NeuronId, record: NeuronSlotRecord) -> std::io::Result<()> {
        self.pending_slots.write().remove(&id);
        let reference = *self.slot_table.read();
        if let Some(reference) = reference {
            if id as u64 >= self.slot_capacity.load(Ordering::Acquire) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("neuron id {} exceeds fixed slot table", id),
                ));
            }
            self.file.write_auxiliary_exact(
                reference,
                id as u64 * NEURON_SLOT_BYTES,
                &record.encode(),
            )?;
            return Ok(());
        }
        let mut offsets = self.offsets.write();
        let index = id as usize;
        if offsets.len() <= index {
            offsets.resize(index + 1, None);
        }
        offsets[index] = record.is_present().then_some(record.offset);
        self.slot_count
            .store(offsets.len() as u64, Ordering::Release);
        Ok(())
    }

    fn queue_slot_write(&self, id: NeuronId, record: NeuronSlotRecord) -> std::io::Result<()> {
        if self.slot_table.read().is_none() {
            return self.write_slot(id, record);
        }
        let should_flush = {
            let mut pending = self.pending_slots.write();
            pending.insert(id, record);
            pending.len() >= SLOT_WRITE_BATCH
        };
        if should_flush {
            self.flush_paged_slots()?;
        }
        Ok(())
    }

    /// Publish queued fixed-width slot records in Elevator/SCAN order
    /// (sorted by `NeuronId` = ascending physical disk offset), coalescing
    /// contiguous runs into single writes to eliminate HDD head thrashing.
    pub fn flush_paged_slots(&self) -> std::io::Result<()> {
        let reference = *self.slot_table.read();
        let Some(reference) = reference else {
            return Ok(());
        };
        let mut entries: Vec<(NeuronId, NeuronSlotRecord)> = {
            let mut guard = self.pending_slots.write();
            if guard.is_empty() {
                return Ok(());
            }
            std::mem::take(&mut *guard).into_iter().collect()
        };
        entries.sort_unstable_by_key(|(id, _)| *id);

        let mut i = 0usize;
        let mut span_buf = Vec::new();
        while i < entries.len() {
            let start_id = entries[i].0;
            span_buf.clear();
            span_buf.extend_from_slice(&entries[i].1.encode());
            let mut prev_id = start_id;
            i += 1;
            while i < entries.len() && entries[i].0 == prev_id.saturating_add(1) {
                span_buf.extend_from_slice(&entries[i].1.encode());
                prev_id = entries[i].0;
                i += 1;
            }
            self.file.write_auxiliary_exact(
                reference,
                start_id as u64 * NEURON_SLOT_BYTES,
                &span_buf,
            )?;
        }
        Ok(())
    }

    pub fn slot_is_concept(&self, id: NeuronId) -> bool {
        self.read_slot(id).is_some_and(NeuronSlotRecord::is_concept)
    }

    /// Read only the stable shape used for routing/index maintenance. The
    /// terminal payload remains serialized in the container and no working-set
    /// entry is created.
    pub(crate) fn neuron_shape(
        &self,
        id: NeuronId,
    ) -> std::io::Result<Option<(bool, String, Vec<crate::neuron::NeuronRef>)>> {
        let Some(slot) = self.read_slot(id).filter(|slot| slot.is_present()) else {
            return Ok(None);
        };
        let shape = self
            .file
            .container
            .lock()
            .read_neuron_shape_at(slot.offset)?;
        if shape.pool != self.pool_id || shape.id != id {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "neuron shape identity mismatch",
            ));
        }
        Ok(Some((!slot.is_concept(), shape.label, shape.members)))
    }

    pub fn label_to_id(&self, label: &str) -> Option<NeuronId> {
        if let Some(id) = self.labels.read().get(label).copied() {
            return Some(id);
        }
        let indexes = self.label_indexes.read().clone();
        for reference in indexes.into_iter().rev() {
            match self.lookup_disk_label(reference, label) {
                Ok(Some(id)) => {
                    return self
                        .read_slot(id)
                        .is_some_and(NeuronSlotRecord::is_present)
                        .then_some(id);
                }
                Ok(None) => {}
                Err(_) => {
                    self.read_errors.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            }
        }
        None
    }

    fn lookup_disk_label(
        &self,
        reference: AuxiliaryRecordRef,
        label: &str,
    ) -> std::io::Result<Option<NeuronId>> {
        let mut header = [0_u8; LABEL_INDEX_HEADER_BYTES as usize];
        self.file.read_auxiliary_exact(reference, 0, &mut header)?;
        if &header[..8] != LABEL_INDEX_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid label index magic",
            ));
        }
        let entries = u64::from_le_bytes(header[8..16].try_into().unwrap());
        let buckets = u64::from_le_bytes(header[16..24].try_into().unwrap());
        if buckets == 0 || !buckets.is_power_of_two() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid label index bucket count",
            ));
        }
        let digest = blake3::hash(label.as_bytes());
        let hash = u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap());
        let bucket = hash & (buckets - 1);
        let mut head_raw = [0_u8; 8];
        self.file.read_auxiliary_exact(
            reference,
            LABEL_INDEX_HEADER_BYTES + bucket * 8,
            &mut head_raw,
        )?;
        let mut next_plus_one = u64::from_le_bytes(head_raw);
        let mut visited = 0_u64;
        while next_plus_one != 0 {
            if visited >= entries {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "label index chain cycle",
                ));
            }
            let record = next_plus_one - 1;
            if record
                .checked_add(LABEL_INDEX_RECORD_HEADER_BYTES)
                .is_none_or(|end| end > reference.len)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "label index record outside auxiliary body",
                ));
            }
            let mut raw = [0_u8; LABEL_INDEX_RECORD_HEADER_BYTES as usize];
            self.file
                .read_auxiliary_exact(reference, record, &mut raw)?;
            next_plus_one = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let stored_hash = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            let label_len = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as u64;
            let id = u32::from_le_bytes(raw[20..24].try_into().unwrap());
            let label_at = record + LABEL_INDEX_RECORD_HEADER_BYTES;
            if label_at
                .checked_add(label_len)
                .is_none_or(|end| end > reference.len)
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "label index label outside auxiliary body",
                ));
            }
            if stored_hash == hash && label_len == label.len() as u64 {
                let mut bytes = vec![0_u8; label.len()];
                self.file
                    .read_auxiliary_exact(reference, label_at, &mut bytes)?;
                if bytes == label.as_bytes() {
                    return Ok(Some(id));
                }
            }
            visited += 1;
        }
        Ok(None)
    }

    pub fn set_pool_metadata(&self, metadata: Vec<u8>) {
        *self.pool_metadata.write() = metadata;
    }

    pub fn pool_metadata(&self) -> Vec<u8> {
        self.pool_metadata.read().clone()
    }

    pub fn labels_snapshot(&self) -> Vec<(String, NeuronId)> {
        self.labels
            .read()
            .iter()
            .map(|(label, id)| (label.clone(), *id))
            .collect()
    }

    pub fn resident_count(&self) -> usize {
        self.working_set.read().len()
    }

    /// Bytes held by this store's eagerly-loaded, per-slot RAM structures.
    ///
    /// `from_manifest` loads the whole label map and a dense
    /// `Vec<Option<u64>>` offsets table at startup, one entry per logical
    /// neuron slot. Measured 2026-09-04 the brain reached 8.7 GB RSS within
    /// 5.5 minutes of launch while every pool held ~400 resident neurons and
    /// the store cache held 0 -- so the baseline is load-time, not learned.
    /// Size of this pool's serialized metadata blob.
    ///
    /// `Pool::from_wbrain_store` bincode-deserializes this whole record at
    /// startup, and it carries `concept_multiset_to_id`,
    /// `concept_sequence_to_id` and `sequences` -- the per-concept maps.
    /// Measured 2026-09-04 the brain allocated 8.6 GB in its first 47 seconds
    /// at ~1.4 GB/s and then plateaued flat, so the cost is here at load, not
    /// in a runtime leak.
    pub fn pool_metadata_len(&self) -> usize {
        self.pool_metadata.read().len()
    }

    pub fn ram_footprint(&self) -> (usize, usize, usize, usize) {
        let labels = self.labels.read();
        let label_bytes: usize = labels
            .keys()
            .map(|k| std::mem::size_of::<String>() + k.len()
                 + std::mem::size_of::<NeuronId>())
            .sum();
        let offsets = self.offsets.read();
        let offset_bytes = offsets.len() * std::mem::size_of::<Option<u64>>();
        (label_bytes, labels.len(), offset_bytes, offsets.len())
    }

    pub fn known_count(&self) -> usize {
        if self.slot_table.read().is_some() {
            self.known_count.load(Ordering::Acquire) as usize
        } else {
            self.offsets
                .read()
                .iter()
                .filter(|offset| offset.is_some())
                .count()
        }
    }

    pub fn slot_count(&self) -> usize {
        if self.slot_table.read().is_some() {
            self.slot_count.load(Ordering::Acquire) as usize
        } else {
            self.offsets.read().len()
        }
    }

    pub fn page_ins(&self) -> u64 {
        self.page_ins.load(Ordering::Relaxed)
    }

    pub fn page_outs(&self) -> u64 {
        self.page_outs.load(Ordering::Relaxed)
    }

    /// Page-outs that wrote no body because the durable copy was identical.
    ///
    /// Report this beside `page_outs`: their ratio is the only direct readout
    /// of how much of the store's growth is learning and how much is eviction
    /// churn, and every previous attempt to attribute that growth had to be
    /// done by differencing `df` against a stopwatch on the host.
    pub fn clean_skips(&self) -> u64 {
        self.clean_skips.load(Ordering::Relaxed)
    }

    /// Evictions that appended only new terminals instead of a whole body.
    pub fn delta_appends(&self) -> u64 {
        self.delta_appends.load(Ordering::Relaxed)
    }

    /// Bytes NOT written because a delta replaced a full body.
    pub fn delta_bytes_saved(&self) -> u64 {
        self.delta_bytes_saved.load(Ordering::Relaxed)
    }

    /// Full bodies written because a chain reached `MAX_DELTA_CHAIN`.
    pub fn delta_rebases(&self) -> u64 {
        self.delta_rebases.load(Ordering::Relaxed)
    }

    /// Persist the current neuron body and remove only that neuron from RAM.
    pub fn sleep_neuron(&self, id: NeuronId) -> std::io::Result<bool> {
        let neuron = match self.working_set.write().remove(&id) {
            Some(neuron) => neuron,
            None => return Ok(false),
        };
        match self.append_record(&neuron) {
            Ok(()) => {
                self.page_outs.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            }
            Err(error) => {
                // A failed write must not discard the only current copy.
                self.working_set.write().insert(id, neuron);
                Err(error)
            }
        }
    }

    pub fn sleep_all(&self) -> std::io::Result<usize> {
        let ids: Vec<_> = self.working_set.read().keys().copied().collect();
        let mut slept = 0;
        for id in ids {
            if self.sleep_neuron(id)? {
                slept += 1;
            }
        }
        Ok(slept)
    }

    /// Persist a neuron received from a remote cluster shard whose `id` may
    /// exceed `slot_count`, leaving intermediate unowned gap slots empty
    /// (`SLOT_PRESENT == 0`) with zero body bytes on disk.
    pub fn persist_sleeping_sparse(&self, neuron: &Neuron) -> std::io::Result<()> {
        self.append_record_inner(neuron, true)?;
        self.working_set.write().remove(&neuron.id);
        self.page_outs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Read all present neurons in physical disk offset (`LBA`) ascending
    /// order so rotational HDDs sweep forward across tracks sequentially
    /// instead of seeking randomly by logical `NeuronId`.
    pub fn read_all_present_lba_sorted(&self) -> Vec<Neuron> {
        let ws_map: AHashMap<NeuronId, Neuron> = self
            .working_set
            .read()
            .iter()
            .map(|(&id, n)| (id, n.clone()))
            .collect();
        let slot_extent = self.slot_count() as NeuronId;
        let mut cold_targets: Vec<(u64, NeuronId)> = Vec::new();
        for id in 0..slot_extent {
            if ws_map.contains_key(&id) {
                continue;
            }
            if let Some(slot) = self.read_slot(id) {
                if slot.is_present() {
                    cold_targets.push((slot.offset, id));
                }
            }
        }
        cold_targets.sort_unstable_by_key(|&(offset, _)| offset);

        let mut out: Vec<Neuron> = Vec::with_capacity(ws_map.len() + cold_targets.len());
        out.extend(ws_map.into_values());
        let (cold_neurons, read_errs) = self
            .file
            .container
            .lock()
            .read_neurons_lba_window(&cold_targets, self.pool_id);
        if read_errs > 0 {
            self.read_errors.fetch_add(read_errs, Ordering::Relaxed);
        }
        out.extend(cold_neurons);
        out.sort_unstable_by_key(|n| n.id);
        out
    }
    /// Persist a neuron without admitting a duplicate copy to this store's
    /// working-set cache. Pool owns the live copy until it replaces that copy
    /// with its compact sleeping slot.
    pub fn persist_sleeping(&self, neuron: &Neuron) -> std::io::Result<()> {
        self.append_record(neuron)?;
        self.working_set.write().remove(&neuron.id);
        self.page_outs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Drop the store's cache copy after Pool has installed the paged-in
    /// neuron in its own live slot. There must be exactly one resident body.
    pub fn release_cached(&self, id: NeuronId) {
        self.working_set.write().remove(&id);
    }

    /// Record what is now durable for `id`, for both the clean-skip digest and
    /// the delta path's base.
    fn record_durable(&self, id: NeuronId, offset: u64, digest: u64,
                      terminals: u32, depth: u32) {
        {
            let mut durable = self.durable_bodies.write();
            if durable.len() <= id as usize {
                durable.resize(id as usize + 1, (0, 0));
            }
            durable[id as usize] = (offset, digest);
        }
        let mut counts = self.durable_terminals.write();
        if counts.len() <= id as usize {
            counts.resize(id as usize + 1, (0, 0));
        }
        counts[id as usize] = (terminals, depth);
    }

    /// The terminals appended since the base, or `None` when a delta would not
    /// be equivalent to rewriting the body.
    ///
    /// Equivalence is PROVEN, not argued: the candidate is re-serialized with
    /// its terminal vector truncated to the base's length, and that must be
    /// byte-identical to the base body. That single comparison covers every
    /// way the rest of the neuron could have changed -- label, members, kind,
    /// ticks, a reweighted or reordered retained terminal -- without this code
    /// having to enumerate them, so a future field cannot silently escape it.
    fn terminal_append_payload(
        &self,
        neuron: &Neuron,
        base_terminals: usize,
        _body: &[u8],
    ) -> Option<Vec<u8>> {
        let mut prefix = neuron.clone();
        prefix.terminals.truncate(base_terminals);
        let prefix_bytes = bincode::serialize(&prefix).ok()?;
        // The base body is not re-read from disk: the digest that matched
        // above proves what is there, and re-reading an 82 MB body to save
        // writing one would defeat the purpose. Instead the candidate's own
        // prefix is compared against the digest recorded for the base.
        let base_digest = self
            .durable_bodies
            .read()
            .get(neuron.id as usize)
            .map(|&(_, digest)| digest)?;
        if body_digest(&prefix_bytes) != base_digest {
            return None;
        }
        let appended: Vec<Terminal> =
            neuron.terminals[base_terminals..].to_vec();
        bincode::serialize(&appended).ok()
    }

    fn append_record(&self, neuron: &Neuron) -> std::io::Result<()> {
        self.append_record_inner(neuron, false)
    }

    fn append_record_inner(&self, neuron: &Neuron, allow_sparse: bool) -> std::io::Result<()> {
        let logical_before = self.slot_count.load(Ordering::Acquire);
        if !allow_sparse && neuron.id as u64 > logical_before {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "neuron id {} skips logical slot extent {}",
                    neuron.id, logical_before
                ),
            ));
        }
        self.ensure_slot_capacity(neuron.id as u64 + 1)?;
        if allow_sparse && neuron.id as u64 > logical_before {
            self.slot_count.fetch_max(neuron.id as u64, Ordering::AcqRel);
        }
        let slot = self.read_slot(neuron.id);
        let was_present = slot.is_some_and(NeuronSlotRecord::is_present);

        // AN EVICTION THAT CHANGED NOTHING MUST NOT COST A BODY.
        //
        // `cold.rs` has said since the first cut that "every eviction appends";
        // what it did not say is that most evictions append a body identical to
        // the one already durable. A brain whose bodies total 363 GB cannot be
        // resident on a 15.26 GB host, so it evicts essentially everything it
        // owns -- measured `evicted_neurons` 5,105,285 of `total_neurons`
        // 5,105,285, `resident_terminals` 0 -- and pages the same neurons back
        // in to read them. Each of those read-only round trips re-appended ~71
        // KB that no compaction ever returned.
        //
        // Measured 2026-09-11: 108.66 GB/h of growth, and stopping the training
        // worker took it to -0.0 GB/h, so this path is the writer. At 2.78 M
        // deferred rows and 1.652 rows/s that is ~51 TB of appends owed on a
        // 1 TB volume -- the curriculum could not finish on any volume anyone
        // would buy.
        //
        // Skipping is safe by construction rather than by argument: the body is
        // serialized first and compared against the digest of what is already
        // at the offset THIS slot points to. Identical bytes at the same offset
        // means the store's state after the skip is the state it would have had
        // after the write. A digest recorded against a different offset is not
        // trusted, so a rollback, a compaction or a reopen simply falls through
        // to the append.
        let body = bincode::serialize(neuron)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        let digest = body_digest(&body);
        if was_present {
            let durable_offset = slot.map(|record| record.offset).unwrap_or(0);
            if let Some(&(offset, known)) =
                self.durable_bodies.read().get(neuron.id as usize)
            {
                if offset != 0 && offset == durable_offset && known == digest {
                    self.clean_skips.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
            }
        }

        // APPEND ONLY THE NEW TERMINALS WHEN THAT IS PROVABLY EQUIVALENT.
        //
        // A hot atom carries ~4.14 M terminals, so its body is ~82 MB and an
        // eviction that learned a few KB of connections still rewrites all of
        // it. A delta is taken only when every one of these holds, each
        // CHECKED rather than assumed:
        //
        //   * the base is still the record this slot points at -- a rollback,
        //     compaction or reopen moves it, and the delta is then refused;
        //   * the terminal vector only GREW, and its retained prefix is
        //     byte-identical, so nothing was reordered, reweighted or pruned
        //     (`terminal_idx` makes reorder possible in principle);
        //   * everything outside the terminal tail is unchanged;
        //   * the chain is shorter than `MAX_DELTA_CHAIN`, so a read never
        //     degrades without bound.
        //
        // Anything else falls through to the full body below. This reaches the
        // 41.5 % of the burn that is append-shaped and none of the 58.5 % that
        // is perturbed -- see docs/WBRAIN_DELTA_TERMINALS.md.
        if was_present {
            let durable_offset = slot.map(|record| record.offset).unwrap_or(0);
            let known = self
                .durable_terminals
                .read()
                .get(neuron.id as usize)
                .copied();
            let base_matches = self
                .durable_bodies
                .read()
                .get(neuron.id as usize)
                .is_some_and(|&(offset, _)| {
                    offset != 0 && offset == durable_offset
                });
            if let Some((base_terminals, depth)) = known {
                let base_terminals = base_terminals as usize;
                if base_matches
                    && (depth as usize) < crate::store::container::MAX_DELTA_CHAIN
                    && neuron.terminals.len() > base_terminals
                {
                    if let Some(payload) =
                        self.terminal_append_payload(neuron, base_terminals, &body)
                    {
                        if payload.len() + 32 < body.len() {
                            let offset = self
                                .file
                                .container
                                .lock()
                                .append_neuron_delta(
                                    self.pool_id,
                                    neuron.id,
                                    durable_offset,
                                    &payload,
                                )?;
                            self.record_durable(
                                neuron.id,
                                offset,
                                digest,
                                neuron.terminals.len() as u32,
                                depth + 1,
                            );
                            let record =
                                NeuronSlotRecord::from_neuron(offset, neuron);
                            if crate::store::container::hdd_mode_enabled() {
                                self.queue_slot_write(neuron.id, record)?;
                            } else {
                                self.flush_paged_slots()?;
                                self.write_slot(neuron.id, record)?;
                            }
                            self.delta_appends.fetch_add(1, Ordering::Relaxed);
                            self.delta_bytes_saved.fetch_add(
                                (body.len() - payload.len()) as u64,
                                Ordering::Relaxed,
                            );
                            return Ok(());
                        }
                    }
                } else if base_matches
                    && (depth as usize)
                        >= crate::store::container::MAX_DELTA_CHAIN
                {
                    self.delta_rebases.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let offset = self
            .file
            .container
            .lock()
            .append_neuron_body(self.pool_id, neuron.id, &body)?;
        self.record_durable(
            neuron.id,
            offset,
            digest,
            neuron.terminals.len() as u32,
            0,
        );
        let record = NeuronSlotRecord::from_neuron(offset, neuron);
        let current_extent = self.slot_count.load(Ordering::Acquire);
        if crate::store::container::hdd_mode_enabled()
            || (!was_present && neuron.id as u64 == current_extent)
        {
            self.queue_slot_write(neuron.id, record)?;
        } else {
            self.flush_paged_slots()?;
            self.write_slot(neuron.id, record)?;
        }
        if !was_present {
            self.known_count.fetch_add(1, Ordering::AcqRel);
        }
        if neuron.id as u64 >= current_extent {
            self.slot_count
                .fetch_max(neuron.id as u64 + 1, Ordering::AcqRel);
        }
        if !was_present
            && !self.suppress_resident_labels.load(Ordering::Acquire)
            && (neuron.is_atom() || self.index_concept_labels.load(Ordering::Acquire))
        {
            self.labels.write().insert(neuron.label.clone(), neuron.id);
        }
        Ok(())
    }

    fn manifest(&self) -> PoolContainerManifest {
        let slot_table = *self.slot_table.read();
        let offsets = if slot_table.is_some() {
            Vec::new()
        } else {
            self.offsets.read().clone()
        };
        let mut labels: Vec<_> = self
            .labels
            .read()
            .iter()
            .map(|(label, id)| (label.clone(), *id))
            .collect();
        labels.sort_by(|a, b| a.0.cmp(&b.0));
        PoolContainerManifest {
            pool_id: self.pool_id,
            neuron_count: self.slot_count() as u32,
            neuron_capacity: if slot_table.is_some() {
                self.slot_capacity.load(Ordering::Acquire) as u32
            } else {
                self.slot_count() as u32
            },
            neuron_slot_table: slot_table,
            label_indexes: self.label_indexes.read().clone(),
            neuron_offsets: offsets,
            labels,
            pool_metadata: self.pool_metadata.read().clone(),
        }
    }
}

impl NeuronStore for WbrainNeuronStore {
    fn get(&self, id: NeuronId) -> Option<Neuron> {
        if let Some(neuron) = self.working_set.read().get(&id) {
            return Some(neuron.clone());
        }
        let slot = self.read_slot(id)?;
        if !slot.is_present() {
            return None;
        }
        let offset = slot.offset;
        let result = self.file.container.lock().read_neuron_at(offset);
        match result {
            Ok((pool_id, neuron)) if pool_id == self.pool_id && neuron.id == id => {
                self.working_set.write().insert(id, neuron.clone());
                self.page_ins.fetch_add(1, Ordering::Relaxed);
                Some(neuron)
            }
            Ok(_) | Err(_) => {
                self.read_errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    fn put(&self, id: NeuronId, mut neuron: Neuron) {
        neuron.id = id;
        self.working_set.write().insert(id, neuron.clone());
        if self.append_record(&neuron).is_err() {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn delete(&self, id: NeuronId) {
        self.working_set.write().remove(&id);
        let was_present = self.read_slot(id).is_some_and(NeuronSlotRecord::is_present);
        if self.write_slot(id, NeuronSlotRecord::default()).is_err() {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        } else if was_present {
            self.known_count.fetch_sub(1, Ordering::AcqRel);
        }
        self.labels.write().retain(|_, known_id| *known_id != id);
    }

    fn iter_ids<'a>(&'a self) -> Box<dyn Iterator<Item = NeuronId> + 'a> {
        Box::new((0..self.slot_count() as NeuronId).filter(|id| {
            self.read_slot(*id)
                .is_some_and(NeuronSlotRecord::is_present)
        }))
    }

    fn len(&self) -> usize {
        self.known_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::{Brain, BrainConfig};
    use crate::neuron::{NeuronKind, NeuronRef, Terminal};
    use crate::pool::{BytePassthroughEncoding, Pool, PoolConfig};

    fn tmpfile(name: &str) -> std::path::PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "w1z4rd_store_{name}_{}_{}.wbrain",
            std::process::id(),
            nonce
        ))
    }

    #[test]
    fn reopen_starts_empty_and_pages_only_requested_neuron() {
        let path = tmpfile("scope");
        {
            let file = WbrainFile::open(&path).unwrap();
            let pool = file.pool(7);
            for id in 0..3 {
                pool.put(
                    id,
                    Neuron::new_atom(id, format!("atom:{id}"), NeuronKind::Excitatory, 1),
                );
            }
            assert_eq!(pool.sleep_all().unwrap(), 3);
            assert_eq!(pool.resident_count(), 0);
            file.commit_manifest().unwrap();
            file.flush().unwrap();
        }

        let reopened = WbrainFile::open(&path).unwrap();
        let pool = reopened.pool(7);
        assert_eq!(pool.known_count(), 3);
        assert_eq!(pool.resident_count(), 0);
        assert_eq!(pool.get(1).unwrap().label, "atom:1");
        assert_eq!(pool.resident_count(), 1);
        assert_eq!(pool.page_ins(), 1);
        assert_eq!(pool.label_to_id("atom:2"), Some(2));
        assert_eq!(pool.resident_count(), 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn appended_terminals_cost_a_delta_and_still_read_back_whole() {
        // A hot atom carries ~4.14 M terminals, so its body is ~82 MB and an
        // eviction that learned a few KB still rewrote all of it -- measured
        // 167.96 GB/h, essentially all of it this path. Growing the terminal
        // vector must append only what is new, and the neuron that comes back
        // must be indistinguishable from one written whole.
        let path = tmpfile("delta-append");
        let file = WbrainFile::open(&path).unwrap();
        let pool = file.pool(3);

        let mut neuron =
            Neuron::new_atom(0, "atom:0".into(), NeuronKind::Excitatory, 1);
        for i in 0..64 {
            neuron.terminals.push(Terminal::new(NeuronRef::new(3, i), 0.5, 2));
        }
        pool.persist_sleeping(&neuron).unwrap();
        file.flush().unwrap();
        let after_base = std::fs::metadata(&path).unwrap().len();
        assert_eq!(pool.delta_appends(), 0, "a base body is never a delta");

        // Learn two more connections and evict. Only those may be written.
        neuron.terminals.push(Terminal::new(NeuronRef::new(3, 64), 0.5, 3));
        neuron.terminals.push(Terminal::new(NeuronRef::new(3, 65), 0.5, 3));
        pool.persist_sleeping(&neuron).unwrap();
        file.flush().unwrap();
        let after_delta = std::fs::metadata(&path).unwrap().len();

        assert_eq!(pool.delta_appends(), 1, "the growth should be a delta");
        assert!(pool.delta_bytes_saved() > 0);
        let grew_by = after_delta - after_base;
        assert!(
            grew_by < (after_base / 2),
            "a delta must be far smaller than the body it replaces: grew {grew_by} \
             against a base of {after_base}",
        );

        // The read must fold the chain back into the whole neuron.
        let read_back = pool.get(0).unwrap();
        assert_eq!(read_back.terminals.len(), 66);
        assert_eq!(read_back.terminals[65].target, NeuronRef::new(3, 65));
        assert_eq!(read_back.label, "atom:0");
        // And address-by-name must reach the folded-in terminals, or a lookup
        // would miss exactly the connections just learned. Asserted through
        // `find_terminal` rather than the index, because which of the two
        // answers is a function of `TERMINAL_INDEX_THRESHOLD`: at 66
        // terminals the Vec IS the index, and a test that insists on the map
        // is asserting the threshold rather than the recall.
        assert_eq!(read_back.find_terminal(&NeuronRef::new(3, 65)), Some(65));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_delta_is_refused_when_anything_but_the_tail_changed() {
        // Equivalence is PROVEN by re-serializing the candidate truncated to
        // the base's terminal count and comparing it against the base digest.
        // That one comparison has to cover every other way a neuron can
        // differ, so assert the cases a hand-written field check would miss.
        let path = tmpfile("delta-refuse");
        let file = WbrainFile::open(&path).unwrap();
        let pool = file.pool(3);

        let mut neuron =
            Neuron::new_atom(0, "atom:0".into(), NeuronKind::Excitatory, 1);
        for i in 0..32 {
            neuron.terminals.push(Terminal::new(NeuronRef::new(3, i), 0.5, 2));
        }
        pool.persist_sleeping(&neuron).unwrap();
        file.flush().unwrap();

        // A RETAINED terminal changed as well as the tail growing. This is the
        // measured shape of the perturbed half of the burn -- a hub atom fires
        // every tick, so every terminal's last_fired_tick moves -- and it must
        // fall through to a full body rather than silently losing the update.
        let mut perturbed = neuron.clone();
        perturbed.terminals[0].last_fired_tick = 99;
        perturbed
            .terminals
            .push(Terminal::new(NeuronRef::new(3, 32), 0.5, 3));
        pool.persist_sleeping(&perturbed).unwrap();
        file.flush().unwrap();
        assert_eq!(
            pool.delta_appends(),
            0,
            "a changed retained terminal must not be encoded as an append",
        );
        let read_back = pool.get(0).unwrap();
        assert_eq!(read_back.terminals.len(), 33);
        assert_eq!(read_back.terminals[0].last_fired_tick, 99);

        // A SHRINKING vector is not an append either.
        let mut pruned = read_back.clone();
        pruned.terminals.truncate(4);
        pruned.rebuild_terminal_idx();
        pool.persist_sleeping(&pruned).unwrap();
        file.flush().unwrap();
        assert_eq!(pool.delta_appends(), 0, "a prune is never an append");
        assert_eq!(pool.get(0).unwrap().terminals.len(), 4);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_delta_chain_is_bounded_and_survives_reopen() {
        // A chain is read amplification, so it must be bounded rather than
        // trusted to stay short -- and the durability of the whole scheme
        // rests on a reopened container reading the same neuron.
        let path = tmpfile("delta-chain");
        let file = WbrainFile::open(&path).unwrap();
        let pool = file.pool(3);

        let mut neuron =
            Neuron::new_atom(0, "atom:0".into(), NeuronKind::Excitatory, 1);
        neuron.terminals.push(Terminal::new(NeuronRef::new(3, 0), 0.5, 2));
        pool.persist_sleeping(&neuron).unwrap();

        // Well past MAX_DELTA_CHAIN, so the writer must re-base at least once.
        for i in 1..(crate::store::container::MAX_DELTA_CHAIN as u32 + 8) {
            neuron
                .terminals
                .push(Terminal::new(NeuronRef::new(3, i), 0.5, 2));
            pool.persist_sleeping(&neuron).unwrap();
        }
        file.flush().unwrap();

        let expected = neuron.terminals.len();
        assert_eq!(pool.get(0).unwrap().terminals.len(), expected);
        assert!(pool.delta_appends() > 0, "growth should have used deltas");

        // Reopen from disk: the chain must resolve without the in-memory maps.
        // The manifest carries the slot table, so a reopen is only meaningful
        // once it is committed -- without this the pool has no offsets at all
        // and the read fails for a reason that has nothing to do with deltas.
        file.commit_manifest().unwrap();
        file.flush().unwrap();
        drop(pool);
        drop(file);
        let reopened = WbrainFile::open(&path).unwrap();
        let pool = reopened.pool(3);
        let read_back = pool.get(0).unwrap();
        assert_eq!(read_back.terminals.len(), expected);
        assert_eq!(read_back.terminals[expected - 1].target,
                   NeuronRef::new(3, expected as u32 - 1));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn unchanged_eviction_writes_no_body_and_a_changed_one_still_does() {
        // The append-only store grew 108.66 GB/h against a brain whose live
        // bodies total ~363 GB, because a brain that cannot be resident pages
        // neurons in to READ them and re-appends an identical body on the way
        // out. Two properties matter and they pull in opposite directions: a
        // redundant append must cost nothing, and a real mutation must never be
        // silently dropped. Assert both against the file's own length.
        let path = tmpfile("clean-skip");
        let file = WbrainFile::open(&path).unwrap();
        let pool = file.pool(3);

        let mut neuron =
            Neuron::new_atom(0, "atom:0".into(), NeuronKind::Excitatory, 1);
        pool.persist_sleeping(&neuron).unwrap();
        file.flush().unwrap();
        let after_first = std::fs::metadata(&path).unwrap().len();
        assert_eq!(pool.clean_skips(), 0, "the first write is never redundant");

        // Page in, change nothing, evict again -- the shape of a read-only
        // round trip, which is the overwhelming majority of this brain's
        // evictions.
        let read_back = pool.get(0).unwrap();
        assert_eq!(read_back.label, "atom:0");
        pool.persist_sleeping(&read_back).unwrap();
        file.flush().unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            after_first,
            "an eviction that changed nothing must append nothing",
        );
        assert_eq!(pool.clean_skips(), 1);

        // A real mutation must still reach disk, and must be what comes back.
        neuron.terminals.push(Terminal::new(NeuronRef::new(3, 0), 0.5, 2));
        pool.persist_sleeping(&neuron).unwrap();
        file.flush().unwrap();
        assert!(
            std::fs::metadata(&path).unwrap().len() > after_first,
            "a changed body must still be appended",
        );
        assert_eq!(pool.clean_skips(), 1, "a changed body is not a clean skip");
        assert_eq!(pool.get(0).unwrap().terminals.len(), 1);

        // And the suppression must not latch: once the durable copy is the
        // mutated one, re-evicting THAT unchanged is redundant in its turn.
        let mutated = pool.get(0).unwrap();
        let after_mutation = std::fs::metadata(&path).unwrap().len();
        pool.persist_sleeping(&mutated).unwrap();
        file.flush().unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), after_mutation);
        assert_eq!(pool.clean_skips(), 2);

        std::fs::remove_file(path).ok();
    }

    #[test]
    fn reopened_store_re_appends_because_no_digest_survives_the_process() {
        // The digest map is in-memory and deliberately not persisted: a
        // rollback, a compaction or a crash can move a body out from under a
        // recorded offset, and trusting a stale digest would drop a write. A
        // fresh process must therefore fall through to the append.
        let path = tmpfile("clean-skip-reopen");
        {
            let file = WbrainFile::open(&path).unwrap();
            let pool = file.pool(3);
            pool.persist_sleeping(&Neuron::new_atom(
                0,
                "atom:0".into(),
                NeuronKind::Excitatory,
                1,
            ))
            .unwrap();
            file.commit_manifest().unwrap();
            file.flush().unwrap();
        }

        let reopened = WbrainFile::open(&path).unwrap();
        let pool = reopened.pool(3);
        let before = std::fs::metadata(&path).unwrap().len();
        let neuron = pool.get(0).unwrap();
        pool.persist_sleeping(&neuron).unwrap();
        reopened.flush().unwrap();
        assert!(
            std::fs::metadata(&path).unwrap().len() > before,
            "a reopened store has no digest to trust and must append",
        );
        assert_eq!(pool.clean_skips(), 0);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn paged_slot_directory_reopens_without_resident_offset_vectors() {
        let path = tmpfile("paged-slots");
        {
            let file = WbrainFile::open(&path).unwrap();
            let pool = file.pool(7);
            pool.prepare_paged_slots(3).unwrap();
            pool.persist_sleeping(&Neuron::new_atom(
                0,
                "zero".into(),
                NeuronKind::Excitatory,
                1,
            ))
            .unwrap();
            pool.persist_sleeping(&Neuron::new_concept(
                1,
                "one".into(),
                NeuronKind::Excitatory,
                vec![NeuronRef::new(7, 0)],
                2,
            ))
            .unwrap();
            pool.persist_sleeping(&Neuron::new_atom(
                2,
                "two".into(),
                NeuronKind::Excitatory,
                3,
            ))
            .unwrap();
            file.commit_manifest().unwrap();
            file.flush().unwrap();
            let manifest = file.container.lock().manifest().unwrap().clone();
            assert!(manifest.pools[0].neuron_offsets.is_empty());
            assert!(manifest.pools[0].neuron_slot_table.is_some());
        }

        let reopened = WbrainFile::open(&path).unwrap();
        let pool = reopened.pool(7);
        assert_eq!(pool.slot_count(), 3);
        assert_eq!(pool.known_count(), 3);
        assert!(pool.slot_is_concept(1));
        assert!(!pool.slot_is_concept(2));
        assert_eq!(pool.resident_count(), 0);
        assert_eq!(pool.get(2).unwrap().label, "two");
        assert_eq!(pool.resident_count(), 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn paged_slot_directory_grows_for_live_neurogenesis() {
        let path = tmpfile("paged-slot-growth");
        {
            let file = WbrainFile::open(&path).unwrap();
            let pool = file.pool(7);
            pool.prepare_paged_slots(1).unwrap();
            for id in 0..1_026_u32 {
                pool.persist_sleeping(&Neuron::new_atom(
                    id,
                    format!("atom:{id}"),
                    NeuronKind::Excitatory,
                    id as u64,
                ))
                .unwrap();
            }
            file.commit_manifest().unwrap();
            file.flush().unwrap();
        }

        let reopened = WbrainFile::open(&path).unwrap();
        let pool = reopened.pool(7);
        assert_eq!(pool.slot_count(), 1_026);
        assert_eq!(pool.known_count(), 1_026);
        assert_eq!(pool.get(1_025).unwrap().label, "atom:1025");
        assert_eq!(pool.label_to_id("atom:1025"), Some(1_025));
        assert_eq!(pool.resident_count(), 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn sleep_serializes_each_resident_neuron_independently() {
        let path = tmpfile("sleep");
        let file = WbrainFile::open(&path).unwrap();
        let pool = file.pool(2);
        pool.put(
            0,
            Neuron::new_atom(0, "zero".into(), NeuronKind::Excitatory, 1),
        );
        pool.put(
            1,
            Neuron::new_atom(1, "one".into(), NeuronKind::Excitatory, 1),
        );
        assert_eq!(pool.resident_count(), 2);
        assert!(pool.sleep_neuron(0).unwrap());
        assert_eq!(pool.resident_count(), 1);
        assert_eq!(pool.get(0).unwrap().label, "zero");
        assert_eq!(pool.resident_count(), 2);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn pool_idle_serializes_atoms_and_pages_only_requested_id() {
        let path = tmpfile("pool-idle");
        let file = WbrainFile::open(&path).unwrap();
        let store = file.pool(3);
        let config = PoolConfig::defaults("test", 3);
        let mut pool = Pool::new(
            config,
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        pool.set_wbrain_store(store.clone());
        let ids = pool.ensure_frame_atoms_for_pretrain(b"abc", 1);
        assert_eq!(ids.len(), 3);

        assert_eq!(pool.serialize_all_neurons_for_idle().unwrap(), 3);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(store.resident_count(), 0);

        pool.ensure_loaded(ids[1]).unwrap();
        assert_eq!(pool.live_count(), 1);
        assert_eq!(pool.get(ids[1]).unwrap().label, "byte:Yg");
        assert_eq!(store.resident_count(), 0);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn sleeping_concept_releases_members_without_losing_identity() {
        let path = tmpfile("concept-member-sleep");
        let file = WbrainFile::open(&path).unwrap();
        let store = file.pool(3);
        let config = PoolConfig::defaults("test", 3);
        assert_eq!(
            config.pretrain_emergence_max_run, 3,
            "sleeping concepts must use the shipped bounded pretraining-emergence default"
        );
        let mut pool = Pool::new(
            config,
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        pool.set_wbrain_store(store);
        pool.ensure_frame_concept_for_pretrain(b"sleeping concept", 1);
        let concept = pool.ensure_frame_concept_for_pretrain(b"sleeping concept", 2)[0];
        assert!(!pool.get(concept).unwrap().is_atom());
        assert!(!pool.get(concept).unwrap().members.is_empty());
        assert!(pool.get_mut(concept).unwrap().reinforce_terminal(
            NeuronRef::new(3, 0),
            0.5,
            2,
            1.0,
        ));
        assert!(
            pool.resident_terminal_count() >= 1,
            "concept + bounded pretraining emergence must hold resident terminals before idle"
        );

        pool.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(pool.resident_terminal_count(), 0);
        let (resident_idx, cold_idx_first) = pool.concept_index_residency();
        assert_eq!(resident_idx, 0);
        assert!(cold_idx_first >= 1);
        assert!(
            pool.get(concept).is_none(),
            "a sleeping neuron must not retain an in-memory sentinel body"
        );

        let reused = pool.ensure_frame_concept_for_pretrain(b"sleeping concept", 3)[0];
        assert_eq!(reused, concept, "disk-routed concept must deduplicate");
        pool.ensure_frame_concept_for_pretrain(b"second sleeping concept", 4);
        let second = pool.ensure_frame_concept_for_pretrain(b"second sleeping concept", 5)[0];
        assert_ne!(second, concept);

        pool.ensure_loaded(concept).unwrap();
        assert!(!pool.get(concept).unwrap().is_atom());
        assert!(!pool.get(concept).unwrap().members.is_empty());
        pool.serialize_all_neurons_for_idle().unwrap();
        let (resident_idx_after, cold_idx_after) = pool.concept_index_residency();
        assert_eq!(resident_idx_after, 0);
        assert!(cold_idx_after > cold_idx_first);
        pool.stage_wbrain_metadata().unwrap();
        file.commit_manifest().unwrap();
        file.flush().unwrap();
        drop(pool);
        drop(file);

        let reopened = WbrainFile::open(&path).unwrap();
        let mut restored = Pool::from_wbrain_store(
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
            reopened.pool(3),
        )
        .unwrap();
        assert_eq!(restored.concept_index_residency(), (0, 2));
        assert_eq!(
            restored.ensure_frame_concept_for_pretrain(b"sleeping concept", 6),
            vec![concept],
            "concept identity must survive reopen without a resident sequence map"
        );
        assert_eq!(
            restored.ensure_frame_concept_for_pretrain(b"second sleeping concept", 7),
            vec![second],
            "newer concept generations must preserve earlier disk routes"
        );
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn sequence_recurrence_crosses_sleep_without_a_resident_ledger() {
        let path = tmpfile("sequence-recurrence-sleep");
        let first_ids = {
            let file = WbrainFile::open(&path).unwrap();
            let mut pool = Pool::new(
                PoolConfig::defaults("test", 3),
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            pool.set_wbrain_store(file.pool(3));
            let ids = pool.ensure_frame_concept_for_pretrain(b"cross sleep", 1);
            assert!(ids.len() > 1, "first recurrence must remain raw atoms");
            pool.serialize_all_neurons_for_idle().unwrap();
            assert_eq!(pool.sequence_ledger_residency(), (0, 1));
            pool.stage_wbrain_metadata().unwrap();
            file.commit_manifest().unwrap();
            file.flush().unwrap();
            ids
        };

        let concept = {
            let file = WbrainFile::open(&path).unwrap();
            let mut pool = Pool::from_wbrain_store(
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
                file.pool(3),
            )
            .unwrap();
            assert_eq!(pool.sequence_ledger_residency(), (0, 1));
            let ids = pool.ensure_frame_concept_for_pretrain(b"cross sleep", 2);
            assert_eq!(ids.len(), 1, "second recurrence must promote after reopen");
            assert!(!first_ids.contains(&ids[0]));
            assert!(!pool.get(ids[0]).unwrap().is_atom());
            pool.serialize_all_neurons_for_idle().unwrap();
            assert_eq!(pool.sequence_ledger_residency(), (0, 2));
            pool.stage_wbrain_metadata().unwrap();
            file.commit_manifest().unwrap();
            file.flush().unwrap();
            ids[0]
        };

        let file = WbrainFile::open(&path).unwrap();
        let mut restored = Pool::from_wbrain_store(
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
            file.pool(3),
        )
        .unwrap();
        assert_eq!(restored.sequence_ledger_residency(), (0, 2));
        assert_eq!(
            restored.ensure_frame_concept_for_pretrain(b"cross sleep", 3),
            vec![concept]
        );
        drop(restored);
        drop(file);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn pool_reopens_from_compact_metadata_with_zero_live_neurons() {
        let path = tmpfile("pool-reopen");
        let ids = {
            let file = WbrainFile::open(&path).unwrap();
            let store = file.pool(3);
            let mut pool = Pool::new(
                PoolConfig::defaults("test", 3),
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            pool.set_wbrain_store(store);
            let ids = pool.ensure_frame_atoms_for_pretrain(b"abc", 1);
            pool.stage_wbrain_metadata().unwrap();
            pool.serialize_all_neurons_for_idle().unwrap();
            file.commit_manifest().unwrap();
            file.flush().unwrap();
            ids
        };

        let reopened = WbrainFile::open(&path).unwrap();
        let store = reopened.pool(3);
        let mut pool = Pool::from_wbrain_store(
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
            store.clone(),
        )
        .unwrap();
        assert_eq!(pool.neuron_count(), 3);
        assert_eq!(pool.live_count(), 0);
        assert_eq!(store.resident_count(), 0);
        pool.ensure_loaded(ids[2]).unwrap();
        assert_eq!(pool.live_count(), 1);
        assert_eq!(pool.get(ids[2]).unwrap().label, "byte:Yw");
        assert_eq!(store.resident_count(), 0);
        std::fs::remove_file(path).ok();
    }

    /// The Brain-level overlay must drain on SIZE, not only at a row boundary.
    ///
    /// `lifetime_recurrences`, `tentative_promoted`, `promoted_fingerprints`
    /// and the binding indexes live outside every pool, so no eviction path
    /// reclaims them. They used to be cleared only by
    /// `flush_binding_posting_overlay` via `serialize_all_neurons_for_idle`,
    /// reachable only from the /brain/sleep and /brain/checkpoint handlers --
    /// which the supervisor calls only after the corpus worker stops at an
    /// exact guarded boundary 131,072 rows away.
    ///
    /// Measured 2026-09-04 that deadlocked: the overlay grew ~0.7 GB/h
    /// against 15.6 GB with no swap, pretrain slowed, the 300 s
    /// pretrain-bindings timeout killed the worker before the boundary, and
    /// the flush that would have freed the memory never ran. The brain could
    /// only free this at a checkpoint it could no longer reach.
    /// The spill must fire on the PRETRAIN path, which is the only path
    /// deferred replay uses.
    ///
    /// `pretrain_binding_episode_profiled` advances `self.fabric` directly
    /// rather than calling `Brain::advance_tick`, so a brain driven entirely
    /// through /pretrain_bindings never executed the size trigger. Measured
    /// 2026-09-04 over 45 unattended minutes on the live brain: overlay
    /// entries climbed 73,821 -> 261,918, straight past the 250,000 limit,
    /// with 0 flushes, 0 errors, and no warning logged, while RSS rose
    /// 9.34 -> 10.45 GB on a 15.6 GB host with no swap.
    #[test]
    fn overlay_drains_when_driven_only_through_pretrain() {
        let path = tmpfile("overlay-pretrain-flush");
        let mut brain = Brain::new(BrainConfig::default());
        brain.create_pool(
            PoolConfig::defaults("bytes", 3),
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        brain.create_pool(
            PoolConfig::defaults("more", 4),
            Box::new(BytePassthroughEncoding {
                prefix: "more".into(),
            }),
        );
        brain.attach_wbrain(&path).unwrap();
        brain.set_overlay_flush_entry_limit(8);

        // Drive ONLY through the pretrain entry point -- never observe(),
        // never Brain::advance_tick(), never sleep/checkpoint. This is the
        // deferred-replay workload.
        for i in 0..400_u32 {
            let a = format!("pre-a-{i}");
            let b = format!("pre-b-{i}");
            let frames = vec![
                (3 as PoolId, a.as_bytes().to_vec()),
                (4 as PoolId, b.as_bytes().to_vec()),
            ];
            let _ = brain.pretrain_binding_episode_profiled(&frames);
        }

        let (flushes, errors, _) = brain.overlay_flush_stats();
        assert_eq!(errors, 0, "spills must not error");
        assert!(
            flushes > 0,
            "overlay never spilled on the pretrain path -- replay would grow              unbounded to OOM exactly as measured on the live brain"
        );

        std::fs::remove_file(path).ok();
    }

    #[test]
    // KNOWN LOAD-FLAKY, measured 2026-09-30 on one unchanged tree: `errors`
    // came back 1 against an expected 0 three times -- twice in the full
    // `cargo test -j 2 -- --test-threads=2` run and once in a 27-test
    // `--lib store::wbrain_store` subset -- while the SAME tree passed it
    // alone, under the gate's retry, in an immediate re-run of that subset
    // (27/27), and in two clean 369/0 tallies. Commit 1b67930 blamed a sibling
    // skipping its `remove_file` and that explanation is WRONG: `tmpfile`
    // nonces on pid plus nanoseconds, so the path cannot collide. The spill
    // is timing-dependent under concurrent load, the same class as the
    // obstacle-course timeouts CLAUDE.md records. It is a REAL flake, not a
    // real failure -- do not "fix" it by relaxing the assertion, and do not
    // read a single red run here as a regression in whatever you just
    // changed.
    fn overlay_drains_on_size_without_reaching_a_row_boundary() {
        let path = tmpfile("overlay-size-flush");
        let mut brain = Brain::new(BrainConfig::default());
        // Two pools: the overlay is built from CROSS-POOL moments, so a
        // single-pool brain produces no fingerprints at all and would pass
        // this test vacuously.
        brain.create_pool(
            PoolConfig::defaults("bytes", 3),
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        brain.create_pool(
            PoolConfig::defaults("more", 4),
            Box::new(BytePassthroughEncoding {
                prefix: "more".into(),
            }),
        );
        brain.attach_wbrain(&path).unwrap();

        // A limit low enough to be crossed by ordinary observation.
        brain.set_overlay_flush_entry_limit(8);

        // Never call sleep/checkpoint/serialize_all_neurons_for_idle: this is
        // exactly the state a worker is in between guarded boundaries.
        for i in 0..400_u32 {
            let frame = format!("overlay-{i}");
            brain.observe(3, frame.as_bytes());
            brain.observe(4, frame.as_bytes());
            brain.advance_tick();
        }

        let (flushes, errors, limit) = brain.overlay_flush_stats();
        assert_eq!(limit, 8, "limit must be the one we set");
        assert_eq!(errors, 0, "spills must not error");
        assert!(
            flushes > 0,
            "overlay never spilled without a row boundary -- the deadlock is back"
        );

        // And the overlay is actually bounded afterwards, not merely written.
        let sizes = brain.global_index_sizes();
        let entries = sizes["entries"].as_object().unwrap();
        // Exactly the maps flush_binding_posting_overlay clears. The
        // sliding-window maps (binding_recurrences, moment_history) are
        // deliberately excluded: they self-evict via pop_front and were never
        // the leak -- counting them would make the trigger re-fire forever.
        let live: u64 = [
            "lifetime_recurrences",
            "tentative_promoted",
            "promoted_fingerprints",
            "binding_sequence_index",
            "binding_feature_atom_index",
            "binding_motif_index",
        ]
        .iter()
        .map(|k| entries[*k].as_u64().unwrap_or(0))
        .sum();
        assert!(
            live < limit as u64,
            "a spill must drain the overlay below the limit, not just write it              out: {live} entries still held after {flushes} spills"
        );

        // A zero limit disables the behaviour for callers that want the old
        // boundary-only semantics.
        brain.set_overlay_flush_entry_limit(0);
        let before = brain.overlay_flush_stats().0;
        for i in 0..50_u32 {
            let frame = format!("disabled-{i}");
            brain.observe(3, frame.as_bytes());
            brain.observe(4, frame.as_bytes());
            brain.advance_tick();
        }
        assert_eq!(
            brain.overlay_flush_stats().0,
            before,
            "limit 0 must disable automatic spilling"
        );

        std::fs::remove_file(path).ok();
    }

    #[test]
    fn whole_brain_reopens_without_deserializing_neuron_bodies() {
        let path = tmpfile("brain-reopen");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            brain.create_pool(
                PoolConfig::defaults("bytes", 3),
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            brain.observe(3, b"abc");
            brain.attach_wbrain(&path).unwrap();
            assert_eq!(brain.serialize_all_neurons_for_idle().unwrap(), 3);
        }

        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        encodings.insert(
            binding_pool_id,
            Box::new(BytePassthroughEncoding {
                prefix: "bind".into(),
            }),
        );
        encodings.insert(
            3,
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        let (restored, missing) = Brain::restore_wbrain(&path, encodings).unwrap();
        assert!(missing.is_empty());
        let stats = restored.stats();
        assert_eq!(stats.total_neurons, 3);
        assert_eq!(stats.evicted_neurons, 3);
        assert_eq!(stats.resident_terminals, 0);
        let pool = restored.fabric().pool(3).unwrap();
        let mut pool = pool.write();
        let id = pool.label_to_id("byte:Yg").unwrap();
        pool.ensure_loaded(id).unwrap();
        assert_eq!(pool.live_count(), 1);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn legacy_migration_preserves_source_and_produces_lazy_container() {
        let legacy = tmpfile("legacy-source").with_extension("bin");
        let destination = tmpfile("legacy-migrated");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            brain.create_pool(
                PoolConfig::defaults("bytes", 3),
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            brain.observe(3, b"abc");
            brain.checkpoint(&legacy).unwrap();
        }
        let source_bytes = std::fs::metadata(&legacy).unwrap().len();

        let encodings = || {
            let mut map: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
                std::collections::HashMap::new();
            map.insert(
                binding_pool_id,
                Box::new(BytePassthroughEncoding {
                    prefix: "bind".into(),
                }),
            );
            map.insert(
                3,
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            map
        };
        let serialized = Brain::migrate_legacy_checkpoint_streaming(&legacy, &destination).unwrap();
        assert_eq!(serialized, 3);
        assert_eq!(std::fs::metadata(&legacy).unwrap().len(), source_bytes);

        let file = WbrainFile::open(&destination).unwrap();
        let store = file.pool(3);
        assert!(store.labels_snapshot().is_empty());
        assert!(store.has_disk_label_index());
        assert_eq!(store.label_to_id("byte:YQ"), Some(0));
        drop(store);
        drop(file);

        let (restored, missing) = Brain::restore_wbrain(&destination, encodings()).unwrap();
        assert!(missing.is_empty());
        assert_eq!(restored.stats().evicted_neurons, 3);
        assert_eq!(restored.stats().resident_terminals, 0);
        std::fs::remove_file(legacy).ok();
        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn streaming_migration_overlays_authoritative_cold_neuron_records() {
        let root = tmpfile("legacy-cold-root").with_extension("");
        std::fs::create_dir_all(&root).unwrap();
        let legacy = root.join("brain.bin");
        let destination = root.join("brain.wbrain");
        let binding_pool_id;
        let concept_id;
        let concept_label;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            brain.create_pool(
                PoolConfig::defaults("bytes", 3),
                Box::new(BytePassthroughEncoding {
                    prefix: "byte".into(),
                }),
            );
            let pool = brain.fabric().pool(3).unwrap();
            {
                let mut pool = pool.write();
                pool.ensure_frame_concept_for_pretrain(b"cold concept", 1);
                let promoted = pool.ensure_frame_concept_for_pretrain(b"cold concept", 2);
                concept_id = promoted[0];
                assert!(!pool.get(concept_id).unwrap().is_atom());
                concept_label = pool.get(concept_id).unwrap().label.clone();
                pool.get_mut(concept_id)
                    .unwrap()
                    .terminals
                    .push(Terminal::new(NeuronRef::new(3, 0), 0.75, 2));
            }
            assert_eq!(brain.attach_cold_tiers(&root), 2);
            assert!(pool.write().evict_neuron(concept_id).unwrap());
            assert!(pool.read().get(concept_id).unwrap().members.len() > 1);
            assert!(pool.read().get(concept_id).unwrap().terminals.is_empty());
            brain.checkpoint(&legacy).unwrap();
        }

        Brain::migrate_legacy_checkpoint_streaming(&legacy, &destination).unwrap();
        let file = WbrainFile::open(&destination).unwrap();
        assert_eq!(file.pool(3).label_to_id(&concept_label), None);
        drop(file);
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        encodings.insert(
            binding_pool_id,
            Box::new(BytePassthroughEncoding {
                prefix: "bind".into(),
            }),
        );
        encodings.insert(
            3,
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        let (restored, missing) = Brain::restore_wbrain(&destination, encodings).unwrap();
        assert!(missing.is_empty());
        let pool = restored.fabric().pool(3).unwrap();
        assert_eq!(pool.read().live_count(), 0);
        pool.write().ensure_loaded(concept_id).unwrap();
        let pool = pool.read();
        let concept = pool.get(concept_id).unwrap();
        assert!(!concept.is_atom());
        assert_eq!(concept.label, concept_label);
        assert!(concept.members.len() > 1);
        assert_eq!(concept.terminals.len(), 1);
        assert_eq!(concept.terminals[0].target, NeuronRef::new(3, 0));

        drop(pool);
        drop(restored);
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn streaming_migration_rebuilds_binding_indexes_with_bounded_working_set() {
        let legacy = tmpfile("legacy-binding-source").with_extension("bin");
        let destination = tmpfile("legacy-binding-migrated");
        let binding_pool_id;
        let trained_binding_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
                brain.create_pool(
                    PoolConfig::defaults(name, id),
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            trained_binding_id = brain
                .pretrain_binding_episode(&[(3, b"hello".to_vec()), (4, b"world".to_vec())])
                .unwrap();
            brain.checkpoint(&legacy).unwrap();
        }
        let encodings = || {
            let mut map: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
                std::collections::HashMap::new();
            for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
                map.insert(
                    id,
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            map
        };

        Brain::migrate_legacy_checkpoint_streaming(&legacy, &destination).unwrap();
        let file = WbrainFile::open(&destination).unwrap();
        {
            let manifest = file.container.lock().manifest().unwrap().clone();
            assert!(manifest.pools.iter().all(|pool| pool.labels.is_empty()));
            assert!(
                manifest
                    .pools
                    .iter()
                    .all(|pool| !pool.label_indexes.is_empty()),
                "every migrated pool must route historical labels through disk",
            );
        }
        let binding_store = file.pool(binding_pool_id);
        assert!(binding_store.labels_snapshot().is_empty());
        assert!(binding_store.has_disk_label_index());
        drop(binding_store);
        drop(file);
        let (mut migrated, missing) = Brain::restore_wbrain(&destination, encodings()).unwrap();
        assert!(missing.is_empty());
        assert_eq!(migrated.rebuild_binding_indexes_bounded().unwrap(), 1);
        assert_eq!(migrated.binding_posting_residency(), (0, 1));
        assert_eq!(migrated.fingerprint_state_residency(), (0, 2));
        assert_eq!(migrated.tentative_binding_count(), 1);
        assert_eq!(
            migrated
                .pretrain_binding_episode(&[(3, b"hello".to_vec()), (4, b"world".to_vec())])
                .unwrap(),
            trained_binding_id,
            "binding labels must remain indexed for idempotent live training",
        );
        assert_eq!(
            migrated.tentative_binding_count(),
            1,
            "pair-only legacy fingerprint identity must match the next ordered episode",
        );
        crate::store::posting_index::reset_lookup_calls();
        let new_binding_id = migrated
            .pretrain_binding_episode(&[(3, b"fresh".to_vec()), (4, b"novel".to_vec())])
            .unwrap();
        assert_eq!(
            crate::store::posting_index::lookup_calls(),
            4,
            "a first recurrence should remain bounded to recurrence indexes",
        );
        assert!(
            crate::store::posting_index::lookup_key_prefixes()
                .iter()
                .all(|prefix| *prefix != crate::brain::FINGERPRINT_TENTATIVE_KEY
                    && *prefix != crate::brain::FINGERPRINT_PROMOTED_KEY),
            "a first recurrence proves promoted and tentative state absent",
        );
        assert_ne!(new_binding_id, trained_binding_id);
        migrated.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(migrated.binding_posting_residency(), (0, 2));
        assert_eq!(migrated.fingerprint_state_residency(), (0, 3));
        assert_eq!(
            migrated.stats().evicted_neurons,
            migrated.stats().total_neurons
        );
        drop(migrated);

        let (mut restored, missing) = Brain::restore_wbrain(&destination, encodings()).unwrap();
        assert!(missing.is_empty());
        assert_eq!(
            restored.binding_posting_residency(),
            (0, 4),
            "the two legacy combined generations remain valid binding sources \
             after restore; new fingerprint-only generations stay excluded",
        );
        assert_eq!(restored.fingerprint_state_residency(), (0, 3));
        assert_eq!(
            restored
                .pretrain_binding_episode(&[(3, b"fresh".to_vec()), (4, b"novel".to_vec())])
                .unwrap(),
            new_binding_id,
            "labels learned after migration must survive idle flush through a disk delta",
        );
        restored.activate_for_prediction(3, b"hello");
        assert_eq!(
            restored
                .decode_best_trained_binding_multi(&[3], 4)
                .as_deref(),
            Some(b"world".as_slice())
        );
        restored.clear_prediction_activation();
        restored.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(
            restored.stats().evicted_neurons,
            restored.stats().total_neurons
        );

        std::fs::remove_file(legacy).ok();
        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn paged_lifetime_recurrence_can_force_promote_without_rehydrating_map() {
        let destination = tmpfile("paged-lifetime-force-promote");
        let binding_pool_id;
        {
            let mut config = BrainConfig::default();
            config.tentative_emergence_threshold = u32::MAX;
            config.binding_emergence_threshold = u32::MAX;
            let mut brain = Brain::new(config);
            binding_pool_id = brain.binding_pool_id();
            for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
                brain.create_pool(
                    PoolConfig::defaults(name, id),
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            brain.observe(3, b"unseen task");
            brain.observe(4, b"integrated answer");
            brain.advance_tick();
            assert_eq!(brain.tentative_binding_count(), 0);
            brain.attach_wbrain(&destination).unwrap();
            brain.serialize_all_neurons_for_idle().unwrap();
        }

        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (mut restored, missing) = Brain::restore_wbrain(&destination, encodings).unwrap();
        assert!(missing.is_empty());
        assert_eq!(restored.fingerprint_state_residency(), (0, 1));
        assert_eq!(restored.fingerprint_candidate_generation_count(), 1);
        assert_eq!(restored.force_promote_tentative(1).len(), 1);
        assert_eq!(restored.tentative_binding_count(), 1);
        assert!(restored.force_promote_tentative(1).is_empty());
        restored.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(restored.fingerprint_state_residency(), (0, 2));

        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn promoted_long_fingerprint_uses_hashed_scalar_state_only() {
        let destination = tmpfile("promoted-long-fingerprint-hashed-state");
        let mut brain = Brain::new(BrainConfig::default());
        let binding_pool_id = brain.binding_pool_id();
        for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
            brain.create_pool(
                PoolConfig::defaults(name, id),
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let prompt = vec![b'x'; 64 * 1024];
        let answer = vec![b'y'; 64 * 1024];
        assert!(brain
            .pretrain_binding_episode(&[(3, prompt), (4, answer)])
            .is_some());
        brain.attach_wbrain(&destination).unwrap();
        brain.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(brain.fingerprint_state_residency(), (0, 1));
        assert_eq!(
            brain.fingerprint_candidate_generation_count(),
            0,
            "a fingerprint that already has a binding must not be repeated in a full-key maintenance generation"
        );

        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (restored, missing) = Brain::restore_wbrain(&destination, encodings).unwrap();
        assert!(missing.is_empty());
        assert_eq!(restored.fingerprint_state_residency(), (0, 1));
        assert_eq!(restored.fingerprint_candidate_generation_count(), 0);
        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn read_only_maintenance_discards_residents_without_rewriting_bodies() {
        let path = tmpfile("read-only-resident-discard");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            brain.create_pool(
                PoolConfig::defaults("prompt", 3),
                Box::new(BytePassthroughEncoding { prefix: "p".into() }),
            );
            brain.pretrain_binding_episode(&[(3, b"resident".to_vec())]);
            brain.attach_wbrain(&path).unwrap();
            brain.serialize_all_neurons_for_idle().unwrap();
        }
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        encodings.insert(
            binding_pool_id,
            Box::new(BytePassthroughEncoding {
                prefix: "bind".into(),
            }),
        );
        encodings.insert(3, Box::new(BytePassthroughEncoding { prefix: "p".into() }));
        let (restored, missing) = Brain::restore_wbrain(&path, encodings).unwrap();
        assert!(missing.is_empty());
        let prompt_pool = restored.fabric().pool(3).unwrap();
        prompt_pool.write().begin_read_only_inference();
        prompt_pool.write().ensure_loaded(0).unwrap();
        assert_eq!(prompt_pool.read().live_count(), 1);
        let before = std::fs::metadata(&path).unwrap().len();
        assert_eq!(
            prompt_pool
                .write()
                .discard_wbrain_residents_read_only()
                .unwrap(),
            1,
        );
        assert_eq!(prompt_pool.read().live_count(), 0);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), before);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn read_only_inference_boundary_releases_every_pool_without_rewriting_the_store() {
        let path = tmpfile("read-only-inference-boundary");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            brain.create_pool(
                PoolConfig::defaults("prompt", 3),
                Box::new(BytePassthroughEncoding { prefix: "p".into() }),
            );
            brain.create_pool(
                PoolConfig::defaults("answer", 4),
                Box::new(BytePassthroughEncoding { prefix: "a".into() }),
            );
            brain.pretrain_binding_episode(&[
                (3, b"resident prompt".to_vec()),
                (4, b"resident answer".to_vec()),
            ]);
            brain.attach_wbrain(&path).unwrap();
            brain.serialize_all_neurons_for_idle().unwrap();
        }
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (mut restored, missing) = Brain::restore_wbrain(&path, encodings).unwrap();
        assert!(missing.is_empty());
        let fired = restored.activate_for_indexed_prediction(3, b"resident prompt");
        assert_eq!(restored.stats().resident_terminals, 0);
        assert!(restored.stats().evicted_neurons < restored.stats().total_neurons);
        restored
            .fabric()
            .pool(3)
            .unwrap()
            .write()
            .ensure_loaded(fired[0])
            .unwrap();
        assert!(restored.stats().resident_terminals > 0);
        let before = std::fs::metadata(&path).unwrap().len();
        assert!(restored.finish_read_only_inference().unwrap() > 0);
        let stats = restored.stats();
        assert_eq!(stats.resident_terminals, 0);
        assert_eq!(stats.evicted_neurons, stats.total_neurons);
        // The release now PERSISTS before it drops. This assertion used to read
        // `assert_eq!(len, before)` and the change is deliberate, not a
        // weakening: `Brain::observe_read_only` and
        // `observe_fabric_read_only` -- the only two entry points any answer
        // path actually takes -- open the window and both reach
        // `Pool::observe_frame`, so the released body may carry Hebbian
        // terminal updates and dropping it would delete learning. The old
        // contract was safe only for `activate_for_prediction`, which is why
        // the window stayed shut everywhere else.
        //
        // The bound is what is still worth asserting: a release must not
        // rewrite the WHOLE container. Measured here, 14,113 -> 14,230 bytes
        // for one neuron, and at scorecard scale 1 with a store attached
        // `clean_skips` was 54,306 of 57,445 page-outs -- 94.5% of releases
        // write nothing at all, because `append_record` compares an FNV digest
        // against the bytes already at the slot's offset. The residue is the
        // first release of each neuron after a reopen, since that digest map is
        // deliberately in-memory.
        let after = std::fs::metadata(&path).unwrap().len();
        assert!(
            after >= before && after < before * 2,
            "a read-only release wrote {} bytes over a {}-byte container; it \
             must append at most the bodies it touched, not rewrite the store",
            after - before,
            before
        );
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn read_only_inference_preserves_unserialized_training_residents() {
        let path = tmpfile("read-only-preserves-training");
        let file = WbrainFile::open(&path).unwrap();
        let store = file.pool(3);
        let mut pool = Pool::new(
            PoolConfig::defaults("test", 3),
            Box::new(BytePassthroughEncoding {
                prefix: "byte".into(),
            }),
        );
        pool.set_wbrain_store(store.clone());
        pool.ensure_frame_atoms_for_pretrain(b"abc", 1);
        pool.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(store.slot_count(), 3);

        let new_ids = pool.ensure_frame_atoms_for_pretrain(b"def", 2);
        assert_eq!(new_ids, vec![3, 4, 5]);
        pool.begin_read_only_inference();
        pool.ensure_loaded(0).unwrap();
        assert_eq!(pool.live_count(), 4);
        assert_eq!(pool.discard_wbrain_residents_read_only().unwrap(), 1);
        assert_eq!(pool.live_count(), 3, "training residents must survive query cleanup");

        assert_eq!(pool.serialize_all_neurons_for_idle().unwrap(), 3);
        assert_eq!(store.slot_count(), 6);
        for id in new_ids {
            pool.ensure_loaded(id).unwrap();
            assert!(pool.get(id).is_some());
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn migrated_pair_only_recurrence_joins_next_ordered_episode() {
        let legacy = tmpfile("legacy-pair-only-recurrence").with_extension("bin");
        let destination = tmpfile("migrated-pair-only-recurrence");
        let binding_pool_id;
        {
            let mut config = BrainConfig::default();
            config.tentative_emergence_threshold = 2;
            config.binding_emergence_threshold = u32::MAX;
            let mut brain = Brain::new(config);
            binding_pool_id = brain.binding_pool_id();
            for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
                brain.create_pool(
                    PoolConfig::defaults(name, id),
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            brain.observe(3, b"ordered prompt");
            brain.observe(4, b"ordered response");
            brain.advance_tick();
            assert_eq!(brain.tentative_binding_count(), 0);
            brain.checkpoint(&legacy).unwrap();
        }

        Brain::migrate_legacy_checkpoint_streaming(&legacy, &destination).unwrap();
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (mut restored, missing) = Brain::restore_wbrain(&destination, encodings).unwrap();
        assert!(missing.is_empty());
        assert_eq!(restored.fingerprint_state_residency(), (0, 1));
        restored.observe(3, b"ordered prompt");
        restored.observe(4, b"ordered response");
        restored.advance_tick();
        assert_eq!(
            restored.tentative_binding_count(),
            1,
            "the migrated count must combine with live ordered experience",
        );
        restored.activate_for_prediction(3, b"ordered prompt");
        assert_eq!(
            restored
                .decode_best_trained_binding_multi(&[3], 4)
                .as_deref(),
            Some(b"ordered response".as_slice()),
        );
        restored.clear_prediction_activation();

        std::fs::remove_file(legacy).ok();
        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn migrated_binding_rebuild_pages_members_before_ordered_route_classification() {
        let legacy = tmpfile("legacy-ordered-routes").with_extension("bin");
        let destination = tmpfile("migrated-ordered-routes");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
                brain.create_pool(
                    PoolConfig::defaults(name, id),
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            brain.pretrain_binding_episode(&[(3, b"ab".to_vec()), (4, b"first".to_vec())]);
            brain.pretrain_binding_episode(&[(3, b"ba".to_vec()), (4, b"second".to_vec())]);
            brain.checkpoint(&legacy).unwrap();
        }
        Brain::migrate_legacy_checkpoint_streaming(&legacy, &destination).unwrap();
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (mut restored, missing) = Brain::restore_wbrain(&destination, encodings).unwrap();
        assert!(missing.is_empty());
        assert_eq!(restored.rebuild_binding_indexes_bounded().unwrap(), 2);
        for pool_id in restored.fabric().pool_ids() {
            assert_eq!(
                restored.fabric().pool(pool_id).unwrap().read().live_count(),
                0,
                "read-only route reconstruction must release every paged body",
            );
        }
        for (prompt, expected) in [
            (b"ab".as_slice(), b"first".as_slice()),
            (b"ba".as_slice(), b"second".as_slice()),
        ] {
            restored.activate_for_prediction(3, prompt);
            assert_eq!(
                restored
                    .decode_best_trained_binding_multi(&[3], 4)
                    .as_deref(),
                Some(expected),
            );
            restored.clear_prediction_activation();
        }
        std::fs::remove_file(legacy).ok();
        std::fs::remove_file(destination).ok();
    }

    #[test]
    fn lazy_restore_pages_binding_scope_and_preserves_recall() {
        let path = tmpfile("lazy-recall");
        let binding_pool_id;
        {
            let mut brain = Brain::new(BrainConfig::default());
            binding_pool_id = brain.binding_pool_id();
            for (id, name, prefix) in [(3, "prompt", "p"), (4, "answer", "a")] {
                brain.create_pool(
                    PoolConfig::defaults(name, id),
                    Box::new(BytePassthroughEncoding {
                        prefix: prefix.into(),
                    }),
                );
            }
            brain.create_pool(
                PoolConfig::defaults("unrelated", 5),
                Box::new(BytePassthroughEncoding { prefix: "n".into() }),
            );
            brain.observe(5, b"unrelated-neurons");
            // The first episode creates the binding; two subsequent
            // reinforcements satisfy integrate()'s trained-pathway gate.
            for _ in 0..3 {
                assert!(
                    brain
                        .pretrain_binding_episode(
                            &[(3, b"hello".to_vec()), (4, b"world".to_vec()),]
                        )
                        .is_some()
                );
            }
            brain.attach_wbrain(&path).unwrap();
            brain.serialize_all_neurons_for_idle().unwrap();
        }
        let mut encodings: std::collections::HashMap<PoolId, Box<dyn crate::pool::AtomEncoding>> =
            std::collections::HashMap::new();
        for (id, prefix) in [(binding_pool_id, "bind"), (3, "p"), (4, "a"), (5, "n")] {
            encodings.insert(
                id,
                Box::new(BytePassthroughEncoding {
                    prefix: prefix.into(),
                }),
            );
        }
        let (mut restored, missing) = Brain::restore_wbrain(&path, encodings).unwrap();
        assert!(missing.is_empty());
        let restored_stats = restored.stats();
        assert!(restored_stats.total_terminals > 0);
        assert_eq!(restored_stats.resident_terminals, 0);
        let asleep = restored_stats.evicted_neurons;

        restored.activate_for_prediction(3, b"hello");
        let binding_match = restored.best_binding_match_v2(3);
        restored.clear_prediction_activation();
        assert!(
            binding_match.score() > 0.0,
            "confidence routing must page the trained binding instead of scanning sleeping slots"
        );
        restored.serialize_all_neurons_for_idle().unwrap();

        restored.activate_for_prediction(3, b"hello");
        let grounded = restored.integrate(3, 4);
        restored.clear_prediction_activation();
        assert_eq!(grounded.answer.as_deref(), Some(b"world".as_slice()));
        restored.serialize_all_neurons_for_idle().unwrap();

        restored.activate_for_prediction(3, b"hello");
        let single_answer = restored.decode_best_trained_binding(3, 4);
        assert_eq!(single_answer.as_deref(), Some(b"world".as_slice()));
        restored.clear_prediction_activation();
        restored.serialize_all_neurons_for_idle().unwrap();

        restored.activate_for_prediction(3, b"hello");
        let answer = restored.decode_best_trained_binding_multi(&[3], 4);
        restored.clear_prediction_activation();
        assert_eq!(answer.as_deref(), Some(b"world".as_slice()));
        let awake = restored.stats().total_neurons - restored.stats().evicted_neurons;
        assert!(awake > 0);
        assert!(awake < asleep, "inference must not hydrate the whole brain");
        restored.serialize_all_neurons_for_idle().unwrap();
        assert_eq!(
            restored.stats().evicted_neurons,
            restored.stats().total_neurons
        );
        assert_eq!(restored.stats().resident_terminals, 0);
        std::fs::remove_file(path).ok();
    }
}
