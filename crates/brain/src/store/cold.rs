//! Cold-tier neuron storage per [`ARCHITECTURE.md`] §17.4.
//!
//! A pool's cold tier is an append-only binary file on disk holding the
//! serialised bytes of neurons evicted from the working set.  Reads
//! happen by absolute byte offset — the in-RAM index
//! (`Pool::cold_offsets`) maps `NeuronId → offset`.  No directory
//! seeking, no LSM compaction in this first cut: every eviction appends
//! a fresh record and the index points to the latest offset; older
//! versions of the same neuron stay on disk as garbage and are
//! reclaimed by a future compaction pass (Stage 17.4 follow-up).
//!
//! # File format
//!
//! Each record on disk is:
//! ```text
//! +----+----+----+----+----+----+----+----+ +-- ... --+
//! |  body_len: u32 little-endian          | | body    |
//! +----+----+----+----+----+----+----+----+ +-- ... --+
//!                                           ^^^^^^^^^^^^
//!                                           bincode::serialize(&Neuron)
//! ```
//!
//! The offset stored in `cold_offsets` points to the FIRST byte of the
//! length prefix.  Reading a neuron: seek → read 4 bytes length → read
//! `length` bytes → bincode deserialise.
//!
//! There is **no file header**.  The cold tier is anonymous — its name
//! is `<data_dir>/cold/pool_{id}.cold` and the file simply IS a sequence
//! of records, validated lazily on first read.
//!
//! # Concurrency
//!
//! - Append: serialised through a `parking_lot::Mutex<File>` write
//!   handle held inside the pool.  One writer at a time.
//! - Read: each read opens a fresh `File` handle so concurrent reads
//!   from multiple threads don't fight over a seek cursor.  This is
//!   safe because the file is append-only — reads never see a torn
//!   record provided the writer hasn't yet flushed.
//!
//! # Crash safety
//!
//! - The cold-tier file is fsynced on each `evict_neuron` call so an
//!   abrupt termination doesn't lose the just-evicted record.  At scale
//!   this can be batched; a `flush_cold` API is exposed for that future
//!   optimisation.
//! - The `cold_offsets` index lives on the brain.bin snapshot (added
//!   in §17.4 step 2) AND is serialised to the WAL as a `NeuronEvicted`
//!   event so crash recovery can replay it.  Until step 2 the index is
//!   transient — a process restart re-loads the pool's full neuron set
//!   from brain.bin, and any cold-tier records become unreachable
//!   garbage (compaction territory).

use parking_lot::Mutex;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::neuron::{Neuron, NeuronId};

/// Default byte threshold between physical `sync_data()` flushes when
/// running in HDD / batched-sync mode (`16 MiB`).
const DEFAULT_HDD_COLD_SYNC_BYTES: u64 = 16 * 1024 * 1024;
/// Initial positioned read size (`8 KiB`) — covers the 4-byte length prefix
/// plus typical neuron payloads in a single OS I/O syscall.
const COLD_READ_PREFETCH_BYTES: usize = 8 * 1024;

fn cold_batch_sync_bytes() -> Option<u64> {
    if let Ok(mode) = std::env::var("W1Z4RD_COLD_SYNC_MODE") {
        match mode.trim().to_ascii_lowercase().as_str() {
            "strict" | "always" | "per_record" => return None,
            "batch" | "hdd" | "pagecache" => {
                let bytes = std::env::var("W1Z4RD_COLD_SYNC_BYTES")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(DEFAULT_HDD_COLD_SYNC_BYTES);
                return Some(bytes.max(64 * 1024));
            }
            _ => {}
        }
    }
    if crate::store::container::hdd_mode_enabled() {
        let bytes = std::env::var("W1Z4RD_COLD_SYNC_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_HDD_COLD_SYNC_BYTES);
        Some(bytes.max(64 * 1024))
    } else {
        None
    }
}

#[cfg(windows)]
fn pread_file(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn pread_file(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

fn pread_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = pread_file(file, offset, buf)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF during cold positioned read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Append-only cold-tier file for one pool.  Owns the writer handle and a
/// shared positioned-read handle so concurrent readers avoid per-read
/// `CreateFileW` overhead without contending on a seek cursor.
pub struct ColdTier {
    path: PathBuf,
    reader: File,
    writer: Arc<Mutex<ColdWriter>>,
    /// Durable neuron-id → latest-record offset index.  This sidecar is
    /// deliberately independent of `brain.bin`: a process must be able to
    /// locate a sleeping neuron before deserialising the brain that owns it.
    offsets: Arc<RwLock<HashMap<NeuronId, u64>>>,
}

struct ColdWriter {
    file: File,
    index: File,
    /// Current file length in bytes — also the next-append offset.
    /// Tracked manually so we don't pay a seek() on every evict.
    bytes: u64,
    /// Bytes appended since the last physical `sync_data()` barrier.
    unsynced_bytes: u64,
}

impl ColdTier {
    /// Open or create the cold tier at `path`.  Creates parent dirs.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?;
        let bytes = file.seek(SeekFrom::End(0))?;
        let reader = OpenOptions::new().read(true).open(&path)?;
        let index_path = Self::index_path_for(&path);
        let mut index = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&index_path)?;
        let offsets = Self::load_index(&mut index)?;
        index.seek(SeekFrom::End(0))?;
        Ok(Self {
            path,
            reader,
            writer: Arc::new(Mutex::new(ColdWriter {
                file,
                index,
                bytes,
                unsynced_bytes: 0,
            })),
            offsets: Arc::new(RwLock::new(offsets)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path of the compact append-only offset index belonging to a cold tier.
    /// Records are fixed-width `(neuron_id: u32, offset: u64)` little-endian
    /// pairs. Repeated ids are expected; the last complete record wins.
    pub fn index_path(&self) -> PathBuf {
        Self::index_path_for(&self.path)
    }

    fn index_path_for(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".idx");
        PathBuf::from(os)
    }

    fn load_index(index: &mut File) -> io::Result<HashMap<NeuronId, u64>> {
        index.seek(SeekFrom::Start(0))?;
        let len = index.metadata()?.len();
        const RECORD_BYTES: u64 = 12;
        if len % RECORD_BYTES != 0 {
            // A crash can leave only the final index record torn. The neuron
            // body is fsynced first, so discarding that incomplete routing
            // record is safe; the next write or recovery scan can re-index it.
            index.set_len(len - (len % RECORD_BYTES))?;
        }
        let mut offsets = HashMap::new();
        let mut record = [0u8; RECORD_BYTES as usize];
        loop {
            match index.read_exact(&mut record) {
                Ok(()) => {
                    let id = u32::from_le_bytes(record[0..4].try_into().unwrap());
                    let offset = u64::from_le_bytes(record[4..12].try_into().unwrap());
                    offsets.insert(id, offset);
                }
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(error),
            }
        }
        Ok(offsets)
    }

    /// Latest on-disk record offset for `id`, without deserialising a neuron.
    pub fn offset_for(&self, id: NeuronId) -> Option<u64> {
        self.offsets.read().get(&id).copied()
    }

    /// Compact routing snapshot used by lazy pool manifests.
    pub fn offset_snapshot(&self) -> Vec<(NeuronId, u64)> {
        self.offsets
            .read()
            .iter()
            .map(|(&id, &offset)| (id, offset))
            .collect()
    }

    /// Append a serialised neuron and return the offset where the
    /// length-prefix begins.  Caller stores this offset in its index.
    /// fsyncs the file before returning so a crash after this point
    /// does not lose the record.
    pub fn append_neuron(&self, neuron: &Neuron) -> io::Result<u64> {
        let body = bincode::serialize(neuron)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if body.len() > u32::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("cold neuron record too large: {}", body.len()),
            ));
        }
        // Coalesce length prefix + body into one write_all syscall, and
        // coalesce the 12-byte index entry into one write_all syscall.
        let mut frame = Vec::with_capacity(4 + body.len());
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&body);

        let batch_sync = cold_batch_sync_bytes();
        let mut w = self.writer.lock();
        let offset = w.bytes;
        w.file.write_all(&frame)?;
        w.bytes += frame.len() as u64;

        let mut idx_rec = [0u8; 12];
        idx_rec[0..4].copy_from_slice(&neuron.id.to_le_bytes());
        idx_rec[4..12].copy_from_slice(&offset.to_le_bytes());

        match batch_sync {
            None => {
                // Strict SSD default: sync data file before index file.
                w.file.sync_data()?;
                w.index.write_all(&idx_rec)?;
                w.index.sync_data()?;
                w.unsynced_bytes = 0;
            }
            Some(threshold) => {
                // HDD / batched-sync mode: data reaches OS page cache first
                // (immediately coherent for read_neuron), and physical platter
                // FlushFileBuffers runs every `threshold` bytes or on flush().
                w.index.write_all(&idx_rec)?;
                w.unsynced_bytes += frame.len() as u64 + 12;
                if w.unsynced_bytes >= threshold {
                    w.file.sync_data()?;
                    w.index.sync_data()?;
                    w.unsynced_bytes = 0;
                }
            }
        }
        self.offsets.write().insert(neuron.id, offset);
        Ok(offset)
    }

    /// Read the neuron at the given offset using a single positioned read
    /// syscall (`seek_read` / `read_at`) on the shared reader handle.
    pub fn read_neuron(&self, offset: u64) -> io::Result<Neuron> {
        let mut stack_buf = [0u8; COLD_READ_PREFETCH_BYTES];
        let mut filled = 0usize;
        while filled < 4 {
            let n = pread_file(&self.reader, offset + filled as u64, &mut stack_buf[filled..])?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading cold record length",
                ));
            }
            filled += n;
        }
        let body_len = u32::from_le_bytes(stack_buf[0..4].try_into().unwrap()) as usize;
        // Defensive cap.
        if body_len > 16 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cold record length {} > 16 MB cap at offset {}",
                    body_len, offset
                ),
            ));
        }
        if 4 + body_len <= filled {
            return bincode::deserialize(&stack_buf[4..4 + body_len])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
        }
        let mut body = vec![0u8; body_len];
        let already = filled.saturating_sub(4);
        if already > 0 {
            body[..already].copy_from_slice(&stack_buf[4..4 + already]);
        }
        pread_exact(
            &self.reader,
            offset + 4 + already as u64,
            &mut body[already..],
        )?;
        bincode::deserialize(&body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Total bytes written.  Used by /stats + the StorageControlState
    /// pressure signal (Stage 17.8 wiring).
    pub fn bytes(&self) -> u64 {
        self.writer.lock().bytes
    }

    /// Explicit flush + fsync.  Idempotent; safe to call between batches.
    pub fn flush(&self) -> io::Result<()> {
        let mut w = self.writer.lock();
        w.file.flush()?;
        w.file.sync_all()?;
        w.index.flush()?;
        w.index.sync_all()?;
        w.unsynced_bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neuron::{Neuron, NeuronKind, NeuronRef};

    fn tmpdir(test: &str) -> PathBuf {
        let pid = std::process::id();
        let nano = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("w1z4rd_cold_{}_{}_{}", test, pid, nano));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn round_trip_single_neuron() {
        let dir = tmpdir("rt1");
        let cold = ColdTier::open(dir.join("pool.cold")).unwrap();

        let mut n = Neuron::new_atom(7, "t:abc".into(), NeuronKind::Excitatory, 100);
        n.reinforce_terminal(NeuronRef::new(1, 42), 0.5, 100, 1.0);
        n.bump_salience(0.3);

        let off = cold.append_neuron(&n).unwrap();
        assert_eq!(off, 0, "first append must land at offset 0");

        let restored = cold.read_neuron(off).unwrap();
        assert_eq!(restored.id, n.id);
        assert_eq!(restored.label, n.label);
        assert_eq!(restored.kind, n.kind);
        assert_eq!(restored.terminals.len(), 1);
        assert_eq!(restored.terminals[0].target, n.terminals[0].target);
        assert!((restored.salience - n.salience).abs() < 1e-6);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn round_trip_many_neurons_with_independent_offsets() {
        let dir = tmpdir("rt_many");
        let cold = ColdTier::open(dir.join("pool.cold")).unwrap();
        let mut offsets = Vec::new();
        for i in 0..20u32 {
            let n = Neuron::new_atom(i, format!("t:n{i}"), NeuronKind::Excitatory, i as u64);
            offsets.push(cold.append_neuron(&n).unwrap());
        }
        for (i, off) in offsets.iter().enumerate() {
            let restored = cold.read_neuron(*off).unwrap();
            assert_eq!(restored.id, i as u32);
            assert_eq!(restored.label, format!("t:n{i}"));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reopen_existing_file_preserves_records() {
        let dir = tmpdir("reopen");
        let path = dir.join("pool.cold");
        let mut written_offs = Vec::new();
        {
            let cold = ColdTier::open(&path).unwrap();
            for i in 0..5u32 {
                let n = Neuron::new_atom(i, format!("t:{i}"), NeuronKind::Excitatory, 0);
                written_offs.push(cold.append_neuron(&n).unwrap());
            }
            cold.flush().unwrap();
        }
        // Reopen — bytes counter must advance past existing length so
        // new appends don't overwrite old data.
        let cold = ColdTier::open(&path).unwrap();
        for (i, off) in written_offs.iter().enumerate() {
            assert_eq!(cold.offset_for(i as u32), Some(*off));
        }
        let next = cold
            .append_neuron(&Neuron::new_atom(
                99,
                "t:reopen".into(),
                NeuronKind::Excitatory,
                0,
            ))
            .unwrap();
        assert!(
            next > *written_offs.last().unwrap(),
            "reopen append offset must exceed last prior offset"
        );
        // Existing records must still be readable at their original offsets.
        for (i, off) in written_offs.iter().enumerate() {
            let restored = cold.read_neuron(*off).unwrap();
            assert_eq!(restored.id, i as u32);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn latest_index_record_wins_without_reading_neuron_bodies() {
        let dir = tmpdir("index_latest");
        let path = dir.join("pool.cold");
        let cold = ColdTier::open(&path).unwrap();
        let first = cold
            .append_neuron(&Neuron::new_atom(
                7,
                "t:first".into(),
                NeuronKind::Excitatory,
                0,
            ))
            .unwrap();
        let second = cold
            .append_neuron(&Neuron::new_atom(
                7,
                "t:second".into(),
                NeuronKind::Excitatory,
                1,
            ))
            .unwrap();
        assert!(second > first);
        drop(cold);

        let reopened = ColdTier::open(&path).unwrap();
        assert_eq!(reopened.offset_for(7), Some(second));
        let restored = reopened.read_neuron(second).unwrap();
        assert_eq!(restored.label, "t:second");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn torn_final_index_record_is_discarded_on_open() {
        let dir = tmpdir("index_torn");
        let path = dir.join("pool.cold");
        let cold = ColdTier::open(&path).unwrap();
        let offset = cold
            .append_neuron(&Neuron::new_atom(
                3,
                "t:stable".into(),
                NeuronKind::Excitatory,
                0,
            ))
            .unwrap();
        let index_path = cold.index_path();
        drop(cold);

        {
            let mut index = OpenOptions::new().append(true).open(&index_path).unwrap();
            index.write_all(&99u32.to_le_bytes()[..2]).unwrap();
            index.sync_all().unwrap();
        }
        let reopened = ColdTier::open(&path).unwrap();
        assert_eq!(reopened.offset_for(3), Some(offset));
        assert_eq!(reopened.offset_for(99), None);
        assert_eq!(std::fs::metadata(index_path).unwrap().len() % 12, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bytes_counter_accurate() {
        let dir = tmpdir("bytes");
        let cold = ColdTier::open(dir.join("pool.cold")).unwrap();
        assert_eq!(cold.bytes(), 0);
        let n = Neuron::new_atom(0, "t:a".into(), NeuronKind::Excitatory, 0);
        let body_len = bincode::serialize(&n).unwrap().len();
        let _off = cold.append_neuron(&n).unwrap();
        assert_eq!(cold.bytes(), 4 + body_len as u64);
        std::fs::remove_dir_all(&dir).ok();
    }
}
