#!/usr/bin/env python3
"""scripts/wbrain_gcs_backup.py

Private Google Cloud Storage Rolling "Last-Good-Two" `.wbrain` Backup & Recovery Manager.

Guarantees:
1. Pre-Upload Recovery & Integrity Gate:
   Refuses to upload any `.wbrain` container unless it passes:
   - `MAGIC == b"W1ZBRAIN"`, `VERSION == 4`, `size >= 4096` bytes
   - Valid winning dual-slot header (`SLOT_A` at 16..80 or `SLOT_B` at 80..144)
     pointing to a valid `W1ZMANI1` manifest record whose 32-byte digest matches
     (supporting BOTH native Rust `BrainContainer` BLAKE3 slot digests and
     cross-platform `W1ZBRAIN` v4 SHA-256 slot digests!)
   - Non-empty, readable `W1ZNEUR1` neuron records (`neuron_count >= 1`).

2. Strict Rolling "Last-Good-Two" Slot Rotation:
   Maintains AT MOST 2 `.wbrain` backup files in `gs://<bucket>/backups/`:
   - `slot-1-good.wbrain` (+ `slot-1-good.meta.json`)
   - `slot-2-good.wbrain` (+ `slot-2-good.meta.json`)
   - `pointer.json` (`latest_good_slot` in `{1, 2}`, `previous_good_slot`, `generation`,
     `sha256`, `neuron_count`, `verified_at_utc`).
   Uploads first to `backups/.staging.wbrain`, verifies remote byte size, copies into
   the older slot ONLY AFTER upload succeeds, updates metadata + `pointer.json`, removes
   `.staging.wbrain`, and purges any stray `.wbrain` objects.

3. Verified Restore with Automatic Fallback:
   `restore --which latest|previous --out <path>` downloads, verifies SHA-256 + `.wbrain`
   manifest/neuron integrity, and automatically falls back from `latest` to `previous`
   if `latest` is ever unreachable or fails verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BUCKET = "gs://w1z4rdv1510n-wbrain-backups-22059000239"
BACKUP_PREFIX = "backups"

HEADER_BYTES = 4096
MAGIC = b"W1ZBRAIN"
VERSION = 4
SLOT_A_OFFSET = 16
SLOT_B_OFFSET = 80
SLOT_SIZE = 64

NEURON_MARKER = b"W1ZNEUR1"
DELTA_MARKER = b"W1ZNDLT1"
AUX_MARKER = b"W1ZAUX01"
MANIFEST_MARKER = b"W1ZMANI1"

ALLOWED_WBRAIN_OBJECTS = frozenset({"slot-1-good.wbrain", "slot-2-good.wbrain"})


# ---------------------------------------------------------------------------
# Pure-Python Official BLAKE3 (Fallback when `blake3` wheel is not installed)
# ---------------------------------------------------------------------------

_B3_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1
_B3_CHUNK_END = 2
_B3_PARENT = 4
_B3_ROOT = 8


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _b3_g(s: List[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _b3_compress(
    cv: Tuple[int, ...],
    block_words: Tuple[int, ...],
    counter: int,
    block_len: int,
    flags: int,
) -> Tuple[int, ...]:
    s = [
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & 0xFFFFFFFF, (counter >> 32) & 0xFFFFFFFF,
        block_len & 0xFFFFFFFF, flags & 0xFFFFFFFF,
    ]
    m = list(block_words)
    for r in range(7):
        _b3_g(s, 0, 4, 8, 12, m[0], m[1])
        _b3_g(s, 1, 5, 9, 13, m[2], m[3])
        _b3_g(s, 2, 6, 10, 14, m[4], m[5])
        _b3_g(s, 3, 7, 11, 15, m[6], m[7])
        _b3_g(s, 0, 5, 10, 15, m[8], m[9])
        _b3_g(s, 1, 6, 11, 12, m[10], m[11])
        _b3_g(s, 2, 7, 8, 13, m[12], m[13])
        _b3_g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _B3_PERM]
    return tuple((s[i] ^ s[i + 8]) & 0xFFFFFFFF for i in range(8))


def _b3_words_from_block(block: bytes) -> Tuple[int, ...]:
    padded = block + b"\x00" * (64 - len(block))
    return struct.unpack("<16I", padded)


def _b3_chunk_output(chunk: bytes, chunk_counter: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
    cv: Tuple[int, ...] = _B3_IV
    if not chunk:
        return (cv, _b3_words_from_block(b""), 0, _B3_CHUNK_START | _B3_CHUNK_END)
    num_blocks = (len(chunk) + 63) // 64
    for b_idx in range(num_blocks):
        blk = chunk[b_idx * 64 : (b_idx + 1) * 64]
        flags = 0
        if b_idx == 0:
            flags |= _B3_CHUNK_START
        if b_idx == num_blocks - 1:
            flags |= _B3_CHUNK_END
        words = _b3_words_from_block(blk)
        if b_idx == num_blocks - 1:
            return (cv, words, len(blk), flags)
        cv = _b3_compress(cv, words, chunk_counter, len(blk), flags)
    raise RuntimeError("unreachable")


def blake3_digest(data: bytes) -> bytes:
    try:
        import blake3  # type: ignore
        return blake3.blake3(data).digest()
    except ImportError:
        pass

    if len(data) <= 1024:
        cv, words, blen, flags = _b3_chunk_output(data, 0)
        out_cv = _b3_compress(cv, words, 0, blen, flags | _B3_ROOT)
        return struct.pack("<8I", *out_cv)

    cv_stack: List[Tuple[int, ...]] = []
    num_chunks = (len(data) + 1023) // 1024
    for c_idx in range(num_chunks - 1):
        chunk = data[c_idx * 1024 : (c_idx + 1) * 1024]
        cv, words, blen, flags = _b3_chunk_output(chunk, c_idx)
        new_cv = _b3_compress(cv, words, c_idx, blen, flags)
        total_chunks = c_idx + 1
        while (total_chunks & 1) == 0:
            left_cv = cv_stack.pop()
            parent_words = left_cv + new_cv
            new_cv = _b3_compress(_B3_IV, parent_words, 0, 64, _B3_PARENT)
            total_chunks >>= 1
        cv_stack.append(new_cv)

    last_idx = num_chunks - 1
    last_chunk = data[last_idx * 1024 :]
    cv, words, blen, flags = _b3_chunk_output(last_chunk, last_idx)
    if not cv_stack:
        out_cv = _b3_compress(cv, words, last_idx, blen, flags | _B3_ROOT)
        return struct.pack("<8I", *out_cv)

    right_cv = _b3_compress(cv, words, last_idx, blen, flags)
    while len(cv_stack) > 1:
        left_cv = cv_stack.pop()
        right_cv = _b3_compress(_B3_IV, left_cv + right_cv, 0, 64, _B3_PARENT)
    left_cv = cv_stack.pop()
    root_cv = _b3_compress(_B3_IV, left_cv + right_cv, 0, 64, _B3_PARENT | _B3_ROOT)
    return struct.pack("<8I", *root_cv)


assert (
    blake3_digest(b"").hex()
    == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
), "BLAKE3 self-test failed!"


# ---------------------------------------------------------------------------
# 1. Pre-Upload & Post-Restore `.wbrain` Integrity & Recovery Gate
# ---------------------------------------------------------------------------

def verify_wbrain_file(path: Path) -> Dict[str, Any]:
    """Strictly validates a `.wbrain` v4 container (supporting BOTH native Rust
    `BrainContainer` BLAKE3 slot digests and cross-platform SHA-256 slot digests)."""
    if not path.is_file():
        raise ValueError(f".wbrain file does not exist: {path}")
    size_bytes = path.stat().st_size
    if size_bytes < HEADER_BYTES:
        raise ValueError(f"Invalid .wbrain size ({size_bytes} < {HEADER_BYTES} bytes)")

    raw = path.read_bytes()
    if raw[0:8] != MAGIC:
        raise ValueError(f"Invalid .wbrain magic: {raw[0:8]!r} != b'W1ZBRAIN'")
    (ver,) = struct.unpack("<I", raw[8:12])
    if ver != VERSION:
        raise ValueError(f"Unsupported .wbrain version {ver} (expected {VERSION})")

    valid_slots: List[Dict[str, Any]] = []
    slot_errors: List[str] = []

    for slot_name, slot_off in (("SLOT_A", SLOT_A_OFFSET), ("SLOT_B", SLOT_B_OFFSET)):
        slot = raw[slot_off : slot_off + SLOT_SIZE]
        gen, m_off, m_len = struct.unpack("<QQQ", slot[0:24])
        expected_digest = slot[24:56]
        if gen == 0 or m_off < HEADER_BYTES or m_len == 0:
            continue

        # Variant A: Cross-platform W1ZBRAIN v4 JSON-record container
        # `m_len` is total `W1ZMANI1` record length (`16 + json_len`), SHA-256 over `m_rec`
        if m_off + m_len <= len(raw) and m_len >= 16:
            m_rec = raw[m_off : m_off + m_len]
            if m_rec[0:8] == MANIFEST_MARKER:
                (inner_len,) = struct.unpack("<Q", m_rec[8:16])
                if 16 + inner_len == m_len:
                    if hashlib.sha256(m_rec).digest() == expected_digest:
                        manifest_obj = json.loads(m_rec[16 : 16 + inner_len].decode("utf-8"))
                        valid_slots.append({
                            "slot": slot_name,
                            "variant": "cross_platform_sha256_v4",
                            "generation": int(gen),
                            "manifest_offset": int(m_off),
                            "manifest_len": int(m_len),
                            "manifest_digest_hex": expected_digest.hex(),
                            "manifest_obj": manifest_obj,
                        })
                        continue
                    else:
                        slot_errors.append(f"{slot_name}: SHA-256 manifest digest mismatch")
                        continue

        # Variant B: Native Rust `BrainContainer` (`crates/brain/src/store/container.rs`)
        # `m_len` is bincode `body` length (`m_rec` occupies `16 + m_len` bytes), BLAKE3 over `body`
        if m_off + 16 + m_len <= len(raw):
            marker = raw[m_off : m_off + 8]
            (body_len,) = struct.unpack("<Q", raw[m_off + 8 : m_off + 16])
            if marker == MANIFEST_MARKER and body_len == m_len:
                body = raw[m_off + 16 : m_off + 16 + m_len]
                if blake3_digest(body) == expected_digest:
                    # First two fields of bincode `BrainContainerManifest` are `generation: u64, tick: u64`
                    if len(body) < 16:
                        slot_errors.append(f"{slot_name}: truncated bincode BrainContainerManifest")
                        continue
                    m_gen, m_tick = struct.unpack("<QQ", body[0:16])
                    if m_gen != gen:
                        slot_errors.append(f"{slot_name}: bincode generation {m_gen} != slot {gen}")
                        continue
                    valid_slots.append({
                        "slot": slot_name,
                        "variant": "native_rust_blake3_v4",
                        "generation": int(gen),
                        "tick": int(m_tick),
                        "manifest_offset": int(m_off),
                        "manifest_len": int(m_len),
                        "manifest_digest_hex": expected_digest.hex(),
                    })
                    continue
                else:
                    slot_errors.append(f"{slot_name}: BLAKE3 manifest digest mismatch")
                    continue

        slot_errors.append(f"{slot_name}: invalid manifest offset/length ({m_off}, {m_len})")

    if not valid_slots:
        detail = "; ".join(slot_errors) if slot_errors else "both slots empty/zero"
        raise ValueError(f"No valid crash-safe manifest slot in {path}: {detail}")

    # Any populated slot that failed digest check indicates corruption if no newer clean slot supersedes it;
    # enforce strict check if all populated slots failed, or select highest valid generation.
    valid_slots.sort(key=lambda s: s["generation"], reverse=True)
    winner = valid_slots[0]

    # Verify readable, non-empty `W1ZNEUR1` neuron records!
    neuron_count = 0
    if winner["variant"] == "cross_platform_sha256_v4":
        m_obj = winner["manifest_obj"]
        offsets = m_obj.get("neuron_offsets") or []
        for off in offsets:
            off = int(off)
            if off < HEADER_BYTES or off + 20 > len(raw):
                raise ValueError(f"Out-of-bounds W1ZNEUR1 offset {off}")
            if raw[off : off + 8] != NEURON_MARKER:
                raise ValueError(f"Missing W1ZNEUR1 marker at offset {off}")
            _pool_id, _nid, plen = struct.unpack("<III", raw[off + 8 : off + 20])
            if plen <= 0 or off + 20 + plen > len(raw):
                raise ValueError(f"Truncated/empty W1ZNEUR1 payload at offset {off}")
            json.loads(raw[off + 20 : off + 20 + plen].decode("utf-8"))
            neuron_count += 1
        tick = int(m_obj.get("tick", 0))
    else:
        # Walk record stream from 4096 up to `winner["manifest_offset"]`
        cursor = HEADER_BYTES
        limit = winner["manifest_offset"]
        unique_neurons = set()
        while cursor + 16 <= limit:
            mk = raw[cursor : cursor + 8]
            if mk == NEURON_MARKER:
                if cursor + 24 > limit:
                    raise ValueError(f"Truncated W1ZNEUR1 header at {cursor}")
                pool_id, nid, blen = struct.unpack("<IIQ", raw[cursor + 8 : cursor + 24])
                if blen == 0 or cursor + 24 + blen > len(raw):
                    raise ValueError(f"Truncated/empty W1ZNEUR1 body at {cursor}")
                unique_neurons.add((pool_id, nid))
                cursor += 24 + blen
            elif mk == AUX_MARKER:
                if cursor + 24 > limit:
                    raise ValueError(f"Truncated W1ZAUX01 header at {cursor}")
                _pool_id, _kind, blen = struct.unpack("<IIQ", raw[cursor + 8 : cursor + 24])
                if cursor + 24 + blen > len(raw):
                    raise ValueError(f"Truncated W1ZAUX01 body at {cursor}")
                cursor += 24 + blen
            elif mk == DELTA_MARKER:
                if cursor + 32 > limit:
                    raise ValueError(f"Truncated W1ZNDLT1 header at {cursor}")
                pool_id, nid, _base, blen = struct.unpack("<IIQQ", raw[cursor + 8 : cursor + 32])
                if cursor + 32 + blen > len(raw):
                    raise ValueError(f"Truncated W1ZNDLT1 body at {cursor}")
                unique_neurons.add((pool_id, nid))
                cursor += 32 + blen
            elif mk == MANIFEST_MARKER:
                (blen,) = struct.unpack("<Q", raw[cursor + 8 : cursor + 16])
                if cursor + 16 + blen > len(raw):
                    raise ValueError(f"Truncated historical W1ZMANI1 body at {cursor}")
                cursor += 16 + blen
            else:
                raise ValueError(f"Unrecognized record marker {mk!r} at offset {cursor}")
        neuron_count = len(unique_neurons)
        tick = winner["tick"]

    if neuron_count <= 0:
        raise ValueError(f"Refusing empty .wbrain container with neuron_count={neuron_count}")

    return {
        "ok": True,
        "path": str(path.resolve()),
        "size_bytes": size_bytes,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "winning_slot": winner["slot"],
        "variant": winner["variant"],
        "generation": winner["generation"],
        "tick": tick,
        "neuron_count": neuron_count,
        "manifest_digest_hex": winner["manifest_digest_hex"],
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ---------------------------------------------------------------------------
# 2. `gcloud storage` Subprocess Helpers
# ---------------------------------------------------------------------------

def _gcloud_bin() -> str:
    found = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    if not found:
        raise RuntimeError("gcloud CLI not found in PATH")
    return found


def _run_gcloud(args: List[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [_gcloud_bin()] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"gcloud command failed ({' '.join(args)}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def _gcs_uri(bucket: str, rel_name: str) -> str:
    b = bucket.rstrip("/")
    if not b.startswith("gs://"):
        b = f"gs://{b}"
    return f"{b}/{BACKUP_PREFIX}/{rel_name}"


def _read_gcs_json(bucket: str, rel_name: str) -> Optional[Dict[str, Any]]:
    uri = _gcs_uri(bucket, rel_name)
    proc = _run_gcloud(["storage", "cat", uri], check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return json.loads(proc.stdout)


def _write_gcs_json(bucket: str, rel_name: str, payload: Dict[str, Any]) -> None:
    uri = _gcs_uri(bucket, rel_name)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(payload, tf, indent=2)
        tmp_path = Path(tf.name)
    try:
        _run_gcloud(["storage", "cp", str(tmp_path), uri, "--quiet"])
    finally:
        tmp_path.unlink(missing_ok=True)


def _describe_gcs_object_size(uri: str) -> Optional[int]:
    proc = _run_gcloud(["storage", "objects", "describe", uri, "--format=json"], check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = json.loads(proc.stdout)
    return int(info.get("size", -1))


def _list_gcs_backup_uris(bucket: str) -> List[str]:
    prefix_uri = f"{bucket.rstrip('/')}/{BACKUP_PREFIX}/"
    proc = _run_gcloud(["storage", "ls", prefix_uri], check=False)
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("gs://")]


# ---------------------------------------------------------------------------
# 3. Rolling "Last-Good-Two" Backup, Status & Restore Commands
# ---------------------------------------------------------------------------

def cmd_backup(bucket: str, candidate_path: Path) -> Dict[str, Any]:
    # Step 1: Pre-upload recovery & integrity gate
    verified = verify_wbrain_file(candidate_path)

    # Step 2: Inspect existing pointer.json to choose the older slot
    pointer = _read_gcs_json(bucket, "pointer.json")
    if pointer and pointer.get("latest_good_slot") in (1, 2):
        prev_latest = int(pointer["latest_good_slot"])
        target_slot = 2 if prev_latest == 1 else 1
        prev_slot_uri = _gcs_uri(bucket, f"slot-{prev_latest}-good.wbrain")
        previous_good_slot: Optional[int] = (
            prev_latest if _describe_gcs_object_size(prev_slot_uri) is not None else None
        )
        backup_seq = int(pointer.get("backup_sequence", 0)) + 1
    else:
        target_slot = 1
        previous_good_slot = None
        backup_seq = 1

    staging_uri = _gcs_uri(bucket, ".staging.wbrain")
    target_wbrain_name = f"slot-{target_slot}-good.wbrain"
    target_meta_name = f"slot-{target_slot}-good.meta.json"
    target_wbrain_uri = _gcs_uri(bucket, target_wbrain_name)

    # Step 3: Upload candidate to `.staging.wbrain` first and verify remote byte size
    _run_gcloud(["storage", "cp", str(candidate_path), staging_uri, "--quiet"])
    remote_staging_size = _describe_gcs_object_size(staging_uri)
    if remote_staging_size != verified["size_bytes"]:
        _run_gcloud(["storage", "rm", staging_uri, "--quiet"], check=False)
        raise RuntimeError(
            f"Remote staging size mismatch ({remote_staging_size} != {verified['size_bytes']}); "
            "existing good slots left completely untouched!"
        )

    # Step 4: Copy `.staging.wbrain` -> `slot-{target_slot}-good.wbrain` (overwriting older slot ONLY now!)
    _run_gcloud(["storage", "cp", staging_uri, target_wbrain_uri, "--quiet"])
    remote_slot_size = _describe_gcs_object_size(target_wbrain_uri)
    if remote_slot_size != verified["size_bytes"]:
        raise RuntimeError(
            f"Remote slot-{target_slot} size mismatch ({remote_slot_size} != {verified['size_bytes']})"
        )

    # Step 5: Write slot metadata + updated pointer.json
    slot_meta = {
        "slot": target_slot,
        "backup_sequence": backup_seq,
        "generation": verified["generation"],
        "tick": verified["tick"],
        "neuron_count": verified["neuron_count"],
        "variant": verified["variant"],
        "winning_header_slot": verified["winning_slot"],
        "size_bytes": verified["size_bytes"],
        "sha256": verified["sha256"],
        "manifest_digest_hex": verified["manifest_digest_hex"],
        "source_filename": candidate_path.name,
        "verified_at_utc": verified["verified_at_utc"],
    }
    _write_gcs_json(bucket, target_meta_name, slot_meta)

    new_pointer = {
        "latest_good_slot": target_slot,
        "previous_good_slot": previous_good_slot,
        "backup_sequence": backup_seq,
        "generation": verified["generation"],
        "tick": verified["tick"],
        "sha256": verified["sha256"],
        "size_bytes": verified["size_bytes"],
        "neuron_count": verified["neuron_count"],
        "variant": verified["variant"],
        "verified_at_utc": verified["verified_at_utc"],
    }
    _write_gcs_json(bucket, "pointer.json", new_pointer)

    # Step 6: Remove `.staging.wbrain` and purge any stray `.wbrain` objects so AT MOST 2 exist
    _run_gcloud(["storage", "rm", staging_uri, "--quiet"], check=False)
    purged_strays: List[str] = []
    for uri in _list_gcs_backup_uris(bucket):
        name = uri.rsplit("/", 1)[-1]
        if name.endswith(".wbrain") and name not in ALLOWED_WBRAIN_OBJECTS:
            _run_gcloud(["storage", "rm", uri, "--quiet"], check=False)
            purged_strays.append(uri)

    remaining_wbrains = [
        uri for uri in _list_gcs_backup_uris(bucket) if uri.rsplit("/", 1)[-1].endswith(".wbrain")
    ]
    if len(remaining_wbrains) > 2:
        raise RuntimeError(f"Invariant violation: >2 .wbrain objects in bucket: {remaining_wbrains}")

    return {
        "action": "backup",
        "bucket": bucket,
        "target_slot": target_slot,
        "previous_good_slot": previous_good_slot,
        "backup_sequence": backup_seq,
        "pointer": new_pointer,
        "wbrain_objects_in_bucket": remaining_wbrains,
        "purged_strays": purged_strays,
    }


def cmd_status(bucket: str) -> Dict[str, Any]:
    pointer = _read_gcs_json(bucket, "pointer.json")
    slot1_meta = _read_gcs_json(bucket, "slot-1-good.meta.json")
    slot2_meta = _read_gcs_json(bucket, "slot-2-good.meta.json")
    uris = _list_gcs_backup_uris(bucket)
    wbrain_uris = [u for u in uris if u.rsplit("/", 1)[-1].endswith(".wbrain")]
    return {
        "bucket": bucket,
        "pointer": pointer,
        "slot_1_meta": slot1_meta,
        "slot_2_meta": slot2_meta,
        "wbrain_object_count": len(wbrain_uris),
        "wbrain_objects": wbrain_uris,
        "all_objects": uris,
    }


def cmd_restore(bucket: str, which: str, out_path: Path) -> Dict[str, Any]:
    pointer = _read_gcs_json(bucket, "pointer.json")
    if not pointer or pointer.get("latest_good_slot") not in (1, 2):
        raise RuntimeError(f"No valid pointer.json found in {bucket}/{BACKUP_PREFIX}/")

    latest_slot = int(pointer["latest_good_slot"])
    prev_slot = pointer.get("previous_good_slot")
    prev_slot_int = int(prev_slot) if prev_slot in (1, 2) else None

    if which == "latest":
        candidate_slots = [latest_slot] + ([prev_slot_int] if prev_slot_int else [])
    elif which == "previous":
        if prev_slot_int is None:
            raise RuntimeError("No previous_good_slot recorded yet in pointer.json")
        candidate_slots = [prev_slot_int]
    else:
        raise ValueError(f"Unsupported --which '{which}' (expected 'latest' or 'previous')")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []

    for idx, slot_num in enumerate(candidate_slots):
        wbrain_uri = _gcs_uri(bucket, f"slot-{slot_num}-good.wbrain")
        meta = _read_gcs_json(bucket, f"slot-{slot_num}-good.meta.json")
        tmp_dl = out_path.with_suffix(f".restore-slot{slot_num}.tmp")
        try:
            _run_gcloud(["storage", "cp", wbrain_uri, str(tmp_dl), "--quiet"])
            verified = verify_wbrain_file(tmp_dl)
            if meta and meta.get("sha256") and verified["sha256"] != meta["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch vs slot-{slot_num}-good.meta.json "
                    f"({verified['sha256']} != {meta['sha256']})"
                )
            os.replace(tmp_dl, out_path)
            return {
                "action": "restore",
                "requested_which": which,
                "restored_slot": slot_num,
                "used_automatic_fallback": idx > 0,
                "out_path": str(out_path.resolve()),
                "verified": verified,
                "slot_meta": meta,
            }
        except Exception as exc:
            tmp_dl.unlink(missing_ok=True)
            errors.append(f"slot-{slot_num}: {exc}")

    raise RuntimeError(f"Restore failed across candidate slots {candidate_slots}: {'; '.join(errors)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Private GCS Rolling Last-Good-Two .wbrain Backup & Restore Manager"
    )
    parser.add_argument(
        "--bucket",
        default=DEFAULT_BUCKET,
        help=f"Target GCS bucket URI (default: {DEFAULT_BUCKET})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Verify local .wbrain file integrity without uploading")
    p_verify.add_argument("path", type=Path, help="Path to local .wbrain file")

    sub.add_parser("status", help="Inspect remote Last-Good-Two backup slots and pointer.json")

    p_backup = sub.add_parser("backup", help="Verify and upload .wbrain into older rolling backup slot")
    p_backup.add_argument("path", type=Path, help="Path to verified .wbrain file")

    p_restore = sub.add_parser("restore", help="Download and verify latest or previous good .wbrain")
    p_restore.add_argument(
        "--which",
        choices=["latest", "previous"],
        default="latest",
        help="Which rolling slot to restore (default: latest, with automatic fallback to previous)",
    )
    p_restore.add_argument("--out", required=True, type=Path, help="Destination path for restored .wbrain")

    args = parser.parse_args()
    try:
        if args.command == "verify":
            res = verify_wbrain_file(args.path)
        elif args.command == "status":
            res = cmd_status(args.bucket)
        elif args.command == "backup":
            res = cmd_backup(args.bucket, args.path)
        elif args.command == "restore":
            res = cmd_restore(args.bucket, args.which, args.out)
        else:
            raise ValueError(f"Unknown command {args.command}")
        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
