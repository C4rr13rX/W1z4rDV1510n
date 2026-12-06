"""Detached resumable zlib-compressed SHA-256 verified cold-archive mover (Pegasus D: -> Cluster1 1TB HDD).

Streams compressed 4 MiB chunks over SSH to a single remote Python receiver on Cluster1 that
decompresses, writes to disk, and computes SHA-256 in a single pass (zero second HDD read pass,
and 3-5x faster across Cluster1's 100 Mbps NIC). Only unlinks a Pegasus D: source file after
Cluster1 echoes `OK|<exact_size>|<exact_sha256>`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

REMOTE_ROOT = r"C:\W1z4rDV1510n-Cluster1\cold-archive"
LOG_PATH = Path(r"D:\Projects\W1z4rDV1510n\logs\cold_archive_transfer.log")
MANIFEST_LOCAL = Path(r"D:\Projects\W1z4rDV1510n\COLD_ARCHIVE_MANIFEST.json")
POINTER_LOCAL = Path(r"D:\Projects\W1z4rDV1510n\COLD_ARCHIVE_LOCATION.txt")

TARGETS = [
    ("w1z4rdv1510n-data-cold", Path(r"D:\w1z4rdv1510n-data\cold")),
    ("brain-data-text", Path(r"D:\Projects\W1z4rDV1510n\brain-data-text")),
    ("brain.wbrain.failover-20260906", Path(r"D:\Projects\W1z4rDV1510n\brain-data\brain.wbrain.failover-20260906")),
    ("brain.bin.20260819", Path(r"D:\Projects\W1z4rDV1510n\brain-data\brain.bin")),
    ("programming-nofeedback-20260713", Path(r"D:\Projects\W1z4rDV1510n\runtime\brains\programming-nofeedback-20260713")),
    ("brain.tick54526-pre-action-collapse.bin", Path(r"D:\Projects\W1z4rDV1510n\runtime\brains\programming-integrated-20260713\brain.tick54526-pre-action-collapse.bin")),
]

REMOTE_RECEIVER_PS = r"""
param([string]$DestPath)
$ErrorActionPreference = 'Stop'
$dir = Split-Path -Parent $DestPath
if (-not (Test-Path -LiteralPath $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}
$tmpPath = "$DestPath.part"
$inStream = [Console]::OpenStandardInput()
$deflate = New-Object System.IO.Compression.DeflateStream($inStream, [System.IO.Compression.CompressionMode]::Decompress)
$sha = [System.Security.Cryptography.SHA256]::Create()
$fs = [System.IO.File]::Open($tmpPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
$buf = New-Object byte[] (4 * 1024 * 1024)
[int64]$total = 0
try {
    while ($true) {
        $n = $deflate.Read($buf, 0, $buf.Length)
        if ($n -le 0) { break }
        $fs.Write($buf, 0, $n)
        [void]$sha.TransformBlock($buf, 0, $n, $null, 0)
        $total += $n
    }
    [void]$sha.TransformFinalBlock([byte[]]::new(0), 0, 0)
    $fs.Flush($true)
} finally {
    $fs.Dispose()
    $deflate.Dispose()
}
if (Test-Path -LiteralPath $DestPath) {
    Remove-Item -LiteralPath $DestPath -Force
}
Move-Item -LiteralPath $tmpPath -Destination $DestPath -Force
$hex = ([BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
Write-Output "OK|$total|$hex"
"""


def log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def stream_compressed_and_verify(src: Path, remote_win_path: str) -> tuple[int, str, float, int]:
    t0 = time.perf_counter()
    local_size = src.stat().st_size
    ps_call = f"& {{ {REMOTE_RECEIVER_PS} }} -DestPath '{remote_win_path}'"
    b64 = base64.b64encode(ps_call.encode("utf-16le")).decode("ascii")

    proc = subprocess.Popen(
        ["ssh", "cluster1", f"powershell.exe -NoProfile -EncodedCommand {b64}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert proc.stdin is not None
    # Raw deflate stream (-zlib.MAX_WBITS) matches .NET System.IO.Compression.DeflateStream!
    compressor = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=-zlib.MAX_WBITS)
    local_hash = hashlib.sha256()
    wire_bytes = 0

    try:
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                local_hash.update(chunk)
                comp = compressor.compress(chunk)
                if comp:
                    proc.stdin.write(comp)
                    wire_bytes += len(comp)
            tail = compressor.flush()
            if tail:
                proc.stdin.write(tail)
                wire_bytes += len(tail)
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise

    out_b, err_b = proc.communicate(timeout=3600)
    out = out_b.decode("utf-8", errors="replace").strip()
    err = err_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"Remote stream failed ({proc.returncode}): {err} | {out}")

    local_hex = local_hash.hexdigest().lower()
    r_size = -1
    r_hex = ""
    for line in reversed(out.splitlines()):
        if line.strip().startswith("OK|"):
            _, sz_s, hx = line.strip().split("|", 2)
            r_size = int(sz_s)
            r_hex = hx.strip().lower()
            break

    if r_size != local_size or r_hex != local_hex:
        raise RuntimeError(
            f"SHA-256 verification failed for {src}: local=({local_size},{local_hex}) vs remote=({r_size},{r_hex})"
        )
    return local_size, local_hex, time.perf_counter() - t0, wire_bytes


def main() -> int:
    free0 = shutil.disk_usage("D:\\").free / (1024**3)
    log(f"Starting detached compressed cold-archive offload (Pegasus D: currently {free0:.2f} GiB free)")

    existing_entries = []
    if MANIFEST_LOCAL.exists():
        try:
            existing_entries = json.loads(MANIFEST_LOCAL.read_text(encoding="utf-8")).get("files", [])
        except Exception:
            existing_entries = []

    manifest_entries = list(existing_entries)

    for slug, src in TARGETS:
        if not src.exists():
            log(f"Target {slug} ({src}) already archived & removed.")
            continue

        files: list[tuple[Path, str]] = []
        if src.is_file():
            files.append((src, f"{REMOTE_ROOT}\\{slug}"))
        else:
            for root, _, fnames in os.walk(src):
                for fn in sorted(fnames):
                    fp = Path(root) / fn
                    rel = str(fp.relative_to(src))
                    files.append((fp, f"{REMOTE_ROOT}\\{slug}\\{rel}"))

        log(f"Archiving {slug}: {len(files)} remaining file(s)...")
        for fp, remote_win in files:
            sz, sha, dt, wire = stream_compressed_and_verify(fp, remote_win)
            mb = sz / (1024 * 1024)
            wmb = wire / (1024 * 1024)
            eff_mbs = mb / max(dt, 0.001)
            log(
                f"  VERIFIED {fp.name}: {mb:.1f} MiB -> {wmb:.1f} MiB wire ({eff_mbs:.1f} MiB/s eff, {dt:.1f}s) "
                f"sha256={sha[:12]}... -> unlinking local D: file"
            )
            manifest_entries.append({
                "original_pegasus_path": str(fp),
                "cluster1_archive_path": remote_win,
                "size_bytes": sz,
                "wire_compressed_bytes": wire,
                "sha256": sha,
                "archived_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            # Persist incremental manifest before unlinking!
            MANIFEST_LOCAL.write_text(
                json.dumps(
                    {
                        "source_host": "Pegasus (10.0.0.3)",
                        "archive_host": "Cluster1 (10.0.0.5)",
                        "archive_root": REMOTE_ROOT,
                        "total_files": len(manifest_entries),
                        "total_bytes": sum(e["size_bytes"] for e in manifest_entries),
                        "files": manifest_entries,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            fp.unlink()

        if src.is_dir():
            shutil.rmtree(src, ignore_errors=True)
            if src.parent == Path(r"D:\w1z4rdv1510n-data") and src.parent.exists() and not any(src.parent.iterdir()):
                src.parent.rmdir()
        free_now = shutil.disk_usage("D:\\").free / (1024**3)
        log(f"Completed {slug} -> Pegasus D: free = {free_now:.2f} GiB")

    subprocess.run(
        ["scp", "-q", str(MANIFEST_LOCAL), "cluster1:C:/W1z4rDV1510n-Cluster1/cold-archive/manifest-sha256.json"],
        check=False,
        timeout=60,
    )
    POINTER_LOCAL.write_text(
        "Historical/backup W1z4rDV1510n checkpoints were offloaded from Pegasus D: on 2026-12-06\n"
        "with byte-for-byte SHA-256 verification to Cluster1 (10.0.0.5):\n"
        "  SSH path : cluster1:C:/W1z4rDV1510n-Cluster1/cold-archive/\n"
        "  Manifest : D:\\Projects\\W1z4rDV1510n\\COLD_ARCHIVE_MANIFEST.json (and remote manifest-sha256.json)\n",
        encoding="utf-8",
    )
    free_end = shutil.disk_usage("D:\\").free / (1024**3)
    log(f"ALL COLD ARCHIVES VERIFIED & OFFLOADED -> Pegasus D: free = {free_end:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
