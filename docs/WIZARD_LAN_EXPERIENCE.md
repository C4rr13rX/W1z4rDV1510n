# Wizard LAN cluster and experience exchange

The Wizard chat uses its selected profile for inference. Configure a standalone
`w1z4rd_brain_server` as the chat head to expose the cluster control panel for
that profile. Keep trading and programming brain directories separate from the
chat head and its workers.

## Trusted LAN

- Give every worker a distinct reachable origin and a dedicated
  `W1Z4RD_NODE_BRAIN_DIR`. Set `W1Z4RD_BRAIN_ADVERTISE_URL` to that origin.
  Set `W1Z4RD_CLUSTER_SEED` on workers to the head's origin.
- Use restricted transports such as pinned SSH forwards. Keep the standalone
  server private. Legacy routes expose cluster operations without the experience
  exchange token.
- Set `WIZARD_CLUSTER_ENDPOINT` in Django to the selected Wizard profile origin.
  Set `WIZARD_EXPERIENCE_PEERS` in Django to a JSON object of peer names and
  origins. Set `W1Z4RD_EXPERIENCE_PEERS` on the head to a comma-separated
  allowlist of those origins.
- Provision a shared secret of at least 32 characters separately as
  `WIZARD_EXPERIENCE_TOKEN` in Django and `W1Z4RD_EXPERIENCE_TOKEN` on the
  participating hosts. `W1Z4RD_EXPERIENCE_EXPORT=1` permits outbound transfer
  to holders of that secret. Enable it only for trusted participants.

## Review and storage

Both policy toggles default to off. Auto-approve requires a compatible append;
auto-deny handles duplicates. Divergence, missing references, and failed
verification go to human review. Approval repeats the check and requires the
same inventory and fingerprints. An uncertain commit requires inspection before
another attempt.

The transfer uses bounded, same-prefix pages of up to 128 neurons and 512 KiB.
It reviews prefixes of up to 16,384 slots. It does not reconcile unrelated slot
IDs or update mutable state already present in the prefix. Each worker owns its
own native `.wbrain` and WAL. A successful import commits through the existing
`.wbrain` manifest and WAL barrier; the container format is unchanged.

The existing cluster transport and native `.wbrain` paging serve different
roles. A worker can train on storage it owns. A local `.wbrain` store still
takes precedence over the network tier for cold paging. Moving a live checkpoint
or replacing its cold store requires a separate recovery and failure-mode test,
including loss of a worker and a verified restart. This protocol is intended for
a known LAN trust group; partner-specific authorization and an isolated exchange
surface are prerequisites for sharing outside that group.


## Two-PC staging verification

On 2026-11-20, Pegasus and DESKTOP-6E34B18 joined over loopback SSH
forwards. DESKTOP trained a fresh pool. Pegasus confirmed and imported 25
neurons (1,808 bytes), then reloaded them from its own `.wbrain` after a
restart. The Django queue approved another 32 neurons (2,312 bytes) against the
same live staging pair. It auto-denied a duplicate and queued an unavailable
pool for human review. With an empty local pool, Pegasus returned all 32
neurons from DESKTOP through the existing cluster aggregation route.


## Cold storage and recovery checks

The shard read now returns the full native neuron body when the slot is paged
out, without promoting the slot into the resident pool. On DESKTOP, a fixture
loaded from a dynamically provisioned NTFS VHDX with 89 paged neurons. An
intentional worker outage caused the LAN request to fail. After the virtual disk
was detached, remounted, and the worker restarted, the 72-byte cold read matched
its pre-outage SHA-256. The fixture also started under a Windows job limit of
256 MiB of committed memory and used 19.9 MiB of private memory when sampled.

A separate fixture let Pegasus open a native checkpoint over an encrypted SMB
share on DESKTOP. Its cold read matched the VHDX fixture and the native
checkpoint confirmed an SMB path. The VHDX was exercised on DESKTOP directly
and through its worker API. SMB access through the alternate mount was denied.


A read-only check of the production checkpoint verified generation 2262 at
tick 90,962 and 676,004 logical slots across four on-disk slot tables. The
pool sizes were 27,177, 584,327, 82, and 64,418. The current experience review
limit excludes three of these pools. A storage or worker migration can be
validated separately, and enabling sharing at this scale requires incremental
lineage verification that preserves the approval checks.


## Full production checkpoint trial

The 87,860,526,069-byte production checkpoint was copied to a dedicated NTFS
VHDX on DESKTOP. Read-back SHA-256 matched Pegasus for the container, identity,
and WAL. The trial used the standalone worker through a private SSH forward;
it did not start the trading supervisor or select a new live chat head.

The worker restored tick 90,962, all four pools, and 676,004 paged neurons.
Under a 1,390 MiB process commit cap, observed peak commit for startup and the
two LAN reads was 36.4 MiB. The two records were 1,027 and 2,876,615 bytes.
Both matched their original source hashes, and the paged count stayed the same.
With the worker stopped and disk detached, the LAN read failed. Remounting
the VHDX and restarting under a 1,385 MiB cap restored the same tick and both
source-matching records.

The verified VHDX is retained at
`C:\Users\adame\Wozard-LAN-Staging\production-wbrain-check.vhdx` on
DESKTOP. It is a staging copy. The peak memory result applies to that startup
and cold-read workload. It does not measure training, live chat, or savings
on Pegasus. The full Django system check passed. No live experiment endpoint
was published.


## Restored staging access

The capped DESKTOP staging worker is managed by the on-demand
`Codex-LAN-Wizard-Staging-Worker` task. The worker uses the verified VHDX;
its commit cap is at most 256 MiB for staging cold reads. On Pegasus the
verified private route is `http://127.0.0.1:39096` over the saved pinned
SSH profile. The local AgentAccess handoff records the tunnel startup
command, the worker task, and the mount path.

On November 20, 2026, the restored route returned tick 90,962 and 676,004
paged slots. Two representative LAN reads matched the source SHA-256
again. Live routing remains separate from this staging endpoint.


## Direct Ethernet cluster and latency

The native standalone staging APIs are http://10.0.0.2:39105 on Pegasus
and http://10.0.0.5:39106 on DESKTOP. Their Windows inbound rules are
scoped to the peer address, the port, and the staged executable. The
fixtures have separate storage directories. SSH handles administration.

Each node trained 32 neurons in a pool that was empty on the other
node. Both native aggregate APIs retrieved the 32 remote-only neurons.
Checkpointed shard hashes matched after deploying the updated build.
DESKTOP started before the seed, joined after it came up, and rejoined
4.2 seconds after the seed was restarted. The worker stayed up during
the seed restart. The native server reuses its peer HTTP connection
pool and shares each peer's shard transport across pools.

| Direct workload | Payload | Requests | Median | p95 |
| --- | ---: | ---: | ---: | ---: |
| DESKTOP health | 3 bytes | 80 | 2.80 ms | 4.98 ms |
| DESKTOP disk-backed shard | 72 bytes | 100 | 2.25 ms | 5.28 ms |
| Pegasus aggregate from DESKTOP | 2,312 bytes | 50 | 3.19 ms | 7.26 ms |

These are warmed request timings on the staging pair on November 20,
2026. Production-scale cross-node training, live Wizard inference, and
large-pool exchange remain outside these measurements.

