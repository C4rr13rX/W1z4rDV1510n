"""W1z4rDV1510n HTTP API client, local node fleet manager, and high-stakes blueprints.

Pure Python standard library (zero external dependencies) so it works reliably
inside both the DearPyGUI cockpit and headless automated test suites.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent

POOL_NAMES: dict[int, str] = {
    0: "0: Binding",
    1: "1: Text (Input)",
    2: "2: Image",
    3: "3: Audio",
    4: "4: Action (Outcome)",
    5: "5: Turn",
}


def b64u_encode(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def b64u_decode(token: str | None) -> str:
    if not token or not isinstance(token, str):
        return ""
    pad = "=" * ((4 - len(token) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(token + pad).decode("utf-8", errors="replace")
    except Exception:
        return token


def find_node_binary(repo_root: Path = REPO_ROOT) -> Path | None:
    candidates = [
        repo_root / "target" / "release" / "w1z4rdv1510n-node.exe",
        repo_root / "target" / "release" / "w1z4rdv1510n-node",
        repo_root / "target" / "debug" / "w1z4rdv1510n-node.exe",
        repo_root / "target" / "debug" / "w1z4rdv1510n-node",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def discover_brain_profiles(repo_root: Path = REPO_ROOT) -> list[dict[str, str]]:
    """Discover shipped brain identity + deployment TOML pairs under brains/."""
    brains_dir = repo_root / "brains"
    profiles: list[dict[str, str]] = [
        {"name": "default (built-in 6-pool)", "identity": "", "deployment": ""}
    ]
    if not brains_dir.is_dir():
        return profiles
    identities = {p.name.replace(".identity.toml", ""): p for p in sorted(brains_dir.glob("*.identity.toml"))}
    deployments = {p.name.replace(".deployment.toml", ""): p for p in sorted(brains_dir.glob("*.deployment.toml"))}
    for stem in sorted(set(identities) | set(deployments)):
        profiles.append({
            "name": stem,
            "identity": str(identities[stem].relative_to(repo_root)) if stem in identities else "",
            "deployment": str(deployments[stem].relative_to(repo_root)) if stem in deployments else "",
        })
    return profiles


def pick_free_port(preferred: int = 8090) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 40)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


@dataclass
class ApiResult:
    ok: bool
    status: int
    data: Any
    latency_ms: float
    error: str = ""


class WizardClient:
    """Typed HTTP client covering W1z4rDV1510n node, brain, logic, and cluster APIs."""

    def __init__(self, base_url: str = "http://127.0.0.1:8090", timeout: float = 8.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None,
                 timeout: float | None = None) -> ApiResult:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    parsed = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    parsed = {"raw": raw}
                return ApiResult(True, resp.status, parsed, round(dt_ms, 2))
        except urllib.error.HTTPError as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw = e.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw}
            err_msg = parsed.get("error", raw) if isinstance(parsed, dict) else raw
            return ApiResult(False, e.code, parsed, round(dt_ms, 2), str(err_msg))
        except Exception as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ApiResult(False, 0, {}, round(dt_ms, 2), str(e))

    # --- Health & Telemetry ---
    def health(self) -> ApiResult:
        return self._request("GET", "/health", timeout=2.5)

    def brain_stats(self) -> ApiResult:
        return self._request("GET", "/brain/stats", timeout=4.0)

    def memory_residency(self) -> ApiResult:
        return self._request("GET", "/brain/memory_residency", timeout=4.0)

    def tier_orchestrator(self) -> ApiResult:
        return self._request("GET", "/brain/tier_orchestrator", timeout=4.0)

    def sleep_pressure(self) -> ApiResult:
        return self._request("GET", "/brain/sleep_pressure", timeout=4.0)

    def qa_db_stats(self) -> ApiResult:
        return self._request("GET", "/brain/qa_db_stats", timeout=4.0)

    def thinking_status(self) -> ApiResult:
        return self._request("GET", "/brain/thinking/status", timeout=4.0)

    def metrics(self) -> ApiResult:
        return self._request("GET", "/metrics", timeout=4.0)

    # --- Brain Inference & Chat ---
    def predict(self, text: str, query_pool: int = 1, target_pool: int = 4,
                already_b64: bool = False) -> ApiResult:
        frame = text if already_b64 else b64u_encode(text)
        res = self._request("POST", "/brain/predict", {
            "query_pool": query_pool,
            "target_pool": target_pool,
            "frame": frame,
        })
        if res.ok and isinstance(res.data, dict):
            ans = res.data.get("answer")
            if isinstance(ans, str):
                res.data["decoded_answer"] = b64u_decode(ans)
            else:
                res.data["decoded_answer"] = None
        return res

    def chat(self, text: str) -> ApiResult:
        return self._request("POST", "/brain/chat", {"text": text}, timeout=12.0)

    # --- Brain Outcome Consolidation & Maintenance ---
    def consolidate(self, input_text: str, outcome_text: str,
                    input_pool: int = 1, outcome_pool: int = 4,
                    already_b64: bool = False) -> ApiResult:
        return self._request("POST", "/brain/consolidate", {
            "input_pool": input_pool,
            "input_frame": input_text if already_b64 else b64u_encode(input_text),
            "outcome_pool": outcome_pool,
            "outcome_frame": outcome_text if already_b64 else b64u_encode(outcome_text),
        })

    def checkpoint(self) -> ApiResult:
        return self._request("POST", "/brain/checkpoint", {}, timeout=15.0)

    def sleep(self) -> ApiResult:
        return self._request("POST", "/brain/sleep", {}, timeout=15.0)

    def self_test(self, sample_count: int = 16) -> ApiResult:
        return self._request("POST", "/brain/self_test", {"sample_count": sample_count}, timeout=15.0)

    def retune(self) -> ApiResult:
        return self._request("POST", "/brain/retune", {}, timeout=15.0)

    def thinking_start(self, query_pool: int = 1, target_pool: int = 4, seed: str = "") -> ApiResult:
        payload: dict[str, Any] = {"query_pool": query_pool, "target_pool": target_pool}
        if seed:
            payload["seed"] = b64u_encode(seed)
        return self._request("POST", "/brain/thinking/start", payload)

    def thinking_stop(self) -> ApiResult:
        return self._request("POST", "/brain/thinking/stop", {})

    # --- Typed Logical Composition ---
    def logic_add_relation(self, predicate: str, arguments: list[dict[str, str]],
                           confidence: float = 0.98, provenance: list[str] | None = None) -> ApiResult:
        return self._request("POST", "/brain/logic/consolidate", {
            "outcome_confirmed": True,
            "relation": {
                "predicate": predicate,
                "arguments": arguments,
                "confidence": float(confidence),
                "provenance": provenance or ["cockpit_operator"],
            },
        })

    def logic_add_rule(self, name: str, premises: list[dict[str, Any]],
                       conclusion: dict[str, Any]) -> ApiResult:
        return self._request("POST", "/brain/logic/consolidate", {
            "outcome_confirmed": True,
            "rule": {
                "name": name,
                "premises": premises,
                "conclusion": conclusion,
            },
        })

    def logic_compose(self, max_rounds: int = 8, predicate: str | None = None) -> ApiResult:
        payload: dict[str, Any] = {"max_rounds": max_rounds}
        if predicate:
            payload["predicate"] = predicate
        return self._request("POST", "/brain/logic/compose", payload)

    # --- Cluster & P2P ---
    def cluster_status(self) -> ApiResult:
        return self._request("GET", "/cluster/status", timeout=4.0)

    def cluster_init(self, bind: str = "0.0.0.0:51611", otp_ttl_secs: int = 600) -> ApiResult:
        return self._request("POST", "/cluster/init", {"bind": bind, "otp_ttl_secs": otp_ttl_secs}, timeout=10.0)

    def cluster_otp(self) -> ApiResult:
        return self._request("POST", "/cluster/otp", {}, timeout=6.0)

    def cluster_join(self, coordinator: str, otp: str, bind: str = "0.0.0.0:51612") -> ApiResult:
        return self._request("POST", "/cluster/join", {
            "coordinator": coordinator,
            "otp": otp,
            "bind": bind,
        }, timeout=10.0)

    def cluster_leave(self) -> ApiResult:
        return self._request("POST", "/cluster/leave", {}, timeout=6.0)

    def cluster_resign(self) -> ApiResult:
        return self._request("POST", "/cluster/resign", {}, timeout=6.0)

    def cluster_sync_status(self) -> ApiResult:
        return self._request("GET", "/cluster/sync/status", timeout=4.0)

    def neuro_sync(self) -> ApiResult:
        return self._request("POST", "/neuro/sync", {}, timeout=10.0)

    def node_shutdown(self) -> ApiResult:
        return self._request("POST", "/node/shutdown", {}, timeout=4.0)


@dataclass
class ManagedNode:
    name: str
    url: str
    port: int
    data_dir: Path
    profile: str
    process: subprocess.Popen[str] | None = None
    log_path: Path | None = None
    cluster_bind: str = ""
    started_at: float = field(default_factory=time.time)

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def tail_logs(self, max_lines: int = 60) -> str:
        if not self.log_path or not self.log_path.is_file():
            return "(No local process log available — remote or not yet started.)"
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:])
        except Exception as e:
            return f"(Failed reading log: {e})"


class NodeProcessManager:
    """Spawns, monitors, clusters, and cleanly shuts down local W1z4rDV1510n nodes."""

    def __init__(self, repo_root: Path = REPO_ROOT):
        self.repo_root = repo_root
        self.binary = find_node_binary(repo_root)
        self.nodes: dict[str, ManagedNode] = {}
        self._lock = threading.Lock()

    def register_remote(self, name: str, url: str) -> ManagedNode:
        clean_url = url.strip().rstrip("/")
        if not clean_url.startswith("http"):
            clean_url = "http://" + clean_url
        node = ManagedNode(name=name, url=clean_url, port=0, data_dir=Path("."), profile="remote")
        with self._lock:
            self.nodes[name] = node
        return node

    def spawn_node(
        self,
        name: str,
        port: int,
        profile_name: str = "default (built-in 6-pool)",
        data_dir: str | Path | None = None,
        politeness_floor_mb: int = 0,
        clean_start: bool = False,
        wait_ready_secs: float = 15.0,
    ) -> tuple[bool, str, ManagedNode | None]:
        if self.binary is None or not self.binary.is_file():
            return False, "w1z4rdv1510n-node.exe not found under target/release or target/debug.", None

        node_cfg = self.repo_root / "node_config.json"
        if not node_cfg.is_file():
            return False, f"node_config.json not found at {node_cfg}", None

        target_dir = Path(data_dir) if data_dir else (self.repo_root / "runtime" / "cockpit_nodes" / name)
        if clean_start and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["W1Z4RDV1510N_DATA_DIR"] = str(target_dir)
        env["W1Z4RD_TIER_MIN_SYS_AVAIL_MB"] = str(max(0, int(politeness_floor_mb)))

        profiles = {p["name"]: p for p in discover_brain_profiles(self.repo_root)}
        prof = profiles.get(profile_name)
        if prof:
            if prof["identity"]:
                env["W1Z4RD_BRAIN_IDENTITY"] = prof["identity"]
            if prof["deployment"]:
                env["W1Z4RD_BRAIN_DEPLOYMENT"] = prof["deployment"]

        log_path = target_dir / "node.log"
        log_fh = open(log_path, "w", encoding="utf-8")
        addr = f"127.0.0.1:{port}"
        try:
            proc = subprocess.Popen(
                [str(self.binary), "--config", str(node_cfg), "api", "--addr", addr],
                cwd=str(self.repo_root),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as e:
            log_fh.close()
            return False, f"Failed to spawn node: {e}", None

        node = ManagedNode(
            name=name,
            url=f"http://{addr}",
            port=port,
            data_dir=target_dir,
            profile=profile_name,
            process=proc,
            log_path=log_path,
        )
        with self._lock:
            self.nodes[name] = node

        client = WizardClient(node.url, timeout=1.5)
        deadline = time.time() + wait_ready_secs
        while time.time() < deadline:
            if proc.poll() is not None:
                return False, f"Node exited early (code {proc.returncode}). Check log: {log_path}", node
            if client.health().ok:
                return True, f"Node '{name}' online at {node.url} (PID {proc.pid})", node
            time.sleep(0.25)

        return False, f"Timed out waiting for {node.url}/health after {wait_ready_secs}s", node

    def stop_node(self, name: str) -> tuple[bool, str]:
        with self._lock:
            node = self.nodes.get(name)
        if not node:
            return False, f"Unknown node '{name}'"
        if node.process is None:
            with self._lock:
                self.nodes.pop(name, None)
            return True, f"Disconnected remote node '{name}'"
        try:
            WizardClient(node.url, timeout=1.5).node_shutdown()
        except Exception:
            pass
        try:
            node.process.terminate()
            node.process.wait(timeout=4)
        except Exception:
            try:
                node.process.kill()
            except Exception:
                pass
        with self._lock:
            self.nodes.pop(name, None)
        return True, f"Stopped local node '{name}'"

    def stop_all(self) -> None:
        for name in list(self.nodes.keys()):
            node = self.nodes.get(name)
            if node and node.process is not None:
                self.stop_node(name)

    def launch_local_cluster(
        self,
        coord_port: int = 18090,
        worker_port: int = 18091,
        coord_cluster_port: int = 51621,
        worker_cluster_port: int = 51622,
        profile_name: str = "default (built-in 6-pool)",
    ) -> tuple[bool, str, dict[str, Any]]:
        """One-click 2-node local cluster: Coordinator + Worker joined via OTP."""
        ok1, msg1, n1 = self.spawn_node(
            "cluster-coord", coord_port, profile_name=profile_name,
            politeness_floor_mb=0, clean_start=True,
        )
        if not ok1 or not n1:
            return False, f"Coordinator failed: {msg1}", {}

        ok2, msg2, n2 = self.spawn_node(
            "cluster-worker", worker_port, profile_name=profile_name,
            politeness_floor_mb=0, clean_start=True,
        )
        if not ok2 or not n2:
            return False, f"Worker failed: {msg2}", {}

        c1 = WizardClient(n1.url)
        c2 = WizardClient(n2.url)

        init_res = c1.cluster_init(bind=f"127.0.0.1:{coord_cluster_port}", otp_ttl_secs=600)
        if not init_res.ok:
            return False, f"cluster/init failed: {init_res.error}", {"init": init_res.data}

        otp = init_res.data.get("otp") if isinstance(init_res.data, dict) else None
        if not otp:
            otp_res = c1.cluster_otp()
            if not otp_res.ok:
                return False, f"cluster/otp failed: {otp_res.error}", {}
            otp = otp_res.data.get("otp")

        join_res = c2.cluster_join(
            coordinator=f"127.0.0.1:{coord_cluster_port}",
            otp=str(otp),
            bind=f"127.0.0.1:{worker_cluster_port}",
        )
        if not join_res.ok:
            return False, f"cluster/join failed: {join_res.error}", {"join": join_res.data}

        n1.cluster_bind = f"127.0.0.1:{coord_cluster_port}"
        n2.cluster_bind = f"127.0.0.1:{worker_cluster_port}"
        time.sleep(0.35)
        st1 = c1.cluster_status().data
        st2 = c2.cluster_status().data
        return True, f"2-Node Cluster LIVE! Coordinator={n1.url}, Worker={n2.url}", {
            "coordinator": n1.url,
            "worker": n2.url,
            "otp": otp,
            "coord_status": st1,
            "worker_status": st2,
        }


# ---------------------------------------------------------------------------
# High-Stakes Market Blueprints (One-Click Demonstrations & Verifications)
# ---------------------------------------------------------------------------

HIGH_STAKES_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "Clinical Healthcare ($4T+ TAM)": {
        "summary": "On-premise HIPAA-safe clinical decision support: 2-hop drug contraindication logic with weakest-path confidence, full EHR/FDA provenance, and 100% OOV abstention on unseen compounds.",
        "pairs": [
            ("MED:PEDIATRIC_AMOXICILLIN_20KG_MGKG45", "DOSE:900MG_DAILY_DIV_Q12H"),
            ("MED:RENAL_CLEARANCE_EGFR28_VANCOMYCIN", "DOSE:HOLD_ADJUST_TROUGH_CHECK"),
            ("MED:SEPSIS_LACTATE_4.2_MAP_58", "PROTOCOL:FLUID_30MLKG_NOREPINEPHRINE"),
        ],
        "oov_probe": "MED:UNSEEN_COMPOUND_METAMORFOCILLIN",
        "relations": [
            {
                "predicate": "prescribed",
                "arguments": [{"kind": "Patient", "value": "patient_alpha"}, {"kind": "Drug", "value": "warfarin"}],
                "confidence": 0.99,
                "provenance": ["ehr_order_8821"],
            },
            {
                "predicate": "contraindicated_with",
                "arguments": [{"kind": "Drug", "value": "warfarin"}, {"kind": "Drug", "value": "fluconazole"}],
                "confidence": 0.94,
                "provenance": ["fda_blackbox_cyp2c9"],
            },
        ],
        "rule": {
            "name": "clinical_bleed_risk_chain",
            "premises": [
                {"predicate": "prescribed", "arguments": [{"Variable": {"name": "P", "kind": "Patient"}}, {"Variable": {"name": "D1", "kind": "Drug"}}]},
                {"predicate": "contraindicated_with", "arguments": [{"Variable": {"name": "D1", "kind": "Drug"}}, {"Variable": {"name": "D2", "kind": "Drug"}}]},
            ],
            "conclusion": {
                "predicate": "clinical_avoid",
                "arguments": [{"Variable": {"name": "P", "kind": "Patient"}}, {"Variable": {"name": "D2", "kind": "Drug"}}],
            },
        },
        "compose_predicate": "clinical_avoid",
    },
    "Institutional Finance & HFT ($1.5T+ TAM)": {
        "summary": "Sub-4ms CPU regime inference with regulator-auditable zero-mutation prediction invariance and multi-hop risk-limit compliance chaining.",
        "pairs": [
            ("FIN:ORDERFLOW_IMBALANCE_BULL_SPIKE_L2", "ACTION:LONG_TIGHT_STOP_BPS12"),
            ("FIN:LIQUIDITY_VACUUM_ASK_COLLAPSE", "ACTION:HALT_ENTRY_WIDEN_SPREAD"),
            ("FIN:VOL_REGIME_SHIFT_VIX_SURGE", "ACTION:DELTANEUTRAL_REDUCE_LEV50"),
        ],
        "oov_probe": "FIN:QUANTUM_TACHYON_TICKER_XYZ999",
        "relations": [
            {
                "predicate": "desk_holds_exposure",
                "arguments": [{"kind": "Desk", "value": "desk_prop_01"}, {"kind": "Asset", "value": "ETH_PERP"}],
                "confidence": 0.99,
                "provenance": ["prime_broker_ledger_99"],
            },
            {
                "predicate": "breaches_var_limit",
                "arguments": [{"kind": "Asset", "value": "ETH_PERP"}, {"kind": "Regime", "value": "VIX_SURGE_40"}],
                "confidence": 0.92,
                "provenance": ["risk_engine_var99"],
            },
        ],
        "rule": {
            "name": "mandatory_deleverage_rule",
            "premises": [
                {"predicate": "desk_holds_exposure", "arguments": [{"Variable": {"name": "D", "kind": "Desk"}}, {"Variable": {"name": "A", "kind": "Asset"}}]},
                {"predicate": "breaches_var_limit", "arguments": [{"Variable": {"name": "A", "kind": "Asset"}}, {"Variable": {"name": "R", "kind": "Regime"}}]},
            ],
            "conclusion": {
                "predicate": "require_hedging",
                "arguments": [{"Variable": {"name": "D", "kind": "Desk"}}, {"Variable": {"name": "R", "kind": "Regime"}}],
            },
        },
        "compose_predicate": "require_hedging",
    },
    "Enterprise Cyber & Fraud ($25B+ TAM)": {
        "summary": "Real-time host and payment anomaly consolidation with zero model-inversion surface and provable MITRE ATT&CK containment chains.",
        "pairs": [
            ("SEC:LSASS_READ_UNSIGNED_MEM_RWX", "VERDICT:CRITICAL_ISOLATE_HOST_T1003"),
            ("SEC:WIRE_TRANSFER_NEW_IBAN_GEO_HOP", "VERDICT:BLOCK_STEPUP_FIDO2_REVIEW"),
            ("SEC:SHADOW_COPY_DELETE_BURST_400FILES", "VERDICT:RANSOMWARE_KILL_PID_SNAPSHOT"),
        ],
        "oov_probe": "SEC:ALIEN_PROTOCOL_PACKET_777",
        "relations": [
            {
                "predicate": "process_opened_handle",
                "arguments": [{"kind": "Host", "value": "wkstn_fin_04"}, {"kind": "Target", "value": "lsass_exe"}],
                "confidence": 0.97,
                "provenance": ["paranoid_av_memscan_164ms"],
            },
            {
                "predicate": "maps_to_mitre_critical",
                "arguments": [{"kind": "Target", "value": "lsass_exe"}, {"kind": "Technique", "value": "T1003_CRED_DUMP"}],
                "confidence": 0.95,
                "provenance": ["mitre_attack_v16"],
            },
        ],
        "rule": {
            "name": "soc_isolate_host_chain",
            "premises": [
                {"predicate": "process_opened_handle", "arguments": [{"Variable": {"name": "H", "kind": "Host"}}, {"Variable": {"name": "T", "kind": "Target"}}]},
                {"predicate": "maps_to_mitre_critical", "arguments": [{"Variable": {"name": "T", "kind": "Target"}}, {"Variable": {"name": "M", "kind": "Technique"}}]},
            ],
            "conclusion": {
                "predicate": "quarantine_host",
                "arguments": [{"Variable": {"name": "H", "kind": "Host"}}, {"Variable": {"name": "M", "kind": "Technique"}}],
            },
        },
        "compose_predicate": "quarantine_host",
    },
    "Autonomous Robotics & Aerospace ($500B+ TAM)": {
        "summary": "27 MB RAM edge telemetry learning with zero GPU thermal budget and deterministic safety-fallback derivation.",
        "pairs": [
            ("ROB:ACTUATOR_TORQUE_RIPPLE_TEMP_94C", "MAINT:DERATE_40PCT_SCHEDULE_BEARING"),
            ("ROB:LIDAR_OCCLUSION_RAIN_FOG_DENSE", "NAV:FALLBACK_RADAR_MAX_SPEED_4MPS"),
            ("LOG:ORBIT_DEBRIS_CONJUNCTION_PC_1E3", "MANEUVER:PROGRADE_BURN_DV_0.42MPS"),
        ],
        "oov_probe": "ROB:WARP_DRIVE_FLUX_CAPACITOR",
        "relations": [
            {
                "predicate": "sensor_degraded",
                "arguments": [{"kind": "Vehicle", "value": "ugv_alpha_7"}, {"kind": "Sensor", "value": "lidar_front"}],
                "confidence": 0.96,
                "provenance": ["canbus_diag_402"],
            },
            {
                "predicate": "requires_fallback_mode",
                "arguments": [{"kind": "Sensor", "value": "lidar_front"}, {"kind": "Mode", "value": "RADAR_CAP_4MPS"}],
                "confidence": 0.98,
                "provenance": ["iso_26262_safety_table"],
            },
        ],
        "rule": {
            "name": "autonomous_safety_derate",
            "premises": [
                {"predicate": "sensor_degraded", "arguments": [{"Variable": {"name": "V", "kind": "Vehicle"}}, {"Variable": {"name": "S", "kind": "Sensor"}}]},
                {"predicate": "requires_fallback_mode", "arguments": [{"Variable": {"name": "S", "kind": "Sensor"}}, {"Variable": {"name": "M", "kind": "Mode"}}]},
            ],
            "conclusion": {
                "predicate": "engage_safety_mode",
                "arguments": [{"Variable": {"name": "V", "kind": "Vehicle"}}, {"Variable": {"name": "M", "kind": "Mode"}}],
            },
        },
        "compose_predicate": "engage_safety_mode",
    },
}


def run_blueprint_verification(client: WizardClient, blueprint_name: str, epochs: int = 2) -> dict[str, Any]:
    """Execute a complete high-stakes market blueprint end-to-end against a live node."""
    bp = HIGH_STAKES_BLUEPRINTS[blueprint_name]
    consolidate_ms: list[float] = []
    consolidated = 0
    for _ in range(epochs):
        for inp, outp in bp["pairs"]:
            r = client.consolidate(inp, outp, input_pool=1, outcome_pool=4)
            consolidate_ms.append(r.latency_ms)
            if r.ok and isinstance(r.data, dict) and r.data.get("consolidated") is True:
                consolidated += 1

    stats_before = client.brain_stats().data
    predict_ms: list[float] = []
    for inp, _ in bp["pairs"]:
        r = client.predict(inp, query_pool=1, target_pool=4)
        predict_ms.append(r.latency_ms)

    oov_res = client.predict(bp["oov_probe"], query_pool=1, target_pool=4)
    oov_honest = oov_res.ok and (
        oov_res.data.get("answer") is None or oov_res.data.get("outside_grounding") is True
    )
    stats_after = client.brain_stats().data
    zero_mutation = (stats_before == stats_after)

    for rel in bp["relations"]:
        client.logic_add_relation(
            rel["predicate"], rel["arguments"], rel["confidence"], rel["provenance"]
        )
    rule = bp["rule"]
    client.logic_add_rule(rule["name"], rule["premises"], rule["conclusion"])
    comp = client.logic_compose(max_rounds=6, predicate=bp["compose_predicate"])
    derived_facts = comp.data.get("facts", []) if comp.ok and isinstance(comp.data, dict) else []

    return {
        "blueprint": blueprint_name,
        "consolidated_ok": consolidated,
        "consolidated_total": len(bp["pairs"]) * epochs,
        "consolidate_p50_ms": round(statistics.median(consolidate_ms), 2) if consolidate_ms else 0.0,
        "predict_p50_ms": round(statistics.median(predict_ms), 2) if predict_ms else 0.0,
        "zero_mutation_verified": zero_mutation,
        "oov_honest": oov_honest,
        "oov_probe": bp["oov_probe"],
        "logic_compose_ms": comp.latency_ms,
        "derived_facts": derived_facts,
        "neurons": stats_after.get("total_neurons", 0) if isinstance(stats_after, dict) else 0,
        "concepts": stats_after.get("total_concepts", 0) if isinstance(stats_after, dict) else 0,
        "bindings": stats_after.get("total_binding", 0) if isinstance(stats_after, dict) else 0,
    }
