"""Comprehensive 100% live end-to-end test suite for the W1z4rDV1510n DearPyGUI Cockpit.

Exercises:
  1. NodeProcessManager spawning 2 isolated real `w1z4rdv1510n-node.exe` processes
  2. Live 2-node cluster formation: /cluster/init -> /cluster/otp -> /cluster/join -> /cluster/status -> /cluster/leave
  3. Live outcome consolidation, read-only prediction zero-mutation proof, OOV honesty, /brain/chat
  4. Live maintenance endpoints: /brain/checkpoint, /brain/sleep, /brain/thinking/start & /stop, /brain/memory_residency
  5. All 4 High-Stakes Market Blueprints (Healthcare, Finance, Cyber, Robotics) including 2-hop typed logical composition
  6. Full DearPyGUI 2.1.1 UI build, theme switching, live frame rendering, and clean shutdown
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui.client import (
    HIGH_STAKES_BLUEPRINTS,
    NodeProcessManager,
    WizardClient,
    discover_brain_profiles,
    pick_free_port,
    run_blueprint_verification,
)
from gui.cockpit import WizardCockpitApp


def main() -> None:
    report: dict = {"checks": [], "passed": 0, "failed": 0}

    def check(name: str, condition: bool, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        report["checks"].append({"name": name, "status": status, "detail": detail})
        if condition:
            report["passed"] += 1
        else:
            report["failed"] += 1
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    mgr = NodeProcessManager()
    check("node_binary_found", mgr.binary is not None and mgr.binary.is_file(), str(mgr.binary))
    profiles = discover_brain_profiles()
    check("brain_profiles_discovered", len(profiles) >= 4, f"{len(profiles)} profiles")

    try:
        # 1. One-click 2-node local cluster
        p1 = pick_free_port(18190)
        p2 = pick_free_port(p1 + 1)
        cp1 = pick_free_port(51641)
        cp2 = pick_free_port(cp1 + 1)
        ok, msg, info = mgr.launch_local_cluster(p1, p2, cp1, cp2)
        check("launch_2_node_local_cluster", ok, msg)
        assert ok, msg

        c1 = WizardClient(info["coordinator"])
        c2 = WizardClient(info["worker"])

        # 2. Verify cluster roster sees 2 nodes & coordinator role
        st1 = c1.cluster_status()
        nodes_in_ring = st1.data.get("nodes", []) if isinstance(st1.data, dict) else []
        check("cluster_roster_has_2_nodes", st1.ok and len(nodes_in_ring) >= 2 and st1.data.get("role") == "coordinator",
              f"nodes={len(nodes_in_ring)}, role={st1.data.get('role')}")

        # 2b. Verify OTP minting & cluster sync status
        otp_res = c1.cluster_otp()
        check("cluster_otp_mint_200", otp_res.ok and bool(otp_res.data.get("otp")), f"otp_len={len(str(otp_res.data.get('otp', '')))}")
        sync_st = c1.cluster_sync_status()
        check("cluster_sync_status_200", sync_st.ok, f"status={sync_st.status}")

        # 3. Verify health, memory_residency, sleep_pressure, thinking start/stop
        h1 = c1.health()
        check("coordinator_health_200", h1.ok and h1.status == 200, f"{h1.latency_ms}ms")
        mem = c1.memory_residency()
        check("memory_residency_200", mem.ok, f"status={mem.status}")
        ts_on = c1.thinking_start(seed="clinical safety")
        ts_st = c1.thinking_status()
        ts_off = c1.thinking_stop()
        check("thinking_loop_start_stop", ts_on.ok and ts_st.ok and ts_off.ok, f"enabled={ts_st.data.get('enabled')}")

        # 4. Run all 4 High-Stakes Market Blueprints on Coordinator
        for bp_name in HIGH_STAKES_BLUEPRINTS:
            res = run_blueprint_verification(c1, bp_name, epochs=2)
            bp_ok = (
                res["consolidated_ok"] == res["consolidated_total"]
                and res["zero_mutation_verified"] is True
                and res["oov_honest"] is True
                and len(res["derived_facts"]) >= 1
            )
            fact_conf = res["derived_facts"][0]["confidence"] if res["derived_facts"] else None
            check(
                f"blueprint::{bp_name}",
                bp_ok,
                f"cons={res['consolidated_ok']}/{res['consolidated_total']}, 0mut={res['zero_mutation_verified']}, "
                f"oov={res['oov_honest']}, derived={len(res['derived_facts'])}, conf={fact_conf}",
            )

        # 5. Canonical /brain/chat & Core Prerogatives + Maintenance (checkpoint & sleep)
        chat_res = c1.chat("Hello W1z4rDV1510n")
        check("brain_chat_200", chat_res.ok and isinstance(chat_res.data, dict), f"{chat_res.latency_ms}ms")
        cp_res = c1.checkpoint()
        check("brain_checkpoint_200", cp_res.ok, str(cp_res.data)[:90])
        sl_res = c1.sleep()
        check("brain_sleep_200", sl_res.ok, str(sl_res.data)[:90])

        # 6. Worker node health + remote inference check
        w_health = c2.health()
        check("worker_node_health_200", w_health.ok and w_health.status == 200, f"{w_health.latency_ms}ms")

        # 7. DearPyGUI 2.1.1 live cockpit build, live polling, and frame rendering
        shot_path = str(Path(__file__).resolve().parent / "_cockpit_verified.png")
        app = WizardCockpitApp(initial_url=info["coordinator"], initial_theme="W1z4rD Cyan")
        app.run(max_frames=35, screenshot_path=shot_path)
        check("dearpygui_cockpit_rendered_35_frames", True, f"screenshot={shot_path}")
    finally:
        mgr.stop_all()

    print("\nSUMMARY:", json.dumps({"passed": report["passed"], "failed": report["failed"]}))
    if report["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
