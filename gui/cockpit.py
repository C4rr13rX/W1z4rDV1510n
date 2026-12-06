"""W1z4rDV1510n Cockpit — Complete DearPyGUI 2.1.1 Control Center.

Launch with:
    python gui/cockpit.py [--url http://127.0.0.1:8090] [--theme "W1z4rD Cyan"]
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable

import dearpygui.dearpygui as dpg

# Allow running both as `python gui/cockpit.py` and `python -m gui.cockpit`
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui.client import (
    HIGH_STAKES_BLUEPRINTS,
    POOL_NAMES,
    REPO_ROOT,
    NodeProcessManager,
    WizardClient,
    discover_brain_profiles,
    pick_free_port,
    run_blueprint_verification,
)
from gui.theme import CockpitThemeManager, PALETTES


def _pool_id(label: str) -> int:
    try:
        return int(label.split(":", 1)[0].strip())
    except Exception:
        return 1


class WizardCockpitApp:
    """Full DearPyGUI 2.1.1 home & cockpit for W1z4rDV1510n."""

    def __init__(self, initial_url: str = "http://127.0.0.1:8090", initial_theme: str = "W1z4rD Cyan"):
        self.initial_url = initial_url
        self.initial_theme = initial_theme
        self.manager = NodeProcessManager(REPO_ROOT)
        self.manager.register_remote("default-local", initial_url)
        self.active_node_name = "default-local"
        self.client = WizardClient(initial_url)
        self.theme_mgr = CockpitThemeManager()
        self.profiles = discover_brain_profiles(REPO_ROOT)

        self._ui_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._stop_event = threading.Event()
        self._auto_poll = True
        self._poll_interval = 2.0
        self._last_poll = 0.0
        self._poll_busy = False

        # Live telemetry plot series
        self._sample_idx = 0
        self._x_samples: deque[float] = deque(maxlen=60)
        self._y_neurons: deque[float] = deque(maxlen=60)
        self._y_concepts: deque[float] = deque(maxlen=60)
        self._y_latency: deque[float] = deque(maxlen=60)

        self._activity_log: deque[str] = deque(maxlen=120)
        self._chat_history: list[str] = []
        self._last_otp: str = ""

    # ------------------------------------------------------------------
    # Thread-safe UI dispatch & logging
    # ------------------------------------------------------------------
    def _post(self, fn: Callable[[], None]) -> None:
        self._ui_queue.put(fn)

    def _run_bg(self, fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, daemon=True).start()

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        self._activity_log.append(line)
        text = "\n".join(self._activity_log)
        self._post(lambda t=text: dpg.set_value("activity_log_text", t) if dpg.does_item_exist("activity_log_text") else None)

    def drain_ui_queue(self) -> None:
        for _ in range(64):
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception as e:
                print(f"[cockpit ui error] {e}", file=sys.stderr)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def build_ui(self) -> None:
        dpg.create_context()
        self.theme_mgr.apply(self.initial_theme)

        with dpg.window(tag="cockpit_root", label="W1z4rDV1510n Cockpit"):
            self._build_header()
            dpg.add_separator()
            with dpg.tab_bar(tag="main_tabs"):
                with dpg.tab(label="  Home & Health  ", tag="tab_home"):
                    self._build_home_tab()
                with dpg.tab(label="  Node Fleet & Brains  ", tag="tab_fleet"):
                    self._build_fleet_tab()
                with dpg.tab(label="  Cluster & P2P  ", tag="tab_cluster"):
                    self._build_cluster_tab()
                with dpg.tab(label="  Inference & Chat  ", tag="tab_inference"):
                    self._build_inference_tab()
                with dpg.tab(label="  Training & Consolidation  ", tag="tab_training"):
                    self._build_training_tab()
                with dpg.tab(label="  Logic & High-Stakes Projects  ", tag="tab_logic"):
                    self._build_logic_tab()

        dpg.create_viewport(
            title="W1z4rDV1510n Cockpit — Distributed Neural Substrate & Cluster Control",
            width=1400,
            height=880,
            min_width=1020,
            min_height=680,
        )
        dpg.setup_dearpygui()
        dpg.set_primary_window("cockpit_root", True)
        self._refresh_fleet_table()
        self._log(f"Cockpit ready. Binary: {self.manager.binary or 'NOT FOUND'}. Active target: {self.client.base_url}")

    def _build_header(self) -> None:
        with dpg.group(horizontal=True):
            dpg.add_text("W1z4rDV1510n COCKPIT", color=(56, 232, 255))
            dpg.add_text("|", color=(90, 120, 145))
            dpg.add_text("Active Node:")
            dpg.add_combo(
                items=list(self.manager.nodes.keys()),
                default_value=self.active_node_name,
                width=150,
                tag="header_node_combo",
                callback=self._on_select_active_node,
            )
            dpg.add_text("OFFLINE", tag="header_health_badge", color=(255, 110, 110))
            dpg.add_text("|", color=(90, 120, 145))
            dpg.add_text("Cluster:", color=(150, 175, 195))
            dpg.add_text("STANDALONE", tag="header_cluster_badge", color=(255, 200, 90))
            dpg.add_text("|", color=(90, 120, 145))
            dpg.add_text("N:0 C:0 T:0", tag="header_stats_inline", color=(190, 225, 245))
            dpg.add_spacer(width=6)
            dpg.add_checkbox(label="Poll", default_value=True, tag="header_autopoll",
                             callback=lambda _s, v: setattr(self, "_auto_poll", bool(v)))
            btn_ref = dpg.add_button(label="Refresh", callback=lambda: self.trigger_poll(force=True))
            dpg.bind_item_theme(btn_ref, self.theme_mgr.btn_primary)
            dpg.add_combo(
                items=list(PALETTES.keys()),
                default_value=self.initial_theme,
                width=135,
                tag="header_theme_combo",
                callback=self._on_theme_change,
            )

    def _build_home_tab(self) -> None:
        # Row 1: 6 Live KPI Cards
        with dpg.table(header_row=False, borders_innerV=True, borders_outerH=True, borders_outerV=True, policy=dpg.mvTable_SizingStretchSame):
            for _ in range(6):
                dpg.add_table_column()
            with dpg.table_row():
                for tag, title, init in [
                    ("kpi_health", "NODE HEALTH", "OFFLINE"),
                    ("kpi_neurons", "TOTAL NEURONS", "0"),
                    ("kpi_concepts", "CONCEPTS", "0"),
                    ("kpi_bindings", "CROSS-POOL BINDINGS", "0"),
                    ("kpi_terminals", "RESIDENT TERMINALS", "0"),
                    ("kpi_tick", "TICK / THINKING", "0 / IDLE"),
                ]:
                    with dpg.table_cell():
                        dpg.add_text(title, color=(120, 190, 220))
                        dpg.add_text(init, tag=tag, color=(245, 250, 255))

        dpg.add_spacer(height=6)

        # Row 2: Live Plots (Neurogenesis & Latency)
        with dpg.group(horizontal=True):
            with dpg.child_window(width=670, height=255, border=True):
                dpg.add_text("LIVE NEUROGENESIS (NEURONS & CONCEPTS)", color=(110, 215, 245))
                with dpg.plot(height=210, width=-1, tag="plot_neuro"):
                    dpg.add_plot_legend()
                    dpg.add_plot_axis(dpg.mvXAxis, label="Sample", tag="plot_neuro_x")
                    with dpg.plot_axis(dpg.mvYAxis, label="Count", tag="plot_neuro_y"):
                        dpg.add_line_series([], [], label="Neurons", tag="series_neurons")
                        dpg.add_line_series([], [], label="Concepts", tag="series_concepts")
            with dpg.child_window(width=-1, height=255, border=True):
                dpg.add_text("API RESPONSE LATENCY (ms)", color=(110, 215, 245))
                with dpg.plot(height=210, width=-1, tag="plot_latency"):
                    dpg.add_plot_axis(dpg.mvXAxis, label="Sample", tag="plot_lat_x")
                    with dpg.plot_axis(dpg.mvYAxis, label="ms", tag="plot_lat_y"):
                        dpg.add_line_series([], [], label="Stats ms", tag="series_latency")

        dpg.add_spacer(height=6)

        # Row 3: Maintenance Deck + Live Telemetry & Log
        with dpg.group(horizontal=True):
            with dpg.child_window(width=440, height=-1, border=True):
                dpg.add_text("BRAIN LIFECYCLE & AUTONOMOUS THOUGHT", color=(110, 215, 245))
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    b_cp = dpg.add_button(label="Save Checkpoint", width=195, callback=self._on_checkpoint)
                    dpg.bind_item_theme(b_cp, self.theme_mgr.btn_primary)
                    b_sl = dpg.add_button(label="Run Sleep Replay", width=195, callback=self._on_sleep)
                    dpg.bind_item_theme(b_sl, self.theme_mgr.btn_success)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Run Self-Test (16)", width=195, callback=self._on_self_test)
                    dpg.add_button(label="Run Retune", width=195, callback=self._on_retune)
                dpg.add_spacer(height=6)
                dpg.add_text("Autonomous Thinking Loop (Default-Mode Network)", color=(170, 200, 220))
                dpg.add_input_text(label="Seed (optional)", tag="thinking_seed_input", width=260,
                                   hint="e.g. clinical safety check")
                with dpg.group(horizontal=True):
                    b_ts = dpg.add_button(label="Start Thinking", width=195, callback=self._on_thinking_start)
                    dpg.bind_item_theme(b_ts, self.theme_mgr.btn_success)
                    b_tx = dpg.add_button(label="Stop Thinking", width=195, callback=self._on_thinking_stop)
                    dpg.bind_item_theme(b_tx, self.theme_mgr.btn_warning)
                dpg.add_spacer(height=8)
                dpg.add_text("Memory Residency & Tier Orchestrator", color=(110, 215, 245))
                dpg.add_input_text(tag="home_telemetry_json", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Click Refresh or spawn a local node to view live telemetry.)")

            with dpg.child_window(width=-1, height=-1, border=True):
                dpg.add_text("COCKPIT LIVE ACTIVITY LOG", color=(110, 215, 245))
                dpg.add_separator()
                dpg.add_input_text(tag="activity_log_text", multiline=True, readonly=True, width=-1, height=-1)

    def _build_fleet_tab(self) -> None:
        with dpg.group(horizontal=True):
            # Left: Spawn Local Node & Connect Remote
            with dpg.child_window(width=470, height=-1, border=True):
                dpg.add_text("SPAWN ISOLATED LOCAL BRAIN NODE", color=(110, 215, 245))
                dpg.add_text(f"Binary: {self.manager.binary or 'MISSING'}", color=(150, 185, 205), wrap=440)
                dpg.add_separator()
                dpg.add_input_text(label="Node Name", tag="spawn_name", default_value="brain-node-1", width=240)
                with dpg.group(horizontal=True):
                    dpg.add_input_int(label="HTTP Port", tag="spawn_port", default_value=pick_free_port(18090), width=150)
                    dpg.add_button(label="Free Port", callback=lambda: dpg.set_value("spawn_port", pick_free_port(18090)))
                dpg.add_combo(
                    label="Brain Profile",
                    tag="spawn_profile",
                    items=[p["name"] for p in self.profiles],
                    default_value=self.profiles[0]["name"],
                    width=240,
                )
                dpg.add_input_int(label="RAM Floor MB (0=off)", tag="spawn_ram_floor", default_value=0, width=150)
                dpg.add_checkbox(label="Clean data directory before start", tag="spawn_clean", default_value=False)
                b_spawn = dpg.add_button(label="Spawn & Connect Brain Node", width=-1, height=34, callback=self._on_spawn_node)
                dpg.bind_item_theme(b_spawn, self.theme_mgr.btn_primary)

                dpg.add_spacer(height=14)
                dpg.add_text("CONNECT TO REMOTE / EXISTING NODE", color=(110, 215, 245))
                dpg.add_separator()
                dpg.add_input_text(label="Alias", tag="remote_name", default_value="lan-node", width=240)
                dpg.add_input_text(label="Node URL", tag="remote_url", default_value="http://127.0.0.1:8090", width=240)
                b_rem = dpg.add_button(label="Register & Switch Active", width=-1, callback=self._on_connect_remote)
                dpg.bind_item_theme(b_rem, self.theme_mgr.btn_success)

                dpg.add_spacer(height=14)
                b_stop_all = dpg.add_button(label="Stop All Local Managed Nodes", width=-1, callback=self._on_stop_all_nodes)
                dpg.bind_item_theme(b_stop_all, self.theme_mgr.btn_danger)

            # Right: Managed Fleet Table + Node Log Viewer
            with dpg.child_window(width=-1, height=-1, border=True):
                dpg.add_text("MANAGED NODE FLEET", color=(110, 215, 245))
                with dpg.child_window(height=240, border=True):
                    with dpg.table(tag="fleet_table", header_row=True, borders_innerH=True, borders_outerH=True,
                                   borders_innerV=True, row_background=True, policy=dpg.mvTable_SizingStretchProp):
                        dpg.add_table_column(label="Name", init_width_or_weight=1.1)
                        dpg.add_table_column(label="URL", init_width_or_weight=1.5)
                        dpg.add_table_column(label="Brain Profile", init_width_or_weight=1.2)
                        dpg.add_table_column(label="Status", init_width_or_weight=0.8)
                        dpg.add_table_column(label="Actions", init_width_or_weight=1.5)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    dpg.add_text("SELECTED NODE PROCESS LOG", color=(110, 215, 245))
                    dpg.add_button(label="Refresh Log", callback=self._on_refresh_node_log)
                dpg.add_input_text(tag="fleet_log_view", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Spawn a local node to inspect its live stdout/stderr log.)")

    def _build_cluster_tab(self) -> None:
        with dpg.group(horizontal=True):
            # Left: One-Click Local Cluster + Manual Controls
            with dpg.child_window(width=500, height=-1, border=True):
                dpg.add_text("ONE-CLICK LOCAL BRAIN CLUSTER", color=(110, 215, 245))
                dpg.add_text(
                    "Spawns a Coordinator node + Worker node, initializes the P2P ring, mints an OTP, and joins them automatically.",
                    wrap=470, color=(165, 195, 215),
                )
                dpg.add_combo(
                    label="Cluster Brain Profile",
                    tag="cluster_wizard_profile",
                    items=[p["name"] for p in self.profiles],
                    default_value=self.profiles[0]["name"],
                    width=250,
                )
                b_wiz = dpg.add_button(
                    label="Launch 2-Node Local Cluster (Coordinator + Worker)",
                    width=-1, height=36,
                    callback=self._on_launch_local_cluster,
                )
                dpg.bind_item_theme(b_wiz, self.theme_mgr.btn_primary)

                dpg.add_spacer(height=12)
                dpg.add_text("MANUAL CLUSTER CONTROLS (ACTIVE NODE)", color=(110, 215, 245))
                dpg.add_separator()
                dpg.add_input_text(label="Bind Addr (Init)", tag="cluster_init_bind", default_value="0.0.0.0:51611", width=220)
                dpg.add_input_int(label="OTP TTL (sec)", tag="cluster_otp_ttl", default_value=600, width=140)
                with dpg.group(horizontal=True):
                    b_ci = dpg.add_button(label="Init Cluster (Coordinator)", width=225, callback=self._on_cluster_init)
                    dpg.bind_item_theme(b_ci, self.theme_mgr.btn_success)
                    b_otp = dpg.add_button(label="Mint Join OTP", width=140, callback=self._on_cluster_otp)
                    dpg.bind_item_theme(b_otp, self.theme_mgr.btn_primary)
                    dpg.add_button(label="Copy OTP", width=85, callback=self._on_copy_otp)
                dpg.add_input_text(label="Latest OTP", tag="cluster_latest_otp", readonly=True, width=220, default_value="")

                dpg.add_spacer(height=10)
                dpg.add_text("JOIN AN EXISTING CLUSTER", color=(110, 215, 245))
                dpg.add_input_text(label="Coordinator Addr", tag="cluster_join_coord", default_value="127.0.0.1:51611", width=220)
                dpg.add_input_text(label="Join OTP", tag="cluster_join_otp", default_value="", width=220)
                dpg.add_input_text(label="Local Bind Addr", tag="cluster_join_bind", default_value="0.0.0.0:51612", width=220)
                b_cj = dpg.add_button(label="Join Cluster", width=-1, callback=self._on_cluster_join)
                dpg.bind_item_theme(b_cj, self.theme_mgr.btn_success)

                dpg.add_spacer(height=10)
                with dpg.group(horizontal=True):
                    b_sync = dpg.add_button(label="Trigger Neuro Sync", width=155, callback=self._on_neuro_sync)
                    dpg.bind_item_theme(b_sync, self.theme_mgr.btn_primary)
                    b_leave = dpg.add_button(label="Leave Cluster", width=145, callback=self._on_cluster_leave)
                    dpg.bind_item_theme(b_leave, self.theme_mgr.btn_warning)
                    b_res = dpg.add_button(label="Resign Coord", width=145, callback=self._on_cluster_resign)
                    dpg.bind_item_theme(b_res, self.theme_mgr.btn_danger)

            # Right: Live Cluster Roster & Status
            with dpg.child_window(width=-1, height=-1, border=True):
                with dpg.group(horizontal=True):
                    dpg.add_text("LIVE CLUSTER ROSTER & SYNC TELEMETRY", color=(110, 215, 245))
                    dpg.add_button(label="Refresh Cluster Status", callback=self._on_refresh_cluster)
                dpg.add_separator()
                dpg.add_input_text(tag="cluster_status_json", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Click 'Refresh Cluster Status' or launch the 2-Node Local Cluster.)")

    def _build_inference_tab(self) -> None:
        with dpg.group(horizontal=True):
            # Left: Canonical Brain Chat
            with dpg.child_window(width=660, height=-1, border=True):
                dpg.add_text("CANONICAL BRAIN CHAT  (POST /brain/chat — READ-ONLY)", color=(110, 215, 245))
                dpg.add_separator()
                dpg.add_input_text(tag="chat_transcript", multiline=True, readonly=True, width=-1, height=-95,
                                   default_value="Enter a prompt below to converse with the active brain node.\nCore prerogatives & zero-mutation prediction are enforced automatically.\n")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="chat_input", width=-115, hint="Ask the active brain anything...",
                                       on_enter=True, callback=self._on_send_chat)
                    b_send = dpg.add_button(label="Send", width=100, callback=self._on_send_chat)
                    dpg.bind_item_theme(b_send, self.theme_mgr.btn_primary)
                dpg.add_text("Decoder: —  |  Latency: —", tag="chat_meta", color=(150, 195, 220))

            # Right: Low-Level Frame Predictor + Zero-Mutation Proof
            with dpg.child_window(width=-1, height=-1, border=True):
                dpg.add_text("FRAME PREDICTOR & ZERO-MUTATION VERIFIER  (POST /brain/predict)", color=(110, 215, 245))
                dpg.add_separator()
                pool_items = list(POOL_NAMES.values())
                with dpg.group(horizontal=True):
                    dpg.add_combo(label="Query Pool", tag="pred_qpool", items=pool_items, default_value=POOL_NAMES[1], width=170)
                    dpg.add_combo(label="Target Pool", tag="pred_tpool", items=pool_items, default_value=POOL_NAMES[4], width=170)
                dpg.add_input_text(label="Query Frame (UTF-8)", tag="pred_input", width=-1,
                                   default_value="FIN:VOL_REGIME_SHIFT_VIX_SURGE")
                with dpg.group(horizontal=True):
                    b_pr = dpg.add_button(label="Predict (Read-Only + Verify 0 Mutation)", width=310, height=32,
                                          callback=self._on_predict_frame)
                    dpg.bind_item_theme(b_pr, self.theme_mgr.btn_primary)
                    dpg.add_button(label="Test OOV Honesty", width=155, height=32, callback=self._on_test_oov)
                dpg.add_spacer(height=8)
                dpg.add_text("ZERO-MUTATION CHECK: —", tag="pred_invariance_badge", color=(160, 200, 220))
                dpg.add_input_text(tag="pred_output_json", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Prediction readout, decoded UTF-8 answer, confidence, and grounding flags appear here.)")

    def _build_training_tab(self) -> None:
        with dpg.group(horizontal=True):
            # Left: Single-Pair Outcome Consolidation
            with dpg.child_window(width=520, height=-1, border=True):
                dpg.add_text("OUTCOME-DRIVEN CONSOLIDATION  (POST /brain/consolidate)", color=(110, 215, 245))
                dpg.add_text("Causal contract: predict(t) -> observe reality(t+h) -> consolidate(input, reality).",
                             wrap=490, color=(155, 190, 210))
                dpg.add_separator()
                pool_items = list(POOL_NAMES.values())
                dpg.add_combo(label="Input Pool", tag="train_ipool", items=pool_items, default_value=POOL_NAMES[1], width=210)
                dpg.add_input_text(label="Input Frame", tag="train_input", width=-1,
                                   default_value="MED:SEPSIS_LACTATE_4.2_MAP_58")
                dpg.add_combo(label="Outcome Pool", tag="train_opool", items=pool_items, default_value=POOL_NAMES[4], width=210)
                dpg.add_input_text(label="Observed Outcome", tag="train_outcome", width=-1,
                                   default_value="PROTOCOL:FLUID_30MLKG_NOREPINEPHRINE")
                dpg.add_slider_int(label="Consolidation Epochs", tag="train_epochs", default_value=3, min_value=1, max_value=15, width=210)
                b_tr = dpg.add_button(label="Consolidate Outcome Into Brain", width=-1, height=34, callback=self._on_consolidate_single)
                dpg.bind_item_theme(b_tr, self.theme_mgr.btn_success)
                dpg.add_spacer(height=8)
                dpg.add_input_text(tag="train_single_out", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Consolidation result & neuron/concept growth delta appear here.)")

            # Right: Batch Consolidation Studio
            with dpg.child_window(width=-1, height=-1, border=True):
                dpg.add_text("BATCH CONSOLIDATION STUDIO  (input => outcome per line)", color=(110, 215, 245))
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Load Clinical Sample", callback=lambda: self._load_batch_sample("Clinical Healthcare ($4T+ TAM)"))
                    dpg.add_button(label="Load Finance Sample", callback=lambda: self._load_batch_sample("Institutional Finance & HFT ($1.5T+ TAM)"))
                    dpg.add_button(label="Load Cyber Sample", callback=lambda: self._load_batch_sample("Enterprise Cyber & Fraud ($25B+ TAM)"))
                    dpg.add_button(label="Load Robotics Sample", callback=lambda: self._load_batch_sample("Autonomous Robotics & Aerospace ($500B+ TAM)"))
                default_batch = "\n".join(
                    f"{a} => {b}" for a, b in HIGH_STAKES_BLUEPRINTS["Clinical Healthcare ($4T+ TAM)"]["pairs"]
                )
                dpg.add_input_text(tag="batch_pairs_text", multiline=True, width=-1, height=230, default_value=default_batch)
                with dpg.group(horizontal=True):
                    dpg.add_slider_int(label="Epochs", tag="batch_epochs", default_value=2, min_value=1, max_value=10, width=160)
                    b_bt = dpg.add_button(label="Run Batch Consolidation", width=230, height=32, callback=self._on_consolidate_batch)
                    dpg.bind_item_theme(b_bt, self.theme_mgr.btn_primary)
                dpg.add_progress_bar(tag="batch_progress", default_value=0.0, overlay="Idle", width=-1)
                dpg.add_input_text(tag="batch_result_out", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Batch throughput, p50 latency, and live neurogenesis summary appear here.)")

    def _build_logic_tab(self) -> None:
        with dpg.group(horizontal=True):
            # Left: High-Stakes Market Blueprints
            with dpg.child_window(width=560, height=-1, border=True):
                dpg.add_text("HIGH-STAKES MARKET BLUEPRINTS (ONE-CLICK PROOF)", color=(110, 215, 245))
                dpg.add_separator()
                bp_names = list(HIGH_STAKES_BLUEPRINTS.keys())
                dpg.add_combo(
                    label="Market Blueprint",
                    tag="bp_selector",
                    items=bp_names,
                    default_value=bp_names[0],
                    width=340,
                    callback=self._on_blueprint_changed,
                )
                dpg.add_text(
                    HIGH_STAKES_BLUEPRINTS[bp_names[0]]["summary"],
                    tag="bp_summary_text",
                    wrap=530,
                    color=(175, 205, 225),
                )
                b_bp = dpg.add_button(
                    label="Run Full High-Stakes Verification on Active Node",
                    width=-1, height=36,
                    callback=self._on_run_blueprint,
                )
                dpg.bind_item_theme(b_bp, self.theme_mgr.btn_primary)
                dpg.add_spacer(height=8)
                dpg.add_input_text(tag="bp_output_json", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Runs outcome consolidation + zero-mutation proof + OOV honesty probe + 2-hop typed logical composition with provenance.)")

            # Right: Manual Typed Logic Builder & Transient Compose
            with dpg.child_window(width=-1, height=-1, border=True):
                dpg.add_text("MANUAL TYPED LOGIC & TRANSIENT WORKSPACE COMPOSE", color=(110, 215, 245))
                dpg.add_separator()
                dpg.add_text("1. Register Confirmed Grounded Relation (outcome_confirmed=true)", color=(165, 205, 225))
                with dpg.group(horizontal=True):
                    dpg.add_input_text(label="Predicate", tag="rel_pred", default_value="prescribed", width=155)
                    dpg.add_input_float(label="Conf", tag="rel_conf", default_value=0.98, min_value=0.0, max_value=1.0, width=100)
                with dpg.group(horizontal=True):
                    dpg.add_input_text(label="Arg1 Kind", tag="rel_k1", default_value="Patient", width=110)
                    dpg.add_input_text(label="Arg1 Val", tag="rel_v1", default_value="patient_beta", width=140)
                with dpg.group(horizontal=True):
                    dpg.add_input_text(label="Arg2 Kind", tag="rel_k2", default_value="Drug", width=110)
                    dpg.add_input_text(label="Arg2 Val", tag="rel_v2", default_value="warfarin", width=140)
                dpg.add_input_text(label="Provenance Source", tag="rel_prov", default_value="ehr_order_live", width=260)
                b_ar = dpg.add_button(label="Consolidate Confirmed Relation", width=-1, callback=self._on_add_relation)
                dpg.bind_item_theme(b_ar, self.theme_mgr.btn_success)

                dpg.add_spacer(height=10)
                dpg.add_text("2. Run Transient Forward-Chaining Composition (Read-Only)", color=(165, 205, 225))
                with dpg.group(horizontal=True):
                    dpg.add_input_text(label="Filter Predicate (optional)", tag="comp_pred", default_value="", width=200)
                    b_co = dpg.add_button(label="Compose Workspace", width=190, callback=self._on_compose_logic)
                    dpg.bind_item_theme(b_co, self.theme_mgr.btn_primary)
                dpg.add_input_text(tag="logic_compose_out", multiline=True, readonly=True, width=-1, height=-1,
                                   default_value="(Derived facts, weakest-path confidence, provenance chains, and learning: false appear here.)")

    # ------------------------------------------------------------------
    # Polling & Telemetry Refresh
    # ------------------------------------------------------------------
    def trigger_poll(self, force: bool = False) -> None:
        if self._poll_busy and not force:
            return
        self._poll_busy = True
        client = self.client

        def worker() -> None:
            try:
                h = client.health()
                if not h.ok:
                    def set_offline() -> None:
                        dpg.set_value("header_health_badge", "OFFLINE")
                        dpg.configure_item("header_health_badge", color=(255, 105, 105))
                        dpg.set_value("kpi_health", f"OFFLINE ({h.error[:24]})")
                        dpg.set_value("header_cluster_badge", "UNREACHABLE")
                    self._post(set_offline)
                    return

                st = client.brain_stats()
                cl = client.cluster_status()
                th = client.thinking_status()
                mem = client.memory_residency()
                sp = client.sleep_pressure()

                sd = st.data if st.ok and isinstance(st.data, dict) else {}
                cd = cl.data if cl.ok and isinstance(cl.data, dict) else {}
                td = th.data if th.ok and isinstance(th.data, dict) else {}

                neurons = int(sd.get("total_neurons", 0))
                concepts = int(sd.get("total_concepts", 0))
                bindings = int(sd.get("total_binding", 0))
                terminals = int(sd.get("resident_terminals", sd.get("total_terminals", 0)))
                tick = int(sd.get("tick", 0))
                thinking_on = bool(td.get("enabled", False))
                hops = int(td.get("hops_taken", 0))

                c_status = str(cd.get("status", "standalone")).upper()
                c_role = str(cd.get("role", "")).upper()
                if c_role == "COORDINATOR":
                    c_badge = f"COORDINATOR ({len(cd.get('nodes', []))} peers)"
                elif c_role == "WORKER" or (c_status != "STANDALONE" and cd.get("nodes")):
                    c_badge = f"WORKER ({len(cd.get('nodes', []))} peers)"
                else:
                    c_badge = c_status

                self._sample_idx += 1
                self._x_samples.append(float(self._sample_idx))
                self._y_neurons.append(float(neurons))
                self._y_concepts.append(float(concepts))
                self._y_latency.append(float(st.latency_ms))

                tel_blob = json.dumps({
                    "node_url": client.base_url,
                    "health_ms": h.latency_ms,
                    "stats_ms": st.latency_ms,
                    "thinking": td,
                    "sleep_pressure": sp.data if sp.ok else {},
                    "memory_residency": mem.data if mem.ok else {},
                }, indent=2)

                def apply_ui() -> None:
                    dpg.set_value("header_health_badge", f"ONLINE ({h.latency_ms:.1f}ms)")
                    dpg.configure_item("header_health_badge", color=(75, 245, 175))
                    dpg.set_value("header_cluster_badge", c_badge)
                    dpg.configure_item("header_cluster_badge",
                                       color=(75, 245, 175) if "COORDINATOR" in c_badge or "WORKER" in c_badge else (255, 200, 90))
                    dpg.set_value("header_stats_inline", f"Neurons: {neurons:,}  Concepts: {concepts:,}  Tick: {tick:,}")
                    dpg.set_value("kpi_health", f"ONLINE · {h.latency_ms:.1f} ms")
                    dpg.set_value("kpi_neurons", f"{neurons:,}")
                    dpg.set_value("kpi_concepts", f"{concepts:,}")
                    dpg.set_value("kpi_bindings", f"{bindings:,}")
                    dpg.set_value("kpi_terminals", f"{terminals:,}")
                    dpg.set_value("kpi_tick", f"{tick:,} / {'ACTIVE (' + str(hops) + ')' if thinking_on else 'IDLE'}")
                    dpg.set_value("home_telemetry_json", tel_blob)

                    xs = list(self._x_samples)
                    dpg.set_value("series_neurons", [xs, list(self._y_neurons)])
                    dpg.set_value("series_concepts", [xs, list(self._y_concepts)])
                    dpg.set_value("series_latency", [xs, list(self._y_latency)])
                    dpg.fit_axis_data("plot_neuro_x")
                    dpg.fit_axis_data("plot_neuro_y")
                    dpg.fit_axis_data("plot_lat_x")
                    dpg.fit_axis_data("plot_lat_y")

                self._post(apply_ui)
            finally:
                self._poll_busy = False

        self._run_bg(worker)

    # ------------------------------------------------------------------
    # Callbacks — Header, Fleet & Cluster
    # ------------------------------------------------------------------
    def _on_theme_change(self, _sender: Any, app_data: str) -> None:
        self.theme_mgr.apply(app_data)
        self._log(f"Theme switched to {app_data}")

    def _on_select_active_node(self, _sender: Any, app_data: str) -> None:
        node = self.manager.nodes.get(app_data)
        if not node:
            return
        self.active_node_name = app_data
        self.client = WizardClient(node.url)
        self._log(f"Switched active node -> {app_data} ({node.url})")
        self.trigger_poll(force=True)
        self._on_refresh_node_log()

    def _refresh_fleet_table(self) -> None:
        if not dpg.does_item_exist("fleet_table"):
            return
        for child in dpg.get_item_children("fleet_table", 1) or []:
            dpg.delete_item(child)
        names = list(self.manager.nodes.keys())
        if dpg.does_item_exist("header_node_combo"):
            dpg.configure_item("header_node_combo", items=names, default_value=self.active_node_name)

        for name, node in list(self.manager.nodes.items()):
            status = "REMOTE" if node.process is None else ("RUNNING" if node.alive else f"EXITED({node.process.returncode})")
            with dpg.table_row(parent="fleet_table"):
                dpg.add_text(f"* {name}" if name == self.active_node_name else name)
                dpg.add_text(node.url)
                dpg.add_text(node.profile)
                dpg.add_text(status, color=(80, 240, 175) if status in ("RUNNING", "REMOTE") else (255, 120, 120))
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Use", callback=lambda _s, _a, n=name: self._switch_to(n))
                    dpg.add_button(label="Log", callback=lambda _s, _a, n=name: self._show_log_for(n))
                    dpg.add_button(label="Stop", callback=lambda _s, _a, n=name: self._on_stop_single_node(n))

    def _switch_to(self, name: str) -> None:
        self._on_select_active_node(None, name)
        self._refresh_fleet_table()

    def _show_log_for(self, name: str) -> None:
        node = self.manager.nodes.get(name)
        if node and dpg.does_item_exist("fleet_log_view"):
            dpg.set_value("fleet_log_view", node.tail_logs(80))

    def _on_refresh_node_log(self) -> None:
        self._show_log_for(self.active_node_name)

    def _on_spawn_node(self) -> None:
        name = str(dpg.get_value("spawn_name")).strip() or f"node-{int(time.time()) % 1000}"
        port = int(dpg.get_value("spawn_port"))
        profile = str(dpg.get_value("spawn_profile"))
        ram_floor = int(dpg.get_value("spawn_ram_floor"))
        clean = bool(dpg.get_value("spawn_clean"))
        self._log(f"Spawning local node '{name}' on 127.0.0.1:{port} (profile={profile})...")

        def worker() -> None:
            ok, msg, node = self.manager.spawn_node(
                name=name, port=port, profile_name=profile,
                politeness_floor_mb=ram_floor, clean_start=clean,
            )
            self._log(msg)
            if ok and node:
                self.active_node_name = name
                self.client = WizardClient(node.url)
                self._post(self._refresh_fleet_table)
                self._post(lambda: self._show_log_for(name))
                self.trigger_poll(force=True)
            else:
                self._post(self._refresh_fleet_table)

        self._run_bg(worker)

    def _on_connect_remote(self) -> None:
        name = str(dpg.get_value("remote_name")).strip() or "remote-node"
        url = str(dpg.get_value("remote_url")).strip()
        node = self.manager.register_remote(name, url)
        self.active_node_name = name
        self.client = WizardClient(node.url)
        self._log(f"Registered remote node '{name}' -> {node.url}")
        self._refresh_fleet_table()
        self.trigger_poll(force=True)

    def _on_stop_single_node(self, name: str) -> None:
        def worker() -> None:
            ok, msg = self.manager.stop_node(name)
            self._log(msg)
            if self.active_node_name == name and self.manager.nodes:
                first = next(iter(self.manager.nodes))
                self.active_node_name = first
                self.client = WizardClient(self.manager.nodes[first].url)
            self._post(self._refresh_fleet_table)
            self.trigger_poll(force=True)
        self._run_bg(worker)

    def _on_stop_all_nodes(self) -> None:
        def worker() -> None:
            self.manager.stop_all()
            self._log("Stopped all local managed nodes.")
            self._post(self._refresh_fleet_table)
            self.trigger_poll(force=True)
        self._run_bg(worker)

    def _on_launch_local_cluster(self) -> None:
        profile = str(dpg.get_value("cluster_wizard_profile"))
        self._log("Launching 2-node local cluster (Coordinator + Worker)...")

        def worker() -> None:
            p1 = pick_free_port(18090)
            p2 = pick_free_port(p1 + 1)
            cp1 = pick_free_port(51621)
            cp2 = pick_free_port(cp1 + 1)
            ok, msg, info = self.manager.launch_local_cluster(p1, p2, cp1, cp2, profile_name=profile)
            self._log(msg)
            if ok:
                self.active_node_name = "cluster-coord"
                self.client = WizardClient(info["coordinator"])
                self._last_otp = str(info.get("otp", ""))
            self._post(self._refresh_fleet_table)
            self._post(lambda: dpg.set_value("cluster_latest_otp", self._last_otp))
            self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(info, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _on_cluster_init(self) -> None:
        bind = str(dpg.get_value("cluster_init_bind")).strip()
        ttl = int(dpg.get_value("cluster_otp_ttl"))
        client = self.client

        def worker() -> None:
            res = client.cluster_init(bind=bind, otp_ttl_secs=ttl)
            self._log(f"POST /cluster/init -> HTTP {res.status} ({res.latency_ms}ms)")
            if res.ok and isinstance(res.data, dict) and res.data.get("otp"):
                self._last_otp = str(res.data["otp"])
                self._post(lambda: dpg.set_value("cluster_latest_otp", self._last_otp))
            self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(res.data, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _on_cluster_otp(self) -> None:
        client = self.client

        def worker() -> None:
            res = client.cluster_otp()
            self._log(f"POST /cluster/otp -> HTTP {res.status} ({res.latency_ms}ms)")
            if res.ok and isinstance(res.data, dict) and res.data.get("otp"):
                self._last_otp = str(res.data["otp"])
                self._post(lambda: dpg.set_value("cluster_latest_otp", self._last_otp))
            self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(res.data, indent=2)))

        self._run_bg(worker)

    def _on_copy_otp(self) -> None:
        val = str(dpg.get_value("cluster_latest_otp") or "")
        if val:
            dpg.set_clipboard_text(val)
            self._log("Copied cluster OTP to clipboard.")

    def _on_cluster_join(self) -> None:
        coord = str(dpg.get_value("cluster_join_coord")).strip()
        otp = str(dpg.get_value("cluster_join_otp")).strip()
        bind = str(dpg.get_value("cluster_join_bind")).strip()
        client = self.client

        def worker() -> None:
            res = client.cluster_join(coordinator=coord, otp=otp, bind=bind)
            self._log(f"POST /cluster/join -> HTTP {res.status} ({res.latency_ms}ms)")
            self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(res.data, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _on_cluster_leave(self) -> None:
        client = self.client
        self._run_bg(lambda: self._simple_cluster_action("POST /cluster/leave", client.cluster_leave))

    def _on_cluster_resign(self) -> None:
        client = self.client
        self._run_bg(lambda: self._simple_cluster_action("POST /cluster/resign", client.cluster_resign))

    def _on_neuro_sync(self) -> None:
        client = self.client
        self._run_bg(lambda: self._simple_cluster_action("POST /neuro/sync", client.neuro_sync))

    def _on_refresh_cluster(self) -> None:
        client = self.client
        def worker() -> None:
            st = client.cluster_status()
            sy = client.cluster_sync_status()
            blob = {"cluster_status": st.data, "sync_status": sy.data if sy.ok else {}}
            self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(blob, indent=2)))
        self._run_bg(worker)

    def _simple_cluster_action(self, label: str, fn: Callable[[], Any]) -> None:
        res = fn()
        self._log(f"{label} -> HTTP {res.status} ({res.latency_ms}ms)")
        self._post(lambda: dpg.set_value("cluster_status_json", json.dumps(res.data, indent=2)))
        self.trigger_poll(force=True)

    # ------------------------------------------------------------------
    # Callbacks — Maintenance, Inference, Training, Logic
    # ------------------------------------------------------------------
    def _on_checkpoint(self) -> None:
        client = self.client
        self._run_bg(lambda: self._log(f"Checkpoint -> {client.checkpoint().data}"))

    def _on_sleep(self) -> None:
        client = self.client
        self._run_bg(lambda: self._log(f"Sleep replay -> {client.sleep().data}"))

    def _on_self_test(self) -> None:
        client = self.client
        self._run_bg(lambda: self._log(f"Self-test -> {client.self_test(16).data}"))

    def _on_retune(self) -> None:
        client = self.client
        self._run_bg(lambda: self._log(f"Retune -> {client.retune().data}"))

    def _on_thinking_start(self) -> None:
        seed = str(dpg.get_value("thinking_seed_input")).strip()
        client = self.client
        def worker() -> None:
            res = client.thinking_start(query_pool=1, target_pool=4, seed=seed)
            self._log(f"Thinking start -> {res.data}")
            self.trigger_poll(force=True)
        self._run_bg(worker)

    def _on_thinking_stop(self) -> None:
        client = self.client
        def worker() -> None:
            res = client.thinking_stop()
            self._log(f"Thinking stop -> {res.data}")
            self.trigger_poll(force=True)
        self._run_bg(worker)

    def _on_send_chat(self) -> None:
        prompt = str(dpg.get_value("chat_input")).strip()
        if not prompt:
            return
        dpg.set_value("chat_input", "")
        self._chat_history.append(f"YOU: {prompt}")
        dpg.set_value("chat_transcript", "\n".join(self._chat_history))
        client = self.client

        def worker() -> None:
            res = client.chat(prompt)
            if res.ok and isinstance(res.data, dict):
                reply = res.data.get("reply") or res.data.get("answer") or json.dumps(res.data)
                dec = res.data.get("decoder", "brain")
                self._chat_history.append(f"W1Z4RD [{dec}]: {reply}\n")
                meta = f"Decoder: {dec}  |  Latency: {res.latency_ms} ms"
            else:
                self._chat_history.append(f"ERROR ({res.status}): {res.error}\n")
                meta = f"Error HTTP {res.status}  |  Latency: {res.latency_ms} ms"
            text = "\n".join(self._chat_history)
            self._post(lambda: dpg.set_value("chat_transcript", text))
            self._post(lambda: dpg.set_value("chat_meta", meta))

        self._run_bg(worker)

    def _on_predict_frame(self) -> None:
        frame = str(dpg.get_value("pred_input")).strip()
        qp = _pool_id(str(dpg.get_value("pred_qpool")))
        tp = _pool_id(str(dpg.get_value("pred_tpool")))
        client = self.client

        def worker() -> None:
            before = client.brain_stats().data
            res = client.predict(frame, query_pool=qp, target_pool=tp)
            after = client.brain_stats().data
            zero_mut = (before == after) and bool(before)
            badge = f"ZERO-MUTATION VERIFIED (0 Delta) · {res.latency_ms} ms" if zero_mut else f"CHECK STATS · {res.latency_ms} ms"
            col = (75, 245, 175) if zero_mut else (255, 195, 85)
            out = json.dumps({"latency_ms": res.latency_ms, "zero_mutation": zero_mut, "response": res.data}, indent=2)
            self._post(lambda: dpg.set_value("pred_invariance_badge", badge))
            self._post(lambda: dpg.configure_item("pred_invariance_badge", color=col))
            self._post(lambda: dpg.set_value("pred_output_json", out))

        self._run_bg(worker)

    def _on_test_oov(self) -> None:
        dpg.set_value("pred_input", "MED:UNSEEN_COMPOUND_METAMORFOCILLIN")
        self._on_predict_frame()

    def _on_consolidate_single(self) -> None:
        inp = str(dpg.get_value("train_input")).strip()
        outp = str(dpg.get_value("train_outcome")).strip()
        ip = _pool_id(str(dpg.get_value("train_ipool")))
        op = _pool_id(str(dpg.get_value("train_opool")))
        epochs = int(dpg.get_value("train_epochs"))
        client = self.client

        def worker() -> None:
            before = client.brain_stats().data if isinstance(client.brain_stats().data, dict) else {}
            results = []
            for _ in range(epochs):
                r = client.consolidate(inp, outp, input_pool=ip, outcome_pool=op)
                results.append({"ok": r.ok, "ms": r.latency_ms, "data": r.data})
            after = client.brain_stats().data if isinstance(client.brain_stats().data, dict) else {}
            summary = {
                "epochs": epochs,
                "neurons_delta": after.get("total_neurons", 0) - before.get("total_neurons", 0),
                "concepts_delta": after.get("total_concepts", 0) - before.get("total_concepts", 0),
                "bindings_delta": after.get("total_binding", 0) - before.get("total_binding", 0),
                "last_response": results[-1] if results else {},
            }
            self._log(f"Consolidated '{inp[:28]}' x{epochs} (+{summary['neurons_delta']} neurons)")
            self._post(lambda: dpg.set_value("train_single_out", json.dumps(summary, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _load_batch_sample(self, bp_name: str) -> None:
        pairs = HIGH_STAKES_BLUEPRINTS[bp_name]["pairs"]
        dpg.set_value("batch_pairs_text", "\n".join(f"{a} => {b}" for a, b in pairs))

    def _on_consolidate_batch(self) -> None:
        raw = str(dpg.get_value("batch_pairs_text"))
        epochs = int(dpg.get_value("batch_epochs"))
        pairs: list[tuple[str, str]] = []
        for line in raw.splitlines():
            if "=>" in line:
                a, b = line.split("=>", 1)
                if a.strip() and b.strip():
                    pairs.append((a.strip(), b.strip()))
        if not pairs:
            dpg.set_value("batch_result_out", "No valid 'input => outcome' lines found.")
            return
        client = self.client

        def worker() -> None:
            total = len(pairs) * epochs
            done = 0
            ok_cnt = 0
            lats: list[float] = []
            t0 = time.perf_counter()
            for _ in range(epochs):
                for a, b in pairs:
                    r = client.consolidate(a, b, input_pool=1, outcome_pool=4)
                    done += 1
                    lats.append(r.latency_ms)
                    if r.ok and isinstance(r.data, dict) and r.data.get("consolidated") is True:
                        ok_cnt += 1
                    frac = done / total
                    self._post(lambda f=frac, d=done, t=total: (
                        dpg.set_value("batch_progress", f),
                        dpg.configure_item("batch_progress", overlay=f"{d}/{t} consolidated"),
                    ))
            elapsed = max(0.001, time.perf_counter() - t0)
            st = client.brain_stats().data
            summary = {
                "pairs": len(pairs),
                "epochs": epochs,
                "consolidated_ok": ok_cnt,
                "total_ops": total,
                "throughput_ops_s": round(total / elapsed, 1),
                "p50_ms": round(sorted(lats)[len(lats) // 2], 2) if lats else 0.0,
                "brain_stats": st,
            }
            self._log(f"Batch consolidation complete: {ok_cnt}/{total} ({summary['throughput_ops_s']} ops/s)")
            self._post(lambda: dpg.set_value("batch_result_out", json.dumps(summary, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _on_blueprint_changed(self, _sender: Any, app_data: str) -> None:
        if app_data in HIGH_STAKES_BLUEPRINTS:
            dpg.set_value("bp_summary_text", HIGH_STAKES_BLUEPRINTS[app_data]["summary"])

    def _on_run_blueprint(self) -> None:
        bp_name = str(dpg.get_value("bp_selector"))
        client = self.client
        self._log(f"Running high-stakes blueprint: {bp_name}...")

        def worker() -> None:
            res = run_blueprint_verification(client, bp_name, epochs=2)
            self._log(
                f"Blueprint '{bp_name}' DONE: 0-mut={res['zero_mutation_verified']}, "
                f"OOV-honest={res['oov_honest']}, derived={len(res['derived_facts'])}"
            )
            self._post(lambda: dpg.set_value("bp_output_json", json.dumps(res, indent=2)))
            self.trigger_poll(force=True)

        self._run_bg(worker)

    def _on_add_relation(self) -> None:
        pred = str(dpg.get_value("rel_pred")).strip()
        conf = float(dpg.get_value("rel_conf"))
        args = [
            {"kind": str(dpg.get_value("rel_k1")).strip(), "value": str(dpg.get_value("rel_v1")).strip()},
            {"kind": str(dpg.get_value("rel_k2")).strip(), "value": str(dpg.get_value("rel_v2")).strip()},
        ]
        prov = [str(dpg.get_value("rel_prov")).strip() or "cockpit_operator"]
        client = self.client

        def worker() -> None:
            res = client.logic_add_relation(pred, args, conf, prov)
            self._log(f"Consolidated relation {pred} -> HTTP {res.status}")
            self._post(lambda: dpg.set_value("logic_compose_out", json.dumps(res.data, indent=2)))

        self._run_bg(worker)

    def _on_compose_logic(self) -> None:
        pred = str(dpg.get_value("comp_pred")).strip() or None
        client = self.client

        def worker() -> None:
            res = client.logic_compose(max_rounds=8, predicate=pred)
            self._log(f"POST /brain/logic/compose -> {len(res.data.get('facts', [])) if isinstance(res.data, dict) else 0} facts ({res.latency_ms}ms)")
            self._post(lambda: dpg.set_value("logic_compose_out", json.dumps(res.data, indent=2)))

        self._run_bg(worker)

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------
    def run(self, max_frames: int | None = None, screenshot_path: str | None = None) -> None:
        self.build_ui()
        dpg.show_viewport()
        self.trigger_poll(force=True)
        frames = 0
        try:
            while dpg.is_dearpygui_running():
                self.drain_ui_queue()
                now = time.monotonic()
                if self._auto_poll and (now - self._last_poll) >= self._poll_interval:
                    self._last_poll = now
                    self.trigger_poll()
                dpg.render_dearpygui_frame()
                frames += 1
                if screenshot_path and frames == 20:
                    try:
                        dpg.output_frame_buffer(screenshot_path)
                    except Exception:
                        pass
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            self._stop_event.set()
            self.manager.stop_all()
            dpg.destroy_context()


def main() -> None:
    parser = argparse.ArgumentParser(description="W1z4rDV1510n DearPyGUI Cockpit")
    parser.add_argument("--url", default="http://127.0.0.1:8090", help="Initial W1z4rDV1510n node URL")
    parser.add_argument("--theme", default="W1z4rD Cyan", choices=list(PALETTES.keys()), help="UI theme")
    args = parser.parse_args()
    app = WizardCockpitApp(initial_url=args.url, initial_theme=args.theme)
    app.run()


if __name__ == "__main__":
    main()
