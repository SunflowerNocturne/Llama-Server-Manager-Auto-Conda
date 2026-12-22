#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from kv_proxy import (
    KVSessionStore,
    LlamaKVProxyServer,
    format_ctx_short,
    read_gguf_context_length,
)

APP_NAME = "Llama.cpp Server Manager"
CONFIG_PATH = Path.home() / ".llama_server_manager_config.json"
PRESET_PATH = Path.home() / ".llama_server_manager_preset.ini"
KV_REGISTRY_PATH = Path.home() / ".llama_kv_sessions.json"
DEFAULT_CONFIG = {
    "llama_server_path": shutil.which("llama-server") or "llama-server",
    "host": "127.0.0.1",
    "port": 8080,
    "backend_port": 8089,
    "proxy_enabled": True,
    "models_dir": str(Path.home() / "models"),
    "sleep_idle_seconds": 300,
    "models_max": 4,
    "ctx_size": 65536,
    "parallel_slots": 2,
    "kv_unified": True,
    "flash_attn": True,
    "kv_type": "q8_0",
    "cache_ram_mb": 8192,
    "slot_save_dir": str(Path.home() / ".llama_kv_cache"),
    "kv_ttl_mode": "minutes",
    "kv_ttl_minutes": 180,
    "kv_auto_persist": True,
    "extra_args": "",
    "refresh_seconds": 3,
    "stop_server_on_exit": False,
    "mtp_enabled": True,
    "spec_mode": "auto",
    "mtp_draft_n_max": 2,
    "dflash2_draft_n_max": 3,
    "mtp_drafts_dir": str(Path.home() / "models_drafts"),
    "mtp_use_external_draft": True,
    "mtp_overrides": {},
}


def migrate_extra_args_into_config(cfg: dict[str, Any]) -> None:
    """Move legacy -c/-np/-kvu/-fa/-ctk/-ctv/-cram/--slot-save-path flags out of extra_args into explicit fields."""
    raw = str(cfg.get("extra_args") or "").strip()
    if not raw:
        return
    try:
        tokens = shlex.split(raw)
    except ValueError:
        return
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t in {"-c", "--ctx-size"} and nxt is not None:
            try:
                cfg["ctx_size"] = int(nxt)
                i += 2
                continue
            except ValueError:
                pass
        elif t in {"-np", "--parallel"} and nxt is not None:
            try:
                cfg["parallel_slots"] = max(1, int(nxt))
                i += 2
                continue
            except ValueError:
                pass
        elif t in {"-kvu", "--kv-unified"}:
            cfg["kv_unified"] = True
            i += 1
            continue
        elif t in {"-no-kvu", "--no-kv-unified"}:
            cfg["kv_unified"] = False
            i += 1
            continue
        elif t in {"-fa", "--flash-attn"} and nxt is not None:
            cfg["flash_attn"] = nxt.lower() in {"on", "1", "true", "yes"}
            i += 2
            continue
        elif t in {"-ctk", "--cache-type-k", "-ctv", "--cache-type-v"} and nxt is not None:
            cfg["kv_type"] = nxt
            i += 2
            continue
        elif t in {"-cram", "--cache-ram"} and nxt is not None:
            try:
                cfg["cache_ram_mb"] = int(nxt)
                i += 2
                continue
            except ValueError:
                pass
        elif t == "--slot-save-path" and nxt is not None:
            cfg["slot_save_dir"] = os.path.expanduser(nxt)
            i += 2
            continue
        kept.append(t)
        i += 1
    cfg["extra_args"] = " ".join(shlex.quote(x) for x in kept)


@dataclass
class LocalModelBundle:
    display_name: str
    model_id_guess: str
    entry_type: str
    bundle_path: str
    main_file: str
    projector_file: str
    capability_local: str
    mtp_local: str = "—"
    max_ctx: int | None = None
    candidate_keys: set[str] = field(default_factory=set)


@dataclass
class ModelRow:
    display_name: str
    model_id: str
    status: str
    loaded: bool
    approx_sleep_eta: str
    path: str
    in_cache: str
    entry_type: str
    capability: str
    mtp_status: str
    main_file: str
    projector_file: str
    max_ctx_str: str = "—"
    restart_needed: bool = False


class LlamaServerManagerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1580x900")
        self.minsize(1320, 760)

        self.process: subprocess.Popen[str] | None = None
        self.process_started_by_app = False
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.model_loaded_since: dict[str, float] = {}
        self.last_status_by_model: dict[str, str] = {}
        self.server_running = False
        self.last_refresh_error = ""
        self.current_rows: list[ModelRow] = []
        self.current_rows_by_iid: dict[str, ModelRow] = {}
        self.kv_rows_by_iid: dict[str, dict[str, Any]] = {}
        self.gguf_ctx_cache: dict[str, int | None] = {}

        self.config_data = self.load_config()
        self.kv_store = KVSessionStore(
            registry_path=KV_REGISTRY_PATH,
            slot_save_dir=Path(os.path.expanduser(str(self.config_data.get("slot_save_dir") or "~/.llama_kv_cache"))),
            backend_url_fn=self.backend_base_url,
            log_fn=self.append_log,
        )
        self.kv_proxy = LlamaKVProxyServer(
            store=self.kv_store,
            backend_host=str(self.config_data.get("host") or "127.0.0.1"),
            backend_port=int(self.config_data.get("backend_port") or 8089),
            log_fn=self.append_log,
        )
        self.create_variables()
        self.sync_kv_policy()
        self.build_ui()
        self.refresh_local_models()
        self.refresh_kv_sessions()
        self.schedule_polling()
        if "--autostart" in sys.argv:
            self.after(350, self.start_server)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------ config ------------------------
    def load_config(self) -> dict[str, Any]:
        data = DEFAULT_CONFIG.copy()
        loaded: dict[str, Any] = {}
        if CONFIG_PATH.exists():
            try:
                raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded = raw
                    data.update(raw)
            except Exception:
                pass
        if loaded and "ctx_size" not in loaded and data.get("extra_args"):
            migrate_extra_args_into_config(data)
        return data

    def sync_kv_policy(self) -> None:
        self.kv_store.set_policy(
            ttl_mode=str(self.kv_ttl_mode_var.get() or "minutes"),
            ttl_minutes=max(1, int(self.kv_ttl_minutes_var.get().strip() or "180")),
            auto_persist=bool(self.kv_auto_persist_var.get()),
            slot_save_dir=Path(os.path.expanduser(self.slot_save_dir_var.get().strip() or "~/.llama_kv_cache")),
        )

    def save_config(self) -> None:
        self.pull_form_into_config()
        self.sync_kv_policy()
        CONFIG_PATH.write_text(json.dumps(self.config_data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.append_log(f"Saved config to {CONFIG_PATH}")
        self.update_url_labels()
        self.refresh_local_models()

    def create_variables(self) -> None:
        c = self.config_data
        self.llama_server_path_var = tk.StringVar(value=c["llama_server_path"])
        self.host_var = tk.StringVar(value=c["host"])
        self.port_var = tk.StringVar(value=str(c["port"]))
        self.backend_port_var = tk.StringVar(value=str(c.get("backend_port", 8089)))
        self.proxy_enabled_var = tk.BooleanVar(value=bool(c.get("proxy_enabled", True)))
        self.models_dir_var = tk.StringVar(value=c["models_dir"])
        self.sleep_seconds_var = tk.StringVar(value=str(c["sleep_idle_seconds"]))
        self.models_max_var = tk.StringVar(value=str(c["models_max"]))
        self.ctx_size_var = tk.StringVar(value=str(c.get("ctx_size", 262144)))
        self.parallel_slots_var = tk.StringVar(value=str(c.get("parallel_slots", 2)))
        self.kv_unified_var = tk.BooleanVar(value=bool(c.get("kv_unified", True)))
        self.flash_attn_var = tk.BooleanVar(value=bool(c.get("flash_attn", True)))
        self.kv_type_var = tk.StringVar(value=str(c.get("kv_type", "q8_0")))
        self.cache_ram_mb_var = tk.StringVar(value=str(c.get("cache_ram_mb", 32768)))
        self.slot_save_dir_var = tk.StringVar(value=str(c.get("slot_save_dir", str(Path.home() / ".llama_kv_cache"))))
        self.kv_ttl_mode_var = tk.StringVar(value=str(c.get("kv_ttl_mode", "minutes")))
        self.kv_ttl_minutes_var = tk.StringVar(value=str(c.get("kv_ttl_minutes", 180)))
        self.kv_auto_persist_var = tk.BooleanVar(value=bool(c.get("kv_auto_persist", True)))
        self.extra_args_var = tk.StringVar(value=c["extra_args"])
        self.refresh_seconds_var = tk.StringVar(value=str(c["refresh_seconds"]))
        self.stop_server_on_exit_var = tk.BooleanVar(value=bool(c["stop_server_on_exit"]))
        raw_spec_mode = str(c.get("spec_mode") or "").strip().lower()
        if raw_spec_mode not in {"auto", "dflash2", "mtp", "off"}:
            raw_spec_mode = "auto" if bool(c.get("mtp_enabled", True)) else "off"
        self.spec_mode_var = tk.StringVar(value=raw_spec_mode)
        self.mtp_enabled_var = tk.BooleanVar(value=raw_spec_mode != "off")
        self.mtp_draft_n_max_var = tk.StringVar(value=str(c.get("mtp_draft_n_max", 2)))
        self.dflash2_draft_n_max_var = tk.StringVar(value=str(c.get("dflash2_draft_n_max", 3)))
        self.mtp_drafts_dir_var = tk.StringVar(value=str(c.get("mtp_drafts_dir", str(Path.home() / "models_drafts"))))
        self.mtp_use_external_draft_var = tk.BooleanVar(value=bool(c.get("mtp_use_external_draft", True)))

        self.status_text_var = tk.StringVar(value="Stopped")
        self.web_url_var = tk.StringVar(value="http://localhost:8080")
        self.api_url_var = tk.StringVar(value="http://localhost:8080/v1")
        self.binary_status_var = tk.StringVar(value="")
        self.refresh_info_var = tk.StringVar(value="")
        self.kv_info_var = tk.StringVar(value="No saved KV sessions yet.")

    def pull_form_into_config(self) -> None:
        overrides = self.config_data.get("mtp_overrides", {})
        if not isinstance(overrides, dict):
            overrides = {}
        port = int(self.port_var.get().strip() or "8080")
        backend_port = int(self.backend_port_var.get().strip() or "8089")
        proxy_enabled = bool(self.proxy_enabled_var.get())
        if proxy_enabled and backend_port == port:
            backend_port = port + 9
            self.backend_port_var.set(str(backend_port))
        spec_mode = (self.spec_mode_var.get().strip().lower() or "auto")
        if spec_mode not in {"auto", "dflash2", "mtp", "off"}:
            spec_mode = "auto"
        self.mtp_enabled_var.set(spec_mode != "off")
        self.config_data = {
            "llama_server_path": self.llama_server_path_var.get().strip() or "llama-server",
            "host": self.host_var.get().strip() or "127.0.0.1",
            "port": port,
            "backend_port": backend_port,
            "proxy_enabled": proxy_enabled,
            "models_dir": os.path.expanduser(self.models_dir_var.get().strip() or "~/models"),
            "sleep_idle_seconds": int(self.sleep_seconds_var.get().strip() or "300"),
            "models_max": max(1, int(self.models_max_var.get().strip() or "4")),
            "ctx_size": max(0, int(self.ctx_size_var.get().strip() or "0")),
            "parallel_slots": max(1, int(self.parallel_slots_var.get().strip() or "2")),
            "kv_unified": bool(self.kv_unified_var.get()),
            "flash_attn": bool(self.flash_attn_var.get()),
            "kv_type": (self.kv_type_var.get().strip() or "q8_0"),
            "cache_ram_mb": int(self.cache_ram_mb_var.get().strip() or "32768"),
            "slot_save_dir": os.path.expanduser(self.slot_save_dir_var.get().strip() or "~/.llama_kv_cache"),
            "kv_ttl_mode": (self.kv_ttl_mode_var.get().strip() or "minutes"),
            "kv_ttl_minutes": max(1, int(self.kv_ttl_minutes_var.get().strip() or "180")),
            "kv_auto_persist": bool(self.kv_auto_persist_var.get()),
            "extra_args": self.extra_args_var.get().strip(),
            "refresh_seconds": max(1, int(self.refresh_seconds_var.get().strip() or "3")),
            "stop_server_on_exit": bool(self.stop_server_on_exit_var.get()),
            "mtp_enabled": spec_mode != "off",
            "spec_mode": spec_mode,
            "mtp_draft_n_max": max(1, int(self.mtp_draft_n_max_var.get().strip() or "2")),
            "dflash2_draft_n_max": max(1, int(self.dflash2_draft_n_max_var.get().strip() or "3")),
            "mtp_drafts_dir": os.path.expanduser(self.mtp_drafts_dir_var.get().strip() or "~/models_drafts"),
            "mtp_use_external_draft": bool(self.mtp_use_external_draft_var.get()),
            "mtp_overrides": overrides,
        }

    # ------------------------ ui ------------------------
    def build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        self.rowconfigure(4, weight=1)

        header = ttk.Frame(self, padding=12)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)

        ttk.Label(header, text=APP_NAME, font=("Helvetica", 18, "bold")).grid(row=0, column=0, sticky="w")
        self.status_badge = tk.Label(
            header,
            textvariable=self.status_text_var,
            bg="#9b1c1c",
            fg="white",
            padx=12,
            pady=6,
            font=("Helvetica", 12, "bold"),
        )
        self.status_badge.grid(row=0, column=1, sticky="w", padx=(12, 0))

        control_bar = ttk.Frame(header)
        control_bar.grid(row=0, column=2, sticky="e")
        self.start_button = ttk.Button(control_bar, text="Start multi-model server", command=self.start_server)
        self.start_button.grid(row=0, column=0, padx=4)
        self.stop_button = ttk.Button(control_bar, text="Stop server", command=self.stop_server)
        self.stop_button.grid(row=0, column=1, padx=4)
        ttk.Button(control_bar, text="Refresh now", command=self.refresh_everything).grid(row=0, column=2, padx=4)
        ttk.Button(control_bar, text="Open WebUI", command=self.open_webui).grid(row=0, column=3, padx=4)

        links = ttk.LabelFrame(self, text="URLs and quick actions", padding=12)
        links.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        for i in range(1, 5):
            links.columnconfigure(i, weight=1)

        ttk.Label(links, text="Web UI:").grid(row=0, column=0, sticky="w")
        ttk.Entry(links, textvariable=self.web_url_var).grid(row=0, column=1, sticky="ew", padx=(6, 6))
        ttk.Button(links, text="Copy", command=lambda: self.copy_to_clipboard(self.web_url_var.get())).grid(row=0, column=2, sticky="w")
        ttk.Button(links, text="Open", command=self.open_webui).grid(row=0, column=3, sticky="w", padx=(6, 0))

        ttk.Label(links, text="OpenAI-compatible API base:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(links, textvariable=self.api_url_var).grid(row=1, column=1, sticky="ew", padx=(6, 6), pady=(6, 0))
        ttk.Button(links, text="Copy", command=lambda: self.copy_to_clipboard(self.api_url_var.get())).grid(row=1, column=2, sticky="w", pady=(6, 0))

        config = ttk.LabelFrame(self, text="Server, Context & KV Cache settings", padding=10)
        config.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))
        for i in range(9):
            config.columnconfigure(i, weight=1 if i in (1, 4, 7) else 0)

        ttk.Label(config, text="llama-server path").grid(row=0, column=0, sticky="w")
        ttk.Entry(config, textvariable=self.llama_server_path_var).grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 6))
        ttk.Button(config, text="Browse", command=self.pick_llama_server).grid(row=0, column=3, sticky="w")

        ttk.Label(config, text="Models folder").grid(row=0, column=4, sticky="e", padx=(10, 0))
        ttk.Entry(config, textvariable=self.models_dir_var).grid(row=0, column=5, columnspan=2, sticky="ew", padx=(6, 6))
        ttk.Button(config, text="Browse", command=self.pick_models_dir).grid(row=0, column=7, sticky="w")
        ttk.Button(config, text="Open folder", command=self.open_models_dir).grid(row=0, column=8, sticky="w", padx=(6, 0))

        ttk.Label(config, text="Host").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(config, textvariable=self.host_var, width=13).grid(row=1, column=1, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Label(config, text="API Port (Proxy)").grid(row=1, column=2, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.port_var, width=7).grid(row=1, column=3, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Label(config, text="Backend Port").grid(row=1, column=4, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.backend_port_var, width=7).grid(row=1, column=5, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Label(config, text="Sleep idle (s)").grid(row=1, column=6, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.sleep_seconds_var, width=6).grid(row=1, column=7, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Checkbutton(config, text="KV Proxy", variable=self.proxy_enabled_var).grid(row=1, column=8, sticky="w", pady=(6, 0))

        ttk.Label(config, text="Max ctx (0=模型MAX)").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ctx_box = ttk.Frame(config)
        ctx_box.grid(row=2, column=1, columnspan=2, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Combobox(
            ctx_box,
            textvariable=self.ctx_size_var,
            values=("0", "65536", "131072", "262144", "524288", "1048576"),
            width=10,
        ).grid(row=0, column=0)
        ttk.Button(ctx_box, text="MAX", width=4, command=lambda: self.ctx_size_var.set("0")).grid(row=0, column=1, padx=(4, 0))

        ttk.Label(config, text="Max concurrent (-np)").grid(row=2, column=3, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.parallel_slots_var, width=6).grid(row=2, column=4, sticky="w", padx=(6, 6), pady=(6, 0))

        ttk.Label(config, text="KV Type").grid(row=2, column=5, sticky="e", pady=(6, 0))
        ttk.Combobox(
            config,
            textvariable=self.kv_type_var,
            values=("q8_0", "f16", "bf16", "f8_e4m3", "q4_0"),
            width=8,
            state="readonly",
        ).grid(row=2, column=6, sticky="w", padx=(6, 6), pady=(6, 0))

        ttk.Label(config, text="RAM Cache (MB)").grid(row=2, column=7, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.cache_ram_mb_var, width=8).grid(row=2, column=8, sticky="w", padx=(6, 0), pady=(6, 0))

        ttk.Label(config, text="Models max / Poll(s)").grid(row=3, column=0, sticky="w", pady=(6, 0))
        mm_box = ttk.Frame(config)
        mm_box.grid(row=3, column=1, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Entry(mm_box, textvariable=self.models_max_var, width=5).grid(row=0, column=0)
        ttk.Label(mm_box, text="/").grid(row=0, column=1, padx=2)
        ttk.Entry(mm_box, textvariable=self.refresh_seconds_var, width=4).grid(row=0, column=2)

        ttk.Checkbutton(config, text="Unified KV (-kvu)", variable=self.kv_unified_var).grid(row=3, column=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(config, text="Flash Attn (-fa on)", variable=self.flash_attn_var).grid(row=3, column=4, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(config, text="Extra args").grid(row=3, column=6, sticky="e", pady=(6, 0))
        ttk.Entry(config, textvariable=self.extra_args_var).grid(row=3, column=7, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))

        ttk.Label(config, text="KV Save Dir (--slot-save-path)").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(config, textvariable=self.slot_save_dir_var).grid(row=4, column=1, columnspan=6, sticky="ew", padx=(6, 6), pady=(6, 0))
        ttk.Button(config, text="Browse", command=self.pick_slot_save_dir).grid(row=4, column=7, sticky="w", pady=(6, 0))

        ttk.Label(config, text="Speculative (Draft)").grid(row=5, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(
            config,
            textvariable=self.spec_mode_var,
            values=("auto", "dflash2", "mtp", "off"),
            width=10,
            state="readonly",
        ).grid(row=5, column=1, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Label(config, text="Steps (DFlash2 / MTP)").grid(row=5, column=2, sticky="e", pady=(6, 0))
        steps_box = ttk.Frame(config)
        steps_box.grid(row=5, column=3, sticky="w", padx=(6, 6), pady=(6, 0))
        ttk.Entry(steps_box, textvariable=self.dflash2_draft_n_max_var, width=4).grid(row=0, column=0)
        ttk.Label(steps_box, text="/").grid(row=0, column=1, padx=2)
        ttk.Entry(steps_box, textvariable=self.mtp_draft_n_max_var, width=4).grid(row=0, column=2)
        ttk.Checkbutton(config, text="Use external draft GGUF", variable=self.mtp_use_external_draft_var).grid(row=5, column=4, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(config, text="Drafts dir").grid(row=5, column=6, sticky="e", pady=(6, 0))
        draft_box = ttk.Frame(config)
        draft_box.grid(row=5, column=7, columnspan=2, sticky="ew", padx=(6, 0), pady=(6, 0))
        draft_box.columnconfigure(0, weight=1)
        ttk.Entry(draft_box, textvariable=self.mtp_drafts_dir_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(draft_box, text="…", width=3, command=self.pick_mtp_drafts_dir).grid(row=0, column=1, padx=(4, 0))

        ttk.Checkbutton(config, text="Stop server when closing this manager", variable=self.stop_server_on_exit_var).grid(
            row=6, column=0, columnspan=4, sticky="w", pady=(8, 0)
        )
        ttk.Button(config, text="Save settings", command=self.save_config).grid(row=6, column=7, sticky="e", pady=(8, 0))
        ttk.Button(config, text="Apply + refresh", command=self.apply_and_refresh).grid(row=6, column=8, sticky="e", pady=(8, 0))

        ttk.Label(config, textvariable=self.binary_status_var, foreground="#555555").grid(
            row=7, column=0, columnspan=9, sticky="w", pady=(6, 0)
        )

        notebook = ttk.Notebook(self)
        notebook.grid(row=3, column=0, sticky="nsew", padx=12, pady=(0, 8))

        models_frame = ttk.Frame(notebook, padding=10)
        models_frame.rowconfigure(1, weight=1)
        models_frame.columnconfigure(0, weight=1)
        notebook.add(models_frame, text="Models & Native Max Ctx")

        model_toolbar = ttk.Frame(models_frame)
        model_toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(model_toolbar, text="Scan models folder", command=self.refresh_local_models).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(model_toolbar, text="Load selected", command=self.load_selected_model).grid(row=0, column=1, padx=6)
        ttk.Button(model_toolbar, text="Unload selected", command=self.unload_selected_model).grid(row=0, column=2, padx=6)
        ttk.Button(model_toolbar, text="Toggle Spec", command=self.toggle_selected_model_mtp).grid(row=0, column=3, padx=6)
        ttk.Button(model_toolbar, text="Save RAM -> SSD", command=self.save_selected_model_slot_kv).grid(row=0, column=4, padx=6)
        ttk.Button(model_toolbar, text="Copy ID", command=self.copy_selected_model_id).grid(row=0, column=5, padx=6)
        ttk.Label(model_toolbar, textvariable=self.refresh_info_var, foreground="#555555").grid(row=0, column=6, padx=(12, 0), sticky="w")

        columns = ("name", "kind", "max_ctx", "capability", "mtp", "id", "status", "in_memory", "sleep_eta", "main_file", "projector", "path")
        self.models_tree = ttk.Treeview(models_frame, columns=columns, show="headings", selectmode="browse")
        self.models_tree.heading("name", text="Model")
        self.models_tree.heading("kind", text="Type")
        self.models_tree.heading("max_ctx", text="Native Max Ctx")
        self.models_tree.heading("capability", text="Capability")
        self.models_tree.heading("mtp", text="Speculative")
        self.models_tree.heading("id", text="Model ID")
        self.models_tree.heading("status", text="Status")
        self.models_tree.heading("in_memory", text="In memory")
        self.models_tree.heading("sleep_eta", text="Sleep ETA")
        self.models_tree.heading("main_file", text="Main GGUF")
        self.models_tree.heading("projector", text="Projector")
        self.models_tree.heading("path", text="Path")
        self.models_tree.column("name", width=190, anchor="w")
        self.models_tree.column("kind", width=68, anchor="center")
        self.models_tree.column("max_ctx", width=95, anchor="center")
        self.models_tree.column("capability", width=115, anchor="center")
        self.models_tree.column("mtp", width=185, anchor="w")
        self.models_tree.column("id", width=180, anchor="w")
        self.models_tree.column("status", width=100, anchor="center")
        self.models_tree.column("in_memory", width=75, anchor="center")
        self.models_tree.column("sleep_eta", width=95, anchor="center")
        self.models_tree.column("main_file", width=230, anchor="w")
        self.models_tree.column("projector", width=140, anchor="w")
        self.models_tree.column("path", width=360, anchor="w")
        self.models_tree.grid(row=1, column=0, sticky="nsew")

        tree_scroll_y = ttk.Scrollbar(models_frame, orient="vertical", command=self.models_tree.yview)
        tree_scroll_y.grid(row=1, column=1, sticky="ns")
        self.models_tree.configure(yscrollcommand=tree_scroll_y.set)

        kv_frame = ttk.Frame(notebook, padding=10)
        kv_frame.rowconfigure(1, weight=1)
        kv_frame.columnconfigure(0, weight=1)
        notebook.add(kv_frame, text="KV Cache Sessions (落盘与读取)")

        kv_bar = ttk.Frame(kv_frame)
        kv_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(kv_bar, text="Save RAM -> SSD", command=self.kv_save_selected_or_hot).grid(row=0, column=0, padx=(0, 5))
        ttk.Button(kv_bar, text="Load SSD -> RAM", command=self.kv_restore_selected).grid(row=0, column=1, padx=5)
        ttk.Button(kv_bar, text="Rename", command=self.kv_rename_selected).grid(row=0, column=2, padx=5)
        ttk.Button(kv_bar, text="Delete", command=self.kv_delete_selected).grid(row=0, column=3, padx=5)
        ttk.Button(kv_bar, text="Clear RAM-only", command=self.kv_clear_ram_only).grid(row=0, column=4, padx=5)
        ttk.Checkbutton(kv_bar, text="Auto-save SSD", variable=self.kv_auto_persist_var, command=self.save_config).grid(row=0, column=5, padx=(10, 5))
        ttk.Label(kv_bar, text="RAM TTL:").grid(row=0, column=6, padx=(8, 2))
        ttk.Entry(kv_bar, textvariable=self.kv_ttl_minutes_var, width=5).grid(row=0, column=7)
        ttk.Combobox(kv_bar, textvariable=self.kv_ttl_mode_var, values=("minutes", "hours", "never"), width=8, state="readonly").grid(row=0, column=8, padx=(4, 6))
        ttk.Button(kv_bar, text="Refresh", command=self.refresh_kv_sessions).grid(row=0, column=9, padx=4)
        ttk.Label(kv_bar, textvariable=self.kv_info_var, foreground="#555555").grid(row=0, column=10, padx=(10, 0), sticky="w")

        kv_cols = ("model", "name", "first_msg", "last_msg", "tokens", "ssd_size", "state", "updated")
        self.kv_tree = ttk.Treeview(kv_frame, columns=kv_cols, show="headings", selectmode="extended")
        self.kv_tree.heading("model", text="Model")
        self.kv_tree.heading("name", text="Name (命名)")
        self.kv_tree.heading("first_msg", text="First Message (首句)")
        self.kv_tree.heading("last_msg", text="Last Message (尾句)")
        self.kv_tree.heading("tokens", text="Tokens (Hit)")
        self.kv_tree.heading("ssd_size", text="SSD Snapshot")
        self.kv_tree.heading("state", text="State")
        self.kv_tree.heading("updated", text="Last Active")
        self.kv_tree.column("model", width=175, minwidth=110, stretch=False, anchor="w")
        self.kv_tree.column("name", width=110, minwidth=75, stretch=False, anchor="w")
        self.kv_tree.column("first_msg", width=200, minwidth=120, stretch=True, anchor="w")
        self.kv_tree.column("last_msg", width=200, minwidth=120, stretch=True, anchor="w")
        self.kv_tree.column("tokens", width=115, minwidth=95, stretch=False, anchor="center")
        self.kv_tree.column("ssd_size", width=90, minwidth=80, stretch=False, anchor="center")
        self.kv_tree.column("state", width=95, minwidth=80, stretch=False, anchor="center")
        self.kv_tree.column("updated", width=80, minwidth=70, stretch=False, anchor="center")
        self.kv_tree.bind("<Command-a>", self._kv_select_all)
        self.kv_tree.bind("<Control-a>", self._kv_select_all)
        self.kv_tree.grid(row=1, column=0, sticky="nsew")

        kv_scroll = ttk.Scrollbar(kv_frame, orient="vertical", command=self.kv_tree.yview)
        kv_scroll.grid(row=1, column=1, sticky="ns")
        self.kv_tree.configure(yscrollcommand=kv_scroll.set)

        log_frame = ttk.LabelFrame(self, text="Logs", padding=10)
        log_frame.grid(row=4, column=0, sticky="nsew", padx=12, pady=(0, 12))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, wrap="word", height=8)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.insert(
            "1.0",
            "This manager runs llama-server (backend) + optional :8080 Per-Session KV Proxy.\n"
            "Use 'Max ctx = 0' for each model's native max context, or set explicit limits + concurrency (-np).\n",
        )
        self.log_text.configure(state="disabled")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=log_scroll.set)

        self.update_binary_status()
        self.update_url_labels()

    # ------------------------ helpers ------------------------
    def append_log(self, message: str) -> None:
        self.log_queue.put(message)

    def flush_log_queue(self) -> None:
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            timestamp = time.strftime("%H:%M:%S")
            self.log_text.configure(state="normal")
            self.log_text.insert("end", f"[{timestamp}] {message}\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def update_binary_status(self) -> None:
        binary = self.llama_server_path_var.get().strip() or "llama-server"
        resolved = shutil.which(binary) if not os.path.isabs(binary) else (binary if os.path.exists(binary) else None)
        if resolved:
            self.binary_status_var.set(
                f"Using llama-server binary: {resolved} (Homebrew/macOS builds use Metal by default on Apple Silicon.)"
            )
        else:
            self.binary_status_var.set(f"llama-server not found right now: {binary}")

    def update_status_badge(self, running: bool, detail: str = "") -> None:
        if running:
            self.status_text_var.set("Running" + (f" — {detail}" if detail else ""))
            self.status_badge.configure(bg="#166534")
            self.server_running = True
        else:
            self.status_text_var.set("Stopped" + (f" — {detail}" if detail else ""))
            self.status_badge.configure(bg="#9b1c1c")
            self.server_running = False

    def update_url_labels(self) -> None:
        host = self.host_var.get().strip() or "127.0.0.1"
        port = self.port_var.get().strip() or "8080"
        localhost_url = f"http://localhost:{port}"
        if host not in {"127.0.0.1", "localhost"}:
            localhost_url = f"http://{host}:{port}"
        self.web_url_var.set(localhost_url)
        self.api_url_var.set(localhost_url.rstrip("/") + "/v1")

    def copy_to_clipboard(self, text: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)
        self.append_log(f"Copied to clipboard: {text}")

    def open_webui(self) -> None:
        self.update_url_labels()
        webbrowser.open(self.web_url_var.get())

    def open_models_dir(self) -> None:
        path = Path(os.path.expanduser(self.models_dir_var.get().strip() or "~/models"))
        path.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["open", str(path)])

    def pick_models_dir(self) -> None:
        folder = filedialog.askdirectory(initialdir=os.path.expanduser(self.models_dir_var.get() or "~/models"))
        if folder:
            self.models_dir_var.set(folder)
            self.update_url_labels()
            self.update_binary_status()
            self.refresh_local_models()

    def pick_llama_server(self) -> None:
        file_path = filedialog.askopenfilename(initialdir="/opt/homebrew/bin")
        if file_path:
            self.llama_server_path_var.set(file_path)
            self.update_binary_status()

    def pick_mtp_drafts_dir(self) -> None:
        initial = os.path.expanduser(self.mtp_drafts_dir_var.get() or "~/models_drafts")
        if not os.path.exists(initial):
            initial = os.path.expanduser("~")
        folder = filedialog.askdirectory(initialdir=initial)
        if folder:
            self.mtp_drafts_dir_var.set(folder)
            self.refresh_local_models()

    def pick_slot_save_dir(self) -> None:
        initial = os.path.expanduser(self.slot_save_dir_var.get() or "~/.llama_kv_cache")
        if not os.path.exists(initial):
            initial = os.path.expanduser("~")
        folder = filedialog.askdirectory(initialdir=initial)
        if folder:
            self.slot_save_dir_var.set(folder)
            self.sync_kv_policy()

    def format_seconds(self, value: float | int) -> str:
        if value < 0:
            return "≈ due"
        seconds = int(value)
        mm, ss = divmod(seconds, 60)
        hh, mm = divmod(mm, 60)
        if hh:
            return f"≈ {hh:02d}:{mm:02d}:{ss:02d}"
        return f"≈ {mm:02d}:{ss:02d}"

    def normalize_path(self, value: str) -> str:
        if not value:
            return ""
        try:
            return str(Path(value).expanduser().resolve())
        except Exception:
            return os.path.abspath(os.path.expanduser(value))

    def capability_from_server_entry(self, entry: dict[str, Any]) -> str:
        modalities = entry.get("modalities")
        if isinstance(modalities, dict) and modalities.get("vision"):
            return "multimodal"
        if isinstance(modalities, list) and any(str(x).lower() == "vision" for x in modalities):
            return "multimodal"
        capabilities = entry.get("capabilities")
        if isinstance(capabilities, dict) and capabilities.get("multimodal"):
            return "multimodal"
        if isinstance(capabilities, list) and any("multimodal" in str(x).lower() or "vision" in str(x).lower() for x in capabilities):
            return "multimodal"
        if bool(entry.get("multimodal")):
            return "multimodal"
        return "text"

    def build_candidate_keys(self, *, model_id: str, path: str, display_name: str, main_file: str = "") -> set[str]:
        keys = {model_id.lower(), display_name.lower()}
        norm = self.normalize_path(path)
        if norm:
            keys.add(norm.lower())
            keys.add(Path(norm).name.lower())
            keys.add(Path(norm).stem.lower())
        if main_file:
            keys.add(main_file.lower())
            keys.add(Path(main_file).stem.lower())
        return {k for k in keys if k}

    # ------------------------ process control ------------------------
    def validate_before_start(self) -> bool:
        try:
            self.pull_form_into_config()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Invalid settings: {exc}")
            return False

        cfg = self.config_data
        binary = cfg["llama_server_path"]
        resolved = shutil.which(binary) if not os.path.isabs(binary) else (binary if os.path.exists(binary) else None)
        if not resolved:
            messagebox.showerror(APP_NAME, f"llama-server was not found: {binary}")
            return False

        models_dir = Path(cfg["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)

        extra_args = cfg["extra_args"]
        disallowed_tokens = {
            "-m",
            "--model",
            "--hf-repo",
            "-hf",
            "--mmproj",
            "--models-preset",
            "-c",
            "--ctx-size",
            "-np",
            "--parallel",
            "-kvu",
            "--kv-unified",
            "-no-kvu",
            "--no-kv-unified",
            "-fa",
            "--flash-attn",
            "-ctk",
            "--cache-type-k",
            "-ctv",
            "--cache-type-v",
            "-cram",
            "--cache-ram",
            "--slot-save-path",
        }
        try:
            extra_tokens = shlex.split(extra_args)
        except ValueError as exc:
            messagebox.showerror(APP_NAME, f"Could not parse extra args: {exc}")
            return False
        if any(token in disallowed_tokens for token in extra_tokens):
            messagebox.showerror(
                APP_NAME,
                "Context/parallel/KV/slot-save/model/preset flags are managed by the UI fields above. Remove them from Extra args.",
            )
            return False
        self.llama_server_path_var.set(resolved)
        self.update_binary_status()
        self.save_config()
        return True

    def is_mtp_capable_name(self, *names: str) -> bool:
        combined = " ".join(n.lower() for n in names if n)
        return any(tag in combined for tag in ("qwen4", "qwen-4", "qwen_4"))

    def draft_family_tokens(self, stem: str) -> list[str]:
        cleaned = stem.lower()
        for prefix in ("dflash2-", "dflash2_", "dflash-", "dflash_", "mtp-", "mtp_"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                break
        quant_markers = ("-ud-", "-q2_", "-q3_", "-q4_", "-q5_", "-q6_", "-q8_", "-iq", "-bf16", "-f16", "-f32")
        for marker in quant_markers:
            idx = cleaned.find(marker)
            if idx > 0:
                cleaned = cleaned[:idx]
                break
        return [tok for tok in cleaned.replace("_", "-").split("-") if tok]

    def find_matching_draft_file(self, model_id: str, display_name: str = "", *, kind: str = "mtp") -> Path | None:
        if not bool(self.config_data.get("mtp_use_external_draft", True)):
            return None
        drafts_dir_raw = str(self.config_data.get("mtp_drafts_dir") or "~/models_drafts")
        drafts_dir = Path(os.path.expanduser(drafts_dir_raw))
        if not drafts_dir.is_dir():
            return None

        target_norm = f"{model_id} {display_name}".lower().replace("_", "-")
        candidates: list[Path] = []
        for pattern in ("*.gguf", "*/*.gguf"):
            candidates.extend(drafts_dir.glob(pattern))
        best_match: tuple[int, Path] | None = None
        for candidate in sorted(candidates, key=lambda p: p.name.lower()):
            if not candidate.is_file():
                continue
            cname = candidate.name.lower()
            if kind == "dflash2":
                if not cname.startswith("dflash"):
                    continue
            else:
                if not cname.startswith("mtp"):
                    continue
            if Path(str(candidate) + ".aria2").exists():
                continue
            try:
                if candidate.stat().st_size < 1024 * 1024:
                    continue
            except OSError:
                continue
            tokens = self.draft_family_tokens(candidate.stem)
            if tokens and all(tok in target_norm for tok in tokens):
                if best_match is None or len(tokens) > best_match[0]:
                    best_match = (len(tokens), candidate)
        return best_match[1] if best_match is not None else None

    def resolve_speculative_settings(self, model_id: str, display_name: str = "") -> tuple[bool, str, Path | None, str]:
        overrides = self.config_data.get("mtp_overrides") or {}
        if not isinstance(overrides, dict):
            overrides = {}
        key = model_id.lower()
        override = str(overrides.get(key) or overrides.get(display_name.lower()) or "auto").lower()
        if override == "off":
            return False, "", None, "off (manual)"

        global_mode = str(self.config_data.get("spec_mode") or "").strip().lower()
        if global_mode not in {"auto", "dflash2", "mtp", "off"}:
            global_mode = "auto" if bool(self.config_data.get("mtp_enabled", True)) else "off"

        if override == "auto":
            if global_mode == "off":
                return False, "", None, "disabled"
            mode = global_mode
            prefix = "auto"
        else:
            mode = "mtp" if override == "on" else override
            prefix = mode

        mtp_n = max(1, int(self.config_data.get("mtp_draft_n_max", 2)))
        dflash2_n = max(1, int(self.config_data.get("dflash2_draft_n_max", 3)))
        if mode in {"auto", "dflash2"}:
            dflash_file = self.find_matching_draft_file(model_id, display_name, kind="dflash2")
            if dflash_file is not None:
                return True, "draft-dflash2", dflash_file, f"{prefix} (DFlash2 n={dflash2_n} +{dflash_file.name})"
            if mode == "dflash2":
                return False, "", None, "off (no dflash2)" if override != "auto" else "—"

        mtp_file = self.find_matching_draft_file(model_id, display_name, kind="mtp")
        if mtp_file is not None:
            return True, "draft-mtp", mtp_file, f"{prefix} (MTP n={mtp_n} +{mtp_file.name})"
        if self.is_mtp_capable_name(model_id, display_name) or override in {"mtp", "on"}:
            return True, "draft-mtp", None, f"{prefix} (MTP n={mtp_n} built-in)"
        return False, "", None, "—"

    def resolve_mtp_settings(self, model_id: str, display_name: str = "") -> tuple[bool, Path | None, str]:
        enabled, _spec_type, draft_file, label = self.resolve_speculative_settings(model_id, display_name)
        return enabled, draft_file, label

    def generate_models_preset_ini(self) -> Path | None:
        bundles = self.scan_local_models()
        mtp_n = max(1, int(self.config_data.get("mtp_draft_n_max", 2)))
        dflash2_n = max(1, int(self.config_data.get("dflash2_draft_n_max", 3)))
        sections: list[str] = []
        for bundle in bundles:
            enabled, spec_type, draft_file, _ = self.resolve_speculative_settings(bundle.model_id_guess, bundle.display_name)
            if not enabled:
                continue
            n_for_model = dflash2_n if spec_type == "draft-dflash2" else mtp_n
            lines = [
                f"[{bundle.model_id_guess}]",
                f"spec-type = {spec_type}",
                f"spec-draft-n-max = {n_for_model}",
            ]
            if draft_file:
                lines.append("spec-draft-ngl = all")
                lines.append(f"spec-draft-model = {draft_file}")
            sections.append("\n".join(lines))

        if not sections:
            if PRESET_PATH.exists():
                try:
                    PRESET_PATH.unlink()
                except OSError:
                    pass
            return None

        content = "# Auto-generated by Llama.cpp Server Manager\n\n" + "\n\n".join(sections) + "\n"
        PRESET_PATH.write_text(content, encoding="utf-8")
        return PRESET_PATH

    def mtp_label_from_server_args(self, args: list[Any], fallback_label: str) -> str:
        tokens = [str(t) for t in args]
        spec_type = ""
        n_max = ""
        draft_model = ""
        for idx, tok in enumerate(tokens):
            if tok == "--spec-type" and idx + 1 < len(tokens):
                spec_type = tokens[idx + 1]
            elif tok == "--spec-draft-n-max" and idx + 1 < len(tokens):
                n_max = tokens[idx + 1]
            elif tok in {"--model-draft", "--spec-draft-model", "-md"} and idx + 1 < len(tokens):
                draft_model = Path(tokens[idx + 1]).name
        if spec_type == "draft-dflash2":
            suffix = f"n={n_max}" if n_max else "active"
            if draft_model:
                return f"DFlash2 ON ({suffix} +{draft_model})"
            return f"DFlash2 ON ({suffix})"
        if spec_type == "draft-mtp":
            suffix = f"n={n_max}" if n_max else "active"
            if draft_model:
                return f"MTP ON ({suffix} +{draft_model})"
            return f"MTP ON ({suffix} built-in)"
        return fallback_label

    def build_server_command(self) -> list[str]:
        cfg = self.config_data
        preset_path = self.generate_models_preset_ini()
        listen_port = int(cfg["backend_port"]) if cfg.get("proxy_enabled", True) else int(cfg["port"])
        slot_dir = Path(os.path.expanduser(str(cfg.get("slot_save_dir") or "~/.llama_kv_cache")))
        slot_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            cfg["llama_server_path"],
            "--host",
            str(cfg["host"]),
            "--port",
            str(listen_port),
            "--models-dir",
            str(cfg["models_dir"]),
            "--sleep-idle-seconds",
            str(cfg["sleep_idle_seconds"]),
            "--models-max",
            str(cfg["models_max"]),
            "--ctx-size",
            str(int(cfg.get("ctx_size", 262144))),
            "--parallel",
            str(max(1, int(cfg.get("parallel_slots", 2)))),
            "--cache-ram",
            str(int(cfg.get("cache_ram_mb", 32768))),
            "--slot-save-path",
            str(slot_dir),
        ]
        if bool(cfg.get("kv_unified", True)):
            cmd.append("--kv-unified")
        if bool(cfg.get("flash_attn", True)):
            cmd.extend(["--flash-attn", "on"])
        kv_type = str(cfg.get("kv_type") or "q8_0").strip()
        if kv_type:
            cmd.extend(["--cache-type-k", kv_type, "--cache-type-v", kv_type])
        if preset_path is not None:
            cmd.extend(["--models-preset", str(preset_path)])
        extra = cfg["extra_args"].strip()
        if extra:
            cmd.extend(shlex.split(extra))
        return cmd

    def start_server(self) -> None:
        if self.process and self.process.poll() is None:
            messagebox.showinfo(APP_NAME, "Server is already running.")
            return
        if not self.validate_before_start():
            return

        cfg = self.config_data
        cmd = self.build_server_command()
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        try:
            if bool(cfg.get("proxy_enabled", True)):
                self.kv_proxy.start(
                    host=str(cfg["host"]),
                    port=int(cfg["port"]),
                    backend_host=str(cfg["host"]),
                    backend_port=int(cfg["backend_port"]),
                )
            else:
                self.kv_proxy.stop()
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            self.process_started_by_app = True
            self.append_log("Starting server: " + " ".join(shlex.quote(part) for part in cmd))
            mode_tag = f"proxy :{cfg['port']} -> :{cfg['backend_port']}" if cfg.get("proxy_enabled", True) else f"port {cfg['port']}"
            self.update_status_badge(True, mode_tag)
            self.start_log_reader()
            self.after(1200, self.refresh_everything)
        except Exception as exc:
            self.kv_proxy.stop()
            self.process = None
            self.process_started_by_app = False
            self.update_status_badge(False, "failed to start")
            messagebox.showerror(APP_NAME, f"Could not start llama-server:\n{exc}")

    def start_log_reader(self) -> None:
        if not self.process or not self.process.stdout:
            return

        def worker() -> None:
            assert self.process and self.process.stdout
            for line in self.process.stdout:
                cleaned = line.rstrip()
                if cleaned:
                    self.append_log(cleaned)
            self.append_log("Server process output ended.")

        threading.Thread(target=worker, daemon=True).start()

    def stop_server(self) -> None:
        self.kv_proxy.stop()
        if not self.process or self.process.poll() is not None:
            self.update_status_badge(False)
            self.append_log("Stop requested, but no managed llama-server process is running.")
            return

        self.append_log("Stopping server...")
        try:
            self.process.terminate()
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.append_log("Server did not exit in time; killing it.")
            self.process.kill()
            self.process.wait(timeout=5)
        except Exception as exc:
            self.append_log(f"Error while stopping server: {exc}")
        finally:
            self.process = None
            self.process_started_by_app = False
            self.update_status_badge(False)
            self.refresh_everything()

    def check_process_health(self) -> None:
        if self.process and self.process.poll() is not None:
            code = self.process.returncode
            self.append_log(f"Managed server exited with code {code}.")
            self.process = None
            self.process_started_by_app = False
            self.update_status_badge(False, f"exit {code}")

    # ------------------------ local model scan ------------------------
    def cached_gguf_max_ctx(self, gguf_path: Path) -> int | None:
        key = str(gguf_path)
        if key not in self.gguf_ctx_cache:
            self.gguf_ctx_cache[key] = read_gguf_context_length(gguf_path)
        return self.gguf_ctx_cache[key]

    def scan_local_models(self) -> list[LocalModelBundle]:
        models_dir = Path(os.path.expanduser(self.models_dir_var.get().strip() or "~/models"))
        models_dir.mkdir(parents=True, exist_ok=True)
        bundles: list[LocalModelBundle] = []

        for child in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith(".") or child.name.startswith("_"):
                continue
            if child.is_file() and child.suffix.lower() == ".gguf":
                low_name = child.name.lower()
                if low_name.startswith("mmproj") or low_name.startswith("mtp") or low_name.startswith("dflash"):
                    continue
                if Path(str(child) + ".aria2").exists():
                    continue
                display_name = child.stem
                model_id_guess = child.stem
                _, _, mtp_local = self.resolve_mtp_settings(model_id_guess, display_name)
                bundle = LocalModelBundle(
                    display_name=display_name,
                    model_id_guess=model_id_guess,
                    entry_type="single",
                    bundle_path=str(child),
                    main_file=child.name,
                    projector_file="",
                    capability_local="text",
                    mtp_local=mtp_local,
                    max_ctx=self.cached_gguf_max_ctx(child),
                )
                bundle.candidate_keys = self.build_candidate_keys(
                    model_id=model_id_guess,
                    path=str(child),
                    display_name=display_name,
                    main_file=child.name,
                )
                bundles.append(bundle)
                continue

            if child.is_dir():
                ggufs = sorted([p for p in child.glob("*.gguf") if p.is_file()], key=lambda p: p.name.lower())
                if not ggufs:
                    continue
                projector_files = [p for p in ggufs if p.name.lower().startswith("mmproj")]
                main_files = [
                    p
                    for p in ggufs
                    if not p.name.lower().startswith("mmproj") and not p.name.lower().startswith("mtp") and not p.name.lower().startswith("dflash")
                ]
                if not main_files:
                    continue

                main_file = main_files[0]
                display_name = main_file.stem
                model_id_guess = child.name
                projector_name = projector_files[0].name if projector_files else ""
                capability_local = "multimodal-ready" if projector_files else "text"
                _, _, mtp_local = self.resolve_mtp_settings(model_id_guess, display_name)
                bundle = LocalModelBundle(
                    display_name=display_name,
                    model_id_guess=model_id_guess,
                    entry_type="bundle",
                    bundle_path=str(child),
                    main_file=main_file.name,
                    projector_file=projector_name,
                    capability_local=capability_local,
                    mtp_local=mtp_local,
                    max_ctx=self.cached_gguf_max_ctx(main_file),
                )
                bundle.candidate_keys = self.build_candidate_keys(
                    model_id=model_id_guess,
                    path=str(child),
                    display_name=display_name,
                    main_file=main_file.name,
                )
                bundles.append(bundle)

        return bundles

    def refresh_local_models(self) -> None:
        local_bundles = self.scan_local_models()
        local_entries = [
            ModelRow(
                display_name=b.display_name,
                model_id=b.model_id_guess,
                status="server off",
                loaded=False,
                approx_sleep_eta="—",
                path=b.bundle_path,
                in_cache="no",
                entry_type=b.entry_type,
                capability=b.capability_local,
                mtp_status=b.mtp_local,
                main_file=b.main_file,
                projector_file=b.projector_file,
                max_ctx_str=format_ctx_short(b.max_ctx),
            )
            for b in local_bundles
        ]
        self.render_models(local_entries)
        self.refresh_info_var.set(
            f"Local scan: {len(local_entries)} entries found. Single-file GGUF stays at root; multimodal bundle = subfolder with main model + mmproj*."
        )

    def render_models(self, rows: list[ModelRow]) -> None:
        selected = self.get_selected_model_id()
        self.models_tree.delete(*self.models_tree.get_children())
        self.current_rows = rows
        self.current_rows_by_iid = {}
        selected_item = None
        for idx, row in enumerate(rows):
            item = self.models_tree.insert(
                "",
                "end",
                iid=f"row-{idx}",
                values=(
                    row.display_name,
                    row.entry_type,
                    row.max_ctx_str,
                    row.capability,
                    row.mtp_status,
                    row.model_id,
                    row.status,
                    "yes" if row.loaded else "no",
                    row.approx_sleep_eta,
                    row.main_file,
                    row.projector_file or "—",
                    row.path,
                ),
            )
            self.current_rows_by_iid[item] = row
            if selected and row.model_id == selected:
                selected_item = item
        if selected_item:
            self.models_tree.selection_set(selected_item)

    # ------------------------ http ------------------------
    def server_base_url(self) -> str:
        host = self.host_var.get().strip() or "127.0.0.1"
        port = self.port_var.get().strip() or "8080"
        return f"http://{host}:{port}"

    def backend_base_url(self) -> str:
        host = self.host_var.get().strip() or "127.0.0.1"
        if self.process and self.process.poll() is None and bool(self.proxy_enabled_var.get()):
            bport = self.backend_port_var.get().strip() or "8089"
            return f"http://{host}:{bport}"
        return self.server_base_url()

    def http_get_json(self, path: str) -> dict[str, Any]:
        url = self.backend_base_url().rstrip("/") + path
        req = urllib.request.Request(url=url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def format_http_error(self, exc: Exception) -> str:
        if isinstance(exc, urllib.error.HTTPError):
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            if body:
                return f"HTTP {exc.code}: {body}"
            return f"HTTP {exc.code}: {exc.reason}"
        return str(exc)

    def http_post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.backend_base_url().rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url=url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = self.format_http_error(exc)
            self.append_log(f"POST {path} failed for payload={payload}: {detail}")
            raise RuntimeError(detail) from exc

    def resolve_server_model_id(self, row: ModelRow) -> str:
        payload = self.http_get_json("/models")
        candidates = self.build_candidate_keys(
            model_id=row.model_id,
            path=row.path,
            display_name=row.display_name,
            main_file=row.main_file,
        )
        normalized_row_path = self.normalize_path(row.path)

        for entry in payload.get("data", []):
            model_id = str(entry.get("id", ""))
            status_obj = entry.get("status") or {}
            args = status_obj.get("args") or []
            model_path = ""
            try:
                for idx, token in enumerate(args):
                    if token == "--model" and idx + 1 < len(args):
                        model_path = str(args[idx + 1])
                        break
            except Exception:
                model_path = ""

            display_name = Path(model_path).stem if model_path.endswith(".gguf") else (Path(model_path).name or model_id)
            entry_keys = self.build_candidate_keys(
                model_id=model_id,
                path=model_path,
                display_name=display_name,
                main_file=Path(model_path).name if model_path else "",
            )
            if candidates & entry_keys:
                return model_id

            if normalized_row_path and model_path:
                model_parent = self.normalize_path(str(Path(model_path).parent))
                if normalized_row_path == model_parent or normalized_row_path == self.normalize_path(model_path):
                    return model_id

        return row.model_id

    def fetch_models_from_server(self) -> list[ModelRow]:
        payload = self.http_get_json("/models")
        local_bundles = self.scan_local_models()
        now = time.time()
        rows: list[ModelRow] = []
        sleep_seconds = max(0, int(self.sleep_seconds_var.get().strip() or "0"))

        local_by_key: dict[str, LocalModelBundle] = {}
        unmatched_locals: list[LocalModelBundle] = local_bundles[:]
        matched_local_paths: set[str] = set()
        for bundle in local_bundles:
            for key in bundle.candidate_keys:
                local_by_key[key] = bundle

        for entry in payload.get("data", []):
            model_id = str(entry.get("id", ""))
            path = str(entry.get("path", ""))
            in_cache = "yes" if bool(entry.get("in_cache", False)) else "no"
            status_obj = entry.get("status") or {}
            status = str(status_obj.get("value", "unknown"))

            previous = self.last_status_by_model.get(model_id)
            if status == "loaded" and previous != "loaded":
                self.model_loaded_since[model_id] = now
            elif status == "loading":
                self.model_loaded_since.setdefault(model_id, now)
            elif status in {"sleeping", "unloaded"}:
                self.model_loaded_since.pop(model_id, None)
            self.last_status_by_model[model_id] = status

            if status == "loaded" and sleep_seconds > 0 and model_id in self.model_loaded_since:
                eta = self.format_seconds(sleep_seconds - (now - self.model_loaded_since[model_id]))
            elif status == "sleeping":
                eta = "sleeping"
            elif sleep_seconds <= 0:
                eta = "disabled"
            else:
                eta = "—"

            capability_server = self.capability_from_server_entry(entry)
            display_name = Path(path).stem if path.endswith(".gguf") else (Path(path).name or model_id)
            main_file = Path(path).name if path else ""
            server_keys = self.build_candidate_keys(model_id=model_id, path=path, display_name=display_name, main_file=main_file)
            matched_bundle: LocalModelBundle | None = None
            for key in server_keys:
                if key in local_by_key:
                    matched_bundle = local_by_key[key]
                    break

            if matched_bundle:
                matched_local_paths.add(self.normalize_path(matched_bundle.bundle_path))
                display_name = matched_bundle.display_name
                entry_type = matched_bundle.entry_type
                capability = capability_server if capability_server == "multimodal" else matched_bundle.capability_local
                bundle_path = matched_bundle.bundle_path
                main_file = matched_bundle.main_file
                projector_file = matched_bundle.projector_file
                fallback_mtp = matched_bundle.mtp_local
                max_ctx_val = entry.get("context_length") or matched_bundle.max_ctx
            else:
                entry_type = "server"
                capability = capability_server
                bundle_path = path
                projector_file = ""
                _, _, fallback_mtp = self.resolve_mtp_settings(model_id, display_name)
                max_ctx_val = entry.get("context_length")

            mtp_status = self.mtp_label_from_server_args(status_obj.get("args") or [], fallback_mtp)

            rows.append(
                ModelRow(
                    display_name=display_name,
                    model_id=model_id,
                    status=status,
                    loaded=status in {"loaded", "loading"},
                    approx_sleep_eta=eta,
                    path=bundle_path,
                    in_cache=in_cache,
                    entry_type=entry_type,
                    capability=capability,
                    mtp_status=mtp_status,
                    main_file=main_file,
                    projector_file=projector_file,
                    max_ctx_str=format_ctx_short(int(max_ctx_val)) if max_ctx_val else "—",
                    restart_needed=False,
                )
            )

        seen_ids = {row.model_id.lower() for row in rows}
        if self.process and self.process.poll() is None:
            for bundle in local_bundles:
                if self.normalize_path(bundle.bundle_path) in matched_local_paths:
                    continue
                if bundle.model_id_guess.lower() in seen_ids:
                    continue
                rows.append(
                    ModelRow(
                        display_name=bundle.display_name,
                        model_id=bundle.model_id_guess,
                        status="restart needed",
                        loaded=False,
                        approx_sleep_eta="—",
                        path=bundle.bundle_path,
                        in_cache="no",
                        entry_type=bundle.entry_type,
                        capability=bundle.capability_local,
                        mtp_status=bundle.mtp_local,
                        main_file=bundle.main_file,
                        projector_file=bundle.projector_file,
                        max_ctx_str=format_ctx_short(bundle.max_ctx),
                        restart_needed=True,
                    )
                )
        else:
            for bundle in local_bundles:
                if bundle.model_id_guess.lower() in seen_ids:
                    continue
                rows.append(
                    ModelRow(
                        display_name=bundle.display_name,
                        model_id=bundle.model_id_guess,
                        status="server off",
                        loaded=False,
                        approx_sleep_eta="—",
                        path=bundle.bundle_path,
                        in_cache="no",
                        entry_type=bundle.entry_type,
                        capability=bundle.capability_local,
                        mtp_status=bundle.mtp_local,
                        main_file=bundle.main_file,
                        projector_file=bundle.projector_file,
                        max_ctx_str=format_ctx_short(bundle.max_ctx),
                        restart_needed=False,
                    )
                )

        rows.sort(key=lambda r: (r.display_name.lower(), r.model_id.lower(), r.path.lower()))
        return rows

    # ------------------------ refresh/poll ------------------------
    def refresh_everything(self) -> None:
        self.update_url_labels()
        self.update_binary_status()
        self.check_process_health()
        self.flush_log_queue()
        self.kv_store.reap_expired()
        self.refresh_kv_sessions()

        try:
            rows = self.fetch_models_from_server()
            if self.process and self.process.poll() is None and bool(self.proxy_enabled_var.get()):
                detail = f"proxy :{self.port_var.get().strip() or '8080'} -> :{self.backend_port_var.get().strip() or '8089'}"
            else:
                detail = f"port {self.port_var.get().strip() or '8080'}"
            self.update_status_badge(True, detail)
            self.render_models(rows)
            count_loaded = sum(1 for r in rows if r.loaded)
            count_mm = sum(1 for r in rows if "multimodal" in r.capability)
            self.refresh_info_var.set(
                f"Server live. {len(rows)} rows, {count_loaded} loaded, {count_mm} multimodal. Poll={self.refresh_seconds_var.get().strip() or '3'}s."
            )
            self.last_refresh_error = ""
        except urllib.error.URLError as exc:
            if self.process and self.process.poll() is None:
                self.update_status_badge(True, f"starting on port {self.port_var.get().strip() or '8080'}")
                self.refresh_info_var.set(f"Waiting for server on {self.backend_base_url()} ({exc.reason}).")
            else:
                self.update_status_badge(False)
                self.refresh_local_models()
                self.refresh_info_var.set(f"Server not reachable on {self.backend_base_url()}. Showing local scan only.")
            self.last_refresh_error = str(exc)
        except Exception as exc:
            self.append_log(f"Refresh error: {exc}")
            if self.process and self.process.poll() is None:
                self.update_status_badge(True, f"port {self.port_var.get().strip() or '8080'}")
            else:
                self.update_status_badge(False)
                self.refresh_local_models()
            self.refresh_info_var.set(f"Refresh error: {exc}")
            self.last_refresh_error = str(exc)

    def schedule_polling(self) -> None:
        self.refresh_everything()
        refresh_ms = max(1000, int((self.config_data.get("refresh_seconds", 3)) * 1000))
        self.after(refresh_ms, self.schedule_polling)

    def apply_and_refresh(self) -> None:
        try:
            self.save_config()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not save config: {exc}")
            return
        self.refresh_everything()

    # ------------------------ model actions ------------------------
    def selected_row(self) -> ModelRow | None:
        selection = self.models_tree.selection()
        if not selection:
            return None
        return self.current_rows_by_iid.get(selection[0])

    def get_selected_model_id(self) -> str | None:
        row = self.selected_row()
        return row.model_id if row else None

    def copy_selected_model_id(self) -> None:
        model_id = self.get_selected_model_id()
        if not model_id:
            messagebox.showinfo(APP_NAME, "Select a model first.")
            return
        self.copy_to_clipboard(model_id)

    def toggle_selected_model_mtp(self) -> None:
        row = self.selected_row()
        if not row:
            messagebox.showinfo(APP_NAME, "Select a model first.")
            return
        overrides = self.config_data.setdefault("mtp_overrides", {})
        if not isinstance(overrides, dict):
            overrides = {}
            self.config_data["mtp_overrides"] = overrides
        key = row.model_id.lower()
        cur = str(overrides.get(key, "auto")).lower()
        if cur == "on":
            cur = "mtp"
        next_state = {"auto": "dflash2", "dflash2": "mtp", "mtp": "off", "off": "auto"}.get(cur, "auto")
        if next_state == "auto":
            overrides.pop(key, None)
        else:
            overrides[key] = next_state
        self.save_config()
        self.append_log(
            f"Speculative override for {row.model_id}: {next_state} (restart server if running so updated preset takes effect)."
        )
        self.refresh_everything()

    def load_selected_model(self) -> None:
        row = self.selected_row()
        if not row:
            messagebox.showinfo(APP_NAME, "Select a model first.")
            return
        if row.restart_needed:
            messagebox.showinfo(APP_NAME, "This model was added after the server started. Restart the server first so llama-server can see it.")
            return
        try:
            model_id = self.resolve_server_model_id(row)
            response = self.http_post_json("/models/load", {"model": model_id})
            self.model_loaded_since[model_id] = time.time()
            self.append_log(f"Load requested for {model_id}: {response}")
            self.refresh_everything()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not load model:\n{exc}")

    def unload_selected_model(self) -> None:
        row = self.selected_row()
        if not row:
            messagebox.showinfo(APP_NAME, "Select a model first.")
            return
        if row.restart_needed:
            messagebox.showinfo(APP_NAME, "This model is not yet known to the running server. Restart the server first.")
            return
        try:
            model_id = self.resolve_server_model_id(row)
            response = self.http_post_json("/models/unload", {"model": model_id})
            self.model_loaded_since.pop(model_id, None)
            self.append_log(f"Unload requested for {model_id}: {response}")
            self.refresh_everything()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not unload model:\n{exc}")

    # ------------------------ kv cache actions ------------------------
    def _kv_select_all(self, _event: Any = None) -> str:
        children = self.kv_tree.get_children()
        if children:
            self.kv_tree.selection_set(children)
        return "break"

    def selected_kv_sessions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for iid in self.kv_tree.selection():
            item = self.kv_rows_by_iid.get(iid)
            if item is not None:
                out.append(item)
        return out

    def selected_kv_session(self) -> dict[str, Any] | None:
        items = self.selected_kv_sessions()
        return items[0] if items else None

    def refresh_kv_sessions(self) -> None:
        if not hasattr(self, "kv_tree"):
            return
        items = self.kv_store.list_sessions()
        total_bytes = sum(int(x.get("disk_bytes") or 0) for x in items)
        rows_payload: list[tuple[dict[str, Any], tuple[str, ...]]] = []
        for item in items:
            sid = str(item.get("sid") or "")
            custom_name = str(item.get("label") or "").strip() or "—"
            first_msg = str(item.get("first_msg") or sid)
            last_msg = str(item.get("last_msg") or "—")
            pt = int(item.get("prompt_tokens") or 0)
            ct = int(item.get("cached_tokens") or 0)
            tok_str = f"{pt:,} ({ct:,})" if pt else "—"
            db = int(item.get("disk_bytes") or 0)
            ssd_str = f"{db / 1024**2:.1f} MiB" if db > 0 else "—"
            if item.get("is_hot_slot") and db > 0:
                state_str = "RAM + SSD"
            elif item.get("is_hot_slot"):
                state_str = "In RAM"
            elif db > 0:
                state_str = "SSD only"
            else:
                state_str = "History only"
            ts = float(item.get("last_used_at") or 0.0)
            upd_str = time.strftime("%H:%M:%S", time.localtime(ts)) if ts else "—"
            vals = (str(item.get("model") or "—"), custom_name, first_msg, last_msg, tok_str, ssd_str, state_str, upd_str)
            rows_payload.append((item, vals))

        sig = [(str(it.get("sid") or ""), vals) for it, vals in rows_payload]
        if getattr(self, "_last_kv_sig", None) != sig:
            selected_sids = {str(it.get("sid") or "") for it in self.selected_kv_sessions() if it.get("sid")}
            self.kv_tree.delete(*self.kv_tree.get_children())
            self.kv_rows_by_iid = {}
            sel_iids: list[str] = []
            for idx, (item, vals) in enumerate(rows_payload):
                sid = str(item.get("sid") or "")
                iid = f"kv-{idx}"
                self.kv_tree.insert("", "end", iid=iid, values=vals)
                self.kv_rows_by_iid[iid] = item
                if sid and sid in selected_sids:
                    sel_iids.append(iid)
            if sel_iids:
                self.kv_tree.selection_set(sel_iids)
            self._last_kv_sig = sig
        self.kv_info_var.set(f"{len(items)} sessions · {total_bytes / 1024**2:.1f} MiB")

    def save_selected_model_slot_kv(self) -> None:
        row = self.selected_row()
        if not row or not row.loaded:
            messagebox.showinfo(APP_NAME, "Select a currently loaded model first.")
            return
        try:
            model_id = self.resolve_server_model_id(row)
            sid = self.kv_store.active_sid_by_model.get(model_id)
            if not sid:
                note = simpledialog.askstring(APP_NAME, f"Enter a name for {model_id} RAM KV snapshot:", parent=self)
                if not note:
                    return
                info = {"sid": f"manual_{int(time.time())}", "model": model_id, "first_msg": note, "last_msg": note, "turns": 1, "has_image": False}
                rec = self.kv_store.record_turn(info)
                self.kv_store.rename_session(rec["sid"], note)
                sid = rec["sid"]
            self.kv_store.save_session_to_disk(sid, model_override=model_id)
            self.refresh_kv_sessions()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Failed to save KV snapshot:\n{exc}")

    def kv_save_selected_or_hot(self) -> None:
        items = self.selected_kv_sessions()
        if items:
            errs: list[str] = []
            for item in items:
                try:
                    self.kv_store.save_session_to_disk(str(item["sid"]))
                except Exception as exc:
                    errs.append(f"{item.get('sid')}: {exc}")
            self.refresh_kv_sessions()
            if errs:
                messagebox.showerror(APP_NAME, "Some KV saves failed:\n" + "\n".join(errs))
            return
        self.save_selected_model_slot_kv()

    def kv_restore_selected(self) -> None:
        item = self.selected_kv_session()
        if not item:
            messagebox.showinfo(APP_NAME, "Select a saved KV session first.")
            return
        try:
            res = self.kv_store.restore_session_from_disk(str(item["sid"]))
            self.refresh_kv_sessions()
            messagebox.showinfo(APP_NAME, f"Loaded SSD snapshot into RAM ({res['result'].get('n_restored', 0)} tokens).")
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Failed to load SSD snapshot:\n{exc}")

    def kv_rename_selected(self) -> None:
        item = self.selected_kv_session()
        if not item:
            messagebox.showinfo(APP_NAME, "Select a KV session first.")
            return
        cur = str(item.get("label") or item.get("first_msg") or "")
        new_lbl = simpledialog.askstring(APP_NAME, "Session label / note:", initialvalue=cur, parent=self)
        if new_lbl is not None:
            self.kv_store.rename_session(str(item["sid"]), new_lbl)
            self.refresh_kv_sessions()

    def kv_delete_selected(self) -> None:
        items = self.selected_kv_sessions()
        if not items:
            messagebox.showinfo(APP_NAME, "Select one or more KV sessions first.")
            return
        for item in items:
            self.kv_store.delete_session(str(item["sid"]), erase_slot=True)
        self.refresh_kv_sessions()
        self.append_log(f"Deleted {len(items)} selected KV session(s).")

    def kv_clear_ram_only(self) -> None:
        cnt = self.kv_store.clear_sessions(include_ssd=False)
        self.refresh_kv_sessions()
        self.append_log(f"Cleared {cnt} temporary RAM-only KV session(s).")

    # ------------------------ exit ------------------------
    def on_close(self) -> None:
        if self.kv_proxy._httpd is not None and self.process and self.process.poll() is None and not self.stop_server_on_exit_var.get():
            if not messagebox.askyesno(
                APP_NAME,
                "The :8080 KV Proxy runs inside this Manager window. Closing it will stop :8080.\n\nClose Manager (and stop proxy) anyway?",
            ):
                return
        try:
            self.save_config()
        except Exception:
            pass
        self.kv_proxy.stop()
        if self.stop_server_on_exit_var.get() and self.process and self.process.poll() is None:
            self.stop_server()
        self.destroy()


def main() -> None:
    app = LlamaServerManagerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
