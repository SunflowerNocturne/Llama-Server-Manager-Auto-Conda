#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import queue
import shlex
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = "Llama.cpp Server Manager"
CONFIG_PATH = Path.home() / ".llama_server_manager_config.json"
DEFAULT_CONFIG = {
    "llama_server_path": shutil.which("llama-server") or "llama-server",
    "host": "127.0.0.1",
    "port": 8080,
    "models_dir": str(Path.home() / "models"),
    "sleep_idle_seconds": 300,
    "models_max": 4,
    "extra_args": "",
    "refresh_seconds": 3,
    "stop_server_on_exit": False,
}


@dataclass
class LocalModelBundle:
    display_name: str
    model_id_guess: str
    entry_type: str
    bundle_path: str
    main_file: str
    projector_file: str
    capability_local: str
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
    main_file: str
    projector_file: str
    restart_needed: bool = False


class LlamaServerManagerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1480x860")
        self.minsize(1220, 720)

        self.process: subprocess.Popen[str] | None = None
        self.process_started_by_app = False
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.model_loaded_since: dict[str, float] = {}
        self.last_status_by_model: dict[str, str] = {}
        self.server_running = False
        self.last_refresh_error = ""
        self.current_rows: list[ModelRow] = []
        self.current_rows_by_iid: dict[str, ModelRow] = {}

        self.config_data = self.load_config()
        self.create_variables()
        self.build_ui()
        self.refresh_local_models()
        self.schedule_polling()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------ config ------------------------
    def load_config(self) -> dict[str, Any]:
        data = DEFAULT_CONFIG.copy()
        if CONFIG_PATH.exists():
            try:
                loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except Exception:
                pass
        return data

    def save_config(self) -> None:
        self.pull_form_into_config()
        CONFIG_PATH.write_text(json.dumps(self.config_data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.append_log(f"Saved config to {CONFIG_PATH}")
        self.update_url_labels()
        self.refresh_local_models()

    def create_variables(self) -> None:
        c = self.config_data
        self.llama_server_path_var = tk.StringVar(value=c["llama_server_path"])
        self.host_var = tk.StringVar(value=c["host"])
        self.port_var = tk.StringVar(value=str(c["port"]))
        self.models_dir_var = tk.StringVar(value=c["models_dir"])
        self.sleep_seconds_var = tk.StringVar(value=str(c["sleep_idle_seconds"]))
        self.models_max_var = tk.StringVar(value=str(c["models_max"]))
        self.extra_args_var = tk.StringVar(value=c["extra_args"])
        self.refresh_seconds_var = tk.StringVar(value=str(c["refresh_seconds"]))
        self.stop_server_on_exit_var = tk.BooleanVar(value=bool(c["stop_server_on_exit"]))

        self.status_text_var = tk.StringVar(value="Stopped")
        self.web_url_var = tk.StringVar(value="http://localhost:8080")
        self.api_url_var = tk.StringVar(value="http://localhost:8080/v1")
        self.binary_status_var = tk.StringVar(value="")
        self.refresh_info_var = tk.StringVar(value="")

    def pull_form_into_config(self) -> None:
        self.config_data = {
            "llama_server_path": self.llama_server_path_var.get().strip() or "llama-server",
            "host": self.host_var.get().strip() or "127.0.0.1",
            "port": int(self.port_var.get().strip() or "8080"),
            "models_dir": os.path.expanduser(self.models_dir_var.get().strip() or "~/models"),
            "sleep_idle_seconds": int(self.sleep_seconds_var.get().strip() or "300"),
            "models_max": int(self.models_max_var.get().strip() or "4"),
            "extra_args": self.extra_args_var.get().strip(),
            "refresh_seconds": max(1, int(self.refresh_seconds_var.get().strip() or "3")),
            "stop_server_on_exit": bool(self.stop_server_on_exit_var.get()),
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

        config = ttk.LabelFrame(self, text="Server settings", padding=12)
        config.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))
        for i in range(7):
            config.columnconfigure(i, weight=1 if i in (1, 3, 5) else 0)

        ttk.Label(config, text="llama-server path").grid(row=0, column=0, sticky="w")
        ttk.Entry(config, textvariable=self.llama_server_path_var).grid(row=0, column=1, sticky="ew", padx=(6, 6))
        ttk.Button(config, text="Browse", command=self.pick_llama_server).grid(row=0, column=2, sticky="w")

        ttk.Label(config, text="Models folder").grid(row=0, column=3, sticky="w", padx=(10, 0))
        ttk.Entry(config, textvariable=self.models_dir_var).grid(row=0, column=4, sticky="ew", padx=(6, 6))
        ttk.Button(config, text="Browse", command=self.pick_models_dir).grid(row=0, column=5, sticky="w")
        ttk.Button(config, text="Open folder", command=self.open_models_dir).grid(row=0, column=6, sticky="w", padx=(6, 0))

        ttk.Label(config, text="Host").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(config, textvariable=self.host_var, width=14).grid(row=1, column=1, sticky="w", padx=(6, 6), pady=(8, 0))
        ttk.Label(config, text="Port").grid(row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Entry(config, textvariable=self.port_var, width=8).grid(row=1, column=3, sticky="w", padx=(6, 6), pady=(8, 0))
        ttk.Label(config, text="Sleep after idle (seconds)").grid(row=1, column=4, sticky="w", pady=(8, 0))
        ttk.Entry(config, textvariable=self.sleep_seconds_var, width=10).grid(row=1, column=5, sticky="w", padx=(6, 6), pady=(8, 0))
        ttk.Label(config, text="Models max in memory").grid(row=1, column=6, sticky="w", pady=(8, 0))

        ttk.Entry(config, textvariable=self.models_max_var, width=8).grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Label(config, text="Poll every (seconds)").grid(row=2, column=1, sticky="w", pady=(4, 0))
        ttk.Entry(config, textvariable=self.refresh_seconds_var, width=8).grid(row=2, column=2, sticky="w", pady=(4, 0), padx=(6, 6))
        ttk.Label(config, text="Extra llama-server args (optional)").grid(row=2, column=3, sticky="w", pady=(4, 0))
        ttk.Entry(config, textvariable=self.extra_args_var).grid(row=2, column=4, columnspan=3, sticky="ew", padx=(6, 6), pady=(4, 0))

        ttk.Checkbutton(config, text="Stop server when closing this manager", variable=self.stop_server_on_exit_var).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(10, 0)
        )
        ttk.Button(config, text="Save settings", command=self.save_config).grid(row=3, column=5, sticky="e", pady=(10, 0))
        ttk.Button(config, text="Apply + refresh", command=self.apply_and_refresh).grid(row=3, column=6, sticky="e", pady=(10, 0))

        ttk.Label(config, textvariable=self.binary_status_var, foreground="#555555").grid(
            row=4, column=0, columnspan=7, sticky="w", pady=(8, 0)
        )

        models_frame = ttk.LabelFrame(self, text="Models in ~/models and live status", padding=12)
        models_frame.grid(row=3, column=0, sticky="nsew", padx=12, pady=(0, 8))
        models_frame.rowconfigure(1, weight=1)
        models_frame.columnconfigure(0, weight=1)

        model_toolbar = ttk.Frame(models_frame)
        model_toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(model_toolbar, text="Scan models folder", command=self.refresh_local_models).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(model_toolbar, text="Load selected", command=self.load_selected_model).grid(row=0, column=1, padx=6)
        ttk.Button(model_toolbar, text="Unload selected", command=self.unload_selected_model).grid(row=0, column=2, padx=6)
        ttk.Button(model_toolbar, text="Copy selected model ID", command=self.copy_selected_model_id).grid(row=0, column=3, padx=6)
        ttk.Label(model_toolbar, textvariable=self.refresh_info_var, foreground="#555555").grid(row=0, column=4, padx=(14, 0), sticky="w")

        columns = ("name", "kind", "capability", "id", "status", "in_memory", "sleep_eta", "main_file", "projector", "path")
        self.models_tree = ttk.Treeview(models_frame, columns=columns, show="headings", selectmode="browse")
        self.models_tree.heading("name", text="Model")
        self.models_tree.heading("kind", text="Type")
        self.models_tree.heading("capability", text="Capability")
        self.models_tree.heading("id", text="Model ID")
        self.models_tree.heading("status", text="Status")
        self.models_tree.heading("in_memory", text="In memory")
        self.models_tree.heading("sleep_eta", text="Sleep ETA")
        self.models_tree.heading("main_file", text="Main GGUF")
        self.models_tree.heading("projector", text="Projector")
        self.models_tree.heading("path", text="Path")
        self.models_tree.column("name", width=220, anchor="w")
        self.models_tree.column("kind", width=90, anchor="center")
        self.models_tree.column("capability", width=150, anchor="center")
        self.models_tree.column("id", width=200, anchor="w")
        self.models_tree.column("status", width=120, anchor="center")
        self.models_tree.column("in_memory", width=80, anchor="center")
        self.models_tree.column("sleep_eta", width=110, anchor="center")
        self.models_tree.column("main_file", width=250, anchor="w")
        self.models_tree.column("projector", width=170, anchor="w")
        self.models_tree.column("path", width=420, anchor="w")
        self.models_tree.grid(row=1, column=0, sticky="nsew")

        tree_scroll_y = ttk.Scrollbar(models_frame, orient="vertical", command=self.models_tree.yview)
        tree_scroll_y.grid(row=1, column=1, sticky="ns")
        self.models_tree.configure(yscrollcommand=tree_scroll_y.set)

        log_frame = ttk.LabelFrame(self, text="Logs", padding=12)
        log_frame.grid(row=4, column=0, sticky="nsew", padx=12, pady=(0, 12))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, wrap="word", height=10)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.insert(
            "1.0",
            "This manager controls llama-server in router mode.\n"
            "Single-file GGUF models can stay at ~/models root.\n"
            "Multimodal bundles should be in subfolders with main model + mmproj-*.gguf.\n",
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
        disallowed_tokens = {"-m", "--model", "--hf-repo", "-hf", "--mmproj"}
        try:
            extra_tokens = shlex.split(extra_args)
        except ValueError as exc:
            messagebox.showerror(APP_NAME, f"Could not parse extra args: {exc}")
            return False
        if any(token in disallowed_tokens for token in extra_tokens):
            messagebox.showerror(
                APP_NAME,
                "For this manager, leave model selection to router mode bundles. Remove -m/--model/-hf/--hf-repo/--mmproj from Extra args.",
            )
            return False
        self.llama_server_path_var.set(resolved)
        self.update_binary_status()
        self.save_config()
        return True

    def build_server_command(self) -> list[str]:
        cfg = self.config_data
        cmd = [
            cfg["llama_server_path"],
            "--host",
            str(cfg["host"]),
            "--port",
            str(cfg["port"]),
            "--models-dir",
            str(cfg["models_dir"]),
            "--sleep-idle-seconds",
            str(cfg["sleep_idle_seconds"]),
            "--models-max",
            str(cfg["models_max"]),
        ]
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

        cmd = self.build_server_command()
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        try:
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
            self.update_status_badge(True, f"port {self.config_data['port']}")
            self.start_log_reader()
            self.after(1200, self.refresh_everything)
        except Exception as exc:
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
    def scan_local_models(self) -> list[LocalModelBundle]:
        models_dir = Path(os.path.expanduser(self.models_dir_var.get().strip() or "~/models"))
        models_dir.mkdir(parents=True, exist_ok=True)
        bundles: list[LocalModelBundle] = []

        for child in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
            if child.is_file() and child.suffix.lower() == ".gguf":
                if child.name.lower().startswith("mmproj"):
                    continue
                display_name = child.stem
                model_id_guess = child.stem
                bundle = LocalModelBundle(
                    display_name=display_name,
                    model_id_guess=model_id_guess,
                    entry_type="single",
                    bundle_path=str(child),
                    main_file=child.name,
                    projector_file="",
                    capability_local="text",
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
                main_files = [p for p in ggufs if not p.name.lower().startswith("mmproj")]
                if not main_files:
                    continue

                main_file = main_files[0]
                display_name = main_file.stem
                model_id_guess = child.name
                projector_name = projector_files[0].name if projector_files else ""
                capability_local = "multimodal-ready" if projector_files else "text"
                bundle = LocalModelBundle(
                    display_name=display_name,
                    model_id_guess=model_id_guess,
                    entry_type="bundle",
                    bundle_path=str(child),
                    main_file=main_file.name,
                    projector_file=projector_name,
                    capability_local=capability_local,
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
                main_file=b.main_file,
                projector_file=b.projector_file,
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
                    row.capability,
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

    def http_get_json(self, path: str) -> dict[str, Any]:
        url = self.server_base_url().rstrip("/") + path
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
        url = self.server_base_url().rstrip("/") + path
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
            else:
                entry_type = "server"
                capability = capability_server
                bundle_path = path
                projector_file = ""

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
                    main_file=main_file,
                    projector_file=projector_file,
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
                        main_file=bundle.main_file,
                        projector_file=bundle.projector_file,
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
                        main_file=bundle.main_file,
                        projector_file=bundle.projector_file,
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

        try:
            rows = self.fetch_models_from_server()
            detail = f"port {self.port_var.get().strip() or '8080'}"
            self.update_status_badge(True, detail)
            self.render_models(rows)
            count_loaded = sum(1 for r in rows if r.loaded)
            count_mm = sum(1 for r in rows if "multimodal" in r.capability)
            self.refresh_info_var.set(
                f"Server live. {len(rows)} rows visible, {count_loaded} currently loaded/loading, {count_mm} multimodal or multimodal-ready. Poll = {self.refresh_seconds_var.get().strip() or '3'}s."
            )
            self.last_refresh_error = ""
        except urllib.error.URLError as exc:
            if self.process and self.process.poll() is None:
                self.update_status_badge(True, f"starting on port {self.port_var.get().strip() or '8080'}")
                self.refresh_info_var.set(f"Waiting for server on {self.server_base_url()} ({exc.reason}).")
            else:
                self.update_status_badge(False)
                self.refresh_local_models()
                self.refresh_info_var.set(f"Server not reachable on {self.server_base_url()}. Showing local scan only.")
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

    # ------------------------ exit ------------------------
    def on_close(self) -> None:
        try:
            self.save_config()
        except Exception:
            pass
        if self.stop_server_on_exit_var.get() and self.process and self.process.poll() is None:
            self.stop_server()
        self.destroy()


def main() -> None:
    app = LlamaServerManagerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
