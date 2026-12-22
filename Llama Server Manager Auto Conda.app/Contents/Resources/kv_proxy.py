#!/usr/bin/env python3
"""Zero-dependency HTTP/SSE reverse proxy & per-session KV cache manager for llama-server."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import socketserver
import struct
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}


def read_gguf_context_length(path: Path) -> int | None:
    """Read *.context_length from a GGUF file header in <1ms without loading weights."""
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                return None
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2 or version > 4:
                return None
            _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

            def _read_str() -> str:
                slen = struct.unpack("<Q", f.read(8))[0]
                if slen > 65536:
                    raise ValueError("string too long")
                return f.read(slen).decode("utf-8", errors="replace")

            def _skip_val(vtype: int) -> Any:
                fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if vtype in fixed:
                    raw = f.read(fixed[vtype])
                    fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}.get(vtype)
                    return struct.unpack(fmt, raw)[0] if fmt else None
                if vtype == 8:
                    return _read_str()
                if vtype == 9:
                    arr_type, arr_len = struct.unpack("<IQ", f.read(12))
                    if arr_type in fixed:
                        f.seek(fixed[arr_type] * arr_len, os.SEEK_CUR)
                    else:
                        for _ in range(min(arr_len, 200000)):
                            _skip_val(arr_type)
                    return None
                raise ValueError(f"unknown gguf type {vtype}")

            for _ in range(min(n_kv, 512)):
                key = _read_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                val = _skip_val(vtype)
                if key.endswith(".context_length") and isinstance(val, int) and val > 0:
                    return int(val)
    except Exception:
        return None
    return None


def format_ctx_short(ctx: int | None) -> str:
    if not ctx or ctx <= 0:
        return "—"
    if ctx >= 1048576 and ctx % 1048576 == 0:
        return f"{ctx // 1048576}M"
    if ctx >= 1024:
        return f"{ctx // 1024}K"
    return str(ctx)


def _extract_text(content: Any, max_len: int = 160) -> str:
    if isinstance(content, str):
        txt = content.strip()
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                itype = str(item.get("type", ""))
                if itype == "text":
                    parts.append(str(item.get("text", "")))
                elif itype == "image_url" or itype == "image":
                    parts.append("[图片]")
                elif itype == "tool_use":
                    parts.append(f"[tool:{item.get('name', '')}]")
                elif itype == "tool_result":
                    parts.append("[tool_result]")
        txt = " ".join(p.strip() for p in parts if p and p.strip())
    else:
        txt = str(content or "").strip()
    txt = " ".join(txt.split())
    if len(txt) > max_len:
        return txt[: max_len - 1] + "…"
    return txt


def summarize_request_session(payload: dict[str, Any]) -> dict[str, Any]:
    """Derive stable per-session fingerprint and human-readable summaries from OpenAI/Anthropic JSON."""
    model = str(payload.get("model") or "").strip()
    msgs = payload.get("messages")
    first_user = ""
    last_user = ""
    turns = 0
    has_image = False

    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") in {"image", "image_url"} for x in c):
                has_image = True
            if role == "user":
                turns += 1
                txt = _extract_text(c)
                if not first_user and txt:
                    first_user = txt
                if txt:
                    last_user = txt
        if not first_user and msgs:
            first_user = _extract_text(msgs[0].get("content"))

    if not first_user and isinstance(payload.get("prompt"), str):
        first_user = _extract_text(payload["prompt"])
        last_user = first_user
        turns = 1

    sys_anchor = ""
    sys_val = payload.get("system")
    if isinstance(sys_val, (str, list)):
        sys_anchor = _extract_text(sys_val, max_len=120)
    elif isinstance(msgs, list) and msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        sys_anchor = _extract_text(msgs[0].get("content"), max_len=120)

    seed = f"{model}||{first_user or sys_anchor or 'default'}"
    sid = "sess_" + hashlib.sha1(seed.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return {
        "sid": sid,
        "model": model,
        "first_msg": first_user or sys_anchor or "(empty)",
        "last_msg": last_user or first_user or "(empty)",
        "turns": turns,
        "has_image": has_image,
    }


def _backend_post_json(base_url: str, path: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _backend_get_json(base_url: str, path: str, timeout: float = 4.0) -> Any:
    req = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class KVSessionStore:
    """Tracks per-session KV cache summaries, RAM TTL expiry, and permanent SSD snapshots."""

    def __init__(
        self,
        registry_path: Path,
        slot_save_dir: Path,
        backend_url_fn: Callable[[], str],
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.registry_path = registry_path
        self.slot_save_dir = slot_save_dir
        self.backend_url_fn = backend_url_fn
        self.log_fn = log_fn or (lambda _msg: None)
        self._lock = threading.RLock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.ttl_mode: str = "minutes"
        self.ttl_minutes: int = 180
        self.auto_persist: bool = True
        self.active_sid_by_model: dict[str, str] = {}
        self._load()

    def set_policy(self, *, ttl_mode: str, ttl_minutes: int, auto_persist: bool, slot_save_dir: Path) -> None:
        with self._lock:
            self.ttl_mode = ttl_mode if ttl_mode in {"minutes", "hours", "never"} else "minutes"
            self.ttl_minutes = max(1, int(ttl_minutes))
            self.auto_persist = bool(auto_persist)
            self.slot_save_dir = slot_save_dir
            self.slot_save_dir.mkdir(parents=True, exist_ok=True)
            self._save_locked()

    def _load(self) -> None:
        with self._lock:
            if not self.registry_path.is_file():
                return
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    raw_sessions = data.get("sessions")
                    if isinstance(raw_sessions, dict):
                        self.sessions = {k: v for k, v in raw_sessions.items() if isinstance(v, dict)}
                    self.ttl_mode = str(data.get("ttl_mode", self.ttl_mode))
                    self.ttl_minutes = max(1, int(data.get("ttl_minutes", self.ttl_minutes)))
                    self.auto_persist = bool(data.get("auto_persist", self.auto_persist))
            except Exception:
                self.sessions = {}

    def _save_locked(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_suffix(".tmp")
        payload = {
            "ttl_mode": self.ttl_mode,
            "ttl_minutes": self.ttl_minutes,
            "auto_persist": self.auto_persist,
            "sessions": self.sessions,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.registry_path)

    def _snapshot_path(self, sid: str) -> Path:
        safe = "".join(ch for ch in sid if ch.isalnum() or ch in {"_", "-"})
        return self.slot_save_dir / f"{safe}.bin"

    def record_turn(self, info: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            sid = info["sid"]
            rec = self.sessions.get(sid) or {
                "sid": sid,
                "model": info["model"],
                "label": "",
                "first_msg": info["first_msg"],
                "last_msg": info["last_msg"],
                "turns": info["turns"],
                "has_image": bool(info.get("has_image")),
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "locked": False,
                "slot_id": 0,
                "disk_bytes": 0,
                "saved_at": 0.0,
                "created_at": now,
                "last_used_at": now,
            }
            if info["model"]:
                rec["model"] = info["model"]
            rec["last_msg"] = info["last_msg"]
            rec["turns"] = max(int(rec.get("turns", 0)), int(info["turns"]))
            rec["has_image"] = bool(rec.get("has_image")) or bool(info.get("has_image"))
            rec["last_used_at"] = now
            snap = self._snapshot_path(sid)
            if snap.is_file():
                rec["disk_bytes"] = snap.stat().st_size
            self.sessions[sid] = rec
            if info["model"]:
                self.active_sid_by_model[info["model"]] = sid
            self._save_locked()
            return dict(rec)

    def update_usage(self, sid: str, prompt_tokens: int, cached_tokens: int, output_tokens: int) -> None:
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec:
                return
            if prompt_tokens > 0:
                rec["prompt_tokens"] = prompt_tokens
            if cached_tokens >= 0:
                rec["cached_tokens"] = cached_tokens
            if output_tokens > 0:
                rec["output_tokens"] = output_tokens
            rec["last_used_at"] = time.time()
            self._save_locked()

    def _pick_idle_slot(self, model: str, preferred_slot: int | None = None) -> int:
        if not model:
            return preferred_slot or 0
        try:
            q = urllib.parse.urlencode({"model": model})
            slots = _backend_get_json(self.backend_url_fn(), f"/slots?{q}", timeout=2.5)
            if isinstance(slots, list) and slots:
                if preferred_slot is not None:
                    for s in slots:
                        if int(s.get("id", -1)) == preferred_slot and not s.get("is_processing"):
                            return preferred_slot
                for s in slots:
                    if not s.get("is_processing"):
                        return int(s.get("id", 0))
                return int(slots[0].get("id", 0))
        except Exception:
            pass
        return preferred_slot or 0


    def save_session_to_disk(self, sid: str, slot_id: int | None = None, model_override: str | None = None) -> dict[str, Any]:
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec:
                raise KeyError(f"Unknown session: {sid}")
            model = str(model_override or rec.get("model") or "").strip()
            if not model:
                raise ValueError("Model name is empty; cannot save slot.")
            slot_to_use = int(rec.get("slot_id", 0)) if slot_id is None else int(slot_id)
            snap = self._snapshot_path(sid)
            self.slot_save_dir.mkdir(parents=True, exist_ok=True)
            fname = snap.name

        res = _backend_post_json(
            self.backend_url_fn(),
            f"/slots/{slot_to_use}?action=save",
            {"filename": fname, "model": model},
            timeout=60.0,
        )
        size_b = snap.stat().st_size if snap.is_file() else int(res.get("n_written") or 0)
        with self._lock:
            rec = self.sessions.get(sid)
            if rec:
                rec["slot_id"] = slot_to_use
                rec["disk_bytes"] = size_b
                rec["saved_at"] = time.time()
                self._save_locked()
        self.log_fn(f"KV saved [{sid}] slot={slot_to_use} size={size_b / 1024**2:.1f} MiB")
        return {"ok": True, "sid": sid, "disk_bytes": size_b, "result": res}

    def restore_session_from_disk(self, sid: str, slot_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec:
                raise KeyError(f"Unknown session: {sid}")
            model = str(rec.get("model") or "").strip()
            snap = self._snapshot_path(sid)
            if not snap.is_file():
                raise FileNotFoundError(f"No saved KV snapshot on disk: {snap}")
            pref = int(rec.get("slot_id", 0)) if slot_id is None else int(slot_id)
            fname = snap.name

        target_slot = self._pick_idle_slot(model, preferred_slot=pref)
        res = _backend_post_json(
            self.backend_url_fn(),
            f"/slots/{target_slot}?action=restore",
            {"filename": fname, "model": model},
            timeout=60.0,
        )
        with self._lock:
            rec = self.sessions.get(sid)
            if rec:
                rec["slot_id"] = target_slot
                rec["last_used_at"] = time.time()
                self.active_sid_by_model[model] = sid
                self._save_locked()
        self.log_fn(f"KV restored [{sid}] -> slot={target_slot} ({res.get('n_restored', 0)} tokens)")
        return {"ok": True, "sid": sid, "slot_id": target_slot, "result": res}

    def maybe_auto_restore(self, sid: str, model: str) -> None:
        if not model:
            return
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec:
                return
            snap = self._snapshot_path(sid)
            if not snap.is_file():
                return
            if self.active_sid_by_model.get(model) == sid:
                return
        try:
            self.restore_session_from_disk(sid)
        except Exception as exc:
            self.log_fn(f"Auto-restore skipped [{sid}]: {exc}")

    def schedule_auto_save(self, sid: str, model: str) -> None:
        if not self.auto_persist or not model:
            return

        def _worker() -> None:
            try:
                time.sleep(0.25)
                slot_id = self._pick_idle_slot(model)
                self.save_session_to_disk(sid, slot_id=slot_id, model_override=model)
            except Exception as exc:
                self.log_fn(f"Auto-save skipped [{sid}]: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    def rename_session(self, sid: str, label: str) -> None:
        with self._lock:
            rec = self.sessions.get(sid)
            if rec:
                rec["label"] = label.strip()
                self._save_locked()

    def delete_session(self, sid: str, erase_slot: bool = False) -> None:
        model = ""
        slot_id = 0
        with self._lock:
            rec = self.sessions.pop(sid, None)
            snap = self._snapshot_path(sid)
            if snap.is_file():
                try:
                    snap.unlink()
                except OSError:
                    pass
            if rec:
                model = str(rec.get("model") or "")
                slot_id = int(rec.get("slot_id", 0))
                if self.active_sid_by_model.get(model) == sid:
                    self.active_sid_by_model.pop(model, None)
            self._save_locked()
        if erase_slot and model:
            try:
                _backend_post_json(self.backend_url_fn(), f"/slots/{slot_id}?action=erase", {"model": model}, timeout=5.0)
            except Exception:
                pass

    def clear_sessions(self, *, include_ssd: bool = False) -> int:
        with self._lock:
            targets: list[tuple[str, bool]] = []
            for sid, rec in self.sessions.items():
                has_ssd = self._snapshot_path(sid).is_file()
                if include_ssd or not has_ssd:
                    model = str(rec.get("model") or "")
                    is_hot = bool(model and self.active_sid_by_model.get(model) == sid)
                    targets.append((sid, is_hot))
        for sid, is_hot in targets:
            self.delete_session(sid, erase_slot=is_hot)
        return len(targets)

    def reap_expired(self) -> int:
        with self._lock:
            if self.ttl_mode == "never":
                return 0
            ttl_sec = self.ttl_minutes * (3600 if self.ttl_mode == "hours" else 60)
            cutoff = time.time() - ttl_sec
            expired: list[tuple[str, bool]] = []
            for sid, rec in self.sessions.items():
                if self._snapshot_path(sid).is_file():
                    continue
                if float(rec.get("last_used_at") or 0.0) < cutoff:
                    model = str(rec.get("model") or "")
                    is_hot = bool(model and self.active_sid_by_model.get(model) == sid)
                    expired.append((sid, is_hot))
        for sid, is_hot in expired:
            self.delete_session(sid, erase_slot=is_hot)
        if expired:
            self.log_fn(f"TTL auto-cleaned {len(expired)} expired RAM-only KV session(s)")
        return len(expired)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            changed = False
            for sid, rec in self.sessions.items():
                item = dict(rec)
                snap = self._snapshot_path(sid)
                disk_b = snap.stat().st_size if snap.is_file() else 0
                if disk_b != int(rec.get("disk_bytes") or 0):
                    rec["disk_bytes"] = disk_b
                    changed = True
                item["disk_bytes"] = disk_b
                item["is_hot_slot"] = bool(item.get("model") and self.active_sid_by_model.get(item["model"]) == sid)
                out.append(item)
            if changed:
                self._save_locked()
            out.sort(key=lambda r: float(r.get("last_used_at") or 0.0), reverse=True)
            return out


def _extract_usage_from_obj(obj: Any) -> tuple[int, int, int] | None:
    if not isinstance(obj, dict):
        return None
    u = obj.get("usage")
    if isinstance(u, dict):
        pt = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        ct = int(
            (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            if isinstance(u.get("prompt_tokens_details"), dict)
            else (u.get("cache_read_input_tokens") or 0)
        )
        ot = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        if pt or ot or ct:
            return pt, ct, ot
    msg = obj.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
        return _extract_usage_from_obj(msg)
    return None


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LlamaKVProxyServer:
    """Thread-safe local reverse proxy on listen_host:listen_port forwarding to backend_port."""

    def __init__(
        self,
        store: KVSessionStore,
        backend_host: str,
        backend_port: int,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.log_fn = log_fn or (lambda _msg: None)
        self._httpd: _ThreadedHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.listen_host = "127.0.0.1"
        self.listen_port = 8080

    def start(self, host: str, port: int, backend_host: str, backend_port: int) -> None:
        self.stop()
        self.listen_host = host
        self.listen_port = int(port)
        self.backend_host = backend_host
        self.backend_port = int(backend_port)
        proxy_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _handle_all(self) -> None:
                clen = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(clen) if clen > 0 else b""
                path_only = urllib.parse.urlsplit(self.path).path
                is_chat = self.command == "POST" and path_only in {
                    "/v1/chat/completions",
                    "/v1/messages",
                    "/v1/completions",
                }

                sess_info: dict[str, Any] | None = None
                if is_chat and body:
                    try:
                        payload = json.loads(body.decode("utf-8"))
                        if isinstance(payload, dict):
                            sess_info = summarize_request_session(payload)
                            proxy_self.store.maybe_auto_restore(sess_info["sid"], sess_info["model"])
                            proxy_self.store.record_turn(sess_info)
                    except Exception:
                        sess_info = None

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in HOP_BY_HOP_HEADERS
                }
                if body:
                    fwd_headers["Content-Length"] = str(len(body))
                fwd_headers["Connection"] = "close"

                conn = http.client.HTTPConnection(proxy_self.backend_host, proxy_self.backend_port, timeout=600)
                try:
                    conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                except Exception as exc:
                    msg = json.dumps({"error": {"code": 502, "message": f"Backend llama-server unreachable: {exc}"}}).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(msg)
                    return

                try:
                    resp_ctype = (resp.getheader("Content-Type") or "").lower()
                    is_stream = "text/event-stream" in resp_ctype or (resp.getheader("Transfer-Encoding") or "").lower() == "chunked"
                    self.send_response(resp.status)
                    for hk, hv in resp.getheaders():
                        if hk.lower() not in HOP_BY_HOP_HEADERS:
                            self.send_header(hk, hv)

                    if is_stream:
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        buf = b""
                        latest_usage = [0, 0, 0]
                        while True:
                            chunk = resp.read1(4096)
                            if not chunk:
                                break
                            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                            self.wfile.flush()
                            if sess_info:
                                buf += chunk
                                while b"\n" in buf:
                                    line, buf = buf.split(b"\n", 1)
                                    s = line.decode("utf-8", errors="ignore").strip()
                                    if s.startswith("data:") and s != "data: [DONE]":
                                        try:
                                            parsed = json.loads(s[5:].strip())
                                            u = _extract_usage_from_obj(parsed)
                                            if u:
                                                pt, ct, ot = u
                                                if pt > 0:
                                                    latest_usage[0] = pt
                                                if ct >= 0 and (pt > 0 or ct > 0):
                                                    latest_usage[1] = ct
                                                if ot > 0:
                                                    latest_usage[2] = ot
                                        except Exception:
                                            pass
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        if sess_info and resp.status == 200:
                            proxy_self.store.update_usage(sess_info["sid"], latest_usage[0], latest_usage[1], latest_usage[2])
                            proxy_self.store.schedule_auto_save(sess_info["sid"], sess_info["model"])
                    else:
                        raw = resp.read()
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        self.wfile.write(raw)
                        self.wfile.flush()
                        if sess_info and resp.status == 200:
                            try:
                                parsed = json.loads(raw.decode("utf-8"))
                                u = _extract_usage_from_obj(parsed)
                                if u:
                                    proxy_self.store.update_usage(sess_info["sid"], u[0], u[1], u[2])
                            except Exception:
                                pass
                            proxy_self.store.schedule_auto_save(sess_info["sid"], sess_info["model"])
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._handle_all()

            def do_POST(self) -> None:
                self._handle_all()

            def do_PUT(self) -> None:
                self._handle_all()

            def do_DELETE(self) -> None:
                self._handle_all()

            def do_OPTIONS(self) -> None:
                self._handle_all()

        self._httpd = _ThreadedHTTPServer((self.listen_host, self.listen_port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.log_fn(f"KV Proxy listening on http://{self.listen_host}:{self.listen_port} -> backend {self.backend_host}:{self.backend_port}")

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        self._thread = None
