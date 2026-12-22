# Llama Server Manager Auto Conda

Turn a messy local `llama-server` setup into a click-to-run macOS app.

This project wraps `llama-server` in a lightweight native desktop controller that can:

- auto-find Conda
- auto-create a dedicated `python=3.11 + tk` environment
- fall back to a safe local Python and auto-create a venv
- scan a `~/models` folder for GGUF models and multimodal bundles
- manage router-mode loading and unloading without living in Terminal

If you want the convenience of a desktop app but still like the flexibility of `llama.cpp`, this is the middle ground.

## Why This Exists

Running local models with `llama-server` is powerful, but the setup friction is real:

- you need the right Python runtime
- `tkinter` availability differs across machines
- multimodal bundles are easy to mis-organize
- router mode is useful, but not exactly welcoming

This app smooths over that bootstrapping pain so you can focus on actually using your models.

## What It Does

- Starts and stops `llama-server` in `--models-dir` router mode (with an optional zero-dependency local KV proxy on `:8080` → backend `:8089`)
- Supports both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) endpoints through the built-in KV proxy
- Reads GGUF headers directly in Python to display each model's **Native Max Ctx** (plus a one-click `MAX` toggle or explicit `-c`, `-np`, `-kvu`, `-fa on`, KV type, and `-cram` controls)
- Auto-configures **Speculative Decoding (`DFlash2` & `MTP`)** per model via `--models-preset`, with independent `DFlash2 / MTP` draft steps and external draft matching in `~/models_drafts`
- Manages **Per-Session KV Cache Snapshots**: automatic first/last-message previews, custom session naming, `Save RAM -> SSD` / `Load SSD -> RAM` (`~/.llama_kv_cache`), permanent SSD retention until manual `Delete`, automatic `RAM TTL` expiry for unsaved RAM-only sessions, and Shift/Cmd multi-select delete
- Scans local GGUF files and bundle folders, recognizing `mmproj*.gguf` inside a bundle as the multimodal projector
- Shows local model state, RAM status, Sleep ETA, and live server state in one UI
- Writes launcher logs with explicit `CMD:` lines for debugging startup behavior

## Runtime Setup Strategy

On launch, the app tries these paths in order:

1. Find Conda in common per-user or machine-wide install locations
2. Auto-create `llama_server_manager` with `python=3.11` and `tk`
3. If Conda is unavailable, find a safe non-CommandLineTools Python that already imports `tkinter`
4. Auto-create `~/.llama_server_manager_venv`
5. Launch the app from that venv

Important: `tkinter` is not a regular pip package. The venv fallback reuses a Python that already includes `tkinter`; it does not build or download Tk by itself.

## Model Layout

Recommended local layout:

```text
~/models/
  Qwen3-Coder-Next-UD-Q6_K.gguf

  Qwen4-35B-A3B-UD-Q6_K_XL/
    Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
    Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
    mmproj-BF16.gguf

~/models_drafts/
  dflash2-Qwen4-35B-A3B-Q8_0.gguf
  mtp-gemma-4-31B-it.gguf
```

Rules:

- root-level `.gguf` files are treated as normal text models
- subfolders are treated as model bundles
- the first non-`mmproj*.gguf` / non-draft `.gguf` file is treated as the main model
- `mmproj*.gguf` is treated as the multimodal projector
- `dflash2-*.gguf` and `mtp-*.gguf` inside `~/models_drafts/` are auto-matched to target models by family tokens (supporting `auto` preferring DFlash2, `dflash2`, `mtp`, or `off`)

## Multimodal Note

For Qwen-style multimodal bundles, `mmproj-F16.gguf` is the safest default. In local testing, some `BF16` and `F32` projector variants can produce broken multimodal output on current `llama.cpp` + Metal builds.

## Requirements

- macOS 12 or newer
- `llama-server` installed separately
- Apple Silicon recommended
- either:
  - Conda installed per-user or machine-wide
  - or a non-CommandLineTools Python with `tkinter` for venv fallback

## Logs

Launcher logs:

```text
~/Library/Logs/llama_server_manager_launcher.log
```

Each launcher command is logged with a `CMD:` prefix to make startup failures easier to diagnose.

## Repo Contents

- `Llama Server Manager Auto Conda.app`
  The app bundle
- `scripts/package_release.sh`
  Creates a clean release zip
- `BUILDING.md`
  Notes for future edits and packaging
- `PUBLISHING_NOTES.md`
  Release checklist and caveats
- `LICENSE`
  MIT

## Release Workflow

For GitHub:

1. Commit this repo
2. Create a GitHub Release
3. Run `scripts/package_release.sh`
4. Upload the generated zip from `dist/`

## Current Scope

This is intentionally a focused macOS release, not yet a full cross-platform app. The backend is portable, but the launcher and packaging are still optimized for macOS.
