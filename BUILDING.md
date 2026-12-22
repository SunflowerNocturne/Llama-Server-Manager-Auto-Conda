# Building And Updating

## Bundle Structure

The app is a lightweight macOS bundle:

- `Contents/MacOS/LlamaServerManagerLauncher`
  Shell launcher that finds Conda or a safe Python runtime, then optionally creates a dedicated venv fallback.
- `Contents/Resources/llama_server_manager.py`
  Tk desktop UI, GGUF metadata reader, speculative preset builder, and `llama-server` controller logic.
- `Contents/Resources/kv_proxy.py`
  Zero-dependency local HTTP/SSE proxy and RAM/SSD KV cache session store.
- `Contents/Resources/environment.yml`
  Minimal environment definition used as reference.

## Typical Edits

- Launcher changes:
  `Llama Server Manager Auto Conda.app/Contents/MacOS/LlamaServerManagerLauncher`
- UI and server logic:
  `Llama Server Manager Auto Conda.app/Contents/Resources/llama_server_manager.py`
- Bundle metadata:
  `Llama Server Manager Auto Conda.app/Contents/Info.plist`

## Before A Release

1. Remove generated files like `.DS_Store` and `__pycache__`.
2. Verify the launcher shell syntax with:
   `bash -n "Llama Server Manager Auto Conda.app/Contents/MacOS/LlamaServerManagerLauncher"`
3. Verify Python syntax with:
   `python3 -m py_compile "Llama Server Manager Auto Conda.app/Contents/Resources/llama_server_manager.py" "Llama Server Manager Auto Conda.app/Contents/Resources/kv_proxy.py"`
4. Run `scripts/package_release.sh`.

## Notes

- This repository keeps the app bundle directly in source control for simplicity.
- For a larger public project, a future cleanup could split the launcher and Python sources into a conventional `src/` layout and generate the `.app` during release.
- The venv fallback depends on a base Python that already includes `tkinter`.
