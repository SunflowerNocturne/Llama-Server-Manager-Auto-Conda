# Publishing Notes

## Good To Publish

- No user model files are included.
- No API keys or tokens are included.
- The public bundle identifier is neutral: `dev.llamaservermanager.autoconda`.
- The repository is trimmed to the Auto Conda app only.
- The launcher now supports both auto-Conda and auto-venv fallback.

## Things To Double-Check Before Public GitHub Upload

- Decide whether the app name should stay `Llama Server Manager Auto Conda` or be simplified.
- Confirm you are comfortable publishing the icon assets.
- Test on a fresh Mac with:
  - Conda installed in the user account
  - Conda installed machine-wide
  - No Conda, but Homebrew Python + tkinter

## Known Runtime Caveats

- The app expects `llama-server` to be installed separately.
- Router mode behavior depends on the local `llama.cpp` version.
- Multimodal Qwen bundles are safest with `mmproj-F16.gguf`.
- Some `BF16` and `F32` projector variants may produce bad multimodal output on current Metal builds.
- GitHub Releases are a better home for zipped app downloads than the repo itself.
- The venv fallback cannot invent `tkinter`; it only works when the detected Python already includes it.

## Suggested First Release Checklist

1. Initialize a new GitHub repository from this folder.
2. Review the included MIT license and replace it if you want different terms.
3. Commit the clean source snapshot.
4. Run `scripts/package_release.sh`.
5. Upload the generated zip to a GitHub Release.
