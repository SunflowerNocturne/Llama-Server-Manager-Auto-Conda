#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="Llama Server Manager Auto Conda.app"
DIST_DIR="$ROOT_DIR/dist"
ZIP_NAME="Llama-Server-Manager-Auto-Conda-macOS.zip"

mkdir -p "$DIST_DIR"
rm -f "$DIST_DIR/$ZIP_NAME"

echo "Packaging $APP_NAME"
ditto -c -k --sequesterRsrc --keepParent "$ROOT_DIR/$APP_NAME" "$DIST_DIR/$ZIP_NAME"
echo "Created: $DIST_DIR/$ZIP_NAME"
