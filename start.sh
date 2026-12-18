#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"

REBUILD_WEB=false
SERVER_ARGS=()

for arg in "$@"; do
    if [[ "$arg" == "--rebuild-web" ]]; then
        REBUILD_WEB=true
    else
        SERVER_ARGS+=("$arg")
    fi
done

if [[ "$REBUILD_WEB" == "true" || ! -d "$SCRIPT_DIR/crates/droska-web/dist" ]]; then
    if command -v trunk >/dev/null 2>&1; then
        echo "[droska] building release web frontend..."
        (cd "$SCRIPT_DIR/crates/droska-web" && trunk build --release)
    else
        echo "[droska] warning: 'trunk' not found; skipping web frontend build" >&2
    fi
fi

echo "[droska] starting optimized droska-server..."
exec cargo run --release --manifest-path "$SCRIPT_DIR/Cargo.toml" -p droska-server --bin droska-server -- "${SERVER_ARGS[@]}"
