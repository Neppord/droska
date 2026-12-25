#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"

echo "[droska] building release web frontend..."
(cd "$SCRIPT_DIR/crates/droska-web" && trunk build --release)

echo "[droska] installing optimized droska-infer..."
cargo install --path "$SCRIPT_DIR/crates/droska-infer" --locked

echo "[droska] installing droska CLI (release-fast)..."
cargo install --profile release-fast --path "$SCRIPT_DIR/crates/droska-cli" --locked

if [[ -L "$HOME/.local/bin/droska" ]]; then
    echo "[droska] removing old symlink $HOME/.local/bin/droska..."
    rm -f "$HOME/.local/bin/droska"
fi

echo "[droska] installed to $HOME/.cargo/bin/droska and $HOME/.cargo/bin/droska-infer"
