#!/usr/bin/env bash
# Installs systemd --user socket-activated Qwen4 service:
#   - Listens on 127.0.0.1:8080 with 0 MiB VRAM / 0 RAM when idle
#   - Cold-starts llama-server on first HTTP request (~2s) without connection errors
#   - Auto-stops llama-server after IDLE_TIMEOUT (default: 15m) with no open connections
#
# usage: install-systemd.sh [mode=coding] [idle_timeout=15m]
set -euo pipefail

MODE="${1:-coding}"
IDLE_TIMEOUT="${2:-15m}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${QWEN4_SCRIPT:-$REPO_ROOT/scripts/qwen4-server.sh}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [[ ! -x "$SCRIPT_PATH" ]]; then
  chmod +x "$SCRIPT_PATH"
fi

mkdir -p "$UNIT_DIR"
cp "$REPO_ROOT/systemd/qwen4-proxy.socket" "$UNIT_DIR/qwen4-proxy.socket"
sed "s|@IDLE_TIMEOUT@|$IDLE_TIMEOUT|g" "$REPO_ROOT/systemd/qwen4-proxy.service.in" > "$UNIT_DIR/qwen4-proxy.service"
sed -e "s|@SCRIPT_PATH@|$SCRIPT_PATH|g" -e "s|@MODE@|$MODE|g" "$REPO_ROOT/systemd/qwen4-server.service.in" > "$UNIT_DIR/qwen4-server.service"

systemctl --user daemon-reload
systemctl --user enable --now qwen4-proxy.socket

echo "Installed and enabled qwen4-proxy.socket (mode=$MODE, idle_timeout=$IDLE_TIMEOUT)."
echo "Test cold start: curl -s http://127.0.0.1:8080/v1/models"
echo "Stop immediately: systemctl --user stop qwen4-proxy.service"
