#!/usr/bin/env bash
# One-time setup of the live page on a fresh Ubuntu 24.04 VM (Google Cloud e2-micro). Guide: docs/DEPLOY.md
# Run from the cloned repo:
#   SUPABASE_URL=https://<project>.supabase.co SUPABASE_ANON_KEY=<publishable key> bash deploy/setup.sh <host>
# <host> is the address people open, e.g. 34-123-45-67.sslip.io (free, points at your VM's IP) or your own domain.
# Running it again is safe: it rewrites .env, the service and the Caddy config, and restarts both.
set -euo pipefail

HOST="${1:?usage: bash deploy/setup.sh <host, e.g. 34-123-45-67.sslip.io>}"
APP="$(cd "$(dirname "$0")/.." && pwd)"

echo "== packages: Python 3.12 venv, Caddy (HTTPS)"
sudo apt-get update -q
sudo apt-get install -yq python3.12-venv caddy

# e2-micro has 1 GB of memory; pip installing numpy can run out without swap
if ! swapon --show | grep -q .; then
  echo "== 1 GB swap"
  sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo "/swapfile none swap sw 0 0" | sudo tee -a /etc/fstab >/dev/null
fi

echo "== Python packages"
python3.12 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"

echo "== .env (read by the server; visitors bring their own NVIDIA and Gemini keys)"
umask 077
cat > "$APP/.env" <<EOF
LIVE_HOSTS=$HOST
SUPABASE_URL=${SUPABASE_URL:-}
SUPABASE_ANON_KEY=${SUPABASE_ANON_KEY:-}
OPENBLAS_NUM_THREADS=1
EOF
[ -n "${SUPABASE_URL:-}" ] || echo "   no SUPABASE_URL given: login is off, demo mode only"

echo "== service: starts on boot, restarts if it crashes"
sudo tee /etc/systemd/system/agent-memory.service >/dev/null <<EOF
[Unit]
Description=agent-memory live page
After=network-online.target
Wants=network-online.target

[Service]
User=$(id -un)
WorkingDirectory=$APP
EnvironmentFile=$APP/.env
ExecStart=$APP/.venv/bin/python -m live.server
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now agent-memory
sudo systemctl restart agent-memory

echo "== Caddy: HTTPS certificate for $HOST, forwards to the server"
sudo tee /etc/caddy/Caddyfile >/dev/null <<EOF
$HOST {
	reverse_proxy 127.0.0.1:8765
}
EOF
sudo systemctl reload caddy || sudo systemctl restart caddy

sleep 3
if curl -fsS -o /dev/null -H "Host: $HOST" http://127.0.0.1:8765/; then
  echo "== done: open https://$HOST (the certificate can take a minute the first time)"
else
  echo "== the server didn't answer; see: journalctl -u agent-memory -n 50" >&2
  exit 1
fi
