#!/usr/bin/env bash
# Push the app to a server and (re)start it:  deploy/deploy.sh root@host
# Serves on 127.0.0.1:8090; point a Caddy site at it (see README "Web app").
set -euo pipefail
HOST=${1:?usage: deploy/deploy.sh user@host}
cd "$(dirname "$0")/.."
rsync -az --delete --exclude .venv --exclude .git --exclude tests --exclude examples --exclude '__pycache__' \
  ./ "$HOST:/srv/sandcastles/"
ssh "$HOST" bash -s <<'REMOTE'
set -euo pipefail
id sandcastles >/dev/null 2>&1 || useradd --system --home /srv/sandcastles --shell /usr/sbin/nologin sandcastles
cd /srv/sandcastles
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q '.[web]'
chown -R sandcastles: /srv/sandcastles
cp deploy/sandcastles.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable -q sandcastles
systemctl restart sandcastles
sleep 3
curl -fsS http://127.0.0.1:8090/healthz && echo " sandcastles is up"
REMOTE
