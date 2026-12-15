#!/usr/bin/env bash
# Deploy an image tag to staging or prod. If the smoke test fails, the previous tag is restored.
#   scripts/deploy.sh staging sha-1a2b3c4
#   scripts/deploy.sh prod --rollback        # go back to the tag deployed before the current one
set -euo pipefail
cd "$(dirname "$0")/.."

env_name="${1:?usage: deploy.sh staging|prod TAG|--rollback}"
tag="${2:?usage: deploy.sh staging|prod TAG|--rollback}"
env_file="deploy/${env_name}.env"
[[ -f "$env_file" ]] || { echo "Unknown environment: $env_name" >&2; exit 1; }

state="${DEPLOY_STATE_DIR:-deploy/.state}"
mkdir -p "$state" "monitoring/logs/${env_name}"
chmod a+rwx "monitoring/logs/${env_name}"   # the container runs as an unprivileged user
current="$(cat "$state/$env_name.current" 2>/dev/null || true)"
previous="$(cat "$state/$env_name.previous" 2>/dev/null || true)"

if [[ "$tag" == "--rollback" ]]; then
  [[ -n "$previous" ]] || { echo "No previous tag recorded for $env_name." >&2; exit 1; }
  tag="$previous"
fi

port="$(sed -n 's/^FRONTEND_PORT=//p' "$env_file" | tr -d '\r')"
start() {
  IMAGE_TAG="$1" docker compose -p "skinwise-$env_name" --env-file "$env_file" \
    -f docker-compose.deploy.yml -f docker-compose.monitoring.yml up -d --wait --wait-timeout 180
}
check() { "${PYTHON:-python3}" scripts/smoke_test.py "http://localhost:$port"; }

echo "Deploying $tag to $env_name (current: ${current:-none})"
if start "$tag" && check; then
  if [[ "$tag" != "$current" ]]; then
    [[ -z "$current" ]] || echo "$current" > "$state/$env_name.previous"
    echo "$tag" > "$state/$env_name.current"
  fi
  echo "Deployed $tag to $env_name: http://localhost:$port"
  exit 0
fi

echo "Deployment of $tag failed." >&2
if [[ -n "$current" && "$current" != "$tag" ]]; then
  echo "Rolling back to $current." >&2
  start "$current" && check && echo "Rollback done." >&2
fi
exit 1
