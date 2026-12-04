#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEV_MODE=false
PORT_API=8000
PORT_WEB=8008

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev)
      DEV_MODE=true
      shift
      ;;
    --port-api)
      PORT_API="$2"
      shift 2
      ;;
    --port-web)
      PORT_WEB="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: ./run.sh [--dev] [--port-api 8000] [--port-web 8008]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      echo "Usage: ./run.sh [--dev] [--port-api 8000] [--port-web 8008]" >&2
      exit 1
      ;;
  esac
done

PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[ERROR] Missing Python virtual environment at $SCRIPT_DIR/.venv" >&2
  echo "Create it and install dependencies:" >&2
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

if [[ ! -d "$SCRIPT_DIR/frontend/node_modules" ]]; then
  echo "[ERROR] Missing frontend/node_modules." >&2
  echo "Install frontend dependencies:" >&2
  echo "  cd frontend && npm install" >&2
  exit 1
fi

if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.env"
  set +a
fi

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"

if [[ ! -f "$SCRIPT_DIR/artifacts/decf_model.pt" ]]; then
  echo "[SenseFusion] artifacts/decf_model.pt not found — training DECF model..."
  "$PYTHON_BIN" -m backend.core.train
fi

check_port_free() {
  local port="$1"
  "$PYTHON_BIN" - "$port" <<'PY'
import socket, sys
port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    if s.connect_ex(("127.0.0.1", port)) == 0:
        sys.exit(1)
PY
}

if ! check_port_free "$PORT_API"; then
  echo "[ERROR] API port $PORT_API is already in use on 127.0.0.1." >&2
  exit 1
fi

if ! check_port_free "$PORT_WEB"; then
  echo "[ERROR] Web port $PORT_WEB is already in use on 127.0.0.1." >&2
  exit 1
fi

PID_BE=""
PID_WEB=""

kill_tree() {
  local pid="$1"
  if [[ -z "$pid" ]]; then
    return
  fi
  "$PYTHON_BIN" - "$pid" <<'PY' || true
import os, signal, subprocess, sys

root = int(sys.argv[1])
def get_descendants(p):
    children = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True)
        pairs = []
        for ln in out.splitlines()[1:]:
            parts = ln.split()
            if len(parts) == 2:
                pairs.append((int(parts[0]), int(parts[1])))
        stack = [root]
        while stack:
            cur = stack.pop()
            for cpid, ppid in pairs:
                if ppid == cur and cpid not in children:
                    children.append(cpid)
                    stack.append(cpid)
    except Exception:
        pass
    return children

targets = get_descendants(root) + [root]
for t in reversed(targets):
    try:
        os.kill(t, signal.SIGTERM)
    except ProcessLookupError:
        pass
PY
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  trap - INT TERM EXIT
  kill_tree "$PID_WEB"
  kill_tree "$PID_BE"
}
trap cleanup INT TERM EXIT

export NEXT_PUBLIC_API_URL="http://127.0.0.1:${PORT_API}"
export NEXT_PUBLIC_WS_URL="ws://127.0.0.1:${PORT_API}/ws/stream"

if [[ "$DEV_MODE" == true ]]; then
  echo "[SenseFusion] Starting FastAPI backend (dev --reload) on 127.0.0.1:${PORT_API}..."
  "$PYTHON_BIN" -m uvicorn backend.api.main:app --host 127.0.0.1 --port "$PORT_API" --reload &
  PID_BE=$!
else
  if [[ ! -d "$SCRIPT_DIR/frontend/.next" ]]; then
    echo "[SenseFusion] Building Next.js production bundle..."
    (cd "$SCRIPT_DIR/frontend" && npm run build)
  fi
  echo "[SenseFusion] Starting FastAPI backend on 127.0.0.1:${PORT_API}..."
  "$PYTHON_BIN" -m uvicorn backend.api.main:app --host 127.0.0.1 --port "$PORT_API" --log-level warning &
  PID_BE=$!
fi

# Wait up to 20s for GET /api/health == 200
HEALTH_OK=false
for _ in $(seq 1 80); do
  if ! kill -0 "$PID_BE" 2>/dev/null; then
    echo "[ERROR] FastAPI backend exited prematurely." >&2
    exit 1
  fi
  if "$PYTHON_BIN" - "$PORT_API" <<'PY'
import sys, urllib.request
port = int(sys.argv[1])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=0.5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
  then
    HEALTH_OK=true
    break
  fi
  sleep 0.25
done

if [[ "$HEALTH_OK" != true ]]; then
  echo "[ERROR] Backend failed health check within 20s on port ${PORT_API}." >&2
  exit 1
fi

if [[ "$DEV_MODE" == true ]]; then
  echo "[SenseFusion] Starting Next.js dev server on 127.0.0.1:${PORT_WEB}..."
  (cd "$SCRIPT_DIR/frontend" && exec ./node_modules/.bin/next dev -p "$PORT_WEB" -H 127.0.0.1) &
  PID_WEB=$!
else
  echo "[SenseFusion] Starting Next.js production server on 127.0.0.1:${PORT_WEB}..."
  (cd "$SCRIPT_DIR/frontend" && exec ./node_modules/.bin/next start -p "$PORT_WEB" -H 127.0.0.1) &
  PID_WEB=$!
fi

echo ""
echo "========================================================================"
echo "  SenseFusion: Epistemic Shield — Running"
echo "  Cockpit UI : http://localhost:${PORT_WEB}"
echo "  API Docs   : http://127.0.0.1:${PORT_API}/docs"
echo "  Mode       : $( [[ "$DEV_MODE" == true ]] && echo 'Development' || echo 'Production' )"
echo "  Press Ctrl+C to stop both services cleanly."
echo "========================================================================"
echo ""

wait "$PID_BE" "$PID_WEB"
