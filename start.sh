#!/usr/bin/env bash
# Control script for Qwen4-35B-A3B Bare-Metal Metal 4.1 + NAX Engine (BF16 + MTP + Prefix Cache)
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
if [[ -f "$DIR/.env" ]]; then
  set -a; source "$DIR/.env"; set +a
fi
HOST="${QWEN4_HOST:-0.0.0.0}"
PORT="${QWEN4_PORT:-8127}"
MAX_CTX="${QWEN4_MAX_CTX:-1048576}"
MTP_DEPTH="${QWEN4_MTP_DEPTH:-3}"
V_DRAFT="${QWEN4_V_DRAFT:-98304}"

detect_model() {
  for cand in \
    "$HOME/models/alibaba/Qwen4-35B-A3B" \
    "$HOME/models/Qwen4-35B-A3B"; do
    if [[ -d "$cand" ]]; then echo "$cand"; return 0; fi
  done
  echo "$HOME/models/alibaba/Qwen4-35B-A3B"
}

MODEL_DIR="${QWEN4_MODEL_DIR:-${MODEL_DIR:-$(detect_model)}}"
PYTHON_BIN="${QWEN4_PYTHON:-${DIR}/.venv/bin/python}"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "qwen4-metal already running at ${URL}"; return 0; fi
  if [[ ! -f "$DIR/build/qwen4-http" || ! -f "$DIR/build/libqwen4_metal.dylib" ]]; then
    if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
      make -j4
    else
      make binaries -j4
    fi
  fi
  if [[ "${QWEN4_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$PYTHON_BIN" -u "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-name "Qwen4-35B-A3B" \
      --max-ctx "$MAX_CTX" \
      --mtp-depth "$MTP_DEPTH" \
      --v-draft "$V_DRAFT" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup /usr/bin/caffeinate -dims /usr/sbin/taskpolicy -a -t 0 -l 0 "$DIR/build/qwen4-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-name "Qwen4-35B-A3B" \
      --metallib "$DIR/build/qwen4.metallib" \
      --python "$PYTHON_BIN" \
      --helper "$DIR/tokenizer_helper.py" \
      --max-ctx "$MAX_CTX" \
      --mtp-depth "$MTP_DEPTH" \
      --v-draft "$V_DRAFT" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  local pid=$!
  echo "$pid" >"$PID_FILE"
  for _ in $(seq 1 900); do
    if url_ready; then echo "qwen4-metal ready at ${URL}"; return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: qwen4-metal exited early!" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      return 1
    fi
    sleep 0.1
  done
  echo "ERROR: qwen4-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 5; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  run)
    if [[ "${QWEN4_USE_PYTHON_SERVER:-0}" == "1" ]]; then
      exec "$PYTHON_BIN" -u "$DIR/server.py" \
        --host "$HOST" --port "$PORT" --model-dir "$MODEL_DIR" \
        --model-name "Qwen4-35B-A3B" --max-ctx "$MAX_CTX" \
        --mtp-depth "$MTP_DEPTH" --v-draft "$V_DRAFT"
    else
      exec "$DIR/build/qwen4-http" \
        --host "$HOST" --port "$PORT" --model-dir "$MODEL_DIR" \
        --model-name "Qwen4-35B-A3B" --metallib "$DIR/build/qwen4.metallib" \
        --python "$PYTHON_BIN" --helper "$DIR/tokenizer_helper.py" \
        --max-ctx "$MAX_CTX" --mtp-depth "$MTP_DEPTH" --v-draft "$V_DRAFT"
    fi
    ;;
  *) echo "usage: $0 {start|stop|restart|status|run}" >&2; exit 2 ;;
esac
