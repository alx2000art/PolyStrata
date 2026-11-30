#!/usr/bin/env bash
# tools/decode_dump.sh - what a decode token costs this run, and what the card waits on.
#
#   tools/decode_dump.sh arm       # backup the config, add the [moe] profile envs, restart the server
#   ... run a couple of large prompts (the web chat or curl) ...
#   tools/decode_dump.sh report    # cut this arm's engine/server log segment and write report.md
#   tools/decode_dump.sh disarm    # restore the config, stop the profiling server
#
# Env: CONFIG (default: the repo's strata-dsv4-ud-iq2_xxs.json), BOOT_TIMEOUT (3600).
# The engine's stderr - the [moe] lines - goes to the config's "log" file, not to the server's stdout; the
# server's own log (its "done: N tokens ... tok/s" line) is this arm's own file.  The server is restarted
# detached: closing this script's terminal does not stop it; disarm stops it and you start yours as usual.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
CFG="${CONFIG:-$ROOT/strata-dsv4-ud-iq2_xxs.json}"
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || PY=python3
STATE="$ROOT/decode_dump.state"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-3600}"

die() { echo "decode_dump: $*" >&2; exit 1; }
cfg() { "$PY" -c 'import json,sys;c=json.load(open(sys.argv[1],encoding="utf-8-sig"));print(c.get(sys.argv[2]) or "")' "$CFG" "$1"; }

# The config must parse before anything is touched: a hand edit (a comma, a flag removed) leaves the file
# unusable for the server, and arming on top of it only hides the original mistake under a restart.
preflight() {
  "$PY" - "$CFG" <<'PYCHECK' || exit 1
import json, sys
p = sys.argv[1]
try:
    json.load(open(p, encoding="utf-8-sig"))
except FileNotFoundError:
    print(f"decode_dump: нет конфига {p}", file=sys.stderr)
    sys.exit(1)
except json.JSONDecodeError as e:
    print(f"decode_dump: {p}: JSON не парсится ({e})", file=sys.stderr)
    lines = open(p, encoding="utf-8-sig", errors="replace").read().splitlines()
    for i in range(max(0, e.lineno - 3), min(len(lines), e.lineno + 2)):
        mark = ">>" if i + 1 == e.lineno else "  "
        print(f"  {mark} {i + 1:4d}: {lines[i]}", file=sys.stderr)
    print("decode_dump: поправь конфиг (обычно пропущенная/лишняя запятая), затем повтори arm", file=sys.stderr)
    sys.exit(1)
PYCHECK
}

port_open() { (exec 3<>"/dev/tcp/${HOST:-127.0.0.1}/${PORT}") 2>/dev/null; }

stop_server() {
  pkill -TERM -f "$ROOT/serve/server.py" 2>/dev/null || true
  for _ in $(seq 1 60); do port_open || break; sleep 1; done
  pkill -KILL -f "$ROOT/serve/server.py" 2>/dev/null || true
  pkill -KILL -f "strata-poly" 2>/dev/null || true
  for _ in $(seq 1 30); do pgrep -f "strata-poly" >/dev/null || break; sleep 1; done
  sleep 1
}

wait_ready() {
  local deadline=$((SECONDS + BOOT_TIMEOUT))
  while (( SECONDS < deadline )); do
    curl -s -m 5 -H "Authorization: Bearer ${API_KEY}" "http://${HOST:-127.0.0.1}:${PORT}/health" 2>/dev/null \
      | grep -q '"loaded"[[:space:]]*:[[:space:]]*true' && return 0
    sleep 5
  done
  return 1
}

arm() {
  [[ -f "$STATE" ]] && die "уже взведено ($STATE) — сначала report или disarm"
  [[ -f "$CFG" ]] || die "нет конфига: $CFG"
  preflight || die "конфиг не парсится — arm не тронул ни файлы, ни сервер"
  PORT="$(cfg port)"; PORT="${PORT:-1524}"
  HOST="$(cfg host)"; HOST="${HOST:-127.0.0.1}"
  API_KEY="$(cfg api_key)"
  ELOG="$(cfg log)"; ELOG="${ELOG:-${CFG%.*}.log}"
  OUT_DIR="$ROOT/decode_dump-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$OUT_DIR" || die "не смог создать $OUT_DIR"
  cp -f "$CFG" "$OUT_DIR/config.bak" || die "не смог забэкапить конфиг"
  "$PY" - "$CFG" <<'PYCFG' || die "не смог поправить конфиг"
import json, os, sys
p = sys.argv[1]
with open(p, encoding="utf-8-sig") as f:
    cfg = json.load(f)
env = dict(cfg.get("env") or {})
env["STRATA_POLY_STAGE2_DEBUG"] = "1"
env["STRATA_EAGLE_DEBUG"] = "1"     # the engine drops STAGE2_DEBUG without this one
cfg["env"] = env
tmp = p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
os.replace(tmp, p)
PYCFG
  echo "  конфиг: env STRATA_POLY_STAGE2_DEBUG=1, STRATA_EAGLE_DEBUG=1"
  echo "  останавливаю сервер (свой терминальный/старый) ..."
  stop_server
  ( cd "$ROOT" && nohup "$PY" "$ROOT/serve/server.py" --engine strata --config "$CFG" --port "$PORT" \
      > "$OUT_DIR/server.log" 2>&1 & echo $! > "$OUT_DIR/server.pid" )
  echo "  сервер запущен detached (pid $(cat "$OUT_DIR/server.pid" 2>/dev/null)), лог: $OUT_DIR/server.log"
  echo "  жду готовности (до ${BOOT_TIMEOUT}s) ..."
  if ! wait_ready; then
    cp -f "$OUT_DIR/config.bak" "$CFG"
    die "сервер не поднялся — смотри $OUT_DIR/server.log; конфиг возвращён"
  fi
  echo "  модель загружена"
  local off=0
  [[ -f "$ELOG" ]] && off=$(stat -c%s "$ELOG" 2>/dev/null || echo 0)
  cat > "$STATE" <<EOF
CFG=$CFG
OUT_DIR=$OUT_DIR
ELOG=$ELOG
OFF=$off
PORT=$PORT
HOST=$HOST
API_KEY=$API_KEY
EOF
  echo "  ВЗВЕДЕНО. Запускай свои большие промпты (веб-чат или curl), потом: tools/decode_dump.sh report"
  echo "  (движковый лог: $ELOG; его сегмент начнётся с байта $((off + 1)))"
}

report() {
  [[ -f "$STATE" ]] || die "не взведено — сначала arm"
  # shellcheck disable=SC1090
  . "$STATE"
  [[ -f "$ELOG" ]] || die "нет лога движка: $ELOG"
  tail -c +$((OFF + 1)) "$ELOG" > "$OUT_DIR/engine.log.segment" 2>/dev/null || : > "$OUT_DIR/engine.log.segment"
  cp -f "$OUT_DIR/server.log" "$OUT_DIR/server.log.segment" 2>/dev/null || : > "$OUT_DIR/server.log.segment"
  echo "  сегмент движка: $OUT_DIR/engine.log.segment ($(wc -l < "$OUT_DIR/engine.log.segment" 2>/dev/null || echo 0) строк)"
  "$PY" "$ROOT/tools/decode_dump_report.py" "$OUT_DIR/engine.log.segment" "$OUT_DIR/server.log.segment" \
      "$OUT_DIR/report.md" || die "отчёт не построился"
  echo ""
  echo "  отчёт: $OUT_DIR/report.md"
}

disarm() {
  [[ -f "$STATE" ]] || die "не взведено"
  # shellcheck disable=SC1090
  . "$STATE"
  [[ -f "$OUT_DIR/config.bak" ]] && cp -f "$OUT_DIR/config.bak" "$CFG" && echo "  конфиг восстановлен"
  stop_server
  rm -f "$STATE"
  echo "  сервер остановлен; запусти его как обычно"
}

case "${1:-}" in
  arm) arm ;;
  report) report ;;
  disarm) disarm ;;
  *) echo "usage: tools/decode_dump.sh arm|report|disarm" >&2; exit 2 ;;
esac
