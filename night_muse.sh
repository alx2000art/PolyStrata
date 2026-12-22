#!/usr/bin/env bash
# ============================================================================
# night_muse.sh — оба свипа Muse-Glimmer подряд (как night_full.sh для DeepSeek):
#   1) decode  (SUITE=decode: короткие промпты, длинная генерация)
#   2) prefill (SUITE=long: длинные промпты, prefill-ручки)
# Каждый свип сам бэкапит/восстанавливает muse.json и перезапускает сервер;
# результаты — bench_sweep_muse/<вариант>.json + summary.md,
#              bench_sweep_muse_prefill/<вариант>.json + summary.md.
#
# Запуск (лучше в tmux/screen/nohup):
#   API_KEY=... ./night_muse.sh
#   SKIP_DECODE=1 ./night_muse.sh
#   REPEAT=1 ./night_muse.sh
# ============================================================================
set -uo pipefail

STRATA_DIR="${STRATA_DIR:-$HOME/PolyStrata}"
LOG="$STRATA_DIR/night_muse-$(date +%Y%m%d-%H%M%S).log"
DECODE_OUT="${DECODE_OUT:-$STRATA_DIR/bench_sweep_muse}"
PREFILL_OUT="${PREFILL_OUT:-$STRATA_DIR/bench_sweep_muse_prefill}"
failures=()

step() {  # $1 = имя, $2.. = env assignments and command
  local name="$1"; shift
  echo "" | tee -a "$LOG"
  echo "=== [$name] старт ($(date +%H:%M:%S)) ===" | tee -a "$LOG"
  ( cd "$STRATA_DIR" && env "$@" ) >> "$LOG" 2>&1
  local rc=$?
  if (( rc != 0 )); then
    echo "=== [$name] НЕ УДАЛСЯ (exit $rc) — продолжаю ===" | tee -a "$LOG"
    failures+=("$name")
  else
    echo "=== [$name] готово ($(date +%H:%M:%S)) ===" | tee -a "$LOG"
  fi
}

echo "=== Muse ночной sweep: $(date) ===" | tee "$LOG"

if [[ "${SKIP_DECODE:-0}" != "1" ]]; then
  step decode OUT_DIR="$DECODE_OUT" KNOBS_PRESET=decode SUITE=decode ./bench_sweep_muse.sh
fi
if [[ "${SKIP_PREFILL:-0}" != "1" ]]; then
  step prefill OUT_DIR="$PREFILL_OUT" KNOBS_PRESET=prefill SUITE=long ./bench_sweep_muse.sh
fi

echo "" | tee -a "$LOG"
echo "=== ночь завершена: $(date) ===" | tee -a "$LOG"
for d in "$DECODE_OUT" "$PREFILL_OUT"; do
  [[ -f "$d/summary.md" ]] && echo "  $d/summary.md" | tee -a "$LOG"
done
if (( ${#failures[@]} > 0 )); then
  echo "ПАДЕНИЯ: ${failures[*]} (подробности в $LOG)" | tee -a "$LOG"
else
  echo "оба свипа прошли чисто" | tee -a "$LOG"
fi
