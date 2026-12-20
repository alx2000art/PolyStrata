#!/usr/bin/env bash
# ============================================================================
# bench_sweep.sh — автоматическая серия A/B-бенчмарков PolyStrata (Ubuntu).
#
# Методика:
#   1. ЭТАЛОН (00-all-off): конфиг со ВСЕМИ фичами форка выключенными.
#      Прогоняется дважды (01-all-off-b) — разница прогонов = пол шума.
#   2. ВСЁ ВКЛЮЧЕНО (10-all-on): рабочий конфиг 2026-11-02 (WORKING_SPEC:
#      read-heat/file-reads/attend-batch выключены по вердикту живой
#      нагрузки, stage2 512 включён) — суммарный эффект набора.
#   3. Для каждой фичи (20+): эталон + включена ТОЛЬКО эта фича.  Это
#      изоляция механизма против all-off — её вердикты НЕ равны «внедрять в
#      прод» (read-heat/file-reads выиграли на синтетике и проиграли в
#      живую); решение по фиче — дельта против РАБОЧЕГО конфига.
#
# Для каждого варианта скрипт сам переписывает "args" конфига, перезапускает
# сервер, ждёт загрузки модели (/health -> loaded:true) и снимает промпт-сьют
# ab_patches.py. В конце — таблица ПРИРОСТА каждой фичи против эталона
# (все-выкл) с вердиктом «реальный прирост / в пределах шума / замедляет».
# Никаких ручных сравнений не нужно.
#
# Почему повторы считаются так, а не «в лоб»: свип принудительно гасит
# --prompt-cache (см. apply_variant) — чекпоинты дают только разброс и отравляют
# ячейки частичными попаданиями, а повтор 1 остаётся вторым холодным замером.
# Поэтому prefill в сводке берётся из повтора 0, а decode — максимум по
# повторам: генерация «не в масть» драфтеру даёт вторую моду скорости (~x2
# медленнее) и без максимума ложно роняет вариант.
# Пол шума меряется дублем эталона на двух разных загрузках сервера.
#
# Запуск (долго, часы — лучше в tmux/screen):
#   chmod +x bench_sweep.sh
#   ./bench_sweep.sh
# Переопределение настроек — переменными окружения, напр.:
#   SUITE=poly OUT_DIR=~/bench2 ./bench_sweep.sh
#   FORCE=1 ./bench_sweep.sh        # перезаписать уже готовые прогоны
#   FULL=1 ./bench_sweep.sh         # все варианты, а не необходимый набор (это уже сутки)
#   NIGHT=1 ./bench_sweep.sh        # ночной набор на ~8 часов: 24 ячейки вокруг открытых вопросов
#   STORE_CHECK=0 ./bench_sweep.sh  # без HTTP-проверки дискового кэша разговоров (~10 мин в конце)
#
# Спека варианта — пары "ключ значение" для args движка, а кроме них:
#   ENV:NAME=VALUE / ENV:NAME=   переменная окружения движка, поставить/снять
#   DEL:--flag                   убрать аргумент из args (с его значением, если оно есть)
#   CFG:key=value / CFG:key=     ключ ВЕРХНЕГО уровня конфига (число/строка), поставить/снять — так
#                                включается серверное хранилище разговоров (conversation_store);
#                                ключи conversation_store* по умолчанию снимаются у каждой ячейки,
#                                чтобы прод-хранилище не писало файлы под весь свип
#
# Результаты: OUT_DIR/<вариант>.json, OUT_DIR/summary.md, OUT_DIR/sweep.log
# Конфиг strata-*.json на время свипа переписывается, в конце восстанавливается
# из бэкапа, сервер остаётся работать на исходных настройках.
# ============================================================================
set -uo pipefail

# ------------------------- настройки (можно перекрыть через env) ------------
STRATA_DIR="${STRATA_DIR:-$HOME/PolyStrata}"                  # каталог PolyStrata
CONFIG="${CONFIG:-$STRATA_DIR/strata-dsv4-ud-iq2_xxs.json}"   # live-конфиг модели
# версия = коммит, из которого запущен скрипт; "-dirty" = файл правлен руками
SWEEP_VERSION="${SWEEP_VERSION:-$(git -C "$STRATA_DIR" describe --always --dirty 2>/dev/null || echo not-git)}"
AB="${AB:-$STRATA_DIR/ab_patches.py}"                         # где лежит ab_patches.py
OUT_DIR="${OUT_DIR:-$STRATA_DIR/bench_sweep}"
API_KEY="${API_KEY:-}"              # ключ: из окружения или поля api_key конфига (блок проверок ниже)
SUITE="${SUITE:-poly}"              # poly = long + doc-30k: большой вход даёт чистый prefill-сигнал
SUITE_WARM="${SUITE_WARM:-long}"    # сьют прогрева: long хватало, doc-30k на прогрев не нужен
REPEAT="${REPEAT:-2}"               # 2 повтора: prefill в сводке берётся из повтора 0 (холодного),
                                    # decode — максимум по повторам (защита от «лотереи драфта»)
WARMUP="${WARMUP:-3}"
TEMPERATURE="${TEMPERATURE:-0.0}"
SEED="${SEED:-42}"
THINKING="${THINKING:-off}"         # off = --no-thinking (меньше разброса), on = как в проде
TIMEOUT_S="${TIMEOUT_S:-1800}"      # таймаут одного запроса, с
BOOT_TIMEOUT="${BOOT_TIMEOUT:-3600}"  # сколько ждать загрузки модели, с
STOP_WAIT="${STOP_WAIT:-90}"        # сколько ждать остановки старого сервера, с
WARM_PASSES="${WARM_PASSES:-1}"     # полных проходов сьюта без записи перед первым замером
                                    # (греет файловый кэш GGUF; одного хватает — остаточное
                                    # смещение первого варианта гасят контролы 15/99 и пары)
FORCE="${FORCE:-0}"
ONLY="${ONLY:-}"                    # ONLY="77,78" - гнать только эти варианты (по номеру или подстроке имени);
                                    # c NOW=1 поднимает их в начало списка.  Пусто = все.
NIGHT="${NIGHT:-0}"                 # NIGHT=1 - ночной набор на ~8 часов: 24 ячейки (контроли, хранилище,
                                    # графы, prompt-batch, пути чтения, пул/резерв, CPU-лейн).  =1 ONLY=... ниже;
                                    # свой ONLY не перекрывается.
if [[ "$NIGHT" == "1" && -z "$ONLY" ]]; then
  FULL=1
  # Полные имена, а не номера: ONLY совпадает подстрокой, и "50" поймало бы 50-on-stage2-512,
  # "10" — 57-on-share100, "12" — 73-on-stage128 и т.д.
  ONLY="00-all-off,01-all-off-b,10-all-on,11-store,12-store-idle,13-cache-pin,14-no-x4,15-all-off-m,37-on-lossless,36-eta-pb2048,38-eta-pb4096-read,39-eta-pb4096,44-readheat,45-readfill,46-pcie35,47-spin20,49-pooleveloff,50-reserve320,53-eta-nographs,54-eta-tailskipall,67-eta-threads20,68-eta-ram0,69-eta-graphs,80-eta-iq256off,87-reserve256,90-idx-mma2,32-attend-batch2,33-idx-mma3,94-graphs,99-all-off-c"
  # Прод не фризит кэш экспертов: ночной набор меряет прод-подобную скорость (без фриза decode ~+18%).
  # Повторы тогда дрейфуют по раскладке кэша, поэтому детерминизм в этом режиме не проверяется
  # (см. SWEEP_DET_SKIP в цикле); decode в сводке и так берётся максимумом по повторам.
  SWEEP_FREEZE="${SWEEP_FREEZE:-0}"
  export SWEEP_FREEZE
fi
# Отладочные ключи движка, экспортированные в оболочке (STAGE2_DEBUG и т.п.), протекают в сервер и
# движок всех ячеек: они стоят синки и печатают мусор в лог, к тому же сравнивают «включённый дебаг» с
# самим собой.  Свип их снимает у себя; ячейка, которой ключ нужен, задаёт его через ENV: в спеке.
# SWEEP_STRIP_DEBUG=0 оставляет как есть.
SWEEP_STRIP_DEBUG="${SWEEP_STRIP_DEBUG:-1}"
if [[ "$SWEEP_STRIP_DEBUG" == "1" ]]; then
  unset STRATA_POLY_STAGE2_DEBUG STRATA_POLY_SAMPLE_DEBUG STRATA_POLY_GRAPH_STATS STRATA_EAGLE_DEBUG \
        STRATA_REQUEST_LINES STRATA_POLY_LOOP_WATCH STRATA_POLY_MMQ_DEBUG STRATA_POLY_MMQ_TYPES \
        STRATA_POLY_ROUTE_DUMP STRATA_POLY_TOPK_STATS STRATA_POLY_POOL_SELFTEST STRATA_FATTN STRATA_FDEC \
        STRATA_NO_MMVQ_ROWS2 STRATA_POLY_SCORE_CONTEXT STRATA_POLY_SCORE_MIB STRATA_LOGP_DEBUG \
        STRATA_FREEZE_EXPERTS
fi
WARM_CHECK="${WARM_CHECK:-1}"       # префлайт: файл-режим warm_start — пин читается на старте, запрос с
                                    # совпадающим префиксом переиспользует его (reused >= 2048). 0 = пропустить;
                                    # WARM_CHECK_ONLY=1 — только проверка, без свипа (конфиг восстанавливается).
BUDGET_CHECK="${BUDGET_CHECK:-1}"   # гейт скорости после свипа: steady-state мс/токен и префилл на прод-конфиге
                                    # (tools/decode_budget.py; MS_TOKEN / FLOOR_PREFILL_TPS задают пол)
WARM_CHECK_ONLY="${WARM_CHECK_ONLY:-0}"
STORE_CHECK="${STORE_CHECK:-1}"   # после ячеек: HTTP-сценарий хранилища разговоров (два чата, возврат,
                                  # простой, остановка сервера; tools/session_store_check.py). 0 = пропустить
WARM_CHECK_PROMPT="${WARM_CHECK_PROMPT:-}"   # текстовый файл для пина (>= 2048 токенов); иначе синтетический

# ------------------------- фичи форка (docs/FORK_FEATURES.ru.md) ------------
# Формат: "имя|--ключ|значение-ВКЛ|значение-ВЫКЛ".
# значение-ВКЛ должно совпадать с тем, что стоит (или стояло бы по умолчанию)
# в вашем рабочем конфиге; значение-ВЫКЛ — документированное "off".
FEATURES=(
  "read-overlap|--read-overlap|1|0"
  "file-reads|--file-reads|1|0"
  "read-heat|--read-heat|1|0"
  "attend-batch|--attend-batch|1|0"
  "group-heads-16|--group-heads|16|8"
  "q8-dequant|--q8-dequant|1|0"
  "attend-chunks|--attend-chunks|1|0"
  "idx-mma|--idx-mma|1|0"
  "cpu-tiled|--cpu-tiled|1|0"
  "lookup|--lookup|8|0"
  "stage2|--stage2-mib|512|0"
)

# Рабочий конфиг 2026-11-02 — эталон для «поверх всего набора» (10-all-on и
# крутки-on).  Отличия от таблицы выше: read-heat и file-reads на живой
# нагрузке ЗАМЕДЛЯЮТ (вердикт свипа 11-01 на синтетике не перенёсся) — в
# проде 0; attend-batch в проде 0; stage2 512 включён.  only-ячейки остались
# против all-off: это изоляция механизма, не рекомендация.
WORKING_SPEC="--read-overlap 1 --file-reads 0 --read-heat 0 --attend-batch 0
--group-heads 16 --q8-dequant 1 --attend-chunks 1 --idx-mma 1 --cpu-tiled 1
--lookup 0 --stage2-mib 512"

split_feat() {  # "имя|--ключ|ВКЛ|ВЫКЛ" -> FEAT_NAME/FEAT_KEY/FEAT_ON/FEAT_OFF.
  # Разбор чистыми подстановками параметров: без read/IFS/herestring — на боксе
  # они отдали пустые поля (пустые спеки свипов 10-31 при рабочем массиве),
  # здесь разбор не зависит ни от окружения, ни от версии шелла.
  FEAT_NAME="${1%%|*}"
  local rest="${1#*|}"
  FEAT_KEY="${rest%%|*}"
  rest="${rest#*|}"
  FEAT_ON="${rest%%|*}"
  FEAT_OFF="${rest#*|}"
}

all_off_spec() {  # все фичи ВЫКЛ — эталон
  local out="" e
  for e in "${FEATURES[@]}"; do
    split_feat "$e"
    out+=" $FEAT_KEY $FEAT_OFF"
  done
  echo "${out# }"
}

all_on_spec() {  # все фичи ВКЛ (ваш рабочий набор)
  local out="" e
  for e in "${FEATURES[@]}"; do
    split_feat "$e"
    out+=" $FEAT_KEY $FEAT_ON"
  done
  echo "${out# }"
}

only_on_spec() {  # $1 = имя фичи: эталон + включена только она
  local want="$1" out="" e
  for e in "${FEATURES[@]}"; do
    split_feat "$e"
    if [[ "$FEAT_NAME" == "$want" ]]; then out+=" $FEAT_KEY $FEAT_ON"; else out+=" $FEAT_KEY $FEAT_OFF"; fi
  done
  echo "${out# }"
}

# ------------------------- варианты -----------------------------------------
VARIANTS=()
VARIANTS+=("00-all-off|$(all_off_spec)")     # ЭТАЛОН: всё выключено
VARIANTS+=("01-all-off-b|$(all_off_spec)")   # эталон ещё раз — пол шума
VARIANTS+=("10-all-on|$WORKING_SPEC")       # рабочий конфиг 2026-11-02 (эталон набора)
# --- дисковый кэш разговоров (серверный ключ conversation_store; в спеке — CFG:key=value): ячейки проверяют,
# что включённое хранилище не ломает запросы, не съезжает по ответам (детерминизм повторов) и попадает в
# бюджеты.  Свип гасит --prompt-cache, поэтому возврат идёт по живому концу файла, а не по чекпоинтам.
# Механику save/restore/idle/exit проверяет store_check() после ячеек.  Каталоги — свои у каждой ячейки и
# чистятся на старте свипа (иначе прошлый прогон подставил бы свои чаты вместо чтения).
VARIANTS+=("11-store|$WORKING_SPEC CFG:conversation_store=$OUT_DIR/store CFG:conversation_store_idle_s=-1 CFG:conversation_store_max_mib=4096")
VARIANTS+=("12-store-idle|$WORKING_SPEC CFG:conversation_store=$OUT_DIR/store-idle CFG:conversation_store_idle_s=2 CFG:conversation_store_max_mib=4096")
# --- четырёхстрочные ядра CPU-экспертов (порт #298-серии апстрима, dot_x4): декод загружает активацию
# один раз на 4 весовых строки (Q8_K — байт на значение, IQ2_XS — 2.3 бита).  Включены по умолчанию,
# первый вызов сверяет биты с vec_dot на реальных строках и при расхождении сам откатывается
# (в логе строка "the four-row kernel for expert type N").  Ячейка гасит их для A/B с 10-all-on.
VARIANTS+=("14-no-x4|$WORKING_SPEC ENV:STRATA_POLY_X4=0")
# --- стейджинг чекпоинтов через pinned-буферы (порт #298): эффект виден только при живом
# --prompt-cache (чекпоинты = отметки turn-opener'ов).  Ячейка называет ключ сама, и force
# уступает ей.  Сравнение с 10-all-on по префиллу повтора 0 (холодное чтение с чекпоинтами
# и стейджингом в обоих; повторы 1+ этой ячейки попадают в чекпоинты и отсеиваются гардом).
VARIANTS+=("13-cache-pin|$WORKING_SPEC --prompt-cache 6")
# --- дверной звонок (ветка feat/doorbell, STRATA_POLY_BELL=1): карточка маршрутизирует слой сама, промахи
# кэша звенят в pinned-структуру, хост считает их воркерами, пока карточка множит кэшные.  Опытная ячейка:
# запускать руками ONLY=96-bell ./bench_sweep.sh (в NIGHT не входит — сначала живая проверка).
VARIANTS+=("96-bell|$WORKING_SPEC ENV:STRATA_POLY_BELL=1")
# Драфтер и расширенный вокаб: 10-all-on уже несёт драфтер (он в args конфига);
# 16 снимает его для прямого A/B скорости с/без; 17 — сайдкар расширенного
# вокаба (--vocab-ext), 18 — явный путь драфтера (если конфиг без него).
DRAFT_MODEL="${DRAFT_MODEL:-$HOME/models/DeepSeek-V4-Flash-0731-eagle3.gguf}"
VOCAB_EXT="${VOCAB_EXT:-$HOME/models/vocab_ext_test.gguf}"
VARIANTS+=("16-no-drafter|$WORKING_SPEC DEL:--draft-model")
[[ -f "$DRAFT_MODEL" ]] && VARIANTS+=("18-drafter|$WORKING_SPEC --draft-model $DRAFT_MODEL")
[[ -f "$VOCAB_EXT" ]] && VARIANTS+=("17-vocab-ext|$WORKING_SPEC --vocab-ext $VOCAB_EXT")
i=20
for e in "${FEATURES[@]}"; do
  split_feat "$e"
  VARIANTS+=("${i}-only-${FEAT_NAME}|$(only_on_spec "$FEAT_NAME")")
  i=$((i + 1))
done
VARIANTS+=("15-all-off-m|$(all_off_spec)")   # контроль дрейфа в середине свипа
# --- дополнительные варианты (крутки) ---------------------------------------
# stage2 (второй staging-буфер). БАЗА флага живёт в FEATURES ("stage2"):
# эталон/all-on/only-ячейки получают его из спеки (0 или 512), крутки ниже
# перекрывают значение на месте (apply_variant правит существующий ключ, без
# дубликатов). Без этого строка конфига с --stage2-mib 512 протекла бы во все
# "выкл"-варианты (ночь 10-31: все 17 вариантов прошли с одним прод-конфигом).
# На бинарнике без stage2 крутки не поднимутся и будут пропущены.
# --- stage2 (второй staging-буфер). Реабилитирован 2026-10-31: «гонка» T1 была
# предсуществующим дрейфом тёплого состояния (кэш → другой сплит CPU/GPU и
# границы раундов → другой float-порядок) — контроль показал тот же дрейф при
# --stage2-mib 0; семантическая валидация 6/6 чисто на обоих режимах. База
# флага в FEATURES (эталоны гасят его явно), крутки перекрывают на месте.
VARIANTS+=("50-on-stage2-512|$WORKING_SPEC")                     # один в один 10-all-on — мера шума
VARIANTS+=("51-on-stage2-256|$WORKING_SPEC --stage2-mib 256")    # меньше отъёма кэша
VARIANTS+=("52-eta-stage2-512|$(all_off_spec) --stage2-mib 512")  # механизм в чистоте
# --- доля CPU-пула (поверх ВСЕГО НАБОРА: «фикс против auto» на проде).
# ВАЖНО: --cpu-tiled сам по себе булев (0/1) — "0.7" через atoi() = тихое
# ВЫКЛЮЧЕНИЕ tiled; долей работ рулит --cpu-share (auto = движок балансирует
# сам по таймингам). В проде ключа нет = auto, так что утечки в другие ячейки нет.
# --- собственное mma-ядро Q3_K продуктов (--expert-mma, ветка feat/expert-mma).  На бинарнике без
# флага сервер не поднимется и вариант будет пропущен с записью в лог.
VARIANTS+=("58-eta-expertmma|$(all_off_spec) --expert-mma 1")   # механизм в чистоте против эталона
VARIANTS+=("59-on-expertmma|$WORKING_SPEC --expert-mma 1")     # поверх всего набора
VARIANTS+=("55-on-share50|$WORKING_SPEC --cpu-share 0.5")
VARIANTS+=("56-on-share70|$WORKING_SPEC --cpu-share 0.7")
VARIANTS+=("57-on-share100|$WORKING_SPEC --cpu-share 1.0")
# поверх ЭТАЛОНА — прочие крутки (раскомментируйте нужное):
# VARIANTS+=("40-eta-pb2048|$(all_off_spec) --prompt-batch 2048")
# VARIANTS+=("41-eta-tailskip0|$(all_off_spec) --tail-skip 0")
# VARIANTS+=("42-eta-nocache|$(all_off_spec) --prompt-cache 0")
# VARIANTS+=("43-eta-stageread4096|$(all_off_spec) --stage-read-mib 4096")
# поверх ВСЁ-ВКЛЮЧЕНО — эффект крутки на рабочем конфиге:
# VARIANTS+=("45-on-pb2048|$(all_on_spec) --prompt-batch 2048")
# VARIANTS+=("46-on-convcache0|$(all_on_spec) --conversation-cache-mib 0")
# --- новые опции 2026-11-17: env-ключи движка (ENV:NAME=value; ENV:NAME= снимает) и
# экономика драфтера (DEL:--draft-model).  SCORE_CONTEXT здесь меряется только по скорости и
# отсутствию падений — его порчу на >30k промптах свип не докажет (для этого diag_run на doc-30k
# с семантической проверкой).  FREEZE на 16 ГБ может упасть на росте KV — вариант запишет фейл.
VARIANTS+=("60-eta-scorectx|$(all_off_spec) ENV:STRATA_POLY_SCORE_CONTEXT=30720")
VARIANTS+=("61-on-scorectx|$WORKING_SPEC ENV:STRATA_POLY_SCORE_CONTEXT=30720")
VARIANTS+=("62-eta-freeze|$(all_off_spec) ENV:STRATA_FREEZE_EXPERTS=1")
VARIANTS+=("63-on-freeze|$WORKING_SPEC ENV:STRATA_FREEZE_EXPERTS=1")
VARIANTS+=("64-eta-nodraft|$(all_off_spec) DEL:--draft-model")
VARIANTS+=("65-on-nodraft|$WORKING_SPEC DEL:--draft-model")
VARIANTS+=("66-on-lmq8off|$WORKING_SPEC ENV:STRATA_EAGLE_LM_Q8=0")
VARIANTS+=("99-all-off-c|$(all_off_spec)")   # контроль дрейфа (stage2 гасится самой спекой эталона)
# --- открытые клетки ревью 2026-11-23: размеры стейджинга, guess-reader, swap-settle.
# Их не было в свипе 11-11 (там --ram-experts-mib 6144 не менялся, --stage-mib 512 во всех ячейках,
# --expert-swaps не задавался = дефолт 64, STRATA_POLY_STAGE_SPEC не использовался).
# Каждая клетка ниже задаёт --stage-mib и --expert-swaps ЯВНО: apply_variant не сбрасывает ключ,
# которого нет в спеке, поэтому значение предыдущей ячейки протекло бы в следующую (класс «stale args»).
VARIANTS+=("70-on-stagespec32|$WORKING_SPEC --stage-mib 512 ENV:STRATA_POLY_STAGE_SPEC=32")
VARIANTS+=("71-on-stagespec16|$WORKING_SPEC --stage-mib 512 ENV:STRATA_POLY_STAGE_SPEC=16")
VARIANTS+=("72-on-stagespec0|$WORKING_SPEC --stage-mib 512 ENV:STRATA_POLY_STAGE_SPEC=0")
VARIANTS+=("73-on-stage128|$WORKING_SPEC --stage-mib 128")
VARIANTS+=("74-on-stage2048|$WORKING_SPEC --stage-mib 2048")
VARIANTS+=("75-on-swaps0|$WORKING_SPEC --stage-mib 512 --expert-swaps 0")
VARIANTS+=("76-on-swaps16|$WORKING_SPEC --stage-mib 512 --expert-swaps 16")
# Без полной синхронизации swap-стрима на старте токена (STRATA_POLY_SWAP_SYNC=0): слоты остаются
# зарезервированы до прихода события, follow() берёт приземлившиеся - токен не ждёт хост.
VARIANTS+=("77-on-swapnosync|$WORKING_SPEC ENV:STRATA_POLY_SWAP_SYNC=0")
# Один граф на пару «хвост слоя + голова следующего» вместо двух (STRATA_POLY_MERGE=1): 43 запуска
# cudaGraphLaunch на токен вместо 86.  Проверять вместе с 78-79 (контроль) - ломание захвата видно сразу.
VARIANTS+=("78-on-merge|$WORKING_SPEC ENV:STRATA_POLY_MERGE=1")

# --- CPU lane: родные iq256-ядра (iq_avx2.cpp) в poly.  Пара 80/81 меряет эффект, 82 отделяет down-проекции
# (STRATA_POLY_IQ256_DOWN=0 оставляет их на ggml).  80 — та же рабочая спека, что 10-all-on: контроль дрейфа
# рядом с 81, иначе разница между 10-all-on и 81 была бы разницей во времени, а не в лейне.
# 83/84: AVX-512-ядра (iq_avx512.cpp) от двух токенов (83, правило ядра) и на одиночном токене (84).
VARIANTS+=("80-eta-iq256off|$WORKING_SPEC")
VARIANTS+=("81-on-iq256|$WORKING_SPEC ENV:STRATA_POLY_IQ256=1")
VARIANTS+=("82-on-iq256-gu|$WORKING_SPEC ENV:STRATA_POLY_IQ256=1 ENV:STRATA_POLY_IQ256_DOWN=0")
VARIANTS+=("83-on-iq256-512|$WORKING_SPEC ENV:STRATA_POLY_IQ256=1 ENV:STRATA_POLY_IQ512=1")
VARIANTS+=("84-on-iq512-min1|$WORKING_SPEC ENV:STRATA_POLY_IQ256=1 ENV:STRATA_POLY_IQ512=1 ENV:STRATA_POLY_IQ512_MIN=1")

# --- lossless-батарея 2026-11-24: ручки, которые ещё не мерили. Ячейки стоят ПОСЛЕДНИМИ в списке,
# потому что apply_variant не сбрасывает аргумент, которого нет в спеке: каждая задаёт все три ручки
# явно (-1/0 = дефолты движка), чтобы значение предыдущей ячейки не протекло в следующую.
PHYS_CORES=$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
if ! [[ "${PHYS_CORES:-0}" =~ ^[1-9][0-9]*$ ]]; then PHYS_CORES=$(nproc); fi
# ctx-cap 131072, как в проде, а не 32768: при 32k длинный промпт + max_new упирается в контекст и падает
# (doc-30k и живые чаты 50k+), а нам нужны настоящие длинные чтения.  Цена — KV-бюджет 871 МиБ вместо 215,
# то есть ~650 МиБ меньше кэшу экспертов; поэтому lossless-ячейки меряются на прод-раскладке, а не на
# «выжатой под кэш».  92-ctxfull (--ctx-cap 0 = auto до потолка модели) остаётся отдельной пробой.
LOSSLESS_BASE="$WORKING_SPEC --attend-batch 0 --idx-mma 1 --idx-fused 0 --ctx-cap 131072 --prompt-batch 2048 --expert-swaps 64 --vram-reserve-mib 512 --threads 16 --cpu-share -1"
# 37 — сама lossless-база: кластер 44-50/87 меряется против неё (у них общие пины pb2048/expert-swaps/
# threads/cpu-share/резерв), а не против 80, с которым они расходятся ещё и этими пинами.
VARIANTS+=("37-on-lossless|$LOSSLESS_BASE")
VARIANTS+=("85-no-cpu|$LOSSLESS_BASE --cpu-share 0")   # CPU-лейн не делит DDR-полосу со стейджингом
VARIANTS+=("86-threads-all|$LOSSLESS_BASE --threads 0")   # все логические (32) против 16 физических в проде
VARIANTS+=("87-reserve256|$LOSSLESS_BASE --vram-reserve-mib 256")   # свободные МиБ карты — кэшу экспертов
# 92 — четыре победителя 2026-11-29 вместе (spin/pcie/reserve/topup, каждая +7..+11% одна): складываются
# они или садятся на одну IO-полосу — это вопрос стека, а не отдельных ручек.  Прод-кандидат.
VARIANTS+=("92-combo-decode|$LOSSLESS_BASE --vram-reserve-mib 256 ENV:STRATA_POLY_SPIN=400000 ENV:STRATA_POLY_PCIE_FRAC=0.35 ENV:STRATA_POLY_POOL_TOPUP=0")

# --- 2026-11-24, по профилю [moe]: половина вычисляемых экспертов идёт на CPU (18 мс/токен), потому что
# STRATA_FREEZE_EXPERTS отключает всю адаптацию кэша (follow/start_swaps/mind_vram/grow_cache). 88 снимает
# фриз (ENV:NAME= без значения; apply_variant не даёт свипу вернуть его обратно). 89-95 — по одной ручке
# каждая, и каждая ячейка САМА выставляет остальные в прод-значения: apply_variant не сбрасывает аргумент,
# которого нет в спеке, и иначе 90 мерил бы idx-mma2 вместе с attend-batch из 89 (класс «stale args»).
# --vram-reserve-mib 512 в базе, а не дефолт: 87-reserve256 оставлял 256 следующим ячейкам, и
# 94-graphs падал на cudaGraphInstantiate OOM (docs/Q8_KV.md: графу нужно больше, чем 256 МиБ запаса).
# --no-graphs в базу не входит: разбор спеки идёт парами «ключ значение», а голый флаг его рассинхронизирует;
# он и так стоит в конфиге, а 94 снимает его DEL: — поэтому 94 стоит последней, чтобы не протечь дальше.
VARIANTS+=("88-no-freeze|$LOSSLESS_BASE ENV:STRATA_FREEZE_EXPERTS=")
VARIANTS+=("89-attend-batch1|$LOSSLESS_BASE --attend-batch 1")
VARIANTS+=("90-idx-mma2|$LOSSLESS_BASE --idx-mma 2")
VARIANTS+=("91-idx-fused|$LOSSLESS_BASE --idx-fused 1")
# --- ветка feat/dsv4-updates (2026-12-21): два новых A/B-ядра апстрима за ручками; каждая клетка сама
# выставляет все пины LOSSLESS_BASE (--attend-batch 0/--idx-mma 1 из базы перекрываются в спеке парой
# «ключ значение», stale args не протекают).  Остальные изменения ветки — без ручек и работают во всех
# клетках на новой сборке: hc_mix читает строку один раз на 2-7 строк (upstream a2274a245), pair()
# shared-эксперта на окне 2-8 токенов (upstream 8580f4a3a), пропуск warm-up раунда драфтера со свапами
# (upstream 9da6ae978) и in-range id вместо sentinel n_expert в route_kernel/bell (upstream 12b879958);
# их вклад виден как сдвиг 37/80 против прошлых прогонов, отдельной клетки у них нет.
# 32-attend-batch2: upstream fb83adb1a — внимание prompt-батча на тензорных ядрах (32 головы на блок,
# 8 варпов, ключи по 32 через два буфера, 512 значений на голову, только fp16 KV: с --kv q8_0 падает на
# наш путь).  Сравнивать префилл (повтор 0) с 37-on-lossless (--attend-batch 0, наш group-heads mma) и
# 89-attend-batch1 (пары токенов); декод окно (<= 8 строк) не трогает, там разницы быть не должно.
# 33-idx-mma3: upstream 0388ebdb8 — скорер индексатора для prompt-батча (64 головы, 16 ключей на плитку,
# запросы hi/lo половинами); декод остаётся на нашем mma-ядре; префилл сравнивать с 90-idx-mma2 (наш mma
# везде) и 37 (idx-mma 1).  Суммы в другом порядке (запросы половинами hi+lo): логиты и изредка пики
# top-k могут отличаться в младших битах.
# Запуск: ONLY="32-attend-batch2,33-idx-mma3" ./bench_sweep.sh  (обе есть в _essential, FULL=1 не нужен).
VARIANTS+=("32-attend-batch2|$LOSSLESS_BASE --attend-batch 2")
VARIANTS+=("33-idx-mma3|$LOSSLESS_BASE --idx-mma 3")
# 92/93 — VRAM для кэша экспертов без потери префилла и цена компромисса.  prompt-batch 2048 держит под
# префилл ~2.9 ГБ VRAM (rows_ = min(prompt_batch, max_context) x ~1.4 МиБ) и в декоде тоже; ctx-cap режет
# KV-бюджет (132768 -> 871 МиБ, 32768 -> 215 МиБ), префилл не трогая.  93 — НЕ рекомендация: сколько
# теряет префилл и сколько выигрывает декод, если отдать эти 1.4 ГБ кэшу.
VARIANTS+=("92-ctxfull|$LOSSLESS_BASE --ctx-cap 0")
VARIANTS+=("93-pb1024|$LOSSLESS_BASE --prompt-batch 1024")
# 95 — вдвое агрессивнее свапы: кэш тянет горячий набор во время ответа (~8 ГБ VRAM, ~580 слотов).
# 94 — последняя: по профилю без фриза ждать GPU стало ~15.7 мс/токен при десятках запусков на слой, а в
# конфиге стоит --no-graphs; 94 возвращает графы (DEL снимает флаг).  Последняя — чтобы графы не протекли.
# 96-98: клетки для поиска той записи, которая ломает ответы (94 с графами отвечала пустым токеном на
# каждый промпт).  Заграфена ровно одна часть: t - хвост слоя, s - shared-эксперт, h - голова.
VARIANTS+=("79-graph-logits|$LOSSLESS_BASE ENV:STRATA_GRAPH_PARTS=l DEL:--no-graphs")
# 44/45: кэш экспертов из роутинга самого запроса.  45 — новая дозаливка (STRATA_POLY_READ_FILL):
# после чтения промпта кэш переставляется по его собственной маршрутизации и замирает на ответ —
# детерминированно на запрос.  44 — старый read-heat (тепло в recent_, но follow() двигает кэш во
# время ответа, по темпу машины): это потолок, с которым сверяем дозаливку.
VARIANTS+=("44-readheat|$LOSSLESS_BASE --read-heat 1")
VARIANTS+=("45-readfill|$LOSSLESS_BASE ENV:STRATA_POLY_READ_FILL=1")
# 46/47 — идеи Basalt: GPU забирает часть CPU-экспертов по PCIe во время CPU-фазы (pcie_frac), и
# длинный спин пула (Basalt 20 мс против нашего 1 мс; 400000 пауз ≈ 20 мс здесь).
VARIANTS+=("46-pcie35|$LOSSLESS_BASE ENV:STRATA_POLY_PCIE_FRAC=0.35")
VARIANTS+=("47-spin20|$LOSSLESS_BASE ENV:STRATA_POLY_SPIN=400000")
# 48 — prompt skip (Basalt): строки дальше 2668 от конца чтения не идут выше последнего сжатого слоя.
# Только длинные промпты (poly/long) и только если у модели есть хвост window-only слоёв: старт движка
# печатает "prompt skip: ... stop at layer N" (N = n_layer, если такого хвоста нет).
VARIANTS+=("48-prompskip|$LOSSLESS_BASE ENV:STRATA_POLY_PROMPT_SKIP=2668")
# 49/50 — то, что карта держит свободным.  49 — выключить дотягивание пула (STRATA_POLY_POOL_TOPUP=0:
# память, освобождённая самой загрузкой, остаётся у карты) — контроль для 80, где дотягивание включено.
# 50 — резерв 320 вместо 512 МиБ: +192 МиБ кэшу (~21 эксперт), ступенька ночного бенча 256 давала +1.9%.
# Теперь ctx 131072, как в проде, но графы в этой базе выключены (--no-graphs из конфига), так что 320
# проверяется без графов; 94 вернёт графы на резерве 512 — если 50 выигрывает, графам придётся искать
# свои 512 из другого места (смотреть cudaGraphInstantiate: out of memory в логе движка).
VARIANTS+=("49-pooleveloff|$LOSSLESS_BASE ENV:STRATA_POLY_POOL_TOPUP=0")
VARIANTS+=("50-reserve320|$LOSSLESS_BASE ENV:STRATA_POLY_VRAM_RESERVE=320")
VARIANTS+=("96-graph-tail|$LOSSLESS_BASE ENV:STRATA_GRAPH_PARTS=t DEL:--no-graphs")
VARIANTS+=("97-graph-shared|$LOSSLESS_BASE ENV:STRATA_GRAPH_PARTS=s DEL:--no-graphs")
VARIANTS+=("98-graph-head|$LOSSLESS_BASE ENV:STRATA_GRAPH_PARTS=h DEL:--no-graphs")
VARIANTS+=("94-graphs|$LOSSLESS_BASE DEL:--no-graphs")
# 69 — графы на ПРОД-аргументах: 94 против 80 — нечестная пара (LOSSLESS_BASE пинит --prompt-batch 2048,
# --expert-swaps 64, threads/cpu-share и резерв), а pb меняет кэш экспертов и через --tail-skip 4 (отбрасывает
# "вне VRAM") другие суммы: 0.5-3 логита при том же top-1.  ctx-cap теперь 131072 в обоих — не он разводит.
# 69 = WORKING_SPEC без пинов + графы: пара 80↔69 меряет только графы (номер свободный; 89 занят
# attend-batch1, и ONLY по подстроке "89" тянул обе ячейки).  Зонд логитов прямым запуском
# (tools/graph_parts_bisect.sh) показал: при одинаковых аргументах графы и прямые запуски побитово равны.
VARIANTS+=("69-eta-graphs|$WORKING_SPEC DEL:--no-graphs")
# 53 — контроль к 80 (конфиг с графами): те же аргументы, графы выключены.  Пара 80↔53 отвечает
# «графы ускоряют или замедляют» без примеси hit-рейта: у обоих одна нагрузка и один кэш.
VARIANTS+=("53-eta-nographs|$WORKING_SPEC --no-graphs")
# 54 — tail-skip по рангу (STRATA_POLY_TAIL_SKIP_ALL): выбрасывается место 4+ у роутера независимо от того,
# в VRAM эксперт или нет.  Сравнивать с 80: скорость (должна не упасть) и ответы (должны перестать зависеть
# от состояния кэша — это и есть замена лоссовой ручки на детерминированную).
VARIANTS+=("54-eta-tailskipall|$WORKING_SPEC ENV:STRATA_POLY_TAIL_SKIP_ALL=1")
# 39 — префилл упирается в PCIe, не в ALU: на вызов 2048 строк слой читает все 256 экспертов (2.4 ГиБ),
# 43 слоя ~ 101 ГиБ, при 500 tok/s это ~25 ГБ/с против ~28 у PCIe 4.0 x16.  pb1024 дал -25% префилла
# (вдвое больше вызовов, каждый всё равно читает почти всё), значит в обратную сторону должен помогать
# потолок: 4096 строк за вызов — вдвое меньше повторных чтений тех же экспертов.
VARIANTS+=("39-eta-pb4096|$WORKING_SPEC --prompt-batch 4096")
# 36 — контроль к 39: 2048 строк за вызов.  Сравниваем не только скорость, но и процент попаданий
# в кэш экспертов (сервер печатает его в конце ответа: "expert cache N% hit"): если с 4096 он падает —
# дело в VRAM под скретч, если нет — в вытеснении page cache.
VARIANTS+=("36-eta-pb2048|$WORKING_SPEC --prompt-batch 2048")
# 38 — то же с более широким чтением: раунд 4096 строк требует и буфера побольше
VARIANTS+=("38-eta-pb4096-read|$WORKING_SPEC --prompt-batch 4096 --stage-read-mib 3072")
# 67/68 — балансировка CPU-лейна: nvtop на декоде показывает карту на 73% и процесс на ~10.4 ядрах из 16,
# то есть простаивает и карта, и шесть ядер.  CPU-лейн при этом упирается не в ядра, а в полосу RAM
# (43 слоя x ~9 экспертов x 0.39 промахов x 9.2 МиБ ~ 1.4 ГиБ/токен = ~40 ГБ/с).  Отсюда две пробы:
# 67 — SMT (20 потоков против 16 физических), 68 — путь RAM-пула без лишней копии (--ram-experts-mib 0,
# эксперты идут из page cache прямо в прижатый буфер).
VARIANTS+=("67-eta-threads20|$WORKING_SPEC --threads 20")
VARIANTS+=("68-eta-ram0|$WORKING_SPEC --ram-experts-mib 0")
# 95 — графы только на маршрутизаторе карты (c): единственная часть, для которой не было ячейки.  Бисект
# расхождения ответов 94 против 80 идёт по частям: 98 голова+внимание, 96 хвост слоя, 97 shared-эксперт,
# 79 логиты, 95 card_moe.  Часть, которая одна меняет ответ, и есть подозреваемая.
VARIANTS+=("95-graph-cardmo|$LOSSLESS_BASE ENV:STRATA_GRAPH_PARTS=c DEL:--no-graphs")

# По умолчанию — только необходимый набор: эталон и ручки, решения по которым ещё нет, и ячейка хранилища
# разговоров (11-store: включённый кэш не должен ломать запросы и ответы).  FULL=1 гоняет все варианты
# (ночной обзор).  ONLY по-прежнему выбирает из этого списка.
if [[ "${FULL:-0}" != "1" ]]; then
    _essential=$'\n80-eta-iq256off\n53-eta-nographs\n44-readheat\n45-readfill\n47-spin20\n87-reserve256\n54-eta-tailskipall\n39-eta-pb4096\n36-eta-pb2048\n11-store\n32-attend-batch2\n33-idx-mma3\n'
    keep=()
    for entry in "${VARIANTS[@]}"; do
        name="${entry%%|*}"
        [[ "$_essential" == *$'\n'"$name"$'\n'* ]] && keep+=("$entry")
    done
    VARIANTS=("${keep[@]}")
    unset _essential keep
fi

# ONLY: оставить только выбранные варианты.  NOW=1 - те же, но первыми (контроли 00/01/15/99 и
# рабочая спека уходят в конец, чтобы быстрый прогон не тратил время на них).
if [[ -n "$ONLY" ]]; then
    keep=()
    for entry in "${VARIANTS[@]}"; do
        name="${entry%%|*}"
        hit=0
        for want in ${ONLY//,/ }; do
            if [[ "$name" == "$want" || "$name" == *"$want"* ]]; then hit=1; break; fi
        done
        (( hit )) && keep+=("$entry")
    done
    if [[ "${NOW:-0}" == "1" ]]; then
        # поднять only-ячейки вперёд, остальные (контроли, эталоны) - после них
        rest=()
        for entry in "${VARIANTS[@]}"; do
            name="${entry%%|*}"
            hit=0
            for want in ${ONLY//,/ }; do
                [[ "$name" == "$want" || "$name" == *"$want"* ]] && { hit=1; break; }
            done
            (( hit )) || rest+=("$entry")
        done
        keep=("${keep[@]}" "${rest[@]}")
    fi
    VARIANTS=("${keep[@]}")
    printf '%s\n' "ONLY=$ONLY: вариантов ${#VARIANTS[@]}"   # log() is defined below this point
fi

# SKIP_CONTROLS=1: без дублей эталона и контролей дрейфа (01-all-off-b, 15-all-off-m, 99-all-off-c).
# Для быстрой проверки клеток: пол шума тогда не измерен (дельты <5% не считаем), зато прогон короче на
# три ячейки.  Полный свип их сохраняет - на них держится «реальный эффект / в пределах шума».
if [[ "${SKIP_CONTROLS:-0}" == "1" ]]; then
    drop=()
    for entry in "${VARIANTS[@]}"; do
        name="${entry%%|*}"
        [[ "$name" == "01-all-off-b" || "$name" == "15-all-off-m" || "$name" == "99-all-off-c" ]] \
            && continue
        drop+=("$entry")
    done
    VARIANTS=("${drop[@]}")
    log "SKIP_CONTROLS=1: вариантов ${#VARIANTS[@]}"
fi

# ------------------------- проверки -----------------------------------------
log()  { printf '%s\n' "$*"; }
die()  { printf 'ОШИБКА: %s\n' "$*" >&2; exit 1; }

[[ -d "$STRATA_DIR" ]] || die "нет каталога $STRATA_DIR"
[[ -f "$CONFIG" ]]     || die "нет конфига $CONFIG"
if [[ -z "$API_KEY" ]]; then   # ключ из поля api_key конфига (в git не хранится)
  API_KEY="$(python3 - "$CONFIG" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("api_key") or "")
except Exception:
    print("")
PY
)"
fi
[[ -n "$API_KEY" ]] || die "нет API-ключа: export API_KEY=... или поле api_key в $CONFIG"
[[ -f "$AB" ]]         || die "нет $AB — скопируйте ab_patches.py на сервер, напр.: scp ab_patches.py server:$AB"
[[ -x "$STRATA_DIR/.venv/bin/python" ]] || die "нет $STRATA_DIR/.venv — запустите ./setup.sh хотя бы раз"
command -v curl    >/dev/null || die "нужен curl"
command -v python3 >/dev/null || die "нужен python3"

# порт и имя модели — из конфига
PORT="$(python3 - "$CONFIG" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("port") or 8080)
except Exception:
    print(8080)
PY
)"
MODEL="${MODEL:-$(python3 - "$CONFIG" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("model_name") or "my-model")
except Exception:
    print("my-model")
PY
)}"
# адрес и порт сервера — из конфига ("host", "port"); 0.0.0.0 превращаем в 127.0.0.1
HOST="${HOST:-$(python3 - "$CONFIG" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("host") or "127.0.0.1")
except Exception:
    print("127.0.0.1")
PY
)}"
[[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]] && HOST="127.0.0.1"
BASE_URL="${BASE_URL:-http://$HOST:$PORT/v1}"
HEALTH_URL="${BASE_URL%/v1}/health"
BACKUP="$CONFIG.bench-backup-$(date +%Y%m%d-%H%M%S)"

mkdir -p "$OUT_DIR" || die "не создать $OUT_DIR"
# Маркер run-id.txt хранит сьют того, что лежит в папке: чужой забег или завершённый целиком — свежая
# папка с меткой времени, свой недоигранный — добирается на месте.
run_id="$SUITE"
id_file="$OUT_DIR/run-id.txt"
old_id="$(cat "$id_file" 2>/dev/null || echo '')"
has_json="$(ls "$OUT_DIR"/*.json 2>/dev/null | head -1)"
if [[ -n "$has_json" && "$old_id" != "$run_id" ]]; then
  new_dir="$OUT_DIR-$(date +%Y%m%d-%H%M%S)"
  log "в $OUT_DIR лежит забег '$old_id' — свежий ('$run_id') пишется в $new_dir"
  OUT_DIR="$new_dir"
  id_file="$OUT_DIR/run-id.txt"
  mkdir -p "$OUT_DIR" || die "не создать $OUT_DIR"
fi
printf '%s
' "$run_id" > "$id_file"
complete=0
if [[ -f "$OUT_DIR/summary.md" ]]; then
  complete=1
  for entry in "${VARIANTS[@]}"; do
    [[ -f "$OUT_DIR/${entry%%|*}.json" ]] || { complete=0; break; }
  done
fi
if (( complete )) && ((${#VARIANTS[@]} > 0)); then
  new_dir="$OUT_DIR-$(date +%Y%m%d-%H%M%S)"
  log "предыдущий прогон в $OUT_DIR завершён целиком — свежий пишется в $new_dir"
  OUT_DIR="$new_dir"
  mkdir -p "$OUT_DIR" || die "не создать $OUT_DIR"
  printf '%s
' "$run_id" > "$OUT_DIR/run-id.txt"
fi
exec > >(tee -a "$OUT_DIR/sweep.log") 2>&1

log "=============================================================="
log "PolyStrata bench sweep (эталон: все фичи выключены)"
log "  конфиг:     $CONFIG  (порт $PORT, модель $MODEL)"
log "  версия:     $SWEEP_VERSION  (суффикс -dirty = файл правлен руками!)"
log "  base URL:   $BASE_URL"
log "  сьют:       $SUITE (прогрев: $SUITE_WARM), repeat $REPEAT, warmup $WARMUP, thinking $THINKING"
  log "  фич:        ${#FEATURES[@]}, вариантов: ${#VARIANTS[@]} (примерно 12-25 мин на вариант при suite poly)"
log "  результаты: $OUT_DIR"
log "=============================================================="

# ------------------------- работа с конфигом и сервером ---------------------
apply_variant() {  # $1 = spec пар "ключ значение ...", plus ENV:KEY=VALUE / ENV:KEY= / DEL:--flag
  python3 - "$CONFIG" "$1" <<'PY'
import json, os, sys
path, spec = sys.argv[1], sys.argv[2].strip()
# от чистого снимка (PRISTINE), не от конфига, куда записался предыдущий вариант: его пины иначе
# наследуются следующей ячейкой, которая их не называла
src = os.environ.get("PRISTINE") or path
cfg = json.load(open(src, encoding="utf-8-sig"))
args = [str(a) for a in (cfg.get("args") or [])]
env = cfg.get("env") or {}
# Every variant starts from a clean env for the keys this sweep manages: keys left in the config
# (or by a previous variant) must not leak into the baselines - the diag runs' stale TEACH/FREEZE
# lesson.  The model's own env (PIN_EXPERTS, STAGED_TILES, ...) stays.
MANAGED = ("STRATA_POLY_SCORE_CONTEXT", "STRATA_FREEZE_EXPERTS", "STRATA_POLY_STAGE2_DEBUG", "STRATA_POLY_STAGE_SPEC",
           "STRATA_POLY_SWAP_SYNC", "STRATA_POLY_IQ256", "STRATA_POLY_IQ256_DOWN", "STRATA_POLY_IQ256_CHECK",
           "STRATA_POLY_IQ512", "STRATA_POLY_IQ512_MIN", "STRATA_GRAPH_PARTS", "STRATA_POLY_READ_FILL",
           "STRATA_POLY_PCIE_FRAC", "STRATA_POLY_SPIN", "STRATA_POLY_PROMPT_SKIP", "STRATA_POLY_POOL_TOPUP",
           "STRATA_POLY_TAIL_SKIP_ALL",
           "STRATA_POLY_SAMPLE_DEBUG", "STRATA_POLY_GRAPH_STATS",
           "STRATA_POLY_VRAM_RESERVE")
for k in list(env):
    if k in MANAGED or k.startswith("STRATA_EAGLE_"):
        del env[k]
# The conversation store is the sweep's own switch: a prod config's store dir must not write files under every
# cell (and the idle saver would race the suite).  A cell that wants it names it itself:
#   CFG:conversation_store=/path CFG:conversation_store_idle_s=-1 CFG:conversation_store_max_mib=4096
STORE_KEYS = ("conversation_store", "conversation_store_slots", "conversation_store_max_mib",
              "conversation_store_idle_s")
for key in STORE_KEYS:
    cfg.pop(key, None)
toks = spec.split()
bad = []
explicit = set()   # the env keys this cell names itself (ENV:NAME=... or ENV:NAME=), so a default cannot undo it
i = 0
while i < len(toks):
    k = toks[i]
    if k.startswith("ENV:"):                 # ENV:NAME=value sets it; ENV:NAME= removes it
        name, _, value = k[4:].partition("=")
        explicit.add(name)
        if value:
            env[name] = value
            if env.get(name) != value:
                bad.append(k)
        else:
            env.pop(name, None)
            if name in env:
                bad.append(k)
        i += 1
        continue
    if k.startswith("DEL:"):                 # DEL:--flag removes the flag and its value from args
        name = k[4:]
        idx = args.index(name) if name in args else -1
        if idx >= 0:
            has_val = idx + 1 < len(args) and not args[idx + 1].startswith("--")
            del args[idx:(idx + 2 if has_val else idx + 1)]
        if name in args:
            bad.append(k)
        i += 1
        continue
    if k.startswith("CFG:"):                 # CFG:key=value sets a top-level config key (a number/bool/JSON if it
        key, _, value = k[4:].partition("=")  # parses, else the text); CFG:key= removes it
        if value:
            try:
                cfg[key] = json.loads(value)
            except ValueError:
                cfg[key] = value
        else:
            cfg.pop(key, None)
        i += 1
        continue
    v = (toks[i + 1] if i + 1 < len(toks) else "")
    # A bare flag (--no-graphs, --kv-whole): no value follows it, and the next token - if any - starts another
    # argument.  Read as a pair it swallowed the next flag's value (--no-graphs ate --stage-read-mib's 2048 and
    # the engine refused to start, cell 53).
    if v == "" or v.startswith("--"):
        if k not in args:
            args.append(k)
        j = args.index(k) if k in args else -1
        if j < 0:
            bad.append(k)
        i += 1
        continue
    idx = args.index(k) if k in args else -1
    if idx >= 0 and idx + 1 < len(args):
        args[idx + 1] = v
    else:
        args += [k, v]
    j = args.index(k) if k in args else -1
    if j < 0 or j + 1 >= len(args) or args[j + 1] != v:
        bad.append(f"{k} {v}")
    i += 2
# свип меряет скорость движка, а не поведение кэша: чекпоинты промптов дают
# только разброс (и отравляют ячейку при частичном попадании) — гасим во всех
# вариантах; продовое значение вернёт финальный restore_config.
# Переопределить: SWEEP_PROMPT_CACHE=6 ./bench_sweep.sh
# lookup (n-граммные догадки) делит ОДНО окно раунда с драфтером, а арбитр
# DraftPolicy::choose (src/spec/draft_policy.cpp) отдаёт раунд тому, кто по замерам
# платит больше - при включённом lookup часть раундов уходит n-граммам, и приём
# драфтера в ячейке получается смешанным.  Для свипа гасим его во всех вариантах;
# продовое значение вернёт финальный restore_config.  Вернуть: SWEEP_LOOKUP=3
force = {"--lookup": os.environ.get("SWEEP_LOOKUP", "0")}
# Ячейка, которая сама назвала --prompt-cache, оставляет его себе (правило STRATA_FREEZE_EXPERTS):
# 13-cache-pin меряет стейджинг чекпоинтов через pinned-буферы — без живого --prompt-cache чекпоинтов
# не бывает, и стейджинг в ячейках не включается вовсе.  Остальным гасим как раньше.
if "--prompt-cache" not in toks:
    force["--prompt-cache"] = os.environ.get("SWEEP_PROMPT_CACHE", "0")
for k, v in force.items():
    idx = args.index(k) if k in args else -1
    if idx >= 0 and idx + 1 < len(args):
        args[idx + 1] = v
    else:
        args += [k, v]
cfg["args"] = args
cfg["env"] = env
# Свип по умолчанию меряет бит-стабильный greedy: без STRATA_FREEZE_EXPERTS сплит
# экспертов VRAM/RAM пересобирается, и два одинаковых запроса дают разные ответы
# (sweep 2026-11-23: completion_tokens 48..2048 на одном и том же промпте).
# Ячейка может задать своё значение в спеке; SWEEP_FREEZE=0 выключает.  A cell that names the key itself -
# including ENV:STRATA_FREEZE_EXPERTS= (remove) - keeps its own decision: the default must not re-add the
# freeze a "no-freeze" cell just took away.
if (os.environ.get("SWEEP_FREEZE", "1") == "1" and "STRATA_FREEZE_EXPERTS" not in env
        and "STRATA_FREEZE_EXPERTS" not in explicit):
    env["STRATA_FREEZE_EXPERTS"] = "1"
# Ячейки, которые мерят отладочные ключи (EAGLE_*, SCORE_CONTEXT, ...), обязаны снять
# мастер-гейт скраба движка (c8be1792): без STRATA_EAGLE_DEBUG=1 движок вычищает эти
# переменные, и ячейка тихо меряет базу.  Прод скрабится как раньше.
SCRUBBED = {"STRATA_POLY_LOOP_WATCH", "STRATA_POLY_STAGE2_DEBUG", "STRATA_POLY_STAGE2_SERIAL",
            "STRATA_POLY_MMQ_DEBUG", "STRATA_POLY_MMQ_TYPES", "STRATA_POLY_ROUTE_DUMP",
            "STRATA_POLY_TOPK_STATS", "STRATA_POLY_POOL_SELFTEST", "STRATA_FATTN", "STRATA_FDEC",
            "STRATA_NO_MMVQ_ROWS2", "STRATA_POLY_SCORE_CONTEXT", "STRATA_POLY_SCORE_MIB",
            "STRATA_VMM_RELEASE_WITH_ADDRESSES", "STRATA_LOGP_DEBUG"}
if any(k.startswith("STRATA_EAGLE_") or k in SCRUBBED for k in env) and "STRATA_EAGLE_DEBUG" not in env:
    env["STRATA_EAGLE_DEBUG"] = "1"
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
os.replace(tmp, path)
print("  args: " + " ".join(args))
print("  env:  " + (" ".join(f"{k}={v}" for k, v in sorted(env.items())) or "(пусто)"))
# Проверка, что спека действительно применилась (копится в bad по ходу разбора).
# Пустая спека, потерянный ключ или неверное значение раньше давали «16 ячеек
# с одним конфигом» (sweep 2026-11-23) — теперь это падение, а не тихий базовый прогон.
if bad:
    print("  !!! спека не применилась: " + " ".join(bad), file=sys.stderr)
    sys.exit(3)
PY
}

port_open() { timeout 2 bash -c "exec 3<>/dev/tcp/$HOST/$PORT" 2>/dev/null; }

wait_port_closed() {
  local deadline=$((SECONDS + STOP_WAIT))
  while (( SECONDS < deadline )); do
    port_open || return 0
    sleep 1
  done
  return 1
}

stop_server() {
  log "  останавливаю сервер ..."
  pkill -TERM -f "$STRATA_DIR/serve/server.py" 2>/dev/null || true
  if wait_port_closed; then
    log "  порт закрыт — сервер остановился"
  else
    log "  сервер не остановился за ${STOP_WAIT}s — добиваю"
  fi
  pkill -KILL -f "$STRATA_DIR/serve/server.py" 2>/dev/null || true
  pkill -KILL -f "$STRATA_DIR/engine-poly/strata-poly" 2>/dev/null || true
  pkill -KILL -f "strata-poly" 2>/dev/null || true
  # ждём, пока движок действительно уйдёт (иначе следующий старт может не найти VRAM)
  local deadline=$((SECONDS + STOP_WAIT))
  while (( SECONDS < deadline )); do
    pgrep -f "strata-poly" >/dev/null 2>&1 || break
    sleep 1
  done
  sleep 2
}

start_server() {
  : > "$OUT_DIR/server.log.last"
  ( cd "$STRATA_DIR" && nohup "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/serve/server.py" \
      --engine strata --config "$CONFIG" --port "$PORT" \
      >> "$OUT_DIR/server.log.last" 2>&1 & echo $! > "$OUT_DIR/server.pid" )
  log "  сервер запущен (pid $(cat "$OUT_DIR/server.pid")), лог: $OUT_DIR/server.log.last"
}

wait_ready() {
  local deadline=$((SECONDS + BOOT_TIMEOUT)) code body
  log "  жду готовности сервера ($HEALTH_URL), до ${BOOT_TIMEOUT}s ..."
  while (( SECONDS < deadline )); do
    if [[ -f "$OUT_DIR/server.pid" ]] && ! kill -0 "$(cat "$OUT_DIR/server.pid" 2>/dev/null)" 2>/dev/null; then
      log "  !!! сервер умер при старте (pid $(cat "$OUT_DIR/server.pid" 2>/dev/null)) — не ждём ${BOOT_TIMEOUT}s"
      return 1
    fi
    port_open || { sleep 5; continue; }
    body=$(curl -s -m 5 -H "Authorization: Bearer $API_KEY" "$HEALTH_URL" 2>/dev/null || true)
    if printf '%s' "$body" | grep -q '"loaded"[[:space:]]*:[[:space:]]*true'; then
      log "  модель загружена"
      return 0
    fi
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "$HEALTH_URL" 2>/dev/null || true)
    code=${code:-000}
    if [[ "$code" == "404" ]]; then
      # нет /health — считаем готовым, когда отвечает сам API
      code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 -H "Authorization: Bearer $API_KEY" "$BASE_URL/models" 2>/dev/null || true)
      code=${code:-000}
      [[ "$code" == "200" ]] && { log "  API отвечает (нет /health)"; return 0; }
    fi
    sleep 5
  done
  return 1
}

run_capture() {  # $1 = имя варианта, $2 = сьют (не задан: $SUITE)
  local name="$1" suite="${2:-$SUITE}" extra=()
  [[ "$THINKING" == "off" ]] && extra+=(--no-thinking)
  python3 "$AB" capture \
    --out "$OUT_DIR/$name.json" \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --model "$MODEL" \
    --suite "$suite" --repeat "$REPEAT" --warmup "$WARMUP" \
    --temperature "$TEMPERATURE" --seed "$SEED" \
    --timeout "$TIMEOUT_S" ${extra[@]+"${extra[@]}"} || return 1
  # Отпечаток кванта/модели и проверка детерминизма: старые файлы другого кванта
  # больше не попадут в сводку, а нестабильный greedy виден сразу.
  python3 - "$OUT_DIR/$name.json" "$CONFIG" <<'PY'
import hashlib, json, os, sys
p, cfgp = sys.argv[1], sys.argv[2]
d = json.load(open(p, encoding="utf-8"))
c = json.load(open(cfgp, encoding="utf-8-sig"))
args = [str(x) for x in (c.get("args") or [])]
model = None
for i, a in enumerate(args):
    if a == "--model" and i + 1 < len(args):
        model = args[i + 1]
fp = {"model": model}
if model and os.path.exists(model):
    st = os.stat(model)
    fp.update(size=st.st_size, mtime=int(st.st_mtime))
d.setdefault("meta", {})["fingerprint"] = fp
per = {}
for r in d["runs"]:
    per.setdefault(r["id"], set()).add(
        (r.get("completion_tokens"), hashlib.sha256((r.get("text") or "").encode("utf-8")).hexdigest()))
# chat-512 is the client's own known drift (ab_patches prints "known engine drift - judge by speed only"
# and agg() takes the best repeat): counting it in the gate made EVERY capture, the baseline included,
# non-deterministic, so no delta was ever counted.  The other prompts stay strict; SWEEP_DET_IGNORE=""
# restores the old all-prompts rule.
ignore = {x for x in os.environ.get("SWEEP_DET_IGNORE", "chat-512").split(",") if x}
if os.environ.get("SWEEP_DET_SKIP"):
    # A cell that removes STRATA_FREEZE_EXPERTS answers differently between repeats by design (the cache's
    # placement drifts): the gate would throw its delta away.  None, not False - the summary counts it.
    d["meta"]["deterministic"] = None
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  детерминизм: не проверяется (FREEZE снят - ячейкой или всем прогоном; дрейф раскладки ожидаем)")
else:
    det = all(len(v) == 1 for k, v in per.items() if len(v) > 1 and k not in ignore)
    d["meta"]["deterministic"] = det
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  детерминизм повторов: {'да' if det else 'НЕТ — ответы расходятся, дельта не считается'}"
          + (f" (не считаем: {', '.join(sorted(ignore))})" if ignore else ""))
PY
}

variant_done() {  # $1 = имя: уже есть валидный захват СВОЕГО сьюта И ЭТОГО кванта?
  local f="$OUT_DIR/$1.json"
  [[ -f "$f" ]] || return 1
  python3 - "$f" "$SUITE" "$CONFIG" <<'PY'
import json, os, sys
f, suite, cfgp = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    d = json.load(open(f, encoding="utf-8"))
except Exception:
    sys.exit(1)
if not d.get("runs") or d.get("meta", {}).get("suite") != suite:
    sys.exit(1)
c = json.load(open(cfgp, encoding="utf-8-sig"))
args = [str(x) for x in (c.get("args") or [])]
model = None
for i, a in enumerate(args):
    if a == "--model" and i + 1 < len(args):
        model = args[i + 1]
cur = {"model": model}
if model and os.path.exists(model):
    st = os.stat(model)
    cur.update(size=st.st_size, mtime=int(st.st_mtime))
sys.exit(0 if d.get("meta", {}).get("fingerprint") == cur else 1)
PY
}

# ------------------------- префлайт: warm_start файл-режим -------------------
# Пин-файл {"prompt": <текст>} кладётся в конфиг, сервер рестартует: в логе должна
# появиться строка завершённого тёплого чтения, а запрос, ПРОДОЛЖАЮЩИЙ пин новым ходом
# (первый ход повторён дословно: тот же user-текст, ответ ассистента, новый вопрос),
# должен переиспользовать >= 2048 токенов (строка «... tokens = N reused» печатает
# сервер после каждого запроса).  Дописывать вопрос в ТОТ ЖЕ user-текст нельзя: промпт
# расходится до единственного чекпойнта (конца хода), и переиспользовать нечего.
# Конфиг после проверки восстанавливается из бэкапа (restore_config), сервер
# поднимается на исходных настройках.
warm_check() {
  local pin="$OUT_DIR/warm-check-request.json" text reused verdict=0 okboot=0 reuse_count=0
  if [[ -n "$WARM_CHECK_PROMPT" && -f "$WARM_CHECK_PROMPT" ]]; then
    text="$(cat "$WARM_CHECK_PROMPT")"
  else
    text="$(printf 'Проверка тёплого старта движка страта. %.0s' $(seq 1 400))"   # ~15k симв >= 2048 токенов
  fi
  log "  warm-check: пин-файл $pin ($(printf '%s' "$text" | wc -c) символов)"
  python3 - "$pin" "$text" <<'PY'
import json, sys
json.dump({"prompt": sys.argv[2]}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
PY
  python3 - "$CONFIG" "$pin" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8-sig"))
cfg["warm_start"] = sys.argv[2]
# пин — это ~7k токенов: с боевым conversation_store он лёг бы в каталог пользователя и вытеснил
# настоящий чат.  Warm-check проверяет warm_start, а не хранилище - снимаем его на время проверки.
for k in ("conversation_store", "conversation_store_slots", "conversation_store_max_mib",
          "conversation_store_idle_s"):
    cfg.pop(k, None)
with open(sys.argv[1] + ".tmp", "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
PY
  log "  warm-check: конфиг warm_start -> $pin; рестарт ..."
  # --- гейт доработок 2026-11-27, часть 1: сколько строк-маркеров уже есть в движковом логе
  # (лог persists между запусками, так что мерится ДЕЛЬТА за warm-check, не само наличие)
  local engine_log x4_before differs_before staged_before
  engine_log=$(python3 - "$CONFIG" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("log") or "")
PY
)
  x4_before=$(grep -c "the four-row kernel for expert type 17" "$engine_log" 2>/dev/null || true)
  x4_6_before=$(grep -c "the four-row kernel for expert type 6" "$engine_log" 2>/dev/null || true)
  differs_before=$(grep -c "DIFFERS, the one-row dots stay" "$engine_log" 2>/dev/null || true)
  staged_before=$(grep -c "checkpoints stage through pinned buffers" "$engine_log" 2>/dev/null || true)
  stop_server
  start_server
  if ! wait_ready; then
    log "  !!! warm-check: сервер не поднялся с пин-файлом — ПРОВАЛ"
    restore_config; stop_server; start_server; wait_ready || true
    return 1
  fi
  # ждём завершения тёплого чтения (запрос во время чтения останавливает его —
  # тогда переиспользуется только прочитанная часть, и проверка ложно падает)
  local deadline=$((SECONDS + 300))
  while (( SECONDS < deadline )); do
    grep -q "warm start: read " "$OUT_DIR/server.log.last" && { okboot=1; break; }
    sleep 2
  done
  (( okboot )) || log "  warm-check: тёплое чтение не завершилось за 300 s — продолжаю по факту"
  reused=$(python3 - "$BASE_URL" "$API_KEY" "$MODEL" "$pin" <<'PY'
import json, sys, urllib.request
base, key, model, pin = sys.argv[1:5]
text = json.load(open(pin, encoding="utf-8"))["prompt"]
body = json.dumps({"model": model,
                   "messages": [{"role": "user", "content": text},
                                {"role": "assistant", "content": "Готово."},
                                {"role": "user", "content": "Ответь ровно одним словом: готово"}],
                   "max_tokens": 8, "temperature": 0, "stream": False}).encode()
req = urllib.request.Request(base + "/chat/completions", data=body,
                             headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
print("ok" if r.get("choices") else "no-answer")
PY
)
  sleep 2
  # Сколько токенов запрос переиспользовал.  Строку «prompt N tokens = M reused + K read in ...» печатает
  # только ядро (strata --serve); strata-poly её не печатает вовсе, поэтому берём счётчик из /metrics
  # (requests[0].reused — то же число, что сервер выводит в карточке кэша).  Лог остаётся как резерв.
  reuse_count=$(python3 - "$BASE_URL" "$API_KEY" <<'PY'
import json, sys, urllib.request
base, key = sys.argv[1].rstrip("/"), sys.argv[2]
if base.endswith("/v1"):
    base = base[:-3]
req = urllib.request.Request(base + "/metrics", headers={"Authorization": "Bearer " + key})
try:
    doc = json.load(urllib.request.urlopen(req, timeout=60))
except Exception:
    print(0)
    raise SystemExit
reqs = doc.get("requests") or []
print(int((reqs[0] or {}).get("reused") or 0) if reqs else 0)
PY
)
  reuse_count=${reuse_count:-0}
  local srv_line
  srv_line=$(grep -oE "prompt [0-9]+ tokens = [0-9]+ reused.*" "$OUT_DIR/server.log.last" | tail -1)
  if [[ "$okboot" == 1 && "$reused" == "ok" && "$reuse_count" -ge 2048 ]]; then
    log "  warm-check: ПРОЙДЕНА — пин прочитан на старте, запрос переиспользовал $reuse_count токенов"
  else
    verdict=1
    log "  !!! warm-check: ПРОВАЛ (прочитано: $okboot, ответ: $reused, reused: $reuse_count) — лог: $OUT_DIR/server.log.last"
    log "      сервер сказал: ${srv_line:-<строки reused нет: у poly её не бывает, счётчик выше — из /metrics>}"
  fi
  # --- гейт доработок 2026-11-27, часть 2: дельта строк-маркеров за warm-check.
  # Четырёхстрочные ядра (dot_x4) обязаны отметиться оба типа (17 = IQ2_XS, 6 = Q5_0) на первом чтении:
  # если строк нет — бинарник без доработки, и 10-vs-14 меряет одно и то же (как это случилось при
  # запуске 11-27, когда доработки не доехали).  DIFFERS = движок сам откатил ядра по битам: ответы
  # корректны, но A/B ничего не меряет.  Стейджинг чекпоинтов виден на первом длинном промпте с
  # чекпоинтом — warm-пин им и является (--prompt-cache в базе живой, force гасит его только в ячейках).
  if [[ -n "$engine_log" && -f "$engine_log" ]]; then
    local x4_after differs_after staged_after x4_new differs_new staged_new
    x4_after=$(grep -c "the four-row kernel for expert type 17" "$engine_log" 2>/dev/null || true)
    x4_6_after=$(grep -c "the four-row kernel for expert type 6" "$engine_log" 2>/dev/null || true)
    differs_after=$(grep -c "DIFFERS, the one-row dots stay" "$engine_log" 2>/dev/null || true)
    staged_after=$(grep -c "checkpoints stage through pinned buffers" "$engine_log" 2>/dev/null || true)
    x4_new=$(( ${x4_after:-0} - ${x4_before:-0} ))
    x4_6_new=$(( ${x4_6_after:-0} - ${x4_6_before:-0} ))
    differs_new=$(( ${differs_after:-0} - ${differs_before:-0} ))
    staged_new=$(( ${staged_after:-0} - ${staged_before:-0} ))
    # Обязательна только строка типа 17 (IQ2_XS, 41 из 43 слоёв - она появляется на первом же чтении);
    # тип 6 (Q5_0, down-проекции двух слоёв) виден, когда маршрутизация отдаст CPU эксперта именно тех
    # слоёв - на коротком warm-пине его может не быть, и это не фейл.
    if (( x4_new >= 1 && differs_new == 0 )); then
      local x4_6_note="ещё не задействован (норма)"
      (( x4_6_new > 0 )) && x4_6_note="тоже включён"
      log "  warm-check: dot_x4 включён - тип 17 (IQ2_XS) сошёлся с ggml-cpu по битам; тип 6 (Q5_0): $x4_6_note"
    elif (( differs_new > 0 )); then
      log "  (!) warm-check: четырёхстрочные ядра ОТКЛОНЕНЫ по битам движком ($differs_new шт) - ответы корректны, но A/B 10-vs-14 ничего не меряет"
    else
      verdict=1
      log "  !!! warm-check: строки четырёхстрочных ядер (тип 17) нет ($x4_new за прогон) - бинарник без dot_x4, ячейки 10/14 одно и то же"
    fi
    if (( staged_new > 0 )); then
      log "  warm-check: staging чекпоинтов через pinned-буферы включён"
    else
      log "  (!) warm-check: staging чекпоинтов не увиден (нужен --prompt-cache в базе и чтение с чекпоинтом; в ячейках свипа prompt-cache=0 — там его и не должно быть)"
    fi
  else
    log "  (!) warm-check: в конфиге нет ключа log — гейт доработок пропущен (смотреть строки four-row/staging руками)"
  fi
  rm -f "$pin"
  log "  warm-check: восстанавливаю конфиг и сервер ..."
  restore_config
  stop_server
  start_server
  wait_ready || log "  (!) сервер не поднялся после warm-check — смотри $OUT_DIR/server.log.last"
  return $verdict
}

# ------------------------- проверка хранилища разговоров ---------------------
# conversation_store (серверный ключ): два чата, возврат в первый (RESTORE вместо чтения), сохранение по
# простою и при остановке сервера.  Ставится своим конфигом, как warm_check; конфиг восстанавливается.
store_check() {
  local spec="$WORKING_SPEC CFG:conversation_store=$OUT_DIR/store-check CFG:conversation_store_idle_s=3 CFG:conversation_store_slots=5 CFG:conversation_store_max_mib=2048"
  local rc=0 saves_before=0 saves_after=0
  log "  store-check: конфиг с хранилищем ($OUT_DIR/store-check), рестарт ..."
  rm -rf "$OUT_DIR/store-check"
  if ! apply_variant "$spec"; then
    log "  !!! store-check: спека не применилась"
    restore_config
    return 1
  fi
  stop_server
  start_server
  if ! wait_ready; then
    log "  !!! store-check: сервер не поднялся с хранилищем (лог: $OUT_DIR/server.log.last)"
    restore_config
    return 1
  fi
  if python3 "$STRATA_DIR/tools/session_store_check.py" \
        --base "$BASE_URL" --key "$API_KEY" --model "$MODEL" \
        --store "$OUT_DIR/store-check" --log "$OUT_DIR/server.log.last" --idle 3 --restart; then
    log "  store-check: сценарий PASS"
  else
    log "  !!! store-check: сценарий FAIL (см. вывод выше)"
    rc=1
  fi
  # Сохранение при остановке сервера: сценарий оставил последний ход новее файла, значит сейв при
  # выходе обязан дать ещё одну строку "-> conv-" в логе.  stop_server шлёт SIGTERM — это и есть путь выхода.
  saves_before=$(grep -c "conversation store:.*-> conv-" "$OUT_DIR/server.log.last" 2>/dev/null || true)
  stop_server
  saves_after=$(grep -c "conversation store:.*-> conv-" "$OUT_DIR/server.log.last" 2>/dev/null || true)
  if (( ${saves_after:-0} > ${saves_before:-0} )); then
    log "  store-check: сохранение при остановке сервера — есть (+$(( saves_after - saves_before )) строк)"
    log "  последняя: $(grep "conversation store:.*-> conv-" "$OUT_DIR/server.log.last" | tail -1)"
  else
    log "  !!! store-check: при остановке сервера чат не сохранён (строк '-> conv-' не прибавилось)"
    rc=1
  fi
  restore_config
  return $rc
}

# ------------------------- главный цикл -------------------------------------
restore_config() { cp "$BACKUP" "$CONFIG"; }
on_interrupt() {
  echo
  log "Прервано: останавливаю сервер и восстанавливаю конфиг из $BACKUP"
  stop_server || true
  restore_config
  exit 130
}
trap on_interrupt INT TERM

cp "$CONFIG" "$BACKUP" || die "не смог забэкапить конфиг"
# Каждый вариант считается от ЭТОГО снимка, а не от конфига, в который предыдущий вариант уже записал
# свои аргументы: apply_variant() пишет args в конфиг, и без снимка пины LOSSLESS_BASE (--prompt-batch 2048
# и прочее) протекали в следующие по порядку ячейки - 69-eta-graphs после 89-attend-batch1 получила
# pb 2048, хотя её спека его не называла, и мерила уже не графы.
# Без .json в имени: FORCE=1 ниже чистит "$OUT_DIR"/*.json, и снимок с таким расширением удалялся
# вместе с прошлыми ячейками (первый же прогон с FORCE=1 упал на FileNotFoundError).
PRISTINE="$OUT_DIR/config.pristine"
cp "$CONFIG" "$PRISTINE" || die "не смог снять чистый снимок конфига"
export PRISTINE
log "бэкап конфига: $BACKUP"
[[ "$FORCE" == "1" ]] && rm -f "$OUT_DIR"/*.json
# каталоги хранилища — свои у каждого прогона: чаты прошлого прогона подставились бы вместо чтения
rm -rf "$OUT_DIR"/store "$OUT_DIR"/store-idle "$OUT_DIR"/store-check
failed=()

warm_check_rc=0
if [[ "$WARM_CHECK" == "1" || "$WARM_CHECK_ONLY" == "1" ]]; then
  if warm_check; then
    log "warm-check: файл-режим warm_start работает"
  else
    warm_check_rc=1
    failed+=("warm-check")
    log "warm-check: ПРОВАЛ — файл-режим warm_start сломан (свит продолжается)"
  fi
fi
if [[ "$WARM_CHECK_ONLY" == "1" ]]; then
  log "WARM_CHECK_ONLY: свип пропущен"
  exit $warm_check_rc
fi

for entry in "${VARIANTS[@]}"; do
  name="${entry%%|*}"
  spec="${entry#*|}"
  [[ "$spec" == "$entry" ]] && spec=""     # строки без "|" вообще
  if [[ -z "$spec" ]]; then
    log "  !!! у ячейки '$name' пустая спека — таблица VARIANTS собрана неверно."
    log "  !!! Останавливаюсь: иначе разные имена меряют один и тот же конфиг (так было 2026-11-23)."
    failed+=("$name")
    exit 1
  fi
  log ""
  log "=== $name ${spec:+($spec)} ====================================================="
  # A cell that removes STRATA_FREEZE_EXPERTS drifts between repeats by design (the cache's placement moves
  # while the answer is written): run_capture then records it as "not checked" instead of failing the cell.
  if [[ "$spec" == *"ENV:STRATA_FREEZE_EXPERTS="* ]]; then export SWEEP_DET_SKIP=1; else unset SWEEP_DET_SKIP; fi
  # SWEEP_FREEZE=0 (ночной набор, прод-подобная скорость): повторы дрейфуют по раскладке кэша у всех
  # ячеек - детерминизм не проверяется, дельта считается (decode и так берётся максимумом по повторам).
  if [[ "${SWEEP_FREEZE:-1}" == "0" ]]; then export SWEEP_DET_SKIP=1; fi
  if variant_done "$name" && [[ "$FORCE" != "1" ]]; then
    log "  уже есть $OUT_DIR/$name.json — пропускаю (FORCE=1, чтобы переделать)"
    continue
  fi
  apply_variant "$spec"
  rc=$?   # не `if ! apply_variant`: ! обнуляет $? и код 3 «спека разошлась» никогда не срабатывал
  if (( rc != 0 )); then
    log "  !!! вариант $name не применён (код $rc) — пропускаю"
    failed+=("$name")
    if (( rc == 3 )); then
      log "  !!! спека и конфиг разошлись — дальше мерить нельзя, останавливаюсь"
      exit 1
    fi
    continue
  fi
  stop_server
  start_server
  if ! wait_ready; then
    log "  !!! сервер не поднялся на варианте $name — пропускаю (лог: $OUT_DIR/server.log.last)"
    failed+=("$name")
    continue
  fi
  # что движок получил на самом деле: env из /proc, а не из конфига
  EPID=$(pgrep -f "strata-poly.*--serve" | head -1)
  if [[ -n "$EPID" && -r "/proc/$EPID/environ" ]]; then
    tr '\0' '\n' < "/proc/$EPID/environ" | grep -E "^STRATA_" | sort | sed 's/^/  engine env: /'
  fi
  if (( WARM_PASSES > 0 )) && [[ ! -f "$OUT_DIR/.warmed" ]]; then
    for w in $(seq 1 "$WARM_PASSES"); do
      log "  прогрев $w/$WARM_PASSES: проход сьюта $SUITE_WARM без записи результатов ..."
      run_capture ".warm-$w" "$SUITE_WARM" >> "$OUT_DIR/warm.log" 2>&1 || log "  (прогрев не удался — продолжаю)"
      rm -f "$OUT_DIR/.warm-$w.json"
    done
    touch "$OUT_DIR/.warmed"
    log "  прогрев завершён (грел файловый кэш GGUF); перезапускаю сервер перед первым захватом"
    stop_server
    start_server
    wait_ready || log "  (!) сервер не поднялся после прогрева — захват, вероятно, упадёт"
  fi
  if run_capture "$name"; then
    log "  сохранено: $OUT_DIR/$name.json"
  else
    log "  !!! захват варианта $name упал — пропускаю"
    failed+=("$name")
  fi
done

# ------------------------- проверка хранилища разговоров --------------------
if [[ "$STORE_CHECK" == "1" ]]; then
  log ""
  log "=== проверка дискового кэша разговоров (conversation_store) ==="
  if store_check; then
    log "store-check: ПРОЙДЕНА"
  else
    failed+=("store-check")
    log "store-check: ПРОВАЛ (свип продолжается, конфиг восстановлен)"
  fi
fi

# ------------------------- финал: конфиг назад, сервер вверх, сводка --------
log ""
log "восстанавливаю исходный конфиг и перезапускаю сервер на нём ..."
restore_config
stop_server
start_server
wait_ready || log "  (!) сервер не поднялся автоматически — смотрите $OUT_DIR/server.log.last и запустите ./setup.sh руками"

SUMMARY_BASE="${SUMMARY_BASE:-00-all-off}"
SUMMARY_NOISE="${SUMMARY_NOISE:-01-all-off-b}"

# Гейт скорости: бюджет декода на восстановленном (продовом) конфиге.  Свип сравнивает варианты
# между собой, поэтому общий регресс («всё стало медленнее на 30%») в его таблице не виден - все
# дельты остаются около нуля.  Этот гейт ставит жёсткий пол: steady-state мс/токен и префилл.
if [[ "$BUDGET_CHECK" == "1" ]]; then
    log ""
    log "=== гейт скорости: бюджет декода (прод-конфиг) ========================="
    if CONFIG="$CONFIG" "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/tools/decode_budget.py"; then
        log "бюджет декода: PASS"
    else
        log "  !!! бюджет декода: FAIL - decode/prefill вне бюджета (MS_TOKEN/FLOOR_PREFILL_TPS)"
        failed+=("decode-budget")
    fi
fi

log ""
log "=== таблица прироста каждой фичи против эталона ($SUMMARY_BASE) ==="
python3 - "$OUT_DIR" "$SUMMARY_BASE" "$SUMMARY_NOISE" "$CONFIG" <<'PY'
import json, math, os, sys, datetime

out_dir, base_name, noise_name, cfg_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

def load(name):
    p = os.path.join(out_dir, name + ".json")
    if not os.path.isfile(p):
        return None
    try:
        d = json.load(open(p, encoding="utf-8"))
        return d if d.get("runs") else None
    except Exception:
        return None

def agg(path):
    """prefill — только повтор 0 (повтор 1 попадает в prompt-cache); decode — максимум
    по повторам: генерация «не в масть» драфтеру даёт вторую моду скорости (~x2 медленнее,
    видели на chat-512: 70 или 34 tok/s) и без максимума ложно хоронит вариант."""
    d = json.load(open(path, encoding="utf-8"))
    pre, dec, tt = {}, {}, {}
    cached = []
    for r in d["runs"]:
        i = r["id"]
        if r.get("decode_tps", 0) > 0:
            dec[i] = max(dec.get(i, 0.0), r["decode_tps"])
        if r.get("repeat", 0) == 0:
            # предохранитель: повтор 0 с крошечным TTFT — попадание в prompt-cache
            # (бывает после прогревочных проходов); такой prefill в агрегат нельзя
            if r.get("prompt_tokens", 0) >= 256 and r.get("ttft_s", 99) < 1.0:
                cached.append(i)
                continue
            if r.get("prefill_tps", 0) > 0:
                pre[i] = r["prefill_tps"]
            tt[i] = r["ttft_s"]
    if cached:
        print(f"(warn) {os.path.basename(path)}: повтор 0 для {', '.join(sorted(set(cached)))} "
              f"похож на попадание в prompt-cache (TTFT < 1 c) — исключён из prefill")
    return pre, dec, tt

def geo(xs):
    xs = [x for x in xs if x and x > 0 and x == x]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")

def med(xs):
    return sorted(xs)[len(xs) // 2] if xs else float("nan")

def delta(a_path, b_path):
    pa, da, ta = agg(a_path)
    pb, db, tb = agg(b_path)
    ids = sorted(set(pa) & set(pb) & set(da) & set(db))
    dr = [db[k] / da[k] for k in ids if da[k] > 0]
    pr = [pb[k] / pa[k] for k in ids if pa[k] > 0]
    return (len(dr), (geo(dr) - 1) * 100, (geo(pr) - 1) * 100,
            med([ta[k] for k in ids if k in ta]), med([tb[k] for k in ids if k in tb]))

def label(name):
    if "-only-" in name:
        return "фича: " + name.split("-only-", 1)[1]
    if name.endswith("-all-on"):
        return "ВСЕ ФИЧИ ВМЕСТЕ"
    if name.startswith("99-"):
        return "ЭТАЛОН В КОНЦЕ (контроль дрейфа)"
    if name.startswith("15-"):
        return "ЭТАЛОН В СЕРЕДИНЕ (контроль дрейфа)"
    return name

base = load(base_name)
if base is None:
    print(f"нет эталона {base_name}.json — сводка невозможна")
    sys.exit(0)

noise_d = noise_p = None
if noise_name and noise_name != base_name and load(noise_name) is not None:
    n = delta(os.path.join(out_dir, base_name + ".json"), os.path.join(out_dir, noise_name + ".json"))
    noise_d, noise_p = abs(n[1]), abs(n[2])
    print(f"пол шума (эталон, два прогона): decode ±{noise_d:.1f}%, prefill ±{noise_p:.1f}%")
floor = max(noise_d or 0.0, noise_p or 0.0, 1.0)
guard = float(os.environ.get("DECODE_GUARD_PCT") or 0.0)  # жёсткий порог decode-регрессии, %

# Только ячейки ЭТОГО кванта: старые файлы (до отпечатка) в сравнение не идут.
cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
args0 = [str(x) for x in (cfg.get("args") or [])]
model = None
for i, a in enumerate(args0):
    if a == "--model" and i + 1 < len(args0):
        model = args0[i + 1]
cur = {"model": model}
if model and os.path.exists(model):
    st = os.stat(model)
    cur.update(size=st.st_size, mtime=int(st.st_mtime))

def fp_of(name):
    d = load(name)
    return (d or {}).get("meta", {}).get("fingerprint")

all_names = sorted(
    f[:-5] for f in os.listdir(out_dir)
    if f.endswith(".json") and f[:-5] != "summary" and load(f[:-5]) is not None
)
skipped = [n for n in all_names if fp_of(n) != cur]
names = [n for n in all_names if fp_of(n) == cur]
if base_name not in names:
    print(f"эталон {base_name}.json — другого кванта или нет отпечатка: сводка невозможна.")
    print("Запусти свип заново: variant_done теперь требует совпадения отпечатка и переснимет старые ячейки.")
    sys.exit(0)
rows = []
# Integrity of the answers: a corrupted model answers nothing like the working spec on a prompt it
# answered at length (the iq lane's down bug did: an empty answer and token salad).  Speed from such a
# cell means nothing, so it is marked and its delta skipped, like a non-deterministic capture.
qref = ("80-eta-iq256off" if "80-eta-iq256off" in names
        else "10-all-on" if "10-all-on" in names else base_name)   # the working spec, not the all-off
def texts_of(nm):
    d = load(nm) or {}
    out = {}
    for r in d.get("runs", []):
        t = r.get("text") or ""
        if len(t) > len(out.get(r.get("id"), "")):
            out[r.get("id")] = t
    return out
ref_txt = texts_of(qref)
broken, odd = {}, {}
for nm in names:
    if nm == qref:
        continue
    cur = texts_of(nm)
    empty, short, far = [], [], []
    for pid, bt in ref_txt.items():
        if len(bt) < 200:
            continue
        ct = cur.get(pid, "")
        if not ct.strip():
            empty.append(pid)
            continue
        if len(ct) < len(bt) // 4:
            short.append("%s (%d из %d симв.)" % (pid, len(ct), len(bt)))
            continue
        k = 0
        while k < min(len(bt), len(ct)) and bt[k] == ct[k]:
            k += 1
        if k < 8:
            far.append("%s (%d симв.)" % (pid, k))
    why = []
    if empty:
        why.append("пусто: " + ", ".join(empty))
    if short:
        why.append("вчетверо короче базы: " + ", ".join(short))
    if why:
        broken[nm] = why
    if len(far) >= 2:
        # Not a verdict: a cell that changes the expert placement (--no-freeze, the iq lane) legitimately
        # answers differently from the first tokens.  Only an empty or collapsed answer is a breakage.
        odd[nm] = far
for name in names:
    if name == base_name:
        continue
    note = " (повтор эталона — это и есть шум)" if name == noise_name else ""
    try:
        n, d, p, ta, tb = delta(os.path.join(out_dir, base_name + ".json"),
                                os.path.join(out_dir, name + ".json"))
    except Exception as e:
        print(f"{name}: не удалось сравнить ({e})")
        continue
    marks = []
    rec = "—"
    if noise_d is not None:
        dec_up = d > noise_d
        dec_dn = d < -max(noise_d, guard)   # регрессия decode: за шум или за жёсткий порог
        pre_up, pre_dn = p > noise_p, p < -noise_p
        if dec_up: marks.append("decode ↑")
        if dec_dn: marks.append("decode ↓")
        if pre_up: marks.append("prefill ↑")
        if pre_dn: marks.append("prefill ↓")
        verdict = ("реальный эффект: " + ", ".join(marks)) if marks else "в пределах шума"
        if "-only-" in name:
            if dec_dn:
                rec = "❌ не внедрять: decode падает"
            elif dec_up or pre_up:
                rec = "✅ внедрять"
            else:
                rec = "— нейтрально"
    else:
        verdict = "в пределах шума (полоса шума не измерена)"
    det = (load(name) or {}).get("meta", {}).get("deterministic")
    if det is False:
        verdict = "НЕДЕТЕРМИНИРОВАН (повторы расходятся) — дельта не считается"
        rec = "—"
    if name in broken:
        verdict = "ОТВЕТ СЛОМАН (" + "; ".join(broken[name][:2]) + ") — дельта не считается"
        rec = "—"
    rows.append((name, n, d, p, ta, tb, verdict, rec, note))

rows.sort(key=lambda r: -(r[2]))  # по приросту decode, сверху самые полезные
lines = []
lines.append(f"# Прирост каждой фичи против эталона (все фичи выключены) — {datetime.datetime.now():%Y-%m-%d %H:%M}")
lines.append("")
lines.append(f"* эталон: `{base_name}.json` — все фичи форка выключены")
if noise_d is not None:
    lines.append(f"* пол шума: decode ±{noise_d:.1f}%, prefill ±{noise_p:.1f}% "
                 f"(эталон, два прогона: `{base_name}` против `{noise_name}`)")
if skipped:
    lines.append("* НЕ сравнивались (другой квант или нет отпечатка): " + ", ".join(skipped))
lines.append("* прирост = насколько вариант быстрее эталона; реален, только когда больше шума")
lines.append("* сумма приростов отдельных фич может не сходиться с «ВСЕ ФИЧИ ВМЕСТЕ» — фичи взаимодействуют")
if guard > 0:
    lines.append(f"* жёсткий порог decode-регрессии: −{guard:.1f}% (env DECODE_GUARD_PCT)")
lines.append("")
lines.append("| вариант | пар | decode прирост | prefill прирост | TTFT мед. эталон→вариант | вывод | рекомендация |")
lines.append("|---|---:|---:|---:|---|---|---|")
for name, n, d, p, ta, tb, v, rec, note in rows:
    lines.append(f"| {label(name)}{note} | {n} | {d:+.1f}% | {p:+.1f}% | {ta:.2f}s → {tb:.2f}s | {v} | {rec} |")
lines.append("")
if broken or odd:
    lines.append("## Проверка целостности ответов (к `%s`)" % qref)
    for nm in sorted(broken):
        lines.append("* СЛОМАН `%s`: %s" % (nm, "; ".join(broken[nm][:4])))
    for nm in sorted(odd):
        lines.append("* расходится с базой с первых символов `%s`: %s (нормально для ячеек, меняющих "
                     "раскладку экспертов: --no-freeze, iq-лейн)" % (nm, ", ".join(odd[nm][:4])))
    if broken:
        lines.append("* пустой или вчетверо более короткий ответ — это не дрейф округлений, а сломанная "
                     "модель: скорость такой ячейки не считается.")
    lines.append("")
lines.append("## Контроль decode (decode не должен падать после патчей)")
if noise_d is not None:
    thr = max(noise_d, guard)
    all_rows = [r for r in rows if r[0].endswith("-all-on")]
    if all_rows:
        d_all = all_rows[0][2]
        lines.append(f"* весь набор (ВСЕ ФИЧИ ВМЕСТЕ): decode {d_all:+.1f}% (порог регрессии −{thr:.1f}%) → "
                     + ("decode-безопасен" if d_all >= -thr else f"РЕГРЕССИЯ decode на {abs(d_all):.1f}%"))
    bad = [label(r[0]) for r in rows if "-only-" in r[0] and r[2] < -thr]
    lines.append("* фичи с реальным падением decode: " + (", ".join(bad) if bad else "нет"))

# CPU lane: 80 — та же рабочая спека без iq256; 81/82 — с ним.  Здесь считается ПАРА, а не против эталона:
# иначе эффект лейна тонет в сумме всех фич и в дрейфе между временами прогонов.
if "80-eta-iq256off" in names:
    lines.append("")
    lines.append("## CPU lane iq256 (пара к `80-eta-iq256off`)")
    for nm, lbl in (("81-on-iq256", "оба (gate/up + down)"), ("82-on-iq256-gu", "только gate/up"),
                    ("83-on-iq256-512", "iq512 на группах 2+ токена"), ("84-on-iq512-min1", "iq512 и на 1 токене")):
        if nm in names:
            try:
                nn, dd, pp, ta, tb = delta(os.path.join(out_dir, "80-eta-iq256off.json"),
                                           os.path.join(out_dir, nm + ".json"))
                lines.append(f"* {lbl}: decode {dd:+.1f}%, prefill {pp:+.1f}% ({nn} пар, TTFT {ta:.2f} → {tb:.2f}s)")
            except Exception as e:
                lines.append(f"* {lbl}: не удалось сравнить ({e})")

# lossless-ручки 2026-11-24 (85-87) — тоже пара к 80-eta-iq256off: каждая меняет ровно одну ручку.
los = (("85-no-cpu", "cpu-share 0 (CPU-лейн не делит шину)"),
       ("86-threads-all", "threads = все логические (32)"),
       ("87-reserve256", "vram-reserve 256 МиБ (кэшу больше)"),
       ("88-no-freeze", "без FREEZE (адаптивный кэш; ответы дрейфуют)"),
       ("89-attend-batch1", "attend-batch 1"),
       ("90-idx-mma2", "idx-mma 2"),
       ("91-idx-fused", "idx-fused 1"),
       ("32-attend-batch2", "attend-batch 2 (upstream TC batch attention)"),
       ("33-idx-mma3", "idx-mma 3 (upstream batch indexer)"),
       ("92-ctxfull", "ctx-cap 132k (KV-бюджет 871 МиБ)"),
       ("93-pb1024", "prompt-batch 1024 (префилл против кэша)"),
       ("94-graphs", "графы включены (DEL --no-graphs)"),
       ("69-eta-graphs", "графы на прод-аргументах (пара к 80)"),
       ("53-eta-nographs", "без графов на прод-аргументах (контроль к 80)"),
       ("54-eta-tailskipall", "tail-skip по рангу, без зависимости от VRAM"),
       ("39-eta-pb4096", "prompt-batch 4096: вдвое меньше вызовов на префилле"),
       ("36-eta-pb2048", "prompt-batch 2048 (контроль к 39, по hit-рейту)"),
       ("38-eta-pb4096-read", "prompt-batch 4096 + чтение 3072 МиБ"),
       ("67-eta-threads20", "20 потоков (SMT) против 16 физических"),
       ("68-eta-ram0", "без RAM-пула экспертов: page cache прямо в прижатый буфер"),
       ("44-readheat", "read-heat 1 (тепло в recent_, follow двигает)"),
       ("45-readfill", "дозаливка кэша по роутингу чтения (hold)"),
       ("46-pcie35", "35% CPU-экспертов на карту по PCIe (pcie_frac)"),
       ("47-spin20", "спин пула 20 мс (Basalt)"),
       ("48-prompskip", "prompt skip: дальние строки останавливаются раньше"),
       ("49-pooleveloff", "пул не дотягивает освобождённую загрузкой карту"),
       ("50-reserve320", "резерв VRAM 320 вместо 512 МиБ"),
       ("79-graph-logits", "графы: только logits"),
       ("95-graph-cardmo", "графы: только маршрутизатор карты (c)"),
       ("96-graph-tail", "графы: только tail"),
       ("97-graph-shared", "графы: только shared"),
       ("98-graph-head", "графы: только head"))
if "80-eta-iq256off" in names and any(nm in names for nm, _ in los):
    lines.append("")
    los_base = "37-on-lossless" if "37-on-lossless" in names else "80-eta-iq256off"
    lines.append(f"## lossless-ручки (пара к `{los_base}`)")
    for nm, lbl in los:
        if nm not in names:
            continue
        try:
            nn, dd, pp, ta, tb = delta(os.path.join(out_dir, los_base + ".json"),
                                       os.path.join(out_dir, nm + ".json"))
            lines.append(f"* {lbl}: decode {dd:+.1f}%, prefill {pp:+.1f}% ({nn} пар, TTFT {ta:.2f} → {tb:.2f}s)")
        except Exception as e:
            lines.append(f"* {lbl}: не удалось сравнить ({e})")

# детально по промптам: decode Δ каждого варианта против эталона
aggs = {nm: agg(os.path.join(out_dir, nm + ".json")) for nm in names}
lottery = []
for i in sorted({i for _p, dd, _t in aggs.values() for i in dd}):
    vals = [dd[i] for _p, dd, _t in aggs.values() if i in dd]
    if len(vals) >= 4 and max(vals) / min(vals) > 1.6:
        lottery.append(i)
if lottery:
    lines.append("")
    lines.append(f"(!) «лотерея драфта» (decode различается >1.6x между захватами): "
                 f"{', '.join(lottery)} — их дельты шумные; в расчёте берётся максимум decode по повторам")
lines.append("")
lines.append("## decode Δ по промптам против эталона, %")
lines.append("")

def short(nm):
    return nm.split("-only-", 1)[1] if "-only-" in nm else label(nm)

cols = [nm for nm in names if nm != base_name]
_bd = aggs[base_name][1]
lines.append("| промпт | " + " | ".join(short(nm) for nm in cols) + " |")
lines.append("|---|" + "---:|" * len(cols))
for i in sorted(_bd):
    cells = []
    for nm in cols:
        dd = aggs[nm][1]
        cells.append(f"{(dd[i] / _bd[i] - 1) * 100:+.0f}%" if i in dd and _bd[i] > 0 else "-")
    lines.append(f"| {i} | " + " | ".join(cells) + " |")
md = os.path.join(out_dir, "summary.md")
with open(md, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nсводка: {md}")
PY

if (( ${#failed[@]} > 0 )); then
  log ""
  log "не удались варианты: ${failed[*]} (подробности в sweep.log)"
fi
log "готово. конфиг восстановлен из $BACKUP, сервер работает на нём."
