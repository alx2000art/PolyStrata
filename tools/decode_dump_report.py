#!/usr/bin/env python3
"""decode_dump_report.py ENGINE_SEGMENT SERVER_SEGMENT REPORT - where a decode token's time goes.

The engine's stderr (STRATA_POLY_STAGE2_DEBUG, and STRATA_EAGLE_DEBUG=1 keeps it) prints, for the answer's
path, one line a layer a token:
    [moe] il=3 n=1 route 2.14 ms (wait 1.02, host 1.12), cpu 7.30 ms, total 12.90 ms, cached 5, host_experts 3
and, where the CPU and the card both had experts of the layer:
    [moe] il=3 cpu 7.30 ms / gpu 4.10 ms (join 0.01, both in parallel)
The summary line may come before or after the join line of the same layer: the card's thread prints it when the
card's part ends, the host prints the join when its own part does.  A token is a run of lines whose il starts
at 0 again.

The token's total time is not in the engine's log: the server's "done: N tokens in X s (Y tok/s)" line is the
only place it appears, and the segment passed here is the server's own log of this arm.
"""
import re
import statistics
import sys

ENG, SRV, OUT = sys.argv[1:4]

RXD = re.compile(r"\[moe\] il=(\d+) n=(\d+) route ([\d.]+) ms \(wait ([\d.]+), host ([\d.]+)\), "
                 r"cpu ([\d.]+) ms, total ([\d.]+) ms, cached (\d+), host_experts (\d+)")
RXJ = re.compile(r"\[moe\] il=(\d+) cpu ([\d.]+) ms / gpu ([\d.]+) ms \(join ([\d.]+), both in parallel\)")
RXDONE = re.compile(r"done: (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)")

eng = open(ENG, encoding="utf-8", errors="replace").read()
srv = open(SRV, encoding="utf-8", errors="replace").read() if SRV else ""

events = []   # (kind, il, match)
prompt_batches = 0
for line in eng.splitlines():
    m = RXD.search(line)
    if m:
        if int(m.group(2)) != 1:      # a prompt batch prints its own form; the decode is n == 1
            prompt_batches += 1
            continue
        events.append(("sum", int(m.group(1)), m))
        continue
    m = RXJ.search(line)
    if m:
        events.append(("join", int(m.group(1)), m))

# A token ends before an il=0 event in a chunk that already has one.
chunks, cur = [], []
for kind, il, m in events:
    if il == 0 and any(i == 0 for _, i, _ in cur):
        chunks.append(cur)
        cur = []
    cur.append((kind, il, m))
if cur:
    chunks.append(cur)

tokens = []
for chunk in chunks:
    layers, joins = {}, {}
    for kind, il, m in chunk:
        if kind == "sum":
            layers[il] = dict(wait=float(m.group(4)), host=float(m.group(5)), cpu=float(m.group(6)),
                              total=float(m.group(7)))
        else:
            joins[il] = dict(cpu=float(m.group(2)), gpu=float(m.group(3)), join=float(m.group(4)))
    if layers:
        tokens.append(dict(layers=layers, joins=joins))

dones = [(int(n), float(el), float(tps)) for n, el, tps in RXDONE.findall(srv)]
token_ms = 1000.0 / dones[-1][2] if dones and dones[-1][2] > 0 else None


def med(xs):
    return statistics.median(xs) if xs else 0.0


per = dict(wait=[], host=[], cpu=[], card=[], total=[], cpu_lag=[], join_wait=[])
for tk in tokens:
    w = sum(d["wait"] for d in tk["layers"].values())
    h = sum(d["host"] for d in tk["layers"].values())
    c = sum(d["cpu"] for d in tk["layers"].values())
    t = sum(d["total"] for d in tk["layers"].values())
    card = sum(max(0.0, d["total"] - d["wait"] - d["host"] - d["cpu"]) for d in tk["layers"].values())
    lag = sum(max(0.0, j["cpu"] - j["gpu"]) for j in tk["joins"].values())
    jw = sum(j["join"] for j in tk["joins"].values())
    for k, v in (("wait", w), ("host", h), ("cpu", c), ("card", card), ("total", t), ("cpu_lag", lag),
                 ("join_wait", jw)):
        per[k].append(v)

lines = []
A = lines.append
A("# Дамп декода: куда уходит время токена и что ждёт карта")
A("")
A(f"Сегмент движка: {ENG} ({len(eng.splitlines())} строк, {prompt_batches} строк промпт-батчей пропущено)")
A(f"Декод-токенов распознано: **{len(tokens)}** (по последовательностям `[moe] ... n=1` с il от 0)")
if dones:
    A("Запросы (сервер): " + "; ".join(f"{n} токенов за {el:.1f} s ({tps:.1f} tok/s)" for n, el, tps in dones))
else:
    A("Строк `done: N tokens ...` в логе сервера нет — доля MoE от токена не посчитана.")
A("")

if not tokens:
    A("## [moe]-строк декода нет")
    A("")
    A("Проверь: (1) движок собран из ветки с [moe]-профилем; (2) в env применились "
      "STRATA_POLY_STAGE2_DEBUG=1 и STRATA_EAGLE_DEBUG=1 (без второго первый игнорируется); "
      "(3) все эксперты были в VRAM (`all_cached`) — тогда moe() не печатает; (4) запросы действительно "
      "шли после arm.")
else:
    A("## На токен (медиана по всем токенам сегмента; суммы по слоям, ms)")
    A("")
    A("| фаза | ms | что это |")
    A("|---|---:|---|")
    A(f"| MoE целиком (`total`) | {med(per['total']):.2f} | весь moe()-вызов слоёв, сумма по слоям |")
    A(f"| · ожидание роутера (`wait`) | {med(per['wait']):.2f} | карта считает route_rows, хост ждёт top-k |")
    A(f"| · хост (`host`) | {med(per['host']):.2f} | списки экспертов/границы; на карте тогда может "
      f"идти shared-эксперт |")
    A(f"| · CPU-эксперты (`cpu`) | {med(per['cpu']):.2f} | счёт на 16 потоках, параллельно карте |")
    A(f"| · карта (`total−wait−host−cpu`) | {med(per['card']):.2f} | GPU-часть MoE и копии стейджинга |")
    A(f"| CPU-отставание `Σmax(0, cpu−gpu)` | {med(per['cpu_lag']):.2f} | карта простаивает, пока CPU "
      f"досчитывает экспертов |")
    A(f"| `join` (хост ждёт карту) | {med(per['join_wait']):.2f} | карта дольше CPU-части (не простой карты) |")
    A("")
    if token_ms:
        A(f"Токен по серверу: **{token_ms:.2f} ms** ({1000.0 / token_ms:.1f} tok/s). "
          f"MoE занимает {med(per['total']):.2f} ms = **{100.0 * med(per['total']) / token_ms:.0f}%**; "
          f"остальное — плотные веса, attention, запуски/синки: "
          f"**{token_ms - med(per['total']):.2f} ms**.")
        A(f"Из MoE карта занята (`card`) {med(per['card']):.2f} ms, простаивает на CPU-экспертах "
          f"{med(per['cpu_lag']):.2f} ms, ждёт роутер {med(per['wait']):.2f} ms (карта в это время тоже "
          f"считает), хост строит списки {med(per['host']):.2f} ms (частично прикрыто shared-экспертом).")
    else:
        A("Токен-время неизвестно (нет `done`-строки) — доля MoE не посчитана.")
    A("")
    A("## По слоям (медианы по токенам, ms)")
    A("")
    A("| il | wait | host | cpu | card | total | слоёв с CPU-сплитом |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    ils = sorted({il for tk in tokens for il in tk["layers"]})
    for il in ils:
        w = med([tk["layers"][il]["wait"] for tk in tokens if il in tk["layers"]])
        h = med([tk["layers"][il]["host"] for tk in tokens if il in tk["layers"]])
        c = med([tk["layers"][il]["cpu"] for tk in tokens if il in tk["layers"]])
        t = med([tk["layers"][il]["total"] for tk in tokens if il in tk["layers"]])
        card = med([max(0.0, tk["layers"][il]["total"] - tk["layers"][il]["wait"] - tk["layers"][il]["host"]
                        - tk["layers"][il]["cpu"]) for tk in tokens if il in tk["layers"]])
        nj = sum(1 for tk in tokens if il in tk["joins"])
        A(f"| {il} | {w:.2f} | {h:.2f} | {c:.2f} | {card:.2f} | {t:.2f} | {nj}/{len(tokens)} |")
    A("")
    A("## Как читать")
    A("")
    A("- `wait` — не простой карты: карта в это время считает роутер (route_rows), простаивает хост.")
    A("- `host` — хост строит списки; карта может быть занята shared-экспертом того же слоя.")
    A("- `Σmax(0,cpu−gpu)` — единственная строка, где карта точно простаивает: её эксперты кончились "
      "раньше, чем CPU досчитал свои.")
    A("- `total−wait−host−cpu` — то, что на карте реально шло: MoE-ядро и копии стейджинга.")
    A("- Остальное на токен (плотные/attention/запуски) — кандидат на графы/префетч; если оно большое, "
      "а CPU-отставание мало — простой в запусках/синках, не в экспертах.")

rep = "\n".join(lines) + "\n"
open(OUT, "w", encoding="utf-8").write(rep)
sys.stdout.write(rep)
