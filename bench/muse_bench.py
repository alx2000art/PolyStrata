#!/usr/bin/env python3
"""Muse-Glimmer engine sweep: one config JSON, several settings, one resident engine per config.

The server is restarted for every config because the engine reads its command-line flags and
environment at load.  The same prompts (built once from the repo's docs with the model's tokenizer)
are sent as one-shot chat requests; a fixed-width nonce at their start defeats the prompt cache.
Server-side timings (llama.cpp's names) give prompt and decode tok/s and DFlash acceptance.

    .venv/bin/python bench/muse_bench.py run --config muse.json --out bench/results/muse-sweep
    .venv/bin/python bench/muse_bench.py summary --out bench/results/muse-sweep

Default configs: base, no_draft, il_off, flash_q8, w8, w8_wide, lookup0.
Optional: pb1024, pb256, nographs, kv_fp16_32k (see --list-configs).
"""
import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ["docs/BACKENDS.md", "docs/GLM.md", "docs/DETAILS.md", "README.md"]
DEFAULT_CELLS = [("4k", 4000), ("12k", 12000)]
DEFAULT_CONFIGS = ["base", "no_draft", "il_off", "flash_q8", "w8", "w8_wide", "lookup0"]

CONFIGS = {
    "base": {
        "desc": "config as written (DFlash window 4, native_mmvq_il 1-4 columns, q8 KV, lookup 3)",
    },
    "no_draft": {
        "desc": "single token, no DFlash and no lookup (pure decode baseline)",
        "args_add": ["--no-draft", "--window", "1", "--lookup", "0"],
    },
    "il_off": {
        "desc": "native_mmvq_il off (plain native_mmvq for 1-4 columns)",
        "env": {"STRATA_MMVQ_IL": "0"},
    },
    "flash_q8": {
        "desc": "q8 KV in the dim128 FlashAttention-2 prompt path",
        "env": {"STRATA_POLY_FLASH128_Q8": "1"},
    },
    "w8": {
        "desc": "DFlash window 8 (IL stays 1-4 columns; 5-8 plain)",
        "env": {"STRATA_POLY_DFLASH_WINDOW": "8"},
    },
    "w8_wide": {
        "desc": "DFlash window 8 with IL 5-8 columns",
        "env": {"STRATA_POLY_DFLASH_WINDOW": "8", "STRATA_MMVQ_IL_WIDE": "1"},
    },
    "lookup0": {
        "desc": "n-gram lookup drafts off",
        "args_add": ["--lookup", "0"],
    },
    "pb1024": {
        "desc": "prompt batch 1024 (may not fit VRAM with the drafter)",
        "args_set": {"--prompt-batch": "1024"},
    },
    "pb256": {
        "desc": "prompt batch 256",
        "args_set": {"--prompt-batch": "256"},
    },
    "nographs": {
        "desc": "CUDA graphs off",
        "args_add": ["--no-graphs"],
    },
    "kv_fp16_32k": {
        "desc": "fp16 KV at max-context 32768 (VRAM test; not the same context cap)",
        "args_set": {"--kv": "fp16", "--max-context": "32768"},
    },
}


def parse_cells(spec):
    out = []
    default = dict(DEFAULT_CELLS)
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, n = part.split("=", 1)
            out.append((name.strip(), int(n)))
        elif part in default:
            out.append((part, default[part]))
        else:
            n = int(part)
            out.append(("%dk" % max(1, round(n / 1000.0)), n))
    if not out:
        raise SystemExit("no benchmark cells")
    return out


def resolve_tokenizer(cfg, cfg_path):
    t = cfg.get("tokenizer")
    if not t:
        raise SystemExit("config has no tokenizer")
    p = Path(t)
    cands = [p] if p.is_absolute() else [
        ROOT / p,
        Path(cfg.get("cwd") or ROOT) / p,
        Path(cfg_path).resolve().parent / p,
    ]
    for c in cands:
        if (c / "vocab.json").exists():
            return c.resolve()
    raise SystemExit("tokenizer not found: %s (tried %s)" % (t, ", ".join(str(c) for c in cands)))


def make_prompts(out, cells, corpus, tok):
    need = max(n for _, n in cells)
    ids = []
    for f in corpus:
        text = Path(f).read_text(encoding="utf-8", errors="replace")
        ids.extend(tok.encode(text))
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise SystemExit("corpus has %d tokens, need %d" % (len(ids), need))
    prompts = {}
    for name, n in cells:
        text = tok.decode(ids[:n])
        (out / ("prompt-%s.txt" % name)).write_text(text, encoding="utf-8")
        prompts[name] = text
    return prompts


def http_json(url, key="", body=None, timeout=3600.0):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + str(key)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def port_in_use(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def build_config(base, base_path, base_tok, name, spec, out, port, round_no):
    cfg = json.loads(json.dumps(base))
    args = list(cfg.get("args") or [])
    for k, v in (spec.get("args_set") or {}).items():
        v = str(v)
        if k in args and args.index(k) + 1 < len(args):
            args[args.index(k) + 1] = v
        elif k in args:
            args.append(v)
        else:
            args += [k, v]
    args += [str(x) for x in (spec.get("args_add") or [])]
    cfg["args"] = args
    env = dict(cfg.get("env") or {})
    for k, v in (spec.get("env") or {}).items():
        env[str(k)] = str(v)
    if env:
        cfg["env"] = env
    cfg["tokenizer"] = str(base_tok)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cfg["log"] = str((logs / ("engine-%s-r%d.log" % (name, round_no))).resolve())
    cfg["port"] = port
    cfg.pop("host", None)  # the benchmark binds 127.0.0.1 through --host
    cfgs = out / "configs"
    cfgs.mkdir(parents=True, exist_ok=True)
    p = cfgs / ("cfg-%s-r%d.json" % (name, round_no))
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return cfg, p


def start_server(cfg_path, out, name, round_no, host, port, timeout):
    if port_in_use(host, port):
        raise RuntimeError("port %d on %s is already in use (stop the running server first)" % (port, host))
    log_path = out / "logs" / ("server-%s-r%d.log" % (name, round_no))
    log = open(log_path, "w", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    cmd = [
        sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
        "--config", str(cfg_path), "--host", host, "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                            text=True, env=env, start_new_session=True)
    t0 = time.time()
    url = "http://%s:%d/health" % (host, port)
    while time.time() - t0 < timeout:
        rc = proc.poll()
        if rc is not None:
            log.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            raise RuntimeError("server exited rc=%s; log %s\n%s" % (rc, log_path, "\n".join(tail)))
        try:
            r = http_json(url, timeout=2.0)
            if r.get("status", "ok") == "ok":
                return proc, log, log_path, time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    stop_server(proc, log)
    raise RuntimeError("server not ready in %ds; log %s" % (timeout, log_path))


def stop_server(proc, log):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    try:
        log.close()
    except Exception:
        pass
    time.sleep(4.0)  # let the driver give the VRAM back before the next engine loads


def chat(base_url, key, model, text, max_tokens, temp):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": int(max_tokens),
        "temperature": float(temp),
        "stream": False,
        "cache_prompt": False,
    }
    t0 = time.time()
    r = http_json(base_url + "/v1/chat/completions", key=key, body=body, timeout=3600.0)
    wall = time.time() - t0
    tm = r.get("timings") or {}
    usage = r.get("usage") or {}
    msg = ((r.get("choices") or [{}])[0].get("message") or {})
    out = {
        "wall_s": round(wall, 2),
        "prompt_n": tm.get("prompt_n", usage.get("prompt_tokens")),
        "prompt_ms": tm.get("prompt_ms"),
        "prompt_tps": tm.get("prompt_per_second"),
        "cache_n": tm.get("cache_n"),
        "pred_n": tm.get("predicted_n", usage.get("completion_tokens")),
        "decode_ms": tm.get("predicted_ms"),
        "pred_tps": tm.get("predicted_per_second"),
        "draft_offered": tm.get("draft_n"),
        "draft_accepted": tm.get("draft_n_accepted"),
        "finish": ((r.get("choices") or [{}])[0]).get("finish_reason"),
        "text_len": len(msg.get("content") or ""),
        "text": msg.get("content") or "",
        "reasoning_len": len(msg.get("reasoning_content") or ""),
    }
    return out


def print_summary(out):
    raw = out / "raw"
    rows = {}
    errors = 0
    for f in sorted(raw.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.setdefault((r["config"], r["cell"], r["temp"]), []).append(r)
    for f in sorted(raw.glob("errors.jsonl")):
        errors += len([x for x in f.read_text(encoding="utf-8").splitlines() if x.strip()])
    med = lambda xs: statistics.median(xs) if xs else None

    print("\n| config | cell | temp | n | prompt tok/s | prompt ms | decode tok/s | draft acc | draft share |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    summary = {}
    for (cfg, cell, temp), rs in sorted(rows.items()):
        pp = [r["prompt_tps"] for r in rs if r.get("prompt_tps") is not None]
        pms = [r["prompt_ms"] for r in rs if r.get("prompt_ms") is not None]
        tg = [r["pred_tps"] for r in rs if r.get("pred_tps") is not None]
        acc, share = [], []
        for r in rs:
            o, a = r.get("draft_offered"), r.get("draft_accepted")
            if o:
                acc.append(float(a or 0) / float(o))
                if r.get("pred_n"):
                    share.append(float(a or 0) / float(r["pred_n"]))
        row = {
            "n": len(rs),
            "prompt_tps": med(pp), "prompt_ms": med(pms), "pred_tps": med(tg),
            "draft_acc": med(acc), "draft_share": med(share),
            "config": cfg, "cell": cell, "temp": temp,
        }
        summary["%s|%s|%g" % (cfg, cell, temp)] = row
        print("| %s | %s | %.2f | %d | %s | %s | %s | %s | %s |" % (
            cfg, cell, temp, len(rs),
            "%.1f" % row["prompt_tps"] if row["prompt_tps"] is not None else "-",
            "%.1f" % row["prompt_ms"] if row["prompt_ms"] is not None else "-",
            "%.2f" % row["pred_tps"] if row["pred_tps"] is not None else "-",
            "%.3f" % row["draft_acc"] if row["draft_acc"] is not None else "-",
            "%.3f" % row["draft_share"] if row["draft_share"] is not None else "-",
        ))
    if errors:
        print("errors: %d (see raw/errors.jsonl)" % errors)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    md = out / "summary.md"
    # rerender markdown from summary for the file
    lines = [
        "| config | cell | temp | n | prompt tok/s | prompt ms | decode tok/s | draft acc | draft share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.values():
        fmt = lambda v, p: (p % v) if v is not None else "-"
        lines.append("| %s | %s | %.2f | %d | %s | %s | %s | %s | %s |" % (
            row["config"], row["cell"], row["temp"], row["n"],
            fmt(row["prompt_tps"], "%.1f"), fmt(row["prompt_ms"], "%.1f"),
            fmt(row["pred_tps"], "%.2f"), fmt(row["draft_acc"], "%.3f"),
            fmt(row["draft_share"], "%.3f")))
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(a):
    base_path = Path(a.config).expanduser().resolve()
    base = json.loads(base_path.read_text(encoding="utf-8-sig"))
    out = Path(a.out).expanduser().resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    tok_dir = resolve_tokenizer(base, base_path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import strata_tokenizer as ST
    except Exception as e:
        raise SystemExit("cannot import tools/strata_tokenizer.py: %s (run with the repo's .venv/bin/python)" % e)
    tok = ST.Tokenizer.from_dir(tok_dir)
    cells = parse_cells(a.cells)
    corpus = a.corpus or [str(ROOT / p) for p in DEFAULT_CORPUS if (ROOT / p).exists()]
    if not corpus:
        raise SystemExit("no corpus files")
    prompts = make_prompts(out, cells, corpus, tok)

    names = [x.strip() for x in a.configs.split(",") if x.strip()] if a.configs else DEFAULT_CONFIGS
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit("unknown config(s): %s (see --list-configs)" % ", ".join(unknown))
    temps = [float(x) for x in a.temps.split(",") if x.strip()]
    if not temps:
        raise SystemExit("no temperatures")
    key = base.get("api_key", "")
    model = base.get("model_name") or "muse-glimmer"
    base_url = "http://%s:%d" % (a.host, a.port)

    for rnd in range(a.rounds):
        order = names if rnd % 2 == 0 else list(reversed(names))
        for name in order:
            spec = CONFIGS[name]
            proc = log = None
            try:
                cfg, cfg_path = build_config(base, base_path, tok_dir, name, spec, out, a.port, rnd)
                proc, log, log_path, startup = start_server(cfg_path, out, name, rnd, a.host, a.port, a.timeout)
                # warm-up: graph capture, kernel load, drafter rings
                chat(base_url, key, model, "[bench warmup]\nSay hello.", 16, 0.0)
                for ci, (cell, n) in enumerate(cells):
                    for rep in range(a.reps):
                        for ti, temp in enumerate(temps):
                            nonce = "[bench %02d%02d%02d]\n" % (rnd % 100, rep % 100, ci % 100)
                            text = nonce + prompts[cell] + "\n\nWrite a detailed technical summary of the text above."
                            rec = chat(base_url, key, model, text, a.max_tokens, temp)
                            rec.update({
                                "config": name, "round": rnd, "cell": cell, "temp": temp,
                                "rep": rep, "prompt_target": n, "startup_s": round(startup, 1),
                                "desc": spec.get("desc", ""),
                            })
                            path = out / "raw" / ("%s.jsonl" % name)
                            with open(path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            acc = "/".join(str(rec.get(k)) for k in ("draft_accepted", "draft_offered"))
                            print("%-10s r%d %-4s t%.2f  pp %s tok/s (%s ms)  tg %s tok/s  draft %s  gen %s" % (
                                name, rnd, cell, temp, rec.get("prompt_tps"), rec.get("prompt_ms"),
                                rec.get("pred_tps"), acc, rec.get("pred_n")), flush=True)
            except Exception as e:
                print("ERROR %s r%d: %s" % (name, rnd, e), file=sys.stderr, flush=True)
                with open(out / "raw" / "errors.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"config": name, "round": rnd, "error": str(e)}) + "\n")
            finally:
                if proc is not None:
                    stop_server(proc, log)
    print_summary(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "summary", "list-configs"])
    ap.add_argument("--config", default="muse.json", help="base Muse run config (JSON)")
    ap.add_argument("--out", default="bench/results/muse-sweep", help="output directory")
    ap.add_argument("--configs", help="comma-separated subset of config names (default: %s)" %
                    ",".join(DEFAULT_CONFIGS))
    ap.add_argument("--cells", default=",".join("%s=%d" % c for c in DEFAULT_CELLS),
                    help="prompt cells: name=tokens or 4k,12k")
    ap.add_argument("--rounds", type=int, default=1, help="interleaved rounds (2 for medians)")
    ap.add_argument("--reps", type=int, default=1, help="requests per cell per round")
    ap.add_argument("--temps", default="0.0", help="comma-separated temperatures")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1531)
    ap.add_argument("--timeout", type=int, default=900, help="server ready timeout, seconds")
    ap.add_argument("--corpus", nargs="*", help="prompt source files (default: repo docs)")
    a = ap.parse_args()
    if a.mode == "list-configs":
        for k, v in CONFIGS.items():
            mark = "*" if k in DEFAULT_CONFIGS else " "
            print("%s %-14s %s" % (mark, k, v.get("desc", "")))
        return
    if a.mode == "summary":
        print_summary(Path(a.out).expanduser().resolve())
        return
    cmd_run(a)


if __name__ == "__main__":
    main()
