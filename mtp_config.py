#!/usr/bin/env python3
"""Add the MTP drafter to the engine config, or take it back out.

The drafter is two flags for the engine and one line for the request log:

    --draft-model ~/models/DeepSeek-V4-Flash-MTP-bf16.gguf  --window 2
    env: STRATA_REQUEST_LINES=1   (the draft accepted/offered lines of a request)

Usage:
    python3 mtp_config.py apply            # backup, add the flags, print the result
    python3 mtp_config.py off              # restore the newest apply backup
    python3 mtp_config.py status           # what the config holds now
    python3 mtp_config.py apply --window 3 --file ~/models/other.gguf

The config is never rewritten in place: a backup <config>.bak-mtp-<timestamp> is
made first, and `off` restores it.  Apply is idempotent - a second run keeps one
copy of each flag.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time

DEFAULT_CONFIG = os.path.expanduser("~/PolyStrata/strata-dsv4-ud-iq2_xxs.json")
DEFAULT_MTP = os.path.expanduser("~/models/DeepSeek-V4-Flash-MTP-bf16.gguf")
MTP_BYTES = 5884978624
REQUEST_LINES = "STRATA_REQUEST_LINES"


def die(msg: str) -> None:
    print(f"mtp_config: {msg}", file=sys.stderr)
    sys.exit(1)


def load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        die(f"cannot read {path}: {e}")
    except ValueError as e:
        die(f"{path} is not valid JSON: {e}")


def save(path: str, data: dict) -> None:
    tmp = path + ".mtp-tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def strip_pair(args: list, flag: str) -> list:
    """Drop every `flag value` pair, keep everything else in order."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = True
            continue
        out.append(a)
    return out


def has_flag(args: list, flag: str) -> str:
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return ""


def describe(cfg: dict) -> str:
    args = cfg.get("args", [])
    draft, window = has_flag(args, "--draft-model"), has_flag(args, "--window")
    env = cfg.get("env", {})
    lines = [
        f"draft-model: {draft or '(none)'}",
        f"window:      {window or '(default)'}",
        f"{REQUEST_LINES}: {env.get(REQUEST_LINES, '(not set)')}",
    ]
    return "\n".join(lines)


def ensure_mtp_file(path: str) -> None:
    if not os.path.isfile(path):
        die(
            f"the drafter file is not there: {path}\n"
            "  fetch it: DRAFT_MTP=1 ./eagle3_fetch.sh   (5,884,978,624 bytes)"
        )
    size = os.path.getsize(path)
    if size != MTP_BYTES:
        print(
            f"mtp_config: warning: {path} is {size:,} bytes, expected {MTP_BYTES:,} - "
            "a partial download? the engine will refuse it",
            file=sys.stderr,
        )


def apply(config: str, mtp: str, window: str) -> None:
    cfg = load(config)
    ensure_mtp_file(mtp)
    args = list(cfg.get("args", []))
    first = not has_flag(args, "--draft-model")   # the backup keeps the state before the first apply
    args = strip_pair(args, "--draft-model")
    args = strip_pair(args, "--window")
    args += ["--draft-model", mtp, "--window", window]
    cfg["args"] = args
    env = dict(cfg.get("env", {}))
    env[REQUEST_LINES] = "1"
    cfg["env"] = env
    if first:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = f"{config}.bak-mtp-{stamp}"
        shutil.copy2(config, backup)
        print(f"backup: {backup}")
    save(config, cfg)
    print(f"applied to {config}:")
    print(describe(cfg))


def off(config: str) -> None:
    for backup in sorted(glob.glob(config + ".bak-mtp-*"), reverse=True):
        try:
            with open(backup, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            continue
        if has_flag(old.get("args", []), "--draft-model"):
            continue   # a backup of an already-applied state: not the one to go back to
        shutil.copy2(backup, config)
        print(f"restored {backup} -> {config}")
        print(describe(load(config)))
        return
    cfg = load(config)   # no clean backup: take the flags out in place
    args = strip_pair(list(cfg.get("args", [])), "--draft-model")
    args = strip_pair(args, "--window")
    cfg["args"] = args
    if REQUEST_LINES in cfg.get("env", {}):
        del cfg["env"][REQUEST_LINES]
    save(config, cfg)
    print(f"no clean backup - removed the flags from {config}")
    print(describe(load(config)))


def status(config: str) -> None:
    cfg = load(config)
    print(config)
    print(describe(cfg))
    if os.path.isfile(DEFAULT_MTP):
        print(f"drafter file: {DEFAULT_MTP} ({os.path.getsize(DEFAULT_MTP):,} bytes)")
    else:
        print(f"drafter file: {DEFAULT_MTP} (absent)")


def main() -> None:
    ap = argparse.ArgumentParser(description="MTP drafter flags in the engine config.")
    ap.add_argument("action", choices=["apply", "off", "status"])
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"default: {DEFAULT_CONFIG}")
    ap.add_argument("--file", default=DEFAULT_MTP, help=f"the drafter GGUF, default: {DEFAULT_MTP}")
    ap.add_argument("--window", default="2", help="the verification window (default 2)")
    a = ap.parse_args()
    if not os.path.isfile(a.config):
        die(f"no config at {a.config} (pass --config)")
    if a.action == "apply":
        apply(a.config, os.path.expanduser(a.file), a.window)
    elif a.action == "off":
        off(a.config)
    else:
        status(a.config)


if __name__ == "__main__":
    main()
