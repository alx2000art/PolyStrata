#!/usr/bin/env python3
"""Print a GGUF file's tensor names and shapes (and the keys' values for a few interesting metadatas).

Usage:
    python3 gguf_shapes.py <file.gguf> [name-substring ...]

With substrings, only tensors whose name contains one of them are printed.
The MTP investigation needs the nextn tensors' real widths: the stacked form (ik_llama.cpp PR 2216)
has nextn.hnorm of n_embd*hc and nextn.eh_proj [2*n_embd*hc -> n_embd*hc], the legacy form
has n_embd and [2*n_embd -> n_embd].
"""

import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rd(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError("unexpected end of file")
    return b


def u32(f):
    return struct.unpack("<I", rd(f, 4))[0]


def u64(f):
    return struct.unpack("<Q", rd(f, 8))[0]


def s(f):
    return rd(f, u64(f)).decode("utf-8", "replace")


def skip_value(f, t):
    """Skip one metadata value of GGUF type t; strings/arrays return a readable form instead."""
    if t in SIZES:
        data = rd(f, SIZES[t])
        if t == 4:
            return struct.unpack("<I", data)[0]
        if t == 5:
            return struct.unpack("<i", data)[0]
        if t == 6:
            return struct.unpack("<f", data)[0]
        if t == 7:
            return bool(data[0])
        return None
    if t == 8:   # string
        return s(f)
    if t == 9:   # array
        et = u32(f)
        n = u64(f)
        items = []
        for _ in range(n):
            items.append(skip_value(f, et))
        return items
    raise ValueError(f"unknown metadata type {t}")


def main():
    path = sys.argv[1]
    wants = sys.argv[2:]
    with open(path, "rb") as f:
        if rd(f, 4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        ver = u32(f)
        n_tensors = u64(f)
        n_kv = u64(f)
        print(f"{path}: GGUF v{ver}, {n_tensors} tensors, {n_kv} metadata keys")
        for _ in range(n_kv):
            k = s(f)
            t = u32(f)
            v = skip_value(f, t)
            if any(w in k for w in ("architecture", "block_count", "embedding_length", "nextn",
                                    "hyper_connection", "hparam", "expert", "context_length", "compress_ratio")):
                vs = str(v)
                if len(vs) > 120:
                    vs = vs[:117] + "..."
                print(f"  kv {k} = {vs}")
        print("tensors:")
        for _ in range(n_tensors):
            name = s(f)
            nd = u32(f)
            dims = [u64(f) for _ in range(nd)]
            tt = u32(f)
            off = u64(f)
            if wants and not any(w in name for w in wants):
                continue
            shaped = "x".join(str(d) for d in dims)
            print(f"  {name:48s} {shaped:28s} type {tt}")


if __name__ == "__main__":
    main()
