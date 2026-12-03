#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Parse xprofiler.report.csv (sectioned CSV) and print rollups.

Sections: 'XPU Kernel Statistics', 'XPU Kernel Statistics By XPU',
'CUDA API Statistics', and (NVTX runs only) 'XPUTX Range Statistics'.
Units in the CSV are nanoseconds.
"""

import collections
import csv
import re
import sys

CATS = [
    ("all_gather", re.compile(r"all_gather", re.I)),
    ("reduce_scatter", re.compile(r"reduce_scatter", re.I)),
    ("all_reduce", re.compile(r"all_reduce", re.I)),
    ("broadcast/other-comm", re.compile(r"broadcast|send|recv", re.I)),
    ("strided_copy", re.compile(r"strided_slice_copy|strided_copy", re.I)),
    ("layout/cast", re.compile(r"chunk_cat_cast|cluster_cast|transpose_0213", re.I)),
    ("attention", re.compile(r"flash_attention|scaled_dot_product|attention", re.I)),
    ("gemm(xblas)", re.compile(r"gemm|matmul|addmm|\bbmm\b|xblas.*fc_bf16", re.I)),
    # P800 leaves most matrix/conv kernels unsymbolized; keep them separate
    # from "other" so the rollup is still interpretable.
    ("cluster_unnamed", re.compile(r"noname kernel\(cluster\)", re.I)),
    ("sdnn_unnamed", re.compile(r"noname kernel\(sdnn\)", re.I)),
    ("norm", re.compile(r"rms_norm|rmsnorm|layer_norm|layernorm|rms_layer_norm", re.I)),
    ("rope", re.compile(r"rope|rotary", re.I)),
    ("elementwise", re.compile(r"swiglu|silu|gelu|swish|mul|add|div|exp|tanh|relu|tensor_calc_basic", re.I)),
]


def categorize(name):
    for label, rx in CATS:
        if rx.search(name):
            return label
    return "other"


def load(path):
    sections, cur, rows = {}, None, None
    with open(path, newline="") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if "," not in line:  # section title
                cur = line.strip()
                sections[cur] = {"header": None, "rows": []}
                rows = sections[cur]["rows"]
                continue
            if cur is None:
                continue
            parts = next(csv.reader([line]))
            if sections[cur]["header"] is None and parts and parts[0].startswith("Time"):
                sections[cur]["header"] = parts
                continue
            if sections[cur]["header"] and len(parts) == len(sections[cur]["header"]):
                rows.append(parts)
    return sections


def show(sections, title, top=15):
    s = sections.get(title)
    if not s or not s["rows"]:
        print(f"\n=== {title}: (empty / not captured) ===")
        return
    h = s["header"]
    i_t = h.index("Total Time (ns)")
    i_n = h.index("Name")
    i_i = h.index("Instances")
    rows = [(float(r[i_t]), int(float(r[i_i])), r[i_n]) for r in s["rows"]]
    total = sum(r[0] for r in rows)
    print(f"\n=== {title} ===  ({len(rows)} entries, total {total / 1e9:.1f} s)")
    for t, n, name in sorted(rows, reverse=True)[:top]:
        print(f"  {100 * t / total:6.2f}%  {t / 1e9:8.2f} s  x{n:<6d} {name[:110]}")
    if title == "XPU Kernel Statistics":
        agg = collections.defaultdict(lambda: [0.0, 0])
        for t, n, name in rows:
            c = categorize(name)
            agg[c][0] += t
            agg[c][1] += n
        print(f"\n  --- rollup by category ---")
        for c, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            print(f"  {100 * t / total:6.2f}%  {t / 1e9:8.2f} s  x{n:<8d} {c}")
        comm = sum(agg[c][0] for c in ("all_gather", "reduce_scatter", "all_reduce", "broadcast/other-comm"))
        matrix = sum(agg[c][0] for c in ("gemm(xblas)", "cluster_unnamed"))
        if comm or matrix:
            print(f"\n  --- summary ---")
            print(f"  communication: {100 * comm / total:6.2f}%  {comm / 1e9:8.2f} s")
            print(f"  matrix/cluster: {100 * matrix / total:6.2f}%  {matrix / 1e9:8.2f} s")


if __name__ == "__main__":
    secs = load(sys.argv[1])
    print("sections:", list(secs))
    show(secs, "XPUTX Range Statistics", top=10)
    show(secs, "XPU Kernel Statistics", top=int(sys.argv[2]) if len(sys.argv) > 2 else 15)
    show(secs, "CUDA API Statistics", top=8)
