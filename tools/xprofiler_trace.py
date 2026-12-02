#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Analyze an xprofiler trace: hardware occupancy, idle gaps, DMA, top kernels.

NOTE: xprofiler writes displayTimeUnit="ns" but ts/dur are actually in MICROSECONDS.
Seconds = raw / 1e6.

Usage: xprofiler_trace.py <trace.json.gz> [top_n]
"""

import collections
import gzip
import json
import sys

path = sys.argv[1]
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 15
US = 1e6  # raw -> seconds

print(f"loading {path} ...", flush=True)
with gzip.open(path, "rt") as f:
    d = json.load(f)
ev = d.get("traceEvents", [])
print(
    f"events: {len(ev):,}   displayTimeUnit={d.get('displayTimeUnit')} (label is WRONG: raw unit is us)\n", flush=True
)

by_cat = collections.Counter(str(e.get("cat")) for e in ev)
print("=== event counts by category ===")
for c, n in by_cat.most_common(20):
    print(f"  {c:26s} {n:>12,}")

# ---- device (hardware) timelines -------------------------------------------
HW = {"sdnn", "cluster"}
busy = collections.defaultdict(list)
for e in ev:
    if str(e.get("cat")) in HW and e.get("ph") == "X" and e.get("dur") is not None:
        busy[e.get("pid")].append((e["ts"], e["ts"] + e["dur"]))
devs = sorted(busy, key=lambda p: str(p))


def union_len(iv):
    iv.sort()
    tot, cs, ce = 0.0, iv[0][0], iv[0][1]
    gaps = []
    for s, e in iv[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            tot += ce - cs
            gaps.append(s - ce)
            cs, ce = s, e
    tot += ce - cs
    return tot, iv[-1][1] - iv[0][0], (max(gaps) if gaps else 0.0), gaps


print(f"\n=== hardware (sdnn+cluster) occupancy per device ===")
print(
    f"  {'device':>26} {'n':>9} {'busy(s)':>9} {'span(s)':>8} {'busy%':>7} {'idle(s)':>8} {'maxgap(ms)':>11} {'#gaps':>7}"
)
rows = []
for p in devs:
    tot, span, mg, gaps = union_len(busy[p])
    idle = span - tot
    rows.append((p, len(busy[p]), tot, span, mg, gaps))
    print(
        f"  {str(p):>26} {len(busy[p]):>9,} {tot / US:>9.2f} {span / US:>8.2f} {100 * tot / span:>6.2f}% {idle / US:>8.2f} {mg / US * 1000:>11.2f} {len(gaps):>7,}"
    )

if rows:
    spans = [r[3] for r in rows]
    print(f"\n  device span: min {min(spans) / US:.2f}s  max {max(spans) / US:.2f}s")
    print(f"  avg busy% across devices: {100 * sum(r[2] / r[3] for r in rows) / len(rows):.2f}%")

# ---- host-side stream timelines (launch gaps) ------------------------------
print(f"\n=== host-side kernel launch (TaskSystemKernel) per rank ===")
lk = collections.defaultdict(list)
for e in ev:
    if str(e.get("cat")) == "TaskSystemKernel" and e.get("ph") == "X":
        lk[e.get("pid")].append(e["ts"])
print(f"  {'rank pid':>10} {'launches':>10} {'mean gap(us)':>13} {'p99 gap(us)':>12} {'max gap(ms)':>12}")
for p in sorted(lk, key=lambda x: str(x)):
    ts = sorted(lk[p])
    if len(ts) < 2:
        continue
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    gaps_s = sorted(gaps)
    p99 = gaps_s[int(0.99 * len(gaps_s))]
    print(f"  {p:>10} {len(ts):>10,} {sum(gaps) / len(gaps):>13.2f} {p99:>12.2f} {max(gaps) / 1000:>12.2f}")

# ---- memcpy -----------------------------------------------------------------
print(f"\n=== memcpy ===")
mc = collections.Counter()
mcsz = collections.Counter()
sample = {}
for e in ev:
    if str(e.get("cat")) == "TaskSystemMemcpy":
        nm = e.get("name")
        mc[nm] += 1
        a = e.get("args") or {}
        if nm not in sample:
            sample[nm] = a
        for k in ("size (byte)", "bytes", "size", "Bytes", "Size", "length"):
            if k in a:
                mcsz[nm] += a[k]
                break
for k, n in mc.most_common(10):
    print(f"  {str(k)[:40]:42s} {n:>8,}  {mcsz.get(k, 0) / 1e9:>8.3f} GB   args={sample.get(k)}")

# ---- top kernels ------------------------------------------------------------
print(f"\n=== top {TOP} hardware kernels by total device time ===")
kt = collections.Counter()
kn = collections.Counter()
for e in ev:
    if str(e.get("cat")) in HW and e.get("ph") == "X":
        kt[e.get("name")] += e.get("dur", 0)
        kn[e.get("name")] += 1
tot_k = sum(kt.values())
for k, t in kt.most_common(TOP):
    print(f"  {100 * t / tot_k:6.2f}%  {t / US:>10.2f}s  {kn[k]:>9,}x  {str(k)[:70]}")
print(f"\n  total device kernel time (sum over 8 devices): {tot_k / US:.2f} s")
print(f"  flow events: {by_cat.get('TaskSystemFlow', 0):,}")
