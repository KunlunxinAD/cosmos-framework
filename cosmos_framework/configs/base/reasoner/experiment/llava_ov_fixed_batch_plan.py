# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""LLaVA-OV fixed-BS cross-step planning. No generic dataflow changes.

The offline search minimizes an uncalibrated peak-rank cost proxy over an
epoch, using several deterministic global sort keys and local rank assignments.
There is no device-memory constraint in this experimental mode. Fixed BS for
all full steps, equal-size tail on every rank, no dropped or repeated rows.
"""
from __future__ import annotations

import random

from cosmos_framework.configs.base.reasoner.experiment.llava_ov_batch_plan import group_metrics, summarize


def _row_map(steps):
    out = {}
    for step in steps:
        for group in step:
            for row in group:
                if row["row"] in out:
                    raise ValueError("Duplicate source row")
                out[row["row"]] = row
    return out


def _valid_group(group, settings):
    maxlen = max(r["length"] for r in group)
    limit = settings["max_tokens"]
    if settings["apply_long_sample_halving"] and maxlen >= 1000:
        limit //= 2
    return (group_metrics(group)["padded"] <= limit and
            (len(group) == 1 or maxlen < settings["long_threshold"]))


def validate_fixed_plan(stock, planned, dp, settings):
    """Require exact epoch membership and fixed, equal rank cardinality."""
    bs = int(settings["max_batch_size"])
    if bs < 1 or dp < 1:
        raise ValueError("Invalid DP/BS")
    old, new = _row_map(stock), _row_map(planned)
    if old != new or not old:
        raise ValueError("Fixed plan changed source epoch membership/metadata")
    if len(old) % dp:
        raise ValueError("Epoch rows not divisible by DP; cannot keep equal rank BS")
    full, tail = divmod(len(old), dp * bs)
    counts = [bs] * full + ([tail // dp] if tail else [])
    if len(counts) != len(planned):
        raise ValueError("Fixed plan step count mismatch")
    for step, n in zip(planned, counts):
        if len(step) != dp or any(len(g) != n for g in step):
            raise ValueError("Fixed plan rank batch size mismatch")
        if not all(_valid_group(g, settings) for g in step):
            raise ValueError("Fixed plan exceeds configured token/long sample budget")
    return len(old)


def _score(step):
    m = [group_metrics(g) for g in step]
    return max(x["cost"] for x in m), sum(x["padded"] for x in m), max(x["vision"] for x in m)


def _assign(block, dp, n, settings):
    """Search several rank layouts for a fixed global step."""
    order = sorted(block, key=lambda r: (r["length"], r["vision"], r["row"]))
    by_cost = sorted(block, key=lambda r: (group_metrics([r])["cost"], r["row"]))
    candidates = []
    for seq in (order, by_cost):
        candidates.append([seq[i*n:(i+1)*n] for i in range(dp)])
        candidates.append([seq[i::dp] for i in range(dp)])
        # Zigzag distribution balances rank-level sums.
        groups = [[] for _ in range(dp)]
        for j, row in enumerate(reversed(seq)):
            q, r = divmod(j, dp)
            groups[r if q % 2 == 0 else dp-1-r].append(row)
        candidates.append(groups)
    groups = [[] for _ in range(dp)]
    for row in reversed(by_cost):
        r = min((i for i in range(dp) if len(groups[i]) < n),
                key=lambda i: (group_metrics(groups[i]+[row])["cost"], i))
        groups[r].append(row)
    candidates.append(groups)
    valid = [g for g in candidates if all(_valid_group(x, settings) for x in g)]
    if not valid:
        return None
    return min(valid, key=_score)


def search_fixed_plan(stock, dp, settings, seed=42):
    """Deterministic search; choose lowest proxy sum of critical rank costs.

    Only epoch-level membership is preserved; optimizer-step membership changes.
    Full steps have the configured BS; the last step has equal partial BS.
    Completed full steps are shuffled to avoid a monotonic length curriculum.
    """
    rows = list(_row_map(stock).values())
    bs = int(settings["max_batch_size"])
    if not rows or bs < 1 or len(rows) % dp:
        raise ValueError("Fixed planning requires nonempty rows divisible by DP")
    full, tail = divmod(len(rows), dp*bs)
    keys = {
        "length": lambda r: r["length"],
        "vision": lambda r: r["vision"],
        "single_cost": lambda r: group_metrics([r])["cost"],
    }
    for weight in (0.0625, 0.125, 0.25, 0.5, 1., 2.):
        keys[f"length_plus_vision_{weight}"] = lambda r, w=weight: r["length"] + w*r["vision"]
    # Consider the tail at either end of each ordering; long-tail can lower
    # peak cost without changing the fixed BS of complete steps.
    results = []
    for name, key in keys.items():
        ordered = sorted(rows, key=lambda r: (key(r), r["length"], r["row"]))
        for tail_first in (False, True):
            seq = list(reversed(ordered)) if tail_first else ordered
            tail_rows, main = (seq[:tail], seq[tail:]) if tail else ([], seq)
            steps = []
            for start in range(0, len(main), dp*bs):
                step = _assign(main[start:start+dp*bs], dp, bs, settings)
                if step is None:
                    break
                steps.append(step)
            if len(steps) != full:
                continue
            random.Random(seed).shuffle(steps)
            if tail:
                step = _assign(tail_rows, dp, tail//dp, settings)
                if step is None:
                    continue
                steps.append(step)
            validate_fixed_plan(stock, steps, dp, settings)
            metrics = summarize(steps)
            results.append((name, tail_first, steps, metrics))
    if not results:
        raise ValueError("No feasible fixed plan; lower BS or increase token budget")
    results.sort(key=lambda x: (x[3]["sum_peak_cost"], x[3]["padded_tokens"], x[3]["sum_peak_vision"]))
    name, tail_first, steps, metrics = results[0]
    candidates = [dict(key=k, reverse_tail=t, **m) for k,t,_,m in results]
    return steps, dict(key=name, reverse_tail=tail_first, seed=seed, candidates=candidates)
