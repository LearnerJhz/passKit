"""PyTorch Event alternating benchmark with L2 flush, A/A noise floor, and 95% CI."""

from __future__ import annotations

import random
import statistics
from typing import Any, Callable

import torch
from triton.runtime.driver import driver


def _run_rounds(fn_a: Callable[[], Any], fn_b: Callable[[], Any], rounds: int, warmup: int, rep: int) -> tuple[list[float], list[float]]:
    di = driver.active.get_device_interface()
    cache = driver.active.get_empty_cache_for_benchmark()
    for _ in range(30):
        fn_a()
        fn_b()
    di.synchronize()

    sa: list[float] = []
    sb: list[float] = []
    for r in range(rounds):
        pair = [("a", fn_a, sa), ("b", fn_b, sb)]
        if r % 2 == 1:
            pair.reverse()
        for _, fn, bucket in pair:
            for _ in range(warmup):
                fn()
            di.synchronize()
            starts = [di.Event(enable_timing=True) for _ in range(rep)]
            ends = [di.Event(enable_timing=True) for _ in range(rep)]
            for s, e in zip(starts, ends):
                cache.zero_()
                s.record()
                fn()
                e.record()
            di.synchronize()
            bucket.append(float(statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))))
    return sa, sb


def bench_pair(
    name_a: str,
    fn_a: Callable[[], Any],
    name_b: str,
    fn_b: Callable[[], Any],
    *,
    sha_a: str = "",
    sha_b: str = "",
    rounds: int = 7,
    warmup: int = 20,
    rep: int = 80,
) -> dict[str, Any]:
    aa_1, aa_2 = _run_rounds(fn_a, fn_a, max(3, rounds // 2), warmup, max(30, rep // 2))
    eps_aa = abs(statistics.median(aa_2) - statistics.median(aa_1)) / max(statistics.median(aa_1), 1e-12)

    ra, rb = _run_rounds(fn_a, fn_b, rounds, warmup, rep)
    med_a, med_b = float(statistics.median(ra)), float(statistics.median(rb))
    delta = (med_b - med_a) / max(med_a, 1e-12)

    rng = random.Random(42)
    ratios = [(b - a) / max(a, 1e-12) for a, b in zip(ra, rb)]
    boots = sorted(float(statistics.median(ratios[rng.randrange(len(ratios))] for _ in ratios)) for _ in range(500))
    ci = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]

    same_bin = bool(sha_a and sha_b and sha_a == sha_b)
    thresh = max(0.03, 2.0 * eps_aa)
    sig = (not same_bin) and abs(delta) > thresh and (ci[0] > 0 or ci[1] < 0)
    return {
        "variant_a": name_a,
        "variant_b": name_b,
        "median_a_ms": round(med_a, 5),
        "median_b_ms": round(med_b, 5),
        "delta_rel": round(delta, 4),
        "ci95_rel": [round(ci[0], 4), round(ci[1], 4)],
        "eps_aa": round(eps_aa, 4),
        "significant": sig,
        "same_binary": same_bin,
    }
