"""Small, dependency-free evaluation helpers shared by the projects."""
from __future__ import annotations

import re
from math import comb

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def close(a: float, b: float, rel: float = 0.01, abs_: float = 0.0) -> bool:
    return abs(a - b) <= max(abs_, rel * max(1e-12, abs(b)))


def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k runs succeeds) — unbiased estimator from n runs with c successes."""
    if k > n:
        raise ValueError("k > n")
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """P(all k runs succeed) — the reliability metric (tau-bench 'pass^k'): C(c,k)/C(n,k)."""
    if k > n:
        raise ValueError("k > n")
    return comb(c, k) / comb(n, k)


def wilson(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a pass rate — small samples need error bars."""
    if n == 0:
        return (0.0, 1.0)
    p = c / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, mid - half), min(1.0, mid + half))
