"""Finite-set association on the retained peaks, including the all-clutter partition."""

import math
from functools import cache

import numpy as np


def partition(groups, peaks):
    """Exact group marginals and MAP grouping. Each peak is clutter or belongs to one group."""
    peaks = tuple(peaks)
    bit = {p: 1 << i for i, p in enumerate(peaks)}
    masks = {g: sum(bit[p] for p in g) for g in groups}
    by_bit = {b: [g for g in groups if masks[g] & b] for b in bit.values()}

    @cache
    def solve(mask):
        if not mask:
            return 0., 0., ()
        b = mask & -mask
        total, best, choice = solve(mask ^ b)
        weights = [total]
        for g in by_bit[b]:
            m = masks[g]
            if m & mask != m:
                continue
            z, v, path = solve(mask ^ m)
            weights.append(groups[g] + z)
            if groups[g] + v > best:
                best, choice = groups[g] + v, (g, *path)
        m_w = max(weights)
        z_sum = -math.inf if m_w == -math.inf else m_w + math.log(sum(math.exp(x - m_w) for x in weights))
        return z_sum, best, choice

    full = (1 << len(peaks)) - 1
    z, _, choice = solve(full)
    marginal = {g: float(np.exp(min(0., w + solve(full ^ masks[g])[0] - z)))
                for g, w in groups.items()}
    return marginal, choice
