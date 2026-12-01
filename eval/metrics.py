"""Success-rate statistics.

With 50 rollouts a bare percentage is misleading: 30/50 and 33/50 are not
distinguishable, and the paper's comparisons live in exactly that range. Every
reported rate therefore carries an interval.
"""

import math
from typing import Tuple


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%).

    Preferred over the normal approximation because success rates here sit near
    0 or 1, where the normal interval misbehaves - it can even extend past
    [0, 1], which is nonsense for a success rate.
    """
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return (max(0.0, centre - half), min(1.0, centre + half))


def format_rate(successes: int, trials: int) -> str:
    """e.g. "26/50 = 52.0% [38.4, 65.2]" """
    if trials == 0:
        return "0/0 = n/a"
    lo, hi = wilson_interval(successes, trials)
    pct = 100.0 * successes / trials
    return f"{successes}/{trials} = {pct:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
