"""
Shared Teacher gas constants / pure helpers.

Scenario matrix (source of truth): ``GAS_SCENARIOS.md``.
Executor force-gas and tests must agree with these numbers.
"""

from __future__ import annotations

# Hard SC2-friendly cap per ready extractor (G3 / G4 / G10).
WORKERS_PER_EXTRACTOR = 3


def gas_worker_cap(quota: int, n_ready_extractors: int) -> int:
    """
    Total gas-cycle slots allowed this frame.

    ``min(quota, 3 × ready_extractors)``. Quota alone must never put 4 on one
    geyser when only one extractor is ready.
    """
    n = max(0, int(n_ready_extractors))
    q = max(0, int(quota))
    if n <= 0 or q <= 0:
        return 0
    return min(q, WORKERS_PER_EXTRACTOR * n)
