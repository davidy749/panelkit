"""Micro-benchmark for the within transform and the FE estimator.

Not part of the test suite; run manually:

    python benchmarks/bench_within.py
"""

from __future__ import annotations

import time

import panelkit as pk
from panelkit.transforms import demean


def _time(fn, repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    for n_entities, n_periods in [(1000, 10), (5000, 10), (10000, 20)]:
        df = pk.simulate_panel(n_entities=n_entities, n_periods=n_periods, seed=0)
        panel = pk.PanelData(df, entity="entity", time="time")
        x = panel.X(["x1", "x2"])
        ent = panel.entity_ids

        t_demean = _time(lambda x=x, ent=ent: demean(x, ent))
        model = pk.FixedEffects(df, "y", ["x1", "x2"], entity="entity", time="time")
        t_fit = _time(lambda m=model: m.fit(cov_type="clustered", cluster_entity=True))

        n = n_entities * n_periods
        print(
            f"N={n:>7}  demean={t_demean * 1e3:7.2f} ms  "
            f"fit+cluster={t_fit * 1e3:7.2f} ms"
        )


if __name__ == "__main__":
    main()
