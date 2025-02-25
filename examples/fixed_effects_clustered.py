"""Within estimator with entity-clustered standard errors.

Run with::

    python examples/fixed_effects_clustered.py
"""

import panelkit as pk


def main() -> None:
    df = pk.simulate_panel(
        n_entities=200,
        n_periods=12,
        beta=(1.0, -0.5),
        correlate_effect=0.7,
        seed=2024,
    )

    model = pk.FixedEffects(df, "y", ["x1", "x2"], entity="entity", time="time")

    classical = model.fit(cov_type="unadjusted")
    clustered = model.fit(cov_type="clustered", cluster_entity=True)

    print(clustered.summary())
    print("\nStandard errors side by side:")
    for name in classical.params.index:
        print(
            f"  {name:>4}: classical={classical.std_errors[name]:.4f}  "
            f"clustered={clustered.std_errors[name]:.4f}"
        )


if __name__ == "__main__":
    main()
