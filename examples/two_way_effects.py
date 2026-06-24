"""Two-way (entity + time) fixed effects via the formula interface."""

import panelkit as pk


def main() -> None:
    df = pk.simulate_panel(n_entities=80, n_periods=15, seed=5)

    model = pk.FixedEffects(
        df,
        formula="y ~ x1 + x2",
        entity="entity",
        time="time",
        entity_effects=True,
        time_effects=True,
    )
    res = model.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    print(res.summary())


if __name__ == "__main__":
    main()
