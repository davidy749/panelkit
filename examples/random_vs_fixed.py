"""Compare fixed and random effects, then run a Hausman test.

When the regressors are uncorrelated with the entity effect both estimators are
consistent and Hausman should not reject. Flip ``correlate_effect`` to see the
test pick fixed effects instead.
"""

import panelkit as pk


def main() -> None:
    df = pk.simulate_panel(
        n_entities=150,
        n_periods=8,
        beta=(2.0, -1.0),
        correlate_effect=0.0,
        seed=11,
    )

    fe = pk.FixedEffects(df, "y", ["x1", "x2"], entity="entity", time="time").fit()
    re = pk.RandomEffects(df, "y", ["x1", "x2"], entity="entity", time="time").fit()

    print("Fixed effects slopes:  ", fe.params.round(3).to_dict())
    print("Random effects slopes: ", re.params[["x1", "x2"]].round(3).to_dict())

    vc = pk.RandomEffects(
        df, "y", ["x1", "x2"], entity="entity", time="time"
    ).variance_components()
    print(f"rho (effect share of variance): {vc.rho:.3f}")

    print(pk.hausman(fe, re))


if __name__ == "__main__":
    main()
