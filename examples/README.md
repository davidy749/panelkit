# Examples

Each script is self-contained and uses the bundled `simulate_panel` generator,
so no external data download is needed.

| Script | What it shows |
| --- | --- |
| `fixed_effects_clustered.py` | Within estimator + entity-clustered SEs vs classical SEs |
| `random_vs_fixed.py` | FE vs RE slopes, variance components, and a Hausman test |
| `two_way_effects.py` | Two-way fixed effects with two-way clustered SEs, formula API |

Run any of them from the repository root:

```bash
python examples/fixed_effects_clustered.py
```
