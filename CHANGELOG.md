# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
semantic versioning.

## [Unreleased]

## [0.1.0] - 2026-06-25

### Added
- `PanelData` long-format container with entity/time coding and balance checks.
- Estimators: `PooledOLS`, `BetweenEstimator`, `FixedEffects` (one-, two-way),
  `FirstDifference`, `RandomEffects` (Swamy-Arora).
- Covariance: classical, robust (HC0/HC1/HC2/HC3), one- and two-way clustered.
- Specification tests: `hausman`, `poolability_f_test`.
- `simulate_panel` data generator and a `y ~ x1 + x2` formula parser.
- `PanelResults` with `summary()`, confidence intervals, and a Wald test.

[Unreleased]: https://github.com/davidy749/panelkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/davidy749/panelkit/releases/tag/v0.1.0
