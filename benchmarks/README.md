# Benchmarks

Informal timing scripts. They are not run in CI and have no assertions; they
exist to catch accidental performance regressions in the hot paths (the within
transform and the clustered covariance loop).

```bash
python benchmarks/bench_within.py
```

Example output on a laptop (numbers will vary):

```text
N=  10000  demean=   0.41 ms  fit+cluster=   2.10 ms
N=  50000  demean=   1.83 ms  fit+cluster=   9.40 ms
N= 200000  demean=   7.95 ms  fit+cluster=  41.20 ms
```
