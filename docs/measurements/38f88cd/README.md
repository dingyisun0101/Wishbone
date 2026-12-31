# Indexed sampling qualification at 38f88cd

The [prospective panel](../../contracts/randomness-checks.md#prospective-indexed-sampling-experiment) was committed at `2a7d24c`. All twenty 131,072-entry draws matched byte for byte at one, six and twelve CPU workers. The [21 comparisons](tests.csv) include observed counts, target probabilities, simultaneous intervals, exact two-sided p-values, Holm adjustment, minimum power for a one percentage point displacement and SHA-256 of each vector. There were zero rejections. Minimum adjusted p was 0.398304 and minimum power was 0.999910. The sign comparison shares a vector with the Gaussian marginal tests.

These are event probabilities under ideal laws rounded to the target dtype. The midpoint CDF accounts for final rounding. Finite word grids, nonlinear transform error and approximation of extreme tails can introduce additional bias. This panel would detect large changes in the selected probabilities. It cannot establish tail accuracy or prove independence at other addresses.

The [single](workers-1.csv), [six](workers-6.csv) and [twelve](workers-12.csv) worker files record one call per case including vector creation. Draw zero includes coordinate preparation. Subsequent draws can reuse it. Digesting, serialization and persistence were outside the timer. These are replay runs with diagnostic times. For sustained comparisons use the [benchmark plan](../../contracts/benchmark-plan.md). The process scope admitted 12 logical CPUs out of 32, 11 GiB RAM and no swap. Wishbone admitted 8 GiB RAM. This panel used no accelerator.

Run at the recorded revision in the bounded scope with Python, NumPy, SciPy and mpmath available.

```bash
for n in 1 6 12; do
    cargo bench --locked --offline --bench qualification -- "$n" "target/qualification/$n"
done
python3 benches/qualification.py target/qualification/{1,6,12} > target/qualification/tests.csv
```
