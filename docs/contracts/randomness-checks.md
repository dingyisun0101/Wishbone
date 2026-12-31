# Random sampling qualification

[Public API](api/randomness.md) · [Replay and execution](randomness.md) · [Implementation plan](implementation-plan.md#replacing-physics-in-parallel)

**Status.** The [scalar panel](../measurements/38f88cd/README.md) and [device checks](../measurements/9f71fa8/README.md) cover selected Wishbone paths. The PiP reference results below establish independent comparisons only for the specified calculations.

The target is to reproduce at least the mathematical capabilities and replay guarantees of PiP. The names and model formulas here identify reference cases. The [general operation rule](architecture.md#general-mathematical-operations) keeps them out of the public interface. Exact sequences are required where a generator mapping is explicitly selected and versioned. For different engines compare the declared probability laws and reproducibility properties. Changing a seed alone cannot translate one engine's sequence into another's.

## Generator and stream references

Use [PiP v4.2.0-alpha](https://github.com/dingyisun0101/Physics-in-Parallel/tree/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e) as the release baseline. The source paths and test results below use its [later working revision](https://github.com/dingyisun0101/Physics-in-Parallel/tree/fae0eb8f5161e800924a5bd03590b85c18ebd2d4). Supplementary tests under `tests/staged-math-consumer` exercise historical callers. They set additional acceptance cases without requiring an adapter or a legacy file reader.

| Reference | Required comparison |
| --- | --- |
| [Generator mapping](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/rng.rs) and [domains](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/rng/domains.rs) | For indexed SplitMix64 v1 check the exact word at fixed seed and zero-based `(step, domain, item, component, draw)` coordinates. Include zero, maxima, nonzero first item, component grouping, rejection and batched draws. Check F32 and F64 units from the upper 24 and 53 bits respectively, both standard normal paths and unbiased bounded integers. |
| [Stateful fills](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/math/tensor/rank_n/dense_rand.rs) | Compare the 32 logical lanes to independent serial streams. Cover PCG64 and PCG64-MCG at `rand_pcg-0.10.3`, SmallRng at `rand-0.10.4` and ChaCha8/12/20 at `rand_chacha-0.10` with the concrete build recorded. Check initialization, reuse, law changes, unused lanes and continuation. |
| [Distribution references](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/correctness/random.rs) and [caller fixtures](https://github.com/dingyisun0101/Physics-in-Parallel/tree/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/staged-math-consumer/tests) | Compare half-open real uniform, inclusive integers across signed and unsigned widths, normal and Bernoulli. Exercise complex zero and one, empty requests, degenerate parameters, invalid bounds, parameter changes, shared preparation and fresh initialization. |

For the numeric v1 reference, verify case-sensitive FNV-1a over UTF-8 bytes. The empty name hashes to `0xcbf29ce484222325` and `hello` to `0xa430d84680aabd0b`. Supply any PiP model-specific domain constants as fixture data. Test conflicting names and reserved codes. Keep the one-based Wishbone positions separate from the raw zero-based coordinates. With seed 731, iteration 5, domain `hello`, item 7, component 2 and local word 0, the v1 calculation gives `f29cf1a3268a5853`.

For default Philox4x32-10 compare the raw engine against the [Random123 vectors](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors). Zero counter and zero key produce `6627e8d5 e169c58d bc57ac4c 9b00dbd8`. Test the seed-to-address mapping separately. Pin independently calculated vectors for typed labels, nested paths, successive draw identifiers, lanes and block boundaries. A fixed seed of zero still goes through that mapping.

These expected inputs to Philox use hexadecimal words in generator order, with an empty internal path. They check the [address encoding](randomness.md#generator-and-version-selection) independently of the generator.

| Input | Key words | Counter words | Lane |
| --- | --- | --- | --- |
| Seed 0, root, draw 0, scalar, word 0 | `bbfaf300 084b44e5` | `d641f429 5aa07a13 68b3f884 00000000` | 0 |
| Seed 731, single segment `example.normal`, draw 5, one axis with role `i` and label `A`, word 7 | `a48a40e3 22896974` | `f234a998 ffcbd70a 749780a2 00000001` | 3 |

## Finite sampling

- [Weighted selection](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/sampling/weighted.rs) and [exact wide sampling](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/crates/staged-math/docs/EXACT-SAMPLING.md). Compare every order on small inputs against an expanded list. For weights $(2,0,3)$ the five orders give $A,A,C,C,C$. Excluding $A$ leaves only $C$. Compare updates to independent cumulative sums. Include zero total, zero remaining mass, full-width bounds up to $2^{128}-1$, self-transfers and conserved transfers at capacity. Check that failure leaves both weights and stream untouched. Reorder labelled inputs and compare identities separately from positions.
- [Counts](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/sampling/counts.rs), [permutations](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/sampling/shuffle.rs) and [initial assignments](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/space/discrete/square_lattice/representation.rs). Exercise equal and relative weights, repeated values, explicit multisets, exact counts and largest remainders. Equal weights $(1,1,1)$ and total five yield counts $(2,2,1)$ in the given order. Enumerate small permutations and verify multiplicities. Check zero frequencies, mismatched totals, empty sets, independent choices and sequential sampling without replacement. Restore realized assignments independently of the current recipe.
- [Weighted caller cases](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/staged-math-consumer/tests/weighted_distribution.rs). Exercise every weight dtype, independent captured sources, shared use, capacity bounds, exact conversion, replacement, transfer, explicit copies and rebuild after restore. Verify that malformed identity metadata fails before publishing any object.

## Indexed laws and updates

| Reference use | Mathematical reconstruction and check |
| --- | --- |
| [Uniform and Gaussian vectors](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/space/continuous/sampling.rs) | Test constant intervals, centered coordinates $w_j(U_{ij}-1/2)$ with $U_{ij}$ uniform on $[0,1)$, and $M_{ij}+s_j Z_{ij}$ with independent standard normals. Include zero width, zero variance, reordered labels and both F32 and F64. |
| Jittered lattice in the same source | For $n$ members in $d>0$ dimensions set $q=\max(1,\lceil n^{1/d}\rceil)$ and $M_{ij}=h_j(\lfloor(i-1)/q^{j-1}\rfloor\bmod q)$. Bind this mean field and $s_j$ with `Along`. Check that the first coordinate varies fastest, including an incomplete final row. |
| [Velocity initialization](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/models/particles/create_state.rs) | The caller supplies zero means and per-member variances $v_i=τm_i^{-1}$. Check zero variance and heterogeneity. The normal sampler sees only means and variances. |
| [Langevin step](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/models/particles/thermostat.rs) | In the [conditional normal update](api/randomness.md#conditional-normal-update), take $a=\exp(-γΔt)$, $b=0$ and $s_i^2=τm_i^{-1}(1-a^2)$. Apply it on the caller's active subset. Check each result against the scalar formula using the same variates. Verify excluded entries, stable identities and the counter on a failed step. |

## Joint and conditional draws

Use [pair mapping v2](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/docs/PAIRING.md), its [radius laws](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/space/discrete/square_lattice/kernel.rs) and the [indexed sampler](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/space/discrete/square_lattice/pairing/sampler.rs) to test the [general joint law](api/randomness.md#joint-laws-on-finite-sets).

1. Exercise two independent uniform indices with replacement, a fixed or uniform first index and increments uniform over the signed coordinate unit vectors. Include nested mixtures through depth 32, zero-weight children and separate random addresses for each choice. Check the reference's preorder branch numbering when replaying that fixture.
2. Use independent isotropic directions and radii uniform on $[c,l)$ or with density proportional to $r^{-1-μ}$ there. The fixture uses index distances. The caller may choose the periodic restriction $1≤c<l≤\min_j n_j/2$ for axis lengths $n_j$. Include its extreme bounds when admissible. Include $μ=0$ and narrowly separated bounds.
3. In one dimension truncate toward zero. For $[a,b)=[k,k+1)\cap[c,l)$ nonempty, the power-law probability of magnitude $k$ is $(a^{-μ}-b^{-μ})/(c^{-μ}-l^{-μ})$ for $μ>0$ and $\log(b/a)/\log(l/c)$ for $μ=0$. Split nonzero mass equally between signs. In higher dimensions round to nearest with ties away from zero. Check sign and permutation symmetry and a rounding distance at most $\sqrt{d}/2$. In this fixture condition on a nonzero increment for $c≥1$ and allow zero otherwise.
4. Compare the raw triple $(i,D,i+D)$ with the mapped pair $(i,b(i+D))$ for periodic, reflecting without endpoint repetition and clamped axes. Keep mapped self-pairs. Check singleton axes and large coordinates. Verify exact equality of individual draws, parallel iteration and reused batches at the same global addresses.

## Prospective indexed sampling experiment

Use seed 731, branch `qualification`, 131,072 independent positional addresses per law, and the following zero-based draw numbers. Float laws use F64 and counts use U32. Count the event in the final column using strict inequalities. The threshold for each continuous comparison falls between the preceding float and its successor. Compute the CDF at their midpoint with 80 decimal digits. Bound any finite-grid bias separately from the statistical decision.

| Draw | Parameters | Event |
| --- | --- | --- |
| 0 | Uniform on [0,1) | x < 0.5 |
| 1 | Standard normal | x < 0 and separately x > 2 |
| 2 | Exponential, rate 2 | x < 0.5 |
| 3 | Lognormal with log mean 0 and log deviation 1 | x < 1 |
| 4 | Gamma shape 2 and scale 1 | x < 2 |
| 5 | Beta shapes 2 and 3 | x < 0.5 |
| 6 | Weibull shape 2 and scale 1 | x < 1 |
| 7 | Standard Cauchy | x < 1 |
| 8 | Student t with 5 degrees of freedom | x < 0 |
| 9 | Chi-squared with 2 degrees of freedom | x < 2 |
| 10 | Power law on [1,4) with exponent 1 | x < 2 |
| 11 | Bernoulli with probability 1/4 | x = 1 |
| 12 | Binomial with 8 trials and probability 1/4 | x < 2 |
| 13 | Poisson mean 3 | x = 0 |
| 14 | Geometric failures with probability 1/4 | x < 2 |
| 15 | Negative binomial failures before 2 successes with probability 1/4 | x = 0 |
| 16 | Hypergeometric with population 10, 4 successes, 3 draws | x = 0 |
| 17 | Categorical masses (1/4, 1/4, 1/2) | position = 3 |
| 18 | Uniform integers from 0 to 6 inclusive | x = 5 |
| 19 | Standard normal on an independent draw | signs agree with draw 1 |

Use doubled smaller exact binomial tails capped at one, Holm adjustment across all 21 events and familywise level 0.01. Report simultaneous Clopper–Pearson intervals at the Bonferroni level and the minimum exact rejection probability at deviations of ±0.01 in each event probability. Compute power at the strictest Holm threshold 0.01/21. Require at least 0.90 for both directions. Reuse of the normal vector makes these tests dependent, which Holm permits. Retain all draws and any failed test. Separate deterministic checks cover generator words, joint transformations and recovery.

## Prospective joint sampling experiment

Use 131,072 independent indexed groups per draw with seed 731 and branch `joint-qualification`. Require identical output bytes on CPU with one, six and twelve workers. Use F64 and one-based positions. Fix the ten tests below before drawing. The Gaussian sign formula is $1/2+\arcsin(\rho)/\pi$. The circular squared magnitude divided by two is exponential with unit mean. On a three-dimensional unit sphere the last component is uniform on $[-1,1]$.

| Draw | Parameters | Events and probabilities |
| --- | --- | --- |
| 0 | Centered bivariate Gaussian with unit variances and covariance $1/2$ | Matching signs $2/3$, first component above one $1-\Phi(1)$ |
| 1 | Centered Gaussian with factor rows $(1,0)$ and $(-1,1)$ | Matching signs $1/4$ |
| 2 | Circular Gaussian at zero with variance two | Squared radius above two $e^{-1}$, both components positive $1/4$ |
| 3 | Uniform direction in three dimensions | Third component above $1/2$ with probability $1/4$. Also check each squared length within $2\times10^{-15}$ of one. |
| 4 | Atoms at $-1$ and $1$ with masses $1/4$ and $3/4$ | Negative value $1/4$ |
| 5 | First masses $(1/4,3/4)$ and conditional first-column masses $(3/4,1/2)$ | Pair $(1,1)$ with probability $3/16$ and pair $(2,2)$ with probability $3/8$ |
| 6 | Period two with increments one and zero having masses $1/4$ and $3/4$ | Unequal positions $1/4$ |

Use the same two-sided binomial analysis as the scalar panel in a separate family of ten. Control the familywise error rate at 0.01 by Holm correction and report simultaneous exact intervals. Require minimum power 0.90 for shifts of 0.01 in either direction at the strictest threshold. Report empirical covariance as a diagnostic. All seeds and failures stay in the record.

The [joint panel report](../measurements/63c87f8/README.md#random-sampling) records the initial axis-binding failure, the corrected execution and the comparison results.

## Evidence required from Wishbone

Use these checks for [I7](implementation-plan.md#i7-sampling-and-counted-assignments) and the [downstream comparison](benchmark-plan.md#b6-verify-downstream-replacement).

1. **Correctness.** Check every supported law against an independent calculation. Include all endpoint combinations, singletons, subnormal scales, signed and unsigned extremes, degenerate covariance, invalid parameters, impossible conditions and overflow. Enumerate small discrete cases exactly. For continuous laws compare probabilities of quantized intervals and tails to an independent high-precision calculation. Include joint covariance, conditional frequencies and independence across unrelated addresses. Check only moments that exist.
2. **Statistical evidence.** Before sampling, record the seeds, sample sizes, statistics, target effects and power for each family of comparisons. Use a familywise error rate of 1% with Holm correction and require at least 90% power for the declared effects. Report uncertainty and every rejection. Investigate failures without discarding seeds. Passing a statistical test alone cannot establish correctness or replay.
3. **Replay.** Compare logical outputs, counters and subsequent samples for caller-only, one-worker and multiworker execution, reordered and partitioned work, dense and compressed owners and views. On eligible devices compare CPU, GPU and mixed results under the [requested policy](randomness.md#execution-and-recovery). Check seed resolution once, branch independence, labelled insertion, address rejection, cursor exhaustion, checkpoint recovery and forced unsupported placement. Inject failures before commit, after partial generation and during restoration. Require identical prior state and successful retry where possible.
4. **Cost.** Compare equivalent workloads against PiP and a direct implementation. Separate setup, compilation, validation and transfers from sustained draws and updates. Report throughput, latency, peak memory, allocations, worker counts and device use. Check reusable destinations, no per-update weight-sized copy, no second placement-sized scratch for eligible fills and no batch-sized allocation for an individual pair. Record any slower or unqualified path explicitly.
5. **Replacement.** Run downstream examples with the caller supplying model context and no PiP dependency. Compare the complete result, identities and resumed evolution with the references. Keep each missing backend, distribution or workload open until its own checks pass.

## Reference run

On the pinned working revision with Rust 1.100.1, 39 selected native tests passed across the library (16), correctness (7), execution (1), pairing (9), representation (2) and space (4). Another 23 passed in random builders (3), streams (5), sampling orders (3) and weighted distributions (12). These are focused reference runs. They contain no Wishbone measurements.

Run from the PiP workspace using its lockfile.

```bash
cargo test --locked -j2 -p physics_in_parallel --lib \
  --test correctness --test pairing_feedback --test execution --test space \
  --test representation -- --test-threads=1 random:: rng:: sampling:: \
  weighted_selection_matches langevin_thermostat rank_one_preserves \
  radial_moves_are rounding_error_obeys buffered_random_access \
  mixture_selection reflective_flat_pairs invalid_configurations_fail \
  bounds_and_log count_placement indexed_sampling_and_pairs \
  lattice_serde_preserves sampling_preserves indexed_caller_sampling \
  single_precision_thermostat stateful_random_fill

cargo test --locked -j2 -p staged-math-consumer \
  --features random-streams,performance,serde --test random_builders \
  --test random_streams --test sampling_orders --test weighted_distribution \
  -- --test-threads=1
```
