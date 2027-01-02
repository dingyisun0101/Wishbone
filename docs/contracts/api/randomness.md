# Random sampling

[Public API](README.md) · [Replay and execution](../randomness.md) · [Coverage and acceptance tests](../randomness-checks.md)

[Imports](imports.md) · Add `wishbone::random::*` for ordinary sampling. Import `wishbone::random::generator::Generator` explicitly when choosing a generator.

**Indexed mapping revision 2.** Every Cartesian component and mixture branch receives its own nested draw domain, including joint samples computed before evaluating individual entries. Revision 1 could reuse a group draw across branches. Restoration rejects earlier indexed stream checkpoints. The raw generators, ordinary uncoupled draws and native stream profile are unchanged. The mapping revision is independent of the snapshot schema.

**Available now.** The [CPU implementation](../../../src/random.rs) provides indexed Philox4x32-10, named branches, explicit and sequential draws, positional origins, labelled coordinates and in-memory stream checkpoints. Use `Uniform` on finite real scalar bounds of the requested dtype, `Bernoulli` for zero or one, and `Normal` on real F32 or F64 with a standard deviation or variance. Constructors accept `Random`. Tensor, vector, matrix and family owners also accept `sample_from`. [Replay tests](../../../tests/random.rs) cover repartitioning, reordered labels, failed edits and restart.

**CUDA coverage.** On an admitted device the [indexed kernel](../../../cuda/src/sampling.cu) supports real signed and unsigned 32- and 64-bit integer uniform draws, unit-interval F32 and F64 uniform draws from positive zero to one with either endpoint convention, and Bernoulli on those six dtypes for exact thresholds requiring at most 64 bits. F32 and F64 normal draws are available under the ordinary numerical policy. A bitwise request excludes the GPU normal transform. A required unsupported placement returns an error with the destination and cursor intact.

**Indexed experiments.** [Experiment](../../catalog/random.md#experiment) assigns reproducible streams to independent and paired replicates. Archive the assignment together with the experiment. The SplitMix64 v1 single-precision radial draw uses 23 random bits and a midpoint offset. The [reference test](../../../tests/generators.rs) compares binary32 and binary64 normal draws with the archived implementation. This change can alter binary32 trajectories from 0.0.1.

**Additional CPU profiles.** Indexed [SplitMix64 and the six native generators](../../../tests/generators.rs) have reference tests. [Discrete and continuous laws](../../../src/random/distributions.rs) have a [statistical panel](../../measurements/38f88cd/README.md). [Finite sampling](../../../tests/finite.rs) covers exact masses, categorical identities and choices. [Joint checks](../../../tests/joint.rs) cover vector composition, weighted subsets, conditional Gaussian fields, factors, covariances, mixtures and writable tensor views. The native profile requires a 64-bit target. The extended continuous transforms use F32 or F64. Count distributions take F32 or F64 means and probabilities, with up to 64-bit trial parameters. [Conditional sampling](../../../tests/conditional.rs) covers dense probability kernels, tabulated rows, constant rows, finite integer increments, explicit boundary maps and uniform parameter fields. Device qualification beyond the listed kernels is separate.

## One request, one draw

Use the existing [runtime setup](runtime.md#runtime-access) once. Choose a seed, assign distinct names to independent variables, then pass a distribution to a constructor. Let $i$ index a family and $j$ index vector components. For the following request, $X_{ij}$ are independent normal variates of mean zero and variance one.

```rust
let root = RandomStream::new(Seed::fixed(731))?;
let noise = root.branch("example.normal")?;
let mean = scalar!(Real, F64, 0.0);
let sigma = scalar!(Real, F64, 1.0);

let mut x: Family<Vector<Real, F64>> = Family::new(
    members,
    components,
    Random(&noise, Draw::at(step), Normal(mean, StandardDeviation(sigma))),
)?;
```

An existing owner or writable view can refresh its values without allocating a second mathematical object. Explicit draws work even when steps are requested out of order.

```rust
(&mut x)
    .result_in(SAME_OBJ)
    .sample_from(Random(&noise, Draw::at(next_step), Normal(mean, StandardDeviation(sigma))))?
    .finish();
```

`NEW_OBJ` uses the receiver's axes and interpretation for an independent result. `SAME_OBJ` preserves identity and axes. An edit through a view updates the owner and affected [matrix declarations](objects.md#editing-a-matrix). A request fills only the visible entries. It cannot silently grow a family or change a dtype. A direct constructor remains independent of `result_in`.

For sequential sampling, borrow the stream exclusively. The following example uses an implemented Bernoulli law.

```rust
let mut events = root.branch("example.counts")?;
let probability = scalar!(Real, F64, 0.25);
let counts: Vector<Real, U32> = Vector::new(
    intervals,
    Random(&mut events, Draw::NEXT, Bernoulli(probability)),
)?;
```

| Choice | Effect |
| --- | --- |
| `Seed::fixed(731)` | Resolve the supplied unsigned 64-bit seed, including zero. A seed is metadata. |
| `Seed::ENTROPY` | Explicitly request a fresh seed. Report entropy failure. Retain the resolved seed for replay. |
| `RandomStream::new(seed)` | Start the default indexed generator, Philox4x32-10, at draw zero. |
| `RandomStream::new(Generator::INDEXED_SPLITMIX64.seeded(seed))` | Select the indexed SplitMix64 generator explicitly. |
| `root.branch(name)` | Derive a purpose from the root seed and complete path. No parent draw is consumed. Recreating the same branch starts its own cursor at zero. |
| `Draw::at(step)` | Use an unsigned 64-bit draw identifier without advancing the cursor. The stream can be shared. |
| `Draw::NEXT` | Use the current identifier and advance once on successful nonempty sampling. Empty or failed requests consume nothing. |
| `stream.describe()` | Inspect the generator, versions, resolved seed, path, cursor and exhaustion state. |

In indexed sampling, a draw identifies **one request**, regardless of the number of output entries or rejected candidates. `Draw::at(0)` deliberately reproduces the first `NEXT` on a fresh indexed branch with the same inputs. Use separate branches for different random variables, independent replicas or independent terms at the same step. Reusing an address can couple results. Changing a distribution is not a stream split.

### Explicit generator coordinates

For a numeric five-coordinate stream, select `Generator::INDEXED_SPLITMIX64`. Use `Draw::at(t).coordinates(domain, Items(first_item, components))` with a numeric domain or an exact domain name on the root stream. Here `t` is the iteration, `first_item` is a zero-based item offset and `components` is a positive count per item. For zero-based offset $j$ in canonical order the address uses item $\mathrm{first\_item}+\lfloor j/\mathrm{components}\rfloor$ and component $j\bmod\mathrm{components}$. The sampler supplies the local word number, starting at zero. `Word` as a law returns a wrapped unsigned 64-bit word. For a direct address, use `Draw::at(t).coordinates(domain, Component(item, component, word))` with `Word` and a scalar result. These explicit coordinates apply only to positional outputs. Reject combinations with a branch, label or partition origin.

For simulations that alternate between blocks and individual retries, use
`stream.indexed(step, domain)?` on the same root. The borrowed handle resolves
the namespace once. Both operations use the existing explicit coordinates,
require an active CPU-capable scope, and leave tensor axis bindings and the
sequential cursor unchanged. These operations expose raw native words only.
Use a typed distribution for transformed samples.

Each `word` or `fill` call enters the current worker budget. For irregular retries,
`indexed.with_words(|words| ...)` admits the entire callback once. Inside it,
`words.word(Component(item, component, retry))` reads a single word directly.
The reader is local to that callback and thread. Jobs can share `indexed` and
open their own readers. The [replay example](../../readme/randomness.md)
uses the same addresses for both paths.

| Operation | Native Rust reference | Wishbone |
| --- | --- | --- |
| First draw for item 4, component 1 | `block[1]` from a saved two-component block beginning at item 4 | `indexed.word(Component(4, 1, 0))?` |
| Fill a caller-owned block | `out.copy_from_slice(&block)` | `indexed.fill(Items(4, 2), &mut out)?` |

An empty destination consumes nothing. Zero component counts and overflowing
item ranges are rejected before writing. The final item may be partial.

### Stateful generation

For a native sequential generator, use `NativeStream::new(Generator::PCG64, seed)?` with `Draw::NEXT`. The [native stream contract](../randomness.md#native-sequential-streams) preserves ordered access to six stateful generators. Explicit indexed requests on a native stream fail. No application has to manage worker-local streams.

## Scalar distributions

Use the same `Random` argument for `Scalar::new`, `Storage::new`, `Tensor::new`, `Vector::new`, `Matrix::new` and `Family::new`. A scalar law samples each logical entry independently, conditional on the supplied parameters. Each law declares whether the components within an entry are independent. Wrap every numerical parameter in a Wishbone scalar. A compound parameter such as `Variance(v)` names its mathematical meaning. It performs no conversion.

### Continuous real laws

Use finite real floating-point parameters of the output dtype. A scale or shape is strictly positive unless a row explicitly permits zero. Complex laws use the component dtype.

| Distribution argument | Definition and validation |
| --- | --- |
| `Uniform(Included(a), Excluded(b))` | Uniform over the interval with the declared bounds. Each bound independently takes `Included` or `Excluded`. |
| `Normal(mu, StandardDeviation(s))` or `Normal(mu, Variance(v))` | Mean $μ$ and nonnegative standard deviation or variance. Zero dispersion returns the mean exactly. |
| `Exponential(Rate(r))` or `Exponential(Scale(s))` | Positive rate $r$ or mean $s=1/r$. |
| `LogNormal(mu, StandardDeviation(s))` or `LogNormal(mu, Variance(v))` | Parameters of the natural logarithm, including zero dispersion. |
| `Gamma(k, Rate(r))` or `Gamma(k, Scale(s))` | Shape $k$ with mean $k/r$ or $ks$. |
| `Beta(a, b)` | Positive shapes on the unit interval. |
| `Weibull(k, Scale(s))` | Shape $k$ and scale $s$, with survival probability $\exp(-(x/s)^k)$ for $x≥0$. |
| `Cauchy(location, Scale(s))` | Location and scale. |
| `StudentT(nu)` or `ChiSquared(nu)` | Positive real degrees of freedom. The Student law is central and standardized. |
| `PowerLaw(Included(c), Excluded(l), Exponent(mu))` | Density proportional to $r^{-1-μ}$ on $0<c≤r<l$, $μ≥0$. Zero exponent gives a log-uniform variate. |

### Discrete laws

Probabilities and means use a declared real floating dtype. Count parameters use wrapped nonnegative integers. The result type independently specifies the integer representation of a count. This permits a binary64 Poisson mean and unsigned 32-bit counts without casting the mean. Fail on an unrepresentable sampled result. Clipping, wrapping or drawing again would change the law.

| Distribution argument | Definition and validation |
| --- | --- |
| `Uniform(Included(a), Included(b))` | Equal mass on each admitted integer of the target dtype, including signed and full-width intervals. Each endpoint can instead be excluded. |
| `Bernoulli(p)` | Zero or one, $0≤p≤1$. Permit exact zero and one in any supported real or complex numerical dtype. The imaginary component is zero. |
| `Binomial(n, p)` | Success count in $n$ trials, $0≤p≤1$. |
| `Poisson(Mean(mu))` | Event count in the specified observation interval, $μ≥0$. The parameter is the expected count over the entire interval. |
| `Geometric(p, count)` | Stop at the first success, $0<p≤1$. |
| `NegativeBinomial(r, p, count)` | Stop at the positive integer success count $r$, $0<p≤1$. |
| `Hypergeometric(n, k, m)` | Successes in $m$ draws without replacement from $n$ items containing $k$ successes. Require $k,m≤n$. |
| `Categorical(&probabilities, outcome)` | One category per draw from the [declared support](#categories-and-exact-weights). |

For both waiting-time laws, `Count::FAILURES` counts only failures. `Count::TRIALS` includes the successful trials. With $p=1$, the negative binomial results are zero and $r$, respectively. Validate every parameter even when the requested output is empty.

## Categories and exact weights

For $f:I→S$, each $i∈I$ has one value in the category set $S$. Distinct indices can have the same value. Use an indexed family to represent this assignment.

```rust
let categories: Family<Index, 1> = Family::new(
    members,
    [],
    Random(&stream, Draw::at(0), Categorical(&probabilities, Outcome::IDENTITY)),
)?;
```

- `Outcome::IDENTITY` returns the selected existing `Index`. Require a labelled category axis. A single draw uses `Index::new(Random(...))`. A family retains the category set even when empty. Repeated identities are valid.
- `Outcome::POSITION` returns the one-based position in the supplied category axis as a wrapped integer. Validate that the chosen dtype can represent every possible positive-mass position. Zero is never an outcome.
- `Family<Index, N>` has $N$ membership axes and no component axes. `borrow_member` with read access returns an identity. Replacement requires an identity from the same set. Preserve membership edits, slicing, independent copies and checkpointing. Use a separate backing store for identities and restrict numerical operations to numerical members. Never expose internal ordinals as scalar values.

A [counted assignment](histograms.md#histogram-ownership) owns the family and maintains exact counts through subsequent edits. A weight snapshot keeps the counts it captured.

A categorical law with masses $w_i$ assigns probability $w_i/\sum_j w_j$ to entry $i$. The probability vector must be nonempty with finite nonnegative entries. Its exact sum must round to one in its declared dtype. Use the represented masses divided by their exact total. Use `RelativeWeights(&w)` for unnormalized finite nonnegative real weights. For unweighted or weighted choices of actual values use `Choice(&values, Weighting::EQUAL)` or `Choice(&values, RelativeWeights(&w))`. Align the weight axis by identity. Repeated values retain the combined probability of their entries.

For exact nonnegative integer masses, use `IntegerWeights::new(&counts)?` as the source of `Categorical` or `Choice`. It owns an independent snapshot. Support exact totals through $2^{128}-1$ even with a narrower weight dtype. Never normalize integer masses through floating point. The [weighted selection contract](../randomness.md#integer-mass-and-selection) also covers explicit order statistics, exclusion, transfers and checkpoint recovery.

### Composition and permutations

Drawing independent categories with probability 0.05 does not ensure exactly 50 successes among 1,000 items. To enforce a composition use `ExactComposition(&values, &counts)` as the law in `Random`. Counts sum exactly to the destination cardinality. Order the placements by an unbiased random permutation. Multiple entries can specify the same value. A zero-length request requires zero total.

Use `LargestRemainder(&frequencies, total)` as a deterministic count initializer when frequencies specify the desired proportions. Normalize nonnegative finite frequencies with positive total, take the floors of the quotas, then distribute the remaining units to the largest fractional remainders. Resolve exact ties in input order. Zero frequencies receive zero. Use exact ratios of represented inputs or a precision proof for the same result. No random draw is involved.

`Permutation(&values)` shuffles complete entries or members without replacement. `WithoutReplacement(&values, weighting)` draws an ordered subset, removing the selected item's entire mass each time. Reject a request larger than the positive support. Preserve a family member's internal component order. These joint laws preserve the constraints of the whole request. Adding members can change the resulting assignment.

## Complex and multivariate laws

Choose the joint law explicitly. A vector receiving `Normal` gets independent component samples. A family receiving `MultivariateNormal` gets one joint draw per member.

| Distribution argument | Meaning |
| --- | --- |
| `Cartesian(real_law, imaginary_law)` | Independent real and imaginary samples with distinct component addresses. |
| `CircularNormal(mu, Variance(v))` | Complex mean and real $v=E[\lvert Z-μ\rvert^2]≥0$. Both independent centered components have variance $v/2$. |
| `MultivariateNormal(&mean, Covariance(&matrix))` | One real vector with the specified mean and symmetric positive semidefinite covariance. |
| `MultivariateNormal(&mean, Factor(&l))` | Return $μ+Lz$ for independent standard normals $z$. A rectangular factor permits a lower-dimensional source. |
| `UniformDirection` | Isotropic unit vector in the declared positive dimension. One dimension chooses either sign with equal probability. |

A general complex Gaussian can use a real joint law over paired real and imaginary coordinates followed by explicit complex construction. Never assume circular symmetry. For joint vector laws, validate ordered axes, dimensions and component dtypes before sampling. Pair labels by identity and reject partial matches. Check covariance on the paired axes. Use a versioned factorization with deterministic pivot ties, accept singular positive semidefinite inputs and reject negative directions. Never silently symmetrize or add diagonal noise. If finite precision prevents certification, report the failure and accept an explicit factor as a separate request.

To vary a scalar parameter, use `Along(axis, &parameter_vector)`. For example, `Normal(Along("component", &means), StandardDeviation(Along("component", &sigmas)))` draws independent normals with per-component parameters. A family can instead bind variance to its membership axis. Scalars are constant across the request. Use `Along(["i", "j"], &means)` to bind a parameter field to two named axes. Every participating axis must be explicit. An unmatched label or ambiguous role is an error.

For a real matrix $M$ and nonnegative vector $s$, the law $X_{ij}=M_{ij}+s_j Z_{ij}$ with independent standard normal $Z_{ij}$ needs no special constructor.

```rust
let law = Normal(
    Along(["i", "j"], &means),
    StandardDeviation(Along("j", &deviations)),
);
let x: Tensor<Real, F64, 2> = Tensor::new(
    [i, j],
    Random(&stream, Draw::at(step), law),
)?;
```

A product of centered uniform intervals uses `Uniform(Included(Along("j", &lower)), Excluded(Along("j", &upper)))`. For a coordinate fixed at a single point, use equal included bounds. The caller constructs the endpoints. If some centered widths vanish, use the deterministic value zero for those coordinates and the half-open law on the remaining coordinates.

### Conditional normal update

For fixed coefficients $a,b,s$ with $s≥0$ and independent standard normal $Z$ independent of the current $X$, define an entrywise update

$$
X'_{ij}=a_{ij}X_{ij}+b_{ij}+s_{ij}Z_{ij}.
$$

Conditional on $X$, the means are $a_{ij}X_{ij}+b_{ij}$ and the variances are $s_{ij}^2$. Supply these means and standard deviations to `Normal` through `Along`. A scalar coefficient can be shared. To update just a subset, sample on its writable view with the original identities. Entries outside that view stay unchanged. Read the old values before publishing any new ones. This is a composition of arithmetic and sampling. A fused kernel must preserve the same distribution, addresses, rounding policy and failure behavior.

## Joint laws on finite sets

Use `Random(&mut stream, Draw::NEXT, Joint(&p, &kernel)).sample_pair([members], Outcome::IDENTITY)?` for a pair of identity families. `Outcome::POSITION` gives one-based real-domain `Usize` scalars. Both families share the membership axes and the same draw. Use `Draw::at(step).origin(Canonical([k]))` with a singleton positional batch to retrieve member `k`. A vector in the second argument gives constant rows. `ConditionalRows(&rows, &laws)` holds one law per row. `Increments(&offsets, &weights, Boundary::PERIODIC)` maps integer displacements on a single positional axis without a dense transition matrix. The two draws use distinct child addresses. A failed request advances neither cursor nor output.

For a rectangular product use `Increments(&steps, &weights, [(&rows, row_rule), (&columns, column_rule)])`. The source law spans the flattened product with the last coordinate varying fastest. Each member of `steps` is an integer vector with one component per axis in the given order. The membership axis pairs with the weights by identity. [Product checks](../../../tests/conditional.rs) cover reordered increments, four boundary maps and invalid products. No transition matrix is built.

Raw triples, radial generation and direct iterable execution described below are extensions to this interface.

For nonempty finite sets $S,T$, a probability kernel $K:S×T→[0,1]$ has row sums of one. Apply the same validation and normalization as for a categorical law to every row, even when its source has zero probability. Given a law $p$ and a kernel $K$, `Joint(&p, &kernel)` samples $(I,J)$ with probability $p_i K(i,j)$. Use `Outcome::IDENTITY` for a pair of indices, each retaining its own set, or `Outcome::POSITION` for a pair of wrapped one-based positions. For a batch, return two families with identical membership axes. Commit both in the same draw. Sampling independently with replacement uses a constant row $K(i,·)=q$. A point mass fixes an endpoint. For a weighted mixture, `Mixture(&weights, &laws)` chooses a branch and samples that law. Require the same outcome space, finite nonnegative weights and positive total mass. Validate all branches, including zero-weight branches. Select in proportion to weight, use separate random addresses for each nested choice and support at least 32 levels of nesting.

For an integer product domain, a kernel may also be specified by a distribution of integer increments $D$ and an explicit index map $b$. The resulting kernel satisfies

$$
K(i,j)=\sum_{d:b(i+d)=j}\Pr(D=d).
$$

An identity map can leave the original domain only when the declared codomain allows it. Repeated images accumulate their probabilities. Diagonal outcomes are valid unless explicitly excluded. The raw draw $(i,d,i+d)$ and the mapped indices $(i,b(i+d))$ are separately observable. Use exact checked coordinate arithmetic.

Construct increments from a finite law, or set $D=Q(RU)$ for independent nonnegative radius $R$ and isotropic unit direction $U$. Specify the radius law, the componentwise integer map $Q$ and any conditioning explicitly. For example, truncation toward zero and nearest integer with ties away from zero are distinct maps. To condition on $D≠0$, require positive admissible probability and redraw the full increment while retaining $I$ and the chosen mixture component. Conditioning before applying $b$ still permits $b(I+D)=I$.

For an integer axis, choose a [position map](../indexing.md#extending-an-axis) explicitly on each axis. Periodic extension, clamping and reflection with or without repeated endpoints have the same definitions throughout Wishbone. All four return 1 on a singleton. Never infer boundary conditions from the container.

Provide a single indexed evaluation, an ordered parallel iterator and a reusable batch fill for the same joint law. All three must agree for each global draw and member address. Kernel composition accepts a finite matrix, a tabulated conditional law or a composition of supported laws and index maps. Never require a dense matrix to represent a factored kernel.

## Preparing repeated draws

A distribution and a stream have separate lifetimes. Keep either across steps. A new distribution on the same stream does not reseed it. Rebuilding a request with an explicit draw identifier repeats the request. Reuse validated parameters, weight trees, factorizations and device buffers while their dependencies remain valid. Preparation, statistics collection, validation and serialization never draw samples.

The [replay contract](../randomness.md) specifies execution policies, numerical limits, stable addresses and failure behavior. The [qualification plan](../randomness-checks.md) also covers joint laws, indexed parameters and repeated stochastic updates.
