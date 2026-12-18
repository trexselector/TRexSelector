# The T-Rex selector {#trex_selector}

[TOC]

## How the selector works

The T-Rex selector turns a forward selection method, which grows a model one variable at a time, into a
procedure that aims to control the FDR at a target set by the user \cite machkour2025trex. It lets dummy
variables, drawn independently of the data, compete with the original variables. The
\ref dimensionality "dimensionality page" defines the FDR and the TPR. The selector proceeds in five steps.

1. Generate \f$K\f$ dummy matrices \f$\boldsymbol D_1, \ldots, \boldsymbol D_K\f$ with \f$L\f$ columns of
   independent standard normal entries each.
2. Append each dummy matrix to \f$\boldsymbol X\f$, which gives the enlarged designs
   \f$[\boldsymbol X \; \boldsymbol D_k]\f$ with \f$p + L\f$ columns.
3. Run the forward selection method on each enlarged design and terminate it as soon as \f$T\f$ dummies
   have entered. The original variables included up to that point form the candidate set
   \f$\mathcal C_k(T)\f$ of random experiment \f$k\f$, and the dummies are discarded.
4. Raise \f$T\f$ by one and repeat step 3 while the estimate of the FDP stays within the target.
5. Fuse the \f$K\f$ candidate sets into the selection through the relative occurrences of the variables.

\image html trex_scheme.png "Figure 1: The T-Rex selector. Each of the K random experiments appends its own dummy matrix to the design, runs a forward selection method until T dummies have entered and returns its candidate set. The calibration fuses the candidate sets, estimates the FDP and raises T until the estimate exceeds the target level α." width=100%

The enlarged design is notation. The selector keeps \f$\boldsymbol X\f$ and the dummies apart, and the
solvers address the columns of both through one index space, so the design is never copied. A dummy that
enters a random experiment is a flagged null variable, which makes the dummies a negative control group.

\image html enlarged_design.png "Figure 2: The enlarged design of random experiment k, with the p original variables, active and null, and the L dummy columns of D_k." width=100%

The relative occurrence of variable \f$j\f$ is the share of the \f$K\f$ candidate sets that include it, and
the selection at voting level \f$v \in [0.5, 1)\f$ holds the variables whose relative occurrence exceeds
that level,

\f[
\Phi_T(j) = \frac{1}{K} \sum_{k=1}^{K} \mathbf{1}\{j \in \mathcal{C}_k(T)\},
\qquad
\widehat{\mathcal{A}}(v, T) = \{j : \Phi_T(j) > v\}.
\f]

A selected variable has therefore entered more than half of the random experiments. The number of
selected null variables is not observable, so the selector estimates it. Active variables tend to enter
early, null variables and dummies later and interspersed with each other. The selector deflates the
occurrence increments of the later steps by the ratio of the dummies to the candidates included at that
step, which gives the deflated relative occurrences \f$\Phi'_T(j)\f$, and estimates the FDP of a
selection as

\f[
\widehat{\operatorname{FDP}}(v, T) = \frac{\sum_{j \in \widehat{\mathcal{A}}(v, T)} \bigl(1 - \Phi'_T(j)\bigr)}
{\max\{|\widehat{\mathcal{A}}(v, T)|, 1\}}.
\f]

Each term \f$1 - \Phi'_T(j)\f$ estimates the probability that the selected variable \f$j\f$ is a false
discovery. The T-Rex paper \cite machkour2025trex gives the deflation in full, the theory of the selector
and simulations over a wide range of settings.

## The calibration

The calibration sets the number of dummies \f$L\f$, the stopping time \f$T\f$ and the voting level \f$v\f$ from the
data and the target alone. The L-loop starts with \f$L = p\f$ dummies and adds \f$p\f$ at a time until the FDP
estimate at the reference voting level \f$\tilde v = 0.75\f$, or the highest grid level below it, no longer exceeds
the target, or until \f$L\f$ reaches the cap of `max_dummy_multiplier` times \f$p\f$. The T-loop then raises
\f$T\f$ one dummy at a time until the estimate at the highest voting level exceeds the target, or until
\f$\lceil n / 2 \rceil\f$ under `use_max_T_stop`. `T_stop` is the stopping time at which it ended.

The voting grid runs from 0.5 in steps of \f$1/K\f$ up to its last level below 1, 0.95 for \f$K = 20\f$,
as in the T-Rex paper. A relative occurrence is a multiple of \f$1/K\f$, so that last level selects the
variables that all \f$K\f$ experiments include. The number of random experiments \f$K\f$ is not
calibrated. A larger \f$K\f$ makes the vote finer at a proportional cost, and the T-Rex paper reports
excellent results from \f$K = 20\f$ on, the default, and no notable gain beyond \f$K = 100\f$.

The selection is the cell \f$(v, T)\f$ with the most selected variables among the stopping times before
`T_stop` (only \f$T = 1\f$ when `T_stop` is 1) whose FDP estimate does not exceed the target. Among
equal counts the highest voting level wins, then the latest stopping time. Its voting level is
`v_thresh` and its stopping time `T_star`, which in most runs lies one step before `T_stop` and
sometimes earlier. When no cell meets the target, the selection is empty, `v_thresh` is 1, above every
level of the grid, and `T_star` is 0.

After the selection the selector reports how much the FDP estimate of the selected cell depends on the
random experiments. A jackknife leaves each of the \f$K\f$ experiments out once and forms the estimate
again from the others, while the selection of the run stays as it is. `get_mean_FDP_hat()` is the mean of
the \f$K\f$ resulting pseudo-values, cut to the range from 0 to 1, and `get_sd_FDP_hat()` is the standard
error of the estimate with respect to the experiments, the standard deviation of the pseudo-values
divided by \f$\sqrt{K}\f$. The two numbers describe the influence of the dummies on the estimate for the
selection of the run, and they carry no confidence level. They are 0 for an empty selection and NaN
before `select()`. The selection rule does not use them, and the mean can lie above the target.

`tloop_stagnation_stop` ends the T-loop early when the selection at the highest feasible voting level
has not grown for `tloop_max_stagnant_steps` steps in a row \cite scheidt2026greedy. It is a
`std::optional<bool>` that defaults to `std::nullopt`, which resolves to off for the equiangular path
solvers (T-LARS, T-LASSO, the elastic nets and the Tikhonov net TIKNET) and to on for the greedy
solvers.

The two tables map the symbols onto the fields of `TRexControl` and onto the getters of the selector.

| Symbol         | Meaning                                             | Field                                               | Default         |
| -------------- | --------------------------------------------------- | --------------------------------------------------- | --------------- |
| \f$\alpha\f$   | target FDR                                          | `tFDR`                                              | 0.1             |
| \f$K\f$        | number of random experiments                        | `K`                                                 | 20              |
| \f$L\f$        | dummies per experiment, grown in steps of \f$p\f$   | `max_dummy_multiplier`, the cap of \f$L / p\f$      | 10              |
| \f$T\f$        | stopping time, bounded by \f$\lceil n / 2 \rceil\f$ | `use_max_T_stop`                                    | `true`          |
| \f$\tilde v\f$ | reference voting level of the L-loop                | `opt_thresh`                                        | 0.75            |
|                | stagnation stop of the T-loop                       | `tloop_stagnation_stop`, `tloop_max_stagnant_steps` | by solver, 5    |
|                | dummy distribution                                  | `dummy_distribution`                                | standard normal |
|                | forward selection method                            | `solver_type`                                       | `TLARS`         |

| Symbol                                        | Meaning                                               | Getter                                                            |
| --------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------------------------- |
| \f$\widehat{\mathcal{A}}(v^*, T^*)\f$         | the selection                                         | `get_selected_indices()`                                          |
| \f$v^*\f$                                     | voting level of the selection                         | `get_v_thresh()`                                                  |
| \f$T^*\f$                                     | stopping time of the selection                        | `get_T_star()`                                                    |
|                                               | stopping time at which the T-loop stopped             | `get_T_stop()`                                                    |
| \f$L\f$                                       | calibrated number of dummies                          | `get_num_dummies()`, and `get_dummy_multiplier_L()` \f$= L / p\f$ |
| \f$\Phi_T(j)\f$                               | relative occurrences per stopping time                | `get_Phi_mat()`                                                   |
| \f$\Phi'_T(j)\f$                              | deflated occurrences, at most 1, possibly negative    | `get_Phi_prime()`                                                 |
| \f$\widehat{\operatorname{FDP}}(v, T)\f$      | FDP estimate per stopping time and voting level       | `get_FDP_hat_mat()`, `get_voting_grid()`                          |
|                                               | mean of that estimate at the selection (jackknife)    | `get_mean_FDP_hat()`                                              |
|                                               | its standard error over the random experiments        | `get_sd_FDP_hat()`                                                |
| \f$\lvert\widehat{\mathcal{A}}(v, T)\rvert\f$ | selected variables per stopping time and voting level | `get_R_mat()`                                                     |
|                                               | centering and scaling constants                       | `get_X_means()`, `get_X_scales()`, `get_y_mean()`                 |

## Data setup and running the model

The headers and names of this page:

\snippet{trimleft} trex_selector.cpp includes

A small helper prints index vectors:

\snippet{trimleft} trex_selector.cpp helpers

The data are drawn with a fixed seed, \f$n = 100\f$ observations, \f$p = 150\f$ variables, five of them
active. Eigen's column-major layout is the layout the core reads without a copy (see the section on the
design below). Indices are 0-based.

\snippet{trimleft} trex_selector.cpp data

The program writes the data of each figure to a file, from which the figure is drawn.

\snippet{trimleft} trex_selector.cpp corr

\image html trex_selector_corr.png "Figure 3: Absolute correlations of the first 60 variables. They are independent, so only the diagonal stands out, and green ticks mark the active variables." width=60%

\snippet{trimleft} trex_selector.cpp run
\output{trex_selector.run.txt}

### Seeding the selector {#trex_selector_seeds}

`seed`, a field of the control, initializes the dummy draws. With a fixed seed a run is reproducible on
one platform. The dummies are drawn with the random engines and distributions of the C++ standard library. The
engines give the same numbers on every platform, but the distributions, the normal one included, differ between
standard library implementations, so a seeded run on macOS, Linux and Windows draws different dummies and can
select differently in the borderline cases.

A seed of 0 or more makes a run deterministic. A Monte Carlo study gives every trial a seed of its own,
which keeps the study reproducible, or sets `seed = -1` (the default). With -1 every trial draws its
dummies from the hardware entropy source, and the study is not reproducible bit by bit.

### The result fields {#trex_selector_result_fields}

\snippet{trimleft} trex_selector.cpp result-fields
\output{trex_selector.result-fields.txt}

The rows of `get_FDP_hat_mat()` and `get_Phi_mat()` belong to the stopping times 1 to `T_stop`, and the
rows of `get_R_mat()` to the stopping times 1 to `T_stop - 1`, because the cells at `T_stop` are not part
of the selection (one row each when `T_stop` is 1). The rows are 0-based, so the row of stopping time
\f$t\f$ is \f$t - 1\f$. `get_result()` returns all of these fields in one `TRexResult`, which is the object
that `select()` returned. It is assembled at every call, so the returned object is kept when it is read
more than once.

\snippet{trimleft} trex_selector.cpp matrices
\output{trex_selector.matrices.txt}

\snippet{trimleft} trex_selector.cpp phi

\image html trex_selector_phi.png "Figure 4: Relative occurrences at T_star, the stopping time of the selection, for the variables that entered at least one candidate set. The selection holds the variables above the dashed voting level, and the true support stands out." width=80%

## Dummies

### Dummy generation

The dummies are standard normal by default, and their law matters little for a large number of
observations \f$n\f$. For any distribution with finite mean and variance, the sample correlations
between the dummies and the residual of a correlation-based forward selection approach the same normal
limit as \f$n\f$ grows, and the supplement of the T-Rex paper finds no visible difference between
normal, uniform, Student t and Gumbel dummies \cite machkour2025trex. This holds for draws without
reference to the design, while knockoffs have to mimic its covariance. The `DummyDistribution` struct of
the namespace `trex::utils::datageneration::dummygen` offers the uniform, Rademacher, Student t,
Laplace, Gumbel, triangle, uniform sphere, Mammen \cite mammen1993bootstrap, constrained sparse
Rademacher and logistic distributions through its named constructors, `DummyDistribution::normal()`,
`DummyDistribution::student_t(df)` and so on.

\snippet{trimleft} trex_selector.cpp dummies
\output{trex_selector.dummies.txt}

### The L-loop strategies

`lloop_strategy` of `TRexControl` says how the L-loop produces its dummies, with the `LLoopStrategy` enum.

| Strategy             | Dummies                                                         | Storage          |
| -------------------- | --------------------------------------------------------------- | ---------------- |
| `STANDARD` (default) | fresh matrices at every L step                                  | \f$K\f$ matrices |
| `HCONCAT`            | the same \f$K\f$ matrices grow by \f$p\f$ columns per L step    | \f$K\f$ matrices |
| `SEEDED`             | the draws of `STANDARD`, re-derived from the seed at every step | none             |
| `PERMUTATION`        | one base dummy matrix, its rows permuted per experiment         | one matrix       |
| `PERMUTATION_SEEDED` | the base matrix and its permutations, re-derived from the seed  | none             |
| `SKIPL`              | no L-loop, the cap `max_dummy_multiplier` is used directly      | \f$K\f$ matrices |

`SKIPL` skips the calibration of \f$L\f$ and runs with the cap at once. Under a large fixed \f$L\f$ without the
stagnation stop its FDP estimate is anti-conservative, because the T-loop runs deep and the same few null variables
keep entering across the random experiments. In the Examples demo 04 (signal-to-noise ratio 5, \f$T\f$ about 145)
`SKIPL` with \f$L = 20\,p\f$ under T-LARS reached an FDR of 0.130 to 0.133 at a target of 0.1 in R, Python and C++,
and 0.021 to 0.026 when the stagnation stop was on. The selector therefore warns from a cap of 10 on, the default,
whenever a path solver runs without the stop, and the calibrated strategies are the safe choice.

The seeded strategies store nothing and suit designs where the \f$K \cdot L\f$ dummy columns do not fit
in memory. `SEEDED` selects exactly as `STANDARD` for the same seed, and `PERMUTATION_SEEDED` exactly as
`PERMUTATION`. Fresh and grown dummies give nearly the same FDR. In a paired study of 500 trials in nine
cells (\f$n = 300\f$, \f$p = 1{,}000\f$, ten active variables, \f$K = 20\f$, T-LARS) the FDR agreed
within Monte Carlo error in eight cells and differed by 0.008 in the ninth, and the grown form `HCONCAT`
was ahead in TPR by 0.5 percentage points on average, because it calibrates a larger \f$L\f$ and runs
longer T-loops.

\snippet{trimleft} trex_selector.cpp lloop
\output{trex_selector.lloop.txt}

## Preparing the design

### Scaling modes

The selector standardizes the design before the random experiments. `scaling_mode = ScalingMode::L2`
(default) centers `X` and `y` and divides each column of `X` by its L2 norm, `ScalingMode::ZSCORE`
divides by the sample standard deviation instead, and the dummies follow the same convention.
`ScalingMode::NONE` takes `X` and `y` as supplied, for a design that was preprocessed by the caller or
for a dictionary whose columns must not be centered (steering vectors, Fourier atoms).
`normalize_design()` reproduces the selector's own preprocessing and returns a `NormalizedDesign` with the
normalized copies `X` and `y` and their parameters `params`. `precentered = true` states that the caller
centered `X` and `y`, and a pre-normalized design under `ScalingMode::NONE` then selects exactly as the raw
design under `ScalingMode::L2`.

\snippet{trimleft} trex_selector.cpp scaling
\output{trex_selector.scaling.txt}

The selector rejects non-finite entries and constant columns with an exception that gives the index.
Under `ScalingMode::NONE` constant columns pass, and only all-zero ones are rejected.

### The design is used in place

The selector centers and scales `X` in place at construction and writes the original values back
when `select()` returns, so no copy of the design is made. Between construction and `select()` the
matrix holds the working design. `restore()` gives it back early when a constructed selector will not
run. The constructor takes an `Eigen::Map<Eigen::MatrixXd>` of the caller's column-major memory, so the
caller converts a matrix of another layout or type first and passes an `Eigen::Map` of the result. The page on
\ref no_copies "working without data copies" has the full contract.

\snippet{trimleft} trex_selector.cpp inplace
\output{trex_selector.inplace.txt}

## The FDR in a small simulation

A Monte Carlo study over five target levels, in which every trial draws its own data and its own dummies. The
metrics of the library evaluate a selection when the true support is known. `fdp()` and `tpp()` of the namespace
`trex::metrics` compute the FDP and the TPP from index sets, and `fdp_dense()` and `tpp_dense()` from coefficient
vectors. `summary()` returns them with the precision, the F1 score and the three counts in one `MetricsSummary`, and
the study calls it once per trial.

\snippet{trimleft} trex_selector.cpp mc
\output{trex_selector.mc.txt}

\image html trex_selector_mc.png "Figure 5: The FDP (left) and the TPP (right) against the target FDR, each averaged over 25 trials. The averaged FDP stays below the target at every level." width=90%

At the target 0.01 the selection stays empty in all 25 trials, so the TPR is 0 there. With five active
variables the FDP estimate of a non-empty selection did not fall that low in any trial. The simulations
of the T-Rex paper \cite machkour2025trex show the same over a far wider range of settings.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of the T-Rex selector, from single runs over
fixed and variable supports, the dummy strategies and distributions to memory-mapped designs and
scalability, with their results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/trex_selector_methods/ad/trex_core),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/trex_selector_methods/ad/trex_core)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/trex_selector_methods/ad/trex_core).
