# The T-solvers {#tsolvers}

[TOC]

## Terminating forward selection

A T-solver is a forward selection algorithm on the enlarged design \f$[\boldsymbol X, \boldsymbol
D]\f$ of predictors and dummies that stops as soon as `T_stop` dummies are active. The T-Rex
selectors run one inside every random experiment, and every T-solver is available as a class of its
own, for a single terminated path, for a study of the solvers, or as a building block. The
terminated form of each algorithm follows the T-Rex paper \cite machkour2025trex, and that of the greedy
family follows the terminating pursuits \cite scheidt2026greedy. The classes live in three namespaces
under `trex::tsolvers::ad::linear_model`, one per family, and each family has an umbrella header that
includes its solvers.

| Family | Header           | Classes                                          | Algorithm                                                                                                                    |
| ------ | ---------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| LARS   | `lars_based.hpp` | `TSolverLARS`, `TSolverLASSO`, `TSolverStepwise` | least angle regression and its lasso and stepwise modifications \cite efron2004lars, \cite tibshirani1996lasso               |
| LARS   | `lars_based.hpp` | `TSolverStagewise`                               | forward stagewise \cite hastie2007stagewise, \cite tibshirani2015stagewise                                                   |
| LARS   | `lars_based.hpp` | `TSolverENET`, `TSolverENETAug`                  | the elastic net \cite zou2005elasticnet, Gram based and row augmented                                                        |
| LARS   | `lars_based.hpp` | `TSolverIENET`, `TSolverIENETAug`                | the informed elastic net \cite machkour2023ien, pathwise and row augmented                                                   |
| LARS   | `lars_based.hpp` | `TSolverTIKNET`                                  | the Tikhonov net, pathwise                                                                                                   |
| OMP    | `omp_based.hpp`  | `TSolverOMP`, `TSolverOOLS`                      | orthogonal matching pursuit and orthogonal least squares \cite pati1993omp, \cite chen1989ols, \cite blumensath2007ompols    |
| OMP    | `omp_based.hpp`  | `TSolverGP`, `TSolverACGP`                       | gradient and approximate conjugate gradient pursuit \cite blumensath2008gp                                                   |
| OMP    | `omp_based.hpp`  | `TSolverMP`, `TSolverNCGMP`                      | matching pursuit \cite mallat1993mp and non-negative constrained generalized matching pursuit \cite locatello2017mpfw        |
| AFS    | `afs_based.hpp`  | `TSolverAFS`                                     | adaptive forward stepwise \cite zhang2026afs                                                                                 |

The solvers of the LARS family walk a regularization path, the greedy solvers of the OMP and the AFS
families select one variable per step. The matching and gradient pursuits can select an active variable
again, so they can take more steps than there are active variables. The informed solvers take a
`groups` vector, the Tikhonov solver a sparse penalty matrix `tikhonov_K`.

`TSolverENETAug` gives the path of `TSolverENET` and `TSolverIENETAug` that of `TSolverIENET` under the
same options, with the same coefficients and statistics. This holds in exact arithmetic and numerically
on data without ties, and not for the pure T-LARS inner path of `tenet_aug_use_lars`.

The headers and names of this page, and two helpers. The first prints index vectors, the second
constructs a solver of a given type as a reader, runs it to three dummies and prints its steps and
active predictors:

\snippet{trimleft} tsolvers.cpp includes

\snippet{trimleft} tsolvers.cpp helpers

## One terminated path

The data are drawn with a fixed seed. `X` and `D` are column-major Eigen matrices, which the solvers
take as an `Eigen::Map` and share without a copy.

\snippet{trimleft} tsolvers.cpp data

A solver is constructed on `X`, `D`, `y` and a `TSolverOptions` object, and `execute_step()` runs the
path until `T_stop` dummies are active. The path can be continued by calling `execute_step()` again
with a larger `T_stop`.

\snippet{trimleft} tsolvers.cpp path
\output{tsolvers.path.txt}

Indices are 0-based and the dummies continue after the predictors, so the active set of the enlarged
design runs from 0 to \f$p + L - 1\f$.

\snippet{trimleft} tsolvers.cpp actives
\output{tsolvers.actives.txt}

`get_actions()` records the path as signed codes per step in the convention of the R package lars,
`+(j + 1)` for the addition and `-(j + 1)` for the removal of the 0-based variable `j`. `get_beta()`
is the coefficient vector of the last step and `get_beta_path()` the whole path, one sparse step
after the other with the all-zero start, on the original coefficient scale. `get_rss()`, `get_r2()`,
`get_cp()` and `get_dof()` give the residual sum of squares, \f$R^2\f$, Mallows' \f$C_p\f$ and the
degrees of freedom from the all-zero start on, and the LARS family adds `get_lambda()`, the knot of the
path at the start of each step.

\snippet{trimleft} tsolvers.cpp beta
\output{tsolvers.beta.txt}

## The path as a picture

The coefficient paths of a terminated run show what the solver does. A predictor enters at a step and
its coefficient grows from there, and a dummy that enters marks one of the `T_stop` crossings that end
the path. One solver runs to `T_stop = 1`, keeps a snapshot of its path, and continues to `T_stop = 3`,
so the second panel extends the first. The documentation build writes the two snapshots to files and
draws them with matplotlib (`figures/make_figures.py`, run by `build_docs.sh`).

\snippet{trimleft} tsolvers.cpp figure
\output{tsolvers.figure.txt}

\image html tsolvers_path.png "Figure 1: T-LARS paths terminated at T_stop = 1 and continued to T_stop = 3." width=90%

The true predictors enter first and keep growing, further predictors follow with small coefficients,
and the dummies end the path. The second panel repeats the first up to its last step and goes on from
there, because the continuation resumes the stored path. The label over each step names the
variable that enters.

## The options

`TSolverOptions` holds every input except the data, the same struct for every solver. A solver reads
the fields it needs and ignores the rest. The fields have defaults, so a designated initializer sets
only what differs.

| Field                                            | Meaning                                                                                                                                 |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `normalize`, `intercept`, `scaling_mode`         | center and scale the columns of `X` and `D` in place (`TSolverScalingMode::L2` or `ZSCORE`) and center `y`                              |
| `precentered`                                    | the caller centered the data, so the active set is capped at \f$n - 1\f$ and the intercept counts in the degrees of freedom             |
| `tol`                                            | the numerical tolerance of the comparisons (machine epsilon by default)                                                                 |
| `tie_seed`                                       | the seed of the tie-break engine (0 by default, so exact ties resolve reproducibly)                                                     |
| `n_threads`                                      | the thread budget of the solver's own passes (1 serial, at least 1, and a pass splits only above about a million entries of the design) |
| `exch_tie_alpha`, `exch_tie_floor`               | the exchangeable-tie band of the greedy solvers                                                                                         |
| `lambda2`                                        | the quadratic penalty of the elastic nets and the Tikhonov net (0.1 by default)                                                         |
| `rho_afs`, `ncgmp_variant`, `tenet_aug_use_lars` | solver-specific switches                                                                                                                |
| `tikhonov_validated`                             | TIKNET skips its check of the penalty matrix, for a caller that has already checked it (false by default)                               |
| `verbose`                                        | print the header of the run and its messages                                                                                            |

\snippet{trimleft} tsolvers.cpp options
\output{tsolvers.options.txt}

## Writers and readers

With `normalize = true` or `intercept = true` (the defaults) a solver is a writer. It centers and
scales the columns of `X` and `D` in place, holds the statistics, and writes the original values
back when `restore()` is called or when the object is destroyed. A second writer on a claimed
matrix throws, because a second in-place transformation would move the data by rounding. `y` is
never written.

`TSolverENETAug` and `TSolverIENETAug` are the exception, because they standardize copies of their own
and never write `X` or `D`.

\snippet{trimleft} tsolvers.cpp writers
\output{tsolvers.writers.txt}

A pipeline that runs several solvers on one design scales the data once in front with a scaler and
constructs readers, solvers with `normalize = false` and `intercept = false` that never write.

\snippet{trimleft} tsolvers.cpp readers

With the data pre-scaled, every family runs on the same design.

\snippet{trimleft} tsolvers.cpp families
\output{tsolvers.families.txt}

The informed solvers and the Tikhonov solver take their structure as an extra argument.

\snippet{trimleft} tsolvers.cpp structured
\output{tsolvers.structured.txt}

## Saving and loading

`save()` writes the state of a solver to a file, and the static `load()` restores that state into a new
solver on the same data. The loaded solver is a reader and continues the path where it was saved.

\snippet{trimleft} tsolvers.cpp save-load
\output{tsolvers.save-load.txt}

## Memory

`get_memory_bytes()` reports the heap bytes a solver holds (its copy of `y`, the residual, the
correlations, the Cholesky factor, the coefficient path). `X` and `D` are borrowed and not counted.

\snippet{trimleft} tsolvers.cpp memory
\output{tsolvers.memory.txt}

The last section removes the folder of the saved state.

\snippet{trimleft} tsolvers.cpp cleanup

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of the T-solvers and five comparisons of their
performance, with the results and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/tsolvers),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/tsolvers) and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/tsolvers).