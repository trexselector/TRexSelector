# Dimensionality and FDR control {#dimensionality}

[TOC]

## The variable selection problem

A linear model relates a response \f$\boldsymbol{y} \in \mathbb{R}^n\f$ to a design
\f$\boldsymbol{X} \in \mathbb{R}^{n \times p}\f$ with \f$n\f$ observations and \f$p\f$ variables,

\f[
\boldsymbol{y} = \boldsymbol{X} \boldsymbol{\beta} + \boldsymbol{\varepsilon},
\f]

and in the settings of this guide only a few coefficients of \f$\boldsymbol{\beta}\f$ differ from
zero. The variables with a non-zero coefficient form the active set \f$\mathcal{A}\f$, the others are
null variables. Variable selection returns an estimate \f$\widehat{\mathcal{A}}\f$ of the active set.
A null variable in \f$\widehat{\mathcal{A}}\f$ is a false discovery, and an active variable missing
from it is a missed discovery. Prediction is a different goal. A model can predict well with many
null variables on board, while a selection with false discoveries sends a laboratory
\cite ioannidis2005false, \cite macarthur2012falsepositives, \cite uffelmann2021gwas,
\cite tandyconnor2018dtc or an investment team \cite harvey2016crosssection after effects that are not
there.

## FDR and TPR

Let \f$1 \vee a = \max\{1, a\}\f$. The false discovery rate (FDR) and the true positive rate (TPR)
of a selection procedure are

\f[
\operatorname{FDR} = \mathbb{E}\left[\frac{|\widehat{\mathcal{A}} \setminus \mathcal{A}|}
{1 \vee |\widehat{\mathcal{A}}|}\right],
\qquad
\operatorname{TPR} = \mathbb{E}\left[\frac{|\mathcal{A} \cap \widehat{\mathcal{A}}|}
{1 \vee |\mathcal{A}|}\right].
\f]

The quantities inside the expectations are the false discovery proportion (FDP) and the true
positive proportion (TPP) of one selection, which the metrics of the library compute when the true
support is known, as in a simulation. Benjamini and Hochberg introduced the FDR as the error rate for
multiple hypothesis testing \cite benjamini1995fdr, and Benjamini reviewed its origins and its first
fifteen years in \cite benjamini2010discovering. The older family-wise error rate asks for no false
discovery at all and loses power as the number of hypotheses grows \cite holm1979sequential, while a
target FDR of 0.1 says that among the selected variables at most ten percent are expected to be false,
whether ten or ten thousand variables were screened. A good selection procedure keeps the FDR below the
target and the TPR as high as possible.

## Three regimes

What a procedure can do depends on the number of variables \f$p\f$ relative to the number of
observations \f$n\f$, while the data volume \f$n \cdot p\f$ decides the memory and the runtime. The
diagonal \f$p = n\f$, not the size of \f$p\f$ alone, decides the regime (Figure 1). A biobank with
twenty thousand participants and a hundred variables is a low-dimensional problem, while a gene
expression microarray with a hundred samples and twenty thousand genes is a high-dimensional one.

\image html dimensionality_map.png "Figure 1: The three regimes in the plane of the number of variables p and the number of observations n. The dashed line p = 1000 n is a rule of thumb for where computation and memory start to dominate." width=85%

### Low dimensionality, n ≥ p

With no fewer observations than variables the least squares estimate exists, and every
coefficient has a standard error, a test statistic and a p-value. Multiple testing is classical
here. The Benjamini–Hochberg procedure on the p-values of the \f$p\f$ coefficients controls the FDR
under the assumptions of the model and the dependence conditions of the procedure \cite benjamini1995fdr,
\cite benjamini2001dependency. The fixed-X knockoff filter does so without p-values for
\f$n \geq 2p\f$ \cite barber2015knockoffs. The T-Rex selector works here as well.

### High dimensionality, p > n

With more variables than observations the least squares estimate is not unique, because
\f$\boldsymbol{X}^\top \boldsymbol{X}\f$ is singular, and the classical p-values do not exist. Sparse
path methods like the lasso \cite tibshirani1996lasso and least angle regression \cite efron2004lars,
and greedy pursuits like orthogonal matching pursuit \cite pati1993omp, build a model one variable at
a time and work for any \f$p\f$. Their stopping rules, however, are tuned for prediction error, so they
select without controlling the FDR. The T-Rex selector runs these solvers inside its random experiments
and adds what they lack, a selection that aims to control the FDR at a target set by the user, without
p-values and without a model of the covariates \cite machkour2025trex. Its dependency-aware variant
T-Rex+DA extends this to strongly dependent variables \cite machkour2025datrex.

Other approaches to FDR control in this regime include the debiased lasso, whose p-values give an
asymptotic control with the Benjamini–Hochberg procedure \cite javanmard2019debiased, and the
Benjamini–Hochberg procedure on e-values (e-BH), which controls the FDR under any dependence once valid
e-values are at hand \cite wang2022evalues. Model-X knockoffs with the knockoff+ threshold control the
FDR in finite samples when the distribution of the covariates is known, and in practice their
second-order construction works with an estimated covariance \cite candes2018modelx. For the wider
family of knockoff methods, see the documentation of the Python package
[knockpy](https://amspector100.github.io/knockpy/index.html).

### Highest dimensionality, p ≫ n

This regime arises mostly in genomics. The imputed genotypes of the UK Biobank grew from 93 million
variants of about 488,000 participants in 2018 \cite bycroft2018ukbiobank to 343 million variants in
2024 \cite shi2024gelukb, and the whole-genome sequencing of 490,640 participants, released in 2023,
found about 1.5 billion variants \cite ukbiobank2025wgs, beyond the dashed line of Figure 1. The method
stays the same while the computation does not. Each random experiment enlarges the design by
\f$L \in \{p, 2p, \ldots, 10p\}\f$ dummy columns, \f$K\f$ experiments run, and the design itself may not
fit in memory. T-Rex+Screening runs the random experiments once as a fast first pass
\cite machkour2023screen, memory-mapped designs keep the data on disk \cite scheidt2023bigtrex, the
seeded strategies store no dummy matrices, the greedy solvers are cheaper per step
\cite scheidt2026greedy, and the thread budgets of the library put the cores to work.

## The T-Rex selector across the regimes

The selector is defined for any \f$n\f$ and \f$p\f$. One data-generating process with five active
variables of coefficient one at \f$n = 100\f$ and three values of \f$p\f$ walks from the
low-dimensional into the high-dimensional regime, ten trials per value of \f$p\f$ with ten random
experiments each, every trial with its own data and dummies. Indices are 0-based.

The headers and names of this page:

\snippet{trimleft} dimensionality.cpp includes

\snippet{trimleft} dimensionality.cpp regimes
\output{dimensionality.regimes.txt}

Averaged over the ten trials, the FDP stays below the default target of 0.1 at every \f$p\f$, while the
TPR falls as \f$p\f$ grows relative to \f$n\f$. In this example dimensionality costs power, not the
control of the false discoveries. At \f$p = 50\f$ the classical route exists next to the selector, and at
\f$p = 200\f$ and \f$p = 1000\f$ it does not.
