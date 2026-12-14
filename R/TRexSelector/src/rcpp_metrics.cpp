// =========================================================================================
// rcpp_metrics.cpp - Rcpp bindings of the metrics of TRexSelector.
// =========================================================================================
/*
 * Note on Roxygen Documentation:
 * The functions of this file are internal bindings and carry the tag `@noRd`. The exported
 * functions of R/metrics.R wrap them and carry the help pages.
 */
// =========================================================================================

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cstddef>
#include <vector>

// The index vectors of R, checked before they become C++ integers
#include "rcpp_checked_numbers.h"

// Include the evaluation metrics
#include <metrics/metrics.hpp>

// ========================================================================================
// Metrics: counts
// ========================================================================================

//' @title Number of true positives of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return The count
//'
//' @noRd
// [[Rcpp::export]]
int rcpp_metric_true_positives(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_true_positives: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_true_positives: true_support");
    return static_cast<int>(trex::metrics::true_positives(selected, support));
}


//' @title Number of false positives of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return The count
//'
//' @noRd
// [[Rcpp::export]]
int rcpp_metric_false_positives(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_false_positives: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_false_positives: true_support");
    return static_cast<int>(trex::metrics::false_positives(selected, support));
}


//' @title Number of false negatives of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return The count
//'
//' @noRd
// [[Rcpp::export]]
int rcpp_metric_false_negatives(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_false_negatives: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_false_negatives: true_support");
    return static_cast<int>(trex::metrics::false_negatives(selected, support));
}


// ========================================================================================
// Metrics: FDP and TPP
// ========================================================================================

//' @title FDP of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return FDP value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_fdp(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_fdp: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_fdp: true_support");
    return trex::metrics::fdp(selected, support);
}


//' @title TPP of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return TPP value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_tpp(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_tpp: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_tpp: true_support");
    return trex::metrics::tpp(selected, support);
}


//' @title FDP of an estimated coefficient vector
//'
//' @param beta_hat Estimated coefficients.
//' @param beta True coefficients.
//' @param eps Magnitude threshold of a zero.
//'
//' @return FDP value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_fdp_dense(
    const Eigen::VectorXd& beta_hat,
    const Eigen::VectorXd& beta,
    double eps
) {
    return trex::metrics::fdp_dense(beta_hat, beta, eps);
}


//' @title TPP of an estimated coefficient vector
//'
//' @param beta_hat Estimated coefficients.
//' @param beta True coefficients.
//' @param eps Magnitude threshold of a zero.
//'
//' @return TPP value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_tpp_dense(
    const Eigen::VectorXd& beta_hat,
    const Eigen::VectorXd& beta,
    double eps
) {
    return trex::metrics::tpp_dense(beta_hat, beta, eps);
}


// ========================================================================================
// Metrics: precision, recall and F1 score
// ========================================================================================

//' @title Precision of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return Precision value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_precision(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_precision: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_precision: true_support");
    return trex::metrics::precision(selected, support);
}


//' @title Recall of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return Recall value
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_recall(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_recall: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_recall: true_support");
    return trex::metrics::recall(selected, support);
}


//' @title F1 score of a precision and a recall
//'
//' @param precision Precision value
//' @param recall Recall value
//'
//' @return F1 score
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_f1_score(double precision, double recall) {
    return trex::metrics::f1_score(precision, recall);
}


//' @title F1 score of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return F1 score
//'
//' @noRd
// [[Rcpp::export]]
double rcpp_metric_f1(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_f1: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_f1: true_support");
    return trex::metrics::f1(selected, support);
}


// ========================================================================================
// Metrics: summary
// ========================================================================================

//' @title All counts and rates of a set of selected indices
//'
//' @param selected_indices Selected indices
//' @param true_support True support indices
//'
//' @return Named numeric vector with the seven fields of trex::metrics::MetricsSummary
//'
//' @noRd
// [[Rcpp::export]]
Rcpp::NumericVector rcpp_metric_summary(
    const Rcpp::NumericVector& selected_indices,
    const Rcpp::NumericVector& true_support
) {
    const auto selected = trex_r::checked_indices(selected_indices, "metric_summary: selected_indices");
    const auto support  = trex_r::checked_indices(true_support, "metric_summary: true_support");
    const trex::metrics::MetricsSummary s = trex::metrics::summary(selected, support);
    return Rcpp::NumericVector::create(
        Rcpp::Named("true_positives") = static_cast<double>(s.true_positives),
        Rcpp::Named("false_positives") = static_cast<double>(s.false_positives),
        Rcpp::Named("false_negatives") = static_cast<double>(s.false_negatives),
        Rcpp::Named("fdp") = s.fdp,
        Rcpp::Named("tpp") = s.tpp,
        Rcpp::Named("precision") = s.precision,
        Rcpp::Named("f1") = s.f1
    );
}
