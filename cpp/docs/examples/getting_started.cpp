// Example program of the guide page "Getting started". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <iostream>
#include <random>
#include <vector>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <metrics/metrics.hpp>
#include <utils/version.hpp>

using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
namespace metrics = trex::metrics;
//! [includes]

//! [helpers]
void print_indices(const char* label, const std::vector<std::size_t>& indices) {
    std::cout << label;
    for (std::size_t j : indices) std::cout << ' ' << j;
    std::cout << '\n';
}
//! [helpers]

int main() {
    DocSections doc("getting_started", DOC_OUTPUT_DIR);

    doc.begin("version");
    //! [version]
    std::cout << trex::utils::library_version() << '\n';
    //! [version]

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(123);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 50, p = 100, num_act = 3;

    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    beta.head(num_act).setConstant(5.0);
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    Eigen::VectorXd y = X * beta + noise;

    std::vector<std::size_t> true_support;
    for (Eigen::Index j = 0; j < p; ++j)
        if (beta[j] != 0.0) true_support.push_back(static_cast<std::size_t>(j));
    print_indices("true support:", true_support);
    //! [data]

    doc.begin("first-run");
    //! [first-run]
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);

    TRexControl sel_control;
    sel_control.seed = 1234;
    sel_control.verbose = false;
    TRexSelector sel(X_map, y_map, sel_control);
    sel.select();
    print_indices("selected:", sel.get_selected_indices());
    //! [first-run]

    doc.begin("metrics");
    //! [metrics]
    const std::vector<std::size_t>& selected = sel.get_selected_indices();
    std::cout << "FDP: " << metrics::fdp(selected, true_support) << '\n';
    std::cout << "TPP: " << metrics::tpp(selected, true_support) << '\n';
    const metrics::MetricsSummary s = metrics::summary(selected, true_support);
    std::cout << "MetricsSummary(true_positives=" << s.true_positives
              << ", false_positives=" << s.false_positives << ", false_negatives=" << s.false_negatives
              << ", fdp=" << s.fdp << ", tpp=" << s.tpp << ", precision=" << s.precision
              << ", f1=" << s.f1 << ")\n";
    //! [metrics]

    doc.begin("result-fields");
    //! [result-fields]
    std::cout << "selected: " << sel.get_num_selected() << '\n';         // number of selected variables
    std::cout << "T_stop:   " << sel.get_T_stop() << '\n';               // stopping time of the T-loop
    std::cout << "T_star:   " << sel.get_T_star() << '\n';               // stopping time of the selection
    std::cout << "L/p:      " << sel.get_dummy_multiplier_L() << '\n';   // dummy multiplier (L/p, for L dummies)
    std::cout << "v_thresh: " << sel.get_v_thresh() << '\n';             // voting level of the selection
    std::cout << "K:        " << sel.get_K() << '\n';                    // number of random experiments
    //! [result-fields]

    doc.begin("matrices");
    //! [matrices]
    const Eigen::MatrixXd& fdp_hat = sel.get_FDP_hat_mat();   // stopping times x voting levels
    const Eigen::Index last = static_cast<Eigen::Index>(sel.get_T_stop()) - 1;
    std::cout << "FDP_hat_mat: " << fdp_hat.rows() << " x " << fdp_hat.cols() << '\n';
    std::cout << "voting grid: " << sel.get_voting_grid().head(6).transpose() << '\n';
    std::cout << "last row:    " << ((fdp_hat.row(last).array() * 1000.0).round() / 1000.0).matrix() << '\n';
    //! [matrices]

    doc.begin("solver");
    //! [solver]
    TRexControl control;
    control.solver_type = TSolverType::TLASSO;
    control.K = 10;

    control.seed = 1234;
    control.verbose = false;
    TRexSelector sel2(X_map, y_map, control);
    sel2.select();
    print_indices("selected:", sel2.get_selected_indices());
    //! [solver]

    return 0;
}
