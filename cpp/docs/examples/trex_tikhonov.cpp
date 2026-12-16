// Example program of the guide page "T-Rex+Tikhonov". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <random>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_power_rule.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <metrics/metrics.hpp>

using trex::trex_selector_methods::ad::trex_tikhonov::TRexTikhonovSelector;
using trex::trex_selector_methods::ad::trex_tikhonov::TRexTikhonovControl;
using trex::trex_selector_methods::ad::trex_tikhonov::TikhonovPenaltyStructure;
using trex::trex_selector_methods::ad::trex_tikhonov::Lambda2PowerRuleControl;
using trex::trex_selector_methods::ad::trex_tikhonov::tikhonov_lambda2_power_rule;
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
    DocSections doc("trex_tikhonov", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(2718);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 120, p = 60;
    const double rho = 0.5;   // correlation of neighboring variables

    std::vector<std::size_t> true_support;
    for (std::size_t j = 20; j < 30; ++j) true_support.push_back(j);
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    beta.segment(20, 10).setConstant(0.4);

    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    for (Eigen::Index j = 1; j < p; ++j) {   // neighbors correlate with rho
        X.col(j) = rho * X.col(j - 1) + std::sqrt(1.0 - rho * rho) * X.col(j);
    }
    Eigen::VectorXd y = X * beta + noise;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    //! [data]

    doc.begin("penalty");
    //! [penalty]
    // Gamma: first differences, (p - 1) x p
    std::vector<Eigen::Triplet<double>> entries;
    for (Eigen::Index i = 0; i + 1 < p; ++i) {
        entries.emplace_back(i, i, -1.0);
        entries.emplace_back(i, i + 1, 1.0);
    }
    Eigen::SparseMatrix<double> gamma(p - 1, p);
    gamma.setFromTriplets(entries.begin(), entries.end());

    Eigen::SparseMatrix<double> K_chain = TRexTikhonovSelector::gamma_to_K(gamma);
    std::cout << "K_chain: " << K_chain.rows() << " x " << K_chain.cols() << ", " << K_chain.nonZeros()
              << " nonzeros\n";
    std::cout << Eigen::MatrixXd(K_chain).topLeftCorner(4, 4) << '\n';
    //! [penalty]

    // The data of Figure 1 for the figure script: the true coefficients and the corner of K_chain
    std::ofstream beta_csv(std::string(DOC_OUTPUT_DIR) + "/trex_tikhonov.figure_beta.csv");
    for (Eigen::Index j = 0; j < p; ++j) beta_csv << j << ',' << beta[j] << '\n';
    std::ofstream k_csv(std::string(DOC_OUTPUT_DIR) + "/trex_tikhonov.figure_K.csv");
    k_csv << Eigen::MatrixXd(K_chain).topLeftCorner(12, 12).format(
        Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, ",", "\n")) << '\n';

    doc.begin("run");
    //! [run]
    TRexTikhonovControl tikhonov_control;
    tikhonov_control.tikhonov_K = K_chain;
    tikhonov_control.lambda2 = 1.0;
    tikhonov_control.K = 10;

    tikhonov_control.seed = 4;
    tikhonov_control.verbose = false;
    TRexTikhonovSelector tik(X_map, y_map, tikhonov_control);
    tik.select();
    const std::vector<std::size_t>& selected = tik.get_selected_indices();
    std::cout << std::setprecision(3);
    print_indices("selected:", selected);
    std::cout << "FDP: " << metrics::fdp(selected, true_support) << '\n';
    std::cout << "TPP: " << metrics::tpp(selected, true_support) << '\n';
    std::cout << "lambda2 used: " << tik.get_lambda2_used() << '\n';
    //! [run]

    doc.begin("pilot");
    //! [pilot]
    TRexTikhonovControl pilot_control;
    pilot_control.tikhonov_K = K_chain;
    pilot_control.pilot_grid = {0.0, 0.3, 1.0, 3.0, 10.0, 30.0};
    pilot_control.pilot_K = 4;
    pilot_control.pilot_T = 2;
    pilot_control.K = 10;

    pilot_control.seed = 4;
    pilot_control.verbose = false;
    TRexTikhonovSelector pilot(X_map, y_map, pilot_control);
    pilot.select();
    const auto& pilot_result = pilot.get_lambda2_pilot();
    std::cout << "lambda2 used: " << pilot.get_lambda2_used() << '\n';
    std::cout << "grid:  ";
    for (double l2 : pilot_result.grid) std::cout << ' ' << l2;
    std::cout << "\ncounts:";
    for (std::size_t c : pilot_result.counts) std::cout << ' ' << c;
    std::cout << '\n';
    //! [pilot]

    doc.begin("power-rule");
    //! [power-rule]
    TRexTikhonovControl profile_control;   // the control of every probe, its lambda2 is replaced per probe
    profile_control.tikhonov_K = K_chain;
    profile_control.K = 10;
    profile_control.seed = 4;               // one seed for every probe, a negative one draws it
    profile_control.verbose = false;
    Lambda2PowerRuleControl rule_control;   // the grid and the knee of the rule
    rule_control.grid = {0.0, 0.3, 1.0, 3.0, 10.0, 30.0};

    const auto profile = tikhonov_lambda2_power_rule(X_map, y_map, profile_control, rule_control);
    std::cout << "lambda2: " << profile.lambda2 << '\n';
    std::cout << "counts:  ";
    for (std::size_t c : profile.counts()) std::cout << ' ' << c;
    std::cout << '\n';
    //! [power-rule]

    doc.begin("group-centering");
    //! [group-centering]
    std::vector<Eigen::Index> groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups[j] = j / 10;   // six groups of ten

    TRexTikhonovControl gc_control;
    gc_control.penalty_structure = TikhonovPenaltyStructure::GROUP_CENTERING;
    gc_control.prior_groups = groups;
    gc_control.lambda2 = 1.0;
    gc_control.K = 10;

    gc_control.seed = 4;
    gc_control.verbose = false;
    TRexTikhonovSelector gc(X_map, y_map, gc_control);
    gc.select();
    print_indices("selected:", gc.get_selected_indices());
    //! [group-centering]

    return 0;
}
