// Example program of the guide page "T-Rex+GVS: grouped variable selection". The regions
// between the //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <metrics/metrics.hpp>

using trex::trex_selector_methods::ad::trex_gvs::TRexGVSSelector;
using trex::trex_selector_methods::ad::trex_gvs::TRexGVSControl;
using trex::trex_selector_methods::ad::trex_gvs::GVSType;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
namespace metrics = trex::metrics;
//! [includes]

//! [helpers]
void print_sorted(const char* label, std::vector<std::size_t> indices) {
    std::sort(indices.begin(), indices.end());
    std::cout << label;
    for (std::size_t j : indices) std::cout << ' ' << j;
    std::cout << '\n';
}
//! [helpers]

int main() {
    DocSections doc("trex_gvs", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(11);
    std::normal_distribution<double> normal(0.0, 1.0);
    const auto draw = [&] { return normal(gen); };
    const Eigen::Index n = 100, p = 100, group_size = 5;
    const Eigen::Index num_groups = p / group_size;

    Eigen::VectorXi groups(p);   // 0-based group label per variable
    for (Eigen::Index j = 0; j < p; ++j) groups[j] = static_cast<int>(j / group_size);

    Eigen::MatrixXd latent = Eigen::MatrixXd::NullaryExpr(n, num_groups, draw);
    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, draw);
    X *= std::sqrt(1.0 - 0.9 * 0.9);
    for (Eigen::Index j = 0; j < p; ++j) X.col(j) += 0.9 * latent.col(groups[j]);

    std::vector<std::size_t> true_support;   // the members of groups 0 and 1
    for (Eigen::Index j = 0; j < p; ++j) {
        if (groups[j] <= 1) true_support.push_back(static_cast<std::size_t>(j));
    }
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    for (std::size_t j : true_support) beta[static_cast<Eigen::Index>(j)] = 1.0;
    Eigen::VectorXd y = X * beta + Eigen::VectorXd::NullaryExpr(n, draw);
    //! [data]

    doc.begin("corr");
    //! [corr]
    // Absolute correlations of the columns, the data of the figure below
    const Eigen::MatrixXd Xc = X.rowwise() - X.colwise().mean();
    const Eigen::VectorXd norms = Xc.colwise().norm().transpose();
    const Eigen::MatrixXd corr = (Xc.transpose() * Xc).cwiseQuotient(norms * norms.transpose()).cwiseAbs();
    //! [corr]
    std::ofstream corr_csv(std::string(DOC_OUTPUT_DIR) + "/trex_gvs.figure_corr.csv");
    corr_csv << corr.format(Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, ",", "\n")) << '\n';
    std::ofstream corr_meta(std::string(DOC_OUTPUT_DIR) + "/trex_gvs.figure_corr.meta.txt");
    corr_meta << "active";
    for (std::size_t j : true_support) corr_meta << ' ' << j;
    corr_meta << '\n';

    doc.begin("en");
    //! [en]
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);

    TRexGVSControl gvs_control;
    gvs_control.gvs_type = GVSType::EN;
    gvs_control.lambda2 = 1.0;
    gvs_control.K = 10;
    gvs_control.seed = 5;
    gvs_control.verbose = false;
    TRexGVSSelector gvs(X_map, y_map, gvs_control);
    gvs.select();
    const auto& en_selected = gvs.get_selected_indices();
    print_sorted("selected:", en_selected);
    std::cout << "FDP: " << metrics::fdp(en_selected, true_support) << '\n';
    std::cout << "TPP: " << metrics::tpp(en_selected, true_support) << '\n';
    //! [en]

    doc.begin("en-result");
    //! [en-result]
    const auto& res = gvs.get_result();
    std::cout << "gvs_type:        " << (res.gvs_type == GVSType::EN ? "EN" : "IEN") << '\n';
    std::cout << "num_groups:      " << res.num_groups << '\n';
    std::cout << "hc_linkage_used: " << res.hc_linkage_used << '\n';
    std::cout << "lambda2_used:    " << res.lambda2_used << '\n';

    std::map<int, int> cluster_sizes;   // label -> number of members
    for (int label : res.assigned_groups) ++cluster_sizes[label];
    std::cout << "first clusters:";
    int shown = 0;
    for (const auto& [label, size] : cluster_sizes) {
        if (shown++ == 5) break;
        std::cout << ' ' << label << ':' << size;
    }
    std::cout << '\n';
    //! [en-result]

    doc.begin("cv");
    //! [cv]
    TRexGVSControl cv_control;
    cv_control.gvs_type = GVSType::EN;
    cv_control.K = 10;
    cv_control.seed = 5;
    cv_control.verbose = false;
    TRexGVSSelector cv(X_map, y_map, cv_control);
    cv.select();
    const auto& diag = cv.get_lambda2_cv_diagnostics();
    std::cout << std::boolalpha << std::fixed << std::setprecision(3);
    std::cout << "lambda2_used:      " << cv.get_result().lambda2_used << '\n';
    std::cout << "ran:               " << diag.ran << '\n';
    std::cout << "seconds:           " << diag.seconds << '\n';
    std::cout << "grid position:     " << diag.grid_index << " of " << diag.grid_size << '\n';
    std::cout << "boundary_pick:     " << diag.boundary_pick << '\n';
    //! [cv]

    doc.begin("ien");
    //! [ien]
    TRexGVSControl ien_control;
    ien_control.gvs_type = GVSType::IEN;
    ien_control.prior_groups = std::vector<Eigen::Index>(groups.begin(), groups.end());
    ien_control.solver_type = TSolverType::TIENET;
    ien_control.K = 10;
    ien_control.seed = 5;
    ien_control.verbose = false;
    TRexGVSSelector ien(X_map, y_map, ien_control);
    ien.select();
    const auto& ien_selected = ien.get_selected_indices();
    print_sorted("selected:", ien_selected);
    std::cout << std::defaultfloat << std::setprecision(4);
    std::cout << "lambda2_used: " << ien.get_result().lambda2_used << '\n';
    std::cout << "num_profile_at_edge: " << ien.get_lambda2_cv_diagnostics().num_profile_at_edge << '\n';
    std::cout << "FDP: " << metrics::fdp(ien_selected, true_support) << '\n';
    std::cout << "TPP: " << metrics::tpp(ien_selected, true_support) << '\n';
    //! [ien]

    return 0;
}
