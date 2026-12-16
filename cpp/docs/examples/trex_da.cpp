// Example program of the guide page "T-Rex+DA: dependent variables". The regions
// between the //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <metrics/metrics.hpp>

using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_da::TRexDASelector;
using trex::trex_selector_methods::ad::trex_da::TRexDAControl;
using trex::trex_selector_methods::ad::trex_da::DAMethod;
using trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType;
namespace metrics = trex::metrics;
//! [includes]

//! [helpers]
void print_indices(const char* label, const std::vector<std::size_t>& indices) {
    std::cout << label;
    for (std::size_t j : indices) std::cout << ' ' << j;
    std::cout << '\n';
}

const char* da_method_name(DAMethod method) {
    switch (method) {
        case DAMethod::AR1: return "AR1";
        case DAMethod::EQUI: return "EQUI";
        case DAMethod::BT: return "BT";
        case DAMethod::NN: return "NN";
        case DAMethod::PRIOR_GROUPS: return "PRIOR_GROUPS";
    }
    return "?";
}
//! [helpers]

int main() {
    DocSections doc("trex_da", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(346);
    std::normal_distribution<double> normal(0.0, 1.0);
    const auto draw = [&] { return normal(gen); };
    const Eigen::Index n = 100, p = 100;
    const double rho = 0.7;

    Eigen::MatrixXd X(n, p);
    X.col(0) = Eigen::VectorXd::NullaryExpr(n, draw);
    for (Eigen::Index j = 1; j < p; ++j) {
        X.col(j) = rho * X.col(j - 1)
                 + std::sqrt(1.0 - rho * rho) * Eigen::VectorXd::NullaryExpr(n, draw);
    }
    const std::vector<std::size_t> true_support = {9, 29, 49, 69, 89};
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    for (std::size_t j : true_support) beta[static_cast<Eigen::Index>(j)] = 2.0;
    Eigen::VectorXd y = X * beta + Eigen::VectorXd::NullaryExpr(n, draw);
    //! [data]

    doc.begin("corr");
    //! [corr]
    // Absolute correlations of the columns, the data of the figure below
    const Eigen::MatrixXd Xc = X.rowwise() - X.colwise().mean();
    const Eigen::VectorXd norms = Xc.colwise().norm().transpose();
    const Eigen::MatrixXd corr = (Xc.transpose() * Xc).cwiseQuotient(norms * norms.transpose()).cwiseAbs();
    //! [corr]
    std::ofstream corr_csv(std::string(DOC_OUTPUT_DIR) + "/trex_da.figure_corr.csv");
    corr_csv << corr.format(Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, ",", "\n")) << '\n';
    std::ofstream corr_meta(std::string(DOC_OUTPUT_DIR) + "/trex_da.figure_corr.meta.txt");
    corr_meta << "active";
    for (std::size_t j : true_support) corr_meta << ' ' << j;
    corr_meta << '\n';

    doc.begin("compare");
    //! [compare]
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    TRexControl control;
    control.K = 10;
    control.seed = 7;
    control.verbose = false;
    TRexSelector plain(X_map, y_map, control);
    plain.select();

    TRexDAControl da_control;         // the base settings and the DA settings in one control
    da_control.K = 10;
    da_control.da_method = DAMethod::BT;
    da_control.seed = 7;
    da_control.verbose = false;
    TRexDASelector da(X_map, y_map, da_control);
    da.select();

    const auto report = [&](const char* name, const TRexSelector& s) {
        const auto& idx = s.get_selected_indices();
        std::cout << std::left << std::setw(10) << name << std::right
                  << std::setw(9) << idx.size()
                  << std::setw(7) << metrics::fdp(idx, true_support)
                  << std::setw(7) << metrics::tpp(idx, true_support) << '\n';
    };
    std::cout << std::fixed << std::setprecision(2);
    std::cout << std::left << std::setw(10) << "selector" << std::right
              << std::setw(9) << "selected" << std::setw(7) << "FDP"
              << std::setw(7) << "TPP\n";
    report("T-Rex", plain);
    report("T-Rex+DA", da);
    //! [compare]

    doc.begin("da-result");
    //! [da-result]
    const auto& da_result = da.get_result();
    std::cout << "method:     " << da_method_name(da_result.da_method_used) << '\n';
    std::cout << "rho_thresh: " << std::setprecision(4) << da_result.rho_thresh << '\n';
    std::cout << "rho_grid:   " << std::setprecision(3)
              << da_result.rho_grid.transpose() << '\n';
    //! [da-result]

    doc.begin("ar1");
    //! [ar1]
    TRexDAControl ar1_control;
    ar1_control.K = 10;
    ar1_control.da_method = DAMethod::AR1;
    ar1_control.seed = 7;
    ar1_control.verbose = false;
    TRexDASelector ar1(X_map, y_map, ar1_control);
    ar1.select();
    print_indices("selected:", ar1.get_selected_indices());
    std::cout << "corr_coef: " << std::setprecision(3) << ar1.get_result().corr_coef_used << '\n';
    //! [ar1]

    doc.begin("prior-groups");
    //! [prior-groups]
    std::vector<Eigen::Index> blocks(p);                       // ten blocks of ten variables
    for (Eigen::Index j = 0; j < p; ++j) blocks[j] = j / 10 + 1;

    TRexDAControl pg_control;
    pg_control.K = 10;
    pg_control.prior_groups = {blocks};
    pg_control.seed = 7;
    pg_control.verbose = false;
    TRexDASelector pg(X_map, y_map, pg_control);
    pg.select();
    print_indices("selected:", pg.get_selected_indices());
    std::cout << "method:   " << da_method_name(pg.get_result().da_method_used) << '\n';
    //! [prior-groups]

    doc.begin("greedy");
    //! [greedy]
    TRexDAControl greedy_control;
    greedy_control.solver_type = TSolverType::TOMP;
    greedy_control.K = 10;
    greedy_control.da_method = DAMethod::BT;
    greedy_control.seed = 7;
    greedy_control.verbose = false;
    TRexDASelector greedy(X_map, y_map, greedy_control);
    greedy.select();
    print_indices("selected:", greedy.get_selected_indices());
    //! [greedy]


    doc.begin("mc");
    //! [mc]
    const int MC = 25;
    const char* names[] = {"T-Rex", "T-Rex+DA, BT", "T-Rex+DA, AR1"};
    double fdr[3] = {0.0, 0.0, 0.0}, tpr[3] = {0.0, 0.0, 0.0};
    for (int mc = 0; mc < MC; ++mc) {
        std::mt19937_64 gen_mc(static_cast<unsigned>(1000 + mc + 1));
        std::normal_distribution<double> normal_mc(0.0, 1.0);
        const auto draw_mc = [&] { return normal_mc(gen_mc); };
        Eigen::MatrixXd X_mc(n, p);
        X_mc.col(0) = Eigen::VectorXd::NullaryExpr(n, draw_mc);
        for (Eigen::Index j = 1; j < p; ++j) {
            X_mc.col(j) = rho * X_mc.col(j - 1)
                        + std::sqrt(1.0 - rho * rho) * Eigen::VectorXd::NullaryExpr(n, draw_mc);
        }
        Eigen::VectorXd y_mc = X_mc * beta + Eigen::VectorXd::NullaryExpr(n, draw_mc);
        Eigen::Map<Eigen::MatrixXd> X_mc_map(X_mc.data(), n, p);
        Eigen::Map<Eigen::VectorXd> y_mc_map(y_mc.data(), n);
        for (int k = 0; k < 3; ++k) {   // one selector after the other, each standardizes the design in place
            std::vector<std::size_t> sel;
            if (k == 0) {
                TRexControl control;
                control.K = 10;
                control.seed = mc + 1;
                control.verbose = false;
                TRexSelector s(X_mc_map, y_mc_map, control);
                s.select();
                sel = s.get_selected_indices();
            } else {
                TRexDAControl control;
                control.K = 10;
                control.da_method = k == 1 ? DAMethod::BT : DAMethod::AR1;
                control.seed = mc + 1;
                control.verbose = false;
                TRexDASelector s(X_mc_map, y_mc_map, control);
                s.select();
                sel = s.get_selected_indices();
            }
            const metrics::MetricsSummary m = metrics::summary(sel, true_support);
            fdr[k] += m.fdp / MC;
            tpr[k] += m.tpp / MC;
        }
    }
    std::cout << std::fixed << std::setprecision(3);
    for (int k = 0; k < 3; ++k) {
        std::cout << std::left << std::setw(15) << names[k] << std::right
                  << "FDR " << fdr[k] << "   TPR " << tpr[k] << '\n';
    }
    //! [mc]
    return 0;
}
