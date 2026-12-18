// Example program of the guide page "The T-Rex selector". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <utils/datageneration/utils_dummygen.hpp>
#include <metrics/metrics.hpp>

using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::trex_selector_methods::ad::trex_core::LLoopStrategy;
using trex::trex_selector_methods::ad::utils::data_normalizer::ScalingMode;
namespace data_normalizer = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace dummygen = trex::utils::datageneration::dummygen;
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
    DocSections doc("trex_selector", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(123);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 100, p = 150;

    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    beta.head(5).setOnes();
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    Eigen::VectorXd y = X * beta + noise;
    const std::vector<std::size_t> true_support = {0, 1, 2, 3, 4};
    //! [data]

    doc.begin("corr");
    //! [corr]
    // Absolute correlations of the columns, the data of the figure below
    const Eigen::MatrixXd Xc = X.leftCols(60).rowwise() - X.leftCols(60).colwise().mean();
    const Eigen::VectorXd norms = Xc.colwise().norm().transpose();
    const Eigen::MatrixXd corr = (Xc.transpose() * Xc).cwiseQuotient(norms * norms.transpose()).cwiseAbs();
    //! [corr]
    std::ofstream corr_csv(std::string(DOC_OUTPUT_DIR) + "/trex_selector.figure_corr.csv");
    corr_csv << corr.format(Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, ",", "\n")) << '\n';
    std::ofstream corr_meta(std::string(DOC_OUTPUT_DIR) + "/trex_selector.figure_corr.meta.txt");
    corr_meta << "active";
    for (std::size_t j : true_support) corr_meta << ' ' << j;
    corr_meta << '\n';

    doc.begin("run");
    //! [run]
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);

    TRexControl sel_control;
    sel_control.seed = 42;
    sel_control.verbose = false;
    TRexSelector sel(X_map, y_map, sel_control);
    sel.select();
    print_indices("selected:", sel.get_selected_indices());
    //! [run]

    doc.begin("result-fields");
    //! [result-fields]
    std::cout << "T_stop:   " << sel.get_T_stop() << '\n';
    std::cout << "T_star:   " << sel.get_T_star() << '\n';
    std::cout << "L/p:      " << sel.get_dummy_multiplier_L() << '\n';
    std::cout << "v_thresh: " << sel.get_v_thresh() << '\n';
    std::cout << "mean_FDP_hat: " << sel.get_mean_FDP_hat() << ", sd_FDP_hat: " << sel.get_sd_FDP_hat() << '\n';
    std::cout << std::setprecision(2) << "voting grid: " << sel.get_voting_grid().transpose() << '\n';
    //! [result-fields]

    doc.begin("matrices");
    //! [matrices]
    const Eigen::MatrixXd& fdp_hat = sel.get_FDP_hat_mat();   // stopping times x voting levels
    const Eigen::MatrixXd& r_mat = sel.get_R_mat();          // selected variables per cell
    const Eigen::Index last = static_cast<Eigen::Index>(sel.get_T_stop()) - 1;   // row of T_stop
    const Eigen::Index star = static_cast<Eigen::Index>(sel.get_T_star()) - 1;   // row of the selection

    std::cout << "FDP_hat_mat: " << fdp_hat.rows() << " x " << fdp_hat.cols() << '\n';
    std::cout << "R_mat:       " << r_mat.rows() << " x " << r_mat.cols() << '\n';
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "FDP_hat, row of T_stop: " << fdp_hat.row(last) << '\n';
    if (star >= 0) {   // T_star is 0 when no cell is feasible
        std::cout << "FDP_hat, row of T_star: " << fdp_hat.row(star) << '\n';
        std::cout << std::setprecision(0);
        std::cout << "R_mat,   row of T_star: " << r_mat.row(star) << '\n';
    }
    //! [matrices]

    doc.begin("phi");
    //! [phi]
    const Eigen::VectorXd phi = sel.get_Phi_mat().row(star);   // the row of the selection
    //! [phi]
    std::ofstream phi_csv(std::string(DOC_OUTPUT_DIR) + "/trex_selector.figure_phi.csv");
    for (Eigen::Index j = 0; j < p; ++j) {   // the data of the figure: variable, phi, true
        phi_csv << j << ',' << phi[j] << ',' << (j < 5 ? 1 : 0) << '\n';
    }
    std::ofstream phi_meta(std::string(DOC_OUTPUT_DIR) + "/trex_selector.figure_phi.meta.txt");
    phi_meta << "v_thresh " << sel.get_v_thresh() << '\n';

    doc.begin("lloop");
    //! [lloop]
    struct Named { LLoopStrategy strategy; const char* name; };
    for (Named s : {Named{LLoopStrategy::HCONCAT, "HCONCAT"},
                    Named{LLoopStrategy::STANDARD, "STANDARD"},
                    Named{LLoopStrategy::SEEDED, "SEEDED"}}) {
        TRexControl control;
        control.lloop_strategy = s.strategy;
        control.K = 10;

        control.seed = 42;
        control.verbose = false;
        TRexSelector s_sel(X_map, y_map, control);
        s_sel.select();
        std::cout << std::left << std::setw(10) << s.name
                  << " L/p = " << s_sel.get_dummy_multiplier_L()
                  << "  T_stop = " << s_sel.get_T_stop() << "  selected:";
        for (std::size_t j : s_sel.get_selected_indices()) std::cout << ' ' << j;
        std::cout << '\n';
    }
    //! [lloop]

    doc.begin("dummies");
    //! [dummies]
    TRexControl t_control;
    t_control.dummy_distribution = dummygen::DummyDistribution::student_t(3.0);
    t_control.K = 10;

    t_control.seed = 42;
    t_control.verbose = false;
    TRexSelector t_sel(X_map, y_map, t_control);
    t_sel.select();
    print_indices("selected:", t_sel.get_selected_indices());
    //! [dummies]

    doc.begin("scaling");
    //! [scaling]
    std::cout << std::fixed << std::setprecision(4);   // four decimals, as R and Python round
    // The selector's own preprocessing on copies: centered unit-L2 columns, centered response
    data_normalizer::NormalizedDesign d = data_normalizer::normalize_design(X, y, ScalingMode::L2);
    std::cout << "first column means:  " << d.X.colwise().mean().head(3) << '\n';
    std::cout << "first column norms:  " << d.X.colwise().norm().head(3) << '\n';
    std::cout << "first column scales: " << d.params.X_scales.head(3).transpose() << '\n';
    Eigen::Map<Eigen::MatrixXd> Xn_map(d.X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> yn_map(d.y.data(), n);

    TRexControl n_control;
    n_control.scaling_mode = ScalingMode::NONE;
    n_control.precentered = true;   // the caller centered X and y
    n_control.seed = 42;
    n_control.verbose = false;
    TRexSelector n_sel(Xn_map, yn_map, n_control);
    n_sel.select();
    std::cout << std::boolalpha << "same selection as under L2: "
              << (n_sel.get_selected_indices() == sel.get_selected_indices()) << '\n';
    //! [scaling]

    doc.begin("inplace");
    //! [inplace]
    const Eigen::MatrixXd X_before = X;
    const auto max_diff = [&] { return (X - X_before).cwiseAbs().maxCoeff(); };

    TRexControl r_sel_control;
    r_sel_control.seed = 42;
    r_sel_control.verbose = false;
    TRexSelector r_sel(X_map, y_map, r_sel_control);
    std::cout << std::scientific << std::setprecision(2);
    std::cout << "max |X - X_before| after construction: " << max_diff() << '\n';
    r_sel.restore();
    std::cout << "max |X - X_before| after restore():    " << max_diff() << '\n';
    //! [inplace]

    doc.begin("mc");
    //! [mc]
    const std::vector<double> targets = {0.01, 0.05, 0.1, 0.2, 0.3};
    const int MC = 25;
    std::vector<double> fdr(targets.size(), 0.0), tpr(targets.size(), 0.0);   // means over the trials
    for (std::size_t t = 0; t < targets.size(); ++t) {
        for (int mc = 0; mc < MC; ++mc) {
            const int seed = 1000 * static_cast<int>(t + 1) + mc + 1;
            std::mt19937_64 gen_mc(static_cast<unsigned>(seed));
            std::normal_distribution<double> normal_mc(0.0, 1.0);
            const auto draw = [&] { return normal_mc(gen_mc); };
            Eigen::MatrixXd X_mc = Eigen::MatrixXd::NullaryExpr(n, p, draw);
            Eigen::VectorXd y_mc = X_mc * beta + Eigen::VectorXd::NullaryExpr(n, draw);
            Eigen::Map<Eigen::MatrixXd> X_mc_map(X_mc.data(), n, p);
            Eigen::Map<Eigen::VectorXd> y_mc_map(y_mc.data(), n);

            TRexControl control;
            control.K = 10;
            control.tFDR = targets[t];
            control.seed = seed;
            control.verbose = false;
            TRexSelector s(X_mc_map, y_mc_map, control);
            s.select();
            const metrics::MetricsSummary m = metrics::summary(s.get_selected_indices(), true_support);
            fdr[t] += m.fdp / MC;
            tpr[t] += m.tpp / MC;
        }
        std::cout << std::fixed << "tFDR " << std::setprecision(2) << targets[t]
                  << "   FDR " << std::setprecision(3) << fdr[t] << "   TPR " << tpr[t] << '\n';
    }
    //! [mc]
    std::ofstream mc_csv(std::string(DOC_OUTPUT_DIR) + "/trex_selector.figure_mc.csv");   // the data of Figure 5
    for (std::size_t t = 0; t < targets.size(); ++t) {
        mc_csv << targets[t] << ',' << fdr[t] << ',' << tpr[t] << '\n';
    }

    return 0;
}
