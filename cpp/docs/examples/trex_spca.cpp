// Example program of the guide page "T-Rex+SPCA". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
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

#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>

using trex::trex_selector_methods::ad::trex_spca::SPCAMode;
using trex::trex_selector_methods::ad::trex_spca::TRexSPCASelector;
using trex::trex_selector_methods::ad::trex_spca::TRexSPCAControl;
//! [includes]

//! [helpers]
void print_active_sets(const std::vector<std::vector<Eigen::Index>>& sets) {
    for (std::size_t m = 0; m < sets.size(); ++m) {
        std::cout << "component " << m + 1 << ":";
        for (Eigen::Index j : sets[m]) std::cout << ' ' << j;
        std::cout << '\n';
    }
}
//! [helpers]

int main() {
    DocSections doc("trex_spca", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(77);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 200, p = 60;

    Eigen::MatrixXd Z_true = Eigen::MatrixXd::NullaryExpr(n, 2, [&] { return normal(gen); });
    Eigen::MatrixXd V_true = Eigen::MatrixXd::Zero(p, 2);
    V_true.col(0).segment(0, 10).setConstant(1.0 / std::sqrt(10.0));
    V_true.col(1).segment(30, 10).setConstant(1.0 / std::sqrt(10.0));
    Eigen::MatrixXd noise = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::MatrixXd X = 6.0 * Z_true.col(0) * V_true.col(0).transpose()
                      + 3.0 * Z_true.col(1) * V_true.col(1).transpose() + noise;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    //! [data]

    doc.begin("corr");
    //! [corr]
    // Absolute correlations of the columns, the data of the figure below
    const Eigen::MatrixXd Xc = X.rowwise() - X.colwise().mean();
    const Eigen::VectorXd norms = Xc.colwise().norm().transpose();
    const Eigen::MatrixXd corr = (Xc.transpose() * Xc).cwiseQuotient(norms * norms.transpose()).cwiseAbs();
    std::ofstream corr_csv(std::string(DOC_OUTPUT_DIR) + "/trex_spca.figure_corr.csv");
    corr_csv << corr.format(Eigen::IOFormat(Eigen::FullPrecision, Eigen::DontAlignCols, ",", "\n")) << '\n';
    //! [corr]
    std::ofstream corr_meta(std::string(DOC_OUTPUT_DIR) + "/trex_spca.figure_corr.meta.txt");
    corr_meta << "active";
    for (Eigen::Index j = 0; j < p; ++j) {
        if (j < 10 || (j >= 30 && j < 40)) corr_meta << ' ' << j;
    }
    corr_meta << '\n';

    doc.begin("run");
    //! [run]
    TRexSPCAControl spca_control;   // loading assembly, elastic net of each component, random experiments
    spca_control.M = 2;             // two sparse components (the default)
    spca_control.K = 10;
    spca_control.seed = 9;
    TRexSPCASelector spca(X_map, spca_control);
    const auto& res = spca.select();
    print_active_sets(res.active_sets);
    //! [run]

    doc.begin("fields");
    //! [fields]
    std::cout << "Z: " << res.Z.rows() << " x " << res.Z.cols() << '\n';
    std::cout << "V: " << res.V.rows() << " x " << res.V.cols() << '\n';
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "adjusted_explained_variance:   " << res.adjusted_explained_variance.transpose() << '\n';
    std::cout << "cumulative_explained_variance: " << res.cumulative_explained_variance.transpose() << '\n';
    //! [fields]

    doc.begin("loadings");
    //! [loadings]
    for (Eigen::Index m = 0; m < 2; ++m) {
        std::cout << "loading " << m + 1 << ", non-zero at:";
        for (Eigen::Index j = 0; j < p; ++j) {
            if (res.V(j, m) != 0.0) std::cout << ' ' << j;
        }
        const double on_support = res.V.col(m).segment(m == 0 ? 0 : 30, 10).squaredNorm();
        std::cout << "\n   squared norm on the true support: " << on_support << '\n';
    }
    std::ofstream v_csv(std::string(DOC_OUTPUT_DIR) + "/trex_spca.figure_loadings.csv");
    for (Eigen::Index j = 0; j < p; ++j) {   // the data of the figure: variable, loading 1, loading 2
        v_csv << j << ',' << res.V(j, 0) << ',' << res.V(j, 1) << '\n';
    }
    //! [loadings]

    doc.begin("thresholded");
    //! [thresholded]
    TRexSPCAControl thr_control = spca_control;
    thr_control.spca_mode = SPCAMode::THRESHOLDED;

    thr_control.seed = 9;
    TRexSPCASelector thr(X_map, thr_control);
    const auto& thr_res = thr.select();
    for (Eigen::Index m = 0; m < 2; ++m) {
        std::cout << "loading " << m + 1 << ", non-zero at:";
        for (Eigen::Index j = 0; j < p; ++j) {
            if (thr_res.V(j, m) != 0.0) std::cout << ' ' << j;
        }
        std::cout << '\n';
    }
    std::cout << "cumulative_explained_variance: " << thr_res.cumulative_explained_variance.transpose() << '\n';
    //! [thresholded]

    return 0;
}
