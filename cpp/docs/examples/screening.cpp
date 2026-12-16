// Example program of the guide page "Screening". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_biobank_screening/trex_biobank_screening.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>
#include <metrics/metrics.hpp>

using trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningSelector;
using trex::trex_selector_methods::ad::trex_biobank_screening::TRexBiobankScreeningControl;
using trex::trex_selector_methods::ad::trex_screening::TRexScreeningControl;
using trex::trex_selector_methods::ad::trex_screening::ScreeningMethod;
using trex::trex_selector_methods::ad::trex_screening::TRexScreeningSelector;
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
    DocSections doc("screening", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(2024);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 100, p = 300;
    const std::vector<std::size_t> true_support = {2, 49, 119, 199, 279};

    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    for (std::size_t j : true_support) beta[static_cast<Eigen::Index>(j)] = 2.0;
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    Eigen::VectorXd y = X * beta + noise;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    //! [data]

    doc.begin("screen");
    //! [screen]
    TRexScreeningControl control;
    control.K = 20;

    control.seed = 3;
    control.verbose = false;
    TRexScreeningSelector scr(X_map, y_map, control);
    scr.select();
    const auto& res = scr.get_result();
    std::cout << std::setprecision(3);
    print_indices("selected:     ", scr.get_selected_indices());
    std::cout << "estimated FDR: " << res.estimated_FDR << '\n';
    std::cout << "FDP: " << metrics::fdp(scr.get_selected_indices(), true_support) << '\n';
    std::cout << "TPP: " << metrics::tpp(scr.get_selected_indices(), true_support) << '\n';
    //! [screen]

    doc.begin("mats");
    //! [mats]
    std::cout << "avg_beta:    " << res.avg_beta.size() << '\n';
    std::cout << "dummy_betas: " << res.dummy_betas.size() << '\n';
    //! [mats]

    doc.begin("boot");
    //! [boot]
    TRexScreeningControl boot_control = control;
    boot_control.use_bootstrap_ci = true;
    boot_control.R_boot = 200;

    boot_control.seed = 3;
    boot_control.verbose = false;
    TRexScreeningSelector boot(X_map, y_map, boot_control);
    boot.select();
    const auto& boot_res = boot.get_result();
    std::cout << std::boolalpha << std::setprecision(3);
    std::cout << "bootstrap_used:   " << boot_res.bootstrap_used << '\n';
    std::cout << "confidence_level: " << boot_res.confidence_level << '\n';
    std::cout << "estimated FDR:    " << boot_res.estimated_FDR << '\n';
    print_indices("selected:        ", boot.get_selected_indices());
    //! [boot]

    doc.begin("da");
    //! [da]
    TRexScreeningControl ar_control = control;
    ar_control.screening_method = ScreeningMethod::TREX_DA_AR1;

    ar_control.seed = 3;
    ar_control.verbose = false;
    TRexScreeningSelector ar(X_map, y_map, ar_control);
    ar.select();
    std::cout << std::fixed << std::setprecision(3) << "estimated correlation: "
              << ar.get_result().corr_coef_used << '\n';
    //! [da]

    doc.begin("biobank");
    //! [biobank]
    const auto draw = [&] { return normal(gen); };
    Eigen::MatrixXd Y(n, 3);
    Y.col(0) = y;
    Y.col(1) = X * (0.5 * beta) + Eigen::VectorXd::NullaryExpr(n, draw);
    Y.col(2) = Eigen::VectorXd::NullaryExpr(n, draw);
    const std::vector<std::string> phenotypes = {"strong", "weak", "null"};
    Eigen::Map<Eigen::MatrixXd> Y_map(Y.data(), n, 3);

    TRexBiobankScreeningControl biobank_screening_control;
    biobank_screening_control.K = 20;   // the base settings and the screening settings are its fields
    biobank_screening_control.lower_bound_FDR = 0.05;
    biobank_screening_control.upper_bound_FDR = 0.15;
    biobank_screening_control.tFDR = 0.1;   // the target of the fallback T-Rex selector
    biobank_screening_control.seed = 3;     // phenotype i runs with seed + i

    TRexBiobankScreeningSelector bio(X_map, Y_map, biobank_screening_control);
    const std::vector records = bio.select();
    std::cout << "records: " << records.size() << '\n';
    //! [biobank]

    doc.begin("records");
    //! [records]
    std::cout << std::fixed << std::setprecision(3);
    std::cout << std::left << std::setw(10) << "phenotype" << std::setw(9) << "selected"
              << std::setw(15) << "estimated_FDR" << std::setw(28) << "method"
              << "fallback" << '\n';
    for (const auto& r : records) {
        std::cout << std::left << std::setw(10) << phenotypes[r.phenotype_index]
                  << std::setw(9) << r.selected_indices.size()
                  << std::setw(15) << r.estimated_FDR
                  << std::setw(28) << r.method_used
                  << (r.fallback_used ? "true" : "false") << '\n';
    }
    print_indices("selected for 'strong':", records[0].selected_indices);
    //! [records]

    return 0;
}
