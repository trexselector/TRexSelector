// Example program of the guide page "The T-solvers". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

#include <fstream>   // the data of the figure, written outside the regions of the page

//! [includes]
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <tsolvers/ad/linear_model/afs_based.hpp>
#include <tsolvers/ad/linear_model/lars_based.hpp>
#include <tsolvers/ad/linear_model/omp_based.hpp>

using trex::ml_methods::scaler_methods::LpNormScaler;
using trex::tsolvers::ad::TSolverOptions;
namespace lars = trex::tsolvers::ad::linear_model::lars_based;
namespace omp = trex::tsolvers::ad::linear_model::omp_based;
namespace afs = trex::tsolvers::ad::linear_model::afs_based;
//! [includes]

//! [helpers]
void print_indices(const char* label, const std::vector<std::size_t>& indices) {
    std::cout << label;
    for (std::size_t j : indices) std::cout << ' ' << j;
    std::cout << '\n';
}

// Constructs a reader of the given solver type, walks its path to three dummies and prints
// the number of steps and the active predictors.
template <class Solver, class... Args>
void run_reader(const char* name, Args&... args) {
    Solver solver(args...);
    solver.execute_step(3);
    std::cout << std::left << std::setw(11) << name << std::setw(6) << solver.get_num_steps();
    print_indices(" ", solver.get_active_predictor_indices());
}
//! [helpers]

// Writes a snapshot of a path for the figure of the documentation build: the dense coefficients,
// one row per step with the all-zero start first, and the code of the variable that enters at
// each step of the snapshot.
void write_snapshot(const trex::tsolvers::ad::SparseBetaPath& path,
                    const std::vector<std::vector<int>>& actions, const std::string& tag) {
    const Eigen::MatrixXd dense = path.dense();   // (p + L) x (steps + 1)
    const std::string base = std::string(DOC_OUTPUT_DIR) + "/tsolvers.figure_" + tag;
    std::ofstream csv(base + ".csv");
    for (Eigen::Index s = 0; s < dense.cols(); ++s) {
        for (Eigen::Index j = 0; j < dense.rows(); ++j) csv << (j ? "," : "") << dense(j, s);
        csv << '\n';
    }
    std::ofstream codes(base + ".actions.txt");
    for (std::size_t s = 0; s + 1 < path.steps.size(); ++s) codes << actions[s].front() << '\n';
}

int main() {
    DocSections doc("tsolvers", DOC_OUTPUT_DIR);

    doc.begin("data");
    //! [data]
    std::mt19937_64 gen(31);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 100, p = 50, L = 50;
    const std::vector<std::size_t> true_support = {1, 8, 16, 32};

    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    beta[1] = 2.0;
    beta[8] = -2.0;
    beta[16] = 1.5;
    beta[32] = -1.5;
    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::MatrixXd D = Eigen::MatrixXd::NullaryExpr(n, L, [&] { return normal(gen); });
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    Eigen::VectorXd y = X * beta + noise;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    //! [data]

    doc.begin("path");
    //! [path]
    lars::TSolverLARS solver(X_map, D_map, y_map);
    solver.execute_step(/*T_stop=*/3);
    std::cout << "steps:             " << solver.get_num_steps() << '\n';
    print_indices("active predictors:", solver.get_active_predictor_indices());
    print_indices("active dummies:   ", solver.get_active_dummy_indices());
    //! [path]

    doc.begin("actives");
    //! [actives]
    print_indices("actives:          ", solver.get_actives());
    std::cout << "dummy start index: " << solver.get_dummy_start_index() << '\n';
    std::cout << "first actions:    ";
    const auto& actions = solver.get_actions();   // one list of signed codes per step
    for (std::size_t s = 0; s < 4 && s < actions.size(); ++s) {
        for (int code : actions[s]) std::cout << ' ' << code;
    }
    std::cout << '\n';
    //! [actives]

    doc.begin("beta");
    //! [beta]
    const auto path = solver.get_beta_path();
    std::cout << "beta path: " << path.steps.size() << " entries (the all-zero start and one per step) of "
              << path.p_total << " coefficients\n";
    const Eigen::VectorXd beta_hat = solver.get_beta();   // the last step
    std::cout << std::fixed << std::setprecision(3) << "beta on the support:";
    for (std::size_t j : true_support) {
        std::cout << ' ' << beta_hat[static_cast<Eigen::Index>(j)];
    }
    std::cout << '\n';

    const std::vector<double>& lam = solver.get_lambda();   // one value per step
    const std::size_t k = lam.size();   // the other diagnostics start at the all-zero step
    const auto rss = solver.get_rss(), r2 = solver.get_r2(), cp = solver.get_cp();
    const auto dof = solver.get_dof();
    const auto tail = [k](const auto& v, std::size_t s) {
        return v[v.size() - k + s];
    };
    std::cout << "lambda, rss, r2, cp, dof per step:\n";
    for (std::size_t s = 0; s < 5 && s < k; ++s) {
        std::cout << lam[s] << "  " << tail(rss, s) << "  " << tail(r2, s) << "  "
                  << tail(cp, s) << "  " << tail(dof, s) << '\n';
    }
    solver.restore(X_map, D_map, y_map);   // give X and D back before the next solver
    //! [beta]

    doc.begin("figure");
    //! [figure]
    lars::TSolverLARS s(X_map, D_map, y_map);
    s.execute_step(/*T_stop=*/1);
    const auto first = s.get_beta_path();    // the snapshot at T_stop = 1
    s.execute_step(/*T_stop=*/3);
    const auto second = s.get_beta_path();   // the path continued to T_stop = 3
    s.restore(X_map, D_map, y_map);
    std::cout << "steps of the snapshot: " << first.steps.size() - 1
              << ", after the continuation: " << second.steps.size() - 1 << '\n';
    //! [figure]

    // The two snapshots and the data of the page for the figure of the documentation build
    write_snapshot(first, s.get_actions(), "T1");
    write_snapshot(second, s.get_actions(), "T3");
    std::ofstream meta(std::string(DOC_OUTPUT_DIR) + "/tsolvers.figure.meta.txt");
    meta << "p " << p << "\ntrue_support";
    for (std::size_t j : true_support) meta << ' ' << j;
    meta << '\n';

    doc.begin("options");
    //! [options]
    lars::TSolverENET en(X_map, D_map, y_map, TSolverOptions{.lambda2 = 0.5});
    en.execute_step(3);
    print_indices("active predictors:", en.get_active_predictor_indices());
    en.restore(X_map, D_map, y_map);
    //! [options]

    doc.begin("writers");
    //! [writers]
    const Eigen::MatrixXd X_before = X;
    const auto max_diff = [&] { return (X - X_before).cwiseAbs().maxCoeff(); };

    lars::TSolverLASSO w(X_map, D_map, y_map);
    std::cout << std::scientific << std::setprecision(2);
    std::cout << "the scaled columns:      " << max_diff() << '\n';
    w.restore(X_map, D_map, y_map);
    std::cout << "restored up to rounding: " << max_diff() << '\n';
    //! [writers]

    doc.begin("readers");
    //! [readers]
    LpNormScaler sx(LpNormScaler::NormType::L2, /*center=*/true);
    sx.fit_transform_inplace(X_map);
    LpNormScaler sd(LpNormScaler::NormType::L2, /*center=*/true);
    sd.fit_transform_inplace(D_map);
    Eigen::VectorXd y_c = y.array() - y.mean();
    Eigen::Map<Eigen::VectorXd> yc_map(y_c.data(), n);

    TSolverOptions reader_opts{.normalize = false, .intercept = false, .precentered = true};
    //! [readers]

    doc.begin("families");
    //! [families]
    std::cout << std::left << std::setw(11) << "solver" << std::setw(6) << "steps"
              << "  predictors\n";
    run_reader<lars::TSolverLARS>("TLARS", X_map, D_map, yc_map, reader_opts);
    run_reader<lars::TSolverLASSO>("TLASSO", X_map, D_map, yc_map, reader_opts);
    run_reader<lars::TSolverStepwise>("TSTEPWISE", X_map, D_map, yc_map, reader_opts);
    run_reader<lars::TSolverStagewise>("TSTAGEWISE", X_map, D_map, yc_map, reader_opts);
    run_reader<lars::TSolverENET>("TENET", X_map, D_map, yc_map, reader_opts);
    run_reader<lars::TSolverENETAug>("TENETAug", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverOMP>("TOMP", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverOOLS>("TOOLS", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverGP>("TGP", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverACGP>("TACGP", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverMP>("TMP", X_map, D_map, yc_map, reader_opts);
    run_reader<omp::TSolverNCGMP>("TNCGMP", X_map, D_map, yc_map, reader_opts);
    run_reader<afs::TSolverAFS>("TAFS", X_map, D_map, yc_map, reader_opts);
    //! [families]

    doc.begin("structured");
    //! [structured]
    Eigen::VectorXi groups(p);
    for (Eigen::Index j = 0; j < p; ++j) groups[j] = static_cast<int>(j / 10);   // 5 groups
    Eigen::SparseMatrix<double> identity(p, p);
    identity.setIdentity();
    TSolverOptions structured_opts{.normalize = false, .intercept = false,
                                  .precentered = true, .lambda2 = 0.5};

    run_reader<lars::TSolverIENET>("TIENET", X_map, D_map, yc_map, groups, structured_opts);
    run_reader<lars::TSolverIENETAug>("TIENETAug", X_map, D_map, yc_map, groups, structured_opts);
    run_reader<lars::TSolverTIKNET>("TIKNET", X_map, D_map, yc_map, identity, structured_opts);
    //! [structured]

    doc.begin("save-load");
    //! [save-load]
    const auto work_dir = std::filesystem::temp_directory_path() / "trex_guide_tsolvers";
    std::filesystem::create_directories(work_dir);
    const std::string state_file = (work_dir / "tlars_state.bin").string();

    lars::TSolverLARS a(X_map, D_map, yc_map, reader_opts);
    a.execute_step(2);
    a.save(state_file);
    lars::TSolverLARS b = lars::TSolverLARS::load(state_file, X_map, D_map);
    std::cout << "steps after load: " << b.get_num_steps() << '\n';
    b.execute_step(4);
    lars::TSolverLARS fresh(X_map, D_map, yc_map, reader_opts);
    fresh.execute_step(4);
    std::cout << std::boolalpha << "same actives: " << (b.get_actives() == fresh.get_actives())
              << '\n';
    //! [save-load]

    doc.begin("memory");
    //! [memory]
    std::cout << "bytes held: " << a.get_memory_bytes() << '\n';
    //! [memory]

    doc.begin("cleanup");
    //! [cleanup]
    std::filesystem::remove_all(work_dir);
    //! [cleanup]

    return 0;
}
