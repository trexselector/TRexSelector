// Example program of the guide page "Memory mapping". The regions between the
// //! [name] markers appear in the page, with the output they print next to them.
#include "doc_output.hpp"

//! [includes]
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <ml_methods/scaler_methods/z_score_scaler.hpp>
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

using trex::trex_selector_methods::ad::trex_core::TRexSelector;
using trex::trex_selector_methods::ad::trex_core::TRexControl;
using trex::tsolvers::ad::linear_model::lars_based::TSolverLARS;
using trex::ml_methods::scaler_methods::ZScoreScaler;
using trex::ml_methods::model_selection::ElasticNet;
using trex::utils::memmap::AccessMode;
using MappedMatrix = trex::utils::memmap::MemoryMappedMatrix<double>;
namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace fs = std::filesystem;
//! [includes]

//! [helpers]
// Break a long message into lines of at most `width` characters, at word boundaries
std::string wrap_lines(const std::string& text, std::size_t width = 90) {
    std::istringstream words(text);
    std::string word, line, out;
    while (words >> word) {
        if (!line.empty() && line.size() + 1 + word.size() > width) {
            out += line + '\n';
            line.clear();
        }
        line += (line.empty() ? "" : " ") + word;
    }
    return out + line;
}
//! [helpers]

namespace {

// The handles live inside this function, so their memory mappings are released before main()
// removes the folder that the function returns.
fs::path run(DocSections& doc) {
    doc.begin("create");
    //! [create]
    // A folder for the files of this page
    const fs::path workdir = fs::temp_directory_path() / "trex_guide_memory_mapping";
    fs::create_directories(workdir);

    std::mt19937_64 gen(5);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::Index n = 100, p = 200;
    Eigen::MatrixXd X = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    const std::string path = (workdir / "design.bin").string();

    // The constructor creates the file of n * p doubles, the Eigen::Map writes into it
    MappedMatrix mm(path, n, p, AccessMode::READ_WRITE);
    mm.get_map() = X;
    std::cout << mm.rows() << " x " << mm.cols() << '\n';
    std::cout << std::boolalpha
              << (fs::file_size(path) == static_cast<std::uintmax_t>(8 * n * p)) << '\n';
    //! [create]

    doc.begin("access");
    //! [access]
    auto view = mm.get_map();                        // an Eigen::Map of the file, no copy
    std::cout << std::fixed << std::setprecision(3) << view.block(0, 0, 2, 3) << '\n';
    std::cout << (view.block(0, 0, 2, 3) == X.block(0, 0, 2, 3)) << '\n';
    mm(0, 0) = 42.0;
    std::cout << mm(0, 0) << '\n';
    mm(0, 0) = X(0, 0);
    std::cout << (view - X).cwiseAbs().maxCoeff() << '\n';

    MappedMatrix ro(path, n, p, AccessMode::READ_ONLY);
    try {
        ro(0, 0) = 0.0;
    } catch (const std::logic_error& e) {
        std::cout << "error: " << e.what() << '\n';
    }
    //! [access]

    doc.begin("lifecycle");
    //! [lifecycle]
    // from_matrix() writes a matrix into a file and returns the handle, opened in READ_WRITE mode
    const std::string path_copy = (workdir / "copy.bin").string();
    auto copy = MappedMatrix::from_matrix(X, path_copy);
    const auto facts = copy.info();
    std::cout << facts.rows << " x " << facts.cols << ", " << facts.bytes << " bytes, open: "
              << facts.is_open << '\n';

    // create() gives a new file of zeros and refuses a file that exists
    const std::string path_zeros = (workdir / "zeros.bin").string();
    auto zeros = MappedMatrix::create(path_zeros, n, p);
    std::cout << zeros.get_map().cwiseAbs().maxCoeff() << '\n';
    try {
        MappedMatrix::create(path_zeros, n, p);
    } catch (const std::runtime_error&) {
        std::cout << "create() refused the file that exists\n";
    }

    // close() writes the pages back and releases the memory mapping, unlink() removes the file as well
    copy.close();
    std::cout << copy.is_open() << ' ' << fs::exists(path_copy) << '\n';
    std::cout << zeros.unlink() << ' ' << fs::exists(path_zeros) << '\n';
    //! [lifecycle]

    doc.begin("stream");
    //! [stream]
    const std::string path2 = (workdir / "streamed.bin").string();
    {
        std::ofstream out(path2, std::ios::binary);
        Eigen::VectorXd column(n);
        const auto bytes = static_cast<std::streamsize>(sizeof(double)) * n;
        for (Eigen::Index j = 0; j < p; ++j) {
            std::mt19937_64 gen_j(1000 + static_cast<unsigned>(j));
            std::normal_distribution<double> normal_j(0.0, 1.0);
            for (Eigen::Index i = 0; i < n; ++i) column[i] = normal_j(gen_j);
            out.write(reinterpret_cast<const char*>(column.data()), bytes);
        }
    }
    MappedMatrix big(path2, n, p, AccessMode::READ_WRITE);

    std::mt19937_64 gen_2(1002);
    std::normal_distribution<double> normal_2(0.0, 1.0);
    const auto draw_2 = [&] { return normal_2(gen_2); };
    Eigen::VectorXd column_2 = Eigen::VectorXd::NullaryExpr(n, draw_2);
    std::cout << (big.get_map().col(2) - column_2).cwiseAbs().maxCoeff() << '\n';
    //! [stream]

    doc.begin("blocks");
    //! [blocks]
    const std::string path3 = (workdir / "blocks.bin").string();
    auto blocks = MappedMatrix::create(path3, n, p);
    const Eigen::Index width = 50;
    for (Eigen::Index start = 0; start < p; start += width) {
        Eigen::MatrixXd block(n, width);
        for (Eigen::Index j = 0; j < width; ++j) {
            std::mt19937_64 gen_j(1000 + static_cast<unsigned>(start + j));
            std::normal_distribution<double> normal_j(0.0, 1.0);
            for (Eigen::Index i = 0; i < n; ++i) block(i, j) = normal_j(gen_j);
        }
        blocks.write_block(0, static_cast<std::size_t>(n), static_cast<std::size_t>(start),
                           static_cast<std::size_t>(width), block);
        blocks.release_residency();              // the pages of this block leave the memory
    }
    std::cout << (blocks.get_map() - big.get_map()).cwiseAbs().maxCoeff() << '\n';
    blocks.close();
    //! [blocks]

    doc.begin("select");
    //! [select]
    Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
    beta.head(4).setConstant(1.5);
    Eigen::VectorXd noise = Eigen::VectorXd::NullaryExpr(n, [&] { return normal(gen); });
    Eigen::VectorXd y = X * beta + noise;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);
    TRexControl control;
    control.K = 10;
    control.seed = 3;
    control.verbose = false;
    TRexSelector sel_mem(X_map, y_map, control);
    sel_mem.select();
    TRexSelector sel_map(view, y_map, control);   // the Eigen::Map of the file
    sel_map.select();
    std::cout << (sel_mem.get_selected_indices() == sel_map.get_selected_indices()) << '\n';
    std::cout << (view - X).cwiseAbs().maxCoeff() << '\n';   // restored up to rounding
    //! [select]

    doc.begin("readonly");
    //! [readonly]
    // The design the selector works on: centered columns of unit L2 norm and a centered y
    dn::NormalizedDesign pre = dn::normalize_design(X, y);
    const std::string path_pre = (workdir / "design_pre.bin").string();
    {
        MappedMatrix writer(path_pre, n, p, AccessMode::READ_WRITE);
        writer.get_map() = pre.X;
    }

    MappedMatrix pre_ro(path_pre, n, p, AccessMode::READ_ONLY);
    Eigen::Map<Eigen::VectorXd> y_pre_map(pre.y.data(), n);
    TRexControl none = control;
    none.scaling_mode = dn::ScalingMode::NONE;

    auto reader_view = pre_ro.get_map_for(dn::writes_design(none.scaling_mode));   // reads only
    TRexSelector sel_ro(reader_view, y_pre_map, none);
    sel_ro.select();
    std::cout << (sel_ro.get_selected_indices() == sel_mem.get_selected_indices()) << '\n';
    try {
        pre_ro.get_map_for(dn::writes_design(control.scaling_mode));   // L2 writes into the design
    } catch (const std::logic_error& e) {
        std::cout << wrap_lines(std::string("error: ") + e.what()) << '\n';
    }
    //! [readonly]

    doc.begin("solver");
    //! [solver]
    Eigen::MatrixXd D = Eigen::MatrixXd::NullaryExpr(n, p, [&] { return normal(gen); });
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), n, p);

    TSolverLARS s(view, D_map, y_map);
    s.execute_step(/*T_stop=*/2);
    for (std::size_t j : s.get_active_predictor_indices()) std::cout << j << ' ';
    std::cout << '\n';
    s.restore(view, D_map, y_map);

    ZScoreScaler z;
    z.fit_transform_inplace(view);
    std::cout << (std::abs(view.col(0).mean()) < 1e-12) << '\n';   // the file is centered
    z.inverse_transform_inplace(view);

    ElasticNet en(/*low_memory=*/true);
    en.fit(view, y, /*alpha=*/1.0, /*n_lambda=*/20);
    std::cout << en.get_coef().rows() << " x " << en.get_coef().cols() << '\n';
    //! [solver]
    return workdir;
}

}  // namespace

int main() {
    DocSections doc("memory_mapping", DOC_OUTPUT_DIR);
    const fs::path workdir = run(doc);
    fs::remove_all(workdir);
    return 0;
}
