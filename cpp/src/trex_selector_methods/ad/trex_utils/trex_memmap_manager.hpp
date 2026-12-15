// ==========================================================================
// trex_memmap_manager.hpp
// ==========================================================================
#ifndef TREX_SELECTOR_METHODS_UTILS_MEMMAP_MANAGER_HPP
#define TREX_SELECTOR_METHODS_UTILS_MEMMAP_MANAGER_HPP
// ==========================================================================
/**
 * @file trex_memmap_manager.hpp
 *
 * @brief RAII manager for memory-mapped matrices in the T-Rex Selector.
 * Engineered to integrate with TempDirManager and MemoryMappedMatrix.
 */
// ==========================================================================

// std includes
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <filesystem>

// trex_selector_methods includes
#include <trex_selector_methods/ad/trex_utils/trex_temp_dir_manager.hpp>

// utils includes
#include <utils/checked_arith.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>

// =========================================================================

namespace trex::trex_selector_methods::ad::utils::memmap_manager {

namespace mm = trex::utils::memmap;
namespace txfs = trex::trex_selector_methods::ad::utils::filesystem;

// =========================================================================

class MemmapManager {
private:
    // --- Configuration State ---
    /** @brief Number of rows in the matrix. */
    std::size_t n_{0};
    /** @brief Maximum number of dummy columns. */
    std::size_t max_dummies_{0};
    /** @brief Number of experiments (K). */
    std::size_t K_{0};
    /** @brief Flag indicating whether the memory-mapped files are shared across experiments. */
    bool shared_{false};
    /** @brief Verbosity flag for debug printing. */
    [[maybe_unused]] bool verbose_{false};

    // --- Execution State ---
    /** @brief Path to the temporary directory for memory-mapped files. */
    std::string temp_dir_{};
    /** @brief Flag indicating whether the manager has been initialized. */
    bool initialized_{false};

    // Use unique_ptr so we can dynamically initialize the files after directory creation
    std::vector<std::unique_ptr<mm::MemoryMappedMatrix<double>>> D_memmaps_;

public:
    /** @brief Default constructor */
    MemmapManager() = default;

    /**
     * @brief Parameterized constructor expected by TRexSelector.
     *
     * @param n Number of rows in the matrix.
     * @param max_dummies Maximum number of dummy columns.
     * @param K Number of experiments (K).
     * @param shared Whether to use a single shared file (true) or one per experiment (false).
     * @param verbose Verbosity flag for debug printing.
     */
    MemmapManager(std::size_t n, std::size_t max_dummies, std::size_t K, bool shared, bool verbose)
        : n_(n), max_dummies_(max_dummies), K_(K), shared_(shared), verbose_(verbose)
    {
        // Pre-allocate the vector capacity
        std::size_t num_files = shared_ ? 1 : K_;
        D_memmaps_.reserve(num_files);
    }

    /** @brief RAII destructor — delegates to non-throwing cleanup. */
    ~MemmapManager() noexcept {
        internal_cleanup(false);
    }

    // =========================================================================
    // Core API
    // =========================================================================

    /** @brief Check if the manager has been initialized */
    bool is_initialized() const { return initialized_; }

    /** @brief Get the number of currently mapped files */
    std::size_t num_files() const { return D_memmaps_.size(); }

    /** @brief Returns the path to the current temporary directory. */
    const std::string& get_temp_dir() const { return temp_dir_; }

    /**
     * @brief Bytes the dummy files may occupy at most: every file filled up to
     *        the dummy cap (n x max_dummies doubles per file).
     */
    std::size_t required_bytes() const {
        namespace ca = trex::utils::checked_arith;
        const std::size_t num_files = shared_ ? 1 : K_;
        return ca::checked_mul(ca::checked_bytes(n_, max_dummies_, sizeof(double), "MemmapManager"),
                               num_files, "MemmapManager");
    }

    /**
     * @brief Creates the temp directory and instantiates the MemoryMappedMatrix objects.
     *
     * @throws std::runtime_error if the temp volume cannot hold the dummy files
     *         at the dummy cap (checked before anything is created).
     */
    void initialize() {
        if (initialized_) return;

        // 1. Create a safe temporary directory once the worst case fits on its volume
        std::size_t num_files = shared_ ? 1 : K_;
        temp_dir_ = txfs::TempDirManager::create(
            "trex_memmap_", required_bytes(),
            "T-Rex selector (memory-mapped dummies): the memory-mapped dummy matrices (" + std::to_string(num_files) +
                " file(s) of " + std::to_string(n_) + " x " + std::to_string(max_dummies_) +
                " doubles at the dummy cap)",
            std::string("Free disk space, point the temporary directory to a larger volume (") +
                trex::utils::temp_dir_setter_names + "), or lower max_dummy_multiplier or K.");

        // 2. Initialize memory-mapped files on disk
        namespace fs = std::filesystem;

        // A file that fails leaves no directory behind: the files made so far go with it
        try {
            for (std::size_t i = 0; i < num_files; ++i) {
                fs::path file_path = fs::path(temp_dir_) / ("D_" + std::to_string(i) + ".bin");

                // Instantiate the matrix in ReadWrite mode so it can be populated
                D_memmaps_.push_back(std::make_unique<mm::MemoryMappedMatrix<double>>(
                    file_path.string(), n_, max_dummies_,
                    mm::AccessMode::READ_WRITE
                ));
            }
        } catch (...) {
            internal_cleanup(false);
            throw;
        }

        initialized_ = true;
    }

    /**
     * @brief Fetches an Eigen::Map view for experiment k, subsetted to num_dummies columns.
     *
     * @details Returns a true Eigen::Map (not a Block expression) over the first
     *          num_dummies columns.  This is valid because the underlying storage is
     *          column-major, so those columns are contiguous in memory.  Callers can
     *          pass the result by non-const lvalue reference to dispatch_for_experiment
     *          and write_dummies_to_map.
     *
     * @param k           Index of the experiment (0-based; maps to file 0 if shared).
     * @param num_dummies Number of dummy columns to include in the map (must be <= max_dummies_).
     *
     * @return Eigen::Map over the first num_dummies columns of the k-th memory-mapped file.
     *
     * @throws std::out_of_range if idx is out of range or the matrix is uninitialized.
     */
    Eigen::Map<Eigen::MatrixXd> get_D_map(std::size_t k, std::size_t num_dummies) {
        std::size_t idx = shared_ ? 0 : k;

        if (idx >= D_memmaps_.size() || !D_memmaps_[idx]) {
            throw std::out_of_range(
                "T-Rex selector (memory-mapped dummies): the index of a dummy matrix must be below " +
                std::to_string(D_memmaps_.size()) + " and its file initialized. Got: " + std::to_string(idx));
        }

        return Eigen::Map<Eigen::MatrixXd>(
            D_memmaps_[idx]->get_map().data(),
            static_cast<Eigen::Index>(n_),
            static_cast<Eigen::Index>(num_dummies)
        );
    }

    /**
     * @brief Flush experiment k's D region to disk and drop its residency.
     *
     * @details Written dummy pages of a read-write mapping stay dirty in the
     * process footprint until the pager cleans them; with K per-experiment
     * files this accumulates K full D matrices of resident memory per
     * selector run (e.g. ~75 GiB at n=5000, p=100000, K=20 — enough for a
     * jetsam kill). Calling this after an experiment's solver has finished
     * bounds the resident dummy memory to roughly one experiment's D. The
     * mapping stays valid; later T-steps refault the data from disk.
     *
     * @param k Index of the experiment (maps to file 0 if shared).
     */
    void release_residency(std::size_t k) {
        std::size_t idx = shared_ ? 0 : k;
        if (idx >= D_memmaps_.size() || !D_memmaps_[idx]) {
            throw std::out_of_range(
                "T-Rex selector (memory-mapped dummies): the index of a dummy matrix must be below " +
                std::to_string(D_memmaps_.size()) + " and its file initialized. Got: " + std::to_string(idx));
        }
        D_memmaps_[idx]->release_residency();
    }

    /**
     * @brief Release all memory-mapped files and remove the temporary directory.
     *
     * @throws std::runtime_error on filesystem errors.
     */
    void cleanup() {
        internal_cleanup(true);
    }

private:
    /**
     * @brief Unified cleanup logic. Unmaps memory before deleting the directory.
     *
     * @param throw_on_error If true, exceptions during cleanup will be propagated.
     */
    void internal_cleanup(bool throw_on_error) {
        // 1. Release file handles (unmaps memory via MemoryMappedMatrix destructors)
        D_memmaps_.clear();

        // 2. Delegate folder deletion to the shared TempDirManager (the directory is owned from create() on)
        if (!temp_dir_.empty()) {
            txfs::TempDirManager::remove(temp_dir_, throw_on_error);
        }

        temp_dir_.clear();
        initialized_ = false;
    }
// =========================================================================
};

// =========================================================================
} /* End of namespace trex::trex_selector_methods::ad::utils::memmap_manager */
// =========================================================================
#endif /* End of TREX_SELECTOR_METHODS_UTILS_MEMMAP_MANAGER_HPP */
