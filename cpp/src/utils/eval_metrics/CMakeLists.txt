# src/utils/eval_metrics/CMakeLists.txt
# ==================================================================================
# CMake configuration for the eval_metrics utility module
#
# This module provides the console diagnostics. The metrics themselves are in
# src/metrics/, and their three old headers forward to it.
# ==================================================================================


# ==================================================================================
# 1. Append Header Files (.hpp - public)
# ==================================================================================
target_sources(trex_utils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
        ${CMAKE_CURRENT_LIST_DIR}/utils_eval_cdiagnostics.hpp
        # old include paths, forwarding headers for one release
        ${CMAKE_CURRENT_LIST_DIR}/utils_eval_composites.hpp
        ${CMAKE_CURRENT_LIST_DIR}/utils_eval_counts.hpp
        ${CMAKE_CURRENT_LIST_DIR}/utils_eval_rates.hpp
)
# ==================================================================================
