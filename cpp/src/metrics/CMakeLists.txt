# src/metrics/CMakeLists.txt
# ==================================================================================
# CMake configuration for the metrics module.
#
# The metrics that evaluate a selection against the true support (FDP, TPP,
# precision, recall, F1 and the counts), in the namespace trex::metrics.
# The module is one header without a source file. It joins the header file set of
# trex_utils, the foundational target that every other target links.
# ==================================================================================


# ==================================================================================
# 1. Append Header Files (.hpp - public)
# ==================================================================================
target_sources(trex_utils PUBLIC
    FILE_SET HEADERS
    BASE_DIRS ${PROJECT_SOURCE_DIR}/src
    FILES
        ${CMAKE_CURRENT_LIST_DIR}/metrics.hpp
)
# ==================================================================================
