// ============================================================================
// buffer_registry.hpp
// ============================================================================
#ifndef TSOLVERS_AD_SOLVER_UTILS_BUFFER_REGISTRY_HPP
#define TSOLVERS_AD_SOLVER_UTILS_BUFFER_REGISTRY_HPP
// ============================================================================
/**
 * @file buffer_registry.hpp
 *
 * @brief The registry of buffers preprocessed in place, under the name of the
 *        T-solvers. It lives in utils/buffer_registry.hpp, so the ML methods
 *        reach it as well; this header gives its names in this namespace.
 */
// ============================================================================

#include <utils/buffer_registry.hpp>

// ============================================================================

namespace trex::tsolvers::ad::solver_utils::buffer_registry {

using ::trex::utils::buffer_registry::BufferClaim;
using ::trex::utils::buffer_registry::claim_or_throw;
using ::trex::utils::buffer_registry::is_claimed;
using ::trex::utils::buffer_registry::release;

} // namespace trex::tsolvers::ad::solver_utils::buffer_registry

// ============================================================================
#endif /* TSOLVERS_AD_SOLVER_UTILS_BUFFER_REGISTRY_HPP */
