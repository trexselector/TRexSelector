// ==============================================================================
// pickle_support.hpp - Pickling of the result and record classes
// ==============================================================================
#ifndef TREX_PYTHON_PICKLE_SUPPORT_HPP
#define TREX_PYTHON_PICKLE_SUPPORT_HPP
// ==============================================================================
/**
 * @file pickle_support.hpp
 *
 * @brief Makes a bound result or record class picklable from the list of its fields.
 *
 * @details A result of a selector is a plain structure of numbers, vectors and matrices. Its pickled state
 *  is the tuple of its fields, so a result comes back from a worker process and survives a file.
 */
// ==============================================================================

// std includes
#include <cstddef>
#include <stdexcept>
#include <type_traits>

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

// TRex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// ==============================================================================

/** @brief The fields of TRexResult, with which the state of every derived result starts. */
#define TREX_PY_RESULT_MEMBERS \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::selected_var, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::selected_indices, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::v_thresh, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::R_mat, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::T_stop, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::T_star, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::num_dummies, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::dummy_multiplier_L, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::FDP_hat_mat, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::Phi_mat, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::Phi_prime, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::voting_grid, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::mean_FDP_hat, \
    &trex::trex_selector_methods::ad::trex_core::TRexResult::sd_FDP_hat

namespace trex_py {

/**
 * @brief The pickling of a structure whose state is the tuple of the given fields.
 * @tparam T The bound structure, which has a default constructor.
 * @param members Pointers to the fields of T or of a base of T, in the order of the state.
 * @return The object that `.def()` of the class takes.
 * @throws std::runtime_error at unpickling for a state with another number of fields.
 */
template <class T, class... Members>
auto pickle_of(Members... members) {
    return pybind11::pickle(
        [members...](const T& self) {
            // Copies: the state must not refer to the memory of the object
            return pybind11::make_tuple<pybind11::return_value_policy::copy>(self.*members...);
        },
        [members...](const pybind11::tuple& state) {
            if (state.size() != sizeof...(Members)) {
                throw std::runtime_error(
                    "trexselector: the pickled state holds another number of fields than this version has. "
                    "Unpickle a result with the version that pickled it.");
            }
            T value;
            std::size_t i = 0;
            ((value.*members = state[i++].template cast<std::decay_t<decltype(value.*members)>>()), ...);
            return value;
        });
}

} // namespace trex_py

#endif /* TREX_PYTHON_PICKLE_SUPPORT_HPP */
