// =====================================================================================
// design_views.hpp - Zero-copy views of a NumPy design that is not writable
// =====================================================================================
#ifndef TREX_PYTHON_DESIGN_VIEWS_HPP
#define TREX_PYTHON_DESIGN_VIEWS_HPP
// =====================================================================================
/**
 * @file design_views.hpp
 *
 * @brief Zero-copy views of a NumPy design that is not writable.
 *
 * @details
 *  A writable array reaches the bindings as a mutable Eigen::Ref. An array
 *  that is not writable (the view of a READ_ONLY MemoryMappedMatrix, a
 *  numpy.memmap opened with mode "r", an array with the write flag cleared)
 *  is accepted where nothing is written into it and refused everywhere else.
 *  The library decides what writes: dn::writes_design() for the selectors and
 *  TSolverOptions::writes_design() for the T-solvers.
 */
// =====================================================================================

// pybind11 includes
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>

// std includes
#include <string>
#include <utility>

// =====================================================================================

namespace py = pybind11;

// =====================================================================================

/** @brief A float64, Fortran-contiguous array taken as it is. Bound with
 *  py::arg().noconvert(), so pybind11 never copies it. */
using DesignArray = py::array_t<double, py::array::f_style>;

/**
 * @brief The refusal of an array that a binding would have to copy before the library can read it.
 * @details One text for every binding that takes a design: the selectors, the ML methods and the T-solvers.
 * @param got  The object that was passed.
 * @param name The name of the argument.
 * @return The text of the TypeError, which names the argument and the conversion.
 */
inline std::string design_refusal(const py::handle& got, const std::string& name) {
    std::string what;
    if (py::isinstance<py::array>(got)) {
        const auto array = py::reinterpret_borrow<py::array>(got);
        const bool c_order = (array.flags() & py::array::c_style) != 0;
        const bool f_order = (array.flags() & py::array::f_style) != 0;
        what = "an array of dtype " + std::string(py::str(array.dtype())) +
               (f_order ? " in Fortran order" : c_order ? " in C order" : " that is not contiguous");
        if (array.ndim() != 1 && array.ndim() != 2) {
            what += " with " + std::to_string(array.ndim()) + " dimensions";
        }
    } else {
        what = "an object of the type " + std::string(py::str(py::type::handle_of(got).attr("__name__")));
    }
    return name + " must be a float64 array in Fortran order, because it is read without a copy. Got: " + what +
           ". Convert it once with " + name + " = np.asfortranarray(" + name + ", dtype=np.float64).";
}

/** @brief Sentence of a docstring for a matrix argument that is read without a copy. */
inline const std::string kConstDesignDoc =
    " The matrix is read without a copy and must be a float64 array in Fortran order. An array of another "
    "layout or type raises TypeError, and np.asfortranarray(X, dtype=np.float64) converts it once.";

/** @brief Whether the library can read an array without a copy: float64, Fortran order, one or two dimensions. */
inline bool is_design(const py::array& array) {
    return py::isinstance<py::array_t<double>>(array) && (array.flags() & py::array::f_style) != 0
           && (array.ndim() == 1 || array.ndim() == 2);
}

/**
 * @brief Return the array of a design as it is, and raise the refusal of design_refusal() for another object.
 * @param got  The object that was passed.
 * @param name The name of the argument, which the refusal names.
 */
inline py::array require_design(const py::handle& got, const char* name = "X") {
    if (!py::isinstance<py::array>(got) || !is_design(py::reinterpret_borrow<py::array>(got))) {
        throw py::type_error(design_refusal(got, name));
    }
    return py::reinterpret_borrow<py::array>(got);
}

/**
 * @brief A matrix argument that the library reads without a copy: a float64 array in Fortran order, taken as it is.
 * @details pybind11 copies a C-ordered or a non-float64 array for an Eigen::Ref<const Eigen::MatrixXd>
 *          argument on every call. An argument of this type holds the object as it was passed, and the
 *          binding names the argument when it reads it, so design_refusal() refuses another array by name.
 */
class DesignArgument {
public:
    DesignArgument() = default;
    explicit DesignArgument(py::object object) : object_(std::move(object)) {}

    /** @brief The object as it was passed. */
    const py::object& object() const noexcept { return object_; }

    /** @brief The array, or the refusal of design_refusal() under the name of the argument. */
    py::array array(const char* name) const { return require_design(object_, name); }

    /** @brief The array as the type that the bindings of the T-solvers read. */
    DesignArray design(const char* name) const { return py::reinterpret_borrow<DesignArray>(array(name)); }

    /** @brief The matrix of the array, without a copy (a one-dimensional array is one column). */
    Eigen::Map<const Eigen::MatrixXd> map(const char* name) const {
        const py::array checked = array(name);
        return Eigen::Map<const Eigen::MatrixXd>(
            static_cast<const double*>(checked.data()),
            static_cast<Eigen::Index>(checked.shape(0)),
            checked.ndim() == 2 ? static_cast<Eigen::Index>(checked.shape(1)) : Eigen::Index{1});
    }

    /** @brief The matrix as the argument of a library function, without a copy. */
    Eigen::Ref<const Eigen::MatrixXd> ref(const char* name) const {
        return Eigen::Ref<const Eigen::MatrixXd>(map(name));
    }

private:
    py::object object_;
};

/** @brief When a T-Rex selector writes into its design. */
inline const std::string kSelectorDesignRule =
    "The selector standardizes the design in place and restores it under ScalingMode.L2 and "
    "ScalingMode.ZSCORE, which needs a writable array. Under ScalingMode.NONE it writes nothing "
    "and accepts an array that is not writable.";

/** @brief When a T-solver writes into X and D. */
inline const std::string kSolverDesignRule =
    "A solver with normalize=True or intercept=True standardizes X and D in place, which needs "
    "writable arrays. With normalize=False and intercept=False it only reads them and accepts "
    "arrays that are not writable.";

/** @brief The arrays that the solvers by row augmentation take, which copy X and D. */
inline const std::string kAugmentedDesignRule =
    "TSolverENETAug and TSolverIENETAug standardize copies of X and D and never write them. They "
    "accept arrays that are not writable with normalize=False and intercept=False.";

/** @brief Docstring of the selector constructors that take an array as it is. */
inline const std::string kReaderSelectorDoc =
    "Construct on a design that is not writable, for example the to_numpy() view of a "
    "MemoryMappedMatrix opened with AccessMode.READ_ONLY. X must be a Fortran-contiguous float64 "
    "array and is accessed zero-copy. " + kSelectorDesignRule + " Otherwise ValueError is raised.";

/** @brief Docstring of the power rules on an array as it is. */
inline const char* const kReaderPowerRuleDoc =
    "The rule on a design that is not writable, for example the to_numpy() view of a MemoryMappedMatrix "
    "opened with AccessMode.READ_ONLY: X must be a Fortran-contiguous float64 array and is accessed "
    "zero-copy. Every probe is a selector, which standardizes the design in place under ScalingMode.L2 and "
    "ScalingMode.ZSCORE and writes nothing under ScalingMode.NONE, where an array that is not writable is "
    "taken. Otherwise ValueError is raised.";

/**
 * @brief Eigen::Map of a design array for code that states whether it writes
 *        into it. The array lives in memory or is the view of a memory-mapped
 *        file.
 *
 * @param X      Design array, typically not writable.
 * @param writes Whether the caller writes into the design.
 * @param name   Name of the argument, for the message.
 * @param rule   Sentence that says when the caller writes.
 *
 * @return Eigen::Map of the array's buffer (a one-dimensional array is one
 *         column).
 *
 * @throws py::value_error if the caller writes and the array is not writable,
 *         or if the array has more than two dimensions.
 */
inline Eigen::Map<Eigen::MatrixXd> reader_design_map(
    const DesignArray& X,
    bool writes,
    const char* name,
    const std::string& rule
) {
    if (X.ndim() != 1 && X.ndim() != 2) {
        throw py::value_error(std::string(name) + " must be a two-dimensional array.");
    }
    if (writes && !X.writeable()) {
        throw py::value_error(
            std::string(name) + " is not writable (for example the view of a READ_ONLY "
            "MemoryMappedMatrix). " + rule);
    }
    // The buffer of an array that is not writable is const: the caller reads only.
    return Eigen::Map<Eigen::MatrixXd>(
        const_cast<double*>(X.data()),
        static_cast<Eigen::Index>(X.shape(0)),
        X.ndim() == 2 ? static_cast<Eigen::Index>(X.shape(1)) : Eigen::Index{1});
}

// =====================================================================================

namespace pybind11::detail {

/** @brief Loads a DesignArgument: an array is taken as it is and checked where the binding names it.
 *  Another object is taken only in the pass with conversions, so a list gets the refusal of the design
 *  instead of the text of pybind11. An object of a class that pybind11 binds (a MemoryMappedMatrix) is
 *  never taken: it belongs to the overloads of its class, whatever their order. The name is the one that
 *  pybind11 prints for an Eigen::Ref that is not converted. */
template <>
struct type_caster<DesignArgument> {
    PYBIND11_TYPE_CASTER(
        DesignArgument,
        const_name("typing.Annotated[numpy.typing.NDArray[numpy.float64], \"[m, n]\", \"flags.f_contiguous\"]"));

    bool load(handle src, bool convert) {
        if (!isinstance<array>(src) && (!convert || get_type_info(Py_TYPE(src.ptr())) != nullptr)) {
            return false;
        }
        value = DesignArgument(reinterpret_borrow<object>(src));
        return true;
    }
};

}  // namespace pybind11::detail

// =====================================================================================
#endif /* End of TREX_PYTHON_DESIGN_VIEWS_HPP */
