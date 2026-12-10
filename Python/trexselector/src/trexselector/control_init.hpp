// =====================================================================================
// control_init.hpp - The keyword constructor and the copy of the bound controls.
// =====================================================================================
#ifndef TREXSELECTOR_PY_CONTROL_INIT_HPP
#define TREXSELECTOR_PY_CONTROL_INIT_HPP

#include <string>

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace trex_py {

/**
 * @brief Give a bound control the constructor that takes its fields as keywords, as TSolverOptions has
 *        it: `TRexDAControl(tFDR=0.2, K=50)`. Each keyword sets the field of its name, an old name of a
 *        field warns as its property does, and a name that is no field raises TypeError. The fields
 *        stay writable afterwards. The ranges are checked by the selector, as for a set field.
 *
 * @param cls  The bound class.
 * @param name The name of the class in the texts.
 */
template <class T, class Class>
void def_keyword_init(Class& cls, const char* name)
{
    const std::string owner(name);
    cls.def(py::init([owner](const py::kwargs& kwargs) {
                T control;
                py::object self = py::cast(&control, py::return_value_policy::reference);
                // The class holds the fields as properties. A look at the class reads none of them, so
                // an old name warns once, when it is set
                const py::object type = py::type::of(self);
                for (auto item : kwargs) {
                    const std::string key = py::str(item.first);
                    if (key.rfind("__", 0) == 0 || !py::hasattr(type, key.c_str())) {
                        throw py::type_error(owner + "() got an unexpected keyword argument '" + key + "'");
                    }
                    py::setattr(self, key.c_str(), item.second);
                }
                return control;
            }),
            "Keyword constructor: every keyword names a field. The fields stay writable afterwards.");
}

/**
 * @brief Give a bound control copy.copy() and copy.deepcopy(). A control holds values only, so both
 *        give an independent copy.
 */
template <class T, class Class>
void def_copy(Class& cls)
{
    cls.def("__copy__", [](const T& self) { return T(self); }, "An independent copy of the control.")
       .def("__deepcopy__", [](const T& self, const py::dict&) { return T(self); }, py::arg("memo"),
            "An independent copy of the control.");
}

}  // namespace trex_py

#endif  // TREXSELECTOR_PY_CONTROL_INIT_HPP
