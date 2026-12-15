// =====================================================================================
// control_init.hpp - The keyword constructor and the copy of the bound controls.
// =====================================================================================
#ifndef TREXSELECTOR_PY_CONTROL_INIT_HPP
#define TREXSELECTOR_PY_CONTROL_INIT_HPP

#include <cstddef>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace trex_py {

/**
 * @brief The writable fields of a bound class, its own and those of its bases, in the order of dir().
 *        The old names, which the package adds in Python later, are not among them yet.
 */
inline std::vector<std::string> writable_fields(const py::object& type)
{
    std::vector<std::string> fields;
    const py::module_ builtins = py::module_::import("builtins");
    const py::object property = builtins.attr("property");
    for (auto entry : builtins.attr("dir")(type)) {
        const std::string name = py::str(entry);
        if (name.rfind("_", 0) == 0) continue;
        const py::object attribute = type.attr(name.c_str());
        if (py::isinstance(attribute, property) && !attribute.attr("fset").is_none()) fields.push_back(name);
    }
    return fields;
}

/**
 * @brief Give a bound control the constructor that takes its fields as keywords, as TSolverOptions has
 *        it: `TRexDAControl(tFDR=0.2, K=50)`. Each keyword sets the field of its name, an old name of a
 *        field warns as its property does, a name that is no field raises TypeError, and so does a field
 *        given under its name and its old name. The fields stay writable afterwards. The ranges are
 *        checked by the selector, as for a set field. The docstring lists the fields.
 *
 * @param cls  The bound class, with all its fields bound.
 * @param name The name of the class in the texts.
 */
template <class T, class Class>
void def_keyword_init(Class& cls, const char* name)
{
    const std::string owner(name);
    std::string doc = "Keyword constructor: every keyword names a field, and a field that the call leaves out "
                      "keeps its default. The fields stay writable afterwards.\n\nFields: ";
    const std::vector<std::string> fields = writable_fields(cls);
    for (std::size_t k = 0; k < fields.size(); ++k) doc += (k ? ", " : "") + fields[k];
    doc += ".";
    // pybind11 keeps a pointer to the docstring, so it lives as long as the module
    static std::deque<std::string> docs;
    docs.push_back(std::move(doc));
    cls.def(py::init([owner](const py::kwargs& kwargs) {
                // A Python-owned object: a setter that raises keeps it in the frame of its traceback, and an
                // object on this stack would be gone by the time the frame is read
                py::object self = py::cast(T{}, py::return_value_policy::move);
                // The class holds the fields as properties. A look at the class reads none of them, so
                // an old name warns once, when it is set. The getter of an old name knows its field.
                const py::object type = py::type::of(self);
                std::map<std::string, std::string> keyword_of_field;
                for (auto item : kwargs) {
                    const std::string key = py::str(item.first);
                    if (key.rfind("__", 0) == 0 || !py::hasattr(type, key.c_str())) {
                        throw py::type_error(owner + "() got an unexpected keyword argument '" + key + "'");
                    }
                    std::string field = key;
                    const py::object attribute = type.attr(key.c_str());
                    if (py::hasattr(attribute, "fget")) {
                        const py::object getter = attribute.attr("fget");
                        if (!getter.is_none() && py::hasattr(getter, "__alias_of__")) {
                            field = py::str(getter.attr("__alias_of__"));
                        }
                    }
                    const auto [place, fresh] = keyword_of_field.emplace(field, key);
                    if (!fresh) {
                        const std::string old = key == field ? place->second : key;
                        throw py::type_error(owner + "() got the field '" + field + "' and its old name '" + old +
                                             "'");
                    }
                    py::setattr(self, key.c_str(), item.second);
                }
                return self.cast<T>();   // the object pybind11 builds takes a copy
            }),
            docs.back().c_str());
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
