#!/usr/bin/env python3
"""Write MIGRATION.md, the table of the names that changed, from the name data of this folder.

    python3 tools/migration/make_migration.py            # writes MIGRATION.md at the repository root
    python3 tools/migration/make_migration.py --check    # exit 1 when MIGRATION.md is out of date

The data is one file per package. names_cpp.json is also read by the script migrate_cpp_names.py, so the
table and the script cannot disagree. names_python.json is exported from the Python package by
export_names_python.py and names_r.json from the R package by export_names_r.R. A name is corrected in the
data, never in MIGRATION.md.
"""
import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "MIGRATION.md"
WIDTH = 110


def code(name):
    return f"`{name}`"


def listed(words):
    """'A', 'A and B' or 'A, B and C'."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def owners(classes):
    """The classes of a member function, shortened when there are many."""
    if len(classes) <= 3:
        return listed(code(c) for c in classes)
    first = "TSolverBase" if "TSolverBase" in classes else classes[0]
    return f"{code(first)} and {len(classes) - 1} more"


def calls(text):
    """One call or several that are joined by " and ", each as code."""
    return " and ".join(code(part) for part in text.split(" and "))


def para(text):
    """A paragraph, wrapped at the ruler of the READMEs."""
    return textwrap.fill(text, width=WIDTH, break_long_words=False, break_on_hyphens=False)


def bullet(text):
    return textwrap.fill(text, width=WIDTH, initial_indent="* ", subsequent_indent="  ", break_long_words=False,
                         break_on_hyphens=False)


def table(header, rows):
    """A Markdown table with aligned pipes."""
    rows = [[str(c) for c in row] for row in rows]
    width = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]

    def line(cells):
        return "| " + " | ".join(c.ljust(width[i]) for i, c in enumerate(cells)) + " |"

    return "\n".join([line(header), "| " + " | ".join("-" * w for w in width) + " |"] + [line(r) for r in rows])


def cpp_section(d):
    notes = dict(d["ambiguous_types"])
    notes.update(d["table_only_types"])
    scopes = d["enum_scopes"]
    out = []
    add = out.append

    add(f"## C++, from {d['from_version']} to {d['to_version']}")
    add("")
    add("### What to expect")
    add("")
    add(bullet("Types, enumeration types and enumerators keep their old names for one release. An old name "
               "compiles and gives a deprecation warning that names the new one."))
    add(bullet(f"The old include paths of {len(d['headers'])} headers stay for one release. Such a header forwards "
               "to the new one and prints a compiler message."))
    add(bullet("Free functions, member functions and struct fields change without an alias. The compiler reports "
               "every old use as an error that names the missing function or member."))
    add(bullet(f"A class that overrides one of the {len(d['virtual_guards'])} renamed virtual functions no longer "
               "compiles. The old name stays in the base class as a `final` forwarder, so the override is refused "
               "and not ignored."))
    add(bullet(f"Every selector takes one control. The control of a method derives from the control it builds "
               f"on, so the fields of the {len(d['nested_controls'])} nested controls are fields of the control "
               "itself."))
    of_pca = [r for r in d["call_shapes"] if r["old"].startswith(("PCA", "restore"))]
    add(bullet(f"The selectors and the two power rules take their data and one control, so `tFDR`, `seed` and "
               f"`verbose` are fields of the control. The shape of {len(d['call_shapes'])} calls changed, "
               f"{len(of_pca)} of them in the class `PCA`. The old shape stays for one release. It compiles and "
               "gives a deprecation warning that names the new call."))
    add("")
    add("### The script")
    add("")
    add(para("`tools/migration/migrate_cpp_names.py` rewrites the names whose place shows that they are names of "
             "the library and reports the others with file and line. A member call or a field of the old name is "
             "rewritten on any object, so a class of your own with a member such as `getX()` or `lambda_2` is "
             "rewritten as well, and the compiler then names it. String literals are left alone. The script "
             "reports only, unless `--apply` is given."))
    add("")
    add("```bash")
    add("python3 tools/migration/migrate_cpp_names.py path/to/code            # report only")
    add("python3 tools/migration/migrate_cpp_names.py --apply path/to/code    # rewrite the files in place")
    add("```")
    add("")
    add("It rewrites the following names.")
    add("")
    add(bullet("Types and enumeration types, wherever the name stands."))
    add(bullet("Enumerators that are qualified by their enumeration, as in `AccessMode::ReadOnly`."))
    add(bullet("Free functions that are called, and the old namespaces of the metrics."))
    add(bullet("Member functions that are called on an object, and an override of a renamed virtual function."))
    add(bullet("Struct fields in member position, after `.` or `->`."))
    add(bullet("The include paths of the headers that moved."))
    add("")
    add("It reports the following places and leaves them to the reader.")
    add("")
    add(bullet("A type name that is also a common word or a field."))
    add(bullet("A field whose new name depends on its struct, such as `method` or `mode`."))
    if d["removed_fields"]:
        add(bullet("A field that left its struct, with the argument that replaces it."))
    add(bullet("A free function that left without a successor, with what replaces it."))
    add(bullet("A nested control that is assigned or passed as a whole, and every access through a nested "
               "control that the script rewrote, to check that the object is a control of the library."))
    if d["constructors"]:
        add(bullet("Every call of a constructor with a new argument list."))
    add("")
    add(para("String literals are left alone, and comments are rewritten like code. The compiler reports what the "
             "script does not reach."))
    add("")

    add("### Types")
    add("")
    add(table(["Old name", "New name", "Note"],
              [[code(r["old"]), code(r["new"]), notes.get(r["old"], "")]
               for r in sorted(d["types"], key=lambda r: r["new"].lower())]))
    add("")
    add("The script reports a type with a note and rewrites the others.")
    add("")

    add("### Enumeration types")
    add("")
    add(table(["Old name", "New name", "Note"],
              [[code(r["old"]), code(r["new"]), notes.get(r["old"], "")] for r in d["enum_types"]]))
    add("")

    add("### Enumerators")
    add("")
    add("Every enumerator is written in capitals with underscores.")
    add("")
    rows = []
    for r in d["enumerators"]:
        enum = f"{scopes[r['enum']][0]}::{r['enum']}" if r["enum"] in scopes else r["enum"]
        rows.append([code(enum), code(r["old"]), code(r["new"])])
    add(table(["Enumeration", "Old name", "New name"], rows))
    add("")

    add("### Free functions")
    add("")
    function_notes = d["function_notes"]
    add(table(["Old name", "New name", "Note"],
              [[code(r["old"] + "()"), code(r["new"] + "()"), function_notes.get(r["old"], "")]
               for r in sorted(d["functions"], key=lambda r: r["new"].lower())]))
    add("")
    if d.get("removed_functions"):
        add("### Free functions without a successor")
        add("")
        add(table(["Old name", "Now"], [[code(r["old"] + "()"), r["now"]] for r in d["removed_functions"]]))
        add("")
    spaces = listed(code(r["old"]) for r in d["namespaces"])
    add(para(f"The metrics moved from the namespaces {spaces} into `{d['namespaces'][0]['new']}`."))
    add("")

    add("### Member functions")
    add("")
    rows = [[code(r["old"] + "()"), code(r["new"] + "()"), owners(r["classes"])]
            for r in sorted(d["members"], key=lambda r: r["new"].lower())]
    rows += [[code(r["old"] + "()"), code(r["new"] + "()"), listed(code(c) for c in d["factories"]["classes"][:1])]
             for r in d["factories"]["names"]]
    add(table(["Old name", "New name", "Classes"], sorted(rows, key=lambda row: row[1].lower())))
    add("")

    add("### Accessors of the machine learning classes")
    add("")
    add(para("These accessors of the machine learning (ML) classes carry words that are also fields. The script "
             "rewrites a call without arguments and reports every other use."))
    add("")
    add(table(["Old name", "New name", "Classes"],
              [[code(r["old"] + "()"), code(r["new"] + "()"), owners(r["classes"])]
               for r in sorted(d["ambiguous_members"], key=lambda r: r["new"].lower())]))
    add("")

    add("### Member functions of the research families")
    add("")
    add("The virtual-dummy and the sparse-dummy family are part of the C++ headers alone.")
    add("")
    add(table(["Old name", "New name", "Classes"],
              [[code(r["old"] + "()"), code(r["new"] + "()"), owners(r["classes"])]
               for r in sorted(d["family_members"], key=lambda r: r["new"].lower())]))
    add("")

    add("### Virtual functions with a final forwarder")
    add("")
    add("An override of an old name is a compile error. Rename the override, and the error leaves.")
    add("")
    add(table(["Old name", "New name", "Header"],
              [[code(r["old"] + "()"), code(r["new"] + "()"), code(r["header"])]
               for r in sorted(d["virtual_guards"], key=lambda r: (r["header"], r["new"].lower()))]))
    add("")

    add("### Struct fields")
    add("")
    add(table(["Struct", "Old name", "New name"],
              [[code(r["struct"]), code(r["old"]), code(r["new"])]
               for r in sorted(d["fields"], key=lambda r: (r["struct"].lower(), r["new"].lower()))]))
    add("")

    add("### Nested controls")
    add("")
    add(para("The control of a method derives from the control it builds on. A field that was reached through a "
             "nested control is a field of the control itself, so `ctrl.trex_ctrl.K` is `ctrl.K`. A fresh control "
             "names the solver of its selector."))
    add("")
    add(table(["Struct", "Nested control", "Now"],
              [[code(r["struct"]), code(r["old"]), "the fields of " + code(r["was"]) + " are fields of the control"]
               for r in d["nested_controls"]]))
    add("")

    if d["removed_fields"]:
        add("### Fields that left their struct")
        add("")
        add(table(["Struct", "Field", "Now"],
                  [[code(r["struct"]), code(r["old"]), r["now"]] for r in d["removed_fields"]]))
        add("")

    if d["constructors"]:
        add("### Constructors with a new argument list")
        add("")
        add(table(["Name", "Before", "Now"],
                  [[code(r["name"]), code(r["old"]), code(r["new"])] for r in d["constructors"]]))
        add("")

    add("### Calls with a new shape")
    add("")
    add(para("The old shape stays for one release. It compiles and gives a deprecation warning that names the "
             "new call. Its arguments overwrite the fields of a copy of the control, and a seed or an output "
             "that the call leaves out keeps the value of the control. `Selector(X, y, {})` takes the form with "
             "the control. The script leaves these calls alone."))
    add("")
    add(table(["Old call", "New call", "Note"],
              [[calls(r["old"]), calls(r["new"]), r["note"]] for r in d["call_shapes"]]))
    add("")

    add("### Header paths")
    add("")
    add(table(["Old path", "New path"], [[code(r["old"]), code(r["new"])] for r in d["headers"]]))
    return "\n".join(out)


def python_section(d):
    out = []
    add = out.append
    nested = [r for r in d["gone_fields"] if r["old"].endswith("_ctrl")]
    solvers = sorted({c for r in d["methods"] if r["group"] == "tsolvers" for c in r["classes"]})

    add(f"## Python, from {d['from_version']} to {d['to_version']}")
    add("")
    add("### What to expect")
    add("")
    add(bullet("Every old name of a class, an enumerator, a function, a method, a field and a keyword stays for "
               "one release. Its use raises a `FutureWarning` that names the new name, and then it does what the "
               "new name does."))
    add(bullet("Python shows such a warning once per place. `python -W error::FutureWarning` turns every use of "
               "an old name into an error, and so does `filterwarnings = error::FutureWarning` in the settings "
               "of pytest. Either one finds every old name that a program or a test suite reaches."))
    add(bullet("There is no script for Python, because every old name runs and its warning names the new one."))
    add(bullet(f"The {len(d['moved_functions'])} metrics moved from `{d['moved_functions'][0]['old_module']}` to "
               f"`{d['moved_functions'][0]['new_module']}`."))
    add(bullet(f"Every selector takes one control. The control of a method derives from the control it builds "
               f"on, so the fields of the {len(nested)} nested controls are fields of the control itself. The "
               "nested controls and the keyword `trex_control` of a selector with a control of its own have no "
               "alias. Their use raises an error that names what to use."))
    add(bullet(f"The shape of {len(d['call_shapes'])} calls changed. The selectors and the two power rules take "
               "their data and one control, so `tFDR`, `seed` and `verbose` are fields of the control. The old "
               "shape runs for one release with a `FutureWarning`."))
    add(bullet("`trexselector.trex_selector_methods.ad` exports the selector classes of the package root. The "
               "compiled selector classes are private, and the classes of the root carry their old method "
               "names."))
    add("")

    add("### Classes and enumeration types")
    add("")
    add(table(["Old name", "New name", "Module"],
              [[code(r["old"]), code(r["new"]), code(r["module"])] for r in d["classes"]]))
    add("")
    add(para("An old name gives the same class as the new one, so `isinstance()` holds for both. The classes of "
             "the module `trexselector` are exported by `trexselector.trex_selector_methods.ad` as well."))
    add("")

    add("### Enumerators")
    add("")
    add("Every enumerator is written in capitals with underscores.")
    add("")
    grouped = {}
    for r in d["enumerators"]:
        grouped.setdefault((r["old"], r["new"]), []).append(r["enum"])
    add(table(["Enumeration", "Old name", "New name"],
              [[listed(code(e) for e in sorted(enums)), code(old), code(new)]
               for (old, new), enums in grouped.items()]))
    add("")

    add("### Functions")
    add("")
    rows = [[code(r["old"] + "()"), code(r["new"] + "()"), ""] for r in d["functions"]]
    rows += [[code(r["old"] + "()"), code(r["new"] + "()"), f"moved to {code(r['new_module'])}"]
             for r in d["moved_functions"]]
    rows += [[code(r["old"] + "()"), code(r["use"]), r["note"]] for r in d["forwarded_functions"]]
    add(table(["Old name", "New name", "Note"], rows))
    add("")

    add("### Methods of the T-solvers")
    add("")
    rows = []
    for r in sorted((r for r in d["methods"] if r["group"] == "tsolvers"), key=lambda r: r["new"].lower()):
        who = f"all {len(solvers)}" if len(r["classes"]) == len(solvers) else owners(r["classes"])
        rows.append([code(r["old"] + "()"), code(r["new"] + "()"), who])
    add(table(["Old name", "New name", "T-solvers"], rows))
    add("")

    add("### Accessors of the machine learning classes")
    add("")
    add(table(["Old name", "New name", "Classes"],
              [[code(r["old"] + "()"), code(r["new"] + "()"), listed(code(c) for c in r["classes"])]
               for r in sorted((r for r in d["methods"] if r["group"] == "ml"), key=lambda r: r["new"].lower())]))
    add("")

    add("### Methods of the selectors")
    add("")
    add(para("A getter of a selector is a property now, which is read without parentheses. A selector that derives "
             "from `TRexSelector` takes its old getters with it."))
    add("")
    rows = [[code(r["class"]), code(r["old"] + "()"), code(r["new"])] for r in d["getters"]]
    rows += [[code(c), code(r["old"] + "()"), code(r["new"] + "()")]
             for r in d["methods"] if r["group"] == "selectors" for c in r["classes"]]
    add(table(["Class", "Old name", "New name"], sorted(rows, key=lambda row: (row[0], row[2].lower()))))
    add("")

    add("### Fields and properties")
    add("")
    add(para("A control or a result that derives from another one takes the old names of its base class with it."))
    add("")
    add(table(["Class", "Old name", "New name"],
              [[code(r["class"]), code(r["old"]), code(r["new"])]
               for r in sorted(d["fields"], key=lambda r: (r["class"], r["new"].lower()))]))
    add("")

    add("### Reads of a result that was a dict")
    add("")
    add(para("`normalize_design()` returns a `NormalizedDesign` instead of a dict. A read by key warns and "
             "gives the value of the attribute."))
    add("")
    add(table(["Class", "Old read", "New read"],
              [[code(r["class"]), code(f'd["{r["old"]}"]'), code(f"d.{r['new']}")] for r in d["items"]]))
    add("")

    add("### Keywords")
    add("")
    rows = []
    for r in d["keywords"]:
        if all("." in owner for owner in r["owners"]):
            names = sorted({owner.split(".")[1] + "()" for owner in r["owners"]})
            classes = sorted({owner.split(".")[0] for owner in r["owners"]})
            if all(c.startswith("TSolver") for c in classes):
                who = f"{listed(code(n) for n in names)} of the {len(classes)} T-solvers"
            else:
                who = f"{listed(code(n) for n in names)} of {listed(code(c) for c in classes)}"
        else:
            who = listed(code(owner + "()") for owner in r["owners"])
        rows.append([code(r["old"]), code(r["new"]), who])
    add(table(["Old keyword", "New keyword", "Functions and constructors"], rows))
    add("")

    add("### Names without an alias")
    add("")
    add("The use of such a name raises an error that names what to use.")
    add("")
    rows = [[code(f"{r['class']}.{r['old']}"), r["use"]] for r in d["gone_fields"]]
    rows += [[f"the keyword {code(r['old'])} of {code(r['owner'] + '()')}", r["use"]] for r in d["gone_keywords"]]
    add(table(["Name", "Use instead"], rows))
    add("")

    add("### Calls with a new shape")
    add("")
    add(para("The old shape runs for one release, by position and by keyword. Each argument that is a field now, "
             "`tFDR`, `M`, `seed`, `verbose`, `grid` and `knee_tolerance`, raises a `FutureWarning` that names "
             "the field and goes into a copy of the control, so the control of the caller stays unchanged. A "
             "field that the call leaves out keeps the value of the control. The power rules keep the seed 0 of 1.0.3 "
             "for a control at its default seed and run quiet unless the call passes `verbose`, and the old "
             "keyword `tik_control` of the Tikhonov rule marks such a call too. The base control `trex_control` of "
             "a derived selector is gone: `None` in its place passes, and a control raises a `TypeError` that "
             "names what to use."))
    add("")
    add(table(["Old call", "New call", "Note"],
              [[code(r["old"]), code(r["new"]), r["note"]] for r in d["call_shapes"]]))
    add("")

    return "\n".join(out)


def r_section(d):
    out = []
    add = out.append
    selectors = [r for r in d["classes"] if r["use"].startswith("trex_")]

    add(f"## R, from {d['from_version']} to {d['to_version']}")
    add("")
    add("### What to expect")
    add("")
    add(bullet("Every old name of a function, a class, a method, a field, an argument, a value and an element of a "
               "record stays for one release. Its use raises a warning of class `deprecatedWarning` that names the "
               "new name, and then it does what the new name does."))
    add(bullet("`options(TRexSelector.old_names = \"error\")` turns every use of an old name into an error, which "
               "finds every old name that a program or a test suite reaches. "
               "`suppressWarnings(expr, classes = \"deprecatedWarning\")` silences the warnings."))
    add(bullet("There is no script for R, because every old name runs and its warning names the new one."))
    add(bullet(f"A function constructs each object: the {len(selectors)} selectors, the T-solvers and the ML "
               "classes. `$new()` of an old class name warns and takes the arguments of 2.0.3. The selector "
               "functions take the data and one control, `(X, y, <method>_control)`, as C++ and Python do, and a "
               "control of `NULL` takes the default control. `tFDR`, `seed` and `verbose` are arguments of the "
               "control functions."))
    add(bullet("Every selector takes one control. The control functions of the methods take the arguments of "
               "`trex_control()` behind their own, and the base control `control` of the derived selectors has "
               "no alias."))
    shapes = "one call" if len(d["call_shapes"]) == 1 else f"{len(d['call_shapes'])} calls"
    add(bullet(f"The shape of {shapes} changed. The old shape stays for one release and warns as an old name "
               "does."))
    add("")

    add("### Functions")
    add("")
    add(table(["Old name", "New name"], [[code(r["old"] + "()"), code(r["new"] + "()")] for r in d["functions"]]))
    add("")

    add("### Classes and their functions")
    add("")
    add(para("The class of an object does not change for the selectors and the ML classes, so `inherits()` holds "
             "as before. A class of a user that inherits from an old class name keeps working with the warning."))
    add("")
    add(table(["Old call", "New call", "Class"],
              [[code(r["old"] + "$new()"), code(r["use"] + "()"), code(r["class"])] for r in d["classes"]]))
    add("")

    add("### Class names of the T-solvers")
    add("")
    add(para("For one release an object carries its old class name after the new one, so `inherits(solver, "
             "\"TLARS_Solver\")` and an S3 method of an old name keep working."))
    add("")
    add(table(["Old name", "New name"], [[code(r["old"]), code(r["new"])] for r in d["class_names"]]))
    add("")

    add("### Methods")
    add("")
    add(table(["Class", "Old name", "New name"],
              [[code(r["class"]), code(r["old"] + "()"), code(r["new"] + "()")] for r in d["methods"]]))
    add("")

    add("### Fields")
    add("")
    add(para("A selector that derives from `TRexSelector` takes the old fields of its base with it."))
    add("")
    add(table(["Class", "Old name", "New name"],
              [[code(r["class"]), code(r["old"]), code(r["new"])] for r in d["fields"]]))
    add("")

    add("### Arguments")
    add("")
    grouped = {}
    for r in d["arguments"]:
        grouped.setdefault((r["old"], r["new"]), []).append(r["owner"])

    def r_owners(owners_):
        """Functions and constructors by name, and the methods of classes as `$method()` of their classes."""
        plain = [o + "()" for o in owners_ if "$" not in o or o.endswith("$new")]
        of_methods = [o.split("$") for o in owners_ if "$" in o and not o.endswith("$new")]
        if not of_methods:
            return listed(code(o) for o in plain)
        methods = list(dict.fromkeys("$" + m + "()" for _, m in of_methods))
        classes = list(dict.fromkeys(c for c, _ in of_methods))
        text = f"{listed(code(m) for m in methods)} of {listed(code(c) for c in classes)}"
        return text if not plain else listed([code(o) for o in plain]) + ", " + text
    add(table(["Old name", "New name", "Functions, constructors and methods"],
              [[code(old), code(new), r_owners(owners_)] for (old, new), owners_ in grouped.items()]))
    add("")

    add("### Values")
    add("")
    add(para("A string of an option is taken in any case. The values below differ by more than the case."))
    add("")
    add(table(["Function", "Argument", "Old value", "New value"],
              [[code(r["owner"] + "()"), code(r["argument"]),
                code(r["old"] if r["old"].isdigit() else "\"" + r["old"] + "\""), code("\"" + r["new"] + "\"")]
               for r in d["values"]]))
    add("")

    add("### Objects")
    add("")
    add(table(["Old object", "Use instead"], [[code(r["old"]), r["use"]] for r in d["objects"]]))
    add("")

    add("### Elements of the records")
    add("")
    add(para("A record is a list with an S3 class. `$` and `[[` give an old element name its value at the new "
             "place, and `names()` shows the new names alone. `probes[[k]]$lambda2` stands for the `lambda2` of "
             "every probe."))
    add("")
    add(table(["Record", "Old element", "New place"],
              [[code(r["class"]), code(r["old"]), code(r["new"])] for r in d["elements"]]))
    add("")

    add("### Names without an alias")
    add("")
    add("The use of such a name raises an error that names what to use.")
    add("")
    add(table(["Name", "Use instead"],
              [[f"the argument {code(r['old'])} of {code(r['owner'] + '()')}", r["use"]] for r in d["gone_arguments"]]))
    add("")

    add("### Calls with a new shape")
    add("")
    add(para("The old shape stays for one release. Its use raises a `deprecatedWarning` that names the new "
             "call, and then it does what it did. A field that the call leaves out keeps the value of the "
             "control. The power rules keep the seed 0 of 2.0.3 for a control at its default seed and run quiet "
             "unless the call passes `verbose`. By name, an argument of 2.0.3 beside a call of today warns on its "
             "own and goes into a "
             "copy of its control. The base control `control` of 2.0.3 is gone: `NULL` passes, and a control "
             "stops with an error that names what to use."))
    add("")
    add(table(["Old call", "New call", "Note"],
              [[calls(r["old"]), calls(r["new"]), r["note"]] for r in d["call_shapes"]]))
    add("")

    return "\n".join(out)


def render():
    with open(HERE / "names_cpp.json", encoding="utf-8") as handle:
        cpp = json.load(handle)
    with open(HERE / "names_python.json", encoding="utf-8") as handle:
        python = json.load(handle)
    with open(HERE / "names_r.json", encoding="utf-8") as handle:
        r_names = json.load(handle)
    head = ["# Migration guide", "",
            para("The feature release gives the packages one set of names. This file lists every name that changed "
                 "and says what stays for one release. It is generated by `tools/migration/make_migration.py` "
                 "from the name data in `tools/migration/`, so a name is corrected there and never in this file."),
            ""]
    return ("\n".join(head) + "\n" + cpp_section(cpp) + "\n\n" + python_section(python) + "\n\n"
            + r_section(r_names))


def main(argv):
    text = render()
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("MIGRATION.md is out of date: run python3 tools/migration/make_migration.py")
            return 1
        print("MIGRATION.md is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {text.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
