#!/usr/bin/env python3
"""Write MIGRATION.md, the table of the names that changed, from the name data of this folder.

    python3 tools/migration/make_migration.py            # writes MIGRATION.md at the repository root
    python3 tools/migration/make_migration.py --check    # exit 1 when MIGRATION.md is out of date

The data is names_cpp.json, one file per package. The script migrate_cpp_names.py reads the same file,
so the table and the script cannot disagree. A name is corrected in the data, never in MIGRATION.md.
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
    add("")
    add("### The script")
    add("")
    add(para("`tools/migration/migrate_cpp_names.py` rewrites the names that cannot be mistaken and reports the "
             "others with file and line. It reports only, unless `--apply` is given."))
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
    add(bullet("A field that left its struct, with the argument that replaces it."))
    add(bullet("A nested control that is assigned or passed as a whole, and every access through a nested "
               "control that the script rewrote, to check that the object is a control of the library."))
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
    add(table(["Old name", "New name"], [[code(r["old"]), code(r["new"])] for r in d["enum_types"]]))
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

    add("### Fields that left their struct")
    add("")
    add(table(["Struct", "Field", "Now"],
              [[code(r["struct"]), code(r["old"]), r["now"]] for r in d["removed_fields"]]))
    add("")

    add("### Constructors with a new argument list")
    add("")
    add(table(["Name", "Before", "Now"],
              [[code(r["name"]), code(r["old"]), code(r["new"])] for r in d["constructors"]]))
    add("")

    add("### Header paths")
    add("")
    add(table(["Old path", "New path"], [[code(r["old"]), code(r["new"])] for r in d["headers"]]))
    return "\n".join(out)


def render():
    with open(HERE / "names_cpp.json", encoding="utf-8") as handle:
        cpp = json.load(handle)
    head = ["# Migration guide", "",
            para("The feature release gives the packages one set of names. This file lists every name that changed "
                 "and says what stays for one release. It is generated by `tools/migration/make_migration.py` "
                 "from the name data in `tools/migration/`, so a name is corrected there and never in this file."),
            ""]
    return "\n".join(head) + "\n" + cpp_section(cpp) + "\n"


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
