#!/usr/bin/env python3
"""Rewrite the C++ names of TRexSelector 1.0 in user code to the names of 1.1, and report what is left.

    python3 tools/migration/migrate_cpp_names.py PATH [PATH ...]            # report only
    python3 tools/migration/migrate_cpp_names.py --apply PATH [PATH ...]    # rewrite the files in place

A path is a file or a folder, which is searched for C++ sources. The names come from names_cpp.json
beside this script, the data that MIGRATION.md is generated from, so the two cannot disagree.

Rewritten, because the place of the old name shows that it is a name of the library:
  * types and enumeration types, wherever the name stands,
  * enumerators that are qualified by their enumeration (AccessMode::ReadOnly),
  * free functions that are called, and the old namespaces of the metrics,
  * member functions that are called on an object (after `.`, `->` or `::`), and an override of a
    renamed virtual function,
  * struct fields in member position (after `.` or `->`),
  * an access through a nested control, `ctrl.trex_ctrl.K` becomes `ctrl.K`, and the place is listed to
    check, because the script cannot see whether the object is a control of the library,
  * the include paths of the headers that moved.

Reported with file and line, because the name is also something else or has no successor of the same
shape: a type name that is a common word, a field such as `method` or `mode` whose new name depends on
its struct, a field that left its struct, and a nested control that is assigned or passed as a whole.
Every call of a constructor with a new argument list is listed with that list, to check, also when it
is right.
The compiler reports what neither list holds. `compute_fdp()` and `compute_tpp()` become `fdp()` and
`tpp()`, the names for index sets. A call with coefficient vectors then does not compile, and its
names are `fdp_dense()` and `tpp_dense()`.

A member call or a field of an old name is rewritten on any object, also on a class of the user that has a
member of that name (`getX()`, `lambda_2`), and the compiler names such a place. String literals are left
alone, the old namespaces of the metrics included. Comments are rewritten like code, and nothing in a comment
is reported.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXTENSIONS = (".cpp", ".hpp", ".h", ".cc", ".cxx", ".hh", ".hxx", ".ipp", ".tpp")

# The lexer: an include line, a comment, a string, raw string or character literal, or an identifier
LEX = re.compile(r"(?P<include>^[ \t]*#[ \t]*include[^\n]*)"
                 r"|(?P<comment>//[^\n]*|/\*.*?\*/)"
                 r'|(?P<literal>R"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)"'
                 r'|"(?:\\.|[^"\\\n])*"'
                 r"|'(?:\\.|[^'\\\n])+')"
                 r"|(?P<id>[A-Za-z_]\w*)", re.S | re.M)
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# behind a name: the rest of a file name, as in `ridge_cv_svd.hpp` or `utils/memmap`
FILE_NAME = re.compile(r"/|\.(?:hpp|cpp|h|hh|hxx|cc|cxx|ipp|tpp|md|txt|json|bin)\b")
EMPTY_CALL = re.compile(r"\s*\(\s*\)")
# behind a name: a call or the declaration of an object with arguments, `Name(`, `Name x(` or `Name x{`
CALL = re.compile(r"\s*(?:<[^<>;(){}]*>\s*)?(?:[A-Za-z_]\w*\s*)?[({]")
INCLUDE = re.compile(r'^([ \t]*#[ \t]*include[ \t]*[<"])([^>"\n]+)([>"])', re.M)
# behind a nested control: the field that is reached through it
NEXT_MEMBER = re.compile(r"\s*\.\s*([A-Za-z_]\w*)")
# stands for a nested control that leaves an access path, together with the dot behind it
FLATTENED = "\x00nested\x00"


class Names:
    """The rename data, indexed for the rules."""

    def __init__(self, data):
        self.ambiguous_types = data["ambiguous_types"]
        self.types = {r["old"]: r["new"] for r in data["types"] + data["enum_types"]
                      if r["old"] not in self.ambiguous_types and r["old"] not in data["table_only_types"]}
        self.type_targets = {r["old"]: r["new"] for r in data["types"] + data["enum_types"]}
        self.type_values = set(self.type_targets.values())
        # an enumerator is rewritten behind the name of its enumeration, old or new
        self.enumerators = {}
        scopes = data.get("enum_scopes", {})
        old_of = {r["new"]: r["old"] for r in data["enum_types"]}
        for r in data["enumerators"]:
            qualifiers = {r["enum"]} | ({old_of[r["enum"]]} if r["enum"] in old_of else set())
            self.enumerators.setdefault(r["old"], []).append((qualifiers, scopes.get(r["enum"]), r["new"]))
        self.functions = {r["old"]: r["new"] for r in data["functions"]}
        self.removed_functions = {r["old"]: r["now"] for r in data.get("removed_functions", [])}
        self.members = {r["old"]: r["new"] for r in data["members"] + data["family_members"]}
        self.ambiguous_members = {r["old"]: (r["new"], r["classes"]) for r in data["ambiguous_members"]}
        self.factory_classes = set(data["factories"]["classes"])
        self.factories = {r["old"]: r["new"] for r in data["factories"]["names"]}
        self.virtuals = {r["old"]: r["new"] for r in data["virtual_guards"]}
        self.nested = {r["old"] for r in data["nested_controls"]}
        self.nested_without_effect = {(r["nested"], r["field"]): r["note"] for r in data["nested_without_effect"]}
        self.removed = {}
        for r in data["removed_fields"]:
            self.removed.setdefault(r["old"], []).append((r["struct"], r["now"]))
        by_old = {}
        for r in data["fields"]:
            by_old.setdefault(r["old"], []).append((r["struct"], r["new"]))
        common = set(data["common_field_words"])
        self.fields, self.ambiguous_fields = {}, {}
        for old, rows in by_old.items():
            if len({new for _, new in rows}) > 1 or old in common or old in self.removed:
                self.ambiguous_fields[old] = rows
            else:
                self.fields[old] = rows[0][1]
        self.calls = {r["name"]: r["new"] for r in data["constructors"]}
        self.headers = sorted(((r["old"], r["new"]) for r in data["headers"]), key=lambda kv: -len(kv[0]))
        spaces = "|".join(re.escape(r["old"].split("::")[-1]) for r in data["namespaces"])
        self.namespace = re.compile(r"\b(trex::)?utils::eval::(?:" + spaces + r")\b")


def load_names():
    with open(os.path.join(HERE, "names_cpp.json"), encoding="utf-8") as handle:
        return Names(json.load(handle))


def listed(words):
    """'A', 'A and B' or 'A, B and C'."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def before(text, pos):
    """The operator in front of a position: '.', '->', '::' or ''."""
    i = pos
    while i > 0 and text[i - 1] in " \t\r\n":
        i -= 1
    if text[max(0, i - 2):i] in ("->", "::"):
        return text[i - 2:i]
    if i > 0 and text[i - 1] == "." and not (i > 1 and text[i - 2] == "."):
        return "."
    return ""


def qualifier(text, pos, depth=1):
    """The identifiers that qualify a position through `::`, nearest first."""
    found, i = [], pos
    for _ in range(depth):
        m = re.search(r"([A-Za-z_]\w*)\s*::\s*$", text[max(0, i - 80):i])
        if not m:
            break
        found.append(m.group(1))
        i = max(0, i - 80) + m.start()
    return found


def after(text, pos):
    """The first character behind a position that is no white space."""
    m = re.compile(r"\S").search(text, pos)
    return text[m.start()] if m else ""


def is_override(text, pos):
    """True when the declaration that starts at a position carries `override` before its body."""
    m = re.compile(r"[;{]").search(text, pos)
    return bool(m) and bool(re.search(r"\boverride\b", text[pos:m.start()]))


def migrate(text, names, report, calls):
    """The rewritten text of one file. `report` collects (line, message) for a hand, `calls` the places to
    check: a call of a constructor with a new argument list, and an access through a nested control."""
    counts = {}

    def count(old, new):
        counts[(old, new)] = counts.get((old, new), 0) + 1
        return new

    def include(m):
        path = m.group(2)
        for old, new in names.headers:
            if path == old or path.endswith("/" + old):
                return m.group(1) + count(old, new).join(path.rsplit(old, 1)) + m.group(3)
        return m.group(0)

    def rule(view, start, end, tok, line, notes, checks):
        """The new spelling of the identifier view[start:end]. `view` is the code without its comments, or
        one comment, so that the text in front of a name is never a comment."""
        op, nxt = before(view, start), after(view, end)
        if tok in names.enumerators and op == "::":
            quals = qualifier(view, start, 2)
            for enums, scope, new in names.enumerators[tok]:
                if quals and quals[0] in enums and (scope is None or (len(quals) > 1 and quals[1] in scope)):
                    return count(tok, new)
        named_type = op not in (".", "->") and not FILE_NAME.match(view, end) and view[start - 1:start] != "/"
        if tok in names.ambiguous_types and named_type:
            notes.append((line(start), f"`{tok}` is `{names.type_targets[tok]}` when it names the type of the "
                          f"library ({names.ambiguous_types[tok]})"))
            return tok
        if tok in names.types and named_type:
            tok = count(tok, names.types[tok])
        if tok in names.calls and op not in (".", "->") and CALL.match(view, end):
            checks.append((line(start), f"check the arguments of `{tok}`: {names.calls[tok]}"))
            return tok
        if tok in names.type_values:
            return tok
        if op == "::" and tok in names.factories:
            quals = qualifier(view, start)
            if quals and quals[0] in names.factory_classes:
                return count(tok, names.factories[tok])
        if nxt == "(":
            if op in (".", "->", "::") and tok in names.members:
                return count(tok, names.members[tok])
            if op in (".", "->") and tok in names.ambiguous_members:
                new, classes = names.ambiguous_members[tok]
                if EMPTY_CALL.match(view, end):                  # no arguments: a call, never an indexed field
                    return count(tok, new)
                notes.append((line(start), f"`.{tok}(...)` is `{new}()` on an object of " + listed(classes)
                              + ", and the word is also a field"))
                return tok
            if op == "" and tok in names.virtuals and is_override(view, start):
                return count(tok, names.virtuals[tok])
            if op not in (".", "->") and tok in names.functions:
                return count(tok, names.functions[tok])
            if op not in (".", "->") and tok in names.removed_functions:
                notes.append((line(start), f"`{tok}()` is gone: {names.removed_functions[tok]}"))
                return tok
        if op in (".", "->") and tok in names.nested:            # a nested control of 1.0
            member = NEXT_MEMBER.match(view, end)
            if not member:
                notes.append((line(start), f"`.{tok}` was a nested control. Its fields are fields of the control "
                              "itself now, and a whole control is assigned to that part of it: "
                              "`static_cast<Base&>(control) = value`"))
                return tok
            dead = names.nested_without_effect.get((tok, member.group(1)))
            if dead:
                notes.append((line(start), f"`.{tok}.{member.group(1)}`: {dead}"))
                return tok
            checks.append((line(start), f"`.{tok}.` left the access path, because `{member.group(1)}` is a field "
                           "of the control itself. Check that the object is a control of the library"))
            count(f".{tok}.", ".")
            return FLATTENED
        if op in (".", "->"):                                    # a field, also one that is indexed with ()
            if tok in names.removed or tok in names.ambiguous_fields:
                grouped = {}
                for struct, new in names.ambiguous_fields.get(tok, []):
                    grouped.setdefault(f"`{new}` in", []).append(struct)
                for struct, now in names.removed.get(tok, []):
                    grouped.setdefault(f"gone, use {now}, in", []).append(struct)
                parts = [f"{what} {listed(structs)}" for what, structs in grouped.items()]
                notes.append((line(start), f"`.{tok}` is " + ". It is ".join(parts)))
                return tok
            if tok in names.fields:
                return count(tok, names.fields[tok])
        return tok

    text = INCLUDE.sub(include, text)
    # the code with every comment blanked, at the same offsets and with the same line breaks
    code = LEX.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)) if m.group("comment") else m.group(0), text)

    def token(m):
        if m.group("id"):
            return rule(code, m.start(), m.end(), m.group("id"), lambda pos: code.count("\n", 0, pos) + 1,
                        report, calls)
        if m.group("comment"):                                   # rewritten like code, without a report
            comment = m.group("comment")
            return IDENTIFIER.sub(lambda c: rule(comment, c.start(), c.end(), c.group(0), lambda pos: 0, [], []),
                                  comment)
        return m.group(0)                                        # an include line or a literal stays

    new_text = LEX.sub(token, text)
    new_text = re.sub(re.escape(FLATTENED) + r"\s*\.\s*", "", new_text)
    # The namespace rule spans several names, so it runs on the whole text with every literal and include line
    # masked first: they come back as they were
    kept = []

    def mask(m):
        if m.group("literal") or m.group("include"):
            kept.append(m.group(0))
            return f"\x00{len(kept) - 1}\x00"
        return m.group(0)

    masked = LEX.sub(mask, new_text)
    masked = names.namespace.sub(lambda m: count(m.group(0), (m.group(1) or "") + "metrics"), masked)
    new_text = re.sub("\x00([0-9]+)\x00", lambda m: kept[int(m.group(1))], masked)
    return new_text, counts


def sources(paths):
    for path in paths:
        if os.path.isfile(path):
            yield path
            continue
        for folder, _, files in sorted(os.walk(path)):
            for name in sorted(files):
                if name.endswith(EXTENSIONS):
                    yield os.path.join(folder, name)


def main(argv):
    apply = "--apply" in argv
    paths = [a for a in argv if a != "--apply"]
    if not paths or any(a.startswith("-") for a in paths):
        print(__doc__.strip().split("\n\n")[1])
        return 2
    names = load_names()
    scanned = changed = rewrites = by_hand = to_check = 0
    for path in sources(paths):
        scanned += 1
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            text = handle.read()
        report, calls = [], []
        new_text, counts = migrate(text, names, report, calls)
        if not counts and not report and not calls:
            continue
        print(path)
        if counts:
            changed += 1
            rewrites += sum(counts.values())
            verb = "rewritten" if apply else "to rewrite"
            items = [f"{old} -> {new}" + (f" ({n})" if n > 1 else "") for (old, new), n in sorted(counts.items())]
            print(f"  {verb}: " + ", ".join(items))
            if apply:
                with open(path, "w", encoding="utf-8", errors="surrogateescape") as handle:
                    handle.write(new_text)
        by_hand += len(set(report))
        to_check += len(set(calls))
        for line, message in sorted(set(report) | set(calls)):
            print(f"  line {line}: {message}")
    verb = "rewritten" if apply else "to rewrite (run with --apply)"
    print(f"files scanned: {scanned}, with names {verb}: {changed}, names: {rewrites}, places for a hand: {by_hand}, "
          f"places to check: {to_check}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
