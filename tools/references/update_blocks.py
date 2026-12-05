#!/usr/bin/env python3
"""Rewrite the rendered reference blocks of the sources after a change of references.bib or of the renderer.

Usage, from the repository root:
    python3 tools/references/update_blocks.py --old-rev HEAD            # report what would change
    python3 tools/references/update_blocks.py --old-rev HEAD --write    # rewrite the blocks in place

The renderer and the bibliography of OLD-REV (a git revision) give the old text of every entry. An entry is
found by its authors and the opening of its title, its extent by the continuation lines that follow (two
more spaces of indent), and its wrap width by rewrapping the text that stands there. It is replaced by the
new rendering with the same line prefix and width. Code after the closing quote of a C++ string literal
(`")`, `",`) is kept. An entry whose text does not start with the old rendering is reported, not changed,
so hand-written citations stay untouched. The generated copies (the vendored R sources, man/, the .pyi
stubs, inst/CITATION and the READMEs, whose blocks rerender_readme_blocks.py writes) are left to their own
tools.
"""

import argparse
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_references as new_rr  # noqa: E402

SOURCES = ["cpp/src", "R/TRexSelector/R", "Python/trexselector/src/trexselector"]
SUFFIXES = {".hpp", ".h", ".cpp", ".R", ".py"}
SKIP = ("R/TRexSelector/src/", "/_core/")
WIDTHS = range(60, 131)
PREFERRED = (110, 100, 120)   # the widths the blocks were written with, when several reproduce a block


def git_show(rev, path):
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    return out.stdout


def load_old_renderer(rev):
    code = git_show(rev, "tools/references/render_references.py")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle:
        handle.write(code)
    spec = importlib.util.spec_from_file_location("old_render_references", handle.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def files():
    out = subprocess.run(["git", "ls-files", *SOURCES], cwd=ROOT, capture_output=True, text=True, check=True)
    for name in out.stdout.splitlines():
        if Path(name).suffix in SUFFIXES and not any(s in name for s in SKIP):
            yield name


def identity(flat, entry, old_rr):
    """Authors and the full title with the character after it: unique per entry, and untouched by later
    bib edits of the venue, the pages or the DOI."""
    title = old_rr.latex_to_text(entry.get("title", ""))
    at = flat.find(title) if title else -1
    return flat if at < 0 else flat[:at + len(title) + 2]


def extent(lines, i, at, literal):
    """Lines, texts and trailing code of the entry whose first line is lines[i]."""
    if literal:
        prefix = lines[i][:at - 1]
        pattern = re.compile(re.escape(prefix) + r'"(.*)\\n"(.*)$')
    else:
        prefix = lines[i][:at]
        pattern = re.compile(re.escape(prefix) + r"(.*)$")
    texts, tail, j = [], "", i
    while j < len(lines):
        match = pattern.match(lines[j])
        if not match:
            break
        body = match.group(1).replace('\\"', '"').replace("\\\\", "\\") if literal else match.group(1)
        if j > i and not re.match(r"  \S", body):
            break
        texts.append(body if j == i else body[2:])
        j += 1
        if literal:
            tail = match.group(2)
            if tail.strip():
                break
    return prefix, j - i, texts, tail


def width_of(texts, prefix, literal, old_rr):
    """The width that reproduces the existing wrap of the entry."""
    joined = " ".join(texts)
    want = texts[:1] + ["  " + t for t in texts[1:]]
    widths = [w for w in WIDTHS
              if old_rr._wrap(joined, w - len(prefix) - (4 if literal else 0)) == want]
    if not widths:
        return None
    return next((w for w in PREFERRED if w in widths), max(widths))


def find_places(lines, key, old_rr, old_entries):
    """Every (start, length, fmt, prefix, width, tail, stale) where the entry of key stands."""
    flat = old_rr.render(old_entries[key])
    ident = identity(flat, old_entries[key], old_rr)
    heads = {flat[:30], flat[:30].replace('"', '\\"')}   # plain, and inside a C++ string literal
    places = []
    for i, line in enumerate(lines):
        at = max(line.find(head) for head in heads)
        if at < 0:
            continue
        literal = line[:at].endswith('"')
        prefix, length, texts, tail = extent(lines, i, at, literal)
        joined = " ".join(texts)
        if not joined.startswith(ident):
            continue
        width = width_of(texts, prefix, literal, old_rr)
        places.append((i, length, "pylit" if literal else "cpp", prefix, width, tail, joined != flat))
    return places


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old-rev", default="HEAD", help="git revision of the old renderer and bibliography")
    parser.add_argument("--write", action="store_true", help="rewrite the files (default: report only)")
    args = parser.parse_args()

    old_rr = load_old_renderer(args.old_rev)
    old_entries = old_rr.parse_bib(git_show(args.old_rev, "references.bib"))
    new_entries = new_rr.parse_bib((ROOT / "references.bib").read_text(encoding="utf-8"))
    missing = sorted(set(old_entries) - set(new_entries))
    if missing:
        sys.exit(f"keys gone from references.bib: {', '.join(missing)}")

    idents = {}
    for key, entry in old_entries.items():
        idents.setdefault(identity(old_rr.render(entry), entry, old_rr), []).append(key)
    shared = [keys for keys in idents.values() if len(keys) > 1]
    if shared:
        sys.exit(f"entries that cannot be told apart: {shared}")

    found = changed = stale = 0
    problems = []
    for name in files():
        path = ROOT / name
        lines = path.read_text(encoding="utf-8").split("\n")
        places = []
        for key in old_entries:
            places += [(p, key) for p in find_places(lines, key, old_rr, old_entries)]
        if not places:
            continue
        spans = sorted((p[0], p[0] + p[1], key) for p, key in places)
        for (a0, a1, ka), (b0, b1, kb) in zip(spans, spans[1:]):
            if b0 < a1:
                sys.exit(f"{name}:{b0 + 1}: the entries {ka} and {kb} overlap, nothing written")
        file_changed = 0
        for (start, length, fmt, prefix, width, tail, was_stale), key in sorted(places, reverse=True):
            if width is None:
                problems.append(f"{name}:{start + 1}: {key}, no width reproduces the wrap")
                continue
            new = new_rr.render_block(new_entries, [key], fmt, width, prefix).split("\n")
            new[-1] += tail
            stale += was_stale
            if new != lines[start:start + length]:
                lines[start:start + length] = new
                file_changed += 1
        found += len(places)
        changed += file_changed
        print(f"{name}: {len(places)} entries, {file_changed} changed")
        if args.write and file_changed:
            path.write_text("\n".join(lines), encoding="utf-8")
    for problem in problems:
        print("PROBLEM", problem)
    print(f"=== {found} entries found, {stale} older than the bibliography of {args.old_rev}, {changed} changed"
          + ("" if args.write else " (report only)"))


if __name__ == "__main__":
    main()
