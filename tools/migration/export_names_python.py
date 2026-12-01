#!/usr/bin/env python3
"""Write names_python.json, the Python data of MIGRATION.md, from the package.

    <python of an environment that holds the trexselector of this tree> tools/migration/export_names_python.py
    ... tools/migration/export_names_python.py --check    # exit 1 when names_python.json is out of date

The data is built by Python/trexselector/tests/migration_data.py from the alias tables of the package, the
source of every old name of Python. A test of the package compares the file with the package as well, so a
name is corrected in the package and the file is written again.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "names_python.json"
BUILDER = ROOT / "Python" / "trexselector" / "tests" / "migration_data.py"


def render():
    spec = importlib.util.spec_from_file_location("migration_data", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return json.dumps(module.build(), indent=1, ensure_ascii=False) + "\n"


def main(argv):
    text = render()
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("names_python.json is out of date: run tools/migration/export_names_python.py")
            return 1
        print("names_python.json is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {text.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
