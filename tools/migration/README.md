# Migration table and script

The feature release gives the packages one set of names. This folder holds the data of the names that changed
and the tools that read it, so the table for readers, the script for user code and the packages cannot disagree.

## Files

| File                     | Purpose                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------- |
| `names_cpp.json`         | The names of C++ that changed, by kind. The source of the table and of the script. |
| `names_python.json`      | The names of Python that changed, by kind. Exported from the Python package.       |
| `make_migration.py`      | Writes `MIGRATION.md` at the repository root from the two data files.              |
| `migrate_cpp_names.py`   | Rewrites the old names in C++ user code and reports the places that need a reader. |
| `export_names_python.py` | Writes `names_python.json` from the alias tables of the Python package.            |
| `names_r.json`           | The names of R that changed, by kind. Exported from the R package.                 |
| `export_names_r.R`       | Writes `names_r.json` from the old-name tables of the R package.                   |

## Regenerate and check

```bash
python3 tools/migration/make_migration.py            # writes MIGRATION.md
python3 tools/migration/make_migration.py --check    # exit 1 when MIGRATION.md is out of date
```

`MIGRATION.md` is generated. A name of C++ is corrected in `names_cpp.json`, and the table is written again.

## The data of Python

Python keeps every old name for one release, and the package holds them in the tables of
`trexselector._aliases`. `names_python.json` is exported from these tables, so a name is corrected in the
package and the file is written again, with the Python of an environment that holds the package of this tree.

```bash
python tools/migration/export_names_python.py            # writes names_python.json
python tools/migration/export_names_python.py --check    # exit 1 when names_python.json is out of date
python3 tools/migration/make_migration.py                # then the table
```

The test `test_the_migration_data_of_the_repository_agrees_with_the_package` of the Python package compares
the file with the package on every platform of the CI. Python has no script, because every old name runs and
its warning names the new one.

## The data of R

R keeps every old name for one release, and the package holds them in the tables of `R/deprecated.R`.
`names_r.json` is exported from these tables by the builder `R/TRexSelector/tests/testthat/helper-migration.R`,
with a library that holds the package of this tree.

```bash
Rscript tools/migration/export_names_r.R --lib <library>            # writes names_r.json
Rscript tools/migration/export_names_r.R --lib <library> --check    # exit 1 when names_r.json is out of date
python3 tools/migration/make_migration.py                           # then the table
```

The test `test-migration.R` of the R package compares the file with the package where the repository is
around, and it is skipped in R CMD check. R has no script, because every old name runs and its warning names
the new one.

## The script

```bash
python3 tools/migration/migrate_cpp_names.py path/to/code            # report only
python3 tools/migration/migrate_cpp_names.py --apply path/to/code    # rewrite the files in place
```

A path is a file or a folder, which is searched for C++ sources. The script rewrites a name only where it
cannot be mistaken, and `MIGRATION.md` lists its rules. Everything else is reported with file and line, and the
compiler reports what the script does not reach.

## The data

`names_cpp.json` lists per kind the old and the new name.

* `types`, `enum_types` and `enumerators` keep their old names as deprecated aliases in the library.
* `functions`, `members`, `family_members` and `fields` change without an alias.
* `ambiguous_types`, `ambiguous_members` and `common_field_words` name the words that are also something else,
  which the script reports and does not rewrite.
* `removed_fields` and `constructors` describe the controls that a constructor takes side by side.
* `virtual_guards` are the old virtual names that stay as `final` forwarders, and `headers` the old include
  paths that stay as forwarding headers.
