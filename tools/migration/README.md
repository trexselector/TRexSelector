# Migration table and script

The feature release gives the packages one set of names. This folder holds the data of the names that changed
and the two tools that read it, so the table for readers and the script for user code cannot disagree.

## Files

| File                    | Purpose                                                                                   |
| ----------------------- | ----------------------------------------------------------------------------------------- |
| `names_cpp.json`        | The names of C++ that changed, by kind. The source of the two tools.                      |
| `make_migration.py`     | Writes `MIGRATION.md` at the repository root from the data.                               |
| `migrate_cpp_names.py`  | Rewrites the old names in user code and reports the places that need a reader.            |

## Regenerate and check

```bash
python3 tools/migration/make_migration.py            # writes MIGRATION.md
python3 tools/migration/make_migration.py --check    # exit 1 when MIGRATION.md is out of date
```

`MIGRATION.md` is generated. A name is corrected in `names_cpp.json`, and the table is written again.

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
