# The R data of MIGRATION.md: the old names of the tables of R/deprecated.R as the text of
# tools/migration/names_r.json. tools/migration/export_names_r.R writes the file with this builder, and
# test-migration.R compares the file with the package.

# A value as JSON: a list with names is an object, a list without names an array, a vector of length one a
# scalar.
.json <- function(x, indent = 0L) {
  pad <- strrep(" ", indent)
  inner <- strrep(" ", indent + 1L)
  if (is.list(x)) {
    if (length(x) == 0L) {
      return(if (is.null(names(x))) "[]" else "{}")
    }
    items <- vapply(x, .json, character(1), indent = indent + 1L, USE.NAMES = FALSE)
    if (is.null(names(x))) {
      return(paste0("[\n", paste0(inner, items, collapse = ",\n"), "\n", pad, "]"))
    }
    keys <- vapply(names(x), .json_string, character(1), USE.NAMES = FALSE)
    return(paste0("{\n", paste0(inner, keys, ": ", items, collapse = ",\n"), "\n", pad, "}"))
  }
  if (is.character(x)) {
    return(.json_string(x))
  }
  if (is.logical(x)) {
    return(if (isTRUE(x)) "true" else "false")
  }
  format(x)
}

.json_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

# The records of one table, list(list(<key> = ...), ...), in the order of the table.
.migration_rows <- function(table, row) {
  unname(Map(row, names(table), table))
}

.migration_data <- function() {
  t <- TRexSelector:::.old_names()
  nested <- function(table, owner_key, value_key = "new") {
    unlist(unname(Map(function(owner, pairs) {
      unname(Map(function(old, value) {
        stats::setNames(list(sub("^\\.", "", owner), old, unname(value)), c(owner_key, "old", value_key))
      }, names(pairs), pairs))
    }, names(t[[table]]), t[[table]])), recursive = FALSE)
  }
  constructor <- function(kind, value_key) {
    unlist(unname(Map(function(cls, entry) {
      unname(Map(function(old, value) {
        stats::setNames(list(paste0(cls, "$new"), old, unname(value)), c("owner", "old", value_key))
      }, names(entry[[kind]]), entry[[kind]]))
    }, names(t$constructor_arguments), t$constructor_arguments)), recursive = FALSE)
  }
  list(
    comment = "The names of R that changed. Exported from the package, see tools/migration/README.md.",
    from_version = "2.0.3",
    to_version = "2.1.0",
    functions = .migration_rows(t$functions, function(old, new) list(old = old, new = unname(new))),
    classes = .migration_rows(t$classes, function(old, entry) {
      list(old = old, class = sub("^\\.", "", entry[["class"]]), use = entry[["use"]])
    }),
    class_names = .migration_rows(t$class_names, function(new, old) list(old = unname(old), new = new)),
    methods = nested("methods", "class"),
    fields = nested("fields", "class"),
    arguments = c(nested("arguments", "owner"), nested("method_arguments", "owner"),
                  constructor("renamed", "new")),
    gone_arguments = c(nested("gone_arguments", "owner", "use"), constructor("gone", "use")),
    values = unlist(unname(Map(function(owner, arguments) {
      unlist(unname(Map(function(argument, pairs) {
        unname(Map(function(old, new) list(owner = owner, argument = argument, old = old, new = unname(new)),
                   names(pairs), pairs))
      }, names(arguments), arguments)), recursive = FALSE)
    }, names(t$values), t$values)), recursive = FALSE),
    objects = .migration_rows(t$objects, function(old, use) list(old = old, use = unname(use))),
    elements = nested("elements", "class"),
    call_shapes = .migration_rows(t$call_shapes, function(owner, entry) {
      list(owner = owner, old = entry[["old"]], new = entry[["new"]], note = entry[["note"]])
    })
  )
}

.migration_json <- function() {
  .json(.migration_data())
}
