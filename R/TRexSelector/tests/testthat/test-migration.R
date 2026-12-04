# =======================================================================================
# The R data of MIGRATION.md agrees with the tables of the package
# =======================================================================================

test_that("the migration data of the repository agrees with the package", {
  root <- file.path(testthat::test_path(), "..", "..", "..", "..")
  file <- file.path(root, "tools", "migration", "names_r.json")
  skip_if_not(file.exists(file) && file.exists(file.path(root, "R", "TRexSelector", "DESCRIPTION")),
              "the repository is not around")
  expect_identical(readLines(file, encoding = "UTF-8"), strsplit(.migration_json(), "\n", fixed = TRUE)[[1]],
                   info = "Write the file again with tools/migration/export_names_r.R.")
})


test_that("the migration data holds every old name of the tables", {
  tables <- TRexSelector:::.old_names()
  data <- .migration_data()
  expect_length(data$functions, length(tables$functions))
  expect_length(data$classes, length(tables$classes))
  expect_length(data$class_names, length(tables$class_names))
  expect_length(data$methods, sum(lengths(tables$methods)))
  expect_length(data$fields, sum(lengths(tables$fields)))
  renamed <- sum(vapply(tables$constructor_arguments, function(e) length(e$renamed), 1L))
  gone <- sum(vapply(tables$constructor_arguments, function(e) length(e$gone), 1L))
  expect_length(data$arguments, sum(lengths(tables$arguments)) + sum(lengths(tables$method_arguments)) + renamed)
  expect_length(data$gone_arguments, sum(lengths(tables$gone_arguments)) + gone)
  expect_length(data$values, sum(vapply(tables$values, function(v) sum(lengths(v)), 1L)))
  expect_length(data$objects, length(tables$objects))
  expect_length(data$elements, sum(lengths(tables$elements)))
  expect_length(data$call_shapes, length(tables$call_shapes))
  # The text is JSON that names every old name once per row
  text <- .migration_json()
  expect_match(text, "\"old\": \"TLARS_Solver\"", fixed = TRUE)
  expect_match(text, "\"owner\": \"TRexDASelector$new\"", fixed = TRUE)
})
