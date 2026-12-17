# =======================================================================================
# The files of the memory-mapped matrices of the tests leave once their handles are gone
# =======================================================================================

# The file runs last, as testthat runs the files in alphabetical order. Windows does not
# remove a file that a mapping holds, and a handle keeps its mapping until the garbage
# collector releases it, so the on.exit(unlink()) of a test can leave its file behind there.
# Two collections release the handles of the earlier tests and the objects that held them.

test_that("no file of a memory-mapped matrix of the tests stays behind once its handle is gone", {
  invisible(gc())
  invisible(gc())
  left <- list.files(tempdir(), pattern = "\\.bin$", full.names = TRUE)
  unlink(left)
  expect_identical(left[file.exists(left)], character(0))
})
