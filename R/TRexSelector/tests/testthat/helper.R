# Run code as a user does, without the option of setup.R: an old name warns.
with_old_names <- function(code) {
  previous <- options(TRexSelector.old_names = "warn")
  on.exit(options(previous), add = TRUE)
  force(code)
}
