# =============================================================================
# deprecated.R - Old names that stay for one release
# =============================================================================
#
# The naming pass gives the package the names that C++ and Python carry as well.
# Every old name stays for one release: it warns with a "deprecatedWarning" that
# names the new name, and then it does what the new name does. The tables of
# this file hold the old names, and .install_old_names() puts them in place.

# -----------------------------------------------------------------------------
# The tables of the old names
# -----------------------------------------------------------------------------

# Old function names, c(old = "new"): both are exported functions.
.OLD_FUNCTIONS <- c(
  trex_fdp = "metric_fdp",
  trex_tpp = "metric_tpp",
  trex_precision = "metric_precision",
  trex_recall = "metric_recall",
  trex_fdp_dense = "metric_fdp_dense",
  trex_tpp_dense = "metric_tpp_dense"
)

# Old exported class names, list(old = c(class = "<generator>", use = "<function>")):
# the generator is the internal R6 generator, the function constructs its objects.
.OLD_CLASSES <- list()

# Old active fields of the R6 classes, list(<generator> = c(old = "new")).
.OLD_FIELDS <- list()

# Old argument names, list(<function> = c(old = "new")).
.OLD_ARGUMENTS <- list(
  mem_matrix_from = c(mat = "data")
)

# Arguments that are gone, list(<function> = c(old = "<what to use>")).
.GONE_ARGUMENTS <- list()

# Old strings of an option, list(<function> = list(<argument> = c(old = "NEW"))).
# The new string is the enumerator of C++ and Python, which R takes in any case.
.OLD_VALUES <- list(
  mem_matrix = list(mode = c(readonly = "READ_ONLY", readwrite = "READ_WRITE"))
)


# -----------------------------------------------------------------------------
# Shims: each helper builds an object that stands under an old name
# -----------------------------------------------------------------------------

# An environment on top of the frame of a caller, in which a function is found
# under its name. A call that is evaluated there carries the name, so an error
# of the function shows the name and not the code of the function.
.named_scope <- function(name, fn, frame) {
  scope <- new.env(parent = frame)
  assign(name, fn, envir = scope)
  scope
}

# A function under an old name: it has the arguments of the new function, warns
# and calls the new function with the arguments as they were given.
.deprecated_function <- function(old, new, envir = parent.frame()) {
  # The shim is called later, so nothing stays as a promise on a variable of the caller
  force(old)
  target <- get(new, envir = envir, mode = "function")
  shim <- function() {
    .warn_deprecated(paste0(old, "()"), paste0(new, "()"))
    call <- match.call()
    call[[1L]] <- as.name(new)
    eval(call, .named_scope(new, target, parent.frame()))
  }
  formals(shim) <- formals(target)
  shim
}

# An active field under an old name of an R6 class: reading and writing it
# warns and reads or writes the new field. R6 gives the function the
# environment of the object, so the names are written into its body.
.deprecated_active <- function(class_name, old, new) {
  shim <- function(value) NULL
  body(shim) <- bquote({
    .warn_deprecated(paste0(.(class_name), "$", .(old)), .(new))
    if (missing(value)) {
      self[[.(new)]]
    } else {
      self[[.(new)]] <- value
    }
  })
  shim
}

# An R6 generator under an old class name: its objects carry the class of the
# internal generator, and $new() warns and names the function to use. A class
# of a user that inherits from the old name keeps working.
.deprecated_class <- function(old, generator, use) {
  # R6 reads the generator when the first object is built, so it is fixed here
  force(generator)
  # The body is a quoted expression with the names written in, as for an active
  # field. In a plain function of this file the code check of R reads "super"
  # as a free variable.
  initialize <- function(...) NULL
  body(initialize) <- bquote({
    .warn_deprecated(paste0(.(old), "$new()"), paste0(.(use), "()"))
    super$initialize(...)
  })
  R6::R6Class(
    classname = NULL,
    inherit = generator,
    public = list(initialize = initialize),
    parent_env = environment()
  )
}


# -----------------------------------------------------------------------------
# Arguments: an old name warns, an argument that is gone stops
# -----------------------------------------------------------------------------

# The text of the error for a name that is gone.
.gone_text <- function(old, use) {
  paste0(old, " is gone. Use ", use, ".")
}

# Give the named arguments of a call their new names. An old name warns, and an
# old name beside its new name is an error.
.rename_arguments <- function(owner, given, renamed) {
  for (old in intersect(names(given), names(renamed))) {
    new <- renamed[[old]]
    if (new %in% names(given)) {
      stop(owner, "() got the argument '", new, "' and its old name '", old, "'.", call. = FALSE)
    }
    .warn_deprecated(paste0("The argument ", old), new)
    names(given)[names(given) == old] <- new
  }
  given
}

# Stop when a call names an argument that is gone, with what to use.
.refuse_arguments <- function(owner, given, gone) {
  for (old in intersect(names(given), names(gone))) {
    stop(.gone_text(paste0("The argument ", old, " of ", owner, "()"), gone[[old]]), call. = FALSE)
  }
  invisible(NULL)
}

# A function that takes the old argument names of fn as well: it has the
# arguments of fn and "...", renames or refuses the old names and calls fn.
# An argument that fn does not know is refused by fn itself.
.with_old_arguments <- function(owner, fn, renamed = NULL, gone = NULL) {
  force(owner)
  force(fn)
  force(renamed)
  force(gone)
  wrapper <- function() {
    call <- match.call(expand.dots = TRUE)
    arguments <- as.list(call)[-1L]
    .refuse_arguments(owner, arguments, gone)
    arguments <- .rename_arguments(owner, arguments, renamed)
    eval(as.call(c(list(as.name(owner)), arguments)), .named_scope(owner, fn, parent.frame()))
  }
  formals(wrapper) <- formals(fn)
  if (!"..." %in% names(formals(wrapper))) {
    formals(wrapper) <- c(formals(wrapper), alist(... = ))
  }
  wrapper
}


# -----------------------------------------------------------------------------
# Installation
# -----------------------------------------------------------------------------

# Put every old name of the tables in place in envir, the namespace of the
# package when it is built. The tables are arguments, so a test can pass its own.
.install_old_names <- function(envir,
                               functions = .OLD_FUNCTIONS,
                               classes = .OLD_CLASSES,
                               fields = .OLD_FIELDS,
                               arguments = .OLD_ARGUMENTS,
                               gone = .GONE_ARGUMENTS) {
  for (owner in union(names(arguments), names(gone))) {
    fn <- get(owner, envir = envir, mode = "function")
    assign(owner, .with_old_arguments(owner, fn, arguments[[owner]], gone[[owner]]), envir = envir)
  }
  for (old in names(functions)) {
    assign(old, .deprecated_function(old, functions[[old]], envir), envir = envir)
  }
  for (generator_name in names(fields)) {
    generator <- get(generator_name, envir = envir)
    for (old in names(fields[[generator_name]])) {
      generator$set("active", old,
                    .deprecated_active(generator$classname, old, fields[[generator_name]][[old]]),
                    overwrite = TRUE)
    }
  }
  for (old in names(classes)) {
    entry <- classes[[old]]
    assign(old, .deprecated_class(old, get(entry[["class"]], envir = envir), entry[["use"]]), envir = envir)
  }
  invisible(NULL)
}

# The tables as one list, for the migration data and its test.
.old_names <- function() {
  list(functions = .OLD_FUNCTIONS, classes = .OLD_CLASSES, fields = .OLD_FIELDS,
       arguments = .OLD_ARGUMENTS, gone_arguments = .GONE_ARGUMENTS, values = .OLD_VALUES)
}
