# =============================================================================
# utils.R - Utility functions for TRexSelector
# =============================================================================

#' @importFrom Rcpp evalCpp
NULL


# ---------------------------------------------------------------------------
# Internal: enforce double (REALSXP) storage before passing to the C++ glue.
#
# The zero-copy selector/PCA endpoints take the R buffer directly and, for
# selectors, write the de-normalized matrix back into it on destruction. They
# therefore require a REALSXP buffer: an integer matrix would otherwise be
# silently coerced to a throwaway double copy inside Rcpp, so the write-back
# (and any in-place normalization) would land on the copy instead of the
# caller's matrix. We coerce here, visibly and once, rather than let that
# happen invisibly in C++. A matrix already stored as double is passed through
# untouched (no copy), so large double inputs stay zero-copy.
# ---------------------------------------------------------------------------

.as_double_matrix <- function(X, arg = "X") {
  if (!is.matrix(X)) X <- as.matrix(X)
  if (storage.mode(X) != "double") storage.mode(X) <- "double"
  X
}

.as_double_vector <- function(y, arg = "y") {
  if (storage.mode(y) != "double") storage.mode(y) <- "double"
  y
}


# ---------------------------------------------------------------------------
# Internal: the errors of the data normalizer in the positions of R.
#
# The C++ core counts rows and columns from 0 and says so in its messages.
# R counts from 1, so the positions are raised by one and the scaling mode is
# spelled as the argument of trex_control().
# ---------------------------------------------------------------------------

.raise_positions <- function(msg, pattern, template) {
  parts <- regmatches(msg, regexec(pattern, msg, perl = TRUE))[[1]]
  if (length(parts) == 0L) return(msg)
  numbers <- as.list(as.numeric(parts[-1]) + 1)
  sub(pattern, do.call(sprintf, c(list(template), numbers)), msg, perl = TRUE)
}

# The texts of a cut of a linkage matrix close with a note that their merges and ids count from 0: R counts
# both from 1, so the numbers behind "merge", "cluster id", "cluster" and in the valid range move up by one.
# A size and n_objects stay.
.one_based_cut <- function(msg) {
  note <- " Merges and ids count from 0."
  if (!endsWith(msg, note)) return(msg)
  msg <- substr(msg, 1L, nchar(msg) - nchar(note))
  shift <- function(text, pattern) {
    found <- gregexpr(pattern, text, perl = TRUE)[[1]]
    if (found[1L] == -1L) return(text)
    starts <- attr(found, "capture.start")
    lengths <- attr(found, "capture.length")
    for (k in rev(seq_along(found))) {
      for (g in rev(seq_len(ncol(starts)))) {
        from <- starts[k, g]
        to <- from + lengths[k, g] - 1L
        value <- as.numeric(substr(text, from, to)) + 1
        text <- paste0(substr(text, 1L, from - 1L), format(value, digits = 15), substr(text, to + 1L, nchar(text)))
      }
    }
    text
  }
  msg <- shift(msg, "merge (-?[0-9]+)")
  msg <- shift(msg, "cluster id (-?[0-9.]+(?:e[-+]?[0-9]+)?)")
  msg <- shift(msg, "cluster (-?[0-9]+) with itself")
  shift(msg, "valid: (-?[0-9]+) \\.\\. (-?[0-9]+)")
}

.one_based_message <- function(msg) {
  msg <- .one_based_cut(msg)
  if (!grepl("0-based", msg, fixed = TRUE)) return(msg)
  msg <- .raise_positions(msg, "column ([0-9]+) \\(0-based\\)", "column %.0f")
  msg <- .raise_positions(msg, "variable ([0-9]+) \\(0-based\\)", "variable %.0f")
  msg <- .raise_positions(msg, "X\\(([0-9]+), ([0-9]+)\\)", "X[%.0f, %.0f]")
  msg <- .raise_positions(msg, "D\\(([0-9]+), ([0-9]+)\\)", "D[%.0f, %.0f]")
  msg <- .raise_positions(msg, "Y\\(([0-9]+), ([0-9]+)\\)", "Y[%.0f, %.0f]")
  msg <- .raise_positions(msg, "data\\(([0-9]+), ([0-9]+)\\)", "data[%.0f, %.0f]")
  msg <- .raise_positions(msg, "impute column ([0-9]+) before", "impute column %.0f before")
  msg <- .raise_positions(msg, "y\\(([0-9]+)\\)", "y[%.0f]")
  msg <- sub("; 0-based ind(ex|ices)", "", msg)
  gsub("ScalingMode::(L2|ZSCORE|NONE)", "scaling_mode = \"\\1\"", msg)
}

# A list as a record of the package: its class and the shared class trex_record, whose $ and [[ give an old
# element name its value and whose print lists the elements.
.record <- function(x, class) {
  structure(x, class = c(class, "trex_record"))
}


.r_positions <- function(expr) {
  tryCatch(expr, error = function(e) {
    msg <- .one_based_message(conditionMessage(e))
    # any other error passes as it is
    if (identical(msg, conditionMessage(e))) stop(e)
    # The reworded text keeps the classes of the error, so a handler for its C++ class still takes it
    stop(structure(class = class(e), list(message = msg, call = NULL)))
  })
}


# ---------------------------------------------------------------------------
# Internal: the deprecation warning of the package.
#
# The warning has the class "deprecatedWarning", as .Deprecated() raises it,
# and carries the old name and its replacement. Under the option
# TRexSelector.old_names = "error" the call stops with a "deprecatedError".
# ---------------------------------------------------------------------------

.warn_deprecated <- function(old, new) {
  text <- paste0(old, " is deprecated. Use ", new, ".")
  mode <- getOption("TRexSelector.old_names", "warn")
  if (identical(mode, "error")) {
    stop(errorCondition(
      text,
      old = old, new = new, package = "TRexSelector",
      class = "deprecatedError", call = NULL
    ))
  }
  if (!identical(mode, "warn")) {
    stop("The option TRexSelector.old_names is \"warn\" or \"error\".", call. = FALSE)
  }
  warning(warningCondition(
    text,
    old = old, new = new, package = "TRexSelector",
    class = "deprecatedWarning", call = NULL
  ))
  invisible(NULL)
}

# ---------------------------------------------------------------------------
# Internal: the texts that the package raises itself.
#
# A text reads "<head>: <sentence>" and is raised without a call, as a text
# of the C++ library arrives. The head is the name the library uses for the
# object, and the name of the R function where only R has it.
# ---------------------------------------------------------------------------

# Name the head of the texts that are raised below the calling function.
.owns_texts <- function(head) {
  assign(".trex_text_head", head, envir = parent.frame())
}

# The head of a text: the one that the outermost function in the chain of callers named, so a control
# function that builds on another one keeps its own name in front. The chain follows the calling frames
# and not the stack, which also holds the function whose argument is evaluated at the moment.
.text_head <- function() {
  head <- NULL
  parents <- sys.parents()
  at <- sys.nframe()
  while (at > 0L) {
    named <- sys.frame(at)[[".trex_text_head"]]
    if (!is.null(named)) {
      head <- named
    }
    at <- parents[at]
  }
  head
}

# Stop with a text of the package: the head, the sentence, no call.
.stop_text <- function(...) {
  head <- .text_head()
  stop(if (!is.null(head)) paste0(head, ": "), ..., call. = FALSE)
}

# What a value is, for the end of a text on an argument of the wrong type.
.what_is <- function(value) {
  if (is.null(value)) return("NULL")
  if (inherits(value, "mmap_matrix")) return("a memory-mapped matrix")
  if (is.data.frame(value)) return("a data.frame")
  if (is.matrix(value)) return(paste0("a matrix in ", storage.mode(value), " storage"))
  if (is.atomic(value) && !is.object(value)) {
    kind <- if (is.numeric(value)) "numeric" else typeof(value)
    if (length(value) != 1L) return(paste0("a ", kind, " vector of length ", length(value)))
    return(switch(kind, numeric = "a number", character = "a string", logical = "a logical value",
                  paste0("a ", kind, " value")))
  }
  if (is.function(value)) return("a function")
  if (is.list(value) && !is.object(value)) return("a list")
  paste("an object of class", class(value)[1L])
}

# A value as a text shows it: a string in quotes, a number with its digits, and else what it is.
.shown <- function(value) {
  if (is.atomic(value) && length(value) == 1L && is.na(value)) return("NA")
  if (is.character(value) && length(value) == 1L) return(paste0("\"", value, "\""))
  if (is.numeric(value) && length(value) == 1L) return(format(value, digits = 15))
  .what_is(value)
}

# Stop on a write to a field of a class that is read-only.
.read_only <- function(self, field) {
  stop(class(self)[1L], ": ", field, " is read-only.", call. = FALSE)
}

# Stop unless value is a single number of at least `least`.
.at_least <- function(value, name, least) {
  if (!(is.numeric(value) && length(value) == 1L && !is.na(value) && value >= least)) {
    .stop_text(name, " must be >= ", least, ". Got: ", .shown(value))
  }
  invisible(value)
}

# Stop on a logical flag in the place of a number, which the glue would read as 1 or 0. A missing value
# alone passes on to the check of the glue, which names it.
.no_flags <- function(...) {
  values <- list(...)
  for (name in names(values)) {
    if (is.logical(values[[name]]) && !all(is.na(values[[name]]))) {
      .stop_text(name, " must be numeric. Got: ", .what_is(values[[name]]))
    }
  }
  invisible(NULL)
}

# Stop on a logical flag at every argument of the calling function whose default is a number, as
# .no_flags() does for one argument. A control function or a method calls it first, after its head.
.no_flags_at_numbers <- function() {
  caller <- sys.function(sys.parent())
  frame <- parent.frame()
  defaults <- formals(caller)
  for (name in setdiff(names(defaults), "...")) {
    # a missing default must not be bound to a variable, so the list is read in place
    if (!(is.numeric(defaults[[name]]) || is.call(defaults[[name]]))) next
    number <- tryCatch(eval(defaults[[name]], baseenv()), error = function(e) NULL)
    if (!(is.numeric(number) && length(number) == 1L)) next
    value <- get(name, envir = frame)
    if (is.logical(value) && !all(is.na(value))) {
      .stop_text(name, " must be numeric. Got: ", .what_is(value))
    }
  }
  invisible(NULL)
}

# Stop unless every argument is numeric. An argument is passed by its name, which the text shows.
.numeric_arguments <- function(...) {
  values <- list(...)
  for (name in names(values)) {
    if (!is.numeric(values[[name]])) {
      .stop_text(name, " must be numeric. Got: ", .what_is(values[[name]]))
    }
  }
  invisible(NULL)
}

# Stop unless filename is a single string.
.filename_argument <- function(filename) {
  if (!is.character(filename) || length(filename) != 1L || is.na(filename)) {
    .stop_text("filename must be a single string. Got: ", .what_is(filename))
  }
  invisible(filename)
}

# The indices of one dimension of a memory-mapped matrix, which the block interface of the library
# takes as one run: inside the matrix, consecutive and ascending.
.mem_index <- function(index, size, what, rows, cols) {
  # as.integer() would read TRUE as 1, the class of a logical where a number belongs; a lone NA goes on to the
  # check of the bounds
  if (is.logical(index) && !all(is.na(index))) {
    .stop_text("the ", what, " index must be numeric. Got: ", .what_is(index))
  }
  index <- as.integer(index)
  bad <- index[is.na(index) | index <= 0L | index > size]
  if (length(bad) > 0L) {
    .stop_text("the ", what, " index ", bad[1L], " is out of bounds of the ", rows, " x ", cols, " matrix.")
  }
  if (length(index) > 1L && !all(diff(index) == 1L)) {
    .stop_text("the ", what, " indices must be consecutive and ascending, as 3:7 is.")
  }
  index
}

# ---------------------------------------------------------------------------
# Internal: the enumerator that a string names.
#
# R takes an enumerator of C++ and Python as a string in any case. An old
# string warns and gives its enumerator, in any case as well, and so does an
# old number, such as the integer code of the versions before.
# ---------------------------------------------------------------------------

.match_enum <- function(value, choices, what, old = NULL) {
  if (is.character(value) && length(value) == 1L && !is.na(value)) {
    key <- toupper(value)
    if (key %in% choices) {
      return(key)
    }
    at <- match(key, toupper(names(old)))
    if (!is.na(at)) {
      .warn_deprecated(paste0(what, " = \"", value, "\""), paste0("\"", old[[at]], "\""))
      return(old[[at]])
    }
  } else if (is.numeric(value) && length(value) == 1L && !is.na(value)) {
    at <- match(as.character(value), names(old))
    if (!is.na(at)) {
      .warn_deprecated(paste0(what, " = ", value), paste0("\"", old[[at]], "\""))
      return(old[[at]])
    }
  }
  .stop_text(what, " must be one of ", paste0("\"", choices, "\"", collapse = ", "),
             ", in any case. Got: ", .shown(value))
}

# The deprecated selection mode of BT, NN and prior groups that reaches a selector.
.warn_bt_selection_mode <- function(da_control) {
  if (is.list(da_control) && identical(da_control$bt_selection_mode, "RFaithful")) {
    .warn_deprecated("bt_selection_mode = \"RFaithful\"", "the default \"FeasibleOnly\"")
  }
  invisible(NULL)
}


#' @title Apply the T-Rex data normalization to a design
#'
#' @description The selectors' own preprocessing as a user-callable helper:
#'   the same code path a selector runs at construction for the given
#'   \code{scaling_mode}. Use it to pre-normalize a design and then run a
#'   selector with \code{trex_control(scaling_mode = "NONE")} (the selection
#'   is identical to running the raw design under \code{"L2"}), to inspect
#'   the centering and scaling parameters, or to validate a design before a
#'   long run. The inputs are copied and left untouched.
#'
#' @param X Numeric design matrix (n x p).
#' @param y Numeric response vector (length n).
#' @param scaling_mode One of \code{"L2"} (default; center, divide by the
#'   column L2 norm), \code{"ZSCORE"} (center, divide by the sample SD) or
#'   \code{"NONE"} (copies equal the inputs; identity parameters), in any case.
#' @param eps Dead-column threshold on the working L2 norm (default 1e-6,
#'   the selectors' default solver tolerance).
#' @param n_threads Integer, the thread budget of the column passes
#'   (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1).
#'
#' @return A list of class \code{NormalizedDesign} with \code{X} and \code{y}
#'   (the normalized copies) and \code{params}, a list of class
#'   \code{NormalizationParams} with \code{scaling_mode}, \code{X_means},
#'   \code{X_scales} (the per-column divisors: L2 norms for \code{"L2"},
#'   sample SDs for \code{"ZSCORE"}, ones for \code{"NONE"}) and
#'   \code{y_mean}. The reads \code{d$X_means}, \code{d$X_scales} and
#'   \code{d$y_mean} of the earlier flat list warn and give the value of
#'   \code{d$params}.
#'
#' @details Errors when \code{X} and \code{y} differ in their number of rows,
#'   on a non-finite entry or a dead column (constant under \code{"L2"} /
#'   \code{"ZSCORE"}, all-zero under \code{"NONE"}), naming the column.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(200), 40, 5)
#' y <- X[, 1] + rnorm(40)
#' d <- trex_normalize_design(X, y)
#' colMeans(d$X)            # ~ 0
#' sqrt(colSums(d$X^2))     # 1
#' d$params$X_scales        # the column L2 norms of the centered X
#'
#' @family T-Rex selectors and controls
#' @export
trex_normalize_design <- function(X, y, scaling_mode = "L2", eps = 1e-6, n_threads = NULL) {
  .owns_texts("trex_normalize_design")
  scaling_mode <- .match_enum(scaling_mode, c("L2", "ZSCORE", "NONE"), "scaling_mode")
  X <- .as_double_matrix(X)
  y <- .as_double_vector(y)
  d <- .r_positions(rcpp_normalize_design(X, y, scaling_mode, eps, resolve_n_threads(n_threads)))
  d$params <- .record(d$params, "NormalizationParams")
  .record(d, "NormalizedDesign")
}


#' @title Convert R Matrix to System Memory Mapped Matrix
#'
#' @description Writes a numeric matrix to a binary memory-mapped file on disk and returns
#'              a \code{MemoryMappedMatrix} handle pointing to it.
#'
#' @param data A \code{numeric} \code{matrix}.
#' @param filename String destination file path. A file that exists is replaced. Windows can refuse to
#'   replace a file that an open matrix maps, so close that matrix first with [mem_close()].
#' @param ... Takes the old name \code{mat} of the argument \code{data} for one release. The old
#'   name is deprecated and warns.
#'
#' @return A \code{MemoryMappedMatrix} / \code{mmap_matrix} object backed by \code{filename}.
#'
#' @references
#' F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems with five million
#'   variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt. Process.
#'   (CAMSAP), 2023, pp. 116–120, doi: 10.1109/CAMSAP58249.2023.10403478.
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mm <- mem_matrix_from(mat, f)
#' print(mm)
#' }
#'
#' @family memory-mapped matrices
#' @export
mem_matrix_from <- function(data, filename) {
  .owns_texts("mem_matrix_from")
  if (!is.matrix(data) || !is.numeric(data)) {
    .stop_text("data must be a numeric matrix. Got: ", .what_is(data))
  }
  # An integer matrix is written as double: coerce explicitly (one copy in R)
  # rather than letting the binding make a hidden one.
  if (storage.mode(data) != "double") storage.mode(data) <- "double"
  .filename_argument(filename)

  convert_to_memory_mapped_matrix(data, filename)
  mem_matrix(filename, nrow(data), ncol(data))
}


#' @title Memory-Mapped Matrix Object
#'
#' @description S3 object wrapping an external pointer to a Cpp MemoryMappedMatrix.
#'
#' @details A file serves one writer at a time. Do not run several selectors
#'   or T-solvers that standardize the file in place on one file at the same
#'   time, neither through a second handle in one session nor in several
#'   processes. Each would change the data the other works on, and the
#'   results come out wrong. To use one design in several processes at once,
#'   pre-normalize it with \code{\link{trex_normalize_design}}, open the file
#'   in "READ_ONLY" mode and run every selector with
#'   \code{scaling_mode = "NONE"}.
#'
#' @param filename Path to binary mmap file
#' @param rows Number of rows
#' @param cols Number of columns
#' @param mode Access mode: \code{"READ_ONLY"} or \code{"READ_WRITE"}
#'   (default), in any case. A string that names neither of the two is an
#'   error. The old strings \code{"readonly"} and \code{"readwrite"} stay
#'   for one release and warn. Code that
#'   writes into the matrix needs "READ_WRITE": a selector that standardizes
#'   the design in place and restores it (\code{scaling_mode} \code{"L2"}
#'   or \code{"ZSCORE"}), a T-solver with \code{normalize} or
#'   \code{intercept} on, \code{TRexSPCASelector} and the in-place
#'   scalers. Code that only reads accepts "READ_ONLY" as well: a selector
#'   under \code{scaling_mode = "NONE"}, a T-solver with \code{normalize}
#'   and \code{intercept} off, and the fits that say so.
#'
#' @return Object of classes \code{MemoryMappedMatrix} and \code{mmap_matrix} (S3 XPtr wrapper)
#'
#' @references
#' F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems with five million
#'   variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt. Process.
#'   (CAMSAP), 2023, pp. 116–120, doi: 10.1109/CAMSAP58249.2023.10403478.
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' }
#'
#' @family memory-mapped matrices
#' @export
mem_matrix <- function(filename, rows, cols, mode = "READ_WRITE") {
  .owns_texts("mem_matrix")
  # A string that names neither mode is an error, so a typo never maps the file for writing
  mode <- .match_enum(mode, c("READ_WRITE", "READ_ONLY"), "mode", .OLD_VALUES$mem_matrix$mode)
  .filename_argument(filename)
  if (!file.exists(filename) && mode == "READ_ONLY") {
    .stop_text("the file '", filename, "' does not exist, and mode = \"READ_ONLY\" needs an existing file.")
  }

  mode_idx <- if (mode == "READ_ONLY") 0 else 1
  .mem_handle(mmap_matrix_create(filename, .whole_number(rows, "rows"), .whole_number(cols, "cols"), mode_idx),
              filename, mode)
}


# Internal: give an external pointer of the glue the attributes and the classes of a handle.
.mem_handle <- function(ptr, filename, mode) {
  attr(ptr, "filename") <- filename
  attr(ptr, "mode") <- mode
  class(ptr) <- c("MemoryMappedMatrix", "mmap_matrix", "externalptr")
  ptr
}

# Internal: stop unless x is the handle of a memory-mapped matrix.
.require_mem_matrix <- function(x, caller) {
  if (!is_mem_matrix(x)) {
    stop(caller, ": x must be a memory-mapped matrix, as mem_matrix() and mem_create() return it. Got: ",
         .what_is(x), call. = FALSE)
  }
  invisible(x)
}

# Internal: stop while an object still holds the matrix. R frees an object when its garbage
# collector runs and not at rm(), so one collection comes before the count decides.
.require_no_holder <- function(x, caller) {
  if (mmap_matrix_holders(x) == 0L) {
    return(invisible(x))
  }
  gc(verbose = FALSE)
  n <- mmap_matrix_holders(x)
  if (n > 0L) {
    stop(caller, ": ", n, if (n == 1L) " object still holds" else " objects still hold",
         " the matrix. Remove ", if (n == 1L) "it" else "them", " first, for example with rm().",
         call. = FALSE)
  }
  invisible(x)
}

# Internal: a whole number of R as an integer. as.integer() cuts a fraction off without a word, so a
# fraction stops here with the name of the argument, and so do NA and a value beyond the integer range.
# The range of the number is the matter of the library. A limit above the integer range, at most 2^53
# as in the glue, keeps the number as a double for a field that the library holds in a wider type.
.whole_number <- function(value, name, limit = .Machine$integer.max) {
  ok <- is.numeric(value) && length(value) == 1L && !is.na(value) && value == floor(value) &&
    abs(value) <= limit
  if (!ok) {
    .stop_text(name, " must be a single whole number. Got: ", .shown(value))
  }
  if (limit <= .Machine$integer.max) as.integer(value) else as.numeric(value)
}

# Internal: a logical flag, TRUE or FALSE. A constructor and the setter of its field take it alike.
.flag <- function(value, name) {
  if (!(is.logical(value) && length(value) == 1L && !is.na(value))) {
    .stop_text(name, " must be TRUE or FALSE.")
  }
  value
}

# Internal: raise an error of R with the classes of an error of the C++ library, for a refusal that the
# library makes itself where R holds the state, so a handler for the C++ class takes it.
.library_error <- function(message, cpp_class) {
  stop(structure(class = c(cpp_class, "C++Error", "error", "condition"), list(message = message, call = NULL)))
}

# Internal: stop unless value is a single whole number of at least one.
.require_count <- function(value, name) {
  ok <- is.numeric(value) && length(value) == 1L && !is.na(value) && value >= 1 && value == floor(value) &&
    value <= .Machine$integer.max
  if (!ok) {
    .stop_text(name, " must be a single whole number >= 1. Got: ", .shown(value))
  }
  as.integer(value)
}


#' Create a memory-mapped matrix of zeros
#'
#' @description Creates a new backing file filled with zeros and opens it in "READ_WRITE" mode.
#'
#' @details
#' [mem_matrix()] opens a file that exists as it is and stops for one that holds data of another
#' size, so a wrong `rows` or `cols` changes nothing. `mem_create()` always starts from zeros, and it
#' does not touch a file that exists unless `overwrite = TRUE`.
#'
#' @param filename Path of the new file.
#' @param rows Number of rows.
#' @param cols Number of columns.
#' @param overwrite If `TRUE`, a file that exists is replaced. Windows can refuse to replace a file that
#'   an open matrix maps, so close that matrix first with [mem_close()]. The default is `FALSE`, which is
#'   an error for a file that exists.
#'
#' @return A memory-mapped matrix of zeros, an object of the classes `MemoryMappedMatrix` and
#'   `mmap_matrix`, opened in "READ_WRITE" mode.
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- mem_create(f, rows = 4, cols = 5)
#' mm[1, 1] <- 3
#' mm[1, 1]
#' mem_unlink(mm)
#'
#' @family memory-mapped matrices
#' @export
mem_create <- function(filename, rows, cols, overwrite = FALSE) {
  .owns_texts("mem_create")
  .filename_argument(filename)
  rows <- .require_count(rows, "rows")
  cols <- .require_count(cols, "cols")
  .flag(overwrite, "overwrite")
  if (file.exists(filename) && !overwrite) {
    .stop_text("the file '", filename, "' exists. Pass overwrite = TRUE to replace it, ",
               "or open it with mem_matrix().")
  }
  .mem_handle(mmap_matrix_new(filename, rows, cols, overwrite), filename, "READ_WRITE")
}


#' The facts of a memory-mapped matrix and of its file
#'
#' @description Returns the path of the backing file, the shape, the size in bytes, the access mode
#'   and whether the matrix is open.
#'
#' @details
#' The function answers for a closed matrix as well, with `is_open = FALSE`.
#'
#' @param x A memory-mapped matrix, as [mem_matrix()] and [mem_create()] return it.
#'
#' @return A list of the class `MemoryMappedMatrixInfo` with the entries `filename`, `rows`, `cols`,
#'   `bytes` (the size of the matrix, `rows * cols * 8`), `mode` (`"READ_ONLY"` or `"READ_WRITE"`) and
#'   `is_open` (`FALSE` after [mem_close()] or [mem_unlink()]).
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- mem_create(f, rows = 4, cols = 5)
#' mem_info(mm)$bytes
#' mem_unlink(mm)
#' mem_info(mm)$is_open
#'
#' @family memory-mapped matrices
#' @export
mem_info <- function(x) {
  .require_mem_matrix(x, "mem_info")
  .record(mmap_matrix_info(x), "MemoryMappedMatrixInfo")
}


#' Write the pages of a memory-mapped matrix and release them from memory
#'
#' @description Writes the changed pages to the file and lets the system drop the pages of the
#'   mapping from memory. The matrix stays open and valid, and the next read loads the data from the
#'   file again.
#'
#' @details
#' Pages that were written through the matrix stay in memory until the operating system has written
#' them to the file. After a large file is filled block by block they add up to the size of the file.
#' A call after each block keeps the memory of the process small. On Windows the pages are written and
#' stay in memory. The call does nothing for a closed matrix.
#'
#' The library releases the pages of its own dummy matrices itself, so a selector needs no call.
#'
#' @param x A memory-mapped matrix, as [mem_matrix()] and [mem_create()] return it.
#'
#' @return `NULL`, invisibly.
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- mem_create(f, rows = 4, cols = 6)
#' for (j in 1:3) {
#'   mm[, c(2 * j - 1, 2 * j)] <- matrix(rnorm(8), 4, 2)   # a block of two columns
#'   mem_release_residency(mm)
#' }
#' mm[1, 1]
#' mem_unlink(mm)
#'
#' @family memory-mapped matrices
#' @export
mem_release_residency <- function(x) {
  .require_mem_matrix(x, "mem_release_residency")
  mmap_matrix_release_residency(x)
  invisible(NULL)
}


#' Close a memory-mapped matrix
#'
#' @description Writes the pages back to the file and releases the mapping. The file stays.
#'
#' @details
#' The object stays as a closed handle. `dim()`, `print()` and [mem_info()] answer, and every access
#' to the data is an error. The data is read through a new handle of [mem_matrix()]. A second call
#' does nothing.
#'
#' The call is refused while an object still holds the matrix, because it would release the memory
#' that the object works on. A selector and a T-solver hold the matrix they were constructed on, and an
#' `MLPCA` object holds the matrix of its `fit()`. Remove such an object first, for example with `rm()`.
#'
#' @param x A memory-mapped matrix, as [mem_matrix()] and [mem_create()] return it.
#'
#' @return `NULL`, invisibly.
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- mem_create(f, rows = 4, cols = 5)
#' mem_close(mm)
#' mem_info(mm)$is_open
#' unlink(f)
#'
#' @family memory-mapped matrices
#' @export
mem_close <- function(x) {
  .require_mem_matrix(x, "mem_close")
  .require_no_holder(x, "mem_close")
  mmap_matrix_close(x)
  invisible(NULL)
}


#' Close a memory-mapped matrix and remove its file
#'
#' @description Releases the mapping and removes the backing file.
#'
#' @details
#' The object stays as a closed handle, as after [mem_close()]. The call is refused while an object
#' still holds the matrix, as [mem_close()] is. Windows can refuse to remove a file that another open
#' matrix maps, so close that matrix first with [mem_close()].
#'
#' @param x A memory-mapped matrix, as [mem_matrix()] and [mem_create()] return it.
#'
#' @return `TRUE` if a file was removed and `FALSE` if it was already gone, invisibly.
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- mem_create(f, rows = 4, cols = 5)
#' mem_unlink(mm)
#' file.exists(f)
#'
#' @family memory-mapped matrices
#' @export
mem_unlink <- function(x) {
  .require_mem_matrix(x, "mem_unlink")
  .require_no_holder(x, "mem_unlink")
  invisible(mmap_matrix_unlink(x))
}


#' Test for a memory-mapped matrix
#'
#' @param x Any object.
#'
#' @return `TRUE` if `x` is a memory-mapped matrix, as [mem_matrix()] and [mem_create()] return
#'   it, and `FALSE` otherwise.
#'
#' @examples
#' is_mem_matrix(matrix(0, 2, 2))
#'
#' @family memory-mapped matrices
#' @export
is_mem_matrix <- function(x) {
  inherits(x, "mmap_matrix")
}


#' Coerce to a memory-mapped matrix
#'
#' @description A memory-mapped matrix is returned as it is. A numeric matrix is written to
#'   `filename` and opened, as [mem_matrix_from()] does it.
#'
#' @param x A memory-mapped matrix or a numeric matrix.
#' @param filename Path of the backing file for a numeric matrix. A file that exists is replaced, as
#'   [mem_matrix_from()] does it. The argument is not used for a memory-mapped matrix.
#'
#' @return A memory-mapped matrix, an object of the classes `MemoryMappedMatrix` and `mmap_matrix`.
#'
#' @examples
#' f <- tempfile(fileext = ".bin")
#' mm <- as_mem_matrix(matrix(as.double(1:20), nrow = 4, ncol = 5), f)
#' identical(as_mem_matrix(mm), mm)
#' mem_unlink(mm)
#'
#' @family memory-mapped matrices
#' @export
as_mem_matrix <- function(x, filename) {
  .owns_texts("as_mem_matrix")
  if (is_mem_matrix(x)) {
    return(x)
  }
  if (missing(filename)) {
    .stop_text("a numeric matrix needs filename, the path of its backing file.")
  }
  mem_matrix_from(x, filename)
}


#' @title Get the External Pointer of a MemoryMappedMatrix
#'
#' @param x A \code{MemoryMappedMatrix} / \code{mmap_matrix} object.
#'
#' @param ... unused arguments
#'
#' @return The underlying external pointer (the object itself).
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' get_ptr(mm)
#' }
#'
#' @noRd
get_ptr <- function(x, ...) UseMethod("get_ptr")

#' @export
get_ptr.mmap_matrix <- function(x, ...) x


#' @title Print mmap_matrix
#'
#' @param x mmap_matrix object
#' @param ... arguments passed to other methods
#'
#' @return invisibly returns x
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' print(mm)
#' }
#'
#' @family memory-mapped matrices
#' @export
print.mmap_matrix <- function(x, ...) {
  cat(sprintf("MemoryMappedMatrix [%d x %d]\n",
              mmap_matrix_rows(x), mmap_matrix_cols(x)))
  cat(sprintf("  File: %s\n", attr(x, "filename")))
  cat(sprintf("  Mode: %s\n", attr(x, "mode")))
  if (!mmap_matrix_info(x)$is_open) {
    cat("  State: closed\n")
  }
  invisible(x)
}


#' @title Get mmap_matrix dimensions
#'
#' @param x mmap_matrix object
#'
#' @return an integer vector of length 2
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' dim(mm)
#' }
#' @family memory-mapped matrices
#' @export
dim.mmap_matrix <- function(x) {
  c(mmap_matrix_rows(x), mmap_matrix_cols(x))
}


#' @title Extract or assign blocks in an mmap_matrix
#'
#' @aliases [<-.mmap_matrix
#'
#' @param x mmap_matrix object
#' @param i row indices
#' @param j column indices
#' @param ... unused arguments
#' @param drop logical. If TRUE the result is coerced to the lowest possible dimension
#' (not supported).
#'
#' @return For extraction: a matrix block. For assignment: \code{x} invisibly.
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' mm[1:2, 1:3]
#' mm[2, 3] <- 99.0
#' mm[1:2, 1:3] <- matrix(as.double(1:6), nrow = 2, ncol = 3)
#' }
#' @usage \method{[}{mmap_matrix}(x, i, j, ..., drop = FALSE)
#' @family memory-mapped matrices
#' @export
`[.mmap_matrix` <- function(x, i, j, ..., drop = FALSE) {
  .owns_texts("MemoryMappedMatrix")
  rows <- mmap_matrix_rows(x)
  cols <- mmap_matrix_cols(x)

  # Parse row index range
  if (missing(i)) {
    i_start <- 0
    i_count <- rows
  } else {
    i <- .mem_index(i, rows, "row", rows, cols)
    i_start <- i[1] - 1
    i_count <- length(i)
  }

  # Parse col index range
  if (missing(j)) {
    j_start <- 0
    j_count <- cols
  } else {
    j <- .mem_index(j, cols, "column", rows, cols)
    j_start <- j[1] - 1
    j_count <- length(j)
  }

  # Scalar path: return a plain double, not a 1x1 matrix
  if (i_count == 1L && j_count == 1L) {
    return(mmap_matrix_get_element(x, i_start, j_start))
  }

  mmap_matrix_read_range(x, i_start, i_count, j_start, j_count)
}


#' @title Assign elements or blocks in an mmap_matrix
#'
#' @description Writes a scalar or a numeric matrix block into the memory-mapped file.
#'   The object must be open in \code{"READ_WRITE"} mode.
#'
#' @param x mmap_matrix object (must be in \code{"READ_WRITE"} mode)
#' @param i Row index or contiguous range (1-based)
#' @param j Column index or contiguous range (1-based)
#' @param value A scalar or numeric matrix whose dimensions match the selected block
#'
#' @return \code{x} invisibly (required by R's replacement function protocol)
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mm <- mem_matrix_from(mat, f)
#' mm[2, 3] <- 99.0
#' mm[1:2, 1:3] <- matrix(as.double(1:6), nrow = 2, ncol = 3)
#' }
#'
#' @noRd
#' @method "[<-" mmap_matrix
#' @export
`[<-.mmap_matrix` <- function(x, i, j, value) {
  .owns_texts("MemoryMappedMatrix")
  if (attr(x, "mode") != "READ_WRITE") {
    .stop_text("the matrix is opened READ_ONLY, so it cannot be written.")
  }

  rows <- mmap_matrix_rows(x)
  cols <- mmap_matrix_cols(x)

  # Normalize row indices
  if (missing(i)) {
    i_start <- 0L
    i_count <- rows
  } else {
    i <- .mem_index(i, rows, "row", rows, cols)
    i_start <- i[1L] - 1L
    i_count <- length(i)
  }

  # Normalize column indices
  if (missing(j)) {
    j_start <- 0L
    j_count <- cols
  } else {
    j <- .mem_index(j, cols, "column", rows, cols)
    j_start <- j[1L] - 1L
    j_count <- length(j)
  }

  # Dispatch: single element or block
  if (i_count == 1L && j_count == 1L) {
    mmap_matrix_set_element(x, i_start, j_start, as.double(value))
  } else {
    value <- matrix(as.double(value), nrow = i_count, ncol = j_count)
    mmap_matrix_write_range(x, i_start, i_count, j_start, j_count, value)
  }

  invisible(x)
}


#' @title Read a Memory-Mapped Matrix, or a Block of It, into Memory
#'
#' @param x mmap_matrix object
#' @param ... extra arguments including row_range and col_range
#'
#' @return Numeric matrix (copied)
#'
#' @examples
#' \donttest{
#' mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
#' f <- tempfile(fileext = ".bin")
#' on.exit(unlink(f), add = TRUE)
#' mem_matrix_from(mat, f)
#' mm <- mem_matrix(f, rows = 4, cols = 5)
#' as.matrix(mm)
#' }
#'
#' @family memory-mapped matrices
#' @export
as.matrix.mmap_matrix <- function(x, ...) {
  args <- list(...)
  row_range <- if ("row_range" %in% names(args)) args[["row_range"]] else NULL
  col_range <- if ("col_range" %in% names(args)) args[["col_range"]] else NULL
  rows <- mmap_matrix_rows(x)
  cols <- mmap_matrix_cols(x)

  if (is.null(row_range)) {
    r_s <- 0
    r_c <- rows
  } else {
    r_s <- row_range[1] - 1
    r_c <- row_range[2] - r_s
  }

  if (is.null(col_range)) {
    c_s <- 0
    c_c <- cols
  } else {
    c_s <- col_range[1] - 1
    c_c <- col_range[2] - c_s
  }

  mmap_matrix_read_range(x, r_s, r_c, c_s, c_c)
}


#' The library's thread budget
#'
#' @description The library is single-threaded by default. Every parallel
#'   region of the C++ backend runs on an explicit budget: a selector's
#'   random experiments and its inner kernels on \code{trex_control(
#'   max_outer_threads, max_inner_threads)}, a T-solver on
#'   \code{tsolver_options(n_threads)}, and every method without an option
#'   of its own (the scalers, the clustering, the ML regressions,
#'   \code{\link{trex_normalize_design}}) on the
#'   library's default budget, which starts at 1.
#'   \code{trex_get_num_threads()} reads that default budget and
#'   \code{trex_set_num_threads()} sets it for this session; the
#'   \code{n_threads} argument of those methods overrides it per object.
#'   \code{trex_get_max_threads()} reports the threads OpenMP can run on this
#'   machine (1 in a build without OpenMP), an upper bound for a budget.
#'
#' @param n_threads Positive integer, the default thread budget.
#' @param ... Takes the old name \code{n} of the argument \code{n_threads} for one release. The old
#'   name is deprecated and warns.
#' @return \code{trex_get_num_threads()}, \code{trex_get_max_threads()}: an
#'   integer. \code{trex_set_num_threads()}: invisibly, the previous budget.
#' @examples
#' trex_get_num_threads()   # 1
#' old <- trex_set_num_threads(min(2L, trex_get_max_threads()))
#' trex_get_num_threads()
#' trex_set_num_threads(old)
#' @family T-Rex selectors and controls
#' @export
trex_get_num_threads <- function() {
  rcpp_get_num_threads()
}

#' @rdname trex_get_num_threads
#' @export
trex_get_max_threads <- function() {
  rcpp_get_max_threads()
}

#' @rdname trex_get_num_threads
#' @export
trex_set_num_threads <- function(n_threads) {
  .owns_texts("set_num_threads")
  invisible(rcpp_set_num_threads(.whole_number(n_threads, "n_threads")))
}

#' Directory of the temporary files
#'
#' @description The memory-mapped dummy matrices of
#'   \code{trex_control(use_memory_mapping = TRUE)} and the memory-mapped
#'   distance matrices of the clustering are written into temporary files.
#'   At load time the package puts them under the temporary directory of the
#'   R session, \code{tempdir()}. \code{trex_set_temp_dir()} moves them to
#'   another directory for this session, for example to a volume with more
#'   free space. A directory that does not exist is refused with an error,
#'   and so is an empty string. \code{trex_set_temp_dir(tempdir())} returns
#'   to the default of the package, and \code{trex_get_temp_dir()} tells the
#'   directory in use.
#'
#' @param temp_dir A single character string, the path of the directory.
#' @return \code{trex_set_temp_dir()}: invisibly, \code{NULL}.
#'   \code{trex_get_temp_dir()}: the directory in use, a character string.
#' @examples
#' trex_set_temp_dir(tempdir())
#' trex_get_temp_dir()
#' @family memory-mapped matrices
#' @export
trex_set_temp_dir <- function(temp_dir) {
  .owns_texts("set_temp_dir")
  if (!is.character(temp_dir) || length(temp_dir) != 1L || is.na(temp_dir)) {
    .stop_text("temp_dir must be a single string. Got: ", .what_is(temp_dir))
  }
  # The library reads an empty string as the default of the system, which is not the default of
  # the package, the temporary directory of the R session
  if (!nzchar(temp_dir)) {
    .stop_text("temp_dir must name a directory. Got: an empty string. Pass tempdir() for the default of the ",
               "package.")
  }
  rcpp_set_custom_temp_dir(temp_dir)
  invisible(NULL)
}

#' @rdname trex_set_temp_dir
#' @export
trex_get_temp_dir <- function() {
  rcpp_get_temp_dir()
}

#' Version of the C++ library
#'
#' @description The package is an interface to the TRexSelector C++ library
#'   and carries a version number of its own,
#'   \code{packageVersion("TRexSelector")}. \code{trex_library_version()}
#'   tells the version of the C++ library that the package is built from. The
#'   Python package \code{trexselector} tells it with
#'   \code{utils.library_version()}, so a result can be traced to one library
#'   across the languages.
#'
#' @return A character string, \code{"major.minor.patch"}.
#' @examples
#' trex_library_version()
#' @family T-Rex selectors and controls
#' @export
trex_library_version <- function() {
  rcpp_library_version()
}

# The budget that set_num_threads() of an object takes: a positive number, NULL included
# in the refusal, because the setter has no default.
.n_threads_value <- function(n_threads) {
  if (is.null(n_threads)) {
    .stop_text("n_threads must be >= 1. Got: NULL")
  }
  resolve_n_threads(n_threads)
}

# The budget an n_threads argument resolves to: the library's default budget
# for NULL, the positive integer otherwise.
resolve_n_threads <- function(n_threads) {
  if (is.null(n_threads)) {
    return(rcpp_get_num_threads())
  }
  .whole_number(n_threads, "n_threads")
}
