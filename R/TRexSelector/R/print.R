# =========================================================================
# print.R - the print of the selector objects and of the records
# =========================================================================

# The name of each selector in its print
.SELECTOR_LABELS <- c(
  TRexSelector = "T-Rex selector", TRexDASelector = "T-Rex+DA selector", TRexGVSSelector = "T-Rex+GVS selector",
  TRexScreeningSelector = "T-Rex+Screening selector", TRexTikhonovSelector = "T-Rex+Tikhonov selector",
  TRexSPCASelector = "T-Rex+SPCA selector", TRexBiobankScreeningSelector = "biobank screening selector"
)

# The private state of an R6 object, for the print of the values that no field holds
.private_of <- function(x) {
  x$.__enclos_env__$private
}

# The first line of the print of a selector
.selector_header <- function(x, size, target = NULL) {
  known <- intersect(class(x), names(.SELECTOR_LABELS))[1L]
  parts <- c(paste0("n = ", size[1L]), paste0("p = ", size[2L]), target)
  cat("<", class(x)[1L], "> ", .SELECTOR_LABELS[[known]], ", ", paste(parts, collapse = ", "), "\n", sep = "")
}

# The selected variables, the first ten of them by index
.selection_line <- function(selected, p) {
  if (length(selected) == 0L) {
    return(paste0("Selected none of the ", p, " variables"))
  }
  shown <- paste(utils::head(selected, 10L), collapse = ", ")
  paste0("Selected ", length(selected), " of ", p, " variables: ", shown, if (length(selected) > 10L) ", ..." else "")
}

# The line of a selector without a selection: it waits for its run, or it can no longer run (after
# restore(), after run_pilot_only(), after a run that ended with an error).
.no_selection_line <- function(x) {
  if (x$can_select()) {
    return("Not run yet: call $select().\n")
  }
  "No selection, and this selector can no longer run. Construct a new one.\n"
}

#' @export
#' @noRd
print.TRexSelector <- function(x, ...) {
  size <- dim(x$.ptr_X)
  screening <- inherits(x, "TRexScreeningSelector")
  .selector_header(x, size, if (screening) NULL else paste0("tFDR = ", format(x$tFDR)))
  if (x$T_stop == 0L) {
    cat(.no_selection_line(x))
    return(invisible(x))
  }
  cat(.selection_line(x$selected_indices, size[2L]), "\n", sep = "")
  if (screening) {
    cat("Estimated FDR = ", format(x$estimated_FDR, digits = 4), ", K = ", x$K, "\n", sep = "")
  } else {
    cat("T_stop = ", x$T_stop, ", T_star = ", x$T_star, ", L = ", x$dummy_multiplier_L, ", v_thresh = ",
        format(x$v_thresh, digits = 4), ", K = ", x$K, "\n", sep = "")
  }
  invisible(x)
}

#' @export
#' @noRd
print.TRexSPCASelector <- function(x, ...) {
  private <- .private_of(x)
  .selector_header(x, dim(private$X_ref),
                   c(paste0("M = ", private$ctrl$M), paste0("tFDR = ", format(private$ctrl$tFDR))))
  if (is.null(private$result_)) {
    cat(.no_selection_line(x))
    return(invisible(x))
  }
  sizes <- lengths(x$active_sets)
  cat("Active sets of ", paste(sizes, collapse = ", "), " variables, cumulative explained variance ",
      format(utils::tail(x$cumulative_explained_variance, 1L), digits = 3), "\n", sep = "")
  invisible(x)
}

#' @export
#' @noRd
print.TRexBiobankScreeningSelector <- function(x, ...) {
  private <- .private_of(x)
  Y <- private$refs$Y
  phenotypes <- if (private$is_multi) dim(Y)[2L] else 1L
  .selector_header(x, dim(private$refs$X),
                   c(paste0("phenotypes = ", phenotypes), paste0("tFDR = ", format(private$tFDR))))
  cat("$select() returns one record per phenotype, $get_statistics() sums them up.\n")
  invisible(x)
}

# One line for an element of a record: a scalar as it is, a vector or a matrix by its type and size
.format_element <- function(v) {
  type <- function(e) switch(typeof(e), double = "num", integer = "int", logical = "logi", character = "chr",
                             typeof(e))
  if (is.null(v)) {
    return("NULL")
  }
  if (inherits(v, "trex_record")) {
    return(paste0("<", class(v)[1L], ">"))
  }
  if (is.list(v)) {
    kinds <- unique(vapply(v, function(e) {
      if (inherits(e, "trex_record")) {
        paste0("<", class(e)[1L], ">")
      } else if (is.matrix(e)) {
        "matrices"
      } else if (!is.null(dim(e))) {
        "arrays"
      } else {
        type(e)
      }
    }, character(1)))
    return(paste0("list of ", length(v), if (length(kinds) == 1L) paste0(" ", kinds) else ""))
  }
  if (!is.null(dim(v))) {
    return(sprintf("%s [%s]", type(v), paste0("1:", dim(v), collapse = ", ")))
  }
  if (length(v) == 0L) {
    return(paste0(type(v), "(0)"))
  }
  if (length(v) == 1L) {
    return(if (is.character(v)) paste0("\"", v, "\"") else format(v, digits = 4))
  }
  if (is.logical(v)) {
    return(sprintf("logi [1:%d] (%d TRUE)", length(v), sum(v, na.rm = TRUE)))
  }
  shown <- paste(format(utils::head(v, 5L), digits = 4), collapse = " ")
  sprintf("%s [1:%d] %s%s", type(v), length(v), shown, if (length(v) > 5L) " ..." else "")
}

#' @export
#' @noRd
print.trex_record <- function(x, ...) {
  cat("<", class(x)[1L], ">\n", sep = "")
  values <- unclass(x)
  if (length(values)) {
    width <- max(nchar(names(values)))
    for (name in names(values)) {
      cat("  ", formatC(name, width = -width), "  ", .format_element(values[[name]]), "\n", sep = "")
    }
  }
  invisible(x)
}
