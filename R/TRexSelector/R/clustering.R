# =============================================================================
# clustering.R - Hierarchical Clustering and Tree Cutting
#
# Functions are based on the implementations within the TRexSelector package,
# written in Cpp with Rcpp interfaces.
# =============================================================================


#' @importFrom Rcpp evalCpp
NULL


# The linkage methods and the distance metrics, the enumerators of C++ and Python.
# The position of a string is the code that the glue takes.
.LINKAGE_METHODS <- c("WARD", "AVERAGE", "COMPLETE", "SINGLE", "WPGMA", "MEDIAN", "CENTROID")
.DISTANCE_METRICS <- c("EUCLIDEAN", "CORRELATION", "MANHATTAN", "CORRELATION_LSH_FILTER",
                       "CORRELATION_LSH_APPROX")


#' @title Linkage Methods (deprecated)
#'
#' @description Deprecated. \code{method} of \code{\link{ml_agglomerative_cluster}()} takes the
#'   strings \code{"WARD"}, \code{"AVERAGE"}, \code{"COMPLETE"}, \code{"SINGLE"}, \code{"WPGMA"}, \code{"MEDIAN"} and
#'   \code{"CENTROID"}, in any case. The list stays for one release. The use of an
#'   entry warns and gives its string, so \code{ml_linkage_method$Ward} is \code{"WARD"}. In the
#'   versions before, the entries were the integer codes 0 to 6.
#'
#' @format A list of seven strings with the names \code{Ward}, \code{Average}, \code{Complete},
#'   \code{Single}, \code{WPGMA}, \code{Median} and \code{Centroid}.
#'
#' @references
#' G. N. Lance and W. T. Williams, "A general theory of classificatory sorting strategies: I. Hierarchical
#'   systems," Comput. J., vol. 9, pp. 373–380, 1967, doi: 10.1093/comjnl/9.4.373.
#'
#' D. Müllner, "Modern hierarchical, agglomerative clustering algorithms," arXiv:1109.2378, 2011.
#'
#' @family ML methods
#' @export
ml_linkage_method <- structure(
  list(
    Ward = "WARD", Average = "AVERAGE", Complete = "COMPLETE", Single = "SINGLE",
    WPGMA = "WPGMA", Median = "MEDIAN", Centroid = "CENTROID"
  ),
  class = "trex_old_constants", trex_object = "ml_linkage_method",
  trex_use = "the strings of method, such as \"WARD\""
)


#' @title Distance Metrics (deprecated)
#'
#' @description Deprecated. \code{metric} of \code{\link{ml_agglomerative_cluster}()} takes the
#'   strings \code{"EUCLIDEAN"}, \code{"CORRELATION"}, \code{"MANHATTAN"}, \code{"CORRELATION_LSH_FILTER"} and
#'   \code{"CORRELATION_LSH_APPROX"}, in
#'   any case. The list stays for one release. The use of an entry warns and gives its string, so
#'   \code{ml_distance_metric$Euclidean} is \code{"EUCLIDEAN"}. In the versions before, the entries
#'   were the integer codes 0 to 4.
#'
#' @format A list of five strings with the names \code{Euclidean}, \code{Correlation},
#'   \code{Manhattan}, \code{Correlation_LSH_Filter} and \code{Correlation_LSH_Approx}.
#'
#' @references
#' M. S. Charikar, "Similarity estimation techniques from rounding algorithms," in Proc. ACM Symp. Theory
#'   Comput. (STOC), 2002, doi: 10.1145/509907.509965.
#'
#' P. Indyk and R. Motwani, "Approximate nearest neighbors: Towards removing the curse of dimensionality," in
#'   Proc. 30th ACM Symp. Theory Comput. (STOC), 1998, pp. 604–613, doi: 10.1145/276698.276876.
#'
#' P. Li, T. J. Hastie, and K. W. Church, "Very sparse random projections," in Proc. ACM SIGKDD Int. Conf.
#'   Knowl. Discovery Data Mining (KDD), 2006, doi: 10.1145/1150402.1150436.
#'
#' @family ML methods
#' @export
ml_distance_metric <- structure(
  list(
    Euclidean = "EUCLIDEAN",
    Correlation = "CORRELATION",
    Manhattan = "MANHATTAN",
    Correlation_LSH_Filter = "CORRELATION_LSH_FILTER",
    Correlation_LSH_Approx = "CORRELATION_LSH_APPROX"
  ),
  class = "trex_old_constants", trex_object = "ml_distance_metric",
  trex_use = "the strings of metric, such as \"EUCLIDEAN\""
)


#' @title Agglomerative Clustering
#'
#' @description Performs hierarchical agglomerative clustering on the rows of a numeric matrix.
#'
#' @param data A numeric matrix, or an \code{mmap_matrix} created by \code{\link{mem_matrix_from}}.
#' @param method The linkage method, one of \code{"WARD"}, \code{"AVERAGE"}, \code{"COMPLETE"}, \code{"SINGLE"},
#'   \code{"WPGMA"}, \code{"MEDIAN"} and \code{"CENTROID"}, in any case. A call without it is deprecated, warns and
#'   uses \code{"WARD"}. The integer codes 0 to 6 of the versions before warn as well.
#' @param metric The distance metric, one of \code{"EUCLIDEAN"}, \code{"CORRELATION"}, \code{"MANHATTAN"},
#'   \code{"CORRELATION_LSH_FILTER"} and \code{"CORRELATION_LSH_APPROX"}, in any case (default
#'   \code{"EUCLIDEAN"}). The integer codes 0 to 4 of the versions before warn.
#'   \code{"EUCLIDEAN"} is the squared Euclidean distance of two rows, so the heights of the linkage are
#'   squared distances. \code{"CORRELATION"} is one minus the absolute value of the dot product of two
#'   rows over their norms, the correlation distance of rows that are centered, and a row of zeros has
#'   the distance 1 to every row. \code{"MANHATTAN"} is the sum of the absolute differences of two rows.
#'   The two LSH metrics approximate the correlation distance by locality-sensitive hashing (SimHash).
#'   They fit data whose correlated rows form dense blocks. On chain-like data, where the correlation
#'   decays along a sequence as in an AR(1) model, they break the clusters, and \code{"CORRELATION"}
#'   with \code{"SINGLE"} is the choice there.
#' @param use_memory_mapping Whether to keep the intermediate distances in memory-mapped files
#'   (default \code{FALSE}). When \code{data} is an \code{mmap_matrix}, its distances stay in a
#'   memory-mapped file: the default counts as \code{TRUE} then, and \code{FALSE} stops with an error,
#'   as in the Python package.
#' @param verbose Whether the backend prints its allocation line (the size of the distance matrix in
#'   RAM or in the memory-mapped file). Default is \code{FALSE}.
#' @param n_threads Integer, the thread budget of the distance loops (\code{NULL}, the default: the
#'   library's default budget, \code{\link{trex_get_num_threads}()}, initially 1).
#' @param ... Takes the old name \code{use_mmap} of the argument \code{use_memory_mapping} for one
#'   release. The old name is deprecated and warns.
#'
#' @return The linkage matrix, with one row per merge and four columns: the two clusters that merge,
#'   their distance and the size of the new cluster. The clusters are counted from 1: the numbers 1 to
#'   n are the rows of \code{data}, and n + k is the cluster that merge k forms.
#'
#' @references
#' R. Sibson, "SLINK: An optimally efficient algorithm for the single-link cluster method," Comput. J.,
#'   vol. 16, no. 1, pp. 30–34, 1973, doi: 10.1093/comjnl/16.1.30.
#'
#' J.-P. Benzécri, "Construction d'une classification ascendante hiérarchique par la recherche en chaîne des
#'   voisins réciproques," Les Cahiers de l'Analyse des Données, vol. 7, no. 2, pp. 209–218, 1982.
#'
#' J. Juan, "Programme de classification hiérarchique par l'algorithme de la recherche en chaîne des voisins
#'   réciproques," Les Cahiers de l'Analyse des Données, vol. 7, no. 2, pp. 219–225, 1982.
#'
#' G. N. Lance and W. T. Williams, "A general theory of classificatory sorting strategies: I. Hierarchical
#'   systems," Comput. J., vol. 9, pp. 373–380, 1967, doi: 10.1093/comjnl/9.4.373.
#'
#' D. Müllner, "Modern hierarchical, agglomerative clustering algorithms," arXiv:1109.2378, 2011.
#'
#' F. Murtagh and P. Contreras, "Algorithms for hierarchical clustering: An overview," Wiley Interdiscip. Rev.
#'   Data Min. Knowl. Discov., vol. 2, no. 1, pp. 86–97, 2012, doi: 10.1002/widm.53.
#'
#' F. Murtagh and P. Contreras, "Algorithms for hierarchical clustering: An overview, II," Wiley Interdiscip.
#'   Rev. Data Min. Knowl. Discov., vol. 7, no. 6, Art. no. e1219, 2017, doi: 10.1002/widm.1219.
#'
#' @examples
#' set.seed(1)
#' data <- matrix(rnorm(30), nrow = 10)
#' ml_agglomerative_cluster(data, method = "WARD")
#' @family ML methods
#' @export
ml_agglomerative_cluster <- function(data,
                                     method,
                                     metric = "EUCLIDEAN",
                                     use_memory_mapping = FALSE,
                                     verbose = FALSE,
                                     n_threads = NULL) {
  .owns_texts("agglomerative_cluster")
  is_mmap <- inherits(data, "mmap_matrix")
  if (!is_mmap && (!is.matrix(data) || !is.numeric(data))) {
    .stop_text("data must be a numeric matrix or a memory-mapped matrix. Got: ", .what_is(data))
  }
  if (!is_mmap) {
    # Double storage, as the other ML functions take their data: an integer matrix is coerced
    data <- .as_double_matrix(data, arg = "data")
  } else if (!missing(use_memory_mapping) && !isTRUE(use_memory_mapping)) {
    .library_error(paste0("agglomerative_cluster: a memory-mapped matrix keeps its distances in a ",
                          "memory-mapped file, so use_memory_mapping must be TRUE."), "std::invalid_argument")
  }
  if (missing(method)) {
    .warn_deprecated("ml_agglomerative_cluster() without method", "method = \"WARD\"")
    method <- "WARD"
  }
  old <- .OLD_VALUES$ml_agglomerative_cluster
  method <- .match_enum(method, .LINKAGE_METHODS, "method", old$method)
  metric <- .match_enum(metric, .DISTANCE_METRICS, "metric", old$metric)
  n_threads <- resolve_n_threads(n_threads)

  # The library refuses a linkage of Euclidean geometry (WARD, MEDIAN, CENTROID) with another metric, but
  # for WARD with CORRELATION_LSH_APPROX, which runs in a projected Euclidean space.
  # Delegate to Rcpp layer, which takes the position of a string as its code
  method_code <- match(method, .LINKAGE_METHODS) - 1L
  metric_code <- match(metric, .DISTANCE_METRICS) - 1L
  if (is_mmap) {
    result <- .r_positions(rcpp_agglomerative_cluster_mmap(data, method_code, metric_code, as.logical(verbose),
                                                           n_threads))
  } else {
    result <- .r_positions(rcpp_agglomerative_cluster(data, method_code, metric_code,
                                                      as.logical(use_memory_mapping), as.logical(verbose),
                                                      n_threads))
  }
  # convert 0-based Cpp cluster IDs to 1-based R convention
  result[, 1:2] <- result[, 1:2] + 1L
  result
}


#' @title Cut Hierarchical Linkage Matrix
#'
#' @description Flatten the dendrogram clustering results based on the number of requested groups.
#'
#' @param linkage    A numeric matrix representing linkage, generated by `ml_agglomerative_cluster`. Its
#'   ids and sizes are whole numbers, and each size is the sum of the two it merges.
#' @param n_objects  Number of the clustered objects, the rows of the data. A value that does not fit the
#'   sizes of \code{linkage} stops with an error.
#' @param n_clusters Number of the clusters to cut into.
#' @param ...        Takes the old names \code{num_orig_objs} and \code{num_clusters} of the
#'   arguments \code{n_objects} and \code{n_clusters} for one release. The old names are
#'   deprecated and warn.
#'
#' @return An integer vector mapping observation indexes to cluster arrays.
#'
#' @examples
#' set.seed(1)
#' data <- matrix(rnorm(30), nrow = 10)
#' linkage <- ml_agglomerative_cluster(data, method = "WARD")
#' ml_cut_tree(linkage, n_objects = 10, n_clusters = 3)
#' @family ML methods
#' @export
ml_cut_tree <- function(linkage, n_objects, n_clusters) {
  .owns_texts("cut_tree")
  if (!is.matrix(linkage) || !is.numeric(linkage)) {
    .stop_text("linkage must be a numeric matrix, as ml_agglomerative_cluster() returns it. Got: ",
               .what_is(linkage))
  }

  # Convert 1-based R linkage cluster IDs back to 0-based Cpp before calling Rcpp;
  linkage_0 <- linkage
  linkage_0[, 1:2] <- linkage_0[, 1:2] - 1L
  # then shift the returned 0-based labels to 1-based R convention
  .r_positions(rcpp_cut_tree(linkage_0, .whole_number(n_objects, "n_objects"),
                             .whole_number(n_clusters, "n_clusters"))) + 1L
}


#' @name ml_cut_tree_by_height
#'
#' @title Cut Hierarchical Linkage Matrix at a Height
#'
#' @description Flatten the dendrogram at a height: the merges up to this distance are kept, and the
#'   ones above it are severed. The C++ library and the Python package have the same function,
#'   \code{cut_tree_by_height()}.
#'
#' @param linkage    A numeric matrix representing linkage, generated by `ml_agglomerative_cluster`.
#'   Its merge distances must not decrease, its ids and sizes are whole numbers, and each size is the sum of
#'   the two it merges.
#' @param n_objects  Number of the clustered objects, the rows of the data. A value that does not fit the
#'   sizes of \code{linkage} stops with an error.
#' @param height     The largest merge distance that is kept, a single number on the scale of the third
#'   column of \code{linkage}.
#'
#' @return An integer vector with the cluster of each object, counted from 1.
#'
#' @examples
#' set.seed(1)
#' data <- matrix(rnorm(30), nrow = 10)
#' linkage <- ml_agglomerative_cluster(data, method = "AVERAGE")
#' ml_cut_tree_by_height(linkage, n_objects = 10, height = median(linkage[, 3]))
#' @family ML methods
#' @export
ml_cut_tree_by_height <- function(linkage, n_objects, height) {
  .owns_texts("cut_tree")
  if (!is.matrix(linkage) || !is.numeric(linkage)) {
    .stop_text("linkage must be a numeric matrix, as ml_agglomerative_cluster() returns it. Got: ",
               .what_is(linkage))
  }
  if (!(is.numeric(height) && length(height) == 1L && !is.na(height))) {
    .stop_text("height must be a single number. Got: ", .what_is(height))
  }

  # The cluster ids of the linkage count from 1 in R and from 0 in the library, and so do the labels
  linkage_0 <- linkage
  linkage_0[, 1:2] <- linkage_0[, 1:2] - 1L
  .r_positions(rcpp_cut_tree_by_height(linkage_0, .whole_number(n_objects, "n_objects"), as.numeric(height))) + 1L
}
