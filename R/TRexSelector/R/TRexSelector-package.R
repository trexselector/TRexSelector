#' TRexSelector: the T-Rex selector, its T-solvers and ML utilities
#'
#' @description
#' Variable selection that aims to control the FDR, with the Terminating-Random
#' Experiments (T-Rex) selector, the terminating solvers it runs on, and the machine
#' learning utilities around them. The exported symbols form five groups,
#' recognizable by their prefix (functions and constant lists) or their
#' leading group word (R6 classes):
#'
#' @section T-Rex selectors and controls (`TRex*Selector`, `trex_*`):
#' The selectors as R6 classes, each constructed by its function: [trex_selector],
#' [trex_da_selector], [trex_gvs_selector], [trex_screening_selector],
#' [trex_biobank_screening_selector], [trex_spca_selector] and
#' [trex_tikhonov_selector]; their control lists [trex_control],
#' [trex_da_control], [trex_gvs_control], [trex_screening_control],
#' [trex_biobank_screening_control], [trex_spca_control], [trex_tikhonov_control] and
#' [trex_dummy_distribution]; the helpers [trex_normalize_design] and
#' [trex_gamma_to_K].
#'
#' @section T-solvers (`TSolver*`, `tsolver_*`):
#' The terminating solvers as R6 classes, each constructed by its function as
#' `tsolver_*(X, D, y, [groups | tikhonov_K,] options)` with [tsolver_options]:
#' the LARS family ([tsolver_lars], [tsolver_lasso], [tsolver_stepwise],
#' [tsolver_stagewise], [tsolver_enet], [tsolver_enet_aug], [tsolver_ienet],
#' [tsolver_ienet_aug], [tsolver_tiknet]), the OMP family ([tsolver_omp],
#' [tsolver_gp], [tsolver_acgp], [tsolver_mp], [tsolver_ools],
#' [tsolver_ncgmp]) and the AFS solver [tsolver_afs]. The solvers work on the caller's
#' matrices without copying and may preprocess them in place; the
#' writer/reader contract and `$restore()` are described in [tsolver_options]
#' and [TSolverBase].
#'
#' @section ML methods (`ML*`, `ml_*`):
#' Scalers [ml_zscore_scaler] and [ml_lp_norm_scaler]; regressions [ml_ridge],
#' [ml_ridge_cv], [ml_elastic_net] and [ml_elastic_net_cv]; decompositions
#' [ml_svd] and [ml_pca]. Each function constructs an object of the R6 class
#' of the same name with the prefix `ML`, such as [MLZScoreScaler]. The
#' hierarchical clustering is [ml_agglomerative_cluster] and [ml_cut_tree],
#' which take the linkage and the metric as strings such as `"WARD"`.
#'
#' @section Memory-mapped matrices (`mem_*`):
#' [mem_matrix] opens or creates a disk-backed matrix and [mem_matrix_from]
#' writes an in-memory matrix to one; every selector, solver and ML method
#' accepts the result in place of a matrix. [mem_create] gives a new file of
#' zeros, [mem_info] returns the facts of a matrix and of its file,
#' [mem_close] releases the mapping and [mem_unlink] removes the file as
#' well. [is_mem_matrix] tests for such a matrix and [as_mem_matrix] coerces
#' to one.
#'
#' @section Metrics (`metric_*`):
#' The functions that evaluate a selection against the true support, of any
#' selector. The counts [metric_true_positives], [metric_false_positives] and
#' [metric_false_negatives]. The rates [metric_fdp], [metric_tpp],
#' [metric_precision], [metric_recall] and [metric_f1] on index sets,
#' [metric_fdp_dense] and [metric_tpp_dense] on coefficient vectors, and
#' [metric_f1_score] of two given values. [metric_summary] returns all counts
#' and rates of a selection in one call.
#'
#' @section Old names:
#' A name of an earlier version stays for one release. A call under an old
#' name warns with a condition of class `deprecatedWarning` that names the
#' new name, and then it does what the new name does. With
#' `options(TRexSelector.old_names = "error")` such a call stops with a
#' condition of class `deprecatedError` instead, which finds the old names of
#' a script. The default is `"warn"`.
#'
#' @keywords internal
"_PACKAGE"
