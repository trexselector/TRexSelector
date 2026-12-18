# =======================================================================================
# The results of the selectors, their print and the statistics of the biobank screening
# =======================================================================================

.problem <- function() {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  list(X = X, y = X[, 1] * 3 + X[, 2] * 2 + rnorm(40))
}

# A selector of each class with a short run, and the names of its C++ result
.results <- list(
  TRexResult = list(function(d) trex_selector(d$X + 0, d$y,
                                              trex_control = trex_control(tFDR = 0.2, K = 3, seed = 2,
                                                                          verbose = FALSE)),
                    character()),
  TRexDAResult = list(function(d) trex_da_selector(d$X + 0, d$y,
                                                   da_control = trex_da_control(tFDR = 0.2, K = 3, seed = 2,
                                                                                verbose = FALSE)),
                      c("rho_thresh", "rho_grid", "da_method_used", "corr_coef_used", "FDP_hat_array_bt",
                        "Phi_array_bt", "R_array_bt")),
  TRexGVSResult = list(function(d) trex_gvs_selector(d$X + 0, d$y,
                                                     gvs_control = trex_gvs_control(tFDR = 0.2, K = 3, lambda2 = 1,
                                                                                    seed = 2, verbose = FALSE)),
                       c("lambda2_used", "lambda2_cv_diagnostics", "gvs_type", "num_groups", "hc_linkage_used",
                         "assigned_groups", "group_labels")),
  TRexScreeningResult = list(function(d) {
                               trex_screening_selector(d$X + 0, d$y, trex_screening_control(K = 3, seed = 2,
                                                                                            verbose = FALSE))
                             },
                             c("estimated_FDR", "bootstrap_used", "confidence_level", "avg_beta", "dummy_betas",
                               "corr_coef_used")),
  TRexTikhonovResult = list(function(d) {
    trex_tikhonov_selector(d$X + 0, d$y,
                           tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(8), lambda2 = 1,
                                                                    K = 3, seed = 2, verbose = FALSE))
  }, c("lambda2_used", "lambda2_cv_diagnostics", "lambda2_pilot", "dummy_clusters"))
)
.base_names <- c("selected_var", "selected_indices", "v_thresh", "R_mat", "T_stop", "T_star", "num_dummies",
                 "dummy_multiplier_L", "FDP_hat_mat", "Phi_mat", "Phi_prime", "voting_grid", "mean_FDP_hat",
                 "sd_FDP_hat")


test_that("every selector gives its result as a record with the fields of the C++ result", {
  d <- .problem()
  for (cls in names(.results)) {
    selector <- .results[[cls]][[1]](d)
    before <- selector$get_result()
    expect_identical(class(before), c(cls, "trex_record"), info = cls)
    expect_identical(before$T_stop, 0L, info = cls)
    expect_identical(before$T_star, 0L, info = cls)
    expect_true(is.nan(before$mean_FDP_hat), info = cls)
    expect_true(is.nan(before$sd_FDP_hat), info = cls)
    expect_identical(before$selected_indices, integer(0), info = cls)

    selector$select()
    result <- selector$get_result()
    expect_identical(class(result), c(cls, "trex_record"), info = cls)
    expect_named(result, c(.base_names, .results[[cls]][[2]]), info = cls)
    for (name in names(result)) {
      if (identical(cls, "TRexDAResult") && name %in% c("FDP_hat_mat", "Phi_mat")) {
        # the default method BT keeps the values of every threshold in the arrays of the result
        expect_identical(dim(result[[name]]), c(0L, 0L), info = paste(cls, name))
        next
      }
      expect_identical(result[[name]], selector[[name]], info = paste(cls, name))
    }
    # The index list of the selection, counted from 1, stands beside the logical vector
    expect_identical(result$selected_indices, which(result$selected_var), info = cls)
    expect_gt(length(result$selected_indices), 0L)
    # The record holds no pointer, so it survives a round trip through a file
    f <- tempfile(fileext = ".rds")
    saveRDS(result, f)
    expect_identical(readRDS(f), result, info = cls)
    unlink(f)
  }
})


test_that("the SPCA selector gives its result as a record", {
  d <- .problem()
  selector <- trex_spca_selector(d$X + 0,
                                 spca_control = trex_spca_control(tFDR = 0.2, M = 1, K = 3, max_dummy_multiplier = 2,
                                                                  seed = 2))
  before <- selector$get_result()
  expect_identical(class(before), c("TRexSPCAResult", "trex_record"))
  expect_identical(dim(before$V), c(0L, 0L))
  expect_identical(before$mean_FDP_hat, numeric(0))
  expect_identical(before$sd_FDP_hat, numeric(0))
  selector$select()
  result <- selector$get_result()
  expect_named(result, c("Z", "V", "active_sets", "adjusted_explained_variance", "cumulative_explained_variance",
                         "mean_FDP_hat", "sd_FDP_hat"))
  for (name in names(result)) {
    expect_identical(result[[name]], selector[[name]], info = name)
  }
})


test_that("a selector prints its class, n, p and the target, then the selection and the stopping times", {
  d <- .problem()
  selector <- trex_selector(d$X + 0, d$y, trex_control = trex_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE))
  expect_output(print(selector), "<TRexSelector> T-Rex selector, n = 40, p = 8, tFDR = 0.2", fixed = TRUE)
  expect_output(print(selector), "Not run yet: call $select().", fixed = TRUE)
  selector$select()
  printed <- capture.output(print(selector))
  expect_match(printed[2], paste0("^Selected ", length(selector$selected_indices), " of 8 variables"))
  expect_identical(printed[3], paste0("T_stop = ", selector$T_stop, ", T_star = ", selector$T_star, ", L = ",
                                      selector$dummy_multiplier_L, ", v_thresh = ",
                                      format(selector$v_thresh, digits = 4), ", K = 3"))

  da <- trex_da_selector(d$X + 0, d$y, da_control = trex_da_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE))
  expect_output(print(da), "<TRexDASelector> T-Rex+DA selector, n = 40, p = 8, tFDR = 0.2", fixed = TRUE)
  screening <- trex_screening_selector(d$X + 0, d$y,
                                       screening_control = trex_screening_control(K = 3, seed = 2, verbose = FALSE))
  expect_output(print(screening), "<TRexScreeningSelector> T-Rex+Screening selector, n = 40, p = 8\n", fixed = TRUE)
  screening$select()
  expect_output(print(screening), "Estimated FDR = ", fixed = TRUE)

  spca <- trex_spca_selector(d$X + 0,
                             spca_control = trex_spca_control(tFDR = 0.2, M = 1, K = 3, max_dummy_multiplier = 2,
                                                              seed = 2))
  expect_output(print(spca), "<TRexSPCASelector> T-Rex+SPCA selector, n = 40, p = 8, M = 1, tFDR = 0.2", fixed = TRUE)
  spca$select()
  expect_output(print(spca), "Active sets of ", fixed = TRUE)

  biobank <- trex_biobank_screening_selector(d$X + 0, cbind(d$y, -d$y),
                                             biobank_screening_control = trex_biobank_screening_control(K = 3,
                                                                                                        seed = 2))
  expect_output(print(biobank),
                "<TRexBiobankScreeningSelector> biobank screening selector, n = 40, p = 8, phenotypes = 2, tFDR = 0.1",
                fixed = TRUE)
  # print gives the object back invisibly
  expect_invisible(print(selector))
})

test_that("can_select() tells whether a selector can still run, and the print reads it", {
  d <- .problem()
  waiting <- "Not run yet: call $select()."
  spent <- "No selection, and this selector can no longer run. Construct a new one."
  control <- function() trex_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE)
  second_line <- function(x) capture.output(print(x))[2]

  # Each selector of the family can run once
  for (cls in names(.results)) {
    selector <- .results[[cls]][[1]](d)
    expect_true(selector$can_select(), info = cls)
    expect_identical(second_line(selector), waiting, info = cls)
    selector$select()
    expect_false(selector$can_select(), info = cls)
    expect_match(second_line(selector), "^Selected ", info = cls)
  }
  # restore() gives X back, so the selector can no longer run and has no selection
  restored <- trex_selector(d$X + 0, d$y, control())
  restored$restore()
  expect_false(restored$can_select())
  expect_identical(second_line(restored), spent)
  expect_error(restored$select(), "can no longer run", fixed = TRUE)
  # The pilot alone is a run as well
  pilot <- trex_tikhonov_selector(d$X + 0, d$y, trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(8), K = 3,
                                                                      seed = 2, verbose = FALSE))
  pilot$run_pilot_only()
  expect_false(pilot$can_select())
  expect_identical(second_line(pilot), spent)
  # T-Rex+SPCA and the biobank screening
  spca <- trex_spca_selector(d$X + 0, trex_spca_control(tFDR = 0.2, M = 1, K = 3, max_dummy_multiplier = 2, seed = 2))
  expect_true(spca$can_select())
  expect_identical(second_line(spca), waiting)
  spca$select()
  expect_false(spca$can_select())
  biobank <- trex_biobank_screening_selector(d$X + 0, cbind(d$y, -d$y), trex_biobank_screening_control(K = 3,
                                                                                                        seed = 2))
  expect_true(biobank$can_select())
  biobank$select()
  expect_false(biobank$can_select())
})

test_that("a field that is not set has one value in the sibling results", {
  d <- .problem()
  gvs <- .results$TRexGVSResult[[1]](d)
  expect_identical(gvs$lambda2_used, -1)
  expect_identical(gvs$get_result()$lambda2_used, -1)
  expect_identical(.results$TRexTikhonovResult[[1]](d)$get_result()$lambda2_used, -1)
  coefficient <- function(method, run) {
    selector <- trex_da_selector(d$X + 0, d$y, trex_da_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE,
                                                               da_method = method, corr_coef = 0.4))
    if (run) selector$select()
    expect_identical(selector$get_result()$corr_coef_used, selector$corr_coef_used, info = method)
    selector$corr_coef_used
  }
  for (method in c("BT", "NN", "AR1", "EQUI")) {
    expect_identical(coefficient(method, FALSE), 0, info = method)
  }
  # BT and NN use no coefficient and report 0, also when the control holds one
  expect_identical(coefficient("BT", TRUE), 0)
  expect_identical(coefficient("NN", TRUE), 0)
  expect_identical(coefficient("AR1", TRUE), 0.4)
  expect_identical(coefficient("EQUI", TRUE), 0.4)
  expect_identical(.results$TRexScreeningResult[[1]](d)$corr_coef_used, 0)
})

test_that("a count of a record is an integer, as a count of a selector is", {
  d <- .problem()
  pilot <- trex_tikhonov_selector(d$X + 0, d$y, trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(8), K = 3,
                                                                      seed = 2, verbose = FALSE))
  record <- pilot$run_pilot_only()
  for (name in c("counts", "curve_majority", "calibrated", "group_majority", "groups_qualifying", "K_pilot",
                 "T_pilot", "L_0", "dummy_tag")) {
    expect_type(record[[name]], "integer")
  }
  expect_true(is.matrix(record$curve_majority))
  expect_type(record$curve_soft, "double")
  expect_type(record$pick$max_num_selected, "integer")
  expect_type(record$pick$num_ties, "integer")
  expect_identical(record$pick$max_num_selected, max(record$counts))

  rule <- trex_gvs_lambda2_power_rule(d$X + 0, d$y, trex_gvs_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE),
                                      trex_lambda2_power_rule_control(grid = c(0, 1)))
  expect_type(rule$counts, "integer")
  expect_identical(rule$counts, lengths(lapply(rule$probes, `[[`, "selected_indices")))
  expect_type(rule$probes[[1]]$T_stop, "integer")

  biobank <- trex_biobank_screening_selector(d$X + 0, cbind(d$y, -d$y), trex_biobank_screening_control(K = 3,
                                                                                                        seed = 2))
  expect_identical(vapply(biobank$select(), `[[`, integer(1), "phenotype_index"), 1:2)
})

test_that("the first component of T-Rex+SPCA runs with the seed, and a seeded run repeats", {
  d <- .problem()
  active_sets <- function(M, seed) {
    selector <- trex_spca_selector(d$X + 0, trex_spca_control(tFDR = 0.2, M = M, K = 3, max_dummy_multiplier = 2,
                                                              seed = seed))
    selector$select()$active_sets
  }
  two <- active_sets(2, 11)
  expect_length(two, 2L)
  expect_identical(active_sets(1, 11)[[1]], two[[1]])
  expect_identical(active_sets(2, 11), two)
})


test_that("a record prints its class and one line per element", {
  d <- .problem()
  rule <- trex_gvs_lambda2_power_rule(d$X + 0, d$y,
                                      gvs_control = trex_gvs_control(K = 3, max_dummy_multiplier = 2, seed = 2,
                                                                     verbose = FALSE),
                                      trex_lambda2_power_rule_control(grid = c(0, 1)))
  printed <- capture.output(print(rule))
  expect_identical(printed[1], "<Lambda2PowerRuleResult>")
  expect_length(printed, 1L + length(rule))
  expect_true(any(grepl("^  pick +<Lambda2PickInfo>$", printed)))
  expect_true(any(grepl("^  probes +list of 2 <Lambda2Probe>$", printed)))
  expect_true(any(grepl("^  counts +int \\[1:2\\]", printed)))

  selector <- trex_selector(d$X + 0, d$y, trex_control = trex_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE))
  selector$select()
  printed <- capture.output(print(selector$get_result()))
  expect_identical(printed[1], "<TRexResult>")
  expect_true(any(grepl("^  selected_var +logi \\[1:8\\] \\(", printed)))
  expect_true(any(grepl("^  FDP_hat_mat +num \\[1:", printed)))

  # An array prints its size, not its values
  da <- trex_da_selector(d$X + 0, d$y, da_control = trex_da_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE))
  da$select()
  printed <- capture.output(print(da$get_result()))
  expect_true(any(grepl("^  FDP_hat_array_bt +num \\[1:[0-9]+, 1:[0-9]+, 1:[0-9]+\\]$", printed)))
  expect_true(all(nchar(printed) <= 100))
})


test_that("the statistics of the biobank screening sum up the records", {
  d <- .problem()
  Y <- cbind(d$y, -d$y, rnorm(40))
  selector <- trex_biobank_screening_selector(d$X + 0, Y,
                                              biobank_screening_control = trex_biobank_screening_control(tFDR = 0.2,
                                                                                                         K = 3,
                                                                                                         seed = 2))
  records <- selector$select()
  statistics <- selector$get_statistics(records)
  expect_identical(class(statistics), c("TRexBiobankScreeningStatistics", "trex_record"))
  expect_named(statistics, c("num_phenotypes", "num_ordinary_used", "num_bootstrap_used", "num_trex_used",
                             "avg_estimated_FDR", "avg_num_selected"))
  fallback <- vapply(records, function(r) r$fallback_used, logical(1))
  bootstrap <- !fallback & grepl("bootstrap", vapply(records, function(r) r$method_used, ""))
  expect_identical(statistics$num_phenotypes, 3L)
  expect_identical(statistics$num_trex_used, sum(fallback))
  expect_identical(statistics$num_bootstrap_used, sum(bootstrap))
  expect_identical(statistics$num_ordinary_used, sum(!fallback & !bootstrap))
  expect_equal(statistics$avg_estimated_FDR, mean(vapply(records, function(r) r$estimated_FDR, 1)))
  expect_equal(statistics$avg_num_selected, mean(lengths(lapply(records, function(r) r$selected_indices))))
  # One record, and what is no record
  expect_identical(selector$get_statistics(records[[1]])$num_phenotypes, 1L)
  expect_error(selector$get_statistics(list(1, 2)), "results must be a record of select() or a list of them.",
               fixed = TRUE)
})
