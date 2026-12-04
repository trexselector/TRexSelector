"""
Tests for the module ``trexselector.metrics``: the counts, FDP and TPP, precision and recall, the F1 score
and the summary of a selection against the true support.
"""
import numpy as np
import pytest

from trexselector import metrics


# ---------------------------------------------------------------------------
# fdp()
# ---------------------------------------------------------------------------

def test_fdp_empty_selection():
    assert metrics.fdp([], [0, 1]) == pytest.approx(0.0)


def test_fdp_all_correct():
    assert metrics.fdp([0, 1], [0, 1]) == pytest.approx(0.0)


def test_fdp_one_false_positive():
    # selected={0,2}, true={0,1} → FP={2}, FDP = 1/2
    assert metrics.fdp([0, 2], [0, 1]) == pytest.approx(0.5)


def test_fdp_all_false_positives():
    # selected={2,3}, true={0,1} → FP={2,3}, FDP = 2/2 = 1
    assert metrics.fdp([2, 3], [0, 1]) == pytest.approx(1.0)


def test_fdp_empty_true_support():
    # Null model: no true actives → every selection is a false positive
    assert metrics.fdp([2, 3], []) == pytest.approx(1.0)
    # No selections under the null model → FDP defined as 0
    assert metrics.fdp([], []) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# tpp()
# ---------------------------------------------------------------------------

def test_tpp_empty_selection():
    assert metrics.tpp([], [0, 1]) == pytest.approx(0.0)


def test_tpp_all_detected():
    assert metrics.tpp([0, 1], [0, 1]) == pytest.approx(1.0)


def test_tpp_partial_detection():
    # selected={0,2}, true={0,1} → TP={0}, TPP = 1/2
    assert metrics.tpp([0, 2], [0, 1]) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# precision() and recall()
# ---------------------------------------------------------------------------

def test_precision_perfect():
    assert metrics.precision([0, 1], [0, 1]) == pytest.approx(1.0)


def test_precision_empty_selection():
    # No selection: the precision is 0, by the convention 0/0 = 0
    assert metrics.precision([], [0, 1]) == 0.0


def test_recall_perfect():
    assert metrics.recall([0, 1], [0, 1]) == pytest.approx(1.0)


def test_recall_empty_selection():
    assert metrics.recall([], [0, 1]) == pytest.approx(0.0)


def test_recall_partial():
    # selected={0}, true={0,1} → recall = 1/2
    assert metrics.recall([0], [0, 1]) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# fdp_dense() and tpp_dense()
# ---------------------------------------------------------------------------

def test_fdp_dense_one_false_positive():
    beta = np.array([3.0, -2.0, 0.0, 0.0, 0.0])
    beta_hat = np.array([2.5, 0.0, 1.0, 0.0, 0.0])
    # selected: {0, 2}, FP: {2}, FDP = 1/2
    assert metrics.fdp_dense(beta_hat, beta) == pytest.approx(0.5)


def test_tpp_dense_partial():
    beta = np.array([3.0, -2.0, 0.0, 0.0, 0.0])
    beta_hat = np.array([2.5, 0.0, 1.0, 0.0, 0.0])
    # TP: {0}, true nonzero: {0,1}, TPP = 1/2
    assert metrics.tpp_dense(beta_hat, beta) == pytest.approx(0.5)


def test_fdp_dense_all_correct():
    beta = np.array([1.0, -1.0, 0.0])
    beta_hat = np.array([0.8, -0.9, 0.0])
    assert metrics.fdp_dense(beta_hat, beta) == pytest.approx(0.0)


def test_tpp_dense_all_recovered():
    beta = np.array([1.0, -1.0, 0.0])
    beta_hat = np.array([0.8, -0.9, 0.0])
    assert metrics.tpp_dense(beta_hat, beta) == pytest.approx(1.0)


def test_fdp_dense_no_selection():
    beta = np.array([1.0, -1.0, 0.0])
    beta_hat = np.zeros(3)
    assert metrics.fdp_dense(beta_hat, beta) == pytest.approx(0.0)


def test_tpp_dense_no_selection():
    beta = np.array([1.0, -1.0, 0.0])
    beta_hat = np.zeros(3)
    assert metrics.tpp_dense(beta_hat, beta) == pytest.approx(0.0)


def test_the_numerical_zero_of_the_dense_metrics_is_machine_epsilon():
    eps = float(np.finfo(np.float64).eps)
    beta = np.array([1.0, 0.0, 0.0])
    # 5e-16 lies between machine epsilon and 1e-15, the default of the versions before 1.1.0
    beta_hat = np.array([1.0, 5e-16, 0.0])
    assert metrics.fdp_dense(beta_hat, beta) == pytest.approx(0.5)
    assert metrics.fdp_dense(beta_hat, beta, eps=1e-15) == 0.0
    assert metrics.tpp_dense(np.array([5e-16, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert metrics.tpp_dense(np.array([5e-16, 0.0]), np.array([1.0, 0.0]), eps=1e-15) == 0.0
    # a coefficient at machine epsilon counts as zero
    assert metrics.fdp_dense(np.array([1.0, eps, 0.0]), beta) == 0.0
    assert metrics.fdp_dense(np.array([1.0, 2.0 * eps, 0.0]), beta) == pytest.approx(0.5)
    # the signatures show the default, the value of C++
    for function in (metrics.fdp_dense, metrics.tpp_dense):
        assert f"= {eps!r}" in function.__doc__.splitlines()[0]


# ---------------------------------------------------------------------------
# The counts
# ---------------------------------------------------------------------------

def test_the_counts_of_a_selection():
    # selected={0,1,5}, true={0,1,2}: 0 and 1 are found, 5 is false, 2 is missed
    assert metrics.true_positives([0, 1, 5], [0, 1, 2]) == 2
    assert metrics.false_positives([0, 1, 5], [0, 1, 2]) == 1
    assert metrics.false_negatives([0, 1, 5], [0, 1, 2]) == 1


def test_a_measure_with_zero_over_zero_is_zero():
    none, some = [], [1, 2, 5]
    # Nothing is selected
    assert metrics.fdp(none, some) == 0.0
    assert metrics.fdp(none, none) == 0.0
    assert metrics.precision(none, some) == 0.0
    assert metrics.precision(none, none) == 0.0
    # The true support is empty
    assert metrics.tpp(some, none) == 0.0
    assert metrics.tpp(none, none) == 0.0
    assert metrics.recall(some, none) == 0.0
    assert metrics.recall(none, none) == 0.0
    # Coefficient vectors without a non-zero entry
    zero, beta = np.zeros(4), np.array([1.0, -2.0, 0.0, 0.0])
    assert metrics.fdp_dense(zero, beta) == 0.0
    assert metrics.fdp_dense(zero, zero) == 0.0
    assert metrics.tpp_dense(beta, zero) == 0.0
    assert metrics.tpp_dense(zero, zero) == 0.0
    # The F1 score of two zeros, and the summary of two empty sets
    assert metrics.f1_score(0.0, 0.0) == 0.0
    assert metrics.f1(none, none) == 0.0
    s = metrics.summary(none, none)
    assert (s.fdp, s.tpp, s.precision, s.f1) == (0.0, 0.0, 0.0, 0.0)
    # No 0/0: under an empty true support every selected variable is a false positive
    assert metrics.fdp(some, none) == 1.0
    assert metrics.fdp_dense(beta, zero) == 1.0


def test_the_counts_of_empty_sets():
    assert metrics.true_positives([], [0, 1]) == 0
    assert metrics.false_positives([], [0, 1]) == 0
    assert metrics.false_negatives([], [0, 1]) == 2
    assert metrics.true_positives([0, 1], []) == 0
    assert metrics.false_positives([0, 1], []) == 2
    assert metrics.false_negatives([0, 1], []) == 0


def test_index_sets_may_be_numpy_arrays():
    selected = np.array([1, 2, 5])
    truth = np.flatnonzero(np.array([0.0, 1.5, 0.0, -2.0, 0.0, 0.5, 0.0, 1.0]))
    assert metrics.fdp(selected, truth) == pytest.approx(1.0 / 3.0)
    assert metrics.tpp(selected, truth) == pytest.approx(0.5)
    assert metrics.summary(selected, truth).true_positives == 2


# ---------------------------------------------------------------------------
# f1_score() and f1()
# ---------------------------------------------------------------------------

def test_f1_score_of_two_given_values():
    # 2 * (precision * recall) / (precision + recall)
    assert metrics.f1_score(1.0, 1.0) == 1.0
    assert metrics.f1_score(0.0, 1.0) == 0.0
    assert metrics.f1_score(1.0, 0.0) == 0.0
    assert metrics.f1_score(0.5, 0.5) == pytest.approx(0.5)
    assert metrics.f1_score(0.0, 0.0) == 0.0
    assert metrics.f1_score(precision=0.5, recall=1.0) == pytest.approx(2.0 / 3.0)


def test_f1_of_index_sets_is_the_harmonic_mean_of_precision_and_recall():
    truth = [1, 3, 5, 7]
    pred = [1, 2, 5]
    # precision 2 / 3 and recall 2 / 4 give 2 * TP / (|selected| + |truth|) = 4 / 7
    assert metrics.f1(pred, truth) == pytest.approx(4.0 / 7.0)
    assert metrics.f1(pred, truth) == metrics.f1_score(metrics.precision(pred, truth), metrics.recall(pred, truth))
    assert metrics.f1(truth, truth) == 1.0
    # No true positive, an empty selection and an empty support give 0
    assert metrics.f1([0, 2], truth) == 0.0
    assert metrics.f1([], truth) == 0.0
    assert metrics.f1(pred, []) == 0.0
    assert metrics.f1([], []) == 0.0


# ---------------------------------------------------------------------------
# summary() and MetricsSummary
# ---------------------------------------------------------------------------

def test_summary_holds_every_metric():
    truth = [1, 3, 5, 7]
    pred = [1, 2, 5]
    m = metrics.summary(pred, truth)
    assert isinstance(m, metrics.MetricsSummary)
    assert m.true_positives == 2
    assert m.false_positives == 1
    assert m.false_negatives == 2
    assert m.fdp == pytest.approx(1.0 / 3.0)
    assert m.tpp == pytest.approx(0.5)
    assert m.precision == pytest.approx(2.0 / 3.0)
    assert m.f1 == pytest.approx(4.0 / 7.0)


@pytest.mark.parametrize("selected, support", [([1, 2, 5], [1, 3, 5, 7]), ([], [1, 3, 5, 7]), ([1, 2, 5], []),
                                               ([], []), ([1, 3, 5, 7], [1, 3, 5, 7])])
def test_summary_follows_the_conventions_of_the_single_functions(selected, support):
    s = metrics.summary(selected, support)
    assert s.true_positives == metrics.true_positives(selected, support)
    assert s.false_positives == metrics.false_positives(selected, support)
    assert s.false_negatives == metrics.false_negatives(selected, support)
    assert s.fdp == metrics.fdp(selected, support)
    assert s.tpp == metrics.tpp(selected, support)
    assert s.tpp == metrics.recall(selected, support)
    assert s.precision == metrics.precision(selected, support)
    assert s.f1 == metrics.f1(selected, support)


def test_the_fields_of_a_summary_are_read_only_and_it_prints_them():
    m = metrics.summary([1, 2, 5], [1, 3, 5, 7])
    with pytest.raises(AttributeError):
        m.fdp = 0.0
    text = repr(m)
    assert text.startswith("MetricsSummary(true_positives=2, false_positives=1, false_negatives=2, fdp=0.333")
    assert text.endswith(")")
    for field in ("tpp=0.5", "precision=0.666", "f1=0.571"):
        assert field in text


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

def test_the_module_exports_the_names_of_the_cpp_namespace():
    assert sorted(metrics.__all__) == sorted([
        "MetricsSummary", "true_positives", "false_positives", "false_negatives", "fdp", "tpp", "fdp_dense",
        "tpp_dense", "precision", "recall", "f1_score", "f1", "summary"])
    for name in metrics.__all__:
        assert hasattr(metrics, name), name
    import trexselector
    assert trexselector.metrics is metrics
    assert "metrics" in trexselector.__all__
