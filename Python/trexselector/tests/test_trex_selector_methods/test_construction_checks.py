"""The selectors check at construction: a refusal of a derived selector leaves X untouched, T-Rex+SPCA and the
biobank screening refuse what their inner selectors would refuse inside select(), a solver of another selector
is refused by every selector that cannot run it, the grid of T-Rex+DA has its bound, the two composite
selectors run once, and a selector does not check the lambda2 of the solver parameters that it does not read."""
import math
import re

import numpy as np
import pytest

import trexselector as tsn

N, P = 100, 20
NAN, INF = float("nan"), float("inf")

FOREIGN = {
    "TIENET": "solver_type = TIENET needs a group assignment. Use TRexGVSSelector with gvs_type = IEN.",
    "TIENET_AUG": "solver_type = TIENET_AUG needs a group assignment. Use TRexGVSSelector with gvs_type = IEN.",
    "TIKNET": "solver_type = TIKNET needs a Tikhonov penalty matrix. Use TRexTikhonovSelector.",
}
RUNS_NO_FOREIGN_SOLVER = [("TRexSelector", "TRexControl"), ("TRexDASelector", "TRexDAControl"),
                          ("TRexScreeningSelector", "TRexScreeningControl"),
                          ("TRexBiobankScreeningSelector", "TRexBiobankScreeningControl")]
ONCE = "this selector has run already and can no longer run. Construct a new one."


def _data(seed=11):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.standard_normal((N, P)))
    y = X[:, :4] @ np.array([4.0, -3.0, 3.0, 2.0]) + rng.standard_normal(N)
    return X, y


def _quiet(cls, **fields):
    """A control with few random experiments, a seed and no output."""
    return cls(**{"K": 4, "seed": 7, "verbose": False, **fields})


def _pairs():
    """Contiguous groups of two over the p = 20 variables."""
    return [j // 2 for j in range(P)]


def _tikhonov(**fields):
    return _quiet(tsn.TRexTikhonovControl, penalty_structure=tsn.TikhonovPenaltyStructure.GROUP_CENTERING,
                  prior_groups=_pairs(), lambda2=1.0, **fields)


def _refusal(build, X):
    """The text of the ValueError of build(), after the check that X holds the bits it had."""
    X0 = X.copy(order="F")
    with pytest.raises(ValueError) as error:
        build()
    assert np.array_equal(X, X0, equal_nan=True)
    return str(error.value)


# ---------------------------------------------------------------------------
# A solver of another selector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("selector, control", RUNS_NO_FOREIGN_SOLVER)
@pytest.mark.parametrize("solver", list(FOREIGN))
def test_a_solver_of_another_selector_is_refused_at_construction(selector, control, solver):
    """TIENET, TIENET_AUG and TIKNET need the data of T-Rex+GVS and T-Rex+Tikhonov. The text is the one of the
    C++ constructor, where the package had a text of its own."""
    X, y = _data()
    ctrl = _quiet(getattr(tsn, control), solver_type=getattr(tsn.TSolverType, solver))
    text = _refusal(lambda: getattr(tsn, selector)(X, y, ctrl), X)
    assert text == f"{selector}: {FOREIGN[solver]}"


# ---------------------------------------------------------------------------
# The derived selectors
# ---------------------------------------------------------------------------

def test_a_derived_selector_refuses_its_options_before_x_is_touched():
    """Before, the base constructor had standardized X in place, and X came back equal up to rounding."""
    cases = [
        (tsn.TRexDASelector, _quiet(tsn.TRexDAControl, rho_thresh_da=2.0),
         "TRexDASelector: rho_thresh_da must be in [0, 1]. Got: 2"),
        (tsn.TRexGVSSelector, _quiet(tsn.TRexGVSControl, lambda2=1.0, corr_max=2.0),
         "TRexGVSSelector: corr_max must be in [0, 1]"),
        (tsn.TRexGVSSelector, _quiet(tsn.TRexGVSControl, lambda2=1.0, lloop_strategy=tsn.LLoopStrategy.PERMUTATION),
         "TRexGVSSelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED. Row permutations of one "
         "base dummy matrix cannot carry the covariance of the cluster dummies. Got: PERMUTATION"),
        (tsn.TRexScreeningSelector, _quiet(tsn.TRexScreeningControl, R_boot=1),
         "TRexScreeningSelector: R_boot must be >= 2. Got: 1"),
        (tsn.TRexScreeningSelector, _quiet(tsn.TRexScreeningControl, lloop_strategy=tsn.LLoopStrategy.HCONCAT),
         "TRexScreeningSelector: lloop_strategy must be STANDARD, SEEDED, PERMUTATION or PERMUTATION_SEEDED. "
         "Screening runs a single pass at L = p and T = 1, and HCONCAT and SKIPL describe the growth of the "
         "L-loop. Got: HCONCAT"),
        (tsn.TRexTikhonovSelector, _tikhonov(cv_dfmax_ratio=INF),
         "TRexTikhonovSelector: cv_dfmax_ratio must be finite"),
        (tsn.TRexTikhonovSelector, _tikhonov(solver_type=tsn.TSolverType.TLARS),
         "TRexTikhonovSelector: solver_type must be TIKNET"),
    ]
    for selector, control, text in cases:
        X, y = _data()
        assert text in _refusal(lambda: selector(X, y, control), X)
        # No selector holds X, so the next one takes it
        tsn.TRexSelector(X, y, _quiet(tsn.TRexControl)).restore()


def test_the_base_check_comes_before_the_check_of_the_derived_selector():
    X, y = _data()
    da = _quiet(tsn.TRexDAControl, rho_thresh_da=2.0)
    da.K = 1
    assert _refusal(lambda: tsn.TRexDASelector(X, y, da), X) == "TRexDASelector: K must be >= 2. Got: 1"
    gvs = _quiet(tsn.TRexGVSControl, lambda2=1.0, corr_max=2.0, max_inner_threads=0)
    assert _refusal(lambda: tsn.TRexGVSSelector(X, y, gvs), X) == (
        "TRexGVSSelector: max_inner_threads must be >= 1. Got: 0")


# ---------------------------------------------------------------------------
# The grid of T-Rex+DA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["BT", "NN"])
def test_the_grid_of_trex_da_holds_at_most_p_thresholds(method):
    """hc_grid_length is between 1 and p, and 0 stands for min(20, p). The library had no upper bound."""
    def control(length):
        return _quiet(tsn.TRexDAControl, da_method=getattr(tsn.DAMethod, method), hc_grid_length=length)

    X, y = _data()
    for length in (P + 1, 10**6):
        assert _refusal(lambda: tsn.TRexDASelector(X, y, control(length)), X) == (
            f"TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: hc_grid_length = "
            f"{length}, p = {P}")
    for length in (0, 1, P):
        X, y = _data()
        tsn.TRexDASelector(X, y, control(length))


def test_the_grid_bound_holds_for_prior_groups_and_not_for_ar1_and_equi():
    X, y = _data()
    groups = _quiet(tsn.TRexDAControl, prior_groups=[_pairs()], hc_grid_length=P + 1)
    assert _refusal(lambda: tsn.TRexDASelector(X, y, groups), X) == (
        f"TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: hc_grid_length = {P + 1}, "
        f"p = {P}")
    for method in (tsn.DAMethod.AR1, tsn.DAMethod.EQUI):       # they do not read the grid
        X, y = _data()
        tsn.TRexDASelector(X, y, _quiet(tsn.TRexDAControl, da_method=method, hc_grid_length=10**6))


# ---------------------------------------------------------------------------
# T-Rex+GVS as T-Rex+Tikhonov
# ---------------------------------------------------------------------------

def test_gvs_checks_lambda2_and_the_sizes_of_its_cross_validation_at_construction():
    """Before, NaN counted as "not supplied", infinity ran as a fixed value, and a wrong size was refused by
    the tuner inside select()."""
    def refused(**fields):
        X, y = _data()
        return _refusal(lambda: tsn.TRexGVSSelector(X, y, _quiet(tsn.TRexGVSControl, **fields)), X)

    for bad in (NAN, INF, -INF):
        assert refused(lambda2=bad).startswith(
            "TRexGVSSelector: lambda2 must be finite. A value >= 0 is used as it is, a negative value lets "
            "lambda2_method choose it. Got: ")
    for folds in (1, N + 1):
        assert refused(cv_n_folds=folds) == (
            f"TRexGVSSelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = {folds}, n = {N}")
    assert refused(cv_n_lambda=0) == (
        "TRexGVSSelector: cv_n_lambda must be >= 1 for the rule of lambda2_method. Got: 0")
    assert refused(gvs_type=tsn.GVSType.IEN, cv_n_lambda2=0) == (
        "TRexGVSSelector: cv_n_lambda2 and cv_n_lambda1 must be >= 1 for the rules CV_1SE_IEN_CCD and "
        "CV_MIN_IEN_CCD. Got: cv_n_lambda2 = 0, cv_n_lambda1 = 40")

    X, y = _data()                      # the IEN track does not read cv_n_lambda
    tsn.TRexGVSSelector(X, y, _quiet(tsn.TRexGVSControl, gvs_type=tsn.GVSType.IEN, cv_n_lambda=0))
    X, y = _data()                      # a fixed lambda2 runs no cross-validation
    tsn.TRexGVSSelector(X, y, _quiet(tsn.TRexGVSControl, lambda2=1.0, cv_n_folds=1, cv_n_lambda=0))


# ---------------------------------------------------------------------------
# The two composite selectors
# ---------------------------------------------------------------------------

def test_spca_checks_its_control_and_the_design_at_construction():
    """What the T-Rex+GVS runs refused inside select(), after X was centered and the PCA had run."""
    def refused(**fields):
        X, _ = _data()
        return _refusal(lambda: tsn.TRexSPCASelector(X, _quiet(tsn.TRexSPCAControl, M=2, **fields)), X)

    assert refused(lambda2=1.0, K=1) == "TRexSPCASelector: K must be >= 2. Got: 1"
    assert refused(lambda2=1.0, max_inner_threads=0) == "TRexSPCASelector: max_inner_threads must be >= 1. Got: 0"
    assert refused(lambda2=1.0, max_outer_threads=0) == "TRexSPCASelector: max_outer_threads must be >= 1. Got: 0"
    assert refused(lambda2=1.0, opt_thresh=NAN) == "TRexSPCASelector: opt_thresh must be in [0, 1]. Got: NaN"
    assert "TRexSPCASelector: corr_max must be in [0, 1]" in refused(lambda2=1.0, corr_max=NAN)
    assert "TRexSPCASelector: lambda2 must be finite" in refused(lambda2=NAN)
    assert refused(cv_n_folds=1) == (
        f"TRexSPCASelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 1, n = {N}")
    assert refused(lambda2=1.0, prior_groups=[0, 1, 2]) == (
        "TRexSPCASelector: prior_groups must have one entry per predictor. Got: 3 entries and 20 predictors.")


@pytest.mark.parametrize("mode", ["L2", "ZSCORE", "NONE"])
def test_spca_checks_the_design_at_construction(mode):
    control = _quiet(tsn.TRexSPCAControl, M=2, lambda2=1.0, scaling_mode=getattr(tsn.ScalingMode, mode))
    X, _ = _data()
    X[3, 5] = NAN
    assert "TRexSPCASelector: X(3, 5) is not finite" in _refusal(lambda: tsn.TRexSPCASelector(X, control), X)
    X, _ = _data()
    X[:, 4] = 2.5
    # The selector centers X in every mode, so the text never points to ScalingMode::NONE
    text = _refusal(lambda: tsn.TRexSPCASelector(X, control), X)
    assert text.startswith("TRexSPCASelector: column 4 (0-based) of X is constant"), text
    assert text.endswith("remove it from X (T-Rex+SPCA centers X in every scaling mode)."), text
    assert "ScalingMode::NONE" not in text


def test_spca_reads_x_at_construction_and_writes_nothing():
    X, _ = _data()
    X0 = X.copy(order="F")
    sel = tsn.TRexSPCASelector(X, _quiet(tsn.TRexSPCAControl, M=2, lambda2=1.0))
    assert np.array_equal(X, X0)
    sel.select()
    assert np.allclose(X, X0, atol=1e-12)


def test_the_biobank_screening_checks_its_control_at_construction():
    """What the T-Rex+Screening runs refused at the first phenotype and the fallback run for a phenotype outside
    the bounds. The two FDR bounds, which no code checked, must satisfy 0 <= lower <= upper <= 1."""
    def build(**fields):
        X, y = _data()
        return X, lambda: tsn.TRexBiobankScreeningSelector(X, y, _quiet(tsn.TRexBiobankScreeningControl, **fields))

    def refused(**fields):
        X, call = build(**fields)
        return _refusal(call, X)

    for target in (1.5, NAN):               # read by the fallback run alone
        assert refused(tFDR=target).startswith("TRexBiobankScreeningSelector: tFDR must be in [0, 1]. Got: ")
    for lower, upper in ((0.2, 0.1), (-0.1, 0.1), (0.1, 1.5), (NAN, 0.1), (0.1, NAN), (0.99, 0.0)):
        assert refused(lower_bound_FDR=lower, upper_bound_FDR=upper).startswith(
            "TRexBiobankScreeningSelector: the FDR bounds must satisfy 0 <= lower_bound_FDR <= upper_bound_FDR "
            "<= 1. Got: ")
    for lower, upper in ((0.0, 1.0), (0.1, 0.1), (0.0, 0.0), (1.0, 1.0)):
        build(lower_bound_FDR=lower, upper_bound_FDR=upper)[1]()
    assert refused(K=1) == "TRexBiobankScreeningSelector: K must be >= 2. Got: 1"
    assert refused(max_inner_threads=0) == "TRexBiobankScreeningSelector: max_inner_threads must be >= 1. Got: 0"
    assert refused(max_dummy_multiplier=0) == "TRexBiobankScreeningSelector: max_dummy_multiplier must be >= 1. Got: 0"
    assert refused(R_boot=1) == "TRexBiobankScreeningSelector: R_boot must be >= 2. Got: 1"
    assert "TRexBiobankScreeningSelector: rho_thresh_da must be in [0, 1]" in refused(rho_thresh_da=NAN)


def test_the_biobank_screening_checks_the_data_at_construction():
    control = _quiet(tsn.TRexBiobankScreeningControl)
    X, y = _data()
    assert _refusal(lambda: tsn.TRexBiobankScreeningSelector(X, y[:-1].copy(), control), X) == (
        "TRexBiobankScreeningSelector: y must have one entry per row of X. Got: 99 entries and 100 rows.")
    y_nan = y.copy()
    y_nan[2] = NAN
    assert _refusal(lambda: tsn.TRexBiobankScreeningSelector(X, y_nan, control), X) == (
        "TRexBiobankScreeningSelector: y(2) is not finite (NaN or Inf; 0-based index).")
    assert _refusal(lambda: tsn.TRexBiobankScreeningSelector(X, np.ones((N - 1, 2), order="F"), control), X) == (
        "TRexBiobankScreeningSelector: Y must have the rows of X. Got: 99 rows of Y and 100 rows of X.")
    Y = np.asfortranarray(np.column_stack([y, y]))
    Y[7, 1] = INF
    assert _refusal(lambda: tsn.TRexBiobankScreeningSelector(X, Y, control), X) == (
        "TRexBiobankScreeningSelector: Y(7, 1) is not finite (NaN or Inf; 0-based indices).")

    X[3, 5] = INF
    assert "TRexBiobankScreeningSelector: X(3, 5) is not finite" in _refusal(
        lambda: tsn.TRexBiobankScreeningSelector(X, y, control), X)
    X, y = _data()
    X[:, 4] = 2.5
    assert "TRexBiobankScreeningSelector: column 4 (0-based) of X is constant" in _refusal(
        lambda: tsn.TRexBiobankScreeningSelector(X, y, control), X)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def test_spca_runs_once():
    """As the five selectors of the T-Rex family. Before, a second select() ran again, with another result
    under a negative seed."""
    X, _ = _data()
    sel = tsn.TRexSPCASelector(X, _quiet(tsn.TRexSPCAControl, M=2, lambda2=1.0))
    V = sel.select().V.copy()
    for _ in range(2):
        with pytest.raises(RuntimeError, match=re.escape(f"TRexSPCASelector: {ONCE}")):
            sel.select()
    np.testing.assert_array_equal(sel.V, V)
    np.testing.assert_array_equal(sel.get_result().V, V)


def test_the_biobank_screening_runs_once():
    X, y = _data()
    control = _quiet(tsn.TRexBiobankScreeningControl)
    sel = tsn.TRexBiobankScreeningSelector(X, y, control)
    first = sel.select()
    assert isinstance(first, tsn.TRexBiobankScreeningResult)
    with pytest.raises(RuntimeError, match=re.escape(f"TRexBiobankScreeningSelector: {ONCE}")):
        sel.select()

    X, y = _data()
    sel = tsn.TRexBiobankScreeningSelector(X, np.asfortranarray(np.column_stack([y, -y])), control)
    assert len(sel.select()) == 2
    with pytest.raises(RuntimeError, match=re.escape(f"TRexBiobankScreeningSelector: {ONCE}")):
        sel.select()
    assert math.isfinite(first.estimated_FDR)


# ---------------------------------------------------------------------------
# A field that a selector does not read
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("unread", [-1.0, NAN])
def test_the_lambda2_of_the_solver_parameters_is_checked_where_it_is_read(unread):
    """T-Rex+GVS, T-Rex+SPCA and T-Rex+Tikhonov read the lambda2 of their own control, so a negative value or a
    NaN in solver_params.lambda2 builds and changes no result. The other selectors refuse it under their name."""
    def run(build, change):
        X, y = _data()
        control = build()
        if change:
            control.solver_params.lambda2 = unread
        return X, y, control

    X, y, control = run(lambda: _quiet(tsn.TRexGVSControl, lambda2=1.0), False)
    plain = tsn.TRexGVSSelector(X, y, control).select()
    X, y, control = run(lambda: _quiet(tsn.TRexGVSControl, lambda2=1.0), True)
    other = tsn.TRexGVSSelector(X, y, control).select()
    assert list(other.selected_indices) == list(plain.selected_indices)
    assert np.array_equal(other.Phi_prime, plain.Phi_prime)

    X, y, control = run(lambda: _tikhonov(), False)
    plain = tsn.TRexTikhonovSelector(X, y, control).select()
    X, y, control = run(lambda: _tikhonov(), True)
    other = tsn.TRexTikhonovSelector(X, y, control).select()
    assert list(other.selected_indices) == list(plain.selected_indices)
    assert np.array_equal(other.Phi_prime, plain.Phi_prime)

    X, _, control = run(lambda: _quiet(tsn.TRexSPCAControl, M=2, lambda2=1.0), False)
    plain_V = np.array(tsn.TRexSPCASelector(X, control).select().V)
    X, _, control = run(lambda: _quiet(tsn.TRexSPCAControl, M=2, lambda2=1.0), True)
    assert np.array_equal(np.array(tsn.TRexSPCASelector(X, control).select().V), plain_V)

    if unread == -1.0:
        for selector, kind in ((tsn.TRexSelector, tsn.TRexControl), (tsn.TRexDASelector, tsn.TRexDAControl),
                               (tsn.TRexScreeningSelector, tsn.TRexScreeningControl),
                               (tsn.TRexBiobankScreeningSelector, tsn.TRexBiobankScreeningControl)):
            X, y, control = run(lambda: _quiet(kind), True)
            assert _refusal(lambda: selector(X, y, control), X) == (
                f"{selector.__name__}: lambda2 must be >= 0. Got: -1")


def test_a_refused_keyword_leaves_a_control_that_can_still_be_read():
    """A keyword constructor that a setter refuses leaves the object of the setter in the traceback. It is a
    Python-owned control, so reading it after the constructor returned gives its values."""
    try:
        tsn.TRexDAControl(K=33, trex_ctrl=tsn.TRexControl())
    except AttributeError as error:
        tb = error.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        held = tb.tb_frame.f_locals.get("self")
        assert held is not None
        assert held.K == 33
        assert held.tFDR == tsn.TRexDAControl().tFDR
        assert list(held.prior_groups) == []
    else:
        pytest.fail("the gone keyword trex_ctrl was taken")
