import numpy as np
import pytest

from dispo_agent.topsis import entropy_weights, sensitivity, topsis


def test_dominating_and_dominated_alternatives():
    X = np.array([[9, 1], [5, 5], [1, 9]], float)   # col0 benefit, col1 cost
    r = topsis(X, [0.5, 0.5], [True, False])
    assert r.score[0] == pytest.approx(1.0)
    assert r.score[2] == pytest.approx(0.0)
    assert list(r.rank) == [1, 2, 3]


def test_hand_calculated_example():
    # 2 alternatives, 2 benefit criteria, equal weights.
    X = np.array([[3.0, 4.0], [4.0, 3.0]])
    r = topsis(X, [1, 1], [True, True])
    # Symmetric alternatives must tie at 0.5.
    assert r.score == pytest.approx([0.5, 0.5])


def test_scale_invariance_of_criteria():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, (50, 4))
    w, b = [0.4, 0.3, 0.2, 0.1], [True, False, True, False]
    base = topsis(X, w, b).rank
    X2 = X.copy()
    X2[:, 1] *= 1000          # change units of one criterion
    assert (topsis(X2, w, b).rank == base).all()


def test_cost_direction_reverses_preference():
    X = np.array([[1.0], [2.0], [3.0]])
    assert topsis(X, [1], [True]).score.argmax() == 2
    assert topsis(X, [1], [False]).score.argmax() == 0


def test_entropy_weights_ignore_constant_criterion():
    X = np.column_stack([np.full(20, 5.0), np.linspace(1, 20, 20)])
    w = entropy_weights(X)
    assert w[0] == pytest.approx(0.0, abs=1e-9)
    assert w.sum() == pytest.approx(1.0)


def test_sensitivity_zero_perturbation_is_perfectly_stable():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (200, 3))
    s = sensitivity(X, [0.5, 0.3, 0.2], [True, True, False], draws=20, perturbation=0.0, top_n=20)
    assert s["spearman_mean"] == pytest.approx(1.0)
    assert s["top_overlap_mean"] == pytest.approx(1.0)


def test_input_validation():
    with pytest.raises(ValueError):
        topsis(np.ones((3, 2)), [1, 1, 1], [True, True, True])
