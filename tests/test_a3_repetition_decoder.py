import itertools
import math
import random

from drill import load

m = load("a3_repetition_decoder")


def cost_of(corr, w):
    return sum(wi for wi, c in zip(w, corr) if c)


def brute_force_cost(synd, w):
    """Minimum weight over ALL corrections with the right syndrome (2 candidates per syndrome)."""
    n = len(w)
    best = math.inf
    for bits in itertools.product([0, 1], repeat=n):
        if m.syndrome(list(bits)) == list(synd):
            best = min(best, cost_of(bits, w))
    return best


def test_syndrome_is_parity_of_neighbours():
    assert m.syndrome([0, 1, 1, 0, 1]) == [1, 0, 1, 1]


def test_no_defects_means_no_correction():
    w = m.edge_weights([0.1] * 5)
    assert m.decode([0, 0, 0, 0], w) == [0] * 5
    assert m.matching_cost([0, 0, 0, 0], w) == 0


def test_single_error_in_the_middle_is_corrected():
    w = m.edge_weights([0.1] * 5)
    err = [0, 0, 1, 0, 0]
    assert m.decode(m.syndrome(err), w) == err


def test_pairing_beats_two_boundary_matches_when_cheaper():
    w = m.edge_weights([0.1] * 7)
    synd = m.syndrome([0, 0, 1, 1, 0, 0, 0])      # defects at checks 1 and 3
    assert m.decode(synd, w) == [0, 0, 1, 1, 0, 0, 0]


def test_tie_prefers_left_boundary_for_uniform_weights():
    w = m.edge_weights([0.1] * 4)
    # one defect at check 1: left = bits {0,1}, right = bits {2,3}, same cost
    assert m.decode([0, 1, 0], w) == [1, 1, 0, 0]


def test_weights_decide_between_equal_length_paths():
    w = m.edge_weights([0.01, 0.01, 0.3, 0.3])     # bits 2,3 are much more likely to flip
    assert m.decode([0, 1, 0], w) == [0, 0, 1, 1]


def test_correction_reproduces_the_syndrome_and_is_minimum_weight():
    rng = random.Random(11)
    for _ in range(300):
        n = rng.randint(2, 9)
        p = [rng.uniform(0.01, 0.45) for _ in range(n)]
        w = m.edge_weights(p)
        err = [int(rng.random() < 0.3) for _ in range(n)]
        synd = m.syndrome(err)
        corr = m.decode(synd, w)
        assert len(corr) == n
        assert m.syndrome(corr) == synd
        best = brute_force_cost(synd, w)
        assert math.isclose(cost_of(corr, w), best, abs_tol=1e-9)
        assert math.isclose(m.matching_cost(synd, w), best, abs_tol=1e-9)


def test_logical_error_rate_is_deterministic_for_a_seed():
    p = [0.1] * 5
    assert m.logical_error_rate(p, 2000, seed=5) == m.logical_error_rate(p, 2000, seed=5)


def test_bigger_code_suppresses_logical_errors_below_threshold():
    r3 = m.logical_error_rate([0.15] * 3, 4000, seed=1)
    r7 = m.logical_error_rate([0.15] * 7, 4000, seed=1)
    r11 = m.logical_error_rate([0.15] * 11, 4000, seed=1)
    assert r3 < 0.15             # already better than an unprotected bit
    assert r11 < r7 < r3


def test_logical_error_rate_matches_reference_numbers():
    # numbers produced by the reference solution with the sampling order from the docstring
    assert m.logical_error_rate([0.1] * 5, 5000, seed=2) == 0.0094
    assert m.logical_error_rate([0.2, 0.05, 0.05, 0.05, 0.2], 5000, seed=3) == 0.0078
