import numpy as np
import pytest

from drill import load

m = load("b2_mole_grouped")

E, IN, OUT = 4, 6, 5


def setup(sizes, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(E, OUT, IN))
    C = rng.random(size=(len(sizes), E))
    x = rng.normal(size=(sum(sizes), IN))
    return x, W, C


def reference(x, W, C, sizes, bias=None):
    Ws = np.einsum("eoi,se->soi", W, C)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    y = np.stack([x[r] @ Ws[owner[r]].T for r in range(len(x))]) if len(x) else np.zeros((0, OUT))
    return y + (bias if bias is not None else 0)


def test_loop_matches_the_definition_and_launches_once_per_system():
    sizes = [3, 7, 2]
    x, W, C = setup(sizes)
    c = m.LaunchCounter()
    y = m.mole_loop(x, W, C, sizes, c)
    assert np.allclose(y, reference(x, W, C, sizes))
    assert c.counts["mm"] == 3


def test_loop_handles_an_activation_checkpoint_chunk_that_splits_systems():
    sizes = [10, 10, 15]
    x, W, C = setup(sizes)
    full = reference(x, W, C, sizes)
    c = m.LaunchCounter()
    y = m.mole_loop(x[5:15], W, C, sizes, c, start=5)        # overlaps systems 0 and 1 only
    assert np.allclose(y, full[5:15])
    assert c.counts["mm"] == 2


def test_empty_systems_cost_no_launch():
    sizes = [4, 0, 3]
    x, W, C = setup(sizes)
    c = m.LaunchCounter()
    assert np.allclose(m.mole_loop(x, W, C, sizes, c), reference(x, W, C, sizes))
    assert c.counts["mm"] == 2


def test_plan_groups_sorts_by_size_and_bounds_padding():
    sizes = [3, 50, 4, 52, 7, 8, 0, 3]
    groups = m.plan_groups(sizes, max_pad=2.0)
    assert groups == [[3, 1, 5, 4], [2, 0, 7]]
    for g in groups:
        rows = [sizes[s] for s in g]
        assert len(g) * max(rows) <= 2.0 * sum(rows)


def test_plan_groups_breaks_ties_by_index_and_skips_empty_systems():
    assert m.plan_groups([5, 5, 0, 5]) == [[0, 1, 3]]


def test_max_pad_one_only_groups_equal_sizes():
    assert m.plan_groups([4, 4, 3, 3, 3], max_pad=1.0) == [[0, 1], [2, 3, 4]]


def test_grouped_matches_loop_with_bias():
    sizes = [3, 50, 4, 52, 7, 8, 0, 3]
    x, W, C = setup(sizes, seed=1)
    bias = np.arange(OUT, dtype=float)
    c1, c2 = m.LaunchCounter(), m.LaunchCounter()
    y1 = m.mole_loop(x, W, C, sizes, c1, bias=bias)
    y2 = m.mole_grouped(x, W, C, sizes, c2, bias=bias)
    assert np.allclose(y1, y2, atol=1e-9)
    assert c1.counts["mm"] == 7
    assert c2.counts["bmm"] == len(m.plan_groups(sizes)) == 2


def test_many_systems_need_far_fewer_launches():
    rng = np.random.default_rng(3)
    sizes = [int(v) for v in rng.integers(1, 200, size=64)]
    x, W, C = setup(sizes, seed=3)
    c1, c2 = m.LaunchCounter(), m.LaunchCounter()
    y1 = m.mole_loop(x, W, C, sizes, c1)
    y2 = m.mole_grouped(x, W, C, sizes, c2)
    assert np.allclose(y1, y2, atol=1e-9)
    assert c1.total == 64
    assert c2.total <= 10
