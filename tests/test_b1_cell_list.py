import random

import pytest

from drill import load

m = load("b1_cell_list")


def random_system(rng, n, L, offset=0.0):
    # some atoms deliberately outside the box (unwrapped coordinates)
    return [tuple(rng.uniform(-L, 2 * L) + offset for _ in range(3)) for _ in range(n)]


def test_two_atoms_across_the_periodic_boundary_are_neighbours():
    pos = [(0.2, 5.0, 5.0), (9.9, 5.0, 5.0)]
    pairs, _ = m.cell_list_pairs(pos, [0, 0], [10.0], 1.0)
    assert pairs == [(0, 1, (-1, 0, 0)), (1, 0, (1, 0, 0))]


def test_cutoff_is_strict():
    pos = [(1.0, 1.0, 1.0), (2.0, 1.0, 1.0)]
    pairs, _ = m.cell_list_pairs(pos, [0, 0], [10.0], 1.0)
    assert pairs == []


def test_shift_is_valid_for_unwrapped_positions():
    pos = [(0.5, 0.5, 0.5), (20.2, 0.5, 0.5)]        # atom 1 is two boxes away
    pairs, _ = m.cell_list_pairs(pos, [0, 0], [10.0], 1.0)
    assert (0, 1, (-2, 0, 0)) in pairs


def test_atoms_in_different_systems_are_never_paired():
    pos = [(1.0, 1.0, 1.0), (1.1, 1.0, 1.0)]
    pairs, _ = m.cell_list_pairs(pos, [0, 1], [10.0, 10.0], 1.0)
    assert pairs == []


def test_box_smaller_than_twice_the_cutoff_is_rejected():
    with pytest.raises(ValueError):
        m.cell_list_pairs([(0, 0, 0), (1, 0, 0)], [0, 0], [3.0], 2.0)


def test_two_cells_per_dimension_does_not_double_count():
    rng = random.Random(4)
    pos = random_system(rng, 60, 5.0)
    pairs, _ = m.cell_list_pairs(pos, [0] * 60, [5.0], 2.4)      # nc = 2
    assert len(pairs) == len(set(pairs))
    assert pairs == m.brute_force_pairs(pos, [0] * 60, [5.0], 2.4)


def test_cutoff_at_exactly_half_the_box_still_works():
    rng = random.Random(5)
    pos = random_system(rng, 30, 4.0)
    pairs, _ = m.cell_list_pairs(pos, [0] * 30, [4.0], 2.0)      # nc = 2 (4 // 2)
    assert pairs == m.brute_force_pairs(pos, [0] * 30, [4.0], 2.0)
    pairs, _ = m.cell_list_pairs(pos, [0] * 30, [4.0], 1.9)      # nc = 2
    assert pairs == m.brute_force_pairs(pos, [0] * 30, [4.0], 1.9)


def test_matches_brute_force_on_a_random_batch_of_systems():
    rng = random.Random(9)
    pos, sys_idx = [], []
    boxes = [8.0, 12.0, 6.5]
    for s, (n, L) in enumerate(zip([40, 90, 25], boxes)):
        pos += random_system(rng, n, L)
        sys_idx += [s] * n
    # shuffle so atoms of one system are not contiguous
    order = list(range(len(pos)))
    rng.shuffle(order)
    pos = [pos[k] for k in order]
    sys_idx = [sys_idx[k] for k in order]
    pairs, _ = m.cell_list_pairs(pos, sys_idx, boxes, 2.5)
    assert pairs == m.brute_force_pairs(pos, sys_idx, boxes, 2.5)


def test_cell_list_checks_far_fewer_pairs_than_n_squared():
    rng = random.Random(2)
    n, L = 400, 40.0
    pos = [tuple(rng.uniform(0, L) for _ in range(3)) for _ in range(n)]
    pairs, checks = m.cell_list_pairs(pos, [0] * n, [L], 3.0)
    assert pairs == m.brute_force_pairs(pos, [0] * n, [L], 3.0)
    assert checks < n * (n - 1) / 10
