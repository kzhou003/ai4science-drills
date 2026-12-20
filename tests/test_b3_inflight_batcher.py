import random

import pytest

from drill import load

m = load("b3_inflight_batcher")


def test_memory_scalers():
    assert m.memory_scaler(100, 2.0, "n_atoms") == 100
    assert m.memory_scaler(100, 2.0, "n_atoms_x_density") == 5000
    assert m.memory_scaler(100, 0.0, "n_atoms_x_density") == 100
    with pytest.raises(ValueError):
        m.memory_scaler(1, 1.0, "n_edges_magic")


def test_best_fit_decreasing_puts_items_in_the_fullest_bin_that_fits():
    bins = m.best_fit_decreasing({"a": 6, "b": 5, "c": 4, "d": 3, "e": 2}, 10)
    assert bins == [{"a": 6, "c": 4}, {"b": 5, "d": 3, "e": 2}]


def test_best_fit_ties_keep_input_order():
    bins = m.best_fit_decreasing({"x": 5, "y": 5, "z": 5}, 10)
    assert bins == [{"x": 5, "y": 5}, {"z": 5}]


def test_best_fit_rejects_items_larger_than_a_bin():
    with pytest.raises(ValueError):
        m.best_fit_decreasing({"big": 11}, 10)


def test_first_batch_admits_in_queue_order_until_the_budget():
    b = m.InFlightBatcher([4, 3, 2, 5], max_scaler=10)
    assert b.first_batch() == [0, 1, 2]
    assert b.utilization() == pytest.approx(0.9)


def test_converged_systems_leave_and_queue_head_blocks_when_it_does_not_fit():
    b = m.InFlightBatcher([4, 3, 2, 5, 1], max_scaler=10)
    b.first_batch()
    batch, done = b.next_batch([False, True, False])
    assert done == [1]
    # 4 + 2 = 6 in use; the queue head (system 3, size 5) does not fit, so system 4 waits too
    assert batch == [0, 2]


def test_head_of_line_blocking_versus_skip_ahead():
    hol = m.InFlightBatcher([6, 8, 1, 1, 1], max_scaler=10)
    assert hol.first_batch() == [0]
    assert hol.utilization() == pytest.approx(0.6)
    skip = m.InFlightBatcher([6, 8, 1, 1, 1], max_scaler=10, skip_ahead=True)
    assert skip.first_batch() == [0, 2, 3, 4]
    assert skip.utilization() == pytest.approx(0.9)


def test_skipped_system_keeps_its_queue_position():
    b = m.InFlightBatcher([6, 8, 1, 3], max_scaler=10, skip_ahead=True)
    assert b.first_batch() == [0, 2, 3]
    batch, done = b.next_batch([True, False, False])
    assert done == [0]
    assert batch == [2, 3]            # 8 still does not fit next to 1 + 3
    batch, done = b.next_batch([True, True])
    assert batch == [1]


def test_max_iterations_force_completion():
    b = m.InFlightBatcher([2, 2, 2], max_scaler=10, max_iterations=3)
    b.first_batch()
    assert b.next_batch([False] * 3) == ([0, 1, 2], [])
    assert b.next_batch([False] * 3) == ([0, 1, 2], [])
    assert b.next_batch([False] * 3) == ([], [0, 1, 2])


def test_system_larger_than_the_budget_is_rejected():
    b = m.InFlightBatcher([3, 12], max_scaler=10)
    b.first_batch()
    with pytest.raises(ValueError):
        b.next_batch([True])


def test_wrong_convergence_length_is_rejected():
    b = m.InFlightBatcher([3, 3], max_scaler=10)
    b.first_batch()
    with pytest.raises(ValueError):
        b.next_batch([True])


def run(b, steps_needed):
    """Drive a batcher until done; system i converges after steps_needed[i] steps."""
    batch = b.first_batch()
    age = {i: 0 for i in range(len(steps_needed))}
    seen_util, steps = [], 0
    while batch:
        seen_util.append(b.utilization())
        assert sum(b.scalers[i] for i in batch) <= b.max_scaler
        for i in batch:
            age[i] += 1
        batch, _ = b.next_batch([age[i] >= steps_needed[i] for i in batch])
        steps += 1
    return steps, seen_util


def test_long_random_run_completes_everything_once_and_never_exceeds_budget():
    rng = random.Random(8)
    n = 300
    scalers = [rng.choice([1, 1, 2, 3, 8]) for _ in range(n)]
    steps_needed = [rng.randint(1, 30) for _ in range(n)]
    for skip in (False, True):
        b = m.InFlightBatcher(scalers, max_scaler=12, skip_ahead=skip)
        run(b, steps_needed)
        assert sorted(b.completed_order) == list(range(n))
        assert len(set(b.completed_order)) == n


def test_skip_ahead_fills_memory_early_but_starves_big_systems_into_a_long_tail():
    rng = random.Random(8)
    n = 300
    scalers = [rng.choice([1, 1, 2, 3, 8]) for _ in range(n)]
    steps_needed = [rng.randint(1, 30) for _ in range(n)]
    s_hol, u_hol = run(m.InFlightBatcher(scalers, 12), steps_needed)
    s_skip, u_skip = run(m.InFlightBatcher(scalers, 12, skip_ahead=True), steps_needed)
    # numbers from the reference solution
    assert (s_hol, s_skip) == (1463, 1489)
    half = s_hol // 2
    assert sum(u_skip[:half]) / half > sum(u_hol[:half]) / half + 0.05
