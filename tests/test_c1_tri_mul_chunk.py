import numpy as np
import pytest

from drill import load

m = load("c1_tri_mul_chunk")


def rand(n, c, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n, c)), rng.normal(size=(n, n, c))


def test_outgoing_and_incoming_follow_the_formulas():
    a, b = rand(5, 3, 0)
    p_out = m.tri_mul(a, b, outgoing=True)
    p_in = m.tri_mul(a, b, outgoing=False)
    i, j, c = 1, 3, 2
    assert np.isclose(p_out[i, j, c], sum(a[i, k, c] * b[j, k, c] for k in range(5)))
    assert np.isclose(p_in[i, j, c], sum(a[k, i, c] * b[k, j, c] for k in range(5)))


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 100])
def test_chunked_matches_full_and_reuses_a(outgoing, chunk):
    a, b = rand(7, 4, 1)
    expected = m.tri_mul(a, b, outgoing=outgoing)
    out = m.tri_mul_chunked(a, b, chunk, outgoing=outgoing)
    assert np.allclose(out, expected, atol=1e-9)
    assert np.shares_memory(out, a)


def test_b_is_left_untouched():
    a, b = rand(6, 2, 2)
    b0 = b.copy()
    m.tri_mul_chunked(a, b, 2)
    assert np.array_equal(b, b0)


def test_peak_temporary_memory_full_vs_chunked():
    n, c = 64, 8
    a, b = rand(n, c, 3)
    t_full, t_chunk = m.MemTracker(), m.MemTracker()
    m.tri_mul(a, b, tracker=t_full)
    m.tri_mul_chunked(a.copy(), b, 8, tracker=t_chunk)
    assert t_full.peak == n * n * c * 8
    assert t_chunk.peak == 8 * n * c * 8
    assert t_chunk.current == 0


def test_last_chunk_may_be_smaller():
    n, c = 10, 2
    a, b = rand(n, c, 4)
    t = m.MemTracker()
    m.tri_mul_chunked(a, b, 4, tracker=t)          # blocks of 4, 4, 2 rows
    assert t.peak == 4 * n * c * 8


def test_non_positive_chunk_is_rejected():
    a, b = rand(3, 1, 5)
    with pytest.raises(ValueError):
        m.tri_mul_chunked(a, b, 0)


def oom_above(limit, log=None):
    def fn(cs):
        if log is not None:
            log.append(cs)
        if cs > limit:
            raise RuntimeError("CUDA out of memory")
    return fn


def test_tuner_finds_largest_viable_power_of_two():
    t = m.ChunkSizeTuner()
    assert t.tune(oom_above(20), ("N=384", "C=128"), 64) == 16


def test_tuner_tests_the_largest_candidate_first_and_stops_if_it_fits():
    log = []
    t = m.ChunkSizeTuner()
    assert t.tune(oom_above(1000, log), "sig", 64) == 64
    assert log == [64]


def test_tuner_adds_a_non_power_of_two_maximum():
    t = m.ChunkSizeTuner()
    assert t.tune(oom_above(1000), "sig", 48) == 48
    assert m.ChunkSizeTuner().tune(oom_above(40), "sig", 48) == 32


def test_tuner_assumes_chunk_one_is_viable_without_testing_it():
    log = []
    t = m.ChunkSizeTuner()
    assert t.tune(oom_above(0, log), "sig", 16) == 1
    assert 1 not in log


def test_tuner_caches_by_signature_and_max_chunk():
    log = []
    t = m.ChunkSizeTuner()
    fn = oom_above(20, log)
    first = t.tune(fn, ("N", 384), 64)
    calls = t.calls
    assert t.tune(fn, ("N", 384), 64) == first
    assert t.calls == calls                      # served from cache
    t.tune(fn, ("N", 512), 64)                   # new shape: tunes again
    assert t.calls > calls
    t.tune(fn, ("N", 384), 32)                   # same shape, different cap: tunes again
    assert t.calls == len(log)


def test_tuner_number_of_trials_is_logarithmic():
    t = m.ChunkSizeTuner()
    t.tune(oom_above(300), "sig", 1024)
    assert t.calls <= 5
