from drill import load

m = load("c2_length_bucket_planner")

MEM = m.quadratic_mem(1.0, 10.0, 1000.0)
BUCKETS = [128, 256, 512, 1024]
REQS = [("a", 100), ("b", 250), ("c", 120), ("d", 500), ("e", 90),
        ("f", 260), ("g", 2000), ("h", 110), ("i", 127), ("j", 30)]


def test_bucket_len_rounds_up_and_passes_through_oversized():
    assert m.bucket_len(100, BUCKETS) == 128
    assert m.bucket_len(128, BUCKETS) == 128
    assert m.bucket_len(129, BUCKETS) == 256
    assert m.bucket_len(2000, BUCKETS) == 2000


def test_plan_groups_by_bucket_and_caps_batches_by_memory_and_max_batch():
    p = m.plan(REQS, BUCKETS, 600_000, MEM, max_batch=4)
    assert p.batches == [(128, ["a", "c", "e", "h"]), (128, ["i", "j"]),
                         (256, ["b"]), (512, ["d", "f"])]
    assert p.too_big == ["g"]


def test_padding_tokens_counts_bucket_minus_actual_length():
    p = m.plan(REQS, BUCKETS, 600_000, MEM, max_batch=4)
    assert p.padding_tokens == 461


def test_memory_budget_limits_batch_size_below_max_batch():
    p = m.plan([("x", 500), ("y", 510), ("z", 400)], BUCKETS, 600_000, MEM, max_batch=8)
    assert p.batches == [(512, ["x", "y"]), (512, ["z"])]       # 600k // 268k = 2


def test_execute_succeeds_when_estimate_is_right_and_exit_code_reports_too_big():
    p = m.plan(REQS, BUCKETS, 600_000, MEM, max_batch=4)
    r = m.execute(p, MEM, 600_000)
    assert r.succeeded == ["a", "c", "e", "h", "i", "j", "b", "d", "f"]
    assert r.failed == [] and r.n_ooms == 0
    assert r.exit_code == 1          # "g" never ran: the job did NOT fully succeed


def test_exit_code_is_zero_only_when_everything_ran():
    p = m.plan([q for q in REQS if q[0] != "g"], BUCKETS, 600_000, MEM, max_batch=4)
    assert m.execute(p, MEM, 600_000).exit_code == 0


def test_oom_splits_the_batch_and_retries_both_halves():
    p = m.plan(REQS, BUCKETS, 600_000, MEM, max_batch=4)
    r = m.execute(p, m.quadratic_mem(1.9, 10.0, 1000.0), 600_000)
    assert r.succeeded == ["a", "c", "e", "h", "i", "j", "b", "d", "f"]
    assert r.n_ooms == 1             # (d, f) together OOM, alone they fit


def test_single_request_that_still_ooms_is_failed_not_retried_forever():
    p = m.plan(REQS, BUCKETS, 600_000, MEM, max_batch=4)
    r = m.execute(p, m.quadratic_mem(2.5, 10.0, 1000.0), 600_000)
    assert r.failed == ["d", "f"]
    assert r.n_ooms == 3
    assert r.exit_code == 1


def test_bisection_depth_is_logarithmic():
    reqs = [(f"r{k}", 100) for k in range(8)]
    p = m.plan(reqs, [128], 10**9, MEM, max_batch=8)
    r = m.execute(p, MEM, 3 * MEM(128))          # only 3 fit at once
    assert r.succeeded == [f"r{k}" for k in range(8)]
    assert r.n_ooms == 3                          # 8 -> 4,4 -> 2,2,2,2


def test_execution_order_is_first_half_before_second_half():
    reqs = [(f"r{k}", 100) for k in range(5)]
    p = m.plan(reqs, [128], 10**9, MEM, max_batch=5)
    r = m.execute(p, MEM, 2 * MEM(128))
    assert r.succeeded == ["r0", "r1", "r2", "r3", "r4"]
