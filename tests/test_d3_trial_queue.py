import math
import random

import pytest

from drill import load

m = load("d3_trial_queue")


def runner(task, idx, attempt):
    if task == "flaky" and attempt < 2:
        return m.Outcome(2.0, None, "EnvironmentStartError")
    if task == "bad":
        return m.Outcome(5.0, 0.0, "AgentTimeoutError")
    return m.Outcome(10.0, 1.0 if idx % 2 == 0 else 0.0, None)


def policy():
    return m.RetryPolicy(max_retries=3, exclude={"AgentTimeoutError"}, min_wait=1.0, multiplier=2.0)
TRIALS = [("flaky", 0), ("ok", 0), ("ok", 1), ("bad", 0), ("ok", 2)]


def test_retry_policy_exclude_takes_precedence_over_include():
    p = m.RetryPolicy(include={"A", "B"}, exclude={"B"})
    assert p.is_retryable("A")
    assert not p.is_retryable("B")
    assert not p.is_retryable("C")
    assert m.RetryPolicy().is_retryable("Anything")


def test_backoff_is_exponential_and_capped():
    p = m.RetryPolicy(min_wait=1.0, multiplier=2.0, max_wait=5.0)
    assert [p.backoff(a) for a in range(5)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_job_schedule_with_retries_backoff_and_concurrency_limit():
    r = m.run_job(TRIALS, runner, 2, policy())
    flaky, ok0, ok1, bad, ok2 = r.results
    # flaky: 2 + backoff 1 + 2 + backoff 2 + 10 = 17, slot held during backoff
    assert flaky == m.TrialResult("flaky", 0, 1.0, None, 3, 0.0, 17.0)
    assert ok0 == m.TrialResult("ok", 0, 1.0, None, 1, 0.0, 10.0)
    assert (ok1.start, ok1.end) == (10.0, 20.0)
    assert (bad.start, bad.end, bad.attempts) == (17.0, 22.0, 1)      # excluded: not retried
    assert bad.exception == "AgentTimeoutError"
    assert (ok2.start, ok2.end) == (20.0, 30.0)
    assert r.makespan == 30.0


def test_retries_stop_at_max_retries_and_keep_the_last_exception():
    always = lambda t, i, a: m.Outcome(1.0, None, "SandboxError")
    r = m.run_job([("x", 0)], always, 1, m.RetryPolicy(max_retries=2, min_wait=0.5))
    res = r.results[0]
    assert res.attempts == 3
    assert res.exception == "SandboxError"
    assert res.end == pytest.approx(1 + 0.5 + 1 + 0.5 + 1)


def test_no_retries_by_default():
    always = lambda t, i, a: m.Outcome(1.0, None, "SandboxError")
    assert m.run_job([("x", 0)], always, 1, m.RetryPolicy()).results[0].attempts == 1


def test_empty_job():
    assert m.run_job([], runner, 4, policy()) == m.JobResult([], 0.0)


def test_pass_at_k_unbiased_estimator_and_eligible_ks():
    res = [m.TrialResult("t", i, float(v), None, 1, 0, 0) for i, v in enumerate([1, 0, 0, 1, 0, 0, 0, 0, 1, 0])]
    out = m.pass_at_k(res)
    assert sorted(out) == [2, 4, 5, 8, 10]
    assert out[2] == pytest.approx(1 - (7 * 6) / (10 * 9))
    assert out[8] == 1.0


def test_pass_at_k_averages_tasks_and_uses_the_smallest_trial_count():
    res = [m.TrialResult("a", i, float(v), None, 1, 0, 0) for i, v in enumerate([1, 0, 0, 0])]
    res += [m.TrialResult("b", i, 0.0, None, 1, 0, 0) for i in range(5)]
    assert m.pass_at_k(res) == pytest.approx({2: 0.25, 4: 0.5})


def test_pass_at_k_skips_missing_rewards_and_rejects_non_binary():
    res = [m.TrialResult("a", 0, 1.0, None, 1, 0, 0), m.TrialResult("a", 1, None, "X", 1, 0, 0),
           m.TrialResult("a", 2, 0.0, None, 1, 0, 0)]
    assert m.pass_at_k(res) == {2: 1.0}
    assert m.pass_at_k([m.TrialResult("a", 0, 0.5, None, 1, 0, 0)] * 4) == {}
    assert m.pass_at_k([]) == {}


def test_pass_at_k_matches_the_combinatorial_definition_on_random_data():
    rng = random.Random(3)
    for _ in range(30):
        n = rng.randint(5, 16)
        c = rng.randint(0, n)
        vals = [1] * c + [0] * (n - c)
        rng.shuffle(vals)
        out = m.pass_at_k([m.TrialResult("t", i, float(v), None, 1, 0, 0) for i, v in enumerate(vals)])
        for k, v in out.items():
            expected = 1 - math.comb(n - c, k) / math.comb(n, k)
            assert v == pytest.approx(expected)


def test_concurrency_never_exceeds_the_limit_on_a_long_run():
    rng = random.Random(9)
    durations = {}

    def r(task, idx, attempt):
        key = (task, idx, attempt)
        durations.setdefault(key, rng.uniform(1, 20))
        exc = "EnvError" if rng.random() < 0.2 else None
        return m.Outcome(durations[key], None if exc else float(rng.random() < 0.5), exc)

    trials = [(f"t{k % 10}", k // 10) for k in range(120)]
    res = m.run_job(trials, r, 4, m.RetryPolicy(max_retries=2, min_wait=0.5, multiplier=2.0)).results
    events = sorted([(x.start, 1) for x in res] + [(x.end, -1) for x in res], key=lambda e: (e[0], e[1]))
    live = peak = 0
    for _, d in events:
        live += d
        peak = max(peak, live)
    assert peak <= 4
    starts = [x.start for x in res]
    assert starts == sorted(starts)                 # FIFO start order
