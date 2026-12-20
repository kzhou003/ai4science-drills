import math
import random

import pytest

from drill import load

m = load("d1_verifier_rewards")


def valid(proof):
    return "sorry" not in proof


BATCH = [("r1", "by simp", 3), ("r2", "by  simp", 3), ("r3", "sorry", 4),
         ("r4", "by omega", 20), ("r5", "by ring", 2), ("r6", "by simp\n", 1)]


def test_statuses_rewards_and_schedule_of_one_batch():
    pool = m.VerifierPool(2, 10.0, valid)
    out = pool.check(BATCH)
    assert out["r1"] == m.Verdict("pass", 1.0, 3.0)
    assert out["r3"] == m.Verdict("fail", 0.0, 4.0)
    assert out["r4"] == m.Verdict("timeout", 0.0, 13.0)     # worker 0 frees at 3, runs 10 (timeout)
    assert out["r5"] == m.Verdict("pass", 1.0, 6.0)         # worker 1 frees at 4
    assert pool.makespan == 13.0


def test_whitespace_variants_in_the_same_batch_share_one_check():
    pool = m.VerifierPool(2, 10.0, valid)
    out = pool.check(BATCH)
    assert out["r2"] == out["r1"] == out["r6"]
    assert pool.n_checks == 4
    assert pool.cache_hits == 0


def test_results_are_cached_across_calls_but_timeouts_are_not():
    pool = m.VerifierPool(2, 10.0, valid)
    pool.check(BATCH)
    out = pool.check([("s1", "by simp", 5), ("s2", "by omega", 20), ("s3", "sorry", 1)])
    assert out["s1"] == m.Verdict("pass", 1.0, 0.0)
    assert out["s3"] == m.Verdict("fail", 0.0, 0.0)
    assert out["s2"] == m.Verdict("timeout", 0.0, 10.0)      # re-checked, not cached
    assert pool.cache_hits == 2
    assert pool.n_checks == 5
    assert pool.makespan == 10.0


def test_empty_batch():
    pool = m.VerifierPool(1, 1.0, valid)
    assert pool.check([]) == {}
    assert pool.makespan == 0


def test_grpo_normalises_within_each_group_with_unbiased_std():
    adv = m.grpo_advantages([1, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1, 2])
    s = math.sqrt(1 / 3)            # std of [1,0,0,1] with n-1
    a = 0.5 / (s + 1e-6)
    assert adv[:4] == pytest.approx([a, -a, -a, a])
    assert adv[4:6] == [0.0, 0.0]          # all-equal group: zero advantage
    assert adv[6] == 0.0                   # singleton: mean 0, std 1 -> reward itself (0)


def test_singleton_group_returns_the_reward_itself():
    assert m.grpo_advantages([1.0], ["g"]) == pytest.approx([1.0 / (1 + 1e-6)])


def test_masked_samples_get_zero_and_do_not_affect_group_statistics():
    adv = m.grpo_advantages([1, 0, 0, 1], [0, 0, 0, 0], mask=[True, True, False, True])
    mu, sd = 2 / 3, math.sqrt(((1 / 3) ** 2 * 2 + (2 / 3) ** 2) / 2)
    assert adv == pytest.approx([(1 - mu) / (sd + 1e-6), (0 - mu) / (sd + 1e-6), 0.0, (1 - mu) / (sd + 1e-6)])


def test_dr_grpo_skips_std_normalisation():
    assert m.grpo_advantages([1, 0, 0, 1], [0, 0, 0, 0], norm_by_std=False) == [0.5, -0.5, -0.5, 0.5]


def test_informative_groups_drop_all_equal_and_respect_mask():
    rewards = [1, 0, 0, 1, 1, 1, 0]
    groups = [0, 0, 0, 0, 1, 1, 2]
    assert m.informative_groups(rewards, groups) == [0]
    assert m.informative_groups([1, 0, 1], ["a", "a", "b"], mask=[True, False, True]) == []


def test_timeouts_masked_out_end_to_end():
    pool = m.VerifierPool(4, 5.0, valid)
    batch = [("a1", "p1", 1), ("a2", "sorry", 1), ("a3", "p3", 50), ("b1", "p4", 1), ("b2", "p5", 1)]
    groups = ["a", "a", "a", "b", "b"]
    out = pool.check(batch)
    rewards = [out[rid].reward for rid, _, _ in batch]
    mask = [out[rid].status != "timeout" for rid, _, _ in batch]
    adv = m.grpo_advantages(rewards, groups, mask=mask)
    assert adv[2] == 0.0                         # the timeout is not punished
    assert adv[0] > 0 > adv[1]
    assert m.informative_groups(rewards, groups, mask) == ["a"]


def test_advantages_sum_to_zero_within_groups_on_random_data():
    rng = random.Random(4)
    for _ in range(50):
        groups = [k // 8 for k in range(64)]
        rewards = [float(rng.random() < 0.4) for _ in range(64)]
        mask = [rng.random() > 0.1 for _ in range(64)]
        adv = m.grpo_advantages(rewards, groups, mask=mask)
        for g in set(groups):
            idx = [i for i in range(64) if groups[i] == g and mask[i]]
            if len(idx) > 1:
                assert abs(sum(adv[i] for i in idx)) < 1e-9
