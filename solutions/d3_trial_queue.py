"""D3 · Agent 评测：并发、重试策略与 pass@k — reference solution.

评测科学 agent（Kaggle 的 PLE agent harness 比赛、Terminal-Bench Science）就是批量跑 trial：
每个任务跑 k 次，每次在沙箱里让 agent 干活，最后由验证器打分。Harbor 的 `TrialQueue` 负责：
- 用信号量限制并发（沙箱、API 配额都是有限的）；
- 只对“基础设施错误”重试（容器起不来、网络超时），不对“agent 做错了”重试，否则分数被刷高；
- 指数退避；
- 用无偏估计量算 pass@k（`harbor/utils/pass_at_k.py`）。

规则（测试会检查）：
- Outcome(duration, reward, exception)（given）：一次尝试耗时、奖励（None 表示没有有效奖励）、
  异常类型名（None 表示正常结束）。runner(task, idx, attempt) -> Outcome，attempt 从 0 开始。
- RetryPolicy(max_retries=0, include=None, exclude=frozenset(), min_wait=1.0, multiplier=1.0,
  max_wait=60.0)：
  * is_retryable(exc)：exc 在 exclude 中 → False（exclude 优先）；include 为 None → True；
    否则 exc 在 include 中才 True。
  * backoff(attempt) = min(min_wait × multiplier**attempt, max_wait)。
- run_job(trials, runner, n_concurrent, policy)：trials 是 [(task, idx)]，按提交顺序。
  离散事件模拟：每个 trial 在“有空闲槽位”的最早时刻开始（按提交顺序；多个槽位同时空闲取编号最小）。
  trial 内依次尝试：t += duration；exception 为 None → 结束；否则若不可重试或 attempt == max_retries →
  结束；否则 t += backoff(attempt) 再重试。退避期间槽位仍被占用（Harbor 在信号量内重试）。
  TrialResult(task, idx, reward, exception, attempts, start, end) 记录最后一次尝试的 reward/exception。
  返回 JobResult(results（按提交顺序）, makespan（最晚的 end，空为 0）)。
- pass_at_k(results)：跳过 reward 为 None 的结果；若剩下的任一 reward 不是 0 或 1 → 返回 {}。
  每个任务 n = 有效次数、c = 成功次数；k 取 2,4,8,…（2 的幂）和 5,10,15,…，都不超过所有任务中最小的 n；
  单任务 pass@k = 1 − Π_{i<k} (n−c−i)/(n−i)（n−c < k 时为 1.0）；对任务取平均。
  返回 {k: 值}（k 升序）；没有有效结果时返回 {}。

API
    Outcome(duration, reward, exception)                         given（NamedTuple）
    TrialResult(task, idx, reward, exception, attempts, start, end)  given（NamedTuple）
    JobResult(results, makespan)                                 given（NamedTuple）
    RetryPolicy(...).is_retryable(exc)；.backoff(attempt)
    run_job(trials, runner, n_concurrent, policy) -> JobResult
    pass_at_k(results) -> dict[int, float]
"""
from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple, Optional


class Outcome(NamedTuple):
    duration: float
    reward: Optional[float]
    exception: Optional[str]


class TrialResult(NamedTuple):
    task: str
    idx: int
    reward: Optional[float]
    exception: Optional[str]
    attempts: int
    start: float
    end: float


class JobResult(NamedTuple):
    results: list
    makespan: float


class RetryPolicy:
    def __init__(self, max_retries: int = 0, include=None, exclude=frozenset(),
                 min_wait: float = 1.0, multiplier: float = 1.0, max_wait: float = 60.0) -> None:
        self.max_retries = max_retries
        self.include = None if include is None else set(include)
        self.exclude = set(exclude)
        self.min_wait = min_wait
        self.multiplier = multiplier
        self.max_wait = max_wait

    def is_retryable(self, exc: str) -> bool:
        # exclude 优先：例如 AgentTimeoutError 应该算 agent 自己的失败——重试它等于给 agent 多次机会，
        # pass@1 就被悄悄变成了 pass@k。Harbor 的默认 exclude 列表就是为此准备的。
        if exc in self.exclude:
            return False
        return self.include is None or exc in self.include

    def backoff(self, attempt: int) -> float:
        return min(self.min_wait * self.multiplier ** attempt, self.max_wait)


def run_job(trials, runner, n_concurrent: int, policy: RetryPolicy) -> JobResult:
    free = [0.0] * n_concurrent
    results = []
    for task, idx in trials:
        # 槽位 = 信号量的一个许可。按提交顺序取最早空闲的槽位，等价于 FIFO 的 asyncio.Semaphore。
        slot = min(range(n_concurrent), key=lambda s: (free[s], s))
        start = t = free[slot]
        attempt = 0
        while True:
            out = runner(task, idx, attempt)
            t += out.duration
            if out.exception is None:
                break
            if not policy.is_retryable(out.exception) or attempt == policy.max_retries:
                break
            # 退避发生在槽位内部：重试的 trial 继续占着并发名额。好处是不会让重试风暴挤占新 trial
            # 的公平性判断变复杂；代价是退避期间这个名额是空转的。
            t += policy.backoff(attempt)
            attempt += 1
        free[slot] = t
        results.append(TrialResult(task, idx, out.reward, out.exception, attempt + 1, start, t))
    return JobResult(results, max((r.end for r in results), default=0.0))


def _eligible_k(max_k: int) -> list[int]:
    ks = set()
    k = 2
    while k <= max_k:
        ks.add(k)
        k *= 2
    k = 5
    while k <= max_k:
        ks.add(k)
        k += 5
    return sorted(ks)


def _pass_at_k_task(n: int, c: int, k: int) -> float:
    # 无偏估计（Chen et al. 2021）：1 - C(n-c, k)/C(n, k)，写成连乘避免大数阶乘。
    # 直接用“k 次里至少成功一次的经验频率”会有偏，而且要求 n 是 k 的整数倍。
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def pass_at_k(results) -> dict:
    per_task: dict[str, list[int]] = defaultdict(list)
    for r in results:
        if r.reward is None:
            continue          # 没有有效奖励（例如基础设施失败）的 trial 不计入分母
        if r.reward not in (0, 1):
            return {}         # 连续分数没有 pass@k 的定义
        per_task[r.task].append(int(r.reward))
    if not per_task:
        return {}
    min_n = min(len(v) for v in per_task.values())
    return {k: sum(_pass_at_k_task(len(v), sum(v), k) for v in per_task.values()) / len(per_task)
            for k in _eligible_k(min_n)}
