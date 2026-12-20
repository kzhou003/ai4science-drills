"""D3 · Agent 评测：并发、重试策略与 pass@k — your implementation (run ./check.sh d3).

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
        raise NotImplementedError("RetryPolicy.__init__")

    def is_retryable(self, exc: str) -> bool:
        # exclude 优先：例如 AgentTimeoutError 应该算 agent 自己的失败——重试它等于给 agent 多次机会，
        # pass@1 就被悄悄变成了 pass@k。Harbor 的默认 exclude 列表就是为此准备的。
        raise NotImplementedError("RetryPolicy.is_retryable")

    def backoff(self, attempt: int) -> float:
        raise NotImplementedError("RetryPolicy.backoff")


def run_job(trials, runner, n_concurrent: int, policy: RetryPolicy) -> JobResult:
    raise NotImplementedError("run_job")






def pass_at_k(results) -> dict:
    raise NotImplementedError("pass_at_k")
