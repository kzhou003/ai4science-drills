"""D1 · 验证器池、结果缓存与 GRPO 优势 — your implementation (run ./check.sh d1).

Harmonic、Axiom、DeepSeek-Prover 这类“用 Lean 当奖励”的 RL（RLVR）里，一个 batch 的每条 rollout 都是
一段证明，要交给 Lean 检查。检查耗时差异很大（毫秒到超时），同一个 prompt 的多条 rollout 常常写出
完全相同的证明。奖励回来之后，GRPO 在每个 prompt 的组内做标准化得到优势（verl 的
`compute_grpo_outcome_advantage`）。这道题把两件事连起来：

1) VerifierPool：n 个检查 worker、超时、按规范化文本缓存结果、同一 batch 内去重。
2) grpo_advantages：组内标准化；超时（基础设施噪声）不该被当成“证明错了”，用 mask 排除。

规则（测试会检查）：
- normalize(proof)（given）：把连续空白压成一个空格并去掉首尾空白；缓存与去重都用它作 key。
- VerifierPool(n_workers, timeout, is_valid)：is_valid(proof) -> bool 是“Lean 的判决”。
  check(batch) 中 batch = [(rid, proof, cost)]，cost 是检查需要的时间。每次 check 的时钟从 0 开始：
  * key 已在跨调用的缓存中 → Verdict(status, reward, 0.0)，不占 worker；cache_hits += 1。
  * 同一 batch 内 key 第一次出现 → 调度一次检查：按首次出现顺序，分给最早空闲的 worker（同时空闲取
    编号最小），耗时 min(cost, timeout)。cost > timeout → "timeout"（reward 0.0）；否则 is_valid 为真
    → "pass"（reward 1.0），为假 → "fail"（reward 0.0）。n_checks += 1。
  * 同一 batch 内重复的 key → 直接得到同一个 Verdict（同样的 finish_time），不再检查。
  * 只有 "pass"/"fail" 写入缓存；"timeout" 不缓存（下次可能在更宽的超时下通过）。
  * makespan = 本次 check 所有 finish_time 的最大值（空 batch 为 0）。
  返回 {rid: Verdict(status, reward, finish_time)}。
- grpo_advantages(rewards, groups, mask=None, eps=1e-6, norm_by_std=True)：
  mask[i] 为 False 的样本优势为 0，且不参与它所在组的统计。每组用有效样本算均值和无偏标准差
  （除以 n-1，和 torch.std 相同）；组内只有 1 个有效样本时取 mean=0、std=1（与 verl 一致）。
  优势 = (r - mean) / (std + eps)；norm_by_std=False 时为 r - mean（Dr.GRPO）。
- informative_groups(rewards, groups, mask=None)：有效样本中奖励不全相同的组（按首次出现顺序）。
  奖励全同的组优势全为 0，对梯度没有贡献；DAPO 的动态采样会把它们丢掉、补采新组。

API
    normalize(proof) -> str                                      given
    Verdict(status, reward, finish_time)                         given（NamedTuple）
    VerifierPool(n_workers, timeout, is_valid)
        .check(batch) -> dict；.n_checks；.cache_hits；.makespan
    grpo_advantages(rewards, groups, mask=None, eps=1e-6, norm_by_std=True) -> list[float]
    informative_groups(rewards, groups, mask=None) -> list
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from typing import Callable, NamedTuple, Sequence


def normalize(proof: str) -> str:
    """空白规范化：只差空格/换行的两段证明视为同一个。"""
    return re.sub(r"\s+", " ", proof).strip()


class Verdict(NamedTuple):
    status: str
    reward: float
    finish_time: float


class VerifierPool:
    def __init__(self, n_workers: int, timeout: float, is_valid: Callable[[str], bool]) -> None:
        raise NotImplementedError("VerifierPool.__init__")

    def check(self, batch) -> dict:
        raise NotImplementedError("VerifierPool.check")


def grpo_advantages(rewards: Sequence[float], groups: Sequence, mask=None, eps: float = 1e-6,
                    norm_by_std: bool = True) -> list[float]:
    raise NotImplementedError("grpo_advantages")


def informative_groups(rewards: Sequence[float], groups: Sequence, mask=None) -> list:
    raise NotImplementedError("informative_groups")
