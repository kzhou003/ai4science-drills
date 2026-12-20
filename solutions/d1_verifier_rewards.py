"""D1 · 验证器池、结果缓存与 GRPO 优势 — reference solution.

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
        self.n_workers = n_workers
        self.timeout = timeout
        self.is_valid = is_valid
        self.cache: dict[str, Verdict] = {}
        self.n_checks = 0
        self.cache_hits = 0
        self.makespan = 0.0

    def check(self, batch) -> dict:
        free = [0.0] * self.n_workers
        in_batch: dict[str, Verdict] = {}
        out = {}
        for rid, proof, cost in batch:
            key = normalize(proof)
            # 先查本 batch：本 batch 刚检查过的 key 也已写进跨调用缓存，若先查缓存，
            # 重复项会被错当成“缓存命中、finish_time=0”，而它其实要等同一次检查结束。
            if key in in_batch:
                # 同 batch 去重：等同一次检查的结果，而不是再排一次队。
                out[rid] = in_batch[key]
                continue
            if key in self.cache:
                # 跨 step 的缓存：RL 后期模型收敛，重复证明非常多，命中率可以很高。
                st = self.cache[key]
                out[rid] = Verdict(st.status, st.reward, 0.0)
                self.cache_hits += 1
                continue
            w = min(range(self.n_workers), key=lambda k: (free[k], k))
            dur = min(cost, self.timeout)
            end = free[w] + dur
            free[w] = end
            self.n_checks += 1
            if cost > self.timeout:
                v = Verdict("timeout", 0.0, end)
            elif self.is_valid(proof):
                v = Verdict("pass", 1.0, end)
            else:
                v = Verdict("fail", 0.0, end)
            in_batch[key] = v
            if v.status != "timeout":
                # 超时不是“证明错了”，而是“没来得及判”。缓存它会把一次资源抖动永久变成 0 分。
                self.cache[key] = v
            out[rid] = v
        self.makespan = max((v.finish_time for v in out.values()), default=0.0)
        return out


def grpo_advantages(rewards: Sequence[float], groups: Sequence, mask=None, eps: float = 1e-6,
                    norm_by_std: bool = True) -> list[float]:
    n = len(rewards)
    mask = [True] * n if mask is None else list(mask)
    members: "OrderedDict[object, list[int]]" = OrderedDict()
    for i, g in enumerate(groups):
        if mask[i]:
            members.setdefault(g, []).append(i)
    stats = {}
    for g, idx in members.items():
        vals = [rewards[i] for i in idx]
        if len(vals) == 1:
            # verl 的约定：单样本组没有“同组对照”，均值取 0、标准差取 1——优势就是奖励本身。
            stats[g] = (0.0, 1.0)
        else:
            mu = sum(vals) / len(vals)
            # 无偏估计（n-1），与 torch.std 默认一致；用 n 会让小组的优势系统性偏大。
            var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
            stats[g] = (mu, math.sqrt(var))
    adv = []
    for i in range(n):
        if not mask[i]:
            adv.append(0.0)
            continue
        mu, sd = stats[groups[i]]
        adv.append((rewards[i] - mu) / (sd + eps) if norm_by_std else rewards[i] - mu)
    return adv


def informative_groups(rewards: Sequence[float], groups: Sequence, mask=None) -> list:
    mask = [True] * len(rewards) if mask is None else list(mask)
    seen: "OrderedDict[object, set]" = OrderedDict()
    for r, g, ok in zip(rewards, groups, mask):
        if ok:
            seen.setdefault(g, set()).add(r)
    return [g for g, vals in seen.items() if len(vals) > 1]
