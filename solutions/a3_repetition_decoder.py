"""A3 · 重复码的最小权匹配解码与逻辑错误率 — reference solution.

量子纠错要在微秒级时间内把“校验结果（syndrome）”翻译成“该翻转哪些比特（correction）”。
PyMatching 用最小权完美匹配（MWPM）做这件事，Riverlane 的产品就是把它做成实时硬件。
这道题在最简单的码——一维重复码——上实现带权 MWPM，并用蒙特卡洛估计逻辑错误率。

模型（比特翻转噪声，测量无误差）：
- n 个数据比特排成一行，比特 i 独立地以概率 p[i] 翻转（error[i] = 1）。
- n-1 个校验：syndrome[j] = error[j] XOR error[j+1]（j = 0..n-2）。syndrome 为 1 的校验叫“缺陷”。
- 匹配图是一条线：校验 j-1 和 j 之间的边就是数据比特 j；最左的比特 0 连接校验 0 和“左边界”，
  最右的比特 n-1 连接校验 n-2 和“右边界”。边权 w[i] = log((1-p[i])/p[i])（given：edge_weights）。

规则（测试会检查）：
- matching_cost(syndrome, w)：把所有缺陷两两配对或各自连到边界，总代价最小值。
  缺陷 a<b 配对的代价 = w[a+1] + … + w[b]；缺陷 a 连左边界 = w[0] + … + w[a]，连右边界 =
  w[a+1] + … + w[n-1]。没有缺陷时代价为 0。
- decode(syndrome, w) 返回长度 n 的 0/1 列表 correction：把匹配中每条路径上的数据比特翻转
  （配对 a,b 翻 a+1..b；左边界翻 0..a；右边界翻 a+1..n-1），多条路径重叠处按异或抵消。
  correction 的 syndrome 必须等于输入 syndrome，且其代价等于 matching_cost。
- 平局规则：同代价时优先“和前一个缺陷配对”，其次“连左边界”，最后“连右边界”。
- logical_error_rate(p, shots, seed)：rng = random.Random(seed)；每个 shot 依次对 i = 0..n-1 抽
  rng.random() < p[i] 决定 error[i]；解码后 residual = error XOR correction。residual 的 syndrome
  一定全 0，所以它要么全 0（成功）要么全 1（逻辑错误）。返回逻辑错误次数 / shots。

API
    edge_weights(p) -> list[float]                      given
    syndrome(error) -> list[int]
    matching_cost(syndrome, w) -> float
    decode(syndrome, w) -> list[int]
    logical_error_rate(p, shots, seed) -> float
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def edge_weights(p: Sequence[float]) -> list[float]:
    """每个数据比特的边权 log((1-p)/p)：越可能翻转，权越小，越“便宜”。"""
    return [math.log((1 - pi) / pi) for pi in p]


def syndrome(error: Sequence[int]) -> list[int]:
    """相邻数据比特的奇偶校验。"""
    return [error[j] ^ error[j + 1] for j in range(len(error) - 1)]


def _solve(synd: Sequence[int], w: Sequence[float]):
    """一维 MWPM 的动态规划。返回 (最小代价, 匹配方案)。"""
    n = len(w)
    defects = [j for j, s in enumerate(synd) if s]
    # 前缀和：prefix[i] = w[0] + ... + w[i-1]，任意区间的权和 O(1)。
    prefix = [0.0]
    for wi in w:
        prefix.append(prefix[-1] + wi)

    def span(lo: int, hi: int) -> float:          # w[lo] + ... + w[hi-1]
        return prefix[hi] - prefix[lo]

    def left(a: int) -> float:                    # 比特 0..a
        return span(0, a + 1)

    def right(a: int) -> float:                   # 比特 a+1..n-1
        return span(a + 1, n)

    # 为什么只需要“和相邻缺陷配对”？在一条线上，两条匹配路径如果交叉或嵌套，交换配对后
    # 覆盖的边严格变少（或不变），所以存在一个最优解只配相邻缺陷、边界匹配互不交叉。
    # 于是 dp[k] = 前 k 个缺陷的最小代价，只有两种转移：第 k 个连边界，或和第 k-1 个配对。
    # 一般图上的 MWPM 要用 blossom 算法（PyMatching 的 sparse blossom），这里是它在线上的特例。
    m = len(defects)
    INF = float("inf")
    dp = [0.0] + [INF] * m
    choice: list = [None] * (m + 1)
    for k in range(1, m + 1):
        a = defects[k - 1]
        opts = []
        if k >= 2:
            opts.append((dp[k - 2] + span(defects[k - 2] + 1, a + 1), 0, "pair"))
        opts.append((dp[k - 1] + left(a), 1, "left"))
        opts.append((dp[k - 1] + right(a), 2, "right"))
        # 平局规则写死在 (代价, 优先级) 的字典序里，保证结果确定。
        cost, _, how = min(opts, key=lambda o: (o[0], o[1]))
        dp[k], choice[k] = cost, how
    plan = []
    k = m
    while k > 0:
        how = choice[k]
        if how == "pair":
            plan.append(("pair", defects[k - 2], defects[k - 1]))
            k -= 2
        else:
            plan.append((how, defects[k - 1]))
            k -= 1
    return dp[m], plan


def matching_cost(synd: Sequence[int], w: Sequence[float]) -> float:
    """最小匹配代价。"""
    return _solve(synd, w)[0]


def decode(synd: Sequence[int], w: Sequence[float]) -> list[int]:
    """返回 correction（长度 n 的 0/1 列表）。"""
    n = len(w)
    _, plan = _solve(synd, w)
    corr = [0] * n
    for item in plan:
        if item[0] == "pair":
            lo, hi = item[1] + 1, item[2] + 1
        elif item[0] == "left":
            lo, hi = 0, item[1] + 1
        else:
            lo, hi = item[1] + 1, n
        for i in range(lo, hi):
            corr[i] ^= 1          # 异或：两条路径重叠的比特翻两次等于没翻
    return corr


def logical_error_rate(p: Sequence[float], shots: int, seed: int) -> float:
    """蒙特卡洛估计逻辑错误率（抽样顺序见模块 docstring）。"""
    rng = random.Random(seed)
    w = edge_weights(p)
    n = len(p)
    fails = 0
    for _ in range(shots):
        err = [1 if rng.random() < p[i] else 0 for i in range(n)]
        corr = decode(syndrome(err), w)
        residual = [e ^ c for e, c in zip(err, corr)]
        # residual 的 syndrome 为 0，只可能是全 0 或全 1；全 1 就是逻辑比特被翻转了。
        if residual[0] == 1:
            fails += 1
    return fails / shots
