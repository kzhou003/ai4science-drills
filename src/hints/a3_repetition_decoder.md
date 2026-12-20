lede: 在最简单的纠错码上写一个带权最小匹配解码器，并用蒙特卡洛看到“码越长、逻辑错误越少”——PyMatching 和 Riverlane 的实时解码器做的就是这件事的一般图版本。
# A3 · 重复码的带权最小匹配解码与逻辑错误率

## 题面速览

- **在系统中的位置**：量子纠错每一轮都要把 syndrome 翻译成修正。PyMatching 的 [[pymatching:src/pymatching/matching.py@Matching.decode|Matching.decode]] 在一般的匹配图上做最小权完美匹配（MWPM），边界用 [[pymatching:src/pymatching/matching.py@Matching.add_boundary_edge|add_boundary_edge]] 表示。
- **你要实现**：`syndrome`、`matching_cost`、`decode`、`logical_error_rate`。`edge_weights` 已经给出。
- **难点在这几条规则**：
  1. 缺陷可以两两配对，也可以各自连到左/右边界。
  2. 在一条线上，最优匹配只需要考虑“和相邻缺陷配对”或“连边界”——可以用动态规划。
  3. 边权是 log((1−p)/p)：越可能出错的比特越便宜。
  4. 平局规则固定：配对 > 左边界 > 右边界。

**验收要点**：syndrome 定义 · 无缺陷 · 单个错误被纠正 · 配对优于两个边界 · 均匀权重下平局取左 · 非均匀权重改变选择 · 300 个随机例子与暴力最小权一致 · 蒙特卡洛可复现 · 码长增加时逻辑错误率下降 · 与参考数值一致。

## 直觉与类比

::: callout analogy 一排路灯的巡检记录
一排路灯，每两盏之间有一个“比较器”，两盏状态不同时亮红灯（缺陷）。坏掉的路灯一段一段地出现，红灯只出现在坏段的两端。巡检员看到红灯，要猜“哪一段坏了”：把两个红灯之间的路灯全修一遍，或者把一个红灯一直修到路的尽头（边界）。修每盏灯的成本不同（越容易坏的越便宜，因为“它坏了”更可信）。最小总成本的方案就是最可能的错误。
:::

## 图解：匹配图是一条线

::: flow n = 7 个数据比特、6 个校验
cfg cw=112 rh=96 nw=76
n L 0 0 "左边界" "边界" k=dark
n c0 1 0 "校验 0" "缺陷" k=todo
n c1 2 0 "校验 1" "—" k=ghost
n c2 3 0 "校验 2" "缺陷" k=todo
n c3 4 0 "校验 3" "—" k=ghost
n c4 5 0 "校验 4" "—" k=ghost
n c5 6 0 "校验 5" "缺陷" k=todo
n R 7 0 "右边界" "边界" k=dark
e L -> c0
e c0 -> c1
e c1 -> c2
e c2 -> c3
e c3 -> c4
e c4 -> c5
e c5 -> R
cap: 每条边就是一个数据比特：L→c0 是比特 0，c0→c1 是比特 1……c5→R 是比特 6。错误 [0,1,1,0,0,0,1] 产生的缺陷在校验 0、2、5。
:::

## 逐步演示

::: steps 错误 [0,1,1,0,0,0,1]，p = 0.1（每条边权 2.197）
::: flow
cfg cw=200 rh=84 nw=140
n d0 0 0 "缺陷 @0" "校验 0" k=todo
n d2 1 0 "缺陷 @2" "校验 2" k=todo
n d5 2 0 "缺陷 @5" "校验 5" k=todo
n R 3 0 "右边界" "边界" k=dark
e d0 -> d2 "配对"
e d5 -> R "边界"
:::
--- step 算 syndrome {hl=d0,d2,d5}
`syndrome([0,1,1,0,0,0,1]) = [1, 0, 1, 0, 0, 1]`，缺陷在 0、2、5。
--- step DP：前两个缺陷 {hl=d0,d2}
缺陷 0 单独连左边界 = 1 条边（比特 0），连右边界 = 6 条边；缺陷 0、2 配对 = 2 条边（比特 1、2）。配对 2 条边 < 两个各连边界。
--- step DP：第三个缺陷 {hl=d5,R}
缺陷 5 连右边界只需 1 条边（比特 6）。总代价 = 3 条边 × 2.197 = 6.592。
--- step 输出修正 {hl=d0,d2,d5,R}
`decode` 返回 `[0, 1, 1, 0, 0, 0, 1]`，正好等于真实错误，residual 全 0，解码成功。
:::

## 易错点

- **只考虑配对，不考虑边界。** 奇数个缺陷时根本配不完。单个错误的测试会抓到。
- **配对任意两个缺陷而不是相邻的。** 不会更好，但 DP 写错下标时会产生交叉路径；暴力比较测试会发现代价不对。
- **平局规则不确定**（依赖字典或集合的顺序）。均匀权重的平局测试要求取左。
- **重叠路径不异或**，同一个比特被“修两次”仍然记为 1，correction 的 syndrome 就不等于输入了。
- **蒙特卡洛的随机数顺序和题目不同**，数值测试就对不上。必须每个 shot 按 i = 0..n−1 依次抽。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
w = edge_weights([0.1] * 7)                 # 每个约 2.197
s = syndrome([0, 1, 1, 0, 0, 0, 1])         # [1, 0, 1, 0, 0, 1]
decode(s, w)                                 # [0, 1, 1, 0, 0, 0, 1]
matching_cost(s, w)                          # 6.592
logical_error_rate([0.1] * 5, 5000, seed=2)  # 0.0094
```

#### 关键问题

1. 为什么在一条线上只需要考虑相邻缺陷配对？
2. residual = error XOR correction 为什么只可能是全 0 或全 1？
3. 边权为什么取 log((1−p)/p)，而不是直接用 p？
4. 一般图（表面码）上为什么不能用这个 DP？
:::

::: hint 2 思路与常见坑
- 前缀和 `prefix[i] = w[0] + … + w[i-1]`，任意区间 O(1)。
- `defects = [j for j, s in enumerate(synd) if s]`；`dp[0] = 0`；
  `dp[k] = min(dp[k-2] + 区间(d[k-2]+1 .. d[k-1]),  dp[k-1] + 左(d[k-1]),  dp[k-1] + 右(d[k-1]))`，平局按这个顺序取。
- 记录每一步的选择，最后回溯出匹配，再把每条路径上的比特异或进 correction。
- `logical_error_rate`：一个 `random.Random(seed)`，每个 shot 抽 n 次；`residual[0] == 1` 就是逻辑错误。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 两条路径交叉或嵌套时，交换配对后覆盖的边不会变多（通常严格变少）。所以总存在一个最优解只配相邻缺陷、边界匹配不交叉，DP 的两种转移就够了。
2. correction 和 error 有相同的 syndrome，所以 residual 的 syndrome 全 0：相邻比特都相同，也就是全 0 或全 1。全 1 正是逻辑 X 算符。
3. 独立错误下，一组错误的概率 ∝ Π p/(1−p)；取负对数后乘积变成求和，“最可能的错误”变成“权和最小的修正”。直接用 p 不满足可加性。
4. 二维码的匹配图有环，路径交叉不再能简单交换；需要 blossom 算法处理奇环。PyMatching 的 sparse blossom 和 Riverlane 的硬件解码器解决的就是这个问题，而且要在每轮几微秒内完成。
:::
:::

## 参考解

::: solution solutions/a3_repetition_decoder.py
{{code: solutions/a3_repetition_decoder.py}}
:::

## 面试官追问 & 对照源码

- 测量也会出错时，要把多轮 syndrome 叠成“时空”匹配图：边既连同一轮的相邻校验，也连相邻轮的同一个校验。你的 DP 还能用吗？PyMatching 的 `Matching.from_check_matrix` 支持 `repetitions` 参数：[[pymatching:src/pymatching/matching.py@Matching.from_check_matrix|from_check_matrix]]。
- 解码器的延迟预算是多少？如果解码慢于 syndrome 产生的速度，积压会怎样？（这就是“backlog 问题”，Riverlane 的核心卖点。）
- 用 `Matching.decode` 验证你的实现：用同样的权重建一个重复码匹配图，比较两者的 correction。
- 码长从 3 增加到 11，逻辑错误率下降；但 p 超过某个阈值后会反过来。重复码对比特翻转的阈值是多少？
