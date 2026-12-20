lede: 用 Lean 当奖励的 RL：一批 rollout 交给有限个检查 worker，重复证明只检查一次，超时不当作“错”；奖励回来后在每个 prompt 的组内做 GRPO 标准化，全同的组没有梯度信号。
# D1 · 验证器池、结果缓存与 GRPO 优势

## 题面速览

- **在系统中的位置**：Harmonic、Axiom、DeepSeek-Prover 的训练循环里，验证器（Lean 检查）是奖励的唯一来源。verl 的 [[verl:verl/trainer/ppo/core_algos.py@compute_grpo_outcome_advantage|compute_grpo_outcome_advantage]] 按 prompt 分组标准化；DAPO 的动态采样在 [[verl:recipe/dapo/dapo_ray_trainer.py#L207-L230|dapo_ray_trainer.py]] 里丢掉奖励全同的组。
- **你要实现**：`VerifierPool.check`、`grpo_advantages`、`informative_groups`。`normalize` 和 `Verdict` 已经给出。
- **难点在这几条规则**：
  1. 先查本 batch 的去重，再查跨调用缓存；只缓存 pass / fail，不缓存 timeout。
  2. 调度：唯一的证明按首次出现顺序分给最早空闲的 worker，耗时 min(cost, timeout)。
  3. GRPO 用无偏标准差（n−1）；单样本组 mean = 0、std = 1（与 verl 相同）。
  4. mask 为 False 的样本优势为 0，且不参与组统计。

**验收要点**：一个 batch 的状态、奖励与调度 · 空白差异的证明只检查一次 · 跨调用缓存与超时不缓存 · 空 batch · 组内无偏标准化 · 单样本组 · mask 不影响统计 · Dr.GRPO · 信息组的筛选 · 超时样本端到端被排除 · 随机数据上组内优势和为 0。

## 直觉与类比

::: callout analogy 阅卷组
一批作文交给几位阅卷老师（worker）。两份一字不差的作文（只差空格）只批一次；去年批过的作文直接查档案（缓存）。有一份太长，规定时间内没批完（timeout）——这不代表写得差，不能记零分进档案，也不该拿来和同组同学比较（mask）。最后每个题目内部排名次（GRPO）：全组都满分或都零分的题目，排不出高下，对“教学”（梯度）没有帮助。
:::

## 图解：从 rollout 到优势

::: flow 一个 RL step 的奖励路径
cfg cw=190 rh=96 nw=160
n ro 0 0 "rollouts" "同一 prompt 采样 G 次" k=dark
n nm 1 0 "normalize + 去重" "同 batch 只查一次" k=acc
n ca 1 1 "跨 step 缓存" "只存 pass/fail" k=vio
n wk 2 0 "worker 池" "min(cost, timeout)" k=teal
n mk 3 0 "奖励 + mask" "timeout → mask" k=warn
n adv 4 0 "GRPO 优势" "组内标准化" k=pass
e ro -> nm
e nm -> ca dash
e nm -> wk
e wk -> mk
e mk -> adv
cap: 缓存命中的 finish_time 为 0；同 batch 的重复项拿到同一个 Verdict（同样的 finish_time）。
:::

## 逐步演示

::: steps 2 个 worker、timeout = 10
::: flow
cfg cw=180 rh=84 nw=140
n w0 0 0 "worker 0" "" k=acc
n w1 0 1 "worker 1" "" k=acc
n out 1 0.5 "Verdict" "" k=pass
e w0 -> out
e w1 -> out
:::
--- step batch 1 {hl=w0,w1}
`by simp`(3) → w0 [0,3] pass；`by  simp`、`by simp\n` 规范化后相同，直接复用（finish 3）；`sorry`(4) → w1 [0,4] fail；`by omega`(20) → w0 [3,13] timeout；`by ring`(2) → w1 [4,6] pass。n_checks = 4，makespan = 13。
--- step batch 2 {hl=out}
`by simp` 和 `sorry` 命中缓存（finish 0，cache_hits = 2）；`by omega` 上次是 timeout，没进缓存，重新检查：w0 [0,10] 又超时。n_checks = 5。
--- step GRPO {hl=out}
组 0 的奖励 [1, 0, 0, 1]：均值 0.5，无偏标准差 √(1/3) ≈ 0.577，优势 ≈ [0.866, −0.866, −0.866, 0.866]。组 1 奖励 [1, 1]：优势全 0。单样本组 2 奖励 0：优势 0。
--- step 加上 mask {hl=out}
若第 3 个样本是 timeout（mask = False），组 0 只用 [1, 0, 1] 统计：均值 2/3，优势 ≈ [0.577, −1.155, 0, 0.577]。
:::

## 易错点

- **先查缓存再查本 batch。** 本 batch 刚检查的结果已写进缓存，重复项会被当成“缓存命中、finish 0”。`test_whitespace_variants_in_the_same_batch_share_one_check` 会抓到（cache_hits 应为 0）。
- **缓存 timeout。** 一次资源抖动变成永久的 0 分。
- **用有偏标准差（除以 n）。** 小组的优势偏大，与 torch.std 不一致。
- **单样本组除以 0**（std = 0）得到 NaN 或巨大的数。
- **被 mask 的样本仍参与均值。** 测试会算出不同的数。
- **用全局的 batch 统计代替组内统计。**

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
pool = VerifierPool(2, 10.0, lambda p: "sorry" not in p)
out = pool.check([("r1", "by simp", 3), ("r2", "by  simp", 3), ("r4", "by omega", 20)])
out["r2"]          # Verdict('pass', 1.0, 3.0)  —— 与 r1 共用一次检查
out["r4"]          # Verdict('timeout', 0.0, 13.0)
grpo_advantages([1, 0, 0, 1], [0, 0, 0, 0], norm_by_std=False)   # [0.5, -0.5, -0.5, 0.5]
informative_groups([1, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1, 2]) # [0]
```

#### 关键问题

1. 为什么 timeout 不进缓存，也不参与 GRPO 统计？
2. 去重为什么要用规范化后的文本？
3. 为什么奖励全同的组优势为 0？这对训练效率意味着什么？
4. verl 为什么对单样本组取 mean = 0、std = 1？
:::

::: hint 2 思路与常见坑
- `check`：每次调用 `free = [0.0]*n`、`in_batch = {}`；对每条：key = normalize；在 in_batch → 复用；在 cache → finish 0、cache_hits += 1；否则选 worker、算 end、判状态，写 in_batch，非 timeout 写 cache。
- `grpo_advantages`：先按组收集有效下标；每组算 (mean, std)；再逐个算优势，被 mask 的为 0。
- `informative_groups`：每组有效奖励放进集合，集合大小 > 1 的组按首次出现顺序返回。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. timeout 是基础设施信号（机器忙、超时设置太紧），不是对证明的判决。缓存它会把偶发的慢变成永久的 0；计入 GRPO 会让模型学会“写短证明”而不是“写对的证明”。
2. 采样出的证明经常只差空白或换行；规范化后去重，命中率高，检查成本显著下降。真实系统可能还会做更强的规范化（去注释、统一 tactic 格式）。
3. 优势 = 奖励减组均值；全同时每个样本都等于均值。这些样本产生零梯度却占用了 rollout 和训练的算力，所以 DAPO 会丢掉它们、补采新组，直到 batch 里有足够多的“有信息”的组。
4. 单个样本没有同组对照，无法估计基线；取 mean = 0、std = 1 相当于直接用原始奖励作优势，避免除以 0。
:::
:::

## 参考解

::: solution solutions/d1_verifier_rewards.py
{{code: solutions/d1_verifier_rewards.py}}
:::

## 面试官追问 & 对照源码

- Lean 检查可能要几十秒，GPU 上的生成却只要几秒。怎么让 rollout 和验证异步重叠，避免 GPU 等验证器？（提示：把验证器做成独立的服务，用队列解耦；训练端允许一定程度的策略滞后。）
- verl 的实现对单样本组和 `norm_adv_by_std_in_grpo` 的处理：[[verl:verl/trainer/ppo/core_algos.py#L265-L330|core_algos.py L265–L330]]。如果组大小不等（有些 rollout 失败了），无偏标准差的估计还可靠吗？
- 怎么防止模型钻验证器的空子（例如用 `sorry`、`native_decide` 或修改定理陈述）？验证器层面要做哪些检查？
- 缓存命中率随训练进行会怎么变化？它对“每步需要多少 worker”有什么影响？
