lede: 结构模型的显存随 token 数平方增长。按长度分桶、按显存预算凑 batch、真的 OOM 时对半拆开重试，最后——只要有一个请求没出结果，进程就必须返回非零退出码（Boltz issue #167）。
# C2 · 显存模型、长度分桶与 OOM 二分重试

## 题面速览

- **在系统中的位置**：Boltz 的 `predict_step` 捕获 OOM 后打印警告、返回 `{"exception": True}`（[[boltz:src/boltz/model/models/boltz2.py#L1124-L1129|boltz2.py L1124–L1129]]），写结果时只打印 “Number of failed examples”（[[boltz:src/boltz/data/write/writer.py#L260-L267|writer.py]]），命令仍然以 0 退出。issue #167 要求失败时返回非零。
- **你要实现**：`bucket_len`、`plan`、`execute`。`Plan`、`Report`、`quadratic_mem` 已经给出。
- **难点在这几条规则**：
  1. 桶长取 ≥ n 的最小桶，超过最大桶就用 n 本身。
  2. batch 容量 = min(max_batch, ⌊预算 / mem(桶长)⌋)；容量为 0 的请求直接进 too_big。
  3. OOM 时把 batch 拆成前 ⌈k/2⌉ 个和后面的，先跑前半；单个请求仍 OOM 才算失败。
  4. 退出码：有 failed 或 too_big 就是 1。

**验收要点**：桶长 · 分桶与容量 · padding 统计 · 显存限制 batch 大小 · 估计准确时全部成功且 too_big 让退出码为 1 · 只有全部成功才是 0 · OOM 拆半后成功 · 单个 OOM 记失败 · 二分深度是对数级 · 前半先执行。

## 直觉与类比

::: callout analogy 电梯限重
电梯限重 600 公斤（显存预算），每位乘客的体重随身高平方增长（显存 ∝ N²）。管理员按身高分组排队（分桶），每趟装到限重为止。如果秤不准、超重报警了（OOM），就让一半人先下来分两趟走，而不是一个一个往下赶。有人一个人就超重——他今天上不去，必须明确告诉他（非零退出码），而不是假装“都送到了”。
:::

## 图解：规划与执行

::: flow 从请求到退出码
cfg cw=195 rh=96 nw=160
n req 0 0 "请求" "(id, n_tokens)" k=dark
n bk 1 0 "分桶" "桶长 L" k=acc
n cap 2 0 "按显存定容量" "⌊budget / mem(L)⌋" k=acc
n run 3 0 "执行 batch" "真实显存" k=teal
n oom 3 1 "OOM：对半拆" "两半各自重试" k=warn
n code 4 0 "退出码" "失败或拒绝 → 1" k=todo
e req -> bk
e bk -> cap
e cap -> run
e run -> oom "超预算"
e run -> code
cap: 容量为 0 的请求在规划阶段就进 too_big，不浪费一次注定失败的前向。拆半重试最多 O(log k) 层。
:::

## 逐步演示

::: steps mem(n) = n² + 10n + 1000，预算 600,000，max_batch = 4
::: flow
cfg cw=180 rh=84 nw=140
n p 0 0 "plan" "分桶 + 容量" k=acc
n e 1 0 "execute" "可能 OOM" k=teal
n r 2 0 "Report" "退出码" k=pass
e p -> e
e e -> r
:::
--- step 各桶的单样本显存 {hl=p}
mem(128) = 18,664 → 容量 32（受 max_batch 限制为 4）；mem(256) = 69,096 → 8；mem(512) = 268,264 → 2；mem(1024) = 1,059,816 → 0。
--- step 规划 10 个请求 {hl=p}
batches = `[(128, [a, c, e, h]), (128, [i, j]), (256, [b]), (512, [d, f])]`；g（2000 token）单个都放不下 → too_big = `[g]`；padding = 461 token。
--- step 估计准确时执行 {hl=e,r}
全部 9 个成功、0 次 OOM，但 g 没有跑：`exit_code = 1`。这正是 #167 要的行为。
--- step 真实显存偏大（系数 1.9） {hl=e}
(d, f) 一起需要约 100 万，超预算 → OOM 1 次，拆成 [d]、[f] 分别成功。若系数是 2.5，单个也放不下：failed = `[d, f]`，共 3 次 OOM。
:::

## 易错点

- **too_big 的请求也试一次。** 浪费一次昂贵的前向，还要处理异常；规划阶段就该拒绝。
- **只按 max_batch 切，不看显存。** `test_memory_budget_limits_batch_size_below_max_batch` 会抓到。
- **padding 统计用 n 而不是桶长。**
- **OOM 时减一重试**（k → k−1 → …），最坏要 O(k) 次失败；对半拆只要 O(log k)。
- **失败只打印不计入退出码。** 这就是 Boltz #167 的原 bug，两个退出码测试会抓到。
- **拆半时先跑后半**，执行顺序和测试不一致。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
mem = quadratic_mem(1.0, 10.0, 1000.0)
p = plan(REQS, [128, 256, 512, 1024], 600_000, mem, max_batch=4)
p.batches    # [(128, ['a','c','e','h']), (128, ['i','j']), (256, ['b']), (512, ['d','f'])]
p.too_big    # ['g']
execute(p, quadratic_mem(1.9, 10.0, 1000.0), 600_000)
# Report(succeeded=[...9 个...], failed=[], n_ooms=1, exit_code=1)
```

#### 关键问题

1. 为什么结构模型的 batch 大小要按长度定，而不是固定？
2. 桶太细、太粗分别有什么问题？
3. 为什么 OOM 后要对半拆而不是逐个减？
4. 退出码为什么这么重要？
:::

::: hint 2 思路与常见坑
- `bucket_len`：`bisect_left(buckets, n)`。
- `plan`：先按桶长分组（保持到达顺序），容量为 0 的进 too_big；按桶长升序，每组按容量切片；累加 `L - n`。
- `execute`：递归函数 `run(L, ids)`：放得下就全部成功；否则 n_ooms += 1，单个则失败，多个则 `run(L, ids[:h]); run(L, ids[h:])`，`h = (k+1)//2`。
- 退出码：`1 if failed or plan.too_big else 0`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 单样本显存 ∝ N²：长度差 2 倍，能放的样本数差约 4 倍。固定 batch 要么短序列浪费显存，要么长序列 OOM。
2. 太细：每桶请求少，batch 凑不满，形状太多（每种形状可能要重新编译或调 chunk）。太粗：padding 浪费的是 L² − n² 的显存和算力。
3. 每次 OOM 都是一次失败的前向，很贵。对半拆最多 log₂k 层就找到能跑的大小。
4. 退出码是给调度系统和脚本看的。只打印警告，流水线会把“没有结果”当成“成功”，下游拿到空目录才发现，排查成本远大于修复成本。
:::
:::

## 参考解

::: solution solutions/c2_length_bucket_planner.py
{{code: solutions/c2_length_bucket_planner.py}}
:::

## 面试官追问 & 对照源码

- 给 Boltz 提 #167 的 PR：在哪里改退出码最合适？看 [[boltz:src/boltz/main.py@predict|main.py 的 predict]] 和写结果的回调 [[boltz:src/boltz/data/write/writer.py@BoltzWriter|BoltzWriter]]。
- 显存模型的系数从哪来？离线对几个长度测峰值显存，拟合 a、b、c；线上用真实 OOM 反馈修正（OOM 一次就把该桶的系数调大）。
- OOM 之后 PyTorch 的缓存分配器可能留下碎片，Boltz 在捕获后调用了 `torch.cuda.empty_cache()`。为什么这一步重要？
- 和 C1 结合：一个请求单独都放不下时，能不能自动切换到 chunk 更小的低显存模式，而不是直接失败？
